"""Fused four-way residual mix, mix-coefficient update and RMSNorm projection.

The computation is the mHC layer of DeepSeek-V4; the tensors are those of the ``mhc.mega_mhc``
interface (nine inputs, five outputs):

  new_residual[t,i,d] = BF16(post_mix[t,i] * x[t,d] + sum_j comb_res_mix[t,j,i] * residual[t,j,d])
  logits = RMSNorm(new_residual[t,:].flatten()) @ fn.T * mix_scales + mix_bases
  new_previous_mix[t,:4] = sigmoid(logits[:4]) + hc_pre_eps
  new_post_mix[t,i]     = hc_post_scale * sigmoid(logits[4 + i])
  new_comb_res_mix      = Sinkhorn(softmax(logits[8:].reshape(4, 4)) + sinkhorn_eps),
                            sinkhorn_iters iterations
  y[t,d]                = RMSNorm(sum_i new_previous_mix[t,i] * new_residual[t,i,d]) * rmsnorm_weight

The constants of the layer are attributes. Their defaults are the values of the test of
DeepGEMM-Ascend for this kernel; the callers pass the values of the model. This entry exists
besides ``mhc.mega_mhc`` because its implementation is compiled ahead of time for a fixed set of
hidden sizes and takes the constants as attributes.
"""

from flashinfer.operators import Invocation, OperatorDefinition, OutputSpec
from flashinfer.runtime import InferenceSpec

MF = 24  # projected coefficient rows: 4(pre) + 4(post) + 16(comb)
STREAMS = 4
# The kernel variants are compiled for the hidden sizes that are multiples of HIDDEN_STEP from
# HIDDEN_MIN to HIDDEN_MAX, and cover a limited token count
HIDDEN_MIN = 2048
HIDDEN_MAX = 7168
HIDDEN_STEP = 512
HIDDEN_SIZES = tuple(range(HIDDEN_MIN, HIDDEN_MAX + 1, HIDDEN_STEP))
MAX_TOKENS = 8192

OP = "mhc.mega_mhc_deep_gemm"
PUBLIC_INPUT_NAMES = ("x", "residual", "previous_mix", "post_mix", "comb_res_mix", "fn",
                      "mix_scales", "mix_bases", "rmsnorm_weight")
PUBLIC_ATTRIBUTE_NAMES = ("sinkhorn_iters", "rmsnorm_eps", "hc_norm_eps", "hc_pre_eps",
                          "hc_post_scale", "sinkhorn_eps")
NATIVE_ATTRIBUTE_NAMES = ("sinkhornIters", "rmsnormEps", "hcNormEps", "hcPreEps", "hcPostScale",
                          "sinkhornEps")
ATTRIBUTE_DEFAULTS = {
    "sinkhorn_iters": 20,
    "rmsnorm_eps": 7e-6,
    "hc_norm_eps": 2e-5,
    "hc_pre_eps": 3e-4,
    "hc_post_scale": 1.25,
    "sinkhorn_eps": 2e-6,
}


def infer(arguments, layouts):
    x = arguments["x"]
    residual = arguments["residual"]
    previous_mix = arguments["previous_mix"]
    post_mix = arguments["post_mix"]
    comb_res_mix = arguments["comb_res_mix"]
    fn = arguments["fn"]
    mix_scales = arguments["mix_scales"]
    mix_bases = arguments["mix_bases"]
    rmsnorm_weight = arguments["rmsnorm_weight"]
    if x.ndim != 2 or min(x.shape) <= 0:
        raise ValueError("x requires positive [T, H] dimensions")
    t, h = x.shape
    if h not in HIDDEN_SIZES:
        raise ValueError("H must be a multiple of %d from %d to %d, got %d" % (HIDDEN_STEP, HIDDEN_MIN, HIDDEN_MAX, h))
    if t > MAX_TOKENS:
        raise ValueError("T must be at most %d in this version, got %d" % (MAX_TOKENS, t))
    for tensor, name, shape in (
        (residual, "residual", (t, STREAMS, h)),
        (previous_mix, "previous_mix", (t, STREAMS)),
        (post_mix, "post_mix", (t, STREAMS, 1)),
        (comb_res_mix, "comb_res_mix", (t, STREAMS, STREAMS)),
        (fn, "fn", (MF, STREAMS * h)),
        (mix_scales, "mix_scales", (3,)),
        (mix_bases, "mix_bases", (MF,)),
        (rmsnorm_weight, "rmsnorm_weight", (h,)),
    ):
        if tuple(tensor.shape) != shape:
            raise ValueError("%s requires shape %s" % (name, shape))
    for tensor, name, dtype in (
        (x, "x", "bfloat16"),
        (residual, "residual", "bfloat16"),
        (previous_mix, "previous_mix", "float32"),
        (post_mix, "post_mix", "float32"),
        (comb_res_mix, "comb_res_mix", "float32"),
        (fn, "fn", "float32"),
        (mix_scales, "mix_scales", "float32"),
        (mix_bases, "mix_bases", "float32"),
        (rmsnorm_weight, "rmsnorm_weight", "bfloat16"),
    ):
        if str(tensor.dtype).removeprefix("torch.") != dtype:
            raise ValueError("%s requires %s dtype" % (name, dtype))
    if layouts is not None and any(value != "ND" for value in layouts.values()):
        raise ValueError("mega_mhc_deep_gemm requires contiguous ND tensors")
    outputs = (
        OutputSpec((t, STREAMS, h), "bfloat16", x.device),
        OutputSpec((t, STREAMS, 1), "float32", x.device),
        OutputSpec((t, STREAMS, STREAMS), "float32", x.device),
        OutputSpec((t, h), "bfloat16", x.device),
        OutputSpec((t, STREAMS), "float32", x.device),
    )
    attributes = {
        native: arguments[name]
        for name, native in zip(PUBLIC_ATTRIBUTE_NAMES, NATIVE_ATTRIBUTE_NAMES)
    }
    return Invocation(
        tuple(arguments[name] for name in PUBLIC_INPUT_NAMES),
        outputs,
        attributes,
        InferenceSpec(compute_dtype="float32", accumulator_dtype="float32"),
    )


def validate_values(arguments):
    iters = arguments["sinkhorn_iters"]
    if type(iters) is not int or iters < 1:
        raise ValueError("sinkhorn_iters must be an integer >= 1")
    for name in ("rmsnorm_eps", "hc_norm_eps", "hc_pre_eps", "sinkhorn_eps"):
        value = arguments[name]
        if type(value) not in (int, float) or not value > 0:
            raise ValueError(name + " must be > 0")
    scale = arguments["hc_post_scale"]
    if type(scale) not in (int, float) or not _finite(scale):
        raise ValueError("hc_post_scale must be a finite number")


def _finite(value):
    return value == value and value not in (float("inf"), float("-inf"))


OPERATOR = OperatorDefinition(
    name="mega_mhc_deep_gemm",
    domain="mhc",
    op=OP,
    schema=(
        "(Tensor x, Tensor residual, Tensor previous_mix, Tensor post_mix, "
        "Tensor comb_res_mix, Tensor fn, Tensor mix_scales, Tensor mix_bases, "
        "Tensor rmsnorm_weight, *, int sinkhorn_iters=20, float rmsnorm_eps=7e-6, "
        "float hc_norm_eps=2e-5, float hc_pre_eps=3e-4, float hc_post_scale=1.25, "
        "float sinkhorn_eps=2e-6) -> (Tensor, Tensor, Tensor, Tensor, Tensor)"
    ),
    output_names=("new_residual", "new_post_mix", "new_comb_res_mix", "y",
                  "new_previous_mix"),
    infer=infer,
    validate_values=validate_values,
    tensor_shapes=(
        ("T", "H"), ("T", "R", "H"), ("T", "R"), ("T", "R", "ONE"),
        ("T", "R", "R"), ("MF", "C"), ("THREE",), ("MF",), ("H",),
        ("T", "R", "H"), ("T", "R", "ONE"), ("T", "R", "R"), ("T", "H"),
        ("T", "R"),
    ),
    description=(
        "Mix four residual streams, update the pre/post/combination mix "
        "coefficients (sigmoid + 4x4 Sinkhorn) and normalize the result with a "
        "24x4H FP32 projection. The hidden size is a multiple of 512 from 2048 to 7168."
    ),
)
