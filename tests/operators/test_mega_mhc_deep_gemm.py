"""Device accuracy of the mHC kernel of DeepGEMM against the CPU reference, and a static check of
its variant table."""

import re
import warnings
from pathlib import Path

import pytest

import flashinfer
from flashinfer.operators.mhc.mega_mhc_deep_gemm import cases

OPERATOR_DIR = Path(__file__).resolve().parents[2] / "csrc/kernels/mhc/mega_mhc_deep_gemm"


def _body(text, pattern):
    """The text matched by a group of the pattern, without comments. Lines continued with a
    backslash are joined first, so that a macro written over several lines is matched too."""
    joined = text.replace("\\\n", " ")
    match = re.search(pattern, joined, re.S)
    assert match, pattern
    return re.sub(r"//[^\n]*", "", match.group(1))


def _number(text):
    return int(text.strip().rstrip("uU"), 0)


def test_variant_table_and_tiling_key_agree():
    """The compiled variants fit in the tiling key, and the token counts of every Cube core count
    and hidden size map onto the variants of that core count and hidden size."""
    variants = (OPERATOR_DIR / "op_host/arch35/mega_mhc_deep_gemm_variants.h").read_text(encoding="utf-8")
    key = (OPERATOR_DIR / "op_kernel/arch35/mega_mhc_deep_gemm_tiling_key.h").read_text(encoding="utf-8")
    core_counts = [_number(item) for item in
                  _body(variants, r"\bkAicCoresList\[\]\s*=\s*\{(.*?)\};").split(",")]
    hidden_sizes = [_number(item) for item in
                    _body(variants, r"\bkHiddenSizes\[\]\s*=\s*\{(.*?)\};").split(",")]
    table = _body(variants, r"\bkKernelVariants\[\]\s*=\s*\{(.*?)\};")
    ranges = _body(variants, r"\bkTokenRanges\[\]\s*=\s*\{(.*?)\};")
    offsets = [_number(item) for item in
               _body(variants, r"\bkTokenRangeOffsets\[\]\s*=\s*\{(.*?)\};").split(",")]
    entries = re.findall(r"\{([^{}]*)\}", table)
    assert core_counts == [28, 32, 36]
    assert hidden_sizes == list(range(2048, 7168 + 1, 512))
    assert len(entries) == 935
    assert len(offsets) == len(core_counts) * len(hidden_sizes) + 1
    # The tiling key is a ten-bit range, which the table has to fit in
    assert "ASCENDC_TPL_10_BW" in key and "ASCENDC_TPL_UI_RANGE, 1, 0, 1023" in key
    assert len(entries) <= 1024

    groups = [(cores, hidden) for cores in core_counts for hidden in hidden_sizes]
    covered = {group: [] for group in groups}
    used = set()
    runs = re.findall(r"\{([^{}]*)\}", ranges)
    assert len(runs) == offsets[-1]
    for run in runs:
        cores, hidden, first, last, variant = (_number(item) for item in run.split(","))
        assert (cores, hidden) in covered and first <= last and variant < len(entries), run
        # A run points to a variant of its own Cube core count and hidden size
        assert (_number(entries[variant].split(",")[0]), _number(entries[variant].split(",")[1])) == (cores, hidden)
        covered[(cores, hidden)].append((first, last))
        used.add(variant)
    for group, runs_of_group in covered.items():
        token_counts = [token for first, last in runs_of_group for token in range(first, last + 1)]
        assert token_counts == list(range(1, 8192 + 1)), group
    assert used == set(range(len(entries)))

    # The Cube cores of one K split follow the rule of the kernel source: two below 97 tokens on
    # 28 cores, otherwise four; nine on 36 cores
    for run in runs:
        cores, hidden, first, last, variant = (_number(item) for item in run.split(","))
        lanes = _number(entries[variant].split(",")[2])
        assert lanes == (9 if cores == 36 else (2 if cores == 28 and first <= 96 else 4)), run

    # The x loads allocate in the L2 cache up to 384 tokens, for every Cube core count and hidden
    # size: the rule of the plan
    for run in runs:
        first, last, variant = (_number(item) for item in run.split(",")[2:5])
        assert _number(entries[variant].split(",")[11]) == (0 if last <= 384 else 4), run


@pytest.mark.parametrize("configuration", cases.CASE_PARAMETERS,
                         ids=lambda item: "%d_tokens_%d_hidden" % (item["t"], item["h"]))
@pytest.mark.real_compile
@pytest.mark.requires_soc("Ascend950")
@pytest.mark.usefixtures("aot_runtime")
def test_accuracy(npu_runtime, configuration):
    torch, torch_npu = npu_runtime
    args, options, expected = cases.sample(torch, torch_npu, **configuration)
    actual = flashinfer.mega_mhc_deep_gemm(*args, **options)
    for output, reference, (atol, rtol) in zip(actual, expected, cases.TOLERANCES):
        torch.testing.assert_close(output.float().cpu().double(), reference.double(), atol=atol,
                                   rtol=rtol)


@pytest.mark.real_compile
@pytest.mark.requires_soc("Ascend950")
@pytest.mark.usefixtures("aot_runtime")
def test_sinkhorn_iterations_are_an_attribute(npu_runtime):
    """The number of Sinkhorn iterations is passed through to the kernel."""
    torch, torch_npu = npu_runtime
    args, _, expected = cases.sample(torch, torch_npu, t=33, h=5120, sinkhorn_iters=20)
    fewer = flashinfer.mega_mhc_deep_gemm(*args, sinkhorn_iters=3)
    _, _, expected_fewer = cases.sample(torch, torch_npu, t=33, h=5120, sinkhorn_iters=3)
    for index, (atol, rtol) in enumerate(cases.TOLERANCES):
        torch.testing.assert_close(fewer[index].float().cpu().double(), expected_fewer[index].double(),
                                   atol=atol, rtol=rtol)
    # The other outputs do not depend on the number of iterations; two launches do not have to
    # agree bit for bit, because single elements of the BF16 outputs were seen to differ by one
    # step between launches.
    for index in (0, 1, 3, 4):
        torch.testing.assert_close(fewer[index].float().cpu(), expected[index].float().cpu(),
                                   atol=0.02, rtol=0.01)
    assert not torch.equal(expected_fewer[2], expected[2])


def _cpu_inputs(torch, tokens, hidden):
    generator = torch.Generator().manual_seed(20261208 + tokens + hidden)
    return (
        torch.randn((tokens, hidden), generator=generator).to(torch.bfloat16),
        torch.randn((tokens, 4, hidden), generator=generator).to(torch.bfloat16),
        torch.rand((tokens, 4), generator=generator),
        torch.rand((tokens, 4, 1), generator=generator),
        torch.rand((tokens, 4, 4), generator=generator),
        torch.rand((24, 4 * hidden), generator=generator),
        torch.rand((3,), generator=generator),
        torch.rand((24,), generator=generator),
        torch.randn((hidden,), generator=generator).to(torch.bfloat16),
    )


@pytest.mark.parametrize("tokens, hidden, message", [
    (8193, 5120, "at most 8192"),
    (9000, 5120, "at most 8192"),
    (96, 1536, "H must be a multiple of 512 from 2048 to 7168"),
    (96, 7680, "H must be a multiple of 512 from 2048 to 7168"),
    (96, 5248, "H must be a multiple of 512 from 2048 to 7168"),
    (96, 1088, "H must be a multiple of 512 from 2048 to 7168"),
])
@pytest.mark.requires_soc("Ascend950")
def test_shapes_outside_the_range_are_rejected(npu_runtime, tokens, hidden, message):
    """Shapes that were not compiled raise before the kernel runs. The check is part of the
    operator, so the operator package is not needed here."""
    torch, torch_npu = npu_runtime
    args = tuple(tensor.npu() for tensor in _cpu_inputs(torch, tokens, hidden))
    with pytest.raises(ValueError, match=message):
        flashinfer.mega_mhc_deep_gemm(*args)
    torch.npu.synchronize()


@pytest.mark.requires_soc("Ascend950")
def test_wrong_dtype_and_shape_are_rejected(npu_runtime):
    torch, torch_npu = npu_runtime
    args = [tensor.npu() for tensor in _cpu_inputs(torch, 33, 5120)]
    args[0] = args[0].float()
    with pytest.raises(ValueError, match="x requires bfloat16 dtype"):
        flashinfer.mega_mhc_deep_gemm(*args)
    args = [tensor.npu() for tensor in _cpu_inputs(torch, 33, 5120)]
    args[1] = args[1][:, :3]
    with pytest.raises(ValueError, match="residual requires shape"):
        flashinfer.mega_mhc_deep_gemm(*args)
    torch.npu.synchronize()

OUTPUT_NAMES = ("new_residual", "new_post_mix", "new_comb_res_mix", "y", "new_previous_mix", "y_fp8",
                "y_sf")


def same_bytes(one, other):
    """Bitwise equality; torch_npu cannot compare FP8 tensors, so they are viewed as bytes."""
    import torch

    if one.dtype == torch.float8_e4m3fn:
        one, other = one.view(torch.uint8), other.view(torch.uint8)
    return torch.equal(one, other)


@pytest.mark.real_compile
@pytest.mark.requires_soc("Ascend950")
@pytest.mark.parametrize("tokens, hidden", ((33, 5120), (96, 7168), (700, 2560), (1536, 6656), (2048, 5120)))
def test_kernel_compiled_at_run_time_matches_the_operator_package(
    npu_runtime, aot_runtime, monkeypatch, tokens, hidden
):
    """The default path compiles the kernel for the shape; its outputs are those of the package.

    The shapes cover the two-lane grouping of small batches and the eight-lane grouping of the hidden
    sizes that are not multiples of 1024. The test is skipped on a machine without the tool chain.
    """
    from flashinfer.ascendc.mhc.mega_mhc_deep_gemm import shape_jit

    torch, torch_npu = npu_runtime
    args, options, _ = cases.sample(torch, torch_npu, t=tokens, h=hidden)
    try:
        shape_jit._extension()
    except shape_jit.ShapeJitUnavailable as error:
        pytest.skip(str(error))
    # The Torch entries of the framework are registered on demand
    from flashinfer.aclnn._ops import ensure_registered

    ensure_registered()
    # The fixture has switched the run-time compiler off: this is the operator package
    package = flashinfer.mega_mhc_deep_gemm(*args, **options)
    monkeypatch.delenv("FLASHINFER_NPU_JIT_DISABLE")
    compiled = flashinfer.mega_mhc_deep_gemm(*args, **options)
    torch.npu.synchronize()
    via_torch = torch.ops.flashinfer.mega_mhc_deep_gemm(*args, **options)
    for name, one, other in zip(OUTPUT_NAMES, package, via_torch, strict=True):
        assert same_bytes(one, other), name + " through the Torch entry"
    for name, one, other in zip(OUTPUT_NAMES, package, compiled, strict=True):
        assert same_bytes(one, other), name
    # The out variant of the Torch entry writes into the tensors the caller gives it
    outputs = tuple(torch.empty_like(tensor) for tensor in package)
    out_args = dict(zip(OUTPUT_NAMES, outputs, strict=True))
    out_args["y_fp8_out"] = out_args.pop("y_fp8")
    torch.ops.flashinfer.mega_mhc_deep_gemm_out(*args, **options, **out_args, y_fp8=True)
    torch.npu.synchronize()
    for name, one, other in zip(OUTPUT_NAMES, package, outputs, strict=True):
        assert same_bytes(one, other), name


@pytest.mark.requires_soc("Ascend950")
def test_operator_package_is_used_when_the_tool_chain_is_missing(npu_runtime, aot_runtime, tmp_path, monkeypatch):
    """Without the tool chain of the run-time compiler the entry uses the package and says so once."""
    from flashinfer.ascendc.mhc.mega_mhc_deep_gemm import shape_jit
    from flashinfer.operators.mhc.mega_mhc_deep_gemm import operator

    torch, torch_npu = npu_runtime
    args, options, _ = cases.sample(torch, torch_npu, t=33, h=5120)
    # A CANN directory without the compiler: the tool chain is looked for again and found missing
    (tmp_path / "bin").mkdir()
    monkeypatch.setenv("ASCEND_HOME_PATH", str(tmp_path))
    monkeypatch.setattr(shape_jit, "_loaded_extension", None)
    monkeypatch.setattr(operator, "_warned_package", False)
    monkeypatch.delenv("FLASHINFER_NPU_JIT_DISABLE")
    with pytest.warns(RuntimeWarning, match="mega_mhc_deep_gemm uses the operator package"):
        first = flashinfer.mega_mhc_deep_gemm(*args, **options)
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        second = flashinfer.mega_mhc_deep_gemm(*args, **options)  # reported once
    torch.npu.synchronize()
    assert all(same_bytes(a, b) for a, b in zip(first, second))


@pytest.mark.requires_soc("Ascend950")
def test_rmsnorm_scale_is_an_attribute(npu_runtime):
    """The scale reaches the kernel: with another value y changes accordingly and nothing else does."""
    import flashinfer

    torch, torch_npu = npu_runtime
    args, options, _ = cases.sample(torch, torch_npu, t=33, h=5120)
    _, _, expected_twice = cases.sample(torch, torch_npu, t=33, h=5120, rmsnorm_scale=2.0)
    once = flashinfer.mega_mhc_deep_gemm(*args, **options)
    scaled = flashinfer.mega_mhc_deep_gemm(*args, **dict(options, rmsnorm_scale=2.0))
    torch.npu.synchronize()
    atol, rtol = cases.TOLERANCES[3]
    torch.testing.assert_close(scaled[3].float().cpu().double(), expected_twice[3].double(), atol=atol, rtol=rtol)
    for index in (0, 1, 2, 4):
        assert same_bytes(once[index], scaled[index]), OUTPUT_NAMES[index]
    ratio = scaled[3].float() / once[3].float()
    assert float(ratio.min()) > 1.9 and float(ratio.max()) < 2.1


@pytest.mark.requires_soc("Ascend950")
@pytest.mark.parametrize("tokens, hidden, y_sf_layout",
                         ((33, 5120, "row"), (33, 5120, "col"), (96, 7168, "row"), (2, 4096, "col")))
def test_fp8_output_and_scale_factors(npu_runtime, tokens, hidden, y_sf_layout):
    """y_fp8 is the FP8 quantization of y per 32 elements and y_sf holds its scale exponents: both are
    exactly the quantization of the device's own y, and they follow the reference."""
    import flashinfer
    from flashinfer.ascendc.mhc.mega_mhc_deep_gemm import shape_jit

    torch, torch_npu = npu_runtime
    if y_sf_layout == "col":
        # The operator package does not have the column-major layout; it is compiled at run time
        try:
            shape_jit._extension()
        except shape_jit.ShapeJitUnavailable as error:
            pytest.skip(str(error))
    args, options, expected = cases.sample(torch, torch_npu, t=tokens, h=hidden, y_sf_layout=y_sf_layout)
    outputs = flashinfer.mega_mhc_deep_gemm(*args, **options)
    torch.npu.synchronize()
    assert outputs[5].dtype == torch.float8_e4m3fn and outputs[6].dtype == torch.int16
    assert tuple(outputs[5].shape) == (tokens, hidden)
    assert tuple(outputs[6].shape) == (tokens, hidden // 64)
    if y_sf_layout == "col":
        assert outputs[6].stride() == (1, (tokens + 3) // 4 * 4)
    else:
        assert outputs[6].is_contiguous()
    y_fp8, y_sf = cases.quantize_fp8(torch, outputs[3].cpu(), y_sf_layout)
    assert torch.equal(outputs[5].cpu().view(torch.uint8), y_fp8.view(torch.uint8)), "y_fp8"
    assert torch.equal(outputs[6].cpu(), y_sf), "y_sf"
    # Against the reference, which quantizes its own y: the exponents agree within one step
    difference = (outputs[6].cpu().int() - expected[6].int()).abs()
    assert float(difference.max()) <= 1


@pytest.mark.requires_soc("Ascend950")
def test_fp8_only_skips_the_final_store_of_y(npu_runtime):
    """With y_bf16=False the kernel skips its final store of y; the other six outputs are those of the
    call that stores y. The main loop still writes the mixed new residual into y, the buffer from which
    the final normalization reads, so y does not hold the output afterwards."""
    import flashinfer

    torch, torch_npu = npu_runtime
    args, options, _ = cases.sample(torch, torch_npu, t=33, h=5120)
    stored = flashinfer.mega_mhc_deep_gemm(*args, **options)
    torch.npu.synchronize()
    outputs = [torch.empty_like(tensor) for tensor in stored]
    from flashinfer.aclnn._ops import ensure_registered

    ensure_registered()
    torch.ops.flashinfer.mega_mhc_deep_gemm_out(*args, *outputs, **dict(options, y_bf16=False))
    torch.npu.synchronize()
    assert same_bytes(outputs[5], stored[5]) and same_bytes(outputs[6], stored[6])
    for index in (0, 1, 2, 4):
        assert same_bytes(outputs[index], stored[index]), OUTPUT_NAMES[index]
    assert not same_bytes(outputs[3], stored[3]), "y holds the normalized output"


@pytest.mark.requires_soc("Ascend950")
def test_fp8_only_needs_the_kernel_compiled_at_run_time(npu_runtime, aot_runtime):
    """The operator package always stores y: asking it for y_bf16=False is refused."""
    import flashinfer

    torch, torch_npu = npu_runtime
    args, options, _ = cases.sample(torch, torch_npu, t=4, h=5120)
    # The fixture has switched the run-time compiler off: only the package would remain
    with pytest.raises(ValueError, match="always stores y as BF16"):
        flashinfer.mega_mhc_deep_gemm(*args, **dict(options, y_bf16=False))


@pytest.mark.requires_soc("Ascend950")
def test_wrong_scale_factor_layout_is_rejected(npu_runtime):
    import flashinfer

    torch, torch_npu = npu_runtime
    args, options, _ = cases.sample(torch, torch_npu, t=4, h=5120)
    with pytest.raises(ValueError, match="y_sf_layout must be one of"):
        flashinfer.mega_mhc_deep_gemm(*args, **dict(options, y_sf_layout="diagonal"))
    with pytest.raises(ValueError, match="rmsnorm_scale must be a finite number"):
        flashinfer.mega_mhc_deep_gemm(*args, **dict(options, rmsnorm_scale=float("nan")))
    with pytest.raises(ValueError, match="y_bf16 must be True or False"):
        flashinfer.mega_mhc_deep_gemm(*args, **dict(options, y_bf16=1))


@pytest.mark.requires_soc("Ascend950")
@pytest.mark.parametrize("dynamic", (False, True))
def test_public_entry_under_torch_compile(npu_runtime, monkeypatch, dynamic):
    """A Torch compiler cannot trace the kernel compiled at run time. While it traces, the entry gives it
    the Torch registration of the operator instead; the compiled graph returns what the eager call returns."""

    torch, torch_npu = npu_runtime
    monkeypatch.delenv("FLASHINFER_NPU_JIT_DISABLE", raising=False)
    args, options, _ = cases.sample(torch, torch_npu, t=192, h=5120)
    eager = flashinfer.mega_mhc_deep_gemm(*args, **options)
    torch.npu.synchronize()
    outputs = torch.compile(lambda *inputs: flashinfer.mega_mhc_deep_gemm(*inputs), backend="eager",
                            fullgraph=True, dynamic=dynamic)(*args)
    torch.npu.synchronize()
    for name, one, other in zip(OUTPUT_NAMES, outputs, eager):
        assert same_bytes(one, other), name


@pytest.mark.requires_soc("Ascend950")
def test_fp8_output_can_be_turned_off(npu_runtime):
    """With y_fp8=False the kernel skips the quantization: the first five outputs are those of the call
    that stores the FP8 output, and the returned y_fp8 and y_sf are not written."""
    import flashinfer

    torch, torch_npu = npu_runtime
    args, options, _ = cases.sample(torch, torch_npu, t=33, h=5120)
    stored = flashinfer.mega_mhc_deep_gemm(*args, **options)
    torch.npu.synchronize()
    outputs = [torch.empty_like(tensor) for tensor in stored]
    # Patterns that no FP8 value of the outputs and no scale exponent produce
    outputs[5] = torch.full((33, 5120), 255, dtype=torch.uint8, device="npu:0").view(torch.float8_e4m3fn)
    outputs[6] = torch.full((33, 80), -12345, dtype=torch.int16, device="npu:0")
    flashinfer.mega_mhc_deep_gemm(*args, **dict(options, y_fp8=False), out=tuple(outputs))
    torch.npu.synchronize()
    for index in range(5):
        assert same_bytes(outputs[index], stored[index]), OUTPUT_NAMES[index]
    assert bool((outputs[5].view(torch.uint8) == 255).all()) and bool((outputs[6] == -12345).all())


@pytest.mark.requires_soc("Ascend950")
def test_switches_for_the_outputs_of_y_are_checked(npu_runtime):
    """y_fp8 has to be a bool, and y_bf16 and y_fp8 cannot both be False."""
    import flashinfer

    torch, torch_npu = npu_runtime
    args, options, _ = cases.sample(torch, torch_npu, t=4, h=5120)
    with pytest.raises(ValueError, match="y_fp8 must be True or False"):
        flashinfer.mega_mhc_deep_gemm(*args, **dict(options, y_fp8=1))
    with pytest.raises(ValueError, match="y_bf16 and y_fp8 cannot both be False"):
        flashinfer.mega_mhc_deep_gemm(*args, **dict(options, y_bf16=False, y_fp8=False))


@pytest.mark.requires_soc("Ascend950")
def test_turning_off_the_fp8_output_needs_the_kernel_compiled_at_run_time(npu_runtime, aot_runtime):
    """The operator package always stores the FP8 output: asking it for y_fp8=False is refused."""
    import flashinfer

    torch, torch_npu = npu_runtime
    args, options, _ = cases.sample(torch, torch_npu, t=4, h=5120)
    # The fixture has switched the run-time compiler off: only the package would remain
    with pytest.raises(ValueError, match="always stores y as BF16 and as FP8"):
        flashinfer.mega_mhc_deep_gemm(*args, **dict(options, y_fp8=False))
