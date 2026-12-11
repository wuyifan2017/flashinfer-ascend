"""Device accuracy of the mHC kernel of DeepGEMM against the CPU reference, and a static check of
its variant table."""

import re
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
