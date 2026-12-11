"""Reviewed mHC (DeepGEMM) capability and Ascend950 package target."""

from flashinfer.runtime import CapabilityCase, CapabilitySpec
from tests.inventory import ReviewedKernel, shape_ranges

OP = "mhc.mega_mhc_deep_gemm"
# Nine inputs followed by the five outputs.
DTYPE_SIGNATURE = (
    "bfloat16", "bfloat16", "float32", "float32", "float32", "float32",
    "float32", "float32", "bfloat16",
    "bfloat16", "float32", "float32", "bfloat16", "float32",
)
# The shapes of the fourteen tensors, in the same order, and the bounds of their dimensions
AXES = (
    ("T", "H"), ("T", "R", "H"), ("T", "R"), ("T", "R", "ONE"), ("T", "R", "R"), ("MF", "C"),
    ("THREE",), ("MF",), ("H",),
    ("T", "R", "H"), ("T", "R", "ONE"), ("T", "R", "R"), ("T", "H"), ("T", "R"),
)
BOUNDS = {
    "T": (1, 8192),
    # The hidden size is a multiple of 512 within these bounds; C is four times the hidden size
    "H": (2048, 7168),
    "R": (4, 4),
    "ONE": (1, 1),
    "MF": (24, 24),
    "THREE": (3, 3),
    "C": (8192, 28672),
}

KERNELS = (
    ReviewedKernel(
        "ascendc/mhc/mega_mhc_deep_gemm/native/Ascend950",
        CapabilitySpec(
            op=OP,
            soc_models=("Ascend950",),
            dtypes=("bfloat16", "float32"),
            physical_layouts=("ND",),
            specializations=(("tensor_contract", ("supported",)),),
            shape_ranges=shape_ranges(AXES, BOUNDS),
            cases=(
                CapabilityCase(
                    name="mhc_mega_mhc_deep_gemm",
                    dtype_signatures=(DTYPE_SIGNATURE,),
                    compute_dtypes=("float32",),
                    accumulator_dtypes=("float32",),
                ),
            ),
        ),
        backend="ascendc",
        native_recipe=("mega_mhc_deep_gemm", "native"),
    ),
)
