"""Launch the native ABI of mhc.mega_mhc_deep_gemm after selection.

The tensor order is the NativeBinding order: nine inputs followed by the five outputs. The
shared package adapter owns the device checks, the layout and contiguity checks and the ACLNN
call; the constants of the layer go through as ACLNN attributes.
"""

from flashinfer.jit.tensor_adapter import package_tensor_runner


def make_runner(module, spec, recipe):
    return package_tensor_runner(module, recipe, spec=spec)
