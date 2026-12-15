"""mHC operators: the residual mix, the mix-coefficient update and the normalization projection.

``mega_mhc_deep_gemm`` is the entry of the operator; its kernel is compiled at run time by default and
the operator package is the fallback (see ``flashinfer/operators/mhc/mega_mhc_deep_gemm/operator.py``).
"""

from flashinfer.operators.mhc.mega_mhc_deep_gemm.operator import mega_mhc_deep_gemm

__all__ = ["mega_mhc_deep_gemm"]

# Definitions and implementation choices are collected by the framework.
from flashinfer.operators.catalog import install_exports as _install_operator_exports  # noqa: E402
_install_operator_exports(globals(), domain='mhc')
