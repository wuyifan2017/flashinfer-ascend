/*!
 * \file mega_mhc_deep_gemm_tiling_key.h
 * \brief TilingKey template argument of mHC (DeepGEMM) for arch35
 *
 * The key is the index of one compiled kernel variant in the table
 * op_host/arch35/mega_mhc_deep_gemm_variants.h. The entry of the kernel is the template
 * fi_mega_mhc_deep_gemm<variant>; the host tiling selects the index with
 * ASCENDC_TPL_SEL_PARAM. Do not use the TILING_KEY_IS macros: the entry dispatches with
 * if constexpr on the template argument. The argument is declared as a range of ten bits, which
 * the table of the variants has to fit in.
 */

#ifndef __MEGA_MHC_DEEP_GEMM_TILING_KEY_H__
#define __MEGA_MHC_DEEP_GEMM_TILING_KEY_H__

#include "ascendc/host_api/tiling/template_argument.h"
#include "arch35/mega_mhc_deep_gemm_variants.h"

// CANN names the widths of one, two, four and eight bits; the key needs ten for the table
#ifndef ASCENDC_TPL_10_BW
#define ASCENDC_TPL_10_BW 10
#endif

// The number of values that the ten bits of the tiling key can hold
#define MEGA_MHC_DEEP_GEMM_VARIANT_MAX 1023U

// A regenerated table with more variants makes this fail until the key has grown with it.
static_assert(mega_mhc_deep_gemm::kNumKernelVariants <= MEGA_MHC_DEEP_GEMM_VARIANT_MAX + 1U,
              "the table of the kernel variants exceeds the range of the tiling key");

ASCENDC_TPL_ARGS_DECL(FiMegaMhcDeepGemm,
    ASCENDC_TPL_UINT_DECL(Variant, ASCENDC_TPL_10_BW, ASCENDC_TPL_UI_RANGE, 1, 0, 1023)
);

ASCENDC_TPL_SEL(
    ASCENDC_TPL_ARGS_SEL(
        ASCENDC_TPL_UINT_SEL(Variant, ASCENDC_TPL_UI_RANGE, 1, 0, 1023)
    ),
);

#endif // __MEGA_MHC_DEEP_GEMM_TILING_KEY_H__
