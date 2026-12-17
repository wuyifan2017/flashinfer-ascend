/*!
 * \file mega_mhc_deep_gemm.cpp
 * \brief Kernel entry of mHC (DeepGEMM) for arch35 (Ascend950 with 28, 32 or 36 Cube cores)
 *
 * The computation is the mega_mhc kernel of DeepGEMM-Ascend, kept under op_kernel/deep_gemm/.
 * It is compiled in the variants listed in op_host/arch35/mega_mhc_deep_gemm_variants.h, one
 * tiling key per variant, and the host tiling selects the variant for a call.
 *
 * The entry receives the tensors in the order of the operator definition
 * (op_host/fi_mega_mhc_deep_gemm.cpp), collects them into the argument structure of the
 * kernel together with the scalars of the tiling data, and calls the kernel.
 * x, residual, rmsnorm_weight, new_residual and y are BF16; the other tensors are FP32.
 * Ascend910B and Ascend910C are not supported by this entry: the kernel is written for the
 * mixed Cube/Vector cores of Ascend950.
 */

// The kernel itself uses only the C API of AscendC (through the headers of DeepGEMM). The
// wrapper that the op-package build generates around the entry uses the classes of the
// high-level interface, so its header has to be included here.
#include "kernel_operator.h"

#define DG_AOT_KERNEL 1
#include "arch35/mega_mhc_deep_gemm_tiling_key.h"
#include "arch35/mega_mhc_deep_gemm_tiling_data.h"
#include "deep_gemm/mega_mhc.hpp"

using namespace optiling;

namespace mega_mhc_deep_gemm {
namespace layout = deep_gemm::layout::mega_mhc;

// Calls the kernel of one variant. The template arguments follow the declaration of
// mega_mhc_kernel; the ones that are the same for every variant are written out here.
template <uint32_t kVariantId>
__aicore__ inline void RunVariant(const layout::KernelArgs& kernel_args)
{
    if constexpr (kVariantId < kNumKernelVariants) {
        constexpr KernelVariant variant = kKernelVariants[kVariantId];
        deep_gemm::mega_mhc::mega_mhc_kernel<
            variant.aic_cores, variant.lanes_per_split, layout::kNumRoutes * variant.hidden, variant.norm_block_h,
            variant.l1_coeff_stages,
            true,  // the scale factors of the FP8 output are row-major
            true,  // store y as BF16
            true,  // store y as FP8 with its scale factors
            variant.epilogue_block_m, variant.mix_on_tail_aivs, variant.block_m,
            false,  // Norm/Quant is not split over the AIVs of a block
            variant.full_m_blocks, variant.keep_last_chunks, variant.residual_l2_mode, variant.x_l2_mode>(kernel_args);
    }
}
}  // namespace mega_mhc_deep_gemm

template <uint32_t variant>
__global__ __aicore__ void fi_mega_mhc_deep_gemm(GM_ADDR x, GM_ADDR residual, GM_ADDR previous_mix, GM_ADDR post_mix,
                                                 GM_ADDR comb_res_mix, GM_ADDR fn, GM_ADDR mix_scales,
                                                 GM_ADDR mix_bases, GM_ADDR rmsnorm_weight, GM_ADDR new_residual,
                                                 GM_ADDR new_post_mix, GM_ADDR new_comb_res_mix, GM_ADDR y,
                                                 GM_ADDR new_previous_mix, GM_ADDR y_fp8, GM_ADDR y_sf,
                                                 GM_ADDR workspace, GM_ADDR tiling)
{
    REGISTER_TILING_DEFAULT(MegaMhcDeepGemmTilingData);
    GET_TILING_DATA(tilingData, tiling);
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_MIX_AIC_1_2);

    const uint32_t hidden = tilingData.hidden;
    const uint32_t routes = mega_mhc_deep_gemm::layout::kNumRoutes;
    const uint32_t mix_rows = mega_mhc_deep_gemm::layout::kNumHCOutputs;
    const auto address = [](GM_ADDR tensor) { return reinterpret_cast<uintptr_t>(tensor); };

    // The tensors are contiguous; a stride is the distance between two rows in elements. The scale
    // factors of y are row-major with the stride of a row. The workspace pointer of the entry
    // covers the CANN-owned system workspace first; the part of the kernel comes after it.
    mega_mhc_deep_gemm::layout::KernelArgs kernel_args{
        .gm_residual = {routes * hidden, address(residual)},
        .gm_fn = {routes * hidden, address(fn)},
        .workspace = reinterpret_cast<__gm__ float*>(AscendC::GetUserWorkspace(workspace)),
        .norm_args =
            {
                .shape_m = tilingData.tokens,
                .weight = {hidden, address(rmsnorm_weight)},
                .new_residual = {routes * hidden, address(new_residual)},
                .eps = tilingData.rmsnormEps,
                .scale = tilingData.rmsnormScale,
                .y_bf16 = {hidden, address(y)},
                .y_fp8 = {hidden, address(y_fp8)},
                .y_sf = {hidden / 64, address(y_sf)},
                .y_sf_stride = hidden / 64,
            },
        .gm_layer_input = {hidden, address(x)},
        .gm_shifted_prev_mix = {routes, address(previous_mix)},
        .gm_post_mix = {routes, address(post_mix)},
        .gm_comb_res_mix = {routes, address(comb_res_mix), routes * routes},
        .mix_args =
            {
                .scales = {3, address(mix_scales)},
                .bases = {mix_rows, address(mix_bases)},
                .new_prev_mix = {routes, address(new_previous_mix)},
                .new_post_mix = {routes, address(new_post_mix)},
                .new_comb_res_mix = {routes, address(new_comb_res_mix), routes * routes},
                .hc_norm_eps = tilingData.hcNormEps,
                .hc_pre_eps = tilingData.hcPreEps,
                .hc_post_scale = tilingData.hcPostScale,
                .sinkhorn_eps = tilingData.sinkhornEps,
                .num_sinkhorn_iters = tilingData.sinkhornIters,
            },
    };

    mega_mhc_deep_gemm::RunVariant<variant>(kernel_args);
}
