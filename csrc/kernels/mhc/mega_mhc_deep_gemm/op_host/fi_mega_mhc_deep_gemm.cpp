/*!
 * \file fi_mega_mhc_deep_gemm.cpp
 * \brief OpDef, tiling and shape inference of FiMegaMhcDeepGemm in one host translation unit.
 *
 * 9 inputs, 5 outputs and 6 attributes. The attributes are the constants of the layer in the
 * model; their defaults are the values of the test of DeepGEMM-Ascend for this kernel.
 * Input order and dtypes here are the ACLNN ABI that NativeBinding declares; the generated
 * adapter rejects any drift between the two.
 * x/residual/rmsnorm_weight and new_residual/y are BF16, the other tensors are FP32.
 * The compute unit is injected by the FlashInfer build through FI_COMPUTE_UNIT.
 */

#include "fi_host_checks.h"
#include "arch35/mega_mhc_deep_gemm_tiling.cpp"
#include "mega_mhc_deep_gemm_infershape.cpp"
#include "register/op_def_registry.h"

#define FI_STRING_INNER(value) #value
#define FI_STRING(value) FI_STRING_INNER(value)
#define FI_REGISTER_OP(op) OP_ADD(op)

namespace ops {
class FI_PACKAGE_OP_TYPE : public OpDef {
public:
    explicit FI_PACKAGE_OP_TYPE(const char *name) : OpDef(name)
    {
        // x: [tokens, hidden]; residual: [tokens, 4, hidden]; the three mix tensors hold the
        // coefficients of the tokens; fn, mix_scales and mix_bases are the weights of the layer;
        // rmsnorm_weight: [hidden]. The outputs have the shapes of residual, post_mix,
        // comb_res_mix, x and previous_mix.
        this->Input("x")
            .ParamType(REQUIRED)
            .DataType({ge::DT_BF16})
            .Format({ge::FORMAT_ND})
            .UnknownShapeFormat({ge::FORMAT_ND});
        this->Input("residual")
            .ParamType(REQUIRED)
            .DataType({ge::DT_BF16})
            .Format({ge::FORMAT_ND})
            .UnknownShapeFormat({ge::FORMAT_ND});
        this->Input("previous_mix")
            .ParamType(REQUIRED)
            .DataType({ge::DT_FLOAT})
            .Format({ge::FORMAT_ND})
            .UnknownShapeFormat({ge::FORMAT_ND});
        this->Input("post_mix")
            .ParamType(REQUIRED)
            .DataType({ge::DT_FLOAT})
            .Format({ge::FORMAT_ND})
            .UnknownShapeFormat({ge::FORMAT_ND});
        this->Input("comb_res_mix")
            .ParamType(REQUIRED)
            .DataType({ge::DT_FLOAT})
            .Format({ge::FORMAT_ND})
            .UnknownShapeFormat({ge::FORMAT_ND});
        this->Input("fn")
            .ParamType(REQUIRED)
            .DataType({ge::DT_FLOAT})
            .Format({ge::FORMAT_ND})
            .UnknownShapeFormat({ge::FORMAT_ND});
        this->Input("mix_scales")
            .ParamType(REQUIRED)
            .DataType({ge::DT_FLOAT})
            .Format({ge::FORMAT_ND})
            .UnknownShapeFormat({ge::FORMAT_ND});
        this->Input("mix_bases")
            .ParamType(REQUIRED)
            .DataType({ge::DT_FLOAT})
            .Format({ge::FORMAT_ND})
            .UnknownShapeFormat({ge::FORMAT_ND});
        this->Input("rmsnorm_weight")
            .ParamType(REQUIRED)
            .DataType({ge::DT_BF16})
            .Format({ge::FORMAT_ND})
            .UnknownShapeFormat({ge::FORMAT_ND});
        this->Output("new_residual")
            .ParamType(REQUIRED)
            .DataType({ge::DT_BF16})
            .Format({ge::FORMAT_ND})
            .UnknownShapeFormat({ge::FORMAT_ND});
        this->Output("new_post_mix")
            .ParamType(REQUIRED)
            .DataType({ge::DT_FLOAT})
            .Format({ge::FORMAT_ND})
            .UnknownShapeFormat({ge::FORMAT_ND});
        this->Output("new_comb_res_mix")
            .ParamType(REQUIRED)
            .DataType({ge::DT_FLOAT})
            .Format({ge::FORMAT_ND})
            .UnknownShapeFormat({ge::FORMAT_ND});
        this->Output("y")
            .ParamType(REQUIRED)
            .DataType({ge::DT_BF16})
            .Format({ge::FORMAT_ND})
            .UnknownShapeFormat({ge::FORMAT_ND});
        this->Output("new_previous_mix")
            .ParamType(REQUIRED)
            .DataType({ge::DT_FLOAT})
            .Format({ge::FORMAT_ND})
            .UnknownShapeFormat({ge::FORMAT_ND});

        // The constants of the layer, in the order in which the tiling reads them
        this->Attr("sinkhornIters").AttrType(OPTIONAL).Int(20);
        this->Attr("rmsnormEps").AttrType(OPTIONAL).Float(7e-6f);
        this->Attr("hcNormEps").AttrType(OPTIONAL).Float(2e-5f);
        this->Attr("hcPreEps").AttrType(OPTIONAL).Float(3e-4f);
        this->Attr("hcPostScale").AttrType(OPTIONAL).Float(1.25f);
        this->Attr("sinkhornEps").AttrType(OPTIONAL).Float(2e-6f);

        SetInferShape(InferShape4MegaMhcDeepGemm).SetInferDataType(InferDataType4MegaMhcDeepGemm);

        OpAICoreConfig aicoreConfig;
        // The kernel variants are compiled for fixed hidden sizes, so only static shapes are
        // accepted; the shape inference rejects unknown dimensions and the tiling checks the rest.
        aicoreConfig.DynamicCompileStaticFlag(false)
            .DynamicFormatFlag(false)
            .DynamicRankSupportFlag(false)
            .DynamicShapeSupportFlag(false)
            .NeedCheckSupportFlag(false)
            .PrecisionReduceFlag(true)
            .ExtendCfgInfo("prebuildPattern.value", "Opaque")
            .ExtendCfgInfo("coreType.value", "AiCore")
            .ExtendCfgInfo("aclnnSupport.value", "aclnn_only")
            .ExtendCfgInfo("jitCompile.flag", "false");
        AICore().AddConfig(FI_STRING(FI_COMPUTE_UNIT), aicoreConfig);
    }
};
FI_REGISTER_OP(FI_PACKAGE_OP_TYPE);
} // namespace ops
