//! GPU compute kernel wrappers and pipeline registration.

pub mod attention;
pub mod elementwise;
pub mod matmul;
pub mod norm_rope;
pub mod recurrent;

use std::mem::size_of;

use crate::context::VulkanDevice;
use crate::error::VulkanError;
use crate::pipeline::PipelineRegistry;

macro_rules! spv {
    ($name:literal) => {
        include_bytes!(concat!(env!("OUT_DIR"), "/", $name, ".spv"))
    };
}

/// Computes a 2D dispatch grid `(gx, gy, 1)` so `gx` never exceeds 65535.
#[inline]
pub fn grid_2d(total_groups: u32) -> [u32; 3] {
    const MAX_X: u32 = 65535;
    if total_groups <= MAX_X {
        [total_groups.max(1), 1, 1]
    } else {
        let gy = total_groups.div_ceil(MAX_X);
        let gx = total_groups.div_ceil(gy);
        [gx, gy, 1]
    }
}

/// Registers every compute shader pipeline in `registry`.
pub fn register_all_ops(dev: &VulkanDevice, reg: &mut PipelineRegistry) -> Result<(), VulkanError> {
    let use_sg = dev.caps.subgroup_arithmetic && dev.caps.subgroup_size == 32;

    reg.register(
        dev,
        "quantize_act_q8",
        spv!("quantize_act_q8"),
        3,
        size_of::<matmul::QuantActParams>(),
    )?;
    reg.register(
        dev,
        "f32_gemv",
        spv!("f32_gemv"),
        3,
        size_of::<matmul::DenseGemvParams>(),
    )?;
    reg.register(
        dev,
        "bf16_matvec",
        spv!("bf16_matvec"),
        3,
        size_of::<matmul::DenseGemvParams>(),
    )?;
    reg.register(
        dev,
        "f16_matvec",
        spv!("f16_matvec"),
        3,
        size_of::<matmul::DenseGemvParams>(),
    )?;

    reg.register(
        dev,
        "q8_matvec",
        if use_sg {
            spv!("q8_matvec_sg")
        } else {
            spv!("q8_matvec")
        },
        4,
        size_of::<matmul::Q8Q4GemvParams>(),
    )?;
    reg.register(
        dev,
        "q4_matvec",
        if use_sg {
            spv!("q4_matvec_sg")
        } else {
            spv!("q4_matvec")
        },
        4,
        size_of::<matmul::Q8Q4GemvParams>(),
    )?;
    reg.register(
        dev,
        "k4_matvec_raw",
        if use_sg {
            spv!("k4_matvec_raw_sg")
        } else {
            spv!("k4_matvec_raw")
        },
        4,
        size_of::<matmul::K4K6GemvParams>(),
    )?;
    reg.register(
        dev,
        "k6_matvec",
        if use_sg {
            spv!("k6_matvec_sg")
        } else {
            spv!("k6_matvec")
        },
        4,
        size_of::<matmul::K4K6GemvParams>(),
    )?;
    reg.register(
        dev,
        "nq4_matvec",
        if use_sg {
            spv!("nq4_matvec_sg")
        } else {
            spv!("nq4_matvec")
        },
        4,
        size_of::<matmul::Nq4GemvParams>(),
    )?;

    if use_sg {
        reg.register(
            dev,
            "bf16_matvec_vec4",
            spv!("bf16_matvec_vec4"),
            3,
            size_of::<matmul::DenseGemvParams>(),
        )?;
        reg.register(
            dev,
            "f16_matvec_vec4",
            spv!("f16_matvec_vec4"),
            3,
            size_of::<matmul::DenseGemvParams>(),
        )?;
        reg.register(
            dev,
            "bf16_matvec_wide",
            spv!("bf16_matvec_wide"),
            3,
            size_of::<matmul::DenseGemvParams>(),
        )?;
        reg.register(
            dev,
            "f16_matvec_wide",
            spv!("f16_matvec_wide"),
            3,
            size_of::<matmul::DenseGemvParams>(),
        )?;
        reg.register(
            dev,
            "q8_matvec_wide",
            spv!("q8_matvec_wide"),
            4,
            size_of::<matmul::Q8Q4GemvParams>(),
        )?;
        reg.register(
            dev,
            "k4_matvec_wide",
            spv!("k4_matvec_wide"),
            4,
            size_of::<matmul::K4K6GemvParams>(),
        )?;
        reg.register(
            dev,
            "q4_matvec_wide",
            spv!("q4_matvec_wide"),
            4,
            size_of::<matmul::Q8Q4GemvParams>(),
        )?;
        reg.register(
            dev,
            "nq4_matvec_wide",
            spv!("nq4_matvec_wide"),
            4,
            size_of::<matmul::Nq4GemvParams>(),
        )?;
    }

    reg.register(
        dev,
        "f32_gemm",
        spv!("f32_gemm"),
        3,
        size_of::<matmul::DenseGemmParams>(),
    )?;
    reg.register(
        dev,
        "bf16_gemm",
        spv!("bf16_gemm"),
        3,
        size_of::<matmul::DenseGemmParams>(),
    )?;
    reg.register(
        dev,
        "f16_gemm",
        spv!("f16_gemm"),
        3,
        size_of::<matmul::DenseGemmParams>(),
    )?;
    reg.register(
        dev,
        "q8_gemm",
        spv!("q8_gemm"),
        3,
        size_of::<matmul::Q8Q4GemmParams>(),
    )?;
    reg.register(
        dev,
        "q4_gemm",
        spv!("q4_gemm"),
        3,
        size_of::<matmul::Q8Q4GemmParams>(),
    )?;
    reg.register(
        dev,
        "k4_gemm",
        spv!("k4_gemm"),
        3,
        size_of::<matmul::K4K6GemmParams>(),
    )?;
    reg.register(
        dev,
        "k6_gemm",
        spv!("k6_gemm"),
        3,
        size_of::<matmul::K4K6GemmParams>(),
    )?;
    reg.register(
        dev,
        "nq4_gemm",
        spv!("nq4_gemm"),
        3,
        size_of::<matmul::Nq4GemmParams>(),
    )?;

    if dev.caps.coop_matrix_f16
        == Some(crate::context::CoopMatrixShape {
            m: 16,
            n: 16,
            k: 16,
        })
        && dev.caps.subgroup_size == 32
        && dev.caps.vulkan_memory_model
        && dev.caps.float16
    {
        reg.register(
            dev,
            "f16_gemm_coop",
            spv!("f16_gemm_coop"),
            3,
            size_of::<matmul::DenseGemmParams>(),
        )?;
        reg.register(
            dev,
            "bf16_gemm_coop",
            spv!("bf16_gemm_coop"),
            3,
            size_of::<matmul::DenseGemmParams>(),
        )?;
        reg.register(
            dev,
            "q8_gemm_coop",
            spv!("q8_gemm_coop"),
            3,
            size_of::<matmul::Q8Q4GemmParams>(),
        )?;
        reg.register(
            dev,
            "k4_gemm_coop",
            spv!("k4_gemm_coop"),
            3,
            size_of::<matmul::K4K6GemmParams>(),
        )?;
        reg.register(
            dev,
            "q4_gemm_coop",
            spv!("q4_gemm_coop"),
            3,
            size_of::<matmul::Q8Q4GemmParams>(),
        )?;
        reg.register(
            dev,
            "k6_gemm_coop",
            spv!("k6_gemm_coop"),
            3,
            size_of::<matmul::K4K6GemmParams>(),
        )?;
        reg.register(
            dev,
            "nq4_gemm_coop",
            spv!("nq4_gemm_coop"),
            3,
            size_of::<matmul::Nq4GemmParams>(),
        )?;
    }

    reg.register(
        dev,
        "embed_gather",
        spv!("embed_gather"),
        3,
        size_of::<norm_rope::EmbedParams>(),
    )?;
    reg.register(
        dev,
        "rmsnorm",
        spv!("rmsnorm"),
        3,
        size_of::<norm_rope::RmsNormParams>(),
    )?;
    reg.register(
        dev,
        "residual_add_rmsnorm",
        spv!("residual_add_rmsnorm"),
        4,
        size_of::<norm_rope::ResidualRmsNormParams>(),
    )?;
    reg.register(
        dev,
        "rope",
        spv!("rope"),
        2,
        size_of::<norm_rope::RopeParams>(),
    )?;

    reg.register(
        dev,
        "elementwise",
        spv!("elementwise"),
        3,
        size_of::<elementwise::ElementwiseParams>(),
    )?;
    reg.register(
        dev,
        "argmax",
        spv!("argmax"),
        3,
        size_of::<elementwise::ArgmaxParams>(),
    )?;
    reg.register(
        dev,
        "argmax_final",
        spv!("argmax_final"),
        3,
        size_of::<elementwise::ArgmaxParams>(),
    )?;

    reg.register(
        dev,
        "kv_store",
        spv!("kv_store"),
        3,
        size_of::<attention::KvStoreParams>(),
    )?;
    reg.register(
        dev,
        "attn_decode",
        spv!("attn_decode"),
        8,
        size_of::<attention::AttnDecodeParams>(),
    )?;
    for name in [
        "attn_decode_f16_d64",
        "attn_decode_f16_d128",
        "attn_decode_f16_d256",
        "attn_decode_q8_d64",
        "attn_decode_q8_d128",
        "attn_decode_q8_d256",
    ] {
        let bytes: &[u8] = match name {
            "attn_decode_f16_d64" => spv!("attn_decode_f16_d64"),
            "attn_decode_f16_d128" => spv!("attn_decode_f16_d128"),
            "attn_decode_f16_d256" => spv!("attn_decode_f16_d256"),
            "attn_decode_q8_d64" => spv!("attn_decode_q8_d64"),
            "attn_decode_q8_d128" => spv!("attn_decode_q8_d128"),
            "attn_decode_q8_d256" => spv!("attn_decode_q8_d256"),
            _ => unreachable!(),
        };
        reg.register(
            dev,
            name,
            bytes,
            8,
            size_of::<attention::AttnDecodeParams>(),
        )?;
    }
    reg.register(
        dev,
        "attn_decode_reduce",
        spv!("attn_decode_reduce"),
        3,
        size_of::<attention::AttnReduceParams>(),
    )?;
    reg.register(
        dev,
        "attn_prefill",
        spv!("attn_prefill"),
        6,
        size_of::<attention::AttnPrefillParams>(),
    )?;

    reg.register(
        dev,
        "shortconv",
        spv!("shortconv"),
        4,
        size_of::<recurrent::ShortConvParams>(),
    )?;
    reg.register(
        dev,
        "deltanet_conv",
        spv!("deltanet_conv"),
        4,
        size_of::<recurrent::DeltaConvParams>(),
    )?;
    reg.register(
        dev,
        "deltanet_step",
        spv!("deltanet_step"),
        7,
        size_of::<recurrent::DeltaStepParams>(),
    )?;
    reg.register(
        dev,
        "deltanet_norm",
        spv!("deltanet_norm"),
        4,
        size_of::<recurrent::DeltaNormParams>(),
    )?;

    reg.register(
        dev,
        "qk_prep_decode",
        spv!("qk_prep_decode"),
        10,
        size_of::<attention::QkPrepDecodeParams>(),
    )?;
    reg.register(
        dev,
        "ffn_act_quant_q8",
        spv!("ffn_act_quant_q8"),
        4,
        size_of::<elementwise::FfnActQuantParams>(),
    )?;
    reg.register(
        dev,
        "bf16_gate_up_act",
        spv!("bf16_gate_up_act"),
        4,
        size_of::<matmul::DenseGateUpParams>(),
    )?;
    reg.register(
        dev,
        "f16_gate_up_act",
        spv!("f16_gate_up_act"),
        4,
        size_of::<matmul::DenseGateUpParams>(),
    )?;
    reg.register(
        dev,
        "q8_gate_up_act",
        spv!("q8_gate_up_act"),
        5,
        size_of::<matmul::Q8GateUpParams>(),
    )?;
    reg.register(
        dev,
        "k4_gate_up_act",
        spv!("k4_gate_up_act"),
        5,
        size_of::<matmul::K4GateUpParams>(),
    )?;

    Ok(())
}
