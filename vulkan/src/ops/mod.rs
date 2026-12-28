//! GPU compute kernel wrappers and pipeline registration.

pub mod attention;
pub mod elementwise;
pub mod matmul;
pub mod norm_rope;
pub mod recurrent;

use std::mem::size_of;

use crate::context::VulkanDevice;
use crate::error::VulkanError;
use crate::pipeline::{PipelineRegistry, RequiredSubgroupSize};

macro_rules! spv {
    ($($name:tt)*) => {
        include_bytes!(concat!(env!("OUT_DIR"), "/", $($name)*, ".spv"))
    };
}

macro_rules! dp_spv {
    ($base:literal, $dp4a:expr) => {
        if $dp4a {
            &spv!(concat!($base, "_dp4a"))[..]
        } else {
            &spv!($base)[..]
        }
    };
}

macro_rules! quant_spv {
    ($base:literal, $sg:literal, $use_sg:expr, $dp4a:expr) => {
        match ($use_sg, $dp4a) {
            (true, true) => &spv!(concat!($sg, "_dp4a"))[..],
            (true, false) => &spv!($sg)[..],
            (false, true) => &spv!(concat!($base, "_dp4a"))[..],
            (false, false) => &spv!($base)[..],
        }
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

fn packed_rows(dev: &VulkanDevice) -> u32 {
    match dev.caps.subgroup_size {
        32 | 64 if dev.caps.subgroup_arithmetic => 128 / dev.caps.subgroup_size,
        _ => 1,
    }
}

/// True when the device can run subgroup-per-row kernels: the subgroup must
/// fit evenly inside the fixed 128-thread workgroup and hold at least one
/// 8-lane block (the block unit of the byte-quantised matvec layouts).
pub(crate) fn subgroup_rows_per_workgroup(dev: &VulkanDevice) -> Option<u32> {
    let sg = dev.caps.subgroup_size;
    (dev.caps.subgroup_arithmetic && (8..=128).contains(&sg) && 128 % sg == 0).then_some(128 / sg)
}

/// Register the HD32 decode pair, returning the selected width or `None` for
/// generic decode. Only callers with a measured preference need to request a
/// width. Unsupported requests leave selection at the native subgroup size.
pub fn register_hd32_decode(
    dev: &VulkanDevice,
    reg: &mut PipelineRegistry,
    preferred_size: Option<u32>,
) -> Result<Option<u32>, VulkanError> {
    let caps = dev.caps();
    if !caps.subgroup_arithmetic {
        return Ok(None);
    }
    let required = preferred_size
        .filter(|&sg| matches!(sg, 32 | 64))
        .and_then(|sg| RequiredSubgroupSize::new(dev, sg, 128));
    let sg = required.map_or(caps.subgroup_size, RequiredSubgroupSize::get);
    if 4 * sg.min(32) > caps.max_workgroup_invocations {
        return Ok(None);
    }
    let (f16, q8): (&[u8], &[u8]) = match sg {
        8 => (
            spv!("attn_decode_reg_f16_d32_sg8"),
            spv!("attn_decode_reg_q8_d32_sg8"),
        ),
        16 => (
            spv!("attn_decode_reg_f16_d32_sg16"),
            spv!("attn_decode_reg_q8_d32_sg16"),
        ),
        32 => (
            spv!("attn_decode_reg_f16_d32_sg32"),
            spv!("attn_decode_reg_q8_d32_sg32"),
        ),
        64 => (
            spv!("attn_decode_reg_f16_d32_sg64"),
            spv!("attn_decode_reg_q8_d32_sg64"),
        ),
        _ => return Ok(None),
    };
    for (name, spv) in [("attn_decode_f16_d32", f16), ("attn_decode_q8_d32", q8)] {
        reg.register_with_subgroup(
            dev,
            name,
            spv,
            8,
            size_of::<attention::AttnDecodeParams>(),
            required,
        )?;
    }
    Ok(Some(sg))
}

/// Registers every compute shader pipeline in `registry`.
pub fn register_all_ops(dev: &VulkanDevice, reg: &mut PipelineRegistry) -> Result<(), VulkanError> {
    let use_sg = subgroup_rows_per_workgroup(dev).is_some();
    let dp4a = dev.caps.integer_dot_product;

    reg.register(
        dev,
        "stream_mix",
        spv!("stream_mix"),
        3,
        size_of::<[u32; 4]>(),
    )?;
    reg.register(dev, "ngram_gate", spv!("ngram_gate"), 4, size_of::<u32>())?;
    reg.register(
        dev,
        "ngram_conv",
        spv!("ngram_conv"),
        5,
        size_of::<[u32; 4]>(),
    )?;
    reg.register(
        dev,
        "qsa_prepare",
        spv!("qsa_prepare"),
        6,
        size_of::<[u32; 7]>(),
    )?;
    reg.register(
        dev,
        "qsa_score",
        spv!("qsa_score"),
        3,
        size_of::<[u32; 3]>(),
    )?;
    reg.register(
        dev,
        "qsa_select",
        spv!("qsa_select"),
        2,
        size_of::<[u32; 2]>(),
    )?;
    reg.register(
        dev,
        "qsa_gather",
        spv!("qsa_gather"),
        5,
        size_of::<[u32; 4]>(),
    )?;

    reg.register(dev, "tc_rht", spv!("tc_rht"), 2, size_of::<[u32; 3]>())?;
    macro_rules! packed {
        ($name:literal, $bindings:literal, $params:ty) => {{
            let size = size_of::<$params>();
            let sg = packed_rows(dev) > 1;
            let decode: &[u8] = if sg {
                spv!(concat!($name, "_sg"))
            } else {
                spv!($name)
            };
            let gate: &[u8] = if sg {
                spv!(concat!($name, "_gate_sg"))
            } else {
                spv!(concat!($name, "_gate"))
            };
            reg.register(dev, $name, decode, $bindings, size)?;
            reg.register(dev, concat!($name, "_gate"), gate, $bindings + 1, size)?;
            reg.register(
                dev,
                concat!($name, "_batch4"),
                spv!(concat!($name, "_batch4")),
                $bindings,
                size,
            )?;
            reg.register(
                dev,
                concat!($name, "_tile"),
                spv!(concat!($name, "_tile")),
                $bindings,
                size,
            )?;
        }};
    }
    packed!("tc_matmul", 4, matmul::TcParams);
    packed!("aq_tq_matmul", 3, matmul::AffineTernaryParams);
    reg.register(
        dev,
        "tc_embed",
        spv!("tc_embed"),
        4,
        size_of::<matmul::TcParams>(),
    )?;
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
        quant_spv!("q8_matvec", "q8_matvec_sg", use_sg, dp4a),
        4,
        size_of::<matmul::Q8Q4GemvParams>(),
    )?;
    reg.register(
        dev,
        "q4_matvec",
        quant_spv!("q4_matvec", "q4_matvec_sg", use_sg, dp4a),
        4,
        size_of::<matmul::Q8Q4GemvParams>(),
    )?;
    reg.register(
        dev,
        "k4_matvec_raw",
        quant_spv!("k4_matvec_raw", "k4_matvec_raw_sg", use_sg, dp4a),
        4,
        size_of::<matmul::K4K6GemvParams>(),
    )?;
    reg.register(
        dev,
        "k6_matvec",
        quant_spv!("k6_matvec", "k6_matvec_sg", use_sg, dp4a),
        4,
        size_of::<matmul::K4K6GemvParams>(),
    )?;
    reg.register(
        dev,
        "nq4_matvec",
        quant_spv!("nq4_matvec", "nq4_matvec_sg", use_sg, dp4a),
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
            dp_spv!("q8_matvec_wide", dp4a),
            4,
            size_of::<matmul::Q8Q4GemvParams>(),
        )?;
        reg.register(
            dev,
            "k4_matvec_wide",
            dp_spv!("k4_matvec_wide", dp4a),
            4,
            size_of::<matmul::K4K6GemvParams>(),
        )?;
        reg.register(
            dev,
            "q4_matvec_wide",
            dp_spv!("q4_matvec_wide", dp4a),
            4,
            size_of::<matmul::Q8Q4GemvParams>(),
        )?;
        reg.register(
            dev,
            "nq4_matvec_wide",
            dp_spv!("nq4_matvec_wide", dp4a),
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

    let coop_sg = dev.caps.subgroup_size;
    let coop_sg_idx = [8u32, 16, 32, 64].iter().position(|&sg| sg == coop_sg);
    if dev.caps.coop_matrix_f16
        == Some(crate::context::CoopMatrixShape {
            m: 16,
            n: 16,
            k: 16,
        })
        && coop_sg_idx.is_some()
        && 4 * coop_sg <= dev.caps.max_workgroup_invocations
        && dev.caps.vulkan_memory_model
        && dev.caps.float16
    {
        let idx = coop_sg_idx.unwrap_or(0);
        reg.register(
            dev,
            "f16_gemm_coop",
            [
                &spv!("f16_gemm_coop_sg8")[..],
                &spv!("f16_gemm_coop_sg16")[..],
                &spv!("f16_gemm_coop_sg32")[..],
                &spv!("f16_gemm_coop_sg64")[..],
            ][idx],
            3,
            size_of::<matmul::DenseGemmParams>(),
        )?;
        reg.register(
            dev,
            "bf16_gemm_coop",
            [
                &spv!("bf16_gemm_coop_sg8")[..],
                &spv!("bf16_gemm_coop_sg16")[..],
                &spv!("bf16_gemm_coop_sg32")[..],
                &spv!("bf16_gemm_coop_sg64")[..],
            ][idx],
            3,
            size_of::<matmul::DenseGemmParams>(),
        )?;
        reg.register(
            dev,
            "q8_gemm_coop",
            [
                &spv!("q8_gemm_coop_sg8")[..],
                &spv!("q8_gemm_coop_sg16")[..],
                &spv!("q8_gemm_coop_sg32")[..],
                &spv!("q8_gemm_coop_sg64")[..],
            ][idx],
            3,
            size_of::<matmul::Q8Q4GemmParams>(),
        )?;
        reg.register(
            dev,
            "k4_gemm_coop",
            [
                &spv!("k4_gemm_coop_sg8")[..],
                &spv!("k4_gemm_coop_sg16")[..],
                &spv!("k4_gemm_coop_sg32")[..],
                &spv!("k4_gemm_coop_sg64")[..],
            ][idx],
            3,
            size_of::<matmul::K4K6GemmParams>(),
        )?;
        reg.register(
            dev,
            "q4_gemm_coop",
            [
                &spv!("q4_gemm_coop_sg8")[..],
                &spv!("q4_gemm_coop_sg16")[..],
                &spv!("q4_gemm_coop_sg32")[..],
                &spv!("q4_gemm_coop_sg64")[..],
            ][idx],
            3,
            size_of::<matmul::Q8Q4GemmParams>(),
        )?;
        reg.register(
            dev,
            "k6_gemm_coop",
            [
                &spv!("k6_gemm_coop_sg8")[..],
                &spv!("k6_gemm_coop_sg16")[..],
                &spv!("k6_gemm_coop_sg32")[..],
                &spv!("k6_gemm_coop_sg64")[..],
            ][idx],
            3,
            size_of::<matmul::K4K6GemmParams>(),
        )?;
        reg.register(
            dev,
            "nq4_gemm_coop",
            [
                &spv!("nq4_gemm_coop_sg8")[..],
                &spv!("nq4_gemm_coop_sg16")[..],
                &spv!("nq4_gemm_coop_sg32")[..],
                &spv!("nq4_gemm_coop_sg64")[..],
            ][idx],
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
    register_hd32_decode(dev, reg, None)?;
    let attn_sg_idx = [8u32, 16, 32, 64]
        .iter()
        .position(|&sg| sg == dev.caps.subgroup_size);
    if dev.caps.subgroup_arithmetic
        && let Some(idx) = attn_sg_idx
        && 4 * dev.caps.subgroup_size <= dev.caps.max_workgroup_invocations
    {
        let variants: [(&str, [&'static [u8]; 4]); 6] = [
            (
                "attn_decode_f16_d64",
                [
                    spv!("attn_decode_reg_f16_d64_sg8"),
                    spv!("attn_decode_reg_f16_d64_sg16"),
                    spv!("attn_decode_reg_f16_d64_sg32"),
                    spv!("attn_decode_reg_f16_d64_sg64"),
                ],
            ),
            (
                "attn_decode_f16_d128",
                [
                    spv!("attn_decode_reg_f16_d128_sg8"),
                    spv!("attn_decode_reg_f16_d128_sg16"),
                    spv!("attn_decode_reg_f16_d128_sg32"),
                    spv!("attn_decode_reg_f16_d128_sg64"),
                ],
            ),
            (
                "attn_decode_f16_d256",
                [
                    spv!("attn_decode_reg_f16_d256_sg8"),
                    spv!("attn_decode_reg_f16_d256_sg16"),
                    spv!("attn_decode_reg_f16_d256_sg32"),
                    spv!("attn_decode_reg_f16_d256_sg64"),
                ],
            ),
            (
                "attn_decode_q8_d64",
                [
                    spv!("attn_decode_reg_q8_d64_sg8"),
                    spv!("attn_decode_reg_q8_d64_sg16"),
                    spv!("attn_decode_reg_q8_d64_sg32"),
                    spv!("attn_decode_reg_q8_d64_sg64"),
                ],
            ),
            (
                "attn_decode_q8_d128",
                [
                    spv!("attn_decode_reg_q8_d128_sg8"),
                    spv!("attn_decode_reg_q8_d128_sg16"),
                    spv!("attn_decode_reg_q8_d128_sg32"),
                    spv!("attn_decode_reg_q8_d128_sg64"),
                ],
            ),
            (
                "attn_decode_q8_d256",
                [
                    spv!("attn_decode_reg_q8_d256_sg8"),
                    spv!("attn_decode_reg_q8_d256_sg16"),
                    spv!("attn_decode_reg_q8_d256_sg32"),
                    spv!("attn_decode_reg_q8_d256_sg64"),
                ],
            ),
        ];
        for (name, spvs) in variants {
            reg.register(
                dev,
                name,
                spvs[idx],
                8,
                size_of::<attention::AttnDecodeParams>(),
            )?;
        }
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
        dp_spv!("q8_gate_up_act", dp4a),
        5,
        size_of::<matmul::Q8GateUpParams>(),
    )?;
    reg.register(
        dev,
        "k4_gate_up_act",
        dp_spv!("k4_gate_up_act", dp4a),
        5,
        size_of::<matmul::K4GateUpParams>(),
    )?;
    reg.register(
        dev,
        "nq4_gate_up_act",
        dp_spv!("nq4_gate_up_act", dp4a),
        5,
        size_of::<matmul::Nq4GemvParams>(),
    )?;

    crate::moe::register(dev, reg)
}
