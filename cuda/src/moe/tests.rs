use super::*;
use crate::ffi;
use crate::{Blas, Cuda, moe_router, quant_decode_quantize_x_batch};
use mcf::ExpertFormat;

/// Rates under which one streamed expert of `bytes` costs one second and
/// each routed host row costs `row_secs`, with free host reads, so the
/// split's arithmetic is easy to state.
fn unit_rates(bytes: usize, row_secs: f64, fixed: f64) -> SplitRates {
    SplitRates {
        stream_bytes_per_sec: bytes as f64,
        host_expert_bytes_per_sec: f64::INFINITY,
        host_slot_macs_per_sec: 1.0 / row_secs,
        host_fixed_secs: fixed,
    }
}

#[test]
fn host_split_takes_least_routed_experts_until_balanced() {
    // Device side starts at 6 s (six routed experts). Host rows cost 0.5 s:
    // taking the two 1-row experts (0.5 s each, then id order) and the
    // 2-row expert brings host to 2 s against device 3 s; the next (3
    // rows) would make host 3.5 s, worse than 3 s, so the split stops.
    let counts = [3, 1, 0, 2, 1, 8, 4];
    let got = choose_host_experts(&counts, 1, 1, &unit_rates(1, 0.5, 0.0));
    assert_eq!(got, [false, true, false, true, true, false, false]);
    // Zero-count experts are never taken, even when streaming is costly.
    let all = choose_host_experts(&counts, 1, 1, &unit_rates(1, 1e-6, 0.0));
    assert_eq!(all, [true, true, false, true, true, true, true]);
}

#[test]
fn host_split_keeps_everything_on_device_when_streaming_is_cheaper() {
    let counts = [5, 5, 5, 5];
    // One routed row on the host costs more than streaming an expert.
    let none = choose_host_experts(&counts, 1, 1, &unit_rates(1, 2.0, 0.0));
    assert_eq!(none, [false; 4]);
    // A fixed cost above the whole device side rules the host out too.
    let fixed = choose_host_experts(&counts, 1, 1, &unit_rates(1, 1e-6, 10.0));
    assert_eq!(fixed, [false; 4]);
    assert_eq!(
        choose_host_experts(&[], 1, 1, &SplitRates::MEASURED),
        [false; 0]
    );
}

#[test]
fn measured_rates_send_sparse_qwen4_batches_to_the_host() {
    // Qwen4-35B-A3B: 1.77 MB experts, `3 * 2048 * 512` MACs per slot. A
    // short prompt routes one or two rows to most experts, and the host
    // takes most of them; a long chunk routes dozens, which mostly stay
    // streamed.
    let bytes = 1_769_472;
    let macs = 3 * 2048 * 512;
    let sparse: Vec<usize> = (0..256).map(|e| 1 + e % 2).collect();
    let got = choose_host_experts(&sparse, bytes, macs, &SplitRates::MEASURED);
    let taken = got.iter().filter(|&&h| h).count();
    assert!(
        taken > 192,
        "most sparse experts go to the host, took {taken}"
    );
    let dense = vec![64usize; 256];
    let got = choose_host_experts(&dense, bytes, macs, &SplitRates::MEASURED);
    let taken = got.iter().filter(|&&h| h).count();
    assert!(
        (1..128).contains(&taken),
        "a minority of dense experts goes to the host, took {taken}"
    );
}

use mantle_engine::RouterScore;
use mantle_engine::forward::{MoeScratch, moe_block};
use mantle_engine::model::{Mat, NativeExpertMat};
use mantle_engine::runtime::{
    LoadedVec, MoEActivation, MoEExperts, MoELayer, StackedExperts, StackedMat, Weight,
};
use mcf::DType as ModelDType;

fn synthetic_f32(rows: usize, cols: usize) -> Vec<f32> {
    (0..rows * cols)
        .map(|index| ((index % 29) as f32 * 0.05 - 0.7).sin() * 0.3)
        .collect()
}

/// The device block against the engine's CPU routed block on the same
/// native payloads and router weights.
#[test]
fn routed_ffn_matches_the_cpu_moe_block() {
    let experts = 4usize;
    let top_k = 2usize;
    let hidden = 32usize;
    let width = 32usize;

    let gu_codes: Vec<u8> = (0..experts * 2 * width * hidden / 2)
        .map(|i| (((i * 3 + 1) & 0x0F) << 4) as u8 | ((i * 5 + 2) & 0x0F) as u8)
        .collect();
    let gu_scales = vec![0x38u8; experts * 2 * width * hidden / 16];
    let gu_factors: Vec<f32> = (0..experts).map(|e| 1.0 - 0.1 * e as f32).collect();
    let gu_payload = mcf::encode_native_experts(
        ExpertFormat::NvFp4,
        &[experts as u64, (2 * width) as u64, hidden as u64],
        &gu_codes,
        &gu_scales,
        Some(&gu_factors),
    )
    .expect("encode gate_up");

    let dn_codes: Vec<u8> = (0..experts * hidden * width / 2)
        .map(|i| (((i * 7 + 3) & 0x0F) << 4) as u8 | ((i * 11 + 1) & 0x0F) as u8)
        .collect();
    let dn_scales = vec![0x30u8; experts * hidden * width / 16];
    let dn_factors: Vec<f32> = (0..experts).map(|e| 0.75 + 0.05 * e as f32).collect();
    let dn_payload = mcf::encode_native_experts(
        ExpertFormat::NvFp4,
        &[experts as u64, hidden as u64, width as u64],
        &dn_codes,
        &dn_scales,
        Some(&dn_factors),
    )
    .expect("encode down");

    let router = synthetic_f32(experts, hidden);
    let router_bytes: Vec<u8> = router
        .iter()
        .flat_map(|value| value.to_le_bytes())
        .collect();

    let make_cpu_block = |activation: MoEActivation| MoELayer {
        router: Weight::Dense {
            name: "router".to_string(),
            mat: Mat::from_owned(experts, hidden, ModelDType::F32, router_bytes.clone())
                .expect("router"),
        },
        expert_bias: LoadedVec {
            name: "bias".to_string(),
            dtype: ModelDType::F32,
            values: vec![0.0f32; experts],
        },
        shared: None,
        experts: MoEExperts::Stacked(Box::new(StackedExperts {
            gate_up: StackedMat::Native(
                NativeExpertMat::from_owned(
                    ModelDType::NVFP4,
                    [experts, 2 * width, hidden],
                    gu_payload.clone(),
                )
                .expect("cpu gate_up"),
            ),
            down: StackedMat::Native(
                NativeExpertMat::from_owned(
                    ModelDType::NVFP4,
                    [experts, hidden, width],
                    dn_payload.clone(),
                )
                .expect("cpu down"),
            ),
            experts,
            intermediate: width,
            rows: mantle_engine::runtime::StackedRows::Interleaved,
            gate_up_name: String::new(),
            down_name: String::new(),
        })),
        activation,
        router_score: RouterScore::ExactSigmoid,
        top_k,
        route_scale: 1.0,
        norm_eps: 0.0,
    };

    let x: Vec<f32> = (0..hidden)
        .map(|i| ((i % 13) as f32 * 0.09 - 0.5).cos())
        .collect();

    let cuda = Cuda::new().expect("cuda device");
    let _gpu_guard = mantle_testkit::gpu_lock();
    let blas = Blas::new(&cuda).expect("cublas");
    let d_x = cuda.alloc_from(&x).expect("x");
    let d_router = cuda.alloc_from(&router).expect("router");
    let d_gate_up = NativeExpertWeights::from_payload(
        &cuda,
        ExpertFormat::NvFp4,
        [experts, 2 * width, hidden],
        &gu_payload,
    )
    .expect("device gate_up");
    let d_down = NativeExpertWeights::from_payload(
        &cuda,
        ExpertFormat::NvFp4,
        [experts, hidden, width],
        &dn_payload,
    )
    .expect("device down");
    let mut device_scratch =
        RoutedScratch::new(&cuda, experts, top_k, width, hidden).expect("scratch");
    let mut d_out = cuda.alloc_f32(hidden).expect("out");

    for (cpu_activation, device_activation) in [
        (MoEActivation::Silu, RoutedActivation::Silu),
        (
            MoEActivation::SoftcappedSwiglu {
                gate_cap: 12.0,
                up_cap: 8.0,
            },
            RoutedActivation::SoftcappedSwiglu {
                gate_cap: 12.0,
                up_cap: 8.0,
            },
        ),
    ] {
        // The CPU reference.
        let cpu_block = make_cpu_block(cpu_activation);
        let mut quant_q16: Vec<i16> = Vec::new();
        let mut quant_scales: Vec<f32> = Vec::new();
        let mut logits = vec![0.0f32; experts];
        let mut indices = vec![0usize; top_k];
        let mut weights = vec![0.0f32; top_k];
        let mut cpu_out = vec![0.0f32; hidden];
        let mut gate_up = vec![0.0f32; 2 * width];
        let mut act = vec![0.0f32; width];
        let mut expert_out = vec![0.0f32; hidden];
        let mut up = vec![0.0f32; width];
        let mut gate = vec![0.0f32; width];
        let mut scratch = MoeScratch {
            logits: &mut logits,
            indices: &mut indices,
            weights: &mut weights,
            out: &mut cpu_out,
            gate_up: &mut gate_up,
            act: &mut act,
            expert_out: &mut expert_out,
            up: &mut up,
            gate: &mut gate,
        };
        moe_block(
            &cpu_block,
            hidden,
            &x,
            &mut quant_q16,
            &mut quant_scales,
            &mut scratch,
        )
        .expect("cpu moe block");

        routed_ffn(
            &cuda,
            &blas,
            &d_x,
            &d_router,
            None,
            0,
            &d_gate_up,
            &d_down,
            top_k,
            1.0,
            0.0,
            RouterScore::ExactSigmoid,
            TableGateUpLayout::Interleaved,
            device_activation,
            &mut device_scratch,
            &mut d_out,
            false,
        )
        .expect("routed ffn");

        let mut got = vec![0.0f32; hidden];
        d_out.download(&cuda, &mut got).expect("download");

        // The device must pick the same experts, not merely a similar output:
        // this is what the router score mode is for.
        let (device_indices, _) = device_scratch.download_selection(&cuda).expect("selection");
        let cpu_indices: Vec<i32> = indices[..top_k].iter().map(|&i| i as i32).collect();
        assert_eq!(
            device_indices, cpu_indices,
            "device routed {device_indices:?}, CPU routed {cpu_indices:?}"
        );

        let mut worst = 0.0f32;
        for (a, b) in got.iter().zip(&cpu_out) {
            worst = worst.max((a - b).abs());
        }
        println!("routed block {device_activation:?}: device vs CPU {worst:e}");
        assert!(
            worst <= 1e-6,
            "device block differs from the CPU block by {worst:e}"
        );
    }
}

/// Verifies every E2M1 nibble code `0x0..=0xF` (positive/negative, including
/// `-0.0` and all magnitudes `{0, 0.5, 1, 1.5, 2, 3, 4, 6}`) and edge E4M3
/// scales (subnormal, normal, zero) through both single-row and multi-row
/// NVFP4 routed matvec paths against the CPU decoder.
#[test]
fn nvfp4_all_nibble_codes_and_edge_scales_match_cpu() {
    let experts = 2usize;
    let top_k = 1usize;
    let hidden = 32usize;
    // 512 rows triggers the multi-row kRows=2 decode path in `native_experts.cu`.
    let width = 512usize;

    let mut gu_codes = vec![0u8; experts * 2 * width * hidden / 2];
    for (idx, byte) in gu_codes.iter_mut().enumerate() {
        let lo = (idx * 2) & 0x0F;
        let hi = (idx * 2 + 1) & 0x0F;
        *byte = ((hi as u8) << 4) | (lo as u8);
    }
    // Mix subnormal (0x01..0x07), zero (0x00), and normal (0x38, 0x3C, 0x42) E4M3 scales.
    let scale_palette = [0x00u8, 0x01, 0x03, 0x07, 0x30, 0x38, 0x3C, 0x42];
    let gu_scales: Vec<u8> = (0..experts * 2 * width * hidden / 16)
        .map(|i| scale_palette[i % scale_palette.len()])
        .collect();
    let gu_factors = vec![1.25f32, 0.75f32];
    let gu_payload = mcf::encode_native_experts(
        ExpertFormat::NvFp4,
        &[experts as u64, (2 * width) as u64, hidden as u64],
        &gu_codes,
        &gu_scales,
        Some(&gu_factors),
    )
    .expect("encode gate_up");

    let mut dn_codes = vec![0u8; experts * hidden * width / 2];
    for (idx, byte) in dn_codes.iter_mut().enumerate() {
        let lo = (15 - (idx % 16)) & 0x0F;
        let hi = ((idx + 5) % 16) & 0x0F;
        *byte = ((hi as u8) << 4) | (lo as u8);
    }
    let dn_scales: Vec<u8> = (0..experts * hidden * width / 16)
        .map(|i| scale_palette[(i + 2) % scale_palette.len()])
        .collect();
    let dn_factors = vec![0.5f32, 1.5f32];
    let dn_payload = mcf::encode_native_experts(
        ExpertFormat::NvFp4,
        &[experts as u64, hidden as u64, width as u64],
        &dn_codes,
        &dn_scales,
        Some(&dn_factors),
    )
    .expect("encode down");

    let router = vec![1.0f32; experts * hidden];
    let router_bytes: Vec<u8> = router.iter().flat_map(|v| v.to_le_bytes()).collect();
    let cpu_block = MoELayer {
        router: Weight::Dense {
            name: "router".to_string(),
            mat: Mat::from_owned(experts, hidden, ModelDType::F32, router_bytes).expect("router"),
        },
        expert_bias: LoadedVec {
            name: "bias".to_string(),
            dtype: ModelDType::F32,
            values: vec![0.0f32; experts],
        },
        shared: None,
        experts: MoEExperts::Stacked(Box::new(StackedExperts {
            gate_up: StackedMat::Native(
                NativeExpertMat::from_owned(
                    ModelDType::NVFP4,
                    [experts, 2 * width, hidden],
                    gu_payload.clone(),
                )
                .expect("cpu gate_up"),
            ),
            down: StackedMat::Native(
                NativeExpertMat::from_owned(
                    ModelDType::NVFP4,
                    [experts, hidden, width],
                    dn_payload.clone(),
                )
                .expect("cpu down"),
            ),
            experts,
            intermediate: width,
            rows: mantle_engine::runtime::StackedRows::Interleaved,
            gate_up_name: String::new(),
            down_name: String::new(),
        })),
        activation: MoEActivation::Silu,
        router_score: RouterScore::ExactSigmoid,
        top_k,
        route_scale: 1.0,
        norm_eps: 0.0,
    };

    let cuda = Cuda::new().expect("cuda device");
    let _gpu_guard = mantle_testkit::gpu_lock();

    // First verify each of the 16 E2M1 nibble values individually via `native_matvec`
    // (routes through `ne_nvfp4_row_dot` -> `ne_decode_u32_8`, scale = 1.0).
    let exact_vals = [
        0.0f32, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0, -0.0, -0.5, -1.0, -1.5, -2.0, -3.0, -4.0, -6.0,
    ];
    let mut unit_codes = vec![0u8; 16 * 8];
    for r in 0..16 {
        let b0 = r * 8;
        unit_codes[b0] = (r as u8) & 0x0F;
    }
    let unit_scales = vec![0x38u8; 16];
    let unit_factors = vec![1.0f32];
    let unit_payload = mcf::encode_native_experts(
        ExpertFormat::NvFp4,
        &[1u64, 16u64, 16u64],
        &unit_codes,
        &unit_scales,
        Some(&unit_factors),
    )
    .expect("encode unit nibbles");
    let d_unit =
        NativeExpertWeights::from_payload(&cuda, ExpertFormat::NvFp4, [1, 16, 16], &unit_payload)
            .expect("device unit weights");
    let mut x_e0 = vec![0.0f32; 16];
    x_e0[0] = 1.0;
    let d_x0 = cuda.alloc_from(&x_e0).expect("x_e0");
    let mut d_y0 = cuda.alloc_f32(16).expect("y0");
    d_unit
        .matvec(&cuda, 0, &d_x0, &mut d_y0)
        .expect("native_matvec nibbles");
    let mut y0 = vec![0.0f32; 16];
    d_y0.download(&cuda, &mut y0).expect("download y0");
    for (code, (&got_v, &exp_v)) in y0.iter().zip(&exact_vals).enumerate() {
        assert!(
            (got_v - exp_v).abs() == 0.0,
            "nibble 0x{code:X}: expected {exp_v}, got {got_v}"
        );
    }

    // Now verify the multi-row kRows=2 routed path with all nibbles & edge E4M3 scales.
    // Vary signs across `x` so gate_up + down terms don't cancel symmetrically to ~0.
    let x: Vec<f32> = (0..hidden)
        .map(|i| if (i / 8) % 2 == 0 { 0.05 } else { -0.05 } * (i as f32 + 1.0))
        .collect();
    let wrong_x: Vec<f32> = x.iter().map(|v| -v).collect();

    let mut quant_q16 = Vec::new();
    let mut quant_scales = Vec::new();
    let mut logits = vec![0.0f32; experts];
    let mut indices = vec![0usize; top_k];
    let mut weights = vec![0.0f32; top_k];
    let mut cpu_out = vec![0.0f32; hidden];
    let mut gate_up = vec![0.0f32; 2 * width];
    let mut act = vec![0.0f32; width];
    let mut expert_out = vec![0.0f32; hidden];
    let mut up = vec![0.0f32; width];
    let mut gate = vec![0.0f32; width];
    let mut scratch = MoeScratch {
        logits: &mut logits,
        indices: &mut indices,
        weights: &mut weights,
        out: &mut cpu_out,
        gate_up: &mut gate_up,
        act: &mut act,
        expert_out: &mut expert_out,
        up: &mut up,
        gate: &mut gate,
    };
    moe_block(
        &cpu_block,
        hidden,
        &x,
        &mut quant_q16,
        &mut quant_scales,
        &mut scratch,
    )
    .expect("cpu moe");

    let blas = Blas::new(&cuda).expect("cublas");
    let d_x = cuda.alloc_from(&x).expect("x");
    let d_wrong_x = cuda.alloc_from(&wrong_x).expect("wrong_x");
    let d_router = cuda.alloc_from(&router).expect("router");
    let d_gate_up = NativeExpertWeights::from_payload(
        &cuda,
        ExpertFormat::NvFp4,
        [experts, 2 * width, hidden],
        &gu_payload,
    )
    .expect("device gate_up");
    let d_down = NativeExpertWeights::from_payload(
        &cuda,
        ExpertFormat::NvFp4,
        [experts, hidden, width],
        &dn_payload,
    )
    .expect("device down");
    let mut device_scratch =
        RoutedScratch::new(&cuda, experts, top_k, width, hidden).expect("scratch");
    let mut d_out = cuda.alloc_f32(hidden).expect("out");

    routed_ffn(
        &cuda,
        &blas,
        &d_x,
        &d_router,
        None,
        0,
        &d_gate_up,
        &d_down,
        top_k,
        1.0,
        0.0,
        RouterScore::ExactSigmoid,
        TableGateUpLayout::Interleaved,
        RoutedActivation::Silu,
        &mut device_scratch,
        &mut d_out,
        false,
    )
    .expect("routed ffn");
    let mut got = vec![0.0f32; hidden];
    d_out.download(&cuda, &mut got).expect("download");

    // Also run with wrong input for discrimination.
    routed_ffn(
        &cuda,
        &blas,
        &d_wrong_x,
        &d_router,
        None,
        0,
        &d_gate_up,
        &d_down,
        top_k,
        1.0,
        0.0,
        RouterScore::ExactSigmoid,
        TableGateUpLayout::Interleaved,
        RoutedActivation::Silu,
        &mut device_scratch,
        &mut d_out,
        false,
    )
    .expect("routed ffn wrong");
    let mut got_wrong = vec![0.0f32; hidden];
    d_out
        .download(&cuda, &mut got_wrong)
        .expect("download wrong");

    let cpu_peak = cpu_out.iter().fold(0.0f32, |m, v| m.max(v.abs()));
    let worst = got
        .iter()
        .zip(&cpu_out)
        .map(|(a, b)| (a - b).abs())
        .fold(0.0f32, f32::max);
    let rel = worst / cpu_peak.max(1.0);
    let wrong_diff = got_wrong
        .iter()
        .zip(&cpu_out)
        .map(|(a, b)| (a - b).abs())
        .fold(0.0f32, f32::max);
    println!(
        "nvfp4 all-nibbles abs {worst:e}, rel {rel:e} (peak {cpu_peak:e}), wrong-input diff {wrong_diff:e}"
    );
    assert!(
        rel <= 1e-5,
        "nvfp4 all-nibbles relative residual {rel:e} exceeds 1e-5 (abs {worst:e}, peak {cpu_peak:e})"
    );
    assert!(
        wrong_diff > 1.0,
        "discrimination failed: wrong_diff={wrong_diff:e}"
    );
}

/// MXFP8 routed block against the engine's CPU routed block, exercising
/// `mantleCudaMxfp8RoutedMatVecF32` and `factors_dev == None`.
#[test]
fn routed_ffn_mxfp8_matches_the_cpu_moe_block() {
    let experts = 4usize;
    let top_k = 2usize;
    let hidden = 64usize;
    let width = 32usize;

    // Valid finite E4M3 codes (avoid 0x7F/0xFF NaNs) and non-trivial E8M0 exponents.
    let gu_codes: Vec<u8> = (0..experts * 2 * width * hidden)
        .map(|i| {
            let sign = ((i * 7) & 1) << 7;
            let mag = ((i * 13 + 5) % 0x48) as u8;
            (sign as u8) | mag
        })
        .collect();
    let gu_scales: Vec<u8> = (0..experts * 2 * width * hidden / 32)
        .map(|i| 124 + (i % 5) as u8)
        .collect();
    let gu_payload = mcf::encode_native_experts(
        ExpertFormat::MxFp8,
        &[experts as u64, (2 * width) as u64, hidden as u64],
        &gu_codes,
        &gu_scales,
        None,
    )
    .expect("encode mxfp8 gate_up");

    let dn_codes: Vec<u8> = (0..experts * hidden * width)
        .map(|i| {
            let sign = ((i * 11 + 1) & 1) << 7;
            let mag = ((i * 17 + 3) % 0x48) as u8;
            (sign as u8) | mag
        })
        .collect();
    let dn_scales: Vec<u8> = (0..experts * hidden * width / 32)
        .map(|i| 123 + (i % 4) as u8)
        .collect();
    let dn_payload = mcf::encode_native_experts(
        ExpertFormat::MxFp8,
        &[experts as u64, hidden as u64, width as u64],
        &dn_codes,
        &dn_scales,
        None,
    )
    .expect("encode mxfp8 down");

    let router = synthetic_f32(experts, hidden);
    let router_bytes: Vec<u8> = router
        .iter()
        .flat_map(|value| value.to_le_bytes())
        .collect();

    let make_cpu_block = |activation: MoEActivation| MoELayer {
        router: Weight::Dense {
            name: "router".to_string(),
            mat: Mat::from_owned(experts, hidden, ModelDType::F32, router_bytes.clone())
                .expect("router"),
        },
        expert_bias: LoadedVec {
            name: "bias".to_string(),
            dtype: ModelDType::F32,
            values: vec![0.0f32; experts],
        },
        shared: None,
        experts: MoEExperts::Stacked(Box::new(StackedExperts {
            gate_up: StackedMat::Native(
                NativeExpertMat::from_owned(
                    ModelDType::MXFP8,
                    [experts, 2 * width, hidden],
                    gu_payload.clone(),
                )
                .expect("cpu mxfp8 gate_up"),
            ),
            down: StackedMat::Native(
                NativeExpertMat::from_owned(
                    ModelDType::MXFP8,
                    [experts, hidden, width],
                    dn_payload.clone(),
                )
                .expect("cpu mxfp8 down"),
            ),
            experts,
            intermediate: width,
            rows: mantle_engine::runtime::StackedRows::Interleaved,
            gate_up_name: String::new(),
            down_name: String::new(),
        })),
        activation,
        router_score: RouterScore::ExactSigmoid,
        top_k,
        route_scale: 1.0,
        norm_eps: 0.0,
    };

    let x: Vec<f32> = (0..hidden)
        .map(|i| ((i % 13) as f32 * 0.09 - 0.5).cos())
        .collect();

    let cuda = Cuda::new().expect("cuda device");
    let _gpu_guard = mantle_testkit::gpu_lock();
    let blas = Blas::new(&cuda).expect("cublas");
    let d_x = cuda.alloc_from(&x).expect("x");
    let d_router = cuda.alloc_from(&router).expect("router");
    let d_gate_up = NativeExpertWeights::from_payload(
        &cuda,
        ExpertFormat::MxFp8,
        [experts, 2 * width, hidden],
        &gu_payload,
    )
    .expect("device mxfp8 gate_up");
    let d_down = NativeExpertWeights::from_payload(
        &cuda,
        ExpertFormat::MxFp8,
        [experts, hidden, width],
        &dn_payload,
    )
    .expect("device mxfp8 down");
    let mut device_scratch =
        RoutedScratch::new(&cuda, experts, top_k, width, hidden).expect("scratch");
    let mut d_out = cuda.alloc_from(&vec![999.0f32; hidden]).expect("out");

    let cpu_block = make_cpu_block(MoEActivation::SoftcappedSwiglu {
        gate_cap: 12.0,
        up_cap: 8.0,
    });
    let (indices, cpu_out) = run_cpu_moe(&cpu_block, hidden, &x);

    routed_ffn(
        &cuda,
        &blas,
        &d_x,
        &d_router,
        None,
        0,
        &d_gate_up,
        &d_down,
        top_k,
        1.0,
        0.0,
        RouterScore::ExactSigmoid,
        TableGateUpLayout::Interleaved,
        RoutedActivation::SoftcappedSwiglu {
            gate_cap: 12.0,
            up_cap: 8.0,
        },
        &mut device_scratch,
        &mut d_out,
        false,
    )
    .expect("mxfp8 routed ffn");

    let mut got = vec![0.0f32; hidden];
    d_out.download(&cuda, &mut got).expect("download");
    let (device_indices, _) = device_scratch.download_selection(&cuda).expect("selection");
    let cpu_indices: Vec<i32> = indices[..top_k].iter().map(|&i| i as i32).collect();
    assert_eq!(device_indices, cpu_indices);

    let worst = got
        .iter()
        .zip(&cpu_out)
        .map(|(a, b)| (a - b).abs())
        .fold(0.0f32, f32::max);
    let signal = cpu_out.iter().map(|v| v.abs()).fold(0.0f32, f32::max);
    println!("mxfp8 routed block: device vs CPU {worst:e} (signal {signal:e})");
    assert!(signal > 1e-2, "degenerate zero signal in mxfp8 test");
    assert!(
        worst <= 1e-5,
        "mxfp8 device block differs from CPU by {worst:e}"
    );
}

/// Zero-weight / out-of-range slots must be skipped without NaN poisoning
/// from untouched scratch memory, and `out` must be overwritten cleanly.
#[test]
fn routed_kernels_skip_zero_weight_and_overwrite_out() {
    let experts = 3usize;
    let top_k = 3usize;
    let rows = 16usize;
    let cols = 16usize;

    let codes: Vec<u8> = (0..experts * rows * cols / 2)
        .map(|i| (((i * 5 + 2) & 0x0F) << 4) as u8 | ((i * 3 + 1) & 0x0F) as u8)
        .collect();
    let scales = vec![0x38u8; experts * rows * cols / 16];
    let factors = vec![0.5f32, 1.25, 2.0];
    let payload = mcf::encode_native_experts(
        ExpertFormat::NvFp4,
        &[experts as u64, rows as u64, cols as u64],
        &codes,
        &scales,
        Some(&factors),
    )
    .expect("encode nvfp4");

    let cuda = Cuda::new().expect("cuda device");
    let _gpu_guard = mantle_testkit::gpu_lock();
    let d_w = NativeExpertWeights::from_payload(
        &cuda,
        ExpertFormat::NvFp4,
        [experts, rows, cols],
        &payload,
    )
    .expect("weights");

    let x: Vec<f32> = (0..cols).map(|i| (i as f32 + 1.0) * 0.1).collect();
    let d_x = cuda.alloc_from(&x).expect("x");

    // Reference: single-expert matvec for expert 1 scaled by 0.75.
    let mut d_ref = cuda.alloc_f32(rows).expect("ref");
    d_w.matvec(&cuda, 1, &d_x, &mut d_ref).expect("ref matvec");
    let mut ref_out = vec![0.0f32; rows];
    d_ref.download(&cuda, &mut ref_out).expect("download ref");

    // Slot 0: active (expert 1, w=0.75).
    // Slot 1: zero weight with valid expert (must not touch NaN slot).
    // Slot 2: zero weight with out-of-range expert -1.
    let d_indices = cuda.alloc_i32(top_k).expect("indices");
    d_indices
        .upload_i32(&cuda, &[1, 2, -1])
        .expect("upload idx");
    let d_weights = cuda.alloc_from(&[0.75f32, 0.0, 0.0]).expect("weights");
    let mut d_expert_out = cuda
        .alloc_from(&vec![f32::NAN; top_k * rows])
        .expect("nan expert_out");
    let mut d_out = cuda.alloc_from(&vec![f32::NAN; rows]).expect("nan out");

    d_w.routed_matvec(
        &cuda,
        &d_indices,
        &d_weights,
        top_k,
        &d_x,
        0,
        &mut d_expert_out,
    )
    .expect("routed matvec");
    weighted_reduce(&cuda, &mut d_out, &d_expert_out, &d_weights, top_k, rows)
        .expect("weighted reduce");

    let mut got = vec![0.0f32; rows];
    d_out.download(&cuda, &mut got).expect("download out");
    for (i, (&g, &r)) in got.iter().zip(&ref_out).enumerate() {
        let expected = 0.75 * r;
        assert!(g.is_finite(), "non-finite output at {i}: {g}");
        assert!(
            (g - expected).abs() <= 1e-6,
            "row {i}: got {g}, expected {expected}"
        );
    }

    // All-zero weights must overwrite stale output with exact zeros.
    let d_zero_w = cuda.alloc_from(&[0.0f32; 3]).expect("zero weights");
    weighted_reduce(&cuda, &mut d_out, &d_expert_out, &d_zero_w, top_k, rows).expect("zero reduce");
    d_out.download(&cuda, &mut got).expect("download zeros");
    assert!(got.iter().all(|&v| v == 0.0));
}

/// `planned_bytes` must match `byte_len()` byte-for-byte for NVFP4, MXFP8,
/// and `RoutedScratch` so VRAM planner debug assertions never drift.
#[test]
fn planned_bytes_matches_allocated_byte_len() {
    let cuda = Cuda::new().expect("cuda device");
    let _gpu_guard = mantle_testkit::gpu_lock();
    let experts = 6usize;
    let top_k = 3usize;
    let rows = 32usize;
    let cols = 32usize;

    let nv_codes = vec![0u8; experts * rows * cols / 2];
    let nv_scales = vec![0x38u8; experts * rows * cols / 16];
    let nv_factors = vec![1.0f32; experts];
    let nv_payload = mcf::encode_native_experts(
        ExpertFormat::NvFp4,
        &[experts as u64, rows as u64, cols as u64],
        &nv_codes,
        &nv_scales,
        Some(&nv_factors),
    )
    .expect("encode nvfp4");
    let nv_layout = mcf::native_experts_layout(
        ExpertFormat::NvFp4,
        &[experts as u64, rows as u64, cols as u64],
        nv_payload.len(),
    )
    .expect("nvfp4 layout");
    let nv_weights = NativeExpertWeights::from_payload(
        &cuda,
        ExpertFormat::NvFp4,
        [experts, rows, cols],
        &nv_payload,
    )
    .expect("nvfp4 weights");
    assert_eq!(
        NativeExpertWeights::planned_bytes(&nv_layout),
        nv_weights.byte_len()
    );

    let mx_codes = vec![0u8; experts * rows * cols];
    let mx_scales = vec![127u8; experts * rows * cols / 32];
    let mx_payload = mcf::encode_native_experts(
        ExpertFormat::MxFp8,
        &[experts as u64, rows as u64, cols as u64],
        &mx_codes,
        &mx_scales,
        None,
    )
    .expect("encode mxfp8");
    let mx_layout = mcf::native_experts_layout(
        ExpertFormat::MxFp8,
        &[experts as u64, rows as u64, cols as u64],
        mx_payload.len(),
    )
    .expect("mxfp8 layout");
    let mx_weights = NativeExpertWeights::from_payload(
        &cuda,
        ExpertFormat::MxFp8,
        [experts, rows, cols],
        &mx_payload,
    )
    .expect("mxfp8 weights");
    assert_eq!(
        NativeExpertWeights::planned_bytes(&mx_layout),
        mx_weights.byte_len()
    );

    let scratch = RoutedScratch::new(&cuda, experts, top_k, rows, cols).expect("scratch");
    assert_eq!(
        RoutedScratch::planned_bytes(experts, top_k, rows, cols),
        scratch.byte_len()
    );
}

#[test]
fn moe_router_supports_softmax_and_norm_eps() {
    let Ok(cuda) = Cuda::new() else {
        eprintln!("skip: no CUDA device");
        return;
    };
    let _gpu_guard = mantle_testkit::gpu_lock();

    // 1. Softmax with large logits (overflow safety) + bias added to probability.
    let logits = [1000.0f32, 999.0, -1000.0, 998.0];
    let bias = [0.0f32, 0.9, 0.0, 0.0];
    let top_k = 2usize;
    let route_scale = 2.5f32;
    let norm_eps = 1e-6f32;

    let mut cpu_indices = [usize::MAX; 2];
    let mut cpu_weights = [0.0f32; 2];
    mantle_ops::select_routed_experts(
        &logits,
        &bias,
        top_k,
        route_scale,
        norm_eps,
        RouterScore::Softmax,
        &mut cpu_indices,
        &mut cpu_weights,
    )
    .expect("cpu softmax router");

    let mut d_raw = cuda.alloc_from(&logits).expect("raw");
    let d_bias = cuda.alloc_from(&bias).expect("bias");
    let mut d_idx = cuda.alloc_i32(top_k).expect("idx");
    let mut d_w = cuda.alloc_f32(top_k).expect("weights");
    moe_router(
        &cuda,
        &mut d_raw,
        Some(&d_bias),
        bias.len(),
        top_k,
        route_scale,
        norm_eps,
        MOE_ROUTER_SOFTMAX,
        logits.len(),
        &mut d_idx,
        &mut d_w,
    )
    .expect("gpu softmax router");

    let mut gpu_idx = vec![0i32; top_k];
    let mut gpu_w = vec![0.0f32; top_k];
    d_idx.download_i32(&cuda, &mut gpu_idx).expect("dl idx");
    d_w.download(&cuda, &mut gpu_w).expect("dl w");
    assert_eq!(
        gpu_idx,
        cpu_indices.iter().map(|&i| i as i32).collect::<Vec<_>>()
    );
    for (g, c) in gpu_w.iter().zip(&cpu_weights) {
        assert!((g - c).abs() < 1e-6, "softmax weight {g} vs {c}");
    }

    // Discrimination: ExactSigmoid on these same inputs yields different weights.
    let mut sig_indices = [usize::MAX; 2];
    let mut sig_weights = [0.0f32; 2];
    mantle_ops::select_routed_experts(
        &logits,
        &bias,
        top_k,
        route_scale,
        norm_eps,
        RouterScore::ExactSigmoid,
        &mut sig_indices,
        &mut sig_weights,
    )
    .expect("cpu sigmoid router");
    assert!((gpu_w[0] - sig_weights[0]).abs() > 0.1);

    // 2. Nonzero norm_eps under ExactSigmoid.
    let logits2 = [0.5f32, 1.5, -0.2];
    let mut cpu_idx2 = [usize::MAX; 2];
    let mut cpu_w2 = [0.0f32; 2];
    mantle_ops::select_routed_experts(
        &logits2,
        &[0.0; 3],
        2,
        1.0,
        0.25,
        RouterScore::ExactSigmoid,
        &mut cpu_idx2,
        &mut cpu_w2,
    )
    .expect("cpu eps router");
    let mut d_raw2 = cuda.alloc_from(&logits2).expect("raw2");
    moe_router(
        &cuda,
        &mut d_raw2,
        None,
        0,
        2,
        1.0,
        0.25,
        MOE_ROUTER_EXACT_SIGMOID,
        logits2.len(),
        &mut d_idx,
        &mut d_w,
    )
    .expect("gpu eps router");
    d_idx.download_i32(&cuda, &mut gpu_idx).expect("dl idx2");
    d_w.download(&cuda, &mut gpu_w).expect("dl w2");
    assert_eq!(
        gpu_idx,
        cpu_idx2.iter().map(|&i| i as i32).collect::<Vec<_>>()
    );
    for (g, c) in gpu_w.iter().zip(&cpu_w2) {
        assert!((g - c).abs() < 1e-6, "norm_eps weight {g} vs {c}");
    }
}

fn make_table_mat(rows: usize, cols: usize, seed: usize, tq: bool) -> Mat {
    let values: Vec<f32> = (0..rows * cols)
        .map(|i| (((i + 1) * (seed * 17 + 3)) % 97) as f32 * 0.03 - 1.4)
        .collect();
    let (dtype, payload) = if tq {
        mcf::encode_tq_tensor(&values, rows, cols, 64).expect("encode tq")
    } else {
        mcf::encode_nq_tensor(&values, rows, cols, 32).expect("encode nq4")
    };
    Mat::from_owned_raw(rows, cols, dtype, payload).expect("table mat")
}

fn run_cpu_moe(block: &MoELayer, hidden: usize, x: &[f32]) -> (Vec<usize>, Vec<f32>) {
    let experts = block.experts.len();
    let top_k = block.top_k;
    let width = match &block.experts {
        MoEExperts::Separate(list) => list[0].up.rows(),
        MoEExperts::Stacked(stacked) => stacked.intermediate,
    };
    let blocks = hidden.max(width).div_ceil(32).max(1);
    let mut quant_q16: Vec<i16> = vec![0; blocks * 32];
    let mut quant_scales: Vec<f32> = vec![0.0; blocks];
    let mut logits = vec![0.0f32; experts];
    let mut indices = vec![0usize; top_k];
    let mut weights = vec![0.0f32; top_k];
    let mut out = vec![0.0f32; hidden];
    let mut gate_up = vec![0.0f32; 2 * width];
    let mut act = vec![0.0f32; width];
    let mut expert_out = vec![0.0f32; hidden];
    let mut up = vec![0.0f32; width];
    let mut gate = vec![0.0f32; width];
    let mut scratch = MoeScratch {
        logits: &mut logits,
        indices: &mut indices,
        weights: &mut weights,
        out: &mut out,
        gate_up: &mut gate_up,
        act: &mut act,
        expert_out: &mut expert_out,
        up: &mut up,
        gate: &mut gate,
    };
    moe_block(
        block,
        hidden,
        x,
        &mut quant_q16,
        &mut quant_scales,
        &mut scratch,
    )
    .expect("cpu moe_block");
    (indices, out)
}

fn relative(got: &[f32], want: &[f32]) -> f32 {
    let scale = want.iter().fold(0.0f32, |m, v| m.max(v.abs())).max(1e-30);
    let diff = got
        .iter()
        .zip(want)
        .fold(0.0f32, |m, (a, b)| m.max((a - b).abs()));
    diff / scale
}

#[test]
fn routed_table_ffn_matches_cpu_for_separate_and_stacked_experts() {
    let Ok(cuda) = Cuda::new() else {
        eprintln!("skip: no CUDA device");
        return;
    };
    let _gpu_guard = mantle_testkit::gpu_lock();
    let blas = Blas::new(&cuda).expect("cublas");

    let experts = 6usize;
    let top_k = 2usize;
    let hidden = 96usize;
    let width = 64usize;

    let router = synthetic_f32(experts, hidden);
    let router_bytes: Vec<u8> = router.iter().flat_map(|v| v.to_le_bytes()).collect();
    let bias = [0.2f32, -0.1, 0.35, 0.0, -0.25, 0.15];
    let x: Vec<f32> = (0..hidden)
        .map(|i| ((i % 19) as f32 * 0.11 - 0.9).sin() * 0.8)
        .collect();
    let wrong_x: Vec<f32> = x.iter().map(|v| -v * 0.7 + 0.15).collect();

    let d_router = cuda.alloc_from(&router).expect("router");
    let d_bias = cuda.alloc_from(&bias).expect("bias");
    let d_x = cuda.alloc_from(&x).expect("x");
    let d_wrong_x = cuda.alloc_from(&wrong_x).expect("wrong_x");

    // 1. Separate experts mixing nq4-32 and tq-64 with ExactSigmoid + norm_eps + Silu,
    //    plus accumulate=true over a pre-populated output buffer.
    let sep_gates: Vec<Mat> = (0..experts)
        .map(|e| make_table_mat(width, hidden, e + 1, e % 3 == 0))
        .collect();
    let sep_ups: Vec<Mat> = (0..experts)
        .map(|e| make_table_mat(width, hidden, e + 21, false))
        .collect();
    let sep_downs: Vec<Mat> = (0..experts)
        .map(|e| make_table_mat(hidden, width, e + 41, e % 2 == 1))
        .collect();
    let sep_cpu = MoELayer {
        router: Weight::Dense {
            name: "router".to_string(),
            mat: Mat::from_owned(experts, hidden, ModelDType::F32, router_bytes.clone())
                .expect("router"),
        },
        expert_bias: LoadedVec {
            name: "bias".to_string(),
            dtype: ModelDType::F32,
            values: bias.to_vec(),
        },
        shared: None,
        experts: MoEExperts::Separate(
            (0..experts)
                .map(|e| mantle_engine::runtime::MoEExpert {
                    gate: Weight::QuantRaw {
                        name: format!("g{e}"),
                        mat: sep_gates[e].clone(),
                    },
                    up: Weight::QuantRaw {
                        name: format!("u{e}"),
                        mat: sep_ups[e].clone(),
                    },
                    down: Weight::QuantRaw {
                        name: format!("d{e}"),
                        mat: sep_downs[e].clone(),
                    },
                })
                .collect(),
        ),
        activation: MoEActivation::Silu,
        router_score: RouterScore::ExactSigmoid,
        top_k,
        route_scale: 1.5,
        norm_eps: 1e-6,
    };
    let gate_refs: Vec<&Mat> = sep_gates.iter().collect();
    let up_refs: Vec<&Mat> = sep_ups.iter().collect();
    let down_refs: Vec<&Mat> = sep_downs.iter().collect();
    let sep_layout = TableExpertLayout::Separate {
        gate: TableExpertMatrix::from_separate(&cuda, &gate_refs).expect("gpu gate"),
        up: TableExpertMatrix::from_separate(&cuda, &up_refs).expect("gpu up"),
        down: TableExpertMatrix::from_separate(&cuda, &down_refs).expect("gpu down"),
    };
    let mut scratch =
        TableRoutedScratch::new(&cuda, experts, top_k, width, hidden).expect("scratch");
    assert_eq!(
        scratch.byte_len(),
        TableRoutedScratch::planned_bytes(experts, top_k, width, hidden)
    );
    let (_, cpu_sep) = run_cpu_moe(&sep_cpu, hidden, &x);
    let pre_accum: Vec<f32> = (0..hidden).map(|i| (i as f32) * 0.01 - 0.3).collect();
    let mut d_out = cuda.alloc_from(&pre_accum).expect("out");
    routed_table_ffn(
        &cuda,
        &blas,
        &d_x,
        &d_router,
        Some(&d_bias),
        bias.len(),
        &sep_layout,
        top_k,
        1.5,
        1e-6,
        RouterScore::ExactSigmoid,
        RoutedActivation::Silu,
        &mut scratch,
        &mut d_out,
        true,
    )
    .expect("gpu separate table moe");
    let mut got = vec![0.0f32; hidden];
    d_out.download(&cuda, &mut got).expect("dl");
    let want_accum: Vec<f32> = pre_accum.iter().zip(&cpu_sep).map(|(a, b)| a + b).collect();
    let rel = relative(&got, &want_accum);
    let mut d_wrong_out = cuda.alloc_from(&pre_accum).expect("wrong_out");
    routed_table_ffn(
        &cuda,
        &blas,
        &d_wrong_x,
        &d_router,
        Some(&d_bias),
        bias.len(),
        &sep_layout,
        top_k,
        1.5,
        1e-6,
        RouterScore::ExactSigmoid,
        RoutedActivation::Silu,
        &mut scratch,
        &mut d_wrong_out,
        true,
    )
    .expect("gpu wrong x");
    let mut got_wrong = vec![0.0f32; hidden];
    d_wrong_out
        .download(&cuda, &mut got_wrong)
        .expect("dl wrong");
    let wrong_rel = relative(&got_wrong, &want_accum);
    println!("separate nq4+tq (accum): rel {rel:.2e}, wrong x {wrong_rel:.2e}");
    assert!(rel < 5e-3, "separate table moe residual {rel:.2e}");
    assert!(wrong_rel > 50.0 * rel.max(1e-5));

    // 2. Stacked Interleaved (nq4 + tq) with SoftcappedSwiglu, and Stacked Halves with Softmax.
    for (tq, rows_order, score, act, dev_act) in [
        (
            false,
            mantle_engine::runtime::StackedRows::Interleaved,
            RouterScore::ExactSigmoid,
            MoEActivation::SoftcappedSwiglu {
                gate_cap: 4.0,
                up_cap: 25.0,
            },
            RoutedActivation::SoftcappedSwiglu {
                gate_cap: 4.0,
                up_cap: 25.0,
            },
        ),
        (
            true,
            mantle_engine::runtime::StackedRows::Interleaved,
            RouterScore::ExactSigmoid,
            MoEActivation::SoftcappedSwiglu {
                gate_cap: 4.0,
                up_cap: 25.0,
            },
            RoutedActivation::SoftcappedSwiglu {
                gate_cap: 4.0,
                up_cap: 25.0,
            },
        ),
        (
            false,
            mantle_engine::runtime::StackedRows::Halves,
            RouterScore::Softmax,
            MoEActivation::Silu,
            RoutedActivation::Silu,
        ),
    ] {
        let gu_mat = make_table_mat(experts * 2 * width, hidden, 71, tq);
        let dn_mat = make_table_mat(experts * hidden, width, 91, tq);
        let cpu_stacked = MoELayer {
            router: Weight::Dense {
                name: "router".to_string(),
                mat: Mat::from_owned(experts, hidden, ModelDType::F32, router_bytes.clone())
                    .expect("router"),
            },
            expert_bias: LoadedVec {
                name: "bias".to_string(),
                dtype: ModelDType::F32,
                values: bias.to_vec(),
            },
            shared: None,
            experts: MoEExperts::Stacked(Box::new(StackedExperts {
                gate_up: StackedMat::Quant(gu_mat.clone()),
                down: StackedMat::Quant(dn_mat.clone()),
                experts,
                intermediate: width,
                rows: rows_order,
                gate_up_name: String::new(),
                down_name: String::new(),
            })),
            activation: act,
            router_score: score,
            top_k,
            route_scale: 1.0,
            norm_eps: 0.0,
        };
        let layout = TableExpertLayout::Stacked {
            gate_up: TableExpertMatrix::from_stacked(&cuda, &gu_mat, experts, 2 * width)
                .expect("stacked gu"),
            down: TableExpertMatrix::from_stacked(&cuda, &dn_mat, experts, hidden)
                .expect("stacked dn"),
            layout: match rows_order {
                mantle_engine::runtime::StackedRows::Interleaved => TableGateUpLayout::Interleaved,
                mantle_engine::runtime::StackedRows::Halves => TableGateUpLayout::Halves,
            },
        };
        let (_, want) = run_cpu_moe(&cpu_stacked, hidden, &x);
        routed_table_ffn(
            &cuda,
            &blas,
            &d_x,
            &d_router,
            Some(&d_bias),
            bias.len(),
            &layout,
            top_k,
            1.0,
            0.0,
            score,
            dev_act,
            &mut scratch,
            &mut d_out,
            false,
        )
        .expect("gpu stacked table moe");
        d_out.download(&cuda, &mut got).expect("dl stacked");
        let rel = relative(&got, &want);
        routed_table_ffn(
            &cuda,
            &blas,
            &d_wrong_x,
            &d_router,
            Some(&d_bias),
            bias.len(),
            &layout,
            top_k,
            1.0,
            0.0,
            score,
            dev_act,
            &mut scratch,
            &mut d_wrong_out,
            false,
        )
        .expect("gpu stacked wrong");
        d_wrong_out
            .download(&cuda, &mut got_wrong)
            .expect("dl wrong");
        let wrong_rel = relative(&got_wrong, &want);
        println!(
            "stacked tq={tq} {rows_order:?} {score:?}: rel {rel:.2e}, wrong x {wrong_rel:.2e}"
        );
        assert!(rel < 5e-3, "stacked table moe residual {rel:.2e}");
        assert!(wrong_rel > 50.0 * rel.max(1e-5));
    }
}

#[test]
fn routed_table_ffn_batch_matches_single_token_with_expert_collisions() {
    let Ok(cuda) = Cuda::new() else {
        eprintln!("skip: no CUDA device");
        return;
    };
    let _gpu_guard = mantle_testkit::gpu_lock();
    let blas = Blas::new(&cuda).expect("cublas");

    let n = 28usize;
    let experts = 6usize;
    let top_k = 2usize;

    for (label, hidden, width, separate, tq, rows_order, score, act, accumulate) in [
        (
            "separate nq4+tq accum",
            96usize,
            64usize,
            true,
            false,
            TableGateUpLayout::Halves,
            RouterScore::ExactSigmoid,
            RoutedActivation::Silu,
            true,
        ),
        (
            "stacked nq4 interleaved",
            96,
            64,
            false,
            false,
            TableGateUpLayout::Interleaved,
            RouterScore::ExactSigmoid,
            RoutedActivation::SoftcappedSwiglu {
                gate_cap: 4.0,
                up_cap: 25.0,
            },
            false,
        ),
        (
            "stacked tq-64 interleaved",
            96,
            64,
            false,
            true,
            TableGateUpLayout::Interleaved,
            RouterScore::ExactSigmoid,
            RoutedActivation::SoftcappedSwiglu {
                gate_cap: 4.0,
                up_cap: 25.0,
            },
            false,
        ),
        (
            "stacked nq4 halves ragged tail",
            70,
            40,
            false,
            false,
            TableGateUpLayout::Halves,
            RouterScore::Softmax,
            RoutedActivation::Silu,
            false,
        ),
    ] {
        let router = synthetic_f32(experts, hidden);
        let bias = [0.25f32, -0.15, 0.3, -0.05, -0.2, 0.1];
        let xs: Vec<f32> = (0..n * hidden)
            .map(|i| {
                let tok = i / hidden;
                let col = i % hidden;
                (((tok * 7 + col * 3 + 1) % 31) as f32 * 0.09 - 1.35).sin() * 0.75
            })
            .collect();
        let pre_accum: Vec<f32> = (0..n * hidden)
            .map(|i| ((i % 23) as f32) * 0.02 - 0.2)
            .collect();

        let layout = if separate {
            let gates: Vec<Mat> = (0..experts)
                .map(|e| make_table_mat(width, hidden, e + 1, e % 3 == 0))
                .collect();
            let ups: Vec<Mat> = (0..experts)
                .map(|e| make_table_mat(width, hidden, e + 21, false))
                .collect();
            let downs: Vec<Mat> = (0..experts)
                .map(|e| make_table_mat(hidden, width, e + 41, e % 2 == 1))
                .collect();
            let g_refs: Vec<&Mat> = gates.iter().collect();
            let u_refs: Vec<&Mat> = ups.iter().collect();
            let d_refs: Vec<&Mat> = downs.iter().collect();
            TableExpertLayout::Separate {
                gate: TableExpertMatrix::from_separate(&cuda, &g_refs).expect("gate"),
                up: TableExpertMatrix::from_separate(&cuda, &u_refs).expect("up"),
                down: TableExpertMatrix::from_separate(&cuda, &d_refs).expect("down"),
            }
        } else {
            let gu_mat = make_table_mat(experts * 2 * width, hidden, 71, tq);
            let dn_mat = make_table_mat(experts * hidden, width, 91, tq);
            TableExpertLayout::Stacked {
                gate_up: TableExpertMatrix::from_stacked(&cuda, &gu_mat, experts, 2 * width)
                    .expect("gu"),
                down: TableExpertMatrix::from_stacked(&cuda, &dn_mat, experts, hidden).expect("dn"),
                layout: rows_order,
            }
        };

        let d_router = cuda.alloc_from(&router).expect("router");
        let d_bias = cuda.alloc_from(&bias).expect("bias");
        let d_xs = cuda.alloc_from(&xs).expect("xs");
        let mut d_batch_out = if accumulate {
            cuda.alloc_from(&pre_accum).expect("pre_accum")
        } else {
            cuda.alloc_from(&vec![999.0f32; n * hidden]).expect("dirty")
        };
        let mut batch_scratch = TableRoutedBatchScratch::default();
        routed_table_ffn_batch(
            &cuda,
            &blas,
            &d_xs,
            &d_router,
            Some(&d_bias),
            bias.len(),
            &layout,
            top_k,
            1.25,
            1e-6,
            score,
            act,
            &mut batch_scratch,
            &mut d_batch_out,
            n,
            accumulate,
        )
        .expect("batched table moe");

        let mut got_batch = vec![0.0f32; n * hidden];
        d_batch_out.download(&cuda, &mut got_batch).expect("dl");

        let mut single_scratch =
            TableRoutedScratch::new(&cuda, experts, top_k, width, hidden).expect("scratch");
        let mut want_all = vec![0.0f32; n * hidden];
        for tok in 0..n {
            let d_x = cuda
                .alloc_from(&xs[tok * hidden..(tok + 1) * hidden])
                .expect("row x");
            let mut d_out = if accumulate {
                cuda.alloc_from(&pre_accum[tok * hidden..(tok + 1) * hidden])
                    .expect("row accum")
            } else {
                cuda.alloc_from(&vec![-777.0f32; hidden]).expect("row out")
            };
            routed_table_ffn(
                &cuda,
                &blas,
                &d_x,
                &d_router,
                Some(&d_bias),
                bias.len(),
                &layout,
                top_k,
                1.25,
                1e-6,
                score,
                act,
                &mut single_scratch,
                &mut d_out,
                accumulate,
            )
            .expect("single table moe");
            d_out
                .download(&cuda, &mut want_all[tok * hidden..(tok + 1) * hidden])
                .expect("dl row");
        }

        let mut worst = 0.0f32;
        let mut wrong_row = f32::INFINITY;
        for tok in 0..n {
            let got_row = &got_batch[tok * hidden..(tok + 1) * hidden];
            let want_row = &want_all[tok * hidden..(tok + 1) * hidden];
            let other_tok = (tok + 1) % n;
            let other_row = &want_all[other_tok * hidden..(other_tok + 1) * hidden];
            worst = worst.max(relative(got_row, want_row));
            wrong_row = wrong_row.min(relative(got_row, other_row));
        }
        println!("table batch [{label}] n={n}: residual {worst:.2e}, wrong row {wrong_row:.2e}");
        assert!(
            worst < 1e-5,
            "{label}: batch vs single residual {worst:.2e}"
        );
        assert!(
            wrong_row > 100.0 * worst.max(1e-6),
            "{label}: insufficient discrimination ({worst:.2e} vs {wrong_row:.2e})"
        );
    }

    // Exercise internal chunking (n > MOE_BATCH_MAX_CHUNK) with accumulate=true.
    let chunk_n = MOE_BATCH_MAX_CHUNK + 5;
    let hidden = 32usize;
    let width = 32usize;
    let router = synthetic_f32(experts, hidden);
    let gu_mat = make_table_mat(experts * 2 * width, hidden, 101, false);
    let dn_mat = make_table_mat(experts * hidden, width, 131, false);
    let layout = TableExpertLayout::Stacked {
        gate_up: TableExpertMatrix::from_stacked(&cuda, &gu_mat, experts, 2 * width)
            .expect("chunk gu"),
        down: TableExpertMatrix::from_stacked(&cuda, &dn_mat, experts, hidden).expect("chunk dn"),
        layout: TableGateUpLayout::Interleaved,
    };
    let xs: Vec<f32> = (0..chunk_n * hidden)
        .map(|i| (((i * 7 + 3) % 29) as f32 * 0.08 - 1.1).sin() * 0.6)
        .collect();
    let pre: Vec<f32> = (0..chunk_n * hidden)
        .map(|i| ((i % 17) as f32) * 0.03 - 0.25)
        .collect();
    let d_router = cuda.alloc_from(&router).expect("router");
    let d_xs = cuda.alloc_from(&xs).expect("xs");
    let mut d_out = cuda.alloc_from(&pre).expect("pre");
    let mut batch_scratch = TableRoutedBatchScratch::default();
    routed_table_ffn_batch(
        &cuda,
        &blas,
        &d_xs,
        &d_router,
        None,
        0,
        &layout,
        top_k,
        1.0,
        0.0,
        RouterScore::ExactSigmoid,
        RoutedActivation::Silu,
        &mut batch_scratch,
        &mut d_out,
        chunk_n,
        true,
    )
    .expect("chunked table batch");
    let mut got = vec![0.0f32; chunk_n * hidden];
    d_out.download(&cuda, &mut got).expect("dl chunked");
    let mut single_scratch =
        TableRoutedScratch::new(&cuda, experts, top_k, width, hidden).expect("scratch");
    for tok in [
        0usize,
        MOE_BATCH_MAX_CHUNK - 1,
        MOE_BATCH_MAX_CHUNK,
        chunk_n - 1,
    ] {
        let d_x = cuda
            .alloc_from(&xs[tok * hidden..(tok + 1) * hidden])
            .expect("x");
        let mut d_row = cuda
            .alloc_from(&pre[tok * hidden..(tok + 1) * hidden])
            .expect("pre row");
        routed_table_ffn(
            &cuda,
            &blas,
            &d_x,
            &d_router,
            None,
            0,
            &layout,
            top_k,
            1.0,
            0.0,
            RouterScore::ExactSigmoid,
            RoutedActivation::Silu,
            &mut single_scratch,
            &mut d_row,
            true,
        )
        .expect("single");
        let mut want = vec![0.0f32; hidden];
        d_row.download(&cuda, &mut want).expect("dl single");
        let rel = relative(&got[tok * hidden..(tok + 1) * hidden], &want);
        assert!(rel < 1e-5, "chunked table tok={tok}: residual {rel:.2e}");
    }

    // Exercise sync-free small-batch direct path (n = 1, 4, 8) against single-token.
    for small_n in [1usize, 4, 8] {
        for accumulate in [false, true] {
            let d_xs_small = cuda.alloc_from(&xs[..small_n * hidden]).expect("xs");
            let mut d_out_small = if accumulate {
                cuda.alloc_from(&pre[..small_n * hidden]).expect("pre")
            } else {
                cuda.alloc_from(&vec![999.0f32; small_n * hidden])
                    .expect("dirty")
            };
            routed_table_ffn_batch(
                &cuda,
                &blas,
                &d_xs_small,
                &d_router,
                None,
                0,
                &layout,
                top_k,
                1.0,
                0.0,
                RouterScore::ExactSigmoid,
                RoutedActivation::Silu,
                &mut batch_scratch,
                &mut d_out_small,
                small_n,
                accumulate,
            )
            .expect("small table batch");
            let mut got_small = vec![0.0f32; small_n * hidden];
            d_out_small.download(&cuda, &mut got_small).expect("dl");
            for tok in 0..small_n {
                let d_x = cuda
                    .alloc_from(&xs[tok * hidden..(tok + 1) * hidden])
                    .expect("x");
                let mut d_row = if accumulate {
                    cuda.alloc_from(&pre[tok * hidden..(tok + 1) * hidden])
                        .expect("pre row")
                } else {
                    cuda.alloc_f32(hidden).expect("row")
                };
                routed_table_ffn(
                    &cuda,
                    &blas,
                    &d_x,
                    &d_router,
                    None,
                    0,
                    &layout,
                    top_k,
                    1.0,
                    0.0,
                    RouterScore::ExactSigmoid,
                    RoutedActivation::Silu,
                    &mut single_scratch,
                    &mut d_row,
                    accumulate,
                )
                .expect("single");
                let mut want = vec![0.0f32; hidden];
                d_row.download(&cuda, &mut want).expect("dl single");
                let rel = relative(&got_small[tok * hidden..(tok + 1) * hidden], &want);
                assert!(
                    rel < 1e-5,
                    "small table n={small_n} accum={accumulate} tok={tok}: residual {rel:.2e}"
                );
            }
        }
    }
}

#[test]
fn routed_ffn_batch_matches_single_token_for_nvfp4_and_mxfp8() {
    let Ok(cuda) = Cuda::new() else {
        eprintln!("skip: no CUDA device");
        return;
    };
    let _gpu_guard = mantle_testkit::gpu_lock();
    let blas = Blas::new(&cuda).expect("cublas");

    let n = 28usize;
    let experts = 4usize;
    let top_k = 2usize;
    let hidden = 64usize;
    let width = 32usize;

    let router = synthetic_f32(experts, hidden);
    let bias = [0.2f32, -0.1, 0.35, -0.25];
    let xs: Vec<f32> = (0..n * hidden)
        .map(|i| {
            let tok = i / hidden;
            let col = i % hidden;
            (((tok * 5 + col * 7 + 3) % 29) as f32 * 0.08 - 1.1).cos() * 0.7
        })
        .collect();
    let d_router = cuda.alloc_from(&router).expect("router");
    let d_bias = cuda.alloc_from(&bias).expect("bias");
    let d_xs = cuda.alloc_from(&xs).expect("xs");

    let nv_gu_codes: Vec<u8> = (0..experts * 2 * width * hidden / 2)
        .map(|i| {
            let hi = ((i.wrapping_mul(37) ^ (i >> 3).wrapping_mul(13) ^ 5) & 0x0F) as u8;
            let lo = ((i.wrapping_mul(29) ^ (i >> 4).wrapping_mul(17) ^ 9) & 0x0F) as u8;
            (hi << 4) | lo
        })
        .collect();
    let nv_gu_scales: Vec<u8> = (0..experts * 2 * width * hidden / 16)
        .map(|i| 0x30 + ((i * 7) % 12) as u8)
        .collect();
    let nv_gu_factors: Vec<f32> = (0..experts).map(|e| 1.0 - 0.1 * e as f32).collect();
    let nv_gu = NativeExpertWeights::from_payload(
        &cuda,
        ExpertFormat::NvFp4,
        [experts, 2 * width, hidden],
        &mcf::encode_native_experts(
            ExpertFormat::NvFp4,
            &[experts as u64, (2 * width) as u64, hidden as u64],
            &nv_gu_codes,
            &nv_gu_scales,
            Some(&nv_gu_factors),
        )
        .expect("nv gu"),
    )
    .expect("d nv gu");
    let nv_dn_codes: Vec<u8> = (0..experts * hidden * width / 2)
        .map(|i| {
            let hi = ((i.wrapping_mul(41) ^ (i >> 3).wrapping_mul(19) ^ 3) & 0x0F) as u8;
            let lo = ((i.wrapping_mul(31) ^ (i >> 4).wrapping_mul(23) ^ 7) & 0x0F) as u8;
            (hi << 4) | lo
        })
        .collect();
    let nv_dn_scales: Vec<u8> = (0..experts * hidden * width / 16)
        .map(|i| 0x2C + ((i * 5) % 12) as u8)
        .collect();
    let nv_dn_factors: Vec<f32> = (0..experts).map(|e| 0.75 + 0.05 * e as f32).collect();
    let nv_dn = NativeExpertWeights::from_payload(
        &cuda,
        ExpertFormat::NvFp4,
        [experts, hidden, width],
        &mcf::encode_native_experts(
            ExpertFormat::NvFp4,
            &[experts as u64, hidden as u64, width as u64],
            &nv_dn_codes,
            &nv_dn_scales,
            Some(&nv_dn_factors),
        )
        .expect("nv dn"),
    )
    .expect("d nv dn");

    let mx_gu_codes: Vec<u8> = (0..experts * 2 * width * hidden)
        .map(|i| ((((i * 7) & 1) << 7) as u8) | (((i * 13 + 5) % 0x48) as u8))
        .collect();
    let mx_gu_scales: Vec<u8> = (0..experts * 2 * width * hidden / 32)
        .map(|i| 124 + (i % 5) as u8)
        .collect();
    let mx_gu = NativeExpertWeights::from_payload(
        &cuda,
        ExpertFormat::MxFp8,
        [experts, 2 * width, hidden],
        &mcf::encode_native_experts(
            ExpertFormat::MxFp8,
            &[experts as u64, (2 * width) as u64, hidden as u64],
            &mx_gu_codes,
            &mx_gu_scales,
            None,
        )
        .expect("mx gu"),
    )
    .expect("d mx gu");
    let mx_dn_codes: Vec<u8> = (0..experts * hidden * width)
        .map(|i| ((((i * 11 + 1) & 1) << 7) as u8) | (((i * 17 + 3) % 0x48) as u8))
        .collect();
    let mx_dn_scales: Vec<u8> = (0..experts * hidden * width / 32)
        .map(|i| 123 + (i % 4) as u8)
        .collect();
    let mx_dn = NativeExpertWeights::from_payload(
        &cuda,
        ExpertFormat::MxFp8,
        [experts, hidden, width],
        &mcf::encode_native_experts(
            ExpertFormat::MxFp8,
            &[experts as u64, hidden as u64, width as u64],
            &mx_dn_codes,
            &mx_dn_scales,
            None,
        )
        .expect("mx dn"),
    )
    .expect("d mx dn");

    let mut batch_scratch = NativeRoutedBatchScratch::default();
    let mut single_scratch =
        RoutedScratch::new(&cuda, experts, top_k, width, hidden).expect("scratch");
    for (label, gu, dn, act) in [
        ("nvfp4 silu", &nv_gu, &nv_dn, RoutedActivation::Silu),
        (
            "nvfp4 softcapped",
            &nv_gu,
            &nv_dn,
            RoutedActivation::SoftcappedSwiglu {
                gate_cap: 12.0,
                up_cap: 8.0,
            },
        ),
        (
            "mxfp8 softcapped",
            &mx_gu,
            &mx_dn,
            RoutedActivation::SoftcappedSwiglu {
                gate_cap: 12.0,
                up_cap: 8.0,
            },
        ),
    ] {
        let mut d_batch_out = cuda.alloc_from(&vec![999.0f32; n * hidden]).expect("dirty");
        routed_ffn_batch(
            &cuda,
            &blas,
            &d_xs,
            &d_router,
            Some(&d_bias),
            bias.len(),
            gu,
            dn,
            top_k,
            1.0,
            1e-6,
            RouterScore::ExactSigmoid,
            TableGateUpLayout::Interleaved,
            act,
            &mut batch_scratch,
            &mut d_batch_out,
            n,
            false,
        )
        .expect("batched native moe");
        let mut got_batch = vec![0.0f32; n * hidden];
        d_batch_out.download(&cuda, &mut got_batch).expect("dl");

        let mut want_all = vec![0.0f32; n * hidden];
        for tok in 0..n {
            let d_x = cuda
                .alloc_from(&xs[tok * hidden..(tok + 1) * hidden])
                .expect("row x");
            let mut d_out = cuda.alloc_from(&vec![-777.0f32; hidden]).expect("row out");
            routed_ffn(
                &cuda,
                &blas,
                &d_x,
                &d_router,
                Some(&d_bias),
                bias.len(),
                gu,
                dn,
                top_k,
                1.0,
                1e-6,
                RouterScore::ExactSigmoid,
                TableGateUpLayout::Interleaved,
                act,
                &mut single_scratch,
                &mut d_out,
                false,
            )
            .expect("single native moe");
            d_out
                .download(&cuda, &mut want_all[tok * hidden..(tok + 1) * hidden])
                .expect("dl row");
        }

        let mut worst = 0.0f32;
        let mut wrong_row = f32::INFINITY;
        for tok in 0..n {
            let got_row = &got_batch[tok * hidden..(tok + 1) * hidden];
            let want_row = &want_all[tok * hidden..(tok + 1) * hidden];
            let other_tok = (tok + 1) % n;
            let other_row = &want_all[other_tok * hidden..(other_tok + 1) * hidden];
            worst = worst.max(relative(got_row, want_row));
            wrong_row = wrong_row.min(relative(got_row, other_row));
        }
        println!("native batch [{label}] n={n}: residual {worst:.2e}, wrong row {wrong_row:.2e}");
        assert!(
            worst < 1e-5,
            "{label}: batch vs single residual {worst:.2e}"
        );
        assert!(
            wrong_row > 100.0 * worst.max(1e-6),
            "{label}: insufficient discrimination ({worst:.2e} vs {wrong_row:.2e})"
        );
    }

    // Exercise internal chunking (n > MOE_BATCH_MAX_CHUNK) for native experts.
    let chunk_n = MOE_BATCH_MAX_CHUNK + 5;
    let chunk_xs: Vec<f32> = (0..chunk_n * hidden)
        .map(|i| (((i * 11 + 5) % 31) as f32 * 0.07 - 1.05).sin() * 0.6)
        .collect();
    let d_chunk_xs = cuda.alloc_from(&chunk_xs).expect("chunk xs");
    let mut d_chunk_out = cuda
        .alloc_from(&vec![999.0f32; chunk_n * hidden])
        .expect("chunk out");
    routed_ffn_batch(
        &cuda,
        &blas,
        &d_chunk_xs,
        &d_router,
        Some(&d_bias),
        bias.len(),
        &nv_gu,
        &nv_dn,
        top_k,
        1.0,
        1e-6,
        RouterScore::ExactSigmoid,
        TableGateUpLayout::Interleaved,
        RoutedActivation::Silu,
        &mut batch_scratch,
        &mut d_chunk_out,
        chunk_n,
        false,
    )
    .expect("chunked native batch");
    let mut got = vec![0.0f32; chunk_n * hidden];
    d_chunk_out.download(&cuda, &mut got).expect("dl chunked");
    for tok in [
        0usize,
        MOE_BATCH_MAX_CHUNK - 1,
        MOE_BATCH_MAX_CHUNK,
        chunk_n - 1,
    ] {
        let d_x = cuda
            .alloc_from(&chunk_xs[tok * hidden..(tok + 1) * hidden])
            .expect("x");
        let mut d_row = cuda.alloc_f32(hidden).expect("row");
        routed_ffn(
            &cuda,
            &blas,
            &d_x,
            &d_router,
            Some(&d_bias),
            bias.len(),
            &nv_gu,
            &nv_dn,
            top_k,
            1.0,
            1e-6,
            RouterScore::ExactSigmoid,
            TableGateUpLayout::Interleaved,
            RoutedActivation::Silu,
            &mut single_scratch,
            &mut d_row,
            false,
        )
        .expect("single");
        let mut want = vec![0.0f32; hidden];
        d_row.download(&cuda, &mut want).expect("dl single");
        let rel = relative(&got[tok * hidden..(tok + 1) * hidden], &want);
        assert!(rel < 1e-5, "chunked native tok={tok}: residual {rel:.2e}");
    }

    // Exercise sync-free small-batch direct path (n = 1, 4, 8) for both NVFP4 and MXFP8.
    for (label, gu, dn) in [("nvfp4", &nv_gu, &nv_dn), ("mxfp8", &mx_gu, &mx_dn)] {
        for small_n in [1usize, 4, 8] {
            let mut d_out_small = cuda
                .alloc_from(&vec![999.0f32; small_n * hidden])
                .expect("dirty");
            routed_ffn_batch(
                &cuda,
                &blas,
                &d_xs,
                &d_router,
                Some(&d_bias),
                bias.len(),
                gu,
                dn,
                top_k,
                1.0,
                1e-6,
                RouterScore::ExactSigmoid,
                TableGateUpLayout::Interleaved,
                RoutedActivation::SoftcappedSwiglu {
                    gate_cap: 12.0,
                    up_cap: 8.0,
                },
                &mut batch_scratch,
                &mut d_out_small,
                small_n,
                false,
            )
            .expect("small native batch");
            let mut got_small = vec![0.0f32; small_n * hidden];
            d_out_small.download(&cuda, &mut got_small).expect("dl");
            for tok in 0..small_n {
                let d_x = cuda
                    .alloc_from(&xs[tok * hidden..(tok + 1) * hidden])
                    .expect("row x");
                let mut d_row = cuda.alloc_f32(hidden).expect("row out");
                routed_ffn(
                    &cuda,
                    &blas,
                    &d_x,
                    &d_router,
                    Some(&d_bias),
                    bias.len(),
                    gu,
                    dn,
                    top_k,
                    1.0,
                    1e-6,
                    RouterScore::ExactSigmoid,
                    TableGateUpLayout::Interleaved,
                    RoutedActivation::SoftcappedSwiglu {
                        gate_cap: 12.0,
                        up_cap: 8.0,
                    },
                    &mut single_scratch,
                    &mut d_row,
                    false,
                )
                .expect("single");
                let mut want = vec![0.0f32; hidden];
                d_row.download(&cuda, &mut want).expect("dl row");
                let rel = relative(&got_small[tok * hidden..(tok + 1) * hidden], &want);
                assert!(
                    rel < 1e-5,
                    "{label} small batch n={small_n} tok={tok}: residual {rel:.2e}"
                );
            }
        }
    }
}

#[test]
fn routed_ffn_batch_mma_bf16_matches_single_token() {
    let Ok(cuda) = Cuda::new() else {
        eprintln!("skip: no CUDA device");
        return;
    };
    if !native_mma_supported() {
        eprintln!("skip: GPU < sm_80");
        return;
    }
    let _gpu_guard = mantle_testkit::gpu_lock();
    let blas = Blas::new(&cuda).expect("cublas");

    let experts = 4usize;
    let top_k = 2usize;
    let hidden = 128usize;
    let width = 128usize;
    let max_n = 72usize;

    let router = synthetic_f32(experts, hidden);
    let bias = [0.2f32, -0.1, 0.35, -0.25];
    let xs: Vec<f32> = (0..max_n * hidden)
        .map(|i| {
            let tok = i / hidden;
            let col = i % hidden;
            (((tok * 5 + col * 7 + 3) % 29) as f32 * 0.08 - 1.1).cos() * 0.7
        })
        .collect();
    let d_router = cuda.alloc_from(&router).expect("router");
    let d_bias = cuda.alloc_from(&bias).expect("bias");
    let d_xs = cuda.alloc_from(&xs).expect("xs");

    let nv_gu_codes: Vec<u8> = (0..experts * 2 * width * hidden / 2)
        .map(|i| {
            let hi = ((i.wrapping_mul(37) ^ (i >> 3).wrapping_mul(13) ^ 5) & 0x0F) as u8;
            let lo = ((i.wrapping_mul(29) ^ (i >> 4).wrapping_mul(17) ^ 9) & 0x0F) as u8;
            (hi << 4) | lo
        })
        .collect();
    let nv_gu_scales: Vec<u8> = (0..experts * 2 * width * hidden / 16)
        .map(|i| 0x30 + ((i * 7) % 12) as u8)
        .collect();
    let nv_gu_factors: Vec<f32> = (0..experts).map(|e| 1.0 - 0.1 * e as f32).collect();
    let nv_gu = NativeExpertWeights::from_payload(
        &cuda,
        ExpertFormat::NvFp4,
        [experts, 2 * width, hidden],
        &mcf::encode_native_experts(
            ExpertFormat::NvFp4,
            &[experts as u64, (2 * width) as u64, hidden as u64],
            &nv_gu_codes,
            &nv_gu_scales,
            Some(&nv_gu_factors),
        )
        .expect("nv gu"),
    )
    .expect("d nv gu");
    let nv_dn_codes: Vec<u8> = (0..experts * hidden * width / 2)
        .map(|i| {
            let hi = ((i.wrapping_mul(41) ^ (i >> 3).wrapping_mul(19) ^ 3) & 0x0F) as u8;
            let lo = ((i.wrapping_mul(31) ^ (i >> 4).wrapping_mul(23) ^ 7) & 0x0F) as u8;
            (hi << 4) | lo
        })
        .collect();
    let nv_dn_scales: Vec<u8> = (0..experts * hidden * width / 16)
        .map(|i| 0x2C + ((i * 5) % 12) as u8)
        .collect();
    let nv_dn_factors: Vec<f32> = (0..experts).map(|e| 0.75 + 0.05 * e as f32).collect();
    let nv_dn = NativeExpertWeights::from_payload(
        &cuda,
        ExpertFormat::NvFp4,
        [experts, hidden, width],
        &mcf::encode_native_experts(
            ExpertFormat::NvFp4,
            &[experts as u64, hidden as u64, width as u64],
            &nv_dn_codes,
            &nv_dn_scales,
            Some(&nv_dn_factors),
        )
        .expect("nv dn"),
    )
    .expect("d nv dn");

    let mx_gu_codes: Vec<u8> = (0..experts * 2 * width * hidden)
        .map(|i| ((((i * 7) & 1) << 7) as u8) | (((i * 13 + 5) % 0x48) as u8))
        .collect();
    let mx_gu_scales: Vec<u8> = (0..experts * 2 * width * hidden / 32)
        .map(|i| 124 + (i % 5) as u8)
        .collect();
    let mx_gu = NativeExpertWeights::from_payload(
        &cuda,
        ExpertFormat::MxFp8,
        [experts, 2 * width, hidden],
        &mcf::encode_native_experts(
            ExpertFormat::MxFp8,
            &[experts as u64, (2 * width) as u64, hidden as u64],
            &mx_gu_codes,
            &mx_gu_scales,
            None,
        )
        .expect("mx gu"),
    )
    .expect("d mx gu");
    let mx_dn_codes: Vec<u8> = (0..experts * hidden * width)
        .map(|i| ((((i * 11) & 1) << 7) as u8) | (((i * 17 + 3) % 0x48) as u8))
        .collect();
    let mx_dn_scales: Vec<u8> = (0..experts * hidden * width / 32)
        .map(|i| 123 + (i % 5) as u8)
        .collect();
    let mx_dn = NativeExpertWeights::from_payload(
        &cuda,
        ExpertFormat::MxFp8,
        [experts, hidden, width],
        &mcf::encode_native_experts(
            ExpertFormat::MxFp8,
            &[experts as u64, hidden as u64, width as u64],
            &mx_dn_codes,
            &mx_dn_scales,
            None,
        )
        .expect("mx dn"),
    )
    .expect("d mx dn");

    let mut single_scratch =
        RoutedScratch::new(&cuda, experts, top_k, width, hidden).expect("single scratch");
    let mut batch_scratch = NativeRoutedBatchScratch::default();
    let bf16_round_f32 = |src: &[f32]| -> Vec<f32> {
        src.iter()
            .map(|&v| {
                let bits = v.to_bits();
                f32::from_bits(bits.wrapping_add(0x7FFF_u32 + ((bits >> 16) & 1)) & 0xFFFF_0000)
            })
            .collect()
    };

    // Compare MMA batch against single-token FP32 fed BF16-rounded `x` so
    // the residual isolates `act_bf16` rounding from decode/index errors.
    for (label, gu, dn, gu_layout, act) in [
        (
            "nvfp4 interleaved silu",
            &nv_gu,
            &nv_dn,
            TableGateUpLayout::Interleaved,
            RoutedActivation::Silu,
        ),
        (
            "nvfp4 interleaved softcap",
            &nv_gu,
            &nv_dn,
            TableGateUpLayout::Interleaved,
            RoutedActivation::SoftcappedSwiglu {
                gate_cap: 4.0,
                up_cap: 25.0,
            },
        ),
        (
            "nvfp4 halves softcap",
            &nv_gu,
            &nv_dn,
            TableGateUpLayout::Halves,
            RoutedActivation::SoftcappedSwiglu {
                gate_cap: 4.0,
                up_cap: 25.0,
            },
        ),
        (
            "mxfp8 interleaved silu",
            &mx_gu,
            &mx_dn,
            TableGateUpLayout::Interleaved,
            RoutedActivation::Silu,
        ),
        (
            "mxfp8 halves softcap",
            &mx_gu,
            &mx_dn,
            TableGateUpLayout::Halves,
            RoutedActivation::SoftcappedSwiglu {
                gate_cap: 4.0,
                up_cap: 25.0,
            },
        ),
    ] {
        let mut want_all = vec![0.0f32; max_n * hidden];
        for tok in 0..max_n {
            let x_bf16_f32 = bf16_round_f32(&xs[tok * hidden..(tok + 1) * hidden]);
            let d_x = cuda.alloc_from(&x_bf16_f32).expect("row x");
            let mut d_out = cuda.alloc_f32(hidden).expect("row out");
            routed_ffn(
                &cuda,
                &blas,
                &d_x,
                &d_router,
                Some(&d_bias),
                bias.len(),
                gu,
                dn,
                top_k,
                1.0,
                1e-6,
                RouterScore::ExactSigmoid,
                gu_layout,
                act,
                &mut single_scratch,
                &mut d_out,
                false,
            )
            .expect("single");
            d_out
                .download(&cuda, &mut want_all[tok * hidden..(tok + 1) * hidden])
                .expect("dl row");
        }

        for n in [11usize, 33, 72] {
            let mut d_batch_out = cuda.alloc_from(&vec![999.0f32; n * hidden]).expect("dirty");
            routed_ffn_batch(
                &cuda,
                &blas,
                &d_xs,
                &d_router,
                Some(&d_bias),
                bias.len(),
                gu,
                dn,
                top_k,
                1.0,
                1e-6,
                RouterScore::ExactSigmoid,
                gu_layout,
                act,
                &mut batch_scratch,
                &mut d_batch_out,
                n,
                false,
            )
            .expect("mma batch");
            let mut got = vec![0.0f32; n * hidden];
            d_batch_out.download(&cuda, &mut got).expect("dl");
            let mut worst = 0.0f32;
            let mut wrong_row = f32::INFINITY;
            for tok in 0..n {
                let g = &got[tok * hidden..(tok + 1) * hidden];
                let w = &want_all[tok * hidden..(tok + 1) * hidden];
                let other = &want_all[((tok + 1) % n) * hidden..(((tok + 1) % n) + 1) * hidden];
                worst = worst.max(relative(g, w));
                wrong_row = wrong_row.min(relative(g, other));
            }
            println!("native mma [{label}] n={n}: residual {worst:.2e}, wrong row {wrong_row:.2e}");
            assert!(
                worst < 1.5e-2,
                "{label} n={n}: mma bf16 vs fp32 residual {worst:.2e}"
            );
            assert!(
                wrong_row > 4.0 * worst.max(1e-3),
                "{label} n={n}: insufficient discrimination ({worst:.2e} vs {wrong_row:.2e})"
            );
        }
    }
}

#[test]
fn routed_table_ffn_multi_row_and_halfwarp_paths_match_cpu() {
    let Ok(cuda) = Cuda::new() else {
        eprintln!("skip: no CUDA device");
        return;
    };
    let _gpu_guard = mantle_testkit::gpu_lock();
    let blas = Blas::new(&cuda).expect("cublas");

    let experts = 4usize;
    // 1. Multiple-of-32 cols against CPU `moe_block` (CPU quant matvec
    //    requires `cols % 32 == 0`), exercising `kRows = 2` on both
    //    `gate_up` and `down`, half-warp (`bpr <= 16`), general multi-row
    //    (`bpr > 16`), odd `top_k`, `top_k = 1`, mixed nq4+tq, and `accumulate`.
    let cases = [
        // (label, hidden, width, top_k, separate, tq, accumulate)
        (
            "sep bpr16 odd-topk mix",
            544usize,
            512usize,
            3usize,
            true,
            false,
            true,
        ),
        ("sep 288x512", 512, 288, 2, true, false, false),
        ("stk tq bpr16 even-topk", 544, 512, 4, false, true, false),
        (
            "stk nq4 bpr18 general-multi",
            544,
            576,
            2,
            false,
            false,
            true,
        ),
        ("stk nq4 topk1 fallback", 544, 512, 1, false, false, false),
    ];

    for (label, hidden, width, top_k, separate, tq, accumulate) in cases {
        let router = synthetic_f32(experts, hidden);
        let router_bytes: Vec<u8> = router.iter().flat_map(|v| v.to_le_bytes()).collect();
        let bias = [0.25f32, -0.1, 0.3, -0.2];
        let x: Vec<f32> = (0..hidden)
            .map(|i| ((i % 23) as f32 * 0.09 - 1.0).sin() * 0.75)
            .collect();
        let wrong_x: Vec<f32> = x.iter().map(|v| -v * 0.65 + 0.12).collect();

        let (cpu_experts, dev_layout) = if separate {
            let gates: Vec<Mat> = (0..experts)
                .map(|e| make_table_mat(width, hidden, e + 3, e % 2 == 1))
                .collect();
            let ups: Vec<Mat> = (0..experts)
                .map(|e| make_table_mat(width, hidden, e + 17, false))
                .collect();
            let downs: Vec<Mat> = (0..experts)
                .map(|e| make_table_mat(hidden, width, e + 31, e % 2 == 1))
                .collect();
            let g_refs: Vec<&Mat> = gates.iter().collect();
            let u_refs: Vec<&Mat> = ups.iter().collect();
            let d_refs: Vec<&Mat> = downs.iter().collect();
            let dev = TableExpertLayout::Separate {
                gate: TableExpertMatrix::from_separate(&cuda, &g_refs).expect("gate"),
                up: TableExpertMatrix::from_separate(&cuda, &u_refs).expect("up"),
                down: TableExpertMatrix::from_separate(&cuda, &d_refs).expect("down"),
            };
            let cpu = MoEExperts::Separate(
                (0..experts)
                    .map(|e| mantle_engine::runtime::MoEExpert {
                        gate: Weight::QuantRaw {
                            name: format!("g{e}"),
                            mat: gates[e].clone(),
                        },
                        up: Weight::QuantRaw {
                            name: format!("u{e}"),
                            mat: ups[e].clone(),
                        },
                        down: Weight::QuantRaw {
                            name: format!("d{e}"),
                            mat: downs[e].clone(),
                        },
                    })
                    .collect(),
            );
            (cpu, dev)
        } else {
            let gu_mat = make_table_mat(experts * 2 * width, hidden, 53, tq);
            let dn_mat = make_table_mat(experts * hidden, width, 79, tq);
            let dev = TableExpertLayout::Stacked {
                gate_up: TableExpertMatrix::from_stacked(&cuda, &gu_mat, experts, 2 * width)
                    .expect("gu"),
                down: TableExpertMatrix::from_stacked(&cuda, &dn_mat, experts, hidden).expect("dn"),
                layout: TableGateUpLayout::Interleaved,
            };
            let cpu = MoEExperts::Stacked(Box::new(StackedExperts {
                gate_up: StackedMat::Quant(gu_mat),
                down: StackedMat::Quant(dn_mat),
                experts,
                intermediate: width,
                rows: mantle_engine::runtime::StackedRows::Interleaved,
                gate_up_name: String::new(),
                down_name: String::new(),
            }));
            (cpu, dev)
        };

        let cpu_block = MoELayer {
            router: Weight::Dense {
                name: "router".to_string(),
                mat: Mat::from_owned(experts, hidden, ModelDType::F32, router_bytes)
                    .expect("router"),
            },
            expert_bias: LoadedVec {
                name: "bias".to_string(),
                dtype: ModelDType::F32,
                values: bias.to_vec(),
            },
            shared: None,
            experts: cpu_experts,
            activation: MoEActivation::Silu,
            router_score: RouterScore::ExactSigmoid,
            top_k,
            route_scale: 1.25,
            norm_eps: 1e-6,
        };
        let (_, cpu_out) = run_cpu_moe(&cpu_block, hidden, &x);
        let pre: Vec<f32> = (0..hidden).map(|i| (i as f32) * 0.004 - 0.5).collect();
        let want: Vec<f32> = if accumulate {
            pre.iter().zip(&cpu_out).map(|(a, b)| a + b).collect()
        } else {
            cpu_out
        };

        let d_router = cuda.alloc_from(&router).expect("router");
        let d_bias = cuda.alloc_from(&bias).expect("bias");
        let d_x = cuda.alloc_from(&x).expect("x");
        let d_wrong_x = cuda.alloc_from(&wrong_x).expect("wrong_x");
        let mut d_out = if accumulate {
            cuda.alloc_from(&pre).expect("pre")
        } else {
            cuda.alloc_from(&vec![999.0f32; hidden]).expect("dirty")
        };
        let mut d_wrong_out = if accumulate {
            cuda.alloc_from(&pre).expect("pre wrong")
        } else {
            cuda.alloc_from(&vec![-999.0f32; hidden])
                .expect("dirty wrong")
        };
        let mut scratch =
            TableRoutedScratch::new(&cuda, experts, top_k, width, hidden).expect("scratch");

        routed_table_ffn(
            &cuda,
            &blas,
            &d_x,
            &d_router,
            Some(&d_bias),
            bias.len(),
            &dev_layout,
            top_k,
            1.25,
            1e-6,
            RouterScore::ExactSigmoid,
            RoutedActivation::Silu,
            &mut scratch,
            &mut d_out,
            accumulate,
        )
        .expect("routed table ffn");
        routed_table_ffn(
            &cuda,
            &blas,
            &d_wrong_x,
            &d_router,
            Some(&d_bias),
            bias.len(),
            &dev_layout,
            top_k,
            1.25,
            1e-6,
            RouterScore::ExactSigmoid,
            RoutedActivation::Silu,
            &mut scratch,
            &mut d_wrong_out,
            accumulate,
        )
        .expect("routed table ffn wrong");

        let mut got = vec![0.0f32; hidden];
        let mut got_wrong = vec![0.0f32; hidden];
        d_out.download(&cuda, &mut got).expect("dl");
        d_wrong_out
            .download(&cuda, &mut got_wrong)
            .expect("dl wrong");
        let rel = relative(&got, &want);
        let wrong_rel = relative(&got_wrong, &want);
        println!("table decode [{label}]: rel {rel:.2e}, wrong x {wrong_rel:.2e}");
        assert!(rel < 5e-3, "{label}: residual {rel:.2e}");
        assert!(
            wrong_rel > 50.0 * rel.max(1e-5),
            "{label}: insufficient discrimination ({rel:.2e} vs {wrong_rel:.2e})"
        );
    }

    // 2. Odd `rows` and ragged-tail `cols % 32 != 0` (including `rem = 20 > 16`
    //    in half-warp and `rem = 16` in `bpr > 16`) verified against the
    //    batched grouped kernel (`n = 1`), covering odd-row tails on both
    //    `gate_up` (`Separate` and `Stacked`) and `down`.
    let ragged_cases = [
        // (label, hidden, width, top_k, separate, tq, accumulate)
        (
            "sep odd-515 rem20 halfwarp",
            515usize,
            500usize,
            3usize,
            true,
            false,
            true,
        ),
        ("sep odd-513 odd-width-259", 513, 259, 2, true, false, false),
        (
            "stk tq odd-515 rem20 halfwarp",
            515,
            500,
            4,
            false,
            true,
            false,
        ),
        (
            "stk nq4 odd-515 bpr18 rem16",
            515,
            560,
            2,
            false,
            false,
            true,
        ),
    ];
    for (label, hidden, width, top_k, separate, tq, accumulate) in ragged_cases {
        let router = synthetic_f32(experts, hidden);
        let bias = [0.2f32, -0.15, 0.3, -0.05];
        let x: Vec<f32> = (0..hidden)
            .map(|i| ((i % 23) as f32 * 0.09 - 1.0).sin() * 0.75)
            .collect();
        let pre: Vec<f32> = (0..hidden).map(|i| (i as f32) * 0.004 - 0.5).collect();
        let dev_layout = if separate {
            let gates: Vec<Mat> = (0..experts)
                .map(|e| make_table_mat(width, hidden, e + 5, e % 2 == 1))
                .collect();
            let ups: Vec<Mat> = (0..experts)
                .map(|e| make_table_mat(width, hidden, e + 19, false))
                .collect();
            let downs: Vec<Mat> = (0..experts)
                .map(|e| make_table_mat(hidden, width, e + 37, e % 2 == 1))
                .collect();
            let g_refs: Vec<&Mat> = gates.iter().collect();
            let u_refs: Vec<&Mat> = ups.iter().collect();
            let d_refs: Vec<&Mat> = downs.iter().collect();
            TableExpertLayout::Separate {
                gate: TableExpertMatrix::from_separate(&cuda, &g_refs).expect("gate"),
                up: TableExpertMatrix::from_separate(&cuda, &u_refs).expect("up"),
                down: TableExpertMatrix::from_separate(&cuda, &d_refs).expect("down"),
            }
        } else {
            let gu_mat = make_table_mat(experts * 2 * width, hidden, 61, tq);
            let dn_mat = make_table_mat(experts * hidden, width, 83, tq);
            TableExpertLayout::Stacked {
                gate_up: TableExpertMatrix::from_stacked(&cuda, &gu_mat, experts, 2 * width)
                    .expect("gu"),
                down: TableExpertMatrix::from_stacked(&cuda, &dn_mat, experts, hidden).expect("dn"),
                layout: TableGateUpLayout::Interleaved,
            }
        };
        let d_router = cuda.alloc_from(&router).expect("router");
        let d_bias = cuda.alloc_from(&bias).expect("bias");
        let d_x = cuda.alloc_from(&x).expect("x");
        let mut d_single = if accumulate {
            cuda.alloc_from(&pre).expect("pre single")
        } else {
            cuda.alloc_from(&vec![999.0f32; hidden])
                .expect("dirty single")
        };
        let mut d_batch = if accumulate {
            cuda.alloc_from(&pre).expect("pre batch")
        } else {
            cuda.alloc_from(&vec![-999.0f32; hidden])
                .expect("dirty batch")
        };
        let mut single_scratch =
            TableRoutedScratch::new(&cuda, experts, top_k, width, hidden).expect("scratch");
        let mut batch_scratch = TableRoutedBatchScratch::default();
        routed_table_ffn(
            &cuda,
            &blas,
            &d_x,
            &d_router,
            Some(&d_bias),
            bias.len(),
            &dev_layout,
            top_k,
            1.25,
            1e-6,
            RouterScore::ExactSigmoid,
            RoutedActivation::Silu,
            &mut single_scratch,
            &mut d_single,
            accumulate,
        )
        .expect("single ragged");
        routed_table_ffn_batch(
            &cuda,
            &blas,
            &d_x,
            &d_router,
            Some(&d_bias),
            bias.len(),
            &dev_layout,
            top_k,
            1.25,
            1e-6,
            RouterScore::ExactSigmoid,
            RoutedActivation::Silu,
            &mut batch_scratch,
            &mut d_batch,
            1,
            accumulate,
        )
        .expect("batch ragged");
        let mut got = vec![0.0f32; hidden];
        let mut want = vec![0.0f32; hidden];
        d_single.download(&cuda, &mut got).expect("dl single");
        d_batch.download(&cuda, &mut want).expect("dl batch");
        let rel = relative(&got, &want);
        println!("table decode ragged [{label}]: single vs batch rel {rel:.2e}");
        assert!(rel < 1e-5, "{label}: single vs batch residual {rel:.2e}");
    }
}

#[test]
fn routed_ffn_multi_row_matches_cpu_for_nvfp4_and_mxfp8() {
    let Ok(cuda) = Cuda::new() else {
        eprintln!("skip: no CUDA device");
        return;
    };
    let _gpu_guard = mantle_testkit::gpu_lock();
    let blas = Blas::new(&cuda).expect("cublas");

    // Full routed_ffn at rows >= 512 (triggers kRows = 2 on both gate_up and down).
    let experts = 4usize;
    let top_k = 3usize;
    let hidden = 512usize;
    let width = 512usize;
    let router = synthetic_f32(experts, hidden);
    let router_bytes: Vec<u8> = router.iter().flat_map(|v| v.to_le_bytes()).collect();
    let x: Vec<f32> = (0..hidden)
        .map(|i| ((i % 23) as f32 * 0.09 - 1.0).sin() * 0.25)
        .collect();
    let d_router = cuda.alloc_from(&router).expect("router");
    let d_x = cuda.alloc_from(&x).expect("x");

    let nv_gu_codes: Vec<u8> = (0..experts * 2 * width * hidden / 2)
        .map(|i| {
            let hi =
                ((i.wrapping_mul(37) ^ (i >> 7).wrapping_mul(13) ^ (i >> 11) ^ 5) & 0x0F) as u8;
            let lo =
                ((i.wrapping_mul(29) ^ (i >> 8).wrapping_mul(17) ^ (i >> 12) ^ 9) & 0x0F) as u8;
            (hi << 4) | lo
        })
        .collect();
    let nv_gu_scales: Vec<u8> = (0..experts * 2 * width * hidden / 16)
        .map(|i| 0x24 + ((i * 5) % 8) as u8)
        .collect();
    let nv_gu_factors: Vec<f32> = (0..experts).map(|e| 0.5 - 0.05 * e as f32).collect();
    let nv_gu_payload = mcf::encode_native_experts(
        ExpertFormat::NvFp4,
        &[experts as u64, (2 * width) as u64, hidden as u64],
        &nv_gu_codes,
        &nv_gu_scales,
        Some(&nv_gu_factors),
    )
    .expect("nv gu");

    let nv_dn_codes: Vec<u8> = (0..experts * hidden * width / 2)
        .map(|i| {
            let hi =
                ((i.wrapping_mul(41) ^ (i >> 7).wrapping_mul(19) ^ (i >> 11) ^ 3) & 0x0F) as u8;
            let lo =
                ((i.wrapping_mul(31) ^ (i >> 8).wrapping_mul(23) ^ (i >> 12) ^ 7) & 0x0F) as u8;
            (hi << 4) | lo
        })
        .collect();
    let nv_dn_scales: Vec<u8> = (0..experts * hidden * width / 16)
        .map(|i| 0x24 + ((i * 7) % 8) as u8)
        .collect();
    let nv_dn_factors: Vec<f32> = (0..experts).map(|e| 0.4 + 0.04 * e as f32).collect();
    let nv_dn_payload = mcf::encode_native_experts(
        ExpertFormat::NvFp4,
        &[experts as u64, hidden as u64, width as u64],
        &nv_dn_codes,
        &nv_dn_scales,
        Some(&nv_dn_factors),
    )
    .expect("nv dn");

    let mx_gu_codes: Vec<u8> = (0..experts * 2 * width * hidden)
        .map(|i| ((((i * 7) & 1) << 7) as u8) | (((i * 13 + 5) % 0x48) as u8))
        .collect();
    let mx_gu_scales: Vec<u8> = (0..experts * 2 * width * hidden / 32)
        .map(|i| 124 + (i % 5) as u8)
        .collect();
    let mx_gu_payload = mcf::encode_native_experts(
        ExpertFormat::MxFp8,
        &[experts as u64, (2 * width) as u64, hidden as u64],
        &mx_gu_codes,
        &mx_gu_scales,
        None,
    )
    .expect("mx gu");

    let mx_dn_codes: Vec<u8> = (0..experts * hidden * width)
        .map(|i| ((((i * 11 + 1) & 1) << 7) as u8) | (((i * 17 + 3) % 0x48) as u8))
        .collect();
    let mx_dn_scales: Vec<u8> = (0..experts * hidden * width / 32)
        .map(|i| 123 + (i % 4) as u8)
        .collect();
    let mx_dn_payload = mcf::encode_native_experts(
        ExpertFormat::MxFp8,
        &[experts as u64, hidden as u64, width as u64],
        &mx_dn_codes,
        &mx_dn_scales,
        None,
    )
    .expect("mx dn");

    let mut scratch = RoutedScratch::new(&cuda, experts, top_k, width, hidden).expect("scratch");
    for (label, fmt, dt, gu_p, dn_p) in [
        (
            "nvfp4 512x512",
            ExpertFormat::NvFp4,
            ModelDType::NVFP4,
            &nv_gu_payload,
            &nv_dn_payload,
        ),
        (
            "mxfp8 512x512",
            ExpertFormat::MxFp8,
            ModelDType::MXFP8,
            &mx_gu_payload,
            &mx_dn_payload,
        ),
    ] {
        let cpu_block = MoELayer {
            router: Weight::Dense {
                name: "router".to_string(),
                mat: Mat::from_owned(experts, hidden, ModelDType::F32, router_bytes.clone())
                    .expect("router"),
            },
            expert_bias: LoadedVec {
                name: "bias".to_string(),
                dtype: ModelDType::F32,
                values: vec![0.0; experts],
            },
            shared: None,
            experts: MoEExperts::Stacked(Box::new(StackedExperts {
                gate_up: StackedMat::Native(
                    NativeExpertMat::from_owned(dt, [experts, 2 * width, hidden], gu_p.clone())
                        .expect("cpu gu"),
                ),
                down: StackedMat::Native(
                    NativeExpertMat::from_owned(dt, [experts, hidden, width], dn_p.clone())
                        .expect("cpu dn"),
                ),
                experts,
                intermediate: width,
                rows: mantle_engine::runtime::StackedRows::Interleaved,
                gate_up_name: String::new(),
                down_name: String::new(),
            })),
            activation: MoEActivation::SoftcappedSwiglu {
                gate_cap: 12.0,
                up_cap: 8.0,
            },
            router_score: RouterScore::ExactSigmoid,
            top_k,
            route_scale: 1.0,
            norm_eps: 0.0,
        };
        let (_, cpu_out) = run_cpu_moe(&cpu_block, hidden, &x);
        let d_gu =
            NativeExpertWeights::from_payload(&cuda, fmt, [experts, 2 * width, hidden], gu_p)
                .expect("d gu");
        let d_dn = NativeExpertWeights::from_payload(&cuda, fmt, [experts, hidden, width], dn_p)
            .expect("d dn");
        let mut d_out = cuda.alloc_from(&vec![999.0f32; hidden]).expect("out");
        routed_ffn(
            &cuda,
            &blas,
            &d_x,
            &d_router,
            None,
            0,
            &d_gu,
            &d_dn,
            top_k,
            1.0,
            0.0,
            RouterScore::ExactSigmoid,
            TableGateUpLayout::Interleaved,
            RoutedActivation::SoftcappedSwiglu {
                gate_cap: 12.0,
                up_cap: 8.0,
            },
            &mut scratch,
            &mut d_out,
            false,
        )
        .expect("routed ffn");
        let mut got = vec![0.0f32; hidden];
        d_out.download(&cuda, &mut got).expect("dl");
        let signal = cpu_out.iter().map(|v| v.abs()).fold(0.0f32, f32::max);
        let rel = relative(&got, &cpu_out);
        println!("native multi-row [{label}]: rel {rel:.2e} (signal {signal:.2e})");
        assert!(
            signal > 1e-2,
            "{label}: degenerate zero signal {signal:.2e}"
        );
        assert!(rel < 1e-5, "{label}: residual {rel:.2e}");
    }

    // Odd rows >= 512 (515) directly exercises the kRows = 2 tail guard
    // against single-expert `matvec` for both NVFP4 and MXFP8.
    let odd_rows = 515usize;
    let odd_cols = 512usize;
    let d_indices = cuda.alloc_i32(2).expect("idx");
    d_indices.upload_i32(&cuda, &[2, 0]).expect("upload idx");
    let d_weights = cuda.alloc_from(&[0.6f32, 0.4]).expect("w");
    let d_x_odd = cuda.alloc_from(&x).expect("x_odd");
    for (label, fmt) in [
        ("nvfp4 odd-515", ExpertFormat::NvFp4),
        ("mxfp8 odd-515", ExpertFormat::MxFp8),
    ] {
        let payload = match fmt {
            ExpertFormat::NvFp4 => {
                let codes: Vec<u8> = (0..experts * odd_rows * odd_cols / 2)
                    .map(|i| (((i * 9 + 1) & 0x0F) << 4) as u8 | ((i * 5 + 3) & 0x0F) as u8)
                    .collect();
                let scales: Vec<u8> = (0..experts * odd_rows * odd_cols / 16)
                    .map(|i| 0x30 + ((i * 3) % 10) as u8)
                    .collect();
                let factors = vec![0.8f32; experts];
                mcf::encode_native_experts(
                    fmt,
                    &[experts as u64, odd_rows as u64, odd_cols as u64],
                    &codes,
                    &scales,
                    Some(&factors),
                )
                .expect("nv odd")
            }
            ExpertFormat::MxFp8 => {
                let codes: Vec<u8> = (0..experts * odd_rows * odd_cols)
                    .map(|i| ((((i * 5) & 1) << 7) as u8) | (((i * 11 + 3) % 0x48) as u8))
                    .collect();
                let scales: Vec<u8> = (0..experts * odd_rows * odd_cols / 32)
                    .map(|i| 124 + (i % 5) as u8)
                    .collect();
                mcf::encode_native_experts(
                    fmt,
                    &[experts as u64, odd_rows as u64, odd_cols as u64],
                    &codes,
                    &scales,
                    None,
                )
                .expect("mx odd")
            }
        };
        let mat =
            NativeExpertWeights::from_payload(&cuda, fmt, [experts, odd_rows, odd_cols], &payload)
                .expect("odd mat");
        let mut d_routed = cuda.alloc_f32(2 * odd_rows).expect("routed y");
        mat.routed_matvec(&cuda, &d_indices, &d_weights, 2, &d_x_odd, 0, &mut d_routed)
            .expect("odd routed");
        let mut got_all = vec![0.0f32; 2 * odd_rows];
        d_routed.download(&cuda, &mut got_all).expect("dl odd");
        for (slot, &eid) in [2usize, 0].iter().enumerate() {
            let mut d_ref = cuda.alloc_f32(odd_rows).expect("ref y");
            mat.matvec(&cuda, eid, &d_x_odd, &mut d_ref).expect("ref");
            let mut want = vec![0.0f32; odd_rows];
            d_ref.download(&cuda, &mut want).expect("dl ref");
            let rel = relative(&got_all[slot * odd_rows..(slot + 1) * odd_rows], &want);
            assert_eq!(
                rel, 0.0,
                "{label} slot {slot} should be bit-exact vs matvec"
            );
        }
    }
}

#[test]
fn dot_sigmoid_scale_f32_matches_blas_and_discriminates_wrong_inputs() {
    let Ok(cuda) = Cuda::new() else {
        return;
    };
    let blas = crate::Blas::new(&cuda).expect("blas");
    for hidden in [32usize, 137, 2048] {
        let gate: Vec<f32> = (0..hidden)
            .map(|i| (((i * 13 + 7) % 53) as f32 - 26.0) * 0.04)
            .collect();
        let x: Vec<f32> = (0..hidden)
            .map(|i| (((i * 29 + 3) % 47) as f32 - 23.0) * 0.05)
            .collect();
        let y: Vec<f32> = (0..hidden)
            .map(|i| (((i * 17 + 11) % 37) as f32 - 18.0) * 0.1)
            .collect();
        let d_gate = cuda.alloc_from(&gate).expect("gate");
        let d_x = cuda.alloc_from(&x).expect("x");

        let mut d_logit = cuda.alloc_f32(1).expect("logit");
        blas.matvec_f32(&mut d_logit, &d_gate, &d_x, 1, hidden, hidden)
            .expect("blas");
        let mut d_ref = cuda.alloc_from(&y).expect("ref");
        crate::scale_by_sigmoid_scalar(&cuda, &mut d_ref, &d_logit, hidden).expect("scale_ref");

        let mut d_got = cuda.alloc_from(&y).expect("got");
        dot_sigmoid_scale_f32(&cuda, &mut d_got, &d_gate, &d_x, hidden).expect("fused");

        let mut got = vec![0.0f32; hidden];
        let mut want = vec![0.0f32; hidden];
        d_got.download(&cuda, &mut got).expect("dl got");
        d_ref.download(&cuda, &mut want).expect("dl want");
        let max_err = got
            .iter()
            .zip(&want)
            .map(|(a, b)| (a - b).abs())
            .fold(0.0f32, f32::max);
        assert!(max_err < 1e-6, "hidden={hidden}: max_err {max_err} >= 1e-6");

        // Wrong-input check: negated gate flips the sigmoid scaling factor.
        let neg_gate: Vec<f32> = gate.iter().map(|v| -v).collect();
        let d_ngate = cuda.alloc_from(&neg_gate).expect("ngate");
        let mut d_bad = cuda.alloc_from(&y).expect("bad");
        dot_sigmoid_scale_f32(&cuda, &mut d_bad, &d_ngate, &d_x, hidden).expect("bad fused");
        let mut bad = vec![0.0f32; hidden];
        d_bad.download(&cuda, &mut bad).expect("dl bad");
        let diff = got
            .iter()
            .zip(&bad)
            .map(|(a, b)| (a - b).abs())
            .fold(0.0f32, f32::max);
        assert!(
            diff > 1e-2,
            "hidden={hidden}: wrong input did not change output"
        );
    }
}

#[test]
fn native_routed_down_accum_matches_matvec_plus_reduce() {
    let Ok(cuda) = Cuda::new() else {
        return;
    };
    let _gpu_guard = mantle_testkit::gpu_lock();
    let experts = 10usize;
    let rows = 512usize;
    let cols = 256usize;
    for fmt in [ExpertFormat::NvFp4, ExpertFormat::MxFp8] {
        let payload = match fmt {
            ExpertFormat::NvFp4 => {
                let codes: Vec<u8> = (0..experts * rows * cols / 2)
                    .map(|i| (((i * 7 + 1) & 0x0F) << 4) as u8 | ((i * 5 + 3) & 0x0F) as u8)
                    .collect();
                let scales: Vec<u8> = (0..experts * rows * cols / 16)
                    .map(|i| 0x30 + ((i * 3) % 10) as u8)
                    .collect();
                let factors = vec![0.75f32; experts];
                mcf::encode_native_experts(
                    fmt,
                    &[experts as u64, rows as u64, cols as u64],
                    &codes,
                    &scales,
                    Some(&factors),
                )
                .expect("nv")
            }
            ExpertFormat::MxFp8 => {
                let codes: Vec<u8> = (0..experts * rows * cols)
                    .map(|i| ((((i * 5) & 1) << 7) as u8) | (((i * 11 + 3) % 0x48) as u8))
                    .collect();
                let scales: Vec<u8> = (0..experts * rows * cols / 32)
                    .map(|i| 124 + (i % 5) as u8)
                    .collect();
                mcf::encode_native_experts(
                    fmt,
                    &[experts as u64, rows as u64, cols as u64],
                    &codes,
                    &scales,
                    None,
                )
                .expect("mx")
            }
        };
        let mat = NativeExpertWeights::from_payload(&cuda, fmt, [experts, rows, cols], &payload)
            .expect("mat");
        for top_k in [2usize, 4, 8] {
            let ids: Vec<i32> = (0..top_k).map(|i| ((i * 3 + 1) % experts) as i32).collect();
            let ws: Vec<f32> = (0..top_k).map(|i| 0.1 + 0.05 * i as f32).collect();
            let xs: Vec<f32> = (0..top_k * cols)
                .map(|i| (((i * 13 + 7) % 41) as f32 - 20.0) * 0.05)
                .collect();
            let d_ids = cuda.alloc_i32(top_k).expect("ids");
            d_ids.upload_i32(&cuda, &ids).expect("up ids");
            let d_ws = cuda.alloc_from(&ws).expect("ws");
            let d_xs = cuda.alloc_from(&xs).expect("xs");

            let mut d_expert_out = cuda.alloc_f32(top_k * rows).expect("eo");
            mat.routed_matvec(&cuda, &d_ids, &d_ws, top_k, &d_xs, cols, &mut d_expert_out)
                .expect("routed_matvec");
            let mut d_ref = cuda.alloc_f32(rows).expect("ref");
            weighted_reduce(&cuda, &mut d_ref, &d_expert_out, &d_ws, top_k, rows)
                .expect("weighted_reduce");

            let mut d_got = cuda.alloc_f32(rows).expect("got");
            mat.routed_down_accum(&cuda, &d_ids, &d_ws, top_k, &d_xs, cols, &mut d_got, false)
                .expect("down_accum");

            let mut want = vec![0.0f32; rows];
            let mut got = vec![0.0f32; rows];
            d_ref.download(&cuda, &mut want).expect("dl want");
            d_got.download(&cuda, &mut got).expect("dl got");
            let rel = relative(&got, &want);
            assert!(rel < 1e-5, "{fmt:?} top_k={top_k}: rel={rel:.3e}");

            // accumulate = true doubles the output.
            mat.routed_down_accum(&cuda, &d_ids, &d_ws, top_k, &d_xs, cols, &mut d_got, true)
                .expect("down_accum accum");
            let mut doubled = vec![0.0f32; rows];
            d_got.download(&cuda, &mut doubled).expect("dl doubled");
            let want2: Vec<f32> = want.iter().map(|v| v * 2.0).collect();
            assert!(relative(&doubled, &want2) < 1e-5);

            // Wrong-input discrimination: negating weights negates output.
            let neg_ws: Vec<f32> = ws.iter().map(|w| -w).collect();
            let d_nws = cuda.alloc_from(&neg_ws).expect("nws");
            let mut d_bad = cuda.alloc_f32(rows).expect("bad");
            mat.routed_down_accum(&cuda, &d_ids, &d_nws, top_k, &d_xs, cols, &mut d_bad, false)
                .expect("bad");
            let mut bad = vec![0.0f32; rows];
            d_bad.download(&cuda, &mut bad).expect("dl bad");
            assert!(relative(&got, &bad) > 0.5);
        }

        // All-zero weights must ignore NaN activations cleanly.
        let zero_ids = cuda.alloc_i32(8).expect("zids");
        zero_ids.upload_i32(&cuda, &[0; 8]).expect("up zids");
        let zero_ws = cuda.alloc_from(&[0.0f32; 8]).expect("zws");
        let nan_xs = cuda.alloc_from(&vec![f32::NAN; 8 * cols]).expect("nan xs");
        let mut d_out = cuda.alloc_from(&vec![42.0f32; rows]).expect("out");
        mat.routed_down_accum(
            &cuda, &zero_ids, &zero_ws, 8, &nan_xs, cols, &mut d_out, false,
        )
        .expect("zero weights");
        let mut got = vec![0.0f32; rows];
        d_out.download(&cuda, &mut got).expect("dl z");
        assert!(got.iter().all(|&v| v == 0.0));
    }
}

#[test]
fn table_down_accum_slot_parallel_matches_cpu() {
    let Ok(cuda) = Cuda::new() else {
        return;
    };
    let _gpu_guard = mantle_testkit::gpu_lock();
    let blas = Blas::new(&cuda).expect("blas");
    let experts = 10usize;
    let hidden = 544usize;
    let top_k = 8usize;
    for width in [512usize, 768usize] {
        let router = synthetic_f32(experts, hidden);
        let router_bytes: Vec<u8> = router.iter().flat_map(|v| v.to_le_bytes()).collect();
        let bias: Vec<f32> = (0..experts).map(|i| (i as f32 - 4.0) * 0.07).collect();
        let x: Vec<f32> = (0..hidden)
            .map(|i| ((i % 23) as f32 * 0.09 - 1.0).sin() * 0.75)
            .collect();
        let gates: Vec<Mat> = (0..experts)
            .map(|e| make_table_mat(width, hidden, e + 3, e % 2 == 1))
            .collect();
        let ups: Vec<Mat> = (0..experts)
            .map(|e| make_table_mat(width, hidden, e + 17, false))
            .collect();
        let downs: Vec<Mat> = (0..experts)
            .map(|e| make_table_mat(hidden, width, e + 31, e % 2 == 1))
            .collect();
        let g_refs: Vec<&Mat> = gates.iter().collect();
        let u_refs: Vec<&Mat> = ups.iter().collect();
        let d_refs: Vec<&Mat> = downs.iter().collect();
        let dev_layout = TableExpertLayout::Separate {
            gate: TableExpertMatrix::from_separate(&cuda, &g_refs).expect("gate"),
            up: TableExpertMatrix::from_separate(&cuda, &u_refs).expect("up"),
            down: TableExpertMatrix::from_separate(&cuda, &d_refs).expect("down"),
        };
        let cpu_experts = MoEExperts::Separate(
            (0..experts)
                .map(|e| mantle_engine::runtime::MoEExpert {
                    gate: Weight::QuantRaw {
                        name: format!("g{e}"),
                        mat: gates[e].clone(),
                    },
                    up: Weight::QuantRaw {
                        name: format!("u{e}"),
                        mat: ups[e].clone(),
                    },
                    down: Weight::QuantRaw {
                        name: format!("d{e}"),
                        mat: downs[e].clone(),
                    },
                })
                .collect(),
        );
        let cpu_block = MoELayer {
            router: Weight::Dense {
                name: "router".to_string(),
                mat: Mat::from_owned(experts, hidden, ModelDType::F32, router_bytes).expect("r"),
            },
            expert_bias: LoadedVec {
                name: "b".to_string(),
                dtype: ModelDType::F32,
                values: bias.clone(),
            },
            shared: None,
            experts: cpu_experts,
            activation: MoEActivation::Silu,
            router_score: RouterScore::ExactSigmoid,
            top_k,
            route_scale: 1.0,
            norm_eps: 0.0,
        };
        let (_, want) = run_cpu_moe(&cpu_block, hidden, &x);

        let d_router = cuda.alloc_from(&router).expect("d_router");
        let d_bias = cuda.alloc_from(&bias).expect("d_bias");
        let d_x = cuda.alloc_from(&x).expect("d_x");
        let mut d_out = cuda.alloc_f32(hidden).expect("d_out");
        let mut scratch =
            TableRoutedScratch::new(&cuda, experts, top_k, width, hidden).expect("scratch");
        routed_table_ffn(
            &cuda,
            &blas,
            &d_x,
            &d_router,
            Some(&d_bias),
            bias.len(),
            &dev_layout,
            top_k,
            1.0,
            0.0,
            RouterScore::ExactSigmoid,
            RoutedActivation::Silu,
            &mut scratch,
            &mut d_out,
            false,
        )
        .expect("gpu table moe");
        let mut got = vec![0.0f32; hidden];
        d_out.download(&cuda, &mut got).expect("dl");
        let rel = relative(&got, &want);
        assert!(
            rel < 0.02,
            "table slot-parallel width={width}: rel={rel:.3e}"
        );

        let wrong_x: Vec<f32> = x.iter().map(|v| -v).collect();
        let d_wx = cuda.alloc_from(&wrong_x).expect("wx");
        let mut d_bad = cuda.alloc_f32(hidden).expect("bad");
        routed_table_ffn(
            &cuda,
            &blas,
            &d_wx,
            &d_router,
            Some(&d_bias),
            bias.len(),
            &dev_layout,
            top_k,
            1.0,
            0.0,
            RouterScore::ExactSigmoid,
            RoutedActivation::Silu,
            &mut scratch,
            &mut d_bad,
            false,
        )
        .expect("bad");
        let mut bad = vec![0.0f32; hidden];
        d_bad.download(&cuda, &mut bad).expect("dl bad");
        assert!(relative(&got, &bad) > 0.5);
    }
}

#[test]
fn moe_router_warp_and_multiblock_match_cpu() {
    let Ok(cuda) = Cuda::new() else {
        return;
    };
    let _gpu_guard = mantle_testkit::gpu_lock();
    for &(experts, top_k) in &[(64usize, 4usize), (128, 8), (256, 8), (300, 8)] {
        // Include duplicate ties to test lower-index tiebreak across warps/lanes.
        let mut logits: Vec<f32> = (0..experts)
            .map(|i| (((i * 19 + 5) % 43) as f32 - 21.0) * 0.15)
            .collect();
        logits[5] = 4.0;
        logits[37] = 4.0;
        logits[experts - 1] = 4.0;
        let bias: Vec<f32> = (0..experts)
            .map(|i| (((i * 7 + 2) % 13) as f32 - 6.0) * 0.05)
            .collect();
        for (gpu_mode, cpu_mode) in [
            (MOE_ROUTER_FAST_SIGMOID, RouterScore::FastSigmoid),
            (MOE_ROUTER_EXACT_SIGMOID, RouterScore::ExactSigmoid),
            (MOE_ROUTER_SOFTMAX, RouterScore::Softmax),
        ] {
            let mut cpu_idx = vec![usize::MAX; top_k];
            let mut cpu_w = vec![0.0f32; top_k];
            mantle_ops::select_routed_experts(
                &logits,
                &bias,
                top_k,
                1.75,
                1e-6,
                cpu_mode,
                &mut cpu_idx,
                &mut cpu_w,
            )
            .expect("cpu");

            let mut d_raw = cuda.alloc_from(&logits).expect("raw");
            let d_bias = cuda.alloc_from(&bias).expect("bias");
            let mut d_idx = cuda.alloc_i32(top_k).expect("idx");
            let mut d_w = cuda.alloc_f32(top_k).expect("w");
            moe_router(
                &cuda,
                &mut d_raw,
                Some(&d_bias),
                bias.len(),
                top_k,
                1.75,
                1e-6,
                gpu_mode,
                experts,
                &mut d_idx,
                &mut d_w,
            )
            .expect("gpu router");
            let mut gpu_idx = vec![0i32; top_k];
            let mut gpu_w = vec![0.0f32; top_k];
            d_idx.download_i32(&cuda, &mut gpu_idx).expect("dl idx");
            d_w.download(&cuda, &mut gpu_w).expect("dl w");
            assert_eq!(
                gpu_idx,
                cpu_idx.iter().map(|&i| i as i32).collect::<Vec<_>>(),
                "experts={experts} top_k={top_k} mode={gpu_mode}"
            );
            for (g, c) in gpu_w.iter().zip(&cpu_w) {
                assert!(
                    (g - c).abs() < 1e-5,
                    "experts={experts} mode={gpu_mode}: {g} vs {c}"
                );
            }
        }
    }
}

#[test]
fn moe_table_gate_up_act_quant_matches_unfused() {
    let Ok(cuda) = Cuda::new() else {
        return;
    };
    let _gpu_guard = mantle_testkit::gpu_lock();
    let experts = 6usize;
    let hidden = 128usize;
    // Include partial-32 width (100) alongside multiples of 32 (64).
    for width in [64usize, 100] {
        let x_bpr = hidden.div_ceil(32);
        let act_bpr = width.div_ceil(32);
        let n_tokens = 2usize;
        let top_k = 3usize;
        let slots = n_tokens * top_k;
        let x_vals: Vec<f32> = (0..n_tokens * hidden)
            .map(|i| (((i * 11 + 3) % 37) as f32 - 18.0) * 0.05)
            .collect();
        let d_x = cuda.alloc_from(&x_vals).expect("x");
        let mut d_xq = cuda.alloc_i8(n_tokens * x_bpr * 32).expect("xq");
        let mut d_xs = cuda.alloc_f32(n_tokens * x_bpr).expect("xs");
        quant_decode_quantize_x_batch(&cuda, &mut d_xq, &mut d_xs, &d_x, n_tokens, hidden, x_bpr)
            .expect("qx");
        // Include out-of-range sentinel (-1) to verify empty-slot zeroing.
        let expert_ids = vec![0i32, 3, -1, 5, 1, 2];
        let d_ids = cuda.alloc_i32(slots).expect("ids");
        d_ids.upload_i32(&cuda, &expert_ids).expect("up ids");
        let wrong_ids = vec![1i32, 4, 2, 0, 5, 3];
        let d_wrong_ids = cuda.alloc_i32(slots).expect("wrong ids");
        d_wrong_ids
            .upload_i32(&cuda, &wrong_ids)
            .expect("up wrong ids");

        for (label, mode_tq) in [("nq4", Some(false)), ("tq", Some(true)), ("mixed", None)] {
            for layout_kind in [0usize, 1, 2] {
                // 0 = Separate, 1 = Stacked Halves, 2 = Stacked Interleaved
                if mode_tq.is_none() && layout_kind != 0 {
                    continue;
                }
                let (gate_mat, up_mat, layout_code) = if layout_kind == 0 {
                    let gates: Vec<Mat> = (0..experts)
                        .map(|e| {
                            make_table_mat(width, hidden, e + 5, mode_tq.unwrap_or(e % 2 == 1))
                        })
                        .collect();
                    let ups: Vec<Mat> = (0..experts)
                        .map(|e| {
                            make_table_mat(width, hidden, e + 19, mode_tq.unwrap_or(e % 2 == 0))
                        })
                        .collect();
                    let g_refs: Vec<&Mat> = gates.iter().collect();
                    let u_refs: Vec<&Mat> = ups.iter().collect();
                    (
                        TableExpertMatrix::from_separate(&cuda, &g_refs).expect("gate"),
                        Some(TableExpertMatrix::from_separate(&cuda, &u_refs).expect("up")),
                        TableGateUpLayout::Halves as i32,
                    )
                } else {
                    let tq = mode_tq.expect("stacked uniform");
                    let stacked_mat =
                        make_table_mat(experts * 2 * width, hidden, layout_kind + 41, tq);
                    let code = if layout_kind == 1 {
                        TableGateUpLayout::Halves as i32
                    } else {
                        TableGateUpLayout::Interleaved as i32
                    };
                    (
                        TableExpertMatrix::from_stacked(&cuda, &stacked_mat, experts, 2 * width)
                            .expect("stacked"),
                        None,
                        code,
                    )
                };

                for activation in [
                    RoutedActivation::Silu,
                    RoutedActivation::SoftcappedSwiglu {
                        gate_cap: 7.0,
                        up_cap: 7.0,
                    },
                ] {
                    let (gate_cap, up_cap) = activation.caps();
                    let ref_gu = cuda.alloc_f32(slots * 2 * width).expect("ref gu");
                    let ref_xq = cuda.alloc_i8(slots * act_bpr * 32).expect("ref xq");
                    let ref_xs = cuda.alloc_f32(slots * act_bpr).expect("ref xs");
                    let fused_xq = cuda.alloc_i8(slots * act_bpr * 32).expect("fused xq");
                    let fused_xs = cuda.alloc_f32(slots * act_bpr).expect("fused xs");
                    let wrong_xq = cuda.alloc_i8(slots * act_bpr * 32).expect("wrong xq");
                    let wrong_xs = cuda.alloc_f32(slots * act_bpr).expect("wrong xs");

                    let (q_up, s_up, d_up, gu_rows, hint) = match &up_mat {
                        Some(up) => (
                            up.q.u8_const("test").unwrap(),
                            up.scales.u16_const("test").unwrap(),
                            up.desc
                                .u8_const("test")
                                .unwrap()
                                .cast::<ffi::QuantTableExpertDesc>(),
                            width as i32,
                            combine_format_hints(gate_mat.format_hint(), up.format_hint()),
                        ),
                        None => (
                            std::ptr::null(),
                            std::ptr::null(),
                            std::ptr::null(),
                            (2 * width) as i32,
                            gate_mat.format_hint(),
                        ),
                    };

                    unsafe {
                        let s1 = ffi::mantleCudaMoeTableGateUpDp4aBatch(
                            gate_mat.q.u8_const("test").unwrap(),
                            gate_mat.scales.u16_const("test").unwrap(),
                            gate_mat
                                .desc
                                .u8_const("test")
                                .unwrap()
                                .cast::<ffi::QuantTableExpertDesc>(),
                            q_up,
                            s_up,
                            d_up,
                            d_ids.i32_const("test").unwrap(),
                            d_xq.i8_const("test").unwrap(),
                            d_xs.f32_const("test").unwrap(),
                            ref_gu.f32_ptr("test").unwrap(),
                            gu_rows,
                            n_tokens as i32,
                            top_k as i32,
                            experts as i32,
                            hidden as i32,
                            x_bpr as i32,
                            hint,
                            cuda.stream,
                        );
                        assert_eq!(s1, 0);
                        if layout_kind == 0
                            && label == "nq4"
                            && activation == RoutedActivation::Silu
                        {
                            let single_gu = cuda.alloc_f32(top_k * 2 * width).expect("single gu");
                            let s0 = ffi::mantleCudaMoeTableGateUpDp4a(
                                gate_mat.q.u8_const("test").unwrap(),
                                gate_mat.scales.u16_const("test").unwrap(),
                                gate_mat
                                    .desc
                                    .u8_const("test")
                                    .unwrap()
                                    .cast::<ffi::QuantTableExpertDesc>(),
                                q_up,
                                s_up,
                                d_up,
                                d_ids.i32_const("test").unwrap(),
                                d_xq.i8_const("test").unwrap(),
                                d_xs.f32_const("test").unwrap(),
                                single_gu.f32_ptr("test").unwrap(),
                                gu_rows,
                                top_k as i32,
                                experts as i32,
                                hidden as i32,
                                x_bpr as i32,
                                hint,
                                cuda.stream,
                            );
                            assert_eq!(s0, 0);
                        }
                        let s2 = ffi::mantleCudaMoeActQuantize(
                            ref_gu.f32_const("test").unwrap(),
                            ref_xq.i8_ptr("test").unwrap(),
                            ref_xs.f32_ptr("test").unwrap(),
                            width as i32,
                            act_bpr as i32,
                            slots as i32,
                            layout_code,
                            activation.code(),
                            gate_cap,
                            up_cap,
                            cuda.stream,
                        );
                        assert_eq!(s2, 0);
                        let s3 = ffi::mantleCudaMoeTableGateUpActQuantDp4a(
                            gate_mat.q.u8_const("test").unwrap(),
                            gate_mat.scales.u16_const("test").unwrap(),
                            gate_mat
                                .desc
                                .u8_const("test")
                                .unwrap()
                                .cast::<ffi::QuantTableExpertDesc>(),
                            q_up,
                            s_up,
                            d_up,
                            d_ids.i32_const("test").unwrap(),
                            d_xq.i8_const("test").unwrap(),
                            d_xs.f32_const("test").unwrap(),
                            fused_xq.i8_ptr("test").unwrap(),
                            fused_xs.f32_ptr("test").unwrap(),
                            width as i32,
                            n_tokens as i32,
                            top_k as i32,
                            experts as i32,
                            hidden as i32,
                            x_bpr as i32,
                            act_bpr as i32,
                            layout_code,
                            activation.code(),
                            gate_cap,
                            up_cap,
                            hint,
                            cuda.stream,
                        );
                        assert_eq!(s3, 0);
                        let s4 = ffi::mantleCudaMoeTableGateUpActQuantDp4a(
                            gate_mat.q.u8_const("test").unwrap(),
                            gate_mat.scales.u16_const("test").unwrap(),
                            gate_mat
                                .desc
                                .u8_const("test")
                                .unwrap()
                                .cast::<ffi::QuantTableExpertDesc>(),
                            q_up,
                            s_up,
                            d_up,
                            d_wrong_ids.i32_const("test").unwrap(),
                            d_xq.i8_const("test").unwrap(),
                            d_xs.f32_const("test").unwrap(),
                            wrong_xq.i8_ptr("test").unwrap(),
                            wrong_xs.f32_ptr("test").unwrap(),
                            width as i32,
                            n_tokens as i32,
                            top_k as i32,
                            experts as i32,
                            hidden as i32,
                            x_bpr as i32,
                            act_bpr as i32,
                            layout_code,
                            activation.code(),
                            gate_cap,
                            up_cap,
                            hint,
                            cuda.stream,
                        );
                        assert_eq!(s4, 0);
                    }

                    let mut got_xq = vec![0i8; slots * act_bpr * 32];
                    let mut got_xs = vec![0.0f32; slots * act_bpr];
                    let mut want_xq = vec![0i8; slots * act_bpr * 32];
                    let mut want_xs = vec![0.0f32; slots * act_bpr];
                    let mut bad_xs = vec![0.0f32; slots * act_bpr];
                    fused_xq.download_i8(&cuda, &mut got_xq).unwrap();
                    fused_xs.download(&cuda, &mut got_xs).unwrap();
                    ref_xq.download_i8(&cuda, &mut want_xq).unwrap();
                    ref_xs.download(&cuda, &mut want_xs).unwrap();
                    wrong_xs.download(&cuda, &mut bad_xs).unwrap();

                    assert_eq!(
                        got_xq, want_xq,
                        "xq mismatch {label} layout={layout_kind} width={width}"
                    );
                    assert_eq!(
                        got_xs.iter().map(|v| v.to_bits()).collect::<Vec<_>>(),
                        want_xs.iter().map(|v| v.to_bits()).collect::<Vec<_>>(),
                        "xs mismatch {label} layout={layout_kind} width={width}"
                    );
                    assert_ne!(got_xs, bad_xs, "discrimination failed");
                }
            }
        }
    }
}

#[test]
fn bf16_router_matches_f32_for_table_and_native_decode_and_batch() {
    let Ok(cuda) = Cuda::new() else {
        return;
    };
    let _gpu_guard = mantle_testkit::gpu_lock();
    let blas = Blas::new(&cuda).expect("blas");
    let experts = 8usize;
    let top_k = 2usize;
    let width = 64usize;
    let hidden = 64usize;
    let n_tokens = 3usize;

    // Quantize router weights to exact BF16 values and expand back to F32 so
    // both buffers represent the exact same weights.
    let mut router_bf16_bytes = Vec::with_capacity(experts * hidden * 2);
    let mut router_f32 = Vec::with_capacity(experts * hidden);
    for e in 0..experts {
        for c in 0..hidden {
            let raw = (((e * 17 + c * 5) % 29) as f32 - 14.0) * 0.04 + (e as f32) * 0.03;
            let bf16 = ((raw.to_bits() + 0x8000) >> 16) as u16;
            router_bf16_bytes.extend_from_slice(&bf16.to_le_bytes());
            router_f32.push(f32::from_bits(u32::from(bf16) << 16));
        }
    }
    let d_router_f32 = cuda.alloc_from(&router_f32).expect("router f32");
    let d_router_bf16 = cuda.alloc_bf16(experts * hidden).expect("router bf16");
    d_router_bf16
        .upload_bytes(&cuda, &router_bf16_bytes)
        .expect("upload bf16 router");

    let bias: Vec<f32> = (0..experts).map(|i| (i as f32) * 0.25).collect();
    let d_bias = cuda.alloc_from(&bias).expect("bias");
    let x_batch: Vec<f32> = (0..n_tokens * hidden)
        .map(|i| (((i * 13 + 7) % 31) as f32 - 15.0) * 0.06)
        .collect();
    let d_x_one = cuda.alloc_from(&x_batch[..hidden]).expect("x1");
    let d_x_batch = cuda.alloc_from(&x_batch).expect("xb");
    let d_wrong_x = cuda
        .alloc_from(&x_batch.iter().map(|v| -v).collect::<Vec<_>>())
        .expect("wrong x");

    // Table MoE decode + batch
    let table_gu = TableExpertMatrix::from_stacked(
        &cuda,
        &make_table_mat(experts * 2 * width, hidden, 71, false),
        experts,
        2 * width,
    )
    .expect("table gu");
    let table_dn = TableExpertMatrix::from_stacked(
        &cuda,
        &make_table_mat(experts * hidden, width, 73, false),
        experts,
        hidden,
    )
    .expect("table dn");
    let table_layout = TableExpertLayout::Stacked {
        gate_up: table_gu,
        down: table_dn,
        layout: TableGateUpLayout::Interleaved,
    };
    let mut t_scratch = TableRoutedScratch::new(&cuda, experts, top_k, width, hidden).unwrap();
    let mut t_f32 = cuda.alloc_f32(hidden).unwrap();
    let mut t_bf16 = cuda.alloc_f32(hidden).unwrap();
    let mut t_wrong = cuda.alloc_f32(hidden).unwrap();
    routed_table_ffn(
        &cuda,
        &blas,
        &d_x_one,
        &d_router_f32,
        Some(&d_bias),
        bias.len(),
        &table_layout,
        top_k,
        1.0,
        0.0,
        RouterScore::ExactSigmoid,
        RoutedActivation::Silu,
        &mut t_scratch,
        &mut t_f32,
        false,
    )
    .unwrap();
    routed_table_ffn(
        &cuda,
        &blas,
        &d_x_one,
        &d_router_bf16,
        Some(&d_bias),
        bias.len(),
        &table_layout,
        top_k,
        1.0,
        0.0,
        RouterScore::ExactSigmoid,
        RoutedActivation::Silu,
        &mut t_scratch,
        &mut t_bf16,
        false,
    )
    .unwrap();
    routed_table_ffn(
        &cuda,
        &blas,
        &d_wrong_x,
        &d_router_bf16,
        Some(&d_bias),
        bias.len(),
        &table_layout,
        top_k,
        1.0,
        0.0,
        RouterScore::ExactSigmoid,
        RoutedActivation::Silu,
        &mut t_scratch,
        &mut t_wrong,
        false,
    )
    .unwrap();
    let mut got_t_f32 = vec![0.0f32; hidden];
    let mut got_t_bf16 = vec![0.0f32; hidden];
    let mut got_t_wrong = vec![0.0f32; hidden];
    t_f32.download(&cuda, &mut got_t_f32).unwrap();
    t_bf16.download(&cuda, &mut got_t_bf16).unwrap();
    t_wrong.download(&cuda, &mut got_t_wrong).unwrap();
    assert!(relative(&got_t_bf16, &got_t_f32) < 1e-4);
    assert!(relative(&got_t_bf16, &got_t_wrong) > 0.1);

    let mut tb_scratch = TableRoutedBatchScratch::default();
    let mut tb_f32 = cuda.alloc_f32(n_tokens * hidden).unwrap();
    let mut tb_bf16 = cuda.alloc_f32(n_tokens * hidden).unwrap();
    routed_table_ffn_batch(
        &cuda,
        &blas,
        &d_x_batch,
        &d_router_f32,
        Some(&d_bias),
        bias.len(),
        &table_layout,
        top_k,
        1.0,
        0.0,
        RouterScore::ExactSigmoid,
        RoutedActivation::Silu,
        &mut tb_scratch,
        &mut tb_f32,
        n_tokens,
        false,
    )
    .unwrap();
    routed_table_ffn_batch(
        &cuda,
        &blas,
        &d_x_batch,
        &d_router_bf16,
        Some(&d_bias),
        bias.len(),
        &table_layout,
        top_k,
        1.0,
        0.0,
        RouterScore::ExactSigmoid,
        RoutedActivation::Silu,
        &mut tb_scratch,
        &mut tb_bf16,
        n_tokens,
        false,
    )
    .unwrap();
    let mut got_tb_f32 = vec![0.0f32; n_tokens * hidden];
    let mut got_tb_bf16 = vec![0.0f32; n_tokens * hidden];
    tb_f32.download(&cuda, &mut got_tb_f32).unwrap();
    tb_bf16.download(&cuda, &mut got_tb_bf16).unwrap();
    assert!(relative(&got_tb_bf16, &got_tb_f32) < 5e-3);

    // Native NVFP4 MoE decode + batch
    let nv_gu_codes: Vec<u8> = (0..experts * 2 * width * hidden / 2)
        .map(|i| (((i * 37) & 0x0F) << 4 | ((i * 29) & 0x0F)) as u8)
        .collect();
    let nv_gu_scales: Vec<u8> = (0..experts * 2 * width * hidden / 16)
        .map(|i| 0x30 + (i % 12) as u8)
        .collect();
    let nv_gu_factors: Vec<f32> = (0..experts).map(|e| 1.0 - 0.05 * e as f32).collect();
    let nv_dn_codes: Vec<u8> = (0..experts * hidden * width / 2)
        .map(|i| (((i * 41) & 0x0F) << 4 | ((i * 31) & 0x0F)) as u8)
        .collect();
    let nv_dn_scales: Vec<u8> = (0..experts * hidden * width / 16)
        .map(|i| 0x2C + (i % 12) as u8)
        .collect();
    let nv_dn_factors: Vec<f32> = (0..experts).map(|e| 0.8 + 0.03 * e as f32).collect();
    let gu_payload = mcf::encode_native_experts(
        ExpertFormat::NvFp4,
        &[experts as u64, (2 * width) as u64, hidden as u64],
        &nv_gu_codes,
        &nv_gu_scales,
        Some(&nv_gu_factors),
    )
    .unwrap();
    let dn_payload = mcf::encode_native_experts(
        ExpertFormat::NvFp4,
        &[experts as u64, hidden as u64, width as u64],
        &nv_dn_codes,
        &nv_dn_scales,
        Some(&nv_dn_factors),
    )
    .unwrap();
    let nv_gu = NativeExpertWeights::from_payload(
        &cuda,
        ExpertFormat::NvFp4,
        [experts, 2 * width, hidden],
        &gu_payload,
    )
    .unwrap();
    let nv_dn = NativeExpertWeights::from_payload(
        &cuda,
        ExpertFormat::NvFp4,
        [experts, hidden, width],
        &dn_payload,
    )
    .unwrap();
    let mut n_scratch = RoutedScratch::new(&cuda, experts, top_k, width, hidden).unwrap();
    let mut n_f32 = cuda.alloc_f32(hidden).unwrap();
    let mut n_bf16 = cuda.alloc_f32(hidden).unwrap();
    routed_ffn(
        &cuda,
        &blas,
        &d_x_one,
        &d_router_f32,
        Some(&d_bias),
        bias.len(),
        &nv_gu,
        &nv_dn,
        top_k,
        1.0,
        0.0,
        RouterScore::ExactSigmoid,
        TableGateUpLayout::Interleaved,
        RoutedActivation::Silu,
        &mut n_scratch,
        &mut n_f32,
        false,
    )
    .unwrap();
    routed_ffn(
        &cuda,
        &blas,
        &d_x_one,
        &d_router_bf16,
        Some(&d_bias),
        bias.len(),
        &nv_gu,
        &nv_dn,
        top_k,
        1.0,
        0.0,
        RouterScore::ExactSigmoid,
        TableGateUpLayout::Interleaved,
        RoutedActivation::Silu,
        &mut n_scratch,
        &mut n_bf16,
        false,
    )
    .unwrap();
    let mut got_n_f32 = vec![0.0f32; hidden];
    let mut got_n_bf16 = vec![0.0f32; hidden];
    n_f32.download(&cuda, &mut got_n_f32).unwrap();
    n_bf16.download(&cuda, &mut got_n_bf16).unwrap();
    assert!(relative(&got_n_bf16, &got_n_f32) < 1e-4);

    let mut nb_scratch = NativeRoutedBatchScratch::default();
    let mut nb_f32 = cuda.alloc_f32(n_tokens * hidden).unwrap();
    let mut nb_bf16 = cuda.alloc_f32(n_tokens * hidden).unwrap();
    routed_ffn_batch(
        &cuda,
        &blas,
        &d_x_batch,
        &d_router_f32,
        Some(&d_bias),
        bias.len(),
        &nv_gu,
        &nv_dn,
        top_k,
        1.0,
        0.0,
        RouterScore::ExactSigmoid,
        TableGateUpLayout::Interleaved,
        RoutedActivation::Silu,
        &mut nb_scratch,
        &mut nb_f32,
        n_tokens,
        false,
    )
    .unwrap();
    routed_ffn_batch(
        &cuda,
        &blas,
        &d_x_batch,
        &d_router_bf16,
        Some(&d_bias),
        bias.len(),
        &nv_gu,
        &nv_dn,
        top_k,
        1.0,
        0.0,
        RouterScore::ExactSigmoid,
        TableGateUpLayout::Interleaved,
        RoutedActivation::Silu,
        &mut nb_scratch,
        &mut nb_bf16,
        n_tokens,
        false,
    )
    .unwrap();
    let mut got_nb_f32 = vec![0.0f32; n_tokens * hidden];
    let mut got_nb_bf16 = vec![0.0f32; n_tokens * hidden];
    nb_f32.download(&cuda, &mut got_nb_f32).unwrap();
    nb_bf16.download(&cuda, &mut got_nb_bf16).unwrap();
    assert!(relative(&got_nb_bf16, &got_nb_f32) < 5e-3);
}

#[test]
fn tc_routed_moe_decode_and_batch_match_host_reference() {
    let Ok(cuda) = Cuda::new() else {
        return;
    };
    let blas = Blas::new(&cuda).expect("blas");
    let (experts, top_k, hidden, width, n_tokens) = (6usize, 2usize, 128usize, 128usize, 10usize);
    let mut rng = 0x2c3c_5566_7788_99aau64;
    let mut next = || -> f32 {
        rng = rng.wrapping_mul(6364136223846793005).wrapping_add(1);
        ((rng >> 32) as f32 / (u32::MAX as f32) - 0.5) * 2.0
    };

    let x_batch: Vec<f32> = (0..n_tokens * hidden).map(|_| next()).collect();
    let x_wrong: Vec<f32> = (0..n_tokens * hidden).map(|_| next()).collect();
    let router_w: Vec<f32> = (0..experts * hidden).map(|_| next() * 0.3).collect();
    let d_x = cuda.alloc_from(&x_batch).unwrap();
    let d_x0 = cuda.alloc_from(&x_batch[..hidden]).unwrap();
    let d_router = cuda.alloc_from(&router_w).unwrap();

    for (bits, group) in [(2u32, 64u32), (3u32, 128u32)] {
        let gu_src: Vec<f32> = (0..experts * 2 * width * hidden)
            .map(|_| next() * 0.25)
            .collect();
        let dn_src: Vec<f32> = (0..experts * hidden * width)
            .map(|_| next() * 0.25)
            .collect();
        let (gu_dt, gu_raw) =
            mcf::encode_tc_tensor(&gu_src, experts * 2 * width, hidden, bits, group).unwrap();
        let (dn_dt, dn_raw) =
            mcf::encode_tc_tensor(&dn_src, experts * hidden, width, bits, group).unwrap();
        let gu_mat =
            Mat::from_owned_raw(experts * 2 * width, hidden, gu_dt, gu_raw.clone()).unwrap();
        let dn_mat = Mat::from_owned_raw(experts * hidden, width, dn_dt, dn_raw.clone()).unwrap();

        let gu_pool = TableExpertMatrix::from_stacked(&cuda, &gu_mat, experts, 2 * width).unwrap();
        let dn_pool = TableExpertMatrix::from_stacked(&cuda, &dn_mat, experts, hidden).unwrap();
        let layout = TableExpertLayout::Stacked {
            gate_up: gu_pool,
            down: dn_pool,
            layout: TableGateUpLayout::Halves,
        };

        // Host spatial reference via mcf::decode_tc_row.
        let gu_layout =
            mcf::tc_payload_layout_for(&[(experts * 2 * width) as u64, hidden as u64], gu_dt)
                .unwrap();
        let dn_layout =
            mcf::tc_payload_layout_for(&[(experts * hidden) as u64, width as u64], dn_dt).unwrap();
        let mut gu_dec = vec![0.0f32; experts * 2 * width * hidden];
        for r in 0..experts * 2 * width {
            mcf::decode_tc_row(
                &gu_raw,
                &gu_layout,
                r,
                hidden,
                &mut gu_dec[r * hidden..(r + 1) * hidden],
            )
            .unwrap();
        }
        let mut dn_dec = vec![0.0f32; experts * hidden * width];
        for r in 0..experts * hidden {
            mcf::decode_tc_row(
                &dn_raw,
                &dn_layout,
                r,
                width,
                &mut dn_dec[r * width..(r + 1) * width],
            )
            .unwrap();
        }

        let eval_host = |xs: &[f32], n: usize| -> Vec<f32> {
            let mut out = vec![0.0f32; n * hidden];
            for t in 0..n {
                let xt = &xs[t * hidden..(t + 1) * hidden];
                let mut logits = vec![0.0f32; experts];
                for e in 0..experts {
                    logits[e] = (0..hidden).map(|c| router_w[e * hidden + c] * xt[c]).sum();
                }
                let mut idx = vec![0usize; top_k];
                let mut wts = vec![0.0f32; top_k];
                let zero_bias = vec![0.0f32; experts];
                mantle_ops::routing::select_routed_experts(
                    &logits,
                    &zero_bias,
                    top_k,
                    1.0,
                    0.0,
                    mantle_ops::routing::RouterScore::Softmax,
                    &mut idx,
                    &mut wts,
                )
                .unwrap();
                for (&e, &w) in idx.iter().zip(&wts) {
                    let mut act = vec![0.0f32; width];
                    for (i, slot) in act.iter_mut().enumerate().take(width) {
                        let gr = e * 2 * width + i;
                        let ur = e * 2 * width + width + i;
                        let g: f32 = (0..hidden).map(|c| gu_dec[gr * hidden + c] * xt[c]).sum();
                        let u: f32 = (0..hidden).map(|c| gu_dec[ur * hidden + c] * xt[c]).sum();
                        *slot = (g / (1.0 + (-g).exp())) * u;
                    }
                    for r in 0..hidden {
                        let dr = e * hidden + r;
                        let v: f32 = (0..width).map(|c| dn_dec[dr * width + c] * act[c]).sum();
                        out[t * hidden + r] += w * v;
                    }
                }
            }
            out
        };
        let want_batch = eval_host(&x_batch, n_tokens);
        let wrong_batch = eval_host(&x_wrong, n_tokens);

        // 1. Decode (`routed_table_ffn`).
        let mut scratch = TableRoutedScratch::new(&cuda, experts, top_k, width, hidden).unwrap();
        let mut d_out0 = cuda.alloc_f32(hidden).unwrap();
        routed_table_ffn(
            &cuda,
            &blas,
            &d_x0,
            &d_router,
            None,
            0,
            &layout,
            top_k,
            1.0,
            0.0,
            RouterScore::Softmax,
            RoutedActivation::Silu,
            &mut scratch,
            &mut d_out0,
            false,
        )
        .unwrap();
        let mut got0 = vec![0.0f32; hidden];
        d_out0.download(&cuda, &mut got0).unwrap();
        let rel0 = relative(&got0, &want_batch[..hidden]);
        let wrong0 = relative(&got0, &wrong_batch[..hidden]);

        // 2. Batch prefill (`routed_table_ffn_batch`).
        let mut bscratch = TableRoutedBatchScratch::default();
        let mut d_outb = cuda.alloc_f32(n_tokens * hidden).unwrap();
        routed_table_ffn_batch(
            &cuda,
            &blas,
            &d_x,
            &d_router,
            None,
            0,
            &layout,
            top_k,
            1.0,
            0.0,
            RouterScore::Softmax,
            RoutedActivation::Silu,
            &mut bscratch,
            &mut d_outb,
            n_tokens,
            false,
        )
        .unwrap();
        let mut gotb = vec![0.0f32; n_tokens * hidden];
        d_outb.download(&cuda, &mut gotb).unwrap();
        let relb = relative(&gotb, &want_batch);
        let wrongb = relative(&gotb, &wrong_batch);
        println!(
            "cuda moe tc{bits}-{group}: decode_rel={rel0:.2e} (wrong={wrong0:.2e}) batch_rel={relb:.2e} (wrong={wrongb:.2e})"
        );
        assert!(rel0 < 2e-2, "tc{bits}-{group} moe decode rel={rel0}");
        assert!(
            wrong0 > 0.5,
            "tc{bits}-{group} moe decode discrimination {wrong0}"
        );
        assert!(relb < 2e-2, "tc{bits}-{group} moe batch rel={relb}");
        assert!(
            wrongb > 0.5,
            "tc{bits}-{group} moe batch discrimination {wrongb}"
        );
    }
}

#[test]
fn routed_ffn_halves_with_accumulate_matches_cpu() {
    let Ok(cuda) = Cuda::new() else {
        eprintln!("skip: no CUDA device");
        return;
    };
    let _gpu_guard = mantle_testkit::gpu_lock();
    let blas = Blas::new(&cuda).expect("cublas");

    let (experts, top_k, hidden, width, n_tokens) = (6usize, 2usize, 64usize, 32usize, 10usize);
    let xs: Vec<f32> = (0..n_tokens * hidden)
        .map(|i| (((i * 19 + 5) % 41) as f32 * 0.05 - 1.0) * 0.25)
        .collect();
    let router: Vec<f32> = (0..experts * hidden)
        .map(|i| (((i * 11 + 3) % 23) as f32 * 0.09 - 1.0) * 0.35)
        .collect();
    let seed_out: Vec<f32> = (0..n_tokens * hidden)
        .map(|i| ((i * 7 + 1) % 19) as f32 * 0.04 - 0.35)
        .collect();
    let wrong_xs: Vec<f32> = xs.iter().map(|v| -v).collect();
    let d_xs = cuda.alloc_from(&xs).expect("xs");
    let d_router = cuda.alloc_from(&router).expect("router");

    let router_bytes: Vec<u8> = router.iter().flat_map(|v| v.to_le_bytes()).collect();
    let nv_gu_raw = mcf::encode_native_experts(
        ExpertFormat::NvFp4,
        &[experts as u64, (2 * width) as u64, hidden as u64],
        &(0..experts * 2 * width * hidden / 2)
            .map(|i| (i.wrapping_mul(29) ^ 0x5A) as u8)
            .collect::<Vec<_>>(),
        &(0..experts * 2 * width * hidden / 16)
            .map(|i| 0x26 + (i % 6) as u8)
            .collect::<Vec<_>>(),
        Some(
            &(0..experts)
                .map(|e| 0.8 + 0.05 * e as f32)
                .collect::<Vec<_>>(),
        ),
    )
    .expect("nv gu");
    let nv_dn_raw = mcf::encode_native_experts(
        ExpertFormat::NvFp4,
        &[experts as u64, hidden as u64, width as u64],
        &(0..experts * hidden * width / 2)
            .map(|i| (i.wrapping_mul(43) ^ 0x3C) as u8)
            .collect::<Vec<_>>(),
        &(0..experts * hidden * width / 16)
            .map(|i| 0x2E + (i % 10) as u8)
            .collect::<Vec<_>>(),
        Some(
            &(0..experts)
                .map(|e| 0.7 + 0.05 * e as f32)
                .collect::<Vec<_>>(),
        ),
    )
    .expect("nv dn");
    let mx_gu_raw = mcf::encode_native_experts(
        ExpertFormat::MxFp8,
        &[experts as u64, (2 * width) as u64, hidden as u64],
        &(0..experts * 2 * width * hidden)
            .map(|i| ((((i * 5) & 1) << 7) as u8) | (((i * 11 + 3) % 0x48) as u8))
            .collect::<Vec<_>>(),
        &(0..experts * 2 * width * hidden / 32)
            .map(|i| 124 + (i % 5) as u8)
            .collect::<Vec<_>>(),
        None,
    )
    .expect("mx gu");
    let mx_dn_raw = mcf::encode_native_experts(
        ExpertFormat::MxFp8,
        &[experts as u64, hidden as u64, width as u64],
        &(0..experts * hidden * width)
            .map(|i| ((((i * 9) & 1) << 7) as u8) | (((i * 17 + 7) % 0x48) as u8))
            .collect::<Vec<_>>(),
        &(0..experts * hidden * width / 32)
            .map(|i| 124 + (i % 5) as u8)
            .collect::<Vec<_>>(),
        None,
    )
    .expect("mx dn");

    let mut single_scratch = RoutedScratch::new(&cuda, experts, top_k, width, hidden).unwrap();
    let mut batch_scratch = NativeRoutedBatchScratch::default();

    for (label, fmt, dt, gu_bytes, dn_bytes) in [
        (
            "nvfp4",
            ExpertFormat::NvFp4,
            ModelDType::NVFP4,
            nv_gu_raw,
            nv_dn_raw,
        ),
        (
            "mxfp8",
            ExpertFormat::MxFp8,
            ModelDType::MXFP8,
            mx_gu_raw,
            mx_dn_raw,
        ),
    ] {
        let gu_cpu =
            NativeExpertMat::from_owned(dt, [experts, 2 * width, hidden], gu_bytes.clone())
                .unwrap();
        let dn_cpu =
            NativeExpertMat::from_owned(dt, [experts, hidden, width], dn_bytes.clone()).unwrap();
        let block = MoELayer {
            router: Weight::Dense {
                name: "router".into(),
                mat: Mat::from_owned(experts, hidden, ModelDType::F32, router_bytes.clone())
                    .unwrap(),
            },
            expert_bias: LoadedVec {
                name: String::new(),
                dtype: ModelDType::F32,
                values: vec![0.0; experts],
            },
            shared: None,
            experts: MoEExperts::Stacked(Box::new(StackedExperts {
                gate_up: StackedMat::Native(gu_cpu),
                down: StackedMat::Native(dn_cpu),
                experts,
                intermediate: width,
                rows: mantle_engine::runtime::StackedRows::Halves,
                gate_up_name: String::new(),
                down_name: String::new(),
            })),
            activation: MoEActivation::Silu,
            router_score: RouterScore::Softmax,
            top_k,
            route_scale: 1.0,
            norm_eps: 0.0,
        };
        let mut want = vec![0.0f32; n_tokens * hidden];
        mantle_engine::forward::moe_block_seq(&block, hidden, &xs, &mut want).expect("cpu seq");
        let mut wrong = vec![0.0f32; n_tokens * hidden];
        mantle_engine::forward::moe_block_seq(&block, hidden, &wrong_xs, &mut wrong)
            .expect("cpu wrong");
        for (dst, &pre) in want.iter_mut().zip(&seed_out) {
            *dst += pre;
        }
        for (dst, &pre) in wrong.iter_mut().zip(&seed_out) {
            *dst += pre;
        }

        let d_gu =
            NativeExpertWeights::from_payload(&cuda, fmt, [experts, 2 * width, hidden], &gu_bytes)
                .unwrap();
        let d_dn =
            NativeExpertWeights::from_payload(&cuda, fmt, [experts, hidden, width], &dn_bytes)
                .unwrap();

        // Single-token decode path (`n = 1`) with `Halves` + `accumulate = true`.
        let d_x0 = cuda.alloc_from(&xs[..hidden]).unwrap();
        let mut d_out0 = cuda.alloc_from(&seed_out[..hidden]).unwrap();
        routed_ffn(
            &cuda,
            &blas,
            &d_x0,
            &d_router,
            None,
            0,
            &d_gu,
            &d_dn,
            top_k,
            1.0,
            0.0,
            RouterScore::Softmax,
            TableGateUpLayout::Halves,
            RoutedActivation::Silu,
            &mut single_scratch,
            &mut d_out0,
            true,
        )
        .expect("decode halves");
        let mut got0 = vec![0.0f32; hidden];
        d_out0.download(&cuda, &mut got0).unwrap();
        let rel0 = relative(&got0, &want[..hidden]);
        let wrong0 = relative(&got0, &wrong[..hidden]);
        assert!(rel0 < 1e-4, "{label} halves decode rel={rel0:.2e}");
        assert!(wrong0 > 1e-1, "{label} halves decode wrong={wrong0:.2e}");

        // Direct small batch (`n = 4`) and grouped batch (`n = 10`).
        for &batch_n in &[4usize, n_tokens] {
            let mut d_outb = cuda.alloc_from(&seed_out[..batch_n * hidden]).unwrap();
            routed_ffn_batch(
                &cuda,
                &blas,
                &d_xs,
                &d_router,
                None,
                0,
                &d_gu,
                &d_dn,
                top_k,
                1.0,
                0.0,
                RouterScore::Softmax,
                TableGateUpLayout::Halves,
                RoutedActivation::Silu,
                &mut batch_scratch,
                &mut d_outb,
                batch_n,
                true,
            )
            .expect("batch halves");
            let mut gotb = vec![0.0f32; batch_n * hidden];
            d_outb.download(&cuda, &mut gotb).unwrap();
            let relb = relative(&gotb, &want[..batch_n * hidden]);
            let wrongb = relative(&gotb, &wrong[..batch_n * hidden]);
            assert!(relb < 1e-4, "{label} halves n={batch_n} rel={relb:.2e}");
            assert!(
                wrongb > 1e-1,
                "{label} halves n={batch_n} wrong={wrongb:.2e}"
            );
        }
    }
}
