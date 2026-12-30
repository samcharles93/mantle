use super::*;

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
    let gu_payload = native_expert_payload(
        ExpertFormat::NvFp4,
        experts,
        2 * width,
        hidden,
        &gu_codes,
        &gu_scales,
        Some(&gu_factors),
    );

    let dn_codes: Vec<u8> = (0..experts * hidden * width / 2)
        .map(|i| (((i * 7 + 3) & 0x0F) << 4) as u8 | ((i * 11 + 1) & 0x0F) as u8)
        .collect();
    let dn_scales = vec![0x30u8; experts * hidden * width / 16];
    let dn_factors: Vec<f32> = (0..experts).map(|e| 0.75 + 0.05 * e as f32).collect();
    let dn_payload = native_expert_payload(
        ExpertFormat::NvFp4,
        experts,
        hidden,
        width,
        &dn_codes,
        &dn_scales,
        Some(&dn_factors),
    );

    let router = synthetic_f32(experts, hidden);
    let bias = vec![0.0f32; experts];

    let make_cpu_block = |activation: MoEActivation| {
        native_cpu_block(NativeCpuBlockSpec {
            experts,
            hidden,
            width,
            dtype: ModelDType::NVFP4,
            gate_up_payload: &gu_payload,
            down_payload: &dn_payload,
            rows: StackedRows::Interleaved,
            router: &router,
            bias: &bias,
            activation,
            router_score: RouterScore::ExactSigmoid,
            top_k,
            route_scale: 1.0,
            norm_eps: 0.0,
        })
    };

    let x: Vec<f32> = (0..hidden)
        .map(|i| ((i % 13) as f32 * 0.09 - 0.5).cos())
        .collect();

    let cuda = Cuda::new().expect("cuda device");
    let _gpu_guard = mantle_testkit::gpu_lock();
    let blas = Blas::new(&cuda).expect("cublas");
    let d_x = cuda.alloc_from(&x).expect("x");
    let d_router = cuda.alloc_from(&router).expect("router");
    let (d_gate_up, d_down) = device_native_pair(
        &cuda,
        ExpertFormat::NvFp4,
        experts,
        hidden,
        width,
        &gu_payload,
        &dn_payload,
    );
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
    let gu_payload = native_expert_payload(
        ExpertFormat::NvFp4,
        experts,
        2 * width,
        hidden,
        &gu_codes,
        &gu_scales,
        Some(&gu_factors),
    );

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
    let dn_payload = native_expert_payload(
        ExpertFormat::NvFp4,
        experts,
        hidden,
        width,
        &dn_codes,
        &dn_scales,
        Some(&dn_factors),
    );

    let router = vec![1.0f32; experts * hidden];
    let bias = vec![0.0f32; experts];
    let cpu_block = native_cpu_block(NativeCpuBlockSpec {
        experts,
        hidden,
        width,
        dtype: ModelDType::NVFP4,
        gate_up_payload: &gu_payload,
        down_payload: &dn_payload,
        rows: StackedRows::Interleaved,
        router: &router,
        bias: &bias,
        activation: MoEActivation::Silu,
        router_score: RouterScore::ExactSigmoid,
        top_k,
        route_scale: 1.0,
        norm_eps: 0.0,
    });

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
    let unit_payload = native_expert_payload(
        ExpertFormat::NvFp4,
        1,
        16,
        16,
        &unit_codes,
        &unit_scales,
        Some(&unit_factors),
    );
    let d_unit = device_native_experts(&cuda, ExpertFormat::NvFp4, 1, 16, 16, &unit_payload);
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

    let (_, cpu_out) = run_cpu_moe(&cpu_block, hidden, &x);

    let blas = Blas::new(&cuda).expect("cublas");
    let d_x = cuda.alloc_from(&x).expect("x");
    let d_wrong_x = cuda.alloc_from(&wrong_x).expect("wrong_x");
    let d_router = cuda.alloc_from(&router).expect("router");
    let (d_gate_up, d_down) = device_native_pair(
        &cuda,
        ExpertFormat::NvFp4,
        experts,
        hidden,
        width,
        &gu_payload,
        &dn_payload,
    );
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
    let gu_payload = native_expert_payload(
        ExpertFormat::MxFp8,
        experts,
        2 * width,
        hidden,
        &gu_codes,
        &gu_scales,
        None,
    );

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
    let dn_payload = native_expert_payload(
        ExpertFormat::MxFp8,
        experts,
        hidden,
        width,
        &dn_codes,
        &dn_scales,
        None,
    );

    let router = synthetic_f32(experts, hidden);
    let bias = vec![0.0f32; experts];

    let make_cpu_block = |activation: MoEActivation| {
        native_cpu_block(NativeCpuBlockSpec {
            experts,
            hidden,
            width,
            dtype: ModelDType::MXFP8,
            gate_up_payload: &gu_payload,
            down_payload: &dn_payload,
            rows: StackedRows::Interleaved,
            router: &router,
            bias: &bias,
            activation,
            router_score: RouterScore::ExactSigmoid,
            top_k,
            route_scale: 1.0,
            norm_eps: 0.0,
        })
    };

    let x: Vec<f32> = (0..hidden)
        .map(|i| ((i % 13) as f32 * 0.09 - 0.5).cos())
        .collect();

    let cuda = Cuda::new().expect("cuda device");
    let _gpu_guard = mantle_testkit::gpu_lock();
    let blas = Blas::new(&cuda).expect("cublas");
    let d_x = cuda.alloc_from(&x).expect("x");
    let d_router = cuda.alloc_from(&router).expect("router");
    let (d_gate_up, d_down) = device_native_pair(
        &cuda,
        ExpertFormat::MxFp8,
        experts,
        hidden,
        width,
        &gu_payload,
        &dn_payload,
    );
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
    let payload = native_expert_payload(
        ExpertFormat::NvFp4,
        experts,
        rows,
        cols,
        &codes,
        &scales,
        Some(&factors),
    );

    let cuda = Cuda::new().expect("cuda device");
    let _gpu_guard = mantle_testkit::gpu_lock();
    let d_w = device_native_experts(&cuda, ExpertFormat::NvFp4, experts, rows, cols, &payload);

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
    let nv_payload = native_expert_payload(
        ExpertFormat::NvFp4,
        experts,
        rows,
        cols,
        &nv_codes,
        &nv_scales,
        Some(&nv_factors),
    );
    let nv_layout = mcf::native_experts_layout(
        ExpertFormat::NvFp4,
        &[experts as u64, rows as u64, cols as u64],
        nv_payload.len(),
    )
    .expect("nvfp4 layout");
    let nv_weights =
        device_native_experts(&cuda, ExpertFormat::NvFp4, experts, rows, cols, &nv_payload);
    assert_eq!(
        NativeExpertWeights::planned_bytes(&nv_layout),
        nv_weights.byte_len()
    );

    let mx_codes = vec![0u8; experts * rows * cols];
    let mx_scales = vec![127u8; experts * rows * cols / 32];
    let mx_payload = native_expert_payload(
        ExpertFormat::MxFp8,
        experts,
        rows,
        cols,
        &mx_codes,
        &mx_scales,
        None,
    );
    let mx_layout = mcf::native_experts_layout(
        ExpertFormat::MxFp8,
        &[experts as u64, rows as u64, cols as u64],
        mx_payload.len(),
    )
    .expect("mxfp8 layout");
    let mx_weights =
        device_native_experts(&cuda, ExpertFormat::MxFp8, experts, rows, cols, &mx_payload);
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
    let bias = vec![0.0f32; experts];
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
    let nv_gu_payload = native_expert_payload(
        ExpertFormat::NvFp4,
        experts,
        2 * width,
        hidden,
        &nv_gu_codes,
        &nv_gu_scales,
        Some(&nv_gu_factors),
    );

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
    let nv_dn_payload = native_expert_payload(
        ExpertFormat::NvFp4,
        experts,
        hidden,
        width,
        &nv_dn_codes,
        &nv_dn_scales,
        Some(&nv_dn_factors),
    );

    let mx_gu_codes: Vec<u8> = (0..experts * 2 * width * hidden)
        .map(|i| ((((i * 7) & 1) << 7) as u8) | (((i * 13 + 5) % 0x48) as u8))
        .collect();
    let mx_gu_scales: Vec<u8> = (0..experts * 2 * width * hidden / 32)
        .map(|i| 124 + (i % 5) as u8)
        .collect();
    let mx_gu_payload = native_expert_payload(
        ExpertFormat::MxFp8,
        experts,
        2 * width,
        hidden,
        &mx_gu_codes,
        &mx_gu_scales,
        None,
    );

    let mx_dn_codes: Vec<u8> = (0..experts * hidden * width)
        .map(|i| ((((i * 11 + 1) & 1) << 7) as u8) | (((i * 17 + 3) % 0x48) as u8))
        .collect();
    let mx_dn_scales: Vec<u8> = (0..experts * hidden * width / 32)
        .map(|i| 123 + (i % 4) as u8)
        .collect();
    let mx_dn_payload = native_expert_payload(
        ExpertFormat::MxFp8,
        experts,
        hidden,
        width,
        &mx_dn_codes,
        &mx_dn_scales,
        None,
    );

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
        let cpu_block = native_cpu_block(NativeCpuBlockSpec {
            experts,
            hidden,
            width,
            dtype: dt,
            gate_up_payload: gu_p,
            down_payload: dn_p,
            rows: StackedRows::Interleaved,
            router: &router,
            bias: &bias,
            activation: MoEActivation::SoftcappedSwiglu {
                gate_cap: 12.0,
                up_cap: 8.0,
            },
            router_score: RouterScore::ExactSigmoid,
            top_k,
            route_scale: 1.0,
            norm_eps: 0.0,
        });
        let (_, cpu_out) = run_cpu_moe(&cpu_block, hidden, &x);
        let (d_gu, d_dn) = device_native_pair(&cuda, fmt, experts, hidden, width, gu_p, dn_p);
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
                native_expert_payload(
                    fmt,
                    experts,
                    odd_rows,
                    odd_cols,
                    &codes,
                    &scales,
                    Some(&factors),
                )
            }
            ExpertFormat::MxFp8 => {
                let codes: Vec<u8> = (0..experts * odd_rows * odd_cols)
                    .map(|i| ((((i * 5) & 1) << 7) as u8) | (((i * 11 + 3) % 0x48) as u8))
                    .collect();
                let scales: Vec<u8> = (0..experts * odd_rows * odd_cols / 32)
                    .map(|i| 124 + (i % 5) as u8)
                    .collect();
                native_expert_payload(fmt, experts, odd_rows, odd_cols, &codes, &scales, None)
            }
            ExpertFormat::MxFp4 => unreachable!("loop uses NvFp4/MxFp8 only"),
        };
        let mat = device_native_experts(&cuda, fmt, experts, odd_rows, odd_cols, &payload);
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
                native_expert_payload(fmt, experts, rows, cols, &codes, &scales, Some(&factors))
            }
            ExpertFormat::MxFp8 => {
                let codes: Vec<u8> = (0..experts * rows * cols)
                    .map(|i| ((((i * 5) & 1) << 7) as u8) | (((i * 11 + 3) % 0x48) as u8))
                    .collect();
                let scales: Vec<u8> = (0..experts * rows * cols / 32)
                    .map(|i| 124 + (i % 5) as u8)
                    .collect();
                native_expert_payload(fmt, experts, rows, cols, &codes, &scales, None)
            }
            ExpertFormat::MxFp4 => unreachable!("loop uses NvFp4/MxFp8 only"),
        };
        let mat = device_native_experts(&cuda, fmt, experts, rows, cols, &payload);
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

    let nv_gu_raw = native_expert_payload(
        ExpertFormat::NvFp4,
        experts,
        2 * width,
        hidden,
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
    );
    let nv_dn_raw = native_expert_payload(
        ExpertFormat::NvFp4,
        experts,
        hidden,
        width,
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
    );
    let mx_gu_raw = native_expert_payload(
        ExpertFormat::MxFp8,
        experts,
        2 * width,
        hidden,
        &(0..experts * 2 * width * hidden)
            .map(|i| ((((i * 5) & 1) << 7) as u8) | (((i * 11 + 3) % 0x48) as u8))
            .collect::<Vec<_>>(),
        &(0..experts * 2 * width * hidden / 32)
            .map(|i| 124 + (i % 5) as u8)
            .collect::<Vec<_>>(),
        None,
    );
    let mx_dn_raw = native_expert_payload(
        ExpertFormat::MxFp8,
        experts,
        hidden,
        width,
        &(0..experts * hidden * width)
            .map(|i| ((((i * 9) & 1) << 7) as u8) | (((i * 17 + 7) % 0x48) as u8))
            .collect::<Vec<_>>(),
        &(0..experts * hidden * width / 32)
            .map(|i| 124 + (i % 5) as u8)
            .collect::<Vec<_>>(),
        None,
    );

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
        let bias = vec![0.0f32; experts];
        let block = native_cpu_block(NativeCpuBlockSpec {
            experts,
            hidden,
            width,
            dtype: dt,
            gate_up_payload: &gu_bytes,
            down_payload: &dn_bytes,
            rows: StackedRows::Halves,
            router: &router,
            bias: &bias,
            activation: MoEActivation::Silu,
            router_score: RouterScore::Softmax,
            top_k,
            route_scale: 1.0,
            norm_eps: 0.0,
        });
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

        let (d_gu, d_dn) =
            device_native_pair(&cuda, fmt, experts, hidden, width, &gu_bytes, &dn_bytes);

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
