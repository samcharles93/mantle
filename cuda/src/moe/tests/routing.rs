use super::*;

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

#[test]
fn scaled_split_rates_keep_fewer_experts_on_weaker_non_vnni_hosts() {
    let bytes = 1_769_472;
    let macs = 3 * 2048 * 512;
    let counts = vec![8usize; 256];
    let laptop = SplitRates::scaled_for_host(16, true);
    let skylake = SplitRates::scaled_for_host(8, false);
    assert_eq!(laptop, SplitRates::MEASURED);
    assert!(skylake.host_expert_bytes_per_sec < laptop.host_expert_bytes_per_sec);
    assert!(skylake.host_slot_macs_per_sec < laptop.host_slot_macs_per_sec);
    let laptop_taken = choose_host_experts(&counts, bytes, macs, &laptop)
        .into_iter()
        .filter(|&h| h)
        .count();
    let skylake_taken = choose_host_experts(&counts, bytes, macs, &skylake)
        .into_iter()
        .filter(|&h| h)
        .count();
    assert!(
        skylake_taken < laptop_taken,
        "weaker non-VNNI host should take fewer experts ({skylake_taken} vs {laptop_taken})"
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
    let table_fixture = stacked_table_fixture(
        &cuda,
        experts,
        hidden,
        width,
        71,
        73,
        false,
        TableGateUpLayout::Interleaved,
    );
    let table_layout = table_fixture.layout;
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
    let gu_payload = native_expert_payload(
        ExpertFormat::NvFp4,
        experts,
        2 * width,
        hidden,
        &nv_gu_codes,
        &nv_gu_scales,
        Some(&nv_gu_factors),
    );
    let dn_payload = native_expert_payload(
        ExpertFormat::NvFp4,
        experts,
        hidden,
        width,
        &nv_dn_codes,
        &nv_dn_scales,
        Some(&nv_dn_factors),
    );
    let (nv_gu, nv_dn) = device_native_pair(
        &cuda,
        ExpertFormat::NvFp4,
        experts,
        hidden,
        width,
        &gu_payload,
        &dn_payload,
    );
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
