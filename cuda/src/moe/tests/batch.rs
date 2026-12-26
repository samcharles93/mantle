use super::*;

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
