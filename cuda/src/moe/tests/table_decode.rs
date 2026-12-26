use super::*;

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
    let sep = separate_table_fixture(
        &cuda,
        experts,
        hidden,
        width,
        1,
        21,
        41,
        |e| e % 3 == 0,
        |e| e % 2 == 1,
    );
    let sep_cpu = cpu_moe_block(CpuMoeBlockSpec {
        experts: sep.cpu_experts(),
        hidden,
        router: &router,
        bias: &bias,
        activation: MoEActivation::Silu,
        router_score: RouterScore::ExactSigmoid,
        top_k,
        route_scale: 1.5,
        norm_eps: 1e-6,
    });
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
        &sep.layout,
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
        &sep.layout,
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
        let fixture = stacked_table_fixture(
            &cuda,
            experts,
            hidden,
            width,
            71,
            91,
            tq,
            table_gate_up_layout(rows_order),
        );
        let cpu_stacked = cpu_moe_block(CpuMoeBlockSpec {
            experts: fixture.cpu_experts(experts, width, rows_order),
            hidden,
            router: &router,
            bias: &bias,
            activation: act,
            router_score: score,
            top_k,
            route_scale: 1.0,
            norm_eps: 0.0,
        });
        let (_, want) = run_cpu_moe(&cpu_stacked, hidden, &x);
        routed_table_ffn(
            &cuda,
            &blas,
            &d_x,
            &d_router,
            Some(&d_bias),
            bias.len(),
            &fixture.layout,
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
            &fixture.layout,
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
        let bias = [0.25f32, -0.1, 0.3, -0.2];
        let x: Vec<f32> = (0..hidden)
            .map(|i| ((i % 23) as f32 * 0.09 - 1.0).sin() * 0.75)
            .collect();
        let wrong_x: Vec<f32> = x.iter().map(|v| -v * 0.65 + 0.12).collect();

        let (cpu_experts, dev_layout) = if separate {
            let fixture = separate_table_fixture(
                &cuda,
                experts,
                hidden,
                width,
                3,
                17,
                31,
                |e| e % 2 == 1,
                |e| e % 2 == 1,
            );
            (fixture.cpu_experts(), fixture.layout)
        } else {
            let fixture = stacked_table_fixture(
                &cuda,
                experts,
                hidden,
                width,
                53,
                79,
                tq,
                TableGateUpLayout::Interleaved,
            );
            (
                fixture.cpu_experts(experts, width, StackedRows::Interleaved),
                fixture.layout,
            )
        };

        let cpu_block = cpu_moe_block(CpuMoeBlockSpec {
            experts: cpu_experts,
            hidden,
            router: &router,
            bias: &bias,
            activation: MoEActivation::Silu,
            router_score: RouterScore::ExactSigmoid,
            top_k,
            route_scale: 1.25,
            norm_eps: 1e-6,
        });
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
            separate_table_fixture(
                &cuda,
                experts,
                hidden,
                width,
                5,
                19,
                37,
                |e| e % 2 == 1,
                |e| e % 2 == 1,
            )
            .layout
        } else {
            stacked_table_fixture(
                &cuda,
                experts,
                hidden,
                width,
                61,
                83,
                tq,
                TableGateUpLayout::Interleaved,
            )
            .layout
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
        let bias: Vec<f32> = (0..experts).map(|i| (i as f32 - 4.0) * 0.07).collect();
        let x: Vec<f32> = (0..hidden)
            .map(|i| ((i % 23) as f32 * 0.09 - 1.0).sin() * 0.75)
            .collect();
        let fixture = separate_table_fixture(
            &cuda,
            experts,
            hidden,
            width,
            3,
            17,
            31,
            |e| e % 2 == 1,
            |e| e % 2 == 1,
        );
        let cpu_block = cpu_moe_block(CpuMoeBlockSpec {
            experts: fixture.cpu_experts(),
            hidden,
            router: &router,
            bias: &bias,
            activation: MoEActivation::Silu,
            router_score: RouterScore::ExactSigmoid,
            top_k,
            route_scale: 1.0,
            norm_eps: 0.0,
        });
        let dev_layout = fixture.layout;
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
fn mask_resident_routing_zeroes_cold_and_invalid_slots_and_rejects_oversized_batch() {
    let _lock = mantle_testkit::gpu_lock();
    let Ok(cuda) = Cuda::new() else {
        return;
    };
    let experts = 6usize;
    let hidden = 32usize;
    let width = 32usize;
    let (gu_dt, gu_raw) = mcf::encode_nq_tensor(
        &vec![0.1f32; experts * 2 * width * hidden],
        experts * 2 * width,
        hidden,
        32,
    )
    .unwrap();
    let (dn_dt, dn_raw) = mcf::encode_nq_tensor(
        &vec![0.1f32; experts * hidden * width],
        experts * hidden,
        width,
        32,
    )
    .unwrap();
    let gu = Mat::from_owned_raw(experts * 2 * width, hidden, gu_dt, gu_raw).unwrap();
    let dn = Mat::from_owned_raw(experts * hidden, width, dn_dt, dn_raw).unwrap();
    let mut pool = TableExpertPool::new_stacked(
        &cuda,
        &gu,
        &dn,
        experts,
        width,
        hidden,
        TableGateUpLayout::Interleaved,
        2,
    )
    .unwrap();
    pool.upload_set(&cuda, &gu, &dn, &[1, 4]).unwrap();

    let mut d_idx = cuda.alloc_i32(6).unwrap();
    let mut d_wts = cuda.alloc_f32(6).unwrap();
    d_idx
        .upload_i32_prefix(&cuda, &[1, 2, 4, -1, 99, 0])
        .unwrap();
    d_wts
        .upload_f32_at(&cuda, 0, &[0.5, 0.4, 0.3, 0.2, 0.1, 0.6])
        .unwrap();
    pool.mask_resident_routing(&cuda, &mut d_idx, &mut d_wts, 6)
        .unwrap();
    let mut got_idx = vec![0i32; 6];
    let mut got_wts = vec![0.0f32; 6];
    d_idx.download_i32_prefix(&cuda, &mut got_idx).unwrap();
    d_wts.download(&cuda, &mut got_wts).unwrap();
    assert_eq!(got_idx, vec![1, 0, 4, 0, 0, 0]);
    assert_eq!(got_wts, vec![0.5, 0.0, 0.3, 0.0, 0.0, 0.0]);

    let d_x = cuda.alloc_f32(hidden).unwrap();
    let mut d_out = cuda.alloc_f32(hidden).unwrap();
    let mut scratch = TableRoutedBatchScratch::default();
    let err = routed_table_ffn_batch_masked(
        &cuda,
        &d_x,
        &pool,
        2,
        RoutedActivation::Silu,
        &mut scratch,
        &mut d_out,
        SMALL_BATCH_DIRECT_MAX + 1,
        false,
    )
    .unwrap_err();
    assert!(err.to_string().contains("must be in 1..="));
}
