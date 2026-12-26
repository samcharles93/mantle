use super::*;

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
