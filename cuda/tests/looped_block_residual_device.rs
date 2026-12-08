//! CUDA kernel and end-to-end device parity tests for block-attention residuals,
//! causal short convolutions, headwise L2 clipping, position log scaling,
//! sink/relative-bias attention, and looped multi-pass execution.
//!
//! Without a CUDA device each test prints why it skipped.

use std::path::{Path, PathBuf};

use mantle_cuda::{
    AttentionBiasInputs, AttentionSplits, Cuda, DeviceModel, DeviceOptions,
    attention_batch_mixed_biased, attention_decode_mixed_biased, block_residual_multi,
    causal_short_conv_dynamic, causal_short_conv_static, l2_clip_headwise, log_scale_positions,
    mul_sigmoid, rms0_concat_pair, rms0_headwise, store_kv_pairs_f16, store_kv_q8_rows,
    tanh_gated_blend, tanh_gated_blend_in_place,
};
use mantle_engine::generate::Model as _;
use mantle_engine::inkling::InklingModel;
use mantle_engine::loader::{LoadOptions, load_model};
use mantle_ops::{
    AttentionMask, CachedAttentionGeometry, CachedAttentionInputs, DynamicConvStepGeometry,
    block_attention_residual_multi, cached_attention,
    elementwise::{mul_exact_sigmoid, tanh_gated_blend as cpu_tanh_gated_blend},
    l2_clip_headwise as cpu_l2_clip, log_scale_positions as cpu_log_scale, rms0,
    scaled_l2_clip_headwise as cpu_scaled_l2_clip, short_conv_dynamic_step, short_conv_static_step,
};

const PROMPT: [u32; 8] = [1, 2, 3, 4, 5, 6, 7, 8];

fn fixture() -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR")).join("../oracle/inkling/tiny-model/tiny.mcf")
}

fn det_vec(len: usize, seed: usize) -> Vec<f32> {
    (0..len)
        .map(|i| {
            let x = ((i + 1) * (seed * 31 + 17)) % 97;
            (x as f32 - 48.0) * 0.03
        })
        .collect()
}

fn relative(got: &[f32], want: &[f32]) -> f32 {
    let scale = want.iter().fold(0.0f32, |m, v| m.max(v.abs())).max(1e-30);
    mantle_testkit::max_abs_diff_checked(got, want, "values") / scale
}

#[test]
fn block_residual_and_prep_kernels_match_cpu_ops() {
    let Ok(cuda) = Cuda::new() else {
        eprintln!("skip: no CUDA device");
        return;
    };
    let _gpu_guard = mantle_testkit::gpu_lock();

    // 1. block_residual_multi (3 rows, 3 queries, hidden = 64).
    let hidden = 64;
    let rows = 3;
    let n_queries = 3;
    let flat = det_vec(rows * hidden, 3);
    let queries = det_vec(n_queries * hidden, 7);
    let mut normed = vec![0.0f32; rows * hidden];
    let mut cpu_outs = [
        vec![0.0f32; hidden],
        vec![0.0f32; hidden],
        vec![0.0f32; hidden],
    ];
    let q_views: Vec<&[f32]> = (0..n_queries)
        .map(|q| &queries[q * hidden..(q + 1) * hidden])
        .collect();
    {
        let mut out_views: Vec<&mut [f32]> = cpu_outs.iter_mut().map(Vec::as_mut_slice).collect();
        block_attention_residual_multi(&flat, rows, &q_views, 1e-6, &mut normed, &mut out_views)
            .expect("cpu block residual");
    }
    let d_stack = cuda
        .alloc_from(&flat[..(rows - 1) * hidden])
        .expect("d_stack");
    let d_cur = cuda
        .alloc_from(&flat[(rows - 1) * hidden..])
        .expect("d_cur");
    let d_queries = cuda.alloc_from(&queries).expect("d_queries");
    let mut d_outs = cuda.alloc_f32(n_queries * hidden).expect("d_outs");
    block_residual_multi(
        &cuda,
        Some(&d_stack),
        &d_cur,
        &d_queries,
        &mut d_outs,
        1e-6,
        rows,
        n_queries,
        1,
        hidden,
        hidden,
        hidden,
    )
    .expect("gpu block residual");
    let mut gpu_outs = vec![0.0f32; n_queries * hidden];
    d_outs.download(&cuda, &mut gpu_outs).expect("download");
    let cpu_flat: Vec<f32> = cpu_outs.into_iter().flatten().collect();
    assert!(relative(&gpu_outs, &cpu_flat) < 1e-5);

    // 2. l2_clip_headwise (unscaled and scaled).
    let head_dim = 16;
    let heads = 4;
    let src = det_vec(heads * head_dim, 11);
    let scale = det_vec(heads * head_dim, 13);
    let mut cpu_unscaled = vec![0.0f32; heads * head_dim];
    let mut cpu_scaled = vec![0.0f32; heads * head_dim];
    cpu_l2_clip(&mut cpu_unscaled, &src, head_dim, 1.5).expect("cpu l2 clip");
    cpu_scaled_l2_clip(&mut cpu_scaled, &src, &scale, head_dim, 1.0).expect("cpu scaled l2 clip");

    let d_src = cuda.alloc_from(&src).expect("d_src");
    let d_scale = cuda.alloc_from(&scale).expect("d_scale");
    let mut d_dst = cuda.alloc_f32(heads * head_dim).expect("d_dst");
    l2_clip_headwise(&cuda, &mut d_dst, &d_src, None, head_dim, heads, heads, 1.5)
        .expect("gpu l2 clip");
    let mut got = vec![0.0f32; heads * head_dim];
    d_dst.download(&cuda, &mut got).expect("download");
    assert!(relative(&got, &cpu_unscaled) < 1e-5);

    l2_clip_headwise(
        &cuda,
        &mut d_dst,
        &d_src,
        Some(&d_scale),
        head_dim,
        heads,
        heads,
        1.0,
    )
    .expect("gpu scaled l2 clip");
    d_dst.download(&cuda, &mut got).expect("download");
    assert!(relative(&got, &cpu_scaled) < 1e-5);

    // 3. log_scale_positions.
    let mut cpu_log = vec![0.0f32; 2 * hidden];
    let log_src = det_vec(2 * hidden, 19);
    cpu_log_scale(&mut cpu_log, &log_src, hidden, &[3, 15], 0.15, 8).expect("cpu log scale");
    let d_log_src = cuda.alloc_from(&log_src).expect("d_log_src");
    let mut d_log_dst = cuda.alloc_f32(2 * hidden).expect("d_log_dst");
    log_scale_positions(&cuda, &mut d_log_dst, &d_log_src, hidden, 1, 3, 0.15, 8)
        .expect("gpu log scale 3");
    let mut got_log = vec![0.0f32; 2 * hidden];
    d_log_dst
        .download(&cuda, &mut got_log)
        .expect("download log 3");
    assert!(relative(&got_log[..hidden], &cpu_log[..hidden]) < 1e-5);

    let d_log_src2 = cuda.alloc_from(&log_src[hidden..]).expect("d_log_src2");
    let mut d_log_dst2 = cuda.alloc_f32(hidden).expect("d_log_dst2");
    log_scale_positions(&cuda, &mut d_log_dst2, &d_log_src2, hidden, 1, 15, 0.15, 8)
        .expect("gpu log scale 15");
    let mut got_log2 = vec![0.0f32; hidden];
    d_log_dst2
        .download(&cuda, &mut got_log2)
        .expect("download log 15");
    assert!(relative(&got_log2, &cpu_log[hidden..]) < 1e-5);

    // 4. rms0_headwise, tanh_gated_blend, mul_sigmoid.
    let mut cpu_rms0 = vec![0.0f32; heads * head_dim];
    for h in 0..heads {
        rms0(
            &mut cpu_rms0[h * head_dim..(h + 1) * head_dim],
            &src[h * head_dim..(h + 1) * head_dim],
            1e-5,
        );
    }
    rms0_headwise(&cuda, &mut d_dst, &d_src, 1e-5, head_dim, heads).expect("gpu rms0");
    d_dst.download(&cuda, &mut got).expect("download");
    assert!(relative(&got, &cpu_rms0) < 1e-5);

    let msg = det_vec(hidden, 23);
    let forget = det_vec(hidden, 29);
    let gain = det_vec(hidden, 31);
    let mut cpu_blend = vec![0.0f32; hidden];
    cpu_tanh_gated_blend(&mut cpu_blend, &flat[..hidden], &msg, &forget, &gain);
    let d_h = cuda.alloc_from(&flat[..hidden]).expect("d_h");
    let d_m = cuda.alloc_from(&msg).expect("d_m");
    let d_f = cuda.alloc_from(&forget).expect("d_f");
    let d_g = cuda.alloc_from(&gain).expect("d_g");
    let mut d_b = cuda.alloc_f32(hidden).expect("d_b");
    tanh_gated_blend(&cuda, &mut d_b, &d_h, &d_m, &d_f, &d_g, hidden).expect("gpu blend");
    let mut got_b = vec![0.0f32; hidden];
    d_b.download(&cuda, &mut got_b).expect("download");
    assert!(relative(&got_b, &cpu_blend) < 1e-5);

    // rms0_concat_pair & tanh_gated_blend_in_place with non-zero message offset.
    let mut cpu_concat = vec![0.0f32; 2 * hidden];
    rms0(&mut cpu_concat[..hidden], &flat[..hidden], 1e-5);
    rms0(&mut cpu_concat[hidden..], &msg, 1e-5);
    let mut msg_padded = vec![0.0f32; 2 * hidden];
    msg_padded[hidden..].copy_from_slice(&msg);
    let d_msg_padded = cuda.alloc_from(&msg_padded).expect("d_msg_padded");
    let mut d_concat = cuda.alloc_f32(2 * hidden).expect("d_concat");
    rms0_concat_pair(
        &cuda,
        &mut d_concat,
        &d_h,
        &d_msg_padded,
        hidden,
        1e-5,
        hidden,
        1,
    )
    .expect("gpu rms0_concat_pair");
    let mut got_concat = vec![0.0f32; 2 * hidden];
    d_concat.download(&cuda, &mut got_concat).expect("download");
    assert!(relative(&got_concat, &cpu_concat) < 1e-5);

    let mut d_h_ip = cuda.alloc_from(&flat[..hidden]).expect("d_h_ip");
    tanh_gated_blend_in_place(
        &cuda,
        &mut d_h_ip,
        &d_msg_padded,
        hidden,
        &d_f,
        &d_g,
        hidden,
    )
    .expect("gpu blend in-place");
    d_h_ip.download(&cuda, &mut got_b).expect("download");
    assert!(relative(&got_b, &cpu_blend) < 1e-5);

    let mut cpu_sig = flat[..hidden].to_vec();
    mul_exact_sigmoid(&mut cpu_sig, &gain);
    let mut d_sig = cuda.alloc_from(&flat[..hidden]).expect("d_sig");
    mul_sigmoid(&cuda, &mut d_sig, &d_g, hidden).expect("gpu sigmoid");
    d_sig.download(&cuda, &mut got_b).expect("download");
    assert!(relative(&got_b, &cpu_sig) < 1e-5);
}

#[test]
fn causal_short_conv_and_biased_attention_match_cpu_ops() {
    let Ok(cuda) = Cuda::new() else {
        eprintln!("skip: no CUDA device");
        return;
    };
    let _gpu_guard = mantle_testkit::gpu_lock();

    // Static & dynamic causal short conv over 3 sequential tokens.
    let channels = 32;
    let heads = 4;
    let head_dim = 8;
    let kernel = 4;
    let seq = 3;
    let xs = det_vec(seq * channels, 37);
    let w_static = det_vec(channels * kernel, 41);
    let mut cpu_state = vec![0.0f32; (kernel - 1) * channels];
    let mut cpu_out = vec![0.0f32; seq * channels];
    for t in 0..seq {
        short_conv_static_step(
            &mut cpu_out[t * channels..(t + 1) * channels],
            &xs[t * channels..(t + 1) * channels],
            &w_static,
            &mut cpu_state,
            channels,
            kernel,
        )
        .expect("cpu static conv");
    }
    let d_xs = cuda.alloc_from(&xs).expect("d_xs");
    let d_w = cuda.alloc_from(&w_static).expect("d_w");
    let mut d_state = cuda
        .alloc_from(&vec![0.0f32; (kernel - 1) * channels])
        .expect("d_state");
    let mut d_out = cuda.alloc_f32(seq * channels).expect("d_out");
    causal_short_conv_static(
        &cuda,
        &mut d_out,
        &d_xs,
        &d_w,
        &mut d_state,
        seq,
        channels,
        kernel,
    )
    .expect("gpu static conv");
    let mut got_out = vec![0.0f32; seq * channels];
    let mut got_state = vec![0.0f32; (kernel - 1) * channels];
    d_out.download(&cuda, &mut got_out).expect("download");
    d_state.download(&cuda, &mut got_state).expect("download");
    assert!(relative(&got_out, &cpu_out) < 1e-5);
    assert!(relative(&got_state, &cpu_state) < 1e-5);

    let dyn_w = det_vec(kernel * channels, 43);
    let dyn_taps = det_vec(seq * heads * kernel, 47);
    let mut cpu_dstate = vec![0.0f32; (kernel - 1) * channels];
    let mut cpu_dout = vec![0.0f32; seq * channels];
    for t in 0..seq {
        short_conv_dynamic_step(
            &mut cpu_dout[t * channels..(t + 1) * channels],
            &xs[t * channels..(t + 1) * channels],
            &dyn_w,
            &dyn_taps[t * heads * kernel..(t + 1) * heads * kernel],
            &mut cpu_dstate,
            DynamicConvStepGeometry {
                heads,
                head_dim,
                kernel,
            },
        )
        .expect("cpu dynamic conv");
    }
    let d_dw = cuda.alloc_from(&dyn_w).expect("d_dw");
    let d_dtaps = cuda.alloc_from(&dyn_taps).expect("d_dtaps");
    let mut d_dstate = cuda
        .alloc_from(&vec![0.0f32; (kernel - 1) * channels])
        .expect("d_dstate");
    causal_short_conv_dynamic(
        &cuda,
        &mut d_out,
        &d_xs,
        &d_dw,
        &d_dtaps,
        &mut d_dstate,
        seq,
        heads,
        head_dim,
        kernel,
    )
    .expect("gpu dynamic conv");
    d_out.download(&cuda, &mut got_out).expect("download");
    d_dstate.download(&cuda, &mut got_state).expect("download");
    assert!(relative(&got_out, &cpu_dout) < 1e-5);
    assert!(relative(&got_state, &cpu_dstate) < 1e-5);

    // Biased + sink cached attention (decode and batched).
    let n_head = 4;
    let kv_heads = 2;
    let hdim = 16;
    let kv_stride = kv_heads * hdim;
    let d_rel = 4;
    let extent = 6;
    let cache_len = 16;
    let pos = 5;
    let ks = det_vec((pos + 1) * kv_stride, 53);
    let vs = det_vec((pos + 1) * kv_stride, 59);
    let q = det_vec(n_head * hdim, 61);
    let sinks = det_vec(n_head, 67);
    let rel_states = det_vec(n_head * d_rel, 71);
    let rel_proj = det_vec(d_rel * extent, 73);
    let scale = 1.0 / (hdim as f32).sqrt();

    let mut cpu_attn = vec![0.0f32; n_head * hdim];
    let mut scores = vec![0.0f32; pos + 1];
    cached_attention(
        &mut cpu_attn,
        CachedAttentionInputs {
            query: &q,
            keys: &ks,
            values: &vs,
            sinks: Some(&sinks),
            bias: Some((&rel_states, &rel_proj, d_rel)),
        },
        &mut scores,
        CachedAttentionGeometry {
            heads: n_head,
            kv_heads,
            head_dim: hdim,
            position: pos,
            count: 1,
            mask: AttentionMask::Causal,
            scaling: scale,
        },
    )
    .expect("cpu biased attention");

    let mut d_cache_k = cuda.alloc_f16(cache_len * kv_stride).expect("d_cache_k");
    let mut d_cache_v = cuda.alloc_f16(cache_len * kv_stride).expect("d_cache_v");
    for t in 0..=pos {
        let dk = cuda
            .alloc_from(&ks[t * kv_stride..(t + 1) * kv_stride])
            .expect("dk");
        let dv = cuda
            .alloc_from(&vs[t * kv_stride..(t + 1) * kv_stride])
            .expect("dv");
        store_kv_pairs_f16(
            &cuda,
            &mut d_cache_k,
            &mut d_cache_v,
            &dk,
            &dv,
            t,
            kv_stride,
        )
        .expect("store kv");
    }
    let d_q = cuda.alloc_from(&q).expect("d_q");
    let d_sinks = cuda.alloc_from(&sinks).expect("d_sinks");
    let d_rel_buf = cuda.alloc_from(&rel_states).expect("d_rel");
    let d_proj = cuda.alloc_from(&rel_proj).expect("d_proj");
    let mut d_attn_out = cuda.alloc_f32(n_head * hdim).expect("d_attn_out");
    let mut splits = AttentionSplits::new(&cuda, n_head * hdim, n_head).expect("splits");
    let extras = AttentionBiasInputs {
        sinks: Some(&d_sinks),
        rel_bias: Some((&d_rel_buf, &d_proj, d_rel, extent)),
    };
    attention_decode_mixed_biased(
        &cuda,
        &d_q,
        &mut d_attn_out,
        &mut splits,
        Some(&d_cache_k),
        Some(&d_cache_v),
        None,
        None,
        None,
        None,
        false,
        false,
        pos,
        0,
        kv_stride,
        hdim,
        n_head,
        kv_heads,
        cache_len,
        0,
        false,
        scale,
        0.0,
        extras,
    )
    .expect("gpu decode biased attention");
    let mut gpu_attn = vec![0.0f32; n_head * hdim];
    d_attn_out.download(&cuda, &mut gpu_attn).expect("download");
    assert!(relative(&gpu_attn, &cpu_attn) < 2e-3);

    attention_batch_mixed_biased(
        &cuda,
        &d_q,
        &mut d_attn_out,
        Some(&d_cache_k),
        Some(&d_cache_v),
        None,
        None,
        None,
        None,
        false,
        false,
        1,
        pos,
        kv_stride,
        hdim,
        n_head,
        kv_heads,
        cache_len,
        0,
        scale,
        0.0,
        0,
        false,
        extras,
    )
    .expect("gpu batch biased attention");
    d_attn_out.download(&cuda, &mut gpu_attn).expect("download");
    assert!(relative(&gpu_attn, &cpu_attn) < 2e-3);
}

#[test]
fn looped_block_residual_device_matches_cpu_across_passes() {
    if Cuda::new().is_err() {
        eprintln!("skip: no CUDA device");
        return;
    }
    let _gpu_guard = mantle_testkit::gpu_lock();

    for passes in [1usize, 2, 3] {
        let instance = load_model(fixture(), 64, &LoadOptions::default()).expect("cpu load");
        let mut cpu = InklingModel::new(instance, passes).expect("cpu model");
        let want: Vec<Vec<f32>> = PROMPT
            .iter()
            .map(|&t| cpu.forward_token(t as i32).expect("cpu token"))
            .collect();

        let cuda = Cuda::new().expect("cuda");
        let opts = DeviceOptions {
            max_context: 64,
            host_routed_experts: true,
            loop_passes: Some(passes),
            ..DeviceOptions::default()
        };
        let mut device = DeviceModel::load(cuda, fixture(), &opts).expect("device load");
        let mut worst = 0.0f32;
        let mut wrong_pos = f32::INFINITY;
        for (i, &t) in PROMPT.iter().enumerate() {
            let got = device.forward_token(t).expect("device token");
            assert_eq!(got.len(), want[i].len());
            worst = worst.max(relative(&got, &want[i]));
            if let Some(next) = want.get(i + 1) {
                wrong_pos = wrong_pos.min(relative(&got, next));
            }
            let got_top = got
                .iter()
                .enumerate()
                .max_by(|a, b| a.1.total_cmp(b.1))
                .map(|(idx, _)| idx);
            let want_top = want[i]
                .iter()
                .enumerate()
                .max_by(|a, b| a.1.total_cmp(b.1))
                .map(|(idx, _)| idx);
            assert_eq!(
                got_top, want_top,
                "passes={passes} pos={i}: greedy token mismatch"
            );
        }
        eprintln!(
            "looped passes={passes}: residual {worst:.2e}, against next position {wrong_pos:.2e}"
        );
        assert!(worst < 5e-3, "passes={passes}: decode residual {worst:.2e}");
        assert!(
            wrong_pos > 100.0 * worst,
            "passes={passes}: insufficient discrimination ({worst:.2e} vs {wrong_pos:.2e})"
        );

        // Reset + batched prefill must run batched and match the final logits,
        // and the following decode step must match the CPU continuation.
        device.reset().expect("reset");
        let last = device.prefill(&PROMPT).expect("prefill");
        let stats = device.last_prefill();
        assert!(
            stats.batched,
            "passes={passes}: expected batched prefill, got {stats:?}"
        );
        assert!(
            relative(&last, want.last().expect("last")) < 5e-3,
            "passes={passes}: batched prefill residual"
        );
        let cpu_next = cpu.forward_token(9).expect("cpu follow-up");
        let gpu_next = device.forward_token(9).expect("gpu follow-up");
        assert!(
            relative(&gpu_next, &cpu_next) < 5e-3,
            "passes={passes}: decode after batched prefill diverged"
        );

        // Multi-chunk batched prefill (3 + 3 + 2 tokens) must carry KV and conv
        // state across chunks cleanly.
        device.reset().expect("reset chunked");
        device.cap_prefill_batch_rows(3);
        let chunked = device.prefill(&PROMPT).expect("chunked prefill");
        let stats = device.last_prefill();
        assert!(
            stats.batched && stats.chunks == 3,
            "passes={passes}: {stats:?}"
        );
        assert!(
            relative(&chunked, want.last().expect("last")) < 5e-3,
            "passes={passes}: chunked prefill residual"
        );
        let gpu_chunked_next = device.forward_token(9).expect("gpu chunked follow-up");
        assert!(
            relative(&gpu_chunked_next, &cpu_next) < 5e-3,
            "passes={passes}: decode after chunked prefill diverged"
        );
    }
}

#[test]
fn batched_q8_kv_store_and_biased_attention_matches_cpu() {
    let Ok(cuda) = Cuda::new() else {
        eprintln!("skip: no CUDA device");
        return;
    };
    let _gpu_guard = mantle_testkit::gpu_lock();

    let n_head = 4usize;
    let kv_heads = 2usize;
    let hdim = 32usize;
    let kv_stride = kv_heads * hdim;
    let blocks_per_row = kv_stride / 32;
    let d_rel = 4usize;
    let extent = 12usize;
    let cache_len = 16usize;
    let seq = 8usize;
    let scale = 1.0 / (hdim as f32).sqrt();

    let qs = det_vec(seq * n_head * hdim, 41);
    let ks = det_vec(seq * kv_stride, 53);
    let vs = det_vec(seq * kv_stride, 59);
    let sinks = det_vec(seq * n_head, 67);
    let rel_states = det_vec(seq * n_head * d_rel, 71);
    let rel_proj = det_vec(d_rel * extent, 73);

    let mut cpu_out = vec![0.0f32; seq * n_head * hdim];
    let mut scores = vec![0.0f32; seq];
    for pos in 0..seq {
        cached_attention(
            &mut cpu_out[pos * n_head * hdim..(pos + 1) * n_head * hdim],
            CachedAttentionInputs {
                query: &qs[pos * n_head * hdim..(pos + 1) * n_head * hdim],
                keys: &ks[..(pos + 1) * kv_stride],
                values: &vs[..(pos + 1) * kv_stride],
                sinks: Some(&sinks[pos * n_head..(pos + 1) * n_head]),
                bias: Some((
                    &rel_states[pos * n_head * d_rel..(pos + 1) * n_head * d_rel],
                    &rel_proj,
                    d_rel,
                )),
            },
            &mut scores[..pos + 1],
            CachedAttentionGeometry {
                heads: n_head,
                kv_heads,
                head_dim: hdim,
                position: pos,
                count: 1,
                mask: AttentionMask::Causal,
                scaling: scale,
            },
        )
        .expect("cpu q8 biased attention");
    }

    let d_q = cuda.alloc_from(&qs).expect("d_q");
    let d_k = cuda.alloc_from(&ks).expect("d_k");
    let d_v = cuda.alloc_from(&vs).expect("d_v");
    let mut d_cache_k = cuda.alloc_i8(cache_len * kv_stride).expect("k_q8");
    let mut d_cache_ks = cuda.alloc_f32(cache_len * blocks_per_row).expect("k_sc");
    let mut d_cache_v = cuda.alloc_i8(cache_len * kv_stride).expect("v_q8");
    let mut d_cache_vs = cuda.alloc_f32(cache_len * blocks_per_row).expect("v_sc");
    store_kv_q8_rows(
        &cuda,
        &mut d_cache_k,
        &mut d_cache_ks,
        &mut d_cache_v,
        &mut d_cache_vs,
        &d_k,
        &d_v,
        0,
        0,
        seq,
        kv_stride,
        blocks_per_row,
        cache_len,
    )
    .expect("store_kv_q8_rows");

    let d_sinks = cuda.alloc_from(&sinks).expect("d_sinks");
    let d_rel_buf = cuda.alloc_from(&rel_states).expect("d_rel");
    let d_proj = cuda.alloc_from(&rel_proj).expect("d_proj");
    let mut d_attn_out = cuda.alloc_f32(seq * n_head * hdim).expect("d_attn_out");
    let extras = AttentionBiasInputs {
        sinks: Some(&d_sinks),
        rel_bias: Some((&d_rel_buf, &d_proj, d_rel, extent)),
    };
    attention_batch_mixed_biased(
        &cuda,
        &d_q,
        &mut d_attn_out,
        None,
        None,
        Some(&d_cache_k),
        Some(&d_cache_v),
        Some(&d_cache_ks),
        Some(&d_cache_vs),
        true,
        true,
        seq,
        0,
        kv_stride,
        hdim,
        n_head,
        kv_heads,
        cache_len,
        blocks_per_row,
        scale,
        0.0,
        0,
        false,
        extras,
    )
    .expect("gpu batched q8 biased attention");

    let mut gpu_out = vec![0.0f32; seq * n_head * hdim];
    d_attn_out.download(&cuda, &mut gpu_out).expect("download");
    let row_elems = n_head * hdim;
    let rel = relative(&gpu_out, &cpu_out);
    let wrong = relative(
        &gpu_out[(seq - 1) * row_elems..],
        &cpu_out[(seq - 2) * row_elems..(seq - 1) * row_elems],
    );
    eprintln!("batched q8 biased attn: rel {rel:.2e}, wrong pos {wrong:.2e}");
    assert!(rel < 1e-2, "batched q8 biased attn residual {rel:.2e}");
    assert!(wrong > 20.0 * rel.max(1e-4));
}
