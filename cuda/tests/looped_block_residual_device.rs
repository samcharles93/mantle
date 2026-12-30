//! CUDA kernel and end-to-end device parity tests for block-attention residuals,
//! causal short convolutions, headwise L2 clipping, position log scaling,
//! sink/relative-bias attention, and looped multi-pass execution.
//!
//! Without a CUDA device each test prints why it skipped.

use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicUsize, Ordering};

use mantle_cuda::{
    AttentionBiasInputs, AttentionSplits, Blas, Cuda, DeviceModel, DeviceOptions, MoePlacement,
    NativeExpertWeights, NativeRoutedBatchScratch, RoutedActivation, RoutedScratch,
    TableGateUpLayout, attention_batch_mixed_biased, attention_decode_mixed_biased,
    block_residual_multi, block_residual_multi_into, causal_short_conv_dynamic,
    causal_short_conv_static, l2_clip_headwise, log_scale_positions, mul_sigmoid, rms0_concat_pair,
    rms0_headwise, routed_ffn, routed_ffn_batch, store_kv_pairs_f16, store_kv_q8_rows,
    tanh_gated_blend, tanh_gated_blend_in_place,
};
use mantle_engine::RouterScore;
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
use mcf::{
    DType, ExpertFormat, FLAG_TENSOR_DATA_ALIGNED64, File, SectionType, TensorIndex,
    TensorIndexRecord, Writer, encode_native_experts, encode_tensor_index_section,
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

/// CPU block residual for each of `n_tokens` positions: `stack` rows are
/// `[n_tokens, hidden]` at `stack_stride`, `cur` is `[n_tokens, hidden]`.
/// Returns `[n_queries][n_tokens * hidden]`.
#[allow(clippy::too_many_arguments)]
fn cpu_block_residual(
    stack: &[f32],
    cur: &[f32],
    queries: &[f32],
    rows: usize,
    n_queries: usize,
    n_tokens: usize,
    hidden: usize,
    stack_stride: usize,
) -> Vec<Vec<f32>> {
    let q_views: Vec<&[f32]> = (0..n_queries)
        .map(|q| &queries[q * hidden..(q + 1) * hidden])
        .collect();
    let mut outs = vec![vec![0.0f32; n_tokens * hidden]; n_queries];
    for t in 0..n_tokens {
        let mut flat = Vec::with_capacity(rows * hidden);
        for r in 0..rows - 1 {
            let at = r * stack_stride + t * hidden;
            flat.extend_from_slice(&stack[at..at + hidden]);
        }
        flat.extend_from_slice(&cur[t * hidden..(t + 1) * hidden]);
        let mut normed = vec![0.0f32; rows * hidden];
        let mut token_outs = vec![vec![0.0f32; hidden]; n_queries];
        {
            let mut views: Vec<&mut [f32]> = token_outs.iter_mut().map(Vec::as_mut_slice).collect();
            block_attention_residual_multi(&flat, rows, &q_views, 1e-6, &mut normed, &mut views)
                .expect("cpu block residual");
        }
        for (q, out) in token_outs.iter().enumerate() {
            outs[q][t * hidden..(t + 1) * hidden].copy_from_slice(out);
        }
    }
    outs
}

/// Every query count (each is its own kernel instantiation), the strided and
/// the fan-out stores, the float4 path (Inkling's 2304 width) and the scalar
/// one (an odd width), against the CPU op. Destination `d` must hold query
/// `d % n_queries`; the check also scores each destination against a query it
/// must not hold, so the bound is shown to tell them apart.
#[test]
fn block_residual_fan_out_matches_cpu_for_every_query_count() {
    let Ok(cuda) = Cuda::new() else {
        eprintln!("skip: no CUDA device");
        return;
    };
    let _gpu_guard = mantle_testkit::gpu_lock();
    let mut worst = 0.0f32;
    let mut wrong_best = f32::MAX;
    for hidden in [2304usize, 66] {
        for n_tokens in [1usize, 3] {
            for rows in [1usize, 2, 5, 8] {
                let stack_stride = n_tokens * hidden + 8;
                let stack = det_vec((rows.max(2) - 1) * stack_stride, rows + 3);
                let cur = det_vec(n_tokens * hidden, hidden + rows);
                let queries = det_vec(4 * hidden, 7 + n_tokens);
                let d_stack = cuda.alloc_from(&stack).expect("stack");
                let d_cur = cuda.alloc_from(&cur).expect("cur");
                let d_queries = cuda.alloc_from(&queries).expect("queries");
                for n_queries in 1..=4usize {
                    let want = cpu_block_residual(
                        &stack,
                        &cur,
                        &queries,
                        rows,
                        n_queries,
                        n_tokens,
                        hidden,
                        stack_stride,
                    );
                    let tok = n_tokens * hidden;

                    let query_stride = tok + 4;
                    let mut d_outs = cuda
                        .alloc_f32((n_queries - 1) * query_stride + tok)
                        .expect("outs");
                    block_residual_multi(
                        &cuda,
                        (rows > 1).then_some(&d_stack),
                        &d_cur,
                        &d_queries,
                        &mut d_outs,
                        1e-6,
                        rows,
                        n_queries,
                        n_tokens,
                        hidden,
                        stack_stride,
                        query_stride,
                    )
                    .expect("strided");
                    let mut got = vec![0.0f32; d_outs.len()];
                    d_outs.download(&cuda, &mut got).expect("download");
                    for (q, want_q) in want.iter().enumerate() {
                        let at = q * query_stride;
                        worst = worst.max(relative(&got[at..at + tok], want_q));
                    }

                    if n_queries == 2 || n_queries == 4 {
                        continue;
                    }
                    for count in 1..=3usize {
                        let mut bufs: Vec<_> = (0..count)
                            .map(|_| cuda.alloc_f32(tok).expect("dst"))
                            .collect();
                        {
                            let mut dsts: Vec<&mut _> = bufs.iter_mut().collect();
                            block_residual_multi_into(
                                &cuda,
                                (rows > 1).then_some(&d_stack),
                                &d_cur,
                                &d_queries,
                                &mut dsts,
                                1e-6,
                                rows,
                                n_queries,
                                n_tokens,
                                hidden,
                                stack_stride,
                            )
                            .expect("fan-out");
                        }
                        for (d, buf) in bufs.iter().enumerate() {
                            let mut got = vec![0.0f32; tok];
                            buf.download(&cuda, &mut got).expect("download");
                            worst = worst.max(relative(&got, &want[d % n_queries]));
                            // One row softmaxes to weight 1 whatever the query.
                            if n_queries > 1 && rows > 1 {
                                let other = &want[(d + 1) % n_queries];
                                wrong_best = wrong_best.min(relative(&got, other));
                            }
                        }
                    }
                }
            }
        }
    }
    eprintln!("block residual: worst rel {worst:.3e}, nearest wrong query {wrong_best:.3e}");
    // f32 sums over 2304 elements in a different order from the CPU op.
    assert!(worst < 3e-5, "worst rel {worst:.3e}");
    assert!(
        wrong_best > 100.0 * worst,
        "a wrong query scored {wrong_best:.3e} against {worst:.3e}"
    );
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
    let mut rel_proj_t = vec![0.0f32; rel_proj.len()];
    for r in 0..d_rel {
        for dist in 0..extent {
            rel_proj_t[dist * d_rel + r] = rel_proj[r * extent + dist];
        }
    }
    let d_proj = cuda.alloc_from(&rel_proj_t).expect("d_proj");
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
    let mut rel_proj_t = vec![0.0f32; rel_proj.len()];
    for r in 0..d_rel {
        for dist in 0..extent {
            rel_proj_t[dist * d_rel + r] = rel_proj[r * extent + dist];
        }
    }
    let d_proj = cuda.alloc_from(&rel_proj_t).expect("d_proj");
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

struct TempDir(PathBuf);

impl TempDir {
    fn new(prefix: &str) -> Self {
        static NEXT: AtomicUsize = AtomicUsize::new(0);
        let id = NEXT.fetch_add(1, Ordering::Relaxed);
        let path = std::env::temp_dir().join(format!("{prefix}-{}-{id}", std::process::id()));
        std::fs::create_dir_all(&path).expect("create temp dir");
        Self(path)
    }

    fn path(&self) -> &Path {
        &self.0
    }
}

impl Drop for TempDir {
    fn drop(&mut self) {
        let _ = std::fs::remove_dir_all(&self.0);
    }
}

fn rewrite_inkling_native_experts(src_path: &Path, dst_path: &Path, format: ExpertFormat) {
    let src = File::map(src_path).expect("map source mcf");
    let index_sec = src
        .section(SectionType::TENSOR_INDEX)
        .expect("tensor index");
    let index_bytes = src.read_section(index_sec).expect("read index");
    let index = TensorIndex::parse(&index_bytes).expect("parse index");

    let mut writer =
        Writer::new(std::fs::File::create(dst_path).expect("create dst")).expect("writer");
    writer.require_minor(4).expect("minor 4");
    writer
        .add_flags(FLAG_TENSOR_DATA_ALIGNED64)
        .expect("align64 flag");

    for sec in src.sections() {
        if matches!(
            sec.ty,
            SectionType::TENSOR_DATA
                | SectionType::TENSOR_INDEX
                | SectionType::QUANT_INFO
                | SectionType::AUX_DATA
        ) {
            continue;
        }
        let payload = src.read_section(sec).expect("read metadata section");
        if sec.ty == SectionType::HF_CONFIG_JSON {
            let text = String::from_utf8(payload).expect("hf config utf8");
            let updated = text.replacen(
                "\"moe_intermediate_size\": 16",
                "\"moe_intermediate_size\": 32",
                1,
            );
            writer
                .write_section(sec.ty, sec.version, updated.as_bytes())
                .expect("write hf config");
        } else {
            writer
                .write_section(sec.ty, sec.version, &payload)
                .expect("write metadata section");
        }
    }

    let mut new_records = Vec::with_capacity(index.count());
    {
        let mut td = writer
            .begin_section(SectionType::TENSOR_DATA, 1)
            .expect("begin tensor data");
        for i in 0..index.count() {
            let entry = index.entry(i).expect("entry");
            let name = index.name(i).expect("name");
            let shape = index.shape(i).expect("shape");
            let raw = src
                .read_range(entry.data_off, entry.data_size)
                .expect("read tensor");
            td.align(64).expect("align64");
            let data_off = td.current_abs_offset().expect("abs offset");
            if name.contains(".experts.") {
                let (e, rows, cols) = match shape.as_slice() {
                    [e, 32, 64] => (*e as usize, 64usize, 64usize),
                    [e, 64, 16] => (*e as usize, 64usize, 32usize),
                    other => panic!("unexpected expert shape {other:?} for {name}"),
                };
                let new_shape = vec![e as u64, rows as u64, cols as u64];
                let (dtype, payload) = match format {
                    ExpertFormat::NvFp4 => {
                        let codes: Vec<u8> = (0..e * rows * cols / 2)
                            .map(|k| {
                                let hi = ((k.wrapping_mul(37)
                                    ^ (k >> 3).wrapping_mul(13)
                                    ^ i.wrapping_mul(7)
                                    ^ 5)
                                    & 0x0F) as u8;
                                let lo = ((k.wrapping_mul(29)
                                    ^ (k >> 4).wrapping_mul(17)
                                    ^ i.wrapping_mul(11)
                                    ^ 9)
                                    & 0x0F) as u8;
                                (hi << 4) | lo
                            })
                            .collect();
                        let scales: Vec<u8> = (0..e * rows * cols / 16)
                            .map(|k| 0x2C + ((k * 7 + i) % 10) as u8)
                            .collect();
                        let factors: Vec<f32> = (0..e).map(|k| 0.12 - 0.01 * k as f32).collect();
                        let p = encode_native_experts(
                            ExpertFormat::NvFp4,
                            &new_shape,
                            &codes,
                            &scales,
                            Some(&factors),
                        )
                        .expect("encode nvfp4");
                        (DType::NVFP4, p)
                    }
                    ExpertFormat::MxFp8 => {
                        let codes: Vec<u8> = (0..e * rows * cols)
                            .map(|k| {
                                ((((k * 7 + i) & 1) << 7) as u8) | (((k * 13 + i + 5) % 0x38) as u8)
                            })
                            .collect();
                        let scales: Vec<u8> = (0..e * rows * cols / 32)
                            .map(|k| 122 + (k % 3) as u8)
                            .collect();
                        let p = encode_native_experts(
                            ExpertFormat::MxFp8,
                            &new_shape,
                            &codes,
                            &scales,
                            None,
                        )
                        .expect("encode mxfp8");
                        (DType::MXFP8, p)
                    }
                    ExpertFormat::MxFp4 => unreachable!("loop uses NvFp4/MxFp8 only"),
                };
                td.write_all(&payload).expect("write native experts");
                new_records.push(TensorIndexRecord {
                    name: name.to_string(),
                    dtype,
                    shape: new_shape,
                    shard_index: 0,
                    data_off,
                    data_size: payload.len() as u64,
                });
            } else {
                td.write_all(&raw).expect("write raw");
                new_records.push(TensorIndexRecord {
                    name: name.to_string(),
                    dtype: entry.dtype,
                    shape,
                    shard_index: 0,
                    data_off,
                    data_size: raw.len() as u64,
                });
            }
        }
        td.end().expect("end tensor data");
    }

    let idx_bytes = encode_tensor_index_section(&new_records).expect("encode index");
    writer
        .write_section(
            SectionType::TENSOR_INDEX,
            mcf::TENSOR_INDEX_VERSION,
            &idx_bytes,
        )
        .expect("write index");
    writer.finalise().expect("finalise");
}

#[test]
fn batched_native_moe_prefill_matches_per_token_for_nvfp4_and_mxfp8() {
    let Ok(cuda) = Cuda::new() else {
        eprintln!("skip: no CUDA device");
        return;
    };
    let _gpu_guard = mantle_testkit::gpu_lock();
    let blas = Blas::new(&cuda).expect("cublas");

    // 1. Direct routed_ffn_batch vs per-token routed_ffn over n=28 tokens
    //    (4 experts, top_k=2 -> ~14 tokens/expert, exercising multi-tile splits).
    let n = 28usize;
    let experts = 4usize;
    let top_k = 2usize;
    let hidden = 64usize;
    let width = 32usize;
    let router = det_vec(experts * hidden, 19);
    let bias = [0.2f32, -0.1, 0.35, -0.25];
    let xs = det_vec(n * hidden, 29);
    let d_router = cuda.alloc_from(&router).expect("router");
    let d_bias = cuda.alloc_from(&bias).expect("bias");
    let d_xs = cuda.alloc_from(&xs).expect("xs");
    let mut batch_scratch = NativeRoutedBatchScratch::default();
    let mut single_scratch =
        RoutedScratch::new(&cuda, experts, top_k, width, hidden).expect("scratch");

    for format in [ExpertFormat::NvFp4, ExpertFormat::MxFp8] {
        let (gu_payload, dn_payload) = match format {
            ExpertFormat::NvFp4 => {
                let gu_c: Vec<u8> = (0..experts * 2 * width * hidden / 2)
                    .map(|i| {
                        let hi =
                            ((i.wrapping_mul(37) ^ (i >> 3).wrapping_mul(13) ^ 5) & 0x0F) as u8;
                        let lo =
                            ((i.wrapping_mul(29) ^ (i >> 4).wrapping_mul(17) ^ 9) & 0x0F) as u8;
                        (hi << 4) | lo
                    })
                    .collect();
                let gu_s: Vec<u8> = (0..experts * 2 * width * hidden / 16)
                    .map(|i| 0x30 + ((i * 7) % 12) as u8)
                    .collect();
                let gu_f: Vec<f32> = (0..experts).map(|e| 1.0 - 0.1 * e as f32).collect();
                let dn_c: Vec<u8> = (0..experts * hidden * width / 2)
                    .map(|i| {
                        let hi =
                            ((i.wrapping_mul(41) ^ (i >> 3).wrapping_mul(19) ^ 3) & 0x0F) as u8;
                        let lo =
                            ((i.wrapping_mul(31) ^ (i >> 4).wrapping_mul(23) ^ 7) & 0x0F) as u8;
                        (hi << 4) | lo
                    })
                    .collect();
                let dn_s: Vec<u8> = (0..experts * hidden * width / 16)
                    .map(|i| 0x2C + ((i * 5) % 12) as u8)
                    .collect();
                let dn_f: Vec<f32> = (0..experts).map(|e| 0.75 + 0.05 * e as f32).collect();
                (
                    encode_native_experts(
                        format,
                        &[experts as u64, (2 * width) as u64, hidden as u64],
                        &gu_c,
                        &gu_s,
                        Some(&gu_f),
                    )
                    .expect("nv gu"),
                    encode_native_experts(
                        format,
                        &[experts as u64, hidden as u64, width as u64],
                        &dn_c,
                        &dn_s,
                        Some(&dn_f),
                    )
                    .expect("nv dn"),
                )
            }
            ExpertFormat::MxFp8 => {
                let gu_c: Vec<u8> = (0..experts * 2 * width * hidden)
                    .map(|i| ((((i * 7) & 1) << 7) as u8) | (((i * 13 + 5) % 0x48) as u8))
                    .collect();
                let gu_s: Vec<u8> = (0..experts * 2 * width * hidden / 32)
                    .map(|i| 124 + (i % 5) as u8)
                    .collect();
                let dn_c: Vec<u8> = (0..experts * hidden * width)
                    .map(|i| ((((i * 11 + 1) & 1) << 7) as u8) | (((i * 17 + 3) % 0x48) as u8))
                    .collect();
                let dn_s: Vec<u8> = (0..experts * hidden * width / 32)
                    .map(|i| 123 + (i % 4) as u8)
                    .collect();
                (
                    encode_native_experts(
                        format,
                        &[experts as u64, (2 * width) as u64, hidden as u64],
                        &gu_c,
                        &gu_s,
                        None,
                    )
                    .expect("mx gu"),
                    encode_native_experts(
                        format,
                        &[experts as u64, hidden as u64, width as u64],
                        &dn_c,
                        &dn_s,
                        None,
                    )
                    .expect("mx dn"),
                )
            }
            ExpertFormat::MxFp4 => unreachable!("loop uses NvFp4/MxFp8 only"),
        };
        let gu = NativeExpertWeights::from_payload(
            &cuda,
            format,
            [experts, 2 * width, hidden],
            &gu_payload,
        )
        .expect("gu");
        let dn =
            NativeExpertWeights::from_payload(&cuda, format, [experts, hidden, width], &dn_payload)
                .expect("dn");

        let mut d_batch = cuda.alloc_from(&vec![999.0f32; n * hidden]).expect("out");
        routed_ffn_batch(
            &cuda,
            &blas,
            &d_xs,
            &d_router,
            Some(&d_bias),
            bias.len(),
            &gu,
            &dn,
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
            &mut d_batch,
            n,
            false,
        )
        .expect("routed_ffn_batch");
        let mut got = vec![0.0f32; n * hidden];
        d_batch.download(&cuda, &mut got).expect("dl");

        let mut want = vec![0.0f32; n * hidden];
        for tok in 0..n {
            let d_x = cuda
                .alloc_from(&xs[tok * hidden..(tok + 1) * hidden])
                .expect("row x");
            let mut d_out = cuda.alloc_f32(hidden).expect("row out");
            routed_ffn(
                &cuda,
                &blas,
                &d_x,
                &d_router,
                Some(&d_bias),
                bias.len(),
                &gu,
                &dn,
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
                &mut d_out,
                false,
            )
            .expect("routed_ffn");
            d_out
                .download(&cuda, &mut want[tok * hidden..(tok + 1) * hidden])
                .expect("dl row");
        }

        let mut worst = 0.0f32;
        let mut wrong_row = f32::INFINITY;
        for tok in 0..n {
            let g = &got[tok * hidden..(tok + 1) * hidden];
            let w = &want[tok * hidden..(tok + 1) * hidden];
            let other = &want[((tok + 1) % n) * hidden..(((tok + 1) % n) + 1) * hidden];
            worst = worst.max(relative(g, w));
            wrong_row = wrong_row.min(relative(g, other));
        }
        eprintln!(
            "native {format:?} routed_ffn_batch (n={n}): residual {worst:.2e}, wrong row {wrong_row:.2e}"
        );
        assert!(worst < 1e-5, "{format:?} batch residual {worst:.2e}");
        assert!(
            wrong_row > 100.0 * worst.max(1e-6),
            "{format:?} insufficient discrimination ({worst:.2e} vs {wrong_row:.2e})"
        );
    }

    // 2. End-to-end DeviceModel prefill (28 tokens) vs per-token decode on
    //    native NVFP4 and MXFP8 looped Inkling models.
    const PROMPT_28: [u32; 28] = [
        1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 2, 4, 6, 8, 10, 12, 14, 3, 5, 7, 11, 13,
        1,
    ];
    let dir = TempDir::new("mantle-native-moe-batch-28");
    for format in [ExpertFormat::NvFp4, ExpertFormat::MxFp8] {
        let dst = dir.path().join(format!("inkling_{format:?}.mcf"));
        rewrite_inkling_native_experts(&fixture(), &dst, format);

        let opts = DeviceOptions {
            max_context: 64,
            loop_passes: Some(2),
            moe_placement: Some(MoePlacement::DeviceOnly),
            ..DeviceOptions::default()
        };
        let dev_cuda = Cuda::new().expect("cuda");
        let mut device = DeviceModel::load(dev_cuda, &dst, &opts).expect("load native inkling");
        assert_eq!(device.residency().host_weight_bytes, 0);

        let mut per_token = Vec::with_capacity(PROMPT_28.len());
        for &tok in &PROMPT_28 {
            per_token.push(device.forward_token(tok).expect("per-token"));
        }
        let per_token_next = device.forward_token(9).expect("per-token next");

        device.reset().expect("reset");
        let batched_last = device.prefill(&PROMPT_28).expect("batched prefill");
        let stats = device.last_prefill();
        assert!(
            stats.batched,
            "{format:?}: expected batched prefill: {stats:?}"
        );
        let batched_next = device.forward_token(9).expect("batched next");

        let residual = relative(&batched_last, per_token.last().expect("last"));
        let wrong_row = relative(&batched_last, &per_token[per_token.len() - 2]);
        let next_residual = relative(&batched_next, &per_token_next);
        eprintln!(
            "inkling {format:?} prefill (n={}): residual {residual:.2e}, wrong row {wrong_row:.2e}, next {next_residual:.2e}",
            PROMPT_28.len()
        );
        assert!(
            residual < 5e-3,
            "inkling {format:?} prefill residual {residual:.2e}"
        );
        assert!(
            next_residual < 5e-3,
            "inkling {format:?} next residual {next_residual:.2e}"
        );
        assert!(
            wrong_row > 50.0 * residual.max(1e-5),
            "inkling {format:?} insufficient discrimination ({residual:.2e} vs {wrong_row:.2e})"
        );
    }
}

#[test]
fn native_moe_graph_replay_matches_direct_for_nvfp4_and_mxfp8() {
    if Cuda::new().is_err() {
        eprintln!("skip: no CUDA device");
        return;
    }
    let _gpu_guard = mantle_testkit::gpu_lock();
    let dir = TempDir::new("mantle-native-moe-graphs");

    for format in [ExpertFormat::NvFp4, ExpertFormat::MxFp8] {
        let dst = dir.path().join(format!("inkling_graph_{format:?}.mcf"));
        rewrite_inkling_native_experts(&fixture(), &dst, format);

        let decode_native = |graph_replay: bool| {
            let opts = DeviceOptions {
                max_context: 64,
                loop_passes: Some(3),
                moe_placement: Some(MoePlacement::DeviceOnly),
                graph_replay,
                ..DeviceOptions::default()
            };
            let cuda = Cuda::new().expect("cuda");
            let mut model = DeviceModel::load(cuda, &dst, &opts).expect("load native inkling");
            assert_eq!(model.residency().host_weight_bytes, 0);

            let mut outputs = Vec::with_capacity(PROMPT.len() + 8);
            let mut chosen = Vec::with_capacity(6);
            let mut logits = Vec::new();
            for &tok in &PROMPT {
                logits = model.forward_token(tok).expect("prompt forward");
                outputs.push(logits.clone());
            }
            for _ in 0..6 {
                let next = mantle_testkit::argmax(&logits) as u32;
                chosen.push(next);
                logits = model.forward_token(next).expect("greedy forward");
                outputs.push(logits.clone());
            }
            model.reset().expect("reset");
            for &tok in &PROMPT[..2] {
                outputs.push(model.forward_token(tok).expect("post-reset forward"));
            }
            (outputs, chosen, model.graph_stats().clone())
        };

        let (on_out, on_toks, on_stats) = decode_native(true);
        let (off_out, off_toks, off_stats) = decode_native(false);

        assert!(
            on_stats.fallback_reasons.is_empty(),
            "inkling {format:?}: unexpected graph fallback: {:?}",
            on_stats.fallback_reasons
        );
        assert!(
            on_stats.graph_launches > 0,
            "inkling {format:?}: expected graph launches > 0, got {on_stats:?}"
        );
        assert!(
            on_stats.graph_launches > on_stats.direct_launches,
            "inkling {format:?}: expected graph replay to exceed warm-ups: {on_stats:?}"
        );
        assert_eq!(
            off_stats.graph_launches, 0,
            "inkling {format:?}: graph_replay=false launched graphs: {off_stats:?}"
        );
        assert!(
            off_stats.direct_launches > 0,
            "inkling {format:?}: graph_replay=false recorded no direct launches: {off_stats:?}"
        );
        assert!(
            off_stats.fallback_reasons.is_empty(),
            "inkling {format:?}: graph_replay=false fallback reasons: {:?}",
            off_stats.fallback_reasons
        );
        assert_eq!(
            on_toks, off_toks,
            "inkling {format:?}: greedy token mismatch"
        );

        let mut max_abs = 0.0f32;
        let mut wrong_tok = f32::INFINITY;
        for step in 0..on_out.len() {
            max_abs = max_abs.max(mantle_testkit::max_abs_diff_checked(
                &on_out[step],
                &off_out[step],
                "native graph logits",
            ));
            if let Some(other) = off_out.get(step + 1) {
                wrong_tok = wrong_tok.min(mantle_testkit::max_abs_diff_checked(
                    &on_out[step],
                    other,
                    "wrong token",
                ));
            }
        }
        eprintln!(
            "inkling {format:?} graph replay: graph_launches={}, direct_launches={}, max_abs_diff={max_abs:.2e}, wrong_token_diff={wrong_tok:.2e}",
            on_stats.graph_launches, on_stats.direct_launches
        );
        assert!(
            max_abs < 1e-5,
            "inkling {format:?}: graph_replay vs direct max_abs_diff {max_abs:.2e}"
        );
        assert!(
            wrong_tok > 100.0 * max_abs.max(1e-6),
            "inkling {format:?}: insufficient discrimination ({max_abs:.2e} vs {wrong_tok:.2e})"
        );
    }
}

#[test]
fn adaptive_loop_depth_and_masked_skip_matches_cpu() {
    use mantle_engine::inkling::{AdaptiveExitRule, KvSkipPolicy};
    if Cuda::new().is_err() {
        eprintln!("skip: no CUDA device");
        return;
    }
    let _gpu_guard = mantle_testkit::gpu_lock();

    let cases: &[(&str, AdaptiveExitRule, KvSkipPolicy)] = &[
        (
            "fixed1_masked",
            AdaptiveExitRule::Fixed(1),
            KvSkipPolicy::MaskedSkip,
        ),
        (
            "fixed2_masked",
            AdaptiveExitRule::Fixed(2),
            KvSkipPolicy::MaskedSkip,
        ),
        (
            "fixed3_masked",
            AdaptiveExitRule::Fixed(3),
            KvSkipPolicy::MaskedSkip,
        ),
        (
            "fixed1_unmasked",
            AdaptiveExitRule::Fixed(1),
            KvSkipPolicy::UnmaskedSkip,
        ),
        (
            "rel_l2_masked",
            AdaptiveExitRule::ResidualRelL2 {
                p1_max: 0.75,
                p2_max: 0.5,
            },
            KvSkipPolicy::MaskedSkip,
        ),
        (
            "msg_gate_masked",
            AdaptiveExitRule::MsgGateDelta {
                p1_max: 1.5,
                p2_max: 1.5,
            },
            KvSkipPolicy::MaskedSkip,
        ),
        (
            "logit_agree_masked",
            AdaptiveExitRule::DirectLogitAgree {
                p1_min: 0.0,
                p2_min: 0.0,
            },
            KvSkipPolicy::MaskedSkip,
        ),
        (
            "post_margin_masked",
            AdaptiveExitRule::PostLoopMargin {
                p1_min: 100.0,
                p2_min: 100.0,
            },
            KvSkipPolicy::MaskedSkip,
        ),
    ];

    // Prefill the first 2 tokens densely, then alternate early-exit and full
    // steps across the remaining prompt so MaskedSkip actively hides skipped
    // positions from later tokens' attention on both CPU and CUDA.
    for &(label, rule, policy) in cases {
        let instance = load_model(fixture(), 64, &LoadOptions::default()).expect("cpu load");
        let mut cpu = InklingModel::new(instance, 3).expect("cpu model");
        let cuda = Cuda::new().expect("cuda");
        let opts = DeviceOptions {
            max_context: 64,
            host_routed_experts: true,
            loop_passes: Some(3),
            ..DeviceOptions::default()
        };
        let mut device = DeviceModel::load(cuda, fixture(), &opts).expect("device load");
        device
            .set_adaptive_loop(Some((rule, policy)))
            .expect("set adaptive");

        let mut want_rows = Vec::new();
        let mut got_rows = Vec::new();
        for (i, &t) in PROMPT.iter().enumerate() {
            let step_rule = if label.starts_with("fixed") && i < 2 {
                AdaptiveExitRule::Fixed(3)
            } else {
                rule
            };
            device
                .set_adaptive_loop(Some((step_rule, policy)))
                .expect("update rule");
            let c = cpu
                .forward_token_adaptive(t as i32, step_rule, policy)
                .expect("cpu adaptive");
            let g = device.forward_token(t).expect("gpu adaptive");
            want_rows.push(c.logits);
            got_rows.push(g);
        }

        let mut worst = 0.0f32;
        let mut wrong_pos = f32::INFINITY;
        for i in 0..PROMPT.len() {
            worst = worst.max(relative(&got_rows[i], &want_rows[i]));
            if let Some(other) = want_rows.get(i + 1) {
                wrong_pos = wrong_pos.min(relative(&got_rows[i], other));
            }
        }
        let stats = device.adaptive_loop_stats().expect("stats");
        eprintln!(
            "adaptive [{label}]: residual {worst:.2e}, wrong pos {wrong_pos:.2e}, {}",
            stats.format_summary()
        );
        assert!(worst < 5e-3, "{label}: adaptive residual {worst:.2e}");
        assert!(
            wrong_pos > 100.0 * worst,
            "{label}: insufficient discrimination ({worst:.2e} vs {wrong_pos:.2e})"
        );

        // Reset must clear kv_valid back to all-valid so a full 3-pass run
        // afterward matches non-adaptive CPU output bit-for-bit within FP drift.
        device.reset().expect("reset");
        device
            .set_adaptive_loop(Some((AdaptiveExitRule::Fixed(3), policy)))
            .expect("fixed3 after reset");
        cpu.reset();
        for &t in &PROMPT[..4] {
            let c = cpu.forward_token(t as i32).expect("cpu post-reset");
            let g = device.forward_token(t).expect("gpu post-reset");
            let r = relative(&g, &c);
            assert!(r < 5e-3, "{label}: post-reset residual {r:.2e}");
        }
    }
}
