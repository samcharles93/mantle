//! Decode attention: KV stores, split-chunk attention and QSA sparse selection.

use super::*;
use crate::{hadamard_heads, hadamard_out_epilogue, store_kv_pairs_fp4, store_kv_pairs_fp4_dev};

pub(super) fn attention_would_overflow_ring(
    layer: &DeviceLayer,
    kv: &[Option<DeviceKv>],
    pos: usize,
) -> bool {
    let Some(attn) = &layer.attention else {
        return false;
    };
    if attn.window > 0 {
        return false;
    }
    kv.get(attn.kv_source)
        .and_then(Option::as_ref)
        .is_some_and(|cache| cache.ring && pos >= cache.cache_len)
}

pub(super) fn qsa_cap_bucket(complete: usize, keep: usize, max_blocks: usize) -> usize {
    complete
        .checked_next_power_of_two()
        .unwrap_or(max_blocks)
        .max(keep + 1)
        .min(max_blocks)
}

fn attention_effective_positions(attn: &DeviceAttention, pos: usize) -> usize {
    match attn.qsa_indexer.as_ref() {
        Some(qsa) if (pos + 1) / qsa.compress_ratio > qsa.budget / qsa.compress_ratio => {
            qsa.budget / qsa.compress_ratio * qsa.compress_ratio + (pos + 1) % qsa.compress_ratio
        }
        _ if attn.window > 0 => (pos + 1).min(attn.window),
        _ => pos + 1,
    }
}

pub(super) fn attention_chunk_counts(
    layers: &[DeviceLayer],
    pos: usize,
    sm_count: usize,
) -> Vec<u8> {
    let mut counts = Vec::new();
    for layer in layers {
        let Some(attn) = &layer.attention else {
            continue;
        };
        let positions = attention_effective_positions(attn, pos);
        let warps = decode_head_warps(attn.head_count, attn.kv_heads, attn.head_dim);
        let chunks = decode_chunks(positions, warps, sm_count);
        counts.push(chunks.min(u8::MAX as usize) as u8);
    }
    counts
}

/// Per-layer bucketed block capacity for sparse QSA selection under graph
/// replay (`0` when dense or absent). Bucketing by power of two keeps Top-K
/// work proportional to the live prefix instead of `max_context` while
/// recapturing only when the active block count doubles.
pub(super) fn qsa_cap_blocks_for_layers(
    layers: &[DeviceLayer],
    kv: &[Option<DeviceKv>],
    pos: usize,
) -> Vec<u32> {
    let mut caps = Vec::new();
    for layer in layers {
        let Some(attn) = &layer.attention else {
            continue;
        };
        let Some(qsa) = attn.qsa_indexer.as_ref() else {
            caps.push(0);
            continue;
        };
        let keep = qsa.budget / qsa.compress_ratio;
        let complete = (pos + 1) / qsa.compress_ratio;
        if complete <= keep {
            caps.push(0);
            continue;
        }
        let max_blocks = kv
            .get(attn.kv_source)
            .and_then(Option::as_ref)
            .and_then(|c| c.qsa_blocks.as_ref())
            .map_or(complete, |b| b.len() / qsa.head_dim.max(1));
        caps.push(qsa_cap_bucket(complete, keep, max_blocks) as u32);
    }
    caps
}

#[allow(clippy::too_many_arguments)]
pub(super) fn attend_kv_storage_mixed_opts(
    cuda: &Cuda,
    q: &DeviceBuffer,
    q_offset: usize,
    out: &mut DeviceBuffer,
    out_offset: usize,
    splits: &mut AttentionSplits,
    storage: &DeviceKvStorage,
    pos: usize,
    start: usize,
    dev_step: Option<(&DeviceBuffer, usize, usize)>,
    selected_pos: Option<crate::SelectedRows<'_>>,
    kv_stride: usize,
    head_dim: usize,
    n_head: usize,
    kv_heads: usize,
    cache_len: usize,
    ring: bool,
    scale: f32,
    softcap: f32,
    epilogue: Option<AttentionOutEpilogue<'_>>,
) -> Result<(), DeviceError> {
    if let DeviceKvStorage::Fp4 {
        k,
        k_scales,
        v,
        v_scales,
        ..
    } = storage
    {
        debug_assert!(
            epilogue.is_none(),
            "FP4 attention runs inverse Hadamard before gate/quant epilogue"
        );
        crate::attention_decode_fp4_opts(
            cuda,
            q,
            q_offset,
            out,
            out_offset,
            splits,
            crate::Fp4CacheView {
                k,
                v,
                k_scales,
                v_scales,
                cache_len,
            },
            dev_step.is_none().then_some((pos, start)),
            dev_step,
            kv_stride,
            head_dim,
            n_head,
            kv_heads,
            ring,
            scale,
            softcap,
            crate::AttentionBiasInputs::default(),
            selected_pos,
            None,
        )?;
        return Ok(());
    }
    let (kf16, vf16, kq8, vq8, ksc, vsc, use_q8, bpr) = match storage {
        DeviceKvStorage::F16 { k, v } => (Some(k), Some(v), None, None, None, None, false, 0),
        DeviceKvStorage::Q8 {
            k,
            k_scales,
            v,
            v_scales,
            blocks_per_row,
        } => (
            None,
            None,
            Some(k),
            Some(v),
            Some(k_scales),
            Some(v_scales),
            true,
            *blocks_per_row,
        ),
        DeviceKvStorage::Fp4 { .. } => unreachable!("handled above"),
        DeviceKvStorage::Specache(_) => {
            return Err(unsupported(
                "dense mixed-cache attention is not used on SpeCache layers",
            ));
        }
    };
    crate::attention_decode_mixed_biased_impl(
        cuda,
        q,
        out,
        splits,
        kf16,
        vf16,
        kq8,
        vq8,
        ksc,
        vsc,
        use_q8,
        use_q8,
        dev_step.is_none().then_some((pos, start)),
        dev_step,
        kv_stride,
        head_dim,
        n_head,
        kv_heads,
        cache_len,
        bpr,
        ring,
        scale,
        softcap,
        crate::AttentionBiasInputs::default(),
        epilogue,
        selected_pos,
        None,
        q_offset,
        out_offset,
    )?;
    Ok(())
}

#[allow(clippy::too_many_arguments)]
pub(super) fn attend_kv_storage(
    cuda: &Cuda,
    q: &DeviceBuffer,
    out: &mut DeviceBuffer,
    splits: &mut AttentionSplits,
    storage: &DeviceKvStorage,
    pos: usize,
    start: usize,
    dev_step: Option<(&DeviceBuffer, usize, usize)>,
    kv_stride: usize,
    head_dim: usize,
    n_head: usize,
    kv_heads: usize,
    cache_len: usize,
    ring: bool,
    scale: f32,
    softcap: f32,
) -> Result<(), DeviceError> {
    match storage {
        DeviceKvStorage::F16 { k, v } => {
            if let Some((step_meta, window, n_chunks)) = dev_step {
                attention_inner_f16_cache_dev(
                    cuda, q, k, v, out, splits, step_meta, window, n_chunks, kv_stride, head_dim,
                    n_head, kv_heads, cache_len, ring, scale, softcap,
                )?;
            } else {
                attention_inner_f16_cache(
                    cuda, q, k, v, out, splits, pos, start, kv_stride, head_dim, n_head, kv_heads,
                    cache_len, ring, scale, softcap,
                )?;
            }
        }
        DeviceKvStorage::Q8 {
            k,
            k_scales,
            v,
            v_scales,
            blocks_per_row,
        } => {
            if let Some((step_meta, window, n_chunks)) = dev_step {
                attention_inner_mixed_cache_dev(
                    cuda,
                    q,
                    out,
                    splits,
                    None,
                    None,
                    Some(k),
                    Some(v),
                    Some(k_scales),
                    Some(v_scales),
                    true,
                    true,
                    step_meta,
                    window,
                    n_chunks,
                    kv_stride,
                    head_dim,
                    n_head,
                    kv_heads,
                    cache_len,
                    *blocks_per_row,
                    ring,
                    scale,
                    softcap,
                )?;
            } else {
                attention_inner_mixed_cache(
                    cuda,
                    q,
                    out,
                    splits,
                    None,
                    None,
                    Some(k),
                    Some(v),
                    Some(k_scales),
                    Some(v_scales),
                    true,
                    true,
                    pos,
                    start,
                    kv_stride,
                    head_dim,
                    n_head,
                    kv_heads,
                    cache_len,
                    *blocks_per_row,
                    ring,
                    scale,
                    softcap,
                )?;
            }
        }
        DeviceKvStorage::Fp4 {
            k,
            k_scales,
            v,
            v_scales,
            ..
        } => {
            crate::attention_decode_fp4_opts(
                cuda,
                q,
                0,
                out,
                0,
                splits,
                crate::Fp4CacheView {
                    k,
                    v,
                    k_scales,
                    v_scales,
                    cache_len,
                },
                dev_step.is_none().then_some((pos, start)),
                dev_step,
                kv_stride,
                head_dim,
                n_head,
                kv_heads,
                ring,
                scale,
                softcap,
                crate::AttentionBiasInputs::default(),
                None,
                None,
            )?;
        }
        DeviceKvStorage::Specache(_) => {
            return Err(unsupported(
                "dense KV attention is not used on SpeCache layers",
            ));
        }
    }
    Ok(())
}

enum QsaSelection {
    DensePrefix,
    Sparse { host_len: Option<usize> },
}

#[allow(clippy::too_many_arguments)]
fn prepare_qsa_selection(
    cuda: &Cuda,
    blas: &Blas,
    mode: Int8Decode,
    scratch: &mut Scratch,
    attention: &DeviceAttention,
    qsa: &DeviceQsaIndexer,
    qsa_tail: &mut Option<DeviceBuffer>,
    qsa_blocks: &mut Option<DeviceBuffer>,
    cache_len: usize,
    ring: bool,
    pos: usize,
    dev_step: Option<(&DeviceBuffer, usize, usize)>,
    eps: f32,
    ready: Option<usize>,
) -> Result<QsaSelection, DeviceError> {
    let Scratch {
        norm,
        bf16_act,
        x_quant,
        x_scale,
        qsa: qsa_scratch,
        ..
    } = scratch;
    let qs = qsa_scratch
        .as_mut()
        .ok_or_else(|| shape("qsa", "missing QsaScratch"))?;
    let heads = qsa.heads;
    let head_dim = qsa.head_dim;
    let complete = (pos + 1) / qsa.compress_ratio;
    let keep = qsa.budget / qsa.compress_ratio;
    let non_sparse = complete <= keep;
    let dev_meta = dev_step.map(|(meta, _, _)| meta);
    let rope_half = if qsa.apply_rope {
        attention.rope_half
    } else {
        0
    };

    if non_sparse {
        // Skip QSA completely if the ring/cache capacity can never exceed `budget`.
        if cache_len > qsa.budget {
            let (Some(tail), Some(blocks)) = (qsa_tail, qsa_blocks) else {
                return Err(shape("qsa", "missing qsa_tail or qsa_blocks buffer"));
            };
            let max_blocks = blocks.len() / head_dim;
            let tail_heads = if let Some((w, rows, cols)) = qsa.qk_proj.bf16_matrix()
                && rows >= (heads + 1) * head_dim
            {
                small_bf16_matvec_f32_slice(
                    cuda,
                    w,
                    heads * head_dim,
                    norm,
                    &mut qs.qk,
                    head_dim,
                    cols,
                )?;
                0
            } else {
                matvec_selected_ready(
                    cuda,
                    blas,
                    mode,
                    &qsa.qk_proj,
                    &mut qs.qk,
                    norm,
                    bf16_act,
                    x_quant,
                    x_scale,
                    ready,
                )?;
                heads
            };
            qsa_step_tail_compress(
                cuda,
                tail,
                blocks,
                &qs.qk,
                &qsa.k_norm,
                (rope_half > 0).then_some(&*attention.rope_inv_freq),
                pos,
                dev_meta,
                tail_heads,
                head_dim,
                qsa.compress_ratio,
                rope_half,
                attention.rope_scale,
                eps,
                max_blocks,
            )?;
        }
        return Ok(QsaSelection::DensePrefix);
    }

    matvec_selected_ready(
        cuda,
        blas,
        mode,
        &qsa.qk_proj,
        &mut qs.qk,
        norm,
        bf16_act,
        x_quant,
        x_scale,
        ready,
    )?;
    let q_prep = QkPrep {
        q: QkSide {
            input: &qs.qk,
            output: &mut qs.q_normed,
            bias: None,
            norm_weight: Some(&qsa.q_norm),
            heads,
        },
        k: None,
        head_dim,
        rope_half,
        inv_freq: &attention.rope_inv_freq,
        pos,
        rope_scale: attention.rope_scale,
        eps,
    };
    if let Some(meta) = dev_meta {
        q_prep.run_with_dev_pos(cuda, meta)?;
    } else {
        q_prep.run(cuda)?;
    }

    let (Some(tail), Some(blocks)) = (qsa_tail, qsa_blocks) else {
        return Err(shape("qsa", "missing qsa_tail or qsa_blocks buffer"));
    };
    let max_blocks = blocks.len() / head_dim;
    qsa_step_tail_compress(
        cuda,
        tail,
        blocks,
        &qs.qk,
        &qsa.k_norm,
        (rope_half > 0).then_some(&*attention.rope_inv_freq),
        pos,
        dev_meta,
        heads,
        head_dim,
        qsa.compress_ratio,
        rope_half,
        attention.rope_scale,
        eps,
        max_blocks,
    )?;

    if ring || pos >= cache_len {
        return Err(unsupported(format!(
            "QSA sparse selection past KV cache length {cache_len} at pos {pos}"
        )));
    }
    let use_dev = dev_step.is_some();
    let host_len = if use_dev {
        let meta = dev_step.map(|(m, _, _)| m).expect("use_dev checked above");
        let cap_blocks = qsa_cap_bucket(complete, keep, max_blocks);
        qsa_score_blocks_u64_dev(
            cuda,
            &mut qs.keys,
            &qs.q_normed,
            blocks,
            qsa.heads,
            qsa.head_dim,
            cap_blocks,
            qsa.compress_ratio,
            meta,
        )?;
        qsa_select_positions_dev(
            cuda,
            &mut qs.topk_temp,
            &qs.keys,
            &mut qs.topk_keys,
            &mut qs.kept_unsorted,
            &mut qs.kept_sorted,
            &mut qs.selected_pos,
            keep,
            qsa.compress_ratio,
            cap_blocks,
            meta,
        )?;
        None
    } else {
        qsa_score_blocks_u64_at(
            cuda,
            &mut qs.keys,
            &qs.q_normed,
            0,
            blocks,
            qsa.heads,
            qsa.head_dim,
            complete,
        )?;
        let selected_len = qsa_select_positions(
            cuda,
            &mut qs.topk_temp,
            &qs.keys,
            &mut qs.topk_keys,
            &mut qs.kept_unsorted,
            &mut qs.kept_sorted,
            &mut qs.selected_pos,
            complete,
            keep,
            qsa.compress_ratio,
            pos,
        )?;
        if selected_len == 0 || selected_len > cache_len {
            return Err(shape(
                "qsa",
                format!("selected_len {selected_len} outside 1..={cache_len}"),
            ));
        }
        Some(selected_len)
    };
    Ok(QsaSelection::Sparse { host_len })
}

#[allow(clippy::too_many_arguments)]
pub(super) fn run_qsa_attention(
    cuda: &Cuda,
    blas: &Blas,
    mode: Int8Decode,
    scratch: &mut Scratch,
    attention: &DeviceAttention,
    qsa: &DeviceQsaIndexer,
    cache: &mut DeviceKv,
    pos: usize,
    start: usize,
    dev_step: Option<(&DeviceBuffer, usize, usize)>,
    eps: f32,
    softcap: f32,
    n_head: usize,
    ready: Option<usize>,
    fuse_epilogue: bool,
    has_gate: bool,
    gate_per_head: bool,
    wants_o_ready: bool,
) -> Result<bool, DeviceError> {
    let sel = prepare_qsa_selection(
        cuda,
        blas,
        mode,
        scratch,
        attention,
        qsa,
        &mut cache.qsa_tail,
        &mut cache.qsa_blocks,
        cache.cache_len,
        cache.ring,
        pos,
        dev_step,
        eps,
        ready,
    )?;
    let Scratch {
        q_normed,
        attn_out,
        attn_splits,
        gate,
        x_quant,
        x_scale,
        qsa: qsa_scratch,
        ..
    } = scratch;
    let qs = qsa_scratch
        .as_ref()
        .ok_or_else(|| shape("qsa", "missing QsaScratch"))?;

    match sel {
        QsaSelection::DensePrefix => {
            if fuse_epilogue {
                let epi = AttentionOutEpilogue {
                    gate: has_gate.then_some(&*gate),
                    per_head: gate_per_head,
                    xq: wants_o_ready.then_some(&mut *x_quant),
                    xs: wants_o_ready.then_some(&mut *x_scale),
                };
                attend_kv_storage_mixed_opts(
                    cuda,
                    q_normed,
                    0,
                    attn_out,
                    0,
                    attn_splits,
                    &cache.storage,
                    pos,
                    start,
                    dev_step,
                    None,
                    attention.kv_stride,
                    attention.head_dim,
                    n_head,
                    attention.kv_heads,
                    cache.cache_len,
                    cache.ring,
                    attention.scale,
                    softcap,
                    Some(epi),
                )?;
                return Ok(true);
            }
            attend_kv_storage(
                cuda,
                q_normed,
                attn_out,
                attn_splits,
                &cache.storage,
                pos,
                start,
                dev_step,
                attention.kv_stride,
                attention.head_dim,
                n_head,
                attention.kv_heads,
                cache.cache_len,
                cache.ring,
                attention.scale,
                softcap,
            )?;
            Ok(false)
        }
        QsaSelection::Sparse { host_len } => {
            let keep = qsa.budget / qsa.compress_ratio;
            let use_dev = dev_step.is_some();
            let epilogue = fuse_epilogue.then(|| AttentionOutEpilogue {
                gate: has_gate.then_some(&*gate),
                per_head: gate_per_head,
                xq: wants_o_ready.then_some(&mut *x_quant),
                xs: wants_o_ready.then_some(&mut *x_scale),
            });
            attend_kv_storage_mixed_opts(
                cuda,
                q_normed,
                0,
                attn_out,
                0,
                attn_splits,
                &cache.storage,
                host_len.map_or(cache.cache_len - 1, |len| len - 1),
                0,
                dev_step,
                Some(crate::SelectedRows {
                    positions: &qs.selected_pos,
                    rows: 1,
                    stride: 0,
                    dev_sel: use_dev.then_some((keep * qsa.compress_ratio, qsa.compress_ratio)),
                }),
                attention.kv_stride,
                attention.head_dim,
                n_head,
                attention.kv_heads,
                cache.cache_len,
                false,
                attention.scale,
                softcap,
                epilogue,
            )?;
            Ok(fuse_epilogue)
        }
    }
}

#[allow(clippy::too_many_arguments)]
fn run_qsa_specache_attention(
    cuda: &Cuda,
    blas: &Blas,
    mode: Int8Decode,
    scratch: &mut Scratch,
    attention: &DeviceAttention,
    qsa: &DeviceQsaIndexer,
    cache: &mut DeviceKv,
    shared: &mut SpecacheShared,
    pos: usize,
    eps: f32,
    softcap: f32,
    n_head: usize,
    ready: Option<usize>,
    has_gate: bool,
    gate_per_head: bool,
    wants_o_ready: bool,
) -> Result<bool, DeviceError> {
    let sel = prepare_qsa_selection(
        cuda,
        blas,
        mode,
        scratch,
        attention,
        qsa,
        &mut cache.qsa_tail,
        &mut cache.qsa_blocks,
        cache.cache_len,
        cache.ring,
        pos,
        None,
        eps,
        ready,
    )?;
    let Scratch {
        q_normed,
        k_normed,
        v,
        v_normed,
        attn_out,
        attn_splits,
        gate,
        x_quant,
        x_scale,
        qsa: qsa_scratch,
        ..
    } = scratch;
    let v_source: &DeviceBuffer = match (&attention.v_ones, v_normed.as_ref()) {
        (Some(_), Some(normed)) => normed,
        _ => v,
    };
    let DeviceKvStorage::Specache(sc_layer) = &mut cache.storage else {
        return Err(shape("specache", "expected SpeCache storage"));
    };
    let selected_dev = match sel {
        QsaSelection::DensePrefix => None,
        QsaSelection::Sparse { host_len } => {
            let len = host_len.ok_or_else(|| shape("qsa", "missing host selected_len"))?;
            let qs = qsa_scratch
                .as_ref()
                .ok_or_else(|| shape("qsa", "missing QsaScratch"))?;
            Some((&qs.selected_pos, len))
        }
    };
    let epilogue = ((has_gate || wants_o_ready) && sc_layer.supports_fast_epilogue()).then(|| {
        AttentionOutEpilogue {
            gate: has_gate.then_some(&*gate),
            per_head: gate_per_head,
            xq: wants_o_ready.then_some(&mut *x_quant),
            xs: wants_o_ready.then_some(&mut *x_scale),
        }
    });
    sc_layer.decode_qsa_attention(
        cuda,
        shared,
        q_normed,
        k_normed,
        v_source,
        attn_out,
        attn_splits,
        epilogue,
        selected_dev,
        attention.owns_kv,
        pos,
        n_head,
        attention.scale,
        softcap,
    )
}

/// The attention half of one layer, in fast-path order:
/// Q|gate|K|V projections, biases, per-head Q/K/V norms, RoPE, KV store,
/// attention, output gate, output projection.
///
/// A shared-KV consumer layer (`owns_kv == false`) projects only Q, rotates
/// only Q, stores nothing, and attends over the source layer's cache, which is
/// what the reference's `attn_params` selects.
#[allow(clippy::too_many_arguments)]
pub(super) fn run_attention(
    cuda: &Cuda,
    blas: &Blas,
    scratch: &mut Scratch,
    attention: &DeviceAttention,
    cache: &mut DeviceKv,
    specache: Option<&mut SpecacheShared>,
    pos: usize,
    rope_pos: usize,
    dev_meta: Option<&DeviceBuffer>,
    eps: f32,
    softcap: f32,
    n_head: usize,
    mode: Int8Decode,
    ready: Option<usize>,
) -> Result<(), DeviceError> {
    let q_dim = attention.q_dim;
    let kv_stride = attention.kv_stride;
    let kv_heads = attention.kv_heads;
    let owns_kv = attention.owns_kv;
    let _p = PhaseScope::new(cuda, Phase::QkvProj);
    let _n = span!(
        cuda,
        Op::QkvProj,
        cost::matvec(&attention.wq)
            .plus(
                attention
                    .gate
                    .as_ref()
                    .map_or(Cost::traffic(0), cost::matvec)
            )
            .plus(attention.wk.as_ref().map_or(Cost::traffic(0), cost::matvec))
            .plus(attention.wv.as_ref().map_or(Cost::traffic(0), cost::matvec)),
        "L{} qkv_proj [1x{}->{q_dim}+{kv_stride}+{kv_stride}]",
        nvtx::layer(),
        attention.wq.cols
    );

    // Fuse Wq|gate|Wk|Wv when every projection is cached int8 with a
    // common width. The fused kernel is bit-identical to four launches.
    let gate_cached = attention.gate.as_ref().and_then(Resident::cached_int8);
    let compatible = |blocks_per_row: usize| {
        attention
            .wk
            .as_ref()
            .and_then(Resident::cached_int8)
            .is_some_and(|(_, _, b)| b == blocks_per_row)
            && attention
                .wv
                .as_ref()
                .and_then(Resident::cached_int8)
                .is_some_and(|(_, _, b)| b == blocks_per_row)
            && match &attention.gate {
                Some(_) => gate_cached.is_some_and(|(_, _, b)| b == blocks_per_row),
                None => true,
            }
            && attention
                .wk
                .as_ref()
                .is_some_and(|wk| wk.cols == attention.wq.cols)
            && attention
                .wv
                .as_ref()
                .is_some_and(|wv| wv.cols == attention.wq.cols)
            && attention
                .gate
                .as_ref()
                .is_none_or(|gate| gate.cols == attention.wq.cols)
    };
    let fused = match (
        attention.wq.cached_int8(),
        attention.wk.as_ref().and_then(Resident::cached_int8),
        attention.wv.as_ref().and_then(Resident::cached_int8),
    ) {
        (Some(q), Some(k), Some(v)) if compatible(q.2) => Some((q, k, v)),
        _ => None,
    };

    let mut did_split_q_gate = false;
    if let Some(((q_w, q_scales, bpr), (k_w, k_scales, _), (v_w, v_scales, _))) = fused {
        let Scratch {
            q,
            q_fused,
            gate,
            k,
            v,
            norm,
            x_quant,
            x_scale,
            ..
        } = scratch;
        let fused_dp4a = mode == Int8Decode::Fast && attention.fused_q_gate;
        let q_target = if attention.fused_q_gate && !fused_dp4a {
            q_fused
                .as_mut()
                .ok_or_else(|| unsupported("missing q_fused scratch"))?
        } else {
            q
        };
        let mut segments = Vec::with_capacity(4);
        segments.push(QuantSegment {
            q: q_w,
            scales: q_scales,
            y: q_target,
            rows: attention.wq.rows,
        });
        let split = if fused_dp4a {
            Some((gate, attention.head_dim))
        } else {
            if let (Some(attn_gate), Some((g, g_scales, _))) = (&attention.gate, gate_cached) {
                segments.push(QuantSegment {
                    q: g,
                    scales: g_scales,
                    y: gate,
                    rows: attn_gate.rows,
                });
            }
            None
        };
        segments.push(QuantSegment {
            q: k_w,
            scales: k_scales,
            y: k,
            rows: attention.wk.as_ref().map_or(0, |wk| wk.rows),
        });
        segments.push(QuantSegment {
            q: v_w,
            scales: v_scales,
            y: v,
            rows: attention.wv.as_ref().map_or(0, |wv| wv.rows),
        });
        if mode == Int8Decode::Fast {
            quantise_x(cuda, ready, x_quant, x_scale, norm, attention.wq.cols, bpr)?;
            quant_decode_dp4a_multi_split(
                cuda,
                &mut segments,
                split,
                x_quant,
                x_scale,
                attention.wq.cols,
                bpr,
            )?;
            did_split_q_gate = fused_dp4a;
        } else {
            quant_matvec_int8_blocks_multi(
                cuda,
                &mut segments,
                norm,
                None,
                QuantActivation::None,
                attention.wq.cols,
                bpr,
            )?;
        }
    } else {
        let Scratch {
            q,
            q_fused,
            gate,
            k,
            v,
            norm,
            bf16_act,
            x_quant,
            x_scale,
            ..
        } = scratch;
        if mode == Int8Decode::Fast && attention.fused_q_gate {
            let mut all_pairs: Vec<(&Resident, &mut DeviceBuffer)> = Vec::with_capacity(3);
            all_pairs.push((&attention.wq, q));
            if let Some(wk) = &attention.wk {
                all_pairs.push((wk, k));
            }
            if let Some(wv) = &attention.wv {
                all_pairs.push((wv, v));
            }
            if try_dp4a_group_split(
                cuda,
                mode,
                &mut all_pairs,
                Some((gate, attention.head_dim)),
                norm,
                x_quant,
                x_scale,
                ready,
            )? {
                did_split_q_gate = true;
            } else {
                // Mixed layouts (e.g. nq4 wq + q8 wk/wv): run wq with inline Q+gate
                // split when supported, then fuse the remaining projections (e.g.
                // wk|wv) sharing the already-quantised activation.
                let mut cur_ready = ready;
                if try_dp4a_group_split(
                    cuda,
                    mode,
                    &mut all_pairs[..1],
                    Some((gate, attention.head_dim)),
                    norm,
                    x_quant,
                    x_scale,
                    cur_ready,
                )? {
                    did_split_q_gate = true;
                    if quantised_width(&attention.wq) == Some(attention.wq.cols) {
                        cur_ready = Some(attention.wq.cols);
                    }
                } else {
                    let qf = q_fused
                        .as_mut()
                        .ok_or_else(|| unsupported("missing q_fused scratch"))?;
                    matvec_selected_ready(
                        cuda,
                        blas,
                        mode,
                        &attention.wq,
                        qf,
                        norm,
                        bf16_act,
                        x_quant,
                        x_scale,
                        cur_ready,
                    )?;
                }
                let rest = &mut all_pairs[1..];
                if !try_dp4a_group(cuda, mode, rest, norm, x_quant, x_scale, cur_ready)? {
                    for (weight, out) in rest.iter_mut() {
                        matvec_selected_ready(
                            cuda, blas, mode, weight, out, norm, bf16_act, x_quant, x_scale,
                            cur_ready,
                        )?;
                        if quantised_width(weight) == Some(weight.cols) {
                            cur_ready = Some(weight.cols);
                        }
                    }
                }
            }
        } else {
            let q_target = if attention.fused_q_gate {
                q_fused
                    .as_mut()
                    .ok_or_else(|| unsupported("missing q_fused scratch"))?
            } else {
                q
            };
            let mut k4_pairs: Vec<(&Resident, &mut DeviceBuffer)> = Vec::with_capacity(4);
            k4_pairs.push((&attention.wq, q_target));
            if let Some(attn_gate) = &attention.gate {
                k4_pairs.push((attn_gate, gate));
            }
            if let Some(wk) = &attention.wk {
                k4_pairs.push((wk, k));
            }
            if let Some(wv) = &attention.wv {
                k4_pairs.push((wv, v));
            }
            if !try_dp4a_group(cuda, mode, &mut k4_pairs, norm, x_quant, x_scale, ready)? {
                let mut cur_ready = ready;
                for (weight, out) in k4_pairs {
                    matvec_selected_ready(
                        cuda, blas, mode, weight, out, norm, bf16_act, x_quant, x_scale, cur_ready,
                    )?;
                    if mode == Int8Decode::Fast && quantised_width(weight) == Some(weight.cols) {
                        cur_ready = Some(weight.cols);
                    }
                }
            }
        }
    }

    if attention.fused_q_gate && !did_split_q_gate {
        let Scratch {
            q, q_fused, gate, ..
        } = scratch;
        let q_fused = q_fused
            .as_ref()
            .ok_or_else(|| unsupported("missing q_fused scratch"))?;
        split_fused_q_gate(cuda, q, gate, q_fused, n_head, attention.head_dim)?;
    }
    if attention.owns_kv && attention.key_scale != 1.0 {
        scale_f32_in_place_n(
            cuda,
            &mut scratch.k,
            attention.key_scale,
            attention.kv_stride,
        )?;
    }

    // `value_from_key`: the value stream starts as the key projection, before
    // its own projection or either head norm, exactly as the reference copies
    // it. A present `wv` then overwrites it.
    if owns_kv && attention.value_from_key && attention.wv.is_none() {
        scratch
            .k
            .copy_device_range(cuda, &scratch.v, 0, &scratch.k, 0, kv_stride)?;
    }

    let cache_pos = pos % cache.cache_len;
    let rope_half = if attention.apply_rope {
        attention.rope_half
    } else {
        0
    };
    let fused_q8_store = owns_kv
        && attention.head_dim <= 1024
        && attention.head_dim.is_multiple_of(32)
        && matches!(cache.storage, DeviceKvStorage::Q8 { .. });
    let fused_f16_store = owns_kv
        && attention.head_dim <= 1024
        && matches!(cache.storage, DeviceKvStorage::F16 { .. });
    let fused_kv_store = fused_q8_store || fused_f16_store;
    if owns_kv
        && !fused_kv_store
        && let Some(bias) = &attention.v_bias
    {
        add_vectors_n(cuda, &mut scratch.v, bias, kv_stride)?;
    }
    drop(_n);
    drop(_p);

    let _p = PhaseScope::new(cuda, Phase::QkNormRope);
    let _n = span!(
        cuda,
        Op::QkNormRope,
        cost::qk_prep(attention, 1, n_head),
        "L{} qk_norm_rope [{}+{kv_heads} heads]",
        nvtx::layer(),
        n_head
    );
    if fused_q8_store
        && let DeviceKvStorage::Q8 {
            k,
            k_scales,
            v,
            v_scales,
            blocks_per_row,
        } = &mut cache.storage
    {
        qk_prep_store_kv_q8_with_rope_slot(
            cuda,
            &scratch.q,
            &scratch.k,
            &scratch.v,
            &mut scratch.q_normed,
            k,
            k_scales,
            v,
            v_scales,
            attention.q_bias.as_ref(),
            attention.k_bias.as_ref(),
            attention.v_bias.as_ref(),
            attention.q_norm.as_ref(),
            attention.k_norm.as_ref(),
            attention.v_ones.as_deref(),
            (rope_half > 0).then_some(&*attention.rope_inv_freq),
            dev_meta,
            dev_meta.is_some().then_some(2),
            rope_pos,
            cache_pos,
            cache.cache_len,
            kv_stride,
            *blocks_per_row,
            attention.rope_scale,
            attention.head_dim,
            rope_half,
            n_head,
            kv_heads,
            eps,
        )?;
    } else if fused_f16_store && let DeviceKvStorage::F16 { k, v } = &mut cache.storage {
        qk_prep_store_kv_f16_with_rope_slot(
            cuda,
            &scratch.q,
            &scratch.k,
            &scratch.v,
            &mut scratch.q_normed,
            k,
            v,
            attention.q_bias.as_ref(),
            attention.k_bias.as_ref(),
            attention.v_bias.as_ref(),
            attention.q_norm.as_ref(),
            attention.k_norm.as_ref(),
            attention.v_ones.as_deref(),
            (rope_half > 0).then_some(&*attention.rope_inv_freq),
            dev_meta,
            dev_meta.is_some().then_some(2),
            rope_pos,
            cache_pos,
            cache.cache_len,
            kv_stride,
            attention.rope_scale,
            attention.head_dim,
            rope_half,
            n_head,
            kv_heads,
            eps,
        )?;
    } else {
        // Bias, per-head Q/K norms and RoPE in one launch. A layer without a norm
        // passes its projection through to the normalised buffer unchanged, so the
        // following ops have one source.
        let qk_prep = QkPrep {
            q: QkSide {
                input: &scratch.q,
                output: &mut scratch.q_normed,
                bias: attention.q_bias.as_ref(),
                norm_weight: attention.q_norm.as_ref(),
                heads: n_head,
            },
            k: owns_kv.then_some(QkSide {
                input: &scratch.k,
                output: &mut scratch.k_normed,
                bias: attention.k_bias.as_ref(),
                norm_weight: attention.k_norm.as_ref(),
                heads: kv_heads,
            }),
            head_dim: attention.head_dim,
            rope_half,
            inv_freq: &attention.rope_inv_freq,
            pos: rope_pos,
            rope_scale: attention.rope_scale,
            eps,
        };
        if let Some(meta) = dev_meta {
            qk_prep.run_with_dev_pos_at(cuda, meta, 2)?;
        } else {
            qk_prep.run(cuda)?;
        }

        // The weightless V head norm runs through the batched kernel with a
        // `head_dim` vector of ones.
        if owns_kv && let (Some(ones), Some(v_normed)) = (&attention.v_ones, &mut scratch.v_normed)
        {
            rmsnorm_rows(
                cuda,
                v_normed,
                &scratch.v,
                ones,
                eps,
                attention.head_dim,
                kv_heads,
            )?;
        }
    }

    if let Some((beta, original_max)) = attention.llama4_query_scale {
        if let Some(meta) = dev_meta {
            crate::scale_row_llama4_dev(
                cuda,
                &mut scratch.q_normed,
                q_dim,
                meta,
                beta,
                original_max,
            )?;
        } else {
            let factor = llama4_scale_at(beta, original_max, pos);
            if factor != 1.0 {
                scale_f32_in_place_n(cuda, &mut scratch.q_normed, factor, q_dim)?;
            }
        }
    }

    drop(_n);
    drop(_p);
    let _p = PhaseScope::new(cuda, Phase::AttnHeads);
    let _n = span!(
        cuda,
        Op::Attention,
        cost::attention(attention, cache, n_head, 1, pos, Compute::Fp32),
        "L{} attn [{n_head}h d{}]",
        nvtx::layer(),
        attention.head_dim
    );
    let start = if attention.window > 0 {
        pos.saturating_sub(attention.window - 1)
    } else {
        0
    };
    let v_source: &DeviceBuffer = match (&attention.v_ones, &scratch.v_normed) {
        (Some(_), Some(normed)) => normed,
        _ => &scratch.v,
    };
    let is_fp4 = matches!(cache.storage, DeviceKvStorage::Fp4 { .. });
    let has_gate = attention.gate.is_some() || attention.fused_q_gate;
    let wants_o_ready = mode == Int8Decode::Fast && quantised_width(&attention.wo) == Some(q_dim);
    let fused_epilogue = if matches!(cache.storage, DeviceKvStorage::Specache(_)) {
        let shared =
            specache.ok_or_else(|| shape("specache", "missing shared SpeCache runtime state"))?;
        if let Some(qsa) = &attention.qsa_indexer {
            let qsa_ready = (mode == Int8Decode::Fast
                && (ready.is_some() || quantised_width(&attention.wq) == Some(attention.wq.cols))
                && quantised_width(&qsa.qk_proj) == Some(attention.wq.cols))
            .then_some(attention.wq.cols);
            run_qsa_specache_attention(
                cuda,
                blas,
                mode,
                scratch,
                attention,
                qsa,
                cache,
                shared,
                pos,
                eps,
                softcap,
                n_head,
                qsa_ready,
                has_gate,
                attention.gate_per_head,
                wants_o_ready,
            )?
        } else {
            if let DeviceKvStorage::Specache(sc_layer) = &mut cache.storage {
                run_specache_decode_attention(
                    cuda,
                    shared,
                    sc_layer,
                    attention,
                    &scratch.q_normed,
                    &scratch.k_normed,
                    v_source,
                    &mut scratch.attn_out,
                    pos,
                    n_head,
                    softcap,
                )?;
            }
            false
        }
    } else {
        if owns_kv && !fused_kv_store {
            match &mut cache.storage {
                DeviceKvStorage::F16 { k, v } => {
                    if let Some(meta) = dev_meta {
                        store_kv_pairs_f16_dev(
                            cuda,
                            k,
                            v,
                            &scratch.k_normed,
                            v_source,
                            meta,
                            cache.cache_len,
                            kv_stride,
                        )?;
                    } else {
                        store_kv_pairs_f16(
                            cuda,
                            k,
                            v,
                            &scratch.k_normed,
                            v_source,
                            cache_pos,
                            kv_stride,
                        )?;
                    }
                }
                DeviceKvStorage::Q8 {
                    k,
                    k_scales,
                    v,
                    v_scales,
                    blocks_per_row,
                } => {
                    if let Some(meta) = dev_meta {
                        store_kv_pairs_q8_row_broadcast_dev(
                            cuda,
                            k,
                            k_scales,
                            v,
                            v_scales,
                            &scratch.k_normed,
                            v_source,
                            meta,
                            cache.cache_len,
                            kv_stride,
                            *blocks_per_row,
                        )?;
                    } else {
                        store_kv_pairs_q8_row_broadcast(
                            cuda,
                            k,
                            k_scales,
                            v,
                            v_scales,
                            &scratch.k_normed,
                            v_source,
                            cache_pos,
                            kv_stride,
                            *blocks_per_row,
                        )?;
                    }
                }
                DeviceKvStorage::Fp4 {
                    k,
                    k_scales,
                    v,
                    v_scales,
                    ..
                } => {
                    // Fuse forward Hadamard rotation of `q_normed` into the
                    // KV store launch so decode pays zero extra Q-rotation launches.
                    if let Some(meta) = dev_meta {
                        store_kv_pairs_fp4_dev(
                            cuda,
                            k,
                            k_scales,
                            v,
                            v_scales,
                            &scratch.k_normed,
                            v_source,
                            Some((&mut scratch.q_normed, n_head)),
                            meta,
                            cache.cache_len,
                            kv_heads,
                            attention.head_dim,
                            kv_stride,
                        )?;
                    } else {
                        store_kv_pairs_fp4(
                            cuda,
                            k,
                            k_scales,
                            v,
                            v_scales,
                            &scratch.k_normed,
                            v_source,
                            Some((&mut scratch.q_normed, n_head)),
                            cache_pos,
                            kv_heads,
                            attention.head_dim,
                            kv_stride,
                        )?;
                    }
                }
                DeviceKvStorage::Specache(_) => unreachable!("handled above"),
            }
        } else if is_fp4 {
            // Shared-KV consumer layer: rotate Q into the source layer's Hadamard basis.
            hadamard_heads(
                cuda,
                &mut scratch.q_normed,
                n_head,
                attention.head_dim,
                true,
            )?;
        }
        let dev_step = dev_meta.map(|meta| {
            let positions = attention_effective_positions(attention, pos);
            let n_chunks = decode_chunks(
                positions,
                decode_head_warps(n_head, kv_heads, attention.head_dim),
                cuda.sm_count(),
            );
            (meta, attention.window, n_chunks)
        });
        // FP4 attention output sits in the Hadamard basis, so inverse rotation
        // runs first (fused with gate + Q8 quantize in `hadamard_out_epilogue`).
        let can_fuse_epilogue = !is_fp4
            && supports_fused_out_gate_quant(attention.head_dim, kv_stride)
            && (has_gate || wants_o_ready);
        let fused_inner = if let Some(qsa) = &attention.qsa_indexer {
            let qsa_ready = (mode == Int8Decode::Fast
                && (ready.is_some() || quantised_width(&attention.wq) == Some(attention.wq.cols))
                && quantised_width(&qsa.qk_proj) == Some(attention.wq.cols))
            .then_some(attention.wq.cols);
            run_qsa_attention(
                cuda,
                blas,
                mode,
                scratch,
                attention,
                qsa,
                cache,
                pos,
                start,
                dev_step,
                eps,
                softcap,
                n_head,
                qsa_ready,
                can_fuse_epilogue,
                has_gate,
                attention.gate_per_head,
                wants_o_ready,
            )?
        } else if can_fuse_epilogue {
            let epilogue = AttentionOutEpilogue {
                gate: has_gate.then_some(&scratch.gate),
                per_head: attention.gate_per_head,
                xq: wants_o_ready.then_some(&mut scratch.x_quant),
                xs: wants_o_ready.then_some(&mut scratch.x_scale),
            };
            attend_kv_storage_mixed_opts(
                cuda,
                &scratch.q_normed,
                0,
                &mut scratch.attn_out,
                0,
                &mut scratch.attn_splits,
                &cache.storage,
                pos,
                start,
                dev_step,
                None,
                kv_stride,
                attention.head_dim,
                n_head,
                kv_heads,
                cache.cache_len,
                cache.ring,
                attention.scale,
                softcap,
                Some(epilogue),
            )?;
            true
        } else {
            attend_kv_storage(
                cuda,
                &scratch.q_normed,
                &mut scratch.attn_out,
                &mut scratch.attn_splits,
                &cache.storage,
                pos,
                start,
                dev_step,
                kv_stride,
                attention.head_dim,
                n_head,
                kv_heads,
                cache.cache_len,
                cache.ring,
                attention.scale,
                softcap,
            )?;
            false
        };
        if is_fp4 {
            let epilogue = (has_gate || wants_o_ready).then(|| AttentionOutEpilogue {
                gate: has_gate.then_some(&scratch.gate),
                per_head: attention.gate_per_head,
                xq: wants_o_ready.then_some(&mut scratch.x_quant),
                xs: wants_o_ready.then_some(&mut scratch.x_scale),
            });
            hadamard_out_epilogue(
                cuda,
                &mut scratch.attn_out,
                n_head,
                attention.head_dim,
                epilogue,
            )?;
            has_gate || wants_o_ready
        } else {
            fused_inner
        }
    };

    let mut o_ready = (fused_epilogue && wants_o_ready).then_some(q_dim);
    if !fused_epilogue && has_gate {
        o_ready = wants_o_ready.then_some(q_dim);
        attn_gate_scale_quant(
            cuda,
            &mut scratch.attn_out,
            &scratch.gate,
            1,
            q_dim,
            n_head,
            attention.head_dim,
            attention.gate_per_head,
            o_ready.map(|cols| QuantTarget {
                xq: &mut scratch.x_quant,
                xs: &mut scratch.x_scale,
                cols,
            }),
        )?;
    }
    drop(_n);
    drop(_p);

    let _p = PhaseScope::new(cuda, Phase::OProj);
    let _n = span!(
        cuda,
        Op::OProj,
        cost::matvec(&attention.wo),
        "L{} o_proj [1x{}->{}]",
        nvtx::layer(),
        attention.wo.cols,
        attention.wo.rows
    );
    matvec_selected_ready(
        cuda,
        blas,
        mode,
        &attention.wo,
        &mut scratch.proj,
        &scratch.attn_out,
        &mut scratch.bf16_act,
        &mut scratch.x_quant,
        &mut scratch.x_scale,
        o_ready,
    )?;
    Ok(())
}
