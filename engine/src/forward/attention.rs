//! Single-token attention projection, rotary, cache and head dispatch.

use super::{
    AttnParams, ForwardConfig, ForwardError, Scratch, ZayaScratch, matvec, matvec_group, qsa,
    shape_error, zaya_cca_project_into,
};
use std::sync::OnceLock;

use mantle_kernels::parallel;
use mantle_ops::attn::{AttnContext, SoftmaxOp, run_attn_heads, run_attn_heads_slice};
use mantle_ops::elementwise::add;
use mantle_ops::fastmath::sigmoid_vec;
use mantle_ops::norm::rms_norm;
use mantle_ops::rope::{apply_mrope, apply_rope};
use rayon::prelude::*;

use crate::kv::AttnCache;
use crate::profile::{self, Phase};
use crate::runtime::{Instance, Layer, LoadedVec, TraceSink};

pub(super) fn attn_params(instance: &Instance, index: usize) -> AttnParams {
    let layer = &instance.layers[index];
    let mut kv_idx = index;
    if let Some(source) = layer.shared_kv_source {
        kv_idx = source;
    }
    let kv_heads = instance.layers[kv_idx].head_kv;
    AttnParams {
        head_dim: layer.head_dim,
        kv_idx,
        kv_heads,
        window: layer.attn_window,
        scale: layer.attn_scale,
        fused: layer.fused_q_gate,
        value_from_key: layer.value_from_key,
        apply_v_norm: layer.apply_v_norm,
        apply_rope: !layer.no_rope
            && (!instance.rope_local_only || layer.attn_type != "full_attention"),
        gate_rows: if layer.fused_q_gate {
            instance.head_count * layer.head_dim
        } else {
            layer.attn_gate.as_ref().map_or(0, |gate| gate.rows())
        },
    }
}

/// RoPE position offset for one decode row: the scalar `rope_delta` and, after
/// a canvas MRoPE prefill, per-axis `[t, h, w]` deltas added to the KV position.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub(crate) struct RopeDecode {
    pub(crate) delta: isize,
    pub(crate) axis: Option<[isize; 3]>,
}

impl RopeDecode {
    pub(crate) fn scalar(delta: isize) -> Self {
        Self { delta, axis: None }
    }

    /// Per-axis MRoPE positions `[kv_pos + d0, kv_pos + d1, kv_pos + d2]` when
    /// axis deltas are present, else `None` so the caller keeps scalar `delta`.
    pub(crate) fn axis_positions(self, kv_pos: usize) -> Result<Option<[usize; 3]>, ForwardError> {
        let Some(axis) = self.axis else {
            return Ok(None);
        };
        let mut pos = [0usize; 3];
        for (slot, delta) in pos.iter_mut().zip(axis) {
            let shifted = (kv_pos as i128) + (delta as i128);
            *slot = usize::try_from(shifted).map_err(|_| {
                shape_error(
                    "rope",
                    format!("effective mrope position {kv_pos} + ({delta}) is out of range"),
                )
            })?;
        }
        Ok(Some(pos))
    }
}

#[allow(clippy::too_many_arguments)]
pub(super) fn attention<T: TraceSink + ?Sized>(
    instance: &mut Instance,
    scratch: &mut Scratch,
    config: &ForwardConfig,
    specache: Option<&mut crate::specache::SpecacheState>,
    index: usize,
    pos: usize,
    rope: RopeDecode,
    pos_3d: Option<[usize; 3]>,
    mut trace: Option<&mut T>,
) -> Result<(), ForwardError> {
    let n_head = instance.head_count;
    let hidden = instance.config.embedding_length;
    let eps = instance.rms_epsilon;
    let params = attn_params(instance, index);
    let q_dim = n_head * params.head_dim;
    let kv_stride = params.kv_heads * params.head_dim;

    let Scratch {
        norm,
        q,
        k,
        v,
        gate,
        head_tmp,
        attn_out,
        attn_proj,
        gate_sig,
        scores,
        quant_q16,
        quant_scales,
        zaya,
        ..
    } = scratch;

    check_attention_scratch(
        index, hidden, q_dim, kv_stride, &params, q, k, v, attn_out, attn_proj, head_tmp, gate,
        gate_sig,
    )?;

    let used_cca = project_qkv(
        &instance.layers[index],
        index,
        &params,
        n_head,
        q_dim,
        kv_stride,
        &norm[..hidden],
        q,
        k,
        v,
        gate,
        zaya,
        quant_q16,
        quant_scales,
    )?;
    {
        let layer = &instance.layers[index];
        if let Some(mixer) = &layer.mamba
            && mixer.controls.key != 1.0
        {
            for value in &mut k[..kv_stride] {
                *value *= mixer.controls.key;
            }
        }
        apply_qk_norm_rope(
            layer, instance, index, &params, n_head, q_dim, kv_stride, eps, pos, rope, pos_3d,
            used_cca, q, k, v, head_tmp,
        )?;
        project_attn_gate(
            layer,
            &params,
            &norm[..hidden],
            gate,
            quant_q16,
            quant_scales,
        )?;
    }
    advance_cca(instance, index, zaya);

    let mut scale = params.scale;
    if scale == 0.0 {
        scale = (1.0 / (params.head_dim as f64).sqrt()) as f32;
    }
    let start = if params.window > 0 {
        pos.saturating_sub(params.window - 1)
    } else {
        0
    };

    if params.kv_idx == index {
        store_kv(
            &mut instance.layers[index].attn_cache,
            pos,
            &k[..kv_stride],
            &v[..kv_stride],
        );
    }

    // An indexer chooses the positions this query reads; while it keeps
    // them all, attention reads the cache window directly.
    let selecting = select_qsa(
        instance,
        index,
        &norm[..hidden],
        pos,
        eps,
        quant_q16,
        quant_scales,
    )?;
    report_qsa_selection(&instance.layers[index], index, trace.as_deref_mut());
    let heads_timer = profile::scope(Phase::AttnHeads);
    dispatch_attention_heads(
        instance,
        index,
        &params,
        config.attn_logit_softcap,
        specache,
        selecting,
        pos,
        start,
        scale,
        n_head,
        &q[..q_dim],
        &k[..kv_stride],
        &v[..kv_stride],
        &mut attn_out[..q_dim],
        scores,
        trace,
    )?;
    finish_attention_output(
        &instance.layers[index],
        index,
        hidden,
        q_dim,
        &params,
        n_head,
        gate,
        gate_sig,
        attn_out,
        attn_proj,
        quant_q16,
        quant_scales,
        heads_timer,
    )?;
    Ok(())
}

#[allow(clippy::too_many_arguments)]
fn check_attention_scratch(
    index: usize,
    hidden: usize,
    q_dim: usize,
    kv_stride: usize,
    params: &AttnParams,
    q: &[f32],
    k: &[f32],
    v: &[f32],
    attn_out: &[f32],
    attn_proj: &[f32],
    head_tmp: &[f32],
    gate: &[f32],
    gate_sig: &[f32],
) -> Result<(), ForwardError> {
    if q_dim > q.len() || q_dim > attn_out.len() {
        return Err(shape_error(
            &format!("layer {index} attention"),
            "query scratch shorter than the layer width",
        ));
    }
    if hidden > attn_proj.len() {
        return Err(shape_error(
            &format!("layer {index} attention"),
            "projection scratch shorter than hidden",
        ));
    }
    if kv_stride > k.len() || kv_stride > v.len() {
        return Err(shape_error(
            &format!("layer {index} attention"),
            "key/value scratch shorter than the layer width",
        ));
    }
    if params.head_dim > head_tmp.len() {
        return Err(shape_error(
            &format!("layer {index} attention"),
            "head scratch shorter than head_dim",
        ));
    }
    if params.gate_rows > gate.len() || params.gate_rows > gate_sig.len() {
        return Err(shape_error(
            &format!("layer {index} attention gate"),
            "gate scratch shorter than the gate width",
        ));
    }
    if params.fused && 2 * q_dim > gate.len() {
        return Err(shape_error(
            &format!("layer {index} attention gate"),
            "fused q+gate scratch shorter than twice the query width",
        ));
    }
    Ok(())
}

#[allow(clippy::too_many_arguments)]
fn project_qkv(
    layer: &Layer,
    index: usize,
    params: &AttnParams,
    n_head: usize,
    q_dim: usize,
    kv_stride: usize,
    x: &[f32],
    q: &mut [f32],
    k: &mut [f32],
    v: &mut [f32],
    gate: &mut [f32],
    zaya: &mut ZayaScratch,
    quant_q16: &mut [i16],
    quant_scales: &mut [f32],
) -> Result<bool, ForwardError> {
    let wq = layer.wq.as_ref().ok_or_else(|| {
        shape_error(
            &format!("layer {index} q_proj"),
            "missing attention weights",
        )
    })?;
    let wk = layer.wk.as_ref().ok_or_else(|| {
        shape_error(
            &format!("layer {index} k_proj"),
            "missing attention weights",
        )
    })?;

    let qkv_timer = profile::scope(Phase::QkvProj);
    let used_cca = if let Some(cca) = &layer.cca {
        zaya_cca_project_into(
            &mut q[..q_dim],
            &mut k[..kv_stride],
            &mut v[..kv_stride],
            wq,
            wk,
            cca,
            x,
            n_head,
            params.kv_heads,
            params.head_dim,
            &cca.qk_history,
            &cca.delayed_v_state,
            zaya,
            quant_q16,
            quant_scales,
        )?;
        true
    } else {
        if params.kv_idx == index && !params.value_from_key {
            // q (or fused q+gate), k and v share one activation: one
            // quantisation, one dispatch.
            let q_dst = if params.fused {
                &mut gate[..2 * q_dim]
            } else {
                &mut q[..q_dim]
            };
            match &layer.wv {
                Some(wv) => matvec_group(
                    [q_dst, &mut k[..kv_stride], &mut v[..kv_stride]],
                    [wq, wk, wv],
                    x,
                    quant_q16,
                    quant_scales,
                )?,
                None => {
                    matvec(q_dst, wq, x, quant_q16, quant_scales)?;
                    matvec(&mut k[..kv_stride], wk, x, quant_q16, quant_scales)?;
                    return Err(shape_error(
                        &format!("layer {index} v_proj"),
                        "missing value projection",
                    ));
                }
            }
            if params.fused {
                split_fused_q_gate(gate, 2 * q_dim, &mut q[..q_dim], params.head_dim)?;
            }
        } else {
            if params.fused {
                matvec(&mut gate[..2 * q_dim], wq, x, quant_q16, quant_scales)?;
                split_fused_q_gate(gate, 2 * q_dim, &mut q[..q_dim], params.head_dim)?;
            } else {
                matvec(&mut q[..q_dim], wq, x, quant_q16, quant_scales)?;
            }
            if params.kv_idx == index && params.value_from_key {
                matvec(&mut k[..kv_stride], wk, x, quant_q16, quant_scales)?;
                v[..kv_stride].copy_from_slice(&k[..kv_stride]);
                if let Some(wv) = &layer.wv {
                    matvec(&mut v[..kv_stride], wv, x, quant_q16, quant_scales)?;
                }
            }
        }

        if let Some(bias) = &layer.wq_bias {
            add(&mut q[..q_dim], &bias.values);
        }
        if params.kv_idx == index {
            if let Some(bias) = &layer.wk_bias {
                add(&mut k[..kv_stride], &bias.values);
            }
            if let Some(bias) = &layer.wv_bias {
                add(&mut v[..kv_stride], &bias.values);
            }
        }
        false
    };

    drop(qkv_timer);
    Ok(used_cca)
}

#[allow(clippy::too_many_arguments)]
fn apply_qk_norm_rope(
    layer: &Layer,
    instance: &Instance,
    index: usize,
    params: &AttnParams,
    n_head: usize,
    q_dim: usize,
    kv_stride: usize,
    eps: f32,
    pos: usize,
    rope: RopeDecode,
    pos_3d: Option<[usize; 3]>,
    used_cca: bool,
    q: &mut [f32],
    k: &mut [f32],
    v: &mut [f32],
    head_tmp: &mut [f32],
) -> Result<(), ForwardError> {
    let qk_timer = profile::scope(Phase::QkNormRope);
    if !used_cca {
        if let Some(weight) = &layer.attn_q_norm {
            head_norm(q, weight, params.head_dim, n_head, eps, head_tmp)?;
        }
        if params.kv_idx == index {
            if let Some(weight) = &layer.attn_k_norm {
                head_norm(k, weight, params.head_dim, params.kv_heads, eps, head_tmp)?;
            }
            if params.apply_v_norm {
                for h in 0..params.kv_heads {
                    let base = h * params.head_dim;
                    rms_norm_no_weight(&mut v[base..base + params.head_dim], eps);
                }
            }
        }
    }

    if params.apply_rope {
        let (inv_freq, rope_scale) = layer.rope(instance);
        if !inv_freq.is_empty() {
            let mrope = instance
                .mrope
                .as_ref()
                .filter(|spec| inv_freq.len() == spec.axis_map.len());
            let pos_thw = match (pos_3d, mrope) {
                (Some(pos3d), Some(_)) => Some(pos3d),
                (None, Some(_)) => rope.axis_positions(pos)?,
                _ => None,
            };
            if let (Some(pos_thw), Some(spec)) = (pos_thw, mrope) {
                apply_mrope_checked(
                    &mut q[..q_dim],
                    n_head,
                    params.head_dim,
                    pos_thw,
                    inv_freq,
                    &spec.axis_map,
                    rope_scale,
                )?;
                if params.kv_idx == index {
                    apply_mrope_checked(
                        &mut k[..kv_stride],
                        params.kv_heads,
                        params.head_dim,
                        pos_thw,
                        inv_freq,
                        &spec.axis_map,
                        rope_scale,
                    )?;
                }
            } else {
                let rope_pos = effective_rope_pos(pos, rope.delta)?;
                apply_rope_checked(
                    &mut q[..q_dim],
                    n_head,
                    params.head_dim,
                    rope_pos,
                    inv_freq,
                    rope_scale,
                )?;
                if params.kv_idx == index {
                    apply_rope_checked(
                        &mut k[..kv_stride],
                        params.kv_heads,
                        params.head_dim,
                        rope_pos,
                        inv_freq,
                        rope_scale,
                    )?;
                }
            }
        }
    }
    // llama 4's long-context query scale, after RoPE at this position's
    // own angle, matching the reference. Identity below original_max.
    if let Some(query_scale) = layer.llama4_query_scale {
        let factor = query_scale.at(pos);
        for value in &mut q[..q_dim] {
            *value *= factor;
        }
    }

    drop(qk_timer);
    Ok(())
}

fn project_attn_gate(
    layer: &Layer,
    params: &AttnParams,
    x: &[f32],
    gate: &mut [f32],
    quant_q16: &mut [i16],
    quant_scales: &mut [f32],
) -> Result<(), ForwardError> {
    if !params.fused
        && let Some(gate_weight) = &layer.attn_gate
    {
        let _gate = profile::scope(Phase::QkvProj);
        let rows = gate_weight.rows();
        matvec(&mut gate[..rows], gate_weight, x, quant_q16, quant_scales)?;
    }
    Ok(())
}

fn advance_cca(instance: &mut Instance, index: usize, zaya: &mut ZayaScratch) {
    if let Some(cca) = &mut instance.layers[index].cca {
        cca.advance(&zaya.qk_raw, &zaya.v_delayed);
    }
}

fn store_kv(cache: &mut AttnCache, pos: usize, k: &[f32], v: &[f32]) {
    let _store = profile::scope(Phase::KvStore);
    let cache_len = cache.cache_len();
    let cache_pos = pos % cache_len;
    cache.ensure_pos(cache_pos);
    cache.store(cache_pos, k, v);
}

/// Advances the layer's QSA indexer for `pos`, restoring it on every result so
/// a selection failure cannot detach it from the layer.
fn select_qsa(
    instance: &mut Instance,
    index: usize,
    x: &[f32],
    pos: usize,
    eps: f32,
    quant_q16: &mut [i16],
    quant_scales: &mut [f32],
) -> Result<bool, ForwardError> {
    let Some(mut indexer) = instance.layers[index].qsa_indexer.take() else {
        return Ok(false);
    };
    let layer = &instance.layers[index];
    let selected = qsa::select(
        &mut indexer,
        &layer.attn_cache,
        x,
        pos,
        eps,
        layer.rope(instance),
        quant_q16,
        quant_scales,
    );
    instance.layers[index].qsa_indexer = Some(indexer);
    selected
}

fn report_qsa_selection<T: TraceSink + ?Sized>(layer: &Layer, index: usize, trace: Option<&mut T>) {
    if let Some(trace) = trace
        && let Some(indexer) = &layer.qsa_indexer
        && !indexer.selection.is_empty()
    {
        trace.attention_selection(index, &indexer.selection);
    }
}

#[allow(clippy::too_many_arguments)]
fn dispatch_attention_heads<T: TraceSink + ?Sized>(
    instance: &Instance,
    index: usize,
    params: &AttnParams,
    softcap: f32,
    specache: Option<&mut crate::specache::SpecacheState>,
    selecting: bool,
    pos: usize,
    start: usize,
    scale: f32,
    n_head: usize,
    q: &[f32],
    k: &[f32],
    v: &[f32],
    attn_out: &mut [f32],
    scores: &mut [f32],
    trace: Option<&mut T>,
) -> Result<(), ForwardError> {
    let layer = &instance.layers[index];
    let selection = layer
        .qsa_indexer
        .as_ref()
        .filter(|_| selecting)
        .and_then(|indexer| Some((indexer.selected.as_ref()?, indexer.selection.len())));
    let (cache, last, start) = match selection {
        Some((selected, rows)) => (selected, rows - 1, 0),
        None => (&instance.layers[params.kv_idx].attn_cache, pos, start),
    };
    if let Some(sc) = specache
        && selection.is_none()
        && params.kv_idx == index
    {
        sc.run_layer(
            index,
            cache,
            q,
            k,
            v,
            attn_out,
            last,
            start,
            params.head_dim,
            n_head,
            params.kv_heads,
            scale,
            softcap,
        );
    } else {
        let mut mean_weights = trace
            .as_deref()
            .is_some_and(TraceSink::wants_attention_weights)
            .then(Vec::new);
        run_attention(
            cache,
            q,
            attn_out,
            scores,
            last,
            start,
            params.head_dim,
            n_head,
            params.kv_heads,
            scale,
            softcap,
            mean_weights.as_mut(),
        )?;
        if let (Some(trace), Some(weights)) = (trace, mean_weights.as_deref()) {
            trace.attention_weights(index, start, weights);
        }
    }
    Ok(())
}

/// Applies the attention output gate and projects through `wo`. The gate is
/// still part of the attention-heads phase, so `heads_timer` is dropped before
/// the `o_proj` scope starts.
#[allow(clippy::too_many_arguments)]
fn finish_attention_output(
    layer: &Layer,
    index: usize,
    hidden: usize,
    q_dim: usize,
    params: &AttnParams,
    n_head: usize,
    gate: &[f32],
    gate_sig: &mut [f32],
    attn_out: &mut [f32],
    attn_proj: &mut [f32],
    quant_q16: &mut [i16],
    quant_scales: &mut [f32],
    heads_timer: Option<profile::Guard>,
) -> Result<(), ForwardError> {
    if params.gate_rows > 0 {
        let gate_values = if params.fused {
            &gate[q_dim..2 * q_dim]
        } else {
            &gate[..params.gate_rows]
        };
        apply_attn_output_gate(
            gate_values,
            gate_sig,
            &mut attn_out[..q_dim],
            n_head,
            params.head_dim,
        );
    }

    drop(heads_timer);
    let _oproj = profile::scope(Phase::OProj);
    matvec(
        &mut attn_proj[..hidden],
        layer.wo.as_ref().ok_or_else(|| {
            shape_error(
                &format!("layer {index} o_proj"),
                "missing attention weights",
            )
        })?,
        &attn_out[..q_dim],
        quant_q16,
        quant_scales,
    )?;
    Ok(())
}

/// Softmax wrapper that records the head-averaged attention weights while
/// running the exact default softmax in place.
pub(super) struct WeightCaptureSoftmax<'a> {
    sum: &'a mut Vec<f32>,
    heads: usize,
}

impl SoftmaxOp for WeightCaptureSoftmax<'_> {
    fn softmax(&mut self, x: &mut [f32]) {
        mantle_ops::softmax::softmax(x);
        if self.sum.len() != x.len() {
            self.sum.clear();
            self.sum.resize(x.len(), 0.0);
        }
        for (dst, &w) in self.sum.iter_mut().zip(x.iter()) {
            *dst += w;
        }
        self.heads += 1;
    }
}

#[allow(clippy::too_many_arguments)]
pub(crate) fn run_attention(
    cache: &AttnCache,
    q: &[f32],
    attn_out: &mut [f32],
    scores: &mut [f32],
    pos: usize,
    start: usize,
    head_dim: usize,
    n_head: usize,
    kv_heads: usize,
    scale: f32,
    softcap: f32,
    mean_weights: Option<&mut Vec<f32>>,
) -> Result<(), ForwardError> {
    if start > pos {
        return Err(shape_error(
            "attention window",
            format!("start {start} is past position {pos}"),
        ));
    }
    let window = pos - start + 1;
    if scores.len() < window {
        return Err(shape_error(
            "attention scores",
            format!("buffer {} shorter than window {window}", scores.len()),
        ));
    }
    if let Some(weights_out) = mean_weights {
        profile::mark(Phase::AttnSerial);
        weights_out.clear();
        weights_out.resize(window, 0.0);
        let mut capture = WeightCaptureSoftmax {
            sum: weights_out,
            heads: 0,
        };
        let mut ctx = build_attn_ctx(
            cache, q, attn_out, pos, start, head_dim, n_head, kv_heads, scale, softcap,
        );
        ctx.ops = Some(&mut capture);
        run_attn_heads(&mut ctx, scores, 0, n_head);
        let heads = capture.heads.max(1) as f32;
        for w in weights_out.iter_mut() {
            *w /= heads;
        }
        return Ok(());
    }
    // Heads that share one KV head are the kernels' grouping unit, so a chunk
    // is a whole number of KV heads and each worker gets its own score rows.
    let per_unit = if kv_heads > 1 && n_head.is_multiple_of(kv_heads) {
        n_head / kv_heads
    } else {
        0
    };
    let window = pos - start + 1;
    if per_unit > 0 && window >= attention_min_window() {
        // Reaching here with buffers too small is a sizing bug, not a model
        // property, and in release the serial counter is what exposes it.
        debug_assert!(
            attn_out.len() >= n_head * head_dim && scores.len() >= n_head * window,
            "attention scratch {} / {} too small for the split at window {window}",
            attn_out.len(),
            scores.len()
        );
    }
    if per_unit > 0
        && window >= attention_min_window()
        && attn_out.len() >= n_head * head_dim
        && scores.len() >= n_head * window
    {
        profile::mark(Phase::AttnSplit);
        parallel::init();
        let workers = rayon::current_num_threads().min(kv_heads).max(1);
        let chunk_heads = kv_heads.div_ceil(workers) * per_unit;
        attn_out[..n_head * head_dim]
            .par_chunks_mut(chunk_heads * head_dim)
            .zip(scores[..n_head * window].par_chunks_mut(chunk_heads * window))
            .enumerate()
            .for_each(|(chunk, (out, sc))| {
                let heads = out.len() / head_dim;
                let q_base = chunk * chunk_heads * head_dim;
                let q_rows = &q[q_base..q_base + heads * head_dim];
                let mut ctx = build_attn_ctx(
                    cache, q_rows, out, pos, start, head_dim, n_head, kv_heads, scale, softcap,
                );
                run_attn_heads_slice(&mut ctx, sc, chunk * chunk_heads, heads);
            });
        return Ok(());
    }

    profile::mark(Phase::AttnSerial);
    let mut ctx = build_attn_ctx(
        cache, q, attn_out, pos, start, head_dim, n_head, kv_heads, scale, softcap,
    );
    run_attn_heads(&mut ctx, scores, 0, n_head);
    Ok(())
}

/// The attention context for one head range, over a cache shared by every
/// worker. `ops` stays `None`: the decode path has no softmax override, and one
/// `&mut` override could not be handed to several workers anyway.
#[allow(clippy::too_many_arguments)]
pub(crate) fn build_attn_ctx<'a>(
    cache: &'a AttnCache,
    q: &'a [f32],
    out: &'a mut [f32],
    pos: usize,
    start: usize,
    head_dim: usize,
    n_head: usize,
    kv_heads: usize,
    scale: f32,
    softcap: f32,
) -> AttnContext<'a, 'a> {
    let (k8, k8s) = match cache.k_q8() {
        Some((k, s)) => (Some(k), Some(s)),
        None => (None, None),
    };
    let (v8, v8s) = match cache.v_q8() {
        Some((v, s)) => (Some(v), Some(s)),
        None => (None, None),
    };
    AttnContext {
        q,
        cache_k: cache.k_f32(),
        cache_v: cache.v_f32(),
        cache_k16: cache.k_f16(),
        cache_v16: cache.v_f16(),
        cache_kq8: k8,
        cache_vq8: v8,
        cache_kq8s: k8s,
        cache_vq8s: v8s,
        attn_out: out,
        ops: None,
        pos,
        start,
        kv_stride: cache.kv_stride(),
        head_dim,
        n_head,
        kv_heads,
        scale,
        softcap,
        cache_len: cache.cache_len(),
    }
}

/// Window length, in cached positions, at which decode attention goes to the
/// pool. Below it the handoff costs more than the split saves.
///
/// `attn heads` phase, Qwen3-0.6B.k4, 16 measured tokens after a prefix at the
/// stated window, minimum of five interleaved alternations, milliseconds per
/// token:
///
/// ```text
/// window      8     16     32     64    128    256   2048
/// f32 one  0.457  0.606  1.011  2.194  3.924  7.453  65.734
/// f32 pool 0.461  0.586  0.745  1.101  1.868  3.315  24.679
/// f16 one  0.353  0.482  0.766  1.265  2.520  4.996      -
/// f16 pool 0.361  0.505  0.626  0.891  1.384  2.351      -
/// q8  one  0.446  0.576  0.810  1.339  2.381  4.213      -
/// q8  pool 0.450  0.581  0.689  0.917  1.392  2.343      -
/// ```
///
/// At 8 and 16 the split is within 5% either way, which is the handoff against
/// the saving: one pool dispatch per layer, 28 per token. 32 is the first
/// window where all three dtypes win, by 1.18x (q8), 1.22x (f16) and 1.36x
/// (f32), rising to 1.8x, 2.1x and 2.25x at 256 and 2.8x for f32 at 2048.
///
/// Conditions: an i5-12500H with a background job holding several of the 16
/// logical cores for part of the run, which costs the pool more than the
/// single-threaded arm. Every absolute figure is therefore pessimistic and the
/// ratios, which are what the threshold depends on, are conservative. 32 is the
/// lowest window where the split wins for all three dtypes.
/// `MANTLE_ATTN_MIN_WINDOW` overrides it.
pub(crate) fn attention_min_window() -> usize {
    static MIN: OnceLock<usize> = OnceLock::new();
    *MIN.get_or_init(|| {
        std::env::var("MANTLE_ATTN_MIN_WINDOW")
            .ok()
            .and_then(|value| value.parse().ok())
            .unwrap_or(PARALLEL_MIN_WINDOW)
    })
}

/// The shipped threshold. `attention_min_window` returns this unless the
/// environment overrides it.
pub(super) const PARALLEL_MIN_WINDOW: usize = 32;

/// Per-head RMSNorm. The norm writes through a temporary so the head slice can
/// be read immutably.
pub(crate) fn head_norm(
    x: &mut [f32],
    weight: &LoadedVec,
    head_dim: usize,
    heads: usize,
    eps: f32,
    tmp: &mut [f32],
) -> Result<(), ForwardError> {
    if tmp.len() < head_dim {
        return Err(shape_error(
            &weight.name,
            "norm scratch shorter than head_dim",
        ));
    }
    let need = heads * head_dim;
    if x.len() < need {
        return Err(shape_error(
            &weight.name,
            "query/key shorter than the head count",
        ));
    }
    for h in 0..heads {
        let base = h * head_dim;
        rms_norm(
            &mut tmp[..head_dim],
            &x[base..base + head_dim],
            &weight.values,
            eps,
        );
        x[base..base + head_dim].copy_from_slice(&tmp[..head_dim]);
    }
    Ok(())
}

pub(super) fn validate_prompt_embeds(
    hidden: usize,
    tokens: &[i32],
    embeds: &[Option<Vec<f32>>],
) -> Result<(), ForwardError> {
    if embeds.len() != tokens.len() {
        return Err(shape_error(
            "prompt embeds",
            format!("{} row(s) for {} token(s)", embeds.len(), tokens.len()),
        ));
    }
    for (index, row) in embeds.iter().enumerate() {
        let Some(row) = row else { continue };
        if row.len() != hidden {
            return Err(shape_error(
                "prompt embeds",
                format!("row {index} is {} wide, want {hidden}", row.len()),
            ));
        }
    }
    Ok(())
}

pub(crate) fn effective_rope_pos(kv_pos: usize, rope_delta: isize) -> Result<usize, ForwardError> {
    if rope_delta == 0 {
        return Ok(kv_pos);
    }
    let pos = (kv_pos as i128) + (rope_delta as i128);
    usize::try_from(pos).map_err(|_| {
        shape_error(
            "rope",
            format!("effective rope position {kv_pos} + ({rope_delta}) is out of range"),
        )
    })
}

pub(crate) fn apply_rope_checked(
    x: &mut [f32],
    heads: usize,
    head_dim: usize,
    pos: usize,
    inv_freq: &[f64],
    scale: f32,
) -> Result<(), ForwardError> {
    validate_rope_args(x.len(), heads, head_dim, inv_freq.len())?;
    apply_rope(x, heads, head_dim, pos, inv_freq, scale);
    Ok(())
}

#[allow(clippy::too_many_arguments)]
pub(crate) fn apply_mrope_checked(
    x: &mut [f32],
    heads: usize,
    head_dim: usize,
    pos_thw: [usize; 3],
    inv_freq: &[f64],
    axis_map: &[u8],
    scale: f32,
) -> Result<(), ForwardError> {
    validate_rope_args(x.len(), heads, head_dim, inv_freq.len())?;
    if axis_map.len() != inv_freq.len() {
        return Err(shape_error(
            "mrope",
            format!(
                "axis_map len {} does not match inv_freq len {}",
                axis_map.len(),
                inv_freq.len()
            ),
        ));
    }
    apply_mrope(x, heads, head_dim, pos_thw, inv_freq, axis_map, scale);
    Ok(())
}

pub(super) fn validate_rope_args(
    x_len: usize,
    heads: usize,
    head_dim: usize,
    half: usize,
) -> Result<(), ForwardError> {
    if !head_dim.is_multiple_of(2) {
        return Err(shape_error("rope", format!("head_dim {head_dim} is odd")));
    }
    if half * 2 > head_dim {
        return Err(shape_error(
            "rope",
            format!("rotary half {half} exceeds head_dim {head_dim}"),
        ));
    }
    if x_len < heads * head_dim {
        return Err(shape_error("rope", "vector shorter than heads * head_dim"));
    }
    Ok(())
}

/// `splitFusedQGate` for the aliased layout `Attention` uses.
///
/// The fused tensor interleaves `[q_0 | gate_0 | q_1 | gate_1 ...]`, and the
/// gate destination is the second half of the same buffer. Queries are copied
/// out first, then gate blocks move in descending head order so a source is
/// never overwritten before it is read.
pub(crate) fn split_fused_q_gate(
    fused: &mut [f32],
    fused_len: usize,
    q: &mut [f32],
    head_dim: usize,
) -> Result<(), ForwardError> {
    if fused_len < 2 || head_dim == 0 || !fused_len.is_multiple_of(2 * head_dim) {
        return Err(shape_error(
            "fused q+gate",
            format!("{fused_len} rows are not a whole number of heads"),
        ));
    }
    let n_head = fused_len / (2 * head_dim);
    if q.len() < n_head * head_dim {
        return Err(shape_error(
            "q_proj",
            "query buffer shorter than head count",
        ));
    }
    if fused.len() < fused_len {
        return Err(shape_error(
            "fused q+gate",
            "buffer shorter than the fused row count",
        ));
    }
    for h in 0..n_head {
        let src = 2 * h * head_dim;
        q[h * head_dim..(h + 1) * head_dim].copy_from_slice(&fused[src..src + head_dim]);
    }
    for h in (0..n_head).rev() {
        let src = (2 * h + 1) * head_dim;
        let dst = n_head * head_dim + h * head_dim;
        if src != dst {
            fused.copy_within(src..src + head_dim, dst);
        }
    }
    Ok(())
}

/// `applyAttnOutputGate`: sigmoid of a per-element gate, or one gate value per
/// head when the gate has exactly `n_head` rows.
pub(crate) fn apply_attn_output_gate(
    gate: &[f32],
    sig: &mut [f32],
    attn_out: &mut [f32],
    n_head: usize,
    head_dim: usize,
) {
    let q_dim = n_head * head_dim;
    if gate.len() == n_head && n_head != q_dim {
        for h in 0..n_head {
            let s = mantle_ops::activations::sigmoid(gate[h]);
            for value in &mut attn_out[h * head_dim..(h + 1) * head_dim] {
                *value *= s;
            }
        }
        return;
    }
    let n = gate.len().min(attn_out.len()).min(sig.len());
    sigmoid_vec(&mut sig[..n], &gate[..n]);
    for i in 0..n {
        attn_out[i] *= sig[i];
    }
}

/// Scalar RMSNorm without a weight, `rmsNormNoWeightTo`.
pub(super) fn rms_norm_no_weight(dst: &mut [f32], eps: f32) {
    let mut sum = 0.0f32;
    for &v in dst.iter() {
        sum += v * v;
    }
    let scale = (1.0f64 / ((sum / dst.len() as f32 + eps) as f64).sqrt()) as f32;
    for v in dst.iter_mut() {
        *v *= scale;
    }
}

#[cfg(test)]
mod tests {
    use super::{RopeDecode, effective_rope_pos};

    #[test]
    fn axis_positions_shift_each_axis_from_kv_pos() {
        let rope = RopeDecode {
            delta: 7,
            axis: Some([5, -2, 3]),
        };
        assert_eq!(rope.axis_positions(10).unwrap(), Some([15, 8, 13]));
        assert!(rope.axis_positions(1).is_err());
        assert_eq!(RopeDecode::scalar(7).axis_positions(10).unwrap(), None);
        assert_eq!(RopeDecode::default().axis_positions(10).unwrap(), None);
    }

    #[test]
    fn scalar_rope_pos_applies_delta_to_kv_pos() {
        assert_eq!(effective_rope_pos(10, 0).unwrap(), 10);
        assert_eq!(effective_rope_pos(10, -3).unwrap(), 7);
        assert!(effective_rope_pos(2, -3).is_err());
    }
}
