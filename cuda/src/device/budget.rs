//! Planned device bytes for weights, auxiliary buffers and KV caches.

use super::*;

pub(super) fn dims_of(instance: &Instance) -> Result<Dims, DeviceError> {
    if latent_loop::is_latent_loop_model(instance) {
        return latent_loop::dims_of_latent_loop(instance);
    }
    if mistral5::is_mistral5_model(instance) {
        return mistral5::dims_of_mistral5(instance);
    }
    let hidden = instance.config.embedding_length;
    let vocab = instance.config.vocab_size;
    let mut n_head = instance.head_count;
    let mut max_ffn = 0usize;
    let mut max_kv_stride = 0usize;
    let mut max_q_dim = 0usize;
    let mut max_fused_q_dim = 0usize;
    let mut max_delta_key_dim = 0usize;
    let mut max_delta_value_dim = 0usize;
    let mut max_delta_conv_dim = 0usize;
    let mut max_delta_value_heads = 0usize;
    let mut max_mamba_proj = 0usize;
    let mut max_mamba_inner = 0usize;
    let mut max_mamba_conv_channels = 0usize;
    let mut max_mamba_heads = 0usize;
    let mut max_gate_concat = 0usize;
    let mut have_attention = false;
    let mut has_v_norm = false;
    let mut max_qsa_heads = 0usize;
    let mut max_qsa_head_dim = 0usize;
    let mut max_qsa_keep = 0usize;
    let mut max_qsa_selected_len = 0usize;
    let mut max_qsa_blocks = 0usize;
    for (index, layer) in instance.layers.iter().enumerate() {
        if layer.moe.is_none() {
            let (ffn_up, _, _) = dense_ffn_weights(layer, index)?;
            max_ffn = max_ffn.max(ffn_up.rows());
        }
        if let Some((head_dim, _)) = attention_shape(layer) {
            have_attention = true;
            let heads = layer_head_count(instance, layer);
            n_head = n_head.max(heads);
            let q_dim = heads * head_dim;
            max_q_dim = max_q_dim.max(q_dim);
            if layer.fused_q_gate {
                max_fused_q_dim = max_fused_q_dim.max(2 * q_dim);
            }
            max_kv_stride = max_kv_stride.max(layer_kv_heads(instance, index) * head_dim);
            has_v_norm |= layer.apply_v_norm;
        }
        if layer.controllers.is_some() {
            max_gate_concat = max_gate_concat.max(2 * hidden);
        }
        if let Some(dn) = &layer.delta_net {
            max_delta_key_dim = max_delta_key_dim.max(dn.key_dim);
            max_delta_value_dim = max_delta_value_dim.max(dn.value_dim);
            max_delta_conv_dim = max_delta_conv_dim.max(2 * dn.key_dim + dn.value_dim);
            max_delta_value_heads = max_delta_value_heads.max(dn.num_value_heads);
        }
        if let Some(ml) = &layer.mamba {
            let d_in_proj = ml.inner + ml.conv_channels + ml.head_count;
            max_mamba_proj = max_mamba_proj.max(d_in_proj);
            max_mamba_inner = max_mamba_inner.max(ml.inner);
            max_mamba_conv_channels = max_mamba_conv_channels.max(ml.conv_channels);
            max_mamba_heads = max_mamba_heads.max(ml.head_count);
        }
        if let Some(qsa) = &layer.qsa_indexer {
            let keep = qsa.budget / qsa.compress_ratio;
            max_qsa_heads = max_qsa_heads.max(qsa.heads);
            max_qsa_head_dim = max_qsa_head_dim.max(qsa.head_dim);
            max_qsa_keep = max_qsa_keep.max(keep);
            max_qsa_selected_len = max_qsa_selected_len.max(qsa.budget + qsa.compress_ratio - 1);
            max_qsa_blocks =
                max_qsa_blocks.max((instance.max_context / qsa.compress_ratio).max(keep + 1));
        }
    }
    if let Some(nextn) = instance.nextn_mtp.as_deref() {
        let layer = &nextn.layer;
        if layer.moe.is_none()
            && let Some(up) = &layer.ffn_up
        {
            max_ffn = max_ffn.max(up.rows());
        }
        if let Some((head_dim, _)) = attention_shape(layer) {
            let heads = layer_head_count(instance, layer);
            n_head = n_head.max(heads);
            let q_dim = heads * head_dim;
            max_q_dim = max_q_dim.max(q_dim);
            if layer.fused_q_gate {
                max_fused_q_dim = max_fused_q_dim.max(2 * q_dim);
            }
            max_kv_stride = max_kv_stride.max(layer.kv_stride());
            has_v_norm |= layer.apply_v_norm;
        }
        if let Some(qsa) = &layer.qsa_indexer {
            let keep = qsa.budget / qsa.compress_ratio;
            max_qsa_heads = max_qsa_heads.max(qsa.heads);
            max_qsa_head_dim = max_qsa_head_dim.max(qsa.head_dim);
            max_qsa_keep = max_qsa_keep.max(keep);
            max_qsa_selected_len = max_qsa_selected_len.max(qsa.budget + qsa.compress_ratio - 1);
            max_qsa_blocks =
                max_qsa_blocks.max((instance.max_context / qsa.compress_ratio).max(keep + 1));
        }
    }
    if !have_attention {
        return Err(unsupported("model has no attention layers"));
    }
    if instance.layers.is_empty() {
        return Err(unsupported("model has no decoder layers"));
    }
    if max_ffn == 0 {
        // Every layer is routed (MoE); keep dense FFN scratch non-empty.
        max_ffn = 1;
    }
    let (ple_hidden, ple_layer_count) = match &instance.per_layer_inputs {
        Some(per_layer) => (per_layer.hidden_size, per_layer.layer_count),
        None => (0, 0),
    };
    let (streams, max_stream_rank, max_ngram_embed) = stream_dims(instance);
    Ok(Dims {
        hidden,
        vocab,
        max_ffn,
        head_count: n_head,
        max_q_dim,
        max_fused_q_dim,
        max_kv_stride,
        max_delta_key_dim,
        max_delta_value_dim,
        max_delta_conv_dim,
        max_delta_value_heads,
        max_mamba_proj,
        max_mamba_inner,
        max_mamba_conv_channels,
        max_mamba_heads,
        ple_hidden,
        ple_layer_count,
        max_gate_concat,
        has_v_norm,
        streams,
        max_stream_rank,
        max_ngram_embed,
        max_qsa_heads,
        max_qsa_head_dim,
        max_qsa_keep,
        max_qsa_selected_len,
        max_qsa_blocks,
        max_context: instance.max_context,
    })
}

/// Deduplication map for planned device weights, storing each unique matrix's
/// individual `[primary, scales, sub_scales]` buffer byte lengths.
pub(super) type WeightSeen = HashMap<(usize, usize, u8), [usize; 3]>;

/// Converts an exact weight total plus its deduplicated matrix buffer sizes
/// into an allocator-granule-rounded VRAM footprint.
pub(super) fn weight_seen_footprint(seen: &WeightSeen, total: usize) -> usize {
    let mut exact_matrices = 0usize;
    let mut rounded_matrices = 0usize;
    for bufs in seen.values() {
        for &b in bufs {
            if b > 0 {
                exact_matrices = exact_matrices.saturating_add(b);
                rounded_matrices = rounded_matrices.saturating_add(granule_round(b));
            }
        }
    }
    let extra_aux = total.saturating_sub(exact_matrices);
    rounded_matrices.saturating_add(extra_aux)
}

#[cfg(test)]
pub(super) fn planned_weight_bytes(instance: &Instance) -> Result<usize, DeviceError> {
    let all_host = vec![false; instance.layers.len()];
    planned_weight_bytes_with(instance, false, &all_host, &all_host)
}

/// Planned resident matrix bytes, plus the token embedding table when it is
/// resident (a tied table adds nothing) and any on-device MoE shared experts.
pub(super) fn planned_weight_bytes_with(
    instance: &Instance,
    resident_embedding: bool,
    moe_on_device: &[bool],
    shared_on_device: &[bool],
) -> Result<usize, DeviceError> {
    planned_weight_bytes_inner(
        instance,
        resident_embedding,
        false,
        false,
        moe_on_device,
        shared_on_device,
        None,
    )
}

/// Allocator-granule-rounded device VRAM footprint of the resident matrices
/// matching [`planned_weight_bytes_with`].
pub(super) fn planned_weight_footprint_with(
    instance: &Instance,
    resident_embedding: bool,
    moe_on_device: &[bool],
    shared_on_device: &[bool],
) -> Result<usize, DeviceError> {
    Ok(planned_weight_bytes_and_footprint_inner(
        instance,
        resident_embedding,
        false,
        false,
        moe_on_device,
        shared_on_device,
        None,
    )?
    .1)
}

fn account_layer_weights(
    layer: &Layer,
    index: usize,
    moe_on_device: bool,
    shared_on_device: bool,
    dense_ffn_on_device: bool,
    seen: &mut WeightSeen,
    total: &mut usize,
) -> Result<(), DeviceError> {
    // A shared-KV consumer never projects K or V, so neither weight is
    // uploaded (see `upload_layer`).
    let owns_kv = layer.shared_kv_source.is_none();
    for weight in [
        layer.wq.as_ref(),
        layer.wo.as_ref(),
        layer.wk.as_ref().filter(|_| owns_kv),
        layer.wv.as_ref().filter(|_| owns_kv),
    ]
    .into_iter()
    .flatten()
    {
        account_weight(weight, seen, total)?;
    }
    if let Some(gate) = &layer.attn_gate {
        account_weight(gate, seen, total)?;
    }
    if let Some(qsa) = &layer.qsa_indexer {
        account_weight(&qsa.qk_proj, seen, total)?;
    }
    if let Some(conv) = &layer.short_conv {
        account_weight(&conv.in_proj, seen, total)?;
        account_weight(&conv.out_proj, seen, total)?;
    }
    if let Some(dn) = &layer.delta_net {
        for weight in [
            &dn.qkv_proj,
            &dn.a_proj,
            &dn.b_proj,
            &dn.z_proj,
            &dn.out_proj,
        ] {
            account_weight(weight, seen, total)?;
        }
    }
    if let Some(ml) = &layer.mamba {
        account_weight(&ml.in_proj, seen, total)?;
        account_weight(&ml.out_proj, seen, total)?;
    }
    match &layer.moe {
        None => {
            if dense_ffn_on_device {
                let (ffn_up, ffn_gate, ffn_down) = dense_ffn_weights(layer, index)?;
                account_weight(ffn_up, seen, total)?;
                account_weight(ffn_gate, seen, total)?;
                account_weight(ffn_down, seen, total)?;
            }
        }
        Some(moe) if moe_on_device || shared_on_device => {
            if let Some(shared) = &moe.shared {
                account_weight(&shared.up, seen, total)?;
                account_weight(&shared.gate, seen, total)?;
                account_weight(&shared.down, seen, total)?;
            }
        }
        Some(_) => {}
    }
    if let Some(ple) = &layer.per_layer_input {
        account_weight(&ple.input_gate, seen, total)?;
        account_weight(&ple.projection, seen, total)?;
    }
    if let Residual::Streams { attn, ffn } = &layer.residual {
        account_mixer_weights(attn, seen, total)?;
        account_mixer_weights(ffn, seen, total)?;
    }
    if let Some(ngram) = &layer.ngram_embed {
        account_ngram_weights(ngram, seen, total)?;
    }
    looped::account_block_layer_weights(layer, seen, total)?;
    Ok(())
}

pub(super) fn planned_weight_bytes_inner(
    instance: &Instance,
    resident_embedding: bool,
    resident_markov_w1: bool,
    resident_vision: bool,
    moe_on_device: &[bool],
    shared_on_device: &[bool],
    dense_ffn_on_device: Option<&[bool]>,
) -> Result<usize, DeviceError> {
    Ok(planned_weight_bytes_and_footprint_inner(
        instance,
        resident_embedding,
        resident_markov_w1,
        resident_vision,
        moe_on_device,
        shared_on_device,
        dense_ffn_on_device,
    )?
    .0)
}

#[cfg(test)]
pub(super) fn planned_weight_footprint_inner(
    instance: &Instance,
    resident_embedding: bool,
    resident_markov_w1: bool,
    resident_vision: bool,
    moe_on_device: &[bool],
    shared_on_device: &[bool],
    dense_ffn_on_device: Option<&[bool]>,
) -> Result<usize, DeviceError> {
    Ok(planned_weight_bytes_and_footprint_inner(
        instance,
        resident_embedding,
        resident_markov_w1,
        resident_vision,
        moe_on_device,
        shared_on_device,
        dense_ffn_on_device,
    )?
    .1)
}

pub(super) fn planned_weight_bytes_and_footprint_inner(
    instance: &Instance,
    resident_embedding: bool,
    resident_markov_w1: bool,
    resident_vision: bool,
    moe_on_device: &[bool],
    shared_on_device: &[bool],
    dense_ffn_on_device: Option<&[bool]>,
) -> Result<(usize, usize), DeviceError> {
    planned_weight_bytes_and_footprint_with_audio(
        instance,
        resident_embedding,
        resident_markov_w1,
        resident_vision,
        true,
        moe_on_device,
        shared_on_device,
        dense_ffn_on_device,
    )
}

#[allow(clippy::too_many_arguments)]
pub(super) fn planned_weight_bytes_and_footprint_with_audio(
    instance: &Instance,
    resident_embedding: bool,
    resident_markov_w1: bool,
    resident_vision: bool,
    resident_audio: bool,
    moe_on_device: &[bool],
    shared_on_device: &[bool],
    dense_ffn_on_device: Option<&[bool]>,
) -> Result<(usize, usize), DeviceError> {
    let (total, seen) = collect_planned_weights(
        instance,
        resident_embedding,
        resident_markov_w1,
        resident_vision,
        resident_audio,
        moe_on_device,
        shared_on_device,
        dense_ffn_on_device,
    )?;
    Ok((total, weight_seen_footprint(&seen, total)))
}

pub(super) fn planned_weight_slab_sizes(
    instance: &Instance,
    moe_on_device: &[bool],
    shared_on_device: &[bool],
    dense_ffn_on_device: Option<&[bool]>,
) -> Result<Vec<usize>, DeviceError> {
    let (_, seen) = collect_planned_weights(
        instance,
        false,
        false,
        false,
        false,
        moe_on_device,
        shared_on_device,
        dense_ffn_on_device,
    )?;
    Ok(super::resident::collect_slab_eligible_sizes(&seen))
}

#[allow(clippy::too_many_arguments)]
fn collect_planned_weights(
    instance: &Instance,
    resident_embedding: bool,
    resident_markov_w1: bool,
    resident_vision: bool,
    resident_audio: bool,
    moe_on_device: &[bool],
    shared_on_device: &[bool],
    dense_ffn_on_device: Option<&[bool]>,
) -> Result<(usize, WeightSeen), DeviceError> {
    let mut seen = WeightSeen::new();
    let mut total = 0usize;
    account_weight(&instance.output, &mut seen, &mut total)?;
    if resident_audio
        && let Some(tower) = &instance.audio
        && tower.is_lfm3()
    {
        audio::account(tower, &mut seen, &mut total)?;
    }
    if resident_vision && let Some(tower) = &instance.vision {
        vision::account(tower, &mut seen, &mut total)?;
    }
    if resident_embedding {
        account_weight(&instance.embeddings, &mut seen, &mut total)?;
    }
    if latent_loop::is_latent_loop_model(instance) {
        latent_loop::account_latent_loop_weights(
            instance,
            dense_ffn_on_device,
            &mut seen,
            &mut total,
        )?;
        return Ok((total, seen));
    }
    if mistral5::is_mistral5_model(instance) {
        mistral5::account_mistral5_weights(
            instance,
            moe_on_device,
            shared_on_device,
            dense_ffn_on_device,
            &mut seen,
            &mut total,
        )?;
        return Ok((total, seen));
    }
    for (index, layer) in instance.layers.iter().enumerate() {
        account_layer_weights(
            layer,
            index,
            moe_on_device[index],
            shared_on_device[index],
            dense_ffn_on_device.is_none_or(|mask| mask[index]),
            &mut seen,
            &mut total,
        )?;
    }
    if let Some(per_layer) = &instance.per_layer_inputs {
        account_weight(&per_layer.projection, &mut seen, &mut total)?;
    }
    if let HeadInput::Streams(head) = &instance.head_input {
        account_mixer_weights(head, &mut seen, &mut total)?;
    }
    if let Some(mtp_w) = instance.tap_drafter.as_deref() {
        mtp::account_mtp_matrices(mtp_w, resident_markov_w1, &mut seen, &mut total)?;
    }
    if let Some(nextn) = instance.nextn_mtp.as_deref() {
        let (_, nextn_shared, _) = nextn_mtp::nextn_mtp_moe_placement(instance);
        account_weight(&nextn.embedding_proj, &mut seen, &mut total)?;
        account_weight(&nextn.hidden_proj, &mut seen, &mut total)?;
        account_mixer_weights(&nextn.head_mixer, &mut seen, &mut total)?;
        account_layer_weights(
            &nextn.layer,
            0,
            false,
            nextn_shared,
            true,
            &mut seen,
            &mut total,
        )?;
    }
    Ok((total, seen))
}

pub(super) fn account_weight(
    weight: &Weight,
    seen: &mut WeightSeen,
    total: &mut usize,
) -> Result<(), DeviceError> {
    let (key, bufs) = match weight {
        Weight::Dense { mat, .. } | Weight::DensePacked { mat, .. } => {
            let layout = match mat.dtype {
                ModelDType::BF16 => ResidentLayout::DenseBf16,
                ModelDType::F32 => ResidentLayout::DenseF32,
                other => {
                    return Err(unsupported(format!(
                        "{}: dense dtype {other} is not BF16 or F32",
                        weight.name()
                    )));
                }
            };
            let elems = mat
                .rows
                .checked_mul(mat.stride)
                .ok_or_else(|| shape(weight.name(), "resident size overflows usize"))?;
            let bytes = elems
                .checked_mul(match layout {
                    ResidentLayout::DenseBf16 => 2,
                    _ => 4,
                })
                .ok_or_else(|| shape(weight.name(), "resident size overflows usize"))?;
            (
                (mat.raw().as_ptr() as usize, mat.raw().len(), layout.tag()),
                [bytes, 0, 0],
            )
        }
        Weight::Quant { mat, cache, .. } => {
            let layout = ResidentLayout::CachedInt8 {
                blocks_per_row: cache.blocks_per_row,
            };
            let scale_bytes = cache
                .scales
                .len()
                .checked_mul(4)
                .ok_or_else(|| quant_error(weight.name(), "scale size overflows"))?;
            (
                (mat.raw().as_ptr() as usize, mat.raw().len(), layout.tag()),
                [cache.q.len(), scale_bytes, 0],
            )
        }
        Weight::Packed4 { mat, .. } | Weight::QuantRaw { mat, .. } => {
            let (layout, bufs) = raw_quant_buffer_sizes(weight, mat)?;
            (
                (mat.raw().as_ptr() as usize, mat.raw().len(), layout.tag()),
                bufs,
            )
        }
    };
    if seen.contains_key(&key) {
        return Ok(());
    }
    let bytes = bufs[0]
        .checked_add(bufs[1])
        .and_then(|v| v.checked_add(bufs[2]))
        .ok_or_else(|| shape("residency", "resident size overflows usize"))?;
    seen.insert(key, bufs);
    *total = total
        .checked_add(bytes)
        .ok_or_else(|| shape("residency", "resident size overflows usize"))?;
    Ok(())
}

/// Norms, biases, replicated head norms, RoPE tables, conv kernels and conv
/// state: the resident f32 vectors that are not matrix-shaped. Returns
/// `(bytes, tensor count)` in the same shape the upload path allocates.
pub(super) fn planned_aux_bytes(
    instance: &Instance,
    moe_on_device: &[bool],
    shared_on_device: &[bool],
    loop_passes: usize,
) -> Result<(usize, usize), DeviceError> {
    let no_routers = vec![false; instance.layers.len()];
    planned_aux_bytes_with(
        instance,
        moe_on_device,
        shared_on_device,
        &no_routers,
        &[],
        loop_passes,
    )
}

#[allow(clippy::too_many_arguments)]
fn planned_single_layer_aux_bytes(
    instance: &Instance,
    layer: &Layer,
    moe_on_device: bool,
    shared_on_device: bool,
    router_on_device: bool,
    pool_cap: usize,
    hidden: usize,
    v_ones_sizes: &mut BTreeSet<usize>,
    bytes: &mut usize,
    count: &mut usize,
) -> Result<(), DeviceError> {
    fn add_typed(
        bytes: &mut usize,
        count: &mut usize,
        elements: usize,
        elem_bytes: usize,
    ) -> Result<(), DeviceError> {
        *bytes = bytes
            .checked_add(
                elements
                    .checked_mul(elem_bytes)
                    .ok_or_else(|| shape("residency", "auxiliary size overflows usize"))?,
            )
            .ok_or_else(|| shape("residency", "auxiliary size overflows usize"))?;
        *count += 1;
        Ok(())
    }
    if let Some(moe) = &layer.moe {
        if moe_on_device {
            let (moe_bytes, moe_tensors) = planned_device_moe_aux_bytes(moe, hidden)?;
            *bytes = bytes
                .checked_add(moe_bytes)
                .ok_or_else(|| shape("residency", "device MoE size overflows usize"))?;
            *count += moe_tensors;
        } else {
            if router_on_device && pool_cap == 0 {
                let (router_bytes, router_tensors) =
                    DeviceHostRouter::planned_aux_bytes(moe, hidden);
                *bytes = bytes
                    .checked_add(router_bytes)
                    .ok_or_else(|| shape("residency", "device host router size overflows usize"))?;
                *count += router_tensors;
            }
            if pool_cap > 0 {
                let (pool_bytes, pool_tensors) =
                    planned_host_pool_bytes(moe, hidden, shared_on_device, pool_cap)?;
                let routed_out_bytes = if shared_on_device {
                    0
                } else {
                    hidden.checked_mul(4).ok_or_else(|| {
                        shape("residency", "host routed output size overflows usize")
                    })?
                };
                *bytes = bytes
                    .checked_add(pool_bytes)
                    .and_then(|v| v.checked_add(routed_out_bytes))
                    .ok_or_else(|| shape("residency", "expert pool size overflows usize"))?;
                *count += pool_tensors + usize::from(!shared_on_device);
            }
            if shared_on_device && let Some(shared) = &moe.shared {
                let (shared_bytes, shared_tensors) =
                    DeviceSharedFfn::planned_aux_bytes(shared, hidden);
                let routed_out_bytes = hidden
                    .checked_mul(4)
                    .ok_or_else(|| shape("residency", "host routed output size overflows usize"))?;
                *bytes = bytes
                    .checked_add(shared_bytes)
                    .and_then(|v| v.checked_add(routed_out_bytes))
                    .ok_or_else(|| shape("residency", "device shared FFN size overflows usize"))?;
                *count += shared_tensors + 1;
            }
        }
    }
    if let Some((attn_norm, ffn_norm)) = layer.single_norms() {
        add_typed(bytes, count, attn_norm.len(), 4)?;
        add_typed(bytes, count, ffn_norm.len(), 4)?;
    }
    if let Some(norm) = &layer.post_attn_norm {
        add_typed(bytes, count, norm.len(), 4)?;
    }
    if let Some(norm) = &layer.post_ffn_norm {
        add_typed(bytes, count, norm.len(), 4)?;
    }
    if let Some(ple) = &layer.per_layer_input {
        add_typed(bytes, count, ple.post_norm.len(), 4)?;
    }
    if let Some(conv) = &layer.short_conv {
        add_typed(
            bytes,
            count,
            conv.kernel
                .data
                .len()
                .checked_add(conv.state.len())
                .ok_or_else(|| shape("residency", "conv state size overflows usize"))?,
            4,
        )?;
    }
    if let Some(dn) = &layer.delta_net {
        let total = dn
            .conv
            .data
            .len()
            .checked_add(dn.conv_state.len().max(1))
            .and_then(|v| v.checked_add(dn.norm.len()))
            .and_then(|v| v.checked_add(dn.a_log.len()))
            .and_then(|v| v.checked_add(dn.dt_bias.len()))
            .and_then(|v| v.checked_add(dn.recurrent_state.len()))
            .ok_or_else(|| shape("residency", "DeltaNet aux size overflows usize"))?;
        add_typed(bytes, count, total, 4)?;
    }
    if let Some(ml) = &layer.mamba {
        let total = ml
            .conv
            .data
            .len()
            .checked_add(ml.conv_bias.as_ref().map_or(0, |b| b.len()))
            .and_then(|v| v.checked_add(ml.a_log.len()))
            .and_then(|v| v.checked_add(ml.d.len()))
            .and_then(|v| v.checked_add(ml.dt_bias.len()))
            .and_then(|v| v.checked_add(ml.norm.as_ref().map_or(0, |n| n.len())))
            .and_then(|v| v.checked_add(ml.conv_state.len().max(1)))
            .and_then(|v| v.checked_add(ml.ssm_state.len()))
            .ok_or_else(|| shape("residency", "Mamba aux size overflows usize"))?;
        add_typed(bytes, count, total, 4)?;
    }
    if let Some(norm) = &layer.attn_q_norm {
        add_typed(bytes, count, norm.len(), 4)?;
    }
    if let Some(norm) = &layer.attn_k_norm {
        add_typed(bytes, count, norm.len(), 4)?;
    }
    if let Some(qsa) = &layer.qsa_indexer {
        add_typed(bytes, count, qsa.q_norm.len(), 4)?;
        add_typed(bytes, count, qsa.k_norm.len(), 4)?;
    }
    if layer.apply_v_norm && v_ones_sizes.insert(layer.head_dim) {
        add_typed(bytes, count, layer.head_dim, 4)?;
    }
    for bias in [
        layer.wq_bias.as_ref(),
        layer.wk_bias.as_ref(),
        layer.wv_bias.as_ref(),
    ]
    .into_iter()
    .flatten()
    {
        add_typed(bytes, count, bias.len(), 4)?;
    }
    let (inv_freq, _) = layer.rope(instance);
    // A recurrent layer has no `DeviceAttention`, so it holds no device
    // RoPE table; non-recurrent layers upload the table as f64.
    if !layer.is_recurrent {
        add_typed(bytes, count, inv_freq.len().max(1), 8)?;
    }
    Ok(())
}

pub(super) fn planned_aux_bytes_with(
    instance: &Instance,
    moe_on_device: &[bool],
    shared_on_device: &[bool],
    router_on_device: &[bool],
    pool_experts: &[usize],
    loop_passes: usize,
) -> Result<(usize, usize), DeviceError> {
    planned_aux_bytes_full(
        instance,
        moe_on_device,
        shared_on_device,
        router_on_device,
        pool_experts,
        loop_passes,
        nextn_mtp::NextnMoePlan::default(),
    )
}

pub(super) fn planned_aux_bytes_full(
    instance: &Instance,
    moe_on_device: &[bool],
    shared_on_device: &[bool],
    router_on_device: &[bool],
    pool_experts: &[usize],
    loop_passes: usize,
    nextn_moe: nextn_mtp::NextnMoePlan,
) -> Result<(usize, usize), DeviceError> {
    let mut bytes = 0usize;
    let mut count = 0usize;
    fn add_typed(
        bytes: &mut usize,
        count: &mut usize,
        elements: usize,
        elem_bytes: usize,
    ) -> Result<(), DeviceError> {
        *bytes = bytes
            .checked_add(
                elements
                    .checked_mul(elem_bytes)
                    .ok_or_else(|| shape("residency", "auxiliary size overflows usize"))?,
            )
            .ok_or_else(|| shape("residency", "auxiliary size overflows usize"))?;
        *count += 1;
        Ok(())
    }
    if let Some(norm) = instance.head_input.norm() {
        add_typed(&mut bytes, &mut count, norm.len(), 4)?;
    }
    if latent_loop::is_latent_loop_model(instance) {
        let (ll_aux, ll_count) = latent_loop::planned_latent_loop_aux_bytes(instance, loop_passes)?;
        bytes = bytes
            .checked_add(ll_aux)
            .ok_or_else(|| shape("residency", "latent-loop auxiliary size overflows usize"))?;
        count += ll_count;
        return Ok((bytes, count));
    }
    if mistral5::is_mistral5_model(instance) {
        let (m5_aux, m5_count) =
            mistral5::planned_mistral5_aux_bytes(instance, moe_on_device, shared_on_device)?;
        bytes = bytes
            .checked_add(m5_aux)
            .ok_or_else(|| shape("residency", "mistral5 auxiliary size overflows usize"))?;
        count += m5_count;
        return Ok((bytes, count));
    }
    let (stream_aux, stream_count) = planned_stream_aux_bytes(instance)?;
    bytes = bytes
        .checked_add(stream_aux)
        .ok_or_else(|| shape("residency", "stream auxiliary size overflows usize"))?;
    count += stream_count;
    let mut v_ones_sizes: BTreeSet<usize> = BTreeSet::new();
    if let Some(per_layer) = &instance.per_layer_inputs {
        add_typed(&mut bytes, &mut count, per_layer.projection_norm.len(), 4)?;
    }
    if let Some(mrope) = &instance.mrope
        && !mrope.axis_map.is_empty()
    {
        add_typed(&mut bytes, &mut count, mrope.axis_map.len(), 4)?;
    }
    let (loop_aux, loop_count) = looped::planned_looped_aux_bytes(instance, loop_passes)?;
    bytes = bytes
        .checked_add(loop_aux)
        .ok_or_else(|| shape("residency", "auxiliary size overflows usize"))?;
    count += loop_count;
    if let Some(mtp_w) = instance.tap_drafter.as_deref() {
        let (mtp_aux, mtp_count) = mtp::planned_mtp_aux_bytes(mtp_w);
        bytes = bytes
            .checked_add(mtp_aux)
            .ok_or_else(|| shape("residency", "mtp auxiliary size overflows usize"))?;
        count += mtp_count;
    }
    let hidden = instance.config.embedding_length;
    if let Some(nextn) = instance.nextn_mtp.as_deref() {
        let (nextn_moe, nextn_router, nextn_shared, nextn_pool_cap) =
            nextn_mtp::nextn_mtp_moe_placement_for(instance, nextn_moe);
        add_typed(&mut bytes, &mut count, nextn.embedding_norm.len(), 4)?;
        add_typed(&mut bytes, &mut count, nextn.hidden_norm.len(), 4)?;
        planned_single_layer_aux_bytes(
            instance,
            &nextn.layer,
            nextn_moe,
            nextn_shared,
            nextn_router,
            nextn_pool_cap,
            hidden,
            &mut v_ones_sizes,
            &mut bytes,
            &mut count,
        )?;
    }
    for (index, layer) in instance.layers.iter().enumerate() {
        let pool_cap = pool_experts.get(index).copied().unwrap_or(0);
        planned_single_layer_aux_bytes(
            instance,
            layer,
            moe_on_device[index],
            shared_on_device[index],
            router_on_device[index],
            pool_cap,
            hidden,
            &mut v_ones_sizes,
            &mut bytes,
            &mut count,
        )?;
    }
    Ok((bytes, count))
}

pub(super) fn layer_kv_cache_len(
    layer: &Layer,
    max_context: usize,
    is_block: bool,
    extra_ring: usize,
) -> usize {
    let base = layer.attn_cache.cache_len();
    if base > 0 {
        base.min(max_context)
    } else if is_block {
        if layer.attn_type == "sliding_attention" && layer.attn_window > 0 {
            layer
                .attn_window
                .saturating_add(extra_ring)
                .min(max_context)
        } else {
            max_context
        }
    } else {
        0
    }
}

/// Device KV bytes with every cache holding `context` positions (each capped at
/// its own length, so a sliding window stops at the window).
#[cfg(test)]
pub(super) fn planned_kv_bytes(
    instance: &Instance,
    kv_type: DeviceKvType,
    context: usize,
    loop_passes: usize,
) -> Result<usize, DeviceError> {
    planned_kv_rounded(instance, kv_type, context, loop_passes, None, 1)
}

/// [`planned_kv_bytes`] with optional three-tier SpeCache configuration.
pub(super) fn planned_kv_bytes_with(
    instance: &Instance,
    kv_type: DeviceKvType,
    context: usize,
    loop_passes: usize,
    specache: Option<&DeviceSpecacheOptions>,
) -> Result<usize, DeviceError> {
    planned_kv_rounded(instance, kv_type, context, loop_passes, specache, 1)
}

/// [`planned_kv_bytes`] as the device allocator holds it: every buffer rounded
/// up to [`ALLOC_GRANULE`]. A KV cache is two to four buffers per layer, so the
/// rounding is tens of MiB on a deep model.
#[cfg(test)]
pub(super) fn planned_kv_footprint(
    instance: &Instance,
    kv_type: DeviceKvType,
    context: usize,
    loop_passes: usize,
) -> Result<usize, DeviceError> {
    planned_kv_rounded(instance, kv_type, context, loop_passes, None, ALLOC_GRANULE)
}

/// [`planned_kv_footprint`] with optional three-tier SpeCache configuration.
pub(super) fn planned_kv_footprint_with(
    instance: &Instance,
    kv_type: DeviceKvType,
    context: usize,
    loop_passes: usize,
    specache: Option<&DeviceSpecacheOptions>,
) -> Result<usize, DeviceError> {
    planned_kv_rounded(
        instance,
        kv_type,
        context,
        loop_passes,
        specache,
        ALLOC_GRANULE,
    )
}

pub(super) fn planned_qsa_bytes(
    qsa: &mantle_engine::runtime::QsaIndexer,
    cache_len: usize,
    granule: usize,
) -> Result<usize, DeviceError> {
    let overflow = || shape("kv cache", "allocation size overflows usize");
    let tail_bytes = qsa
        .compress_ratio
        .checked_mul(qsa.head_dim)
        .and_then(|v| v.checked_mul(4))
        .ok_or_else(overflow)?;
    let blocks_bytes = (cache_len / qsa.compress_ratio)
        .max(1)
        .checked_mul(qsa.head_dim)
        .and_then(|v| v.checked_mul(4))
        .ok_or_else(overflow)?;
    let round = |b: usize| {
        if b >= granule {
            b.div_ceil(granule).checked_mul(granule)
        } else {
            Some(b)
        }
    };
    round(tail_bytes)
        .and_then(|t| t.checked_add(round(blocks_bytes)?))
        .ok_or_else(overflow)
}

fn planned_single_layer_kv_rounded(
    layer: &Layer,
    kv_type: DeviceKvType,
    context: usize,
    is_block: bool,
    extra_ring: usize,
    granule: usize,
) -> Result<usize, DeviceError> {
    let overflow = || shape("kv cache", "allocation size overflows usize");
    if layer.is_recurrent || layer.shared_kv_source.is_some() {
        return Ok(0);
    }
    let stride = layer.kv_stride();
    if stride == 0 {
        return Ok(0);
    }
    let cache_len = layer_kv_cache_len(layer, context, is_block, extra_ring);
    let elems = cache_len.checked_mul(stride).ok_or_else(overflow)?;
    // k and v are separate buffers, each with its own scales under Q8 and FP4.
    let buffers: [usize; 4] = match kv_type {
        DeviceKvType::F16 => [elems.checked_mul(2).ok_or_else(overflow)?, 0, 0, 0],
        DeviceKvType::Q8 => {
            if !stride.is_multiple_of(32) {
                return Err(unsupported(format!(
                    "Q8 KV cache requires kv_stride ({stride}) to be a multiple of 32"
                )));
            }
            let scales = cache_len
                .checked_mul(stride / 32)
                .and_then(|v| v.checked_mul(4))
                .ok_or_else(overflow)?;
            [elems, scales, 0, 0]
        }
        DeviceKvType::Fp4 => {
            if !stride.is_multiple_of(16) {
                return Err(unsupported(format!(
                    "FP4 KV cache requires kv_stride ({stride}) to be a multiple of 16"
                )));
            }
            let packed = cache_len.checked_mul(stride / 2).ok_or_else(overflow)?;
            let scales = cache_len.checked_mul(stride / 16).ok_or_else(overflow)?;
            [packed, scales, 0, 0]
        }
    };
    let per_side = buffers
        .iter()
        .filter(|&&bytes| bytes > 0)
        .try_fold(0usize, |sum, &bytes| {
            let rounded = if bytes >= granule {
                bytes.div_ceil(granule).checked_mul(granule)?
            } else {
                bytes
            };
            sum.checked_add(rounded)
        })
        .ok_or_else(overflow)?;
    let mut bytes = per_side.checked_mul(2).ok_or_else(overflow)?;
    if let Some(qsa) = &layer.qsa_indexer {
        bytes = bytes
            .checked_add(planned_qsa_bytes(qsa, cache_len, granule)?)
            .ok_or_else(overflow)?;
    }
    Ok(bytes)
}

fn planned_kv_rounded(
    instance: &Instance,
    kv_type: DeviceKvType,
    context: usize,
    loop_passes: usize,
    specache: Option<&DeviceSpecacheOptions>,
    granule: usize,
) -> Result<usize, DeviceError> {
    if latent_loop::is_latent_loop_model(instance) {
        return latent_loop::planned_latent_loop_kv_rounded(
            instance,
            kv_type,
            context,
            loop_passes,
            granule,
        );
    }
    if mistral5::is_mistral5_model(instance) {
        return mistral5::planned_mistral5_kv_rounded(instance, kv_type, context, granule);
    }
    let overflow = || shape("kv cache", "allocation size overflows usize");
    let is_block = looped::is_block_residual_model(instance);
    let extra_ring = instance
        .tap_drafter
        .as_deref()
        .map_or(0, |m| m.config.block_size);
    let mut total = 0usize;
    for (index, layer) in instance.layers.iter().enumerate() {
        // A sharing consumer reads its source's cache and allocates nothing.
        if layer.is_recurrent || layer.shared_kv_source.is_some() {
            continue;
        }
        let stride = layer.kv_stride();
        if stride == 0 {
            continue;
        }
        let bytes = if let Some(sc_opts) = specache
            && layer_uses_specache(layer, specache)
        {
            let qsa_sel = layer
                .qsa_indexer
                .as_ref()
                .map(|qsa| qsa_max_selected(qsa.budget, qsa.compress_ratio));
            let mut b =
                planned_specache_layer_bytes(kv_type, stride, context, sc_opts, qsa_sel, granule)?;
            if let Some(qsa) = &layer.qsa_indexer {
                b = b
                    .checked_add(planned_qsa_bytes(qsa, context, granule)?)
                    .ok_or_else(overflow)?;
            }
            b
        } else {
            planned_single_layer_kv_rounded(layer, kv_type, context, is_block, extra_ring, granule)?
        };
        let visits = looped::layer_visit_count(instance, index, loop_passes);
        total = bytes
            .checked_mul(visits)
            .and_then(|v| total.checked_add(v))
            .ok_or_else(overflow)?;
    }
    if let Some(sc_opts) = specache {
        let sc_dims =
            SpecacheModelDims::from_instance(instance, specache).with_consumers(instance, specache);
        let shared = planned_specache_shared_bytes(&sc_dims, kv_type, context, sc_opts, granule)?;
        total = total.checked_add(shared).ok_or_else(overflow)?;
    }
    if let Some(mtp_w) = instance.tap_drafter.as_deref() {
        let mtp_kv = mtp::planned_mtp_kv_rounded(mtp_w, context, granule)?;
        total = total.checked_add(mtp_kv).ok_or_else(overflow)?;
    }
    if let Some(nextn) = instance.nextn_mtp.as_deref() {
        let nextn_kv =
            planned_single_layer_kv_rounded(&nextn.layer, kv_type, context, false, 0, granule)?;
        total = total.checked_add(nextn_kv).ok_or_else(overflow)?;
    }
    Ok(total)
}

pub(super) fn layer_aux_byte_len(layer: &DeviceLayer) -> usize {
    let mut total = match &layer.residual {
        DeviceResidual::Single {
            attn_norm,
            ffn_norm,
        } => attn_norm.byte_len() + ffn_norm.byte_len(),
        DeviceResidual::Streams { attn, ffn } => attn.aux_byte_len() + ffn.aux_byte_len(),
    } + layer
        .ngram_embed
        .as_ref()
        .map_or(0, |ngram| ngram.aux_byte_len())
        + layer
            .post_attn_norm
            .as_ref()
            .map_or(0, DeviceBuffer::byte_len)
        + layer
            .post_ffn_norm
            .as_ref()
            .map_or(0, DeviceBuffer::byte_len)
        + layer.ple.as_ref().map_or(0, |ple| ple.post_norm.byte_len())
        + layer
            .block
            .as_deref()
            .map_or(0, looped::DeviceBlockLayer::aux_byte_len);
    match &layer.ffn {
        DeviceFfn::DeviceRouted(routed) => total += routed.aux_byte_len(),
        DeviceFfn::HostRouted(host) => total += host.aux_byte_len(),
        DeviceFfn::Dense(_) | DeviceFfn::HostDense(_) => {}
    }
    if let Some(conv) = &layer.short_conv {
        total += conv.kernel.byte_len() + conv.state.byte_len();
    }
    if let Some(dn) = &layer.delta_net {
        total += dn.conv_kernel.byte_len()
            + dn.conv_state.byte_len()
            + dn.norm.byte_len()
            + dn.a_log.byte_len()
            + dn.dt_bias.byte_len()
            + dn.recurrent_state.byte_len();
    }
    if let Some(ml) = &layer.mamba {
        total += ml.conv_kernel.byte_len()
            + ml.conv_bias.as_ref().map_or(0, DeviceBuffer::byte_len)
            + ml.a_log.byte_len()
            + ml.d.byte_len()
            + ml.dt_bias.byte_len()
            + ml.norm.as_ref().map_or(0, DeviceBuffer::byte_len)
            + ml.conv_state.byte_len()
            + ml.ssm_state.byte_len();
    }
    if let Some(attention) = &layer.attention {
        total += attention.q_norm.as_ref().map_or(0, DeviceBuffer::byte_len)
            + attention.k_norm.as_ref().map_or(0, DeviceBuffer::byte_len)
            + attention
                .qsa_indexer
                .as_ref()
                .map_or(0, |qsa| qsa.q_norm.byte_len() + qsa.k_norm.byte_len())
            + attention.q_bias.as_ref().map_or(0, DeviceBuffer::byte_len)
            + attention.k_bias.as_ref().map_or(0, DeviceBuffer::byte_len)
            + attention.v_bias.as_ref().map_or(0, DeviceBuffer::byte_len)
            + attention.rope_inv_freq.byte_len();
    }
    total
}

/// What the upload path actually allocated for [`planned_aux_bytes`]'s part of
/// the residency report.
pub(super) fn actual_aux_bytes(
    head_input: &DeviceHeadInput,
    per_layer: Option<&DevicePerLayerInputs>,
    mrope_axis_map: Option<&DeviceBuffer>,
    extra_aux: usize,
    layers: &[DeviceLayer],
    v_ones: &HashMap<usize, Rc<DeviceBuffer>>,
) -> usize {
    let mut total = head_input.aux_byte_len();
    if let Some(per_layer) = per_layer {
        total += per_layer.projection_norm.byte_len();
    }
    if let Some(axis_map) = mrope_axis_map {
        total += axis_map.byte_len();
    }
    total += extra_aux;
    for layer in layers {
        total += layer_aux_byte_len(layer);
    }
    // The all-ones V norm vector is shared per head dimension.
    total += v_ones
        .values()
        .map(|buffer| buffer.byte_len())
        .sum::<usize>();
    total
}
