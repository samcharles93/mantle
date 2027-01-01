//! Refuses instances outside the device subset before anything is uploaded.

use super::*;

/// The head geometry of a layer that runs attention; `None` for a recurrent
/// (short-conv) layer.
pub(super) fn attention_shape(layer: &Layer) -> Option<(usize, usize)> {
    if layer.is_recurrent || layer.head_kv == 0 || layer.head_dim == 0 {
        None
    } else {
        Some((layer.head_dim, layer.head_kv))
    }
}

pub(super) fn dense_ffn_weights(
    layer: &Layer,
    index: usize,
) -> Result<(&Weight, &Weight, &Weight), DeviceError> {
    let up = layer
        .ffn_up
        .as_ref()
        .ok_or_else(|| unsupported(format!("layer {index}: missing dense FFN up weight")))?;
    let gate = layer
        .ffn_gate
        .as_ref()
        .ok_or_else(|| unsupported(format!("layer {index}: missing dense FFN gate weight")))?;
    let down = layer
        .ffn_down
        .as_ref()
        .ok_or_else(|| unsupported(format!("layer {index}: missing dense FFN down weight")))?;
    Ok((up, gate, down))
}

/// The layer whose KV cache this layer reads.
///
/// The engine stores the sharing source as an `Option`, so a missing source
/// means the layer owns its cache.
pub(super) fn kv_owner(instance: &Instance, index: usize) -> usize {
    instance.layers[index].shared_kv_source.unwrap_or(index)
}

/// KV heads this layer's attention reads, from the source layer when shared.
pub(super) fn layer_kv_heads(instance: &Instance, index: usize) -> usize {
    let layer = &instance.layers[index];
    layer
        .shared_kv_source
        .and_then(|source| instance.layers.get(source))
        .map_or(layer.head_kv, |owner| owner.head_kv)
}

pub(super) fn layer_head_count(instance: &Instance, layer: &Layer) -> usize {
    if layer.head_count > 0 {
        layer.head_count
    } else {
        instance.head_count
    }
}

/// Reject anything the device path does not execute, before any allocation.
#[cfg(test)]
pub(super) fn validate_supported(
    instance: &Instance,
    kv_type: DeviceKvType,
    placement: MoePlacement,
    loop_passes: usize,
) -> Result<(), DeviceError> {
    validate_supported_with(instance, kv_type, placement, loop_passes, None)
}

/// Reject anything the device path does not execute, before any allocation.
pub(super) fn validate_supported_with(
    instance: &Instance,
    kv_type: DeviceKvType,
    placement: MoePlacement,
    loop_passes: usize,
    specache: Option<&DeviceSpecacheOptions>,
) -> Result<(), DeviceError> {
    if latent_loop::is_latent_loop_model(instance) {
        return latent_loop::validate_latent_loop(instance, kv_type, loop_passes, specache);
    }
    if mistral5::is_mistral5_model(instance) {
        return mistral5::validate_mistral5(instance, kv_type, placement, specache);
    }
    let config = &instance.config;
    let is_block = looped::is_block_residual_model(instance);
    if let Some(sc) = specache {
        if is_block {
            return Err(unsupported(
                "SpeCache does not support looped or block-residual models",
            ));
        }
        if sc.top_k == 0 || sc.top_k > crate::SPECACHE_MAX_TOP_K {
            return Err(unsupported(format!(
                "SpeCache top_k ({}) must be in 1..={}",
                sc.top_k,
                crate::SPECACHE_MAX_TOP_K
            )));
        }
        if sc.recent == 0 {
            return Err(unsupported("SpeCache recent window must be at least 1"));
        }
        if sc.hot_cache_slots < sc.top_k {
            return Err(unsupported(format!(
                "SpeCache hot_cache_slots ({}) must be at least top_k ({})",
                sc.hot_cache_slots, sc.top_k
            )));
        }
    }
    if is_block {
        if instance.attention_residual_output_query.is_none() {
            return Err(unsupported(
                "block-residual model has no final output residual query",
            ));
        }
        let layers = instance.layers.len();
        if config.loop_layer_start > config.loop_layer_end || config.loop_layer_end > layers {
            return Err(unsupported("invalid loop layer range"));
        }
        if loop_passes > 1 && instance.message_queries.is_none() {
            return Err(unsupported(
                "looped passes require cross-pass message queries",
            ));
        }
    } else {
        if let Some(norm) = &instance.embedding_norm
            && norm.len() != config.embedding_length
        {
            return Err(shape(
                &norm.name,
                format!(
                    "embedding norm has {} elements, want {}",
                    norm.len(),
                    config.embedding_length
                ),
            ));
        }
        if instance.attention_residual_output_query.is_some() {
            return Err(unsupported("block-attention output residual query"));
        }
        if instance.message_queries.is_some() {
            return Err(unsupported("cross-pass loop message queries"));
        }
        if config.block_residual_layers > 0 {
            return Err(unsupported("block-attention residuals"));
        }
        if config.loop_passes_max > 1 || config.loop_layer_start != config.loop_layer_end {
            return Err(unsupported("looped decoder passes"));
        }
        if config.qk_l2_clip_threshold != 0.0 {
            return Err(unsupported("query/key L2 clipping"));
        }
        if config.rel_l2_clip_threshold != 0.0 {
            return Err(unsupported("relative-bias L2 clipping"));
        }
        if config.log_scaling_alpha != 0.0 {
            return Err(unsupported("position log scaling"));
        }
        if config.d_rel > 0 {
            return Err(unsupported("relative-position attention bias"));
        }
    }
    if config.unpadded_vocab_size > config.vocab_size {
        return Err(unsupported("unpadded vocabulary exceeds vocab size"));
    }
    parse_ffn_activation(&config.hidden_act)?;
    if !instance.mu_p_scale.is_finite() {
        return Err(unsupported("non-finite mu_p scale"));
    }
    if !instance.rms_epsilon.is_finite()
        || !config.embedding_multiplier.is_finite()
        || !config.lm_head_multiplier.is_finite()
        || !config.final_logit_softcap.is_finite()
        || !config.attn_logit_softcap.is_finite()
        || !config.residual_scale.is_finite()
        || !config.attention_in_multiplier.is_finite()
        || !config.attention_out_multiplier.is_finite()
        || !config.ssm_in_multiplier.is_finite()
        || !config.ssm_out_multiplier.is_finite()
        || !config.time_step_min.is_finite()
        || !config.time_step_max.is_finite()
        || !config.time_step_floor.is_finite()
    {
        return Err(unsupported("non-finite model scaling parameter"));
    }
    let hidden = config.embedding_length;
    let n_head = instance.head_count;
    if hidden == 0 || config.vocab_size == 0 || n_head == 0 || instance.max_context == 0 {
        return Err(unsupported(
            "model dimensions and context length must be positive",
        ));
    }
    if instance.input_affine.is_some() {
        return Err(unsupported("ZAYA input affine scaling"));
    }
    let mut have_attention = false;
    for (index, layer) in instance.layers.iter().enumerate() {
        let what = |detail: &str| unsupported(format!("layer {index}: {detail}"));
        if let Some(moe) = &layer.moe
            && placement == MoePlacement::DeviceOnly
            && !supports_device_moe(moe, hidden)
        {
            return Err(what("mixture-of-experts FFN"));
        }
        if let Some(ml) = &layer.mamba {
            validate_mamba(index, ml, hidden, config.mamba_rms_norm)?;
        }
        if layer.cca.is_some()
            || layer.post_attn_residual_scale.is_some()
            || layer.post_mlp_residual_scale.is_some()
            || layer.zaya_moe.is_some()
        {
            return Err(what("ZAYA CCA/EDA-MoE block"));
        }
        if layer.parallel_moe.is_some() {
            return Err(what("Gemma 4 MoE block"));
        }
        // The rounded FFN block (BF16 activation rounding, per-layer inputs,
        // layer scale) runs the dense FFN only.
        if layer.moe.is_some()
            && (layer.round_activations_bf16
                || layer.per_layer_input.is_some()
                || layer.layer_scale != 1.0)
        {
            return Err(what("BF16-rounded FFN block with a routed FFN"));
        }
        if !is_block {
            if layer.block_residual.is_some() {
                return Err(what("block-attention residual"));
            }
            if layer.relative_bias.is_some() {
                return Err(what("relative-position attention bias"));
            }
            if layer.attn_sink.is_some() {
                return Err(what("attention sink"));
            }
            if layer.q_l2_clip.is_some() {
                return Err(what("query L2 clipping"));
            }
            if layer.key_input_norm.is_some() || layer.value_input_norm.is_some() {
                return Err(what("separate key/value input norms"));
            }
            if layer.key_conv.is_some()
                || layer.value_conv.is_some()
                || layer.post_attn_conv.is_some()
                || layer.post_ffn_conv.is_some()
            {
                return Err(what("depthwise attention/FFN convolution"));
            }
            if layer.controllers.is_some() {
                return Err(what("loop message gate controllers"));
            }
        }
        if !layer.layer_scale.is_finite() {
            return Err(what("non-finite per-layer residual scalar"));
        }
        // An empty activation means the loader did not populate it; the
        // engine's dense FFN defaults to SiLU in that case.
        parse_ffn_activation(&layer.ffn_activation)?;
        if let Some((attn_norm, ffn_norm)) = layer.single_norms()
            && (attn_norm.len() != hidden || ffn_norm.len() != hidden)
        {
            return Err(what("norm width differs from hidden size"));
        }
        for norm in [&layer.post_attn_norm, &layer.post_ffn_norm]
            .into_iter()
            .flatten()
        {
            if norm.len() != hidden {
                return Err(what("sandwich norm width differs from hidden size"));
            }
        }
        if layer.moe.is_none() {
            let (ffn_up, ffn_gate, ffn_down) = dense_ffn_weights(layer, index)?;
            let width = ffn_up.rows();
            if width == 0 {
                return Err(what("dense FFN width is zero"));
            }
            check_weight_shape(ffn_up, hidden, width, "ffn_up")?;
            check_weight_shape(ffn_gate, hidden, width, "ffn_gate")?;
            check_weight_shape(ffn_down, width, hidden, "ffn_down")?;
            require_device_weight(ffn_up, &format!("layer {index} ffn_up"))?;
            require_device_weight(ffn_gate, &format!("layer {index} ffn_gate"))?;
            require_device_weight(ffn_down, &format!("layer {index} ffn_down"))?;
        }

        if layer.is_recurrent {
            let mixers = usize::from(layer.short_conv.is_some())
                + usize::from(layer.delta_net.is_some())
                + usize::from(layer.mamba.is_some());
            if mixers > 1 {
                return Err(what("recurrent layer carries multiple recurrent mixers"));
            }
            if layer.wq.is_some()
                || layer.wk.is_some()
                || layer.wv.is_some()
                || layer.wo.is_some()
                || layer.attn_gate.is_some()
                || layer.fused_q_gate
                || layer.qsa_indexer.is_some()
            {
                return Err(what("recurrent layer also carries attention weights"));
            }
            if let Some(conv) = &layer.short_conv {
                validate_shortconv(conv, hidden, &what)?;
                require_device_weight(&conv.in_proj, &format!("layer {index} shortconv in_proj"))?;
                require_device_weight(
                    &conv.out_proj,
                    &format!("layer {index} shortconv out_proj"),
                )?;
            } else if let Some(dn) = &layer.delta_net {
                validate_delta_net(dn, hidden, index, &what)?;
            } else if layer.mamba.is_some() {
                // Already validated above via `validate_mamba`.
            } else {
                return Err(what(
                    "recurrent layer has no short-conv, DeltaNet, or Mamba weights",
                ));
            }
            continue;
        }

        // Attention layer.
        if layer.short_conv.is_some() || layer.delta_net.is_some() {
            return Err(what(
                "attention layer also carries short-conv or DeltaNet weights",
            ));
        }
        let attn_type = layer.attn_type.trim().to_ascii_lowercase();
        if !attn_type.is_empty()
            && attn_type != "full_attention"
            && attn_type != "sliding_attention"
            && attn_type != "indexed_attention"
            && attn_type != "attention"
        {
            return Err(what(&format!(
                "unsupported attention type {:?}",
                layer.attn_type
            )));
        }
        let (head_dim, _) =
            attention_shape(layer).ok_or_else(|| what("attention layer has no head shape"))?;
        // A sharing consumer reads the source's cache, so its KV geometry is
        // the source's, as in the reference's `attn_params`.
        if let Some(source) = layer.shared_kv_source {
            if source >= index {
                return Err(what("shared KV source is not an earlier layer"));
            }
            let owner = &instance.layers[source];
            if owner.shared_kv_source.is_some() {
                return Err(what("shared KV source is itself a consumer"));
            }
            if owner.head_dim != head_dim {
                return Err(what("shared KV source head dimension differs"));
            }
        }
        let layer_heads = layer_head_count(instance, layer);
        let kv_heads = layer_kv_heads(instance, index);
        let kv_stride = kv_heads * head_dim;
        if head_dim == 0 || kv_heads == 0 || !layer_heads.is_multiple_of(kv_heads) {
            return Err(what("head count is not a multiple of the KV head count"));
        }
        if is_block {
            looped::validate_block_layer(instance, index, layer, layer_heads, kv_stride)?;
        }
        if layer.kv_head_dim != 0 && layer.kv_head_dim != head_dim {
            return Err(what("KV head dimension differs from the head dimension"));
        }
        if !layer.attn_scale.is_finite() {
            return Err(what("non-finite attention scale"));
        }
        if !layer.no_rope && !head_dim.is_multiple_of(2) {
            return Err(what("head dimension is odd, so RoPE cannot rotate it"));
        }
        let (inv_freq, _) = layer.rope(instance);
        if inv_freq.len() * 2 > head_dim {
            return Err(what("RoPE table does not fit the head dimension"));
        }
        if !is_block
            && instance.layers[kv_owner(instance, index)]
                .attn_cache
                .cache_len()
                == 0
        {
            return Err(what("attention layer has no KV cache capacity"));
        }
        // The mixed-cache attention kernels index Q8 scale strips by
        // `head_dim / 32` per head and `kv_stride / 32` per row.
        if kv_type == DeviceKvType::Q8
            && (!head_dim.is_multiple_of(32) || !kv_stride.is_multiple_of(32))
        {
            return Err(what(
                "Q8 KV cache requires head_dim and kv_stride to be multiples of 32",
            ));
        }
        // Hadamard-rotated FP4 KV requires a warp-WHT power-of-two head_dim.
        if kv_type == DeviceKvType::Fp4 && !matches!(head_dim, 32 | 64 | 128 | 256 | 512) {
            return Err(what(
                "FP4 KV cache requires head_dim in {32, 64, 128, 256, 512}",
            ));
        }
        if layer_uses_specache(layer, specache)
            && (!head_dim.is_multiple_of(crate::SPECACHE_PROXY_BLOCK) || head_dim > 512)
        {
            return Err(what(&format!(
                "SpeCache requires head_dim ({head_dim}) to be a multiple of {} and <= 512",
                crate::SPECACHE_PROXY_BLOCK
            )));
        }
        have_attention = true;
        let wq = layer.wq.as_ref().ok_or_else(|| what("missing q_proj"))?;
        let wk = layer.wk.as_ref().ok_or_else(|| what("missing k_proj"))?;
        let wo = layer.wo.as_ref().ok_or_else(|| what("missing o_proj"))?;
        if let Some(wv) = &layer.wv {
            check_weight_shape(wv, hidden, kv_stride, "v_proj")?;
            require_device_weight(wv, &format!("layer {index} v_proj"))?;
        } else if !layer.value_from_key {
            return Err(what("missing v_proj"));
        }
        let want_q_rows = if layer.fused_q_gate {
            2 * layer_heads * head_dim
        } else {
            layer_heads * head_dim
        };
        if layer.fused_q_gate && layer.attn_gate.is_some() {
            return Err(what(
                "fused Q+gate and standalone attention gate are both present",
            ));
        }
        check_weight_shape(wq, hidden, want_q_rows, "q_proj")?;
        check_weight_shape(wk, hidden, kv_stride, "k_proj")?;
        check_weight_shape(wo, layer_heads * head_dim, hidden, "o_proj")?;
        for (weight, name) in [(wq, "q_proj"), (wk, "k_proj"), (wo, "o_proj")] {
            require_device_weight(weight, &format!("layer {index} {name}"))?;
        }
        if let Some(norm) = &layer.attn_q_norm
            && norm.len() != head_dim
        {
            return Err(what("Q norm width differs from head dimension"));
        }
        if let Some(norm) = &layer.attn_k_norm
            && norm.len() != head_dim
        {
            return Err(what("K norm width differs from head dimension"));
        }
        for (bias, width, name) in [
            (layer.wq_bias.as_ref(), layer_heads * head_dim, "q bias"),
            (layer.wk_bias.as_ref(), kv_stride, "k bias"),
            (layer.wv_bias.as_ref(), kv_stride, "v bias"),
        ] {
            if let Some(bias) = bias
                && bias.len() != width
            {
                return Err(what(&format!("{name} width differs from its projection")));
            }
        }
        if let Some(gate) = &layer.attn_gate {
            if gate.rows() != layer_heads && gate.rows() != layer_heads * head_dim {
                return Err(what(
                    "attention gate has neither one row per head nor one per element",
                ));
            }
            check_weight_shape(gate, hidden, gate.rows(), "attn_gate")?;
            require_device_weight(gate, &format!("layer {index} attn_gate"))?;
        }
        if let Some(qsa) = &layer.qsa_indexer {
            if layer.shared_kv_source.is_some() {
                return Err(what("shared-KV consumer layer carries QSA indexer"));
            }
            if layer.attn_window > 0 {
                return Err(what("sliding-window QSA is unsupported"));
            }
            if qsa.compress_ratio == 0 || qsa.budget < qsa.compress_ratio {
                return Err(what("QSA budget must cover compress_ratio"));
            }
            if !qsa.budget.is_multiple_of(qsa.compress_ratio) {
                return Err(what("QSA budget is not a multiple of compress_ratio"));
            }
            if qsa.heads == 0 || qsa.head_dim == 0 {
                return Err(what("QSA head count and head_dim must be positive"));
            }
            check_weight_shape(
                &qsa.qk_proj,
                hidden,
                (qsa.heads + 1) * qsa.head_dim,
                "qsa.qk_proj",
            )?;
            require_device_weight(&qsa.qk_proj, &format!("layer {index} qsa.qk_proj"))?;
            if qsa.q_norm.len() != qsa.head_dim || qsa.k_norm.len() != qsa.head_dim {
                return Err(what("QSA norm width differs from QSA head_dim"));
            }
            if qsa.tail.len() != qsa.compress_ratio * qsa.head_dim {
                return Err(what(
                    "QSA tail buffer differs from compress_ratio * head_dim",
                ));
            }
            if !inv_freq.is_empty()
                && (!qsa.head_dim.is_multiple_of(2) || inv_freq.len() * 2 > qsa.head_dim)
            {
                return Err(what("QSA head_dim does not fit RoPE table"));
            }
        }
    }
    if !have_attention {
        return Err(unsupported("model has no attention layers"));
    }
    validate_per_layer_inputs(instance)?;

    require_device_embedding(&instance.embeddings)?;
    if instance.embeddings.cols() != hidden || instance.embeddings.rows() == 0 {
        return Err(shape(
            instance.embeddings.name(),
            "embedding width differs from hidden size",
        ));
    }
    // Tokens are range-checked against the vocabulary only, and the
    // graph-captured gather reads its row from device memory unchecked.
    if instance.embeddings.rows() < config.vocab_size {
        return Err(shape(
            instance.embeddings.name(),
            format!(
                "embedding has {} rows, vocab is {}",
                instance.embeddings.rows(),
                config.vocab_size
            ),
        ));
    }
    require_device_weight(&instance.output, "output projection")?;
    check_weight_shape(
        &instance.output,
        hidden,
        instance.output.rows(),
        "output projection",
    )?;
    if instance.output.rows() != instance.config.vocab_size {
        return Err(shape(
            instance.output.name(),
            format!(
                "output has {} rows, vocab is {}",
                instance.output.rows(),
                instance.config.vocab_size
            ),
        ));
    }
    if is_block && instance.head_input.norm().is_none() {
        return Err(unsupported(
            "stream models do not support block-residual loops",
        ));
    }
    validate_streams(instance)?;
    if let Some(output_norm) = instance.head_input.norm()
        && output_norm.len() != hidden
    {
        return Err(shape(
            &output_norm.name,
            "output norm width differs from hidden size",
        ));
    }
    Ok(())
}

pub(super) fn perfect_square_side(n: usize) -> Option<usize> {
    if n == 0 {
        return None;
    }
    let side = (n as f64).sqrt() as usize;
    (side.checked_mul(side) == Some(n)).then_some(side)
}

pub(super) fn validate_vision(
    tower: &mantle_engine::vision::VisionTower,
) -> Result<(), DeviceError> {
    use mantle_engine::vision::VisionTowerInner;
    let cfg = tower.config();
    if cfg.head_dim > 128 {
        return Err(unsupported(
            "vision tower head_dim exceeds CUDA kernel limit of 128",
        ));
    }
    match tower.inner() {
        VisionTowerInner::Lfm3Vl(lfm3) => {
            if cfg.num_kv_heads == 0 || !cfg.num_heads.is_multiple_of(cfg.num_kv_heads) {
                return Err(unsupported("vision tower requires integral GQA head ratio"));
            }
            if cfg.conv_kernel_size == 0 || cfg.conv_kernel_size.is_multiple_of(2) {
                return Err(unsupported(
                    "vision tower conv_kernel_size must be positive and odd",
                ));
            }
            require_device_weight(&lfm3.patchifier, "vision_tower.patchifier")?;
            for (index, layer) in lfm3.layers.iter().enumerate() {
                if let Some(attn) = &layer.attention {
                    require_device_weight(&attn.q, &format!("vision layer {index} q_proj"))?;
                    require_device_weight(&attn.k, &format!("vision layer {index} k_proj"))?;
                    require_device_weight(&attn.v, &format!("vision layer {index} v_proj"))?;
                    require_device_weight(&attn.o, &format!("vision layer {index} out_proj"))?;
                }
                if let Some(conv) = &layer.conv {
                    require_device_weight(&conv.in_proj, &format!("vision layer {index} in_proj"))?;
                    require_device_weight(
                        &conv.out_proj,
                        &format!("vision layer {index} out_proj"),
                    )?;
                }
                require_device_weight(&layer.w1, &format!("vision layer {index} w1"))?;
                require_device_weight(&layer.w2, &format!("vision layer {index} w2"))?;
                require_device_weight(&layer.w3, &format!("vision layer {index} w3"))?;
            }
            let proj = &lfm3.projector;
            require_device_weight(&proj.linear1, "multi_modal_projector.linear_1")?;
            require_device_weight(&proj.linear2, "multi_modal_projector.linear_2")?;
        }
        VisionTowerInner::Qwen35(qwen) => {
            if cfg.head_dim == 0 || !cfg.head_dim.is_multiple_of(4) {
                return Err(unsupported(
                    "Qwen3.5 vision tower head_dim must be a positive multiple of 4",
                ));
            }
            if cfg.num_heads == 0 || cfg.num_heads != cfg.num_kv_heads {
                return Err(unsupported(
                    "Qwen3.5 vision tower requires num_heads == num_kv_heads > 0",
                ));
            }
            if perfect_square_side(cfg.num_position_embeddings).is_none() {
                return Err(unsupported(
                    "Qwen3.5 vision tower num_position_embeddings must be a positive perfect square",
                ));
            }
            require_device_weight(&qwen.patch_embed, "visual.patch_embed.proj")?;
            for (index, block) in qwen.blocks.iter().enumerate() {
                require_device_weight(&block.qkv, &format!("visual.blocks.{index}.attn.qkv"))?;
                require_device_weight(&block.proj, &format!("visual.blocks.{index}.attn.proj"))?;
                require_device_weight(
                    &block.mlp_fc1,
                    &format!("visual.blocks.{index}.mlp.linear_fc1"),
                )?;
                require_device_weight(
                    &block.mlp_fc2,
                    &format!("visual.blocks.{index}.mlp.linear_fc2"),
                )?;
            }
            require_device_weight(&qwen.merger.linear1, "visual.merger.linear_fc1")?;
            require_device_weight(&qwen.merger.linear2, "visual.merger.linear_fc2")?;
        }
        VisionTowerInner::MiniCpmo(_) => {
            return Err(unsupported(
                "MiniCPM-o vision tower is CPU-only in this build",
            ));
        }
    }
    Ok(())
}

/// The Gemma 4 per-layer input model, when the container declares one.
pub(super) fn validate_per_layer_inputs(instance: &Instance) -> Result<(), DeviceError> {
    let Some(per_layer) = &instance.per_layer_inputs else {
        for (index, layer) in instance.layers.iter().enumerate() {
            if layer.per_layer_input.is_some() {
                return Err(unsupported(format!(
                    "layer {index}: per-layer input without a per-layer model"
                )));
            }
        }
        return Ok(());
    };
    let hidden = instance.config.embedding_length;
    let width = per_layer.hidden_size;
    let count = per_layer.layer_count;
    if width == 0 || count == 0 {
        return Err(shape(
            "per-layer inputs",
            "zero per-layer width or layer count",
        ));
    }
    if count != instance.layers.len() {
        return Err(shape(
            per_layer.embeddings.name(),
            format!(
                "per-layer model covers {count} layers, the model has {}",
                instance.layers.len()
            ),
        ));
    }
    let total = per_layer.total_size();
    if per_layer.embeddings.cols() != total
        || per_layer.embeddings.rows() != instance.config.vocab_size
    {
        return Err(shape(
            per_layer.embeddings.name(),
            "per-layer embeddings are not [vocab, layers * hidden]",
        ));
    }
    if per_layer.projection.cols() != hidden || per_layer.projection.rows() != total {
        return Err(shape(
            per_layer.projection.name(),
            "per-layer projection is not [layers * hidden, hidden]",
        ));
    }
    if per_layer.projection_norm.len() != width {
        return Err(shape(
            &per_layer.projection_norm.name,
            "per-layer projection norm width differs from the per-layer width",
        ));
    }
    // Decoded a row at a time on the host, like the token embedding.
    require_device_embedding(&per_layer.embeddings)?;
    require_device_weight(&per_layer.projection, "per-layer projection")?;
    for (index, layer) in instance.layers.iter().enumerate() {
        let ple = layer.per_layer_input.as_ref().ok_or_else(|| {
            unsupported(format!(
                "layer {index}: per-layer model without a per-layer input block"
            ))
        })?;
        if ple.input_gate.cols() != hidden || ple.input_gate.rows() != width {
            return Err(shape(
                ple.input_gate.name(),
                "per-layer input gate is not [per-layer width, hidden]",
            ));
        }
        if ple.projection.cols() != width || ple.projection.rows() != hidden {
            return Err(shape(
                ple.projection.name(),
                "per-layer input projection is not [hidden, per-layer width]",
            ));
        }
        if ple.post_norm.len() != hidden {
            return Err(shape(
                &ple.post_norm.name,
                "per-layer input post norm width differs from hidden size",
            ));
        }
        require_device_weight(
            &ple.input_gate,
            &format!("layer {index} per-layer input gate"),
        )?;
        require_device_weight(&ple.projection, &format!("layer {index} per-layer input"))?;
    }
    Ok(())
}

pub(super) fn validate_shortconv(
    conv: &mantle_engine::runtime::ShortConvLayer,
    hidden: usize,
    what: &impl Fn(&str) -> DeviceError,
) -> Result<(), DeviceError> {
    if conv.kernel.cols == 0 {
        return Err(what("short-conv kernel length is zero"));
    }
    if conv.kernel.rows != hidden {
        return Err(what(
            "short-conv kernel channel count differs from hidden size",
        ));
    }
    let state_want = (conv.kernel.cols - 1)
        .checked_mul(hidden)
        .ok_or_else(|| what("short-conv state size overflows"))?;
    if conv.state.len() != state_want {
        return Err(what("short-conv state has the wrong length"));
    }
    if conv.in_proj.rows() != 3 * hidden
        || conv.in_proj.cols() != hidden
        || conv.out_proj.rows() != hidden
        || conv.out_proj.cols() != hidden
    {
        return Err(what("short-conv projection shape differs from hidden size"));
    }
    Ok(())
}

pub(super) fn validate_delta_net(
    dn: &DeltaNetLayer,
    hidden: usize,
    index: usize,
    what: &impl Fn(&str) -> DeviceError,
) -> Result<(), DeviceError> {
    if dn.num_key_heads == 0
        || dn.num_value_heads == 0
        || dn.head_key_dim == 0
        || dn.head_value_dim == 0
        || !dn.num_value_heads.is_multiple_of(dn.num_key_heads)
    {
        return Err(what("DeltaNet head configuration is invalid"));
    }
    if dn.key_dim != dn.num_key_heads * dn.head_key_dim
        || dn.value_dim != dn.num_value_heads * dn.head_value_dim
    {
        return Err(what("DeltaNet key/value dimension product mismatch"));
    }
    let conv_dim = 2 * dn.key_dim + dn.value_dim;
    if dn.conv.cols == 0
        || dn.conv.rows != conv_dim
        || dn.conv.data.len() != conv_dim * dn.conv.cols
    {
        return Err(what("DeltaNet convolution kernel shape is invalid"));
    }
    let conv_state_want = (dn.conv.cols - 1)
        .checked_mul(conv_dim)
        .ok_or_else(|| what("DeltaNet conv state size overflows"))?;
    if dn.conv_state.len() != conv_state_want {
        return Err(what("DeltaNet conv state has the wrong length"));
    }
    let rec_state_want = dn
        .num_value_heads
        .checked_mul(dn.head_key_dim)
        .and_then(|v| v.checked_mul(dn.head_value_dim))
        .ok_or_else(|| what("DeltaNet recurrent state size overflows"))?;
    if dn.recurrent_state.len() != rec_state_want {
        return Err(what("DeltaNet recurrent state has the wrong length"));
    }
    if dn.norm.len() != dn.head_value_dim
        || dn.a_log.len() != dn.num_value_heads
        || dn.dt_bias.len() != dn.num_value_heads
    {
        return Err(what("DeltaNet norm or gate vector length mismatch"));
    }
    for (weight, cols, rows, name) in [
        (&dn.qkv_proj, hidden, conv_dim, "delta_qkv_proj"),
        (&dn.z_proj, hidden, dn.value_dim, "delta_z_proj"),
        (&dn.a_proj, hidden, dn.num_value_heads, "delta_a_proj"),
        (&dn.b_proj, hidden, dn.num_value_heads, "delta_b_proj"),
        (&dn.out_proj, dn.value_dim, hidden, "delta_out_proj"),
    ] {
        check_weight_shape(weight, cols, rows, name)?;
        require_device_weight(weight, &format!("layer {index} {name}"))?;
    }
    Ok(())
}

pub(super) fn check_weight_shape(
    weight: &Weight,
    cols: usize,
    rows: usize,
    name: &str,
) -> Result<(), DeviceError> {
    if weight.cols() != cols || weight.rows() != rows {
        return Err(shape(
            weight.name(),
            format!(
                "{name} is [{}, {}], want [{rows}, {cols}]",
                weight.rows(),
                weight.cols()
            ),
        ));
    }
    Ok(())
}

/// Validate that a weight family can be made resident.
pub(super) fn require_device_weight(weight: &Weight, name: &str) -> Result<(), DeviceError> {
    match weight {
        Weight::Dense { mat, .. } | Weight::DensePacked { mat, .. } => match mat.dtype {
            ModelDType::BF16 | ModelDType::F32 => Ok(()),
            other => Err(unsupported(format!(
                "{name}: dense dtype {other} is not BF16 or F32"
            ))),
        },
        Weight::Quant {
            name: tensor,
            cache,
            mat,
        } => {
            let rows = mat.rows;
            let cols = mat.cols;
            let bpr = cache.blocks_per_row;
            let want_q = rows
                .checked_mul(bpr)
                .and_then(|v| v.checked_mul(32))
                .ok_or_else(|| quant_error(tensor, "cache size overflows"))?;
            let want_scales = rows
                .checked_mul(bpr)
                .ok_or_else(|| quant_error(tensor, "cache size overflows"))?;
            if bpr * 32 < cols {
                return Err(quant_error(tensor, "cache blocks do not cover the columns"));
            }
            if cache.q.len() < want_q || cache.scales.len() < want_scales {
                return Err(quant_error(tensor, "quant cache is the wrong length"));
            }
            Ok(())
        }
        Weight::Packed4 {
            name: tensor, mat, ..
        }
        | Weight::QuantRaw { name: tensor, mat } => match mat.dtype {
            ModelDType::K4 | ModelDType::K6 | ModelDType::Q8 => Ok(()),
            other if other.is_nq() || other.is_tq() || other.is_tc() || other.is_aq() => Ok(()),
            other => Err(unsupported(format!(
                "{tensor}: raw quantised dtype {other} is not k4, k6, q8, nq4, tq, tc or aq"
            ))),
        },
    }
}

/// The embedding may be dense or quantized; it is decoded one row at a time.
pub(super) fn require_device_embedding(weight: &Weight) -> Result<(), DeviceError> {
    match weight {
        Weight::Dense { mat, .. } | Weight::DensePacked { mat, .. } => match mat.dtype {
            ModelDType::BF16 | ModelDType::F32 => Ok(()),
            other => Err(unsupported(format!(
                "{}: embedding dtype {other} is not BF16 or F32",
                weight.name()
            ))),
        },
        Weight::Quant { .. } | Weight::Packed4 { .. } | Weight::QuantRaw { .. } => {
            // `dequantize_row` handles every block family.
            Ok(())
        }
    }
}

fn validate_mamba(
    index: usize,
    ml: &mantle_engine::runtime::MambaLayer,
    hidden: usize,
    mamba_rms_norm: bool,
) -> Result<(), DeviceError> {
    let label = |what: &str| format!("layer {index} mamba {what}");
    if ml.inner == 0 || ml.head_count == 0 || ml.head_dim == 0 || ml.d_state == 0 || ml.groups == 0
    {
        return Err(shape(&label("block"), "zero Mamba dimension"));
    }
    if ml.d_state > 1024 {
        return Err(unsupported(format!(
            "layer {index}: Mamba d_state ({}) exceeds 1024",
            ml.d_state
        )));
    }
    if ml.inner != ml.head_count.saturating_mul(ml.head_dim) {
        return Err(shape(
            &label("inner"),
            format!(
                "inner ({}) != head_count ({}) * head_dim ({})",
                ml.inner, ml.head_count, ml.head_dim
            ),
        ));
    }
    if ml.controls.norm_groups == 0 || !ml.inner.is_multiple_of(ml.controls.norm_groups) {
        return Err(shape(
            &label("norm_groups"),
            format!(
                "inner ({}) not divisible by norm_groups ({})",
                ml.inner, ml.controls.norm_groups
            ),
        ));
    }
    if !ml.head_count.is_multiple_of(ml.groups) || ml.group_size != ml.head_count / ml.groups {
        return Err(shape(
            &label("groups"),
            format!(
                "head_count ({}) incompatible with groups ({}) and group_size ({})",
                ml.head_count, ml.groups, ml.group_size
            ),
        ));
    }
    let groups_dstate = ml
        .groups
        .checked_mul(ml.d_state)
        .ok_or_else(|| shape(&label("state"), "groups * d_state overflows"))?;
    let want_conv_channels = ml
        .inner
        .checked_add(
            groups_dstate
                .checked_mul(2)
                .ok_or_else(|| shape(&label("conv"), "2 * groups * d_state overflows"))?,
        )
        .ok_or_else(|| shape(&label("conv"), "conv_channels overflows"))?;
    if ml.conv_channels != want_conv_channels {
        return Err(shape(
            &label("conv"),
            format!(
                "conv_channels ({}) != expected ({want_conv_channels})",
                ml.conv_channels
            ),
        ));
    }
    let d_in_proj = ml
        .inner
        .checked_add(ml.conv_channels)
        .and_then(|v| v.checked_add(ml.head_count))
        .ok_or_else(|| shape(&label("in_proj"), "d_in_proj overflows"))?;
    if ml.in_proj.rows() != d_in_proj || ml.in_proj.cols() != hidden {
        return Err(shape(
            &label("in_proj"),
            format!(
                "in_proj is [{}, {}], want [{d_in_proj}, {hidden}]",
                ml.in_proj.rows(),
                ml.in_proj.cols()
            ),
        ));
    }
    if ml.out_proj.rows() != hidden || ml.out_proj.cols() != ml.inner {
        return Err(shape(
            &label("out_proj"),
            format!(
                "out_proj is [{}, {}], want [{hidden}, {}]",
                ml.out_proj.rows(),
                ml.out_proj.cols(),
                ml.inner
            ),
        ));
    }
    require_device_weight(&ml.in_proj, &label("in_proj"))?;
    require_device_weight(&ml.out_proj, &label("out_proj"))?;
    if ml.conv.rows != ml.conv_channels || ml.conv.cols == 0 {
        return Err(shape(
            &label("conv"),
            format!(
                "conv kernel is [{}, {}], want [{}, >=1]",
                ml.conv.rows, ml.conv.cols, ml.conv_channels
            ),
        ));
    }
    let want_conv_state = ml
        .conv_channels
        .checked_mul(ml.conv.cols - 1)
        .ok_or_else(|| shape(&label("conv_state"), "conv_state overflows"))?;
    if ml.conv_state.len() != want_conv_state {
        return Err(shape(
            &label("conv_state"),
            format!(
                "conv_state has {} elements, want {want_conv_state}",
                ml.conv_state.len()
            ),
        ));
    }
    let want_ssm_state = ml
        .inner
        .checked_mul(ml.d_state)
        .ok_or_else(|| shape(&label("ssm_state"), "ssm_state overflows"))?;
    if ml.ssm_state.len() != want_ssm_state {
        return Err(shape(
            &label("ssm_state"),
            format!(
                "ssm_state has {} elements, want {want_ssm_state}",
                ml.ssm_state.len()
            ),
        ));
    }
    if ml.a_log.len() != ml.head_count
        || ml.d.len() != ml.head_count
        || ml.dt_bias.len() != ml.head_count
    {
        return Err(shape(
            &label("heads"),
            "A_log, D, and dt_bias must match head_count",
        ));
    }
    if let Some(bias) = &ml.conv_bias
        && bias.len() != ml.conv_channels
    {
        return Err(shape(
            &label("conv_bias"),
            format!(
                "conv_bias has {} elements, want {}",
                bias.len(),
                ml.conv_channels
            ),
        ));
    }
    if mamba_rms_norm {
        let Some(norm) = &ml.norm else {
            return Err(shape(
                &label("norm"),
                "mamba_rms_norm enabled but norm weights missing",
            ));
        };
        if norm.len() != ml.inner {
            return Err(shape(
                &label("norm"),
                format!("norm has {} elements, want {}", norm.len(), ml.inner),
            ));
        }
    }
    Ok(())
}
