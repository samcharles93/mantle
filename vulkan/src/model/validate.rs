//! Validates that a loaded `Instance` lies within the Vulkan runtime's supported subset.

use mantle_engine::MAX_TOP_K;
use mantle_engine::runtime::{Instance, Layer, MoEExperts, MoELayer, StackedMat, Weight};
use mcf::DType;

use crate::error::VulkanError;

fn unsupported(msg: impl Into<String>) -> VulkanError {
    VulkanError::Unsupported(msg.into())
}

pub fn validate_weight_dtype(w: &Weight) -> Result<(), VulkanError> {
    let dtype = w.mat().dtype;
    if matches!(
        dtype,
        DType::F32 | DType::BF16 | DType::F16 | DType::Q8 | DType::K4 | DType::Q4 | DType::K6
    ) || dtype.is_nq()
        || dtype.is_aq()
        || dtype.is_tc()
        || dtype.is_tq()
    {
        Ok(())
    } else {
        Err(unsupported(format!("{}: weight dtype {dtype}", w.name())))
    }
}

pub(super) fn validate_supported(
    instance: &Instance,
    kv_type: super::VulkanKvType,
) -> Result<super::qwen4::Plan, VulkanError> {
    let cfg = &instance.config;
    if let Some(norm) = &instance.embedding_norm
        && norm.values.len() != cfg.embedding_length
    {
        return Err(unsupported(format!(
            "embedding norm length {} != hidden size {}",
            norm.values.len(),
            cfg.embedding_length
        )));
    }
    if instance.input_affine.is_some() {
        return Err(unsupported("embedding affine scale and bias"));
    }
    if instance.attention_residual_output_query.is_some()
        || instance.message_queries.is_some()
        || cfg.block_residual_layers > 0
        || cfg.loop_passes_max > 1
        || cfg.loop_layer_start != cfg.loop_layer_end
    {
        return Err(unsupported("looped / block-residual decoder"));
    }
    super::ple::validate(instance)?;
    if instance.per_layer_inputs.is_some()
        && matches!(
            instance.head_input,
            mantle_engine::runtime::HeadInput::Streams(_)
        )
    {
        return Err(unsupported("per-layer inputs on multi-stream residuals"));
    }
    if cfg.qk_l2_clip_threshold != 0.0
        || cfg.rel_l2_clip_threshold != 0.0
        || cfg.log_scaling_alpha != 0.0
        || cfg.d_rel > 0
    {
        return Err(unsupported("L2 clip / log scaling / relative bias"));
    }
    let parallel = instance
        .layers
        .iter()
        .all(|l| l.mamba.is_some() && !l.is_recurrent);
    if !parallel && cfg.attention_in_multiplier != 0.0 && cfg.attention_in_multiplier != 1.0 {
        return Err(unsupported("attention input multiplier"));
    }
    if !parallel && cfg.attention_out_multiplier != 0.0 && cfg.attention_out_multiplier != 1.0 {
        return Err(unsupported("attention output multiplier"));
    }
    if (cfg.mamba_inner > 0
        || cfg.mamba_head_count > 0
        || cfg.mamba_d_state > 0
        || cfg.mamba_conv_channels > 0)
        && !instance.layers.iter().any(|layer| layer.mamba.is_some())
    {
        return Err(unsupported("Mamba geometry without a mixer"));
    }
    if !matches!(
        cfg.hidden_act.as_str(),
        "" | "silu" | "swish" | "gelu" | "gelu_pytorch_tanh" | "geglu"
    ) {
        return Err(unsupported(format!("hidden_act {:?}", cfg.hidden_act)));
    }
    validate_weight_dtype(&instance.embeddings)?;
    validate_weight_dtype(&instance.output)?;

    for (idx, layer) in instance.layers.iter().enumerate() {
        if let Some(m) = &layer.mamba {
            super::mamba::validate(layer, m, cfg)?;
        }
        validate_layer(layer, idx, cfg.embedding_length)?;
        if let Some(source) = layer.shared_kv_source
            && (source >= idx
                || instance.layers[source].is_recurrent
                || instance.layers[source].shared_kv_source.is_some()
                || instance.layers[source].head_dim != layer.head_dim
                || instance.layers[source].head_kv != layer.head_kv)
        {
            return Err(unsupported(format!(
                "layer {idx}: invalid shared KV source"
            )));
        }
    }

    super::qwen4::Plan::new(instance, kv_type)
}

fn validate_moe(
    block: &MoELayer,
    layer: &Layer,
    idx: usize,
    hidden: usize,
) -> Result<(), VulkanError> {
    if layer.round_activations_bf16 {
        return Err(unsupported(format!(
            "layer {idx}: routed block with BF16-rounded activations"
        )));
    }
    let experts = block.experts.len();
    if experts == 0 || block.top_k == 0 || block.top_k > experts || block.top_k > MAX_TOP_K {
        return Err(unsupported(format!(
            "layer {idx}: top_k {} over {experts} experts (selector holds {MAX_TOP_K})",
            block.top_k
        )));
    }
    let invalid = || {
        unsupported(format!(
            "layer {idx}: incompatible router or expert dimensions"
        ))
    };
    if block.router.rows() != experts
        || block.router.cols() != hidden
        || !(block.expert_bias.values.is_empty() || block.expert_bias.values.len() == experts)
        || experts > u32::MAX as usize / super::PREFILL_CHUNK
    {
        return Err(invalid());
    }
    let valid_width =
        |width: usize| width > 0 && width <= u32::MAX as usize / (2 * super::PREFILL_CHUNK);
    let validate_split = |gate: &Weight, up: &Weight, down: &Weight| {
        if !valid_width(up.rows())
            || gate.rows() != up.rows()
            || gate.cols() != hidden
            || up.cols() != hidden
            || down.rows() != hidden
            || down.cols() != up.rows()
        {
            return Err(invalid());
        }
        for w in [gate, up, down] {
            validate_weight_dtype(w)?;
        }
        Ok(())
    };
    validate_weight_dtype(&block.router)?;
    if let Some(shared) = &block.shared {
        validate_split(&shared.gate, &shared.up, &shared.down)?;
        if shared.intermediate != shared.up.rows() {
            return Err(invalid());
        }
        if let Some(w) = &shared.output_gate {
            if w.rows() != 1 || w.cols() != hidden {
                return Err(invalid());
            }
            validate_weight_dtype(w)?;
        }
    }
    match &block.experts {
        MoEExperts::Separate(list) => {
            for e in list {
                validate_split(&e.gate, &e.up, &e.down)?;
            }
        }
        MoEExperts::Stacked(stacked) => {
            if !valid_width(stacked.intermediate)
                || experts.checked_mul(2 * stacked.intermediate) != Some(stacked.gate_up.rows())
                || experts.checked_mul(hidden) != Some(stacked.down.rows())
            {
                return Err(invalid());
            }
            for (name, m, cols) in [
                (&stacked.gate_up_name, &stacked.gate_up, hidden),
                (&stacked.down_name, &stacked.down, stacked.intermediate),
            ] {
                let dtype = m.dtype();
                let supported = match m {
                    StackedMat::Native(_) => {
                        return Err(unsupported(format!("{name}: native {dtype} expert blocks")));
                    }
                    StackedMat::Dense(_) => matches!(dtype, DType::F32 | DType::BF16 | DType::F16),
                    StackedMat::Quant(_) => {
                        matches!(dtype, DType::Q8 | DType::K4)
                            || dtype.is_aq()
                            || dtype.is_nq()
                            || dtype.is_tq()
                            || dtype.is_tc()
                    }
                };
                if !supported {
                    return Err(unsupported(format!("{name}: stacked dtype {dtype}")));
                }
                if cols == 0 || m.cols() != cols {
                    return Err(VulkanError::Shape {
                        tensor: name.clone(),
                        message: format!("{} stacked columns, expected {cols}", m.cols()),
                    });
                }
            }
        }
    }
    Ok(())
}

fn validate_layer(layer: &Layer, idx: usize, hidden: usize) -> Result<(), VulkanError> {
    if layer.zaya_moe.is_some() {
        return Err(unsupported(format!("layer {idx}: ZAYA EDA-routed MoE")));
    }
    if layer.parallel_moe.is_some() {
        return Err(unsupported(format!("layer {idx}: parallel MoE block")));
    }
    if let Some(block) = &layer.moe {
        validate_moe(block, layer, idx, hidden)?;
    }
    if (layer.round_activations_bf16 || layer.per_layer_input.is_some())
        && (layer.single_sublayer
            || !layer.layer_scale.is_finite()
            || !matches!(
                layer.ffn_activation.as_str(),
                "" | "silu" | "swish" | "gelu" | "gelu_pytorch_tanh"
            ))
    {
        return Err(unsupported(format!("layer {idx}: unsupported rounded FFN")));
    }
    if layer.cca.is_some()
        || layer.relative_bias.is_some()
        || layer.attn_sink.is_some()
        || layer.controllers.is_some()
        || layer.block_residual.is_some()
        || layer.key_conv.is_some()
        || layer.value_conv.is_some()
        || layer.post_attn_conv.is_some()
        || layer.post_ffn_conv.is_some()
        || layer.llama4_query_scale.is_some()
        || layer.post_attn_residual_scale.is_some()
        || layer.post_mlp_residual_scale.is_some()
        || layer.q_l2_clip.is_some()
        || layer.key_input_norm.is_some()
        || layer.value_input_norm.is_some()
    {
        return Err(unsupported(format!(
            "layer {idx}: unsupported hybrid/auxiliary block"
        )));
    }
    if layer.is_recurrent {
        if layer.apply_v_norm {
            return Err(unsupported(format!(
                "layer {idx}: value norm without attention"
            )));
        }
        if let Some(ref sc) = layer.short_conv {
            validate_weight_dtype(&sc.in_proj)?;
            validate_weight_dtype(&sc.out_proj)?;
        } else if let Some(ref dn) = layer.delta_net {
            if dn.head_key_dim > 256 || dn.head_value_dim > 256 {
                return Err(unsupported(format!(
                    "layer {idx}: delta_net head dims ({}, {}) > 256",
                    dn.head_key_dim, dn.head_value_dim
                )));
            }
            validate_weight_dtype(&dn.qkv_proj)?;
            validate_weight_dtype(&dn.a_proj)?;
            validate_weight_dtype(&dn.b_proj)?;
            validate_weight_dtype(&dn.z_proj)?;
            validate_weight_dtype(&dn.out_proj)?;
        } else if layer.mamba.is_none() {
            return Err(unsupported(format!("layer {idx}: unknown recurrent block")));
        }
    } else {
        if layer.head_dim > 512 {
            return Err(unsupported(format!(
                "layer {idx}: head_dim {} > 512",
                layer.head_dim
            )));
        }
        if layer.head_dim == 0 || layer.head_kv == 0 || !layer.head_dim.is_multiple_of(2) {
            return Err(unsupported(format!(
                "layer {idx}: invalid KV head geometry"
            )));
        }

        let wq = layer
            .wq
            .as_ref()
            .ok_or_else(|| unsupported(format!("layer {idx}: missing wq")))?;
        let wk = layer
            .wk
            .as_ref()
            .ok_or_else(|| unsupported(format!("layer {idx}: missing wk")))?;
        let wo = layer
            .wo
            .as_ref()
            .ok_or_else(|| unsupported(format!("layer {idx}: missing wo")))?;
        validate_weight_dtype(wq)?;
        validate_weight_dtype(wk)?;
        if layer.apply_v_norm {
            let stride = layer
                .head_kv
                .checked_mul(layer.head_dim)
                .ok_or_else(|| unsupported(format!("layer {idx}: KV size overflow")))?;
            if wk.rows() != stride
                || layer.wv.as_ref().is_some_and(|w| w.rows() != stride)
                || layer.wv_bias.as_ref().is_some_and(|v| v.len() != stride)
                || layer.wk_bias.as_ref().is_some_and(|v| v.len() != stride)
            {
                return Err(unsupported(format!(
                    "layer {idx}: invalid KV projection width"
                )));
            }
        }
        if let Some(wv) = &layer.wv {
            validate_weight_dtype(wv)?;
        } else if !layer.value_from_key {
            return Err(unsupported(format!(
                "layer {idx}: missing wv without value_from_key"
            )));
        }
        validate_weight_dtype(wo)?;
        if let Some(ag) = &layer.attn_gate {
            validate_weight_dtype(ag)?;
        }
    }

    if layer.moe.is_some() {
        return Ok(());
    }
    let up = layer
        .ffn_up
        .as_ref()
        .ok_or_else(|| unsupported(format!("layer {idx}: missing ffn_up")))?;
    let gate = layer
        .ffn_gate
        .as_ref()
        .ok_or_else(|| unsupported(format!("layer {idx}: missing ffn_gate")))?;
    let down = layer
        .ffn_down
        .as_ref()
        .ok_or_else(|| unsupported(format!("layer {idx}: missing ffn_down")))?;
    validate_weight_dtype(up)?;
    validate_weight_dtype(gate)?;
    validate_weight_dtype(down)?;

    Ok(())
}
