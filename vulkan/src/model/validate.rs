//! Validates that a loaded `Instance` lies within the Vulkan runtime's supported subset.

use mantle_engine::runtime::{HeadInput, Instance, Layer, Residual, Weight};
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

pub fn validate_supported(instance: &Instance) -> Result<(), VulkanError> {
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
    if instance.per_layer_inputs.is_some() {
        return Err(unsupported("per-layer input (PLE) tables"));
    }
    if cfg.qk_l2_clip_threshold != 0.0
        || cfg.rel_l2_clip_threshold != 0.0
        || cfg.log_scaling_alpha != 0.0
        || cfg.d_rel > 0
    {
        return Err(unsupported("L2 clip / log scaling / relative bias"));
    }
    if cfg.attention_in_multiplier != 0.0 && cfg.attention_in_multiplier != 1.0 {
        return Err(unsupported("attention input multiplier"));
    }
    if cfg.attention_out_multiplier != 0.0 && cfg.attention_out_multiplier != 1.0 {
        return Err(unsupported("attention output multiplier"));
    }
    if cfg.mamba_inner > 0
        || cfg.mamba_head_count > 0
        || cfg.mamba_d_state > 0
        || cfg.mamba_conv_channels > 0
    {
        return Err(unsupported("Mamba state-space layers"));
    }
    if !matches!(
        cfg.hidden_act.as_str(),
        "" | "silu" | "swish" | "gelu" | "gelu_pytorch_tanh" | "geglu"
    ) {
        return Err(unsupported(format!("hidden_act {:?}", cfg.hidden_act)));
    }
    if !matches!(instance.head_input, HeadInput::Norm(_)) {
        return Err(unsupported("multi-stream head input"));
    }

    validate_weight_dtype(&instance.embeddings)?;
    validate_weight_dtype(&instance.output)?;

    for (idx, layer) in instance.layers.iter().enumerate() {
        validate_layer(layer, idx)?;
    }

    Ok(())
}

fn validate_layer(layer: &Layer, idx: usize) -> Result<(), VulkanError> {
    if !matches!(layer.residual, Residual::Single { .. }) {
        return Err(unsupported(format!("layer {idx}: multi-stream residual")));
    }
    if layer.moe.is_some() || layer.zaya_moe.is_some() || layer.parallel_moe.is_some() {
        return Err(unsupported(format!("layer {idx}: mixture-of-experts FFN")));
    }
    if layer.mamba.is_some()
        || layer.cca.is_some()
        || layer.ngram_embed.is_some()
        || layer.qsa_indexer.is_some()
        || layer.per_layer_input.is_some()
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
        } else {
            return Err(unsupported(format!("layer {idx}: unknown recurrent block")));
        }
    } else {
        if layer.head_dim > 512 {
            return Err(unsupported(format!(
                "layer {idx}: head_dim {} > 512",
                layer.head_dim
            )));
        }
        if layer.apply_v_norm {
            return Err(unsupported(format!("layer {idx}: value norm")));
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
        if let Some(wv) = &layer.wv {
            validate_weight_dtype(wv)?;
        }
        validate_weight_dtype(wo)?;
        if let Some(ag) = &layer.attn_gate {
            validate_weight_dtype(ag)?;
        }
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
