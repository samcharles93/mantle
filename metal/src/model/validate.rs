//! Validates that a loaded `Instance` lies within the Metal runtime's supported subset.

use mantle_engine::MAX_TOP_K;
use mantle_engine::runtime::{Instance, Layer, MoEExperts, MoELayer, StackedMat, Weight};
use mcf::DType;

use crate::error::MetalError;
use crate::model::options::MetalKvType;

fn unsupported(msg: impl Into<String>) -> MetalError {
    MetalError::Unsupported(msg.into())
}

pub fn validate_weight_dtype(w: &Weight) -> Result<(), MetalError> {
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
    _kv_type: MetalKvType,
) -> Result<(), MetalError> {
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
    if cfg.loop_passes_max > 1 || cfg.loop_layer_start != cfg.loop_layer_end {
        return Err(unsupported("looped decoder"));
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
    Ok(())
}

fn validate_moe(block: &MoELayer, idx: usize, hidden: usize) -> Result<(), MetalError> {
    let experts = block.experts.len();
    if experts == 0 || block.top_k == 0 || block.top_k > experts || block.top_k > MAX_TOP_K {
        return Err(unsupported(format!(
            "layer {idx}: top_k {} over {experts} experts (max {MAX_TOP_K})",
            block.top_k
        )));
    }
    validate_weight_dtype(&block.router)?;
    if block.router.rows() != experts || block.router.cols() != hidden {
        return Err(unsupported(format!("layer {idx}: router shape mismatch")));
    }
    if let Some(shared) = &block.shared {
        for w in [&shared.gate, &shared.up, &shared.down] {
            validate_weight_dtype(w)?;
        }
        if let Some(w) = &shared.output_gate {
            validate_weight_dtype(w)?;
        }
    }
    match &block.experts {
        MoEExperts::Separate(list) => {
            for e in list {
                for w in [&e.gate, &e.up, &e.down] {
                    validate_weight_dtype(w)?;
                }
            }
        }
        MoEExperts::Stacked(stacked) => {
            for (name, m) in [
                (&stacked.gate_up_name, &stacked.gate_up),
                (&stacked.down_name, &stacked.down),
            ] {
                if matches!(m, StackedMat::Native(_)) {
                    return Err(unsupported(format!(
                        "{name}: native {} expert blocks",
                        m.dtype()
                    )));
                }
            }
        }
    }
    Ok(())
}

fn validate_layer(layer: &Layer, idx: usize, hidden: usize) -> Result<(), MetalError> {
    if let Some(block) = &layer.moe {
        validate_moe(block, idx, hidden)?;
    }
    if !layer.is_recurrent && layer.mamba.is_none() && layer.head_dim > 256 {
        return Err(unsupported(format!(
            "layer {idx}: head_dim {} exceeds Metal decode register cap 256",
            layer.head_dim
        )));
    }
    Ok(())
}
