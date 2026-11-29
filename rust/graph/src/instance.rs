//! The subset of `core.Config` / `core.Instance` read by the graph builders,
//! and the derivation from an [`HfConfig`] that mirrors the relevant part of
//! `internal/backend/simd`'s loader.
//!
//! The Go loader also loads every weight tensor. This crate only needs the
//! shape fields the builders read, so `derive_instance` performs the same
//! config/layer arithmetic without touching tensor data. Fields the loader
//! would infer from tensor shapes (missing head count, vocab size, FFN length)
//! return [`GraphError::MissingConfigField`] instead of reading the container.

use crate::detect::ArchSpec;
use crate::error::GraphError;
use crate::hf_config::{HfConfig, load_hf_config_bytes};
use crate::rope::{
    RopeScaling, layer_rope_for_config, layer_zero_tail_rope_for_config, rope_scaling_for_config,
    rotary_dim_for_config,
};

/// `core.Config`, restricted to fields the graph layer and its fixture
/// description read.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct Config {
    pub block_count: usize,
    pub embedding_length: i64,
    pub ffn_length: i64,
    pub head_count: i64,
    pub head_dim: i64,
    pub rotary_dim: i64,
    pub rms_epsilon: f64,
    pub rope_freq_base: f64,
    pub rope_freq_base_local: f64,
    pub rope_scaling: Option<RopeScaling>,
    pub context_length: i64,
    pub vocab_size: i64,
    pub num_dense_layers: i64,
    pub moe_intermediate_size: i64,
    pub num_experts: i64,
    pub num_experts_per_tok: i64,
    pub num_shared_experts: i64,
    pub route_scale: f64,
    pub sliding_window: i64,
    pub layer_types: Vec<String>,
    pub attn_logit_softcap: f32,
    pub final_logit_softcap: f32,
    pub attention_bias: bool,
    pub hidden_act: String,
}

/// `core.ModelConfig` wrapper.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct ModelConfig {
    pub arch: String,
    pub config: Config,
}

/// One `core.Layer`, restricted to the graph-relevant fields.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct Layer {
    pub is_recurrent: bool,
    pub head_kv: i64,
    pub head_dim: i64,
    pub attn_window: i64,
    pub attn_scale: f32,
    pub rope_inv_freq: Vec<f64>,
    pub ffn_activation: String,
    /// The Go loader sets `Layer.DeltaNet` only for recurrent architectures
    /// that expose delta-net tensor names; the graph checks for non-nil.
    pub has_delta_net: bool,
    /// The Go loader sets `Layer.MoE` only for `afmoe` layers past the dense
    /// prefix; the qwen3 builder checks for non-nil.
    pub has_moe: bool,
}

/// The graph-relevant part of `core.Instance`.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct Instance {
    pub config: ModelConfig,
    pub layers: Vec<Layer>,
    pub max_kv_stride: i64,
}

/// Per-layer load configuration (`simd.layerLoadConfig`).
#[derive(Clone, Debug, Default, PartialEq)]
struct LayerLoadConfig {
    attn_type: String,
    attn_window: i64,
    head_kv: i64,
    head_dim: i64,
    attn_scale: f32,
    rope_inv_freq: Vec<f64>,
}

/// Parses a config blob and derives the graph-relevant instance.
pub fn load_instance(raw_config_json: &[u8]) -> Result<(ArchSpec, Instance), GraphError> {
    let cfg = load_hf_config_bytes(raw_config_json)?;
    let spec = crate::detect::detect_arch(&cfg)?;
    let instance = derive_instance(&cfg, &spec)?;
    Ok((spec, instance))
}

/// Mirrors `blockCountForConfig`.
fn block_count_for_config(cfg: &HfConfig, spec: &ArchSpec) -> Result<usize, GraphError> {
    if spec.use_layer_types && !cfg.layer_types.is_empty() {
        return Ok(cfg.layer_types.len());
    }
    if cfg.num_hidden_layers > 0 {
        return Ok(cfg.num_hidden_layers as usize);
    }
    if !cfg.feed_forward_length.is_empty() {
        return Ok(cfg.feed_forward_length.len());
    }
    if !cfg.layer_types.is_empty() {
        return Ok(cfg.layer_types.len());
    }
    Err(GraphError::MissingConfigField(
        "num_hidden_layers/layer_types (layer count)",
    ))
}

/// Mirrors `rmsEpsilonForConfig`.
pub fn rms_epsilon_for_config(cfg: &HfConfig) -> f64 {
    if cfg.rms_norm_eps != 0.0 {
        return cfg.rms_norm_eps;
    }
    if cfg.layer_norm_eps != 0.0 {
        return cfg.layer_norm_eps;
    }
    cfg.norm_eps
}

/// Mirrors `deriveLayerTypes`.
fn derive_layer_types(cfg: &HfConfig, block_count: usize) -> Vec<String> {
    if cfg.layer_types.len() == block_count {
        return cfg.layer_types.clone();
    }
    if cfg.sliding_window_pattern.pattern.len() == block_count && cfg.sliding_window > 0 {
        return cfg
            .sliding_window_pattern
            .pattern
            .iter()
            .map(|&sliding| {
                if sliding {
                    "sliding_attention".to_owned()
                } else {
                    "full_attention".to_owned()
                }
            })
            .collect();
    }
    if cfg.global_attn_every_n_layers > 0 && cfg.sliding_window > 0 {
        let mut out = Vec::with_capacity(block_count);
        for i in 0..block_count {
            if ((i + 1) as i64) % cfg.global_attn_every_n_layers == 0 {
                out.push("full_attention".to_owned());
            } else {
                out.push("sliding_attention".to_owned());
            }
        }
        return out;
    }
    Vec::new()
}

/// Mirrors `isNonAttentionLayerType`.
fn is_non_attention_layer_type(layer_type: &str) -> bool {
    match layer_type.trim().to_lowercase().as_str() {
        "" | "attention" | "full_attention" | "sliding_attention" => false,
        "linear_attention" | "conv" => true,
        other => other.contains("linear") || other.contains("conv"),
    }
}

/// Mirrors `usesGemmaAttentionFeatures`.
fn uses_gemma_attention_features(spec: &ArchSpec) -> bool {
    matches!(spec.name.as_str(), "gemma4" | "gemma3n_text")
}

fn apply_gemma_attention_config(
    lc: &mut LayerLoadConfig,
    cfg: &HfConfig,
    spec: &ArchSpec,
) -> Result<(), GraphError> {
    if !uses_gemma_attention_features(spec) {
        return Ok(());
    }
    lc.attn_scale = 1.0;
    if spec.name == "gemma4" && lc.attn_type == "full_attention" && cfg.global_head_dim > 0 {
        lc.head_dim = cfg.global_head_dim;
    }
    if spec.name == "gemma4"
        && lc.attn_type == "full_attention"
        && cfg.attention_k_eq_v
        && cfg.num_global_key_value_heads > 0
    {
        lc.head_kv = cfg.num_global_key_value_heads;
    }
    let (inv_freq, _attn_scale) = layer_rope_for_config(cfg, &lc.attn_type, lc.head_dim)
        .map_err(GraphError::InvalidConfig)?;
    lc.rope_inv_freq = inv_freq;
    Ok(())
}

fn apply_gemma_shared_kv_config(
    out: &mut [LayerLoadConfig],
    layer_types: &[String],
    cfg: &HfConfig,
    spec: &ArchSpec,
) -> Result<(), GraphError> {
    if !uses_gemma_attention_features(spec)
        || cfg.num_kv_shared_layers <= 0
        || layer_types.len() != out.len()
    {
        return Ok(());
    }

    let first_shared = out.len() as i64 - cfg.num_kv_shared_layers;
    if first_shared <= 0 {
        return Ok(());
    }
    let first_shared = first_shared as usize;
    let prev_layers = &layer_types[..first_shared];

    for (i, layer_type) in layer_types.iter().enumerate().skip(first_shared) {
        let mut source = None;
        for j in (0..first_shared).rev() {
            if &prev_layers[j] == layer_type {
                source = Some(j);
                break;
            }
        }
        if source.is_none() {
            return Err(GraphError::InvalidConfig(format!(
                "layer {i}: no shared kv source for type {layer_type:?}"
            )));
        }
    }
    Ok(())
}

/// Mirrors `buildLayerLoadConfigs` for the fields the graph reads.
fn build_layer_load_configs(
    cfg: &HfConfig,
    spec: &ArchSpec,
    block_count: usize,
    default_head_dim: i64,
) -> Result<(Vec<LayerLoadConfig>, Vec<String>), GraphError> {
    let layer_types = derive_layer_types(cfg, block_count);
    if cfg.num_attention_heads <= 0 {
        return Err(GraphError::MissingConfigField("num_attention_heads"));
    }
    let head_count = cfg.num_attention_heads;
    let default_kv_heads = if cfg.num_key_value_heads > 0 {
        cfg.num_key_value_heads
    } else {
        head_count
    };

    let mut out = Vec::with_capacity(block_count);
    for i in 0..block_count {
        let mut lc = LayerLoadConfig {
            attn_type: "full_attention".to_owned(),
            head_kv: default_kv_heads,
            head_dim: default_head_dim,
            attn_scale: (1.0 / (default_head_dim as f64).sqrt()) as f32,
            ..LayerLoadConfig::default()
        };
        if layer_types.len() == block_count && !layer_types[i].is_empty() {
            lc.attn_type = layer_types[i].clone();
        }
        if lc.attn_type == "sliding_attention" && cfg.sliding_window > 0 {
            lc.attn_window = cfg.sliding_window;
        }
        if cfg.attention_multiplier != 0.0 {
            lc.attn_scale = cfg.attention_multiplier as f32;
        }
        if spec.use_layer_types && is_non_attention_layer_type(&lc.attn_type) {
            lc.head_kv = 0;
            lc.attn_scale = 0.0;
            out.push(lc);
            continue;
        }
        apply_gemma_attention_config(&mut lc, cfg, spec)?;
        if spec.zero_tail_partial_rope {
            let (inv_freq, _attn_scale) =
                layer_zero_tail_rope_for_config(cfg, &lc.attn_type, lc.head_dim)
                    .map_err(GraphError::InvalidConfig)?;
            lc.rope_inv_freq = inv_freq;
        }
        out.push(lc);
    }
    apply_gemma_shared_kv_config(&mut out, &layer_types, cfg, spec)?;
    Ok((out, layer_types))
}

/// Derives the graph-relevant instance fields from a parsed config.
pub fn derive_instance(cfg: &HfConfig, spec: &ArchSpec) -> Result<Instance, GraphError> {
    let block_count = block_count_for_config(cfg, spec)?;

    let head_count = cfg.num_attention_heads;
    if head_count <= 0 {
        return Err(GraphError::MissingConfigField(
            "num_attention_heads (tensor-shape inference unavailable)",
        ));
    }
    if cfg.hidden_size <= 0 {
        return Err(GraphError::MissingConfigField("hidden_size"));
    }
    if cfg.max_position_embeddings <= 0 {
        return Err(GraphError::MissingConfigField("max_position_embeddings"));
    }
    if cfg.vocab_size <= 0 {
        return Err(GraphError::MissingConfigField(
            "vocab_size (tensor-shape inference unavailable)",
        ));
    }

    let mut head_dim = cfg.head_dim;
    if head_dim <= 0 {
        if cfg.hidden_size % head_count != 0 {
            return Err(GraphError::InvalidConfig(
                "hidden_size must be divisible by num_attention_heads when head_dim is unset"
                    .to_owned(),
            ));
        }
        head_dim = cfg.hidden_size / head_count;
    }
    if head_dim <= 0 {
        return Err(GraphError::InvalidConfig(format!(
            "invalid head_dim {head_dim}"
        )));
    }

    let (layer_cfgs, layer_types) = build_layer_load_configs(cfg, spec, block_count, head_dim)?;

    let mut max_head_dim = head_dim;
    let mut max_kv_stride = 0i64;
    let mut max_rotary_dim = 0i64;
    for lc in &layer_cfgs {
        max_head_dim = max_head_dim.max(lc.head_dim);
        max_kv_stride = max_kv_stride.max(lc.head_kv * lc.head_dim);
        max_rotary_dim = max_rotary_dim.max((lc.rope_inv_freq.len() * 2) as i64);
    }

    let mut ffn_length = cfg.intermediate_size.value();
    for &n in &cfg.feed_forward_length {
        ffn_length = ffn_length.max(n);
    }
    if ffn_length <= 0 {
        return Err(GraphError::MissingConfigField(
            "intermediate_size (tensor-shape inference unavailable)",
        ));
    }
    if cfg.moe_intermediate_size > 0 {
        let num_shared = if cfg.num_shared_experts <= 0 {
            1
        } else {
            cfg.num_shared_experts
        };
        let shared_intermediate = cfg.moe_intermediate_size * num_shared;
        ffn_length = ffn_length.max(shared_intermediate);
        ffn_length = ffn_length.max(cfg.moe_intermediate_size);
    }

    let rms_epsilon = rms_epsilon_for_config(cfg);
    if rms_epsilon == 0.0 {
        return Err(GraphError::MissingConfigField("norm epsilon"));
    }

    let mut rope_base = cfg.rope_theta;
    if rope_base == 0.0
        && let Some(rp) = &cfg.rope_parameters
        && rp.rope_theta > 0.0
    {
        rope_base = rp.rope_theta;
    }
    if rope_base == 0.0 {
        rope_base = 10_000.0;
    }
    let rope_local_base = if cfg.rope_local_base_freq == 0.0 {
        rope_base
    } else {
        cfg.rope_local_base_freq
    };
    let rope_scaling = rope_scaling_for_config(cfg);
    let rotary_dim = max_rotary_dim.max(rotary_dim_for_config(cfg));
    let route_scale = if cfg.route_scale == 0.0 {
        1.0
    } else {
        cfg.route_scale
    };
    let num_dense_layers = cfg.num_dense_layers.clamp(0, block_count as i64);

    let config = Config {
        block_count,
        embedding_length: cfg.hidden_size,
        ffn_length,
        head_count,
        head_dim: max_head_dim,
        rotary_dim,
        rms_epsilon,
        rope_freq_base: rope_base,
        rope_freq_base_local: rope_local_base,
        rope_scaling,
        context_length: cfg.max_position_embeddings,
        vocab_size: cfg.vocab_size,
        num_dense_layers,
        moe_intermediate_size: cfg.moe_intermediate_size,
        num_experts: cfg.num_experts,
        num_experts_per_tok: cfg.num_experts_per_tok,
        num_shared_experts: cfg.num_shared_experts,
        route_scale,
        sliding_window: cfg.sliding_window,
        layer_types,
        attn_logit_softcap: cfg.attn_logit_softcapping as f32,
        final_logit_softcap: cfg.final_logit_softcapping as f32,
        attention_bias: cfg.attention_bias,
        hidden_act: cfg.hidden_activation.clone(),
    };

    let mut layers = Vec::with_capacity(block_count);
    for (i, lc) in layer_cfgs.into_iter().enumerate() {
        let is_recurrent = lc.head_kv == 0;
        let has_moe = spec.name == "afmoe" && cfg.num_experts > 0 && i as i64 >= num_dense_layers;
        layers.push(Layer {
            is_recurrent,
            head_kv: lc.head_kv,
            head_dim: lc.head_dim,
            attn_window: lc.attn_window,
            attn_scale: lc.attn_scale,
            rope_inv_freq: lc.rope_inv_freq,
            ffn_activation: cfg.hidden_activation.clone(),
            has_delta_net: is_recurrent && spec.name == "qwen3_5",
            has_moe,
        });
    }

    Ok(Instance {
        config: ModelConfig {
            arch: spec.name.clone(),
            config,
        },
        layers,
        max_kv_stride,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    fn derive(raw: &str) -> Instance {
        let cfg = load_hf_config_bytes(raw.as_bytes()).expect("config");
        let spec = crate::detect::detect_arch(&cfg).expect("detect");
        derive_instance(&cfg, &spec).expect("instance")
    }

    #[test]
    fn llama_layer_defaults() {
        let inst = derive(
            r#"{"model_type":"llama","hidden_size":16,"num_hidden_layers":2,
                "num_attention_heads":4,"num_key_value_heads":2,"head_dim":8,
                "vocab_size":100,"max_position_embeddings":128,
                "rms_norm_eps":1e-5,"intermediate_size":32,"hidden_activation":"silu"}"#,
        );
        assert_eq!(inst.config.arch, "llama");
        assert_eq!(inst.config.config.block_count, 2);
        assert_eq!(inst.config.config.head_count, 4);
        assert_eq!(inst.config.config.head_dim, 8);
        assert_eq!(inst.config.config.vocab_size, 100);
        assert_eq!(inst.max_kv_stride, 16);
        for layer in &inst.layers {
            assert_eq!(layer.head_kv, 2);
            assert_eq!(layer.head_dim, 8);
            assert_eq!(layer.attn_window, 0);
            assert_eq!(layer.attn_scale, (1.0f64 / 8f64.sqrt()) as f32);
            assert_eq!(layer.ffn_activation, "silu");
            assert!(layer.rope_inv_freq.is_empty());
            assert!(!layer.is_recurrent);
            assert!(!layer.has_delta_net);
            assert!(!layer.has_moe);
        }
    }

    #[test]
    fn mistral_sliding_window_propagates() {
        let inst = derive(
            r#"{"model_type":"mistral","hidden_size":16,"num_hidden_layers":2,
                "num_attention_heads":4,"num_key_value_heads":2,"head_dim":8,
                "vocab_size":100,"max_position_embeddings":128,"sliding_window":128,
                "rms_norm_eps":1e-5,"intermediate_size":32,
                "layer_types":["sliding_attention","full_attention"]}"#,
        );
        assert_eq!(inst.layers[0].attn_window, 128);
        assert_eq!(inst.layers[1].attn_window, 0);
    }

    #[test]
    fn qwen3_dense_layers_are_not_moe() {
        let inst = derive(
            r#"{"model_type":"qwen3","hidden_size":16,"num_hidden_layers":4,
                "num_attention_heads":4,"num_key_value_heads":2,"head_dim":8,
                "vocab_size":100,"max_position_embeddings":128,"rms_norm_eps":1e-5,
                "intermediate_size":32}"#,
        );
        assert_eq!(inst.layers.len(), 4);
        assert!(inst.layers.iter().all(|layer| !layer.has_moe));
    }

    // Mirrors simd.TestBuildLayerLoadConfigsLFM2ConvLayersAreRecurrent.
    #[test]
    fn lfm2_conv_layers_are_recurrent() {
        let inst = derive(
            r#"{"model_type":"lfm2","architectures":["Lfm2ForCausalLM"],
                "hidden_size":1024,"intermediate_size":6656,"num_hidden_layers":4,
                "num_attention_heads":16,"num_key_value_heads":8,"head_dim":64,
                "max_position_embeddings":4096,"vocab_size":1000,"rms_norm_eps":1e-5,
                "layer_types":["conv","conv","full_attention","conv"]}"#,
        );
        assert_eq!(
            inst.config.config.layer_types,
            vec!["conv", "conv", "full_attention", "conv"]
        );
        for idx in [0usize, 1, 3] {
            assert_eq!(inst.layers[idx].head_kv, 0, "conv layer {idx}");
            assert_eq!(inst.layers[idx].attn_scale, 0.0, "conv layer {idx}");
            assert!(inst.layers[idx].is_recurrent);
        }
        assert_eq!(inst.layers[2].head_kv, 8);
        assert_ne!(inst.layers[2].attn_scale, 0.0);
        assert!(!inst.layers[2].is_recurrent);
    }

    // Mirrors simd.TestBuildLayerLoadConfigsGemma4MixedAttention.
    #[test]
    fn gemma4_mixed_attention_per_layer_shapes() {
        let inst = derive(
            r#"{"model_type":"gemma4","architectures":["Gemma4ForConditionalGeneration"],
                "num_hidden_layers":2,"num_attention_heads":8,"num_key_value_heads":4,
                "head_dim":256,"global_head_dim":512,"sliding_window":1024,
                "layer_types":["sliding_attention","full_attention"],
                "hidden_size":2048,"max_position_embeddings":4096,"vocab_size":1000,
                "rms_norm_eps":1e-5,"intermediate_size":8192,
                "rope_parameters":{
                    "sliding_attention":{"rope_type":"default","rope_theta":10000},
                    "full_attention":{"rope_type":"proportional","rope_theta":1000000,
                                      "partial_rotary_factor":0.5}}}"#,
        );
        assert_eq!(
            inst.config.config.layer_types,
            vec!["sliding_attention", "full_attention"]
        );
        assert_eq!(inst.layers[0].head_dim, 256);
        assert_eq!(inst.layers[0].attn_window, 1024);
        assert_eq!(inst.layers[0].attn_scale, 1.0);
        assert_eq!(inst.layers[1].head_dim, 512);
        assert_eq!(inst.layers[1].attn_window, 0);
        assert_eq!(inst.layers[1].attn_scale, 1.0);
        assert_eq!(inst.layers[0].rope_inv_freq.len(), 128);
        assert_eq!(inst.layers[1].rope_inv_freq.len(), 256);
        assert_ne!(inst.layers[1].rope_inv_freq[0], 0.0);
        assert_ne!(inst.layers[1].rope_inv_freq[127], 0.0);
        assert_eq!(inst.layers[1].rope_inv_freq[128], 0.0);
        assert_eq!(inst.config.config.head_dim, 512);
        assert_eq!(inst.max_kv_stride, 2048);
    }
}
