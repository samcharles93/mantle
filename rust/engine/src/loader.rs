//! Model loader: dense llama/qwen plus the LFM2/LFM3 hybrid text path.
//!
//! Port of the slice of `internal/backend/simd/loader.go` that builds
//! `core.Instance`/`core.Layer`. Every weight is an
//! [`engine::model::Mat`](crate::model::Mat) view over the mapped container;
//! quantized weights additionally carry the int8 cache or 8-row 4-bit repack
//! built by `mantle_gemm`, using the same conditions as the Go loader.
//!
//! LFM2/LFM3 layers are recurrent (`conv` layer type, short-conv block) or
//! attention (`full_attention` / `sliding_attention`, with per-head q/k norms,
//! an output gate and zero-tail partial RoPE). MoE, DeltaNet, Mamba and
//! multi-modal towers, and architectures outside llama/qwen/mistral/lfm2/lfm3,
//! are rejected with [`LoadError::Unsupported`] rather than guessed at.

use std::path::Path;

use mantle_gemm::layout::{MAX_BLOCKS_PER_ROW, is_packed4_dtype};
use mantle_gemm::quant::{QuantMat, build_packed4x8, build_quant_cache};
use mantle_kernels::cpu;
use mantle_model::{
    ArchNames, ArchSpec, HFConfig, detect_arch, gomath, layer_zero_tail_rope_for_config,
    load_hf_config_bytes, rope_scaling_for_config, rotary_dim_for_config,
};
use mcf::{DType, SectionType};

use crate::kv::{AttnCache, KvDtype};
use crate::model::{Mat, ModelError, ModelFile, element_size};
use crate::runtime::{ConvKernel, Instance, Layer, LoadedVec, ModelConfig, ShortConvLayer, Weight};

/// Errors from loading a dense model.
///
/// A missing tensor is always reported with its name; nothing is silently
/// replaced with a zero buffer.
#[derive(Debug)]
pub enum LoadError {
    Model(ModelError),
    Config(mantle_model::ModelError),
    Mcf(mcf::McfError),
    Io(std::io::Error),
    /// A required tensor does not exist in the container.
    MissingTensor {
        name: String,
    },
    /// None of a candidate list exists.
    MissingCandidates {
        what: String,
        candidates: Vec<String>,
    },
    Shape {
        name: String,
        message: String,
    },
    Quant {
        name: String,
        message: String,
    },
    /// The architecture or layer kind is outside this unit.
    Unsupported(String),
}

impl std::fmt::Display for LoadError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::Model(err) => write!(f, "{err}"),
            Self::Config(err) => write!(f, "{err}"),
            Self::Mcf(err) => write!(f, "{err}"),
            Self::Io(err) => write!(f, "{err}"),
            Self::MissingTensor { name } => write!(f, "missing tensor {name}"),
            Self::MissingCandidates { what, candidates } => {
                write!(f, "missing {what} (tried {})", format_names(candidates))
            }
            Self::Shape { name, message } => write!(f, "{name}: {message}"),
            Self::Quant { name, message } => write!(f, "{name}: {message}"),
            Self::Unsupported(message) => write!(f, "unsupported: {message}"),
        }
    }
}

impl std::error::Error for LoadError {}

impl From<ModelError> for LoadError {
    fn from(err: ModelError) -> Self {
        Self::Model(err)
    }
}

impl From<mantle_model::ModelError> for LoadError {
    fn from(err: mantle_model::ModelError) -> Self {
        Self::Config(err)
    }
}

impl From<mcf::McfError> for LoadError {
    fn from(err: mcf::McfError) -> Self {
        Self::Mcf(err)
    }
}

impl From<std::io::Error> for LoadError {
    fn from(err: std::io::Error) -> Self {
        Self::Io(err)
    }
}

fn format_names(names: &[String]) -> String {
    let mut out = String::from("[");
    for (index, name) in names.iter().enumerate() {
        if index > 0 {
            out.push(' ');
        }
        out.push_str(name);
    }
    out.push(']');
    out
}

/// Load-time options for the dense slice.
///
/// `build_quant_cache` is Go's `quantCacheBuildEnabledForLoad`: it gates both
/// the int8 cache and the packed-4 repack, exactly as the Go loader does.
///
/// Go carries independent `cache-type-k` and `cache-type-v` strings, and
/// `core.AttnCache` can hold a different encoding on each side. The Rust
/// [`AttnCache`] has one dtype, so this slice takes one value for both; a
/// caller asking for mixed cache types is outside this unit.
#[derive(Clone, Copy, Debug)]
pub struct LoadOptions {
    pub build_quant_cache: bool,
    pub cache_type: KvDtype,
}

impl Default for LoadOptions {
    fn default() -> Self {
        Self {
            build_quant_cache: true,
            cache_type: KvDtype::F32,
        }
    }
}

/// Open an MCF container and load its dense decoder.
///
/// `max_context == 0`, or a value above the container's
/// `max_position_embeddings`, selects the model maximum, as the Go loader does.
pub fn load_model(
    path: impl AsRef<Path>,
    max_context: usize,
    opts: &LoadOptions,
) -> Result<Instance, LoadError> {
    let path = path.as_ref();
    let container = mcf::File::map(path)?;
    let section = container
        .section(SectionType::HF_CONFIG_JSON)
        .ok_or_else(|| {
            LoadError::Unsupported(format!("{}: missing HF config section", path.display()))
        })?;
    let config_json = container.section_data(section)?;
    let model = ModelFile::map(path)?;
    load_model_with_config(&model, config_json, max_context, opts)
}

/// Load from an already mapped [`ModelFile`] and the HF config bytes.
///
/// This is the Go `LoadModelMCF` entry point: the caller supplies the config
/// section separately, which lets a caller parse or override it first.
pub fn load_model_with_config(
    model: &ModelFile,
    config_json: &[u8],
    max_context: usize,
    opts: &LoadOptions,
) -> Result<Instance, LoadError> {
    let mut cfg = load_hf_config_bytes(config_json)?;
    let spec = detect_arch(&mut cfg)?;
    ensure_supported_arch(&spec)?;
    if cfg.vision_config.is_some() || cfg.audio_encoder_config.is_some() {
        return Err(LoadError::Unsupported(
            "vision/audio towers are outside the dense text slice".to_string(),
        ));
    }
    let names = &spec.names;

    validate_layer_types(&cfg, &spec)?;

    let block_count = block_count_for_config(&cfg, &spec)?;
    if cfg.max_position_embeddings <= 0 {
        return Err(LoadError::Shape {
            name: "config".to_string(),
            message: "max_position_embeddings must be set".to_string(),
        });
    }
    let max_position = cfg.max_position_embeddings as usize;
    let max_context = if max_context == 0 || max_context > max_position {
        max_position
    } else {
        max_context
    };

    // Shape inference the Go loader performs because some configs omit these.
    let mut head_count = cfg.num_attention_heads;
    if head_count <= 0 {
        let mut head_dim_hint = cfg.head_dim;
        if head_dim_hint <= 0
            && let Some(candidates) = &names.q_norm_candidates
        {
            for name in candidates(0) {
                if let Some(entry) = model.tensor(&name)
                    && entry.shape.len() == 1
                    && entry.shape.first().is_some_and(|&dim| dim > 0)
                {
                    head_dim_hint = entry.shape[0] as i64;
                    break;
                }
            }
        }
        if head_dim_hint > 0
            && let Some(wq) = &names.wq
            && let Some(entry) = model.tensor(&wq(0))
            && entry.shape.len() == 2
            && entry.shape[0] as i64 % head_dim_hint == 0
        {
            head_count = entry.shape[0] as i64 / head_dim_hint;
            if cfg.head_dim == 0 {
                cfg.head_dim = head_dim_hint;
            }
            if cfg.num_key_value_heads == 0
                && let Some(wk) = &names.wk
                && let Some(kentry) = model.tensor(&wk(0))
                && kentry.shape.len() == 2
                && kentry.shape[0] as i64 % head_dim_hint == 0
            {
                cfg.num_key_value_heads = kentry.shape[0] as i64 / head_dim_hint;
            }
        }
        if head_count <= 0 {
            return Err(LoadError::Shape {
                name: "config".to_string(),
                message: "num_attention_heads must be set".to_string(),
            });
        }
        cfg.num_attention_heads = head_count;
    }
    if cfg.hidden_size <= 0 {
        return Err(LoadError::Shape {
            name: "config".to_string(),
            message: "hidden_size must be set".to_string(),
        });
    }
    if cfg.vocab_size <= 0
        && let Some(entry) = model.tensor(&names.embedding)
        && entry.shape.first().is_some_and(|&dim| dim > 0)
    {
        cfg.vocab_size = entry.shape[0] as i64;
    }
    if cfg.vocab_size <= 0 {
        return Err(LoadError::Shape {
            name: "config".to_string(),
            message: "vocab_size must be set".to_string(),
        });
    }
    let mut head_dim = cfg.head_dim;
    if head_dim <= 0 {
        if cfg.hidden_size % head_count != 0 {
            return Err(LoadError::Shape {
                name: "config".to_string(),
                message:
                    "hidden_size must be divisible by num_attention_heads when head_dim is unset"
                        .to_string(),
            });
        }
        head_dim = cfg.hidden_size / head_count;
    }
    if head_dim <= 0 {
        return Err(LoadError::Shape {
            name: "config".to_string(),
            message: format!("invalid head_dim {head_dim}"),
        });
    }
    let head_count = to_usize(head_count, "num_attention_heads")?;
    let head_dim = to_usize(head_dim, "head_dim")?;
    let hidden_size = to_usize(cfg.hidden_size, "hidden_size")?;
    let vocab_size = to_usize(cfg.vocab_size, "vocab_size")?;
    let max_position = to_usize(cfg.max_position_embeddings, "max_position_embeddings")?;

    let (layer_cfgs, layer_types) = build_layer_load_configs(&cfg, &spec, block_count, head_dim)?;
    let mut head_count_kv = Vec::with_capacity(block_count);
    let mut max_head_dim = head_dim;
    let mut max_head_kv = 0usize;
    let mut max_kv_stride = 0usize;
    let mut max_rotary_dim = 0usize;
    for lc in &layer_cfgs {
        head_count_kv.push(lc.head_kv);
        max_head_dim = max_head_dim.max(lc.head_dim);
        max_head_kv = max_head_kv.max(lc.head_kv);
        max_kv_stride = max_kv_stride.max(lc.head_kv * lc.head_dim);
        max_rotary_dim = max_rotary_dim.max(lc.rope_inv_freq.as_ref().map_or(0, |v| v.len() * 2));
    }

    let mut ffn_length = cfg.intermediate_size.value();
    for &n in &cfg.feed_forward_length {
        ffn_length = ffn_length.max(n);
    }
    if ffn_length <= 0 {
        ffn_length = infer_ffn_length(model, names, 0);
    }
    if ffn_length <= 0 {
        return Err(LoadError::Shape {
            name: "config".to_string(),
            message: "intermediate_size missing and could not infer ffn length".to_string(),
        });
    }
    if cfg.moe_intermediate_size > 0 {
        let num_shared = if cfg.num_shared_experts <= 0 {
            1
        } else {
            cfg.num_shared_experts
        };
        let shared_intermediate = cfg.moe_intermediate_size * num_shared;
        ffn_length = ffn_length
            .max(shared_intermediate)
            .max(cfg.moe_intermediate_size);
    }
    let ffn_length = to_usize(ffn_length, "ffn_length")?;

    let rms_epsilon = if cfg.rms_norm_eps != 0.0 {
        cfg.rms_norm_eps
    } else if cfg.layer_norm_eps != 0.0 {
        cfg.layer_norm_eps
    } else {
        cfg.norm_eps
    };
    if rms_epsilon == 0.0 {
        return Err(LoadError::Shape {
            name: "config".to_string(),
            message: "norm epsilon missing in config".to_string(),
        });
    }

    let mut rope_freq_base = cfg.rope_theta;
    if rope_freq_base == 0.0
        && let Some(params) = &cfg.rope_parameters
        && params.rope_theta > 0.0
    {
        rope_freq_base = params.rope_theta;
    }
    if rope_freq_base == 0.0 {
        rope_freq_base = 10_000.0;
    }
    let mut rope_freq_base_local = cfg.rope_local_base_freq;
    if rope_freq_base_local == 0.0 {
        rope_freq_base_local = rope_freq_base;
    }
    let rope_scaling = rope_scaling_for_config(&cfg);
    let rotary_dim = to_usize(
        (max_rotary_dim as i64).max(rotary_dim_for_config(&cfg)),
        "rotary_dim",
    )?;
    let num_dense_layers = cfg.num_dense_layers.clamp(0, block_count as i64) as usize;

    let config = ModelConfig {
        arch: spec.name.clone(),
        block_count,
        embedding_length: hidden_size,
        ffn_length,
        head_count,
        head_dim: max_head_dim,
        rotary_dim,
        head_count_kv,
        rms_epsilon,
        rope_freq_base,
        rope_freq_base_local,
        rope_scaling,
        context_length: max_position,
        vocab_size,
        sliding_window: to_usize(cfg.sliding_window.max(0), "sliding_window")?,
        layer_types: layer_types.clone(),
        attention_bias: cfg.attention_bias,
        hidden_act: cfg.hidden_activation.clone(),
        cache_type: opts.cache_type,
    };

    let embeddings = load_mat(model, &names.embedding, false, opts)?;
    let output_norm = load_vec(model, &names.output_norm)?;
    let output_candidates = match &names.output_candidates {
        Some(candidates) => candidates(),
        None => vec![names.embedding.clone()],
    };
    let output = load_mat_candidates(model, &output_candidates, false, opts)?.ok_or_else(|| {
        LoadError::MissingCandidates {
            what: "output projection".to_string(),
            candidates: output_candidates.clone(),
        }
    })?;

    let mut layers = Vec::with_capacity(block_count);
    for (index, lc) in layer_cfgs.iter().enumerate() {
        layers.push(load_layer(
            model,
            &cfg,
            &spec,
            index,
            lc,
            max_context,
            num_dense_layers,
            opts,
        )?);
    }

    let mu_p_scale = if cfg.mup_enabled && hidden_size > 0 {
        (hidden_size as f64).sqrt() as f32
    } else {
        1.0
    };
    let (rope_inv_freq, rope_attn_scale, rope_inv_freq_local, rope_attn_scale_local) =
        instance_rope(&config);

    Ok(Instance {
        config,
        embeddings,
        output_norm,
        output,
        layers,
        max_context,
        rms_epsilon: rms_epsilon as f32,
        head_dim: max_head_dim,
        head_count,
        max_head_kv,
        max_q_dim: head_count * max_head_dim,
        max_kv_stride,
        rope_inv_freq,
        rope_attn_scale,
        rope_inv_freq_local,
        rope_attn_scale_local,
        mu_p_scale,
        rope_local_only: spec.rope_local_only,
    })
}

/// Architectures whose tensor naming this unit implements. A model of any
/// other family is rejected rather than loaded with guessed names.
fn ensure_supported_arch(spec: &ArchSpec) -> Result<(), LoadError> {
    match spec.name.as_str() {
        "llama" | "qwen3" | "mistral" | "smollm3" | "lfm2" | "lfm3" => Ok(()),
        other => Err(LoadError::Unsupported(format!(
            "architecture {other} is outside the implemented text slice"
        ))),
    }
}

fn validate_layer_types(cfg: &HFConfig, spec: &ArchSpec) -> Result<(), LoadError> {
    if spec.use_layer_types || cfg.layer_types.is_empty() {
        return Ok(());
    }
    let allow_sliding = cfg.sliding_window > 0;
    for (index, layer_type) in cfg.layer_types.iter().enumerate() {
        let lowered = layer_type.trim().to_ascii_lowercase();
        if lowered.is_empty()
            || lowered == "full_attention"
            || lowered == "attention"
            || (allow_sliding && lowered == "sliding_attention")
        {
            continue;
        }
        return Err(LoadError::Unsupported(format!(
            "layer_types[{index}]={layer_type:?} for arch {}",
            spec.name
        )));
    }
    Ok(())
}

fn block_count_for_config(cfg: &HFConfig, spec: &ArchSpec) -> Result<usize, LoadError> {
    if spec.use_layer_types && !cfg.layer_types.is_empty() {
        return Ok(cfg.layer_types.len());
    }
    if cfg.num_hidden_layers > 0 {
        return to_usize(cfg.num_hidden_layers, "num_hidden_layers");
    }
    if !cfg.feed_forward_length.is_empty() {
        return Ok(cfg.feed_forward_length.len());
    }
    if !cfg.layer_types.is_empty() {
        return Ok(cfg.layer_types.len());
    }
    Err(LoadError::Shape {
        name: "config".to_string(),
        message: "could not determine layer count from config".to_string(),
    })
}

fn infer_ffn_length(model: &ModelFile, names: &ArchNames, layer: i64) -> i64 {
    let Some(name_fn) = &names.ffn_gate else {
        return 0;
    };
    model
        .tensor(&name_fn(layer))
        .and_then(|entry| entry.shape.first().copied())
        .map(|dim| dim as i64)
        .unwrap_or(0)
}

fn to_usize(value: i64, what: &str) -> Result<usize, LoadError> {
    if value < 0 {
        return Err(LoadError::Shape {
            name: "config".to_string(),
            message: format!("{what} is negative: {value}"),
        });
    }
    usize::try_from(value).map_err(|_| LoadError::Shape {
        name: "config".to_string(),
        message: format!("{what} is too large: {value}"),
    })
}

/// One layer's resolved attention configuration (Go's `layerLoadConfig`).
#[derive(Clone, Debug)]
struct LayerLoadConfig {
    attn_type: String,
    attn_window: usize,
    head_kv: usize,
    head_dim: usize,
    attn_scale: f32,
    value_from_key: bool,
    apply_v_norm: bool,
    shared_kv_source: Option<usize>,
    store_full_kv: bool,
    rope_inv_freq: Option<Vec<f64>>,
    rope_attn_scale: f32,
}

fn build_layer_load_configs(
    cfg: &HFConfig,
    spec: &ArchSpec,
    block_count: usize,
    default_head_dim: usize,
) -> Result<(Vec<LayerLoadConfig>, Vec<String>), LoadError> {
    let layer_types = derive_layer_types(cfg, block_count);
    let head_count = cfg.num_attention_heads;
    if head_count <= 0 {
        return Err(LoadError::Shape {
            name: "config".to_string(),
            message: "num_attention_heads must be set".to_string(),
        });
    }
    let default_kv_heads = if cfg.num_key_value_heads <= 0 {
        to_usize(head_count, "num_attention_heads")?
    } else {
        to_usize(cfg.num_key_value_heads, "num_key_value_heads")?
    };

    let mut out = Vec::with_capacity(block_count);
    for index in 0..block_count {
        let mut lc = LayerLoadConfig {
            attn_type: "full_attention".to_string(),
            attn_window: 0,
            head_kv: default_kv_heads,
            head_dim: default_head_dim,
            attn_scale: (1.0 / (default_head_dim as f64).sqrt()) as f32,
            value_from_key: false,
            apply_v_norm: false,
            shared_kv_source: None,
            store_full_kv: false,
            rope_inv_freq: None,
            rope_attn_scale: 0.0,
        };
        if layer_types.len() == block_count
            && let Some(layer_type) = layer_types.get(index)
            && !layer_type.is_empty()
        {
            lc.attn_type = layer_type.clone();
        }
        if lc.attn_type == "sliding_attention" && cfg.sliding_window > 0 {
            lc.attn_window = to_usize(cfg.sliding_window, "sliding_window")?;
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
        // Gemma attention features (per-layer rope, v-norms, shared KV) are
        // outside this unit; the architecture guard rejects those models.
        if spec.zero_tail_partial_rope {
            let (inv_freq, attn_scale) =
                layer_zero_tail_rope_for_config(cfg, &lc.attn_type, lc.head_dim as i64).map_err(
                    |err| LoadError::Shape {
                        name: format!("layer {index} rope"),
                        message: err.to_string(),
                    },
                )?;
            lc.rope_inv_freq = Some(inv_freq);
            lc.rope_attn_scale = attn_scale;
        }
        out.push(lc);
    }
    Ok((out, layer_types))
}

fn derive_layer_types(cfg: &HFConfig, block_count: usize) -> Vec<String> {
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
                    "sliding_attention".to_string()
                } else {
                    "full_attention".to_string()
                }
            })
            .collect();
    }
    if cfg.global_attn_every_n_layers > 0 && cfg.sliding_window > 0 {
        let every = cfg.global_attn_every_n_layers;
        return (0..block_count)
            .map(|index| {
                if ((index as i64) + 1) % every == 0 {
                    "full_attention".to_string()
                } else {
                    "sliding_attention".to_string()
                }
            })
            .collect();
    }
    Vec::new()
}

fn is_non_attention_layer_type(layer_type: &str) -> bool {
    let normalized = layer_type.trim().to_ascii_lowercase();
    match normalized.as_str() {
        "" | "attention" | "full_attention" | "sliding_attention" => false,
        "linear_attention" | "conv" => true,
        other => other.contains("linear") || other.contains("conv"),
    }
}

#[allow(clippy::too_many_arguments)]
fn load_layer(
    model: &ModelFile,
    cfg: &HFConfig,
    spec: &ArchSpec,
    index: usize,
    lc: &LayerLoadConfig,
    max_context: usize,
    num_dense_layers: usize,
    opts: &LoadOptions,
) -> Result<Layer, LoadError> {
    let names = &spec.names;
    let i = index as i64;
    let is_moe_layer = spec.name == "afmoe" && cfg.num_experts > 0 && index >= num_dense_layers;
    if is_moe_layer {
        return Err(LoadError::Unsupported(format!(
            "layer {index}: mixture-of-experts is outside the dense slice"
        )));
    }

    let attn_candidates = norm_candidates(
        names.attn_norm.as_ref(),
        names.attn_norm_candidates.as_ref(),
        i,
    );
    let attn_norm = require_vec_candidates(
        model,
        &attn_candidates,
        &format!("layer {index} attention norm"),
    )?;
    let post_attn_norm = match &names.post_attn_norm_candidates {
        Some(candidates) => Some(require_vec_candidates(
            model,
            &candidates(i),
            &format!("layer {index} post-attention norm"),
        )?),
        None => None,
    };
    let ffn_candidates = norm_candidates(
        names.ffn_norm.as_ref(),
        names.ffn_norm_candidates.as_ref(),
        i,
    );
    let ffn_norm =
        require_vec_candidates(model, &ffn_candidates, &format!("layer {index} ffn norm"))?;
    let post_ffn_norm = match &names.post_ffn_norm_candidates {
        Some(candidates) => Some(require_vec_candidates(
            model,
            &candidates(i),
            &format!("layer {index} post-ffn norm"),
        )?),
        None => None,
    };

    let (ffn_gate, ffn_up, ffn_down) = if let Some(name_fn) = &names.ffn_gate_up {
        let fused = load_mat(model, &name_fn(i), true, opts)?;
        let (rows, cols) = fused.mat().rows_cols();
        if !rows.is_multiple_of(2) || cols == 0 {
            return Err(LoadError::Shape {
                name: name_fn(i),
                message: format!("fused gate+up is [{rows},{cols}], want even rows"),
            });
        }
        let (gate, up) = split_fused_gate_up(fused)?;
        let down = load_mat(
            model,
            &require_name(&names.ffn_down, i, "ffn_down")?,
            true,
            opts,
        )?;
        (gate, up, down)
    } else {
        let gate = load_mat(
            model,
            &require_name(&names.ffn_gate, i, "ffn_gate")?,
            true,
            opts,
        )?;
        let down = load_mat(
            model,
            &require_name(&names.ffn_down, i, "ffn_down")?,
            true,
            opts,
        )?;
        let up = load_mat(
            model,
            &require_name(&names.ffn_up, i, "ffn_up")?,
            true,
            opts,
        )?;
        (gate, up, down)
    };

    let head_dim = lc.head_dim;
    let hidden = to_usize(cfg.hidden_size, "hidden_size")?;

    if lc.head_kv == 0 {
        // Recurrent short-conv layer (LFM2/LFM3 `conv` layer type).
        let (kernel_name, in_name, out_name) = match (
            &names.short_conv_kernel,
            &names.short_conv_in_proj,
            &names.short_conv_out_proj,
        ) {
            (Some(kernel), Some(in_proj), Some(out_proj)) => (kernel(i), in_proj(i), out_proj(i)),
            _ => {
                return Err(LoadError::Unsupported(format!(
                    "layer {index}: recurrent layer is not supported for arch {}",
                    spec.name
                )));
            }
        };
        let kernel = load_conv_kernel(model, &kernel_name)?;
        if kernel.rows != hidden {
            return Err(LoadError::Shape {
                name: kernel_name.clone(),
                message: format!(
                    "shortconv kernel has {} channels, hidden is {hidden}",
                    kernel.rows
                ),
            });
        }
        if kernel.cols == 0 {
            return Err(LoadError::Shape {
                name: kernel_name.clone(),
                message: "shortconv kernel length is zero".to_string(),
            });
        }
        let in_proj = load_mat(model, &in_name, true, opts)?;
        let out_proj = load_mat(model, &out_name, true, opts)?;
        let want_in = hidden.checked_mul(3).ok_or_else(|| LoadError::Shape {
            name: in_name.clone(),
            message: "3 * hidden overflow".to_string(),
        })?;
        if in_proj.rows() != want_in || in_proj.cols() != hidden {
            return Err(LoadError::Shape {
                name: in_proj.name().to_string(),
                message: format!(
                    "shortconv in_proj shape [{} {}] incompatible with on-disk [{} {}]",
                    in_proj.rows(),
                    in_proj.cols(),
                    want_in,
                    hidden
                ),
            });
        }
        if out_proj.rows() != hidden || out_proj.cols() != hidden {
            return Err(LoadError::Shape {
                name: out_proj.name().to_string(),
                message: format!(
                    "shortconv out_proj shape [{} {}] incompatible with [{hidden} {hidden}]",
                    out_proj.rows(),
                    out_proj.cols()
                ),
            });
        }
        let state_len = (kernel.cols - 1)
            .checked_mul(hidden)
            .ok_or_else(|| LoadError::Shape {
                name: kernel_name,
                message: "shortconv state size overflow".to_string(),
            })?;
        return Ok(Layer {
            index,
            is_recurrent: true,
            head_kv: 0,
            head_dim,
            kv_head_dim: head_dim,
            attn_type: lc.attn_type.clone(),
            attn_window: lc.attn_window,
            attn_scale: 0.0,
            no_rope: cfg.no_rope_layer_interval > 0 && (i + 1) % cfg.no_rope_layer_interval == 0,
            fused_q_gate: false,
            value_from_key: false,
            apply_v_norm: false,
            shared_kv_source: None,
            store_full_kv: false,
            rope_inv_freq: None,
            rope_attn_scale: 0.0,
            layer_scale: 1.0,
            ffn_activation: cfg.hidden_activation.clone(),
            attn_norm,
            post_attn_norm,
            ffn_norm,
            post_ffn_norm,
            attn_q_norm: None,
            attn_k_norm: None,
            wq: None,
            wk: None,
            wv: None,
            wo: None,
            wq_bias: None,
            wk_bias: None,
            wv_bias: None,
            attn_gate: None,
            short_conv: Some(ShortConvLayer {
                kernel,
                in_proj,
                out_proj,
                state: vec![0.0; state_len],
            }),
            ffn_up,
            ffn_gate,
            ffn_down,
            attn_cache: AttnCache::new(opts.cache_type, 0, 0),
        });
    }

    let q_dim = to_usize(cfg.num_attention_heads, "num_attention_heads")? * head_dim;
    let head_count = to_usize(cfg.num_attention_heads, "num_attention_heads")?;

    let (attn_q_norm, attn_k_norm) = if spec.has_qk_norm {
        let q_candidates = names
            .q_norm_candidates
            .as_ref()
            .map(|candidates| candidates(i))
            .unwrap_or_default();
        let q_norm =
            require_vec_candidates(model, &q_candidates, &format!("layer {index} q norm"))?;
        let k_candidates = names
            .k_norm_candidates
            .as_ref()
            .map(|candidates| candidates(i))
            .unwrap_or_default();
        let k_norm =
            require_vec_candidates(model, &k_candidates, &format!("layer {index} k norm"))?;
        if q_norm.len() != head_dim {
            return Err(LoadError::Shape {
                name: q_norm.name.clone(),
                message: format!(
                    "q norm len {} incompatible with head_dim={head_dim}",
                    q_norm.len()
                ),
            });
        }
        if k_norm.len() != head_dim {
            return Err(LoadError::Shape {
                name: k_norm.name.clone(),
                message: format!(
                    "k norm len {} incompatible with head_dim={head_dim}",
                    k_norm.len()
                ),
            });
        }
        (Some(q_norm), Some(k_norm))
    } else {
        (None, None)
    };

    let q_name = require_name(&names.wq, i, "q_proj")?;
    let (wq, mut attn_gate) = load_attention_q_and_gate(model, cfg, &q_name, q_dim, hidden, opts)?;
    let wk = load_mat(model, &require_name(&names.wk, i, "k_proj")?, true, opts)?;
    let wv = load_v_projection(model, lc.value_from_key, names, i, opts)?;
    let wo = load_mat(model, &require_name(&names.wo, i, "o_proj")?, true, opts)?;

    let wq_bias = load_optional_vec(model, names.wq_bias.as_ref(), i);
    let wk_bias = load_optional_vec(model, names.wk_bias.as_ref(), i);
    let wv_bias = load_optional_vec(model, names.wv_bias.as_ref(), i);

    if wq.cols() != hidden {
        return Err(LoadError::Shape {
            name: wq.name().to_string(),
            message: format!(
                "q_proj col dim {} incompatible with hidden={hidden}",
                wq.cols()
            ),
        });
    }
    let mut fused_q_gate = false;
    if wq.rows() == 2 * q_dim && attn_gate.is_none() {
        // Fused Q/gate tensor that could not be split at load time, for example
        // a quantized payload. The runtime projects through all rows.
        fused_q_gate = true;
    } else if wq.rows() != q_dim {
        return Err(LoadError::Shape {
            name: wq.name().to_string(),
            message: format!(
                "q_proj shape [{} {}] incompatible with hidden={hidden} head_dim={head_dim} heads={head_count}",
                wq.rows(),
                wq.cols()
            ),
        });
    }
    let want_kv = lc.head_kv * head_dim;
    if wk.cols() != hidden || wk.rows() != want_kv {
        return Err(LoadError::Shape {
            name: wk.name().to_string(),
            message: format!(
                "k_proj shape [{} {}] incompatible with hidden={hidden} head_dim={head_dim} kv_heads={}",
                wk.rows(),
                wk.cols(),
                lc.head_kv
            ),
        });
    }
    if lc.value_from_key {
        if let Some(wv) = &wv
            && (wv.cols() != hidden || wv.rows() != want_kv)
        {
            return Err(LoadError::Shape {
                name: wv.name().to_string(),
                message: format!(
                    "v_proj shape [{} {}] incompatible with hidden={hidden} head_dim={head_dim} kv_heads={}",
                    wv.rows(),
                    wv.cols(),
                    lc.head_kv
                ),
            });
        }
    } else if wv
        .as_ref()
        .is_none_or(|wv| wv.cols() != hidden || wv.rows() != want_kv)
    {
        return Err(LoadError::Shape {
            name: "v_proj".to_string(),
            message: format!(
                "shape incompatible with hidden={hidden} head_dim={head_dim} kv_heads={}",
                lc.head_kv
            ),
        });
    }
    if wo.rows() != hidden || wo.cols() != q_dim {
        return Err(LoadError::Shape {
            name: wo.name().to_string(),
            message: format!(
                "o_proj shape [{} {}] incompatible with hidden={hidden} head_dim={head_dim} heads={head_count}",
                wo.rows(),
                wo.cols()
            ),
        });
    }
    if attn_gate.is_none()
        && let Some(name_fn) = &names.attn_gate
    {
        attn_gate = Some(load_mat(model, &name_fn(i), true, opts)?);
    }
    if let Some(gate) = &attn_gate
        && ((gate.rows() != q_dim && gate.rows() != head_count) || gate.cols() != hidden)
    {
        return Err(LoadError::Shape {
            name: gate.name().to_string(),
            message: format!(
                "attn gate shape [{} {}] incompatible with hidden={hidden} qdim={q_dim} heads={head_count}",
                gate.rows(),
                gate.cols()
            ),
        });
    }
    if names.mamba_in_proj.is_some() {
        return Err(LoadError::Unsupported(format!(
            "layer {index}: Mamba tensors are outside the dense slice"
        )));
    }

    let kv_stride = lc.head_kv * head_dim;
    let mut cache_len = max_context;
    if lc.attn_type == "sliding_attention" && lc.attn_window > 0 && !lc.store_full_kv {
        cache_len = cache_len.min(lc.attn_window);
    }
    let attn_cache = AttnCache::new(opts.cache_type, kv_stride, cache_len);

    Ok(Layer {
        index,
        is_recurrent: false,
        head_kv: lc.head_kv,
        head_dim,
        kv_head_dim: head_dim,
        attn_type: lc.attn_type.clone(),
        attn_window: lc.attn_window,
        attn_scale: lc.attn_scale,
        no_rope: cfg.no_rope_layer_interval > 0 && (i + 1) % cfg.no_rope_layer_interval == 0,
        fused_q_gate,
        value_from_key: lc.value_from_key,
        apply_v_norm: lc.apply_v_norm,
        shared_kv_source: lc.shared_kv_source,
        store_full_kv: lc.store_full_kv,
        rope_inv_freq: lc.rope_inv_freq.clone(),
        rope_attn_scale: lc.rope_attn_scale,
        layer_scale: 1.0,
        ffn_activation: cfg.hidden_activation.clone(),
        attn_norm,
        post_attn_norm,
        ffn_norm,
        post_ffn_norm,
        attn_q_norm,
        attn_k_norm,
        wq: Some(wq),
        wk: Some(wk),
        wv,
        wo: Some(wo),
        wq_bias,
        wk_bias,
        wv_bias,
        attn_gate,
        short_conv: None,
        ffn_up,
        ffn_gate,
        ffn_down,
        attn_cache,
    })
}

/// Go's `loadConvKernel`: read a rank-3 `[channels, 1, kernel_len]` tensor and
/// decode it to f32, whatever the on-disk dtype. The in-channel dimension must
/// be 1 (a depthwise convolution).
fn load_conv_kernel(model: &ModelFile, name: &str) -> Result<ConvKernel, LoadError> {
    let entry = model.tensor(name).ok_or_else(|| LoadError::MissingTensor {
        name: name.to_string(),
    })?;
    if entry.shape.len() != 3 {
        return Err(LoadError::Shape {
            name: name.to_string(),
            message: format!("expected a 3D tensor, got shape {:?}", entry.shape),
        });
    }
    let (channels, in_channels, kernel_len) = (entry.shape[0], entry.shape[1], entry.shape[2]);
    if in_channels != 1 {
        return Err(LoadError::Shape {
            name: name.to_string(),
            message: format!("expected in=1, got {in_channels}"),
        });
    }
    if channels == 0 || kernel_len == 0 {
        return Err(LoadError::Shape {
            name: name.to_string(),
            message: format!("invalid shape {:?}", entry.shape),
        });
    }
    let count = channels
        .checked_mul(kernel_len)
        .ok_or_else(|| LoadError::Shape {
            name: name.to_string(),
            message: "kernel size overflow".to_string(),
        })?;
    let data = model.read_f32(name).map_err(|err| LoadError::Shape {
        name: name.to_string(),
        message: err.to_string(),
    })?;
    if data.len() != count {
        return Err(LoadError::Shape {
            name: name.to_string(),
            message: format!("{} values, expected {count}", data.len()),
        });
    }
    Ok(ConvKernel {
        name: name.to_string(),
        rows: channels,
        cols: kernel_len,
        data,
    })
}

fn norm_candidates(
    single: Option<&mantle_model::NameFn>,
    list: Option<&mantle_model::NameListFn>,
    layer: i64,
) -> Vec<String> {
    let mut out = Vec::new();
    if let Some(name_fn) = single {
        out.push(name_fn(layer));
    }
    if let Some(candidates) = list {
        out.extend(candidates(layer));
    }
    out
}

fn require_name(
    name_fn: &Option<mantle_model::NameFn>,
    layer: i64,
    field: &str,
) -> Result<String, LoadError> {
    name_fn
        .as_ref()
        .map(|f| f(layer))
        .ok_or_else(|| LoadError::Unsupported(format!("{field} has no name for this architecture")))
}

fn require_vec_candidates(
    model: &ModelFile,
    candidates: &[String],
    what: &str,
) -> Result<LoadedVec, LoadError> {
    load_vec_candidates(model, candidates)?.ok_or_else(|| LoadError::MissingCandidates {
        what: what.to_string(),
        candidates: candidates.to_vec(),
    })
}

fn load_optional_vec(
    model: &ModelFile,
    name_fn: Option<&mantle_model::NameFn>,
    layer: i64,
) -> Option<LoadedVec> {
    let name = name_fn.map(|f| f(layer))?;
    // Go discards the error here: a bias tensor that does not exist, or does
    // not decode, simply leaves the bias empty.
    load_vec(model, &name).ok()
}

fn load_v_projection(
    model: &ModelFile,
    value_from_key: bool,
    names: &ArchNames,
    layer: i64,
    opts: &LoadOptions,
) -> Result<Option<Weight>, LoadError> {
    if !value_from_key || names.wv.is_none() {
        let name = require_name(&names.wv, layer, "v_proj")?;
        return load_mat(model, &name, true, opts).map(Some);
    }
    let name = require_name(&names.wv, layer, "v_proj")?;
    if model.tensor(&name).is_none() {
        return Ok(None);
    }
    match load_mat(model, &name, true, opts) {
        Ok(weight) => Ok(Some(weight)),
        Err(LoadError::MissingTensor { .. }) => Ok(None),
        Err(err) => Err(err),
    }
}

fn load_attention_q_and_gate(
    model: &ModelFile,
    cfg: &HFConfig,
    q_name: &str,
    q_dim: usize,
    hidden: usize,
    opts: &LoadOptions,
) -> Result<(Weight, Option<Weight>), LoadError> {
    if cfg.attn_output_gate
        && let Some(entry) = model.tensor(q_name)
        && entry.shape.len() == 2
        && entry.shape[0] == 2 * q_dim
        && entry.shape[1] == hidden
    {
        // The interleaved per-head fused Q+gate split reorders rows into new
        // buffers in Go; `Mat` is a borrowed view and cannot own that layout.
        if !entry.dtype.requires_aligned64() {
            return Err(LoadError::Unsupported(format!(
                "{q_name}: interleaved fused Q+gate split (dtype {}) is outside this unit",
                entry.dtype
            )));
        }
        // Quantized payloads cannot be row-split; fall through to the full
        // fused matrix, which the runtime splits after projection.
    }
    let wq = load_mat(model, q_name, true, opts)?;
    Ok((wq, None))
}

fn split_fused_gate_up(fused: Weight) -> Result<(Weight, Weight), LoadError> {
    match fused {
        Weight::Dense { name, mat } => {
            let half = mat.rows / 2;
            let gate = mat.slice_rows(0, half)?;
            let up = mat.slice_rows(half, mat.rows)?;
            Ok((
                Weight::Dense {
                    name: name.clone(),
                    mat: gate,
                },
                Weight::Dense { name, mat: up },
            ))
        }
        other => Err(LoadError::Unsupported(format!(
            "{}: fused gate+up split needs a dense payload",
            other.name()
        ))),
    }
}

fn load_mat(
    model: &ModelFile,
    name: &str,
    allow_repack: bool,
    opts: &LoadOptions,
) -> Result<Weight, LoadError> {
    let entry = model.tensor(name).ok_or_else(|| LoadError::MissingTensor {
        name: name.to_string(),
    })?;
    let (rows, cols) = entry.rows_cols().map_err(|err| LoadError::Shape {
        name: name.to_string(),
        message: err.to_string(),
    })?;
    if rows == 0 || cols == 0 {
        return Err(LoadError::Shape {
            name: name.to_string(),
            message: format!("invalid shape {:?}", entry.shape),
        });
    }
    let dtype = entry.dtype;
    let payload_len = usize::try_from(entry.len).map_err(|_| LoadError::Shape {
        name: name.to_string(),
        message: "payload too large".to_string(),
    })?;

    match dtype {
        DType::F32 | DType::BF16 | DType::F16 => {
            let elem = element_size(dtype).ok_or_else(|| LoadError::Shape {
                name: name.to_string(),
                message: format!("unsupported dtype {dtype}"),
            })?;
            let want = rows
                .checked_mul(cols)
                .and_then(|n| n.checked_mul(elem))
                .ok_or_else(|| LoadError::Shape {
                    name: name.to_string(),
                    message: "size overflow".to_string(),
                })?;
            if payload_len != want {
                return Err(LoadError::Shape {
                    name: name.to_string(),
                    message: format!("payload {payload_len} bytes, matrix needs {want}"),
                });
            }
            let mat = Mat::from_model(model, name)?;
            Ok(Weight::Dense {
                name: name.to_string(),
                mat,
            })
        }
        other if other.requires_aligned64() => {
            let shape = entry
                .shape
                .iter()
                .map(|&dim| dim as u64)
                .collect::<Vec<_>>();
            let want = mcf::quant_payload_size(&shape, other).map_err(|err| LoadError::Quant {
                name: name.to_string(),
                message: err.to_string(),
            })?;
            if usize::try_from(want).ok() != Some(payload_len) {
                return Err(LoadError::Quant {
                    name: name.to_string(),
                    message: format!("payload {payload_len} bytes, layout wants {want}"),
                });
            }
            let mat = Mat::from_model_raw(model, name)?;
            let quant = QuantMat {
                rows,
                cols,
                dtype: other,
                raw: mat.raw(),
                cache: None,
                packed4x8: None,
            };
            if quant_cache_wanted(other, opts) {
                if other.is_uq() {
                    return Err(LoadError::Unsupported(format!(
                        "{name}: UQ codebook quant cache is outside this unit"
                    )));
                }
                let cache = build_quant_cache(&quant).map_err(|message| LoadError::Quant {
                    name: name.to_string(),
                    message,
                })?;
                Ok(Weight::Quant {
                    name: name.to_string(),
                    mat,
                    cache,
                })
            } else if allow_repack && packed4x8_wanted(other, rows, cols, opts) {
                let packed = build_packed4x8(&quant).map_err(|message| LoadError::Quant {
                    name: name.to_string(),
                    message,
                })?;
                Ok(Weight::Packed4 {
                    name: name.to_string(),
                    mat,
                    packed,
                })
            } else {
                Ok(Weight::QuantRaw {
                    name: name.to_string(),
                    mat,
                })
            }
        }
        other => Err(LoadError::Unsupported(format!(
            "{name}: dtype {other} is outside the dense slice"
        ))),
    }
}

/// Go's `quantCacheWantedForLoad`: every quantized dtype except the packed
/// 4-bit families, which the packed kernels read directly.
fn quant_cache_wanted(dtype: DType, opts: &LoadOptions) -> bool {
    opts.build_quant_cache && !is_packed4_dtype(dtype)
}

/// Go's `packed4x8WantedForLoad`, including its AVX2 host check and the
/// fused-row block limit.
fn packed4x8_wanted(dtype: DType, rows: usize, cols: usize, opts: &LoadOptions) -> bool {
    cpu::features().avx2
        && opts.build_quant_cache
        && is_packed4_dtype(dtype)
        && rows >= 8
        && cols > 0
        && cols.is_multiple_of(32)
        && cols / 32 <= MAX_BLOCKS_PER_ROW
}

fn load_mat_candidates(
    model: &ModelFile,
    candidates: &[String],
    allow_repack: bool,
    opts: &LoadOptions,
) -> Result<Option<Weight>, LoadError> {
    for name in candidates {
        if name.is_empty() || model.tensor(name).is_none() {
            continue;
        }
        return load_mat(model, name, allow_repack, opts).map(Some);
    }
    Ok(None)
}

fn load_vec(model: &ModelFile, name: &str) -> Result<LoadedVec, LoadError> {
    let entry = model.tensor(name).ok_or_else(|| LoadError::MissingTensor {
        name: name.to_string(),
    })?;
    if entry.shape.len() != 1 {
        return Err(LoadError::Shape {
            name: name.to_string(),
            message: "expected 1D tensor".to_string(),
        });
    }
    let dtype = entry.dtype;
    let elem = match dtype {
        DType::F32 => 4,
        DType::BF16 | DType::F16 => 2,
        other => {
            return Err(LoadError::Unsupported(format!(
                "{name}: dtype {other} is not a decodable vector"
            )));
        }
    };
    let count = entry.shape[0];
    let want = count.checked_mul(elem).ok_or_else(|| LoadError::Shape {
        name: name.to_string(),
        message: "size overflow".to_string(),
    })?;
    let payload_len = usize::try_from(entry.len).map_err(|_| LoadError::Shape {
        name: name.to_string(),
        message: "payload too large".to_string(),
    })?;
    if payload_len != want {
        return Err(LoadError::Shape {
            name: name.to_string(),
            message: format!("payload {payload_len} bytes, vector needs {want}"),
        });
    }
    let values = model.read_f32(name)?;
    if values.len() != count {
        return Err(LoadError::Shape {
            name: name.to_string(),
            message: format!("{} values, expected {count}", values.len()),
        });
    }
    Ok(LoadedVec {
        name: name.to_string(),
        dtype,
        values,
    })
}

fn load_vec_candidates(
    model: &ModelFile,
    candidates: &[String],
) -> Result<Option<LoadedVec>, LoadError> {
    for name in candidates {
        if name.is_empty() || model.tensor(name).is_none() {
            continue;
        }
        return load_vec(model, name).map(Some);
    }
    Ok(None)
}

/// Resolve the instance-level RoPE vectors, port of `updateInstanceRoPE`.
fn instance_rope(cfg: &ModelConfig) -> (Vec<f64>, f32, Option<Vec<f64>>, f32) {
    let mut head_dim = cfg.head_dim;
    if head_dim == 0 {
        head_dim = cfg
            .embedding_length
            .checked_div(cfg.head_count)
            .unwrap_or(0);
    }
    let mut rotary_dim = cfg.rotary_dim;
    if rotary_dim == 0 || rotary_dim > head_dim {
        rotary_dim = head_dim;
    }
    if !rotary_dim.is_multiple_of(2) {
        rotary_dim -= 1;
    }
    if rotary_dim == 0 {
        rotary_dim = head_dim;
    }

    let calc = |base: f64| -> (Vec<f64>, f32) {
        let base = if base <= 0.0 { 10_000.0 } else { base };
        let mut inv_freq = vec![0.0; rotary_dim / 2];
        for (i, slot) in inv_freq.iter_mut().enumerate() {
            let power = (2 * i) as f64 / rotary_dim as f64;
            *slot = 1.0 / gomath::pow(base, power);
        }
        let mut attn_scale = 1.0f64;
        if let Some(scaling) = &cfg.rope_scaling {
            attn_scale = mantle_model::apply_rope_scaling(
                &mut inv_freq,
                base,
                cfg.context_length as i64,
                Some(scaling),
            );
        }
        (inv_freq, attn_scale as f32)
    };

    let (inv_freq, attn_scale) = calc(cfg.rope_freq_base);
    if cfg.rope_freq_base_local == 0.0 || cfg.rope_freq_base_local == cfg.rope_freq_base {
        (inv_freq, attn_scale, None, attn_scale)
    } else {
        let (local_freq, local_scale) = calc(cfg.rope_freq_base_local);
        (inv_freq, attn_scale, Some(local_freq), local_scale)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use mantle_gemm::quant::{BuiltPacked4x8, BuiltQuantCache};
    use serde_json::{Map, Value, json};
    use std::path::PathBuf;

    fn model_dir() -> PathBuf {
        PathBuf::from(std::env::var("MANTLE_MCF_DIR").unwrap_or_else(|_| "/work/models/mcf".into()))
    }

    fn fixture_path() -> PathBuf {
        PathBuf::from(
            std::env::var("MANTLE_LOADER_FIXTURE")
                .unwrap_or_else(|_| "/work/apps/mantle/rust/fixtures/loader/loader.json".into()),
        )
    }

    fn bits32(value: f32) -> String {
        format!("0x{:08x}", value.to_bits())
    }

    fn bits64(value: f64) -> String {
        format!("0x{:016x}", value.to_bits())
    }

    fn f64_bits(values: &[f64]) -> Value {
        Value::Array(values.iter().map(|&v| Value::String(bits64(v))).collect())
    }

    fn opt_f64_bits(values: &Option<Vec<f64>>) -> Value {
        match values {
            Some(values) => f64_bits(values),
            None => Value::Array(Vec::new()),
        }
    }

    fn cache_kind(dtype: KvDtype) -> &'static str {
        match dtype {
            KvDtype::F32 => "f32",
            KvDtype::F16 => "f16",
            KvDtype::Q8 => "q8",
        }
    }

    fn weight_ref(field: &str, weight: &Weight) -> Value {
        json!({
            "field": field,
            "name": weight.name(),
            "dtype": format!("{}", weight.mat().dtype),
            "rows": weight.rows(),
            "cols": weight.cols(),
            "stride": weight.stride(),
        })
    }

    fn vec_ref(field: &str, vector: &LoadedVec) -> Value {
        json!({
            "field": field,
            "name": vector.name,
            "dtype": format!("{}", vector.dtype),
            "rows": 1,
            "cols": vector.values.len(),
            "stride": vector.values.len(),
        })
    }

    struct Fnv(u64);

    impl Fnv {
        fn new() -> Self {
            Self(14695981039346656037)
        }

        fn byte(&mut self, byte: u8) {
            self.0 ^= u64::from(byte);
            self.0 = self.0.wrapping_mul(1099511628211);
        }

        fn bytes(&mut self, bytes: &[u8]) {
            for &byte in bytes {
                self.byte(byte);
            }
        }

        fn u64(&mut self, value: u64) {
            self.bytes(&value.to_le_bytes());
        }

        fn u32(&mut self, value: u32) {
            self.bytes(&value.to_le_bytes());
        }

        fn sum(self) -> String {
            format!("{:016x}", self.0)
        }
    }

    fn quant_cache_fnv(cache: &BuiltQuantCache) -> String {
        let mut hash = Fnv::new();
        hash.u64(cache.blocks_per_row as u64);
        for &value in &cache.q {
            hash.byte(value as u8);
        }
        for &value in &cache.scales {
            hash.u32(value.to_bits());
        }
        hash.sum()
    }

    fn packed4_fnv(packed: &BuiltPacked4x8) -> String {
        let mut hash = Fnv::new();
        hash.u64(packed.groups as u64);
        hash.u64(packed.blocks_per_row as u64);
        hash.bytes(&packed.data);
        hash.sum()
    }

    fn layer_checksums(index: usize, layer: &Layer) -> Vec<Value> {
        let items: [(&str, Option<&Weight>); 8] = [
            ("attn_gate", layer.attn_gate.as_ref()),
            ("ffn_down", Some(&layer.ffn_down)),
            ("ffn_gate", Some(&layer.ffn_gate)),
            ("ffn_up", Some(&layer.ffn_up)),
            ("wk", layer.wk.as_ref()),
            ("wo", layer.wo.as_ref()),
            ("wq", layer.wq.as_ref()),
            ("wv", layer.wv.as_ref()),
        ];
        let mut out = Vec::new();
        for (field, weight) in items {
            let Some(weight) = weight else { continue };
            let mut object = Map::new();
            object.insert(
                "field".to_string(),
                Value::String(format!("layers.{index}.{field}")),
            );
            // The Go fixture always carries this key; it is empty because the
            // name is resolved separately in the tensor list.
            object.insert("name".to_string(), Value::String(String::new()));
            if let Some(cache) = weight.quant_cache() {
                object.insert(
                    "quant_cache_fnv".to_string(),
                    Value::String(quant_cache_fnv(cache)),
                );
                object.insert(
                    "quant_blocks_per_row".to_string(),
                    json!(cache.blocks_per_row),
                );
            }
            if let Some(packed) = weight.packed4() {
                object.insert(
                    "packed4_fnv".to_string(),
                    Value::String(packed4_fnv(packed)),
                );
                object.insert("packed4_groups".to_string(), json!(packed.groups));
                object.insert(
                    "packed4_blocks_per_row".to_string(),
                    json!(packed.blocks_per_row),
                );
            }
            if object.len() > 2 {
                out.push(Value::Object(object));
            }
        }
        out.sort_by(|a, b| {
            a["field"]
                .as_str()
                .unwrap_or_default()
                .cmp(b["field"].as_str().unwrap_or_default())
        });
        out
    }

    fn layer_manifest(layer: &Layer, cache_type: KvDtype) -> Value {
        let mut tensors = vec![vec_ref(
            &format!("layers.{}.attn_norm", layer.index),
            &layer.attn_norm,
        )];
        if let Some(norm) = &layer.post_attn_norm {
            tensors.push(vec_ref(
                &format!("layers.{}.post_attn_norm", layer.index),
                norm,
            ));
        }
        tensors.push(vec_ref(
            &format!("layers.{}.ffn_norm", layer.index),
            &layer.ffn_norm,
        ));
        if let Some(norm) = &layer.post_ffn_norm {
            tensors.push(vec_ref(
                &format!("layers.{}.post_ffn_norm", layer.index),
                norm,
            ));
        }
        if let Some(norm) = &layer.attn_q_norm {
            tensors.push(vec_ref(
                &format!("layers.{}.attn_q_norm", layer.index),
                norm,
            ));
        }
        if let Some(norm) = &layer.attn_k_norm {
            tensors.push(vec_ref(
                &format!("layers.{}.attn_k_norm", layer.index),
                norm,
            ));
        }
        if let Some(wq) = &layer.wq {
            tensors.push(weight_ref(&format!("layers.{}.wq", layer.index), wq));
        }
        if let Some(wk) = &layer.wk {
            tensors.push(weight_ref(&format!("layers.{}.wk", layer.index), wk));
        }
        if let Some(wv) = &layer.wv {
            tensors.push(weight_ref(&format!("layers.{}.wv", layer.index), wv));
        }
        if let Some(wo) = &layer.wo {
            tensors.push(weight_ref(&format!("layers.{}.wo", layer.index), wo));
        }
        if let Some(bias) = &layer.wq_bias {
            tensors.push(vec_ref(&format!("layers.{}.wq_bias", layer.index), bias));
        }
        if let Some(bias) = &layer.wk_bias {
            tensors.push(vec_ref(&format!("layers.{}.wk_bias", layer.index), bias));
        }
        if let Some(bias) = &layer.wv_bias {
            tensors.push(vec_ref(&format!("layers.{}.wv_bias", layer.index), bias));
        }
        if let Some(gate) = &layer.attn_gate {
            tensors.push(weight_ref(
                &format!("layers.{}.attn_gate", layer.index),
                gate,
            ));
        }
        // A fused gate+up tensor is split into two row views that keep the same
        // source name; Go emits gate, up, down for that case and gate, down, up
        // otherwise.
        let fused = layer.ffn_gate.name() == layer.ffn_up.name();
        tensors.push(weight_ref(
            &format!("layers.{}.ffn_gate", layer.index),
            &layer.ffn_gate,
        ));
        if fused {
            tensors.push(weight_ref(
                &format!("layers.{}.ffn_up", layer.index),
                &layer.ffn_up,
            ));
            tensors.push(weight_ref(
                &format!("layers.{}.ffn_down", layer.index),
                &layer.ffn_down,
            ));
        } else {
            tensors.push(weight_ref(
                &format!("layers.{}.ffn_down", layer.index),
                &layer.ffn_down,
            ));
            tensors.push(weight_ref(
                &format!("layers.{}.ffn_up", layer.index),
                &layer.ffn_up,
            ));
        }

        json!({
            "index": layer.index,
            "is_recurrent": layer.is_recurrent,
            "head_kv": layer.head_kv,
            "head_dim": layer.head_dim,
            "kv_head_dim": layer.kv_head_dim,
            "attn_type": layer.attn_type,
            "attn_window": layer.attn_window,
            "attn_scale_bits": bits32(layer.attn_scale),
            "no_rope": layer.no_rope,
            "fused_q_gate": layer.fused_q_gate,
            "value_from_key": layer.value_from_key,
            "apply_v_norm": layer.apply_v_norm,
            "shared_kv_source": layer.shared_kv_source.map_or(-1, |source| source as i64),
            "store_full_kv": layer.store_full_kv,
            "rope_inv_freq_bits": opt_f64_bits(&layer.rope_inv_freq),
            "rope_attn_scale_bits": bits32(layer.rope_attn_scale),
            "layer_scale_bits": bits32(layer.layer_scale),
            "ffn_activation": layer.ffn_activation,
            "kv_stride": layer.attn_cache.kv_stride(),
            "cache_len": layer.attn_cache.cache_len(),
            "cache_k": cache_kind(cache_type),
            "cache_v": cache_kind(cache_type),
            "tensors": tensors,
        })
    }

    fn manifest(file: &str, instance: &Instance) -> Value {
        let layers = instance
            .layers
            .iter()
            .map(|layer| layer_manifest(layer, instance.config.cache_type))
            .collect::<Vec<_>>();
        let mut checksums = Vec::new();
        for layer in instance.layers.iter().take(1) {
            checksums.extend(layer_checksums(layer.index, layer));
        }
        checksums.sort_by(|a, b| {
            a["field"]
                .as_str()
                .unwrap_or_default()
                .cmp(b["field"].as_str().unwrap_or_default())
        });
        json!({
            "file": file,
            "arch": instance.config.arch,
            "layer_count": instance.layers.len(),
            "max_context": instance.max_context,
            "hidden_size": instance.config.embedding_length,
            "ffn_length": instance.config.ffn_length,
            "head_count": instance.config.head_count,
            "head_dim": instance.config.head_dim,
            "rotary_dim": instance.config.rotary_dim,
            "max_head_kv": instance.max_head_kv,
            "max_q_dim": instance.max_q_dim,
            "max_kv_stride": instance.max_kv_stride,
            "vocab_size": instance.config.vocab_size,
            "rms_epsilon_bits": bits32(instance.rms_epsilon),
            "rope_freq_base_bits": bits64(instance.config.rope_freq_base),
            "rope_freq_base_local_bits": bits64(instance.config.rope_freq_base_local),
            "rope_scaling_type": instance
                .config
                .rope_scaling
                .as_ref()
                .map_or_else(String::new, |scaling| scaling.type_field.clone()),
            "rope_inv_freq_bits": f64_bits(&instance.rope_inv_freq),
            "rope_attn_scale_bits": bits32(instance.rope_attn_scale),
            "rope_inv_freq_local_bits": opt_f64_bits(&instance.rope_inv_freq_local),
            "rope_attn_scale_local_bits": bits32(instance.rope_attn_scale_local),
            "mup_scale_bits": bits32(instance.mu_p_scale),
            "rope_local_only": instance.rope_local_only,
            "layer_types": instance.config.layer_types,
            "embeddings": weight_ref("", &instance.embeddings),
            "output_norm": vec_ref("", &instance.output_norm),
            "output": weight_ref("", &instance.output),
            "layers": layers,
            "checksums": checksums,
        })
    }

    fn load(file: &str) -> Option<Instance> {
        let path = model_dir().join(file);
        if !path.exists() {
            return None;
        }
        Some(load_model(&path, 0, &LoadOptions::default()).expect("load model"))
    }

    fn first_difference(left: &Value, right: &Value, path: &str) -> Option<String> {
        match (left, right) {
            (Value::Object(a), Value::Object(b)) => {
                for (key, value) in a {
                    match b.get(key) {
                        Some(other) => {
                            if let Some(diff) =
                                first_difference(value, other, &format!("{path}.{key}"))
                            {
                                return Some(diff);
                            }
                        }
                        None => return Some(format!("{path}.{key}: missing on the right")),
                    }
                }
                for key in b.keys() {
                    if !a.contains_key(key) {
                        return Some(format!("{path}.{key}: missing on the left"));
                    }
                }
                None
            }
            (Value::Array(a), Value::Array(b)) => {
                if a.len() != b.len() {
                    return Some(format!("{path}: array length {} vs {}", a.len(), b.len()));
                }
                for (index, (value, other)) in a.iter().zip(b).enumerate() {
                    if let Some(diff) = first_difference(value, other, &format!("{path}[{index}]"))
                    {
                        return Some(diff);
                    }
                }
                None
            }
            _ => {
                if left == right {
                    None
                } else {
                    Some(format!("{path}: {left} != {right}"))
                }
            }
        }
    }

    #[test]
    fn dense_loader_matches_go_fixture() {
        let path = fixture_path();
        if !path.exists() {
            eprintln!("skip: {} not generated", path.display());
            return;
        }
        let text = std::fs::read_to_string(&path).expect("read loader fixture");
        let fixture: Value = serde_json::from_str(&text).expect("parse loader fixture");
        let models = fixture["models"].as_array().expect("models array");
        let mut compared = 0;
        for expected in models {
            let file = expected["file"].as_str().expect("model file");
            let Some(instance) = load(file) else {
                eprintln!("skip: {file} not present");
                continue;
            };
            let ours = manifest(file, &instance);
            if let Some(diff) = first_difference(&ours, expected, "") {
                panic!("fixture mismatch for {file}: {diff}");
            }
            compared += 1;
        }
        eprintln!("compared {compared} loader fixtures");
    }

    #[test]
    fn loads_qwen3_bf16_dense_tensors() {
        let Some(instance) = load("Qwen3-0.6B.mcf") else {
            return;
        };
        assert_eq!(instance.config.arch, "qwen3");
        assert_eq!(instance.layers.len(), 28);
        assert_eq!(instance.max_context, 40960);
        assert_eq!(instance.config.head_count, 16);
        assert_eq!(instance.config.head_dim, 128);
        assert_eq!(instance.max_head_kv, 8);
        assert_eq!(instance.embeddings.name(), "model.embed_tokens.weight");
        assert_eq!(instance.output.name(), "lm_head.weight");
        let layer = &instance.layers[0];
        let wq = layer.wq.as_ref().expect("q_proj");
        assert_eq!(wq.name(), "model.layers.0.self_attn.q_proj.weight");
        assert_eq!((wq.rows(), wq.cols()), (2048, 1024));
        assert!(layer.attn_q_norm.is_some());
        assert!(layer.attn_k_norm.is_some());
        assert!(layer.attn_cache.kv_stride() == 1024);
        // bf16 weights carry no load-time cache.
        assert!(wq.quant_cache().is_none());
        assert!(wq.packed4().is_none());
    }

    #[test]
    fn qwen3_k4_builds_packed4_but_not_int8_caches() {
        let Some(instance) = load("Qwen3-0.6B.k4.mcf") else {
            return;
        };
        let layer = &instance.layers[0];
        let wq = layer.wq.as_ref().expect("q_proj");
        assert_eq!(format!("{}", wq.mat().dtype), "k4");
        assert!(wq.quant_cache().is_none());
        let packed = wq.packed4().expect("q_proj packed4");
        assert_eq!(packed.groups, 256);
        assert_eq!(packed.blocks_per_row, 32);
        // The embedding is loaded with allowRepack == false: raw payload only.
        assert!(instance.embeddings.packed4().is_none());
        assert!(instance.embeddings.quant_cache().is_none());
    }

    #[test]
    fn minicpm5_k4m_builds_int8_cache_for_k6_and_repack_for_k4() {
        let Some(instance) = load("MiniCPM5-2B.k4m.mcf") else {
            return;
        };
        assert_eq!(instance.config.arch, "llama");
        assert_eq!(instance.layers.len(), 42);
        assert_eq!(instance.max_context, 131072);
        assert_eq!(instance.max_head_kv, 2);
        let layer = &instance.layers[0];
        assert_eq!(
            format!("{}", layer.wv.as_ref().expect("wv").mat().dtype),
            "k6"
        );
        assert!(layer.wv.as_ref().expect("wv").quant_cache().is_some());
        assert!(layer.ffn_down.quant_cache().is_some());
        assert!(layer.ffn_gate.packed4().is_some());
        // The lm_head is k6, so it also gets an int8 cache.
        assert_eq!(format!("{}", instance.output.mat().dtype), "k6");
        assert!(instance.output.quant_cache().is_some());
    }

    #[test]
    fn missing_tensor_error_names_the_tensor() {
        let Some(instance) = load("Qwen3-0.6B.mcf") else {
            return;
        };
        let path = model_dir().join("Qwen3-0.6B.mcf");
        let model = ModelFile::map(&path).expect("map model");
        let err = load_mat(&model, "model.nope.weight", false, &LoadOptions::default())
            .expect_err("missing tensor must fail");
        match err {
            LoadError::MissingTensor { name } => assert_eq!(name, "model.nope.weight"),
            other => panic!("unexpected error: {other}"),
        }
        // Keep the loaded instance alive so the mapping stays mapped while the
        // second mapping is opened and used.
        assert_eq!(instance.layers.len(), 28);
    }

    #[test]
    fn unsupported_architecture_is_typed() {
        let spec = ArchSpec {
            name: "gemma3_text".to_string(),
            ..ArchSpec::default()
        };
        assert!(matches!(
            ensure_supported_arch(&spec),
            Err(LoadError::Unsupported(_))
        ));
        let ok = ArchSpec {
            name: "llama".to_string(),
            ..ArchSpec::default()
        };
        assert!(ensure_supported_arch(&ok).is_ok());
    }

    #[test]
    fn non_attention_layer_types_are_rejected() {
        assert!(is_non_attention_layer_type("linear_attention"));
        assert!(is_non_attention_layer_type("conv"));
        assert!(!is_non_attention_layer_type("full_attention"));
        assert!(!is_non_attention_layer_type("sliding_attention"));
    }

    #[test]
    fn instance_rope_matches_one_over_sqrt_scale_and_known_frequencies() {
        let config = ModelConfig {
            arch: "test".to_string(),
            block_count: 2,
            embedding_length: 1024,
            ffn_length: 3072,
            head_count: 16,
            head_dim: 128,
            rotary_dim: 128,
            head_count_kv: vec![8, 8],
            rms_epsilon: 1e-6,
            rope_freq_base: 1_000_000.0,
            rope_freq_base_local: 1_000_000.0,
            rope_scaling: None,
            context_length: 40960,
            vocab_size: 151936,
            sliding_window: 0,
            layer_types: Vec::new(),
            attention_bias: false,
            hidden_act: String::new(),
            cache_type: KvDtype::F32,
        };
        let (inv, scale, local, local_scale) = instance_rope(&config);
        assert_eq!(inv.len(), 64);
        assert_eq!(scale.to_bits(), 1.0f32.to_bits());
        assert!(local.is_none());
        assert_eq!(local_scale.to_bits(), 1.0f32.to_bits());
        // Qwen3-0.6B's loader fixture pins these bits.
        assert_eq!(bits64(inv[0]), "0x3ff0000000000000");
        let expected_last = 1.0 / gomath::pow(1_000_000.0, 126.0 / 128.0);
        assert_eq!(inv[63].to_bits(), expected_last.to_bits());
    }
}
