//! CPU reference and weight loader for the DFlash 2 sidecar speculative drafter.
//!
//! DFlash 2 pairs a 5-layer (or N-layer) block-diffusion transformer using
//! two-tap grouped dynamic convolutions and sliding-window causal GQA with a
//! bilinear path selector (`candidate_selector`) over the target's top-K logits.
//! Keeping a pure-CPU driver in `mantle-engine` lets CI validate checkpoint
//! loading and numerical parity against `oracle/dflash2/` without requiring
//! a CUDA device.

use std::cmp::Ordering;

use mantle_model::sidecar::DFlash2Config;
pub use mantle_model::sidecar::SelectorSoftcapMode;
use mantle_ops::activations::{exact_silu, fast_softcap, softcap};
use mantle_ops::norm::rms_norm;
use mantle_ops::rope::apply_rope;

use crate::forward::{ForwardError, embed_row, matvec, quant_blocks_of, shape_error};
use crate::loader::{LoadError, LoadOptions, load_f32_table, load_mat, load_raw_weight, load_vec};
use crate::model::ModelFile;
use crate::runtime::{LoadedVec, Weight};

/// Maximum dynamic convolution kernel size supported by `grouped_dynamic_conv2`.
const DFLASH2_CONV_KERNEL_SIZE: usize = 2;

/// Validated, device-independent weights for a single DFlash 2 decoder layer.
#[derive(Clone, Debug)]
pub struct DFlash2LayerWeights {
    pub index: usize,
    pub input_layernorm: LoadedVec,
    pub post_attention_layernorm: LoadedVec,
    pub attention_conv_base_kernel: LoadedVec,
    pub attention_conv_kernel_projection: Weight,
    pub q_proj: Weight,
    pub k_proj: Weight,
    pub v_proj: Weight,
    pub o_proj: Weight,
    pub q_norm: LoadedVec,
    pub k_norm: LoadedVec,
    pub mlp_conv_base_kernel: LoadedVec,
    pub mlp_conv_kernel_projection: Weight,
    pub gate_proj: Weight,
    pub up_proj: Weight,
    pub down_proj: Weight,
}

/// Validated weights for a `DFlash2DraftModel` checkpoint.
///
/// Both `CpuDFlash2` and the CUDA `DeviceDFlash2` drafter consume this struct
/// so weight discovery, shape checks, and codebook raw-loading happen once.
#[derive(Clone, Debug)]
pub struct DFlash2Weights {
    pub fc: Weight,
    pub hidden_norm: LoadedVec,
    pub norm: LoadedVec,
    pub embed_tokens: Option<Weight>,
    pub layers: Vec<DFlash2LayerWeights>,
    pub hidden_projection: Weight,
    pub predecessor_codebook: Weight,
    pub successor_codebook: Weight,
}

#[derive(Clone, Copy, Debug)]
pub struct ResolvedDFlash2Dims {
    pub hidden: usize,
    pub intermediate: usize,
    pub num_layers: usize,
    pub num_heads: usize,
    pub num_kv_heads: usize,
    pub head_dim: usize,
    pub q_dim: usize,
    pub kv_dim: usize,
    pub vocab_size: usize,
    pub block_size: usize,
    pub mask_token_id: usize,
    pub conv_group_size: usize,
    pub conv_groups: usize,
    pub selector_rank: usize,
    pub selector_top_k: usize,
    pub num_taps: usize,
    pub sliding_window: usize,
    pub rotary_half: usize,
    pub rope_theta: f64,
    pub rms_eps: f32,
    pub output_multiplier: f32,
    pub final_logit_softcap: f32,
    pub is_causal: bool,
    pub selector_softcap_mode: SelectorSoftcapMode,
}

fn positive_usize(val: i64, field: &str) -> Result<usize, LoadError> {
    if val <= 0 {
        return Err(LoadError::Shape {
            name: "dflash2.config".to_string(),
            message: format!("{field} must be positive, got {val}"),
        });
    }
    usize::try_from(val).map_err(|_| LoadError::Shape {
        name: "dflash2.config".to_string(),
        message: format!("{field} overflows usize: {val}"),
    })
}

pub fn resolve_dflash2_dims(cfg: &DFlash2Config) -> Result<ResolvedDFlash2Dims, LoadError> {
    let hidden = positive_usize(cfg.hidden_size, "hidden_size")?;
    let intermediate = positive_usize(cfg.intermediate_size, "intermediate_size")?;
    let num_layers = positive_usize(cfg.num_hidden_layers, "num_hidden_layers")?;
    let num_heads = positive_usize(cfg.num_attention_heads, "num_attention_heads")?;
    let num_kv_heads = positive_usize(cfg.num_key_value_heads, "num_key_value_heads")?;
    if !num_heads.is_multiple_of(num_kv_heads) {
        return Err(LoadError::Shape {
            name: "dflash2.config".to_string(),
            message: format!(
                "num_attention_heads ({num_heads}) must be divisible by num_key_value_heads ({num_kv_heads})"
            ),
        });
    }
    let head_dim = if cfg.head_dim > 0 {
        positive_usize(cfg.head_dim, "head_dim")?
    } else {
        if !hidden.is_multiple_of(num_heads) {
            return Err(LoadError::Shape {
                name: "dflash2.config".to_string(),
                message: "hidden_size must be divisible by num_attention_heads".to_string(),
            });
        }
        hidden / num_heads
    };
    if !head_dim.is_multiple_of(2) {
        return Err(LoadError::Shape {
            name: "dflash2.config".to_string(),
            message: format!("head_dim ({head_dim}) must be even"),
        });
    }
    let vocab_size = positive_usize(cfg.vocab_size, "vocab_size")?;
    if cfg.draft_vocab_size != 0 && cfg.draft_vocab_size != cfg.vocab_size {
        return Err(LoadError::Unsupported(format!(
            "DFlash2 reduced draft_vocab_size ({}) is unsupported",
            cfg.draft_vocab_size
        )));
    }
    let block_size = positive_usize(cfg.block_size, "block_size")?;
    if block_size < 2 {
        return Err(LoadError::Shape {
            name: "dflash2.config".to_string(),
            message: format!("block_size ({block_size}) must be at least 2"),
        });
    }
    if cfg.mask_token_id < 0 || (cfg.mask_token_id as usize) >= vocab_size {
        return Err(LoadError::Shape {
            name: "dflash2.config".to_string(),
            message: format!(
                "mask_token_id ({}) out of range 0..{vocab_size}",
                cfg.mask_token_id
            ),
        });
    }
    let mask_token_id = cfg.mask_token_id as usize;
    let conv_kernel_size = if cfg.conv_kernel_size > 0 {
        positive_usize(cfg.conv_kernel_size, "conv_kernel_size")?
    } else {
        DFLASH2_CONV_KERNEL_SIZE
    };
    if conv_kernel_size != DFLASH2_CONV_KERNEL_SIZE {
        return Err(LoadError::Unsupported(format!(
            "DFlash2 conv_kernel_size={conv_kernel_size} is unsupported (expected {DFLASH2_CONV_KERNEL_SIZE})"
        )));
    }
    let conv_group_size = positive_usize(cfg.conv_group_size, "conv_group_size")?;
    if !hidden.is_multiple_of(conv_group_size) {
        return Err(LoadError::Shape {
            name: "dflash2.config".to_string(),
            message: format!(
                "hidden_size ({hidden}) must be divisible by conv_group_size ({conv_group_size})"
            ),
        });
    }
    let selector_rank = positive_usize(cfg.selector_rank, "selector_rank")?;
    let selector_top_k = positive_usize(cfg.selector_top_k, "selector_top_k")?;
    if selector_top_k > vocab_size {
        return Err(LoadError::Shape {
            name: "dflash2.config".to_string(),
            message: format!("selector_top_k ({selector_top_k}) exceeds vocab_size ({vocab_size})"),
        });
    }
    if cfg.target_layer_ids.is_empty() {
        return Err(LoadError::Shape {
            name: "dflash2.config".to_string(),
            message: "target_layer_ids must not be empty".to_string(),
        });
    }
    if cfg.attention_bias {
        return Err(LoadError::Unsupported(
            "DFlash2 attention_bias=true is unsupported".to_string(),
        ));
    }
    if cfg.attention_sink_bias {
        return Err(LoadError::Unsupported(
            "DFlash2 attention_sink_bias=true is unsupported".to_string(),
        ));
    }
    if !cfg.hidden_act.is_empty() && cfg.hidden_act != "silu" {
        return Err(LoadError::Unsupported(format!(
            "DFlash2 hidden_act {:?} is unsupported (expected silu)",
            cfg.hidden_act
        )));
    }
    if let Some(scale) = cfg.attention_value_scale
        && (scale - 1.0).abs() > 1e-6
    {
        return Err(LoadError::Unsupported(format!(
            "DFlash2 attention_value_scale={scale} is unsupported"
        )));
    }

    let rope_theta = if cfg.rope_theta > 0.0 {
        cfg.rope_theta
    } else if let Some(params) = &cfg.rope_parameters
        && params.rope_theta > 0.0
    {
        params.rope_theta
    } else {
        10_000.0
    };

    let partial = if cfg.partial_rotary_factor > 0.0 && cfg.partial_rotary_factor < 1.0 {
        cfg.partial_rotary_factor
    } else if let Some(params) = &cfg.rope_parameters
        && params.partial_rotary_factor > 0.0
        && params.partial_rotary_factor < 1.0
    {
        params.partial_rotary_factor
    } else {
        1.0
    };
    let mut rotary_dim = ((head_dim as f64) * partial).round() as usize;
    rotary_dim = rotary_dim.clamp(2, head_dim);
    if !rotary_dim.is_multiple_of(2) {
        rotary_dim -= 1;
    }

    let sliding_window = if (cfg.use_sliding_window
        || cfg.layer_types.iter().any(|t| t == "sliding_attention")
        || cfg.layer_types.is_empty())
        && cfg.sliding_window > 0
    {
        usize::try_from(cfg.sliding_window).map_err(|_| LoadError::Shape {
            name: "dflash2.config".to_string(),
            message: "sliding_window overflows usize".to_string(),
        })?
    } else {
        0
    };

    let rms_eps = if cfg.rms_norm_eps > 0.0 && cfg.rms_norm_eps.is_finite() {
        cfg.rms_norm_eps as f32
    } else {
        1e-6
    };
    let output_multiplier = if cfg.output_multiplier != 0.0 && cfg.output_multiplier.is_finite() {
        cfg.output_multiplier as f32
    } else {
        1.0
    };
    let final_logit_softcap = cfg
        .final_logit_softcapping
        .filter(|&v| v.is_finite() && v > 0.0)
        .map_or(0.0, |v| v as f32);

    Ok(ResolvedDFlash2Dims {
        hidden,
        intermediate,
        num_layers,
        num_heads,
        num_kv_heads,
        head_dim,
        q_dim: num_heads * head_dim,
        kv_dim: num_kv_heads * head_dim,
        vocab_size,
        block_size,
        mask_token_id,
        conv_group_size,
        conv_groups: hidden / conv_group_size,
        selector_rank,
        selector_top_k,
        num_taps: cfg.target_layer_ids.len(),
        sliding_window,
        rotary_half: rotary_dim / 2,
        rope_theta,
        rms_eps,
        output_multiplier,
        final_logit_softcap,
        is_causal: cfg.is_causal,
        selector_softcap_mode: cfg.selector_softcap_mode,
    })
}

fn check_weight_dims(w: &Weight, rows: usize, cols: usize) -> Result<(), LoadError> {
    if w.rows() != rows || w.cols() != cols {
        return Err(LoadError::Shape {
            name: w.name().to_string(),
            message: format!(
                "has shape [{}, {}], expected [{rows}, {cols}]",
                w.rows(),
                w.cols()
            ),
        });
    }
    Ok(())
}

/// Callback used during stochastic DFlash 2 drafting to draw one token from
/// sparse `(token_id, candidate_score)` pairs while recording probabilities.
pub type DFlash2CandidateSampler<'a> = &'a mut dyn FnMut(&[(usize, f32)]) -> i32;

fn load_checked_mat(
    model: &ModelFile,
    name: &str,
    rows: usize,
    cols: usize,
    allow_repack: bool,
    opts: &LoadOptions,
) -> Result<Weight, LoadError> {
    let w = load_mat(model, name, allow_repack, opts)?;
    check_weight_dims(&w, rows, cols)?;
    Ok(w)
}

fn load_checked_norm(
    model: &ModelFile,
    name: &str,
    len: usize,
    use_gemma_norm: bool,
) -> Result<LoadedVec, LoadError> {
    let mut vec = load_vec(model, name)?;
    if vec.values.len() != len {
        return Err(LoadError::Shape {
            name: name.to_string(),
            message: format!("has {} elements, expected {len}", vec.values.len()),
        });
    }
    if use_gemma_norm {
        for v in &mut vec.values {
            *v += 1.0;
        }
    }
    Ok(vec)
}

fn load_checked_raw_codebook(
    model: &ModelFile,
    name: &str,
    vocab: usize,
    rank: usize,
) -> Result<Weight, LoadError> {
    let w = load_raw_weight(model, name)?;
    check_weight_dims(&w, vocab, rank)?;
    Ok(w)
}

/// Loads all DFlash 2 drafter tensors from `model` and validates their shapes
/// against `cfg`.
///
/// Uses `load_f32_table` for the 3D `base_kernel` `[2, 2, H]` tensors (which
/// would fail 2D matrix rank checks) and `load_raw_weight` for the large
/// `[V, rank]` selector codebooks so host quant caches are never built for them.
pub fn load_dflash2_weights(
    model: &ModelFile,
    cfg: &DFlash2Config,
    opts: &LoadOptions,
) -> Result<DFlash2Weights, LoadError> {
    let d = resolve_dflash2_dims(cfg)?;
    let taps_dim = d.num_taps * d.hidden;
    let dyn_rows = 4 * d.conv_groups;

    let fc = load_checked_mat(model, "fc.weight", d.hidden, taps_dim, true, opts)?;
    let hidden_norm = load_checked_norm(model, "hidden_norm.weight", d.hidden, cfg.use_gemma_norm)?;
    let norm = load_checked_norm(model, "norm.weight", d.hidden, cfg.use_gemma_norm)?;

    let embed_tokens = if cfg.has_embed_tokens {
        let name = if model.tensor("embed_tokens.weight").is_some() {
            "embed_tokens.weight"
        } else {
            "model.embed_tokens.weight"
        };
        let w = load_raw_weight(model, name)?;
        check_weight_dims(&w, d.vocab_size, d.hidden)?;
        Some(w)
    } else {
        None
    };

    let mut layers = Vec::with_capacity(d.num_layers);
    for l in 0..d.num_layers {
        let p = format!("layers.{l}.");
        let input_layernorm = load_checked_norm(
            model,
            &format!("{p}input_layernorm.weight"),
            d.hidden,
            cfg.use_gemma_norm,
        )?;
        let post_attention_layernorm = load_checked_norm(
            model,
            &format!("{p}post_attention_layernorm.weight"),
            d.hidden,
            cfg.use_gemma_norm,
        )?;
        let attention_conv_base_kernel = load_f32_table(
            model,
            &format!("{p}attention_conv.base_kernel"),
            &[2, 2, d.hidden],
        )?;
        let attention_conv_kernel_projection = load_checked_mat(
            model,
            &format!("{p}attention_conv.kernel_projection.weight"),
            dyn_rows,
            d.hidden,
            true,
            opts,
        )?;
        let q_proj = load_checked_mat(
            model,
            &format!("{p}self_attn.q_proj.weight"),
            d.q_dim,
            d.hidden,
            true,
            opts,
        )?;
        let k_proj = load_checked_mat(
            model,
            &format!("{p}self_attn.k_proj.weight"),
            d.kv_dim,
            d.hidden,
            true,
            opts,
        )?;
        let v_proj = load_checked_mat(
            model,
            &format!("{p}self_attn.v_proj.weight"),
            d.kv_dim,
            d.hidden,
            true,
            opts,
        )?;
        let o_proj = load_checked_mat(
            model,
            &format!("{p}self_attn.o_proj.weight"),
            d.hidden,
            d.q_dim,
            true,
            opts,
        )?;
        let q_norm = load_checked_norm(
            model,
            &format!("{p}self_attn.q_norm.weight"),
            d.head_dim,
            cfg.use_gemma_norm,
        )?;
        let k_norm = load_checked_norm(
            model,
            &format!("{p}self_attn.k_norm.weight"),
            d.head_dim,
            cfg.use_gemma_norm,
        )?;
        let mlp_conv_base_kernel = load_f32_table(
            model,
            &format!("{p}mlp_conv.base_kernel"),
            &[2, 2, d.hidden],
        )?;
        let mlp_conv_kernel_projection = load_checked_mat(
            model,
            &format!("{p}mlp_conv.kernel_projection.weight"),
            dyn_rows,
            d.hidden,
            true,
            opts,
        )?;
        let gate_proj = load_checked_mat(
            model,
            &format!("{p}mlp.gate_proj.weight"),
            d.intermediate,
            d.hidden,
            true,
            opts,
        )?;
        let up_proj = load_checked_mat(
            model,
            &format!("{p}mlp.up_proj.weight"),
            d.intermediate,
            d.hidden,
            true,
            opts,
        )?;
        let down_proj = load_checked_mat(
            model,
            &format!("{p}mlp.down_proj.weight"),
            d.hidden,
            d.intermediate,
            true,
            opts,
        )?;

        layers.push(DFlash2LayerWeights {
            index: l,
            input_layernorm,
            post_attention_layernorm,
            attention_conv_base_kernel,
            attention_conv_kernel_projection,
            q_proj,
            k_proj,
            v_proj,
            o_proj,
            q_norm,
            k_norm,
            mlp_conv_base_kernel,
            mlp_conv_kernel_projection,
            gate_proj,
            up_proj,
            down_proj,
        });
    }

    let hidden_projection = load_checked_mat(
        model,
        "candidate_selector.hidden_projection.weight",
        d.selector_rank,
        d.hidden,
        true,
        opts,
    )?;
    let predecessor_codebook = load_checked_raw_codebook(
        model,
        "candidate_selector.predecessor_codebook",
        d.vocab_size,
        d.selector_rank,
    )?;
    let successor_codebook = load_checked_raw_codebook(
        model,
        "candidate_selector.successor_codebook",
        d.vocab_size,
        d.selector_rank,
    )?;

    Ok(DFlash2Weights {
        fc,
        hidden_norm,
        norm,
        embed_tokens,
        layers,
        hidden_projection,
        predecessor_codebook,
        successor_codebook,
    })
}

/// Output of one DFlash 2 CPU block draft pass (`n` proposed tokens plus per-slot
/// candidate selector diagnostics).
#[derive(Clone, Debug)]
pub struct DFlash2DraftResult {
    pub proposed: Vec<i32>,
    pub candidate_ids: Vec<Vec<i32>>,
    pub unary_logits: Vec<Vec<f32>>,
    pub scores: Vec<Vec<f32>>,
    pub logprobs: Vec<Vec<f32>>,
}

#[cfg(test)]
#[derive(Clone, Debug, Default)]
struct DFlash2LayerTrace {
    attn_conv_prepare: Vec<f32>,
    attn_out: Vec<f32>,
    attn_conv_finish: Vec<f32>,
    post_attn: Vec<f32>,
    mlp_conv_prepare: Vec<f32>,
    mlp_out: Vec<f32>,
    mlp_conv_finish: Vec<f32>,
    output: Vec<f32>,
}

#[cfg(test)]
#[derive(Clone, Debug, Default)]
struct DFlash2Trace {
    block_input: Vec<f32>,
    layers: Vec<DFlash2LayerTrace>,
    final_norm: Vec<f32>,
    h_sel: Vec<f32>,
}

/// Pure-CPU reference implementation of `DFlash2DraftModel`.
///
/// Mirrors the exact tap projection, two-tap grouped dynamic convolution,
/// NeoX RoPE, causal SWA GQA, and sequential bilinear candidate path selector
/// used by the CUDA backend.
pub struct CpuDFlash2 {
    config: DFlash2Config,
    dims: ResolvedDFlash2Dims,
    weights: DFlash2Weights,
    rope_inv_freq: Vec<f64>,
    cache_len: usize,
    is_ring: bool,
    kv_k: Vec<Vec<f32>>,
    kv_v: Vec<Vec<f32>>,
    pos: usize,
    valid_start: usize,
    quant_q16: Vec<i16>,
    quant_scales: Vec<f32>,
}

fn load_err_to_forward(err: LoadError) -> ForwardError {
    ForwardError::Shape {
        tensor: "dflash2".to_string(),
        message: err.to_string(),
    }
}

fn grouped_dynamic_conv2_cpu(
    x: &[f32],
    base_kernel: &[f32],
    dyn_w: &[f32],
    rows: usize,
    hidden: usize,
    group_size: usize,
    stage: usize,
) -> Vec<f32> {
    let groups = hidden / group_size;
    let mut out = vec![0.0f32; rows * hidden];
    let base0 = &base_kernel[(stage * 2) * hidden..(stage * 2 + 1) * hidden];
    let base1 = &base_kernel[(stage * 2 + 1) * hidden..(stage * 2 + 2) * hidden];
    for t in 0..rows {
        let dyn0 = &dyn_w[(t * 4 + stage * 2) * groups..(t * 4 + stage * 2 + 1) * groups];
        let dyn1 = &dyn_w[(t * 4 + stage * 2 + 1) * groups..(t * 4 + stage * 2 + 2) * groups];
        let cur = &x[t * hidden..(t + 1) * hidden];
        let prev = if t > 0 {
            Some(&x[(t - 1) * hidden..t * hidden])
        } else {
            None
        };
        let out_row = &mut out[t * hidden..(t + 1) * hidden];
        for c in 0..hidden {
            let g = c / group_size;
            let p = prev.map_or(0.0, |row| row[c]);
            out_row[c] = (base0[c] + dyn0[g]) * cur[c] + (base1[c] + dyn1[g]) * p;
        }
    }
    out
}

fn log_softmax_f32(scores: &[f32]) -> Vec<f32> {
    let max_s = scores.iter().copied().fold(f32::NEG_INFINITY, f32::max);
    let mut sum = 0.0f64;
    for &s in scores {
        sum += (f64::from(s) - f64::from(max_s)).exp();
    }
    let log_sum = sum.ln();
    scores
        .iter()
        .map(|&s| (f64::from(s) - f64::from(max_s) - log_sum) as f32)
        .collect()
}

fn topk_row_indices(row: &[f32], k: usize) -> Vec<usize> {
    let mut indexed: Vec<(usize, f32)> = row.iter().copied().enumerate().collect();
    indexed.sort_by(|&(ia, va), &(ib, vb)| {
        let ord = match (va.is_nan(), vb.is_nan()) {
            (true, true) => Ordering::Equal,
            (true, false) => Ordering::Greater,
            (false, true) => Ordering::Less,
            (false, false) => vb.total_cmp(&va),
        };
        ord.then_with(|| ia.cmp(&ib))
    });
    indexed.into_iter().take(k).map(|(idx, _)| idx).collect()
}

impl CpuDFlash2 {
    /// Builds a CPU DFlash 2 drafter from validated config and weights.
    pub fn new(config: DFlash2Config, weights: DFlash2Weights) -> Result<Self, ForwardError> {
        let dims = resolve_dflash2_dims(&config).map_err(load_err_to_forward)?;
        if weights.layers.len() != dims.num_layers {
            return Err(shape_error(
                "dflash2.layers",
                format!(
                    "got {} layers, config expects {}",
                    weights.layers.len(),
                    dims.num_layers
                ),
            ));
        }

        let mut max_blocks = quant_blocks_of(&weights.fc)?;
        max_blocks = max_blocks.max(quant_blocks_of(&weights.hidden_projection)?);
        for layer in &weights.layers {
            for w in [
                &layer.attention_conv_kernel_projection,
                &layer.q_proj,
                &layer.k_proj,
                &layer.v_proj,
                &layer.o_proj,
                &layer.mlp_conv_kernel_projection,
                &layer.gate_proj,
                &layer.up_proj,
                &layer.down_proj,
            ] {
                max_blocks = max_blocks.max(quant_blocks_of(w)?);
            }
        }
        let max_cols = (max_blocks * 32)
            .max(dims.hidden)
            .max(dims.intermediate)
            .max(dims.q_dim)
            .max(dims.num_taps * dims.hidden);

        let rope_inv_freq: Vec<f64> = (0..dims.rotary_half)
            .map(|i| {
                1.0 / dims
                    .rope_theta
                    .powf((2 * i) as f64 / (dims.rotary_half * 2) as f64)
            })
            .collect();

        let (cache_len, is_ring) = if dims.sliding_window > 0 {
            (dims.sliding_window, true)
        } else {
            let cap = if config.max_position_embeddings > 0 {
                (config.max_position_embeddings as usize).min(4096)
            } else {
                2048
            };
            (cap, false)
        };
        let kv_elems = cache_len * dims.kv_dim;
        let kv_k = vec![vec![0.0f32; kv_elems]; dims.num_layers];
        let kv_v = vec![vec![0.0f32; kv_elems]; dims.num_layers];

        Ok(Self {
            config,
            dims,
            weights,
            rope_inv_freq,
            cache_len,
            is_ring,
            kv_k,
            kv_v,
            pos: 0,
            valid_start: 0,
            quant_q16: vec![0i16; max_cols],
            quant_scales: vec![0.0f32; max_cols.div_ceil(32) + 1],
        })
    }

    /// Returns the number of committed target tokens ingested into the draft KV cache.
    pub fn position(&self) -> usize {
        self.pos
    }

    /// Returns the parsed DFlash 2 config.
    pub fn config(&self) -> &DFlash2Config {
        &self.config
    }

    /// Resets the drafter position back to `0`.
    pub fn reset(&mut self) {
        self.pos = 0;
        self.valid_start = 0;
    }

    /// Rewinds the drafter position to `pos` when `pos < self.pos`.
    ///
    /// For ring caches that have wrapped past `cache_len`, `valid_start`
    /// clamps subsequent prefix attention to intact slots `[valid_start..pos)`
    /// (or empty when `pos <= valid_start`).
    pub fn truncate(&mut self, pos: usize) {
        if pos < self.pos {
            self.pos = pos;
            if self.valid_start > pos {
                self.valid_start = pos;
            }
        }
    }

    fn ensure_kv_capacity(&mut self, min_rows: usize) {
        if self.is_ring || min_rows <= self.cache_len {
            return;
        }
        let new_len = min_rows.next_power_of_two();
        let new_elems = new_len * self.dims.kv_dim;
        for (k, v) in self.kv_k.iter_mut().zip(self.kv_v.iter_mut()) {
            k.resize(new_elems, 0.0);
            v.resize(new_elems, 0.0);
        }
        self.cache_len = new_len;
    }

    /// Projects `seq_len` target hidden tap vectors (ordered as `cfg.target_layer_ids`)
    /// through `fc` + `hidden_norm`, then stores per-layer K (after `k_norm` + NeoX RoPE)
    /// and V into the draft KV cache starting at `start_pos`.
    ///
    /// Returns the `[seq_len, hidden]` `projected_target_hidden` tensor.
    pub fn ingest_taps(
        &mut self,
        taps: &[&[f32]],
        start_pos: usize,
        seq_len: usize,
    ) -> Result<Vec<f32>, ForwardError> {
        if seq_len == 0 {
            return Ok(Vec::new());
        }
        if start_pos != self.pos {
            return Err(shape_error(
                "dflash2.ingest_taps",
                format!("expected start_pos {}, got {start_pos}", self.pos),
            ));
        }
        if taps.len() != self.dims.num_taps {
            return Err(shape_error(
                "dflash2.ingest_taps",
                format!(
                    "expected {} tap layers, got {}",
                    self.dims.num_taps,
                    taps.len()
                ),
            ));
        }
        let h = self.dims.hidden;
        let need = seq_len * h;
        for (i, tap) in taps.iter().enumerate() {
            if tap.len() < need {
                return Err(shape_error(
                    "dflash2.ingest_taps",
                    format!(
                        "tap {i} has {} elements, expected at least {need}",
                        tap.len()
                    ),
                ));
            }
        }
        self.ensure_kv_capacity(start_pos + seq_len);

        let taps_dim = self.dims.num_taps * h;
        let mut cat = vec![0.0f32; taps_dim];
        let mut fc_out = vec![0.0f32; h];
        let mut projected = vec![0.0f32; seq_len * h];
        let mut k_row = vec![0.0f32; self.dims.kv_dim];
        let mut k_normed = vec![0.0f32; self.dims.kv_dim];
        let mut v_row = vec![0.0f32; self.dims.kv_dim];

        for t in 0..seq_len {
            for (tap_i, tap) in taps.iter().enumerate() {
                let src = &tap[t * h..(t + 1) * h];
                cat[tap_i * h..(tap_i + 1) * h].copy_from_slice(src);
            }
            matvec(
                &mut fc_out,
                &self.weights.fc,
                &cat,
                &mut self.quant_q16,
                &mut self.quant_scales,
            )?;
            let proj_slice = &mut projected[t * h..(t + 1) * h];
            rms_norm(
                proj_slice,
                &fc_out,
                &self.weights.hidden_norm.values,
                self.dims.rms_eps,
            );

            let abs_pos = start_pos + t;
            let slot = if self.is_ring {
                abs_pos % self.cache_len
            } else {
                abs_pos
            };
            let kv_dim = self.dims.kv_dim;
            let hd = self.dims.head_dim;

            for (layer_idx, layer) in self.weights.layers.iter().enumerate() {
                matvec(
                    &mut k_row,
                    &layer.k_proj,
                    proj_slice,
                    &mut self.quant_q16,
                    &mut self.quant_scales,
                )?;
                matvec(
                    &mut v_row,
                    &layer.v_proj,
                    proj_slice,
                    &mut self.quant_q16,
                    &mut self.quant_scales,
                )?;
                for kh in 0..self.dims.num_kv_heads {
                    let off = kh * hd;
                    rms_norm(
                        &mut k_normed[off..off + hd],
                        &k_row[off..off + hd],
                        &layer.k_norm.values,
                        self.dims.rms_eps,
                    );
                }
                apply_rope(
                    &mut k_normed,
                    self.dims.num_kv_heads,
                    hd,
                    abs_pos,
                    &self.rope_inv_freq,
                    1.0,
                );
                let dst_off = slot * kv_dim;
                self.kv_k[layer_idx][dst_off..dst_off + kv_dim].copy_from_slice(&k_normed);
                self.kv_v[layer_idx][dst_off..dst_off + kv_dim].copy_from_slice(&v_row);
            }
        }

        self.pos = start_pos + seq_len;
        if self.is_ring {
            self.valid_start = self
                .valid_start
                .max(self.pos.saturating_sub(self.cache_len));
        }
        Ok(projected)
    }

    fn forward_hidden_inner(
        &mut self,
        block_embeds: &[f32],
        n_rows: usize,
        #[cfg(test)] mut trace: Option<&mut DFlash2Trace>,
    ) -> Result<Vec<f32>, ForwardError> {
        let h_dim = self.dims.hidden;
        if block_embeds.len() != n_rows * h_dim {
            return Err(shape_error(
                "dflash2.forward_hidden",
                format!(
                    "expected {} elements for {n_rows} rows, got {}",
                    n_rows * h_dim,
                    block_embeds.len()
                ),
            ));
        }

        let mut h = block_embeds.to_vec();
        #[cfg(test)]
        if let Some(tr) = trace.as_deref_mut() {
            tr.block_input = h.clone();
            tr.layers.clear();
        }

        let prefix_len = self.pos;
        let eff_window = if self.is_ring {
            if self.dims.sliding_window > 0 && self.dims.sliding_window < self.cache_len {
                self.dims.sliding_window
            } else {
                self.cache_len
            }
        } else {
            self.dims.sliding_window
        };
        let mut ctx_start = if eff_window > 0 && prefix_len > eff_window {
            prefix_len - eff_window
        } else {
            0
        };
        if self.is_ring {
            ctx_start = ctx_start.max(self.valid_start).min(prefix_len);
        }

        let q_dim = self.dims.q_dim;
        let kv_dim = self.dims.kv_dim;
        let hd = self.dims.head_dim;
        let heads = self.dims.num_heads;
        let kv_heads = self.dims.num_kv_heads;
        let gqa_group = heads / kv_heads;
        let inter = self.dims.intermediate;
        let dyn_cols = 4 * self.dims.conv_groups;
        let attn_scale = 1.0f64 / (hd as f64).sqrt();

        let mut normed = vec![0.0f32; n_rows * h_dim];
        let mut dyn_w = vec![0.0f32; n_rows * dyn_cols];
        let mut q_blk = vec![0.0f32; n_rows * q_dim];
        let mut k_blk = vec![0.0f32; n_rows * kv_dim];
        let mut v_blk = vec![0.0f32; n_rows * kv_dim];
        let mut q_tmp = vec![0.0f32; q_dim];
        let mut k_tmp = vec![0.0f32; kv_dim];
        let mut attn_ctx = vec![0.0f32; n_rows * q_dim];
        let mut attn_out = vec![0.0f32; n_rows * h_dim];
        let mut gate = vec![0.0f32; inter];
        let mut up = vec![0.0f32; inter];
        let mut act = vec![0.0f32; inter];
        let mut mlp_out = vec![0.0f32; n_rows * h_dim];

        for (layer_idx, layer) in self.weights.layers.iter().enumerate() {
            for r in 0..n_rows {
                let row_off = r * h_dim;
                rms_norm(
                    &mut normed[row_off..row_off + h_dim],
                    &h[row_off..row_off + h_dim],
                    &layer.input_layernorm.values,
                    self.dims.rms_eps,
                );
                matvec(
                    &mut dyn_w[r * dyn_cols..(r + 1) * dyn_cols],
                    &layer.attention_conv_kernel_projection,
                    &normed[row_off..row_off + h_dim],
                    &mut self.quant_q16,
                    &mut self.quant_scales,
                )?;
            }
            let xn_conv = grouped_dynamic_conv2_cpu(
                &normed,
                &layer.attention_conv_base_kernel.values,
                &dyn_w,
                n_rows,
                h_dim,
                self.dims.conv_group_size,
                0,
            );

            for r in 0..n_rows {
                let x_row = &xn_conv[r * h_dim..(r + 1) * h_dim];
                let q_row = &mut q_blk[r * q_dim..(r + 1) * q_dim];
                let k_row = &mut k_blk[r * kv_dim..(r + 1) * kv_dim];
                let v_row = &mut v_blk[r * kv_dim..(r + 1) * kv_dim];

                matvec(
                    &mut q_tmp,
                    &layer.q_proj,
                    x_row,
                    &mut self.quant_q16,
                    &mut self.quant_scales,
                )?;
                matvec(
                    &mut k_tmp,
                    &layer.k_proj,
                    x_row,
                    &mut self.quant_q16,
                    &mut self.quant_scales,
                )?;
                matvec(
                    v_row,
                    &layer.v_proj,
                    x_row,
                    &mut self.quant_q16,
                    &mut self.quant_scales,
                )?;

                for head in 0..heads {
                    let off = head * hd;
                    rms_norm(
                        &mut q_row[off..off + hd],
                        &q_tmp[off..off + hd],
                        &layer.q_norm.values,
                        self.dims.rms_eps,
                    );
                }
                for kvh in 0..kv_heads {
                    let off = kvh * hd;
                    rms_norm(
                        &mut k_row[off..off + hd],
                        &k_tmp[off..off + hd],
                        &layer.k_norm.values,
                        self.dims.rms_eps,
                    );
                }
                apply_rope(q_row, heads, hd, prefix_len + r, &self.rope_inv_freq, 1.0);
                apply_rope(
                    k_row,
                    kv_heads,
                    hd,
                    prefix_len + r,
                    &self.rope_inv_freq,
                    1.0,
                );
            }

            let cache_k = &self.kv_k[layer_idx];
            let cache_v = &self.kv_v[layer_idx];
            for r in 0..n_rows {
                let min_k = if self.dims.is_causal && eff_window > 0 {
                    (prefix_len + r + 1).saturating_sub(eff_window)
                } else {
                    0
                };
                let row_ctx_start = ctx_start.max(min_k).min(prefix_len);
                let row_blk_start = min_k.saturating_sub(prefix_len);
                let row_blk_end = if self.dims.is_causal { r + 1 } else { n_rows };
                for head in 0..heads {
                    let kvh = head / gqa_group;
                    let kv_off = kvh * hd;
                    let q_slice = &q_blk[(r * heads + head) * hd..(r * heads + head + 1) * hd];

                    let prefix_count = prefix_len.saturating_sub(row_ctx_start);
                    let total_keys = prefix_count + (row_blk_end - row_blk_start);
                    let mut scores = Vec::with_capacity(total_keys);

                    for p in row_ctx_start..prefix_len {
                        let slot = if self.is_ring { p % self.cache_len } else { p };
                        let base = slot * kv_dim + kv_off;
                        let dot: f64 = q_slice
                            .iter()
                            .zip(&cache_k[base..base + hd])
                            .map(|(&qv, &kv)| f64::from(qv) * f64::from(kv))
                            .sum();
                        scores.push(dot * attn_scale);
                    }
                    for j in row_blk_start..row_blk_end {
                        let base = j * kv_dim + kv_off;
                        let dot: f64 = q_slice
                            .iter()
                            .zip(&k_blk[base..base + hd])
                            .map(|(&qv, &kv)| f64::from(qv) * f64::from(kv))
                            .sum();
                        scores.push(dot * attn_scale);
                    }

                    let max_s = scores.iter().copied().fold(f64::NEG_INFINITY, f64::max);
                    let mut denom = 0.0f64;
                    let mut acc = vec![0.0f64; hd];

                    let mut idx = 0usize;
                    for p in row_ctx_start..prefix_len {
                        let slot = if self.is_ring { p % self.cache_len } else { p };
                        let base = slot * kv_dim + kv_off;
                        let w = (scores[idx] - max_s).exp();
                        idx += 1;
                        denom += w;
                        for (a, &vv) in acc.iter_mut().zip(&cache_v[base..base + hd]) {
                            *a += w * f64::from(vv);
                        }
                    }
                    for j in row_blk_start..row_blk_end {
                        let base = j * kv_dim + kv_off;
                        let w = (scores[idx] - max_s).exp();
                        idx += 1;
                        denom += w;
                        for (a, &vv) in acc.iter_mut().zip(&v_blk[base..base + hd]) {
                            *a += w * f64::from(vv);
                        }
                    }

                    let inv = if denom > 0.0 { 1.0 / denom } else { 0.0 };
                    let out_slice =
                        &mut attn_ctx[(r * heads + head) * hd..(r * heads + head + 1) * hd];
                    for (dst, a) in out_slice.iter_mut().zip(acc) {
                        *dst = (a * inv) as f32;
                    }
                }
            }

            for r in 0..n_rows {
                matvec(
                    &mut attn_out[r * h_dim..(r + 1) * h_dim],
                    &layer.o_proj,
                    &attn_ctx[r * q_dim..(r + 1) * q_dim],
                    &mut self.quant_q16,
                    &mut self.quant_scales,
                )?;
            }
            let attn_fin = grouped_dynamic_conv2_cpu(
                &attn_out,
                &layer.attention_conv_base_kernel.values,
                &dyn_w,
                n_rows,
                h_dim,
                self.dims.conv_group_size,
                1,
            );
            for (dst, &fin) in h.iter_mut().zip(&attn_fin) {
                *dst += fin;
            }
            #[cfg(test)]
            let post_attn_snap = trace.as_ref().map(|_| h.clone());

            for r in 0..n_rows {
                let row_off = r * h_dim;
                rms_norm(
                    &mut normed[row_off..row_off + h_dim],
                    &h[row_off..row_off + h_dim],
                    &layer.post_attention_layernorm.values,
                    self.dims.rms_eps,
                );
                matvec(
                    &mut dyn_w[r * dyn_cols..(r + 1) * dyn_cols],
                    &layer.mlp_conv_kernel_projection,
                    &normed[row_off..row_off + h_dim],
                    &mut self.quant_q16,
                    &mut self.quant_scales,
                )?;
            }
            let mn_conv = grouped_dynamic_conv2_cpu(
                &normed,
                &layer.mlp_conv_base_kernel.values,
                &dyn_w,
                n_rows,
                h_dim,
                self.dims.conv_group_size,
                0,
            );

            for r in 0..n_rows {
                let x_row = &mn_conv[r * h_dim..(r + 1) * h_dim];
                matvec(
                    &mut gate,
                    &layer.gate_proj,
                    x_row,
                    &mut self.quant_q16,
                    &mut self.quant_scales,
                )?;
                matvec(
                    &mut up,
                    &layer.up_proj,
                    x_row,
                    &mut self.quant_q16,
                    &mut self.quant_scales,
                )?;
                for ((dst, &g), &u) in act.iter_mut().zip(&gate).zip(&up) {
                    *dst = exact_silu(g) * u;
                }
                matvec(
                    &mut mlp_out[r * h_dim..(r + 1) * h_dim],
                    &layer.down_proj,
                    &act,
                    &mut self.quant_q16,
                    &mut self.quant_scales,
                )?;
            }
            let mlp_fin = grouped_dynamic_conv2_cpu(
                &mlp_out,
                &layer.mlp_conv_base_kernel.values,
                &dyn_w,
                n_rows,
                h_dim,
                self.dims.conv_group_size,
                1,
            );
            for (dst, &fin) in h.iter_mut().zip(&mlp_fin) {
                *dst += fin;
            }

            #[cfg(test)]
            if let Some(tr) = trace.as_deref_mut() {
                tr.layers.push(DFlash2LayerTrace {
                    attn_conv_prepare: xn_conv,
                    attn_out: attn_out.clone(),
                    attn_conv_finish: attn_fin,
                    post_attn: post_attn_snap.unwrap_or_default(),
                    mlp_conv_prepare: mn_conv,
                    mlp_out: mlp_out.clone(),
                    mlp_conv_finish: mlp_fin,
                    output: h.clone(),
                });
            }
        }

        let mut final_norm = vec![0.0f32; n_rows * h_dim];
        for r in 0..n_rows {
            rms_norm(
                &mut final_norm[r * h_dim..(r + 1) * h_dim],
                &h[r * h_dim..(r + 1) * h_dim],
                &self.weights.norm.values,
                self.dims.rms_eps,
            );
        }
        #[cfg(test)]
        if let Some(tr) = trace {
            tr.final_norm = final_norm.clone();
        }
        Ok(final_norm)
    }

    /// Runs the DFlash 2 transformer stack and final norm over `[n_rows, hidden]`
    /// embedded block tokens, returning `[n_rows, hidden]`.
    pub fn forward_hidden(
        &mut self,
        block_embeds: &[f32],
        n_rows: usize,
    ) -> Result<Vec<f32>, ForwardError> {
        self.forward_hidden_inner(
            block_embeds,
            n_rows,
            #[cfg(test)]
            None,
        )
    }

    fn draft_block_inner(
        &mut self,
        target_embed: &Weight,
        target_lm_head: &Weight,
        anchor: u32,
        n_draft: usize,
        mut sample: Option<DFlash2CandidateSampler<'_>>,
        #[cfg(test)] mut trace: Option<&mut DFlash2Trace>,
    ) -> Result<DFlash2DraftResult, ForwardError> {
        let max_draft = self.dims.block_size - 1;
        if n_draft == 0 || n_draft > max_draft {
            return Err(shape_error(
                "dflash2.draft_block",
                format!("n_draft ({n_draft}) outside 1..={max_draft}"),
            ));
        }
        if (anchor as usize) >= self.dims.vocab_size {
            return Err(ForwardError::TokenOutOfRange {
                token: anchor as i32,
                vocab: self.dims.vocab_size,
            });
        }
        let h_dim = self.dims.hidden;
        let n_rows = 1 + n_draft;
        let embed_src = self.weights.embed_tokens.as_ref().unwrap_or(target_embed);

        let mut block_embeds = vec![0.0f32; n_rows * h_dim];
        embed_row(embed_src, anchor as usize, &mut block_embeds[..h_dim])?;
        let mut mask_row = vec![0.0f32; h_dim];
        embed_row(embed_src, self.dims.mask_token_id, &mut mask_row)?;
        for r in 1..n_rows {
            block_embeds[r * h_dim..(r + 1) * h_dim].copy_from_slice(&mask_row);
        }

        let final_norm = self.forward_hidden_inner(
            &block_embeds,
            n_rows,
            #[cfg(test)]
            trace.as_deref_mut(),
        )?;

        let lm_rows = target_lm_head.rows();
        let rank = self.dims.selector_rank;
        let top_k = self.dims.selector_top_k;
        let vocab = self.dims.vocab_size.min(lm_rows);

        let mut logits_buf = vec![0.0f32; lm_rows];
        let mut h_sel_all = vec![0.0f32; n_draft * rank];
        let mut cand_ids_all = Vec::with_capacity(n_draft);
        let mut unary_all = Vec::with_capacity(n_draft);

        for slot in 0..n_draft {
            let h_row = &final_norm[(slot + 1) * h_dim..(slot + 2) * h_dim];
            matvec(
                &mut logits_buf,
                target_lm_head,
                h_row,
                &mut self.quant_q16,
                &mut self.quant_scales,
            )?;
            let logits = &mut logits_buf[..vocab];
            if self.dims.output_multiplier != 1.0 {
                for v in logits.iter_mut() {
                    *v *= self.dims.output_multiplier;
                }
            }
            if self.dims.final_logit_softcap > 0.0
                && self.dims.selector_softcap_mode == SelectorSoftcapMode::BeforeCorrection
            {
                for v in logits.iter_mut() {
                    *v = fast_softcap(*v, self.dims.final_logit_softcap);
                }
            }
            let top_idx = topk_row_indices(logits, top_k);
            let unary: Vec<f32> = top_idx.iter().map(|&id| logits[id]).collect();
            let ids_i32: Vec<i32> = top_idx.iter().map(|&id| id as i32).collect();
            cand_ids_all.push(ids_i32);
            unary_all.push(unary);

            matvec(
                &mut h_sel_all[slot * rank..(slot + 1) * rank],
                &self.weights.hidden_projection,
                h_row,
                &mut self.quant_q16,
                &mut self.quant_scales,
            )?;
        }

        #[cfg(test)]
        if let Some(tr) = trace {
            tr.h_sel = h_sel_all.clone();
        }

        let mut pred = anchor as usize;
        let mut pred_vec = vec![0.0f32; rank];
        let mut succ_vec = vec![0.0f32; rank];
        let mut q_vec = vec![0.0f32; rank];

        let mut proposed = Vec::with_capacity(n_draft);
        let mut scores_all = Vec::with_capacity(n_draft);
        let mut logprobs_all = Vec::with_capacity(n_draft);

        for slot in 0..n_draft {
            embed_row(&self.weights.predecessor_codebook, pred, &mut pred_vec)?;
            let h_sel = &h_sel_all[slot * rank..(slot + 1) * rank];
            for ((q, &pv), &hs) in q_vec.iter_mut().zip(&pred_vec).zip(h_sel) {
                *q = pv * hs;
            }

            let mut slot_scores = Vec::with_capacity(top_k);
            for (j, &cand_id) in cand_ids_all[slot].iter().enumerate() {
                embed_row(
                    &self.weights.successor_codebook,
                    cand_id as usize,
                    &mut succ_vec,
                )?;
                let dot: f64 = q_vec
                    .iter()
                    .zip(&succ_vec)
                    .map(|(&qv, &sv)| f64::from(qv) * f64::from(sv))
                    .sum();
                let mut sc = (f64::from(unary_all[slot][j]) + dot) as f32;
                if self.dims.final_logit_softcap > 0.0
                    && self.dims.selector_softcap_mode == SelectorSoftcapMode::AfterCorrection
                {
                    sc = softcap(sc, self.dims.final_logit_softcap);
                }
                slot_scores.push(sc);
            }
            let slot_lp = log_softmax_f32(&slot_scores);

            let chosen = if let Some(sampler) = sample.as_deref_mut() {
                let candidates: Vec<(usize, f32)> = cand_ids_all[slot]
                    .iter()
                    .zip(&slot_scores)
                    .map(|(&id, &sc)| (id as usize, sc))
                    .collect();
                sampler(&candidates)
            } else {
                let mut best_j = 0usize;
                let mut best_score = f32::NEG_INFINITY;
                for (j, &sc) in slot_scores.iter().enumerate() {
                    if !sc.is_nan() && (j == 0 || sc > best_score) {
                        best_score = sc;
                        best_j = j;
                    }
                }
                cand_ids_all[slot][best_j]
            };
            if chosen < 0 || (chosen as usize) >= self.dims.vocab_size {
                return Err(ForwardError::TokenOutOfRange {
                    token: chosen,
                    vocab: self.dims.vocab_size,
                });
            }

            proposed.push(chosen);
            scores_all.push(slot_scores);
            logprobs_all.push(slot_lp);
            pred = chosen as usize;
        }

        Ok(DFlash2DraftResult {
            proposed,
            candidate_ids: cand_ids_all,
            unary_logits: unary_all,
            scores: scores_all,
            logprobs: logprobs_all,
        })
    }

    /// Runs the DFlash 2 forward + candidate path selector against `target_embed`
    /// and `target_lm_head`. When `sample` is `None`, selects greedily.
    /// Runs a DFlash 2 draft round (`anchor` followed by `n_draft` masked slots)
    /// and returns proposed tokens, candidate IDs, scores, and log-probs.
    pub fn draft_block(
        &mut self,
        target_embed: &Weight,
        target_lm_head: &Weight,
        anchor: u32,
        n_draft: usize,
        sample: Option<DFlash2CandidateSampler<'_>>,
    ) -> Result<DFlash2DraftResult, ForwardError> {
        self.draft_block_inner(
            target_embed,
            target_lm_head,
            anchor,
            n_draft,
            sample,
            #[cfg(test)]
            None,
        )
    }

    /// Convenience greedy draft wrapper against `target_embed` and `target_lm_head`.
    pub fn draft_greedy(
        &mut self,
        target_embed: &Weight,
        target_lm_head: &Weight,
        anchor: u32,
        n_draft: usize,
    ) -> Result<DFlash2DraftResult, ForwardError> {
        self.draft_block(target_embed, target_lm_head, anchor, n_draft, None)
    }
}

#[cfg(test)]
mod tests {
    use std::path::{Path, PathBuf};

    use mantle_model::sidecar::{SidecarConfig, parse_sidecar_config};
    use mantle_testkit::max_abs_diff;
    use mcf::{DType, SectionType};
    use serde::Deserialize;

    use super::*;
    use crate::model::Mat;

    #[derive(Deserialize)]
    struct TensorSummaryJson {
        shape: Vec<usize>,
        values: serde_json::Value,
    }

    #[derive(Deserialize)]
    struct LayerTraceJson {
        attn_conv_prepare: TensorSummaryJson,
        attn_out: TensorSummaryJson,
        attn_conv_finish: TensorSummaryJson,
        post_attn: TensorSummaryJson,
        mlp_conv_prepare: TensorSummaryJson,
        mlp_out: TensorSummaryJson,
        mlp_conv_finish: TensorSummaryJson,
        output: TensorSummaryJson,
    }

    #[derive(Deserialize)]
    struct IntermediatesJson {
        projected_target_hidden: TensorSummaryJson,
        block_input: TensorSummaryJson,
        layers: Vec<LayerTraceJson>,
        final_norm: TensorSummaryJson,
        h_sel: TensorSummaryJson,
    }

    #[derive(Deserialize)]
    struct ProposalsJson {
        anchor: u32,
        slots: usize,
        greedy_tokens: Vec<i32>,
        candidate_ids: Vec<Vec<i32>>,
        unary_logits: Vec<Vec<f32>>,
        scores: Vec<Vec<f32>>,
        logprobs: Vec<Vec<f32>>,
    }

    #[derive(Deserialize)]
    struct TargetInputsJson {
        target_taps: TensorSummaryJson,
    }

    #[derive(Deserialize)]
    struct ExpectedJson {
        target_inputs: TargetInputsJson,
        intermediates: IntermediatesJson,
        proposals: ProposalsJson,
    }

    fn flatten_f32(val: &serde_json::Value) -> Vec<f32> {
        let mut out = Vec::new();
        fn walk(v: &serde_json::Value, out: &mut Vec<f32>) {
            match v {
                serde_json::Value::Number(n) => out.push(n.as_f64().expect("number") as f32),
                serde_json::Value::Array(arr) => {
                    for item in arr {
                        walk(item, out);
                    }
                }
                other => panic!("unexpected JSON value in tensor: {other:?}"),
            }
        }
        walk(val, &mut out);
        out
    }

    fn oracle_dir() -> PathBuf {
        PathBuf::from(env!("CARGO_MANIFEST_DIR"))
            .join("..")
            .join("oracle")
            .join("dflash2")
    }

    fn map_st_dtype(st: &str) -> DType {
        match st {
            "BF16" => DType::BF16,
            "F16" => DType::F16,
            "F32" => DType::F32,
            other => panic!("unexpected safetensors dtype {other}"),
        }
    }

    fn pack_safetensors_to_mcf(st_path: &Path, out_path: &Path) {
        let st = mcf::SafetensorsModel::open(st_path).expect("open safetensors");
        let mut writer =
            mcf::Writer::new(std::fs::File::create(out_path).expect("create mcf")).expect("writer");
        writer
            .add_flags(mcf::FLAG_TENSOR_DATA_ALIGNED64)
            .expect("align64");
        let mut td = writer
            .begin_section(SectionType::TENSOR_DATA, 1)
            .expect("begin tensor data");
        let mut records = Vec::with_capacity(st.tensors.len());
        for (name, tref) in &st.tensors {
            td.align(64).expect("align64");
            let off = td.current_abs_offset().expect("offset");
            let bytes = tref.read_all().expect("read tensor");
            td.write_all(&bytes).expect("write tensor");
            let shape: Vec<u64> = tref.info.shape.iter().map(|&d| d as u64).collect();
            records.push(mcf::TensorIndexRecord {
                name: name.clone(),
                dtype: map_st_dtype(&tref.info.dtype),
                shape,
                shard_index: 0,
                data_off: off,
                data_size: bytes.len() as u64,
            });
        }
        td.end().expect("end tensor data");
        let idx = mcf::encode_tensor_index_section(&records).expect("encode index");
        writer
            .write_section(SectionType::TENSOR_INDEX, mcf::TENSOR_INDEX_VERSION, &idx)
            .expect("write index");
        writer.finalise().expect("finalise");
    }

    fn load_bf16_weight_from_st(st: &mcf::SafetensorsModel, name: &str) -> Weight {
        let tref = st.tensors.get(name).expect("missing target tensor");
        let shape: Vec<usize> = tref.info.shape.iter().map(|&d| d as usize).collect();
        let bytes = tref.read_all().expect("read target tensor");
        let mat = Mat::from_owned(shape[0], shape[1], DType::BF16, bytes).expect("mat");
        Weight::Dense {
            name: name.to_string(),
            mat,
        }
    }

    #[test]
    fn cpu_dflash2_matches_tiny_oracle_fixture_within_tolerance() {
        let dir = oracle_dir();
        let cfg_bytes =
            std::fs::read(dir.join("tiny-model").join("config.json")).expect("read tiny config");
        let Some(SidecarConfig::DFlash2(cfg)) =
            parse_sidecar_config(&cfg_bytes).expect("parse sidecar config")
        else {
            panic!("expected DFlash2Config");
        };

        let tmp_dir =
            std::env::temp_dir().join(format!("mantle-dflash2-cpu-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&tmp_dir);
        std::fs::create_dir_all(&tmp_dir).expect("mkdir");
        let mcf_path = tmp_dir.join("tiny-dflash2.mcf");
        pack_safetensors_to_mcf(&dir.join("tiny-model").join("model.safetensors"), &mcf_path);

        let model_file = ModelFile::map(&mcf_path).expect("map tiny mcf");
        let weights = load_dflash2_weights(&model_file, &cfg, &LoadOptions::default())
            .expect("load_dflash2_weights");
        let mut drafter = CpuDFlash2::new(cfg.clone(), weights).expect("CpuDFlash2::new");

        let expected: ExpectedJson = serde_json::from_slice(
            &std::fs::read(dir.join("expected.json")).expect("read expected.json"),
        )
        .expect("parse expected.json");
        let target_st =
            mcf::SafetensorsModel::open(dir.join("target_inputs.safetensors")).expect("target st");
        let target_embed = load_bf16_weight_from_st(&target_st, "target_embed");
        let target_lm_head = load_bf16_weight_from_st(&target_st, "target_lm_head");

        let taps_shape = &expected.target_inputs.target_taps.shape;
        assert_eq!(taps_shape.len(), 3);
        let num_taps = taps_shape[0];
        let ctx_len = taps_shape[1];
        let hidden = taps_shape[2];
        let taps_flat = flatten_f32(&expected.target_inputs.target_taps.values);
        let tap_slices: Vec<&[f32]> = (0..num_taps)
            .map(|i| &taps_flat[i * ctx_len * hidden..(i + 1) * ctx_len * hidden])
            .collect();

        let projected = drafter
            .ingest_taps(&tap_slices, 0, ctx_len)
            .expect("ingest_taps");
        assert_eq!(drafter.position(), ctx_len);

        let want_proj = flatten_f32(&expected.intermediates.projected_target_hidden.values);
        assert!(
            max_abs_diff(&projected, &want_proj) < 5e-4,
            "projected_target_hidden diff {}",
            max_abs_diff(&projected, &want_proj)
        );

        let mut trace = DFlash2Trace::default();
        let res = drafter
            .draft_block_inner(
                &target_embed,
                &target_lm_head,
                expected.proposals.anchor,
                expected.proposals.slots,
                None,
                Some(&mut trace),
            )
            .expect("draft_block_inner");

        assert_eq!(res.proposed, vec![100, 116, 135, 55, 200, 219, 64]);
        assert_eq!(res.proposed, expected.proposals.greedy_tokens);
        assert_eq!(res.candidate_ids, expected.proposals.candidate_ids);

        let check_diff = |label: &str, got: &[f32], want: &[f32]| {
            let diff = max_abs_diff(got, want);
            assert!(diff < 5e-4, "{label}: max_abs_diff={diff} >= 5e-4");
        };

        check_diff(
            "block_input",
            &trace.block_input,
            &flatten_f32(&expected.intermediates.block_input.values),
        );
        for (l, (got_l, want_l)) in trace
            .layers
            .iter()
            .zip(&expected.intermediates.layers)
            .enumerate()
        {
            check_diff(
                &format!("layer.{l}.attn_conv_prepare"),
                &got_l.attn_conv_prepare,
                &flatten_f32(&want_l.attn_conv_prepare.values),
            );
            check_diff(
                &format!("layer.{l}.attn_out"),
                &got_l.attn_out,
                &flatten_f32(&want_l.attn_out.values),
            );
            check_diff(
                &format!("layer.{l}.attn_conv_finish"),
                &got_l.attn_conv_finish,
                &flatten_f32(&want_l.attn_conv_finish.values),
            );
            check_diff(
                &format!("layer.{l}.post_attn"),
                &got_l.post_attn,
                &flatten_f32(&want_l.post_attn.values),
            );
            check_diff(
                &format!("layer.{l}.mlp_conv_prepare"),
                &got_l.mlp_conv_prepare,
                &flatten_f32(&want_l.mlp_conv_prepare.values),
            );
            check_diff(
                &format!("layer.{l}.mlp_out"),
                &got_l.mlp_out,
                &flatten_f32(&want_l.mlp_out.values),
            );
            check_diff(
                &format!("layer.{l}.mlp_conv_finish"),
                &got_l.mlp_conv_finish,
                &flatten_f32(&want_l.mlp_conv_finish.values),
            );
            check_diff(
                &format!("layer.{l}.output"),
                &got_l.output,
                &flatten_f32(&want_l.output.values),
            );
        }
        check_diff(
            "final_norm",
            &trace.final_norm,
            &flatten_f32(&expected.intermediates.final_norm.values),
        );
        check_diff(
            "h_sel",
            &trace.h_sel,
            &flatten_f32(&expected.intermediates.h_sel.values),
        );

        for slot in 0..expected.proposals.slots {
            check_diff(
                &format!("unary_logits[{slot}]"),
                &res.unary_logits[slot],
                &expected.proposals.unary_logits[slot],
            );
            check_diff(
                &format!("scores[{slot}]"),
                &res.scores[slot],
                &expected.proposals.scores[slot],
            );
            check_diff(
                &format!("logprobs[{slot}]"),
                &res.logprobs[slot],
                &expected.proposals.logprobs[slot],
            );
        }

        // Verify stochastic callback receives candidate pairs and drives predecessor chaining.
        let mut seen_counts = Vec::new();
        let stoch = drafter
            .draft_block(
                &target_embed,
                &target_lm_head,
                expected.proposals.anchor,
                3,
                Some(&mut |cands| {
                    seen_counts.push(cands.len());
                    cands[1].0 as i32
                }),
            )
            .expect("stochastic draft");
        assert_eq!(seen_counts, vec![16, 16, 16]);
        assert_eq!(stoch.proposed.len(), 3);
        assert_ne!(stoch.proposed, res.proposed[..3]);

        // Verify truncate and reset update position cleanly.
        drafter.truncate(3);
        assert_eq!(drafter.position(), 3);
        drafter.reset();
        assert_eq!(drafter.position(), 0);

        let _ = std::fs::remove_dir_all(&tmp_dir);
    }

    #[test]
    fn cpu_dflash2_respects_exact_swa_window_past_cache_len() {
        let dir = oracle_dir();
        let cfg_bytes =
            std::fs::read(dir.join("tiny-model").join("config.json")).expect("read tiny config");
        let Some(SidecarConfig::DFlash2(mut cfg)) =
            parse_sidecar_config(&cfg_bytes).expect("parse sidecar config")
        else {
            panic!("expected DFlash2Config");
        };
        cfg.sliding_window = 5;
        cfg.use_sliding_window = true;

        let tmp_dir =
            std::env::temp_dir().join(format!("mantle-dflash2-cpu-swa-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&tmp_dir);
        std::fs::create_dir_all(&tmp_dir).expect("mkdir");
        let mcf_path = tmp_dir.join("tiny-dflash2.mcf");
        pack_safetensors_to_mcf(&dir.join("tiny-model").join("model.safetensors"), &mcf_path);

        let model_file = ModelFile::map(&mcf_path).expect("map tiny mcf");
        let weights = load_dflash2_weights(&model_file, &cfg, &LoadOptions::default())
            .expect("load_dflash2_weights");
        let expected: ExpectedJson = serde_json::from_slice(
            &std::fs::read(dir.join("expected.json")).expect("read expected.json"),
        )
        .expect("parse expected.json");
        let taps_shape = &expected.target_inputs.target_taps.shape;
        let num_taps = taps_shape[0];
        let src_ctx = taps_shape[1];
        let hidden = taps_shape[2];
        let taps_flat = flatten_f32(&expected.target_inputs.target_taps.values);

        let prefix_len = 9usize;
        let n_rows = 6usize;
        let build_taps = |perturb_pos: Option<usize>| -> Vec<Vec<f32>> {
            (0..num_taps)
                .map(|t| {
                    let mut out = Vec::with_capacity(prefix_len * hidden);
                    for p in 0..prefix_len {
                        let src_row = p % src_ctx;
                        let start = (t * src_ctx + src_row) * hidden;
                        out.extend_from_slice(&taps_flat[start..start + hidden]);
                    }
                    if let Some(pos) = perturb_pos {
                        for v in &mut out[pos * hidden..(pos + 1) * hidden] {
                            *v += 50.0;
                        }
                    }
                    out
                })
                .collect()
        };

        let block_embeds: Vec<f32> = (0..n_rows * hidden)
            .map(|i| ((i % 29) as f32 - 14.0) * 0.05)
            .collect();
        let run_with_taps = |taps: &[Vec<f32>]| -> Vec<f32> {
            let mut d = CpuDFlash2::new(cfg.clone(), weights.clone()).expect("CpuDFlash2::new");
            let slices: Vec<&[f32]> = taps.iter().map(Vec::as_slice).collect();
            d.ingest_taps(&slices, 0, prefix_len).expect("ingest");
            d.forward_hidden(&block_embeds, n_rows)
                .expect("forward_hidden")
        };

        let base_out = run_with_taps(&build_taps(None));
        // Position 4 = prefix_len - window: outside row 0's window (9 + 0 - 4 = 5).
        let out_pos4 = run_with_taps(&build_taps(Some(4)));
        assert_eq!(
            max_abs_diff(&base_out, &out_pos4),
            0.0,
            "row 0 attended to prefix_len - window"
        );

        // Position 5 = prefix_len - window + 1: inside row 0's window.
        let out_pos5 = run_with_taps(&build_taps(Some(5)));
        assert!(
            max_abs_diff(&base_out[..hidden], &out_pos5[..hidden]) > 1e-3,
            "row 0 did not attend to prefix_len - window + 1"
        );
        // Position 8 = newest prefix token.
        let out_pos8 = run_with_taps(&build_taps(Some(8)));
        assert!(
            max_abs_diff(&base_out[..hidden], &out_pos8[..hidden]) > 1e-3,
            "row 0 did not attend to newest prefix token"
        );

        let _ = std::fs::remove_dir_all(&tmp_dir);
    }

    #[test]
    fn cpu_dflash2_non_causal_block_attends_bidirectionally() {
        let dir = oracle_dir();
        let cfg_bytes =
            std::fs::read(dir.join("tiny-model").join("config.json")).expect("read tiny config");
        let Some(SidecarConfig::DFlash2(mut causal_cfg)) =
            parse_sidecar_config(&cfg_bytes).expect("parse sidecar config")
        else {
            panic!("expected DFlash2Config");
        };
        let mut noncausal_cfg = causal_cfg.clone();
        noncausal_cfg.is_causal = false;
        causal_cfg.is_causal = true;

        let tmp_dir = std::env::temp_dir().join(format!(
            "mantle-dflash2-cpu-noncausal-{}",
            std::process::id()
        ));
        let _ = std::fs::remove_dir_all(&tmp_dir);
        std::fs::create_dir_all(&tmp_dir).expect("mkdir");
        let mcf_path = tmp_dir.join("tiny-dflash2.mcf");
        pack_safetensors_to_mcf(&dir.join("tiny-model").join("model.safetensors"), &mcf_path);
        let model_file = ModelFile::map(&mcf_path).expect("map tiny mcf");
        let weights = load_dflash2_weights(&model_file, &causal_cfg, &LoadOptions::default())
            .expect("load_dflash2_weights");

        let hidden = causal_cfg.hidden_size as usize;
        let n_rows = 4usize;
        let mut base_embeds: Vec<f32> = (0..n_rows * hidden)
            .map(|i| ((i % 19) as f32 - 9.0) * 0.08)
            .collect();
        let mut perturbed = base_embeds.clone();
        for v in &mut perturbed[(n_rows - 1) * hidden..] {
            *v += 15.0;
        }

        let mut c_base = CpuDFlash2::new(causal_cfg.clone(), weights.clone()).expect("causal");
        let mut c_pert = CpuDFlash2::new(causal_cfg, weights.clone()).expect("causal pert");
        let c_out0 = c_base.forward_hidden(&base_embeds, n_rows).expect("c0");
        let c_out1 = c_pert.forward_hidden(&perturbed, n_rows).expect("c1");
        assert_eq!(
            max_abs_diff(
                &c_out0[..(n_rows - 1) * hidden],
                &c_out1[..(n_rows - 1) * hidden]
            ),
            0.0,
            "causal block must not attend to future block rows"
        );

        let mut nc_base =
            CpuDFlash2::new(noncausal_cfg.clone(), weights.clone()).expect("noncausal");
        let mut nc_pert = CpuDFlash2::new(noncausal_cfg, weights).expect("noncausal pert");
        let nc_out0 = nc_base.forward_hidden(&base_embeds, n_rows).expect("nc0");
        let nc_out1 = nc_pert.forward_hidden(&perturbed, n_rows).expect("nc1");
        assert!(
            max_abs_diff(&nc_out0[..hidden], &nc_out1[..hidden]) > 1e-3,
            "non-causal block row 0 must attend to last block row"
        );

        base_embeds.clear();
        let _ = std::fs::remove_dir_all(&tmp_dir);
    }

    #[test]
    fn cpu_dflash2_selector_softcap_after_correction_matches_reference() {
        let dir = oracle_dir();
        let cfg_bytes =
            std::fs::read(dir.join("tiny-model").join("config.json")).expect("read tiny config");
        let Some(SidecarConfig::DFlash2(mut raw_cfg)) =
            parse_sidecar_config(&cfg_bytes).expect("parse sidecar config")
        else {
            panic!("expected DFlash2Config");
        };
        raw_cfg.final_logit_softcapping = None;
        let mut before_cfg = raw_cfg.clone();
        before_cfg.final_logit_softcapping = Some(5.0);
        before_cfg.selector_softcap_mode = SelectorSoftcapMode::BeforeCorrection;
        let mut after_cfg = raw_cfg.clone();
        after_cfg.final_logit_softcapping = Some(5.0);
        after_cfg.selector_softcap_mode = SelectorSoftcapMode::AfterCorrection;

        let tmp_dir =
            std::env::temp_dir().join(format!("mantle-dflash2-cpu-cap-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&tmp_dir);
        std::fs::create_dir_all(&tmp_dir).expect("mkdir");
        let mcf_path = tmp_dir.join("tiny-dflash2.mcf");
        pack_safetensors_to_mcf(&dir.join("tiny-model").join("model.safetensors"), &mcf_path);
        let model_file = ModelFile::map(&mcf_path).expect("map tiny mcf");
        let weights = load_dflash2_weights(&model_file, &raw_cfg, &LoadOptions::default())
            .expect("load_dflash2_weights");

        let expected: ExpectedJson = serde_json::from_slice(
            &std::fs::read(dir.join("expected.json")).expect("read expected.json"),
        )
        .expect("parse expected.json");
        let target_st =
            mcf::SafetensorsModel::open(dir.join("target_inputs.safetensors")).expect("target st");
        let target_embed = load_bf16_weight_from_st(&target_st, "target_embed");
        let target_lm_head = load_bf16_weight_from_st(&target_st, "target_lm_head");
        let taps_shape = &expected.target_inputs.target_taps.shape;
        let taps_flat = flatten_f32(&expected.target_inputs.target_taps.values);
        let tap_slices: Vec<&[f32]> = (0..taps_shape[0])
            .map(|i| {
                &taps_flat
                    [i * taps_shape[1] * taps_shape[2]..(i + 1) * taps_shape[1] * taps_shape[2]]
            })
            .collect();

        let mut d_raw = CpuDFlash2::new(raw_cfg, weights.clone()).expect("raw");
        let mut d_before = CpuDFlash2::new(before_cfg, weights.clone()).expect("before");
        let mut d_after = CpuDFlash2::new(after_cfg, weights).expect("after");
        for d in [&mut d_raw, &mut d_before, &mut d_after] {
            d.ingest_taps(&tap_slices, 0, taps_shape[1])
                .expect("ingest");
        }
        let r_raw = d_raw
            .draft_greedy(&target_embed, &target_lm_head, expected.proposals.anchor, 3)
            .expect("raw draft");
        let r_before = d_before
            .draft_greedy(&target_embed, &target_lm_head, expected.proposals.anchor, 3)
            .expect("before draft");
        let r_after = d_after
            .draft_greedy(&target_embed, &target_lm_head, expected.proposals.anchor, 3)
            .expect("after draft");

        assert_eq!(r_after.unary_logits, r_raw.unary_logits);
        assert_eq!(r_after.candidate_ids, r_raw.candidate_ids);
        assert!(max_abs_diff(&r_before.unary_logits[0], &r_raw.unary_logits[0]) > 1.0);
        for slot in 0..3 {
            let expected_scores: Vec<f32> = r_raw.scores[slot]
                .iter()
                .map(|&s| 5.0f32 * (s / 5.0f32).tanh())
                .collect();
            assert!(max_abs_diff(&r_after.scores[slot], &expected_scores) < 1e-6);
            assert!(max_abs_diff(&r_after.scores[slot], &r_before.scores[slot]) > 1e-2);
        }

        let _ = std::fs::remove_dir_all(&tmp_dir);
    }

    #[test]
    fn cpu_dflash2_ring_wrap_truncate_clamps_valid_start() {
        let dir = oracle_dir();
        let cfg_bytes =
            std::fs::read(dir.join("tiny-model").join("config.json")).expect("read tiny config");
        let Some(SidecarConfig::DFlash2(mut cfg)) =
            parse_sidecar_config(&cfg_bytes).expect("parse sidecar config")
        else {
            panic!("expected DFlash2Config");
        };
        cfg.sliding_window = 5;
        cfg.use_sliding_window = true;

        let tmp_dir =
            std::env::temp_dir().join(format!("mantle-dflash2-cpu-trunc-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&tmp_dir);
        std::fs::create_dir_all(&tmp_dir).expect("mkdir");
        let mcf_path = tmp_dir.join("tiny-dflash2.mcf");
        pack_safetensors_to_mcf(&dir.join("tiny-model").join("model.safetensors"), &mcf_path);
        let model_file = ModelFile::map(&mcf_path).expect("map tiny mcf");
        let weights = load_dflash2_weights(&model_file, &cfg, &LoadOptions::default())
            .expect("load_dflash2_weights");
        let expected: ExpectedJson = serde_json::from_slice(
            &std::fs::read(dir.join("expected.json")).expect("read expected.json"),
        )
        .expect("parse expected.json");
        let target_st =
            mcf::SafetensorsModel::open(dir.join("target_inputs.safetensors")).expect("target st");
        let target_embed = load_bf16_weight_from_st(&target_st, "target_embed");
        let target_lm_head = load_bf16_weight_from_st(&target_st, "target_lm_head");
        let taps_shape = &expected.target_inputs.target_taps.shape;
        let num_taps = taps_shape[0];
        let src_ctx = taps_shape[1];
        let hidden = taps_shape[2];
        let taps_flat = flatten_f32(&expected.target_inputs.target_taps.values);

        let build_taps = |poison_tail: bool| -> Vec<Vec<f32>> {
            (0..num_taps)
                .map(|t| {
                    let mut out = Vec::with_capacity(9 * hidden);
                    for p in 0..9 {
                        if poison_tail && p >= 7 {
                            out.extend(std::iter::repeat_n(12.0f32, hidden));
                        } else {
                            let src = (t * src_ctx + (p % src_ctx)) * hidden;
                            out.extend_from_slice(&taps_flat[src..src + hidden]);
                        }
                    }
                    out
                })
                .collect()
        };

        let clean = build_taps(false);
        let poisoned = build_taps(true);
        let clean_slices: Vec<&[f32]> = clean.iter().map(Vec::as_slice).collect();
        let poisoned_slices: Vec<&[f32]> = poisoned.iter().map(Vec::as_slice).collect();

        // Commit 0..9 (wraps 5-slot ring so valid_start = 4), then truncate to 7.
        // Overwritten ring slots 2 and 3 hold positions 7 and 8; clamping to [4..7)
        // must make the draft output independent of the poisoned positions 7..9.
        let mut d_clean = CpuDFlash2::new(cfg.clone(), weights.clone()).expect("clean");
        let mut d_poison = CpuDFlash2::new(cfg, weights).expect("poison");
        d_clean.ingest_taps(&clean_slices, 0, 9).expect("ingest c");
        d_poison
            .ingest_taps(&poisoned_slices, 0, 9)
            .expect("ingest p");
        d_clean.truncate(7);
        d_poison.truncate(7);
        assert_eq!(d_clean.position(), 7);
        assert_eq!(d_clean.valid_start, 4);

        let r_clean = d_clean
            .draft_greedy(&target_embed, &target_lm_head, expected.proposals.anchor, 4)
            .expect("draft clean");
        let r_poison = d_poison
            .draft_greedy(&target_embed, &target_lm_head, expected.proposals.anchor, 4)
            .expect("draft poison");
        assert_eq!(r_clean.proposed, r_poison.proposed);
        assert_eq!(r_clean.scores, r_poison.scores);

        // Deep truncate below valid_start (pos = 2 < 4) clamps prefix empty and
        // subsequent commits advance cleanly from pos 2.
        d_clean.truncate(2);
        assert_eq!(d_clean.position(), 2);
        assert_eq!(d_clean.valid_start, 2);
        let r_empty = d_clean
            .draft_greedy(&target_embed, &target_lm_head, expected.proposals.anchor, 4)
            .expect("draft empty");
        assert!(
            r_empty
                .scores
                .iter()
                .flatten()
                .all(|score| score.is_finite())
        );

        let tail_slices: Vec<&[f32]> = clean.iter().map(|t| &t[2 * hidden..5 * hidden]).collect();
        d_clean
            .ingest_taps(&tail_slices, 2, 3)
            .expect("reingest 2..5");
        assert_eq!(d_clean.position(), 5);
        assert_eq!(d_clean.valid_start, 2);
        d_clean.reset();
        assert_eq!(d_clean.position(), 0);
        assert_eq!(d_clean.valid_start, 0);

        let _ = std::fs::remove_dir_all(&tmp_dir);
    }
}
