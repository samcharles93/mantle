//! NVIDIA Nemotron Labs Dory 2.0 (`dory2`) config and tensor inventory.
//!
//! Dory 2.0 is a looped (latent-recurrent) hybrid Gated DeltaProduct (GDP) and
//! full-attention language model. Its `num_hidden_layers` decoder layers are
//! partitioned into three contiguous stages:
//!
//! - `0 .. n_input_layers`: input stage (executed once, no per-layer loop
//!   conditioning);
//! - `n_input_layers .. n_input_layers + n_recurrent_layers`: shared recurrent
//!   stage (executed `n_recurrent_loops` times, up to
//!   `loop_conditioning_max_loops`);
//! - `n_input_layers + n_recurrent_layers .. num_hidden_layers`: output stage
//!   (executed once).
//!
//! Every layer is a single sublayer whose `layer_types[i]` is one of
//! `"linear_attention"` (GDP), `"full_attention"` (GQA), or `"mlp"` (ReLU^2
//! two-matrix FFN). Layers from `n_input_layers` through `num_hidden_layers - 1`
//! carry a `loop_conditioning.*` low-rank adapter and affine modulation block.
//!
//! The published NVFP4 checkpoint (`NVIDIA-Nemotron-Labs-Dory2.0-4B-NVFP4`)
//! uses per-matrix mixed quantization described by `quantization_allocation.json`
//! (`BF16`, `MXFP8` with UE8M0 1x32 scales, or `NVFP4` with FP8 E4M3 1x16 scales
//! and scalar FP32 `weight_scale_2`). Both BF16 and packed MCF containers share
//! the same logical tensor names; `TensorWidth::Nvfp4Packed` halves the inner
//! dimension of quantizable 2D linear weights to match raw NVFP4 safetensors.

use std::collections::BTreeMap;

use serde::{Deserialize, Serialize};
use serde_json::Value;

use crate::arch::{Dory2HFConfig, HFConfig};
use crate::error::ModelError;
use crate::inventory::{
    LayerGeometry, TensorInventory, TensorWidth, checked_dim_add, checked_dim_mul,
};

/// Canonical `model_type` for Dory 2.0 checkpoints.
pub const MODEL_TYPE: &str = "dory2";

/// Upper bound on `num_hidden_layers` accepted in config validation and
/// inventory enumeration, preventing OOM from untrusted configs.
const MAX_LAYERS: i64 = 4096;

/// Upper bound on `n_recurrent_loops` and `loop_conditioning_max_loops`.
const MAX_LOOPS: i64 = 1024;

/// Per-matrix storage format recorded in `quantization_allocation.json`.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Deserialize, Serialize)]
pub enum Dory2QuantFormat {
    #[serde(rename = "BF16")]
    Bf16,
    #[serde(rename = "MXFP8")]
    Mxfp8,
    #[serde(rename = "NVFP4")]
    Nvfp4,
}

/// Parsed `quantization_allocation.json` from a mixed-precision Dory 2.0
/// checkpoint.
#[derive(Clone, Debug, Default, PartialEq, Deserialize, Serialize)]
pub struct Dory2QuantAllocation {
    #[serde(default)]
    pub name: String,
    #[serde(default)]
    pub formats: BTreeMap<String, Dory2QuantFormat>,
    #[serde(default)]
    pub tensor_bytes: u64,
    #[serde(default)]
    pub budget_weight_file_bytes: u64,
}

/// Companion `weight_scale` shape for an NVFP4 2D matrix (one FP8 E4M3 scale
/// per 16 elements along the inner dimension).
pub fn nvfp4_scale_shape(rows: u64, cols: u64) -> Vec<u64> {
    vec![rows, cols.div_ceil(16)]
}

/// Companion `weight_scale` shape for an MXFP8 2D matrix (one UE8M0 scale per
/// 32 elements along the inner dimension).
pub fn mxfp8_scale_shape(rows: u64, cols: u64) -> Vec<u64> {
    vec![rows, cols.div_ceil(32)]
}

/// True when a parsed config names the Dory 2.0 architecture.
pub fn is_dory2_config(cfg: &HFConfig) -> bool {
    let lowered = cfg.model_type.trim().to_ascii_lowercase();
    lowered == MODEL_TYPE
        || cfg
            .architectures
            .iter()
            .any(|arch| arch.to_ascii_lowercase().contains("dory2"))
}

/// Populates `cfg.dory2` and normalises `hidden_act` for Dory 2.0 configs.
pub(crate) fn finish_dory2_config(cfg: &mut HFConfig, root: &Value) -> Result<(), ModelError> {
    if !is_dory2_config(cfg) {
        return Ok(());
    }
    if cfg.hidden_activation.is_empty()
        && let Some(act) = root.get("hidden_act").and_then(Value::as_str)
    {
        cfg.hidden_activation = act.to_string();
    }
    if cfg.dory2.is_none() && root.is_object() {
        let dory2: Dory2HFConfig = serde_json::from_value(root.clone())?;
        cfg.dory2 = Some(dory2);
    }
    Ok(())
}

/// Layer sublayer kind in `layer_types`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum LayerKind {
    LinearAttention,
    FullAttention,
    Mlp,
}

impl LayerKind {
    fn parse(raw: &str, layer: usize) -> Result<Self, String> {
        match raw.trim() {
            "linear_attention" => Ok(Self::LinearAttention),
            "full_attention" => Ok(Self::FullAttention),
            "mlp" => Ok(Self::Mlp),
            other => Err(format!(
                "dory2: unsupported layer_types[{layer}] = {other:?}"
            )),
        }
    }
}

fn u64_of(value: i64) -> u64 {
    u64::try_from(value).unwrap_or(0)
}

/// Validated structural dimensions shared by `tensor_names`, `expected_shape`
/// and `validate_config`.
struct Dory2Dims {
    hidden: u64,
    vocab: u64,
    intermediate: u64,
    num_layers: usize,
    n_input_layers: usize,
    loop_cond_hidden: u64,
    loop_cond_in: u64,
    adapter_rank: u64,
    loop_input_mixing: bool,
    tied_embeddings: bool,
    layers: Vec<LayerKind>,
}

/// GDP linear-attention widths derived from the config.
struct GdpDims {
    q_rows: u64,
    k_rows: u64,
    v_rows: u64,
    v_dim: u64,
    v_heads: u64,
    b_rows: u64,
    conv_channels: u64,
    conv_kernel: u64,
}

impl GdpDims {
    fn of(cfg: &HFConfig) -> Result<Self, String> {
        let k_heads = u64_of(cfg.linear_num_key_heads);
        let k_head_dim = u64_of(cfg.linear_key_head_dim);
        let v_heads = u64_of(cfg.linear_num_value_heads);
        let v_head_dim = u64_of(cfg.linear_value_head_dim);
        let householder = u64_of(cfg.linear_num_householder);
        let conv_kernel = u64_of(cfg.linear_conv_kernel_dim);

        let q_rows = checked_dim_mul(MODEL_TYPE, k_heads, k_head_dim, "gdp q_proj")?;
        let k_rows = checked_dim_mul(MODEL_TYPE, q_rows, householder, "gdp k_proj")?;
        let v_dim = checked_dim_mul(MODEL_TYPE, v_heads, v_head_dim, "gdp v_dim")?;
        let v_rows = checked_dim_mul(MODEL_TYPE, v_dim, householder, "gdp v_proj")?;
        let b_rows = checked_dim_mul(MODEL_TYPE, v_heads, householder, "gdp b_proj")?;
        let qk = checked_dim_add(MODEL_TYPE, q_rows, k_rows, "gdp conv1d q+k")?;
        let conv_channels = checked_dim_add(MODEL_TYPE, qk, v_rows, "gdp conv1d channels")?;
        Ok(Self {
            q_rows,
            k_rows,
            v_rows,
            v_dim,
            v_heads,
            b_rows,
            conv_channels,
            conv_kernel,
        })
    }
}

/// Full-attention widths derived from the config or resolved `LayerGeometry`.
struct FullAttnDims {
    q_rows: u64,
    kv_rows: u64,
}

impl FullAttnDims {
    fn of(cfg: &HFConfig, layer: Option<&LayerGeometry>) -> Result<Self, String> {
        let (heads, kv_heads, head_dim) = match layer {
            Some(g) => (
                g.heads as u64,
                (g.kv_heads as u64).max(1),
                g.head_dim as u64,
            ),
            None => (
                u64_of(cfg.num_attention_heads),
                u64_of(cfg.num_key_value_heads.max(1)),
                u64_of(cfg.head_dim),
            ),
        };
        let q_rows = checked_dim_mul(MODEL_TYPE, heads, head_dim, "full_attention q_proj")?;
        let kv_rows = checked_dim_mul(MODEL_TYPE, kv_heads, head_dim, "full_attention kv_proj")?;
        Ok(Self { q_rows, kv_rows })
    }
}

impl Dory2Dims {
    fn open(cfg: &HFConfig) -> Result<Self, String> {
        let dory2 = cfg
            .dory2
            .as_ref()
            .ok_or_else(|| "dory2: config has no dory2 block".to_string())?;
        if cfg.num_hidden_layers <= 0 {
            return Err("dory2: num_hidden_layers must be positive".to_string());
        }
        if cfg.num_hidden_layers > MAX_LAYERS {
            return Err(format!(
                "dory2: num_hidden_layers {} exceeds maximum {MAX_LAYERS}",
                cfg.num_hidden_layers
            ));
        }
        if dory2.n_input_layers < 0 || dory2.n_recurrent_layers <= 0 || dory2.n_output_layers < 0 {
            return Err(format!(
                "dory2: invalid layer split (input={}, recurrent={}, output={})",
                dory2.n_input_layers, dory2.n_recurrent_layers, dory2.n_output_layers
            ));
        }
        let split_sum = dory2
            .n_input_layers
            .checked_add(dory2.n_recurrent_layers)
            .and_then(|s| s.checked_add(dory2.n_output_layers))
            .ok_or_else(|| "dory2: layer split sum overflow".to_string())?;
        if split_sum != cfg.num_hidden_layers {
            return Err(format!(
                "dory2: n_input_layers ({}) + n_recurrent_layers ({}) + n_output_layers ({}) = {split_sum} != num_hidden_layers ({})",
                dory2.n_input_layers,
                dory2.n_recurrent_layers,
                dory2.n_output_layers,
                cfg.num_hidden_layers
            ));
        }
        let num_layers = cfg.num_hidden_layers as usize;
        if cfg.layer_types.len() != num_layers {
            return Err(format!(
                "dory2: layer_types has {} entries for {num_layers} layers",
                cfg.layer_types.len()
            ));
        }
        let mut layers = Vec::with_capacity(num_layers);
        for (idx, raw) in cfg.layer_types.iter().enumerate() {
            layers.push(LayerKind::parse(raw, idx)?);
        }
        let loop_cond_hidden = u64_of(dory2.loop_conditioning_hidden_size);
        let loop_cond_in_i64 = dory2
            .loop_conditioning_hidden_size
            .checked_mul(2)
            .ok_or_else(|| {
                format!(
                    "dory2: loop_conditioner mlp.0 dimension overflow ({} * 2)",
                    dory2.loop_conditioning_hidden_size
                )
            })?;
        let loop_cond_in = u64_of(loop_cond_in_i64);
        Ok(Self {
            hidden: u64_of(cfg.hidden_size),
            vocab: u64_of(cfg.vocab_size),
            intermediate: u64_of(cfg.intermediate_size.value()),
            num_layers,
            n_input_layers: dory2.n_input_layers as usize,
            loop_cond_hidden,
            loop_cond_in,
            adapter_rank: u64_of(dory2.loop_adapter_rank),
            loop_input_mixing: dory2.loop_input_mixing,
            tied_embeddings: cfg.tie_word_embeddings == Some(true),
            layers,
        })
    }

    fn has_loop_conditioning(&self, layer: usize) -> bool {
        layer >= self.n_input_layers && layer < self.num_layers
    }
}

/// Packs a quantizable 2D matrix width when `width == TensorWidth::Nvfp4Packed`.
fn pack_linear_2d(
    name: &str,
    rows: u64,
    cols: u64,
    width: TensorWidth,
) -> Result<Vec<u64>, String> {
    if width == TensorWidth::Nvfp4Packed {
        if !cols.is_multiple_of(2) {
            return Err(format!(
                "dory2: {name} NVFP4 inner width {cols} must be even"
            ));
        }
        Ok(vec![rows, cols / 2])
    } else {
        Ok(vec![rows, cols])
    }
}

/// Text-tower tensor inventory for Dory 2.0.
#[derive(Clone, Copy, Debug, Default)]
pub struct Dory2Inventory;

impl TensorInventory for Dory2Inventory {
    fn tensor_names(&self, cfg: &HFConfig) -> Vec<String> {
        let Ok(dims) = Dory2Dims::open(cfg) else {
            return Vec::new();
        };
        let mut names = vec![
            "model.embed_tokens.weight".to_string(),
            "model.norm_f.weight".to_string(),
            "model.loop_conditioner.mlp.0.weight".to_string(),
            "model.loop_conditioner.mlp.0.bias".to_string(),
            "model.loop_conditioner.mlp.2.weight".to_string(),
            "model.loop_conditioner.mlp.2.bias".to_string(),
            "model.loop_seam.entry_norm.weight".to_string(),
            "model.loop_seam.entry_gamma.weight".to_string(),
            "model.loop_seam.entry_gamma.bias".to_string(),
            "model.loop_seam.entry_beta.weight".to_string(),
            "model.loop_seam.entry_beta.bias".to_string(),
            "model.loop_seam.exit_gate.weight".to_string(),
            "model.loop_seam.exit_gate.bias".to_string(),
            "model.state_update.base_alpha_raw".to_string(),
            "model.state_update.proj.weight".to_string(),
            "model.state_update.proj.bias".to_string(),
        ];
        if !dims.tied_embeddings {
            names.push("lm_head.weight".to_string());
        }
        if dims.loop_input_mixing {
            names.push("model.loop_seam.input_mix.weight".to_string());
            names.push("model.loop_seam.input_mix.bias".to_string());
        }
        for (layer, &kind) in dims.layers.iter().enumerate() {
            let base = format!("model.layers.{layer}");
            names.push(format!("{base}.norm.weight"));
            match kind {
                LayerKind::LinearAttention => {
                    for leaf in [
                        "mixer.A_log",
                        "mixer.a_proj.weight",
                        "mixer.b_proj.weight",
                        "mixer.conv1d.weight",
                        "mixer.dt_bias",
                        "mixer.k_proj.weight",
                        "mixer.norm.weight",
                        "mixer.out_proj.weight",
                        "mixer.q_proj.weight",
                        "mixer.v_proj.weight",
                        "mixer.z_proj.weight",
                    ] {
                        names.push(format!("{base}.{leaf}"));
                    }
                }
                LayerKind::FullAttention => {
                    for leaf in [
                        "mixer.k_proj.weight",
                        "mixer.o_proj.weight",
                        "mixer.q_proj.weight",
                        "mixer.v_proj.weight",
                    ] {
                        names.push(format!("{base}.{leaf}"));
                    }
                }
                LayerKind::Mlp => {
                    for leaf in ["mixer.down_proj.weight", "mixer.up_proj.weight"] {
                        names.push(format!("{base}.{leaf}"));
                    }
                }
            }
            if dims.has_loop_conditioning(layer) {
                for leaf in [
                    "loop_conditioning.adapter_gate.bias",
                    "loop_conditioning.adapter_gate.weight",
                    "loop_conditioning.beta_head.bias",
                    "loop_conditioning.beta_head.weight",
                    "loop_conditioning.down_proj.weight",
                    "loop_conditioning.gamma_head.bias",
                    "loop_conditioning.gamma_head.weight",
                    "loop_conditioning.gate_head.bias",
                    "loop_conditioning.gate_head.weight",
                    "loop_conditioning.up_proj.weight",
                ] {
                    names.push(format!("{base}.{leaf}"));
                }
            }
        }
        names.sort();
        names.dedup();
        names
    }

    fn expected_shape(
        &self,
        cfg: &HFConfig,
        layers: &[LayerGeometry],
        name: &str,
        width: TensorWidth,
    ) -> Result<Vec<u64>, String> {
        let dims = Dory2Dims::open(cfg)?;
        let h = dims.hidden;
        let lc_h = dims.loop_cond_hidden;
        let rank = dims.adapter_rank;

        match name {
            "model.embed_tokens.weight" => return Ok(vec![dims.vocab, h]),
            "lm_head.weight" if !dims.tied_embeddings => {
                return pack_linear_2d(name, dims.vocab, h, width);
            }
            "model.norm_f.weight"
            | "model.loop_seam.entry_norm.weight"
            | "model.loop_seam.entry_gamma.bias"
            | "model.loop_seam.entry_beta.bias"
            | "model.loop_seam.exit_gate.bias"
            | "model.state_update.base_alpha_raw"
            | "model.state_update.proj.bias" => return Ok(vec![h]),
            "model.loop_seam.input_mix.bias" if dims.loop_input_mixing => return Ok(vec![h]),
            "model.loop_conditioner.mlp.0.bias" | "model.loop_conditioner.mlp.2.bias" => {
                return Ok(vec![lc_h]);
            }
            "model.loop_conditioner.mlp.0.weight" => {
                return pack_linear_2d(name, lc_h, dims.loop_cond_in, width);
            }
            "model.loop_conditioner.mlp.2.weight" => {
                return pack_linear_2d(name, lc_h, lc_h, width);
            }
            "model.loop_seam.entry_gamma.weight"
            | "model.loop_seam.entry_beta.weight"
            | "model.loop_seam.exit_gate.weight" => return pack_linear_2d(name, h, lc_h, width),
            "model.loop_seam.input_mix.weight" if dims.loop_input_mixing => {
                return pack_linear_2d(name, h, lc_h, width);
            }
            "model.state_update.proj.weight" => return pack_linear_2d(name, h, h, width),
            _ => {}
        }

        let rest = name
            .strip_prefix("model.layers.")
            .ok_or_else(|| format!("dory2: unknown tensor {name}"))?;
        let (layer_text, tail) = rest
            .split_once('.')
            .ok_or_else(|| format!("dory2: malformed layer tensor {name}"))?;
        let layer: usize = layer_text
            .parse()
            .map_err(|_| format!("dory2: malformed layer index in {name}"))?;
        let &kind = dims
            .layers
            .get(layer)
            .ok_or_else(|| format!("dory2: layer index {layer} out of range in {name}"))?;

        if tail == "norm.weight" {
            return Ok(vec![h]);
        }

        if let Some(lc_tail) = tail.strip_prefix("loop_conditioning.") {
            if !dims.has_loop_conditioning(layer) {
                return Err(format!(
                    "dory2: layer {layer} is an input layer and has no loop_conditioning ({name})"
                ));
            }
            return match lc_tail {
                "adapter_gate.weight" => pack_linear_2d(name, rank, lc_h, width),
                "adapter_gate.bias" => Ok(vec![rank]),
                "down_proj.weight" => pack_linear_2d(name, rank, h, width),
                "up_proj.weight" => pack_linear_2d(name, h, rank, width),
                "gamma_head.weight" | "beta_head.weight" | "gate_head.weight" => {
                    pack_linear_2d(name, h, lc_h, width)
                }
                "gamma_head.bias" | "beta_head.bias" | "gate_head.bias" => Ok(vec![h]),
                _ => Err(format!("dory2: unknown loop_conditioning tensor {name}")),
            };
        }

        match kind {
            LayerKind::LinearAttention => {
                let gdp = GdpDims::of(cfg)?;
                match tail {
                    "mixer.q_proj.weight" => pack_linear_2d(name, gdp.q_rows, h, width),
                    "mixer.k_proj.weight" => pack_linear_2d(name, gdp.k_rows, h, width),
                    "mixer.v_proj.weight" => pack_linear_2d(name, gdp.v_rows, h, width),
                    "mixer.a_proj.weight" => pack_linear_2d(name, gdp.v_heads, h, width),
                    "mixer.b_proj.weight" => pack_linear_2d(name, gdp.b_rows, h, width),
                    "mixer.z_proj.weight" => pack_linear_2d(name, gdp.v_dim, h, width),
                    "mixer.out_proj.weight" => pack_linear_2d(name, h, gdp.v_dim, width),
                    "mixer.conv1d.weight" => Ok(vec![gdp.conv_channels, 1, gdp.conv_kernel]),
                    "mixer.norm.weight" => Ok(vec![gdp.v_dim]),
                    "mixer.A_log" | "mixer.dt_bias" => Ok(vec![gdp.v_heads]),
                    _ => Err(format!("dory2: unknown linear_attention tensor {name}")),
                }
            }
            LayerKind::FullAttention => {
                let attn = FullAttnDims::of(cfg, layers.get(layer))?;
                match tail {
                    "mixer.q_proj.weight" => pack_linear_2d(name, attn.q_rows, h, width),
                    "mixer.k_proj.weight" | "mixer.v_proj.weight" => {
                        pack_linear_2d(name, attn.kv_rows, h, width)
                    }
                    "mixer.o_proj.weight" => pack_linear_2d(name, h, attn.q_rows, width),
                    _ => Err(format!("dory2: unknown full_attention tensor {name}")),
                }
            }
            LayerKind::Mlp => match tail {
                "mixer.up_proj.weight" => pack_linear_2d(name, dims.intermediate, h, width),
                "mixer.down_proj.weight" => pack_linear_2d(name, h, dims.intermediate, width),
                _ => Err(format!("dory2: unknown mlp tensor {name}")),
            },
        }
    }

    fn validate_config(&self, cfg: &HFConfig) -> Result<(), String> {
        let dory2 = cfg
            .dory2
            .as_ref()
            .ok_or_else(|| "dory2: config has no dory2 block".to_string())?;
        let _dims = Dory2Dims::open(cfg)?;
        for (what, value) in [
            ("hidden_size", cfg.hidden_size),
            ("vocab_size", cfg.vocab_size),
            ("intermediate_size", cfg.intermediate_size.value()),
            ("num_attention_heads", cfg.num_attention_heads),
            ("num_key_value_heads", cfg.num_key_value_heads),
            ("head_dim", cfg.head_dim),
            ("linear_num_key_heads", cfg.linear_num_key_heads),
            ("linear_key_head_dim", cfg.linear_key_head_dim),
            ("linear_num_value_heads", cfg.linear_num_value_heads),
            ("linear_value_head_dim", cfg.linear_value_head_dim),
            ("linear_conv_kernel_dim", cfg.linear_conv_kernel_dim),
            ("linear_num_householder", cfg.linear_num_householder),
            ("n_recurrent_loops", dory2.n_recurrent_loops),
            (
                "loop_conditioning_hidden_size",
                dory2.loop_conditioning_hidden_size,
            ),
            (
                "loop_conditioning_max_loops",
                dory2.loop_conditioning_max_loops,
            ),
            ("loop_adapter_rank", dory2.loop_adapter_rank),
        ] {
            if value <= 0 {
                return Err(format!("dory2: {what} must be positive, got {value}"));
            }
        }
        if dory2.n_recurrent_loops > MAX_LOOPS || dory2.loop_conditioning_max_loops > MAX_LOOPS {
            return Err(format!(
                "dory2: loop counts ({}, max {}) exceed maximum {MAX_LOOPS}",
                dory2.n_recurrent_loops, dory2.loop_conditioning_max_loops
            ));
        }
        if dory2.n_recurrent_loops > dory2.loop_conditioning_max_loops {
            return Err(format!(
                "dory2: n_recurrent_loops ({}) exceeds loop_conditioning_max_loops ({})",
                dory2.n_recurrent_loops, dory2.loop_conditioning_max_loops
            ));
        }
        match dory2.recurrent_kv_cache_mode.as_str() {
            "" | "per_loop" | "last_loop" => {}
            other => {
                return Err(format!(
                    "dory2: unsupported recurrent_kv_cache_mode {other:?}"
                ));
            }
        }
        if cfg.rope_theta != 0.0 && (!cfg.rope_theta.is_finite() || cfg.rope_theta < 0.0) {
            return Err(format!(
                "dory2: rope_theta must be finite and positive, got {}",
                cfg.rope_theta
            ));
        }
        GdpDims::of(cfg)?;
        FullAttnDims::of(cfg, None)?;
        Ok(())
    }

    fn refuses_unlisted(&self, _cfg: &HFConfig, name: &str) -> bool {
        name.starts_with("model.") || name == "lm_head.weight"
    }
}
