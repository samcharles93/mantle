//! Inkling-2-Mini (`inkling2_loop`) configuration and tensor inventory.
//!
//! First step of the A1 work in `INKLING-PLAN.md`: parse the published config
//! and enumerate every tensor the decoder needs, so the loader can be checked
//! against the real naming before any forward code exists. The reference is
//! `rust/oracle/inkling/tiny-model`, which `save_pretrained` wrote in the
//! checkpoint's naming; `tests/inkling_inventory.rs` requires an exact match.
//!
//! The naming rules encoded here:
//!
//! - layers whose `layer_types` entry is `hybrid` are full-attention layers;
//!   every other entry is sliding;
//! - `attn_res.attn_queries.N` feeds layer N+1, so layer 0 has none and the
//!   last index is `layers - 1`;
//! - `attn_res.mlp_queries.N` covers every layer;
//! - message controllers exist only for looped layers;
//! - sliding layers carry depthwise `k_sconv`/`v_sconv` weights, full layers
//!   carry a static tap table plus a per-head dynamic projection.

use std::collections::BTreeMap;
use std::path::Path;

use mcf::{DType, File, SectionType, TensorIndex, bf16_to_f32, fp16_to_f32};

use serde::Deserialize;

/// How a source stores NVFP4 expert codes.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum TensorWidth {
    /// One element per slot: dense checkpoints, and every MCF container (the
    /// native expert dtypes record the logical width).
    Logical,
    /// Two NVFP4 codes per byte, as a safetensors checkpoint stores them.
    Nvfp4Packed,
}

/// True for the companion tensors `pack` folds into a native expert payload.
/// A container that still carries them is malformed for Mantle's loader.
pub fn is_expert_companion(name: &str) -> bool {
    name.ends_with("_weight_scale")
        || name.ends_with("_weight_amax")
        || name.ends_with("_outer_scale_denominator")
}

/// Fields of a text `config.json` the decoder needs. Unknown keys are ignored
/// (the real config carries vision and quantization blocks too).
#[derive(Clone, Debug, Deserialize)]
pub struct InklingConfig {
    pub hidden_size: usize,
    pub num_hidden_layers: usize,
    pub num_attention_heads: usize,
    pub num_key_value_heads: usize,
    pub head_dim: usize,
    #[serde(default)]
    pub sliding_window_size: usize,
    #[serde(default)]
    pub swa_num_attention_heads: usize,
    #[serde(default)]
    pub swa_num_key_value_heads: usize,
    #[serde(default)]
    pub swa_head_dim: usize,
    #[serde(default)]
    pub is_varloop: bool,
    #[serde(default)]
    pub d_rel: usize,
    #[serde(default)]
    pub rel_extent: usize,
    #[serde(default)]
    pub log_scaling_n_floor: usize,
    #[serde(default)]
    pub log_scaling_alpha: f64,
    #[serde(default)]
    pub n_layers_per_attn_res_block: usize,
    #[serde(default)]
    pub moe_intermediate_size: usize,
    #[serde(default)]
    pub n_routed_experts: usize,
    #[serde(default)]
    pub num_experts_per_tok: usize,
    #[serde(default)]
    pub route_scale: f64,
    #[serde(default)]
    pub rms_norm_eps: f64,
    #[serde(default)]
    pub conv_kernel_size: usize,
    #[serde(default = "default_hidden_act")]
    pub hidden_act: String,
    #[serde(default)]
    pub layer_types: Vec<String>,
    #[serde(default)]
    pub loop_layer_index_start: usize,
    #[serde(default)]
    pub loop_layer_index_end: usize,
    #[serde(default)]
    pub loop_num_passes: usize,
    #[serde(default)]
    pub loop_gate_rank: usize,
    #[serde(default)]
    pub vocab_size: usize,
    #[serde(default)]
    pub unpadded_vocab_size: usize,
    #[serde(default)]
    pub max_position_embeddings: usize,
    #[serde(default)]
    pub final_logit_softcapping: f64,
    #[serde(default)]
    pub mlp_gate_softcap: f64,
    #[serde(default)]
    pub mlp_up_softcap: f64,
    #[serde(default)]
    pub qk_l2_clip_threshold: f64,
    #[serde(default)]
    pub rel_l2_clip_threshold: f64,
    #[serde(default = "default_scoring_func")]
    pub scoring_func: String,
}

fn default_hidden_act() -> String {
    "silu".to_string()
}

fn default_scoring_func() -> String {
    "sigmoid".to_string()
}

/// Copies `from` to `to` when `to` is absent, leaving both when it is set.
fn alias(object: &mut serde_json::Map<String, serde_json::Value>, from: &str, to: &str) {
    if object.contains_key(to) {
        return;
    }
    if let Some(value) = object.get(from).cloned() {
        object.insert(to.to_string(), value);
    }
}

impl InklingConfig {
    /// Parses a config blob. Fields under `text_config` win over the root, the
    /// same merge `load_hf_config_bytes` applies for other multimodal models.
    pub fn parse(raw: &[u8]) -> Result<Self, String> {
        let mut value: serde_json::Value =
            serde_json::from_slice(raw).map_err(|err| format!("inkling config: {err}"))?;
        if let Some(text) = value.get("text_config").cloned()
            && let (Some(root), Some(text)) = (value.as_object_mut(), text.as_object())
        {
            for (key, entry) in text {
                root.insert(key.clone(), entry.clone());
            }
        }
        // The published `config.json` uses the HF aliases and keeps the loop
        // topology under `loop_config`; the tiny reference config spells the
        // fields out flat. Accept both spellings.
        if let Some(object) = value.as_object_mut() {
            alias(object, "model_max_length", "max_position_embeddings");
            alias(object, "sconv_kernel_size", "conv_kernel_size");
            alias(object, "intermediate_size", "moe_intermediate_size");
            if let Some(serde_json::Value::Object(loop_config)) = object.get("loop_config").cloned()
            {
                for (from, to) in [
                    ("core_start", "loop_layer_index_start"),
                    ("core_end", "loop_layer_index_end"),
                    ("num_passes", "loop_num_passes"),
                    ("gate_rank", "loop_gate_rank"),
                    ("is_varloop", "is_varloop"),
                ] {
                    if let Some(entry) = loop_config.get(from) {
                        object
                            .entry(to.to_string())
                            .or_insert_with(|| entry.clone());
                    }
                }
            }
        }
        let mut config: Self =
            serde_json::from_value(value).map_err(|err| format!("inkling config: {err}"))?;
        if config.is_varloop {
            return Err("inkling: is_varloop checkpoints are not supported".to_string());
        }
        if config.layer_types.is_empty() {
            // The reference derives the list from the layer index, not from
            // `n_layers_per_attn_res_block`: every sixth layer is full.
            config.layer_types = (0..config.num_hidden_layers)
                .map(|layer| {
                    if (layer + 1) % 6 == 0 {
                        "hybrid".to_string()
                    } else {
                        "hybrid_sliding".to_string()
                    }
                })
                .collect();
        }
        Ok(config)
    }

    pub fn q_dim(&self) -> usize {
        self.num_attention_heads * self.head_dim
    }

    pub fn kv_dim(&self) -> usize {
        self.num_key_value_heads * self.head_dim
    }

    pub fn loop_layers(&self) -> usize {
        self.loop_layer_index_end
            .saturating_sub(self.loop_layer_index_start)
    }

    pub fn is_full(&self, layer: usize) -> bool {
        self.layer_types
            .get(layer)
            .is_some_and(|kind| kind == "hybrid")
    }

    pub fn is_loop_layer(&self, layer: usize) -> bool {
        layer >= self.loop_layer_index_start && layer < self.loop_layer_index_end
    }

    /// Every tensor name the decoder reads, sorted and deduplicated. The shape
    /// rules are documented in the module docs; `tests/inkling_inventory.rs`
    /// requires this list to equal the checkpoint's exactly.
    pub fn tensor_names(&self) -> Vec<String> {
        let mut names: Vec<String> = Vec::new();
        let mut push = |name: String| names.push(name);
        push("model.llm.embed.weight".into());
        push("model.llm.embed_norm.weight".into());
        push("model.llm.norm.weight".into());
        push("model.llm.unembed.weight".into());
        push("model.llm.attn_res.output_query".into());
        for layer in 0..self.num_hidden_layers {
            push(format!("model.llm.attn_res.mlp_queries.{layer}"));
            if layer > 0 {
                push(format!("model.llm.attn_res.attn_queries.{}", layer - 1));
            }
        }
        if self.loop_layers() > 0 {
            push("model.llm.middle_cycle_cross_pass_queries".into());
            push("model.llm.middle_cycle_cross_pass_kv_queries".into());
        }
        for layer in 0..self.num_hidden_layers {
            let base = format!("model.llm.layers.{layer}");
            push(format!("{base}.mlp_norm.weight"));
            push(format!("{base}.mlp_sconv.weight"));
            push(format!("{base}.attn_sconv.weight"));
            push(format!("{base}.mlp.gate.weight"));
            push(format!("{base}.mlp.gate.bias"));
            push(format!("{base}.mlp.experts.w13_weight"));
            push(format!("{base}.mlp.experts.w2_weight"));
            push(format!("{base}.attn.wq_du.weight"));
            push(format!("{base}.attn.wk_dv.weight"));
            push(format!("{base}.attn.wv_dv.weight"));
            push(format!("{base}.attn.wo_ud.weight"));
            push(format!("{base}.attn.gate_attn.weight"));
            push(format!("{base}.attn.wr_du.weight"));
            push(format!("{base}.attn.rel_logits_proj.proj"));
            push(format!("{base}.attn.attn_sink_proj.weight"));
            push(format!("{base}.attn.q_l2_clip.scale"));
            push(format!("{base}.attn.rel_l2_clip.scale"));
            if self.is_full(layer) {
                push(format!("{base}.q_input_norm.weight"));
                push(format!("{base}.k_input_norm.weight"));
                push(format!("{base}.v_input_norm.weight"));
                push(format!("{base}.attn.k_sconv.static_w"));
                push(format!("{base}.attn.k_sconv.weight_proj"));
                push(format!("{base}.attn.v_sconv.static_w"));
                push(format!("{base}.attn.v_sconv.weight_proj"));
            } else {
                push(format!("{base}.attn_norm.weight"));
                push(format!("{base}.attn.k_sconv.weight"));
                push(format!("{base}.attn.v_sconv.weight"));
            }
            if self.is_loop_layer(layer) {
                for gate in ["attn", "k", "v", "mlp"] {
                    push(format!("{base}.controllers.{gate}.down_weight"));
                    push(format!("{base}.controllers.{gate}.forget_weight"));
                    push(format!("{base}.controllers.{gate}.gain_weight"));
                }
            }
        }
        names.sort();
        names.dedup();
        names
    }

    /// Bias width of a layer's relative-state projection: `sliding_window_size`
    /// on sliding layers, `rel_extent` on full ones.
    pub fn rel_logits_width(&self, layer: usize) -> usize {
        if self.is_full(layer) {
            self.rel_extent
        } else {
            self.sliding_window_size
        }
    }

    /// Head counts per layer type; the `swa_*` fields fall back to the base
    /// values when a config omits them.
    pub fn heads_for(&self, layer: usize) -> usize {
        if self.is_full(layer) || self.swa_num_attention_heads == 0 {
            self.num_attention_heads
        } else {
            self.swa_num_attention_heads
        }
    }

    pub fn kv_heads_for(&self, layer: usize) -> usize {
        if self.is_full(layer) || self.swa_num_key_value_heads == 0 {
            self.num_key_value_heads
        } else {
            self.swa_num_key_value_heads
        }
    }

    pub fn head_dim_for(&self, layer: usize) -> usize {
        if self.is_full(layer) || self.swa_head_dim == 0 {
            self.head_dim
        } else {
            self.swa_head_dim
        }
    }

    pub fn q_dim_for(&self, layer: usize) -> usize {
        self.heads_for(layer) * self.head_dim_for(layer)
    }

    pub fn kv_dim_for(&self, layer: usize) -> usize {
        self.kv_heads_for(layer) * self.head_dim_for(layer)
    }

    /// The shape a checkpoint tensor must have.
    ///
    /// `width` says how the source stores expert codes. The published NVFP4
    /// safetensors packs two codes per byte (`U8`, last dimension halved);
    /// MXFP8 is full width; an MCF container carries the native dtype at
    /// logical width. The caller states which it holds, so the loader and the
    /// checkpoint tests share these rules instead of restating them.
    pub fn expected_shape(&self, name: &str, width: TensorWidth) -> Result<Vec<u64>, String> {
        let h = self.hidden_size as u64;
        let experts = self.n_routed_experts as u64;
        let moe = self.moe_intermediate_size as u64;
        let conv = self.conv_kernel_size as u64;
        let d_rel = self.d_rel as u64;
        let gate_rank = self.loop_gate_rank as u64;
        let vocab = self.vocab_size as u64;
        let packed = width == TensorWidth::Nvfp4Packed;

        match name {
            "model.llm.embed.weight" | "model.llm.unembed.weight" => return Ok(vec![vocab, h]),
            "model.llm.embed_norm.weight" | "model.llm.norm.weight" => return Ok(vec![h]),
            "model.llm.attn_res.output_query" => return Ok(vec![h]),
            "model.llm.middle_cycle_cross_pass_queries"
            | "model.llm.middle_cycle_cross_pass_kv_queries" => {
                return Ok(vec![2 * self.loop_layers() as u64, h]);
            }
            _ => {}
        }
        if let Some(rest) = name.strip_prefix("model.llm.attn_res.mlp_queries.") {
            rest.parse::<usize>()
                .map_err(|_| format!("inkling: bad query index {rest}"))?;
            return Ok(vec![h]);
        }
        if let Some(rest) = name.strip_prefix("model.llm.attn_res.attn_queries.") {
            let index: usize = rest
                .parse()
                .map_err(|_| format!("inkling: bad query index {rest}"))?;
            // Query `index` feeds layer `index + 1`.
            return Ok(if self.is_full(index + 1) {
                vec![3, h]
            } else {
                vec![h]
            });
        }
        let layer = name
            .strip_prefix("model.llm.layers.")
            .and_then(|rest| rest.split_once('.'))
            .and_then(|(index, _)| index.parse::<usize>().ok())
            .ok_or_else(|| format!("inkling: unknown tensor {name}"))?;
        let full = self.is_full(layer);
        let layer_heads = self.heads_for(layer) as u64;
        let layer_head_dim = self.head_dim_for(layer) as u64;
        let layer_q_dim = self.q_dim_for(layer) as u64;
        let layer_kv_dim = self.kv_dim_for(layer) as u64;
        let layer_kv_heads = self.kv_heads_for(layer) as u64;
        let suffix = name
            .split_once(&format!(".layers.{layer}."))
            .map(|(_, rest)| rest)
            .unwrap_or("");
        let dims =
            match suffix {
                "mlp_norm.weight" => vec![h],
                "attn_norm.weight" if !full => vec![h],
                "q_input_norm.weight" | "k_input_norm.weight" | "v_input_norm.weight" if full => {
                    vec![h]
                }
                "mlp_sconv.weight" | "attn_sconv.weight" => vec![h, 1, conv],
                "mlp.gate.weight" => vec![experts, h],
                "mlp.gate.bias" => vec![experts],
                "mlp.experts.w13_weight" => {
                    vec![experts, 2 * moe, if packed { h / 2 } else { h }]
                }
                "mlp.experts.w2_weight" => {
                    vec![experts, h, if packed { moe / 2 } else { moe }]
                }
                "attn.wq_du.weight" | "attn.gate_attn.weight" => vec![layer_q_dim, h],
                "attn.wk_dv.weight" | "attn.wv_dv.weight" => vec![layer_kv_dim, h],
                "attn.wo_ud.weight" => vec![h, layer_q_dim],
                "attn.wr_du.weight" => vec![layer_heads * d_rel, h],
                "attn.rel_logits_proj.proj" => vec![d_rel, self.rel_logits_width(layer) as u64],
                "attn.attn_sink_proj.weight" => vec![layer_heads, h],
                "attn.q_l2_clip.scale" => vec![layer_heads, layer_head_dim],
                "attn.rel_l2_clip.scale" => vec![layer_heads, d_rel],
                "attn.k_sconv.weight" | "attn.v_sconv.weight" if !full => {
                    vec![layer_kv_dim, 1, conv]
                }
                "attn.k_sconv.static_w" | "attn.v_sconv.static_w" if full => {
                    vec![conv, layer_kv_dim]
                }
                "attn.k_sconv.weight_proj" | "attn.v_sconv.weight_proj" if full => {
                    vec![layer_kv_heads * conv, h]
                }
                rest if rest.starts_with("controllers.") && self.is_loop_layer(layer) => {
                    let gate = rest.strip_prefix("controllers.").unwrap_or("");
                    match gate {
                        "attn.down_weight" | "k.down_weight" | "v.down_weight"
                        | "mlp.down_weight" => vec![gate_rank, 2 * h],
                        "attn.forget_weight" | "k.forget_weight" | "v.forget_weight"
                        | "mlp.forget_weight" => vec![h, gate_rank],
                        "attn.gain_weight" | "k.gain_weight" | "v.gain_weight"
                        | "mlp.gain_weight" => vec![h, gate_rank],
                        _ => return Err(format!("inkling: unknown tensor {name}")),
                    }
                }
                _ => return Err(format!("inkling: unknown tensor {name}")),
            };
        Ok(dims)
    }

    /// Names in `available` that the inventory does not expect, and expected
    /// names the checkpoint does not carry.
    pub fn inventory_diff(&self, available: &BTreeMap<String, ()>) -> (Vec<String>, Vec<String>) {
        let expected: BTreeMap<String, ()> =
            self.tensor_names().into_iter().map(|n| (n, ())).collect();
        let missing: Vec<String> = expected
            .keys()
            .filter(|name| !available.contains_key(*name))
            .cloned()
            .collect();
        let extra: Vec<String> = available
            .keys()
            .filter(|name| !expected.contains_key(*name))
            .cloned()
            .collect();
        (missing, extra)
    }
}

/// One tensor's location in the container. Raw bytes plus dtype and shape;
/// typed accessors and quant layouts are built on top by the forward.
#[derive(Clone, Debug)]
pub struct TensorView {
    pub dtype: DType,
    pub shape: Vec<u64>,
    /// Absolute file offset (MCF references are absolute).
    pub offset: u64,
    pub size: u64,
}

/// The Inkling decoder's weights, validated against the config and held as
/// views into the container's tensor-data payload.
///
/// `tensor_data` borrows the mapping once; `bytes` slices a tensor out of that
/// borrow. No copy is made and no self-referential struct is needed.
pub struct InklingWeights {
    file: File,
    data_base: u64,
    pub config: InklingConfig,
    tensors: BTreeMap<String, TensorView>,
}

impl InklingWeights {
    /// Maps `path`, parses the config, and validates every inventory tensor:
    /// present, correctly shaped for its layer type, expert dtypes recognised,
    /// and no stray expert companions (a container carrying `_weight_scale` or
    /// `_amax` tensors claims a format its payload does not hold).
    pub fn open(path: impl AsRef<Path>) -> Result<Self, String> {
        let path = path.as_ref();
        let file =
            File::map(path).map_err(|err| format!("inkling: map {}: {err}", path.display()))?;
        let config_section = file
            .section(SectionType::HF_CONFIG_JSON)
            .ok_or_else(|| "inkling: container has no HF config section".to_string())?;
        let config = InklingConfig::parse(
            file.section_data(config_section)
                .map_err(|err| format!("inkling: config section: {err}"))?,
        )?;
        let index_section = file
            .section(SectionType::TENSOR_INDEX)
            .ok_or_else(|| "inkling: container has no tensor index".to_string())?;
        let index_bytes = file
            .section_data(index_section)
            .map_err(|err| format!("inkling: tensor index: {err}"))?;
        let index = TensorIndex::parse(index_bytes)
            .map_err(|err| format!("inkling: tensor index: {err}"))?;
        let mut tensors = BTreeMap::new();
        for slot in 0..index.count() {
            let entry = index
                .entry(slot)
                .map_err(|err| format!("inkling: tensor index entry {slot}: {err}"))?;
            let name = index
                .name(slot)
                .map_err(|err| format!("inkling: tensor name {slot}: {err}"))?
                .to_string();
            if is_expert_companion(&name) {
                return Err(format!(
                    "inkling: container carries the expert companion {name}; a native expert \
                     payload already folds it"
                ));
            }
            let shape = index
                .shape(slot)
                .map_err(|err| format!("inkling: tensor shape {slot}: {err}"))?;
            tensors.insert(
                name,
                TensorView {
                    dtype: entry.dtype,
                    shape,
                    offset: entry.data_off,
                    size: entry.data_size,
                },
            );
        }

        for name in config.tensor_names() {
            let view = tensors
                .get(&name)
                .ok_or_else(|| format!("inkling: missing tensor {name}"))?;
            let want = config.expected_shape(&name, TensorWidth::Logical)?;
            if view.shape != want {
                return Err(format!(
                    "inkling: {name} has shape {:?}, expected {want:?}",
                    view.shape
                ));
            }
            if name.contains(".mlp.experts.") {
                let known = matches!(
                    view.dtype,
                    DType::F32 | DType::F16 | DType::BF16 | DType::NVFP4 | DType::MXFP8
                );
                if !known {
                    return Err(format!(
                        "inkling: {name} has expert dtype {} which the loader does not decode",
                        view.dtype
                    ));
                }
            }
        }

        let data_section = file
            .section(SectionType::TENSOR_DATA)
            .ok_or_else(|| "inkling: container has no tensor data".to_string())?;
        Ok(Self {
            data_base: data_section.offset,
            file,
            config,
            tensors,
        })
    }

    /// The container's tensor-data payload, borrowed from the mapping.
    pub fn tensor_data(&self) -> Result<&[u8], String> {
        let section = self
            .file
            .section(SectionType::TENSOR_DATA)
            .ok_or_else(|| "inkling: container has no tensor data".to_string())?;
        self.file
            .section_data(section)
            .map_err(|err| format!("inkling: tensor data: {err}"))
    }

    /// Tensor bytes, sliced straight from the mapped payload. The borrow is
    /// derived from `self`, so a caller cannot accidentally pass another
    /// container's data.
    pub fn bytes(&self, name: &str) -> Option<&[u8]> {
        let view = self.tensors.get(name)?;
        let data = self.tensor_data().ok()?;
        let start = usize::try_from(view.offset.checked_sub(self.data_base)?).ok()?;
        let end = start.checked_add(usize::try_from(view.size).ok()?)?;
        data.get(start..end)
    }

    pub fn tensor(&self, name: &str) -> Option<&TensorView> {
        self.tensors.get(name)
    }

    pub fn tensor_count(&self) -> usize {
        self.tensors.len()
    }

    /// A dense tensor decoded to `f32`.
    ///
    /// The tiny container is `f32` throughout and the published backbone is
    /// BF16; both decode here, as does F16. The native expert dtypes
    /// (`NVFP4`, `MXFP8`) are compound payloads with their own kernels and are
    /// refused rather than misread as dense elements.
    pub fn f32_tensor(&self, name: &str) -> Result<F32Tensor, String> {
        let view = self
            .tensors
            .get(name)
            .ok_or_else(|| format!("inkling: no tensor {name}"))?;
        let bytes = self
            .bytes(name)
            .ok_or_else(|| format!("inkling: tensor {name} lies outside the tensor data"))?;
        let values = decode_f32(name, view.dtype, bytes)?;
        Ok(F32Tensor {
            shape: view.shape.clone(),
            values,
        })
    }
}

/// Decode a dense payload to `f32`. Ragged payloads are refused so a
/// truncated container cannot read past the tensor's elements.
fn decode_f32(name: &str, dtype: DType, bytes: &[u8]) -> Result<Vec<f32>, String> {
    let width = match dtype {
        DType::F32 => 4,
        DType::BF16 | DType::F16 => 2,
        other => {
            return Err(format!(
                "inkling: {name} has dtype {other}; only f32, bf16 and f16 are dense here"
            ));
        }
    };
    if !bytes.len().is_multiple_of(width) {
        return Err(format!(
            "inkling: {name} has {} bytes, not a whole number of {width}-byte elements",
            bytes.len()
        ));
    }
    Ok(match dtype {
        DType::F32 => bytes
            .as_chunks::<4>()
            .0
            .iter()
            .map(|chunk| f32::from_le_bytes(*chunk))
            .collect(),
        DType::BF16 => bytes
            .as_chunks::<2>()
            .0
            .iter()
            .map(|chunk| bf16_to_f32(u16::from_le_bytes(*chunk)))
            .collect(),
        DType::F16 => bytes
            .as_chunks::<2>()
            .0
            .iter()
            .map(|chunk| fp16_to_f32(u16::from_le_bytes(*chunk)))
            .collect(),
        _ => unreachable!("dtype width checked above"),
    })
}

/// A dense container tensor decoded to `f32`, with the two contractions the
/// forward needs over a weight matrix.
///
/// The decode copies. Gate and layer-diff weights are small; the token loop's
/// hot matrices will want a borrowed typed view when the wiring lands.
pub struct F32Tensor {
    pub shape: Vec<u64>,
    pub values: Vec<f32>,
}

impl F32Tensor {
    /// Rows and columns of a rank-2 tensor.
    pub fn rows_cols(&self) -> Result<(usize, usize), String> {
        let [rows, cols] = self.shape.as_slice() else {
            return Err(format!(
                "inkling: expected a rank-2 tensor, got {:?}",
                self.shape
            ));
        };
        let rows = usize::try_from(*rows)
            .map_err(|_| format!("inkling: row count {rows} overflows usize"))?;
        let cols = usize::try_from(*cols)
            .map_err(|_| format!("inkling: column count {cols} overflows usize"))?;
        Ok((rows, cols))
    }

    /// `out[r] = sum_c self[r, c] * x[c]`.
    pub fn matvec(&self, x: &[f32], out: &mut [f32]) -> Result<(), String> {
        let (rows, cols) = self.rows_cols()?;
        if x.len() != cols || out.len() != rows || self.values.len() != rows * cols {
            return Err(format!(
                "inkling: matvec shape mismatch: {:?} times {} into {}",
                self.shape,
                x.len(),
                out.len()
            ));
        }
        for (row, slot) in out.iter_mut().enumerate() {
            let weights = &self.values[row * cols..(row + 1) * cols];
            *slot = weights.iter().zip(x).map(|(w, v)| w * v).sum();
        }
        Ok(())
    }

    /// `out[c] = sum_r self[r, c] * x[r]`.
    ///
    /// The relative-position projection is stored `[d_rel, extent]` and
    /// contracts over its first axis, so it needs this orientation.
    pub fn matvec_transposed(&self, x: &[f32], out: &mut [f32]) -> Result<(), String> {
        let (rows, cols) = self.rows_cols()?;
        if x.len() != rows || out.len() != cols || self.values.len() != rows * cols {
            return Err(format!(
                "inkling: transposed matvec shape mismatch: {:?} times {} into {}",
                self.shape,
                x.len(),
                out.len()
            ));
        }
        out.fill(0.0);
        for (row, weights) in self.values.chunks_exact(cols).enumerate() {
            let x = x[row];
            for (slot, weight) in out.iter_mut().zip(weights) {
                *slot += weight * x;
            }
        }
        Ok(())
    }
}

/// `rms0(x) = x / sqrt(mean(x^2) + eps)` with no weight.
///
/// This is not [`crate::forward`]'s `l2_norm_in_place`: that divides by
/// `sqrt(sum(x^2) + 1e-6)`, a sum with a fixed epsilon. The reference uses the
/// mean square with the caller's epsilon. Note the epsilons differ by call
/// site: the block-attention stack hardcodes 1e-6 in the reference, while the
/// value norm passes `rms_norm_eps` from the config.
pub fn rms0(dst: &mut [f32], src: &[f32], eps: f32) {
    let mean_square = src.iter().map(|v| v * v).sum::<f32>() / src.len().max(1) as f32;
    let scale = 1.0 / (mean_square + eps).sqrt();
    for (out, value) in dst.iter_mut().zip(src) {
        *out = value * scale;
    }
}

/// Weighted RMSNorm: `rms0(x; eps) * weight`.
///
/// The layer input norms (`attn_norm`, the three full-layer input norms and
/// the post-attention norm) are this form; the block stack and the value norm
/// use bare [`rms0`].
pub fn rms_norm(dst: &mut [f32], src: &[f32], weight: &[f32], eps: f32) -> Result<(), String> {
    if src.len() != weight.len() || dst.len() != src.len() {
        return Err(format!(
            "inkling: rms_norm shape mismatch: {} values, {} weights, {} outputs",
            src.len(),
            weight.len(),
            dst.len()
        ));
    }
    rms0(dst, src, eps);
    for (value, weight) in dst.iter_mut().zip(weight) {
        *value *= weight;
    }
    Ok(())
}

/// Per-head L2 clip: `x * min(threshold / (|x| + 1e-6), 1)`.
///
/// Each contiguous `head_dim` chunk is one head's vector. The 1e-6 is the
/// reference's own stabiliser inside the clip, unrelated to the norm epsilons.
pub fn l2_clip_headwise(
    dst: &mut [f32],
    src: &[f32],
    head_dim: usize,
    threshold: f32,
) -> Result<(), String> {
    if head_dim == 0 || src.len() != dst.len() || !src.len().is_multiple_of(head_dim) {
        return Err(format!(
            "inkling: l2 clip shape mismatch: {} values into {}, head dim {head_dim}",
            src.len(),
            dst.len()
        ));
    }
    dst.copy_from_slice(src);
    l2_clip_in_place(dst, head_dim, threshold);
    Ok(())
}

fn l2_clip_in_place(values: &mut [f32], head_dim: usize, threshold: f32) {
    for row in values.chunks_exact_mut(head_dim) {
        let norm = row.iter().map(|v| v * v).sum::<f32>().sqrt();
        let factor = (threshold / (norm + 1e-6)).min(1.0);
        for value in row {
            *value *= factor;
        }
    }
}

/// [`l2_clip_headwise`] after a learned per-element scale.
///
/// `scale` has the same element layout as `src` (`heads * head_dim` values).
pub fn scaled_l2_clip_headwise(
    dst: &mut [f32],
    src: &[f32],
    scale: &[f32],
    head_dim: usize,
    threshold: f32,
) -> Result<(), String> {
    if scale.len() != src.len() || dst.len() != src.len() {
        return Err(format!(
            "inkling: scaled l2 clip has {} scale values and {} outputs for {} inputs",
            scale.len(),
            dst.len(),
            src.len()
        ));
    }
    for ((out, value), scale) in dst.iter_mut().zip(src).zip(scale) {
        *out = value * scale;
    }
    if head_dim == 0 || !dst.len().is_multiple_of(head_dim) {
        return Err(format!(
            "inkling: l2 clip head dim {head_dim} does not divide {}",
            dst.len()
        ));
    }
    l2_clip_in_place(dst, head_dim, threshold);
    Ok(())
}

/// Per-position log scaling: `x * (1 + alpha * ln(max((position + 1) / floor, 1)))`.
///
/// `positions` holds the absolute position id of each `width`-wide row. The
/// full layers apply this after the scaled L2 clip on their queries and on the
/// relative-position states.
pub fn log_scale_positions(
    dst: &mut [f32],
    src: &[f32],
    width: usize,
    positions: &[usize],
    alpha: f32,
    floor: usize,
) -> Result<(), String> {
    if width == 0 || src.len() != dst.len() || floor == 0 || src.len() != width * positions.len() {
        return Err(format!(
            "inkling: log scale shape mismatch: {} values into {}, width {width}, \
             {} positions, floor {floor}",
            src.len(),
            dst.len(),
            positions.len()
        ));
    }
    for ((row, position), src_row) in dst
        .chunks_exact_mut(width)
        .zip(positions)
        .zip(src.chunks_exact(width))
    {
        let ratio = ((position + 1) as f32 / floor as f32).max(1.0);
        let scale = 1.0 + alpha * ratio.ln();
        for (slot, value) in row.iter_mut().zip(src_row) {
            *slot = value * scale;
        }
    }
    Ok(())
}

/// Shape of one relative-bias contraction, grouped so the primitive keeps a
/// readable argument list.
#[derive(Clone, Copy, Debug)]
pub struct RelativeBiasGeometry {
    pub heads: usize,
    pub seq: usize,
    pub kv_len: usize,
    pub d_rel: usize,
}

/// The hidden-states-conditioned relative-position bias.
///
/// `states` is flat `[seq, heads, d_rel]` (the clipped relative states),
/// `proj` is the container's `[d_rel, extent]` table, and `distances` is flat
/// `[seq, kv_len]` holding `query position - key position`. Each head's state
/// vector contracts with the table at the key's backward distance. Entries
/// whose distance is negative or at least `extent` are exactly zero and are
/// never used to index the table; `dst` is `[heads, seq, kv_len]`.
pub fn relative_position_bias(
    dst: &mut [f32],
    states: &[f32],
    proj: &F32Tensor,
    geometry: RelativeBiasGeometry,
    distances: &[i64],
) -> Result<(), String> {
    let RelativeBiasGeometry {
        heads,
        seq,
        kv_len,
        d_rel,
    } = geometry;
    let (proj_rows, extent) = proj.rows_cols()?;
    if heads == 0
        || proj_rows != d_rel
        || states.len() != seq * heads * d_rel
        || distances.len() != seq * kv_len
        || dst.len() != heads * seq * kv_len
    {
        return Err(format!(
            "inkling: relative bias shape mismatch: states {}, proj {:?}, \
             {} distances, {} outputs",
            states.len(),
            proj.shape,
            distances.len(),
            dst.len()
        ));
    }
    for head in 0..heads {
        for query in 0..seq {
            let state = &states[(query * heads + head) * d_rel..][..d_rel];
            for key in 0..kv_len {
                let distance = distances[query * kv_len + key];
                let slot = (head * seq + query) * kv_len + key;
                dst[slot] = if distance < 0 || distance as usize >= extent {
                    0.0
                } else {
                    let column = distance as usize;
                    state
                        .iter()
                        .enumerate()
                        .map(|(row, value)| value * proj.values[row * extent + column])
                        .sum()
                };
            }
        }
    }
    Ok(())
}

/// The block attention residual for several queries over one stack.
///
/// `states` is row-major `rows * hidden`; it holds the block states plus the
/// current partial sum. Every row is normalised once into `normalised` (caller
/// scratch of the same length), then each query scores the rows at
/// `1/sqrt(hidden)`, softmaxes over them and mixes the **normalised** rows into
/// its output. A full layer passes three queries (q, k, v inputs) in one call,
/// matching the reference, which normalises once and runs one matmul per query.
///
/// `eps` is the block stack's epsilon, a literal 1e-6 in the reference, not the
/// config's `rms_norm_eps`.
pub fn block_attention_residual_multi(
    states: &[f32],
    rows: usize,
    queries: &[&[f32]],
    eps: f32,
    normalised: &mut [f32],
    outs: &mut [&mut [f32]],
) -> Result<(), String> {
    if rows == 0 || rows > 8 {
        return Err("inkling: block residual supports 1 to 8 rows".into());
    }
    let hidden = states.len() / rows;
    if hidden == 0 || states.len() != rows * hidden || normalised.len() != states.len() {
        return Err("inkling: block residual stack shape mismatch".into());
    }
    if queries.len() != outs.len() {
        return Err("inkling: block residual query and output counts differ".into());
    }
    if queries.iter().any(|query| query.len() != hidden)
        || outs.iter().any(|out| out.len() != hidden)
    {
        return Err("inkling: block residual query or output width mismatch".into());
    }
    for (index, row) in states.chunks_exact(hidden).enumerate() {
        rms0(
            &mut normalised[index * hidden..(index + 1) * hidden],
            row,
            eps,
        );
    }
    let scale = 1.0 / (hidden as f32).sqrt();
    let mut scores = [0.0f32; 8];
    for (query, out) in queries.iter().zip(outs.iter_mut()) {
        for index in 0..rows {
            let row = &normalised[index * hidden..(index + 1) * hidden];
            let dot: f32 = row.iter().zip(*query).map(|(a, b)| a * b).sum();
            scores[index] = dot * scale;
        }
        let max = scores[..rows]
            .iter()
            .copied()
            .fold(f32::NEG_INFINITY, f32::max);
        let mut total = 0.0f32;
        for score in &mut scores[..rows] {
            *score = (*score - max).exp();
            total += *score;
        }
        out.fill(0.0);
        for index in 0..rows {
            let weight = scores[index] / total;
            let row = &normalised[index * hidden..(index + 1) * hidden];
            for (slot, value) in out.iter_mut().zip(row) {
                *slot += weight * value;
            }
        }
    }
    Ok(())
}

/// One-query convenience wrapper over [`block_attention_residual_multi`].
///
/// Allocates two buffers per call, so it is for tests and simple call sites:
/// the token loop must call the multi form with caller scratch.
pub fn block_attention_residual(
    states: &[&[f32]],
    query: &[f32],
    eps: f32,
    out: &mut [f32],
) -> Result<(), String> {
    let rows = states.len();
    let hidden = states.first().map_or(0, |row| row.len());
    if states.iter().any(|row| row.len() != hidden) {
        return Err("inkling: block residual rows differ in width".into());
    }
    let flat: Vec<f32> = states.iter().flat_map(|row| row.iter().copied()).collect();
    let mut normalised = vec![0.0f32; flat.len()];
    block_attention_residual_multi(&flat, rows, &[query], eps, &mut normalised, &mut [out])
}

#[cfg(test)]
mod inkling_tests {
    use super::*;

    #[test]
    fn rms0_uses_the_mean_square_not_the_sum() {
        let src = [3.0f32, 4.0];
        let mut out = [0.0f32; 2];
        rms0(&mut out, &src, 0.0);
        let scale = 1.0 / (12.5f32).sqrt();
        assert!((out[0] - 3.0 * scale).abs() < 1e-6);
        assert!((out[1] - 4.0 * scale).abs() < 1e-6);
        // The L2 form (sum, fixed 1e-6) would give 1/sqrt(25.000001): 0.2.
        let l2 = 1.0 / (25.0f32 + 1e-6).sqrt();
        assert!((scale - l2).abs() > 0.05);
    }

    #[test]
    fn multi_query_matches_separate_single_query_calls() {
        let a = [1.0f32, 0.0];
        let b = [0.0f32, 0.1];
        let q0 = [1.0f32, 0.0];
        let q1 = [0.0f32, 1.0];
        let q2 = [1.0f32, 1.0];
        let flat: Vec<f32> = a.iter().chain(&b).copied().collect();
        let mut normalised = vec![0.0f32; flat.len()];
        let mut outs = [vec![0.0f32; 2], vec![0.0f32; 2], vec![0.0f32; 2]];
        {
            let mut views: Vec<&mut [f32]> = outs.iter_mut().map(|v| v.as_mut_slice()).collect();
            block_attention_residual_multi(
                &flat,
                2,
                &[&q0, &q1, &q2],
                1e-6,
                &mut normalised,
                &mut views,
            )
            .expect("multi");
        }
        for (index, query) in [&q0, &q1, &q2].into_iter().enumerate() {
            let mut single = [0.0f32; 2];
            block_attention_residual(&[&a, &b], query, 1e-6, &mut single).expect("single");
            assert_eq!(
                outs[index].iter().map(|v| v.to_bits()).collect::<Vec<_>>(),
                single.iter().map(|v| v.to_bits()).collect::<Vec<_>>(),
                "query {index}"
            );
        }
    }

    #[test]
    fn rms_norm_applies_a_non_uniform_weight() {
        // Every norm weight in the tiny checkpoint is ones, so the fixture
        // gates cannot see a dropped weight multiply. This test can.
        let src = [3.0f32, 4.0];
        let weight = [2.0f32, 0.5];
        let mut out = [0.0f32; 2];
        rms_norm(&mut out, &src, &weight, 0.0).expect("rms_norm");
        let scale = 1.0 / 12.5f32.sqrt();
        assert!((out[0] - 3.0 * scale * 2.0).abs() < 1e-6);
        assert!((out[1] - 4.0 * scale * 0.5).abs() < 1e-6);
        let mut unweighted = [0.0f32; 2];
        rms0(&mut unweighted, &src, 0.0);
        assert_ne!(out, unweighted);
    }

    #[test]
    fn l2_clip_only_shrinks_rows_above_the_threshold() {
        // No captured vector on the tiny fixture reaches a threshold, so the
        // clamp branch is covered here with crafted rows.
        let src = [3.0f32, 4.0, 0.3, 0.4];
        let mut out = [0.0f32; 4];
        l2_clip_headwise(&mut out, &src, 2, 10.0).expect("clip");
        assert_eq!(out, src, "a row below the threshold is unchanged");

        l2_clip_headwise(&mut out, &src, 2, 1.0).expect("clip");
        assert!((out[0] - 0.6).abs() < 1e-6 && (out[1] - 0.8).abs() < 1e-6);
        let norm = (out[0] * out[0] + out[1] * out[1]).sqrt();
        assert!(
            (norm - 1.0).abs() < 1e-6,
            "the clamped row is the threshold"
        );
        assert_eq!(&out[2..], &src[2..], "the short row stays put");
    }

    #[test]
    fn scaled_l2_clip_applies_the_scale_before_the_clip() {
        let src = [3.0f32, 4.0];
        let scale = [2.0f32, 2.0];
        let mut out = [0.0f32; 2];
        scaled_l2_clip_headwise(&mut out, &src, &scale, 2, 5.0).expect("clip");
        // Scaled to (6, 8), norm 10, factor 0.5.
        assert!((out[0] - 3.0).abs() < 1e-6 && (out[1] - 4.0).abs() < 1e-6);
        let norm = (out[0] * out[0] + out[1] * out[1]).sqrt();
        assert!(
            (norm - 5.0).abs() < 1e-6,
            "the scaled clamp hits the threshold"
        );
        assert!(scaled_l2_clip_headwise(&mut out, &src, &[1.0], 2, 5.0).is_err());
        assert!(l2_clip_headwise(&mut out, &src, 3, 5.0).is_err());
    }

    #[test]
    fn log_scale_is_the_identity_below_the_floor() {
        let src = [2.0f32; 4];
        let mut out = [0.0f32; 4];
        log_scale_positions(&mut out, &src, 2, &[0, 7], 0.1, 8).expect("log scale");
        assert_eq!(out, src, "positions below the floor clamp to a unit scale");

        let mut one = [0.0f32; 2];
        log_scale_positions(&mut one, &[1.0f32; 2], 2, &[8], 0.1, 8).expect("log scale");
        let want = 1.0 + 0.1 * (9.0f32 / 8.0).ln();
        assert!((one[0] - want).abs() < 1e-7);
        assert!(log_scale_positions(&mut out, &src, 2, &[0], 0.1, 8).is_err());
    }

    #[test]
    fn relative_bias_zeroes_distances_outside_the_table() {
        // proj [2, 3]: distance 0 -> [1, 0], 1 -> [0, 1], 2 -> [1, 1].
        let proj = F32Tensor {
            shape: vec![2, 3],
            values: vec![1.0, 0.0, 1.0, 0.0, 1.0, 1.0],
        };
        let states = [1.0f32, 0.0, 0.0, 1.0];
        let distances = [0i64, 1, 2, 3, -1, 0, 1, 5];
        let mut out = [9.0f32; 8];
        let geometry = RelativeBiasGeometry {
            heads: 1,
            seq: 2,
            kv_len: 4,
            d_rel: 2,
        };
        relative_position_bias(&mut out, &states, &proj, geometry, &distances)
            .expect("relative bias");
        assert_eq!(out, [1.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0, 0.0]);
    }

    #[test]
    fn f32_tensor_contracts_both_orientations() {
        // [[1, 2, 3], [4, 5, 6]]
        let tensor = F32Tensor {
            shape: vec![2, 3],
            values: vec![1.0, 2.0, 3.0, 4.0, 5.0, 6.0],
        };
        let mut rows = [0.0f32; 2];
        tensor
            .matvec(&[1.0, 10.0, 100.0], &mut rows)
            .expect("matvec");
        assert_eq!(rows, [321.0, 654.0]);
        let mut cols = [0.0f32; 3];
        tensor
            .matvec_transposed(&[1.0, 10.0], &mut cols)
            .expect("transposed");
        assert_eq!(cols, [41.0, 52.0, 63.0]);
    }

    #[test]
    fn f32_tensor_refuses_a_bad_shape() {
        let tensor = F32Tensor {
            shape: vec![2, 3],
            values: vec![0.0; 6],
        };
        assert!(tensor.matvec(&[1.0], &mut [0.0; 2]).is_err());
        assert!(tensor.matvec_transposed(&[1.0], &mut [0.0; 3]).is_err());
        assert!(
            F32Tensor {
                shape: vec![6],
                values: vec![0.0; 6],
            }
            .rows_cols()
            .is_err()
        );
    }

    #[test]
    fn half_payloads_decode_to_f32() {
        // BF16 0x3F80 is 1.0 and F16 0xC000 is -2.0.
        assert_eq!(
            decode_f32("bf16", DType::BF16, &[0x80, 0x3F]).unwrap(),
            [1.0]
        );
        assert_eq!(
            decode_f32("f16", DType::F16, &[0x00, 0xC0]).unwrap(),
            [-2.0]
        );
        assert!(decode_f32("f32", DType::F32, &[0, 0, 0]).is_err());
        assert!(decode_f32("nvfp4", DType::NVFP4, &[0]).is_err());
    }

    #[test]
    fn block_residual_mixes_with_softmax_weights() {
        let a = [1.0f32, 0.0];
        let b = [0.0f32, 0.1];
        let query = [1.0f32, 0.0];
        let mut out = [0.0f32; 2];
        block_attention_residual(&[&a, &b], &query, 1e-6, &mut out).expect("residual");
        // The literals come from this code path with eps 1e-6: rms0([1,0]) and
        // rms0([0,0.1]) are sqrt(2)/sqrt(1+1e-6) rather than exactly sqrt(2),
        // which moves the score to 0.9999985. The idealised eps-free values
        // would be sqrt(2)*e/(e+1) = 1.034026 and sqrt(2)/(e+1) = 0.380396;
        // do not "correct" the literals to those, they break the test. These
        // numbers pin the 1/sqrt(hidden) scale, the softmax and the weighting.
        assert!((out[0] - 1.033_872).abs() < 1e-5, "{out:?}");
        assert!((out[1] - 0.380_303).abs() < 1e-5, "{out:?}");
    }
}
