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

use serde::Deserialize;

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
    /// Expert tensors are dtype-aware: the published NVFP4 stores them packed
    /// (`U8` with the last dimension halved), MXFP8 stores full-width
    /// `F8_E4M3`, and the dense tiny checkpoint stores `F32` at full width. In
    /// a packed MCF container the native dtypes carry the logical (unpacked)
    /// width instead.
    pub fn expected_shape(&self, name: &str, dtype: &str) -> Result<Vec<u64>, String> {
        let h = self.hidden_size as u64;
        let experts = self.n_routed_experts as u64;
        let moe = self.moe_intermediate_size as u64;
        let conv = self.conv_kernel_size as u64;
        let d_rel = self.d_rel as u64;
        let gate_rank = self.loop_gate_rank as u64;
        let vocab = self.vocab_size as u64;
        let packed = dtype.eq_ignore_ascii_case("U8");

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
