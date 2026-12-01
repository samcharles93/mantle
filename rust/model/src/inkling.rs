//! Inkling-2-Mini (`inkling2_loop`) tensor inventory.
//!
//! The naming rules, and nothing else:
//!
//! - `attn_res.attn_queries.N` feeds layer N+1, so layer 0 has none and the
//!   last index is `layers - 1`;
//! - `attn_res.mlp_queries.N` covers every layer;
//! - message controllers exist only for looped layers;
//! - sliding layers carry a depthwise `k_sconv`/`v_sconv` weight, full layers
//!   carry a static tap table plus a per-head dynamic projection.
//!
//! Per-layer head counts and widths come from [`LayerGeometry`], which the
//! loader resolves from the config's per-attention-type overrides. The one
//! width that has no runtime field yet is the relative-bias extent; it is
//! derived here from the layer type.

use crate::arch::HFConfig;
use crate::inventory::{LayerGeometry, TensorInventory, TensorWidth};

fn as_usize(value: i64) -> usize {
    usize::try_from(value).unwrap_or(0)
}

/// Bias width of a layer's relative-state projection.
fn rel_logits_width(cfg: &HFConfig, geometry: &LayerGeometry) -> usize {
    if geometry.full_attention {
        as_usize(cfg.rel_extent)
    } else {
        as_usize(cfg.sliding_window)
    }
}

fn tensor_names(cfg: &HFConfig) -> Vec<String> {
    let mut names: Vec<String> = Vec::new();
    let mut push = |name: String| names.push(name);
    push("model.llm.embed.weight".into());
    push("model.llm.embed_norm.weight".into());
    push("model.llm.norm.weight".into());
    push("model.llm.unembed.weight".into());
    push("model.llm.attn_res.output_query".into());
    for layer in 0..as_usize(cfg.num_hidden_layers) {
        push(format!("model.llm.attn_res.mlp_queries.{layer}"));
        if layer > 0 {
            push(format!("model.llm.attn_res.attn_queries.{}", layer - 1));
        }
    }
    if cfg.loop_layers() > 0 {
        push("model.llm.middle_cycle_cross_pass_queries".into());
        push("model.llm.middle_cycle_cross_pass_kv_queries".into());
    }
    for layer in 0..as_usize(cfg.num_hidden_layers) {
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
        if cfg.is_full_attention_layer(layer) {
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
        if cfg.is_loop_layer(layer) {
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

/// The shape a checkpoint tensor must have.
///
/// The published NVFP4 safetensors packs two codes per byte along the last
/// dimension; MXFP8 is full width; an MCF container carries the native dtype
/// at logical width.
fn expected_shape(
    cfg: &HFConfig,
    layers: &[LayerGeometry],
    name: &str,
    width: TensorWidth,
) -> Result<Vec<u64>, String> {
    let h = as_usize(cfg.hidden_size) as u64;
    let experts = as_usize(cfg.n_routed_experts) as u64;
    let moe = as_usize(cfg.moe_intermediate_size) as u64;
    let conv = as_usize(cfg.conv_kernel_size) as u64;
    let d_rel = as_usize(cfg.d_rel) as u64;
    let gate_rank = as_usize(cfg.loop_gate_rank) as u64;
    let vocab = as_usize(cfg.vocab_size) as u64;
    let packed = width == TensorWidth::Nvfp4Packed;

    match name {
        "model.llm.embed.weight" | "model.llm.unembed.weight" => return Ok(vec![vocab, h]),
        "model.llm.embed_norm.weight" | "model.llm.norm.weight" => return Ok(vec![h]),
        "model.llm.attn_res.output_query" => return Ok(vec![h]),
        "model.llm.middle_cycle_cross_pass_queries"
        | "model.llm.middle_cycle_cross_pass_kv_queries" => {
            return Ok(vec![2 * cfg.loop_layers() as u64, h]);
        }
        _ => {}
    }
    if let Some(rest) = name.strip_prefix("model.llm.attn_res.mlp_queries.") {
        rest.parse::<usize>()
            .map_err(|_| format!("inkling2_loop: bad query index {rest}"))?;
        return Ok(vec![h]);
    }
    if let Some(rest) = name.strip_prefix("model.llm.attn_res.attn_queries.") {
        let index: usize = rest
            .parse()
            .map_err(|_| format!("inkling2_loop: bad query index {rest}"))?;
        // Query `index` feeds layer `index + 1`.
        let geometry = layers
            .get(index + 1)
            .ok_or_else(|| format!("inkling2_loop: query {index} has no layer"))?;
        return Ok(if geometry.full_attention {
            vec![3, h]
        } else {
            vec![h]
        });
    }
    let layer = name
        .strip_prefix("model.llm.layers.")
        .and_then(|rest| rest.split_once('.'))
        .and_then(|(index, _)| index.parse::<usize>().ok())
        .ok_or_else(|| format!("inkling2_loop: unknown tensor {name}"))?;
    let geometry = layers
        .get(layer)
        .ok_or_else(|| format!("inkling2_loop: tensor {name} has no layer geometry"))?;
    let full = geometry.full_attention;
    let layer_heads = geometry.heads as u64;
    let layer_head_dim = geometry.head_dim as u64;
    let layer_q_dim = (geometry.heads * geometry.head_dim) as u64;
    let layer_kv_dim = (geometry.kv_heads * geometry.head_dim) as u64;
    let layer_kv_heads = geometry.kv_heads as u64;
    let suffix = name
        .split_once(&format!(".layers.{layer}."))
        .map(|(_, rest)| rest)
        .unwrap_or("");
    let dims = match suffix {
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
        "attn.rel_logits_proj.proj" => vec![d_rel, rel_logits_width(cfg, geometry) as u64],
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
        rest if rest.starts_with("controllers.") && cfg.is_loop_layer(layer) => {
            let gate = rest.strip_prefix("controllers.").unwrap_or("");
            match gate {
                "attn.down_weight" | "k.down_weight" | "v.down_weight" | "mlp.down_weight" => {
                    vec![gate_rank, 2 * h]
                }
                "attn.forget_weight" | "k.forget_weight" | "v.forget_weight"
                | "mlp.forget_weight" => vec![h, gate_rank],
                "attn.gain_weight" | "k.gain_weight" | "v.gain_weight" | "mlp.gain_weight" => {
                    vec![h, gate_rank]
                }
                _ => return Err(format!("inkling2_loop: unknown tensor {name}")),
            }
        }
        _ => return Err(format!("inkling2_loop: unknown tensor {name}")),
    };
    Ok(dims)
}

/// The inventory [`crate::inkling2_spec`] declares.
pub struct InklingInventory;

impl TensorInventory for InklingInventory {
    fn tensor_names(&self, cfg: &HFConfig) -> Vec<String> {
        tensor_names(cfg)
    }

    fn expected_shape(
        &self,
        cfg: &HFConfig,
        layers: &[LayerGeometry],
        name: &str,
        width: TensorWidth,
    ) -> Result<Vec<u64>, String> {
        expected_shape(cfg, layers, name, width)
    }

    fn validate_config(&self, cfg: &HFConfig) -> Result<(), String> {
        if cfg.is_varloop {
            return Err("inkling2_loop: is_varloop checkpoints are not supported".to_string());
        }
        for (what, value) in [
            ("hidden_size", cfg.hidden_size),
            ("num_hidden_layers", cfg.num_hidden_layers),
            ("num_attention_heads", cfg.num_attention_heads),
            ("num_key_value_heads", cfg.num_key_value_heads),
            ("head_dim", cfg.head_dim),
            ("d_rel", cfg.d_rel),
            ("rel_extent", cfg.rel_extent),
            ("sliding_window", cfg.sliding_window),
            ("conv_kernel_size", cfg.conv_kernel_size),
            ("n_routed_experts", cfg.n_routed_experts),
            ("moe_intermediate_size", cfg.moe_intermediate_size),
            (
                "n_layers_per_attn_res_block",
                cfg.n_layers_per_attn_res_block,
            ),
            ("vocab_size", cfg.vocab_size),
            ("unpadded_vocab_size", cfg.unpadded_vocab_size),
        ] {
            if value <= 0 {
                return Err(format!(
                    "inkling2_loop: {what} must be positive, got {value}"
                ));
            }
        }
        if cfg.layer_types.len() != as_usize(cfg.num_hidden_layers) {
            return Err(format!(
                "inkling2_loop: layer_types has {} entries for {} layers",
                cfg.layer_types.len(),
                cfg.num_hidden_layers
            ));
        }
        if cfg.loop_layer_index_start > cfg.num_hidden_layers
            || cfg.loop_layer_index_end > cfg.num_hidden_layers
            || cfg.loop_layer_index_start > cfg.loop_layer_index_end
        {
            return Err(format!(
                "inkling2_loop: loop range {}..{} outside 0..{}",
                cfg.loop_layer_index_start, cfg.loop_layer_index_end, cfg.num_hidden_layers
            ));
        }
        Ok(())
    }

    fn refuses_unlisted(&self, _cfg: &HFConfig, name: &str) -> bool {
        name.starts_with("model.llm.")
    }

    fn is_expert_tensor(&self, _cfg: &HFConfig, name: &str) -> bool {
        name.contains(".mlp.experts.")
    }
}
