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
//! Per-layer head counts, widths and the relative-bias extent come from
//! [`LayerGeometry`], which the loader resolves from the config's
//! per-attention-type overrides.

use crate::arch::{HFConfig, MtpHFConfig};
use crate::inventory::{LayerGeometry, TensorInventory, TensorWidth, is_mlp_expert_tensor};

fn as_usize(value: i64) -> usize {
    usize::try_from(value).unwrap_or(0)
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
    let experts = as_usize(cfg.num_experts) as u64;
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
        "attn.rel_logits_proj.proj" => vec![d_rel, geometry.rel_bias_extent as u64],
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
            ("num_experts", cfg.num_experts),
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
        is_mlp_expert_tensor(name)
    }
}

/// Maximum draft block size supported by the Inkling MTP kernels.
pub const INKLING_MTP_MAX_BLOCK_SIZE: usize = 16;

/// Total executed decoder visits for an Inkling target running `passes` loop passes.
pub fn total_executed_visits(cfg: &HFConfig, passes: usize) -> usize {
    let layers = as_usize(cfg.num_hidden_layers);
    let loop_layers = cfg.loop_layers();
    layers + loop_layers * passes.saturating_sub(1)
}

/// Validates an Inkling `mtp_config` against its target `HFConfig` and executed pass count.
pub fn validate_mtp_config(cfg: &HFConfig, mtp: &MtpHFConfig, passes: usize) -> Result<(), String> {
    for (what, value) in [
        ("hidden_size", mtp.hidden_size),
        ("num_hidden_layers", mtp.num_hidden_layers),
        ("num_attention_heads", mtp.num_attention_heads),
        ("num_key_value_heads", mtp.num_key_value_heads),
        ("head_dim", mtp.head_dim),
        ("intermediate_size", mtp.intermediate_size),
        ("block_size", mtp.block_size),
        ("markov_rank", mtp.markov_rank),
    ] {
        if value <= 0 {
            return Err(format!("inkling mtp: {what} must be positive, got {value}"));
        }
    }
    if mtp.hidden_size != cfg.hidden_size {
        return Err(format!(
            "inkling mtp: hidden_size {} does not match target {}",
            mtp.hidden_size, cfg.hidden_size
        ));
    }
    if mtp.num_attention_heads % mtp.num_key_value_heads != 0 {
        return Err(format!(
            "inkling mtp: num_attention_heads {} not divisible by num_key_value_heads {}",
            mtp.num_attention_heads, mtp.num_key_value_heads
        ));
    }
    if mtp.head_dim % 2 != 0 {
        return Err(format!("inkling mtp: odd head_dim {}", mtp.head_dim));
    }
    if mtp.q_bias || mtp.o_bias {
        return Err("inkling mtp: attention projection biases are not supported".to_string());
    }
    if mtp.markov_head_type != "rnn_hidden" {
        return Err(format!(
            "inkling mtp: markov_head_type {:?} is not supported (expected \"rnn_hidden\")",
            mtp.markov_head_type
        ));
    }
    let block = as_usize(mtp.block_size);
    if !(2..=INKLING_MTP_MAX_BLOCK_SIZE).contains(&block) {
        return Err(format!(
            "inkling mtp: block_size {block} outside 2..={INKLING_MTP_MAX_BLOCK_SIZE}"
        ));
    }
    let layers = mtp.num_hidden_layers;
    for &id in &mtp.local_layer_ids {
        if id < 0 || id >= layers {
            return Err(format!(
                "inkling mtp: local_layer_id {id} outside 0..{layers}"
            ));
        }
    }
    if !mtp.local_layer_ids.is_empty() && mtp.sliding_window_size <= 0 {
        return Err(format!(
            "inkling mtp: sliding_window_size must be positive when local_layer_ids is non-empty, got {}",
            mtp.sliding_window_size
        ));
    }
    if mtp.rms_norm_eps <= 0.0 || !mtp.rms_norm_eps.is_finite() {
        return Err(format!(
            "inkling mtp: invalid rms_norm_eps {}",
            mtp.rms_norm_eps
        ));
    }
    if mtp.rope_theta <= 0.0 || !mtp.rope_theta.is_finite() {
        return Err(format!(
            "inkling mtp: invalid rope_theta {}",
            mtp.rope_theta
        ));
    }
    if mtp.target_layer_ids.is_empty() {
        return Err("inkling mtp: target_layer_ids is empty".to_string());
    }
    let total_visits = total_executed_visits(cfg, passes) as i64;
    for &id in &mtp.target_layer_ids {
        if id < 0 || id > total_visits {
            return Err(format!(
                "inkling mtp: target_layer_id {id} outside 0..={total_visits}"
            ));
        }
    }
    for pair in mtp.target_layer_ids.windows(2) {
        if pair[1] <= pair[0] {
            return Err(format!(
                "inkling mtp: target_layer_ids {:?} must be strictly increasing",
                mtp.target_layer_ids
            ));
        }
    }
    Ok(())
}

/// Complete sorted list of Inkling MTP tensor names for `mtp`.
pub fn mtp_tensor_names(mtp: &MtpHFConfig) -> Vec<String> {
    let mut names = Vec::with_capacity(9 + 15 * as_usize(mtp.num_hidden_layers));
    names.push("mtp.fuse_weight".to_string());
    names.push("mtp.mask_embed".to_string());
    names.push("mtp.norm.weight".to_string());
    for layer in 0..as_usize(mtp.num_hidden_layers) {
        let base = format!("mtp.layers.{layer}");
        for suffix in [
            "dflare_norm.weight",
            "input_layernorm.weight",
            "post_attention_layernorm.weight",
            "self_attn.q_proj.weight",
            "self_attn.q_norm.weight",
            "self_attn.k_proj.weight",
            "self_attn.k_norm.weight",
            "self_attn.v_proj.weight",
            "self_attn.k_proj_ctx.weight",
            "self_attn.k_norm_ctx.weight",
            "self_attn.v_proj_ctx.weight",
            "self_attn.o_proj.weight",
            "mlp.gate_proj.weight",
            "mlp.up_proj.weight",
            "mlp.down_proj.weight",
        ] {
            names.push(format!("{base}.{suffix}"));
        }
    }
    for name in [
        "mtp.markov_head.dflare_norm.weight",
        "mtp.markov_head.markov_w1.weight",
        "mtp.markov_head.rnn_proj.weight",
        "mtp.markov_head.rnn_proj.bias",
        "mtp.markov_head.hidden_out.weight",
        "mtp.markov_head.hidden_out.bias",
    ] {
        names.push(name.to_string());
    }
    names.sort();
    names
}

/// Expected logical tensor shape for an Inkling MTP tensor.
pub fn mtp_expected_shape(mtp: &MtpHFConfig, vocab: usize, name: &str) -> Result<Vec<u64>, String> {
    let h = as_usize(mtp.hidden_size) as u64;
    let inter = as_usize(mtp.intermediate_size) as u64;
    let heads = as_usize(mtp.num_attention_heads) as u64;
    let kv_heads = as_usize(mtp.num_key_value_heads) as u64;
    let head_dim = as_usize(mtp.head_dim) as u64;
    let q_dim = heads * head_dim;
    let kv_dim = kv_heads * head_dim;
    let layers = as_usize(mtp.num_hidden_layers) as u64;
    let taps = mtp.target_layer_ids.len() as u64;
    let rank = as_usize(mtp.markov_rank) as u64;

    match name {
        "mtp.fuse_weight" => return Ok(vec![layers + 1, taps]),
        "mtp.mask_embed" | "mtp.norm.weight" => return Ok(vec![h]),
        "mtp.markov_head.dflare_norm.weight" => return Ok(vec![h]),
        "mtp.markov_head.markov_w1.weight" => return Ok(vec![vocab as u64, rank]),
        "mtp.markov_head.rnn_proj.weight" => return Ok(vec![3 * rank, 2 * rank + 2 * h]),
        "mtp.markov_head.rnn_proj.bias" => return Ok(vec![3 * rank]),
        "mtp.markov_head.hidden_out.weight" => return Ok(vec![h, rank]),
        "mtp.markov_head.hidden_out.bias" => return Ok(vec![h]),
        _ => {}
    }
    let Some(rest) = name.strip_prefix("mtp.layers.") else {
        return Err(format!("inkling mtp: unknown tensor {name}"));
    };
    let Some((idx_str, suffix)) = rest.split_once('.') else {
        return Err(format!("inkling mtp: unknown tensor {name}"));
    };
    let idx: u64 = idx_str
        .parse()
        .map_err(|_| format!("inkling mtp: bad layer index in {name}"))?;
    if idx >= layers {
        return Err(format!(
            "inkling mtp: layer index {idx} out of range 0..{layers} in {name}"
        ));
    }
    let dims = match suffix {
        "dflare_norm.weight" | "input_layernorm.weight" | "post_attention_layernorm.weight" => {
            vec![h]
        }
        "self_attn.q_proj.weight" => vec![q_dim, h],
        "self_attn.q_norm.weight" | "self_attn.k_norm.weight" | "self_attn.k_norm_ctx.weight" => {
            vec![head_dim]
        }
        "self_attn.k_proj.weight"
        | "self_attn.v_proj.weight"
        | "self_attn.k_proj_ctx.weight"
        | "self_attn.v_proj_ctx.weight" => vec![kv_dim, h],
        "self_attn.o_proj.weight" => vec![h, q_dim],
        "mlp.gate_proj.weight" | "mlp.up_proj.weight" => vec![inter, h],
        "mlp.down_proj.weight" => vec![h, inter],
        _ => return Err(format!("inkling mtp: unknown tensor {name}")),
    };
    Ok(dims)
}

#[cfg(test)]
mod mtp_tests {
    use super::*;
    use crate::arch::load_hf_config_bytes;

    fn sample_config() -> HFConfig {
        let json = br#"{
            "model_type": "inkling2_loop",
            "architectures": ["Inkling2LoopForConditionalGeneration"],
            "text_config": {
                "hidden_size": 2304,
                "num_hidden_layers": 24,
                "vocab_size": 201024,
                "unpadded_vocab_size": 200058,
                "num_attention_heads": 24,
                "num_key_value_heads": 8,
                "head_dim": 128,
                "d_rel": 16,
                "rel_extent": 1024,
                "sliding_window_size": 1024,
                "sconv_kernel_size": 4,
                "n_routed_experts": 128,
                "intermediate_size": 1152,
                "n_layers_per_attn_res_block": 6,
                "loop_config": {
                    "core_start": 6,
                    "core_end": 18,
                    "num_passes": 3,
                    "gate_rank": 64,
                    "is_varloop": false
                }
            },
            "mtp_config": {
                "hidden_size": 2304,
                "num_hidden_layers": 3,
                "num_attention_heads": 24,
                "num_key_value_heads": 8,
                "head_dim": 128,
                "intermediate_size": 9216,
                "max_position_embeddings": 1048576,
                "torch_dtype": "bfloat16",
                "q_bias": false,
                "o_bias": false,
                "rms_norm_eps": 1e-6,
                "rope_theta": 1000000.0,
                "local_layer_ids": [0, 2],
                "sliding_window_size": 1024,
                "block_size": 8,
                "markov_rank": 256,
                "markov_head_type": "rnn_hidden",
                "target_layer_ids": [5, 23, 41, 48]
            }
        }"#;
        load_hf_config_bytes(json).expect("parse inkling config")
    }

    #[test]
    fn mtp_inventory_lists_all_54_tensors_with_expected_shapes() {
        let cfg = sample_config();
        let mtp = cfg.mtp_config.as_ref().expect("mtp_config");
        validate_mtp_config(&cfg, mtp, 3).expect("valid mtp config");
        let names = mtp_tensor_names(mtp);
        assert_eq!(names.len(), 54);
        for name in &names {
            let shape = mtp_expected_shape(mtp, 201024, name).expect(name);
            assert!(!shape.is_empty());
        }
        assert_eq!(
            mtp_expected_shape(mtp, 201024, "mtp.fuse_weight").unwrap(),
            vec![4, 4]
        );
        assert_eq!(
            mtp_expected_shape(mtp, 201024, "mtp.markov_head.rnn_proj.weight").unwrap(),
            vec![768, 5120]
        );
        assert_eq!(
            mtp_expected_shape(mtp, 201024, "mtp.markov_head.markov_w1.weight").unwrap(),
            vec![201024, 256]
        );
        assert_eq!(
            mtp_expected_shape(mtp, 201024, "mtp.layers.1.self_attn.k_proj_ctx.weight").unwrap(),
            vec![1024, 2304]
        );
    }

    #[test]
    fn mtp_validation_rejects_bad_head_type_unsorted_taps_and_short_loops() {
        let cfg = sample_config();
        let base = cfg.mtp_config.as_ref().expect("mtp_config");

        let mut bad_head = base.clone();
        bad_head.markov_head_type = "vanilla".to_string();
        assert!(validate_mtp_config(&cfg, &bad_head, 3).is_err());

        let mut unsorted = base.clone();
        unsorted.target_layer_ids = vec![5, 41, 23, 48];
        assert!(validate_mtp_config(&cfg, &unsorted, 3).is_err());

        // With 1 pass there are only 24 executed visits, so tap 48 is invalid.
        assert!(validate_mtp_config(&cfg, base, 1).is_err());
    }
}
