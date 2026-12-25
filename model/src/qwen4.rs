//! Qwen4 hybrid (`qwen4_moe`) tensor inventory and n-gram table geometry.
//!
//! The inventory is built from the spec's own name templates, so the names
//! the loader reads and the names it validates cannot drift apart. Shapes come
//! from the config and the per-layer geometry the loader resolved.

use crate::arch::HFConfig;
use crate::inventory::{LayerGeometry, TensorInventory, TensorWidth, is_mlp_expert_tensor};
use crate::modelspec::{ArchNames, BlockSource, MixerNames};

fn as_u64(value: i64) -> u64 {
    u64::try_from(value).unwrap_or(0)
}

fn is_prime(value: u64) -> bool {
    if value < 2 {
        return false;
    }
    if value.is_multiple_of(2) {
        return value == 2;
    }
    let mut divisor = 3u64;
    while divisor * divisor <= value {
        if value.is_multiple_of(divisor) {
            return false;
        }
        divisor += 2;
    }
    true
}

/// The zero-based PLE index of `layer`: its position in the sorted
/// one-indexed `ple_layer_ids`, or `None` when the layer has no n-gram block.
pub fn ple_index(cfg: &HFConfig, layer: usize) -> Option<usize> {
    let mut ids: Vec<i64> = cfg.ple_layer_ids.clone();
    ids.sort_unstable();
    ids.dedup();
    ids.iter().position(|&id| id == layer as i64 + 1)
}

/// Number of n-gram hash heads in one block: `(ngram_size - 1) *
/// heads_per_ngram`.
pub fn ngram_heads(cfg: &HFConfig) -> usize {
    usize::try_from((cfg.ngram_size - 1).max(0) * cfg.heads_per_ngram.max(0)).unwrap_or(0)
}

/// Each hash head's table size for the block at `ple_index`: consecutive
/// primes from `ngram_vocab_size_base`, continuing across blocks so no two
/// heads of the model share a modulus.
pub fn ngram_head_sizes(cfg: &HFConfig, ple_index: usize) -> Vec<u64> {
    let heads = ngram_heads(cfg);
    let skip = ple_index * heads;
    let mut sizes = Vec::with_capacity(heads);
    let mut candidate = as_u64(cfg.ngram_vocab_size_base);
    let mut seen = 0usize;
    while sizes.len() < heads {
        if is_prime(candidate) {
            if seen >= skip {
                sizes.push(candidate);
            }
            seen += 1;
        }
        candidate += 1;
    }
    sizes
}

/// The table's rows per shard: the summed head sizes padded up to
/// `make_ngram_vocab_size_divisible_by`, split into `split_ngram_parts`.
pub fn ngram_shard_rows(cfg: &HFConfig, ple_index: usize) -> Result<u64, String> {
    let total: u64 = ngram_head_sizes(cfg, ple_index).iter().sum();
    let divisor = as_u64(cfg.make_ngram_vocab_size_divisible_by).max(1);
    let padded = total.div_ceil(divisor) * divisor;
    let parts = as_u64(cfg.split_ngram_parts);
    if parts == 0 || !padded.is_multiple_of(parts) {
        return Err(format!(
            "n-gram table of {padded} rows does not split into {parts} equal shards"
        ));
    }
    Ok(padded / parts)
}

/// The Qwen4 inventory over the spec's name templates.
pub struct Qwen4Inventory {
    names: ArchNames,
    blocks: BlockSource,
}

impl Qwen4Inventory {
    pub fn new(names: ArchNames) -> Self {
        Self {
            names,
            blocks: BlockSource::Decoder,
        }
    }

    /// The prediction block's inventory: the same rules over the `mtp.` tensor
    /// set, plus the forms the reference does not implement. The block shares
    /// the trunk's geometry and only its tensor set differs.
    pub fn prediction(names: ArchNames) -> Self {
        Self {
            names,
            blocks: BlockSource::Prediction,
        }
    }

    /// Every tensor of the block sequence this inventory describes, with its
    /// shape. Attention widths come from `layers` when the loader has resolved
    /// them; `tensor_names` passes none and ignores the shapes.
    fn entries(
        &self,
        cfg: &HFConfig,
        layers: &[LayerGeometry],
    ) -> Result<Vec<(String, Vec<u64>)>, String> {
        match self.blocks {
            BlockSource::Decoder => self.decoder_entries(cfg, layers),
            BlockSource::Prediction => self.prediction_entries(cfg, layers),
        }
    }

    fn decoder_entries(
        &self,
        cfg: &HFConfig,
        layers: &[LayerGeometry],
    ) -> Result<Vec<(String, Vec<u64>)>, String> {
        let names = &self.names;
        let missing = |what: &str| format!("the qwen4_moe spec has no {what} names");
        let streams = names.streams.as_ref().ok_or_else(|| missing("stream"))?;
        let ngram = names.ngram_embed.as_ref();
        let indexer = names
            .qsa_indexer
            .as_ref()
            .ok_or_else(|| missing("indexer"))?;
        let name = |f: &Option<crate::modelspec::NameFn>, layer: i64, what: &str| {
            f.as_ref().map(|f| f(layer)).ok_or_else(|| missing(what))
        };

        let hidden = as_u64(cfg.hidden_size);
        let streams_width = as_u64(cfg.hc_count) * hidden;
        let rank = as_u64(cfg.hc_lowrank);
        let vocab = as_u64(cfg.vocab_size);
        let mut out: Vec<(String, Vec<u64>)> = Vec::new();

        out.push((names.embedding.clone(), vec![vocab, hidden]));
        if let Some(outputs) = &names.output_candidates
            && let Some(head) = outputs().into_iter().next()
        {
            out.push((head, vec![vocab, hidden]));
        }
        let mixer = |out: &mut Vec<(String, Vec<u64>)>, mixer: &MixerNames, layer: i64| {
            out.push(((mixer.norm)(layer), vec![streams_width]));
            out.push(((mixer.down)(layer), vec![rank, streams_width]));
            out.push(((mixer.up)(layer), vec![streams_width, rank]));
            if let Some(inject) = &mixer.inject {
                out.push((inject(layer), vec![as_u64(cfg.hc_count), streams_width]));
            }
        };
        mixer(&mut out, &streams.head, 0);

        let key_dim = as_u64(cfg.linear_num_key_heads * cfg.linear_key_head_dim);
        let value_heads = as_u64(cfg.linear_num_value_heads);
        let value_dim = value_heads * as_u64(cfg.linear_value_head_dim);
        let conv_kernel = as_u64(cfg.linear_conv_kernel_dim);
        let experts = as_u64(cfg.num_experts);
        let width = as_u64(cfg.moe_intermediate_size);
        let shared = as_u64(cfg.shared_expert_intermediate_size);
        let index_heads = as_u64(cfg.indexer_n_heads + cfg.indexer_kv_heads);
        let index_dim = as_u64(cfg.indexer_head_dim);

        for layer in 0..usize::try_from(cfg.num_hidden_layers).unwrap_or(0) {
            let l = layer as i64;
            mixer(&mut out, &streams.attn, l);
            mixer(&mut out, &streams.ffn, l);
            if cfg.is_full_attention_layer(layer) {
                let geometry = layers.get(layer);
                let heads = geometry.map_or(0, |g| g.heads as u64);
                let kv_heads = geometry.map_or(0, |g| g.kv_heads as u64);
                let head_dim = geometry.map_or(0, |g| g.head_dim as u64);
                // The query projection carries the output gate: two rows per
                // query row.
                out.push((name(&names.wq, l, "q")?, vec![2 * heads * head_dim, hidden]));
                out.push((name(&names.wk, l, "k")?, vec![kv_heads * head_dim, hidden]));
                out.push((name(&names.wv, l, "v")?, vec![kv_heads * head_dim, hidden]));
                out.push((name(&names.wo, l, "o")?, vec![hidden, heads * head_dim]));
                for candidates in [&names.q_norm_candidates, &names.k_norm_candidates] {
                    let candidates = candidates.as_ref().ok_or_else(|| missing("q/k norm"))?;
                    for norm in candidates(l) {
                        out.push((norm, vec![head_dim]));
                    }
                }
                out.push(((indexer.qk_proj)(l), vec![index_heads * index_dim, hidden]));
                out.push(((indexer.q_norm)(l), vec![index_dim]));
                out.push(((indexer.k_norm)(l), vec![index_dim]));
            } else {
                let conv_dim = 2 * key_dim + value_dim;
                out.push((
                    name(&names.delta_qkv_proj, l, "DeltaNet")?,
                    vec![conv_dim, hidden],
                ));
                out.push((
                    name(&names.delta_a_proj, l, "DeltaNet")?,
                    vec![value_heads, hidden],
                ));
                out.push((
                    name(&names.delta_b_proj, l, "DeltaNet")?,
                    vec![value_heads, hidden],
                ));
                out.push((
                    name(&names.delta_z_proj, l, "DeltaNet")?,
                    vec![value_dim, hidden],
                ));
                out.push((
                    name(&names.delta_out_proj, l, "DeltaNet")?,
                    vec![hidden, value_dim],
                ));
                out.push((
                    name(&names.delta_conv, l, "DeltaNet")?,
                    vec![conv_dim, 1, conv_kernel],
                ));
                out.push((
                    name(&names.delta_norm, l, "DeltaNet")?,
                    vec![as_u64(cfg.linear_value_head_dim)],
                ));
                out.push((name(&names.delta_a_log, l, "DeltaNet")?, vec![value_heads]));
                out.push((
                    name(&names.delta_dt_bias, l, "DeltaNet")?,
                    vec![value_heads],
                ));
            }

            out.push((name(&names.moe_router, l, "router")?, vec![experts, hidden]));
            out.push((
                name(&names.moe_experts_gate_up, l, "expert")?,
                vec![experts, 2 * width, hidden],
            ));
            out.push((
                name(&names.moe_experts_down, l, "expert")?,
                vec![experts, hidden, width],
            ));
            out.push((
                name(&names.moe_shared_up, l, "shared expert")?,
                vec![shared, hidden],
            ));
            out.push((
                name(&names.moe_shared_gate, l, "shared expert")?,
                vec![shared, hidden],
            ));
            out.push((
                name(&names.moe_shared_down, l, "shared expert")?,
                vec![hidden, shared],
            ));
            out.push((
                name(&names.moe_shared_output_gate, l, "shared expert gate")?,
                vec![1, hidden],
            ));

            if let Some(index) = ple_index(cfg, layer) {
                let ngram = ngram.ok_or_else(|| missing("n-gram embedding"))?;
                let heads = ngram_heads(cfg) as u64;
                let embed = as_u64(cfg.ple_embed_dim);
                let rows = ngram_shard_rows(cfg, index)?;
                for shard in 0..as_u64(cfg.split_ngram_parts) {
                    out.push((
                        (ngram.table_shard)(l, shard as i64),
                        vec![rows, embed / heads.max(1)],
                    ));
                }
                out.push(((ngram.multipliers)(l), vec![as_u64(cfg.ngram_size)]));
                out.push(((ngram.head_offsets)(l), vec![heads]));
                out.push(((ngram.head_sizes)(l), vec![heads]));
                out.push(((ngram.key_proj)(l), vec![streams_width, embed]));
                out.push(((ngram.value_proj)(l), vec![hidden, embed]));
                out.push(((ngram.norm_key)(l), vec![streams_width]));
                out.push(((ngram.norm_query)(l), vec![streams_width]));
                out.push(((ngram.norm_conv)(l), vec![streams_width]));
                out.push((
                    (ngram.conv)(l),
                    vec![streams_width, 1, as_u64(cfg.ple_conv_kernel_size)],
                ));
            }
        }
        Ok(out)
    }

    /// The prediction block carries no token tables of its own, so its tensor
    /// set is the block plus the two norms and projections that mix the trunk's
    /// state with the next token's embedding.
    fn prediction_entries(
        &self,
        cfg: &HFConfig,
        layers: &[LayerGeometry],
    ) -> Result<Vec<(String, Vec<u64>)>, String> {
        let names = &self.names;
        let missing = |what: &str| format!("the qwen4_mtp spec has no {what} names");
        let streams = names.streams.as_ref().ok_or_else(|| missing("stream"))?;
        let input = names.mtp_input.as_ref().ok_or_else(|| missing("input"))?;
        let indexer = names
            .qsa_indexer
            .as_ref()
            .ok_or_else(|| missing("indexer"))?;
        let name = |f: &Option<crate::modelspec::NameFn>, layer: i64, what: &str| {
            f.as_ref().map(|f| f(layer)).ok_or_else(|| missing(what))
        };

        let hidden = as_u64(cfg.hidden_size);
        let streams_width = as_u64(cfg.hc_count) * hidden;
        let rank = as_u64(cfg.hc_lowrank);
        let experts = as_u64(cfg.num_experts);
        let width = as_u64(cfg.moe_intermediate_size);
        let shared = as_u64(cfg.shared_expert_intermediate_size);
        let index_heads = as_u64(cfg.indexer_n_heads + cfg.indexer_kv_heads);
        let index_dim = as_u64(cfg.indexer_head_dim);
        let mut out: Vec<(String, Vec<u64>)> = vec![
            (input.embedding_norm.clone(), vec![hidden]),
            (input.hidden_norm.clone(), vec![streams_width]),
            (input.embedding_proj.clone(), vec![hidden, hidden]),
            (input.hidden_proj.clone(), vec![hidden, hidden]),
        ];

        let mixer = |out: &mut Vec<(String, Vec<u64>)>, mixer: &MixerNames, layer: i64| {
            out.push(((mixer.norm)(layer), vec![streams_width]));
            out.push(((mixer.down)(layer), vec![rank, streams_width]));
            out.push(((mixer.up)(layer), vec![streams_width, rank]));
            if let Some(inject) = &mixer.inject {
                out.push((inject(layer), vec![as_u64(cfg.hc_count), streams_width]));
            }
        };
        mixer(&mut out, &streams.head, 0);

        for layer in 0..usize::try_from(cfg.num_mtp_layers.max(0)).unwrap_or(0) {
            let l = layer as i64;
            mixer(&mut out, &streams.attn, l);
            mixer(&mut out, &streams.ffn, l);
            let geometry = layers.get(layer);
            let heads = geometry.map_or(0, |g| g.heads as u64);
            let kv_heads = geometry.map_or(0, |g| g.kv_heads as u64);
            let head_dim = geometry.map_or(0, |g| g.head_dim as u64);
            // The query projection carries the output gate: two rows per query
            // row.
            out.push((name(&names.wq, l, "q")?, vec![2 * heads * head_dim, hidden]));
            out.push((name(&names.wk, l, "k")?, vec![kv_heads * head_dim, hidden]));
            out.push((name(&names.wv, l, "v")?, vec![kv_heads * head_dim, hidden]));
            out.push((name(&names.wo, l, "o")?, vec![hidden, heads * head_dim]));
            for candidates in [&names.q_norm_candidates, &names.k_norm_candidates] {
                let candidates = candidates.as_ref().ok_or_else(|| missing("q/k norm"))?;
                for norm in candidates(l) {
                    out.push((norm, vec![head_dim]));
                }
            }
            out.push(((indexer.qk_proj)(l), vec![index_heads * index_dim, hidden]));
            out.push(((indexer.q_norm)(l), vec![index_dim]));
            out.push(((indexer.k_norm)(l), vec![index_dim]));

            out.push((name(&names.moe_router, l, "router")?, vec![experts, hidden]));
            out.push((
                name(&names.moe_experts_gate_up, l, "expert")?,
                vec![experts, 2 * width, hidden],
            ));
            out.push((
                name(&names.moe_experts_down, l, "expert")?,
                vec![experts, hidden, width],
            ));
            out.push((
                name(&names.moe_shared_up, l, "shared expert")?,
                vec![shared, hidden],
            ));
            out.push((
                name(&names.moe_shared_gate, l, "shared expert")?,
                vec![shared, hidden],
            ));
            out.push((
                name(&names.moe_shared_down, l, "shared expert")?,
                vec![hidden, shared],
            ));
            out.push((
                name(&names.moe_shared_output_gate, l, "shared expert gate")?,
                vec![1, hidden],
            ));
        }
        Ok(out)
    }
}

impl TensorInventory for Qwen4Inventory {
    fn tensor_names(&self, cfg: &HFConfig) -> Vec<String> {
        let mut names: Vec<String> = self
            .entries(cfg, &[])
            .map(|entries| entries.into_iter().map(|(name, _)| name).collect())
            .unwrap_or_default();
        names.sort();
        names.dedup();
        names
    }

    fn expected_shape(
        &self,
        cfg: &HFConfig,
        layers: &[LayerGeometry],
        name: &str,
        _width: TensorWidth,
    ) -> Result<Vec<u64>, String> {
        self.entries(cfg, layers)?
            .into_iter()
            .find(|(candidate, _)| candidate == name)
            .map(|(_, shape)| shape)
            .ok_or_else(|| format!("{name} is not in the qwen4_moe inventory"))
    }

    fn validate_config(&self, cfg: &HFConfig) -> Result<(), String> {
        if cfg.hc_count < 2 {
            return Err(format!(
                "hc_count {} needs at least two streams",
                cfg.hc_count
            ));
        }
        if cfg.hc_lowrank <= 0 {
            return Err(format!("hc_lowrank {} must be positive", cfg.hc_lowrank));
        }
        if cfg.indexer_kv_heads != 1 {
            return Err(format!(
                "indexer_kv_heads {} must be 1: the indexer keeps one key per token",
                cfg.indexer_kv_heads
            ));
        }
        if cfg.indexer_compress_ratio <= 0
            || cfg.indexer_budget <= 0
            || cfg.indexer_budget % cfg.indexer_compress_ratio != 0
        {
            return Err(format!(
                "indexer_budget {} must be a positive multiple of indexer_compress_ratio {}",
                cfg.indexer_budget, cfg.indexer_compress_ratio
            ));
        }
        if cfg.shared_expert_intermediate_size <= 0 {
            return Err("shared_expert_intermediate_size must be positive".to_string());
        }
        if !cfg.ple_layer_ids.is_empty() {
            let heads = ngram_heads(cfg) as i64;
            if heads <= 0 || cfg.ple_embed_dim <= 0 || cfg.ple_embed_dim % heads != 0 {
                return Err(format!(
                    "ple_embed_dim {} must split evenly over {heads} n-gram heads",
                    cfg.ple_embed_dim
                ));
            }
            if cfg.eos_token_id.is_none() {
                return Err("the n-gram embedding needs eos_token_id".to_string());
            }
            for &id in &cfg.ple_layer_ids {
                let layer = usize::try_from(id - 1).ok();
                if layer.is_none_or(|layer| {
                    layer >= cfg.layer_types.len() || cfg.is_full_attention_layer(layer)
                }) {
                    return Err(format!(
                        "ple_layer_ids entry {id} is not a one-indexed linear-attention layer"
                    ));
                }
            }
        }
        if self.blocks == BlockSource::Prediction {
            return validate_prediction_block(cfg);
        }
        Ok(())
    }

    fn refuses_unlisted(&self, _cfg: &HFConfig, name: &str) -> bool {
        match self.blocks {
            BlockSource::Decoder => name.starts_with("model.language_model."),
            BlockSource::Prediction => name.starts_with("mtp."),
        }
    }

    fn is_expert_tensor(&self, _cfg: &HFConfig, name: &str) -> bool {
        is_mlp_expert_tensor(name)
    }
}

/// The forms of a prediction block the reference does not implement. These run
/// only for the block's own inventory, so a decoder config that happens to
/// carry `mtp` keys is not held to them.
fn validate_prediction_block(cfg: &HFConfig) -> Result<(), String> {
    if cfg.num_mtp_layers != 1 {
        return Err(format!(
            "num_mtp_layers {} is not supported: the reference implements one prediction block",
            cfg.num_mtp_layers
        ));
    }
    if cfg.mtp_use_dedicated_embeddings {
        return Err(
            "mtp_use_dedicated_embeddings is set: the prediction block must share the \
                    target's token tables"
                .to_string(),
        );
    }
    let Some(mtp) = &cfg.mtp else {
        return Ok(());
    };
    if mtp.num_hidden_layers != cfg.num_mtp_layers {
        return Err(format!(
            "the nested mtp block declares {} layers against num_mtp_layers {}",
            mtp.num_hidden_layers, cfg.num_mtp_layers
        ));
    }
    if mtp.mtp_use_hidden_state_from_layer.is_some() {
        return Err(
            "mtp_use_hidden_state_from_layer is set: only the last trunk state is read".to_string(),
        );
    }
    for kind in &mtp.layer_types {
        if kind != "full_attention" {
            return Err(format!(
                "the prediction block type {kind} is not full_attention"
            ));
        }
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn head_sizes_are_consecutive_primes_across_blocks() {
        let cfg = HFConfig {
            ngram_size: 3,
            heads_per_ngram: 2,
            ngram_vocab_size_base: 97,
            ..HFConfig::default()
        };
        assert_eq!(ngram_head_sizes(&cfg, 0), [97, 101, 103, 107]);
        assert_eq!(ngram_head_sizes(&cfg, 1), [109, 113, 127, 131]);
    }

    #[test]
    fn shard_rows_pad_the_table_then_split_it() {
        let mut cfg = HFConfig {
            ngram_size: 3,
            heads_per_ngram: 2,
            ngram_vocab_size_base: 97,
            make_ngram_vocab_size_divisible_by: 8,
            split_ngram_parts: 4,
            ..HFConfig::default()
        };
        // 97 + 101 + 103 + 107 = 408, already a multiple of 8.
        assert_eq!(ngram_shard_rows(&cfg, 0), Ok(102));
        cfg.split_ngram_parts = 5;
        assert!(ngram_shard_rows(&cfg, 0).is_err());
    }

    #[test]
    fn published_table_geometry() {
        // The released checkpoint: 16 heads from base 10,000,000, padded to a
        // multiple of 512 and stored as 128 shards of 1,250,028 rows.
        let cfg = HFConfig {
            ngram_size: 3,
            heads_per_ngram: 8,
            ngram_vocab_size_base: 10_000_000,
            make_ngram_vocab_size_divisible_by: 512,
            split_ngram_parts: 128,
            ..HFConfig::default()
        };
        assert_eq!(ngram_shard_rows(&cfg, 0), Ok(1_250_028));
    }
}
