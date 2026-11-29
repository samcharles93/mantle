//! Mistral builder, mirroring `internal/graph/archs/mistral.go`.
//!
//! Mistral is llama-like; the only difference in the Go builder is that it
//! does not pass `AttentionBias` through as the FFN bias flag.

use crate::archs::require_layers;
use crate::error::GraphError;
use crate::graph::Graph;
use crate::instance::{Config, Instance};
use crate::node::Node;
use crate::op::{NodeBranch, OpType};
use crate::params::{AttentionParams, EmbedParams, FfnParams, OutputParams, Params};

/// Builds a graph for Mistral-architecture models.
#[derive(Clone, Copy, Debug, Default)]
pub struct MistralBuilder;

impl MistralBuilder {
    pub fn build_graph(&self, cfg: &Config, inst: &Instance) -> Result<Graph, GraphError> {
        require_layers(cfg, inst)?;
        let mut g = Graph::new();

        let embed_id = g.new_tensor_id();
        g.add_node(Node {
            op: OpType::Embed,
            branch: NodeBranch::Embed,
            name: "embed".to_owned(),
            input: vec![0],
            output: embed_id,
            params: Params::Embed(EmbedParams {
                vocab_size: cfg.vocab_size,
                emb_dim: cfg.embedding_length,
            }),
        });

        let mut prev = embed_id;
        for i in 0..cfg.block_count {
            let layer = &inst.layers[i];

            let normed = g.new_tensor_id();
            g.add_node(Node {
                op: OpType::Add,
                branch: NodeBranch::Ffn,
                name: format!("layer{i}.attn_norm"),
                input: vec![prev],
                output: normed,
                params: Params::Ffn(FfnParams::default()),
            });

            let attn_out = g.new_tensor_id();
            g.add_node(Node {
                op: OpType::AttentionBlock,
                branch: NodeBranch::Attention,
                name: format!("layer{i}.attention"),
                input: vec![normed],
                output: attn_out,
                params: Params::Attention(AttentionParams {
                    nhead_kv: layer.head_kv,
                    head_dim: layer.head_dim,
                    kv_stride: inst.max_kv_stride,
                    sliding_win: layer.attn_window,
                    layer_index: i as i64,
                    inv_freq: layer.rope_inv_freq.clone(),
                    attn_scale: layer.attn_scale,
                    attn_logit_softcap: 0.0,
                }),
            });

            let residual1 = g.new_tensor_id();
            g.add_node(Node {
                op: OpType::Add,
                branch: NodeBranch::Ffn,
                name: format!("layer{i}.attn_residual"),
                input: vec![prev, attn_out],
                output: residual1,
                params: Params::Ffn(FfnParams::default()),
            });

            let normed2 = g.new_tensor_id();
            g.add_node(Node {
                op: OpType::Add,
                branch: NodeBranch::Ffn,
                name: format!("layer{i}.ffn_norm"),
                input: vec![residual1],
                output: normed2,
                params: Params::Ffn(FfnParams::default()),
            });

            let ffn_out = g.new_tensor_id();
            g.add_node(Node {
                op: OpType::FfnBlock,
                branch: NodeBranch::Ffn,
                name: format!("layer{i}.ffn"),
                input: vec![normed2],
                output: ffn_out,
                params: Params::Ffn(FfnParams {
                    activation: layer.ffn_activation.clone(),
                    has_bias: false,
                }),
            });

            let residual2 = g.new_tensor_id();
            g.add_node(Node {
                op: OpType::Add,
                branch: NodeBranch::Ffn,
                name: format!("layer{i}.ffn_residual"),
                input: vec![residual1, ffn_out],
                output: residual2,
                params: Params::Ffn(FfnParams::default()),
            });

            prev = residual2;
        }

        let output = g.new_tensor_id();
        g.add_node(Node {
            op: OpType::Output,
            branch: NodeBranch::Output,
            name: "output".to_owned(),
            input: vec![prev],
            output,
            params: Params::Output(OutputParams {
                softcap: cfg.final_logit_softcap,
            }),
        });

        Ok(g)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::archs::test_instance;

    #[test]
    fn build_mistral_graph() {
        let inst = test_instance(4, 2, 8, 128, "silu", &[]);
        let cfg = inst.config.config.clone();
        let g = MistralBuilder.build_graph(&cfg, &inst).expect("build");
        assert_eq!(g.nodes.len(), 1 + 4 * 6 + 1);
        assert!(g.validate().is_ok());
        for node in &g.nodes {
            if node.op == OpType::AttentionBlock {
                match &node.params {
                    Params::Attention(p) => assert_eq!(p.sliding_win, 128),
                    other => panic!("unexpected params {other:?}"),
                }
            }
        }
    }

    #[test]
    fn ffn_bias_is_not_inherited_from_attention_bias() {
        let mut inst = test_instance(1, 2, 8, 0, "silu", &[]);
        inst.config.config.attention_bias = true;
        let cfg = inst.config.config.clone();
        let g = MistralBuilder.build_graph(&cfg, &inst).expect("build");
        let ffn = g
            .nodes
            .iter()
            .find(|n| n.op == OpType::FfnBlock)
            .expect("ffn");
        match &ffn.params {
            Params::Ffn(p) => assert!(!p.has_bias),
            other => panic!("unexpected params {other:?}"),
        }
    }
}
