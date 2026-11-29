//! Llama builder, mirroring `internal/graph/archs/llama.go`.

use crate::archs::require_layers;
use crate::error::GraphError;
use crate::graph::Graph;
use crate::instance::{Config, Instance};
use crate::node::Node;
use crate::op::{NodeBranch, OpType};
use crate::params::{AttentionParams, EmbedParams, FfnParams, OutputParams, Params};

/// Builds a graph for a standard Llama-family transformer.
#[derive(Clone, Copy, Debug, Default)]
pub struct LlamaBuilder;

impl LlamaBuilder {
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
            if layer.has_delta_net {
                g.add_node(Node {
                    op: OpType::DeltaNetBlock,
                    branch: NodeBranch::DeltaNet,
                    name: format!("layer{i}.deltanet"),
                    input: vec![normed],
                    output: attn_out,
                    params: Params::DeltaNet,
                });
            } else {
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
            }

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
                    // Quirk preserved: the Go llama builder passes
                    // cfg.AttentionBias as the FFN bias flag.
                    has_bias: cfg.attention_bias,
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
    fn build_llama_graph() {
        let inst = test_instance(4, 2, 8, 0, "silu", &[]);
        let cfg = inst.config.config.clone();
        let g = LlamaBuilder.build_graph(&cfg, &inst).expect("build");
        assert_eq!(g.nodes.len(), 1 + 4 * 6 + 1);
        assert!(g.validate().is_ok());
        assert_eq!(g.nodes[0].op, OpType::Embed);
        assert_eq!(g.nodes[g.nodes.len() - 1].op, OpType::Output);
        assert_eq!(g.uid, 0);
    }

    #[test]
    fn delta_net_replaces_attention() {
        let mut inst = test_instance(2, 0, 8, 0, "silu", &[]);
        inst.layers[0].has_delta_net = true;
        inst.layers[1].has_delta_net = true;
        let cfg = inst.config.config.clone();
        let g = LlamaBuilder.build_graph(&cfg, &inst).expect("build");
        assert!(g.nodes.iter().any(|n| n.op == OpType::DeltaNetBlock));
        assert!(!g.nodes.iter().any(|n| n.op == OpType::AttentionBlock));
    }
}
