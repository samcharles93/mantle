//! Qwen3 builder, mirroring `internal/graph/archs/qwen3.go`.

use crate::archs::require_layers;
use crate::error::GraphError;
use crate::graph::Graph;
use crate::instance::{Config, Instance};
use crate::node::Node;
use crate::op::{NodeBranch, OpType};
use crate::params::{AttentionParams, EmbedParams, FfnParams, MoeParams, OutputParams, Params};

/// Builds a graph for Qwen3 models, mixing dense and MoE layers.
#[derive(Clone, Copy, Debug, Default)]
pub struct Qwen3Builder;

impl Qwen3Builder {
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

            let is_moe =
                layer.has_moe || (cfg.num_dense_layers > 0 && i as i64 >= cfg.num_dense_layers);
            if is_moe {
                let moe_out = g.new_tensor_id();
                g.add_node(Node {
                    op: OpType::MoeBlock,
                    branch: NodeBranch::Ffn,
                    name: format!("layer{i}.moe"),
                    input: vec![normed2],
                    output: moe_out,
                    params: Params::Moe(MoeParams {
                        top_k: cfg.num_experts_per_tok,
                        num_experts: cfg.num_experts,
                        shared_expert: cfg.num_shared_experts > 0,
                    }),
                });
                let residual2 = g.new_tensor_id();
                g.add_node(Node {
                    op: OpType::Add,
                    branch: NodeBranch::Ffn,
                    name: format!("layer{i}.moe_residual"),
                    input: vec![residual1, moe_out],
                    output: residual2,
                    params: Params::Ffn(FfnParams::default()),
                });
                prev = residual2;
            } else {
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
    fn build_qwen3_graph_with_moe_layers() {
        let inst = test_instance(4, 2, 8, 0, "silu", &[2, 3]);
        let cfg = inst.config.config.clone();
        let g = Qwen3Builder.build_graph(&cfg, &inst).expect("build");
        assert_eq!(g.nodes.len(), 1 + 4 * 6 + 1);
        assert!(g.validate().is_ok());
        for i in 0..cfg.block_count {
            let ffn_idx = 1 + i * 6 + 4;
            let node = &g.nodes[ffn_idx];
            if i < 2 {
                assert_eq!(node.op, OpType::FfnBlock, "layer {i}");
            } else {
                assert_eq!(node.op, OpType::MoeBlock, "layer {i}");
            }
        }
    }

    #[test]
    fn num_dense_layers_alone_selects_moe() {
        let mut inst = test_instance(4, 2, 8, 0, "silu", &[]);
        inst.config.config.num_dense_layers = 2;
        inst.config.config.num_experts = 8;
        inst.config.config.num_experts_per_tok = 2;
        inst.config.config.num_shared_experts = 1;
        let cfg = inst.config.config.clone();
        let g = Qwen3Builder.build_graph(&cfg, &inst).expect("build");
        for i in 0..cfg.block_count {
            let ffn_idx = 1 + i * 6 + 4;
            let want = if i < 2 {
                OpType::FfnBlock
            } else {
                OpType::MoeBlock
            };
            assert_eq!(g.nodes[ffn_idx].op, want, "layer {i}");
        }
        match &g.nodes[1 + 2 * 6 + 4].params {
            Params::Moe(p) => {
                assert_eq!(p.top_k, 2);
                assert_eq!(p.num_experts, 8);
                assert!(p.shared_expert);
            }
            other => panic!("unexpected params {other:?}"),
        }
    }
}
