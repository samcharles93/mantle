//! Gated DeltaNet builder, mirroring `internal/graph/archs/deltanet.go`.

use crate::archs::require_layers;
use crate::error::GraphError;
use crate::graph::Graph;
use crate::instance::{Config, Instance};
use crate::node::Node;
use crate::op::{NodeBranch, OpType};
use crate::params::{EmbedParams, FfnParams, OutputParams, Params};

/// Builds a graph for Gated DeltaNet models.
#[derive(Clone, Copy, Debug, Default)]
pub struct DeltaNetBuilder;

impl DeltaNetBuilder {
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
        for (i, layer) in inst.layers.iter().take(cfg.block_count).enumerate() {
            let delta_out = g.new_tensor_id();
            g.add_node(Node {
                op: OpType::DeltaNetBlock,
                branch: NodeBranch::DeltaNet,
                name: format!("layer{i}.deltanet"),
                input: vec![prev],
                output: delta_out,
                params: Params::DeltaNet,
            });

            let residual1 = g.new_tensor_id();
            g.add_node(Node {
                op: OpType::Add,
                branch: NodeBranch::Ffn,
                name: format!("layer{i}.attn_residual"),
                input: vec![prev, delta_out],
                output: residual1,
                params: Params::Ffn(FfnParams::default()),
            });

            let normed = g.new_tensor_id();
            g.add_node(Node {
                op: OpType::Add,
                branch: NodeBranch::Ffn,
                name: format!("layer{i}.ffn_norm"),
                input: vec![residual1],
                output: normed,
                params: Params::Ffn(FfnParams::default()),
            });

            let ffn_out = g.new_tensor_id();
            g.add_node(Node {
                op: OpType::FfnBlock,
                branch: NodeBranch::Ffn,
                name: format!("layer{i}.ffn"),
                input: vec![normed],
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
                softcap: inst.config.config.final_logit_softcap,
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
    fn build_deltanet_graph() {
        let inst = test_instance(4, 0, 0, 0, "silu", &[]);
        let cfg = inst.config.config.clone();
        let g = DeltaNetBuilder.build_graph(&cfg, &inst).expect("build");
        assert_eq!(g.nodes.len(), 1 + 4 * 5 + 1);
        assert!(g.validate().is_ok());
        assert!(!g.nodes.iter().any(|n| n.op == OpType::AttentionBlock));
    }
}
