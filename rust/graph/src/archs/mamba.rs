//! Mamba builder, mirroring `internal/graph/archs/mamba.go`.

use crate::archs::require_layers;
use crate::error::GraphError;
use crate::graph::Graph;
use crate::instance::{Config, Instance};
use crate::node::Node;
use crate::op::{NodeBranch, OpType};
use crate::params::{EmbedParams, FfnParams, OutputParams, Params};

/// Builds a graph for pure Mamba (SSM) architectures.
#[derive(Clone, Copy, Debug, Default)]
pub struct MambaBuilder;

impl MambaBuilder {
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
            let mamba_out = g.new_tensor_id();
            g.add_node(Node {
                op: OpType::MambaBlock,
                branch: NodeBranch::Mamba,
                name: format!("layer{i}.mamba"),
                input: vec![prev],
                output: mamba_out,
                params: Params::Mamba,
            });

            let residual = g.new_tensor_id();
            g.add_node(Node {
                op: OpType::Add,
                branch: NodeBranch::Ffn,
                name: format!("layer{i}.residual"),
                input: vec![prev, mamba_out],
                output: residual,
                params: Params::Ffn(FfnParams::default()),
            });
            prev = residual;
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
    fn build_mamba_graph() {
        let inst = test_instance(4, 0, 0, 0, "", &[]);
        let cfg = inst.config.config.clone();
        let g = MambaBuilder.build_graph(&cfg, &inst).expect("build");
        assert_eq!(g.nodes.len(), 1 + 4 * 2 + 1);
        assert!(g.validate().is_ok());
        assert!(!g.nodes.iter().any(|n| n.op == OpType::AttentionBlock));
        for (i, node) in g.nodes.iter().enumerate() {
            if i == 0 || i == g.nodes.len() - 1 {
                continue;
            }
            assert!(
                matches!(node.op, OpType::MambaBlock | OpType::Add),
                "unexpected op {:?} at node {i}",
                node.op
            );
        }
    }
}
