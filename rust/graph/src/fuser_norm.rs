//! Residual/norm fusion, mirroring `internal/graph/fuser_norm.go`.

use crate::fuser::{count_node_uses, fuse_linear};
use crate::graph::Graph;
use crate::node::Node;
use crate::op::OpType;

/// Finds `OpAdd -> OpAdd` where the first add has exactly one use, and
/// replaces the pair with one `OpFusedNormResidual` node.
pub fn fuse_norm_residual(g: &mut Graph) -> bool {
    if g.nodes.len() < 2 {
        return false;
    }
    for i in 0..g.nodes.len() - 1 {
        if !fuse_linear(g, i, &[OpType::Add, OpType::Add]) {
            continue;
        }
        if count_node_uses(g, i) != 1 {
            continue;
        }

        let first = g.nodes[i].clone();
        let second = g.nodes[i + 1].clone();
        let fused = Node {
            op: OpType::FusedNormResidual,
            branch: second.branch,
            name: format!("{}+{}:fused_norm_residual", first.name, second.name),
            input: first.input.clone(),
            output: second.output,
            params: first.params.clone(),
        };

        let mut new_nodes: Vec<Node> = Vec::with_capacity(g.nodes.len().saturating_sub(1));
        new_nodes.extend_from_slice(&g.nodes[..i]);
        new_nodes.push(fused);
        if i + 2 < g.nodes.len() {
            new_nodes.extend_from_slice(&g.nodes[i + 2..]);
        }
        g.nodes = new_nodes;
        return true;
    }
    false
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::node::Node;
    use crate::op::NodeBranch;
    use crate::params::{EmbedParams, FfnParams, Params};

    #[test]
    fn fuse_norm_residual_replaces_pair() {
        let mut g = Graph {
            nodes: vec![
                Node {
                    op: OpType::Embed,
                    branch: NodeBranch::Embed,
                    name: "embed".to_owned(),
                    input: vec![0],
                    output: 1,
                    params: Params::Embed(EmbedParams {
                        vocab_size: 10,
                        emb_dim: 8,
                    }),
                },
                Node {
                    op: OpType::Add,
                    branch: NodeBranch::Ffn,
                    name: "add1".to_owned(),
                    input: vec![1, 0],
                    output: 2,
                    params: Params::Ffn(FfnParams::default()),
                },
                Node {
                    op: OpType::Add,
                    branch: NodeBranch::Ffn,
                    name: "add2".to_owned(),
                    input: vec![2, 1],
                    output: 3,
                    params: Params::Ffn(FfnParams::default()),
                },
            ],
            ..Graph::new()
        };
        assert!(fuse_norm_residual(&mut g));
        assert_eq!(g.nodes.len(), 2);
        assert_eq!(g.nodes[1].op, OpType::FusedNormResidual);
        assert_eq!(g.nodes[1].output, 3);
        assert_eq!(g.nodes[1].name, "add1+add2:fused_norm_residual");
    }
}
