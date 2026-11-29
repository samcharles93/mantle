//! Gated-FFN DAG fusion, mirroring `internal/graph/fuser_ffn.go`.

use crate::fuser::{count_node_uses, fuse_subgraph};
use crate::graph::Graph;
use crate::node::Node;
use crate::op::{NodeBranch, OpType};
use crate::params::{FfnParams, Params};

/// Checks whether four node indices form a fusible FFN DAG:
///
/// ```text
/// gate (OpFFNBlock) ─┐
///                     ├─ add (OpAdd) ── down (OpFFNBlock)
/// up   (OpFFNBlock) ─┘
/// ```
pub fn match_fused_ffn(g: &Graph, node_indices: &[usize]) -> bool {
    if node_indices.len() != 4 {
        return false;
    }
    let gate_idx = node_indices[0];
    let up_idx = node_indices[1];
    let add_idx = node_indices[2];
    let ops = [
        OpType::FfnBlock,
        OpType::FfnBlock,
        OpType::Add,
        OpType::FfnBlock,
    ];
    let outputs = [3usize];

    if !fuse_subgraph(g, node_indices, &ops, &outputs) {
        return false;
    }

    let gate = &g.nodes[gate_idx];
    let up = &g.nodes[up_idx];
    if gate.input.is_empty() || up.input.is_empty() {
        return false;
    }
    if gate.input[0] != up.input[0] {
        return false;
    }

    if count_node_uses(g, gate_idx) > 1
        || count_node_uses(g, up_idx) > 1
        || count_node_uses(g, add_idx) > 1
    {
        return false;
    }

    true
}

/// Replaces the four FFN nodes with one `OpFusedFFN` node.
pub fn replace_with_fused_ffn(g: &mut Graph, indices: &[usize]) {
    if indices.len() != 4 {
        return;
    }
    let gate_idx = indices[0];
    let down_idx = indices[3];
    if gate_idx >= g.nodes.len() || down_idx >= g.nodes.len() {
        return;
    }

    let gate = &g.nodes[gate_idx];
    let down = &g.nodes[down_idx];
    let params = match &gate.params {
        Params::Ffn(p) => p.clone(),
        _ => FfnParams::default(),
    };
    let fused = Node {
        op: OpType::FusedFfn,
        branch: NodeBranch::Ffn,
        name: "fused_ffn".to_owned(),
        input: gate.input.clone(),
        output: down.output,
        params: Params::Ffn(params),
    };

    let Some(min_idx) = indices.iter().copied().min() else {
        return;
    };
    let Some(max_idx) = indices.iter().copied().max() else {
        return;
    };
    if min_idx >= g.nodes.len() || max_idx >= g.nodes.len() {
        return;
    }

    let mut new_nodes: Vec<Node> = Vec::with_capacity(g.nodes.len().saturating_sub(3));
    new_nodes.extend_from_slice(&g.nodes[..min_idx]);
    new_nodes.push(fused);
    new_nodes.extend_from_slice(&g.nodes[max_idx + 1..]);
    g.nodes = new_nodes;
}

/// Scans for the first FFN DAG pattern and replaces it.
pub fn fuse_ffn(g: &mut Graph) -> bool {
    let mut i = 0usize;
    while i + 3 < g.nodes.len() {
        let indices = [i, i + 1, i + 2, i + 3];
        if match_fused_ffn(g, &indices) {
            replace_with_fused_ffn(g, &indices);
            return true;
        }
        i += 1;
    }
    false
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::node::Node;
    use crate::params::{EmbedParams, FfnParams, OutputParams, Params};

    fn node(
        op: OpType,
        branch: NodeBranch,
        name: &str,
        input: Vec<i64>,
        output: i64,
        params: Params,
    ) -> Node {
        Node {
            op,
            branch,
            name: name.to_owned(),
            input,
            output,
            params,
        }
    }

    fn embed() -> Node {
        node(
            OpType::Embed,
            NodeBranch::Embed,
            "embed",
            vec![0],
            1,
            Params::Embed(EmbedParams {
                vocab_size: 100,
                emb_dim: 16,
            }),
        )
    }

    fn ffn_node(name: &str, input: Vec<i64>, output: i64, activation: &str) -> Node {
        node(
            OpType::FfnBlock,
            NodeBranch::Ffn,
            name,
            input,
            output,
            Params::Ffn(FfnParams {
                activation: activation.to_owned(),
                has_bias: false,
            }),
        )
    }

    fn add_node(name: &str, inputs: Vec<i64>, output: i64) -> Node {
        node(
            OpType::Add,
            NodeBranch::Ffn,
            name,
            inputs,
            output,
            Params::Ffn(FfnParams::default()),
        )
    }

    fn out_node(input: i64, output: i64) -> Node {
        node(
            OpType::Output,
            NodeBranch::Output,
            "out",
            vec![input],
            output,
            Params::Output(OutputParams::default()),
        )
    }

    fn ffn_dag() -> Graph {
        Graph {
            nodes: vec![
                embed(),
                ffn_node("gate", vec![1], 2, "silu"),
                ffn_node("up", vec![1], 3, ""),
                add_node("gated", vec![2, 3], 4),
                ffn_node("down", vec![4], 5, ""),
                out_node(5, 6),
            ],
            ..Graph::new()
        }
    }

    #[test]
    fn match_fused_ffn_matches() {
        assert!(match_fused_ffn(&ffn_dag(), &[1, 2, 3, 4]));
    }

    #[test]
    fn match_fused_ffn_mismatched_ops() {
        let g = Graph {
            nodes: vec![
                embed(),
                node(
                    OpType::AttentionBlock,
                    NodeBranch::Attention,
                    "attn",
                    vec![1],
                    2,
                    Params::Attention(Default::default()),
                ),
                ffn_node("up", vec![1], 3, ""),
                add_node("gated", vec![2, 3], 4),
                ffn_node("down", vec![4], 5, ""),
                out_node(5, 6),
            ],
            ..Graph::new()
        };
        assert!(!match_fused_ffn(&g, &[1, 2, 3, 4]));
    }

    #[test]
    fn match_fused_ffn_different_inputs() {
        let g = Graph {
            nodes: vec![
                embed(),
                ffn_node("gate", vec![1], 2, "silu"),
                ffn_node("up", vec![99], 3, ""),
                add_node("gated", vec![2, 3], 4),
                ffn_node("down", vec![4], 5, ""),
                out_node(5, 6),
            ],
            ..Graph::new()
        };
        assert!(!match_fused_ffn(&g, &[1, 2, 3, 4]));
    }

    #[test]
    fn replace_with_fused_ffn_rewrites() {
        let mut g = ffn_dag();
        replace_with_fused_ffn(&mut g, &[1, 2, 3, 4]);
        assert_eq!(g.nodes.len(), 3);
        let fused = &g.nodes[1];
        assert_eq!(fused.op, OpType::FusedFfn);
        assert_eq!(fused.branch, NodeBranch::Ffn);
        assert_eq!(fused.input, vec![1]);
        assert_eq!(fused.output, 5);
        match &fused.params {
            Params::Ffn(p) => assert_eq!(p.activation, "silu"),
            other => panic!("expected FFN params, got {other:?}"),
        }
    }

    #[test]
    fn fuse_ffn_scan_and_replace() {
        let mut g = ffn_dag();
        assert!(fuse_ffn(&mut g));
        assert_eq!(g.nodes.len(), 3);
        assert_eq!(g.nodes[1].op, OpType::FusedFfn);
    }

    #[test]
    fn fuse_ffn_no_match() {
        let mut g = Graph {
            nodes: vec![
                embed(),
                node(
                    OpType::AttentionBlock,
                    NodeBranch::Attention,
                    "attn",
                    vec![1],
                    2,
                    Params::Attention(Default::default()),
                ),
                out_node(2, 3),
            ],
            ..Graph::new()
        };
        assert!(!fuse_ffn(&mut g));
    }
}
