//! Graph fusion helpers, mirroring `internal/graph/fuser.go`.

use crate::graph::Graph;
use crate::op::OpType;

/// Checks whether the nodes at `node_indices` form a fusible subgraph.
///
/// Rules mirror `ggml_can_fuse_subgraph_ext`:
/// 1. every node index is in range;
/// 2. every node's op matches `ops` in order;
/// 3. non-output nodes have no uses outside the subgraph and at least one use
///    inside it;
/// 4. output nodes have at least one use outside the subgraph.
pub fn fuse_subgraph(g: &Graph, node_indices: &[usize], ops: &[OpType], outputs: &[usize]) -> bool {
    if node_indices.len() != ops.len() {
        return false;
    }
    if node_indices.is_empty() {
        return false;
    }
    for (index, expected) in node_indices.iter().zip(ops) {
        let Some(node) = g.nodes.get(*index) else {
            return false;
        };
        if node.op != *expected {
            return false;
        }
    }

    for (position, &node_index) in node_indices.iter().enumerate() {
        let out_id = g.nodes[node_index].output;
        let mut uses_outside = 0usize;
        let mut uses_inside = 0usize;
        for (j, consumer) in g.nodes.iter().enumerate() {
            for &input in &consumer.input {
                if input == out_id {
                    if node_indices.contains(&j) {
                        uses_inside += 1;
                    } else {
                        uses_outside += 1;
                    }
                }
            }
        }
        if outputs.contains(&position) {
            if uses_outside == 0 {
                return false;
            }
        } else {
            if uses_outside > 0 {
                return false;
            }
            if uses_inside == 0 && out_id != 0 {
                return false;
            }
        }
    }
    true
}

/// Counts how many times the tensor produced by node `node_idx` is used.
pub(crate) fn count_node_uses(g: &Graph, node_idx: usize) -> usize {
    let Some(node) = g.nodes.get(node_idx) else {
        return 0;
    };
    let out_id = node.output;
    let mut count = 0usize;
    for consumer in &g.nodes {
        for &input in &consumer.input {
            if input == out_id {
                count += 1;
            }
        }
    }
    count
}

/// Checks a linear run of ops starting at `start_idx`, requiring every node
/// except the last to have exactly one use.
pub fn fuse_linear(g: &Graph, start_idx: usize, ops: &[OpType]) -> bool {
    let Some(end) = start_idx.checked_add(ops.len()) else {
        return false;
    };
    if end > g.nodes.len() {
        return false;
    }
    for (offset, expected) in ops.iter().enumerate() {
        let index = start_idx + offset;
        if g.nodes[index].op != *expected {
            return false;
        }
        if offset + 1 < ops.len() && count_node_uses(g, index) != 1 {
            return false;
        }
    }
    true
}

/// Applies fusion patterns. Go's `Fuse` is a clone-only stub; this preserves it.
#[derive(Clone, Copy, Debug, Default)]
pub struct Fuser;

impl Fuser {
    pub fn fuse(&self, g: &Graph) -> Graph {
        g.clone()
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::node::Node;
    use crate::op::NodeBranch;
    use crate::params::{EmbedParams, FfnParams, Params};

    fn node(op: OpType, name: &str, input: Vec<i64>, output: i64, params: Params) -> Node {
        Node {
            op,
            branch: if matches!(params, Params::Embed(_)) {
                NodeBranch::Embed
            } else {
                NodeBranch::Ffn
            },
            name: name.to_owned(),
            input,
            output,
            params,
        }
    }

    fn embed_params() -> Params {
        Params::Embed(EmbedParams {
            vocab_size: 100,
            emb_dim: 16,
        })
    }

    #[test]
    fn fuse_linear_matches() {
        let g = Graph {
            nodes: vec![
                node(OpType::Embed, "embed", vec![0], 1, embed_params()),
                node(
                    OpType::FfnBlock,
                    "ffn1",
                    vec![1],
                    2,
                    Params::Ffn(FfnParams::default()),
                ),
            ],
            ..Graph::new()
        };
        assert!(fuse_linear(&g, 0, &[OpType::Embed, OpType::FfnBlock]));
    }

    #[test]
    fn fuse_linear_mismatch() {
        let g = Graph {
            nodes: vec![
                node(OpType::Embed, "embed", vec![0], 1, embed_params()),
                node(
                    OpType::FfnBlock,
                    "ffn1",
                    vec![1],
                    2,
                    Params::Ffn(FfnParams::default()),
                ),
            ],
            ..Graph::new()
        };
        assert!(!fuse_linear(
            &g,
            0,
            &[OpType::Embed, OpType::AttentionBlock]
        ));
    }

    #[test]
    fn fuse_linear_multi_use() {
        let g = Graph {
            nodes: vec![
                node(OpType::Embed, "embed", vec![0], 1, embed_params()),
                node(
                    OpType::FfnBlock,
                    "gate",
                    vec![1],
                    2,
                    Params::Ffn(FfnParams::default()),
                ),
                node(
                    OpType::FfnBlock,
                    "up",
                    vec![1],
                    3,
                    Params::Ffn(FfnParams::default()),
                ),
            ],
            ..Graph::new()
        };
        assert!(!fuse_linear(&g, 0, &[OpType::Embed, OpType::FfnBlock]));
    }

    #[test]
    fn fuse_linear_out_of_bounds() {
        let g = Graph {
            nodes: vec![node(OpType::Embed, "embed", vec![0], 1, embed_params())],
            ..Graph::new()
        };
        assert!(!fuse_linear(&g, 0, &[OpType::Embed, OpType::FfnBlock]));
        assert!(fuse_linear(&g, 0, &[OpType::Embed]));
        // Negative start indexes cannot be represented in `usize`; callers that
        // pass a negative Go index get an out-of-range failure in Rust.
    }

    #[test]
    fn fuse_subgraph_basic() {
        let g = Graph {
            nodes: vec![
                node(OpType::Embed, "e", vec![0], 1, embed_params()),
                node(
                    OpType::FfnBlock,
                    "a",
                    vec![1],
                    2,
                    Params::Ffn(FfnParams::default()),
                ),
                node(
                    OpType::Add,
                    "add",
                    vec![1, 2],
                    3,
                    Params::Ffn(FfnParams::default()),
                ),
                node(
                    OpType::FfnBlock,
                    "next",
                    vec![3],
                    4,
                    Params::Ffn(FfnParams::default()),
                ),
            ],
            ..Graph::new()
        };
        assert!(!fuse_subgraph(
            &g,
            &[0, 1],
            &[OpType::Embed, OpType::FfnBlock],
            &[1]
        ));
        assert!(fuse_subgraph(
            &g,
            &[1, 2],
            &[OpType::FfnBlock, OpType::Add],
            &[1]
        ));
    }

    #[test]
    fn fuse_subgraph_output_needs_outside_use() {
        let g = Graph {
            nodes: vec![
                node(OpType::Embed, "e", vec![0], 1, embed_params()),
                node(
                    OpType::FfnBlock,
                    "a",
                    vec![1],
                    2,
                    Params::Ffn(FfnParams::default()),
                ),
            ],
            ..Graph::new()
        };
        assert!(!fuse_subgraph(&g, &[1], &[OpType::FfnBlock], &[0]));
        assert!(fuse_subgraph(&g, &[0], &[OpType::Embed], &[0]));
    }

    #[test]
    fn fuse_subgraph_invalid() {
        let g = Graph {
            nodes: vec![node(OpType::Embed, "e", vec![0], 1, embed_params())],
            ..Graph::new()
        };
        assert!(!fuse_subgraph(
            &g,
            &[0, 1],
            &[OpType::Embed, OpType::FfnBlock],
            &[]
        ));
        assert!(!fuse_subgraph(
            &g,
            &[0],
            &[OpType::Embed, OpType::FfnBlock],
            &[]
        ));
        assert!(!fuse_subgraph(&g, &[], &[], &[]));
        assert!(!fuse_subgraph(&g, &[0], &[OpType::FfnBlock], &[]));
    }

    #[test]
    fn count_node_uses_counts_graph_wide() {
        let g = Graph {
            nodes: vec![
                node(OpType::Embed, "e", vec![0], 1, embed_params()),
                node(
                    OpType::FfnBlock,
                    "a",
                    vec![1],
                    2,
                    Params::Ffn(FfnParams::default()),
                ),
                node(
                    OpType::Add,
                    "add",
                    vec![1, 2],
                    3,
                    Params::Ffn(FfnParams::default()),
                ),
                node(
                    OpType::FfnBlock,
                    "next",
                    vec![3],
                    4,
                    Params::Ffn(FfnParams::default()),
                ),
            ],
            ..Graph::new()
        };
        assert_eq!(count_node_uses(&g, 0), 2);
        assert_eq!(count_node_uses(&g, 1), 1);
        assert_eq!(count_node_uses(&g, 2), 1);
        assert_eq!(count_node_uses(&g, 99), 0);
    }

    #[test]
    fn fuser_fuse_is_clone_stub() {
        let g = Graph {
            nodes: vec![node(OpType::Embed, "e", vec![0], 1, embed_params())],
            ..Graph::new()
        };
        let result = Fuser.fuse(&g);
        assert_eq!(result.nodes.len(), g.nodes.len());
    }
}
