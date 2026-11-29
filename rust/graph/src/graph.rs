//! Flat, ordered computation graph, mirroring `internal/graph/graph.go`.
//!
//! Deviation from Go: tensor IDs are allocated by a counter owned by the graph
//! instead of a package-global `nextTensorID`. Every builder starts from 1, so
//! the emitted IDs are identical; the difference is that concurrent builds no
//! longer share mutable state and `ResetTensorID` is unnecessary.

use std::collections::BTreeSet;

use crate::error::GraphError;
use crate::node::Node;
use crate::op::NodeBranch;
use crate::tensor::TensorId;

/// A flat, ordered sequence of block-level compute nodes.
#[derive(Clone, Debug, PartialEq)]
pub struct Graph {
    pub nodes: Vec<Node>,
    /// Graph identity, used by the CUDA graph cache in the Go runtime.
    pub uid: u64,
    pub(crate) next_tensor_id: TensorId,
}

impl Default for Graph {
    fn default() -> Self {
        Self::new()
    }
}

impl Graph {
    /// Creates an empty graph whose next tensor ID is 1 (`0` is the sentinel).
    pub fn new() -> Self {
        Self {
            nodes: Vec::new(),
            uid: 0,
            next_tensor_id: 1,
        }
    }

    /// Creates an empty graph with a specific UID.
    pub fn with_uid(uid: u64) -> Self {
        Self {
            nodes: Vec::new(),
            uid,
            next_tensor_id: 1,
        }
    }

    /// Returns a fresh tensor ID and advances the counter.
    pub fn new_tensor_id(&mut self) -> TensorId {
        let id = self.next_tensor_id;
        self.next_tensor_id += 1;
        id
    }

    /// Appends a node and returns its output tensor ID.
    pub fn add_node(&mut self, node: Node) -> TensorId {
        let output = node.output;
        self.nodes.push(node);
        output
    }

    /// Checks that every node is valid and consumes only produced tensors.
    ///
    /// Input `0` is the weight sentinel. Embed nodes may reference model
    /// parameter tensors that no prior node produces, exactly as in Go.
    pub fn validate(&self) -> Result<(), GraphError> {
        if self.nodes.is_empty() {
            return Err(GraphError::EmptyGraph);
        }
        let mut outputs: BTreeSet<TensorId> = BTreeSet::new();
        for (index, node) in self.nodes.iter().enumerate() {
            node.validate().map_err(|err| match err {
                GraphError::InvalidNode { name, reason, .. } => GraphError::InvalidNode {
                    index,
                    name,
                    reason,
                },
                other => other,
            })?;
            for &input in &node.input {
                if input == 0 {
                    continue;
                }
                if node.branch == NodeBranch::Embed {
                    continue;
                }
                if !outputs.contains(&input) {
                    return Err(GraphError::UnproducedInput {
                        index,
                        name: node.name.clone(),
                        input,
                    });
                }
            }
            outputs.insert(node.output);
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::op::{NodeBranch, OpType};
    use crate::params::{AttentionParams, EmbedParams, Params};

    #[test]
    fn graph_validate_rejects_empty_graph() {
        assert_eq!(Graph::new().validate(), Err(GraphError::EmptyGraph));
    }

    #[test]
    fn graph_validate_accepts_single_embed() {
        let mut g = Graph::new();
        let missing = g.new_tensor_id();
        let output = g.new_tensor_id();
        g.add_node(Node {
            op: OpType::Embed,
            branch: NodeBranch::Embed,
            name: "embed".to_owned(),
            input: vec![missing],
            output,
            params: Params::Embed(EmbedParams {
                vocab_size: 100,
                emb_dim: 16,
            }),
        });
        assert!(g.validate().is_ok());
    }

    #[test]
    fn graph_validate_rejects_missing_input() {
        let mut g = Graph::new();
        let embed_out = g.new_tensor_id();
        let attn_out = g.new_tensor_id();
        g.add_node(Node {
            op: OpType::Embed,
            branch: NodeBranch::Embed,
            name: "embed".to_owned(),
            input: vec![0],
            output: embed_out,
            params: Params::Embed(EmbedParams {
                vocab_size: 100,
                emb_dim: 16,
            }),
        });
        g.add_node(Node {
            op: OpType::AttentionBlock,
            branch: NodeBranch::Attention,
            name: "attn".to_owned(),
            input: vec![999],
            output: attn_out,
            params: Params::Attention(AttentionParams::default()),
        });
        assert!(matches!(
            g.validate(),
            Err(GraphError::UnproducedInput { input: 999, .. })
        ));
    }

    #[test]
    fn graph_clone_is_deep() {
        let mut g = Graph::with_uid(42);
        let out1 = g.new_tensor_id();
        let out2 = g.new_tensor_id();
        g.add_node(Node {
            op: OpType::Embed,
            branch: NodeBranch::Embed,
            name: "e".to_owned(),
            input: vec![1],
            output: out1,
            params: Params::Embed(EmbedParams {
                vocab_size: 10,
                emb_dim: 4,
            }),
        });
        g.add_node(Node {
            op: OpType::AttentionBlock,
            branch: NodeBranch::Attention,
            name: "a".to_owned(),
            input: vec![out1],
            output: out2,
            params: Params::Attention(AttentionParams {
                layer_index: 0,
                head_dim: 4,
                nhead_kv: 1,
                ..AttentionParams::default()
            }),
        });
        let mut clone = g.clone();
        assert_eq!(clone.uid, g.uid);
        assert_eq!(clone.nodes.len(), g.nodes.len());
        clone.nodes[0].name = "modified".to_owned();
        assert_ne!(g.nodes[0].name, "modified");
    }

    #[test]
    fn node_validate_rules() {
        let valid = Node {
            op: OpType::AttentionBlock,
            branch: NodeBranch::Attention,
            name: "attn".to_owned(),
            input: vec![1],
            output: 2,
            params: Params::Attention(AttentionParams {
                layer_index: 0,
                ..AttentionParams::default()
            }),
        };
        assert!(valid.validate().is_ok());

        let missing_params = Node {
            params: Params::Ffn(Default::default()),
            ..valid.clone()
        };
        assert!(missing_params.validate().is_err());

        let no_input = Node {
            input: Vec::new(),
            ..valid.clone()
        };
        assert!(no_input.validate().is_err());

        let zero_output = Node {
            output: 0,
            ..valid.clone()
        };
        assert!(zero_output.validate().is_err());
    }
}
