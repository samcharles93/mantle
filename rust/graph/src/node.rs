//! Graph nodes, mirroring `internal/graph/node.go`.

use crate::error::GraphError;
use crate::op::{NodeBranch, OpType};
use crate::params::Params;
use crate::tensor::TensorId;

/// A single block-level operation in the computation graph.
#[derive(Clone, Debug, PartialEq)]
pub struct Node {
    pub op: OpType,
    pub branch: NodeBranch,
    pub name: String,
    /// Input tensor slot IDs. `0` is the weight/parameter sentinel.
    pub input: Vec<TensorId>,
    pub output: TensorId,
    pub params: Params,
}

impl Node {
    /// Checks the node's basic structure and params pairing, as Go's
    /// `Node.Validate` does.
    pub fn validate(&self) -> Result<(), GraphError> {
        if self.op == OpType::None {
            return Err(GraphError::InvalidNode {
                index: 0,
                name: self.name.clone(),
                reason: "OpType is OpNone".to_owned(),
            });
        }
        if self.input.is_empty() {
            return Err(GraphError::InvalidNode {
                index: 0,
                name: self.name.clone(),
                reason: "Input is empty".to_owned(),
            });
        }
        if self.output == 0 {
            return Err(GraphError::InvalidNode {
                index: 0,
                name: self.name.clone(),
                reason: "Output is zero".to_owned(),
            });
        }
        self.params.validate_branch(self.branch, &self.name)
    }
}
