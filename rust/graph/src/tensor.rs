//! Tensor identifiers and roles, mirroring `internal/graph/tensor.go`.

/// Tensor slot identifier. `0` is a sentinel for a weight or model parameter.
pub type TensorId = i64;
