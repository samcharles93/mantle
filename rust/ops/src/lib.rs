//! Elementwise and reduction ops ported from Mantle's Go backend
//! (`internal/backend/simd/ops.go`, `ops_avx2.go`, `ops_avx512.go`, plus the
//! fast exponential in `internal/backend/core/cpu_fallback.go`).
//!
//! Every op is validated bit-for-bit against golden fixtures dumped by the Go
//! reference (see `tests/parity.rs`). The arithmetic order of each Go kernel is
//! preserved: the SIMD paths keep FMA where Go used `MulAdd`, and the scalar
//! paths never contract a multiply and an add.

pub mod activations;
pub mod cpu;
pub mod elementwise;
pub mod fastmath;
pub mod norm;
pub mod reduce;
pub mod rope;
pub mod softmax;

mod gomath;

pub use activations::{gelu, sigmoid, silu, softplus};
pub use elementwise::{add, add_scalar, add_scaled};
pub use fastmath::{fast_exp, fast_exp_vec, fast_exp_vec8, gelu_vec, sigmoid_vec, silu_vec};
pub use norm::{bf16_to_f32, layer_norm, rms_norm, rms_norm_gated, rms_norm_scalar};
pub use reduce::{dot, dot_scalar};
pub use rope::{apply_rope, apply_rope_scalar};
pub use softmax::softmax;
