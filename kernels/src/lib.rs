//! Mantle CPU kernels, ported from the Go implementation in
//! `internal/backend/simd`. Every kernel here is validated bit-for-bit against
//! golden fixtures dumped by the Go reference (see `tests/parity.rs`).

pub mod bf16;
pub mod cpu;
pub mod f32;
pub mod gemm;
pub mod parallel;
pub mod quant;
