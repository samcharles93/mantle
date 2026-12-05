//! Mantle CPU kernels. Every kernel here is validated against golden
//! fixtures (see `tests/parity.rs`).

pub mod bf16;
pub mod cpu;
pub mod f32;
pub mod gemm;
pub mod parallel;
pub mod quant;
