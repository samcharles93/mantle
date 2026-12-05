//! Batched (multi-row activation) GEMM family.
//!
//! Modules:
//!
//! - [`bf16`]: batched BF16 GEMM.
//! - [`quant`]: batched quantized GEMM and packed 4-bit weight decoding.
//! - [`quant_act`]: activation block quantization.
//! - [`gemm`]: tiled/packed GEMM (`GemmPar`, `GemmParWT`).
//! - [`layout`]: quant payload layout arithmetic.
//!
//! Key numerical invariants (for exact bit-reproducibility across paths):
//!
//! - integer block dots are exact, so the SIMD reduction order is free;
//! - every quantized kernel folds `sum += f32(dot) * (w_scale * x_scale)` in
//!   block order, one independent lane per output;
//! - BF16 kernels keep eight-lane FMA accumulators and their lane-sum order;
//! - the tiled GEMM keeps its row/column/tile loop structure, including a
//!   preserved defect in the unpacked 32-column kernel (see [`gemm`]).
//!
//! `unsafe` is confined to intrinsic modules; every unsafe block carries a
//! `// SAFETY:` comment.

pub mod bf16;
#[allow(clippy::module_inception)]
pub mod gemm;
pub mod layout;
pub mod quant;
pub mod quant_act;
