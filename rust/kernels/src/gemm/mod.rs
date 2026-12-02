//! Batched (multi-row activation) GEMM family, ported from Mantle's Go backend.
//!
//! The source of truth is `/work/apps/mantle-go/internal/backend/simd`:
//!
//! - [`bf16`] ports `MatMatBF16` (`matmat_bf16.go`).
//! - [`quant`] ports `MatMatQuant` (`matmat_quant.go`) and the packed 4-bit
//!   weight decoding it needs (`matvec_packed4.go`, `repack_packed4.go`).
//! - [`quant_act`] ports `quantizeActivationBlocks` (`quant_act.go`).
//! - [`gemm`] ports `GemmPar`, `GemmParWT` and the tiled kernels
//!   (`gemm.go`, `gemm_kernel.go`, `gemm_batch.go`, `gemm_config.go`).
//! - [`layout`] ports the quant payload layout arithmetic from
//!   `internal/backend/core/quant_cache.go`.
//!
//! Parity is bit-exact against the Go implementation on identical inputs,
//! compared as raw `f32` bits. The tricks that make that possible:
//!
//! - integer block dots are exact, so the SIMD reduction order is free;
//! - every quantized kernel folds `sum += f32(dot) * (w_scale * x_scale)` in
//!   block order, one independent lane per output, and this crate keeps that
//!   order exactly;
//! - BF16 kernels keep Go's eight-lane FMA accumulators and its lane-sum
//!   order;
//! - the tiled GEMM keeps Go's row/column/tile loop structure, including a Go
//!   bug in the unpacked 32-column kernel (see [`gemm`]).
//!
//! `unsafe` is confined to intrinsic modules; every unsafe block carries a
//! `// SAFETY:` comment.

pub mod bf16;
#[allow(clippy::module_inception)]
pub mod gemm;
pub mod layout;
pub mod quant;
pub mod quant_act;
