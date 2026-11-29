//! Mantle graph construction and model config parsing.
//!
//! Ported from `internal/graph`, `internal/graph/archs` and the config parts of
//! `internal/model` / `internal/backend/core` that those packages read.
//!
//! # Layout
//!
//! - [`graph`], [`node`], [`op`], [`params`], [`tensor`]: generic graph model.
//! - [`allocator`]: tensor liveness and scratch-slot planning.
//! - [`fuser`] and its siblings: fusion checks and relabeling passes.
//! - [`archs`]: one module per architecture, kept separate from the generic
//!   graph code as in Go.
//! - [`hf_config`], [`detect`], [`rope`], [`instance`]: config parsing,
//!   architecture detection, rope derivation and the graph-relevant part of
//!   `core.Instance`.
//! - [`describe`]: deterministic graph description used by parity fixtures.
//!
//! # Deviations from Go
//!
//! - Tensor IDs are allocated per [`graph::Graph`] instead of by a package
//!   global, so builds do not share mutable state. IDs still start at 1.
//! - `NodeParams` is a single [`params::Params`] enum rather than an interface.
//! - `NodeBranch`, `OpType`, `DType` and `TensorRole` are closed Rust enums;
//!   Go's `Branch(n)` / `OpType(n)` fallback strings for out-of-range values
//!   have no Rust equivalent because out-of-range values cannot be built.
//! - Error returns are typed ([`error::GraphError`]) instead of formatted
//!   strings.
//! - The instance derivation reads only config fields. Where the Go loader
//!   infers `head_count`, `vocab_size` or `ffn_length` from tensor shapes, this
//!   crate returns a typed error; the fixture set supplies these in config.
//! - Vision, audio and processor configs are out of scope.

pub mod allocator;
pub mod archs;
pub mod describe;
pub mod detect;
pub mod error;
pub mod fuser;
pub mod fuser_attn;
pub mod fuser_ffn;
pub mod fuser_moe;
pub mod fuser_norm;
pub mod graph;
pub mod hf_config;
pub mod instance;
pub mod mcf_config;
pub mod node;
pub mod op;
pub mod params;
pub mod rope;
pub mod tensor;

pub use error::{DetectError, GraphError};
pub use graph::Graph;
pub use instance::{Config, Instance, Layer, ModelConfig};
