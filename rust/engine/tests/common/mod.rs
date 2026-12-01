//! Helpers shared by the engine parity suites.
//!
//! Each `tests/*.rs` is its own crate, so these had been copied into
//! `gemma_parity`, `falcon_parity` and `qwen35_granite_parity` verbatim. Only
//! the model-independent half lives here; `compare_loader` and `layer_tensors`
//! differ per architecture and stay in their own file.

#![allow(dead_code)]

use mantle_engine::kv::KvDtype;
use mantle_engine::runtime::{LoadedVec, Weight};
use serde::Deserialize;

/// One tensor as the Go loader names and shapes it, for comparison against
/// `loader.json`.
#[derive(Debug, Deserialize, PartialEq)]
pub struct TensorRef {
    pub field: String,
    pub name: String,
    pub dtype: String,
    pub rows: usize,
    pub cols: usize,
    pub stride: usize,
}

/// One layer's KV cache entry from a forward fixture.
#[derive(Deserialize)]
pub struct KvMeta {
    pub layer: usize,
    pub stride: usize,
    pub cache_len: usize,
    pub present: bool,
    pub offset: i64,
    pub float32s: usize,
}

/// An `f32` as its exact bit pattern, so parity compares values bit for bit.
pub fn bits32(value: f32) -> String {
    format!("0x{:08x}", value.to_bits())
}

/// An `f64` as its exact bit pattern.
pub fn bits64(value: f64) -> String {
    format!("0x{:016x}", value.to_bits())
}

/// Optional `f64` values as bit patterns, empty when absent.
pub fn f64_bits(values: &Option<Vec<f64>>) -> Vec<String> {
    values
        .as_ref()
        .map(|values| values.iter().map(|&v| bits64(v)).collect())
        .unwrap_or_default()
}

/// Describe a weight tensor as the Go loader reports it.
pub fn weight_ref(field: &str, weight: &Weight) -> TensorRef {
    TensorRef {
        field: field.to_string(),
        name: weight.name().to_string(),
        dtype: format!("{}", weight.mat().dtype),
        rows: weight.rows(),
        cols: weight.cols(),
        stride: weight.stride(),
    }
}

/// Describe a loaded vector as the Go loader reports it.
pub fn vec_ref(field: &str, vector: &LoadedVec) -> TensorRef {
    TensorRef {
        field: field.to_string(),
        name: vector.name.clone(),
        dtype: format!("{}", vector.dtype),
        rows: 1,
        cols: vector.values.len(),
        stride: vector.values.len(),
    }
}

/// Stable name for a KV cache dtype, matching the Go fixture's spelling.
pub fn cache_kind(dtype: KvDtype) -> String {
    match dtype {
        KvDtype::F32 => "f32",
        KvDtype::F16 => "f16",
        KvDtype::Q8 => "q8",
    }
    .to_string()
}
