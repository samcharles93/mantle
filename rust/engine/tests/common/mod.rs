//! Helpers shared by the engine parity suites.
//!
//! Each `tests/*.rs` is its own crate, so these had been copied into
//! `gemma_parity`, `falcon_parity` and `qwen35_granite_parity` verbatim. Only
//! the model-independent half lives here; `compare_loader` and `layer_tensors`
//! differ per architecture and stay in their own file.

#![allow(dead_code)]

use std::path::PathBuf;

use mantle_engine::kv::KvDtype;
use mantle_engine::model::ModelFile;
use mantle_engine::runtime::{LoadedVec, Weight};
use serde::Deserialize;
use serde_json::Value;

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

/// A path under `rust/oracle/inkling/`.
pub fn oracle_path(name: &str) -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .join("..")
        .join("oracle")
        .join("inkling")
        .join(name)
}

/// The committed tiny container the Inkling gates load.
pub fn tiny_container() -> PathBuf {
    oracle_path("tiny-model").join("tiny.mcf")
}

/// The whole tiny reference fixture. `tiny_pass` borrows one pass out of it.
pub fn tiny_reference() -> Value {
    let path = oracle_path("tiny.json");
    let raw = std::fs::read(&path).unwrap_or_else(|error| panic!("{}: {error}", path.display()));
    serde_json::from_slice(&raw).unwrap_or_else(|error| panic!("{}: {error}", path.display()))
}

/// Number of prompt tokens in the tiny reference.
pub fn seq_len(doc: &Value) -> usize {
    doc["input_ids"][0].as_array().expect("input_ids row").len()
}

/// `passes[index]` of the tiny reference.
pub fn tiny_pass(doc: &Value, index: usize) -> &Value {
    let passes = doc["passes"].as_array().expect("passes array");
    passes
        .get(index)
        .unwrap_or_else(|| panic!("no pass {index} in the tiny reference"))
}

/// Copy a JSON array of numbers into `out`, row-major, panicking on any other
/// leaf so a malformed fixture fails loudly instead of reading as zeros.
pub fn flatten_f32(value: &Value, out: &mut Vec<f32>) {
    match value {
        Value::Array(items) => items.iter().for_each(|item| flatten_f32(item, out)),
        Value::Number(number) => {
            let number = number
                .as_f64()
                .unwrap_or_else(|| panic!("non-finite JSON number {number}"));
            out.push(number as f32);
        }
        other => panic!("unexpected JSON leaf {other}"),
    }
}

/// A JSON tensor as flat `f32` values.
pub fn json_values(value: &Value) -> Vec<f32> {
    let mut values = Vec::new();
    flatten_f32(value, &mut values);
    values
}

fn mechanism_entries<'a>(pass: &'a Value, name: &str) -> Vec<&'a Value> {
    pass["mechanisms"]
        .as_array()
        .expect("mechanisms array")
        .iter()
        .filter(|entry| entry["name"] == name)
        .collect()
}

/// The one mechanism entry called `name`.
pub fn mechanism<'a>(pass: &'a Value, name: &str) -> &'a Value {
    let entries = mechanism_entries(pass, name);
    assert_eq!(
        entries.len(),
        1,
        "expected one mechanism entry {name}, found {}",
        entries.len()
    );
    entries[0]
}

/// Mechanism entry `name` with the given query index. Full layers capture
/// three block-residual outputs; every other mechanism has a single entry.
pub fn mechanism_query<'a>(pass: &'a Value, name: &str, query: usize) -> &'a Value {
    let entries: Vec<&Value> = mechanism_entries(pass, name)
        .into_iter()
        .filter(|entry| entry["query"].as_u64() == Some(query as u64))
        .collect();
    assert_eq!(
        entries.len(),
        1,
        "expected one mechanism entry {name} query {query}, found {}",
        entries.len()
    );
    entries[0]
}

/// Flat output values of the one mechanism entry called `name`.
pub fn mechanism_values(pass: &Value, name: &str) -> Vec<f32> {
    json_values(&mechanism(pass, name)["output"])
}

/// Flat output values of mechanism entry `name` at `query`.
pub fn mechanism_query_values(pass: &Value, name: &str, query: usize) -> Vec<f32> {
    json_values(&mechanism_query(pass, name, query)["output"])
}

/// `routers[index]`: one router capture per executed step.
pub fn router(pass: &Value, index: usize) -> &Value {
    pass["routers"]
        .as_array()
        .expect("routers array")
        .get(index)
        .unwrap_or_else(|| panic!("no router {index} in the tiny reference"))
}

/// The input recorded for executed step `step` (one layer call).
pub fn step_input(pass: &Value, step: usize) -> Vec<f32> {
    let steps = pass["steps"].as_array().expect("steps array");
    let entry = steps
        .get(step)
        .unwrap_or_else(|| panic!("no step {step} in the tiny reference"));
    json_values(&entry["input"])
}

/// A dense tensor decoded to f32, for gates that contract weights themselves.
///
/// The runtime path reads `Weight` views over the mapping; a mechanism gate
/// needs plain values to feed the shared ops, so this is the test-side
/// reference view. It is not used by the engine.
pub struct DenseTensor {
    pub shape: Vec<usize>,
    pub values: Vec<f32>,
}

impl DenseTensor {
    /// Decode `name` from the shared loader's model view.
    pub fn load(model: &ModelFile, name: &str) -> Self {
        let entry = model
            .tensor(name)
            .unwrap_or_else(|| panic!("missing tensor {name}"));
        Self {
            shape: entry.shape.clone(),
            values: model
                .read_f32(name)
                .unwrap_or_else(|err| panic!("{name}: {err}")),
        }
    }

    /// Row and column count for a rank-2 matrix; a rank-1 tensor is one row.
    pub fn rows_cols(&self) -> (usize, usize) {
        match self.shape.as_slice() {
            [cols] => (1, *cols),
            [rows, cols] => (*rows, *cols),
            other => panic!("expected a rank-1 or rank-2 tensor, got {other:?}"),
        }
    }

    /// `out[r] = sum_c self[r, c] * x[c]`.
    pub fn matvec(&self, x: &[f32], out: &mut [f32]) {
        let (rows, cols) = self.rows_cols();
        assert_eq!(x.len(), cols, "matvec input width");
        assert_eq!(out.len(), rows, "matvec output width");
        for (row, slot) in out.iter_mut().enumerate() {
            *slot = self.values[row * cols..(row + 1) * cols]
                .iter()
                .zip(x)
                .map(|(weight, value)| weight * value)
                .sum();
        }
    }

    /// Project a flat `[seq, cols]` input through the tensor, returning
    /// `[seq, rows]` row-major.
    pub fn project_seq(&self, input: &[f32], seq: usize) -> Vec<f32> {
        let (rows, cols) = self.rows_cols();
        assert_eq!(input.len(), seq * cols);
        let mut out = vec![0.0f32; seq * rows];
        for position in 0..seq {
            self.matvec(
                &input[position * cols..(position + 1) * cols],
                &mut out[position * rows..(position + 1) * rows],
            );
        }
        out
    }
}

/// The pre-norm attention input for layer `layer`.
///
/// Layer 0 has no attention query, so its input is the step input. For every
/// later layer the block residual runs first and the captured
/// `attention_input` query 0 is the tensor the six attention consumers read;
/// `steps[layer].input` is the residual before that block.
pub fn attention_input(pass: &Value, layer: usize) -> Vec<f32> {
    if layer == 0 {
        return step_input(pass, 0);
    }
    mechanism_query_values(pass, &format!("model.layers.{layer}.attention_input"), 0)
}
