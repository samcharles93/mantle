//! Per-column importance for the activation-aware encoders.
//!
//! A weight's share of a layer's output error is its own error times the
//! activation it multiplies, so an encoder that knows each input channel's
//! typical energy can keep the error off the channels that carry most of it.
//! `probe --importance-out` records, for every matrix it reaches, each input
//! column's mean square over the captured activation rows; `quantize
//! --importance` hands those vectors to the nq4 and tq encoders.
//!
//! The file is safetensors: one F32 tensor of shape `[cols]` per weight
//! name, so any tool that reads safetensors can inspect it.
//!
//! `probe --calibration-out` keeps each input's full second moment
//! `mean(x x^T)` over every token, for `quantize --calibration`: the nq4 and
//! tq encoders then use error feedback against it rather than weighting by
//! its diagonal alone (see [`mcf::HessianFactor`]).

use std::collections::{BTreeMap, HashMap};
use std::path::Path;
use std::sync::{Arc, OnceLock};

use mcf::{HessianFactor, SafetensorsFile};
use rayon::prelude::*;
use serde_json::{Map, Value, json};

type Error = Box<dyn std::error::Error + Send + Sync>;

/// Floor, relative to a vector's mean, under every column's weight once read.
/// A channel that stayed quiet on the calibration text still counts a little,
/// so text that does use it does not meet an arbitrary code there.
const FLOOR: f32 = 1e-3;

/// Each column's mean square over `rows` activation rows of width `cols`.
pub(crate) fn column_mean_squares(values: &[f32], rows: usize, cols: usize) -> Vec<f32> {
    let mut out = vec![0f64; cols];
    for row in values.chunks_exact(cols).take(rows) {
        for (slot, &v) in out.iter_mut().zip(row) {
            *slot += f64::from(v) * f64::from(v);
        }
    }
    let n = rows.max(1) as f64;
    out.into_iter().map(|s| (s / n) as f32).collect()
}

/// Writes the vectors as a safetensors file, names in sorted order.
pub(crate) fn write(path: &Path, vectors: &BTreeMap<String, Vec<f32>>) -> Result<(), Error> {
    write_tensors(
        path,
        vectors
            .iter()
            .map(|(name, values)| (name.as_str(), vec![values.len()], values.as_slice())),
    )
}

/// Writes `(name, shape, values)` entries as F32 safetensors, in the order
/// given.
fn write_tensors<'a>(
    path: &Path,
    entries: impl Iterator<Item = (&'a str, Vec<usize>, &'a [f32])>,
) -> Result<(), Error> {
    write_tensors_with(path, entries, Map::new())
}

/// [`write_tensors`] with a `__metadata__` string map, left out when empty.
fn write_tensors_with<'a>(
    path: &Path,
    entries: impl Iterator<Item = (&'a str, Vec<usize>, &'a [f32])>,
    metadata: Map<String, Value>,
) -> Result<(), Error> {
    let mut header = Map::new();
    if !metadata.is_empty() {
        header.insert("__metadata__".to_string(), Value::Object(metadata));
    }
    let mut data: Vec<u8> = Vec::new();
    for (name, shape, values) in entries {
        let start = data.len();
        for v in values {
            data.extend_from_slice(&v.to_le_bytes());
        }
        header.insert(
            name.to_string(),
            json!({"dtype": "F32", "shape": shape, "data_offsets": [start, data.len()]}),
        );
    }
    let mut header = serde_json::to_vec(&Value::Object(header))?;
    // Safetensors pads the header with spaces so the data starts 8-aligned.
    header.resize(header.len().next_multiple_of(8), b' ');
    let mut out = Vec::with_capacity(8 + header.len() + data.len());
    out.extend_from_slice(&(header.len() as u64).to_le_bytes());
    out.extend_from_slice(&header);
    out.extend_from_slice(&data);
    if let Some(parent) = path.parent().filter(|p| !p.as_os_str().is_empty()) {
        std::fs::create_dir_all(parent)?;
    }
    std::fs::write(path, out)?;
    Ok(())
}

/// Scales a vector to mean one and floors it at [`FLOOR`], the form the
/// encoders take. `None` when it carries no energy at all.
pub(crate) fn normalised(values: &[f32]) -> Option<Vec<f32>> {
    let mean = values.iter().map(|&v| f64::from(v)).sum::<f64>() / values.len().max(1) as f64;
    if !(mean > 0.0 && mean.is_finite()) {
        return None;
    }
    Some(
        values
            .iter()
            .map(|&v| ((f64::from(v) / mean) as f32).max(FLOOR))
            .collect(),
    )
}

/// Reads an importance file. Every vector is scaled to mean one and floored
/// at [`FLOOR`]; a negative or non-finite entry, or a vector with no energy
/// at all, is refused rather than guessed at.
pub(crate) fn read(path: &Path) -> Result<HashMap<String, Vec<f32>>, Error> {
    let file = SafetensorsFile::open(path)?;
    let mut out = HashMap::with_capacity(file.tensors.len());
    for (name, info) in &file.tensors {
        if info.dtype != "F32" || info.shape.len() != 1 {
            return Err(format!(
                "importance {}: {name} is {} {:?}, want a 1-D F32 vector",
                path.display(),
                info.dtype,
                info.shape
            )
            .into());
        }
        let mut bytes = vec![0u8; usize::try_from(info.size())?];
        file.read_at(info.start, &mut bytes)?;
        let values: Vec<f32> = bytes
            .as_chunks::<4>()
            .0
            .iter()
            .map(|b| f32::from_le_bytes(*b))
            .collect();
        if values.iter().any(|v| !v.is_finite() || *v < 0.0) {
            return Err(format!(
                "importance {}: {name} has a negative or non-finite entry",
                path.display()
            )
            .into());
        }
        let values = normalised(&values)
            .ok_or_else(|| format!("importance {}: {name} is all zeros", path.display()))?;
        out.insert(name.clone(), values);
    }
    Ok(out)
}

/// Metadata key prefix naming the tensor whose `H` another tensor shares.
const ALIAS: &str = "alias:";

/// Writes each matrix's input second moment `mean(x x^T)` for `quantize
/// --calibration`. Tensors that read one input share its `H`: it is stored
/// once, under the first of their names, and the others point at it from the
/// header's metadata, so a reader that knows nothing of Mantle still sees
/// plain F32 tensors.
pub(crate) fn write_calibration(
    path: &Path,
    moments: &BTreeMap<String, Arc<mantle_engine::taps::CapturedMoments>>,
) -> Result<(), Error> {
    let mut stored: Vec<(&str, &Arc<mantle_engine::taps::CapturedMoments>)> = Vec::new();
    let mut metadata = Map::new();
    for (name, m) in moments {
        match stored.iter().find(|(_, s)| Arc::ptr_eq(s, m)) {
            Some((source, _)) => {
                metadata.insert(
                    format!("{ALIAS}{name}"),
                    Value::String((*source).to_string()),
                );
            }
            None => {
                metadata.insert(format!("rows:{name}"), Value::String(m.rows.to_string()));
                stored.push((name.as_str(), m));
            }
        }
    }
    write_tensors_with(
        path,
        stored
            .iter()
            .map(|(name, m)| (*name, vec![m.cols, m.cols], m.h.as_slice())),
        metadata,
    )
}

type FactorCell = OnceLock<Result<Arc<HessianFactor>, String>>;

#[derive(Default)]
struct Factors {
    original: FactorCell,
    fwht64: FactorCell,
}

/// A calibration file from `probe --calibration-out`, with the damping and
/// column order its factors are built with.
pub(crate) struct Calibration {
    file: SafetensorsFile,
    path: std::path::PathBuf,
    damp: f64,
    act_order: bool,
    // Aliases share one initialization per stored input and basis.
    factors: HashMap<String, Factors>,
}

impl Calibration {
    pub(crate) fn open(path: &Path, damp: f64, act_order: bool) -> Result<Self, Error> {
        let file = SafetensorsFile::open(path)?;
        for (name, info) in &file.tensors {
            if info.dtype != "F32" || info.shape.len() != 2 || info.shape[0] != info.shape[1] {
                return Err(format!(
                    "calibration {}: {name} is {} {:?}, want a square F32 matrix",
                    path.display(),
                    info.dtype,
                    info.shape
                )
                .into());
            }
        }
        for (key, source) in &file.metadata {
            if key.starts_with(ALIAS) && !file.tensors.contains_key(source) {
                return Err(format!(
                    "calibration {}: {key} points at {source}, which is not stored",
                    path.display()
                )
                .into());
            }
        }
        let factors = file
            .tensors
            .keys()
            .map(|name| (name.clone(), Factors::default()))
            .collect();
        Ok(Self {
            file,
            path: path.to_path_buf(),
            damp,
            act_order,
            factors,
        })
    }

    /// The stored tensor holding `name`'s `H`.
    fn source<'a>(&'a self, name: &'a str) -> Option<&'a str> {
        if self.file.tensors.contains_key(name) {
            return Some(name);
        }
        self.file
            .metadata
            .get(&format!("{ALIAS}{name}"))
            .map(String::as_str)
    }

    fn read_hessian(&self, source: &str) -> Result<(Vec<f32>, usize), Error> {
        let info = &self.file.tensors[source];
        let cols = usize::try_from(info.shape[0])?;
        let mut bytes = vec![0u8; usize::try_from(info.size())?];
        self.file.read_at(info.start, &mut bytes)?;
        let h: Vec<f32> = bytes
            .as_chunks::<4>()
            .0
            .iter()
            .map(|b| f32::from_le_bytes(*b))
            .collect();
        Ok((h, cols))
    }

    fn build(&self, source: &str) -> Result<HessianFactor, Error> {
        let (h, cols) = self.read_hessian(source)?;
        HessianFactor::from_hessian(&h, cols, self.damp, self.act_order)
            .map_err(|err| format!("calibration {}: {source}: {err}", self.path.display()).into())
    }

    fn build_fwht64(&self, source: &str) -> Result<HessianFactor, Error> {
        let (h, cols) = self.read_hessian(source)?;
        let h_rht = mcf::transform_hessian_fwht64(&h, cols)
            .map_err(|err| format!("calibration {}: {source}: {err}", self.path.display()))?;
        drop(h);
        // Block-64 RHT cannot permute columns across 64-blocks, so `act_order` is off.
        HessianFactor::from_hessian(&h_rht, cols, self.damp, false)
            .map_err(|err| format!("calibration {}: {source}: {err}", self.path.display()).into())
    }

    /// The factor for `name`, or `None` when the file has nothing for it.
    pub(crate) fn factor(
        &self,
        name: &str,
        cols: usize,
    ) -> Result<Option<Arc<HessianFactor>>, Error> {
        self.factor_cached(name, cols, |f| &f.original, |source| self.build(source))
    }

    /// The block-64 RHT-transformed factor for `name` (used by `tc2`/`tc3`),
    /// or `None` when the file has nothing for it or `cols % 64 != 0`.
    pub(crate) fn factor_fwht64(
        &self,
        name: &str,
        cols: usize,
    ) -> Result<Option<Arc<HessianFactor>>, Error> {
        if !cols.is_multiple_of(mcf::TC_BLOCK_SIZE) {
            return Ok(None);
        }
        self.factor_cached(
            name,
            cols,
            |f| &f.fwht64,
            |source| self.build_fwht64(source),
        )
    }

    fn factor_cached(
        &self,
        name: &str,
        cols: usize,
        cell: impl FnOnce(&Factors) -> &FactorCell,
        build: impl FnOnce(&str) -> Result<HessianFactor, Error>,
    ) -> Result<Option<Arc<HessianFactor>>, Error> {
        let Some(source) = self.source(name) else {
            return Ok(None);
        };
        let width = self.file.tensors[source].shape[0];
        if usize::try_from(width)? != cols {
            return Err(format!(
                "calibration {}: {name} has a {width}-wide H, the tensor {cols} columns",
                self.path.display()
            )
            .into());
        }
        cell(&self.factors[source])
            .get_or_init(|| build(source).map(Arc::new).map_err(|e| e.to_string()))
            .as_ref()
            .map(|factor| Some(Arc::clone(factor)))
            .map_err(|err| err.clone().into())
    }
}

// Factorization itself uses Rayon. Keep aliases in one outer job so a
// worker stealing more work during a build cannot wait on its own OnceLock.
// Different inputs still run concurrently and results stay in tensor order.
pub(crate) fn map_by_source<T: Sync, R: Send>(
    tensors: &[(String, T)],
    calibration: Option<&Calibration>,
    apply: impl Fn(usize, &str, &T) -> R + Sync,
) -> Vec<R> {
    let Some(cal) = calibration else {
        return tensors
            .par_iter()
            .enumerate()
            .map(|(i, (name, info))| apply(i, name, info))
            .collect();
    };
    let mut results: Vec<Option<R>> = (0..tensors.len()).map(|_| None).collect();
    let mut groups = BTreeMap::<&str, Vec<_>>::new();
    for (i, ((name, info), slot)) in tensors.iter().zip(&mut results).enumerate() {
        groups
            .entry(cal.source(name).unwrap_or(name))
            .or_default()
            .push((i, name, info, slot));
    }
    groups.into_par_iter().for_each(|(_, group)| {
        for (i, name, info, slot) in group {
            *slot = Some(apply(i, name, info));
        }
    });
    results.into_iter().map(Option::unwrap).collect()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn mean_squares_per_column() {
        let values = [1.0, -2.0, 3.0, 0.0, 1.0, 1.0];
        assert_eq!(column_mean_squares(&values, 2, 3), vec![0.5, 2.5, 5.0]);
    }

    #[test]
    fn a_written_file_reads_back_normalised_and_floored() {
        let dir = std::env::temp_dir().join(format!("mantle-imp-{}", std::process::id()));
        let path = dir.join("imp.safetensors");
        let mut vectors = BTreeMap::new();
        vectors.insert("b.weight".to_string(), vec![0.0, 2.0, 4.0, 2.0]);
        vectors.insert("a.weight".to_string(), vec![5.0; 3]);
        write(&path, &vectors).unwrap();
        // A safetensors reader that knows nothing of Mantle sees F32 vectors.
        let raw = SafetensorsFile::open(&path).unwrap();
        assert_eq!(raw.tensors["b.weight"].shape, vec![4]);
        let read = read(&path).unwrap();
        assert_eq!(read["a.weight"], vec![1.0; 3]);
        assert_eq!(read["b.weight"], vec![FLOOR, 1.0, 2.0, 1.0]);

        let mut bad = BTreeMap::new();
        bad.insert("z".to_string(), vec![0.0; 4]);
        write(&path, &bad).unwrap();
        assert!(
            super::read(&path).is_err(),
            "an all-zero vector must be refused"
        );
        bad.insert("z".to_string(), vec![1.0, f32::NAN]);
        write(&path, &bad).unwrap();
        assert!(super::read(&path).is_err(), "a NaN must be refused");
        let _ = std::fs::remove_dir_all(&dir);
    }
}
