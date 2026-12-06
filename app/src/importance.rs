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
//! `probe --calibration-out` keeps the captured rows themselves, `[rows,
//! cols]` per weight, for `quantize --calibration`: the nq4 and tq encoders
//! then use error feedback against the rows' full second moment rather than
//! only its diagonal (see [`mcf::HessianFactor`]).

use std::collections::{BTreeMap, HashMap};
use std::path::Path;
use std::sync::Arc;

use mcf::{HessianFactor, SafetensorsFile};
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
    let mut header = Map::new();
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

/// Writes each matrix's captured activation rows, `[rows, cols]` per weight
/// name, for `quantize --calibration`.
pub(crate) fn write_calibration(
    path: &Path,
    rows: &BTreeMap<String, (usize, usize, Vec<f32>)>,
) -> Result<(), Error> {
    write_tensors(
        path,
        rows.iter()
            .map(|(name, (r, c, values))| (name.as_str(), vec![*r, *c], values.as_slice())),
    )
}

/// Factors already built, newest last. Matrices that read the same input
/// (attention q/k/v, MLP gate/up) carry identical rows and share a factor;
/// they sit close together in tensor order, so a short window catches them
/// without keeping every layer's factors alive.
const FACTOR_CACHE: usize = 4;

/// A calibration file from `probe --calibration-out`, read one matrix at a
/// time as the encoders need it.
pub(crate) struct Calibration {
    file: SafetensorsFile,
    path: std::path::PathBuf,
    cache: Vec<(u64, Arc<HessianFactor>)>,
}

impl Calibration {
    pub(crate) fn open(path: &Path) -> Result<Self, Error> {
        let file = SafetensorsFile::open(path)?;
        for (name, info) in &file.tensors {
            if info.dtype != "F32" || info.shape.len() != 2 {
                return Err(format!(
                    "calibration {}: {name} is {} {:?}, want 2-D F32 rows",
                    path.display(),
                    info.dtype,
                    info.shape
                )
                .into());
            }
        }
        Ok(Self {
            file,
            path: path.to_path_buf(),
            cache: Vec::new(),
        })
    }

    /// The factor for `name`, or `None` when the file has no rows for it.
    pub(crate) fn factor(
        &mut self,
        name: &str,
        cols: usize,
    ) -> Result<Option<Arc<HessianFactor>>, Error> {
        let Some(info) = self.file.tensors.get(name) else {
            return Ok(None);
        };
        let (rows, width) = (
            usize::try_from(info.shape[0])?,
            usize::try_from(info.shape[1])?,
        );
        if width != cols {
            return Err(format!(
                "calibration {}: {name} rows are {width} wide, the tensor {cols}",
                self.path.display()
            )
            .into());
        }
        let mut bytes = vec![0u8; usize::try_from(info.size())?];
        self.file.read_at(info.start, &mut bytes)?;
        let mut hasher = std::hash::DefaultHasher::new();
        std::hash::Hash::hash(&bytes, &mut hasher);
        let key = std::hash::Hasher::finish(&hasher);
        if let Some((_, factor)) = self.cache.iter().find(|(k, _)| *k == key) {
            return Ok(Some(Arc::clone(factor)));
        }
        let values: Vec<f32> = bytes
            .as_chunks::<4>()
            .0
            .iter()
            .map(|b| f32::from_le_bytes(*b))
            .collect();
        if values.iter().any(|v| !v.is_finite()) {
            return Err(format!(
                "calibration {}: {name} has a non-finite entry",
                self.path.display()
            )
            .into());
        }
        let factor = Arc::new(
            HessianFactor::from_activations(&values, rows, cols)
                .map_err(|err| format!("calibration {}: {name}: {err}", self.path.display()))?,
        );
        if self.cache.len() == FACTOR_CACHE {
            self.cache.remove(0);
        }
        self.cache.push((key, Arc::clone(&factor)));
        Ok(Some(factor))
    }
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
