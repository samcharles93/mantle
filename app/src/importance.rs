//! Per-column importance for the activation-aware encoders.
//!
//! A weight's share of a layer's output error is its own error times the
//! activation it multiplies, so an encoder that knows each input channel's
//! typical energy can keep the error off the channels that carry most of it.
//! `probe --importance-out` records, for every matrix it reaches, each input
//! column's mean square over the captured activation rows; `quantize
//! --importance` hands those vectors to the nq4, tq and tc encoders.
//!
//! The file is safetensors: F32 tensors of shape `[cols]` or `[slices, cols]`
//! for 2-D weights and rank-3 stacked experts, so any tool that reads
//! safetensors can inspect it.
//!
//! `probe --calibration-out` keeps each input's full second moment
//! `mean(x x^T)` over every token, for `quantize --calibration`: the nq4, tq
//! and tc encoders then use error feedback against it rather than weighting by
//! its diagonal alone (see [`mcf::HessianFactor`]). Stacked entries are 2-D
//! `[cols, cols]` or 3-D `[slices, cols, cols]`.

use std::collections::{BTreeMap, HashMap};
use std::io::Write;
use std::path::{Path, PathBuf};
use std::sync::{Arc, Mutex};

use mantle_engine::taps::{Captured, CapturedMoments, CapturedStacked, SpooledMoments};
use mcf::{HessianFactor, SafetensorsFile};
use rayon::prelude::*;
use serde_json::{Map, Value, json};

type Error = Box<dyn std::error::Error + Send + Sync>;

/// A per-column importance entry: one vector `[cols]` or one vector per
/// expert slice `[slices, cols]`.
#[derive(Clone, Debug)]
pub(crate) struct ImportanceTensor {
    pub(crate) slices: usize,
    pub(crate) cols: usize,
    pub(crate) values: Vec<f32>,
}

impl ImportanceTensor {
    pub(crate) fn single(values: Vec<f32>) -> Self {
        let cols = values.len();
        Self {
            slices: 1,
            cols,
            values,
        }
    }

    pub(crate) fn slice(&self, index: usize) -> Option<&[f32]> {
        if index >= self.slices || self.cols == 0 {
            return None;
        }
        self.values.get(index * self.cols..(index + 1) * self.cols)
    }

    pub(crate) fn shape(&self) -> Vec<usize> {
        if self.slices == 1 {
            vec![self.cols]
        } else {
            vec![self.slices, self.cols]
        }
    }
}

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

/// Writes 1-D or 2-D importance tensors as a safetensors file, names in sorted order.
pub(crate) fn write_map(
    path: &Path,
    tensors: &BTreeMap<String, ImportanceTensor>,
) -> Result<(), Error> {
    write_tensors_with(
        path,
        tensors
            .iter()
            .map(|(name, t)| (name.as_str(), t.shape(), t.values.as_slice())),
        Map::new(),
    )
}

pub(crate) fn write_tensors_with<'a>(
    path: &Path,
    entries: impl Iterator<Item = (&'a str, Vec<usize>, &'a [f32])>,
    metadata: Map<String, Value>,
) -> Result<(), Error> {
    let entries: Vec<_> = entries
        .map(|(name, shape, values)| CalibEntry {
            name,
            shape,
            data: CalibData::Slice(values),
        })
        .collect();
    write_calibration_entries(path, &entries, metadata)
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

pub(crate) fn read_f32(
    file: &SafetensorsFile,
    info: &mcf::SafetensorsTensorInfo,
) -> Result<Vec<f32>, Error> {
    if !info.size().is_multiple_of(4) {
        return Err("invalid F32 tensor byte count".into());
    }
    let mut bytes = vec![0u8; usize::try_from(info.size())?];
    file.read_at(info.start, &mut bytes)?;
    Ok(bytes
        .as_chunks::<4>()
        .0
        .iter()
        .map(|b| f32::from_le_bytes(*b))
        .collect())
}

/// Reads an importance file. Every vector (or slice of a 2-D `[slices,
/// cols]` entry) is scaled to mean one and floored at [`FLOOR`]; a negative
/// or non-finite entry, or a vector with no energy at all, is refused rather
/// than guessed at.
pub(crate) fn read(path: &Path) -> Result<HashMap<String, ImportanceTensor>, Error> {
    let file = SafetensorsFile::open(path)?;
    let mut out = HashMap::with_capacity(file.tensors.len());
    for (name, info) in &file.tensors {
        if info.dtype != "F32" || !(info.shape.len() == 1 || info.shape.len() == 2) {
            return Err(format!(
                "importance {}: {name} is {} {:?}, want a 1-D or 2-D F32 vector",
                path.display(),
                info.dtype,
                info.shape
            )
            .into());
        }
        let (slices, cols) = if info.shape.len() == 1 {
            (1usize, usize::try_from(info.shape[0])?)
        } else {
            (
                usize::try_from(info.shape[0])?,
                usize::try_from(info.shape[1])?,
            )
        };
        if slices == 0 || cols == 0 {
            return Err(format!(
                "importance {}: {name} has a zero dimension {:?}",
                path.display(),
                info.shape
            )
            .into());
        }
        let values = read_f32(&file, info)?;
        let expected = slices
            .checked_mul(cols)
            .ok_or_else(|| format!("importance {}: {name} shape is too large", path.display()))?;
        if values.len() != expected {
            return Err(format!(
                "importance {}: {name} has {} values for {:?}",
                path.display(),
                values.len(),
                info.shape
            )
            .into());
        }
        if values.iter().any(|v| !v.is_finite() || *v < 0.0) {
            return Err(format!(
                "importance {}: {name} has a negative or non-finite entry",
                path.display()
            )
            .into());
        }
        let mut normalised_values = Vec::with_capacity(values.len());
        for slice in values.chunks_exact(cols) {
            let norm = normalised(slice)
                .ok_or_else(|| format!("importance {}: {name} is all zeros", path.display()))?;
            normalised_values.extend_from_slice(&norm);
        }
        out.insert(
            name.clone(),
            ImportanceTensor {
                slices,
                cols,
                values: normalised_values,
            },
        );
    }
    Ok(out)
}

/// Metadata key prefix naming the tensor whose `H` another tensor shares.
const ALIAS: &str = "alias:";

enum CalibData<'a> {
    Slice(&'a [f32]),
    Spooled(&'a SpooledMoments),
    Stacked(&'a CapturedStacked),
}

struct CalibEntry<'a> {
    name: &'a str,
    shape: Vec<usize>,
    data: CalibData<'a>,
}

fn write_f32_le(writer: &mut impl std::io::Write, values: &[f32]) -> std::io::Result<()> {
    let mut buf = Vec::with_capacity(4096 * 4);
    for chunk in values.chunks(4096) {
        buf.clear();
        for value in chunk {
            buf.extend_from_slice(&value.to_le_bytes());
        }
        writer.write_all(&buf)?;
    }
    Ok(())
}

fn write_calibration_entries(
    path: &Path,
    entries: &[CalibEntry<'_>],
    metadata: Map<String, Value>,
) -> Result<(), Error> {
    let mut header = Map::new();
    if !metadata.is_empty() {
        header.insert("__metadata__".to_string(), Value::Object(metadata));
    }
    let mut offset = 0usize;
    for entry in entries {
        let elements: usize = entry
            .shape
            .iter()
            .try_fold(1usize, |acc, &dim| acc.checked_mul(dim))
            .ok_or("calibration tensor too large")?;
        let bytes = elements
            .checked_mul(4)
            .ok_or("calibration tensor too large")?;
        let end = offset
            .checked_add(bytes)
            .ok_or("calibration offset overflow")?;
        if let CalibData::Slice(values) = &entry.data
            && values.len() != elements
        {
            return Err(format!("{}: tensor length doesn't match shape", entry.name).into());
        }
        header.insert(
            entry.name.to_string(),
            json!({
                "dtype": "F32",
                "shape": entry.shape,
                "data_offsets": [offset, end],
            }),
        );
        offset = end;
    }
    let mut header = serde_json::to_vec(&Value::Object(header))?;
    header.resize(header.len().next_multiple_of(8), b' ');
    if let Some(parent) = path.parent().filter(|p| !p.as_os_str().is_empty()) {
        std::fs::create_dir_all(parent)?;
    }
    let (stage, file) = crate::staged::StagedOutput::create(path)?;
    let mut out = std::io::BufWriter::new(file);
    out.write_all(&(header.len() as u64).to_le_bytes())?;
    out.write_all(&header)?;
    let mut zeros: Vec<f32> = Vec::new();
    for entry in entries {
        match &entry.data {
            CalibData::Slice(values) => write_f32_le(&mut out, values)?,
            CalibData::Spooled(spooled) => {
                let dense = spooled.to_hessian()?;
                write_f32_le(&mut out, &dense)?;
            }
            CalibData::Stacked(capture) => {
                let cols = capture.cols;
                let elements = cols
                    .checked_mul(cols)
                    .ok_or("calibration tensor too large")?;
                for expert in 0..capture.experts {
                    if let Some(dense) = capture.per_expert_moment(expert) {
                        write_f32_le(&mut out, &dense)?;
                    } else {
                        if zeros.len() != elements {
                            zeros = vec![0.0; elements];
                        }
                        write_f32_le(&mut out, &zeros)?;
                    }
                }
            }
        }
    }
    out.flush()?;
    drop(out);
    stage.commit()?;
    Ok(())
}

/// Writes each matrix's input second moment `mean(x x^T)` for `quantize
/// --calibration`. Tensors that read one input share its `H`: it is stored
/// once, under the first of their names, and the others point at it from the
/// header's metadata, so a reader that knows nothing of Mantle still sees
/// plain F32 tensors.
#[cfg(test)]
pub(crate) fn write_calibration(
    path: &Path,
    moments: &BTreeMap<String, Arc<mantle_engine::taps::CapturedMoments>>,
) -> Result<(), Error> {
    write_calibration_with_spooled(path, moments, &BTreeMap::new(), &BTreeMap::new())
}

/// `write_calibration` plus optional disk-spooled dense activations and rank-3
/// stacked capture entries. Spooled dense Hessians are folded and streamed one
/// tensor at a time so peak RAM stays bounded to a single `cols x cols` matrix.
pub(crate) fn write_calibration_with_spooled<'a>(
    path: &Path,
    moments: &'a BTreeMap<String, Arc<CapturedMoments>>,
    spooled: &'a BTreeMap<String, Arc<SpooledMoments>>,
    stacked: &'a BTreeMap<String, &'a CapturedStacked>,
) -> Result<(), Error> {
    let mut stored_mem: Vec<(&str, &Arc<CapturedMoments>)> = Vec::new();
    let mut stored_spool: Vec<(&str, &Arc<SpooledMoments>)> = Vec::new();
    let mut metadata = Map::new();
    let mut entries: Vec<CalibEntry<'a>> = Vec::new();
    for (name, m) in moments {
        match stored_mem.iter().find(|(_, s)| Arc::ptr_eq(s, m)) {
            Some((source, _)) => {
                metadata.insert(
                    format!("{ALIAS}{name}"),
                    Value::String((*source).to_string()),
                );
            }
            None => {
                metadata.insert(format!("rows:{name}"), Value::String(m.rows.to_string()));
                stored_mem.push((name.as_str(), m));
                entries.push(CalibEntry {
                    name: name.as_str(),
                    shape: vec![m.cols, m.cols],
                    data: CalibData::Slice(m.h.as_slice()),
                });
            }
        }
    }
    for (name, s) in spooled {
        if moments.contains_key(name) {
            continue;
        }
        match stored_spool.iter().find(|(_, prev)| Arc::ptr_eq(prev, s)) {
            Some((source, _)) => {
                metadata.insert(
                    format!("{ALIAS}{name}"),
                    Value::String((*source).to_string()),
                );
            }
            None => {
                metadata.insert(format!("rows:{name}"), Value::String(s.rows.to_string()));
                stored_spool.push((name.as_str(), s));
                entries.push(CalibEntry {
                    name: name.as_str(),
                    shape: vec![s.cols, s.cols],
                    data: CalibData::Spooled(s.as_ref()),
                });
            }
        }
    }
    for (name, capture) in stacked {
        let entry = match capture.moment_mode {
            mantle_engine::taps::StackedMomentMode::PooledHessian => {
                capture.pooled_h.as_deref().map(|h| CalibEntry {
                    name: name.as_str(),
                    shape: vec![capture.cols, capture.cols],
                    data: CalibData::Slice(h),
                })
            }
            mantle_engine::taps::StackedMomentMode::PerExpertHessian => Some(CalibEntry {
                name: name.as_str(),
                shape: vec![capture.experts, capture.cols, capture.cols],
                data: CalibData::Stacked(capture),
            }),
            _ => None,
        };
        if let Some(entry) = entry {
            entries.push(entry);
        }
    }
    entries.sort_by(|a, b| a.name.cmp(b.name));
    write_calibration_entries(path, &entries, metadata)
}

/// Maximum bytes of shared `HessianFactor` matrices retained in [`FactorCache`].
/// Medium inputs like `gate_proj`/`up_proj` (`cols = 6656`, ~177 MiB) stay hot
/// across aliases in the same layer, while wide inputs (`cols = 19968`, ~1.6 GiB)
/// are built on demand and freed immediately when the tensor finishes.
const FACTOR_CACHE_MAX_BYTES: usize = 512 << 20;

/// Width above which `map_by_source` serialises outer groups so parallel Rayon
/// workers do not hold multiple `cols x cols` Cholesky buffers at once (each
/// factorisation already uses Rayon internally).
const PARALLEL_GROUP_MAX_COLS: usize = 2048;

struct CachedFactor {
    key: (String, bool),
    factor: Arc<HessianFactor>,
    bytes: usize,
}

#[derive(Default)]
struct FactorCache {
    entries: Vec<CachedFactor>,
    used_bytes: usize,
}

impl FactorCache {
    fn get(&mut self, source: &str, fwht: bool) -> Option<Arc<HessianFactor>> {
        let pos = self
            .entries
            .iter()
            .position(|entry| entry.key.1 == fwht && entry.key.0 == source)?;
        let entry = self.entries.remove(pos);
        let factor = Arc::clone(&entry.factor);
        self.entries.push(entry);
        Some(factor)
    }

    fn clear(&mut self) {
        self.entries.clear();
        self.used_bytes = 0;
    }

    fn evict_source(&mut self, source: &str) {
        let mut i = 0;
        while i < self.entries.len() {
            if self.entries[i].key.0 == source {
                self.used_bytes = self.used_bytes.saturating_sub(self.entries[i].bytes);
                self.entries.remove(i);
            } else {
                i += 1;
            }
        }
    }

    fn insert(&mut self, source: &str, fwht: bool, factor: Arc<HessianFactor>, bytes: usize) {
        if bytes > FACTOR_CACHE_MAX_BYTES {
            return;
        }
        if let Some(pos) = self
            .entries
            .iter()
            .position(|entry| entry.key.1 == fwht && entry.key.0 == source)
        {
            self.used_bytes = self.used_bytes.saturating_sub(self.entries[pos].bytes);
            self.entries.remove(pos);
        }
        while !self.entries.is_empty()
            && self.used_bytes.saturating_add(bytes) > FACTOR_CACHE_MAX_BYTES
        {
            let evicted = self.entries.remove(0);
            self.used_bytes = self.used_bytes.saturating_sub(evicted.bytes);
        }
        self.used_bytes = self.used_bytes.saturating_add(bytes);
        self.entries.push(CachedFactor {
            key: (source.to_string(), fwht),
            factor,
            bytes,
        });
    }
}

enum CalibrationBackend {
    File {
        file: SafetensorsFile,
        path: PathBuf,
    },
    Captured {
        spooled: HashMap<String, Arc<SpooledMoments>>,
        in_memory: HashMap<String, Arc<CapturedMoments>>,
        aliases: HashMap<String, String>,
        stacked: HashMap<String, CapturedStacked>,
        remaining_uses: Mutex<HashMap<String, usize>>,
    },
}

/// Calibration statistics from either `probe --calibration-out` (safetensors)
/// or an in-flight spooled activation capture, with bounded-memory factor
/// caching so 30B-70B dense models calibrate inside a small RAM envelope.
pub(crate) struct Calibration {
    backend: CalibrationBackend,
    damp: f64,
    act_order: bool,
    cache: Mutex<FactorCache>,
}

impl Calibration {
    pub(crate) fn open(path: &Path, damp: f64, act_order: bool) -> Result<Self, Error> {
        let file = SafetensorsFile::open(path)?;
        for (name, info) in &file.tensors {
            let square = match info.shape.as_slice() {
                [cols, rows] => cols == rows && *cols > 0,
                [slices, cols, rows] => *slices > 0 && cols == rows && *cols > 0,
                _ => false,
            };
            let expected_bytes = info
                .shape
                .iter()
                .try_fold(1u64, |acc, &dim| {
                    u64::try_from(dim).ok().and_then(|d| acc.checked_mul(d))
                })
                .and_then(|elements| elements.checked_mul(4));
            if info.dtype != "F32" || !square || expected_bytes != Some(info.size()) {
                return Err(format!(
                    "calibration {}: {name} is {} {:?} with {} bytes, want a square F32 matrix or per-slice stack",
                    path.display(),
                    info.dtype,
                    info.shape,
                    info.size()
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
        Ok(Self {
            backend: CalibrationBackend::File {
                file,
                path: path.to_path_buf(),
            },
            damp,
            act_order,
            cache: Mutex::new(FactorCache::default()),
        })
    }

    /// Builds a streaming calibration source directly from a finished
    /// [`Captured`] session without writing an intermediate Hessian file.
    pub(crate) fn from_captured(captured: &Captured, damp: f64, act_order: bool) -> Self {
        let mut spooled: HashMap<String, Arc<SpooledMoments>> = HashMap::new();
        let mut in_memory: HashMap<String, Arc<CapturedMoments>> = HashMap::new();
        let mut aliases: HashMap<String, String> = HashMap::new();
        let mut uses: HashMap<String, usize> = HashMap::new();

        let mut stored_spool: Vec<(String, Arc<SpooledMoments>)> = Vec::new();
        for name in captured.spooled_moment_names() {
            let Some(entry) = captured.spooled_moments(name) else {
                continue;
            };
            if entry.rows == 0 || entry.cols == 0 {
                continue;
            }
            match stored_spool
                .iter()
                .find(|(_, prev)| Arc::ptr_eq(prev, entry))
            {
                Some((source, _)) => {
                    aliases.insert(name.to_string(), source.clone());
                    *uses.entry(source.clone()).or_insert(0) += 1;
                }
                None => {
                    let key = name.to_string();
                    stored_spool.push((key.clone(), Arc::clone(entry)));
                    spooled.insert(key.clone(), Arc::clone(entry));
                    *uses.entry(key).or_insert(0) += 1;
                }
            }
        }

        let mut stored_mem: Vec<(String, Arc<CapturedMoments>)> = Vec::new();
        for name in captured.names() {
            if spooled.contains_key(name) || aliases.contains_key(name) {
                continue;
            }
            let Some(entry) = captured.moments(name) else {
                continue;
            };
            if entry.rows == 0 || entry.cols == 0 {
                continue;
            }
            match stored_mem.iter().find(|(_, prev)| Arc::ptr_eq(prev, entry)) {
                Some((source, _)) => {
                    aliases.insert(name.to_string(), source.clone());
                }
                None => {
                    let key = name.to_string();
                    stored_mem.push((key.clone(), Arc::clone(entry)));
                    in_memory.insert(key, Arc::clone(entry));
                }
            }
        }

        let mut stacked: HashMap<String, CapturedStacked> = HashMap::new();
        for name in captured.stacked_names() {
            if let Some(stack) = captured.stacked(name)
                && matches!(
                    stack.moment_mode,
                    mantle_engine::taps::StackedMomentMode::PooledHessian
                        | mantle_engine::taps::StackedMomentMode::PerExpertHessian
                )
            {
                stacked.insert(name.to_string(), stack.clone());
            }
        }

        Self {
            backend: CalibrationBackend::Captured {
                spooled,
                in_memory,
                aliases,
                stacked,
                remaining_uses: Mutex::new(uses),
            },
            damp,
            act_order,
            cache: Mutex::new(FactorCache::default()),
        }
    }

    /// Marks `name` finished during sequential quantization so any spooled
    /// activation file and cached factor exclusively owned by its alias group
    /// are freed and deleted immediately.
    pub(crate) fn release_tensor(&self, name: &str) {
        let CalibrationBackend::Captured {
            spooled,
            aliases,
            remaining_uses,
            ..
        } = &self.backend
        else {
            return;
        };
        let source = aliases.get(name).map_or(name, String::as_str);
        if !spooled.contains_key(source) {
            return;
        }
        let drop_now = {
            let mut guard = remaining_uses.lock().expect("remaining_uses lock");
            match guard.get_mut(source) {
                Some(count) => {
                    *count = count.saturating_sub(1);
                    *count == 0
                }
                None => false,
            }
        };
        if drop_now {
            self.cache
                .lock()
                .expect("factor cache lock")
                .evict_source(source);
            if let Some(entry) = spooled.get(source) {
                let _ = std::fs::remove_file(&entry.path);
            }
        }
    }

    /// The stored tensor holding `name`'s `H`.
    fn source<'a>(&'a self, name: &'a str) -> Option<&'a str> {
        match &self.backend {
            CalibrationBackend::File { file, .. } => {
                if file.tensors.contains_key(name) {
                    return Some(name);
                }
                file.metadata
                    .get(&format!("{ALIAS}{name}"))
                    .map(String::as_str)
            }
            CalibrationBackend::Captured {
                spooled,
                in_memory,
                aliases,
                stacked,
                ..
            } => {
                if spooled.contains_key(name)
                    || in_memory.contains_key(name)
                    || stacked.contains_key(name)
                {
                    return Some(name);
                }
                aliases.get(name).map(String::as_str)
            }
        }
    }

    fn max_cols(&self) -> usize {
        match &self.backend {
            CalibrationBackend::File { file, .. } => file
                .tensors
                .values()
                .filter_map(|info| info.shape.last().copied())
                .filter_map(|c| usize::try_from(c).ok())
                .max()
                .unwrap_or(0),
            CalibrationBackend::Captured {
                spooled,
                in_memory,
                stacked,
                ..
            } => spooled
                .values()
                .map(|s| s.cols)
                .chain(in_memory.values().map(|m| m.cols))
                .chain(stacked.values().map(|s| s.cols))
                .max()
                .unwrap_or(0),
        }
    }

    fn read_hessian(
        file: &SafetensorsFile,
        path: &Path,
        source: &str,
    ) -> Result<(Vec<f32>, usize), Error> {
        let info = &file.tensors[source];
        if info.shape.len() != 2 {
            return Err(format!(
                "calibration {}: {source} is a per-slice stack; use factor_slice",
                path.display()
            )
            .into());
        }
        let cols = usize::try_from(info.shape[0])?;
        let mut bytes = vec![0u8; usize::try_from(info.size())?];
        file.read_at(info.start, &mut bytes)?;
        let h: Vec<f32> = bytes
            .as_chunks::<4>()
            .0
            .iter()
            .map(|b| f32::from_le_bytes(*b))
            .collect();
        Ok((h, cols))
    }

    fn read_hessian_slice(
        file: &SafetensorsFile,
        path: &Path,
        source: &str,
        slice: usize,
        cols: usize,
    ) -> Result<Vec<f32>, Error> {
        let info = &file.tensors[source];
        let [slices, rows, width] = info.shape.as_slice() else {
            return Err(format!(
                "calibration {}: {source} is not a per-slice stack",
                path.display()
            )
            .into());
        };
        if *rows as usize != cols || *width as usize != cols {
            return Err(format!(
                "calibration {}: {source} has a {rows}-wide H, the tensor {cols} columns",
                path.display()
            )
            .into());
        }
        if slice as i64 >= *slices {
            return Err(format!(
                "calibration {}: {source} has {slices} slices, expert {slice} is out of range",
                path.display()
            )
            .into());
        }
        let elements = cols
            .checked_mul(cols)
            .ok_or("calibration slice too large")?;
        let slice_bytes = elements
            .checked_mul(4)
            .and_then(|bytes| u64::try_from(bytes).ok())
            .ok_or("calibration slice too large")?;
        let offset = (slice as u64)
            .checked_mul(slice_bytes)
            .ok_or("calibration slice too large")?;
        let start = info
            .start
            .checked_add(offset)
            .ok_or("calibration slice too large")?;
        let end = start
            .checked_add(slice_bytes)
            .ok_or("calibration slice too large")?;
        if end > info.end {
            return Err(format!(
                "calibration {}: {source} slice {slice} runs past the stored tensor",
                path.display()
            )
            .into());
        }
        let len = usize::try_from(slice_bytes).map_err(|_| "calibration slice too large")?;
        let mut bytes = vec![0u8; len];
        file.read_at(start, &mut bytes)?;
        Ok(bytes
            .as_chunks::<4>()
            .0
            .iter()
            .map(|b| f32::from_le_bytes(*b))
            .collect())
    }

    fn build_from_owned_h(
        &self,
        label: &str,
        mut h: Vec<f32>,
        cols: usize,
        fwht: bool,
    ) -> Result<HessianFactor, Error> {
        if fwht {
            mcf::transform_hessian_fwht64_in_place(&mut h, cols)
                .map_err(|err| format!("{label}: {err}"))?;
            // Block-64 RHT cannot permute columns across 64-blocks, so `act_order` is off.
            HessianFactor::from_hessian_owned(h, cols, self.damp, false)
                .map_err(|err| format!("{label}: {err}").into())
        } else {
            HessianFactor::from_hessian_owned(h, cols, self.damp, self.act_order)
                .map_err(|err| format!("{label}: {err}").into())
        }
    }

    fn get_or_build_shared(
        &self,
        source: &str,
        cols: usize,
        fwht: bool,
        build: impl FnOnce() -> Result<HessianFactor, Error>,
    ) -> Result<Arc<HessianFactor>, Error> {
        let factor_bytes = cols.saturating_mul(cols).saturating_mul(4);
        if let Some(hit) = self
            .cache
            .lock()
            .expect("factor cache lock")
            .get(source, fwht)
        {
            return Ok(hit);
        }
        if factor_bytes > FACTOR_CACHE_MAX_BYTES {
            self.cache.lock().expect("factor cache lock").clear();
        }
        let factor = Arc::new(build()?);
        self.cache.lock().expect("factor cache lock").insert(
            source,
            fwht,
            Arc::clone(&factor),
            factor_bytes,
        );
        Ok(factor)
    }

    fn factor_slice_cached(
        &self,
        name: &str,
        slice: usize,
        cols: usize,
        fwht: bool,
    ) -> Result<Option<Arc<HessianFactor>>, Error> {
        let Some(source) = self.source(name) else {
            return Ok(None);
        };
        match &self.backend {
            CalibrationBackend::File { file, path } => {
                let info = &file.tensors[source];
                match info.shape.as_slice() {
                    [rows, width] => {
                        if *rows as usize != cols || *width as usize != cols {
                            return Err(format!(
                                "calibration {}: {name} has a {width}-wide H, the tensor {cols} columns",
                                path.display()
                            )
                            .into());
                        }
                        let factor = self.get_or_build_shared(source, cols, fwht, || {
                            let (h, h_cols) = Self::read_hessian(file, path, source)?;
                            let label = format!("calibration {}: {source}", path.display());
                            self.build_from_owned_h(&label, h, h_cols, fwht)
                        })?;
                        Ok(Some(factor))
                    }
                    [slices, rows, width] => {
                        if *rows as usize != cols || *width as usize != cols {
                            return Err(format!(
                                "calibration {}: {name} has a {width}-wide H, the tensor {cols} columns",
                                path.display()
                            )
                            .into());
                        }
                        if slice as i64 >= *slices {
                            return Err(format!(
                                "calibration {}: {name} has {slices} slices, expert {slice} is out of range",
                                path.display()
                            )
                            .into());
                        }
                        let h = Self::read_hessian_slice(file, path, source, slice, cols)?;
                        if !(0..cols).any(|i| h[i * cols + i] != 0.0) {
                            return Ok(None);
                        }
                        let label = format!("calibration {}: {source}", path.display());
                        let factor = self.build_from_owned_h(&label, h, cols, fwht)?;
                        Ok(Some(Arc::new(factor)))
                    }
                    _ => Err(format!(
                        "calibration {}: {name} has unsupported shape {:?}",
                        path.display(),
                        info.shape
                    )
                    .into()),
                }
            }
            CalibrationBackend::Captured {
                spooled,
                in_memory,
                stacked,
                ..
            } => {
                if let Some(entry) = spooled.get(source) {
                    if entry.cols != cols {
                        return Err(format!(
                            "calibration: {name} has a {}-wide spooled input, the tensor {cols} columns",
                            entry.cols
                        )
                        .into());
                    }
                    let factor = self.get_or_build_shared(source, cols, fwht, || {
                        entry.to_hessian_factor(self.damp, self.act_order, fwht)
                    })?;
                    return Ok(Some(factor));
                }
                if let Some(entry) = in_memory.get(source) {
                    if entry.cols != cols {
                        return Err(format!(
                            "calibration: {name} has a {}-wide H, the tensor {cols} columns",
                            entry.cols
                        )
                        .into());
                    }
                    let factor = self.get_or_build_shared(source, cols, fwht, || {
                        let label = format!("calibration: {source}");
                        self.build_from_owned_h(&label, entry.h.clone(), entry.cols, fwht)
                    })?;
                    return Ok(Some(factor));
                }
                if let Some(stack) = stacked.get(source) {
                    if stack.cols != cols {
                        return Err(format!(
                            "calibration: {name} has a {}-wide stacked H, the tensor {cols} columns",
                            stack.cols
                        )
                        .into());
                    }
                    match stack.moment_mode {
                        mantle_engine::taps::StackedMomentMode::PooledHessian => {
                            let Some(pooled) = stack.pooled_h.as_ref() else {
                                return Ok(None);
                            };
                            let factor = self.get_or_build_shared(source, cols, fwht, || {
                                let label = format!("calibration: {source}");
                                self.build_from_owned_h(&label, pooled.clone(), cols, fwht)
                            })?;
                            return Ok(Some(factor));
                        }
                        mantle_engine::taps::StackedMomentMode::PerExpertHessian => {
                            if slice >= stack.experts {
                                return Err(format!(
                                    "calibration: {source} has {} slices, expert {slice} is out of range",
                                    stack.experts
                                )
                                .into());
                            }
                            let Some(h) = stack.per_expert_moment(slice) else {
                                return Ok(None);
                            };
                            if !(0..cols).any(|i| h[i * cols + i] != 0.0) {
                                return Ok(None);
                            }
                            let label = format!("calibration: {source}");
                            let factor = self.build_from_owned_h(&label, h, cols, fwht)?;
                            return Ok(Some(Arc::new(factor)));
                        }
                        mantle_engine::taps::StackedMomentMode::ImportanceOnly => return Ok(None),
                    }
                }
                Ok(None)
            }
        }
    }

    /// Whether the calibration source has any entry for `name`.
    pub(crate) fn contains(&self, name: &str) -> bool {
        self.source(name).is_some()
    }

    /// Whether `name`'s calibration entry is a shared 2-D matrix rather than a
    /// per-expert 3-D stack.
    pub(crate) fn has_shared_factor(&self, name: &str) -> bool {
        let Some(source) = self.source(name) else {
            return false;
        };
        match &self.backend {
            CalibrationBackend::File { file, .. } => file.tensors[source].shape.len() == 2,
            CalibrationBackend::Captured {
                spooled,
                in_memory,
                stacked,
                ..
            } => {
                spooled.contains_key(source)
                    || in_memory.contains_key(source)
                    || stacked.get(source).is_some_and(|s| {
                        s.moment_mode == mantle_engine::taps::StackedMomentMode::PooledHessian
                    })
            }
        }
    }

    /// The factor for slice `slice` of `name`: a 2-D entry is shared across
    /// slices, a 3-D entry is built from that expert's slice.
    pub(crate) fn factor_slice(
        &self,
        name: &str,
        slice: usize,
        cols: usize,
    ) -> Result<Option<Arc<HessianFactor>>, Error> {
        self.factor_slice_cached(name, slice, cols, false)
    }

    /// The block-64 RHT-transformed per-slice factor for `tc2`/`tc3`.
    pub(crate) fn factor_fwht64_slice(
        &self,
        name: &str,
        slice: usize,
        cols: usize,
    ) -> Result<Option<Arc<HessianFactor>>, Error> {
        if !cols.is_multiple_of(mcf::TC_BLOCK_SIZE) {
            return Ok(None);
        }
        self.factor_slice_cached(name, slice, cols, true)
    }
}

// Factorization itself uses Rayon. Keep aliases in one outer job so sibling
// workers do not duplicate builds, and serialise outer groups when Hessians
// are wide so peak RAM stays bounded to one Cholesky buffer at a time.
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
    if cal.max_cols() > PARALLEL_GROUP_MAX_COLS {
        for (_, group) in groups {
            for (i, name, info, slot) in group {
                *slot = Some(apply(i, name, info));
            }
        }
    } else {
        groups.into_par_iter().for_each(|(_, group)| {
            for (i, name, info, slot) in group {
                *slot = Some(apply(i, name, info));
            }
        });
    }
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
        let map: BTreeMap<String, ImportanceTensor> = vectors
            .iter()
            .map(|(name, values)| (name.clone(), ImportanceTensor::single(values.clone())))
            .collect();
        write_map(&path, &map).unwrap();
        // A safetensors reader that knows nothing of Mantle sees F32 vectors.
        let raw = SafetensorsFile::open(&path).unwrap();
        assert_eq!(raw.tensors["b.weight"].shape, vec![4]);
        let read = read(&path).unwrap();
        assert_eq!(read["a.weight"].slice(0), Some(&[1.0f32; 3][..]));
        assert_eq!(read["b.weight"].slice(0), Some(&[FLOOR, 1.0, 2.0, 1.0][..]));

        let mut bad = BTreeMap::new();
        bad.insert("z".to_string(), ImportanceTensor::single(vec![0.0; 4]));
        write_map(&path, &bad).unwrap();
        assert!(
            super::read(&path).is_err(),
            "an all-zero vector must be refused"
        );
        bad.insert(
            "z".to_string(),
            ImportanceTensor::single(vec![1.0, f32::NAN]),
        );
        write_map(&path, &bad).unwrap();
        assert!(super::read(&path).is_err(), "a NaN must be refused");
        let overflow = dir.join("overflow.safetensors");
        let header = serde_json::json!({
            "huge": {
                "dtype": "F32",
                "shape": [4usize, 4_611_686_018_427_387_904usize],
                "data_offsets": [0, 0],
            }
        });
        let mut bytes = serde_json::to_vec(&header).unwrap();
        bytes.resize(bytes.len().next_multiple_of(8), b' ');
        let mut raw = Vec::new();
        raw.extend_from_slice(&(bytes.len() as u64).to_le_bytes());
        raw.extend_from_slice(&bytes);
        std::fs::write(&overflow, raw).unwrap();
        assert!(
            super::read(&overflow).is_err(),
            "a shape whose slice product overflows must be refused"
        );
        let mismatch = dir.join("mismatch.safetensors");
        let header = serde_json::json!({
            "h": {
                "dtype": "F32",
                "shape": [64usize, 64usize],
                "data_offsets": [0, 4],
            }
        });
        let mut bytes = serde_json::to_vec(&header).unwrap();
        bytes.resize(bytes.len().next_multiple_of(8), b' ');
        let mut raw = Vec::new();
        raw.extend_from_slice(&(bytes.len() as u64).to_le_bytes());
        raw.extend_from_slice(&bytes);
        raw.extend_from_slice(&[0u8; 4]);
        std::fs::write(&mismatch, raw).unwrap();
        assert!(
            Calibration::open(&mismatch, 0.0, false).is_err(),
            "a calibration tensor whose byte size disagrees with its shape must be refused"
        );
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn spooled_calibration_streams_matches_file_and_releases_spools() {
        let dir = std::env::temp_dir().join(format!(
            "mantle-imp-spool-{}-{}",
            std::process::id(),
            std::time::SystemTime::now()
                .duration_since(std::time::UNIX_EPOCH)
                .unwrap()
                .as_nanos()
        ));
        let spool_dir = dir.join("spool");
        let names = vec![
            "gate.weight".to_string(),
            "up.weight".to_string(),
            "down.weight".to_string(),
        ];
        let cols = 64usize;
        let x_gu: Vec<f32> = (0..16 * cols)
            .map(|i| ((i * 7 % 23) as f32 - 11.0) * 0.1)
            .collect();
        let x_down: Vec<f32> = (0..16 * cols)
            .map(|i| ((i * 11 % 29) as f32 - 14.0) * 0.1)
            .collect();
        let session = mantle_engine::taps::begin_with_moment_capture(
            &names,
            &[],
            0,
            mantle_engine::taps::MomentCapture::Spool(spool_dir.clone()),
        );
        mantle_engine::taps::record_batch("gate.weight", &x_gu, 16, cols);
        mantle_engine::taps::record_batch("up.weight", &x_gu, 16, cols);
        mantle_engine::taps::record_batch("down.weight", &x_down, 16, cols);
        let captured = session.finish();
        assert!(captured.spool_error().is_none());

        let cal_path = dir.join("cal.safetensors");
        let spooled_map: BTreeMap<String, Arc<SpooledMoments>> = captured
            .spooled_moment_names()
            .into_iter()
            .filter_map(|n| Some((n.to_string(), Arc::clone(captured.spooled_moments(n)?))))
            .collect();
        write_calibration_with_spooled(&cal_path, &BTreeMap::new(), &spooled_map, &BTreeMap::new())
            .expect("stream calibration safetensors");

        let from_file = Calibration::open(&cal_path, mcf::DEFAULT_DAMP, false).expect("open");
        let from_cap = Calibration::from_captured(&captured, mcf::DEFAULT_DAMP, false);

        for name in &names {
            for fwht in [false, true] {
                let f_file = if fwht {
                    from_file.factor_fwht64_slice(name, 0, cols)
                } else {
                    from_file.factor_slice(name, 0, cols)
                }
                .expect("file factor")
                .expect("present");
                let f_cap = if fwht {
                    from_cap.factor_fwht64_slice(name, 0, cols)
                } else {
                    from_cap.factor_slice(name, 0, cols)
                }
                .expect("cap factor")
                .expect("present");
                let max_diff = f_file
                    .diag()
                    .iter()
                    .zip(f_cap.diag())
                    .map(|(a, b)| (a - b).abs())
                    .fold(0.0f32, f32::max);
                assert!(max_diff < 1e-5, "{name} fwht={fwht} diag diff={max_diff}");
            }
        }

        // Releasing one member of an aliased pair must keep the shared spool
        // until the second member finishes, then remove it immediately.
        let gu_path = captured
            .spooled_moments("gate.weight")
            .unwrap()
            .path
            .clone();
        let down_path = captured
            .spooled_moments("down.weight")
            .unwrap()
            .path
            .clone();
        assert!(gu_path.exists());
        assert!(down_path.exists());
        from_cap.release_tensor("gate.weight");
        assert!(
            gu_path.exists(),
            "spool must stay alive while up.weight still uses it"
        );
        from_cap.release_tensor("up.weight");
        assert!(
            !gu_path.exists(),
            "shared spool should be deleted after last alias finishes"
        );
        from_cap.release_tensor("down.weight");
        assert!(
            !down_path.exists(),
            "solo spool should be deleted immediately"
        );

        let _ = std::fs::remove_dir_all(&dir);
    }
}
