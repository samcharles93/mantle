//! Safetensors reader for `mantle pack`.
//!
//! A model is either one `.safetensors` file, a directory holding exactly one,
//! or a directory with `model.safetensors.index.json` mapping tensors to shards.
//! Headers are bounds-checked against the file size before any tensor is read,
//! and tensor payloads are read with positioned reads, so no mapping is needed.

use std::collections::BTreeMap;
use std::fs;
use std::io::Read;
use std::path::{Component, Path, PathBuf};
use std::sync::Arc;

use serde::Deserialize;

use crate::error::{Result, import_error as err};

/// The shard index file name in a sharded checkpoint directory.
pub const SAFETENSORS_INDEX_FILE: &str = "model.safetensors.index.json";
/// Alternative consolidated shard index file name (e.g. Mistral checkpoints).
pub const CONSOLIDATED_SAFETENSORS_INDEX_FILE: &str = "consolidated.safetensors.index.json";

const MAX_HEADER_SIZE: u64 = 256 << 20;
const MAX_INDEX_JSON_SIZE: u64 = 64 << 20;

/// One tensor's header entry, with absolute file offsets.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct SafetensorsTensorInfo {
    pub dtype: String,
    pub shape: Vec<i64>,
    pub start: u64,
    pub end: u64,
}

impl SafetensorsTensorInfo {
    pub fn size(&self) -> u64 {
        self.end - self.start
    }
}

#[derive(Deserialize)]
struct TensorHeader {
    dtype: String,
    shape: Vec<i64>,
    data_offsets: Vec<i64>,
}

/// One open `.safetensors` file.
#[derive(Debug)]
pub struct SafetensorsFile {
    pub path: PathBuf,
    file: fs::File,
    pub tensors: BTreeMap<String, SafetensorsTensorInfo>,
    /// The header's `__metadata__` string map; empty when absent. Values that
    /// are not strings are left out, as the format defines only strings.
    pub metadata: BTreeMap<String, String>,
}

impl SafetensorsFile {
    /// Opens and validates the header: every data range lies inside the file
    /// and every dimension is positive.
    pub fn open(path: impl AsRef<Path>) -> Result<Self> {
        let path = path.as_ref();
        // A missing shard is the usual failure; name it.
        let mut file = fs::File::open(path)
            .map_err(|e| err(format!("safetensors: open {}: {e}", path.display())))?;
        let size = file.metadata()?.len();
        if size < 8 {
            return Err(err(format!(
                "safetensors: file too small: {}",
                path.display()
            )));
        }
        let mut len = [0u8; 8];
        file.read_exact(&mut len)?;
        let header_len = u64::from_le_bytes(len);
        if header_len > MAX_HEADER_SIZE {
            return Err(err(format!(
                "safetensors: header too large ({header_len} bytes): {}",
                path.display()
            )));
        }
        if 8 + header_len > size {
            return Err(err(format!(
                "safetensors: header exceeds file size: {}",
                path.display()
            )));
        }
        let mut header = vec![0u8; header_len as usize];
        file.read_exact(&mut header)?;
        let raw: BTreeMap<String, serde_json::Value> = serde_json::from_slice(&header)
            .map_err(|e| err(format!("safetensors: parse header: {e}")))?;
        let data_start = 8 + header_len;

        let mut tensors = BTreeMap::new();
        let mut metadata = BTreeMap::new();
        for (name, value) in raw {
            if name == "__metadata__" {
                if let serde_json::Value::Object(map) = value {
                    for (key, value) in map {
                        if let serde_json::Value::String(text) = value {
                            metadata.insert(key, text);
                        }
                    }
                }
                continue;
            }
            let th: TensorHeader = serde_json::from_value(value)
                .map_err(|e| err(format!("safetensors: parse tensor {name:?}: {e}")))?;
            let [start_rel, end_rel] = th.data_offsets[..] else {
                return Err(err(format!(
                    "safetensors: tensor {name:?}: invalid data_offsets"
                )));
            };
            if start_rel < 0 || end_rel < 0 || end_rel < start_rel {
                return Err(err(format!(
                    "safetensors: tensor {name:?}: invalid offsets"
                )));
            }
            let start = data_start.checked_add(start_rel as u64);
            let end = data_start.checked_add(end_rel as u64);
            let (Some(start), Some(end)) = (start, end) else {
                return Err(err(format!(
                    "safetensors: tensor {name:?}: out-of-bounds data range"
                )));
            };
            if end > size {
                return Err(err(format!(
                    "safetensors: tensor {name:?}: out-of-bounds data range"
                )));
            }
            if let Some(&dim) = th.shape.iter().find(|&&d| d <= 0) {
                return Err(err(format!(
                    "safetensors: tensor {name:?}: invalid dim {dim}"
                )));
            }
            tensors.insert(
                name,
                SafetensorsTensorInfo {
                    dtype: th.dtype,
                    shape: th.shape,
                    start,
                    end,
                },
            );
        }
        Ok(Self {
            path: path.to_path_buf(),
            file,
            tensors,
            metadata,
        })
    }

    /// Reads `buf.len()` bytes at absolute offset `offset`.
    pub fn read_at(&self, offset: u64, buf: &mut [u8]) -> Result<()> {
        crate::reader::read_exact_at_file(&self.file, offset, buf)
    }
}

/// A tensor and the shard that holds it.
#[derive(Clone, Debug)]
pub struct SafetensorsTensorRef {
    pub file: Arc<SafetensorsFile>,
    pub info: SafetensorsTensorInfo,
}

impl SafetensorsTensorRef {
    /// Reads the whole payload.
    pub fn read_all(&self) -> Result<Vec<u8>> {
        let len = usize::try_from(self.info.size())
            .map_err(|_| err("safetensors: tensor payload too large for this platform"))?;
        let mut out = vec![0u8; len];
        self.file.read_at(self.info.start, &mut out)?;
        Ok(out)
    }
}

/// Every tensor of a checkpoint, single-file or sharded, keyed by name.
#[derive(Debug)]
pub struct SafetensorsModel {
    pub tensors: BTreeMap<String, SafetensorsTensorRef>,
}

#[derive(Deserialize)]
struct SafetensorsIndex {
    weight_map: BTreeMap<String, String>,
}

impl SafetensorsModel {
    /// Opens a `.safetensors` file, a directory with a shard index, or a
    /// directory holding exactly one `.safetensors` file.
    pub fn open(path: impl AsRef<Path>) -> Result<Self> {
        let path = path.as_ref();
        if path.as_os_str().is_empty() {
            return Err(err("safetensors: empty path"));
        }
        let meta = fs::metadata(path)?;
        if !meta.is_dir() {
            let lower = path.to_string_lossy().to_lowercase();
            if !lower.ends_with(".safetensors") {
                return Err(err(format!(
                    "safetensors: expected .safetensors file: {}",
                    path.display()
                )));
            }
            let file = Arc::new(SafetensorsFile::open(path)?);
            let tensors = file
                .tensors
                .iter()
                .map(|(name, info)| {
                    let reference = SafetensorsTensorRef {
                        file: Arc::clone(&file),
                        info: info.clone(),
                    };
                    (name.clone(), reference)
                })
                .collect();
            return Ok(Self { tensors });
        }
        let index = path.join(SAFETENSORS_INDEX_FILE);
        if index.exists() {
            return Self::open_index(path, &index);
        }
        let consolidated = path.join(CONSOLIDATED_SAFETENSORS_INDEX_FILE);
        if consolidated.exists() {
            return Self::open_index(path, &consolidated);
        }
        Self::open(find_single(path)?)
    }

    fn open_index(dir: &Path, index: &Path) -> Result<Self> {
        let meta = fs::metadata(index)?;
        if meta.len() > MAX_INDEX_JSON_SIZE {
            return Err(err(format!(
                "safetensors: index too large ({} bytes): {}",
                meta.len(),
                index.display()
            )));
        }
        let bytes = fs::read(index)?;
        let idx: SafetensorsIndex = serde_json::from_slice(&bytes)
            .map_err(|e| err(format!("safetensors: parse index: {e}")))?;
        if idx.weight_map.is_empty() {
            return Err(err(format!(
                "safetensors: index has empty weight_map: {}",
                index.display()
            )));
        }
        let canonical_dir = fs::canonicalize(dir)?;
        let mut files: BTreeMap<&str, Arc<SafetensorsFile>> = BTreeMap::new();
        for shard in idx.weight_map.values() {
            let shard_path = resolve_shard_path(dir, &canonical_dir, shard)?;
            if !files.contains_key(shard.as_str()) {
                files.insert(shard, Arc::new(SafetensorsFile::open(&shard_path)?));
            }
        }
        let mut tensors = BTreeMap::new();
        for (name, shard) in &idx.weight_map {
            let file = &files[shard.as_str()];
            let Some(info) = file.tensors.get(name) else {
                return Err(err(format!(
                    "safetensors: tensor {name:?} not found in shard {shard:?}"
                )));
            };
            tensors.insert(
                name.clone(),
                SafetensorsTensorRef {
                    file: Arc::clone(file),
                    info: info.clone(),
                },
            );
        }
        Ok(Self { tensors })
    }

    pub fn tensor(&self, name: &str) -> Option<&SafetensorsTensorRef> {
        self.tensors.get(name)
    }

    /// Tensor names in byte order.
    pub fn sorted_names(&self) -> Vec<String> {
        self.tensors.keys().cloned().collect()
    }
}

fn resolve_shard_path(dir: &Path, canonical_dir: &Path, shard: &str) -> Result<PathBuf> {
    if shard.is_empty() || shard.contains('\0') {
        return Err(err("safetensors: invalid shard name in weight_map"));
    }
    let rel = Path::new(shard);
    if rel.is_absolute() {
        return Err(err(format!(
            "safetensors: shard path must be relative: {shard:?}"
        )));
    }
    let mut has_normal = false;
    for component in rel.components() {
        match component {
            Component::Normal(_) => has_normal = true,
            _ => {
                return Err(err(format!(
                    "safetensors: shard path escapes checkpoint directory: {shard:?}"
                )));
            }
        }
    }
    if !has_normal {
        return Err(err(format!(
            "safetensors: invalid shard name in weight_map: {shard:?}"
        )));
    }
    let joined = dir.join(rel);
    let canonical = fs::canonicalize(&joined)?;
    if !canonical.starts_with(canonical_dir) {
        return Err(err(format!(
            "safetensors: shard path escapes checkpoint directory via symlink: {shard:?}"
        )));
    }
    Ok(canonical)
}

fn find_single(dir: &Path) -> Result<PathBuf> {
    let mut matches: Vec<PathBuf> = Vec::new();
    for entry in fs::read_dir(dir)? {
        let entry = entry?;
        if entry.file_type()?.is_dir() {
            continue;
        }
        let name = entry.file_name().to_string_lossy().to_lowercase();
        if name.ends_with(".safetensors") {
            matches.push(entry.path());
        }
    }
    matches.sort();
    match matches.len() {
        0 => Err(err(format!(
            "safetensors: no .safetensors file and no {SAFETENSORS_INDEX_FILE} in directory: {}",
            dir.display()
        ))),
        1 => Ok(matches.remove(0)),
        n => Err(err(format!(
            "safetensors: found {n} .safetensors files but no {SAFETENSORS_INDEX_FILE} in directory: {}",
            dir.display()
        ))),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn write_file(dir: &Path, name: &str, header: &str, data: &[u8]) -> PathBuf {
        let mut bytes = (header.len() as u64).to_le_bytes().to_vec();
        bytes.extend_from_slice(header.as_bytes());
        bytes.extend_from_slice(data);
        let path = dir.join(name);
        fs::write(&path, bytes).expect("write");
        path
    }

    fn scratch(tag: &str) -> PathBuf {
        let dir = std::env::temp_dir().join(format!("mantle-st-{tag}-{}", std::process::id()));
        let _ = fs::remove_dir_all(&dir);
        fs::create_dir_all(&dir).expect("mkdir");
        dir
    }

    #[test]
    fn single_file_offsets_are_absolute_and_sorted() {
        let dir = scratch("single");
        let header = r#"{"__metadata__":{"format":"pt"},"b":{"dtype":"F32","shape":[1],"data_offsets":[4,8]},"a":{"dtype":"F32","shape":[1],"data_offsets":[0,4]}}"#;
        let path = write_file(&dir, "m.safetensors", header, &[1, 0, 0, 0, 2, 0, 0, 0]);
        let model = SafetensorsModel::open(&dir).expect("open dir");
        assert_eq!(model.sorted_names(), ["a", "b"]);
        let b = model.tensor("b").expect("b");
        assert_eq!(b.info.start, 8 + header.len() as u64 + 4);
        assert_eq!(b.read_all().expect("read"), [2, 0, 0, 0]);
        assert!(SafetensorsModel::open(&path).is_ok());
        fs::remove_dir_all(&dir).ok();
    }

    #[test]
    fn rejects_out_of_bounds_ranges_and_bad_dims() {
        let dir = scratch("bad");
        let past = r#"{"a":{"dtype":"F32","shape":[2],"data_offsets":[0,8]}}"#;
        let path = write_file(&dir, "past.safetensors", past, &[0; 4]);
        assert!(SafetensorsFile::open(&path).is_err());
        let zero = r#"{"a":{"dtype":"F32","shape":[0],"data_offsets":[0,0]}}"#;
        let path = write_file(&dir, "zero.safetensors", zero, &[]);
        assert!(SafetensorsFile::open(&path).is_err());
        fs::remove_dir_all(&dir).ok();
    }

    #[test]
    fn sharded_index_resolves_each_tensor_to_its_shard() {
        let dir = scratch("sharded");
        write_file(
            &dir,
            "s1.safetensors",
            r#"{"x":{"dtype":"U8","shape":[1],"data_offsets":[0,1]}}"#,
            &[7],
        );
        write_file(
            &dir,
            "s2.safetensors",
            r#"{"y":{"dtype":"U8","shape":[1],"data_offsets":[0,1]}}"#,
            &[9],
        );
        fs::write(
            dir.join(SAFETENSORS_INDEX_FILE),
            r#"{"weight_map":{"x":"s1.safetensors","y":"s2.safetensors"}}"#,
        )
        .expect("index");
        let model = SafetensorsModel::open(&dir).expect("open");
        assert_eq!(model.tensor("y").expect("y").read_all().expect("read"), [9]);
        fs::remove_dir_all(&dir).ok();
    }

    #[test]
    fn consolidated_index_resolves_each_tensor_to_its_shard() {
        let dir = scratch("consolidated");
        write_file(
            &dir,
            "consolidated-00001-of-00002.safetensors",
            r#"{"x":{"dtype":"U8","shape":[1],"data_offsets":[0,1]}}"#,
            &[3],
        );
        write_file(
            &dir,
            "consolidated-00002-of-00002.safetensors",
            r#"{"y":{"dtype":"U8","shape":[1],"data_offsets":[0,1]}}"#,
            &[5],
        );
        fs::write(
            dir.join(CONSOLIDATED_SAFETENSORS_INDEX_FILE),
            r#"{"weight_map":{"x":"consolidated-00001-of-00002.safetensors","y":"consolidated-00002-of-00002.safetensors"}}"#,
        )
        .expect("index");
        let model = SafetensorsModel::open(&dir).expect("open");
        assert_eq!(model.tensor("x").expect("x").read_all().expect("read"), [3]);
        assert_eq!(model.tensor("y").expect("y").read_all().expect("read"), [5]);
        fs::remove_dir_all(&dir).ok();
    }

    #[test]
    fn two_unindexed_files_are_ambiguous() {
        let dir = scratch("ambiguous");
        let h = r#"{"x":{"dtype":"U8","shape":[1],"data_offsets":[0,1]}}"#;
        write_file(&dir, "a.safetensors", h, &[1]);
        write_file(&dir, "b.safetensors", h, &[1]);
        assert!(SafetensorsModel::open(&dir).is_err());
        fs::remove_dir_all(&dir).ok();
    }
}
