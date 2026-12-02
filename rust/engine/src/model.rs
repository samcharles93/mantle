//! Read-only model file access over a memory map.
//!
//! The engine needs tensor payloads as borrowed slices so a matvec can read a
//! weight row straight out of the mapped container. `mcf::File::map` provides
//! that; this module turns its tensor index into an owned table and adds typed
//! accessors for the weight and norm dtypes the runtimes use.

use std::collections::HashMap;
use std::ops::Range;
use std::path::Path;
use std::sync::Arc;

use mcf::{DType, File, Section, SectionType, TensorIndex};
use memmap2::Mmap;

/// Errors from opening or reading a model.
#[derive(Debug)]
pub enum ModelError {
    Mcf(mcf::McfError),
    Io(std::io::Error),
    Missing(&'static str),
    BadDtype(DType, &'static str),
    Shape(String),
}

impl std::fmt::Display for ModelError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::Mcf(err) => write!(f, "{err}"),
            Self::Io(err) => write!(f, "{err}"),
            Self::Missing(what) => write!(f, "missing {what}"),
            Self::BadDtype(dtype, what) => write!(f, "{what}: unsupported dtype {dtype}"),
            Self::Shape(msg) => write!(f, "{msg}"),
        }
    }
}

impl std::error::Error for ModelError {}

impl From<mcf::McfError> for ModelError {
    fn from(err: mcf::McfError) -> Self {
        Self::Mcf(err)
    }
}

impl From<std::io::Error> for ModelError {
    fn from(err: std::io::Error) -> Self {
        Self::Io(err)
    }
}

/// One tensor as recorded in the container index.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct TensorEntry {
    pub name: String,
    pub dtype: DType,
    pub shape: Vec<usize>,
    /// Absolute file offset of the payload.
    pub offset: u64,
    /// Payload length in bytes.
    pub len: u64,
}

impl TensorEntry {
    /// Row and column count for a rank-2 matrix. A rank-1 tensor is one row.
    pub fn rows_cols(&self) -> Result<(usize, usize), ModelError> {
        match self.shape.as_slice() {
            [c] => Ok((1, *c)),
            [r, c] => Ok((*r, *c)),
            other => Err(ModelError::Shape(format!(
                "{}: rank {} is not a matrix",
                self.name,
                other.len()
            ))),
        }
    }
}

/// Matrix view metadata over mapped bytes.
#[derive(Clone, Copy, Debug)]
pub struct MatRef<'a> {
    pub rows: usize,
    pub cols: usize,
    pub stride: usize,
    pub dtype: DType,
    pub bytes: &'a [u8],
}

/// A mapped model container and its tensor table.
pub struct ModelFile {
    mapping: Arc<Mmap>,
    tensors: Vec<TensorEntry>,
    by_name: HashMap<String, usize>,
    /// The section directory, so a caller can read a resource section (the
    /// processor config, for one) without opening the container a second time.
    sections: Vec<Section>,
}

/// Where a matrix payload lives.
///
/// Most weights are borrowed slices of the read-only container mapping. A
/// load-time transform that reorders rows (the interleaved fused q+gate split)
/// cannot stay a view, so it owns a reordered copy. Either way `Mat` is cheap
/// to clone: an `Arc` plus a byte range.
#[derive(Clone, Debug)]
enum MatBacking {
    Mapped(Arc<Mmap>),
    Owned(Arc<Vec<u8>>),
}

impl MatBacking {
    fn bytes(&self) -> &[u8] {
        match self {
            Self::Mapped(mapping) => mapping,
            Self::Owned(data) => data,
        }
    }
}

/// A weight matrix backed by the model mapping or an owned payload.
///
/// Cloning a `Mat` clones two pointers plus a range; the mapping stays alive
/// until the last tensor referencing it is dropped. `raw()` is the whole payload,
/// row-major with `stride` elements between row starts.
#[derive(Clone, Debug)]
pub struct Mat {
    pub rows: usize,
    pub cols: usize,
    pub stride: usize,
    pub dtype: DType,
    backing: MatBacking,
    range: Range<usize>,
}

impl Mat {
    /// Build a matrix view for a named tensor. Quantized dtypes have no fixed
    /// element size and must go through a quant cache instead.
    pub fn from_model(model: &ModelFile, name: &str) -> Result<Self, ModelError> {
        let entry = model
            .tensor(name)
            .ok_or(ModelError::Missing("matrix by that name"))?;
        let (rows, cols) = entry.rows_cols()?;
        let elem = element_size(entry.dtype).ok_or(ModelError::BadDtype(
            entry.dtype,
            "matrix element size is not fixed",
        ))?;
        let want = rows
            .checked_mul(cols)
            .and_then(|n| n.checked_mul(elem))
            .ok_or_else(|| ModelError::Shape(format!("{name}: size overflow")))?;
        let len = usize::try_from(entry.len)
            .map_err(|_| ModelError::Shape(format!("{name}: length too large")))?;
        if len < want {
            return Err(ModelError::Shape(format!(
                "{name}: payload {len} bytes, matrix needs {want}"
            )));
        }
        let start = usize::try_from(entry.offset)
            .map_err(|_| ModelError::Shape(format!("{name}: offset too large")))?;
        let end = start
            .checked_add(len)
            .ok_or_else(|| ModelError::Shape(format!("{name}: range overflow")))?;
        Ok(Self {
            rows,
            cols,
            stride: cols,
            dtype: entry.dtype,
            backing: MatBacking::Mapped(Arc::clone(&model.mapping)),
            range: start..end,
        })
    }

    /// Build a matrix over an owned payload, for a load-time row reorder.
    ///
    /// `data` must be exactly `rows * cols * element_size(dtype)` bytes.
    pub fn from_owned(
        rows: usize,
        cols: usize,
        dtype: DType,
        data: Vec<u8>,
    ) -> Result<Self, ModelError> {
        let elem = element_size(dtype).ok_or(ModelError::BadDtype(
            dtype,
            "owned matrix element size is not fixed",
        ))?;
        let want = rows
            .checked_mul(cols)
            .and_then(|n| n.checked_mul(elem))
            .ok_or_else(|| ModelError::Shape("owned matrix size overflow".to_string()))?;
        if data.len() != want {
            return Err(ModelError::Shape(format!(
                "owned matrix is {} bytes, shape [{rows},{cols}] needs {want}",
                data.len()
            )));
        }
        Ok(Self {
            rows,
            cols,
            stride: cols,
            dtype,
            backing: MatBacking::Owned(Arc::new(data)),
            range: 0..want,
        })
    }

    /// Build a dense view over a rank-3 tensor, flattening the leading
    /// dimensions into rows. The last dimension is the column count.
    ///
    /// Stacked expert tensors are `[experts, rows, cols]`; the expert loop
    /// slices contiguous row ranges out of this view.
    pub fn from_model_flattened(model: &ModelFile, name: &str) -> Result<Self, ModelError> {
        let entry = model
            .tensor(name)
            .ok_or(ModelError::Missing("tensor by that name"))?;
        let (rows, cols) = match entry.shape.as_slice() {
            [a, b, c] => (
                a.checked_mul(*b)
                    .ok_or_else(|| ModelError::Shape(format!("{name}: row count overflow")))?,
                *c,
            ),
            other => {
                return Err(ModelError::Shape(format!(
                    "{name}: rank {} is not a stack of matrices",
                    other.len()
                )));
            }
        };
        let elem = element_size(entry.dtype).ok_or(ModelError::BadDtype(
            entry.dtype,
            "stacked matrix element size is not fixed",
        ))?;
        let want = rows
            .checked_mul(cols)
            .and_then(|n| n.checked_mul(elem))
            .ok_or_else(|| ModelError::Shape(format!("{name}: size overflow")))?;
        let len = usize::try_from(entry.len)
            .map_err(|_| ModelError::Shape(format!("{name}: length too large")))?;
        if len < want {
            return Err(ModelError::Shape(format!(
                "{name}: payload {len} bytes, matrix needs {want}"
            )));
        }
        let start = usize::try_from(entry.offset)
            .map_err(|_| ModelError::Shape(format!("{name}: offset too large")))?;
        let end = start
            .checked_add(len)
            .ok_or_else(|| ModelError::Shape(format!("{name}: range overflow")))?;
        Ok(Self {
            rows,
            cols,
            stride: cols,
            dtype: entry.dtype,
            backing: MatBacking::Mapped(Arc::clone(&model.mapping)),
            range: start..end,
        })
    }

    /// Build a view over any rank-2 tensor payload, including quantized dtypes.
    ///
    /// [`Mat::from_model`] requires a fixed element size; this entry point is
    /// for block-encoded payloads whose length is validated by the caller
    /// against the quantization layout. The view still borrows the mapping, so
    /// nothing is copied.
    pub fn from_model_raw(model: &ModelFile, name: &str) -> Result<Self, ModelError> {
        let entry = model
            .tensor(name)
            .ok_or(ModelError::Missing("matrix by that name"))?;
        let (rows, cols) = entry.rows_cols()?;
        if rows == 0 || cols == 0 {
            return Err(ModelError::Shape(format!("{name}: empty shape")));
        }
        let start = usize::try_from(entry.offset)
            .map_err(|_| ModelError::Shape(format!("{name}: offset too large")))?;
        let len = usize::try_from(entry.len)
            .map_err(|_| ModelError::Shape(format!("{name}: length too large")))?;
        let end = start
            .checked_add(len)
            .ok_or_else(|| ModelError::Shape(format!("{name}: range overflow")))?;
        if end > model.mapping.len() {
            return Err(ModelError::Shape(format!("{name}: payload out of range")));
        }
        Ok(Self {
            rows,
            cols,
            stride: cols,
            dtype: entry.dtype,
            backing: MatBacking::Mapped(Arc::clone(&model.mapping)),
            range: start..end,
        })
    }

    /// Build a matrix view over a tensor whose declared shape is not a matrix.
    ///
    /// The multimodal towers store a 1x1 convolution's weight as a rank-4
    /// `[rows][cols][1][1]` tensor and a length-1 convolution's as a rank-3
    /// `[rows][cols][1]` one; both are matrices over the same row-major payload.
    /// The view covers the payload in that order, so it requires the element
    /// count to match exactly. Dense dtypes only: a quantized payload's block
    /// layout is defined against the declared rank.
    pub fn from_model_shaped(
        model: &ModelFile,
        name: &str,
        rows: usize,
        cols: usize,
    ) -> Result<Self, ModelError> {
        let entry = model
            .tensor(name)
            .ok_or(ModelError::Missing("matrix by that name"))?;
        let elem = element_size(entry.dtype).ok_or(ModelError::BadDtype(
            entry.dtype,
            "shaped matrix needs a fixed element size",
        ))?;
        let count: usize = entry.shape.iter().product();
        if count != rows * cols {
            return Err(ModelError::Shape(format!(
                "{name}: {:?} holds {count} values, shape [{rows},{cols}] needs {}",
                entry.shape,
                rows * cols
            )));
        }
        let want = count
            .checked_mul(elem)
            .ok_or_else(|| ModelError::Shape(format!("{name}: size overflow")))?;
        let len = usize::try_from(entry.len)
            .map_err(|_| ModelError::Shape(format!("{name}: length too large")))?;
        let start = usize::try_from(entry.offset)
            .map_err(|_| ModelError::Shape(format!("{name}: offset too large")))?;
        let end = start
            .checked_add(len)
            .ok_or_else(|| ModelError::Shape(format!("{name}: range overflow")))?;
        if len != want || end > model.mapping.len() {
            return Err(ModelError::Shape(format!(
                "{name}: payload {len} bytes, shape [{rows},{cols}] needs {want}"
            )));
        }
        Ok(Self {
            rows,
            cols,
            stride: cols,
            dtype: entry.dtype,
            backing: MatBacking::Mapped(Arc::clone(&model.mapping)),
            range: start..end,
        })
    }

    /// A view over rows `start..end`, sharing the same mapping.
    ///
    /// This is how a fused gate+up tensor becomes two matrices without copying
    /// payload bytes. Quantized dtypes have no fixed element size and are
    /// rejected.
    pub fn slice_rows(&self, start: usize, end: usize) -> Result<Self, ModelError> {
        if start > end || end > self.rows {
            return Err(ModelError::Shape(format!(
                "rows {start}..{end} outside 0..{}",
                self.rows
            )));
        }
        let elem = element_size(self.dtype).ok_or(ModelError::BadDtype(
            self.dtype,
            "row slice of a matrix with no fixed element size",
        ))?;
        let row_bytes = self
            .stride
            .checked_mul(elem)
            .ok_or_else(|| ModelError::Shape("row stride overflow".to_string()))?;
        let begin = self
            .range
            .start
            .checked_add(start * row_bytes)
            .ok_or_else(|| ModelError::Shape("row slice offset overflow".to_string()))?;
        let stop = self
            .range
            .start
            .checked_add(end * row_bytes)
            .ok_or_else(|| ModelError::Shape("row slice end overflow".to_string()))?;
        if stop > self.range.end {
            return Err(ModelError::Shape(
                "row slice extends past the payload".to_string(),
            ));
        }
        Ok(Self {
            rows: end - start,
            cols: self.cols,
            stride: self.stride,
            dtype: self.dtype,
            backing: self.backing.clone(),
            range: begin..stop,
        })
    }

    pub fn rows_cols(&self) -> (usize, usize) {
        (self.rows, self.cols)
    }

    pub fn raw(&self) -> &[u8] {
        &self.backing.bytes()[self.range.clone()]
    }
}

/// A rank-3 stacked expert tensor (`[experts, rows, cols]`) backed by a
/// native `NVFP4` or `MXFP8` payload in the model mapping or an owned buffer.
///
/// Reads blocks directly from the backing storage without expanding to BF16.
#[derive(Clone, Debug)]
pub struct NativeExpertMat {
    pub dtype: DType,
    pub layout: mcf::NativeExpertLayout,
    backing: MatBacking,
    range: Range<usize>,
}

impl NativeExpertMat {
    /// Build a zero-copy view over a native `NVFP4` or `MXFP8` stacked expert
    /// tensor in `model`, validating its shape and compound block layout.
    pub fn from_model(model: &ModelFile, name: &str, want: [usize; 3]) -> Result<Self, ModelError> {
        let entry = model
            .tensor(name)
            .ok_or(ModelError::Missing("stacked expert tensor by that name"))?;
        if entry.shape.as_slice() != want.as_slice() {
            return Err(ModelError::Shape(format!(
                "{name}: has shape {:?}, expected {want:?}",
                entry.shape
            )));
        }
        let format = native_expert_format(entry.dtype)?;
        let start = usize::try_from(entry.offset)
            .map_err(|_| ModelError::Shape(format!("{name}: offset too large")))?;
        let len = usize::try_from(entry.len)
            .map_err(|_| ModelError::Shape(format!("{name}: length too large")))?;
        let end = start
            .checked_add(len)
            .ok_or_else(|| ModelError::Shape(format!("{name}: range overflow")))?;
        if end > model.mapping.len() {
            return Err(ModelError::Shape(format!("{name}: payload out of range")));
        }
        let shape = want.map(|dim| dim as u64);
        let layout = mcf::native_experts_layout(format, &shape, len)
            .map_err(|err| ModelError::Shape(format!("{name}: {err}")))?;
        Ok(Self {
            dtype: entry.dtype,
            layout,
            backing: MatBacking::Mapped(Arc::clone(&model.mapping)),
            range: start..end,
        })
    }

    /// Build a view over an owned native `NVFP4` or `MXFP8` payload.
    pub fn from_owned(dtype: DType, want: [usize; 3], data: Vec<u8>) -> Result<Self, ModelError> {
        let format = native_expert_format(dtype)?;
        let shape = want.map(|dim| dim as u64);
        let len = data.len();
        let layout = mcf::native_experts_layout(format, &shape, len)
            .map_err(|err| ModelError::Shape(err.to_string()))?;
        Ok(Self {
            dtype,
            layout,
            backing: MatBacking::Owned(Arc::new(data)),
            range: 0..len,
        })
    }

    pub fn raw(&self) -> &[u8] {
        &self.backing.bytes()[self.range.clone()]
    }

    /// Returns `(codes, scales, factor)` for `expert`, or `None` if `expert`
    /// is out of range.
    pub fn expert_slices(&self, expert: usize) -> Option<(&[u8], &[u8], f32)> {
        if expert >= self.layout.experts {
            return None;
        }
        let raw = self.raw();
        let packed_cols = match self.layout.format {
            mcf::ExpertFormat::NvFp4 => self.layout.cols / 2,
            mcf::ExpertFormat::MxFp8 => self.layout.cols,
        };
        let scale_cols = self.layout.cols / self.layout.format.block();
        let codes_per_expert = self.layout.rows * packed_cols;
        let scales_per_expert = self.layout.rows * scale_cols;

        let codes_start = self.layout.codes_off as usize + expert * codes_per_expert;
        let scales_start = self.layout.scales_off as usize + expert * scales_per_expert;
        let codes = raw.get(codes_start..codes_start + codes_per_expert)?;
        let scales = raw.get(scales_start..scales_start + scales_per_expert)?;
        let factor = match self.layout.factors_off {
            Some(off) => {
                let at = off as usize + expert * 4;
                let bytes: [u8; 4] = raw.get(at..at + 4)?.try_into().ok()?;
                f32::from_le_bytes(bytes)
            }
            None => 1.0,
        };
        Some((codes, scales, factor))
    }
}

fn native_expert_format(dtype: DType) -> Result<mcf::ExpertFormat, ModelError> {
    match dtype {
        DType::NVFP4 => Ok(mcf::ExpertFormat::NvFp4),
        DType::MXFP8 => Ok(mcf::ExpertFormat::MxFp8),
        other => Err(ModelError::BadDtype(
            other,
            "not a native stacked expert dtype",
        )),
    }
}

impl ModelFile {
    /// Map a container and build its tensor table.
    pub fn map(path: impl AsRef<Path>) -> Result<Self, ModelError> {
        let file = File::map(path)?;
        let mapping = file
            .mapped()
            .ok_or(ModelError::Missing("mapped container bytes"))?;
        let section = file
            .section(SectionType::TENSOR_INDEX)
            .ok_or(ModelError::Missing("tensor index section"))?;
        let index = TensorIndex::parse(file.section_data(section)?)?;
        let mut tensors = Vec::with_capacity(index.count());
        for i in 0..index.count() {
            let entry = index.entry(i)?;
            let shape = index
                .shape(i)?
                .into_iter()
                .map(|d| {
                    usize::try_from(d).map_err(|_| {
                        ModelError::Shape(format!("tensor {i}: dimension {d} too large"))
                    })
                })
                .collect::<Result<Vec<_>, _>>()?;
            tensors.push(TensorEntry {
                name: index.name(i)?.to_owned(),
                dtype: entry.dtype,
                shape,
                offset: entry.data_off,
                len: entry.data_size,
            });
        }
        let by_name = tensors
            .iter()
            .enumerate()
            .map(|(i, t)| (t.name.clone(), i))
            .collect();
        Ok(Self {
            mapping,
            tensors,
            by_name,
            sections: file.sections().to_vec(),
        })
    }

    pub fn mapping(&self) -> &Arc<Mmap> {
        &self.mapping
    }

    /// Borrowed payload of the first section of `ty`, or `None` when the
    /// container does not carry it.
    pub fn section_bytes(&self, ty: SectionType) -> Option<&[u8]> {
        let section = self.sections.iter().find(|section| section.ty == ty)?;
        let start = usize::try_from(section.offset).ok()?;
        let len = usize::try_from(section.size).ok()?;
        self.mapping.get(start..start.checked_add(len)?)
    }

    pub fn tensor_count(&self) -> usize {
        self.tensors.len()
    }

    pub fn tensors(&self) -> &[TensorEntry] {
        &self.tensors
    }

    pub fn tensor(&self, name: &str) -> Option<&TensorEntry> {
        self.by_name.get(name).map(|&i| &self.tensors[i])
    }

    /// Borrowed payload for one tensor.
    pub fn bytes(&self, name: &str) -> Result<&[u8], ModelError> {
        let entry = self
            .tensor(name)
            .ok_or(ModelError::Missing("tensor by that name"))?;
        let data = &self.mapping[..];
        let start = usize::try_from(entry.offset)
            .map_err(|_| ModelError::Shape(format!("{}: offset too large", entry.name)))?;
        let end = start
            .checked_add(
                usize::try_from(entry.len)
                    .map_err(|_| ModelError::Shape(format!("{}: length too large", entry.name)))?,
            )
            .ok_or_else(|| ModelError::Shape(format!("{}: range overflow", entry.name)))?;
        data.get(start..end)
            .ok_or_else(|| ModelError::Shape(format!("{}: payload out of range", entry.name)))
    }

    /// Matrix metadata and bytes for a rank-1 or rank-2 tensor.
    pub fn mat(&self, name: &str) -> Result<MatRef<'_>, ModelError> {
        let entry = self
            .tensor(name)
            .ok_or(ModelError::Missing("matrix by that name"))?;
        let (rows, cols) = entry.rows_cols()?;
        let elem = element_size(entry.dtype).ok_or(ModelError::BadDtype(
            entry.dtype,
            "matrix element size is not fixed",
        ))?;
        let want = rows
            .checked_mul(cols)
            .and_then(|n| n.checked_mul(elem))
            .ok_or_else(|| ModelError::Shape(format!("{}: size overflow", name)))?;
        let bytes = self.bytes(name)?;
        if bytes.len() < want {
            return Err(ModelError::Shape(format!(
                "{}: payload {} bytes, matrix needs {want}",
                name,
                bytes.len()
            )));
        }
        Ok(MatRef {
            rows,
            cols,
            stride: cols,
            dtype: entry.dtype,
            bytes,
        })
    }

    /// Decode a vector to f32. Accepts f32, bf16 and f16, the dtypes the
    /// loaders use for norms and biases.
    pub fn read_f32(&self, name: &str) -> Result<Vec<f32>, ModelError> {
        let entry = self
            .tensor(name)
            .ok_or(ModelError::Missing("vector by that name"))?;
        let bytes = self.bytes(name)?;
        let count: usize = entry.shape.iter().product();
        let mut out = Vec::with_capacity(count);
        match entry.dtype {
            DType::F32 => {
                let (chunks, _) = bytes.as_chunks::<4>();
                out.extend(
                    chunks
                        .iter()
                        .map(|c| f32::from_bits(u32::from_le_bytes(*c))),
                );
            }
            DType::BF16 => {
                let (chunks, _) = bytes.as_chunks::<2>();
                out.extend(
                    chunks
                        .iter()
                        .map(|c| mcf::bf16_to_f32(u16::from_le_bytes(*c))),
                );
            }
            DType::F16 => {
                let (chunks, _) = bytes.as_chunks::<2>();
                out.extend(
                    chunks
                        .iter()
                        .map(|c| mcf::fp16_to_f32(u16::from_le_bytes(*c))),
                );
            }
            other => return Err(ModelError::BadDtype(other, "read_f32")),
        }
        if out.len() < count {
            return Err(ModelError::Shape(format!(
                "{}: {} values, expected {count}",
                name,
                out.len()
            )));
        }
        out.truncate(count);
        Ok(out)
    }
}

/// Fixed element size in bytes, when the dtype has one. Quantized payloads are
/// block-encoded and have no per-element size.
pub fn element_size(dtype: DType) -> Option<usize> {
    match dtype {
        DType::F64 | DType::I64 | DType::U64 => Some(8),
        DType::F32 | DType::I32 | DType::U32 => Some(4),
        DType::F16 | DType::BF16 | DType::I16 | DType::U16 => Some(2),
        DType::I8 | DType::U8 => Some(1),
        _ => None,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn model_dir() -> String {
        std::env::var("MANTLE_MCF_DIR").unwrap_or_else(|_| "/work/models/mcf".to_string())
    }

    fn open(name: &str) -> Option<ModelFile> {
        let path = Path::new(&model_dir()).join(name);
        if !path.exists() {
            return None;
        }
        Some(ModelFile::map(&path).expect("map model"))
    }

    #[test]
    fn maps_qwen3_bf16_tensor_table() {
        let Some(model) = open("Qwen3-0.6B.mcf") else {
            return;
        };
        assert_eq!(model.tensor_count(), 311);
        let embed = model.tensor("model.embed_tokens.weight").unwrap();
        assert_eq!(embed.dtype, DType::BF16);
        assert_eq!(embed.shape, vec![151936, 1024]);
        let mat = model.mat("model.embed_tokens.weight").unwrap();
        assert_eq!((mat.rows, mat.cols), (151936, 1024));
        assert_eq!(mat.bytes.len(), 151936 * 1024 * 2);
    }

    #[test]
    fn maps_quantized_tensor_table() {
        let Some(model) = open("Qwen3-0.6B.k4.mcf") else {
            return;
        };
        let w = model
            .tensor("model.layers.0.self_attn.q_proj.weight")
            .unwrap();
        assert_eq!(w.dtype, DType::K4);
        assert_eq!(w.shape, vec![2048, 1024]);
        // Quantized payloads have no per-element size.
        assert_eq!(element_size(w.dtype), None);
    }

    #[test]
    fn mat_view_shares_the_mapping() {
        let Some(model) = open("Qwen3-0.6B.mcf") else {
            return;
        };
        let mat = Mat::from_model(&model, "model.embed_tokens.weight").unwrap();
        assert_eq!(mat.rows_cols(), (151936, 1024));
        assert_eq!(mat.raw().len(), 151936 * 1024 * 2);
        // Zero-copy: the view points into the same mapping the model holds.
        assert!(std::ptr::eq(
            mat.raw().as_ptr(),
            model.bytes("model.embed_tokens.weight").unwrap().as_ptr()
        ));
    }

    #[test]
    fn reads_norm_vector_in_each_float_dtype() {
        let Some(model) = open("Qwen3-0.6B.mcf") else {
            return;
        };
        let norm = model.read_f32("model.norm.weight").unwrap();
        assert_eq!(norm.len(), 1024);
        assert!(norm.iter().all(|v| v.is_finite()));
        assert!(norm.iter().any(|&v| v != 0.0));
    }

    #[test]
    fn row_slices_share_the_mapping() {
        let Some(model) = open("Qwen3-0.6B.mcf") else {
            return;
        };
        let mat = Mat::from_model(&model, "model.layers.0.self_attn.q_proj.weight").unwrap();
        let half = mat.rows / 2;
        let gate = mat.slice_rows(0, half).unwrap();
        let up = mat.slice_rows(half, mat.rows).unwrap();
        assert_eq!(gate.rows, half);
        assert_eq!(up.rows, mat.rows - half);
        assert_eq!(gate.stride, mat.stride);
        // Both halves point into the original payload, which points into the
        // mapping; slicing copies nothing.
        assert!(std::ptr::eq(gate.raw().as_ptr(), mat.raw().as_ptr()));
        assert_eq!(up.raw(), &mat.raw()[gate.raw().len()..]);
        assert!(std::ptr::eq(
            mat.raw().as_ptr(),
            model
                .bytes("model.layers.0.self_attn.q_proj.weight")
                .unwrap()
                .as_ptr()
        ));
    }

    #[test]
    fn quantized_view_is_zero_copy() {
        let Some(model) = open("Qwen3-0.6B.k4.mcf") else {
            return;
        };
        let mat = Mat::from_model_raw(&model, "model.layers.0.self_attn.q_proj.weight").unwrap();
        assert_eq!((mat.rows, mat.cols), (2048, 1024));
        assert_eq!(
            mat.raw().as_ptr(),
            model
                .bytes("model.layers.0.self_attn.q_proj.weight")
                .unwrap()
                .as_ptr()
        );
    }

    #[test]
    fn mapped_and_file_backed_reads_agree() {
        let path = Path::new(&model_dir()).join("Qwen3-0.6B.mcf");
        if !path.exists() {
            return;
        }
        let mapped = ModelFile::map(&path).unwrap();
        let file = File::open(&path).unwrap();
        let section = file.section(SectionType::TENSOR_INDEX).unwrap();
        let index_bytes = file.read_section(section).unwrap();
        let index = TensorIndex::parse(&index_bytes).unwrap();
        let entry = mapped.tensor("model.norm.weight").unwrap();
        let i = index.find("model.norm.weight").unwrap();
        let direct = index.read_tensor_data(&file, i).unwrap();
        assert_eq!(mapped.bytes("model.norm.weight").unwrap(), &direct[..]);
        assert_eq!(direct.len() as u64, entry.len);
    }
}
