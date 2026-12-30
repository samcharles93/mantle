//! Read-only model file access over a memory map.
//!
//! The engine needs tensor payloads as borrowed slices so a matvec can read a
//! weight row straight out of the mapped container. `mcf::File::map` provides
//! that; this module turns its tensor index into an owned table and adds typed
//! accessors for the weight and norm dtypes the runtimes use.

use std::collections::HashMap;
use std::ops::Range;
use std::path::Path;
use std::sync::{Arc, Mutex};

use mantle_kernels::gemm::layout::{Family, quant_layout};
use mantle_kernels::gemm::quant::{BuiltPacked4x8, BuiltQuantCache};
use mcf::{
    ContainerSet, DType, File, Section, SectionType, TQ_SUPER_BYTES, TensorIndex, tc_block_bytes,
};
#[cfg(unix)]
use memmap2::Advice;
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
    /// 0-based shard index in a split container set (0 for single-file).
    pub shard: u32,
    /// Absolute file offset of the payload within `shard`.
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

/// A mapped model container (single-file or split set) and its tensor table.
/// Key for deduplicating built quant caches across aliased tensor entries that
/// reference the same payload slice in a container.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub(crate) struct QuantCacheKey {
    pub shard: u32,
    pub offset: u64,
    pub len: u64,
    pub dtype: DType,
    pub rows: usize,
    pub cols: usize,
}

#[derive(Default)]
struct QuantCachePool {
    quant: HashMap<QuantCacheKey, Arc<BuiltQuantCache>>,
    packed4: HashMap<QuantCacheKey, Arc<BuiltPacked4x8>>,
}

pub struct ModelFile {
    mappings: Vec<Arc<Mmap>>,
    tensors: Vec<TensorEntry>,
    by_name: HashMap<String, usize>,
    /// The `TensorData` section bounds for each shard that every tensor payload must lie in.
    data_sections: Vec<Option<Section>>,
    /// The primary shard's section directory, so a caller can read a resource
    /// section (the processor config, for one) without opening the container a second time.
    sections: Vec<Section>,
    /// Load-time pool sharing built quant caches across aliased tensors with
    /// identical `(shard, offset, len, dtype, rows, cols)`.
    quant_pool: Mutex<QuantCachePool>,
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

    fn bytes_in(&self, range: Range<usize>) -> &[u8] {
        &self.bytes()[range]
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
        let range = model.tensor_range(entry)?;
        let len = range.len();
        if len != want {
            return Err(ModelError::Shape(format!(
                "{name}: payload {len} bytes, matrix needs {want}"
            )));
        }
        Ok(Self {
            rows,
            cols,
            stride: cols,
            dtype: entry.dtype,
            backing: MatBacking::Mapped(Arc::clone(model.mapping_for(entry)?)),
            range,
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

    /// Build a matrix over an owned payload of any rank-2 dtype, including
    /// block-encoded ones, validated against the dtype's layout like
    /// [`Mat::from_model_raw`].
    ///
    /// For a weight built in memory rather than read from a container, such as
    /// a candidate quantisation swapped into a loaded model.
    pub fn from_owned_raw(
        rows: usize,
        cols: usize,
        dtype: DType,
        data: Vec<u8>,
    ) -> Result<Self, ModelError> {
        if rows == 0 || cols == 0 {
            return Err(ModelError::Shape("owned matrix has an empty shape".into()));
        }
        let wanted = mcf::expected_tensor_size(&[rows as u64, cols as u64], dtype)?;
        if data.len() as u64 != wanted {
            return Err(ModelError::Shape(format!(
                "owned matrix is {} bytes, [{rows},{cols}] {dtype} needs {wanted}",
                data.len()
            )));
        }
        let len = data.len();
        Ok(Self {
            rows,
            cols,
            stride: cols,
            dtype,
            backing: MatBacking::Owned(Arc::new(data)),
            range: 0..len,
        })
    }

    /// Build a view over a rank-3 tensor, flattening the leading dimensions
    /// into rows. The last dimension is the column count.
    ///
    /// Stacked expert tensors are `[experts, rows, cols]`; the expert loop
    /// slices contiguous row ranges out of this view. A block-encoded
    /// payload (nq4) is coded row by row over the flattened matrix, so an
    /// expert is a row range of it too.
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
        // A block-encoded stack is laid out as the `[experts * rows, cols]`
        // matrix, so its size comes from the container's geometry.
        let want = match element_size(entry.dtype) {
            Some(elem) => rows
                .checked_mul(cols)
                .and_then(|n| n.checked_mul(elem))
                .ok_or_else(|| ModelError::Shape(format!("{name}: size overflow")))?,
            None => {
                let shape: Vec<u64> = entry.shape.iter().map(|&d| d as u64).collect();
                usize::try_from(mcf::expected_tensor_size(&shape, entry.dtype)?)
                    .map_err(|_| ModelError::Shape(format!("{name}: size overflow")))?
            }
        };
        let range = model.tensor_range(entry)?;
        let len = range.len();
        if len != want {
            return Err(ModelError::Shape(format!(
                "{name}: payload {len} bytes, matrix needs {want}"
            )));
        }
        Ok(Self {
            rows,
            cols,
            stride: cols,
            dtype: entry.dtype,
            backing: MatBacking::Mapped(Arc::clone(model.mapping_for(entry)?)),
            range,
        })
    }

    /// Build a view over any rank-2 tensor payload, including quantized dtypes.
    ///
    /// [`Mat::from_model`] requires a fixed element size; this entry point is
    /// for block-encoded payloads whose length is validated against the
    /// container's dtype geometry. The view still borrows the mapping, so
    /// nothing is copied.
    pub fn from_model_raw(model: &ModelFile, name: &str) -> Result<Self, ModelError> {
        let entry = model
            .tensor(name)
            .ok_or(ModelError::Missing("matrix by that name"))?;
        let (rows, cols) = entry.rows_cols()?;
        if rows == 0 || cols == 0 {
            return Err(ModelError::Shape(format!("{name}: empty shape")));
        }
        let range = model.tensor_range(entry)?;
        let shape_u64: Vec<u64> = entry.shape.iter().map(|&d| d as u64).collect();
        let wanted = mcf::expected_tensor_size(&shape_u64, entry.dtype)?;
        if entry.len != wanted {
            return Err(ModelError::Shape(format!(
                "{name}: payload {} bytes, expected {wanted}",
                entry.len
            )));
        }
        Ok(Self {
            rows,
            cols,
            stride: cols,
            dtype: entry.dtype,
            backing: MatBacking::Mapped(Arc::clone(model.mapping_for(entry)?)),
            range,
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
        let count = entry
            .shape
            .iter()
            .try_fold(1usize, |acc, &d| acc.checked_mul(d))
            .ok_or_else(|| ModelError::Shape(format!("{name}: shape product overflow")))?;
        let target_count = rows
            .checked_mul(cols)
            .ok_or_else(|| ModelError::Shape(format!("{name}: target shape overflow")))?;
        if count != target_count {
            return Err(ModelError::Shape(format!(
                "{name}: {:?} holds {count} values, shape [{rows},{cols}] needs {target_count}",
                entry.shape,
            )));
        }
        let want = count
            .checked_mul(elem)
            .ok_or_else(|| ModelError::Shape(format!("{name}: size overflow")))?;
        let range = model.tensor_range(entry)?;
        let len = range.len();
        if len != want {
            return Err(ModelError::Shape(format!(
                "{name}: payload {len} bytes, shape [{rows},{cols}] needs {want}"
            )));
        }
        Ok(Self {
            rows,
            cols,
            stride: cols,
            dtype: entry.dtype,
            backing: MatBacking::Mapped(Arc::clone(model.mapping_for(entry)?)),
            range,
        })
    }

    /// Build a zero-copy `[rows, cols]` matrix view over a dense convolution
    /// kernel whose declared shape equals `expected_shape`, flattening all axes
    /// past axis 0 into `cols`.
    pub fn from_model_conv_as_mat(
        model: &ModelFile,
        name: &str,
        expected_shape: &[usize],
    ) -> Result<Self, ModelError> {
        if expected_shape.len() < 2 || expected_shape.contains(&0) {
            return Err(ModelError::Shape(format!(
                "{name}: expected shape {expected_shape:?} must have rank >= 2 and positive dims"
            )));
        }
        let entry = model
            .tensor(name)
            .ok_or(ModelError::Missing("matrix by that name"))?;
        if entry.shape != expected_shape {
            return Err(ModelError::Shape(format!(
                "{name}: shape {:?}, expected {expected_shape:?}",
                entry.shape
            )));
        }
        let elem = match entry.dtype {
            DType::F32 | DType::F16 | DType::BF16 => element_size(entry.dtype).ok_or(
                ModelError::BadDtype(entry.dtype, "conv-as-mat needs a fixed element size"),
            )?,
            other => {
                return Err(ModelError::BadDtype(
                    other,
                    "conv-as-mat supports only F32, F16, and BF16",
                ));
            }
        };
        let rows = expected_shape[0];
        let cols = expected_shape[1..]
            .iter()
            .try_fold(1usize, |acc, &d| acc.checked_mul(d))
            .ok_or_else(|| ModelError::Shape(format!("{name}: column count overflow")))?;
        let want = rows
            .checked_mul(cols)
            .and_then(|n| n.checked_mul(elem))
            .ok_or_else(|| ModelError::Shape(format!("{name}: size overflow")))?;
        let range = model.tensor_range(entry)?;
        let len = range.len();
        if len != want {
            return Err(ModelError::Shape(format!(
                "{name}: payload {len} bytes, shape {expected_shape:?} needs {want}"
            )));
        }
        Ok(Self {
            rows,
            cols,
            stride: cols,
            dtype: entry.dtype,
            backing: MatBacking::Mapped(Arc::clone(model.mapping_for(entry)?)),
            range,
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
        self.backing.bytes_in(self.range.clone())
    }

    /// The underlying memory mapping and payload byte range when this matrix is
    /// backed by a mapped container, or `None` for an owned copy.
    pub fn mapped_range(&self) -> Option<(&Arc<Mmap>, Range<usize>)> {
        match &self.backing {
            MatBacking::Mapped(mapping) => Some((mapping, self.range.clone())),
            MatBacking::Owned(_) => None,
        }
    }

    /// Payload-relative byte planes touched by each row of this matrix, or
    /// `None` if the dtype has no supported row-gather layout.
    pub fn row_byte_layout(&self) -> Option<RowByteLayout> {
        RowByteLayout::for_mat(self)
    }

    /// Advise the OS about access patterns over this matrix's mapped payload.
    /// Owned matrices and empty ranges are no-ops.
    #[cfg(unix)]
    pub fn advise(&self, advice: Advice) -> std::io::Result<()> {
        let Some((mapping, range)) = self.mapped_range() else {
            return Ok(());
        };
        if range.is_empty() {
            return Ok(());
        }
        mapping.advise_range(advice, range.start, range.len())
    }
}

/// One contiguous payload-relative byte plane touched when reading a matrix row.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct RowPlane {
    /// Byte offset of row 0 in this plane, relative to the matrix payload start.
    pub base: usize,
    /// Distance in bytes between consecutive rows in this plane.
    pub stride: usize,
    /// Bytes read for a single row in this plane.
    pub len: usize,
}

impl RowPlane {
    /// Mapping-relative byte range for `row` inside a matrix whose payload
    /// occupies `payload_range`, or `None` on overflow or out-of-bounds.
    pub fn mapped_row_range(
        &self,
        payload_range: &Range<usize>,
        row: usize,
    ) -> Option<Range<usize>> {
        let rel_start = self.base.checked_add(row.checked_mul(self.stride)?)?;
        let start = payload_range.start.checked_add(rel_start)?;
        let end = start.checked_add(self.len)?;
        (end <= payload_range.end).then_some(start..end)
    }
}

/// Up to three payload-relative byte planes per row of a [`Mat`].
///
/// Dense matrices touch one contiguous slice per row; block-quantised payloads
/// are structure-of-arrays and touch two (scales + codes) or three
/// (super-scales + sub-scales + codes) disjoint slices per row.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct RowByteLayout {
    planes: [RowPlane; 3],
    count: usize,
}

impl RowByteLayout {
    /// Derive the per-row byte planes of `mat`, matching `embed_row` and
    /// `dequantize_row`.
    pub fn for_mat(mat: &Mat) -> Option<Self> {
        let zero = RowPlane {
            base: 0,
            stride: 0,
            len: 0,
        };
        if let Some(elem) = element_size(mat.dtype) {
            let stride = mat.stride.checked_mul(elem)?;
            let len = mat.cols.checked_mul(elem)?;
            return Some(Self {
                planes: [
                    RowPlane {
                        base: 0,
                        stride,
                        len,
                    },
                    zero,
                    zero,
                ],
                count: 1,
            });
        }
        let layout = quant_layout(mat.rows, mat.cols, mat.dtype, mat.raw().len()).ok()?;
        let bpr = layout.blocks_per_row;
        match layout.family {
            Family::Q => {
                let scale_len = bpr.checked_mul(2)?;
                let data_len = bpr.checked_mul(layout.block_data_bytes)?;
                Some(Self {
                    planes: [
                        RowPlane {
                            base: layout.scale_off,
                            stride: scale_len,
                            len: scale_len,
                        },
                        RowPlane {
                            base: layout.data_off,
                            stride: data_len,
                            len: data_len,
                        },
                        zero,
                    ],
                    count: 2,
                })
            }
            Family::K => {
                let super_len = bpr.div_ceil(8).checked_mul(2)?;
                let sub_len = bpr;
                let data_len = bpr.checked_mul(layout.block_data_bytes)?;
                Some(Self {
                    planes: [
                        RowPlane {
                            base: layout.scale_off,
                            stride: super_len,
                            len: super_len,
                        },
                        RowPlane {
                            base: layout.sub_scale_off,
                            stride: sub_len,
                            len: sub_len,
                        },
                        RowPlane {
                            base: layout.data_off,
                            stride: data_len,
                            len: data_len,
                        },
                    ],
                    count: 3,
                })
            }
            Family::G | Family::N => {
                let scale_len = layout.groups_per_row.checked_mul(2)?;
                let block_bytes = if layout.family == Family::N {
                    16
                } else {
                    layout.block_data_bytes
                };
                let data_len = bpr.checked_mul(block_bytes)?;
                Some(Self {
                    planes: [
                        RowPlane {
                            base: layout.scale_off,
                            stride: scale_len,
                            len: scale_len,
                        },
                        RowPlane {
                            base: layout.data_off,
                            stride: data_len,
                            len: data_len,
                        },
                        zero,
                    ],
                    count: 2,
                })
            }
            Family::T => {
                let scale_len = layout.groups_per_row.checked_mul(2)?;
                let data_len = bpr.div_ceil(8).checked_mul(TQ_SUPER_BYTES)?;
                Some(Self {
                    planes: [
                        RowPlane {
                            base: layout.scale_off,
                            stride: scale_len,
                            len: scale_len,
                        },
                        RowPlane {
                            base: layout.data_off,
                            stride: data_len,
                            len: data_len,
                        },
                        zero,
                    ],
                    count: 2,
                })
            }
            Family::C => {
                let scale_len = layout.groups_per_row.checked_mul(2)?;
                let data_len = bpr
                    .div_ceil(2)
                    .checked_mul(tc_block_bytes(layout.bits as u32))?;
                Some(Self {
                    planes: [
                        RowPlane {
                            base: layout.scale_off,
                            stride: scale_len,
                            len: scale_len,
                        },
                        RowPlane {
                            base: layout.data_off,
                            stride: data_len,
                            len: data_len,
                        },
                        zero,
                    ],
                    count: 2,
                })
            }
            Family::A => {
                let scale_len = layout.groups_per_row.checked_mul(2)?;
                let data_len = bpr.checked_mul(mcf::AQ4_BLOCK_BYTES)?;
                Some(Self {
                    planes: [
                        RowPlane {
                            base: layout.scale_off,
                            stride: scale_len,
                            len: scale_len,
                        },
                        RowPlane {
                            base: layout.bias_off,
                            stride: scale_len,
                            len: scale_len,
                        },
                        RowPlane {
                            base: layout.data_off,
                            stride: data_len,
                            len: data_len,
                        },
                    ],
                    count: 3,
                })
            }
        }
    }

    pub fn planes(&self) -> &[RowPlane] {
        &self.planes[..self.count]
    }
}

/// A rank-3 stacked expert tensor (`[experts, rows, cols]`) backed by a
/// native `NVFP4`, `MXFP8`, or `MXFP4` payload in the model mapping or an owned
/// buffer.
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
        let range = model.tensor_range(entry)?;
        let shape = want.map(|dim| dim as u64);
        let layout = mcf::native_experts_layout(format, &shape, range.len())
            .map_err(|err| ModelError::Shape(format!("{name}: {err}")))?;
        Ok(Self {
            dtype: entry.dtype,
            layout,
            backing: MatBacking::Mapped(Arc::clone(model.mapping_for(entry)?)),
            range,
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
        self.backing.bytes_in(self.range.clone())
    }

    /// Returns `(codes, scales, factor)` for `expert`, or `None` if `expert`
    /// is out of range.
    pub fn expert_slices(&self, expert: usize) -> Option<(&[u8], &[u8], f32)> {
        let (codes, scales, factors) = self.layout.expert_ranges(expert)?;
        let raw = self.raw();
        let codes = raw.get(codes)?;
        let scales = raw.get(scales)?;
        let factor = match factors.is_empty() {
            true => 1.0,
            false => f32::from_le_bytes(raw.get(factors)?.try_into().ok()?),
        };
        Some((codes, scales, factor))
    }
}

fn native_expert_format(dtype: DType) -> Result<mcf::ExpertFormat, ModelError> {
    match dtype {
        DType::NVFP4 => Ok(mcf::ExpertFormat::NvFp4),
        DType::MXFP8 => Ok(mcf::ExpertFormat::MxFp8),
        DType::MXFP4 => Ok(mcf::ExpertFormat::MxFp4),
        other => Err(ModelError::BadDtype(
            other,
            "not a native stacked expert dtype",
        )),
    }
}

impl ModelFile {
    /// Map a single-file or split container and build its tensor table.
    pub fn map(path: impl AsRef<Path>) -> Result<Self, ModelError> {
        let set = ContainerSet::map(path)?;
        Self::from_container_set(&set)
    }

    /// Build a tensor table from an already-mapped [`mcf::ContainerSet`].
    pub fn from_container_set(set: &ContainerSet) -> Result<Self, ModelError> {
        let primary = set.primary();
        let index = Self::parse_index(primary)?;
        let data_sections = mcf::validate_split_tensor_store(set, &index)?;
        let mut mappings = Vec::with_capacity(set.shard_count() as usize);
        for idx in 0..set.shard_count() {
            let mapped = set
                .mapped_shard(idx)?
                .ok_or(ModelError::Missing("mapped container bytes"))?;
            mappings.push(mapped);
        }
        Self::build(primary, &index, mappings, data_sections)
    }

    /// Build a tensor table from an already-mapped [`mcf::File`] without
    /// reopening the path on disk.
    pub fn from_mcf(file: &File) -> Result<Self, ModelError> {
        let mapping = file
            .mapped()
            .ok_or(ModelError::Missing("mapped container bytes"))?;
        let index = Self::parse_index(file)?;
        let data_section = mcf::validate_tensor_store(file, &index)?;
        Self::build(file, &index, vec![mapping], vec![Some(data_section)])
    }

    fn parse_index(file: &File) -> Result<TensorIndex<'_>, ModelError> {
        let section = file
            .section(SectionType::TENSOR_INDEX)
            .ok_or(ModelError::Missing("tensor index section"))?;
        let max_index = mcf::section_size_limit(SectionType::TENSOR_INDEX).unwrap_or(256 << 20);
        let index_bytes = file.section_data_bounded(section, max_index)?;
        if index_bytes.is_empty() {
            return Err(mcf::McfError::Corrupt("empty tensor index section").into());
        }
        Ok(TensorIndex::parse(index_bytes)?)
    }

    fn build(
        primary: &File,
        index: &TensorIndex<'_>,
        mappings: Vec<Arc<Mmap>>,
        data_sections: Vec<Option<Section>>,
    ) -> Result<Self, ModelError> {
        let mut tensors = Vec::with_capacity(index.count());
        for i in 0..index.count() {
            let entry = index.entry(i)?;
            let shape = index
                .shape(i)?
                .into_iter()
                .map(|d| {
                    if d == 0 {
                        return Err(ModelError::Shape(format!("tensor {i}: invalid dim 0")));
                    }
                    usize::try_from(d).map_err(|_| {
                        ModelError::Shape(format!("tensor {i}: dimension {d} too large"))
                    })
                })
                .collect::<Result<Vec<_>, _>>()?;
            tensors.push(TensorEntry {
                name: index.name(i)?.to_owned(),
                dtype: entry.dtype,
                shape,
                shard: entry.shard_index,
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
            mappings,
            tensors,
            by_name,
            data_sections,
            sections: primary.sections().to_vec(),
            quant_pool: Mutex::new(QuantCachePool::default()),
        })
    }

    pub(crate) fn shared_quant_cache<E>(
        &self,
        key: QuantCacheKey,
        build: impl FnOnce() -> Result<BuiltQuantCache, E>,
    ) -> Result<Arc<BuiltQuantCache>, E> {
        {
            let pool = self.quant_pool.lock().expect("quant cache pool poisoned");
            if let Some(existing) = pool.quant.get(&key) {
                return Ok(Arc::clone(existing));
            }
        }
        let built = Arc::new(build()?);
        let mut pool = self.quant_pool.lock().expect("quant cache pool poisoned");
        Ok(Arc::clone(pool.quant.entry(key).or_insert(built)))
    }

    pub(crate) fn shared_packed4<E>(
        &self,
        key: QuantCacheKey,
        build: impl FnOnce() -> Result<BuiltPacked4x8, E>,
    ) -> Result<Arc<BuiltPacked4x8>, E> {
        {
            let pool = self.quant_pool.lock().expect("quant cache pool poisoned");
            if let Some(existing) = pool.packed4.get(&key) {
                return Ok(Arc::clone(existing));
            }
        }
        let built = Arc::new(build()?);
        let mut pool = self.quant_pool.lock().expect("quant cache pool poisoned");
        Ok(Arc::clone(pool.packed4.entry(key).or_insert(built)))
    }

    fn mapping_for(&self, entry: &TensorEntry) -> Result<&Arc<Mmap>, ModelError> {
        self.mappings.get(entry.shard as usize).ok_or_else(|| {
            ModelError::Shape(format!("{}: shard {} missing", entry.name, entry.shard))
        })
    }

    /// Validates that `entry` lies inside `TensorData` and its shard's mapped
    /// buffer, returning its byte range in that shard's mapping.
    fn tensor_range(&self, entry: &TensorEntry) -> Result<Range<usize>, ModelError> {
        let data_section = self
            .data_sections
            .get(entry.shard as usize)
            .and_then(|s| s.as_ref())
            .ok_or_else(|| {
                ModelError::Shape(format!(
                    "{}: missing TensorData in shard {}",
                    entry.name, entry.shard
                ))
            })?;
        let mapping = self.mapping_for(entry)?;
        mcf::validate_tensor_range(entry.offset, entry.len, data_section)?;
        let start = usize::try_from(entry.offset)
            .map_err(|_| ModelError::Shape(format!("{}: offset too large", entry.name)))?;
        let len = usize::try_from(entry.len)
            .map_err(|_| ModelError::Shape(format!("{}: length too large", entry.name)))?;
        let end = start
            .checked_add(len)
            .ok_or_else(|| ModelError::Shape(format!("{}: range overflow", entry.name)))?;
        if end > mapping.len() {
            return Err(ModelError::Shape(format!(
                "{}: payload out of range",
                entry.name
            )));
        }
        Ok(start..end)
    }

    pub fn mapping(&self) -> &Arc<Mmap> {
        &self.mappings[0]
    }

    /// Borrowed payload of the first section of `ty`, or `None` when the
    /// container does not carry it or it exceeds its metadata safety cap.
    pub fn section_bytes(&self, ty: SectionType) -> Option<&[u8]> {
        let section = self.sections.iter().find(|section| section.ty == ty)?;
        if let Some(limit) = mcf::section_size_limit(ty)
            && section.size > limit
        {
            return None;
        }
        let start = usize::try_from(section.offset).ok()?;
        let len = usize::try_from(section.size).ok()?;
        self.mappings[0].get(start..start.checked_add(len)?)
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
        let range = self.tensor_range(entry)?;
        self.mapping_for(entry)?
            .get(range)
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
        if bytes.len() != want {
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
        let shape_u64: Vec<u64> = entry.shape.iter().map(|&d| d as u64).collect();
        let wanted = mcf::expected_tensor_size(&shape_u64, entry.dtype)?;
        if entry.len != wanted {
            return Err(ModelError::Shape(format!(
                "{name}: payload {} bytes, expected {wanted}",
                entry.len
            )));
        }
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
    dtype.element_size()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[cfg(feature = "full-parity")]
    fn model_dir() -> String {
        std::env::var("MANTLE_MCF_DIR").unwrap_or_else(|_| "/work/models/mcf".to_string())
    }

    #[cfg(feature = "full-parity")]
    fn open(name: &str) -> Option<ModelFile> {
        let path = Path::new(&model_dir()).join(name);
        if !path.exists() {
            return None;
        }
        Some(ModelFile::map(&path).expect("map model"))
    }

    #[cfg(feature = "full-parity")]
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

    #[cfg(feature = "full-parity")]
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

    #[cfg(feature = "full-parity")]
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

    #[cfg(feature = "full-parity")]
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

    #[cfg(feature = "full-parity")]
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

    #[cfg(feature = "full-parity")]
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

    #[cfg(feature = "full-parity")]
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

    fn write_test_mcf(
        name: &str,
        flags: u64,
        with_data: bool,
        data_bytes: &[u8],
        make_records: impl FnOnce(u64) -> Vec<mcf::TensorIndexRecord>,
    ) -> std::path::PathBuf {
        let dir = std::env::temp_dir().join(format!(
            "mantle-model-validate-{name}-{}",
            std::process::id()
        ));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).expect("mkdir");
        let path = dir.join("test.mcf");
        let mut writer =
            mcf::Writer::new(std::fs::File::create(&path).expect("create")).expect("writer");
        if flags != 0 {
            writer.add_flags(flags).expect("flags");
        }
        let data_off = if with_data {
            let mut td = writer
                .begin_section(SectionType::TENSOR_DATA, 1)
                .expect("begin data");
            td.align(64).expect("align64");
            let off = td.current_abs_offset().expect("off");
            td.write_all(data_bytes).expect("write data");
            td.end().expect("end data");
            off
        } else {
            0
        };
        let records = make_records(data_off);
        let idx_bytes = mcf::encode_tensor_index_section(&records).expect("encode index");
        writer
            .write_section(
                SectionType::TENSOR_INDEX,
                mcf::TENSOR_INDEX_VERSION,
                &idx_bytes,
            )
            .expect("write index");
        writer.finalise().expect("finalise");
        path
    }

    #[test]
    fn map_rejects_missing_tensor_data_section() {
        let path = write_test_mcf("no-data", 0, false, &[], |_| {
            vec![mcf::TensorIndexRecord {
                name: "w".to_string(),
                dtype: DType::F32,
                shape: vec![4],
                shard_index: 0,
                data_off: 0,
                data_size: 16,
            }]
        });
        let err = ModelFile::map(&path).err().expect("missing TensorData");
        assert!(err.to_string().contains("missing tensor data"), "{err}");
        let _ = std::fs::remove_dir_all(path.parent().unwrap());
    }

    #[test]
    fn map_rejects_quant_tensor_without_aligned64_flag() {
        let shape = vec![2u64, 64u64];
        let payload_len = mcf::quant_payload_size(&shape, DType::Q8).unwrap() as usize;
        let path = write_test_mcf("no-flag", 0, true, &vec![0u8; payload_len], |off| {
            vec![mcf::TensorIndexRecord {
                name: "q".to_string(),
                dtype: DType::Q8,
                shape,
                shard_index: 0,
                data_off: off,
                data_size: payload_len as u64,
            }]
        });
        let err = ModelFile::map(&path).err().expect("missing aligned64 flag");
        assert!(err.to_string().contains("FlagTensorDataAligned64"), "{err}");
        let _ = std::fs::remove_dir_all(path.parent().unwrap());
    }

    #[test]
    fn bytes_rejects_tensor_offset_outside_tensor_data_section() {
        let path = write_test_mcf("oob-section", 0, true, &[0u8; 16], |_| {
            vec![mcf::TensorIndexRecord {
                name: "hdr".to_string(),
                dtype: DType::F32,
                shape: vec![4],
                shard_index: 0,
                data_off: 0,
                data_size: 16,
            }]
        });
        let err = ModelFile::map(&path).err().expect("offset in header");
        assert!(err.to_string().contains("out of bounds"), "{err}");
        let _ = std::fs::remove_dir_all(path.parent().unwrap());
    }

    #[test]
    fn mat_rejects_mismatched_dense_payload_size() {
        let path = write_test_mcf("bad-dense-len", 0, true, &[0u8; 32], |off| {
            vec![mcf::TensorIndexRecord {
                name: "w".to_string(),
                dtype: DType::F32,
                shape: vec![2, 2],
                shard_index: 0,
                data_off: off,
                data_size: 20,
            }]
        });
        let err = ModelFile::map(&path).err().expect("mismatched dense size");
        assert!(err.to_string().contains("size mismatch"), "{err}");
        let _ = std::fs::remove_dir_all(path.parent().unwrap());
    }

    #[test]
    fn owned_raw_views_read_only_their_payload_range() {
        let payload = (0..32u8).collect::<Vec<_>>();
        let mat = Mat::from_owned(2, 4, DType::F32, payload.clone()).expect("owned mat");
        assert_eq!(mat.raw(), payload.as_slice());

        let second = mat.slice_rows(1, 2).expect("second row");
        assert_eq!(second.raw(), &payload[16..]);
    }

    #[test]
    fn row_byte_layout_covers_dense_and_quant_families() {
        let dense = Mat::from_owned(4, 128, DType::BF16, vec![0; 4 * 128 * 2]).expect("bf16");
        let layout = dense.row_byte_layout().expect("dense layout");
        assert_eq!(layout.planes().len(), 1);
        assert_eq!(
            layout.planes()[0],
            RowPlane {
                base: 0,
                stride: 256,
                len: 256,
            }
        );

        let nq4_dtype = mcf::nq_dtype(32).expect("nq4-32");
        let nq4_len = mcf::expected_tensor_size(&[4, 128], nq4_dtype).expect("nq4") as usize;
        let nq4 = Mat::from_owned_raw(4, 128, nq4_dtype, vec![0; nq4_len]).expect("nq4 mat");
        let nq_layout = nq4.row_byte_layout().expect("nq4 layout");
        assert_eq!(nq_layout.planes().len(), 2);
        // 4 groups of 32 per row * 2 bytes bf16 scale = 8 bytes; 4 blocks * 16 bytes = 64 bytes.
        assert_eq!(nq_layout.planes()[0].len, 8);
        assert_eq!(nq_layout.planes()[1].len, 64);
        assert_eq!(
            nq_layout.planes()[0].mapped_row_range(&(1000..1000 + nq4_len), 3),
            Some(1024..1032)
        );
        assert_eq!(
            nq_layout.planes()[1].mapped_row_range(&(1000..1000 + nq4_len), 4),
            None
        );

        let k4_len = mcf::expected_tensor_size(&[4, 128], DType::K4).expect("k4") as usize;
        let k4 = Mat::from_owned_raw(4, 128, DType::K4, vec![0; k4_len]).expect("k4 mat");
        let k4_layout = k4.row_byte_layout().expect("k4 layout");
        assert_eq!(k4_layout.planes().len(), 3);
        assert_eq!(k4_layout.planes()[0].len, 2);
        assert_eq!(k4_layout.planes()[1].len, 4);
        assert_eq!(k4_layout.planes()[2].len, 64);
    }
}
