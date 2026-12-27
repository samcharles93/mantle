//! Device-resident weights: layouts, upload, raw quantised regions and embedding gathers.

use super::*;

/// How a resident matrix is laid out on device.
#[derive(Clone, Copy, Debug, Hash, PartialEq, Eq)]
pub(super) enum ResidentLayout {
    /// The container's BF16 bytes, unchanged.
    DenseBf16,
    /// f32 bytes, unchanged.
    DenseF32,
    /// Dequantized int8 codes (`rows * blocks_per_row * 32`) and one f32 scale
    /// per 32-element block.
    CachedInt8 { blocks_per_row: usize },
    /// The raw `q4` payload: f16 scales and 16-byte packed blocks.
    RawQ4 { blocks_per_row: usize },
    /// The raw `k4` payload: f16 super scales, u8 sub scales and 16-byte packed
    /// blocks.
    RawK4 { blocks_per_row: usize },
    /// The raw `k6` payload: f16 super scales, u8 sub scales and 24-byte packed
    /// blocks.
    RawK6 { blocks_per_row: usize },
    /// A raw level-table payload (`nq4`, `tq`): bf16 scales per group of
    /// columns and the packed indices.
    RawTable {
        blocks_per_row: usize,
        format: TableFormat,
    },
    /// A raw asymmetric 4-bit payload (`aq4-256`, `aq4m-32`): f16 group scales,
    /// f16 group biases (stored in `sub_scales`), and 16-byte packed blocks.
    RawAq4 {
        blocks_per_row: usize,
        group: usize,
        form: mcf::AqForm,
    },
}

impl ResidentLayout {
    pub(super) fn tag(self) -> u8 {
        match self {
            Self::DenseBf16 => 1,
            Self::DenseF32 => 2,
            Self::CachedInt8 { .. } => 3,
            Self::RawQ4 { .. } => 4,
            Self::RawK4 { .. } => 5,
            Self::RawK6 { .. } => 8,
            Self::RawTable { format, .. } if format.wants_rht64() => 7,
            Self::RawTable { .. } => 6,
            Self::RawAq4 {
                form: mcf::AqForm::Offset,
                ..
            } => 9,
            Self::RawAq4 {
                form: mcf::AqForm::Min,
                ..
            } => 10,
        }
    }

    pub(super) fn blocks_per_row(self) -> Option<usize> {
        match self {
            Self::CachedInt8 { blocks_per_row }
            | Self::RawQ4 { blocks_per_row }
            | Self::RawK4 { blocks_per_row }
            | Self::RawK6 { blocks_per_row }
            | Self::RawTable { blocks_per_row, .. }
            | Self::RawAq4 { blocks_per_row, .. } => Some(blocks_per_row),
            _ => None,
        }
    }
}

/// The device buffers behind one resident matrix.
#[derive(Clone)]
pub(super) struct ResidentBuffers {
    pub(super) primary: Rc<DeviceBuffer>,
    /// f32 per-block scales (int8 cache), f16 block scales (q4), f16 super
    /// scales (k4) or bf16 group scales (nq4, tq).
    pub(super) scales: Option<Rc<DeviceBuffer>>,
    /// k4 per-block u8 sub scales.
    pub(super) sub_scales: Option<Rc<DeviceBuffer>>,
}

/// One matrix resident on device.
#[derive(Clone)]
pub(super) struct Resident {
    pub(super) name: String,
    pub(super) layout: ResidentLayout,
    pub(super) rows: usize,
    pub(super) cols: usize,
    pub(super) stride: usize,
    pub(super) buffers: ResidentBuffers,
}

impl Resident {
    pub(super) fn new(
        name: &str,
        layout: ResidentLayout,
        rows: usize,
        cols: usize,
        stride: usize,
        buffers: ResidentBuffers,
    ) -> Self {
        Self {
            name: name.to_string(),
            layout,
            rows,
            cols,
            stride,
            buffers,
        }
    }

    pub(super) fn cached_int8(&self) -> Option<(&DeviceBuffer, &DeviceBuffer, usize)> {
        match self.layout {
            ResidentLayout::CachedInt8 { blocks_per_row } => {
                let scales = self.buffers.scales.as_deref()?;
                Some((&self.buffers.primary, scales, blocks_per_row))
            }
            _ => None,
        }
    }

    pub(super) fn raw_k4(&self) -> Option<(&DeviceBuffer, &DeviceBuffer, &DeviceBuffer, usize)> {
        match self.layout {
            ResidentLayout::RawK4 { blocks_per_row } => {
                let super_scales = self.buffers.scales.as_deref()?;
                let sub_scales = self.buffers.sub_scales.as_deref()?;
                Some((
                    &self.buffers.primary,
                    super_scales,
                    sub_scales,
                    blocks_per_row,
                ))
            }
            _ => None,
        }
    }

    pub(super) fn raw_k6(&self) -> Option<(&DeviceBuffer, &DeviceBuffer, &DeviceBuffer, usize)> {
        match self.layout {
            ResidentLayout::RawK6 { blocks_per_row } => {
                let super_scales = self.buffers.scales.as_deref()?;
                let sub_scales = self.buffers.sub_scales.as_deref()?;
                Some((
                    &self.buffers.primary,
                    super_scales,
                    sub_scales,
                    blocks_per_row,
                ))
            }
            _ => None,
        }
    }

    pub(super) fn raw_table(&self) -> Option<(&DeviceBuffer, &DeviceBuffer, usize, TableFormat)> {
        match self.layout {
            ResidentLayout::RawTable {
                blocks_per_row,
                format,
            } => {
                let scales = self.buffers.scales.as_deref()?;
                Some((&self.buffers.primary, scales, blocks_per_row, format))
            }
            _ => None,
        }
    }

    pub(super) fn raw_aq4(
        &self,
    ) -> Option<(
        &DeviceBuffer,
        &DeviceBuffer,
        &DeviceBuffer,
        usize,
        usize,
        mcf::AqForm,
    )> {
        match self.layout {
            ResidentLayout::RawAq4 {
                blocks_per_row,
                group,
                form,
            } => {
                let scales = self.buffers.scales.as_deref()?;
                let bias = self.buffers.sub_scales.as_deref()?;
                Some((
                    &self.buffers.primary,
                    scales,
                    bias,
                    blocks_per_row,
                    group,
                    form,
                ))
            }
            _ => None,
        }
    }

    pub(crate) fn bf16_matrix(&self) -> Option<(&DeviceBuffer, usize, usize)> {
        (self.layout == ResidentLayout::DenseBf16 && self.stride == self.cols).then_some((
            &self.buffers.primary,
            self.rows,
            self.cols,
        ))
    }

    pub(crate) fn f32_matrix(&self) -> Option<(&DeviceBuffer, usize, usize)> {
        (self.layout == ResidentLayout::DenseF32 && self.stride == self.cols).then_some((
            &self.buffers.primary,
            self.rows,
            self.cols,
        ))
    }

    /// `out = W * x`. `x` must hold at least `self.cols` elements, `out` at
    /// least `self.rows`, and `bf16` at least `self.cols` (only written for
    /// BF16 weights).
    pub(super) fn capture_input(
        &self,
        cuda: &Cuda,
        x: &DeviceBuffer,
        n: usize,
    ) -> Result<(), DeviceError> {
        if mantle_engine::taps::is_wanted(&self.name) {
            let mut rows = vec![0.0; n * self.cols];
            x.download_f32_prefix(cuda, &mut rows)?;
            mantle_engine::taps::record_batch(&self.name, &rows, n, self.cols);
        }
        Ok(())
    }

    pub(super) fn matvec(
        &self,
        cuda: &Cuda,
        blas: &Blas,
        out: &mut DeviceBuffer,
        x: &DeviceBuffer,
        bf16: &mut DeviceBuffer,
    ) -> Result<(), DeviceError> {
        if x.len() < self.cols {
            return Err(shape(
                &self.name,
                format!(
                    "input has {} elements, weight has {} columns",
                    x.len(),
                    self.cols
                ),
            ));
        }
        if out.len() < self.rows {
            return Err(shape(
                &self.name,
                format!(
                    "output has {} elements, weight has {} rows",
                    out.len(),
                    self.rows
                ),
            ));
        }
        self.capture_input(cuda, x, 1)?;
        match self.layout {
            ResidentLayout::DenseBf16 => {
                convert_activation(cuda, bf16, x, self)?;
                blas.matvec_bf16(
                    out,
                    &self.buffers.primary,
                    bf16,
                    self.rows,
                    self.cols,
                    self.stride,
                )?;
            }
            ResidentLayout::DenseF32 => {
                blas.matvec_f32(
                    out,
                    &self.buffers.primary,
                    x,
                    self.rows,
                    self.cols,
                    self.stride,
                )?;
            }
            ResidentLayout::CachedInt8 { blocks_per_row } => {
                let scales = self
                    .buffers
                    .scales
                    .as_ref()
                    .ok_or_else(|| shape(&self.name, "cached int8 matrix has no scales"))?;
                quant_matvec_int8_blocks(
                    cuda,
                    &self.buffers.primary,
                    scales,
                    x,
                    out,
                    self.rows,
                    blocks_per_row,
                    self.cols,
                )?;
            }
            ResidentLayout::RawQ4 { blocks_per_row } => {
                let scales = self
                    .buffers
                    .scales
                    .as_ref()
                    .ok_or_else(|| shape(&self.name, "q4 matrix has no scales"))?;
                quant_matvec_q4(
                    cuda,
                    &self.buffers.primary,
                    scales,
                    x,
                    out,
                    self.rows,
                    blocks_per_row,
                    self.cols,
                )?;
            }
            ResidentLayout::RawK4 { blocks_per_row } => {
                let super_scales = self
                    .buffers
                    .scales
                    .as_ref()
                    .ok_or_else(|| shape(&self.name, "k4 matrix has no super scales"))?;
                let sub_scales = self
                    .buffers
                    .sub_scales
                    .as_ref()
                    .ok_or_else(|| shape(&self.name, "k4 matrix has no sub scales"))?;
                quant_matvec_k4(
                    cuda,
                    &self.buffers.primary,
                    super_scales,
                    sub_scales,
                    x,
                    out,
                    self.rows,
                    blocks_per_row,
                    self.cols,
                )?;
            }
            ResidentLayout::RawK6 { blocks_per_row } => {
                let super_scales = self
                    .buffers
                    .scales
                    .as_ref()
                    .ok_or_else(|| shape(&self.name, "k6 matrix has no super scales"))?;
                let sub_scales = self
                    .buffers
                    .sub_scales
                    .as_ref()
                    .ok_or_else(|| shape(&self.name, "k6 matrix has no sub scales"))?;
                quant_matvec_k6(
                    cuda,
                    &self.buffers.primary,
                    super_scales,
                    sub_scales,
                    x,
                    out,
                    self.rows,
                    blocks_per_row,
                    self.cols,
                )?;
            }
            ResidentLayout::RawTable {
                blocks_per_row,
                format,
            } => {
                let scales = self
                    .buffers
                    .scales
                    .as_ref()
                    .ok_or_else(|| shape(&self.name, "table matrix has no scales"))?;
                quant_matvec_table(
                    cuda,
                    &self.buffers.primary,
                    scales,
                    format,
                    x,
                    out,
                    self.rows,
                    blocks_per_row,
                    self.cols,
                )?;
            }
            ResidentLayout::RawAq4 {
                blocks_per_row,
                group,
                form,
            } => {
                let scales = self
                    .buffers
                    .scales
                    .as_ref()
                    .ok_or_else(|| shape(&self.name, "aq4 matrix has no scales"))?;
                let bias = self
                    .buffers
                    .sub_scales
                    .as_ref()
                    .ok_or_else(|| shape(&self.name, "aq4 matrix has no bias"))?;
                aq_matvec_f32(
                    cuda,
                    &self.buffers.primary,
                    scales,
                    bias,
                    x,
                    out,
                    self.rows,
                    blocks_per_row,
                    self.cols,
                    group,
                    form,
                )?;
            }
        }
        Ok(())
    }
}

/// How the device gathers rows of a resident embedding table, and its blocks
/// per row.
pub(super) fn embedding_format(table: &Resident) -> Result<(EmbeddingFormat, usize), DeviceError> {
    match table.layout {
        ResidentLayout::DenseBf16 => Ok((EmbeddingFormat::Bf16, 0)),
        ResidentLayout::DenseF32 => Ok((EmbeddingFormat::F32, 0)),
        ResidentLayout::CachedInt8 { blocks_per_row } => {
            Ok((EmbeddingFormat::CachedInt8, blocks_per_row))
        }
        ResidentLayout::RawK4 { blocks_per_row } => Ok((EmbeddingFormat::K4, blocks_per_row)),
        ResidentLayout::RawK6 { blocks_per_row } => Ok((EmbeddingFormat::K6, blocks_per_row)),
        ResidentLayout::RawQ4 { .. }
        | ResidentLayout::RawTable { .. }
        | ResidentLayout::RawAq4 { .. } => Err(unsupported(format!(
            "{}: no device row decoder for this embedding layout",
            table.name
        ))),
    }
}

pub(super) fn gather_embedding_row_inner(
    cuda: &Cuda,
    table: &Resident,
    token: Option<usize>,
    step_meta: Option<&DeviceBuffer>,
    out: &mut DeviceBuffer,
    multiplier: f32,
    mu_p: f32,
) -> Result<(), DeviceError> {
    let (format, blocks_per_row) = embedding_format(table)?;
    let embed = EmbeddingTable {
        format,
        data: &table.buffers.primary,
        scales: table.buffers.scales.as_deref(),
        sub_scales: table.buffers.sub_scales.as_deref(),
        rows: table.rows,
        cols: table.cols,
        stride: table.stride,
        blocks_per_row,
    };
    match (token, step_meta) {
        (None, Some(meta)) => {
            embed_gather_dev(cuda, &embed, meta, out, multiplier, mu_p).map_err(DeviceError::from)
        }
        (Some(tok), None) => {
            embed_gather(cuda, &embed, tok, out, multiplier, mu_p).map_err(DeviceError::from)
        }
        _ => Err(shape("embed", "invalid token selector")),
    }
}

/// Gathers row `token` of a resident embedding table into `out`.
pub(super) fn gather_embedding_row(
    cuda: &Cuda,
    table: &Resident,
    token: usize,
    out: &mut DeviceBuffer,
    multiplier: f32,
    mu_p: f32,
) -> Result<(), DeviceError> {
    gather_embedding_row_inner(cuda, table, Some(token), None, out, multiplier, mu_p)
}

/// Gathers the row indexed by `step_meta[0]` of a resident embedding table into `out`.
pub(super) fn gather_embedding_row_dev(
    cuda: &Cuda,
    table: &Resident,
    step_meta: &DeviceBuffer,
    out: &mut DeviceBuffer,
    multiplier: f32,
    mu_p: f32,
) -> Result<(), DeviceError> {
    gather_embedding_row_inner(cuda, table, None, Some(step_meta), out, multiplier, mu_p)
}

/// Whether the device can dequantize a row of this embedding table itself.
/// A q4 or level-table payload has no device row decoder and keeps the host
/// path.
pub(super) fn embedding_gatherable(weight: &Weight) -> bool {
    match weight {
        Weight::Dense { mat, .. } | Weight::DensePacked { mat, .. } => {
            matches!(mat.dtype, ModelDType::BF16 | ModelDType::F32)
        }
        Weight::Quant { .. } => true,
        Weight::Packed4 { mat, .. } | Weight::QuantRaw { mat, .. } => {
            matches!(
                raw_quant_residency(weight, mat),
                Ok((
                    ResidentLayout::RawK4 { .. }
                        | ResidentLayout::RawK6 { .. }
                        | ResidentLayout::CachedInt8 { .. },
                    _
                ))
            )
        }
    }
}

pub(super) type WeightCache = HashMap<(usize, usize, u8), ResidentBuffers>;

/// Uploads an element-order int8 matrix and its f32 block scales, built by
/// `host` only when the weight is not already resident.
pub(super) fn upload_int8<'a>(
    cuda: &Cuda,
    weight: &Weight,
    mat: &Mat,
    cache: &mut WeightCache,
    blocks_per_row: usize,
    host: impl FnOnce() -> Result<(Cow<'a, [i8]>, Cow<'a, [f32]>), DeviceError>,
) -> Result<Resident, DeviceError> {
    let layout = ResidentLayout::CachedInt8 { blocks_per_row };
    let key = (mat.raw().as_ptr() as usize, mat.raw().len(), layout.tag());
    let buffers = if let Some(buffers) = cache.get(&key) {
        buffers.clone()
    } else {
        let (q_host, scales_host) = host()?;
        let q = cuda.alloc_i8(q_host.len())?;
        q.upload_i8(cuda, &q_host)?;
        let scales = cuda.alloc_f32(scales_host.len())?;
        scales.upload(cuda, &scales_host)?;
        let buffers = ResidentBuffers {
            primary: Rc::new(q),
            scales: Some(Rc::new(scales)),
            sub_scales: None,
        };
        cache.insert(key, buffers.clone());
        buffers
    };
    Ok(Resident::new(
        weight.name(),
        layout,
        mat.rows,
        mat.cols,
        mat.cols,
        buffers,
    ))
}

pub(super) fn upload_weight(
    cuda: &Cuda,
    weight: &Weight,
    cache: &mut WeightCache,
) -> Result<Resident, DeviceError> {
    match weight {
        Weight::Dense { mat, .. } | Weight::DensePacked { mat, .. } => {
            let layout = match mat.dtype {
                ModelDType::BF16 => ResidentLayout::DenseBf16,
                ModelDType::F32 => ResidentLayout::DenseF32,
                other => {
                    return Err(unsupported(format!(
                        "{}: dense dtype {other} is not BF16 or F32",
                        weight.name()
                    )));
                }
            };
            let key = (mat.raw().as_ptr() as usize, mat.raw().len(), layout.tag());
            let buffers = if let Some(buffers) = cache.get(&key) {
                buffers.clone()
            } else {
                let dtype = match layout {
                    ResidentLayout::DenseBf16 => DType::BF16,
                    _ => DType::F32,
                };
                let elems = mat
                    .rows
                    .checked_mul(mat.stride)
                    .ok_or_else(|| shape(weight.name(), "resident size overflows usize"))?;
                let bytes = elems
                    .checked_mul(dtype.size())
                    .ok_or_else(|| shape(weight.name(), "resident size overflows usize"))?;
                if mat.raw().len() < bytes {
                    return Err(shape(
                        weight.name(),
                        format!("payload {} bytes, matrix needs {bytes}", mat.raw().len()),
                    ));
                }
                let buffer = cuda.alloc_typed(dtype, elems)?;
                buffer.upload_bytes(cuda, &mat.raw()[..bytes])?;
                let buffers = ResidentBuffers {
                    primary: Rc::new(buffer),
                    scales: None,
                    sub_scales: None,
                };
                cache.insert(key, buffers.clone());
                buffers
            };
            Ok(Resident::new(
                weight.name(),
                layout,
                mat.rows,
                mat.cols,
                mat.stride,
                buffers,
            ))
        }
        Weight::Quant { mat, cache: qc, .. } => {
            upload_int8(cuda, weight, mat, cache, qc.blocks_per_row, || {
                Ok((Cow::Borrowed(&qc.q[..]), Cow::Borrowed(&qc.scales[..])))
            })
        }
        Weight::Packed4 { mat, .. } | Weight::QuantRaw { mat, .. } => {
            let (layout, regions) = raw_quant_regions(weight, mat)?;
            let key = (mat.raw().as_ptr() as usize, mat.raw().len(), layout.tag());
            let buffers = if let Some(buffers) = cache.get(&key) {
                buffers.clone()
            } else if let ResidentLayout::CachedInt8 { .. } = layout {
                let primary = cuda.alloc_i8(regions.data.len())?;
                primary.upload_bytes(cuda, regions.data)?;
                let scales_f32: Vec<f32> = regions
                    .scales
                    .as_chunks::<2>()
                    .0
                    .iter()
                    .map(|chunk| mcf::fp16_to_f32(u16::from_le_bytes(*chunk)))
                    .collect();
                let scales = cuda.alloc_f32(scales_f32.len())?;
                scales.upload(cuda, &scales_f32)?;
                let buffers = ResidentBuffers {
                    primary: Rc::new(primary),
                    scales: Some(Rc::new(scales)),
                    sub_scales: None,
                };
                cache.insert(key, buffers.clone());
                buffers
            } else {
                let primary = cuda.alloc_u8(regions.data.len())?;
                primary.upload_u8(cuda, regions.data)?;
                let scales = cuda.alloc_f16(regions.scales.len() / 2)?;
                scales.upload_bytes(cuda, regions.scales)?;
                let sub_scales = match regions.sub {
                    Some(sub) => {
                        let buffer = if matches!(layout, ResidentLayout::RawAq4 { .. }) {
                            let buf = cuda.alloc_f16(sub.len() / 2)?;
                            buf.upload_bytes(cuda, sub)?;
                            buf
                        } else {
                            let buf = cuda.alloc_u8(sub.len())?;
                            buf.upload_u8(cuda, sub)?;
                            buf
                        };
                        Some(Rc::new(buffer))
                    }
                    None => None,
                };
                let buffers = ResidentBuffers {
                    primary: Rc::new(primary),
                    scales: Some(Rc::new(scales)),
                    sub_scales,
                };
                cache.insert(key, buffers.clone());
                buffers
            };
            Ok(Resident::new(
                weight.name(),
                layout,
                mat.rows,
                mat.cols,
                mat.cols,
                buffers,
            ))
        }
    }
}

pub(super) struct RawRegions<'a> {
    pub(super) data: &'a [u8],
    pub(super) scales: &'a [u8],
    pub(super) sub: Option<&'a [u8]>,
}

/// Residency bytes for a raw q4/k4 payload, computed from the shape so a
/// malformed payload is rejected before any allocation.
pub(super) fn raw_quant_residency(
    weight: &Weight,
    mat: &Mat,
) -> Result<(ResidentLayout, usize), DeviceError> {
    let blocks_per_row = mat
        .cols
        .checked_add(31)
        .ok_or_else(|| quant_error(weight.name(), "block count overflows"))?
        / 32;
    let total_blocks = mat
        .rows
        .checked_mul(blocks_per_row)
        .ok_or_else(|| quant_error(weight.name(), "block count overflows"))?;
    match mat.dtype {
        ModelDType::Q4 => {
            let data_bytes = total_blocks
                .checked_mul(16)
                .ok_or_else(|| quant_error(weight.name(), "q4 data size overflows"))?;
            let scale_bytes = total_blocks
                .checked_mul(2)
                .ok_or_else(|| quant_error(weight.name(), "q4 scale size overflows"))?;
            Ok((
                ResidentLayout::RawQ4 { blocks_per_row },
                data_bytes
                    .checked_add(scale_bytes)
                    .ok_or_else(|| quant_error(weight.name(), "q4 size overflows"))?,
            ))
        }
        ModelDType::K4 | ModelDType::K6 => {
            let block_bytes = if mat.dtype == ModelDType::K6 {
                K6_BLOCK_BYTES
            } else {
                16
            };
            let super_blocks_per_row = blocks_per_row.div_ceil(8);
            let super_count = mat
                .rows
                .checked_mul(super_blocks_per_row)
                .ok_or_else(|| quant_error(weight.name(), "k super count overflows"))?;
            let super_bytes = super_count
                .checked_mul(2)
                .ok_or_else(|| quant_error(weight.name(), "k super size overflows"))?;
            let data_bytes = total_blocks
                .checked_mul(block_bytes)
                .ok_or_else(|| quant_error(weight.name(), "k data size overflows"))?;
            let total = super_bytes
                .checked_add(total_blocks)
                .and_then(|v| v.checked_add(data_bytes))
                .ok_or_else(|| quant_error(weight.name(), "k size overflows"))?;
            let layout = if mat.dtype == ModelDType::K6 {
                ResidentLayout::RawK6 { blocks_per_row }
            } else {
                ResidentLayout::RawK4 { blocks_per_row }
            };
            Ok((layout, total))
        }
        dtype if dtype.is_nq() || dtype.is_tq() || dtype.is_tc() => {
            let format = TableFormat::for_dtype(dtype)
                .ok_or_else(|| quant_error(weight.name(), "dtype has no table format"))?;
            let (scale_bytes, data_bytes) =
                table_region_bytes(weight, mat, format, blocks_per_row)?;
            Ok((
                ResidentLayout::RawTable {
                    blocks_per_row,
                    format,
                },
                data_bytes
                    .checked_add(scale_bytes)
                    .ok_or_else(|| quant_error(weight.name(), "table size overflows"))?,
            ))
        }
        dtype if dtype.is_aq() => {
            let (form, group_u32) = mcf::aq_params(dtype)
                .ok_or_else(|| quant_error(weight.name(), "dtype has no aq parameters"))?;
            let group = group_u32 as usize;
            let scale_bytes = mat
                .rows
                .checked_mul(mat.cols.div_ceil(group))
                .and_then(|groups| groups.checked_mul(2))
                .ok_or_else(|| quant_error(weight.name(), "aq scale size overflows"))?;
            let data_bytes = total_blocks
                .checked_mul(16)
                .ok_or_else(|| quant_error(weight.name(), "aq data size overflows"))?;
            let total = scale_bytes
                .checked_mul(2)
                .and_then(|v| v.checked_add(data_bytes))
                .ok_or_else(|| quant_error(weight.name(), "aq size overflows"))?;
            Ok((
                ResidentLayout::RawAq4 {
                    blocks_per_row,
                    group,
                    form,
                },
                total,
            ))
        }
        ModelDType::Q8 => {
            let data_bytes = total_blocks
                .checked_mul(32)
                .ok_or_else(|| quant_error(weight.name(), "int8 data size overflows"))?;
            let scale_bytes = total_blocks
                .checked_mul(4)
                .ok_or_else(|| quant_error(weight.name(), "int8 scale size overflows"))?;
            Ok((
                ResidentLayout::CachedInt8 { blocks_per_row },
                data_bytes
                    .checked_add(scale_bytes)
                    .ok_or_else(|| quant_error(weight.name(), "int8 size overflows"))?,
            ))
        }
        other => Err(unsupported(format!(
            "{}: raw quantized dtype {other} is not q4, k4, k6, q8, nq4 or tq",
            weight.name()
        ))),
    }
}

/// Scale and packed-data bytes of a raw level-table payload.
pub(super) fn table_region_bytes(
    weight: &Weight,
    mat: &Mat,
    format: TableFormat,
    blocks_per_row: usize,
) -> Result<(usize, usize), DeviceError> {
    let scale_bytes = mat
        .rows
        .checked_mul(mat.cols.div_ceil(format.group()))
        .and_then(|groups| groups.checked_mul(2))
        .ok_or_else(|| quant_error(weight.name(), "table scale size overflows"))?;
    let data_bytes = format
        .data_bytes(mat.rows, blocks_per_row)
        .ok_or_else(|| quant_error(weight.name(), "table data size overflows"))?;
    Ok((scale_bytes, data_bytes))
}

/// Splits a raw q4/k4 payload into its scale, sub-scale and data regions with
/// the expected payload alignment.
pub(super) fn raw_quant_regions<'a>(
    weight: &Weight,
    mat: &'a Mat,
) -> Result<(ResidentLayout, RawRegions<'a>), DeviceError> {
    let (layout, _) = raw_quant_residency(weight, mat)?;
    let raw = mat.raw();
    let blocks_per_row = layout
        .blocks_per_row()
        .ok_or_else(|| quant_error(weight.name(), "raw layout has no block count"))?;
    let total_blocks = mat
        .rows
        .checked_mul(blocks_per_row)
        .ok_or_else(|| quant_error(weight.name(), "block count overflows"))?;
    let data_bytes = total_blocks
        .checked_mul(16)
        .ok_or_else(|| quant_error(weight.name(), "data size overflows"))?;
    match layout {
        ResidentLayout::RawQ4 { .. } => {
            let scale_bytes = total_blocks
                .checked_mul(2)
                .ok_or_else(|| quant_error(weight.name(), "q4 scale size overflows"))?;
            let data_off = align64(scale_bytes)
                .ok_or_else(|| quant_error(weight.name(), "q4 layout overflows"))?;
            let end = data_off
                .checked_add(data_bytes)
                .ok_or_else(|| quant_error(weight.name(), "q4 layout overflows"))?;
            if end > raw.len() {
                return Err(quant_error(
                    weight.name(),
                    format!("q4 payload {} bytes, layout needs {end}", raw.len()),
                ));
            }
            Ok((
                layout,
                RawRegions {
                    data: &raw[data_off..end],
                    scales: &raw[..scale_bytes],
                    sub: None,
                },
            ))
        }
        ResidentLayout::RawK4 { .. } => {
            let super_blocks_per_row = blocks_per_row.div_ceil(8);
            let super_count = mat
                .rows
                .checked_mul(super_blocks_per_row)
                .ok_or_else(|| quant_error(weight.name(), "k4 super count overflows"))?;
            let super_bytes = super_count
                .checked_mul(2)
                .ok_or_else(|| quant_error(weight.name(), "k4 super size overflows"))?;
            let sub_off = align64(super_bytes)
                .ok_or_else(|| quant_error(weight.name(), "k4 layout overflows"))?;
            let sub_end = sub_off
                .checked_add(total_blocks)
                .ok_or_else(|| quant_error(weight.name(), "k4 layout overflows"))?;
            let data_off = align64(sub_end)
                .ok_or_else(|| quant_error(weight.name(), "k4 layout overflows"))?;
            let end = data_off
                .checked_add(data_bytes)
                .ok_or_else(|| quant_error(weight.name(), "k4 layout overflows"))?;
            if end > raw.len() || sub_end > raw.len() {
                return Err(quant_error(
                    weight.name(),
                    format!("k4 payload {} bytes, layout needs {end}", raw.len()),
                ));
            }
            Ok((
                layout,
                RawRegions {
                    data: &raw[data_off..end],
                    scales: &raw[..super_bytes],
                    sub: Some(&raw[sub_off..sub_end]),
                },
            ))
        }
        ResidentLayout::RawTable { format, .. } => {
            let (scale_bytes, data_bytes) =
                table_region_bytes(weight, mat, format, blocks_per_row)?;
            let data_off = align64(scale_bytes)
                .ok_or_else(|| quant_error(weight.name(), "table layout overflows"))?;
            let end = data_off
                .checked_add(data_bytes)
                .ok_or_else(|| quant_error(weight.name(), "table layout overflows"))?;
            if end > raw.len() {
                return Err(quant_error(
                    weight.name(),
                    format!("table payload {} bytes, layout needs {end}", raw.len()),
                ));
            }
            Ok((
                layout,
                RawRegions {
                    data: &raw[data_off..end],
                    scales: &raw[..scale_bytes],
                    sub: None,
                },
            ))
        }
        ResidentLayout::RawK6 { .. } => {
            let super_blocks_per_row = blocks_per_row.div_ceil(8);
            let super_count = mat
                .rows
                .checked_mul(super_blocks_per_row)
                .ok_or_else(|| quant_error(weight.name(), "k6 super count overflows"))?;
            let super_bytes = super_count
                .checked_mul(2)
                .ok_or_else(|| quant_error(weight.name(), "k6 super size overflows"))?;
            let sub_off = align64(super_bytes)
                .ok_or_else(|| quant_error(weight.name(), "k6 layout overflows"))?;
            let sub_end = sub_off
                .checked_add(total_blocks)
                .ok_or_else(|| quant_error(weight.name(), "k6 layout overflows"))?;
            let data_off = align64(sub_end)
                .ok_or_else(|| quant_error(weight.name(), "k6 layout overflows"))?;
            let k6_data_bytes = total_blocks
                .checked_mul(K6_BLOCK_BYTES)
                .ok_or_else(|| quant_error(weight.name(), "k6 data size overflows"))?;
            let end = data_off
                .checked_add(k6_data_bytes)
                .ok_or_else(|| quant_error(weight.name(), "k6 layout overflows"))?;
            if end > raw.len() || sub_end > raw.len() {
                return Err(quant_error(
                    weight.name(),
                    format!("k6 payload {} bytes, layout needs {end}", raw.len()),
                ));
            }
            Ok((
                layout,
                RawRegions {
                    data: &raw[data_off..end],
                    scales: &raw[..super_bytes],
                    sub: Some(&raw[sub_off..sub_end]),
                },
            ))
        }
        ResidentLayout::RawAq4 { group, .. } => {
            let scale_bytes = mat
                .rows
                .checked_mul(mat.cols.div_ceil(group))
                .and_then(|groups| groups.checked_mul(2))
                .ok_or_else(|| quant_error(weight.name(), "aq scale size overflows"))?;
            let bias_off = align64(scale_bytes)
                .ok_or_else(|| quant_error(weight.name(), "aq layout overflows"))?;
            let bias_end = bias_off
                .checked_add(scale_bytes)
                .ok_or_else(|| quant_error(weight.name(), "aq layout overflows"))?;
            let data_off = align64(bias_end)
                .ok_or_else(|| quant_error(weight.name(), "aq layout overflows"))?;
            let end = data_off
                .checked_add(data_bytes)
                .ok_or_else(|| quant_error(weight.name(), "aq layout overflows"))?;
            if end > raw.len() || bias_end > raw.len() {
                return Err(quant_error(
                    weight.name(),
                    format!("aq payload {} bytes, layout needs {end}", raw.len()),
                ));
            }
            Ok((
                layout,
                RawRegions {
                    data: &raw[data_off..end],
                    scales: &raw[..scale_bytes],
                    sub: Some(&raw[bias_off..bias_end]),
                },
            ))
        }
        ResidentLayout::CachedInt8 { .. } => {
            let scale_bytes = total_blocks
                .checked_mul(2)
                .ok_or_else(|| quant_error(weight.name(), "q8 scale size overflows"))?;
            let data_off = align64(scale_bytes)
                .ok_or_else(|| quant_error(weight.name(), "q8 layout overflows"))?;
            let data_bytes = total_blocks
                .checked_mul(32)
                .ok_or_else(|| quant_error(weight.name(), "q8 data size overflows"))?;
            let end = data_off
                .checked_add(data_bytes)
                .ok_or_else(|| quant_error(weight.name(), "q8 layout overflows"))?;
            if end > raw.len() {
                return Err(quant_error(
                    weight.name(),
                    format!("q8 payload {} bytes, layout needs {end}", raw.len()),
                ));
            }
            Ok((
                layout,
                RawRegions {
                    data: &raw[data_off..end],
                    scales: &raw[..scale_bytes],
                    sub: None,
                },
            ))
        }
        _ => Err(quant_error(weight.name(), "raw layout has no region split")),
    }
}

pub(super) fn align64(value: usize) -> Option<usize> {
    value.checked_add(63).map(|v| v & !63)
}

pub(super) fn upload_values(cuda: &Cuda, values: &LoadedVec) -> Result<DeviceBuffer, DeviceError> {
    Ok(cuda.alloc_from(&values.values)?)
}

/// A device vector of `len` ones.
pub(super) fn ones(cuda: &Cuda, len: usize) -> Result<DeviceBuffer, CudaError> {
    cuda.alloc_from(&vec![1.0f32; len])
}
