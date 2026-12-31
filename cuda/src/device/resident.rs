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

/// Collects every slab-eligible matrix buffer size in `seen` in deterministic
/// order for pre-reserving [`crate::slab::DeviceSlabPool`].
pub(super) fn collect_slab_eligible_sizes(seen: &super::WeightSeen) -> Vec<usize> {
    let mut eligible = Vec::new();
    for bufs in seen.values() {
        for &b in bufs {
            if crate::slab::slab_eligible_bytes(b) {
                eligible.push(b);
            }
        }
    }
    eligible.sort_unstable();
    eligible
}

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
        let q = cuda.alloc_weight_typed(DType::I8, q_host.len())?;
        q.upload_i8(cuda, &q_host)?;
        let scales = cuda.alloc_weight_typed(DType::F32, scales_host.len())?;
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
                let buffer = cuda.alloc_weight_typed(dtype, elems)?;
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
                let primary = cuda.alloc_weight_typed(DType::I8, regions.data.len())?;
                primary.upload_bytes(cuda, regions.data)?;
                let scales_f32: Vec<f32> = regions
                    .scales
                    .as_chunks::<2>()
                    .0
                    .iter()
                    .map(|chunk| mcf::fp16_to_f32(u16::from_le_bytes(*chunk)))
                    .collect();
                let scales = cuda.alloc_weight_typed(DType::F32, scales_f32.len())?;
                scales.upload(cuda, &scales_f32)?;
                let buffers = ResidentBuffers {
                    primary: Rc::new(primary),
                    scales: Some(Rc::new(scales)),
                    sub_scales: None,
                };
                cache.insert(key, buffers.clone());
                buffers
            } else {
                let primary = cuda.alloc_weight_typed(DType::U8, regions.data.len())?;
                primary.upload_u8(cuda, regions.data)?;
                let scales = cuda.alloc_weight_typed(DType::F16, regions.scales.len() / 2)?;
                scales.upload_bytes(cuda, regions.scales)?;
                let sub_scales = match regions.sub {
                    Some(sub) => {
                        let buffer = if matches!(layout, ResidentLayout::RawAq4 { .. }) {
                            let buf = cuda.alloc_weight_typed(DType::F16, sub.len() / 2)?;
                            buf.upload_bytes(cuda, sub)?;
                            buf
                        } else {
                            let buf = cuda.alloc_weight_typed(DType::U8, sub.len())?;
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

/// Individual device buffer sizes `[primary, scales, sub_scales]` for a raw
/// quantized payload, matching the buffers [`upload_weight`] allocates.
pub(super) fn raw_quant_buffer_sizes(
    weight: &Weight,
    mat: &Mat,
) -> Result<(ResidentLayout, [usize; 3]), DeviceError> {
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
                [data_bytes, scale_bytes, 0],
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
            let layout = if mat.dtype == ModelDType::K6 {
                ResidentLayout::RawK6 { blocks_per_row }
            } else {
                ResidentLayout::RawK4 { blocks_per_row }
            };
            Ok((layout, [data_bytes, super_bytes, total_blocks]))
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
                [data_bytes, scale_bytes, 0],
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
            Ok((
                ResidentLayout::RawAq4 {
                    blocks_per_row,
                    group,
                    form,
                },
                [data_bytes, scale_bytes, scale_bytes],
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
                [data_bytes, scale_bytes, 0],
            ))
        }
        other => Err(unsupported(format!(
            "{}: raw quantized dtype {other} is not q4, k4, k6, q8, nq4 or tq",
            weight.name()
        ))),
    }
}

/// Residency bytes for a raw q4/k4 payload, computed from the shape so a
/// malformed payload is rejected before any allocation.
pub(super) fn raw_quant_residency(
    weight: &Weight,
    mat: &Mat,
) -> Result<(ResidentLayout, usize), DeviceError> {
    let (layout, [primary, scales, sub_scales]) = raw_quant_buffer_sizes(weight, mat)?;
    let total = primary
        .checked_add(scales)
        .and_then(|v| v.checked_add(sub_scales))
        .ok_or_else(|| quant_error(weight.name(), "quantized size overflows"))?;
    Ok((layout, total))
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

/// Source bytes for one device buffer of a staged host weight.
pub(super) enum StagedBytes<'a> {
    /// Raw bytes copied verbatim into the pinned staging buffer.
    Raw(&'a [u8]),
    /// Little-endian IEEE-754 f16 values widened losslessly to little-endian
    /// f32 bytes during the copy into the pinned staging buffer.
    F16AsF32(&'a [u8]),
}

impl StagedBytes<'_> {
    fn byte_len(&self) -> Option<usize> {
        match self {
            Self::Raw(bytes) => Some(bytes.len()),
            Self::F16AsF32(bytes) => {
                if !bytes.len().is_multiple_of(2) {
                    return None;
                }
                bytes.len().checked_mul(2)
            }
        }
    }

    fn write_into(&self, dst: &mut [u8]) {
        match self {
            Self::Raw(bytes) => dst[..bytes.len()].copy_from_slice(bytes),
            Self::F16AsF32(bytes) => {
                let (src_chunks, _) = bytes.as_chunks::<2>();
                let (dst_chunks, _) = dst.as_chunks_mut::<4>();
                for (src_chunk, dst_chunk) in src_chunks.iter().zip(dst_chunks.iter_mut()) {
                    let val = mcf::fp16_to_f32(u16::from_le_bytes(*src_chunk));
                    *dst_chunk = val.to_le_bytes();
                }
            }
        }
    }
}

/// One typed device buffer needed by a staged host weight.
pub(super) struct StagedRegion<'a> {
    dtype: DType,
    elems: usize,
    bytes: StagedBytes<'a>,
}

impl StagedRegion<'_> {
    fn byte_len(&self) -> Option<usize> {
        let len = self.bytes.byte_len()?;
        let expected = self.elems.checked_mul(self.dtype.size())?;
        (self.elems > 0 && len == expected).then_some(len)
    }
}

/// Host-side description of a `Weight` ready to be staged asynchronously into a
/// reusable [`StagedWeightSlot`].
pub(super) struct StagedWeightSpec<'a> {
    pub(super) name: &'a str,
    pub(super) layout: ResidentLayout,
    pub(super) rows: usize,
    pub(super) cols: usize,
    pub(super) stride: usize,
    primary: StagedRegion<'a>,
    scales: Option<StagedRegion<'a>>,
    sub_scales: Option<StagedRegion<'a>>,
}

impl<'a> StagedWeightSpec<'a> {
    /// Builds a staging descriptor for `weight`, or returns `None` when the
    /// weight layout cannot be staged onto the GPU directly.
    pub(super) fn from_weight(weight: &'a Weight) -> Option<Self> {
        let mat = weight.mat();
        if mat.rows == 0 || mat.cols == 0 || mat.stride < mat.cols {
            return None;
        }
        let spec = match weight {
            Weight::Dense { mat, .. } | Weight::DensePacked { mat, .. } => {
                let elems = mat.rows.checked_mul(mat.stride)?;
                let (layout, dtype, src_elem_bytes, copy_raw) = match mat.dtype {
                    ModelDType::BF16 => (ResidentLayout::DenseBf16, DType::BF16, 2usize, true),
                    ModelDType::F32 => (ResidentLayout::DenseF32, DType::F32, 4usize, true),
                    ModelDType::F16 => (ResidentLayout::DenseF32, DType::F32, 2usize, false),
                    _ => return None,
                };
                let src_bytes = elems.checked_mul(src_elem_bytes)?;
                if mat.raw().len() < src_bytes {
                    return None;
                }
                let staged_bytes = if copy_raw {
                    StagedBytes::Raw(&mat.raw()[..src_bytes])
                } else {
                    StagedBytes::F16AsF32(&mat.raw()[..src_bytes])
                };
                Self {
                    name: weight.name(),
                    layout,
                    rows: mat.rows,
                    cols: mat.cols,
                    stride: mat.stride,
                    primary: StagedRegion {
                        dtype,
                        elems,
                        bytes: staged_bytes,
                    },
                    scales: None,
                    sub_scales: None,
                }
            }
            Weight::Quant { mat, cache: qc, .. } => {
                if qc.q.is_empty() || qc.scales.is_empty() {
                    return None;
                }
                let scale_bytes = qc.scales.len().checked_mul(std::mem::size_of::<f32>())?;
                // SAFETY: `qc.q` holds `qc.q.len()` initialized `i8` bytes and
                // `qc.scales` holds `qc.scales.len()` initialized `f32` values.
                let q_raw =
                    unsafe { std::slice::from_raw_parts(qc.q.as_ptr().cast::<u8>(), qc.q.len()) };
                let scales_raw = unsafe {
                    std::slice::from_raw_parts(qc.scales.as_ptr().cast::<u8>(), scale_bytes)
                };
                Self {
                    name: weight.name(),
                    layout: ResidentLayout::CachedInt8 {
                        blocks_per_row: qc.blocks_per_row,
                    },
                    rows: mat.rows,
                    cols: mat.cols,
                    stride: mat.cols,
                    primary: StagedRegion {
                        dtype: DType::I8,
                        elems: qc.q.len(),
                        bytes: StagedBytes::Raw(q_raw),
                    },
                    scales: Some(StagedRegion {
                        dtype: DType::F32,
                        elems: qc.scales.len(),
                        bytes: StagedBytes::Raw(scales_raw),
                    }),
                    sub_scales: None,
                }
            }
            Weight::Packed4 { mat, .. } | Weight::QuantRaw { mat, .. } => {
                let (layout, regions) = raw_quant_regions(weight, mat).ok()?;
                if regions.data.is_empty()
                    || regions.scales.is_empty()
                    || !regions.scales.len().is_multiple_of(2)
                {
                    return None;
                }
                if let ResidentLayout::CachedInt8 { .. } = layout {
                    Self {
                        name: weight.name(),
                        layout,
                        rows: mat.rows,
                        cols: mat.cols,
                        stride: mat.cols,
                        primary: StagedRegion {
                            dtype: DType::I8,
                            elems: regions.data.len(),
                            bytes: StagedBytes::Raw(regions.data),
                        },
                        scales: Some(StagedRegion {
                            dtype: DType::F32,
                            elems: regions.scales.len() / 2,
                            bytes: StagedBytes::F16AsF32(regions.scales),
                        }),
                        sub_scales: None,
                    }
                } else {
                    let sub_scales = match regions.sub {
                        Some(sub) if matches!(layout, ResidentLayout::RawAq4 { .. }) => {
                            if sub.is_empty() || !sub.len().is_multiple_of(2) {
                                return None;
                            }
                            Some(StagedRegion {
                                dtype: DType::F16,
                                elems: sub.len() / 2,
                                bytes: StagedBytes::Raw(sub),
                            })
                        }
                        Some(sub) => {
                            if sub.is_empty() {
                                return None;
                            }
                            Some(StagedRegion {
                                dtype: DType::U8,
                                elems: sub.len(),
                                bytes: StagedBytes::Raw(sub),
                            })
                        }
                        None => None,
                    };
                    Self {
                        name: weight.name(),
                        layout,
                        rows: mat.rows,
                        cols: mat.cols,
                        stride: mat.cols,
                        primary: StagedRegion {
                            dtype: DType::U8,
                            elems: regions.data.len(),
                            bytes: StagedBytes::Raw(regions.data),
                        },
                        scales: Some(StagedRegion {
                            dtype: DType::F16,
                            elems: regions.scales.len() / 2,
                            bytes: StagedBytes::Raw(regions.scales),
                        }),
                        sub_scales,
                    }
                }
            }
        };
        spec.device_bytes()?;
        spec.pinned_layout()?;
        Some(spec)
    }

    pub(super) fn device_bytes(&self) -> Option<usize> {
        let mut total = self.primary.byte_len()?;
        if let Some(scales) = &self.scales {
            total = total.checked_add(scales.byte_len()?)?;
        }
        if let Some(sub) = &self.sub_scales {
            total = total.checked_add(sub.byte_len()?)?;
        }
        Some(total)
    }

    /// `(primary_off, scales_off, sub_scales_off, total_bytes)` within one
    /// contiguous pinned staging buffer, 16-byte aligned between regions.
    pub(super) fn pinned_layout(&self) -> Option<(usize, usize, usize, usize)> {
        let p_bytes = self.primary.byte_len()?;
        let s_off = align16(p_bytes)?;
        let s_bytes = match &self.scales {
            Some(scales) => scales.byte_len()?,
            None => 0,
        };
        let sub_off = align16(s_off.checked_add(s_bytes)?)?;
        let sub_bytes = match &self.sub_scales {
            Some(sub) => sub.byte_len()?,
            None => 0,
        };
        let total = sub_off.checked_add(sub_bytes)?;
        Some((0, s_off, sub_off, total))
    }
}

fn align16(value: usize) -> Option<usize> {
    value.checked_add(15).map(|v| v & !15)
}

fn copy_stream_upload_bytes(
    copy_stream: &crate::host_transfer::CopyStream,
    dst: &DeviceBuffer,
    src: *const u8,
    bytes: usize,
) -> Result<(), CudaError> {
    const OP: &str = "cudaMemcpyAsync (H2D staged weight)";
    if bytes == 0 {
        return Ok(());
    }
    if bytes > dst.byte_len() {
        return Err(CudaError::invalid(
            OP,
            format!(
                "transfer {bytes} B exceeds device slot {} B",
                dst.byte_len()
            ),
        ));
    }
    // SAFETY: `bytes <= dst.byte_len()` was verified above, `src` points into a
    // live pinned staging buffer for `bytes` bytes, and `copy_stream.raw` is live.
    let code = unsafe {
        crate::ffi::cudaMemcpyAsync(
            dst.raw_pointer(),
            src.cast(),
            bytes,
            crate::ffi::CUDA_MEMCPY_HOST_TO_DEVICE,
            copy_stream.raw,
        )
    };
    crate::check(code, OP)
}

#[derive(Clone, Copy)]
struct PinnedRegionMeta {
    dtype: DType,
    elems: usize,
    off: usize,
    bytes: usize,
}

/// One host-resident weight copied once into page-locked host memory so
/// repeated decode prefetches issue zero-CPU-copy asynchronous PCIe H2D DMAs.
pub(super) struct PinnedStagedWeight {
    name: String,
    layout: ResidentLayout,
    rows: usize,
    cols: usize,
    stride: usize,
    primary: PinnedRegionMeta,
    scales: Option<PinnedRegionMeta>,
    sub_scales: Option<PinnedRegionMeta>,
    reserved_bytes: u64,
    allocation: crate::host_transfer::PinnedHostAllocation,
}

impl PinnedStagedWeight {
    /// Copies `spec` once into page-locked host memory when expert pinning is
    /// enabled and the host RAM safety cap accepts the reservation.
    pub(super) fn try_from_spec(spec: &StagedWeightSpec<'_>) -> Option<Self> {
        if !crate::host_transfer::pin_experts_enabled() {
            return None;
        }
        let (off_p, off_s, off_sub, total) = spec.pinned_layout()?;
        if total == 0 {
            return None;
        }
        let primary = PinnedRegionMeta {
            dtype: spec.primary.dtype,
            elems: spec.primary.elems,
            off: off_p,
            bytes: spec.primary.byte_len()?,
        };
        let scales = match &spec.scales {
            Some(reg) => Some(PinnedRegionMeta {
                dtype: reg.dtype,
                elems: reg.elems,
                off: off_s,
                bytes: reg.byte_len()?,
            }),
            None => None,
        };
        let sub_scales = match &spec.sub_scales {
            Some(reg) => Some(PinnedRegionMeta {
                dtype: reg.dtype,
                elems: reg.elems,
                off: off_sub,
                bytes: reg.byte_len()?,
            }),
            None => None,
        };
        let reserved_bytes = u64::try_from(total).ok()?;
        if !crate::host_transfer::try_reserve_pinned_host_bytes(reserved_bytes) {
            return None;
        }
        let allocation = match crate::host_transfer::PinnedHostAllocation::alloc_default(
            total,
            "cudaMallocHost (host dense weight)",
        ) {
            Ok(alloc) => alloc,
            Err(_) => {
                crate::host_transfer::release_pinned_host_bytes(reserved_bytes);
                return None;
            }
        };
        {
            // SAFETY: `allocation` owns `total` writable bytes and each
            // region's `[off .. off + bytes]` lies within `0..total`.
            let dst = unsafe { std::slice::from_raw_parts_mut(allocation.ptr(), total) };
            spec.primary
                .bytes
                .write_into(&mut dst[primary.off..primary.off + primary.bytes]);
            if let (Some(reg), Some(meta)) = (&spec.scales, scales) {
                reg.bytes
                    .write_into(&mut dst[meta.off..meta.off + meta.bytes]);
            }
            if let (Some(reg), Some(meta)) = (&spec.sub_scales, sub_scales) {
                reg.bytes
                    .write_into(&mut dst[meta.off..meta.off + meta.bytes]);
            }
        }
        Some(Self {
            name: spec.name.to_string(),
            layout: spec.layout,
            rows: spec.rows,
            cols: spec.cols,
            stride: spec.stride,
            primary,
            scales,
            sub_scales,
            reserved_bytes,
            allocation,
        })
    }
}

impl Drop for PinnedStagedWeight {
    fn drop(&mut self) {
        if self.reserved_bytes > 0 {
            crate::host_transfer::release_pinned_host_bytes(self.reserved_bytes);
            self.reserved_bytes = 0;
        }
    }
}

/// Reusable device buffers for one host-dense streaming or decode-prefetch slot.
#[derive(Default)]
pub(super) struct StagedWeightSlot {
    primary: Option<Rc<DeviceBuffer>>,
    scales: Option<Rc<DeviceBuffer>>,
    sub_scales: Option<Rc<DeviceBuffer>>,
}

impl StagedWeightSlot {
    pub(super) fn is_allocated(&self) -> bool {
        self.primary.is_some()
    }

    fn fits_region_shape(slot: &Option<Rc<DeviceBuffer>>, shape: Option<(DType, usize)>) -> bool {
        match shape {
            None => true,
            Some((dtype, elems)) => slot
                .as_ref()
                .is_some_and(|buf| buf.dtype() == dtype && buf.len() >= elems),
        }
    }

    fn ensure_region_shape(
        cuda: &Cuda,
        slot: &mut Option<Rc<DeviceBuffer>>,
        shape: Option<(DType, usize)>,
    ) -> Result<(), CudaError> {
        let Some((dtype, elems)) = shape else {
            return Ok(());
        };
        if !Self::fits_region_shape(slot, Some((dtype, elems))) {
            *slot = None;
            *slot = Some(Rc::new(cuda.alloc_typed(dtype, elems)?));
        }
        Ok(())
    }

    fn preallocate_region(
        cuda: &Cuda,
        slot: &mut Option<Rc<DeviceBuffer>>,
        regions: impl Iterator<Item = (DType, usize)>,
    ) -> Result<(), CudaError> {
        let mut target: Option<(DType, usize)> = None;
        for (dtype, elems) in regions {
            match target {
                None => target = Some((dtype, elems)),
                Some((dt, ref mut max_elems)) if dt == dtype => {
                    *max_elems = (*max_elems).max(elems);
                }
                Some(_) => break,
            }
        }
        if let Some((dtype, elems)) = target
            && elems > 0
        {
            *slot = Some(Rc::new(cuda.alloc_typed(dtype, elems)?));
        }
        Ok(())
    }

    pub(super) fn fits(&self, spec: &StagedWeightSpec<'_>) -> bool {
        Self::fits_region_shape(
            &self.primary,
            Some((spec.primary.dtype, spec.primary.elems)),
        ) && Self::fits_region_shape(
            &self.scales,
            spec.scales.as_ref().map(|r| (r.dtype, r.elems)),
        ) && Self::fits_region_shape(
            &self.sub_scales,
            spec.sub_scales.as_ref().map(|r| (r.dtype, r.elems)),
        )
    }

    pub(super) fn fits_pinned(&self, pw: &PinnedStagedWeight) -> bool {
        Self::fits_region_shape(&self.primary, Some((pw.primary.dtype, pw.primary.elems)))
            && Self::fits_region_shape(&self.scales, pw.scales.map(|r| (r.dtype, r.elems)))
            && Self::fits_region_shape(&self.sub_scales, pw.sub_scales.map(|r| (r.dtype, r.elems)))
    }

    pub(super) fn ensure_capacity(
        &mut self,
        cuda: &Cuda,
        spec: &StagedWeightSpec<'_>,
    ) -> Result<(), CudaError> {
        Self::ensure_region_shape(
            cuda,
            &mut self.primary,
            Some((spec.primary.dtype, spec.primary.elems)),
        )?;
        Self::ensure_region_shape(
            cuda,
            &mut self.scales,
            spec.scales.as_ref().map(|r| (r.dtype, r.elems)),
        )?;
        Self::ensure_region_shape(
            cuda,
            &mut self.sub_scales,
            spec.sub_scales.as_ref().map(|r| (r.dtype, r.elems)),
        )
    }

    pub(super) fn ensure_capacity_pinned(
        &mut self,
        cuda: &Cuda,
        pw: &PinnedStagedWeight,
    ) -> Result<(), CudaError> {
        Self::ensure_region_shape(
            cuda,
            &mut self.primary,
            Some((pw.primary.dtype, pw.primary.elems)),
        )?;
        Self::ensure_region_shape(
            cuda,
            &mut self.scales,
            pw.scales.map(|r| (r.dtype, r.elems)),
        )?;
        Self::ensure_region_shape(
            cuda,
            &mut self.sub_scales,
            pw.sub_scales.map(|r| (r.dtype, r.elems)),
        )
    }

    pub(super) fn preallocate_for_specs(
        &mut self,
        cuda: &Cuda,
        specs: &[&StagedWeightSpec<'_>],
    ) -> Result<(), CudaError> {
        Self::preallocate_region(
            cuda,
            &mut self.primary,
            specs.iter().map(|s| (s.primary.dtype, s.primary.elems)),
        )?;
        Self::preallocate_region(
            cuda,
            &mut self.scales,
            specs
                .iter()
                .filter_map(|s| s.scales.as_ref().map(|r| (r.dtype, r.elems))),
        )?;
        Self::preallocate_region(
            cuda,
            &mut self.sub_scales,
            specs
                .iter()
                .filter_map(|s| s.sub_scales.as_ref().map(|r| (r.dtype, r.elems))),
        )
    }

    /// Copies `spec`'s host payload into `pinned` without queuing any DMA.
    pub(super) fn stage_into_pinned(
        pinned: &mut crate::host_transfer::PinnedByteBuffer,
        spec: &StagedWeightSpec<'_>,
    ) -> Result<(), CudaError> {
        const OP: &str = "stage_weight_async";
        let (off_p, off_s, off_sub, total) = spec
            .pinned_layout()
            .ok_or_else(|| CudaError::invalid(OP, "staged weight layout overflows"))?;
        if pinned.len < total {
            return Err(CudaError::invalid(
                OP,
                format!("pinned stage {} B is smaller than {total} B", pinned.len),
            ));
        }
        let p_bytes = spec
            .primary
            .byte_len()
            .ok_or_else(|| CudaError::invalid(OP, "invalid primary staged region"))?;
        let s_bytes = match &spec.scales {
            Some(scales) => scales
                .byte_len()
                .ok_or_else(|| CudaError::invalid(OP, "invalid scales staged region"))?,
            None => 0,
        };
        let sub_bytes = match &spec.sub_scales {
            Some(sub) => sub
                .byte_len()
                .ok_or_else(|| CudaError::invalid(OP, "invalid sub_scales staged region"))?,
            None => 0,
        };
        let dst = pinned.as_mut_slice();
        spec.primary
            .bytes
            .write_into(&mut dst[off_p..off_p + p_bytes]);
        if let Some(scales_reg) = &spec.scales {
            scales_reg
                .bytes
                .write_into(&mut dst[off_s..off_s + s_bytes]);
        }
        if let Some(sub_reg) = &spec.sub_scales {
            sub_reg
                .bytes
                .write_into(&mut dst[off_sub..off_sub + sub_bytes]);
        }
        Ok(())
    }

    /// Queues asynchronous H2D transfers on `copy_stream` from a `pinned`
    /// staging buffer previously filled by [`Self::stage_into_pinned`].
    pub(super) fn upload_from_pinned_stage(
        &self,
        copy_stream: &crate::host_transfer::CopyStream,
        pinned: &crate::host_transfer::PinnedByteBuffer,
        spec: &StagedWeightSpec<'_>,
    ) -> Result<Resident, CudaError> {
        const OP: &str = "stage_weight_async";
        let (off_p, off_s, off_sub, total) = spec
            .pinned_layout()
            .ok_or_else(|| CudaError::invalid(OP, "staged weight layout overflows"))?;
        if pinned.len < total {
            return Err(CudaError::invalid(
                OP,
                format!("pinned stage {} B is smaller than {total} B", pinned.len),
            ));
        }
        let p_bytes = spec
            .primary
            .byte_len()
            .ok_or_else(|| CudaError::invalid(OP, "invalid primary staged region"))?;
        let s_bytes = match &spec.scales {
            Some(scales) => scales
                .byte_len()
                .ok_or_else(|| CudaError::invalid(OP, "invalid scales staged region"))?,
            None => 0,
        };
        let sub_bytes = match &spec.sub_scales {
            Some(sub) => sub
                .byte_len()
                .ok_or_else(|| CudaError::invalid(OP, "invalid sub_scales staged region"))?,
            None => 0,
        };
        let primary = self
            .primary
            .as_ref()
            .ok_or_else(|| CudaError::invalid(OP, "primary staging slot not allocated"))?;
        let scales = match &spec.scales {
            Some(_) => Some(
                self.scales
                    .as_ref()
                    .ok_or_else(|| CudaError::invalid(OP, "scales staging slot not allocated"))?,
            ),
            None => None,
        };
        let sub_scales =
            match &spec.sub_scales {
                Some(_) => Some(self.sub_scales.as_ref().ok_or_else(|| {
                    CudaError::invalid(OP, "sub_scales staging slot not allocated")
                })?),
                None => None,
            };
        let base = pinned.as_ptr();
        // SAFETY: `off_* + *_bytes <= total <= pinned.len` holds for each region.
        copy_stream_upload_bytes(copy_stream, primary, unsafe { base.add(off_p) }, p_bytes)?;
        if let Some(scales_buf) = scales {
            copy_stream_upload_bytes(copy_stream, scales_buf, unsafe { base.add(off_s) }, s_bytes)?;
        }
        if let Some(sub_buf) = sub_scales {
            copy_stream_upload_bytes(
                copy_stream,
                sub_buf,
                unsafe { base.add(off_sub) },
                sub_bytes,
            )?;
        }
        Ok(Resident::new(
            spec.name,
            spec.layout,
            spec.rows,
            spec.cols,
            spec.stride,
            ResidentBuffers {
                primary: Rc::clone(primary),
                scales: scales.map(Rc::clone),
                sub_scales: sub_scales.map(Rc::clone),
            },
        ))
    }

    /// Copies `spec` into `pinned`, queues asynchronous H2D transfers on
    /// `copy_stream` into this slot's device buffers, and returns a [`Resident`]
    /// sharing those device allocations.
    pub(super) fn upload_async(
        &self,
        copy_stream: &crate::host_transfer::CopyStream,
        pinned: &mut crate::host_transfer::PinnedByteBuffer,
        spec: &StagedWeightSpec<'_>,
    ) -> Result<Resident, CudaError> {
        Self::stage_into_pinned(pinned, spec)?;
        self.upload_from_pinned_stage(copy_stream, pinned, spec)
    }

    /// Queues zero-CPU-copy asynchronous H2D transfers on `copy_stream` directly
    /// from a persistently page-locked [`PinnedStagedWeight`].
    pub(super) fn upload_from_pinned(
        &self,
        copy_stream: &crate::host_transfer::CopyStream,
        pw: &PinnedStagedWeight,
    ) -> Result<Resident, CudaError> {
        const OP: &str = "upload_from_pinned";
        let primary = self
            .primary
            .as_ref()
            .ok_or_else(|| CudaError::invalid(OP, "primary staging slot not allocated"))?;
        let scales = match pw.scales {
            Some(_) => Some(
                self.scales
                    .as_ref()
                    .ok_or_else(|| CudaError::invalid(OP, "scales staging slot not allocated"))?,
            ),
            None => None,
        };
        let sub_scales =
            match pw.sub_scales {
                Some(_) => Some(self.sub_scales.as_ref().ok_or_else(|| {
                    CudaError::invalid(OP, "sub_scales staging slot not allocated")
                })?),
                None => None,
            };
        let base = pw.allocation.ptr().cast_const();
        // SAFETY: `PinnedStagedWeight::try_from_spec` verified each region lies
        // within `pw.allocation` and `pw` stays alive until `copy_stream` syncs.
        copy_stream_upload_bytes(
            copy_stream,
            primary,
            unsafe { base.add(pw.primary.off) },
            pw.primary.bytes,
        )?;
        if let (Some(scales_buf), Some(meta)) = (scales, pw.scales) {
            copy_stream_upload_bytes(
                copy_stream,
                scales_buf,
                unsafe { base.add(meta.off) },
                meta.bytes,
            )?;
        }
        if let (Some(sub_buf), Some(meta)) = (sub_scales, pw.sub_scales) {
            copy_stream_upload_bytes(
                copy_stream,
                sub_buf,
                unsafe { base.add(meta.off) },
                meta.bytes,
            )?;
        }
        Ok(Resident::new(
            &pw.name,
            pw.layout,
            pw.rows,
            pw.cols,
            pw.stride,
            ResidentBuffers {
                primary: Rc::clone(primary),
                scales: scales.map(Rc::clone),
                sub_scales: sub_scales.map(Rc::clone),
            },
        ))
    }
}
