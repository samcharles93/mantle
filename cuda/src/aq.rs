//! `aq` asymmetric 4-bit weights on the device (MCF v1.6 `aq4-256`, `aq4m-32`).

use crate::ffi;
use crate::{Cuda, CudaError, DType, DeviceBuffer, check, dim};

/// One `aq` matrix resident on the device, split into its three regions.
pub struct AqWeights {
    codes: DeviceBuffer,
    scales: DeviceBuffer,
    bias: DeviceBuffer,
    rows: usize,
    cols: usize,
    blocks_per_row: usize,
    groups_per_row: usize,
    group: usize,
    form: mcf::AqForm,
}

impl AqWeights {
    /// Uploads an `aq` payload described by `layout`.
    pub fn from_payload(
        cuda: &Cuda,
        payload: &[u8],
        layout: &mcf::AQPayloadLayout,
    ) -> Result<Self, CudaError> {
        const OP: &str = "AqWeights::from_payload";
        if payload.len() as u64 != layout.total_bytes {
            return Err(CudaError::invalid(OP, "payload does not match its layout"));
        }
        let usize_of = |v: u64, what: &str| {
            usize::try_from(v)
                .map_err(|_| CudaError::invalid(OP, format!("{what} overflows usize")))
        };
        let scale_bytes = usize_of(layout.scale_bytes, "scale bytes")?;
        let bias_off = usize_of(layout.bias_off, "bias offset")?;
        let data_off = usize_of(layout.data_off, "data offset")?;
        let groups = scale_bytes / 2;
        let halves = |bytes: &[u8]| -> Vec<u16> {
            bytes
                .as_chunks::<2>()
                .0
                .iter()
                .map(|b| u16::from_le_bytes(*b))
                .collect()
        };
        let scales = cuda.alloc_f16(groups)?;
        scales.upload_u16(cuda, &halves(&payload[..scale_bytes]))?;
        let bias = cuda.alloc_f16(groups)?;
        bias.upload_u16(cuda, &halves(&payload[bias_off..bias_off + scale_bytes]))?;
        let codes = cuda.alloc_u8(payload.len() - data_off)?;
        codes.upload_u8(cuda, &payload[data_off..])?;
        Ok(Self {
            codes,
            scales,
            bias,
            rows: usize_of(layout.rows, "rows")?,
            cols: usize_of(layout.cols, "cols")?,
            blocks_per_row: usize_of(layout.blocks_per_row, "blocks per row")?,
            groups_per_row: usize_of(layout.groups_per_row, "groups per row")?,
            group: layout.group as usize,
            form: layout.form,
        })
    }

    /// Device bytes for a payload of this layout.
    pub fn planned_bytes(layout: &mcf::AQPayloadLayout) -> usize {
        (layout.scale_bytes * 2 + layout.data_bytes) as usize
    }

    pub fn rows(&self) -> usize {
        self.rows
    }

    pub fn cols(&self) -> usize {
        self.cols
    }

    pub fn byte_len(&self) -> usize {
        self.codes.byte_len() + self.scales.byte_len() + self.bias.byte_len()
    }

    fn form_code(&self) -> i32 {
        aq_form_code(self.form)
    }

    /// `y[t] = W * x[t]` for `n` activation rows quantized per 32-column block
    /// (`xq` int8, `xs` f32), as produced by `quant_decode_quantize_x_batch`.
    pub fn matvec_batch(
        &self,
        cuda: &Cuda,
        xq: &DeviceBuffer,
        xs: &DeviceBuffer,
        y: &mut DeviceBuffer,
        n: usize,
    ) -> Result<(), CudaError> {
        aq_matvec_batch_raw(
            cuda,
            &self.codes,
            &self.scales,
            &self.bias,
            xq,
            xs,
            y,
            self.rows,
            n,
            self.blocks_per_row,
            self.cols,
            self.group,
            self.form,
        )
    }

    /// Decodes row `row` into `dst[..cols]` as f32 (embedding lookups).
    pub fn decode_row(
        &self,
        cuda: &Cuda,
        row: usize,
        dst: &mut DeviceBuffer,
    ) -> Result<(), CudaError> {
        const OP: &str = "mantleCudaAqDecodeRow";
        if row >= self.rows {
            return Err(CudaError::invalid(
                OP,
                format!("row {row} outside {}", self.rows),
            ));
        }
        if dst.dtype() != DType::F32 || dst.len() < self.cols {
            return Err(CudaError::invalid(
                OP,
                format!("dst must hold {} f32", self.cols),
            ));
        }
        // SAFETY: `row` is in range, `dst` holds `cols` f32, the stream is live.
        check(
            unsafe {
                ffi::mantleCudaAqDecodeRow(
                    self.codes.u8_const(OP)?,
                    self.scales.u16_const(OP)?,
                    self.bias.u16_const(OP)?,
                    dst.f32_ptr(OP)?,
                    dim(OP, "rows", self.rows)?,
                    dim(OP, "row", row)?,
                    dim(OP, "blocks_per_row", self.blocks_per_row)?,
                    dim(OP, "groups_per_row", self.groups_per_row)?,
                    dim(OP, "cols", self.cols)?,
                    dim(OP, "group", self.group)?,
                    self.form_code(),
                    cuda.stream,
                )
            },
            OP,
        )
    }
}

pub(crate) fn aq_form_code(form: mcf::AqForm) -> i32 {
    match form {
        mcf::AqForm::Offset => 0,
        mcf::AqForm::Min => 1,
    }
}

#[allow(clippy::too_many_arguments)]
fn check_aq_buffers(
    op: &'static str,
    codes: &DeviceBuffer,
    scales: &DeviceBuffer,
    bias: &DeviceBuffer,
    rows: usize,
    cols: usize,
    blocks_per_row: usize,
    group: usize,
) -> Result<usize, CudaError> {
    if rows == 0 || cols == 0 || group == 0 || !group.is_multiple_of(32) {
        return Err(CudaError::invalid(op, "invalid aq matrix geometry"));
    }
    if blocks_per_row != cols.div_ceil(32) {
        return Err(CudaError::invalid(
            op,
            "blocks_per_row disagrees with cols.div_ceil(32)",
        ));
    }
    let groups_per_row = cols.div_ceil(group);
    let need_codes = rows
        .checked_mul(blocks_per_row)
        .and_then(|v| v.checked_mul(16))
        .ok_or_else(|| CudaError::invalid(op, "aq code length overflows"))?;
    let need_scales = rows
        .checked_mul(groups_per_row)
        .ok_or_else(|| CudaError::invalid(op, "aq scale length overflows"))?;
    if codes.dtype() != DType::U8 || codes.len() < need_codes {
        return Err(CudaError::invalid(
            op,
            format!("codes must be U8 with at least {need_codes} bytes"),
        ));
    }
    if scales.dtype() != DType::F16 || scales.len() < need_scales {
        return Err(CudaError::invalid(
            op,
            format!("scales must be F16 with at least {need_scales} elements"),
        ));
    }
    if bias.dtype() != DType::F16 || bias.len() < need_scales {
        return Err(CudaError::invalid(
            op,
            format!("bias must be F16 with at least {need_scales} elements"),
        ));
    }
    Ok(groups_per_row)
}

/// One segment in a fused [`aq_matvec_multi_split`] launch.
pub struct AqSegment<'a> {
    pub codes: &'a DeviceBuffer,
    pub scales: &'a DeviceBuffer,
    pub bias: &'a DeviceBuffer,
    pub y: &'a mut DeviceBuffer,
    pub rows: usize,
}

/// Batched `y[t] = W * x[t]` over `n` pre-quantized activation rows (`xq`, `xs`).
#[allow(clippy::too_many_arguments)]
pub fn aq_matvec_batch_raw(
    cuda: &Cuda,
    codes: &DeviceBuffer,
    scales: &DeviceBuffer,
    bias: &DeviceBuffer,
    xq: &DeviceBuffer,
    xs: &DeviceBuffer,
    y: &mut DeviceBuffer,
    rows: usize,
    n: usize,
    blocks_per_row: usize,
    cols: usize,
    group: usize,
    form: mcf::AqForm,
) -> Result<(), CudaError> {
    const OP: &str = "mantleCudaAqMatVecBatch";
    if n == 0 {
        return Ok(());
    }
    let groups_per_row =
        check_aq_buffers(OP, codes, scales, bias, rows, cols, blocks_per_row, group)?;
    if xq.dtype() != DType::I8 || xq.len() < n * blocks_per_row * 32 {
        return Err(CudaError::invalid(OP, "xq buffer too small or not I8"));
    }
    if xs.dtype() != DType::F32 || xs.len() < n * blocks_per_row {
        return Err(CudaError::invalid(OP, "xs buffer too small or not F32"));
    }
    if y.dtype() != DType::F32 || y.len() < n * rows {
        return Err(CudaError::invalid(OP, "y buffer too small or not F32"));
    }
    // SAFETY: every buffer covers its checked extent and the stream is live.
    check(
        unsafe {
            ffi::mantleCudaAqMatVecBatch(
                codes.u8_const(OP)?,
                scales.u16_const(OP)?,
                bias.u16_const(OP)?,
                xq.i8_const(OP)?,
                xs.f32_const(OP)?,
                y.f32_ptr(OP)?,
                dim(OP, "rows", rows)?,
                dim(OP, "n", n)?,
                dim(OP, "blocks_per_row", blocks_per_row)?,
                dim(OP, "groups_per_row", groups_per_row)?,
                dim(OP, "cols", cols)?,
                dim(OP, "group", group)?,
                aq_form_code(form),
                cuda.stream,
            )
        },
        OP,
    )
}

/// Exact `y = W * x` for an `aq` matrix with `f32` activations.
#[allow(clippy::too_many_arguments)]
pub fn aq_matvec_f32(
    cuda: &Cuda,
    codes: &DeviceBuffer,
    scales: &DeviceBuffer,
    bias: &DeviceBuffer,
    x: &DeviceBuffer,
    y: &mut DeviceBuffer,
    rows: usize,
    blocks_per_row: usize,
    cols: usize,
    group: usize,
    form: mcf::AqForm,
) -> Result<(), CudaError> {
    const OP: &str = "mantleCudaAqMatVecF32";
    let groups_per_row =
        check_aq_buffers(OP, codes, scales, bias, rows, cols, blocks_per_row, group)?;
    if x.dtype() != DType::F32 || x.len() < cols {
        return Err(CudaError::invalid(OP, "x buffer too small or not F32"));
    }
    if y.dtype() != DType::F32 || y.len() < rows {
        return Err(CudaError::invalid(OP, "y buffer too small or not F32"));
    }
    // SAFETY: every buffer covers its checked extent and the stream is live.
    check(
        unsafe {
            ffi::mantleCudaAqMatVecF32(
                codes.u8_const(OP)?,
                scales.u16_const(OP)?,
                bias.u16_const(OP)?,
                x.f32_const(OP)?,
                y.f32_ptr(OP)?,
                dim(OP, "rows", rows)?,
                dim(OP, "blocks_per_row", blocks_per_row)?,
                dim(OP, "groups_per_row", groups_per_row)?,
                dim(OP, "cols", cols)?,
                dim(OP, "group", group)?,
                aq_form_code(form),
                cuda.stream,
            )
        },
        OP,
    )
}

/// Multi-segment `aq` decode matvec sharing one pre-quantized activation
/// (`xq`, `xs`), with optional inline Q+gate head deinterleave on segment 0.
#[allow(clippy::too_many_arguments)]
pub fn aq_matvec_multi_split(
    cuda: &Cuda,
    segments: &mut [AqSegment<'_>],
    split_q_gate: Option<(&mut DeviceBuffer, usize)>,
    xq: &DeviceBuffer,
    xs: &DeviceBuffer,
    cols: usize,
    blocks_per_row: usize,
    group: usize,
    form: mcf::AqForm,
) -> Result<(), CudaError> {
    const OP: &str = "mantleCudaAqMatVecMultiSplit";
    const MAX_SEGS: usize = 6;
    if segments.is_empty() || segments.len() > MAX_SEGS {
        return Err(CudaError::invalid(OP, "segments must hold 1..=6 entries"));
    }
    let mut groups_per_row = 0usize;
    for (idx, seg) in segments.iter().enumerate() {
        groups_per_row = check_aq_buffers(
            OP,
            seg.codes,
            seg.scales,
            seg.bias,
            seg.rows,
            cols,
            blocks_per_row,
            group,
        )?;
        let y_need = if idx == 0 && split_q_gate.is_some() {
            seg.rows / 2
        } else {
            seg.rows
        };
        if seg.y.dtype() != DType::F32 || seg.y.len() < y_need {
            return Err(CudaError::invalid(OP, "segment.y too small or not F32"));
        }
    }
    let mut y2_ptrs = [std::ptr::null_mut(); MAX_SEGS];
    let mut split_dims = [0i32; MAX_SEGS];
    if let Some((gate, head_dim)) = split_q_gate {
        let rows0 = segments[0].rows;
        if head_dim == 0 || !rows0.is_multiple_of(2 * head_dim) {
            return Err(CudaError::invalid(
                OP,
                "segment 0 rows must be a non-zero multiple of 2 * head_dim",
            ));
        }
        if gate.dtype() != DType::F32 || gate.len() < rows0 / 2 {
            return Err(CudaError::invalid(
                OP,
                "split_q_gate.gate too small or not F32",
            ));
        }
        y2_ptrs[0] = gate.f32_ptr(OP)?;
        split_dims[0] = dim(OP, "split_head_dim", head_dim)?;
    }
    if xq.dtype() != DType::I8 || xq.len() < blocks_per_row * 32 {
        return Err(CudaError::invalid(OP, "xq buffer too small or not I8"));
    }
    if xs.dtype() != DType::F32 || xs.len() < blocks_per_row {
        return Err(CudaError::invalid(OP, "xs buffer too small or not F32"));
    }
    let mut c_ptrs = [std::ptr::null(); MAX_SEGS];
    let mut s_ptrs = [std::ptr::null(); MAX_SEGS];
    let mut b_ptrs = [std::ptr::null(); MAX_SEGS];
    let mut y_ptrs = [std::ptr::null_mut(); MAX_SEGS];
    let mut row_counts = [0i32; MAX_SEGS];
    for (idx, seg) in segments.iter_mut().enumerate() {
        c_ptrs[idx] = seg.codes.u8_const(OP)?;
        s_ptrs[idx] = seg.scales.u16_const(OP)?;
        b_ptrs[idx] = seg.bias.u16_const(OP)?;
        y_ptrs[idx] = seg.y.f32_ptr(OP)?;
        row_counts[idx] = dim(OP, "segment.rows", seg.rows)?;
    }
    // SAFETY: every segment covers its validated layout, pointer arrays outlive
    // the call, and the stream is live.
    check(
        unsafe {
            ffi::mantleCudaAqMatVecMultiSplit(
                c_ptrs.as_ptr(),
                s_ptrs.as_ptr(),
                b_ptrs.as_ptr(),
                y_ptrs.as_ptr(),
                y2_ptrs.as_ptr(),
                row_counts.as_ptr(),
                split_dims.as_ptr(),
                dim(OP, "n_segs", segments.len())?,
                xq.i8_const(OP)?,
                xs.f32_const(OP)?,
                dim(OP, "cols", cols)?,
                dim(OP, "blocks_per_row", blocks_per_row)?,
                dim(OP, "groups_per_row", groups_per_row)?,
                dim(OP, "group", group)?,
                aq_form_code(form),
                cuda.stream,
            )
        },
        OP,
    )
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::quant_decode_quantize_x_batch;

    /// The device matvec against an f64 sum over the format crate's decode of
    /// the same payload, for both forms, a partial final block, and more than
    /// one token; then the same codes read with the other form must miss.
    #[test]
    fn aq_matvec_and_decode_match_the_format_crate() {
        let Ok(cuda) = Cuda::new() else {
            eprintln!("skip: no CUDA device");
            return;
        };
        let _gpu = mantle_testkit::gpu_lock();
        let (rows, cols, n) = (37usize, 300usize, 3usize);
        let bpr = cols.div_ceil(32);
        let xs_host: Vec<f32> = (0..n * cols)
            .map(|i| ((i as f32) * 0.21).cos() * 1.3 + (i % 5) as f32 * 0.05)
            .collect();
        for form in [mcf::AqForm::Offset, mcf::AqForm::Min] {
            let dtype = mcf::aq_dtype(form);
            let src: Vec<f32> = (0..rows * cols)
                .map(|i| ((i as f32) * 0.173).sin() * 1.7 - 0.2 + (i % 11) as f32 * 0.03)
                .collect();
            let payload = mcf::encode_aq_tensor(&src, rows, cols, dtype).unwrap();
            let layout = mcf::aq_payload_layout_for(&[rows as u64, cols as u64], dtype).unwrap();
            let w = AqWeights::from_payload(&cuda, &payload, &layout).unwrap();

            let x = cuda.alloc_from(&xs_host).unwrap();
            let mut xq = cuda.alloc_i8(n * bpr * 32).unwrap();
            let mut xsc = cuda.alloc_f32(n * bpr).unwrap();
            quant_decode_quantize_x_batch(&cuda, &mut xq, &mut xsc, &x, n, cols, bpr).unwrap();
            let mut y = cuda.alloc_f32(n * rows).unwrap();
            w.matvec_batch(&cuda, &xq, &xsc, &mut y, n).unwrap();
            let mut got = vec![0.0f32; n * rows];
            y.download(&cuda, &mut got).unwrap();

            let mut dense = vec![0.0f32; rows * cols];
            for (r, row) in dense.chunks_exact_mut(cols).enumerate() {
                mcf::decode_aq_row(&payload, &layout, r, row).unwrap();
            }
            let mut worst = 0.0f64;
            for t in 0..n {
                let xt = &xs_host[t * cols..(t + 1) * cols];
                for r in 0..rows {
                    let want: f64 = (0..cols)
                        .map(|c| f64::from(dense[r * cols + c]) * f64::from(xt[c]))
                        .sum();
                    let scale: f64 = (0..cols)
                        .map(|c| (f64::from(dense[r * cols + c]) * f64::from(xt[c])).abs())
                        .sum();
                    worst = worst.max((f64::from(got[t * rows + r]) - want).abs() / scale);
                }
            }
            // int8 activation rounding bounds the residual near 1/254 per term.
            assert!(worst < 5e-3, "{form:?}: matvec residual {worst:.2e}");

            let mut wrong = AqWeights::from_payload(&cuda, &payload, &layout).unwrap();
            wrong.form = match form {
                mcf::AqForm::Offset => mcf::AqForm::Min,
                mcf::AqForm::Min => mcf::AqForm::Offset,
            };
            let mut y2 = cuda.alloc_f32(n * rows).unwrap();
            wrong.matvec_batch(&cuda, &xq, &xsc, &mut y2, n).unwrap();
            let mut miss = vec![0.0f32; n * rows];
            y2.download(&cuda, &mut miss).unwrap();
            let gap = got
                .iter()
                .zip(&miss)
                .map(|(a, b)| (a - b).abs())
                .fold(0.0f32, f32::max);
            assert!(gap > 0.1, "{form:?}: form not visible ({gap})");
            eprintln!("aq cuda {form:?}: residual {worst:.2e}, wrong-form gap {gap:.2e}");

            let mut row = cuda.alloc_f32(cols).unwrap();
            w.decode_row(&cuda, 5, &mut row).unwrap();
            let mut got_row = vec![0.0f32; cols];
            row.download(&cuda, &mut got_row).unwrap();
            for c in 0..cols {
                let want = dense[5 * cols + c];
                assert!(
                    (got_row[c] - want).abs() <= want.abs() * 2e-7,
                    "{form:?} c{c}"
                );
            }
            assert!(w.decode_row(&cuda, rows, &mut row).is_err());
        }
    }
}
