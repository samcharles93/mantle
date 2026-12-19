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
        match self.form {
            mcf::AqForm::Offset => 0,
            mcf::AqForm::Min => 1,
        }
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
        const OP: &str = "mantleCudaAqMatVecBatch";
        if n == 0 {
            return Ok(());
        }
        let need = |buf: &DeviceBuffer, dtype: DType, len: usize, name: &str| {
            if buf.dtype() != dtype || buf.len() < len {
                return Err(CudaError::invalid(
                    OP,
                    format!("{name} must be {dtype:?} with at least {len} elements"),
                ));
            }
            Ok(())
        };
        need(xq, DType::I8, n * self.blocks_per_row * 32, "xq")?;
        need(xs, DType::F32, n * self.blocks_per_row, "xs")?;
        need(y, DType::F32, n * self.rows, "y")?;
        // SAFETY: every buffer was checked against its kernel extent above and
        // the stream is live.
        check(
            unsafe {
                ffi::mantleCudaAqMatVecBatch(
                    self.codes.u8_const(OP)?,
                    self.scales.u16_const(OP)?,
                    self.bias.u16_const(OP)?,
                    xq.i8_const(OP)?,
                    xs.f32_const(OP)?,
                    y.f32_ptr(OP)?,
                    dim(OP, "rows", self.rows)?,
                    dim(OP, "n", n)?,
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
