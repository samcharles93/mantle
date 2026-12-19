//! Temporary block-int8 weights for calibration. The mapped source stays intact.

use super::*;
use mantle_engine::forward::{ForwardError, capture_stacked_moe};
use std::cell::RefCell;

impl DeviceModel {
    /// Uploads dense, host-routed expert stacks for Q8 calibration. Returns
    /// the model, number of converted layers and additional resident bytes.
    pub fn with_q8_capture_experts(mut self) -> Result<(Self, usize, usize), DeviceError> {
        let scratch = Rc::new(RefCell::new(None));
        let mut layers = 0;
        let mut bytes = 0;
        for layer in &mut self.layers {
            let DeviceFfn::HostRouted(host) = &mut layer.ffn else {
                if matches!(layer.ffn, DeviceFfn::DeviceRouted(_)) {
                    return Err(unsupported("Q8 capture requires host routing"));
                }
                continue;
            };
            let MoEExperts::Stacked(stack) = &host.block.experts else {
                return Err(unsupported("Q8 capture requires stacked experts"));
            };
            if host.pool.is_some() || host.q8_capture.is_some() {
                return Err(unsupported("Q8 capture requires unpooled source weights"));
            }
            let gate_up = Matrix::upload(
                &self.cuda,
                &stack.gate_up,
                stack.experts,
                stack
                    .intermediate
                    .checked_mul(2)
                    .ok_or_else(|| shape("Q8 capture", "gate/up width overflow"))?,
                host.hidden,
            )?;
            let down = Matrix::upload(
                &self.cuda,
                &stack.down,
                stack.experts,
                host.hidden,
                stack.intermediate,
            )?;
            bytes += gate_up.byte_len() + down.byte_len();
            host.q8_capture = Some(Experts {
                gate_up,
                down,
                scratch: Rc::clone(&scratch),
            });
            layers += 1;
        }
        if layers == 0 {
            return Err(unsupported("Q8 capture found no dense stacked experts"));
        }
        Ok((self, layers, bytes))
    }
}

pub(super) struct Experts {
    gate_up: Matrix,
    down: Matrix,
    // Layers run serially on one stream, so they share one staging slab.
    scratch: Rc<RefCell<Option<DeviceBuffer>>>,
}

impl Experts {
    pub(super) fn run(
        &self,
        cuda: &Cuda,
        block: &MoELayer,
        xs: &[f32],
        out: &mut [f32],
    ) -> Result<(), ForwardError> {
        capture_stacked_moe(
            block,
            self.gate_up.cols,
            xs,
            out,
            |slots, x, y| {
                self.gate_up
                    .project(cuda, slots, x, y, &mut self.scratch.borrow_mut())
                    .map_err(|e| e.to_string())
            },
            |slots, x, y| {
                self.down
                    .project(cuda, slots, x, y, &mut self.scratch.borrow_mut())
                    .map_err(|e| e.to_string())
            },
        )
    }
}

struct Matrix {
    q: DeviceBuffer,
    scales: DeviceBuffer,
    rows: usize,
    cols: usize,
}

impl Matrix {
    fn byte_len(&self) -> usize {
        self.q.byte_len() + self.scales.byte_len()
    }

    fn upload(
        cuda: &Cuda,
        weight: &StackedMat,
        experts: usize,
        rows: usize,
        cols: usize,
    ) -> Result<Self, DeviceError> {
        let StackedMat::Dense(mat) = weight else {
            return Err(unsupported(
                "Q8 capture requires floating-point stacked experts",
            ));
        };
        if rows == 0
            || cols == 0
            || experts == 0
            || mat.stride != cols
            || mat.cols != cols
            || rows.checked_mul(experts) != Some(mat.rows)
        {
            return Err(shape("Q8 capture", "invalid expert matrix dimensions"));
        }
        let bpr = cols.div_ceil(32);
        let padded = mat
            .rows
            .checked_mul(bpr)
            .and_then(|n| n.checked_mul(32))
            .ok_or_else(|| shape("Q8 capture", "padded weight size overflow"))?;
        let q = cuda.alloc_i8(padded)?;
        let scales = cuda.alloc_f32(padded / 32)?;
        // Limit staging to 16 MiB and fit the quantizer's grid.y limit.
        let chunk = (4_194_304 / cols).clamp(1, 65535).min(mat.rows);
        let mut host = Vec::with_capacity(chunk * cols);
        let staging = cuda.alloc_f32(chunk * cols)?;
        let size = match mat.dtype {
            ModelDType::BF16 | ModelDType::F16 => 2,
            ModelDType::F32 => 4,
            _ => return Err(unsupported("Q8 capture expects BF16, F16 or F32 weights")),
        };
        for (i, raw) in mat.raw().chunks(chunk * cols * size).enumerate() {
            host.clear();
            match mat.dtype {
                ModelDType::F32 => host.extend(
                    raw.as_chunks::<4>()
                        .0
                        .iter()
                        .map(|&b| f32::from_le_bytes(b)),
                ),
                _ => {
                    let decode = if mat.dtype == ModelDType::BF16 {
                        mcf::bf16_to_f32
                    } else {
                        mcf::fp16_to_f32
                    };
                    host.extend(
                        raw.as_chunks::<2>()
                            .0
                            .iter()
                            .map(|&b| decode(u16::from_le_bytes(b))),
                    );
                }
            }
            let n = host.len() / cols;
            let start = i * chunk * bpr;
            let mut codes = q.view(start * 32, n * bpr * 32)?;
            let mut scale = scales.view(start, n * bpr)?;
            staging.view(0, host.len())?.upload(cuda, &host)?;
            crate::quant_decode_quantize_x_batch(
                cuda, &mut codes, &mut scale, &staging, n, cols, bpr,
            )?;
        }
        cuda.synchronize()?;
        Ok(Self {
            q,
            scales,
            rows,
            cols,
        })
    }

    fn project(
        &self,
        cuda: &Cuda,
        slots: &[(usize, usize, f32)],
        x: &[f32],
        y: &mut [f32],
        scratch: &mut Option<DeviceBuffer>,
    ) -> Result<(), CudaError> {
        let need = x.len() + y.len();
        if scratch.as_ref().is_none_or(|buf| buf.len() < need) {
            *scratch = Some(cuda.alloc_f32(need)?);
        }
        let buf = scratch.as_ref().expect("allocated Q8 staging slab");
        let input = buf.view(0, x.len())?;
        let output = buf.view(x.len(), y.len())?;
        input.upload(cuda, x)?;
        let bpr = self.cols.div_ceil(32);
        let blocks = self.rows * bpr;
        let mut start = 0;
        for group in slots.chunk_by(|a, b| a.0 == b.0) {
            let expert = group[0].0;
            let n = group.len();
            let codes = self.q.view(expert * blocks * 32, blocks * 32)?;
            let scales = self.scales.view(expert * blocks, blocks)?;
            let src = input.view(start * self.cols, n * self.cols)?;
            let mut dst = output.view(start * self.rows, n * self.rows)?;
            crate::quant_matvec_cached_batch(
                cuda, &codes, &scales, &src, &mut dst, self.rows, n, self.cols, bpr,
            )?;
            start += n;
        }
        output.download(cuda, y)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn q8_expert_upload_preserves_tail_block_and_last_chunk() {
        let Ok(cuda) = Cuda::new() else { return };
        // The very last row crosses the quantizer's 65535-row launch limit.
        let (experts, rows, cols) = (1024, 64, 33);
        for (dtype, encode) in [
            (ModelDType::BF16, mcf::bf16_from_f32 as fn(f32) -> u16),
            (ModelDType::F16, mcf::float32_to_fp16),
        ] {
            let mut data = vec![0; experts * rows * cols * 2];
            for i in 0..experts * rows {
                let offset = i * cols * 2;
                let sign = if i < rows { 1.0 } else { -1.0 };
                data[offset..offset + 2].copy_from_slice(&encode(sign).to_le_bytes());
                let tail = offset + (cols - 1) * 2;
                data[tail..tail + 2].copy_from_slice(&encode((i % rows + 1) as f32).to_le_bytes());
            }
            let mat = Mat::from_owned(experts * rows, cols, dtype, data).unwrap();
            let matrix =
                Matrix::upload(&cuda, &StackedMat::Dense(mat), experts, rows, cols).unwrap();
            let slots = [(0, 0, 1.0), (experts - 1, 1, 1.0), (experts - 1, 2, 1.0)];
            let mut input = vec![1.0; slots.len() * cols];
            input[3 * cols - 1] = -1.0;
            let mut output = vec![0.0; slots.len() * rows];
            matrix
                .project(&cuda, &slots, &input, &mut output, &mut None)
                .unwrap();
            let mut residual = 0.0_f32;
            let mut wrong = 0.0_f32;
            for (i, &y) in output.iter().enumerate() {
                let tail = (i % rows + 1) as f32;
                let expected = match i / rows {
                    0 => 1.0 + tail,
                    1 => -1.0 + tail,
                    _ => -1.0 - tail,
                };
                assert!(y.is_finite());
                residual = residual.max((y - expected).abs());
                wrong = wrong.max((y + expected).abs());
            }
            eprintln!("{dtype}: residual {residual}, negated input {wrong}");
            assert!(residual < 1e-4 && wrong > 100.0);
        }
    }
}
