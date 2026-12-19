//! Temporary block-int8 weights for calibration. The mapped source stays intact.

use super::*;
use mantle_engine::forward::{ForwardError, capture_stacked_moe};
use std::cell::RefCell;

impl DeviceModel {
    /// Cache complete expert layers in free VRAM. Uncached layers keep their
    /// original host weights. Returns the model, cached layer count and bytes.
    pub fn with_q8_capture_experts(mut self) -> Result<(Self, usize, usize), DeviceError> {
        let (free, total) = self.cuda.mem_info()?;
        // Batched prefill and the routed projection slab are allocated on first use.
        let reserve = (total / 8).clamp(FIT_HEADROOM, 2 << 30);
        eprintln!(
            "probe: {} MiB free on CUDA, reserving {} MiB for execution",
            free >> 20,
            reserve >> 20
        );
        let (layers, bytes) = self.place_q8_capture(free.saturating_sub(reserve))?;
        Ok((self, layers, bytes))
    }

    fn place_q8_capture(&mut self, budget: usize) -> Result<(usize, usize), DeviceError> {
        let scratch = Rc::new(RefCell::new(None));
        let mut layers = 0;
        let mut bytes = 0;
        let mut eligible = 0;
        let mut remaining = budget;
        for (index, layer) in self.layers.iter_mut().enumerate() {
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
            eligible += 1;
            let gate_up = Upload::plan(
                &stack.gate_up,
                stack.experts,
                stack
                    .intermediate
                    .checked_mul(2)
                    .ok_or_else(|| shape("Q8 capture", "gate/up width overflow"))?,
                host.hidden,
            )?;
            let down = Upload::plan(&stack.down, stack.experts, host.hidden, stack.intermediate)?;
            let need = gate_up
                .bytes
                .checked_add(down.bytes)
                .ok_or_else(|| shape("Q8 capture", "layer size overflow"))?;
            if need > remaining {
                continue;
            }
            eprintln!(
                "probe: converting layer {index} to Q8 ({:.2} MiB)",
                need as f64 / 1048576.0
            );
            // Publish only a complete pair. A concurrent allocation can invalidate the budget.
            let pair = gate_up
                .upload(&self.cuda)
                .and_then(|gate| down.upload(&self.cuda).map(|down| (gate, down)));
            let (gate_up, down) = match pair {
                Ok(pair) => pair,
                Err(DeviceError::Cuda(err)) if err.operation == "cudaMalloc" && err.code() == 2 => {
                    eprintln!(
                        "probe: CUDA allocation failed at layer {index}, keeping remaining experts on host"
                    );
                    remaining = 0;
                    continue;
                }
                Err(err) => return Err(err),
            };
            bytes += need;
            remaining -= need;
            host.q8_capture = Some(Experts {
                gate_up,
                down,
                scratch: Rc::clone(&scratch),
            });
            layers += 1;
        }
        if eligible == 0 {
            return Err(unsupported("Q8 capture found no dense stacked experts"));
        }
        eprintln!(
            "probe: {layers}/{eligible} expert layers on CUDA Q8, {} on host at source precision",
            eligible - layers
        );
        Ok((layers, bytes))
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

struct Upload<'a> {
    mat: &'a Mat,
    rows: usize,
    blocks: usize,
    bytes: usize,
}

impl<'a> Upload<'a> {
    fn plan(
        weight: &'a StackedMat,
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
        if !matches!(
            mat.dtype,
            ModelDType::BF16 | ModelDType::F16 | ModelDType::F32
        ) {
            return Err(unsupported("Q8 capture expects BF16, F16 or F32 weights"));
        }
        let blocks = mat
            .rows
            .checked_mul(cols.div_ceil(32))
            .ok_or_else(|| shape("Q8 capture", "block count overflow"))?;
        let bytes = blocks
            .checked_mul(32 + size_of::<f32>())
            .ok_or_else(|| shape("Q8 capture", "matrix size overflow"))?;
        Ok(Self {
            mat,
            rows,
            blocks,
            bytes,
        })
    }

    fn upload(self, cuda: &Cuda) -> Result<Matrix, DeviceError> {
        let Self {
            mat, rows, blocks, ..
        } = self;
        let cols = mat.cols;
        let bpr = cols.div_ceil(32);
        let q = cuda.alloc_i8(blocks * 32)?;
        let scales = cuda.alloc_f32(blocks)?;
        // Limit staging to 16 MiB and fit the quantizer's grid.y limit.
        let chunk = (4_194_304 / cols).clamp(1, 65535).min(mat.rows);
        let mut host = Vec::with_capacity(chunk * cols);
        let staging = cuda.alloc_f32(chunk * cols)?;
        let size = if mat.dtype == ModelDType::F32 { 4 } else { 2 };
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
        Ok(Matrix {
            q,
            scales,
            rows,
            cols,
        })
    }
}

impl Matrix {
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
    fn mixed_capture_keeps_both_projections_and_collects_every_layer() {
        use mantle_engine::taps::{self, StackedMomentMode, StackedTapSpec};
        let Ok(cuda) = Cuda::new() else { return };
        let _guard = mantle_testkit::gpu_lock();
        let opts = DeviceOptions {
            max_context: 16,
            moe_placement: Some(MoePlacement::HostOnly),
            graph_replay: false,
            ..Default::default()
        };
        let path = concat!(
            env!("CARGO_MANIFEST_DIR"),
            "/../oracle/qwen4_moe/tiny-model/tiny.mcf"
        );
        let mut device = DeviceModel::load(cuda, path, &opts).unwrap();
        let mut specs = Vec::new();
        let mut layer_bytes = 0;
        for layer in &device.layers {
            let DeviceFfn::HostRouted(host) = &layer.ffn else {
                continue;
            };
            let MoEExperts::Stacked(s) = &host.block.experts else {
                panic!()
            };
            for (name, cols) in [
                (&s.gate_up_name, host.hidden),
                (&s.down_name, s.intermediate),
            ] {
                specs.push(StackedTapSpec {
                    name: name.clone(),
                    experts: s.experts,
                    cols,
                    rows_per_expert: 2,
                    moment_mode: StackedMomentMode::ImportanceOnly,
                });
            }
            layer_bytes = s.experts
                * 36
                * (2 * s.intermediate * host.hidden.div_ceil(32)
                    + host.hidden * s.intermediate.div_ceil(32));
        }
        assert!(specs.len() >= 4);
        assert_eq!(device.place_q8_capture(layer_bytes - 1).unwrap(), (0, 0));
        assert_eq!(
            device.place_q8_capture(layer_bytes).unwrap(),
            (1, layer_bytes)
        );
        let session = taps::begin_with_stacked(&[], &specs, 2, false);
        let logits = device.prefill(&[1, 2, 3, 4]).unwrap();
        assert!(!logits.is_empty() && logits.iter().all(|v| v.is_finite()));
        let capture = session.finish();
        for spec in specs {
            let stack = capture.stacked(&spec.name).unwrap();
            assert!(
                (0..spec.experts).any(|i| stack.routed_calls(i) > 0),
                "{}",
                spec.name
            );
        }
    }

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
            let matrix = Upload::plan(&StackedMat::Dense(mat), experts, rows, cols)
                .unwrap()
                .upload(&cuda)
                .unwrap();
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
