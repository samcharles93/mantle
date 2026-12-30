//! GPU-accelerated `tc2` / `tc3` trellis quantisation encoder.
//!
//! Matches `mcf/src/tc.rs` numerically and produces identical MCF payloads
//! (BF16 group scales followed by 64-byte alignment padding and packed
//! 64-weight cyclic trellis blocks) using reusable device scratch buffers
//! sized for low VRAM footprints.

use crate::{Blas, Cuda, CudaError, DType, DeviceBuffer, check, dim, ffi};
use mcf::{HessianFactor, SliceCalibration, TC_BLOCK_SIZE, tc_dtype, tc_payload_layout_for};

const MAX_TILE_WORK_BYTES: usize = 64 * 1024 * 1024;

/// Reusable CUDA encoder for `tc2-64`, `tc2-128`, `tc3-64`, and `tc3-128`.
pub struct TcCudaEncoder {
    cuda: Cuda,
    blas: Blas,
    d_work: DeviceBuffer,
    d_err: DeviceBuffer,
    d_scales: DeviceBuffer,
    d_data: DeviceBuffer,
    d_block_imp: DeviceBuffer,
    d_u: DeviceBuffer,
}

impl TcCudaEncoder {
    /// Creates an encoder on device 0 with reusable scratch buffers.
    pub fn new() -> Result<Self, CudaError> {
        let cuda = Cuda::new()?;
        let blas = Blas::new(&cuda)?;
        let d_work = cuda.alloc_f32(1)?;
        let d_err = cuda.alloc_f32(1)?;
        let d_scales = cuda.alloc_u8(2)?;
        let d_data = cuda.alloc_u8(24)?;
        let d_block_imp = cuda.alloc_f32(1)?;
        let d_u = cuda.alloc_f32(1)?;
        Ok(Self {
            cuda,
            blas,
            d_work,
            d_err,
            d_scales,
            d_data,
            d_block_imp,
            d_u,
        })
    }

    /// Encodes one row-major rank-2 `[rows, cols]` `f32` matrix into a `tc*` MCF payload.
    #[allow(clippy::too_many_arguments)]
    pub fn encode_tc_tensor(
        &mut self,
        src: &[f32],
        rows: usize,
        cols: usize,
        bits: u32,
        group: u32,
        importance: Option<&[f32]>,
        factor: Option<&HessianFactor>,
    ) -> Result<(mcf::DType, Vec<u8>), CudaError> {
        const OP: &str = "TcCudaEncoder::encode_tc_tensor";
        let expected = rows
            .checked_mul(cols)
            .ok_or_else(|| CudaError::invalid(OP, "tensor size overflows"))?;
        if rows == 0 || cols == 0 || src.len() != expected {
            return Err(CudaError::invalid(OP, "invalid tc tensor shape or length"));
        }
        let dtype = tc_dtype(bits, group).map_err(|e| CudaError::invalid(OP, e.to_string()))?;
        let layout = tc_payload_layout_for(&[rows as u64, cols as u64], dtype)
            .map_err(|e| CudaError::invalid(OP, e.to_string()))?;
        let scale_len = usize::try_from(layout.scale_bytes)
            .map_err(|_| CudaError::invalid(OP, "scale bytes overflow"))?;
        let data_off = usize::try_from(layout.data_off)
            .map_err(|_| CudaError::invalid(OP, "data_off overflows"))?;
        let data_len = usize::try_from(layout.data_bytes)
            .map_err(|_| CudaError::invalid(OP, "data bytes overflow"))?;
        let total_len = usize::try_from(layout.total_bytes)
            .map_err(|_| CudaError::invalid(OP, "total bytes overflow"))?;
        let mut payload = vec![0u8; total_len];
        let (scale_region, data_tail) = payload.split_at_mut(data_off);
        if let Some(f) = factor {
            self.upload_factor(f, cols, OP)?;
        }
        self.encode_into_regions(
            src,
            rows,
            cols,
            bits,
            group,
            importance,
            factor.is_some(),
            &mut scale_region[..scale_len],
            &mut data_tail[..data_len],
        )?;
        Ok((dtype, payload))
    }

    /// Streams `[experts, rows_per_expert, cols]` slices via `load_slice`, encoding
    /// into a single MCF stacked `tc*` payload. If `shared_factor` is `Some`, it is
    /// uploaded once before encoding all experts.
    #[allow(clippy::too_many_arguments)]
    pub fn encode_tc_stacked_from_slices<'a, L, F>(
        &mut self,
        experts: usize,
        rows_per_expert: usize,
        cols: usize,
        bits: u32,
        group: u32,
        shared_factor: Option<&HessianFactor>,
        mut load_slice: L,
        mut slice_cal: F,
    ) -> Result<(mcf::DType, Vec<u8>), CudaError>
    where
        L: FnMut(usize, &mut [f32]) -> mcf::Result<()>,
        F: FnMut(usize) -> mcf::Result<SliceCalibration<'a>>,
    {
        const OP: &str = "TcCudaEncoder::encode_tc_stacked_from_slices";
        if experts == 0 || rows_per_expert == 0 || cols == 0 {
            return Err(CudaError::invalid(OP, "invalid stacked tc shape"));
        }
        let dtype = tc_dtype(bits, group).map_err(|e| CudaError::invalid(OP, e.to_string()))?;
        let layout = tc_payload_layout_for(
            &[experts as u64, rows_per_expert as u64, cols as u64],
            dtype,
        )
        .map_err(|e| CudaError::invalid(OP, e.to_string()))?;
        let total_len = usize::try_from(layout.total_bytes)
            .map_err(|_| CudaError::invalid(OP, "total bytes overflow"))?;
        let data_off = usize::try_from(layout.data_off)
            .map_err(|_| CudaError::invalid(OP, "data_off overflows"))?;
        let groups = usize::try_from(layout.groups_per_row)
            .map_err(|_| CudaError::invalid(OP, "groups overflow"))?;
        let blocks64 = usize::try_from(layout.blocks64_per_row)
            .map_err(|_| CudaError::invalid(OP, "blocks64 overflow"))?;
        let block_bytes = usize::try_from(layout.block64_bytes)
            .map_err(|_| CudaError::invalid(OP, "block_bytes overflow"))?;
        let expert_scale_bytes = rows_per_expert * groups * 2;
        let expert_data_bytes = rows_per_expert * blocks64 * block_bytes;

        if let Some(shared) = shared_factor {
            self.upload_factor(shared, cols, OP)?;
        }

        let slice_elems = rows_per_expert
            .checked_mul(cols)
            .ok_or_else(|| CudaError::invalid(OP, "slice size overflows"))?;
        let mut host_slice = vec![0.0f32; slice_elems];
        let mut payload = vec![0u8; total_len];
        let (scales_region, data_tail) = payload.split_at_mut(data_off);
        for expert in 0..experts {
            load_slice(expert, &mut host_slice)
                .map_err(|e| CudaError::invalid(OP, e.to_string()))?;
            let cal = slice_cal(expert).map_err(|e| CudaError::invalid(OP, e.to_string()))?;
            let imp = cal.importance.or(cal.own_importance.as_deref());
            if shared_factor.is_none()
                && let Some(f) = cal.factor.as_deref()
            {
                self.upload_factor(f, cols, OP)?;
            }
            let has_factor = shared_factor.is_some() || cal.factor.is_some();
            let sc_dst =
                &mut scales_region[expert * expert_scale_bytes..(expert + 1) * expert_scale_bytes];
            let dt_dst =
                &mut data_tail[expert * expert_data_bytes..(expert + 1) * expert_data_bytes];
            self.encode_into_regions(
                &host_slice,
                rows_per_expert,
                cols,
                bits,
                group,
                imp,
                has_factor,
                sc_dst,
                dt_dst,
            )?;
        }
        Ok((dtype, payload))
    }

    fn ensure_buf(&mut self, dtype: DType, min_len: usize, slot: usize) -> Result<(), CudaError> {
        let cur = match slot {
            0 => &self.d_work,
            1 => &self.d_err,
            2 => &self.d_scales,
            3 => &self.d_data,
            4 => &self.d_block_imp,
            _ => &self.d_u,
        };
        if cur.dtype() == dtype && cur.len() >= min_len {
            return Ok(());
        }
        let alloc = self.cuda.alloc_typed(dtype, min_len.max(1))?;
        match slot {
            0 => self.d_work = alloc,
            1 => self.d_err = alloc,
            2 => self.d_scales = alloc,
            3 => self.d_data = alloc,
            4 => self.d_block_imp = alloc,
            _ => self.d_u = alloc,
        }
        Ok(())
    }

    fn upload_factor(
        &mut self,
        factor: &HessianFactor,
        cols: usize,
        op: &'static str,
    ) -> Result<(), CudaError> {
        if factor.cols() != cols || !cols.is_multiple_of(TC_BLOCK_SIZE) {
            return Err(CudaError::invalid(
                op,
                "tc calibrated encode requires factor width == cols and cols % 64 == 0",
            ));
        }
        if factor.is_act_order() {
            return Err(CudaError::invalid(
                op,
                "tc calibrated encode does not support act-order factors",
            ));
        }
        let u = factor.u_matrix();
        self.ensure_buf(DType::F32, u.len(), 5)?;
        self.d_u.upload_f32_prefix_async(&self.cuda, u)?;
        self.cuda.synchronize()?;
        Ok(())
    }

    #[allow(clippy::too_many_arguments)]
    fn encode_into_regions(
        &mut self,
        src: &[f32],
        rows: usize,
        cols: usize,
        bits: u32,
        group: u32,
        importance: Option<&[f32]>,
        has_factor: bool,
        scale_dst: &mut [u8],
        data_dst: &mut [u8],
    ) -> Result<(), CudaError> {
        const OP: &str = "TcCudaEncoder::encode_into_regions";
        if let Some(imp) = importance
            && imp.len() != cols
        {
            return Err(CudaError::invalid(
                OP,
                format!("tc importance length {} != cols {cols}", imp.len()),
            ));
        }
        let blocks64 = cols.div_ceil(TC_BLOCK_SIZE);
        let group_us = group as usize;
        let groups = cols.div_ceil(group_us);
        let b64_per_group = group_us / TC_BLOCK_SIZE;
        let block_bytes = mcf::tc_block_bytes(bits);

        let block_imp: Vec<f32> = (0..blocks64)
            .map(|b| match importance {
                Some(imp) => {
                    let c0 = b * TC_BLOCK_SIZE;
                    let c1 = (c0 + TC_BLOCK_SIZE).min(cols);
                    let sum: f64 = imp[c0..c1].iter().map(|&v| f64::from(v)).sum();
                    (sum / (c1 - c0).max(1) as f64) as f32
                }
                None => 1.0f32,
            })
            .collect();
        self.ensure_buf(DType::F32, blocks64, 4)?;
        self.d_block_imp
            .upload_f32_prefix_async(&self.cuda, &block_imp)?;

        let row_bytes = cols * 4;
        let max_tile_rows = (MAX_TILE_WORK_BYTES / row_bytes).max(1).min(rows);
        // GPTQ tiles naturally around 64 rows for balance of launch vs SMEM/gemm occupancy.
        let tile_rows = if has_factor {
            max_tile_rows.min(1024)
        } else {
            max_tile_rows
        };

        self.ensure_buf(DType::F32, tile_rows * cols, 0)?;
        self.ensure_buf(DType::U8, tile_rows * groups * 2, 2)?;
        self.ensure_buf(DType::U8, tile_rows * blocks64 * block_bytes, 3)?;
        if has_factor {
            self.ensure_buf(DType::F32, tile_rows * group_us, 1)?;
        }

        let bits_i = dim(OP, "bits", bits as usize)?;
        let group_i = dim(OP, "group", group_us)?;
        let cols_i = dim(OP, "cols", cols)?;

        let mut base = 0usize;
        while base < rows {
            let take = (rows - base).min(tile_rows);
            let take_i = dim(OP, "rows", take)?;
            self.d_work
                .upload_f32_prefix_async(&self.cuda, &src[base * cols..(base + take) * cols])?;

            if has_factor {
                // SAFETY: `d_work` holds `take * cols` f32 values and `cols % 64 == 0`
                // was verified in `upload_factor`.
                let st = unsafe {
                    ffi::mantleCudaRht64RowsInPlaceF32(
                        self.d_work.f32_ptr(OP)?,
                        take_i,
                        cols_i,
                        self.cuda.stream,
                    )
                };
                check(st, OP)?;
                for g in 0..groups {
                    let b0_blk = g * b64_per_group;
                    let nb = (blocks64 - b0_blk).min(b64_per_group);
                    let c0 = b0_blk * TC_BLOCK_SIZE;
                    let c1 = c0 + nb * TC_BLOCK_SIZE;
                    let g_i = i32::try_from(g)
                        .map_err(|_| CudaError::invalid(OP, "group_idx overflows i32"))?;
                    // SAFETY: device scratch buffers hold at least `take * cols`,
                    // `cols * cols`, `blocks64`, `take * groups`, `take * blocks64 * block_bytes`,
                    // and `take * group_us`.
                    let st = unsafe {
                        ffi::mantleCudaTcEncodeGptqGroupF32(
                            self.d_work.f32_const(OP)?,
                            self.d_u.f32_const(OP)?,
                            self.d_block_imp.f32_const(OP)?,
                            self.d_scales.u8_ptr(OP)?.cast::<u16>(),
                            self.d_data.u8_ptr(OP)?,
                            self.d_err.f32_ptr(OP)?,
                            take_i,
                            cols_i,
                            g_i,
                            bits_i,
                            group_i,
                            self.cuda.stream,
                        )
                    };
                    check(st, OP)?;
                    if c1 < cols {
                        self.blas.sgemm_sub_trailing_row_major(
                            &mut self.d_work,
                            &self.d_err,
                            &self.d_u,
                            take,
                            cols,
                            c0,
                            c1,
                        )?;
                    }
                }
            } else {
                // SAFETY: device buffers hold `take * cols`, `blocks64`,
                // `take * groups * 2`, and `take * blocks64 * block_bytes`.
                let st = unsafe {
                    ffi::mantleCudaTcEncodeUnguidedF32(
                        self.d_work.f32_const(OP)?,
                        self.d_block_imp.f32_const(OP)?,
                        self.d_scales.u8_ptr(OP)?.cast::<u16>(),
                        self.d_data.u8_ptr(OP)?,
                        take_i,
                        cols_i,
                        bits_i,
                        group_i,
                        self.cuda.stream,
                    )
                };
                check(st, OP)?;
            }

            let sc_bytes = take * groups * 2;
            let dt_bytes = take * blocks64 * block_bytes;
            let sc_off = base * groups * 2;
            let dt_off = base * blocks64 * block_bytes;
            self.d_scales
                .download_u8_prefix(&self.cuda, &mut scale_dst[sc_off..sc_off + sc_bytes])?;
            self.d_data
                .download_u8_prefix(&self.cuda, &mut data_dst[dt_off..dt_off + dt_bytes])?;
            base += take;
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn decode_all_rows(dtype: mcf::DType, payload: &[u8], rows: usize, cols: usize) -> Vec<f32> {
        let layout = tc_payload_layout_for(&[rows as u64, cols as u64], dtype).expect("layout");
        let mut out = vec![0.0f32; rows * cols];
        for r in 0..rows {
            mcf::decode_tc_row(
                payload,
                &layout,
                r,
                cols,
                &mut out[r * cols..(r + 1) * cols],
            )
            .expect("decode");
        }
        out
    }

    fn mse(a: &[f32], b: &[f32]) -> f64 {
        a.iter()
            .zip(b)
            .map(|(&x, &y)| {
                let d = f64::from(x) - f64::from(y);
                d * d
            })
            .sum::<f64>()
            / a.len().max(1) as f64
    }

    #[test]
    fn tc_cuda_unguided_matches_cpu_across_formats_and_ragged_widths() {
        let _gpu_guard = mantle_testkit::gpu_lock();
        let mut enc = TcCudaEncoder::new().expect("tc cuda encoder");

        for (rows, cols) in [(33usize, 128usize), (17usize, 135usize), (8usize, 64usize)] {
            let mut src: Vec<f32> = (0..rows * cols)
                .map(|i| (((i * 13 + 5) % 41) as f32 - 20.0) * 0.03)
                .collect();
            // Include an all-zero row and zero-group edge case.
            src[..cols].fill(0.0);
            let imp: Vec<f32> = (0..cols).map(|c| 0.5 + (c % 7) as f32 * 0.3).collect();

            for (bits, group) in [(2u32, 64u32), (2u32, 128u32), (3u32, 64u32), (3u32, 128u32)] {
                let (cpu_dt, cpu_payload) =
                    mcf::encode_tc_tensor_weighted(&src, rows, cols, bits, group, Some(&imp))
                        .expect("cpu encode");
                let (gpu_dt, gpu_payload) = enc
                    .encode_tc_tensor(&src, rows, cols, bits, group, Some(&imp), None)
                    .expect("gpu encode");
                assert_eq!(gpu_dt, cpu_dt);
                assert_eq!(gpu_payload.len(), cpu_payload.len());

                let cpu_dec = decode_all_rows(cpu_dt, &cpu_payload, rows, cols);
                let gpu_dec = decode_all_rows(gpu_dt, &gpu_payload, rows, cols);
                assert!(
                    gpu_dec[..cols].iter().all(|&v| v == 0.0),
                    "zero row must stay zero"
                );
                let cpu_mse = mse(&cpu_dec, &src);
                let gpu_mse = mse(&gpu_dec, &src);
                let diff = mantle_testkit::max_abs_diff(&gpu_dec, &cpu_dec);
                assert!(
                    (gpu_mse - cpu_mse).abs() <= cpu_mse * 1e-4 + 1e-7 && diff < 5e-2,
                    "tc{bits}-{group} ({rows}x{cols}): cpu_mse={cpu_mse:.6e} gpu_mse={gpu_mse:.6e} diff={diff:.3e}"
                );
            }
        }
    }

    #[test]
    fn tc_cuda_gptq_calibrated_matches_cpu_across_formats_and_tiling() {
        let _gpu_guard = mantle_testkit::gpu_lock();
        let mut enc = TcCudaEncoder::new().expect("tc cuda encoder");

        let rows = 97usize;
        let cols = 192usize;
        // Build a correlated positive-definite calibration Hessian.
        let mut h = vec![0.0f32; cols * cols];
        for r in 0..120 {
            let x: Vec<f32> = (0..cols)
                .map(|c| {
                    ((r * 17 + c * 7) as f32 * 0.11).sin() + if c % 3 == 0 { 1.5 } else { 0.2 }
                })
                .collect();
            for i in 0..cols {
                for j in 0..cols {
                    h[i * cols + j] += x[i] * x[j] / 120.0;
                }
            }
        }
        let h_rot = mcf::transform_hessian_fwht64(&h, cols).expect("fwht64 hessian");
        let factor = HessianFactor::from_hessian(&h_rot, cols, 0.3, false).expect("factor");
        let imp: Vec<f32> = (0..cols)
            .map(|c| 0.25 + ((c * 3) % 11) as f32 * 0.2)
            .collect();
        let w: Vec<f32> = (0..rows * cols)
            .map(|i| (((i * 19 + 3) % 37) as f32 - 18.0) * 0.035)
            .collect();

        // Synthetic test calibration output error w H w^T.
        let output_mse = |dec: &[f32]| -> f64 {
            let mut sum = 0.0f64;
            for r in 0..rows {
                for i in 0..cols {
                    let di = f64::from(dec[r * cols + i] - w[r * cols + i]);
                    for j in 0..cols {
                        let dj = f64::from(dec[r * cols + j] - w[r * cols + j]);
                        sum += di * f64::from(h[i * cols + j]) * dj;
                    }
                }
            }
            sum / rows as f64
        };

        for (bits, group) in [(2u32, 64u32), (2u32, 128u32), (3u32, 64u32), (3u32, 128u32)] {
            let (cpu_dt, cpu_payload) =
                mcf::encode_tc_tensor_calibrated(&w, rows, cols, bits, group, Some(&imp), &factor)
                    .expect("cpu gptq encode");
            let (gpu_dt, gpu_payload) = enc
                .encode_tc_tensor(&w, rows, cols, bits, group, Some(&imp), Some(&factor))
                .expect("gpu gptq encode");
            let (_, uncal_payload) = enc
                .encode_tc_tensor(&w, rows, cols, bits, group, Some(&imp), None)
                .expect("gpu uncal encode");

            assert_eq!(gpu_dt, cpu_dt);
            assert_eq!(gpu_payload.len(), cpu_payload.len());

            let cpu_dec = decode_all_rows(cpu_dt, &cpu_payload, rows, cols);
            let gpu_dec = decode_all_rows(gpu_dt, &gpu_payload, rows, cols);
            let uncal_dec = decode_all_rows(gpu_dt, &uncal_payload, rows, cols);

            let cpu_out_err = output_mse(&cpu_dec);
            let gpu_out_err = output_mse(&gpu_dec);
            let uncal_out_err = output_mse(&uncal_dec);
            assert!(
                gpu_out_err < uncal_out_err * 0.95,
                "tc{bits}-{group}: expected GPTQ to beat uncalibrated ({gpu_out_err:.4e} vs {uncal_out_err:.4e})"
            );
            assert!(
                (gpu_out_err - cpu_out_err).abs() <= cpu_out_err * 1e-3 + 1e-6,
                "tc{bits}-{group}: CPU={cpu_out_err:.6e} GPU={gpu_out_err:.6e}"
            );
        }
    }

    #[test]
    fn tc_cuda_stacked_from_slices_matches_cpu_with_shared_and_per_expert_factors() {
        let _gpu_guard = mantle_testkit::gpu_lock();
        let mut enc = TcCudaEncoder::new().expect("tc cuda encoder");
        let experts = 3usize;
        let rows = 25usize;
        let cols = 128usize;
        let weights: Vec<f32> = (0..experts * rows * cols)
            .map(|i| (((i * 11 + 7) % 29) as f32 - 14.0) * 0.04)
            .collect();
        let imp_all: Vec<Vec<f32>> = (0..experts)
            .map(|e| {
                (0..cols)
                    .map(|c| 0.5 + ((c + e * 3) % 9) as f32 * 0.1)
                    .collect()
            })
            .collect();

        let (cpu_dt, cpu_payload) =
            mcf::encode_tc_tensor_stacked(&weights, experts, rows, cols, 2, 64, |e| {
                Ok(SliceCalibration {
                    importance: Some(&imp_all[e]),
                    ..SliceCalibration::default()
                })
            })
            .expect("cpu stacked");
        let (gpu_dt, gpu_payload) = enc
            .encode_tc_stacked_from_slices(
                experts,
                rows,
                cols,
                2,
                64,
                None,
                |e, dst| {
                    let s = e * rows * cols;
                    dst.copy_from_slice(&weights[s..s + rows * cols]);
                    Ok(())
                },
                |e| {
                    Ok(SliceCalibration {
                        importance: Some(&imp_all[e]),
                        ..SliceCalibration::default()
                    })
                },
            )
            .expect("gpu stacked");
        assert_eq!(gpu_dt, cpu_dt);
        assert_eq!(gpu_payload.len(), cpu_payload.len());

        let cpu_dec = decode_all_rows(cpu_dt, &cpu_payload, experts * rows, cols);
        let gpu_dec = decode_all_rows(gpu_dt, &gpu_payload, experts * rows, cols);
        let cpu_mse = mse(&cpu_dec, &weights);
        let gpu_mse = mse(&gpu_dec, &weights);
        assert!(
            (gpu_mse - cpu_mse).abs() <= cpu_mse * 1e-4 + 1e-7,
            "stacked unguided MSE mismatch: cpu={cpu_mse:.6e} gpu={gpu_mse:.6e}"
        );

        let mut h = vec![0.0f32; cols * cols];
        for i in 0..cols {
            h[i * cols + i] = 1.0 + (i % 5) as f32 * 0.25;
            if i + 1 < cols {
                h[i * cols + i + 1] = 0.2;
                h[(i + 1) * cols + i] = 0.2;
            }
        }
        let h_rot = mcf::transform_hessian_fwht64(&h, cols).expect("fwht64");
        let factor = HessianFactor::from_hessian(&h_rot, cols, 0.3, false).expect("factor");
        let (cpu_cal_dt, cpu_cal_payload) =
            mcf::encode_tc_tensor_stacked(&weights, experts, rows, cols, 3, 128, |e| {
                Ok(SliceCalibration {
                    importance: Some(&imp_all[e]),
                    factor: Some(std::borrow::Cow::Borrowed(&factor)),
                    ..SliceCalibration::default()
                })
            })
            .expect("cpu stacked cal");
        let (gpu_cal_dt, gpu_cal_payload) = enc
            .encode_tc_stacked_from_slices(
                experts,
                rows,
                cols,
                3,
                128,
                Some(&factor),
                |e, dst| {
                    let s = e * rows * cols;
                    dst.copy_from_slice(&weights[s..s + rows * cols]);
                    Ok(())
                },
                |e| {
                    Ok(SliceCalibration {
                        importance: Some(&imp_all[e]),
                        ..SliceCalibration::default()
                    })
                },
            )
            .expect("gpu stacked cal");
        assert_eq!(gpu_cal_dt, cpu_cal_dt);
        let cpu_cal_dec = decode_all_rows(cpu_cal_dt, &cpu_cal_payload, experts * rows, cols);
        let gpu_cal_dec = decode_all_rows(gpu_cal_dt, &gpu_cal_payload, experts * rows, cols);
        let diff = mantle_testkit::max_abs_diff(&gpu_cal_dec, &cpu_cal_dec);
        assert!(diff < 1e-2, "stacked calibrated max_abs_diff={diff:.3e}");
    }

    #[test]
    fn tc_cuda_sequential_distinct_factors_do_not_reuse_stale_u() {
        let _gpu_guard = mantle_testkit::gpu_lock();
        let mut enc = TcCudaEncoder::new().expect("TcCudaEncoder::new");

        let rows = 32usize;
        let cols = 128usize;
        let src: Vec<f32> = (0..rows * cols)
            .map(|i| (((i * 19 + 7) % 89) as f32 - 44.0) * 0.025)
            .collect();

        // Build Hessian factor A (weak coupling, nearly uniform diagonal).
        let mut h_a = vec![0.0f32; cols * cols];
        for i in 0..cols {
            h_a[i * cols + i] = 1.0 + (i % 3) as f32 * 0.1;
            if i + 1 < cols {
                h_a[i * cols + i + 1] = 0.05;
                h_a[(i + 1) * cols + i] = 0.05;
            }
        }
        let h_a_rot = mcf::transform_hessian_fwht64(&h_a, cols).expect("fwht64 a");
        let factor_a = HessianFactor::from_hessian(&h_a_rot, cols, 0.3, false).expect("factor a");
        let (cpu_a_dt, cpu_a_payload) =
            mcf::encode_tc_tensor_calibrated(&src, rows, cols, 2, 64, None, &factor_a)
                .expect("cpu a");
        let (gpu_a_dt, gpu_a_payload) = enc
            .encode_tc_tensor(&src, rows, cols, 2, 64, None, Some(&factor_a))
            .expect("gpu a");
        drop(factor_a);

        // Build markedly different Hessian factor B after dropping A (guards allocator ABA).
        let mut h_b = vec![0.0f32; cols * cols];
        for i in 0..cols {
            h_b[i * cols + i] = if i < cols / 2 { 100.0 } else { 1.0 };
            if i + 1 < cols {
                let off = if i + 1 < cols / 2 {
                    30.0
                } else if i >= cols / 2 {
                    0.3
                } else {
                    0.0
                };
                h_b[i * cols + i + 1] = off;
                h_b[(i + 1) * cols + i] = off;
            }
        }
        let h_b_rot = mcf::transform_hessian_fwht64(&h_b, cols).expect("fwht64 b");
        let factor_b = HessianFactor::from_hessian(&h_b_rot, cols, 0.3, false).expect("factor b");
        let (cpu_b_dt, cpu_b_payload) =
            mcf::encode_tc_tensor_calibrated(&src, rows, cols, 2, 64, None, &factor_b)
                .expect("cpu b");
        let (gpu_b_dt, gpu_b_payload) = enc
            .encode_tc_tensor(&src, rows, cols, 2, 64, None, Some(&factor_b))
            .expect("gpu b");

        assert_eq!(gpu_a_dt, cpu_a_dt);
        assert_eq!(gpu_b_dt, cpu_b_dt);
        let cpu_a_dec = decode_all_rows(cpu_a_dt, &cpu_a_payload, rows, cols);
        let gpu_a_dec = decode_all_rows(gpu_a_dt, &gpu_a_payload, rows, cols);
        let diff_a = mantle_testkit::max_abs_diff(&gpu_a_dec, &cpu_a_dec);
        assert!(diff_a < 1e-2, "factor A max_abs_diff={diff_a:.3e}");

        let cpu_b_dec = decode_all_rows(cpu_b_dt, &cpu_b_payload, rows, cols);
        let gpu_b_dec = decode_all_rows(gpu_b_dt, &gpu_b_payload, rows, cols);
        let diff_b = mantle_testkit::max_abs_diff(&gpu_b_dec, &cpu_b_dec);
        assert!(diff_b < 1e-2, "factor B max_abs_diff={diff_b:.3e}");
        assert_ne!(
            gpu_a_payload, gpu_b_payload,
            "distinct Hessian factors must produce distinct GPU encodings"
        );
    }

    #[ignore]
    #[test]
    fn tc_cuda_nemochonk_shape_timing() {
        let _gpu_guard = mantle_testkit::gpu_lock();
        let mut enc = TcCudaEncoder::new().expect("TcCudaEncoder::new");
        let experts = 16usize;

        let make_weights = |n_experts: usize, rows: usize, cols: usize| -> Vec<f32> {
            (0..n_experts * rows * cols)
                .map(|i| (((i * 17 + 11) % 97) as f32 - 48.0) / 350.0)
                .collect()
        };

        // Case A: NemoChonk w1 shape [4096, 768] with GPTQ Hessian factor (28 layers in 95B).
        let (w1_rows, w1_cols) = (4096usize, 768usize);
        let w1_weights = make_weights(experts, w1_rows, w1_cols);
        let w1_imp: Vec<f32> = (0..w1_cols).map(|c| 1.0 + (c % 7) as f32 * 0.15).collect();
        let mut h = vec![0.0f32; w1_cols * w1_cols];
        for i in 0..w1_cols {
            h[i * w1_cols + i] = 1.0 + (i % 5) as f32 * 0.25;
            if i + 1 < w1_cols {
                h[i * w1_cols + i + 1] = 0.2;
                h[(i + 1) * w1_cols + i] = 0.2;
            }
        }
        let h_rot = mcf::transform_hessian_fwht64(&h, w1_cols).expect("fwht64");
        let w1_factor =
            HessianFactor::from_hessian(&h_rot, w1_cols, 0.3, false).expect("w1 factor");

        // Case B: NemoChonk w2 shape [768, 4096] unguided (28 layers in 95B).
        let (w2_rows, w2_cols) = (768usize, 4096usize);
        let w2_weights = make_weights(experts, w2_rows, w2_cols);
        let w2_imp: Vec<f32> = (0..w2_cols).map(|c| 1.0 + (c % 7) as f32 * 0.15).collect();

        for (label, bits, block_size) in [("tc2-64", 2u32, 64u32), ("tc3-128", 3u32, 128u32)] {
            // Warm up module + buffer allocations so timing measures steady state.
            let _ = enc
                .encode_tc_stacked_from_slices(
                    1,
                    w1_rows,
                    w1_cols,
                    bits,
                    block_size,
                    Some(&w1_factor),
                    |_e, dst| {
                        dst.copy_from_slice(&w1_weights[..w1_rows * w1_cols]);
                        Ok(())
                    },
                    |_e| {
                        Ok(SliceCalibration {
                            importance: Some(&w1_imp),
                            ..SliceCalibration::default()
                        })
                    },
                )
                .expect("warmup w1");

            let t0 = std::time::Instant::now();
            let (_dt, _payload) = enc
                .encode_tc_stacked_from_slices(
                    experts,
                    w1_rows,
                    w1_cols,
                    bits,
                    block_size,
                    Some(&w1_factor),
                    |e, dst| {
                        let s = e * w1_rows * w1_cols;
                        dst.copy_from_slice(&w1_weights[s..s + w1_rows * w1_cols]);
                        Ok(())
                    },
                    |e| {
                        let _ = e;
                        Ok(SliceCalibration {
                            importance: Some(&w1_imp),
                            ..SliceCalibration::default()
                        })
                    },
                )
                .expect("bench w1");
            let w1_ms = t0.elapsed().as_secs_f64() * 1000.0;
            let w1_per_expert_ms = w1_ms / experts as f64;
            let w1_stack_s = w1_per_expert_ms * 512.0 / 1000.0;

            let _ = enc
                .encode_tc_stacked_from_slices(
                    1,
                    w2_rows,
                    w2_cols,
                    bits,
                    block_size,
                    None,
                    |_e, dst| {
                        dst.copy_from_slice(&w2_weights[..w2_rows * w2_cols]);
                        Ok(())
                    },
                    |_e| {
                        Ok(SliceCalibration {
                            importance: Some(&w2_imp),
                            ..SliceCalibration::default()
                        })
                    },
                )
                .expect("warmup w2");

            let t1 = std::time::Instant::now();
            let (_dt2, _payload2) = enc
                .encode_tc_stacked_from_slices(
                    experts,
                    w2_rows,
                    w2_cols,
                    bits,
                    block_size,
                    None,
                    |e, dst| {
                        let s = e * w2_rows * w2_cols;
                        dst.copy_from_slice(&w2_weights[s..s + w2_rows * w2_cols]);
                        Ok(())
                    },
                    |e| {
                        let _ = e;
                        Ok(SliceCalibration {
                            importance: Some(&w2_imp),
                            ..SliceCalibration::default()
                        })
                    },
                )
                .expect("bench w2");
            let w2_ms = t1.elapsed().as_secs_f64() * 1000.0;
            let w2_per_expert_ms = w2_ms / experts as f64;
            let w2_stack_s = w2_per_expert_ms * 512.0 / 1000.0;

            let total_56_min = 28.0 * (w1_stack_s + w2_stack_s) / 60.0;
            eprintln!(
                "[nemochonk-timing] {label}: w1([4096,768] GPTQ) {w1_per_expert_ms:.2} ms/exp ({w1_stack_s:.2} s/512-exp stack), \
w2([768,4096] unguided) {w2_per_expert_ms:.2} ms/exp ({w2_stack_s:.2} s/512-exp stack) -> projected 56 MoE stacks: {total_56_min:.2} min"
            );
        }
    }
}
