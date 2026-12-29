//! Safe CUDA wrappers for two-tap grouped dynamic causal convolution.
//!
//! Shared by sidecar drafter architectures (DFlash 2 and DSpine2) for both
//! `prepare` (`stage = 0`) and `finish` (`stage = 1`) convolutions.

use std::ffi::c_void;

use crate::{Cuda, CudaError, DType, DeviceBuffer, check, dim, ffi};

unsafe extern "C" {
    fn mantleCudaGroupedDynamicConv2F32(
        x: *const f32,
        base_kernel: *const c_void,
        base_is_bf16: i32,
        dyn_w: *const f32,
        out: *mut f32,
        rows: i32,
        hidden: i32,
        group_size: i32,
        stage: i32,
        stream: ffi::CudaStream,
    ) -> i32;
}

fn require_exact_f32(
    op: &'static str,
    buf: &DeviceBuffer,
    expected: usize,
    name: &'static str,
) -> Result<(), CudaError> {
    if buf.dtype() != DType::F32 {
        return Err(CudaError::invalid(
            op,
            format!("{name} must be F32, got {:?}", buf.dtype()),
        ));
    }
    if buf.len() != expected {
        return Err(CudaError::invalid(
            op,
            format!("{name} has {} elements, expected {expected}", buf.len()),
        ));
    }
    Ok(())
}

fn ensure_non_aliasing(
    op: &'static str,
    out: &DeviceBuffer,
    inputs: &[(&'static str, &DeviceBuffer)],
) -> Result<(), CudaError> {
    let out_start = out.address();
    let out_end = out_start.saturating_add(out.byte_len());
    for &(name, buf) in inputs {
        let buf_start = buf.address();
        let buf_end = buf_start.saturating_add(buf.byte_len());
        if out_start < buf_end && buf_start < out_end {
            return Err(CudaError::invalid(op, format!("out must not alias {name}")));
        }
    }
    Ok(())
}

/// Applies the two-tap grouped dynamic causal convolution over `[rows, hidden]`
/// activations for `stage` (`0` = prepare/pre, `1` = finish/post).
///
/// Kept separate from single-step short-conv wrappers because this op has no
/// persistent recurrent state and zero-pads slot `0`'s previous tap directly.
///
/// Shapes:
/// - `x`: `[rows, hidden]` (`F32`)
/// - `base_kernel`: `[2, 2, hidden]` (`F32` or `BF16`)
/// - `dyn_w`: `[rows, 2, 2, hidden / group_size]` (`F32`)
/// - `out`: `[rows, hidden]` (`F32`, non-aliasing)
#[allow(clippy::too_many_arguments)]
pub fn grouped_dynamic_conv2(
    cuda: &Cuda,
    x: &DeviceBuffer,
    base_kernel: &DeviceBuffer,
    dyn_w: &DeviceBuffer,
    out: &mut DeviceBuffer,
    rows: usize,
    hidden: usize,
    group_size: usize,
    stage: usize,
) -> Result<(), CudaError> {
    const OP: &str = "mantleCudaGroupedDynamicConv2F32";
    if stage >= 2 {
        return Err(CudaError::invalid(
            OP,
            format!("stage must be 0 or 1, got {stage}"),
        ));
    }
    let rows_cuda = dim(OP, "rows", rows)?;
    let hidden_cuda = dim(OP, "hidden", hidden)?;
    let group_size_cuda = dim(OP, "group_size", group_size)?;
    let stage_cuda = i32::try_from(stage).map_err(|_| {
        CudaError::invalid(OP, format!("stage = {stage} does not fit in a CUDA int"))
    })?;
    if !hidden.is_multiple_of(group_size) {
        return Err(CudaError::invalid(
            OP,
            format!("hidden ({hidden}) must be divisible by group_size ({group_size})"),
        ));
    }
    let groups = hidden / group_size;

    let act_elems = rows
        .checked_mul(hidden)
        .ok_or_else(|| CudaError::invalid(OP, "rows * hidden overflows usize"))?;
    let base_elems = 4usize
        .checked_mul(hidden)
        .ok_or_else(|| CudaError::invalid(OP, "4 * hidden overflows usize"))?;
    let dyn_elems = rows
        .checked_mul(4)
        .and_then(|v| v.checked_mul(groups))
        .ok_or_else(|| CudaError::invalid(OP, "rows * 4 * groups overflows usize"))?;

    require_exact_f32(OP, x, act_elems, "x")?;
    require_exact_f32(OP, dyn_w, dyn_elems, "dyn_w")?;
    require_exact_f32(OP, out, act_elems, "out")?;

    let (base_ptr, base_is_bf16) = match base_kernel.dtype() {
        DType::F32 => (base_kernel.f32_const(OP)?.cast::<c_void>(), 0),
        DType::BF16 => (base_kernel.u16_const(OP)?.cast::<c_void>(), 1),
        other => {
            return Err(CudaError::invalid(
                OP,
                format!("base_kernel must be F32 or BF16, got {other:?}"),
            ));
        }
    };
    if base_kernel.len() != base_elems {
        return Err(CudaError::invalid(
            OP,
            format!(
                "base_kernel has {} elements, expected {base_elems}",
                base_kernel.len()
            ),
        ));
    }

    ensure_non_aliasing(
        OP,
        out,
        &[("x", x), ("base_kernel", base_kernel), ("dyn_w", dyn_w)],
    )?;

    let x_ptr = x.f32_const(OP)?;
    let dyn_ptr = dyn_w.f32_const(OP)?;
    let out_ptr = out.f32_ptr(OP)?;

    // SAFETY: Buffer dtypes, exact lengths, non-aliasing ranges, and positive CUDA
    // dimensions are validated above, and `cuda.stream` is live.
    check(
        unsafe {
            mantleCudaGroupedDynamicConv2F32(
                x_ptr,
                base_ptr,
                base_is_bf16,
                dyn_ptr,
                out_ptr,
                rows_cuda,
                hidden_cuda,
                group_size_cuda,
                stage_cuda,
                cuda.stream,
            )
        },
        OP,
    )
}

#[cfg(test)]
mod tests {
    use super::*;
    use mantle_testkit::max_abs_diff;

    fn f32_to_bf16_bits(v: f32) -> u16 {
        let bits = v.to_bits();
        let round = bits.wrapping_add(0x7fff + ((bits >> 16) & 1));
        (round >> 16) as u16
    }

    fn bf16_bits_to_f32(bits: u16) -> f32 {
        f32::from_bits(u32::from(bits) << 16)
    }

    fn cpu_grouped_dynamic_conv2(
        x: &[f32],
        base_kernel: &[f32],
        dyn_w: &[f32],
        rows: usize,
        hidden: usize,
        group_size: usize,
        stage: usize,
    ) -> Vec<f32> {
        let groups = hidden / group_size;
        let mut out = vec![0.0f32; rows * hidden];
        for t in 0..rows {
            for c in 0..hidden {
                let g = c / group_size;
                let base0 = base_kernel[(stage * 2) * hidden + c];
                let base1 = base_kernel[(stage * 2 + 1) * hidden + c];
                let dyn0 = dyn_w[(t * 4 + stage * 2) * groups + g];
                let dyn1 = dyn_w[(t * 4 + stage * 2 + 1) * groups + g];
                let cur = x[t * hidden + c];
                let prev = if t > 0 { x[(t - 1) * hidden + c] } else { 0.0 };
                out[t * hidden + c] = (base0 + dyn0) * cur + (base1 + dyn1) * prev;
            }
        }
        out
    }

    fn swap_taps_base(base_kernel: &[f32], hidden: usize) -> Vec<f32> {
        let mut swapped = base_kernel.to_vec();
        for s in 0..2 {
            for c in 0..hidden {
                swapped.swap((s * 2) * hidden + c, (s * 2 + 1) * hidden + c);
            }
        }
        swapped
    }

    fn swap_taps_dyn(dyn_w: &[f32], rows: usize, groups: usize) -> Vec<f32> {
        let mut swapped = dyn_w.to_vec();
        for t in 0..rows {
            for s in 0..2 {
                for g in 0..groups {
                    swapped.swap(
                        (t * 4 + s * 2) * groups + g,
                        (t * 4 + s * 2 + 1) * groups + g,
                    );
                }
            }
        }
        swapped
    }

    fn make_conv_inputs(
        rows: usize,
        hidden: usize,
        group_size: usize,
    ) -> (Vec<f32>, Vec<f32>, Vec<f32>) {
        let groups = hidden / group_size;
        let x: Vec<f32> = (0..rows * hidden)
            .map(|i| {
                let row = i / hidden;
                let col = i % hidden;
                0.25 + ((row as f32) * 0.31 + (col as f32) * 0.07).sin() * 0.8
            })
            .collect();

        let mut base = vec![0.0f32; 4 * hidden];
        for s in 0..2 {
            for tap in 0..2 {
                for c in 0..hidden {
                    let sign = if (s + tap) % 2 == 0 { 1.0 } else { -1.0 };
                    let stage_bias = if s == 0 { 0.45 } else { -0.65 };
                    let tap_bias = if tap == 0 { 0.35 } else { -0.25 };
                    base[(s * 2 + tap) * hidden + c] =
                        stage_bias + tap_bias + sign * (0.1 + 0.002 * (c as f32));
                }
            }
        }

        let mut dyn_w = vec![0.0f32; rows * 4 * groups];
        for t in 0..rows {
            for s in 0..2 {
                for tap in 0..2 {
                    for g in 0..groups {
                        let phase = (t as f32) * 0.43 + (s as f32) * 1.1 + (tap as f32) * 0.7;
                        dyn_w[(t * 4 + s * 2 + tap) * groups + g] =
                            (phase + (g as f32) * 0.19).cos() * 0.5
                                + if s == 0 { 0.15 } else { -0.2 };
                    }
                }
            }
        }

        (x, base, dyn_w)
    }

    fn verify_conv_case(
        cuda: &Cuda,
        rows: usize,
        hidden: usize,
        group_size: usize,
        stage: usize,
        base_is_bf16: bool,
    ) {
        let groups = hidden / group_size;
        let (x, base_f32, dyn_w) = make_conv_inputs(rows, hidden, group_size);

        let (d_base, base_ref) = if base_is_bf16 {
            let bits: Vec<u16> = base_f32.iter().copied().map(f32_to_bf16_bits).collect();
            let decoded: Vec<f32> = bits.iter().copied().map(bf16_bits_to_f32).collect();
            let buf = cuda.alloc_bf16(bits.len()).expect("alloc bf16 base");
            buf.upload_u16(cuda, &bits).expect("upload bf16 base");
            (buf, decoded)
        } else {
            let buf = cuda.alloc_from(&base_f32).expect("alloc f32 base");
            (buf, base_f32)
        };

        let d_x = cuda.alloc_from(&x).expect("alloc x");
        let d_dyn = cuda.alloc_from(&dyn_w).expect("alloc dyn_w");
        let mut d_out = cuda.alloc_f32(rows * hidden).expect("alloc out");

        grouped_dynamic_conv2(
            cuda, &d_x, &d_base, &d_dyn, &mut d_out, rows, hidden, group_size, stage,
        )
        .expect("grouped_dynamic_conv2");

        let mut got = vec![0.0f32; rows * hidden];
        cuda.finish_into(&d_out, &mut got).expect("download out");

        let expected =
            cpu_grouped_dynamic_conv2(&x, &base_ref, &dyn_w, rows, hidden, group_size, stage);
        let diff = max_abs_diff(&got, &expected);
        assert!(
            diff < 1e-5,
            "rows={rows} hidden={hidden} group_size={group_size} stage={stage} bf16={base_is_bf16}: diff={diff}"
        );

        let wrong_stage =
            cpu_grouped_dynamic_conv2(&x, &base_ref, &dyn_w, rows, hidden, group_size, stage ^ 1);
        let wrong_stage_diff = max_abs_diff(&got, &wrong_stage);
        assert!(
            wrong_stage_diff > 1e-2,
            "expected stage discrimination error > 1e-2, got {wrong_stage_diff}"
        );

        let swapped_base = swap_taps_base(&base_ref, hidden);
        let swapped_dyn = swap_taps_dyn(&dyn_w, rows, groups);
        let wrong_tap = cpu_grouped_dynamic_conv2(
            &x,
            &swapped_base,
            &swapped_dyn,
            rows,
            hidden,
            group_size,
            stage,
        );
        let wrong_tap_diff = max_abs_diff(&got, &wrong_tap);
        assert!(
            wrong_tap_diff > 1e-2,
            "expected tap discrimination error > 1e-2, got {wrong_tap_diff}"
        );
    }

    #[test]
    fn grouped_dynamic_conv2_matches_cpu_across_rows_stages_and_dtypes() {
        let Ok(cuda) = Cuda::new() else {
            eprintln!("skip: no CUDA device");
            return;
        };
        let _gpu_guard = mantle_testkit::gpu_lock();

        for rows in [1usize, 7, 8] {
            for stage in [0usize, 1] {
                for base_is_bf16 in [false, true] {
                    verify_conv_case(&cuda, rows, 320, 16, stage, base_is_bf16);
                }
            }
        }
    }

    #[test]
    fn grouped_dynamic_conv2_zero_pads_slot_zero() {
        let Ok(cuda) = Cuda::new() else {
            eprintln!("skip: no CUDA device");
            return;
        };
        let _gpu_guard = mantle_testkit::gpu_lock();

        let rows = 4usize;
        let hidden = 32usize;
        let group_size = 16usize;
        let groups = hidden / group_size;
        let (x, mut base_alt, mut dyn_alt) = make_conv_inputs(rows, hidden, group_size);
        let base_orig = base_alt.clone();
        let dyn_orig = dyn_alt.clone();

        // Perturb only tap 1 weights so slot 0 stays identical while rows > 0 diverge.
        for s in 0..2 {
            for c in 0..hidden {
                base_alt[(s * 2 + 1) * hidden + c] += 3.5;
            }
            for t in 0..rows {
                for g in 0..groups {
                    dyn_alt[(t * 4 + s * 2 + 1) * groups + g] -= 2.25;
                }
            }
        }

        let d_x = cuda.alloc_from(&x).expect("alloc x");
        let d_base_orig = cuda.alloc_from(&base_orig).expect("alloc base_orig");
        let d_base_alt = cuda.alloc_from(&base_alt).expect("alloc base_alt");
        let d_dyn_orig = cuda.alloc_from(&dyn_orig).expect("alloc dyn_orig");
        let d_dyn_alt = cuda.alloc_from(&dyn_alt).expect("alloc dyn_alt");
        let mut d_out_orig = cuda.alloc_f32(rows * hidden).expect("alloc out_orig");
        let mut d_out_alt = cuda.alloc_f32(rows * hidden).expect("alloc out_alt");

        for stage in [0usize, 1] {
            grouped_dynamic_conv2(
                &cuda,
                &d_x,
                &d_base_orig,
                &d_dyn_orig,
                &mut d_out_orig,
                rows,
                hidden,
                group_size,
                stage,
            )
            .expect("orig conv");
            grouped_dynamic_conv2(
                &cuda,
                &d_x,
                &d_base_alt,
                &d_dyn_alt,
                &mut d_out_alt,
                rows,
                hidden,
                group_size,
                stage,
            )
            .expect("alt conv");

            let mut out_orig = vec![0.0f32; rows * hidden];
            let mut out_alt = vec![0.0f32; rows * hidden];
            cuda.finish_into(&d_out_orig, &mut out_orig)
                .expect("dl orig");
            cuda.finish_into(&d_out_alt, &mut out_alt).expect("dl alt");

            let slot0_diff = max_abs_diff(&out_orig[..hidden], &out_alt[..hidden]);
            assert_eq!(
                slot0_diff, 0.0,
                "slot 0 must zero-pad prev and ignore tap 1 weights (stage={stage})"
            );
            let later_diff = max_abs_diff(&out_orig[hidden..], &out_alt[hidden..]);
            assert!(
                later_diff > 1e-1,
                "rows > 0 must depend on tap 1 weights (stage={stage}, diff={later_diff})"
            );
        }
    }

    #[test]
    fn grouped_dynamic_conv2_validates_params_and_dtypes() {
        let Ok(cuda) = Cuda::new() else {
            eprintln!("skip: no CUDA device");
            return;
        };
        let _gpu_guard = mantle_testkit::gpu_lock();

        let rows = 4usize;
        let hidden = 32usize;
        let group_size = 16usize;
        let groups = hidden / group_size;

        let d_x = cuda.alloc_f32(rows * hidden).expect("alloc x");
        let d_base = cuda.alloc_f32(4 * hidden).expect("alloc base");
        let d_dyn = cuda.alloc_f32(rows * 4 * groups).expect("alloc dyn");
        let mut d_out = cuda.alloc_f32(rows * hidden).expect("alloc out");

        assert!(
            grouped_dynamic_conv2(
                &cuda, &d_x, &d_base, &d_dyn, &mut d_out, rows, hidden, group_size, 2
            )
            .is_err()
        );
        assert!(
            grouped_dynamic_conv2(
                &cuda, &d_x, &d_base, &d_dyn, &mut d_out, rows, hidden, 12, 0
            )
            .is_err()
        );
        assert!(
            grouped_dynamic_conv2(
                &cuda, &d_x, &d_base, &d_dyn, &mut d_out, 0, hidden, group_size, 0
            )
            .is_err()
        );

        let d_x_bf16 = cuda.alloc_bf16(rows * hidden).expect("alloc x bf16");
        assert!(
            grouped_dynamic_conv2(
                &cuda, &d_x_bf16, &d_base, &d_dyn, &mut d_out, rows, hidden, group_size, 0
            )
            .is_err()
        );

        let d_base_f16 = cuda.alloc_f16(4 * hidden).expect("alloc base f16");
        assert!(
            grouped_dynamic_conv2(
                &cuda,
                &d_x,
                &d_base_f16,
                &d_dyn,
                &mut d_out,
                rows,
                hidden,
                group_size,
                0
            )
            .is_err()
        );

        let d_dyn_short = cuda
            .alloc_f32(rows * 4 * groups - 1)
            .expect("alloc dyn short");
        assert!(
            grouped_dynamic_conv2(
                &cuda,
                &d_x,
                &d_base,
                &d_dyn_short,
                &mut d_out,
                rows,
                hidden,
                group_size,
                0
            )
            .is_err()
        );

        let mut d_out_bf16 = cuda.alloc_bf16(rows * hidden).expect("alloc out bf16");
        assert!(
            grouped_dynamic_conv2(
                &cuda,
                &d_x,
                &d_base,
                &d_dyn,
                &mut d_out_bf16,
                rows,
                hidden,
                group_size,
                0
            )
            .is_err()
        );
    }
}
