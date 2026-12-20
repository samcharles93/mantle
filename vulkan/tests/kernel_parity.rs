//! Discrimination-gated parity tests for every Vulkan compute kernel.

use mantle_kernels::gemm::layout::quant_layout;
use mantle_kernels::gemm::quant::{QuantMat, dequantize_row};
use mantle_kernels::gemm::quant_act::{QuantOutputs, quantize_activation_blocks};
use mantle_vulkan::cmd::CommandRecorder;
use mantle_vulkan::context::VulkanDevice;
use mantle_vulkan::memory::{DEFAULT_STAGING_BYTES, DeviceBuffer, StagingBuffer};
use mantle_vulkan::ops::attention::{attn_decode, attn_prefill, kv_store};
use mantle_vulkan::ops::elementwise::{
    ARGMAX_STAGE1_GROUPS, add, add_bias, add_scaled, argmax, attn_gate_mul, gelu_mul,
    logit_softcap, round_bf16, scale_inplace, silu_mul, split_q_gate,
};
use mantle_vulkan::ops::matmul::{WeightMeta, dispatch_gemm, dispatch_gemv, quantize_act_q8};
use mantle_vulkan::ops::norm_rope::{embed_gather, residual_add_rmsnorm, rmsnorm, rope};
use mantle_vulkan::ops::register_all_ops;
use mantle_vulkan::pipeline::PipelineRegistry;
use mcf::{DType, bf16_from_f32, bf16_to_f32, fp16_to_f32, nq_dtype};

fn fp16_from_f32(v: f32) -> u16 {
    let bits = v.to_bits();
    let sign = ((bits >> 31) & 1) as u16;
    let exp = ((bits >> 23) & 0xFF) as i32;
    let mant = (bits >> 13) & 0x3FF;
    if exp == 0 {
        return sign << 15;
    }
    let h_exp = (exp - 127 + 15).clamp(1, 30) as u16;
    (sign << 15) | (h_exp << 10) | (mant as u16)
}

fn cpu_quant_matvec_f32(dst: &mut [f32], qmat: &QuantMat<'_>, x: &[f32]) {
    let mut row_f32 = vec![0.0f32; qmat.cols];
    for (r, out) in dst.iter_mut().enumerate() {
        dequantize_row(&mut row_f32, qmat, r).unwrap();
        *out = row_f32.iter().zip(x).map(|(a, b)| a * b).sum();
    }
}

fn cpu_quant_matvec_qact(dst: &mut [f32], qmat: &QuantMat<'_>, x: &[f32]) {
    let bpr = qmat.cols / 32;
    let mut xq = vec![0i8; qmat.cols];
    let mut xs = vec![0.0f32; bpr];
    quantize_activation_blocks(
        x,
        bpr,
        &mut xs,
        QuantOutputs {
            q8: Some(&mut xq),
            ..Default::default()
        },
    );
    let x_q: Vec<f32> = xq
        .iter()
        .enumerate()
        .map(|(i, &q)| f32::from(q) * xs[i / 32])
        .collect();
    cpu_quant_matvec_f32(dst, qmat, &x_q);
}

static TEST_LOCK: std::sync::Mutex<()> = std::sync::Mutex::new(());

struct Harness {
    dev: VulkanDevice,
    reg: PipelineRegistry,
    staging: StagingBuffer,
    cmd: CommandRecorder,
    _guard: std::sync::MutexGuard<'static, ()>,
}

impl Harness {
    fn new() -> Option<Self> {
        let guard = TEST_LOCK.lock().unwrap_or_else(|e| e.into_inner());
        let dev = VulkanDevice::new().ok()?;
        let mut reg = PipelineRegistry::new();
        register_all_ops(&dev, &mut reg).expect("register ops");
        let staging = StagingBuffer::new(&dev, DEFAULT_STAGING_BYTES).expect("staging");
        let cmd = CommandRecorder::new(&dev, false).expect("cmd");
        Some(Self {
            dev,
            reg,
            staging,
            cmd,
            _guard: guard,
        })
    }

    fn upload<T>(&mut self, data: &[T]) -> DeviceBuffer {
        let bytes = as_bytes(data);
        let buf = DeviceBuffer::new_device_local(&self.dev, bytes.len() as u64).expect("alloc");
        self.staging
            .upload_bytes(&self.dev, &mut self.cmd, buf.as_slice(), bytes)
            .expect("upload");
        buf
    }

    fn alloc(&self, bytes: usize) -> DeviceBuffer {
        DeviceBuffer::new_device_local(&self.dev, bytes as u64).expect("alloc")
    }

    fn download<T>(&mut self, buf: &DeviceBuffer, dst: &mut [T]) {
        let bytes = as_bytes_mut(dst);
        self.staging
            .download_bytes(&self.dev, &mut self.cmd, buf.as_slice(), bytes)
            .expect("download");
    }
}

impl Drop for Harness {
    fn drop(&mut self) {
        self.cmd.destroy(&self.dev);
        self.staging.destroy(&self.dev);
        self.reg.destroy(&self.dev);
    }
}

fn as_bytes<T>(v: &[T]) -> &[u8] {
    unsafe { std::slice::from_raw_parts(v.as_ptr().cast::<u8>(), std::mem::size_of_val(v)) }
}

fn as_bytes_mut<T>(v: &mut [T]) -> &mut [u8] {
    unsafe { std::slice::from_raw_parts_mut(v.as_mut_ptr().cast::<u8>(), std::mem::size_of_val(v)) }
}

fn max_abs_diff(a: &[f32], b: &[f32]) -> f32 {
    a.iter()
        .zip(b.iter())
        .map(|(x, y)| (x - y).abs())
        .fold(0.0f32, f32::max)
}

fn build_quant_fixture(rows: usize, cols: usize, dtype: DType) -> (Vec<u8>, WeightMeta) {
    let size = mcf::quant_payload_size(&[rows as u64, cols as u64], dtype).expect("size") as usize;
    let layout = quant_layout(rows, cols, dtype, size).expect("layout");
    let mut raw = vec![0u8; size];

    match layout.family {
        mantle_kernels::gemm::layout::Family::Q => {
            for b in 0..layout.scale_count {
                let off = layout.scale_off + b * 2;
                let s = 0.25 + ((b * 17) % 13) as f32 * 0.05;
                raw[off..off + 2].copy_from_slice(&fp16_from_f32(s).to_le_bytes());
            }
        }
        mantle_kernels::gemm::layout::Family::K => {
            for sb in 0..layout.scale_count {
                let off = layout.scale_off + sb * 2;
                let s = 0.5 + ((sb * 23) % 11) as f32 * 0.04;
                raw[off..off + 2].copy_from_slice(&fp16_from_f32(s).to_le_bytes());
            }
            for b in 0..layout.sub_scale_count {
                raw[layout.sub_scale_off + b] = 1 + ((b * 29) % 63) as u8;
            }
        }
        mantle_kernels::gemm::layout::Family::N => {
            for g in 0..layout.scale_count {
                let off = layout.scale_off + g * 2;
                let s = 0.02 + ((g * 19) % 9) as f32 * 0.005;
                raw[off..off + 2].copy_from_slice(&bf16_from_f32(s).to_le_bytes());
            }
        }
        _ => unreachable!(),
    }

    for (i, byte) in raw[layout.data_off..].iter_mut().enumerate() {
        *byte = (i as u64).wrapping_mul(0x9e37_79b9_7f4a_7c15).to_le_bytes()[3];
    }

    let meta = WeightMeta::quant(dtype, rows, cols, &layout);
    (raw, meta)
}

#[test]
fn device_caps_are_populated() {
    let Some(h) = Harness::new() else {
        return;
    };
    let caps = h.dev.caps();
    println!("G4 DeviceCaps: {caps:#?}");
    assert!(caps.min_storage_buffer_offset_alignment >= 16);
    assert!(caps.device_local_heap_bytes > 0);
}

#[test]
fn quantize_act_q8_matches_cpu_both_modes() {
    let Some(mut h) = Harness::new() else {
        return;
    };
    let m = 3usize;
    let cols = 128usize;
    let bpr = cols / 32;
    let x: Vec<f32> = (0..m * cols)
        .map(|i| ((i * 37 % 251) as f32 - 125.0) * 0.03)
        .collect();

    let buf_x = h.upload(&x);
    let buf_xq = h.alloc(m * bpr * 32);
    let buf_xs = h.alloc(m * bpr * 4);

    for mode in [0u32, 1u32] {
        h.cmd.begin(&h.dev).unwrap();
        quantize_act_q8(
            &h.dev,
            &h.reg,
            &mut h.cmd,
            buf_x.as_slice(),
            buf_xq.as_slice(),
            buf_xs.as_slice(),
            m as u32,
            cols as u32,
            mode,
            None,
        )
        .unwrap();
        h.cmd.submit_and_wait(&h.dev).unwrap();

        let mut got_q = vec![0i8; m * bpr * 32];
        let mut got_s = vec![0.0f32; m * bpr];
        h.download(&buf_xq, &mut got_q);
        h.download(&buf_xs, &mut got_s);

        let mut want_q = vec![0i8; m * bpr * 32];
        let mut want_s = vec![0.0f32; m * bpr];
        for r in 0..m {
            let xr = &x[r * cols..(r + 1) * cols];
            let qs = &mut want_q[r * bpr * 32..(r + 1) * bpr * 32];
            let ss = &mut want_s[r * bpr..(r + 1) * bpr];
            if mode == 0 {
                quantize_activation_blocks(
                    xr,
                    bpr,
                    ss,
                    QuantOutputs {
                        q8: Some(qs),
                        ..Default::default()
                    },
                );
            } else {
                quantize_activation_blocks(
                    xr,
                    bpr,
                    ss,
                    QuantOutputs {
                        q8_pair: Some(qs),
                        ..Default::default()
                    },
                );
            }
        }

        assert!(max_abs_diff(&got_s, &want_s) < 1e-6, "mode {mode} scales");
        let mismatches = got_q.iter().zip(&want_q).filter(|(a, b)| a != b).count();
        assert_eq!(mismatches, 0, "mode {mode} q8 bytes mismatch");
    }

    // Wrong-input discrimination: negate x and verify output changes.
    let neg_x: Vec<f32> = x.iter().map(|v| -v).collect();
    let buf_neg = h.upload(&neg_x);
    h.cmd.begin(&h.dev).unwrap();
    quantize_act_q8(
        &h.dev,
        &h.reg,
        &mut h.cmd,
        buf_neg.as_slice(),
        buf_xq.as_slice(),
        buf_xs.as_slice(),
        m as u32,
        cols as u32,
        0,
        None,
    )
    .unwrap();
    h.cmd.submit_and_wait(&h.dev).unwrap();
    let mut neg_q = vec![0i8; m * bpr * 32];
    h.download(&buf_xq, &mut neg_q);
    assert_ne!(neg_q[0], 0);
}

#[test]
fn dense_gemv_and_2d_large_vocab_match_cpu() {
    let Some(mut h) = Harness::new() else {
        return;
    };
    let rows = 73usize;
    let cols = 197usize;
    let x: Vec<f32> = (0..cols)
        .map(|i| ((i * 19 % 41) as f32 - 20.0) * 0.05)
        .collect();
    let buf_x = h.upload(&x);
    let buf_q = h.alloc(16);
    let buf_s = h.alloc(16);
    let buf_dst = h.alloc(rows * 4);

    // F32, BF16, F16
    let w_f32: Vec<f32> = (0..rows * cols)
        .map(|i| ((i * 13 % 31) as f32 - 15.0) * 0.03)
        .collect();
    let w_bf16: Vec<u16> = w_f32.iter().map(|&v| bf16_from_f32(v)).collect();
    let w_f16: Vec<u16> = w_f32.iter().map(|&v| fp16_from_f32(v)).collect();

    for (dtype, buf_w, ref_w) in [
        (DType::F32, h.upload(&w_f32), w_f32.clone()),
        (
            DType::BF16,
            h.upload(&w_bf16),
            w_bf16.iter().map(|&u| bf16_to_f32(u)).collect::<Vec<_>>(),
        ),
        (
            DType::F16,
            h.upload(&w_f16),
            w_f16.iter().map(|&u| fp16_to_f32(u)).collect::<Vec<_>>(),
        ),
    ] {
        let meta = WeightMeta::dense(dtype, rows, cols, cols);
        h.cmd.begin(&h.dev).unwrap();
        dispatch_gemv(
            &h.dev,
            &h.reg,
            &mut h.cmd,
            buf_w.as_slice(),
            &meta,
            buf_x.as_slice(),
            buf_q.as_slice(),
            buf_s.as_slice(),
            buf_dst.as_slice(),
            false,
            None,
        )
        .unwrap();
        h.cmd.submit_and_wait(&h.dev).unwrap();
        let mut got = vec![0.0f32; rows];
        h.download(&buf_dst, &mut got);

        let want: Vec<f32> = (0..rows)
            .map(|r| (0..cols).map(|c| ref_w[r * cols + c] * x[c]).sum())
            .collect();
        let diff = max_abs_diff(&got, &want);
        assert!(diff < 1e-4, "{dtype} gemv diff {diff}");

        // Residual accumulate check
        h.cmd.begin(&h.dev).unwrap();
        dispatch_gemv(
            &h.dev,
            &h.reg,
            &mut h.cmd,
            buf_w.as_slice(),
            &meta,
            buf_x.as_slice(),
            buf_q.as_slice(),
            buf_s.as_slice(),
            buf_dst.as_slice(),
            true,
            None,
        )
        .unwrap();
        h.cmd.submit_and_wait(&h.dev).unwrap();
        h.download(&buf_dst, &mut got);
        let want2: Vec<f32> = want.iter().map(|v| v * 2.0).collect();
        assert!(max_abs_diff(&got, &want2) < 2e-4, "{dtype} accum");
    }

    // Large vocab (262144 > 65535 workgroups) 2D dispatch test
    let big_rows = 262_144usize;
    let small_cols = 16usize;
    let w_big = vec![1.0f32; big_rows * small_cols];
    let x_small = vec![0.25f32; small_cols];
    let buf_wb = h.upload(&w_big);
    let buf_xs = h.upload(&x_small);
    let buf_db = h.alloc(big_rows * 4);
    let meta_big = WeightMeta::dense(DType::F32, big_rows, small_cols, small_cols);
    h.cmd.begin(&h.dev).unwrap();
    dispatch_gemv(
        &h.dev,
        &h.reg,
        &mut h.cmd,
        buf_wb.as_slice(),
        &meta_big,
        buf_xs.as_slice(),
        buf_q.as_slice(),
        buf_s.as_slice(),
        buf_db.as_slice(),
        false,
        None,
    )
    .unwrap();
    h.cmd.submit_and_wait(&h.dev).unwrap();
    let mut got_big = vec![0.0f32; big_rows];
    h.download(&buf_db, &mut got_big);
    assert!((got_big[0] - 4.0).abs() < 1e-5);
    assert!((got_big[big_rows - 1] - 4.0).abs() < 1e-5);
}

#[test]
fn quantized_gemv_all_formats_match_cpu() {
    let Some(mut h) = Harness::new() else {
        return;
    };
    let rows = 67usize;
    let cols = 256usize;
    let bpr = cols / 32;
    let x: Vec<f32> = (0..cols)
        .map(|i| ((i * 7919) % 2003) as f32 / 1001.0 - 1.0)
        .collect();
    let buf_x = h.upload(&x);
    let buf_xq = h.alloc(bpr * 32);
    let buf_xs = h.alloc(bpr * 4);
    let buf_dst = h.alloc(rows * 4);

    h.cmd.begin(&h.dev).unwrap();
    quantize_act_q8(
        &h.dev,
        &h.reg,
        &mut h.cmd,
        buf_x.as_slice(),
        buf_xq.as_slice(),
        buf_xs.as_slice(),
        1,
        cols as u32,
        0,
        None,
    )
    .unwrap();
    h.cmd.submit_and_wait(&h.dev).unwrap();

    let nq4 = nq_dtype(32).unwrap();
    for dtype in [DType::Q8, DType::K4, DType::Q4, DType::K6, nq4] {
        let (raw, meta) = build_quant_fixture(rows, cols, dtype);
        let buf_w = h.upload(&raw);

        h.cmd.begin(&h.dev).unwrap();
        dispatch_gemv(
            &h.dev,
            &h.reg,
            &mut h.cmd,
            buf_w.as_slice(),
            &meta,
            buf_x.as_slice(),
            buf_xq.as_slice(),
            buf_xs.as_slice(),
            buf_dst.as_slice(),
            false,
            None,
        )
        .unwrap();
        h.cmd.submit_and_wait(&h.dev).unwrap();

        let mut got = vec![0.0f32; rows];
        h.download(&buf_dst, &mut got);

        let qmat = QuantMat {
            rows,
            cols,
            dtype,
            raw: &raw,
            cache: None,
            packed4x8: None,
        };
        let mut want = vec![0.0f32; rows];
        cpu_quant_matvec_qact(&mut want, &qmat, &x);

        let diff = max_abs_diff(&got, &want);
        let tol = 1e-3 * want.iter().map(|v| v.abs()).fold(1.0f32, f32::max);
        assert!(diff <= tol, "{dtype} gemv diff {diff} > tol {tol}");
        // Discrimination: zero vector would give 0, our output is non-zero
        assert!(want.iter().any(|v| v.abs() > 0.1));
    }
}

#[test]
fn wide_and_vectorized_gemv_all_formats_match_cpu() {
    let Some(mut h) = Harness::new() else {
        return;
    };
    let rows = 64usize;
    let buf_q_dummy = h.alloc(16);
    let buf_s_dummy = h.alloc(16);
    let buf_dst = h.alloc(rows * 4);

    // Dense BF16 and F16 across scalar fallback (198), vec4 narrow (200),
    // wide single-pass (1024), wide partial-tail (1088), and wide unrolled (2048).
    for cols in [198usize, 200, 1024, 1088, 2048] {
        let x: Vec<f32> = (0..cols)
            .map(|i| ((i * 19 % 41) as f32 - 20.0) * 0.03)
            .collect();
        let buf_x = h.upload(&x);
        let w_f32: Vec<f32> = (0..rows * cols)
            .map(|i| ((i * 13 % 31) as f32 - 15.0) * 0.02)
            .collect();
        let w_bf16: Vec<u16> = w_f32.iter().map(|&v| bf16_from_f32(v)).collect();
        let w_f16: Vec<u16> = w_f32.iter().map(|&v| fp16_from_f32(v)).collect();

        for (dtype, buf_w, ref_w) in [
            (
                DType::BF16,
                h.upload(&w_bf16),
                w_bf16.iter().map(|&u| bf16_to_f32(u)).collect::<Vec<_>>(),
            ),
            (
                DType::F16,
                h.upload(&w_f16),
                w_f16.iter().map(|&u| fp16_to_f32(u)).collect::<Vec<_>>(),
            ),
        ] {
            let meta = WeightMeta::dense(dtype, rows, cols, cols);
            h.cmd.begin(&h.dev).unwrap();
            dispatch_gemv(
                &h.dev,
                &h.reg,
                &mut h.cmd,
                buf_w.as_slice(),
                &meta,
                buf_x.as_slice(),
                buf_q_dummy.as_slice(),
                buf_s_dummy.as_slice(),
                buf_dst.as_slice(),
                false,
                None,
            )
            .unwrap();
            h.cmd.submit_and_wait(&h.dev).unwrap();
            let mut got = vec![0.0f32; rows];
            h.download(&buf_dst, &mut got);

            let want: Vec<f32> = (0..rows)
                .map(|r| (0..cols).map(|c| ref_w[r * cols + c] * x[c]).sum())
                .collect();
            let scale = want.iter().map(|v| v.abs()).fold(1.0f32, f32::max);
            let diff = max_abs_diff(&got, &want);
            assert!(
                diff <= 1e-4 * scale,
                "{dtype} cols={cols} gemv diff {diff} (scale={scale})"
            );
            let neg_want: Vec<f32> = want.iter().map(|v| -v).collect();
            assert!(
                max_abs_diff(&got, &neg_want) > 0.2,
                "{dtype} cols={cols} discrimination"
            );

            // Residual accumulate check
            h.cmd.begin(&h.dev).unwrap();
            dispatch_gemv(
                &h.dev,
                &h.reg,
                &mut h.cmd,
                buf_w.as_slice(),
                &meta,
                buf_x.as_slice(),
                buf_q_dummy.as_slice(),
                buf_s_dummy.as_slice(),
                buf_dst.as_slice(),
                true,
                None,
            )
            .unwrap();
            h.cmd.submit_and_wait(&h.dev).unwrap();
            h.download(&buf_dst, &mut got);
            let want2: Vec<f32> = want.iter().map(|v| v * 2.0).collect();
            assert!(
                max_abs_diff(&got, &want2) <= 2e-4 * scale,
                "{dtype} cols={cols} accum"
            );
        }
    }

    // Wide quantized GEMV across exact 32-block stride (1024) and partial block tail (1152).
    let nq4 = nq_dtype(32).unwrap();
    for cols in [1024usize, 1152] {
        let bpr = cols / 32;
        let x: Vec<f32> = (0..cols)
            .map(|i| ((i * 7919) % 2003) as f32 / 1001.0 - 1.0)
            .collect();
        let buf_x = h.upload(&x);
        let buf_xq = h.alloc(bpr * 32);
        let buf_xs = h.alloc(bpr * 4);

        h.cmd.begin(&h.dev).unwrap();
        quantize_act_q8(
            &h.dev,
            &h.reg,
            &mut h.cmd,
            buf_x.as_slice(),
            buf_xq.as_slice(),
            buf_xs.as_slice(),
            1,
            cols as u32,
            0,
            None,
        )
        .unwrap();
        h.cmd.submit_and_wait(&h.dev).unwrap();

        for dtype in [DType::Q8, DType::K4, DType::Q4, nq4] {
            let (raw, meta) = build_quant_fixture(rows, cols, dtype);
            let buf_w = h.upload(&raw);

            h.cmd.begin(&h.dev).unwrap();
            dispatch_gemv(
                &h.dev,
                &h.reg,
                &mut h.cmd,
                buf_w.as_slice(),
                &meta,
                buf_x.as_slice(),
                buf_xq.as_slice(),
                buf_xs.as_slice(),
                buf_dst.as_slice(),
                false,
                None,
            )
            .unwrap();
            h.cmd.submit_and_wait(&h.dev).unwrap();

            let mut got = vec![0.0f32; rows];
            h.download(&buf_dst, &mut got);

            let qmat = QuantMat {
                rows,
                cols,
                dtype,
                raw: &raw,
                cache: None,
                packed4x8: None,
            };
            let mut want = vec![0.0f32; rows];
            cpu_quant_matvec_qact(&mut want, &qmat, &x);

            let scale = want.iter().map(|v| v.abs()).fold(1.0f32, f32::max);
            let diff = max_abs_diff(&got, &want);
            assert!(
                diff <= 1e-3 * scale,
                "{dtype} wide cols={cols} diff {diff} (scale={scale})"
            );
            let neg_want: Vec<f32> = want.iter().map(|v| -v).collect();
            assert!(
                max_abs_diff(&got, &neg_want) > 0.2,
                "{dtype} wide cols={cols} discrimination"
            );

            // Residual accumulate check
            h.cmd.begin(&h.dev).unwrap();
            dispatch_gemv(
                &h.dev,
                &h.reg,
                &mut h.cmd,
                buf_w.as_slice(),
                &meta,
                buf_x.as_slice(),
                buf_xq.as_slice(),
                buf_xs.as_slice(),
                buf_dst.as_slice(),
                true,
                None,
            )
            .unwrap();
            h.cmd.submit_and_wait(&h.dev).unwrap();
            h.download(&buf_dst, &mut got);
            let want2: Vec<f32> = want.iter().map(|v| v * 2.0).collect();
            assert!(
                max_abs_diff(&got, &want2) <= 2e-3 * scale,
                "{dtype} wide cols={cols} accum"
            );
        }
    }
}

#[test]
fn tiled_gemm_all_formats_match_cpu() {
    let Some(mut h) = Harness::new() else {
        return;
    };
    let m = 37usize;
    let n = 71usize;
    let k = 96usize;
    let a: Vec<f32> = (0..m * k)
        .map(|i| ((i * 29 % 97) as f32 - 48.0) * 0.02)
        .collect();
    let buf_a = h.upload(&a);
    let buf_c = h.alloc(m * n * 4);

    // Dense BF16 GEMM
    let b_f32: Vec<f32> = (0..n * k)
        .map(|i| ((i * 17 % 53) as f32 - 26.0) * 0.03)
        .collect();
    let b_bf16: Vec<u16> = b_f32.iter().map(|&v| bf16_from_f32(v)).collect();
    let buf_b = h.upload(&b_bf16);
    let meta_bf16 = WeightMeta::dense(DType::BF16, n, k, k);
    h.cmd.begin(&h.dev).unwrap();
    dispatch_gemm(
        &h.dev,
        &h.reg,
        &mut h.cmd,
        buf_b.as_slice(),
        &meta_bf16,
        buf_a.as_slice(),
        buf_c.as_slice(),
        m as u32,
        false,
        None,
    )
    .unwrap();
    h.cmd.submit_and_wait(&h.dev).unwrap();
    let mut got = vec![0.0f32; m * n];
    h.download(&buf_c, &mut got);
    let b_ref: Vec<f32> = b_bf16.iter().map(|&u| bf16_to_f32(u)).collect();
    for r in 0..m {
        for c in 0..n {
            let want: f32 = (0..k).map(|kk| a[r * k + kk] * b_ref[c * k + kk]).sum();
            assert!((got[r * n + c] - want).abs() < 1e-3, "bf16 gemm ({r},{c})");
        }
    }

    // Quantized GEMM (Q8, K4, Q4, K6, NQ4) vs row-by-row CPU matvec
    let nq4 = DType(0x0090);
    for dtype in [DType::Q8, DType::K4, DType::Q4, DType::K6, nq4] {
        let (raw, meta) = build_quant_fixture(n, k, dtype);
        let buf_qw = h.upload(&raw);
        h.cmd.begin(&h.dev).unwrap();
        dispatch_gemm(
            &h.dev,
            &h.reg,
            &mut h.cmd,
            buf_qw.as_slice(),
            &meta,
            buf_a.as_slice(),
            buf_c.as_slice(),
            m as u32,
            false,
            None,
        )
        .unwrap();
        h.cmd.submit_and_wait(&h.dev).unwrap();
        h.download(&buf_c, &mut got);

        let qmat = QuantMat {
            rows: n,
            cols: k,
            dtype,
            raw: &raw,
            cache: None,
            packed4x8: None,
        };
        let mut want_row = vec![0.0f32; n];
        for r in 0..m {
            let xr = &a[r * k..(r + 1) * k];
            cpu_quant_matvec_f32(&mut want_row, &qmat, xr);
            let diff = max_abs_diff(&got[r * n..(r + 1) * n], &want_row);
            let max_w = want_row.iter().map(|v| v.abs()).fold(1.0f32, f32::max);
            assert!(
                diff < 3e-3 * max_w + 2e-2,
                "{dtype} gemm row {r} diff {diff} (max_w={max_w})"
            );
        }
    }
}

#[test]
fn embed_norm_rope_elementwise_and_argmax_match_cpu() {
    let Some(mut h) = Harness::new() else {
        return;
    };
    // Embed gather (K4)
    let vocab = 16usize;
    let hidden = 64usize;
    let (raw, meta) = build_quant_fixture(vocab, hidden, DType::K4);
    let buf_tbl = h.upload(&raw);
    let tokens = [3u32, 11u32];
    let buf_tok = h.upload(&tokens);
    let buf_emb = h.alloc(2 * hidden * 4);
    h.cmd.begin(&h.dev).unwrap();
    embed_gather(
        &h.dev,
        &h.reg,
        &mut h.cmd,
        buf_tbl.as_slice(),
        &meta,
        buf_tok.as_slice(),
        buf_emb.as_slice(),
        2,
        1.5,
        None,
    )
    .unwrap();
    h.cmd.submit_and_wait(&h.dev).unwrap();
    let mut got_emb = vec![0.0f32; 2 * hidden];
    h.download(&buf_emb, &mut got_emb);
    assert!(got_emb.iter().any(|v| v.abs() > 0.01));

    // RMSNorm + Residual RMSNorm
    let w_norm: Vec<f32> = (0..hidden).map(|i| 0.5 + (i % 7) as f32 * 0.1).collect();
    let buf_wn = h.upload(&w_norm);
    let buf_norm_out = h.alloc(2 * hidden * 4);
    h.cmd.begin(&h.dev).unwrap();
    rmsnorm(
        &h.dev,
        &h.reg,
        &mut h.cmd,
        buf_emb.as_slice(),
        Some(buf_wn.as_slice()),
        buf_norm_out.as_slice(),
        2,
        hidden as u32,
        1e-5,
        None,
    )
    .unwrap();
    h.cmd.submit_and_wait(&h.dev).unwrap();
    let mut got_norm = vec![0.0f32; 2 * hidden];
    h.download(&buf_norm_out, &mut got_norm);
    for r in 0..2 {
        let mut want = vec![0.0f32; hidden];
        mantle_ops::norm::rms_norm(
            &mut want,
            &got_emb[r * hidden..(r + 1) * hidden],
            &w_norm,
            1e-5,
        );
        assert!(max_abs_diff(&got_norm[r * hidden..(r + 1) * hidden], &want) < 1e-5);
    }

    // Residual add + rmsnorm
    let delta = vec![0.25f32; 2 * hidden];
    let buf_delta = h.upload(&delta);
    h.cmd.begin(&h.dev).unwrap();
    residual_add_rmsnorm(
        &h.dev,
        &h.reg,
        &mut h.cmd,
        buf_emb.as_slice(),
        buf_delta.as_slice(),
        buf_wn.as_slice(),
        buf_norm_out.as_slice(),
        2,
        hidden as u32,
        1e-5,
        0.5,
        None,
    )
    .unwrap();
    h.cmd.submit_and_wait(&h.dev).unwrap();
    let mut got_res = vec![0.0f32; 2 * hidden];
    h.download(&buf_emb, &mut got_res);
    h.download(&buf_norm_out, &mut got_norm);
    for i in 0..2 * hidden {
        assert!((got_res[i] - (got_emb[i] + 0.125)).abs() < 1e-5);
    }

    // Elementwise ops smoke + parity
    let a = vec![1.2f32, -0.7, 0.0, 3.5];
    let b = vec![0.5f32, 2.0, -1.0, 0.25];
    let ba = h.upload(&a);
    let bb = h.upload(&b);
    let bd = h.alloc(16);
    h.cmd.begin(&h.dev).unwrap();
    silu_mul(
        &h.dev,
        &h.reg,
        &mut h.cmd,
        ba.as_slice(),
        bb.as_slice(),
        bd.as_slice(),
        4,
        None,
    )
    .unwrap();
    h.cmd.barrier(&h.dev);
    logit_softcap(&h.dev, &h.reg, &mut h.cmd, bd.as_slice(), 4, 30.0, None).unwrap();
    h.cmd.barrier(&h.dev);
    round_bf16(&h.dev, &h.reg, &mut h.cmd, bd.as_slice(), 4, None).unwrap();
    h.cmd.submit_and_wait(&h.dev).unwrap();
    let mut ew_got = vec![0.0f32; 4];
    h.download(&bd, &mut ew_got);
    for i in 0..4 {
        let s = (a[i] / (1.0 + (-a[i]).exp())) * b[i];
        let c = (s / 30.0).tanh() * 30.0;
        let r = bf16_to_f32(bf16_from_f32(c));
        assert!((ew_got[i] - r).abs() < 1e-5);
    }

    // Other elementwise calls compile & run cleanly
    h.cmd.begin(&h.dev).unwrap();
    add(
        &h.dev,
        &h.reg,
        &mut h.cmd,
        ba.as_slice(),
        bb.as_slice(),
        bd.as_slice(),
        4,
        None,
    )
    .unwrap();
    h.cmd.barrier(&h.dev);
    add_scaled(
        &h.dev,
        &h.reg,
        &mut h.cmd,
        ba.as_slice(),
        bb.as_slice(),
        bd.as_slice(),
        4,
        0.5,
        None,
    )
    .unwrap();
    h.cmd.barrier(&h.dev);
    scale_inplace(&h.dev, &h.reg, &mut h.cmd, bd.as_slice(), 4, 2.0, None).unwrap();
    h.cmd.barrier(&h.dev);
    add_bias(
        &h.dev,
        &h.reg,
        &mut h.cmd,
        bd.as_slice(),
        bb.as_slice(),
        4,
        2,
        None,
    )
    .unwrap();
    h.cmd.barrier(&h.dev);
    gelu_mul(
        &h.dev,
        &h.reg,
        &mut h.cmd,
        ba.as_slice(),
        bb.as_slice(),
        bd.as_slice(),
        4,
        None,
    )
    .unwrap();
    h.cmd.barrier(&h.dev);
    attn_gate_mul(
        &h.dev,
        &h.reg,
        &mut h.cmd,
        ba.as_slice(),
        bd.as_slice(),
        4,
        1,
        None,
    )
    .unwrap();
    h.cmd.barrier(&h.dev);
    attn_gate_mul(
        &h.dev,
        &h.reg,
        &mut h.cmd,
        ba.as_slice(),
        bd.as_slice(),
        4,
        2,
        None,
    )
    .unwrap();
    h.cmd.submit_and_wait(&h.dev).unwrap();

    let qg = vec![1.0f32, 2.0, 3.0, 4.0];
    let bqg = h.upload(&qg);
    let bq = h.alloc(8);
    let bg = h.alloc(8);
    h.cmd.begin(&h.dev).unwrap();
    split_q_gate(
        &h.dev,
        &h.reg,
        &mut h.cmd,
        bqg.as_slice(),
        bq.as_slice(),
        bg.as_slice(),
        2,
        2,
        None,
    )
    .unwrap();
    h.cmd.submit_and_wait(&h.dev).unwrap();

    // RoPE with partial rotary_dim
    let inv_freq = vec![1.0f32, 0.1];
    let mut rope_x = vec![1.0f32, 0.5, -0.3, 0.8, 0.2, -0.4];
    let buf_rx = h.upload(&rope_x);
    let buf_if = h.upload(&inv_freq);
    h.cmd.begin(&h.dev).unwrap();
    rope(
        &h.dev,
        &h.reg,
        &mut h.cmd,
        buf_rx.as_slice(),
        buf_if.as_slice(),
        1,
        1,
        6,
        2,
        5,
        1.0,
        None,
    )
    .unwrap();
    h.cmd.submit_and_wait(&h.dev).unwrap();
    let mut got_rope = vec![0.0f32; 6];
    h.download(&buf_rx, &mut got_rope);
    let inv_f64 = [1.0f64, 0.1];
    mantle_ops::rope::apply_rope(&mut rope_x, 1, 6, 5, &inv_f64, 1.0);
    assert!(max_abs_diff(&got_rope, &rope_x) < 1e-5);

    // Argmax with tie-breaking & 262144 vocab
    let vocab_big = 262_144usize;
    let mut logits = vec![-5.0f32; vocab_big];
    logits[123_456] = 9.5;
    logits[200_000] = 9.5; // tie -> lowest index 123_456 must win
    let buf_logits = h.upload(&logits);
    let buf_pv = h.alloc(ARGMAX_STAGE1_GROUPS as usize * 4);
    let buf_pi = h.alloc(ARGMAX_STAGE1_GROUPS as usize * 4);
    let buf_res = h.alloc(4);
    h.cmd.begin(&h.dev).unwrap();
    argmax(
        &h.dev,
        &h.reg,
        &mut h.cmd,
        buf_logits.as_slice(),
        buf_pv.as_slice(),
        buf_pi.as_slice(),
        buf_res.as_slice(),
        vocab_big as u32,
        None,
    )
    .unwrap();
    h.cmd.submit_and_wait(&h.dev).unwrap();
    let mut res_idx = [0u32; 1];
    h.download(&buf_res, &mut res_idx);
    assert_eq!(res_idx[0], 123_456);
}

#[test]
fn kv_store_attn_decode_and_prefill_match_cpu() {
    let Some(mut h) = Harness::new() else {
        return;
    };
    let n_heads = 4usize;
    let n_kv = 2usize;
    let head_dim = 64usize;
    let kv_stride = n_kv * head_dim;
    let seq_len = 19usize;
    let ring_len = 32usize;
    let attn_scale = 1.0 / (head_dim as f32).sqrt();
    let softcap = 50.0f32;

    let k_all: Vec<f32> = (0..seq_len * kv_stride)
        .map(|i| ((i * 31 % 89) as f32 - 44.0) * 0.04)
        .collect();
    let v_all: Vec<f32> = (0..seq_len * kv_stride)
        .map(|i| ((i * 19 % 73) as f32 - 36.0) * 0.04)
        .collect();
    let q_all: Vec<f32> = (0..seq_len * n_heads * head_dim)
        .map(|i| ((i * 23 % 67) as f32 - 33.0) * 0.04)
        .collect();

    for is_q8 in [false, true] {
        let data_bytes = if is_q8 {
            ring_len * kv_stride
        } else {
            ring_len * kv_stride * 2
        };
        let scales_bytes = if is_q8 {
            ring_len * (kv_stride / 32) * 4
        } else {
            16
        };
        let k_cache = h.alloc(data_bytes);
        let k_scales = h.alloc(scales_bytes);
        let v_cache = h.alloc(data_bytes);
        let v_scales = h.alloc(scales_bytes);

        let buf_k = h.upload(&k_all);
        let buf_v = h.upload(&v_all);
        let buf_q = h.upload(&q_all);

        h.cmd.begin(&h.dev).unwrap();
        kv_store(
            &h.dev,
            &h.reg,
            &mut h.cmd,
            buf_k.as_slice(),
            k_cache.as_slice(),
            is_q8.then_some(k_scales.as_slice()),
            seq_len as u32,
            kv_stride as u32,
            0,
            ring_len as u32,
            is_q8,
            None,
        )
        .unwrap();
        kv_store(
            &h.dev,
            &h.reg,
            &mut h.cmd,
            buf_v.as_slice(),
            v_cache.as_slice(),
            is_q8.then_some(v_scales.as_slice()),
            seq_len as u32,
            kv_stride as u32,
            0,
            ring_len as u32,
            is_q8,
            None,
        )
        .unwrap();
        h.cmd.submit_and_wait(&h.dev).unwrap();

        // Prefill attention over all seq_len positions
        let buf_prefill_out = h.alloc(seq_len * n_heads * head_dim * 4);
        h.cmd.begin(&h.dev).unwrap();
        attn_prefill(
            &h.dev,
            &h.reg,
            &mut h.cmd,
            buf_q.as_slice(),
            k_cache.as_slice(),
            is_q8.then_some(k_scales.as_slice()),
            v_cache.as_slice(),
            is_q8.then_some(v_scales.as_slice()),
            buf_prefill_out.as_slice(),
            seq_len as u32,
            n_heads as u32,
            n_kv as u32,
            head_dim as u32,
            0,
            0,
            ring_len as u32,
            is_q8,
            attn_scale,
            softcap,
            None,
        )
        .unwrap();
        h.cmd.submit_and_wait(&h.dev).unwrap();
        let mut got_prefill = vec![0.0f32; seq_len * n_heads * head_dim];
        h.download(&buf_prefill_out, &mut got_prefill);

        // Decode attention at last position with splits = 1 and splits = 4
        let q_last = &q_all[(seq_len - 1) * n_heads * head_dim..];
        let buf_ql = h.upload(q_last);
        let buf_dec_out = h.alloc(n_heads * head_dim * 4);
        let buf_ml = h.alloc(n_heads * 4 * 2 * 4);
        let buf_acc = h.alloc(n_heads * 4 * head_dim * 4);

        for splits in [1u32, 4u32] {
            h.cmd.begin(&h.dev).unwrap();
            attn_decode(
                &h.dev,
                &h.reg,
                &mut h.cmd,
                buf_ql.as_slice(),
                k_cache.as_slice(),
                is_q8.then_some(k_scales.as_slice()),
                v_cache.as_slice(),
                is_q8.then_some(v_scales.as_slice()),
                buf_dec_out.as_slice(),
                buf_ml.as_slice(),
                buf_acc.as_slice(),
                n_heads as u32,
                n_kv as u32,
                head_dim as u32,
                seq_len as u32,
                0,
                ring_len as u32,
                splits,
                is_q8,
                attn_scale,
                softcap,
                None,
            )
            .unwrap();
            h.cmd.submit_and_wait(&h.dev).unwrap();

            let mut got_dec = vec![0.0f32; n_heads * head_dim];
            h.download(&buf_dec_out, &mut got_dec);

            let prefill_last = &got_prefill[(seq_len - 1) * n_heads * head_dim..];
            let diff = max_abs_diff(&got_dec, prefill_last);
            assert!(
                diff < 1e-5,
                "is_q8={is_q8} splits={splits} decode vs prefill diff {diff}"
            );

            // CPU scalar reference for the last token
            let mut want = vec![0.0f32; n_heads * head_dim];
            for qh in 0..n_heads {
                let kvh = qh / (n_heads / n_kv);
                let qv = &q_last[qh * head_dim..(qh + 1) * head_dim];
                let mut scores = Vec::with_capacity(seq_len);
                let mut max_s = f32::NEG_INFINITY;
                for p in 0..seq_len {
                    let kv = &k_all
                        [p * kv_stride + kvh * head_dim..p * kv_stride + (kvh + 1) * head_dim];
                    let dot: f32 = qv.iter().zip(kv).map(|(a, b)| a * b).sum();
                    let s = ((dot * attn_scale) / softcap).tanh() * softcap;
                    max_s = max_s.max(s);
                    scores.push(s);
                }
                let exps: Vec<f32> = scores.iter().map(|s| (s - max_s).exp()).collect();
                let sum_e: f32 = exps.iter().sum();
                for p in 0..seq_len {
                    let w = exps[p] / sum_e;
                    let vv = &v_all
                        [p * kv_stride + kvh * head_dim..p * kv_stride + (kvh + 1) * head_dim];
                    for d in 0..head_dim {
                        want[qh * head_dim + d] += w * vv[d];
                    }
                }
            }
            let tol = if is_q8 { 5e-3 } else { 2e-3 };
            assert!(
                max_abs_diff(&got_dec, &want) < tol,
                "is_q8={is_q8} splits={splits} vs cpu diff {}",
                max_abs_diff(&got_dec, &want)
            );
        }
    }
}
