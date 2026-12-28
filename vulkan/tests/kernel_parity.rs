//! Discrimination-gated parity tests for every Vulkan compute kernel.

use mantle_kernels::gemm::layout::quant_layout;
use mantle_kernels::gemm::quant::{QuantMat, dequantize_row};
use mantle_kernels::gemm::quant_act::{QuantOutputs, quantize_activation_blocks};
use mantle_vulkan::cmd::CommandRecorder;
use mantle_vulkan::context::VulkanDevice;
use mantle_vulkan::memory::{DEFAULT_STAGING_BYTES, DeviceBuffer, StagingBuffer};
use mantle_vulkan::ops::attention::{attn_decode, attn_prefill, kv_store, qk_prep_decode};
use mantle_vulkan::ops::elementwise::{
    ARGMAX_STAGE1_GROUPS, add, add_bias, add_scaled, argmax, attn_gate_mul, ffn_act_quant_q8,
    gelu_mul, logit_softcap, round_bf16, scale_inplace, silu_mul, split_q_gate,
};
use mantle_vulkan::ops::matmul::{
    WeightMeta, can_fuse_gate_up_act, dispatch_gate_up_act, dispatch_gemm, dispatch_gemv,
    quantize_act_q8,
};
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

    // An odd stride takes the GEMM fallback; exercise the portable GEMV too.
    let stride = cols + 1;
    let mut padded = vec![bf16_from_f32(123.0); rows * stride];
    for (dst, src) in padded
        .chunks_exact_mut(stride)
        .zip(w_bf16.chunks_exact(cols))
    {
        dst[..cols].copy_from_slice(src);
    }
    let buf_w = h.upload(&padded);
    let meta = WeightMeta::dense(DType::BF16, rows, cols, stride);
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
    let mut got = vec![0.0; rows];
    h.download(&buf_dst, &mut got);
    let want: Vec<f32> = w_bf16
        .chunks_exact(cols)
        .map(|r| r.iter().zip(&x).map(|(&w, &v)| bf16_to_f32(w) * v).sum())
        .collect();
    assert!(max_abs_diff(&got, &want) < 1e-4);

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

fn raw_quant_fixture(dtype: DType, rows: usize, cols: usize) -> (Vec<u8>, Vec<f32>) {
    // Vary both the range and the centre so adjacent groups cannot share a scale or bias.
    let src: Vec<f32> = (0..rows * cols)
        .map(|i| {
            let block = i / 32;
            let sample = ((i * 97 + i * i * 13) % 509) as f32 / 254.0 - 1.0;
            sample * (0.25 + (block % 7) as f32 * 0.1) + (block % 5) as f32 * 0.07 - 0.1
        })
        .collect();
    let shape = [rows as u64, cols as u64];
    let mut decoded = vec![0.0; rows * cols];
    let raw = if let Some((bits, group)) = mcf::tc_params(dtype) {
        let (_, raw) = mcf::encode_tc_tensor(&src, rows, cols, bits, group).unwrap();
        let layout = mcf::tc_payload_layout_for(&shape, dtype).unwrap();
        for (r, row) in decoded.chunks_exact_mut(cols).enumerate() {
            // The MCF decoder inverts the RHT only on full, cyclic 64-element blocks.
            mcf::decode_tc_row(&raw, &layout, r, cols, row).unwrap();
        }
        raw
    } else if let Some(group) = mcf::tq_group(dtype) {
        let (_, raw) = mcf::encode_tq_tensor(&src, rows, cols, group).unwrap();
        let layout = mcf::tq_payload_layout_for(&shape, dtype).unwrap();
        for (r, row) in decoded.chunks_exact_mut(cols).enumerate() {
            mcf::decode_tq_row(&raw, &layout, r, cols, row).unwrap();
        }
        raw
    } else {
        let raw = mcf::encode_aq_tensor(&src, rows, cols, dtype).unwrap();
        let layout = mcf::aq_payload_layout_for(&shape, dtype).unwrap();
        for (r, row) in decoded.chunks_exact_mut(cols).enumerate() {
            mcf::decode_aq_row(&raw, &layout, r, row).unwrap();
        }
        raw
    };
    (raw, decoded)
}

fn check_raw_quant(label: &str, got: &[f32], want: &[f32], wrong: &[f32], tol: f32) {
    assert_eq!(got.len(), want.len());
    assert_eq!(wrong.len(), want.len());
    let diff = max_abs_diff(got, want);
    let wrong_diff = max_abs_diff(got, wrong);
    println!("{label}: max error {diff:e}, wrong input {wrong_diff:e}");
    for (i, (&actual, &expected)) in got.iter().zip(want).enumerate() {
        assert!(
            (actual - expected).abs() <= tol * expected.abs().max(1.0),
            "{label} [{i}]: got {actual}, expected {expected}"
        );
    }
    assert!(wrong_diff > 10.0 * tol.max(diff), "{label}: weak control");
}

#[test]
fn native_tc_aq_tq_embed_gemv_and_gemm_match_mcf() {
    let Some(mut h) = Harness::new() else {
        return;
    };
    for dtype in [
        mcf::tc_dtype(2, 64).unwrap(),
        mcf::tc_dtype(2, 128).unwrap(),
        mcf::tc_dtype(3, 64).unwrap(),
        mcf::tc_dtype(3, 128).unwrap(),
        mcf::aq_dtype(mcf::AqForm::Offset),
        mcf::aq_dtype(mcf::AqForm::Min),
        mcf::tq_dtype(64).unwrap(),
        mcf::tq_dtype(128).unwrap(),
        mcf::tq_dtype(256).unwrap(),
    ] {
        // Three tokens run untiled; seven fill a tile and three lanes of the next.
        // 1120 columns span two full 512-column steps plus a transformed TC
        // block and a spatial tail sharing the last 128-wide group.
        for (rows, cols, batch) in [(1, 256, 1), (5, 352, 3), (3, 1120, 7), (33, 96, 35)] {
            let (raw, decoded) = raw_quant_fixture(dtype, rows, cols);
            let layout = quant_layout(rows, cols, dtype, raw.len()).unwrap();
            let meta = WeightMeta::quant(dtype, rows, cols, &layout);
            let mut w = h.upload(&raw);
            let label = format!("{dtype} {rows}x{cols} batch={batch}");
            let ids = [(rows - 1) as u32, 0, (rows / 2) as u32, (rows - 1) as u32];
            let ids = if rows == 1 { &ids[..1] } else { &ids[..] };
            let mut tokens = h.upload(ids);
            let mut emb = h.alloc(ids.len() * cols * 4);
            let scale = 1.625;
            h.cmd.begin(&h.dev).unwrap();
            embed_gather(
                &h.dev,
                &h.reg,
                &mut h.cmd,
                w.as_slice(),
                &meta,
                tokens.as_slice(),
                emb.as_slice(),
                ids.len() as u32,
                scale,
                None,
            )
            .unwrap();
            h.cmd.submit_and_wait(&h.dev).unwrap();
            let unscaled: Vec<f32> = ids
                .iter()
                .flat_map(|&id| {
                    let start = id as usize * cols;
                    &decoded[start..start + cols]
                })
                .copied()
                .collect();
            let scaled: Vec<_> = unscaled.iter().map(|v| v * scale).collect();
            let mut got = vec![0.0f32; scaled.len()];
            h.download(&emb, &mut got);
            check_raw_quant(&format!("{label} embed"), &got, &scaled, &unscaled, 2e-6);
            emb.destroy(&h.dev);
            tokens.destroy(&h.dev);

            let x: Vec<f32> = (0..batch * cols)
                .map(|i| ((i * 73 + 19) % 257) as f32 / 131.0 - 0.93)
                .collect();
            let mut input = h.upload(&x);
            // Guard the first invalid token so an unmasked final store is observable.
            let initial: Vec<f32> = (0..(batch + 1) * rows)
                .map(|i| 0.5 + (i % 11) as f32 * 0.13)
                .collect();
            for accumulate in [false, true] {
                let mut gemv = h.upload(&initial[..2 * rows]);
                let mut gemm = h.upload(&initial);
                let a = input.as_slice();
                h.cmd.begin(&h.dev).unwrap();
                // These raw formats read f32 x directly, not the two q8 scratch bindings.
                dispatch_gemv(
                    &h.dev,
                    &h.reg,
                    &mut h.cmd,
                    w.as_slice(),
                    &meta,
                    a,
                    a,
                    a,
                    gemv.as_slice(),
                    accumulate,
                    None,
                )
                .unwrap();
                dispatch_gemm(
                    &h.dev,
                    &h.reg,
                    &mut h.cmd,
                    w.as_slice(),
                    &meta,
                    a,
                    gemm.as_slice(),
                    batch as u32,
                    accumulate,
                    None,
                )
                .unwrap();
                h.cmd.submit_and_wait(&h.dev).unwrap();
                let mut want = Vec::with_capacity(initial.len());
                let mut truncated = Vec::with_capacity(initial.len());
                for xr in x.chunks_exact(cols) {
                    for wr in decoded.chunks_exact(cols) {
                        let base = if accumulate { initial[want.len()] } else { 0.0 };
                        let products = xr
                            .iter()
                            .zip(wr)
                            .map(|(&x, &w)| f64::from(x) * f64::from(w));
                        // Wrong input: zero the final 32 activation lanes.
                        truncated.push(base + products.clone().take(cols - 32).sum::<f64>() as f32);
                        want.push(base + products.sum::<f64>() as f32);
                    }
                }
                for (op, buf, len) in [("gemv", &gemv, rows), ("gemm", &gemm, rows * batch)] {
                    let mut got = vec![0.0f32; len + rows];
                    h.download(buf, &mut got);
                    assert_eq!(
                        &got[len..],
                        &initial[len..len + rows],
                        "{label} {op} accumulate={accumulate} wrote past the batch"
                    );
                    check_raw_quant(
                        &format!("{label} {op} accumulate={accumulate}"),
                        &got[..len],
                        &want[..len],
                        &truncated[..len],
                        3e-5,
                    );
                }
                gemv.destroy(&h.dev);
                gemm.destroy(&h.dev);
            }
            input.destroy(&h.dev);
            w.destroy(&h.dev);
        }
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
    for head_dim in [32, 64] {
        kv_attention_case(&mut h, head_dim);
    }
}

fn kv_attention_case(h: &mut Harness, head_dim: usize) {
    let n_heads = 4usize;
    let n_kv = 2usize;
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
            assert!(got_prefill.iter().chain(&got_dec).all(|x| x.is_finite()));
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
        for mut buf in [
            k_cache,
            k_scales,
            v_cache,
            v_scales,
            buf_k,
            buf_v,
            buf_q,
            buf_prefill_out,
            buf_ql,
            buf_dec_out,
            buf_ml,
            buf_acc,
        ] {
            buf.destroy(&h.dev);
        }
    }
}

#[test]
fn qk_prep_decode_matches_unfused_f16_and_q8() {
    let Some(mut h) = Harness::new() else {
        return;
    };
    let n_heads = 4usize;
    let n_kv = 2usize;
    let head_dim = 256usize;
    let half_rotary = 64usize;
    let kv_stride = n_kv * head_dim;
    let ring_len = 32usize;
    let pos = 37u32;
    let eps = 1e-6f32;
    let rope_scale = 1.15f32;

    let q_in: Vec<f32> = (0..n_heads * head_dim)
        .map(|i| ((i * 29 % 83) as f32 - 41.0) * 0.04)
        .collect();
    let k_in: Vec<f32> = (0..kv_stride)
        .map(|i| ((i * 37 % 79) as f32 - 39.0) * 0.04)
        .collect();
    let v_in: Vec<f32> = (0..kv_stride)
        .map(|i| ((i * 19 % 71) as f32 - 35.0) * 0.04)
        .collect();
    let q_norm: Vec<f32> = (0..head_dim)
        .map(|i| 0.6 + ((i * 13 % 17) as f32) * 0.05)
        .collect();
    let k_norm: Vec<f32> = (0..head_dim)
        .map(|i| 0.7 + ((i * 11 % 19) as f32) * 0.04)
        .collect();
    let inv_freq: Vec<f32> = (0..half_rotary)
        .map(|i| 1.0 / 10_000.0f32.powf(2.0 * i as f32 / (2.0 * half_rotary as f32)))
        .collect();

    let buf_qn = h.upload(&q_norm);
    let buf_kn = h.upload(&k_norm);
    let buf_inv = h.upload(&inv_freq);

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

        // Fused qk_prep_decode
        let buf_qf = h.upload(&q_in);
        let buf_kf = h.upload(&k_in);
        let buf_vf = h.upload(&v_in);
        let kc_f = h.alloc(data_bytes);
        let ks_f = h.alloc(scales_bytes);
        let vc_f = h.alloc(data_bytes);
        let vs_f = h.alloc(scales_bytes);

        h.cmd.begin(&h.dev).unwrap();
        h.cmd.fill_buffer(&h.dev, kc_f.as_slice(), 0);
        h.cmd.fill_buffer(&h.dev, vc_f.as_slice(), 0);
        h.cmd.fill_buffer(&h.dev, ks_f.as_slice(), 0);
        h.cmd.fill_buffer(&h.dev, vs_f.as_slice(), 0);
        h.cmd.transfer_to_compute_barrier(&h.dev);
        qk_prep_decode(
            &h.dev,
            &h.reg,
            &mut h.cmd,
            buf_qf.as_slice(),
            buf_kf.as_slice(),
            buf_vf.as_slice(),
            Some(buf_qn.as_slice()),
            Some(buf_kn.as_slice()),
            Some(buf_inv.as_slice()),
            kc_f.as_slice(),
            is_q8.then_some(ks_f.as_slice()),
            vc_f.as_slice(),
            is_q8.then_some(vs_f.as_slice()),
            n_heads as u32,
            n_kv as u32,
            head_dim as u32,
            half_rotary as u32,
            pos,
            ring_len as u32,
            is_q8,
            eps,
            rope_scale,
            None,
        )
        .unwrap();
        h.cmd.submit_and_wait(&h.dev).unwrap();

        // Unfused reference: rmsnorm + rope + kv_store
        let buf_qr = h.upload(&q_in);
        let buf_kr = h.upload(&k_in);
        let buf_vr = h.upload(&v_in);
        let kc_r = h.alloc(data_bytes);
        let ks_r = h.alloc(scales_bytes);
        let vc_r = h.alloc(data_bytes);
        let vs_r = h.alloc(scales_bytes);

        h.cmd.begin(&h.dev).unwrap();
        h.cmd.fill_buffer(&h.dev, kc_r.as_slice(), 0);
        h.cmd.fill_buffer(&h.dev, vc_r.as_slice(), 0);
        h.cmd.fill_buffer(&h.dev, ks_r.as_slice(), 0);
        h.cmd.fill_buffer(&h.dev, vs_r.as_slice(), 0);
        h.cmd.transfer_to_compute_barrier(&h.dev);
        rmsnorm(
            &h.dev,
            &h.reg,
            &mut h.cmd,
            buf_qr.as_slice(),
            Some(buf_qn.as_slice()),
            buf_qr.as_slice(),
            n_heads as u32,
            head_dim as u32,
            eps,
            None,
        )
        .unwrap();
        rmsnorm(
            &h.dev,
            &h.reg,
            &mut h.cmd,
            buf_kr.as_slice(),
            Some(buf_kn.as_slice()),
            buf_kr.as_slice(),
            n_kv as u32,
            head_dim as u32,
            eps,
            None,
        )
        .unwrap();
        h.cmd.barrier(&h.dev);
        rope(
            &h.dev,
            &h.reg,
            &mut h.cmd,
            buf_qr.as_slice(),
            buf_inv.as_slice(),
            1,
            n_heads as u32,
            head_dim as u32,
            half_rotary as u32,
            pos,
            rope_scale,
            None,
        )
        .unwrap();
        rope(
            &h.dev,
            &h.reg,
            &mut h.cmd,
            buf_kr.as_slice(),
            buf_inv.as_slice(),
            1,
            n_kv as u32,
            head_dim as u32,
            half_rotary as u32,
            pos,
            rope_scale,
            None,
        )
        .unwrap();
        h.cmd.barrier(&h.dev);
        kv_store(
            &h.dev,
            &h.reg,
            &mut h.cmd,
            buf_kr.as_slice(),
            kc_r.as_slice(),
            is_q8.then_some(ks_r.as_slice()),
            1,
            kv_stride as u32,
            pos,
            ring_len as u32,
            is_q8,
            None,
        )
        .unwrap();
        kv_store(
            &h.dev,
            &h.reg,
            &mut h.cmd,
            buf_vr.as_slice(),
            vc_r.as_slice(),
            is_q8.then_some(vs_r.as_slice()),
            1,
            kv_stride as u32,
            pos,
            ring_len as u32,
            is_q8,
            None,
        )
        .unwrap();
        h.cmd.submit_and_wait(&h.dev).unwrap();

        let mut got_q = vec![0.0f32; n_heads * head_dim];
        let mut ref_q = vec![0.0f32; n_heads * head_dim];
        h.download(&buf_qf, &mut got_q);
        h.download(&buf_qr, &mut ref_q);
        let q_diff = max_abs_diff(&got_q, &ref_q);
        assert!(q_diff < 1e-5, "is_q8={is_q8} q diff {q_diff}");
        // Discrimination: q actually changed under norm + RoPE.
        assert!(max_abs_diff(&got_q, &q_in) > 0.1);

        if is_q8 {
            let mut got_kc = vec![0i8; data_bytes];
            let mut ref_kc = vec![0i8; data_bytes];
            let mut got_vc = vec![0i8; data_bytes];
            let mut ref_vc = vec![0i8; data_bytes];
            let mut got_ks = vec![0.0f32; scales_bytes / 4];
            let mut ref_ks = vec![0.0f32; scales_bytes / 4];
            let mut got_vs = vec![0.0f32; scales_bytes / 4];
            let mut ref_vs = vec![0.0f32; scales_bytes / 4];
            h.download(&kc_f, &mut got_kc);
            h.download(&kc_r, &mut ref_kc);
            h.download(&vc_f, &mut got_vc);
            h.download(&vc_r, &mut ref_vc);
            h.download(&ks_f, &mut got_ks);
            h.download(&ks_r, &mut ref_ks);
            h.download(&vs_f, &mut got_vs);
            h.download(&vs_r, &mut ref_vs);

            assert!(max_abs_diff(&got_ks, &ref_ks) < 1e-5, "q8 k_scales");
            assert!(max_abs_diff(&got_vs, &ref_vs) < 1e-6, "q8 v_scales");
            assert_eq!(got_vc, ref_vc, "q8 v_cache exact parity");
            let max_kq_err = got_kc
                .iter()
                .zip(&ref_kc)
                .map(|(&a, &b)| (i32::from(a) - i32::from(b)).abs())
                .max()
                .unwrap_or(0);
            assert!(max_kq_err <= 1, "q8 k_cache max err {max_kq_err}");
            assert!(got_ks.iter().any(|&s| s > 0.0));
        } else {
            let mut got_kc = vec![0u16; data_bytes / 2];
            let mut ref_kc = vec![0u16; data_bytes / 2];
            let mut got_vc = vec![0u16; data_bytes / 2];
            let mut ref_vc = vec![0u16; data_bytes / 2];
            h.download(&kc_f, &mut got_kc);
            h.download(&kc_r, &mut ref_kc);
            h.download(&vc_f, &mut got_vc);
            h.download(&vc_r, &mut ref_vc);

            assert_eq!(got_vc, ref_vc, "f16 v_cache exact parity");
            let max_kf_err = got_kc
                .iter()
                .zip(&ref_kc)
                .map(|(&a, &b)| (fp16_to_f32(a) - fp16_to_f32(b)).abs())
                .fold(0.0f32, f32::max);
            assert!(max_kf_err < 1e-3, "f16 k_cache err {max_kf_err}");
            assert!(got_kc.iter().any(|&u| u != 0));
        }
    }

    // No-norm / no-RoPE path: q must remain unchanged while K and V store cleanly.
    let data_bytes = ring_len * kv_stride * 2;
    let buf_q0 = h.upload(&q_in);
    let buf_k0 = h.upload(&k_in);
    let buf_v0 = h.upload(&v_in);
    let kc0 = h.alloc(data_bytes);
    let vc0 = h.alloc(data_bytes);
    h.cmd.begin(&h.dev).unwrap();
    h.cmd.fill_buffer(&h.dev, kc0.as_slice(), 0);
    h.cmd.fill_buffer(&h.dev, vc0.as_slice(), 0);
    h.cmd.transfer_to_compute_barrier(&h.dev);
    qk_prep_decode(
        &h.dev,
        &h.reg,
        &mut h.cmd,
        buf_q0.as_slice(),
        buf_k0.as_slice(),
        buf_v0.as_slice(),
        None,
        None,
        None,
        kc0.as_slice(),
        None,
        vc0.as_slice(),
        None,
        n_heads as u32,
        n_kv as u32,
        head_dim as u32,
        0,
        pos,
        ring_len as u32,
        false,
        eps,
        1.0,
        None,
    )
    .unwrap();
    h.cmd.submit_and_wait(&h.dev).unwrap();
    let mut got_q0 = vec![0.0f32; n_heads * head_dim];
    h.download(&buf_q0, &mut got_q0);
    assert_eq!(got_q0, q_in, "no-norm/no-rope q_buf must stay unchanged");
}

#[test]
fn ffn_act_quant_q8_matches_unfused_silu_and_gelu() {
    let Some(mut h) = Harness::new() else {
        return;
    };
    let cols = 256usize;
    let bpr = cols / 32;
    let gate: Vec<f32> = (0..cols)
        .map(|i| ((i * 43 % 199) as f32 - 99.0) * 0.03)
        .collect();
    let up: Vec<f32> = (0..cols)
        .map(|i| ((i * 29 % 173) as f32 - 86.0) * 0.03)
        .collect();

    let buf_g = h.upload(&gate);
    let buf_u = h.upload(&up);
    let buf_xq_f = h.alloc(bpr * 32);
    let buf_xs_f = h.alloc(bpr * 4);
    let buf_tmp = h.alloc(cols * 4);
    let buf_xq_r = h.alloc(bpr * 32);
    let buf_xs_r = h.alloc(bpr * 4);

    let mut silu_q = Vec::new();
    for is_gelu in [false, true] {
        h.cmd.begin(&h.dev).unwrap();
        ffn_act_quant_q8(
            &h.dev,
            &h.reg,
            &mut h.cmd,
            buf_g.as_slice(),
            buf_u.as_slice(),
            buf_xq_f.as_slice(),
            buf_xs_f.as_slice(),
            cols as u32,
            is_gelu,
            None,
        )
        .unwrap();
        h.cmd.submit_and_wait(&h.dev).unwrap();

        h.cmd.begin(&h.dev).unwrap();
        if is_gelu {
            gelu_mul(
                &h.dev,
                &h.reg,
                &mut h.cmd,
                buf_g.as_slice(),
                buf_u.as_slice(),
                buf_tmp.as_slice(),
                cols as u32,
                None,
            )
            .unwrap();
        } else {
            silu_mul(
                &h.dev,
                &h.reg,
                &mut h.cmd,
                buf_g.as_slice(),
                buf_u.as_slice(),
                buf_tmp.as_slice(),
                cols as u32,
                None,
            )
            .unwrap();
        }
        h.cmd.barrier(&h.dev);
        quantize_act_q8(
            &h.dev,
            &h.reg,
            &mut h.cmd,
            buf_tmp.as_slice(),
            buf_xq_r.as_slice(),
            buf_xs_r.as_slice(),
            1,
            cols as u32,
            0,
            None,
        )
        .unwrap();
        h.cmd.submit_and_wait(&h.dev).unwrap();

        let mut got_q = vec![0i8; bpr * 32];
        let mut ref_q = vec![0i8; bpr * 32];
        let mut got_s = vec![0.0f32; bpr];
        let mut ref_s = vec![0.0f32; bpr];
        h.download(&buf_xq_f, &mut got_q);
        h.download(&buf_xq_r, &mut ref_q);
        h.download(&buf_xs_f, &mut got_s);
        h.download(&buf_xs_r, &mut ref_s);

        assert!(
            max_abs_diff(&got_s, &ref_s) < 1e-6,
            "is_gelu={is_gelu} scales"
        );
        assert_eq!(got_q, ref_q, "is_gelu={is_gelu} q8 bytes");
        assert!(got_s.iter().any(|&s| s > 0.0));
        if !is_gelu {
            silu_q = got_q;
        } else {
            // Discrimination: GELU differs from SiLU.
            assert_ne!(got_q, silu_q);
        }
    }
}

#[test]
fn gate_up_act_matches_unfused_all_dtypes() {
    let Some(mut h) = Harness::new() else {
        return;
    };
    let rows = 67usize;
    let cols = 256usize;
    let bpr = cols / 32;
    let x: Vec<f32> = (0..cols)
        .map(|i| ((i * 53 % 197) as f32 - 98.0) * 0.015)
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

    // Dense BF16 and F16 fixtures
    let wg_f32: Vec<f32> = (0..rows * cols)
        .map(|i| ((i * 17 % 43) as f32 - 21.0) * 0.025)
        .collect();
    let wu_f32: Vec<f32> = (0..rows * cols)
        .map(|i| ((i * 23 % 47) as f32 - 23.0) * 0.025)
        .collect();
    let wg_bf16: Vec<u16> = wg_f32.iter().map(|&v| bf16_from_f32(v)).collect();
    let wu_bf16: Vec<u16> = wu_f32.iter().map(|&v| bf16_from_f32(v)).collect();
    let wg_f16: Vec<u16> = wg_f32.iter().map(|&v| fp16_from_f32(v)).collect();
    let wu_f16: Vec<u16> = wu_f32.iter().map(|&v| fp16_from_f32(v)).collect();

    // Quantized Q8 and K4 fixtures with distinct gate/up weights
    let (q8_g, q8_meta) = build_quant_fixture(rows, cols, DType::Q8);
    let mut q8_u = q8_g.clone();
    for b in &mut q8_u[q8_meta.data_off_u8 as usize..] {
        *b ^= 0x5A;
    }
    let (k4_g, k4_meta) = build_quant_fixture(rows, cols, DType::K4);
    let mut k4_u = k4_g.clone();
    for b in &mut k4_u[k4_meta.data_off_u8 as usize..] {
        *b ^= 0x3C;
    }

    let mut cases: Vec<(DeviceBuffer, WeightMeta, DeviceBuffer, WeightMeta)> = vec![
        (
            h.upload(&wg_bf16),
            WeightMeta::dense(DType::BF16, rows, cols, cols),
            h.upload(&wu_bf16),
            WeightMeta::dense(DType::BF16, rows, cols, cols),
        ),
        (
            h.upload(&wg_f16),
            WeightMeta::dense(DType::F16, rows, cols, cols),
            h.upload(&wu_f16),
            WeightMeta::dense(DType::F16, rows, cols, cols),
        ),
        (h.upload(&q8_g), q8_meta, h.upload(&q8_u), q8_meta),
        (h.upload(&k4_g), k4_meta, h.upload(&k4_u), k4_meta),
    ];

    for dtype in [
        nq_dtype(32).unwrap(),
        mcf::aq_dtype(mcf::AqForm::Offset),
        mcf::aq_dtype(mcf::AqForm::Min),
        mcf::tq_dtype(128).unwrap(),
        mcf::tc_dtype(2, 64).unwrap(),
        mcf::tc_dtype(3, 128).unwrap(),
    ] {
        let (gate, meta) = if dtype.is_nq() {
            build_quant_fixture(rows, cols, dtype)
        } else {
            let (raw, _) = raw_quant_fixture(dtype, rows, cols);
            let layout = quant_layout(rows, cols, dtype, raw.len()).unwrap();
            (raw, WeightMeta::quant(dtype, rows, cols, &layout))
        };
        let mut up = gate.clone();
        let data = &mut up[meta.data_off_u8 as usize..];
        data.rotate_left(data.len() / rows);
        let mut mismatch = meta;
        mismatch.data_off_u8 += 4;
        assert!(!can_fuse_gate_up_act(&meta, &mismatch));
        cases.push((h.upload(&gate), meta, h.upload(&up), meta));
    }

    assert!(!can_fuse_gate_up_act(&cases[0].1, &cases[1].3));

    let buf_fused = h.alloc(rows * 4);
    let buf_ref_g = h.alloc(rows * 4);
    let buf_ref_u = h.alloc(rows * 4);

    for (bw_g, meta_g, bw_u, meta_u) in &cases {
        assert!(can_fuse_gate_up_act(meta_g, meta_u));
        let mut silu_out = Vec::new();
        for is_gelu in [false, true] {
            h.cmd.begin(&h.dev).unwrap();
            dispatch_gate_up_act(
                &h.dev,
                &h.reg,
                &mut h.cmd,
                bw_g.as_slice(),
                meta_g,
                bw_u.as_slice(),
                meta_u,
                buf_x.as_slice(),
                buf_xq.as_slice(),
                buf_xs.as_slice(),
                buf_fused.as_slice(),
                is_gelu,
                None,
            )
            .unwrap();
            h.cmd.submit_and_wait(&h.dev).unwrap();

            h.cmd.begin(&h.dev).unwrap();
            dispatch_gemv(
                &h.dev,
                &h.reg,
                &mut h.cmd,
                bw_g.as_slice(),
                meta_g,
                buf_x.as_slice(),
                buf_xq.as_slice(),
                buf_xs.as_slice(),
                buf_ref_g.as_slice(),
                false,
                None,
            )
            .unwrap();
            dispatch_gemv(
                &h.dev,
                &h.reg,
                &mut h.cmd,
                bw_u.as_slice(),
                meta_u,
                buf_x.as_slice(),
                buf_xq.as_slice(),
                buf_xs.as_slice(),
                buf_ref_u.as_slice(),
                false,
                None,
            )
            .unwrap();
            h.cmd.barrier(&h.dev);
            if is_gelu {
                gelu_mul(
                    &h.dev,
                    &h.reg,
                    &mut h.cmd,
                    buf_ref_g.as_slice(),
                    buf_ref_u.as_slice(),
                    buf_ref_g.as_slice(),
                    rows as u32,
                    None,
                )
                .unwrap();
            } else {
                silu_mul(
                    &h.dev,
                    &h.reg,
                    &mut h.cmd,
                    buf_ref_g.as_slice(),
                    buf_ref_u.as_slice(),
                    buf_ref_g.as_slice(),
                    rows as u32,
                    None,
                )
                .unwrap();
            }
            h.cmd.submit_and_wait(&h.dev).unwrap();

            let mut got = vec![0.0f32; rows];
            let mut want = vec![0.0f32; rows];
            h.download(&buf_fused, &mut got);
            h.download(&buf_ref_g, &mut want);

            let diff = max_abs_diff(&got, &want);
            let max_w = want.iter().map(|v| v.abs()).fold(1.0f32, f32::max);
            let tol = 1e-4 * max_w + 1e-4;
            assert!(
                diff <= tol,
                "{:?} is_gelu={is_gelu} diff {diff} > tol {tol}",
                meta_g.dtype
            );
            assert!(want.iter().any(|v| v.abs() > 1e-2));
            if !is_gelu {
                silu_out = got;
            } else {
                assert!(max_abs_diff(&got, &silu_out) > 1e-3);
            }
        }
    }
}
#[test]
fn attn_decode_register_templates_match_cpu() {
    use mantle_testkit::max_abs_diff_checked;
    use mantle_vulkan::ops::register_hd32_decode;

    let Some(mut h) = Harness::new() else {
        return;
    };
    let caps = h.dev.caps();
    let native = caps.subgroup_size;
    let mut variants = vec![
        (32usize, None),
        (64, None),
        (96, None),
        (128, None),
        (256, None),
    ];
    if caps.subgroup_arithmetic && matches!(native, 8 | 16 | 32 | 64) {
        h.reg.get("attn_decode_f16_d32").unwrap();
        h.reg.get("attn_decode_q8_d32").unwrap();
        // A non-power-of-two request must not reach pipeline creation.
        assert_eq!(
            register_hd32_decode(&h.dev, &mut h.reg, Some(48)).unwrap(),
            Some(native)
        );
        for sg in [32, 64] {
            if sg != native
                && caps
                    .subgroup_size_control
                    .is_some_and(|c| c.supports(sg, 128))
            {
                variants.push((32, Some(sg)));
            }
        }
    }
    for (head_dim, preferred) in variants {
        if preferred.is_some() {
            assert_eq!(
                register_hd32_decode(&h.dev, &mut h.reg, preferred).unwrap(),
                preferred
            );
        }
        let (n_heads, n_kv, seq_len, ring_len, pos_start) = if head_dim == 32 {
            (9usize, 3usize, 259usize, 263usize, 251usize)
        } else {
            (4, 2, 21, 32, 0)
        };
        let kv_stride = n_kv * head_dim;
        let attn_scale = 1.0 / (head_dim as f32).sqrt();
        let mut k_all: Vec<f32> = (0..seq_len * kv_stride)
            .map(|i| ((i * 31 % 89) as f32 - 44.0) * 0.04)
            .collect();
        let mut v_all: Vec<f32> = (0..seq_len * kv_stride)
            .map(|i| ((i * 19 % 73) as f32 - 36.0) * 0.04)
            .collect();
        if head_dim == 32 {
            // Distinct, exactly representable scales keep even one-token windows
            // sensitive to a wrong head or scale rather than cache quantisation.
            for (i, block) in k_all
                .as_chunks_mut::<32>()
                .0
                .iter_mut()
                .chain(v_all.as_chunks_mut::<32>().0)
                .enumerate()
            {
                let scale = (1 + i % 5) as f32 / 256.0;
                for x in block.iter_mut() {
                    *x = (*x * 64.0).round() * scale;
                }
                block[i % 32] = 127.0 * scale;
            }
        }
        let q_last: Vec<f32> = (0..n_heads * head_dim)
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
            let buf_q = h.upload(&q_last);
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
                pos_start as u32,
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
                pos_start as u32,
                ring_len as u32,
                is_q8,
                None,
            )
            .unwrap();
            h.cmd.submit_and_wait(&h.dev).unwrap();

            let buf_dec_out = h.alloc(n_heads * head_dim * 4);
            let buf_ml = h.alloc(n_heads * 4 * 2 * 4);
            let buf_acc = h.alloc(n_heads * 4 * head_dim * 4);
            let cases: &[(u32, usize, f32)] = if head_dim == 32 {
                &[(1, 259, 0.0), (2, 257, 1.5), (4, 3, 1.5), (1, 1, 0.0)]
            } else {
                &[(1, 21, 50.0), (4, 21, 50.0)]
            };
            for &(splits, window, softcap) in cases {
                let start = seq_len - window;
                h.cmd.begin(&h.dev).unwrap();
                attn_decode(
                    &h.dev,
                    &h.reg,
                    &mut h.cmd,
                    buf_q.as_slice(),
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
                    (pos_start + seq_len) as u32,
                    (pos_start + start) as u32,
                    ring_len as u32,
                    splits,
                    is_q8,
                    attn_scale,
                    softcap,
                    None,
                )
                .unwrap();
                h.cmd.submit_and_wait(&h.dev).unwrap();
                let mut got = vec![0.0f32; n_heads * head_dim];
                h.download(&buf_dec_out, &mut got);

                let mut want = vec![0.0f32; n_heads * head_dim];
                for qh in 0..n_heads {
                    let kvh = qh / (n_heads / n_kv);
                    let qv = &q_last[qh * head_dim..(qh + 1) * head_dim];
                    let mut scores = Vec::with_capacity(window);
                    let mut max_s = f32::NEG_INFINITY;
                    for p in start..seq_len {
                        let kv = &k_all
                            [p * kv_stride + kvh * head_dim..p * kv_stride + (kvh + 1) * head_dim];
                        let dot: f32 = qv.iter().zip(kv).map(|(a, b)| a * b).sum();
                        let mut s = dot * attn_scale;
                        if softcap > 0.0 {
                            s = (s / softcap).tanh() * softcap;
                        }
                        max_s = max_s.max(s);
                        scores.push(s);
                    }
                    let exps: Vec<f32> = scores.iter().map(|s| (s - max_s).exp()).collect();
                    let sum_e: f32 = exps.iter().sum();
                    for p in start..seq_len {
                        let w = exps[p - start] / sum_e;
                        let vv = &v_all
                            [p * kv_stride + kvh * head_dim..p * kv_stride + (kvh + 1) * head_dim];
                        for d in 0..head_dim {
                            want[qh * head_dim + d] += w * vv[d];
                        }
                    }
                }
                let tol = if head_dim == 32 {
                    1e-5
                } else if is_q8 {
                    5e-3
                } else {
                    2e-3
                };
                assert!(got.iter().all(|v| v.is_finite()));
                let diff = max_abs_diff_checked(&got, &want, "decode");
                let negated: Vec<f32> = want.iter().map(|v| -v).collect();
                let wrong = max_abs_diff_checked(&got, &negated, "negated");
                let sg = preferred.unwrap_or(native);
                eprintln!(
                    "hd={head_dim} sg={sg} q8={is_q8} window={window} splits={splits} diff={diff} negated={wrong}"
                );
                assert!(diff < tol && wrong > tol);
            }
            for mut buf in [
                k_cache,
                k_scales,
                v_cache,
                v_scales,
                buf_k,
                buf_v,
                buf_q,
                buf_dec_out,
                buf_ml,
                buf_acc,
            ] {
                buf.destroy(&h.dev);
            }
        }
    }
}
