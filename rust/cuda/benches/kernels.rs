//! Kernel-time comparison against the Go CUDA path on the fixtures' inputs.
//!
//! Both sides launch the same kernel `inner` times, synchronise once, and keep
//! the best per-launch time over several rounds. Inputs are the raw arrays the
//! Go tool dumped in `fixtures/bench_inputs`, so the data is identical. The Go
//! baseline is `fixtures/bench.txt`, written by the same tool run.

use mantle_testkit::{read_f32, read_i8, read_i32, read_u16};
use std::collections::HashMap;
use std::fs;
use std::path::{Path, PathBuf};
use std::time::Instant;

use mantle_cuda::{
    AttentionSplits, Cuda, CudaError, DType, DeviceBuffer, add_bias_rows, add_vectors,
    apply_rope_inplace, apply_rope_pair, apply_rope_rows, attention_inner_f16_cache,
    attention_inner_f16_cache_batch, attention_inner_mixed_cache, attention_prefill_f16,
    attention_prefill_f16_supported, attn_gate_scale, convert_f32_to_bf16, convert_f32_to_f16,
    deltanet_l2norm, deltanet_recurrent, dequantize_k4_to_f16, dequantize_q4_to_f16,
    fused_rmsnorm_matvec_bf16, fused_rmsnorm_matvec_f32, gelu_exact_bias, gelu_mul,
    layer_norm_rows, logit_softcap, mamba_depthwise_conv, mamba_dt_softplus_clamp, mamba_ssm_scan,
    moe_accumulate, moe_router, quant_batch_mma_supported, quant_decode_dp4a,
    quant_decode_quantize_x, quant_matvec_cached_batch, quant_matvec_cached_batch_dp4a,
    quant_matvec_cached_batch_mma, quant_matvec_cached_batch_mma_hilo, quant_matvec_int8_blocks,
    quant_matvec_k4, quant_matvec_k4_batch, quant_matvec_k4_batch_dp4a, quant_matvec_q4,
    quant_matvec_q4_batch, quant_matvec_q4_batch_dp4a, rmsnorm, rmsnorm_batched,
    rmsnorm_batched_pair, rmsnorm_gated, rmsnorm_residual, round_bf16, scale_add,
    scale_f32_in_place, scale_round_bf16, shortconv_depthwise, shortconv_depthwise_batch,
    shortconv_state_rotate, silu_f32_in_place, silu_mul, softmax_rows, store_kv_f16_row,
    store_kv_pairs_f16, store_kv_pairs_q8_row_broadcast, store_kv_q8_row_broadcast, transpose_3d,
    vision_attn_segments, vision_conv2d_gated, vision_rope,
};

const ROUNDS: usize = 7;

struct Row {
    op: &'static str,
    case: &'static str,
    ns: u64,
}

struct Builder<'a> {
    cuda: &'a Cuda,
    inputs: PathBuf,
    rows: Vec<Row>,
}

impl<'a> Builder<'a> {
    fn f32(&self, name: &str) -> Vec<f32> {
        read_f32(&self.inputs.join(name))
    }

    fn freq(&self, name: &str) -> DeviceBuffer {
        let wide: Vec<f64> = read_f32(&self.inputs.join(name))
            .iter()
            .map(|value| *value as f64)
            .collect();
        match self.cuda.alloc_from_f64(&wide) {
            Ok(buffer) => buffer,
            Err(error) => panic!("upload {error}"),
        }
    }

    fn up(&self, values: &[f32]) -> DeviceBuffer {
        match self.cuda.alloc_from(values) {
            Ok(buffer) => buffer,
            Err(error) => panic!("upload {error}"),
        }
    }

    fn up_u16(&self, values: &[u16], dtype: DType) -> DeviceBuffer {
        let buffer = alloc_typed(self.cuda, dtype, values.len());
        buffer.upload_u16(self.cuda, values).expect("upload u16");
        buffer
    }

    fn up_i8(&self, values: &[i8]) -> DeviceBuffer {
        let buffer = alloc_typed(self.cuda, DType::I8, values.len());
        buffer.upload_i8(self.cuda, values).expect("upload i8");
        buffer
    }

    fn up_u8(&self, values: &[u8]) -> DeviceBuffer {
        let buffer = alloc_typed(self.cuda, DType::U8, values.len());
        buffer.upload_u8(self.cuda, values).expect("upload u8");
        buffer
    }

    fn up_i32(&self, values: &[i32]) -> DeviceBuffer {
        let buffer = alloc_typed(self.cuda, DType::I32, values.len());
        buffer.upload_i32(self.cuda, values).expect("upload i32");
        buffer
    }

    fn alloc(&self, dtype: DType, len: usize) -> DeviceBuffer {
        alloc_typed(self.cuda, dtype, len.max(1))
    }

    fn add(
        &mut self,
        op: &'static str,
        case: &'static str,
        inner: usize,
        launch: impl FnMut() -> Result<(), CudaError>,
    ) {
        let ns = best_of(self.cuda, inner, launch);
        self.rows.push(Row { op, case, ns });
    }
}

fn read_bytes(path: &Path) -> Vec<u8> {
    fs::read(path).unwrap_or_else(|error| panic!("failed to read {}: {error}", path.display()))
}

fn alloc_typed(cuda: &Cuda, dtype: DType, len: usize) -> DeviceBuffer {
    cuda.alloc_typed(dtype, len)
        .unwrap_or_else(|error| panic!("alloc {error}"))
}

fn best_of(cuda: &Cuda, inner: usize, mut launch: impl FnMut() -> Result<(), CudaError>) -> u64 {
    // Warm up once so lazy allocation inside a kernel path is not timed.
    launch().expect("warmup launch");
    cuda.synchronize().expect("warmup sync");
    let mut best = u64::MAX;
    for _ in 0..ROUNDS {
        let start = Instant::now();
        for _ in 0..inner {
            launch().expect("kernel launch");
        }
        cuda.synchronize().expect("stream sync");
        let per = start.elapsed().as_nanos() as u64 / inner as u64;
        best = best.min(per);
    }
    best
}

fn read_baseline(path: &Path) -> HashMap<(String, String), u64> {
    let Ok(text) = fs::read_to_string(path) else {
        return HashMap::new();
    };
    text.lines()
        .filter_map(|line| {
            let mut parts = line.split('\t');
            let op = parts.next()?;
            let case = parts.next()?;
            let ns = parts.next()?.parse().ok()?;
            Some(((op.to_owned(), case.to_owned()), ns))
        })
        .collect()
}

fn main() {
    let root = Path::new(env!("CARGO_MANIFEST_DIR")).join("fixtures");
    if !root.is_dir() {
        println!("skipping CUDA bench: no fixtures at {}", root.display());
        return;
    }
    let inputs = root.join("bench_inputs");
    if !inputs.is_dir() {
        println!("skipping CUDA bench: no inputs at {}", inputs.display());
        return;
    }
    let baseline = read_baseline(&root.join("bench.txt"));
    let cuda = match Cuda::new() {
        Ok(cuda) => cuda,
        Err(error) if error.is_unavailable() => {
            println!("skipping CUDA bench: {error}");
            return;
        }
        Err(error) => panic!("CUDA device exists but initialization failed: {error}"),
    };
    let mut b = Builder {
        cuda: &cuda,
        inputs: inputs.clone(),
        rows: Vec::new(),
    };

    // Phase 1
    {
        let n = 2048;
        let x = b.f32("rmsnorm_n2048_x.bin");
        let w = b.f32("rmsnorm_n2048_w.bin");
        let xd = b.up(&x);
        let wd = b.up(&w);
        let mut out = b.alloc(DType::F32, n);
        b.add("rmsnorm", "n2048", 500, || {
            rmsnorm(&cuda, &mut out, &xd, &wd, 1e-5)
        });
    }
    {
        let dst = b.f32("add_vectors_n1048576_dst.bin");
        let src = b.f32("add_vectors_n1048576_src.bin");
        let mut dd = b.up(&dst);
        let sd = b.up(&src);
        b.add("add_vectors", "n1048576", 50, || {
            add_vectors(&cuda, &mut dd, &sd)
        });
    }
    {
        let data = b.f32("round_bf16_n1048576_data.bin");
        let mut dd = b.up(&data);
        b.add("round_bf16", "n1048576", 50, || round_bf16(&cuda, &mut dd));
    }

    // Fused RMSNorm + matvec
    {
        let (rows, cols) = (2048, 2048);
        let x = b.f32("fused_bf16_x.bin");
        let nw = b.f32("fused_bf16_norm.bin");
        let wb = read_u16(&inputs.join("fused_bf16_w.bin"));
        let wf = b.f32("fused_f32_w.bin");
        let (xd, nwd) = (b.up(&x), b.up(&nw));
        let wbd = b.up_u16(&wb, DType::BF16);
        let wfd = b.up(&wf);
        let mut out_b = b.alloc(DType::F32, rows);
        b.add("fused_rmsnorm_matvec", "bf16_2048x2048", 20, || {
            fused_rmsnorm_matvec_bf16(&cuda, &mut out_b, &wbd, &xd, &nwd, 1e-5, rows, cols)
        });
        let mut out_f = b.alloc(DType::F32, rows);
        b.add("fused_rmsnorm_matvec", "f32_2048x2048", 20, || {
            fused_rmsnorm_matvec_f32(&cuda, &mut out_f, &wfd, &xd, &nwd, 1e-5, rows, cols)
        });
    }

    // Single-vector quantized matvec
    {
        let (rows, cols) = (2048, 2048);
        let bpr = cols / 32;
        let x = b.f32("quant_matvec_x.bin");
        let xd = b.up(&x);
        let q8 = read_i8(&inputs.join("quant_matvec_q8_q.bin"));
        let q8s = b.f32("quant_matvec_q8_scales.bin");
        let q8d = b.up_i8(&q8);
        let q8sd = b.up(&q8s);
        let mut y = b.alloc(DType::F32, rows);
        b.add("quant_matvec_q8", "2048x2048", 100, || {
            quant_matvec_int8_blocks(&cuda, &q8d, &q8sd, &xd, &mut y, rows, bpr, cols)
        });
        let mut xq = b.alloc(DType::I8, bpr * 32);
        let mut xs = b.alloc(DType::F32, bpr);
        quant_decode_quantize_x(&cuda, &mut xq, &mut xs, &xd, cols, bpr).expect("quantize x");
        b.add("quant_decode_dp4a", "2048x2048", 100, || {
            quant_decode_dp4a(&cuda, &q8d, &q8sd, &xq, &xs, &mut y, rows, bpr, cols)
        });
        let q4 = read_bytes(&inputs.join("quant_matvec_q4_q.bin"));
        let q4s = read_u16(&inputs.join("quant_matvec_q4_scales.bin"));
        let q4d = b.up_u8(&q4);
        let q4sd = b.up_u16(&q4s, DType::F16);
        let mut y4 = b.alloc(DType::F32, rows);
        b.add("quant_matvec_q4", "2048x2048", 100, || {
            quant_matvec_q4(&cuda, &q4d, &q4sd, &xd, &mut y4, rows, bpr, cols)
        });
        let k4 = read_bytes(&inputs.join("quant_matvec_k4_q.bin"));
        let k4s = read_u16(&inputs.join("quant_matvec_k4_super.bin"));
        let k4sub = read_bytes(&inputs.join("quant_matvec_k4_sub.bin"));
        let k4d = b.up_u8(&k4);
        let k4sd = b.up_u16(&k4s, DType::F16);
        let k4subd = b.up_u8(&k4sub);
        let mut yk = b.alloc(DType::F32, rows);
        b.add("quant_matvec_k4", "2048x2048", 100, || {
            quant_matvec_k4(&cuda, &k4d, &k4sd, &k4subd, &xd, &mut yk, rows, bpr, cols)
        });
    }

    // Batched quantized matvec
    {
        let (rows, n, cols) = (2048, 64, 2048);
        let bpr = cols / 32;
        let x = b.f32("quant_batch_x.bin");
        let xd = b.up(&x);
        let q8 = read_i8(&inputs.join("quant_batch_cached_q.bin"));
        let sc = b.f32("quant_batch_cached_scales.bin");
        let qd = b.up_i8(&q8);
        let sd = b.up(&sc);
        let mut y = b.alloc(DType::F32, n * rows);
        let mut xq = b.alloc(DType::I8, n * cols);
        let mut xsc = b.alloc(DType::F32, n * bpr);
        let mut xq2 = b.alloc(DType::I8, n * cols);
        let mut xsc2 = b.alloc(DType::F32, n * bpr);
        b.add("quant_batch_cached", "f32", 10, || {
            quant_matvec_cached_batch(&cuda, &qd, &sd, &xd, &mut y, rows, n, cols, bpr)
        });
        b.add("quant_batch_cached", "dp4a", 10, || {
            quant_matvec_cached_batch_dp4a(
                &cuda, &qd, &sd, &xd, &mut xq, &mut xsc, &mut y, rows, n, cols, bpr,
            )
        });
        if quant_batch_mma_supported(&cuda) {
            b.add("quant_batch_cached", "mma", 10, || {
                quant_matvec_cached_batch_mma(
                    &cuda, &qd, &sd, &xd, &mut xq, &mut xsc, &mut y, rows, n, cols, bpr,
                )
            });
            b.add("quant_batch_cached", "mma_hilo", 10, || {
                quant_matvec_cached_batch_mma_hilo(
                    &cuda, &qd, &sd, &xd, &mut xq, &mut xsc, &mut xq2, &mut xsc2, &mut y, rows, n,
                    cols, bpr,
                )
            });
        }
        let q4 = read_bytes(&inputs.join("quant_batch_q4_q.bin"));
        let q4s = read_u16(&inputs.join("quant_batch_q4_scales.bin"));
        let q4d = b.up_u8(&q4);
        let q4sd = b.up_u16(&q4s, DType::F16);
        let mut y4 = b.alloc(DType::F32, n * rows);
        b.add("quant_batch_q4", "f32", 10, || {
            quant_matvec_q4_batch(&cuda, &q4d, &q4sd, &xd, &mut y4, rows, n, cols, bpr)
        });
        b.add("quant_batch_q4", "dp4a", 10, || {
            quant_matvec_q4_batch_dp4a(
                &cuda, &q4d, &q4sd, &xd, &mut xq, &mut xsc, &mut y4, rows, n, cols, bpr,
            )
        });
        let k4 = read_bytes(&inputs.join("quant_batch_k4_q.bin"));
        let k4s = read_u16(&inputs.join("quant_batch_k4_super.bin"));
        let k4sub = read_bytes(&inputs.join("quant_batch_k4_sub.bin"));
        let k4d = b.up_u8(&k4);
        let k4sd = b.up_u16(&k4s, DType::F16);
        let k4subd = b.up_u8(&k4sub);
        let mut yk = b.alloc(DType::F32, n * rows);
        b.add("quant_batch_k4", "f32", 10, || {
            quant_matvec_k4_batch(
                &cuda, &k4d, &k4sd, &k4subd, &xd, &mut yk, rows, n, cols, bpr,
            )
        });
        b.add("quant_batch_k4", "dp4a", 10, || {
            quant_matvec_k4_batch_dp4a(
                &cuda, &k4d, &k4sd, &k4subd, &xd, &mut xq, &mut xsc, &mut yk, rows, n, cols, bpr,
            )
        });
    }

    // Dequantization
    {
        let (rows, cols) = (512, 2048);
        let bpr = cols / 32;
        let q4 = read_bytes(&inputs.join("dequant_q4_q.bin"));
        let q4s = read_u16(&inputs.join("dequant_q4_scales.bin"));
        let q4d = b.up_u8(&q4);
        let q4sd = b.up_u16(&q4s, DType::F16);
        let mut out = b.alloc(DType::F16, rows * cols);
        b.add("dequant_q4", "512x2048", 200, || {
            dequantize_q4_to_f16(&cuda, &q4d, &q4sd, &mut out, rows, bpr, cols)
        });
        let k4 = read_bytes(&inputs.join("dequant_k4_q.bin"));
        let k4s = read_u16(&inputs.join("dequant_k4_super.bin"));
        let k4sub = read_bytes(&inputs.join("dequant_k4_sub.bin"));
        let k4d = b.up_u8(&k4);
        let k4sd = b.up_u16(&k4s, DType::F16);
        let k4subd = b.up_u8(&k4sub);
        let mut out2 = b.alloc(DType::F16, rows * cols);
        b.add("dequant_k4", "512x2048", 200, || {
            dequantize_k4_to_f16(&cuda, &k4d, &k4sd, &k4subd, &mut out2, rows, bpr, cols)
        });
    }

    // Normalisation
    {
        let (head, heads) = (64, 16);
        let x = b.f32("rmsnorm_batched_x.bin");
        let w = b.f32("rmsnorm_batched_w.bin");
        let xd = b.up(&x);
        let wd = b.up(&w);
        let mut out = b.alloc(DType::F32, head * heads);
        b.add("rmsnorm_batched", "hd64_h16", 500, || {
            rmsnorm_batched(&cuda, &mut out, &xd, &wd, 1e-5, head, heads)
        });
    }
    {
        let n = 2048;
        let x = b.f32("rmsnorm_residual_x.bin");
        let w = b.f32("rmsnorm_residual_w.bin");
        let xd = b.up(&x);
        let wd = b.up(&w);
        let mut out = b.alloc(DType::F32, n);
        b.add("rmsnorm_residual", "n2048", 500, || {
            rmsnorm_residual(&cuda, &mut out, &xd, &wd, 1e-5)
        });
    }
    {
        let (head, nq, nk) = (64, 8, 8);
        let xq = b.f32("rmsnorm_pair_xq.bin");
        let wq = b.f32("rmsnorm_pair_wq.bin");
        let xk = b.f32("rmsnorm_pair_xk.bin");
        let wk = b.f32("rmsnorm_pair_wk.bin");
        let (xqd, wqd, xkd, wkd) = (b.up(&xq), b.up(&wq), b.up(&xk), b.up(&wk));
        let mut oq = b.alloc(DType::F32, head * nq);
        let mut ok = b.alloc(DType::F32, head * nk);
        b.add("rmsnorm_pair", "hd64_q8_k8", 500, || {
            rmsnorm_batched_pair(
                &cuda, &mut oq, &xqd, &wqd, &mut ok, &xkd, &wkd, 1e-5, head, nq, nk,
            )
        });
    }
    {
        let n = 2048;
        let y = b.f32("rmsnorm_gated_y.bin");
        let z = b.f32("rmsnorm_gated_z.bin");
        let w = b.f32("rmsnorm_gated_w.bin");
        let (yd, zd, wd) = (b.up(&y), b.up(&z), b.up(&w));
        let mut out = b.alloc(DType::F32, n);
        b.add("rmsnorm_gated", "n2048", 500, || {
            rmsnorm_gated(&cuda, &mut out, &yd, &zd, &wd, 1e-5, true)
        });
    }

    // Elementwise
    {
        let data = b.f32("elementwise_data.bin");
        let mut d = b.up(&data);
        b.add("scale_round_bf16", "n65536", 200, || {
            scale_round_bf16(&cuda, &mut d, 0.5)
        });
    }
    {
        let data = b.f32("silu_inplace_data.bin");
        let mut d = b.up(&data);
        b.add("silu_inplace", "n65536", 200, || {
            silu_f32_in_place(&cuda, &mut d)
        });
    }
    {
        let n = 65536;
        let gate = b.f32("silu_mul_gate.bin");
        let up = b.f32("silu_mul_up.bin");
        let (gd, ud) = (b.up(&gate), b.up(&up));
        let mut out = b.alloc(DType::F32, n);
        b.add("silu_mul", "n65536", 200, || {
            silu_mul(&cuda, &mut out, &gd, &ud)
        });
        let mut out2 = b.alloc(DType::F32, n);
        b.add("gelu_mul", "n65536", 200, || {
            gelu_mul(&cuda, &mut out2, &gd, &ud)
        });
    }
    {
        let data = b.f32("scale_inplace_data.bin");
        let src = b.f32("scale_add_src.bin");
        let mut d = b.up(&data);
        let sd = b.up(&src);
        b.add("scale_inplace", "n65536", 200, || {
            scale_f32_in_place(&cuda, &mut d, 0.5)
        });
        let mut d2 = b.up(&data);
        b.add("scale_add", "n65536", 200, || {
            scale_add(&cuda, &mut d2, &sd, 0.5)
        });
    }
    {
        let (rows, q_dim, n_head, head_dim) = (64, 512, 8, 64);
        let attn = b.f32("attn_gate_attn.bin");
        let gate = b.f32("attn_gate_gate.bin");
        let mut ad = b.up(&attn);
        let gd = b.up(&gate);
        b.add("attn_gate_scale", "rows64_qdim512", 200, || {
            attn_gate_scale(&cuda, &mut ad, &gd, rows, q_dim, n_head, head_dim, false)
        });
    }
    {
        let (d0, d1, d2) = (64, 64, 64);
        let src = b.f32("transpose_src.bin");
        let sd = b.up(&src);
        let mut out = b.alloc(DType::F32, d0 * d1 * d2);
        b.add("transpose3d", "64x64x64", 200, || {
            transpose_3d(&cuda, &mut out, &sd, d0, d1, d2)
        });
    }
    {
        let n = 65536;
        let data = b.f32("convert_data.bin");
        let d = b.up(&data);
        let mut f16 = b.alloc(DType::F16, n);
        let mut bf16 = b.alloc(DType::BF16, n);
        b.add("convert_f16", "n65536", 200, || {
            convert_f32_to_f16(&cuda, &mut f16, &d)
        });
        b.add("convert_bf16", "n65536", 200, || {
            convert_f32_to_bf16(&cuda, &mut bf16, &d)
        });
    }

    // Softmax, softcap, argmax
    {
        let (rows, cols) = (1, 32768);
        let data = b.f32("softmax_data.bin");
        let mut d = b.up(&data);
        b.add("softmax", "1x32768", 200, || {
            softmax_rows(&cuda, &mut d, rows, cols)
        });
    }
    {
        let data = b.f32("logit_softcap_data.bin");
        let mut d = b.up(&data);
        b.add("logit_softcap", "n32768", 200, || {
            logit_softcap(&cuda, &mut d, 30.0)
        });
    }
    {
        let data = b.f32("argmax_data.bin");
        let d = b.up(&data);
        let mut idx = b.alloc(DType::I32, 1);
        b.add("argmax", "n32768", 200, || {
            mantle_cuda::argmax_into(&cuda, &d, &mut idx)
        });
    }

    // RoPE and KV stores
    {
        let (head, heads) = (64, 8);
        let x = b.f32("rope_inplace_x.bin");
        let fd = b.freq("rope_inplace_freq.bin");
        let mut xd = b.up(&x);
        b.add("rope_inplace", "h8_d64", 500, || {
            apply_rope_inplace(&cuda, &mut xd, &fd, 12, 1.0, head, head / 2, heads)
        });
    }
    {
        let (head, nq, nk) = (64, 8, 8);
        let q = b.f32("rope_pair_q.bin");
        let k = b.f32("rope_pair_k.bin");
        let fd = b.freq("rope_pair_freq.bin");
        let mut qd = b.up(&q);
        let mut kd = b.up(&k);
        b.add("rope_pair", "q8_k8_d64", 500, || {
            apply_rope_pair(
                &cuda,
                &mut qd,
                &mut kd,
                &fd,
                12,
                1.0,
                head,
                head / 2,
                nq,
                nk,
            )
        });
    }
    {
        let (head, heads, n_rows) = (64, 8, 8);
        let x = b.f32("rope_rows_x.bin");
        let fd = b.freq("rope_rows_freq.bin");
        let mut xd = b.up(&x);
        b.add("rope_rows", "h8_d64_r8", 200, || {
            apply_rope_rows(&cuda, &mut xd, &fd, 7, 1.0, head, head / 2, heads, n_rows)
        });
    }
    {
        let kv = 512;
        let src = b.f32("kv_store_f16_src.bin");
        let cache = read_u16(&inputs.join("kv_store_f16_cache.bin"));
        let sd = b.up(&src);
        let mut cd = b.up_u16(&cache, DType::F16);
        b.add("kv_store_f16", "d512", 2000, || {
            store_kv_f16_row(&cuda, &mut cd, &sd, 3, kv)
        });
    }
    {
        let kv = 512;
        let bpr = kv / 32;
        let src = b.f32("kv_store_q8_src.bin");
        let q = read_i8(&inputs.join("kv_store_q8_q.bin"));
        let scales = b.f32("kv_store_q8_scales.bin");
        let sd = b.up(&src);
        let mut qd = b.up_i8(&q);
        let mut scd = b.up(&scales);
        b.add("kv_store_q8", "d512", 500, || {
            store_kv_q8_row_broadcast(&cuda, &mut qd, &mut scd, &sd, 3, kv, bpr)
        });
    }
    {
        let kv = 512;
        let ks = b.f32("kv_pairs_f16_ks.bin");
        let vs = b.f32("kv_pairs_f16_vs.bin");
        let kc = read_u16(&inputs.join("kv_pairs_f16_kc.bin"));
        let vc = read_u16(&inputs.join("kv_pairs_f16_vc.bin"));
        let ksd = b.up(&ks);
        let vsd = b.up(&vs);
        let mut kcd = b.up_u16(&kc, DType::F16);
        let mut vcd = b.up_u16(&vc, DType::F16);
        b.add("kv_pairs_f16", "d512", 1000, || {
            store_kv_pairs_f16(&cuda, &mut kcd, &mut vcd, &ksd, &vsd, 3, kv)
        });
    }
    {
        let kv = 512;
        let bpr = kv / 32;
        let ks = b.f32("kv_pairs_q8_ks.bin");
        let vs = b.f32("kv_pairs_q8_vs.bin");
        let kq = read_i8(&inputs.join("kv_pairs_q8_kq.bin"));
        let vq = read_i8(&inputs.join("kv_pairs_q8_vq.bin"));
        let ksc = b.f32("kv_pairs_q8_ksc.bin");
        let vsc = b.f32("kv_pairs_q8_vsc.bin");
        let ksd = b.up(&ks);
        let vsd = b.up(&vs);
        let mut kqd = b.up_i8(&kq);
        let mut vqd = b.up_i8(&vq);
        let mut kscd = b.up(&ksc);
        let mut vscd = b.up(&vsc);
        b.add("kv_pairs_q8", "d512", 500, || {
            store_kv_pairs_q8_row_broadcast(
                &cuda, &mut kqd, &mut kscd, &mut vqd, &mut vscd, &ksd, &vsd, 3, kv, bpr,
            )
        });
    }

    // Attention
    {
        let (head_dim, n_head, kv_heads, pos, cache_len) = (128, 16, 16, 255, 256);
        let kv = kv_heads * head_dim;
        let q_dim = n_head * head_dim;
        let scale = 1.0 / (head_dim as f32).sqrt();
        let q = b.f32("attn_inner_f16_q.bin");
        let ck = read_u16(&inputs.join("attn_inner_f16_ck.bin"));
        let cv = read_u16(&inputs.join("attn_inner_f16_cv.bin"));
        let qd = b.up(&q);
        let ckd = b.up_u16(&ck, DType::F16);
        let cvd = b.up_u16(&cv, DType::F16);
        let mut od = b.alloc(DType::F32, q_dim);
        let mut splits = AttentionSplits::new(&cuda, q_dim, n_head).expect("splits");
        b.add("attention_inner_f16", "hd128_pos255", 50, || {
            attention_inner_f16_cache(
                &cuda,
                &qd,
                &ckd,
                &cvd,
                &mut od,
                &mut splits,
                pos,
                0,
                kv,
                head_dim,
                n_head,
                kv_heads,
                cache_len,
                // `pos < cache_len`, so the scan never wraps.
                false,
                scale,
                0.0,
            )
        });
    }
    {
        let (head_dim, n_head, kv_heads, pos, cache_len) = (128, 16, 16, 255, 256);
        let kv = kv_heads * head_dim;
        let q_dim = n_head * head_dim;
        let bpr = kv / 32;
        let scale = 1.0 / (head_dim as f32).sqrt();
        let q = b.f32("attn_inner_mixed_q.bin");
        let ck = read_u16(&inputs.join("attn_inner_mixed_ck.bin"));
        let cv = read_u16(&inputs.join("attn_inner_mixed_cv.bin"));
        let kq = read_i8(&inputs.join("attn_inner_mixed_kq.bin"));
        let vq = read_i8(&inputs.join("attn_inner_mixed_vq.bin"));
        let ksc = b.f32("attn_inner_mixed_ksc.bin");
        let vsc = b.f32("attn_inner_mixed_vsc.bin");
        let qd = b.up(&q);
        let ckd = b.up_u16(&ck, DType::F16);
        let cvd = b.up_u16(&cv, DType::F16);
        let kqd = b.up_i8(&kq);
        let vqd = b.up_i8(&vq);
        let kscd = b.up(&ksc);
        let vscd = b.up(&vsc);
        let mut od = b.alloc(DType::F32, q_dim);
        let mut splits = AttentionSplits::new(&cuda, q_dim, n_head).expect("splits");
        b.add("attention_inner_mixed", "hd128_q8", 50, || {
            attention_inner_mixed_cache(
                &cuda,
                &qd,
                &mut od,
                &mut splits,
                Some(&ckd),
                Some(&cvd),
                Some(&kqd),
                Some(&vqd),
                Some(&kscd),
                Some(&vscd),
                true,
                true,
                pos,
                0,
                kv,
                head_dim,
                n_head,
                kv_heads,
                cache_len,
                bpr,
                false,
                scale,
                0.0,
            )
        });
    }
    {
        let (head_dim, n_head, kv_heads, tokens, start_pos, cache_len) = (64, 8, 8, 8, 0, 64);
        let kv = kv_heads * head_dim;
        let q_dim = n_head * head_dim;
        let scale = 1.0 / (head_dim as f32).sqrt();
        let q = b.f32("attn_batch_q.bin");
        let ck = read_u16(&inputs.join("attn_batch_ck.bin"));
        let cv = read_u16(&inputs.join("attn_batch_cv.bin"));
        let qd = b.up(&q);
        let ckd = b.up_u16(&ck, DType::F16);
        let cvd = b.up_u16(&cv, DType::F16);
        let mut od = b.alloc(DType::F32, tokens * q_dim);
        b.add("attention_inner_f16_batch", "hd64_t8", 100, || {
            attention_inner_f16_cache_batch(
                &cuda, &qd, &ckd, &cvd, &mut od, tokens, start_pos, kv, head_dim, n_head, kv_heads,
                cache_len, scale, 0.0, 0, false,
            )
        });
    }
    {
        let (head_dim, n_head, kv_heads, n, start_pos, cache_len) = (64, 8, 8, 64, 0, 128);
        if attention_prefill_f16_supported(&cuda, head_dim, n_head, kv_heads).unwrap_or(false) {
            let kv = kv_heads * head_dim;
            let q_dim = n_head * head_dim;
            let scale = 1.0 / (head_dim as f32).sqrt();
            let q = b.f32("attn_prefill_q.bin");
            let k = b.f32("attn_prefill_k.bin");
            let v = b.f32("attn_prefill_v.bin");
            let ck = read_u16(&inputs.join("attn_prefill_ck.bin"));
            let cv = read_u16(&inputs.join("attn_prefill_cv.bin"));
            let qd = b.up(&q);
            let kd = b.up(&k);
            let vd = b.up(&v);
            let ckd = b.up_u16(&ck, DType::F16);
            let cvd = b.up_u16(&cv, DType::F16);
            let mut od = b.alloc(DType::F32, n * q_dim);
            b.add("attention_prefill", "hd64_n64", 100, || {
                attention_prefill_f16(
                    &cuda,
                    &qd,
                    Some(&kd),
                    Some(&vd),
                    &ckd,
                    &cvd,
                    &mut od,
                    n,
                    start_pos,
                    kv,
                    head_dim,
                    n_head,
                    kv_heads,
                    cache_len,
                    scale,
                    0.0,
                    0,
                )
            });
        }
    }

    // Recurrent / SSM / DeltaNet / MoE
    {
        let (embd, klen) = (2048, 4);
        let proj = b.f32("shortconv_proj.bin");
        let conv_w = b.f32("shortconv_conv_w.bin");
        let state = b.f32("shortconv_state.bin");
        let pd = b.up(&proj);
        let wd = b.up(&conv_w);
        let mut sd = b.up(&state);
        let mut od = b.alloc(DType::F32, embd);
        b.add("shortconv", "e2048_k4", 500, || {
            shortconv_depthwise(&cuda, &pd, &wd, &mut sd, &mut od, embd, klen)
        });
    }
    {
        let (n, embd, klen) = (8, 2048, 4);
        let proj = b.f32("shortconv_batch_proj.bin");
        let conv_w = b.f32("shortconv_batch_conv_w.bin");
        let state = b.f32("shortconv_batch_state.bin");
        let pd = b.up(&proj);
        let wd = b.up(&conv_w);
        let sd = b.up(&state);
        let mut od = b.alloc(DType::F32, n * embd);
        let mut bx = b.alloc(DType::F32, n * embd);
        b.add("shortconv_batch", "n8_e2048_k4", 100, || {
            shortconv_depthwise_batch(&cuda, &pd, &wd, &sd, &mut od, Some(&mut bx), n, embd, klen)
        });
    }
    {
        let (n, embd, klen) = (8, 2048, 4);
        let state = b.f32("shortconv_rotate_state.bin");
        let bx = b.f32("shortconv_rotate_bx.bin");
        let sd = b.up(&state);
        let bxd = b.up(&bx);
        let mut od = b.alloc(DType::F32, embd * (klen - 1));
        b.add("shortconv_rotate", "n8_e2048_k4", 200, || {
            shortconv_state_rotate(&cuda, &sd, &bxd, &mut od, n, embd, klen)
        });
    }
    {
        let (channels, klen) = (2048, 4);
        let input = b.f32("mamba_conv_in.bin");
        let conv_w = b.f32("mamba_conv_w.bin");
        let bias = b.f32("mamba_conv_bias.bin");
        let state = b.f32("mamba_conv_state.bin");
        let id = b.up(&input);
        let wd = b.up(&conv_w);
        let bd = b.up(&bias);
        let mut sd = b.up(&state);
        let mut od = b.alloc(DType::F32, channels);
        b.add("mamba_conv", "c2048_k4", 500, || {
            mamba_depthwise_conv(&cuda, &id, &wd, Some(&bd), &mut sd, &mut od, channels, klen)
        });
    }
    {
        let (hc, hd, ds, gs) = (32, 64, 16, 1);
        let x = b.f32("mamba_ssm_x.bin");
        let dt = b.f32("mamba_ssm_dt.bin");
        let bb = b.f32("mamba_ssm_b.bin");
        let cc = b.f32("mamba_ssm_c.bin");
        let al = b.f32("mamba_ssm_a.bin");
        let dv = b.f32("mamba_ssm_d.bin");
        let state = b.f32("mamba_ssm_state.bin");
        let (xd, dtd, bd, cd, ad, dd) = (
            b.up(&x),
            b.up(&dt),
            b.up(&bb),
            b.up(&cc),
            b.up(&al),
            b.up(&dv),
        );
        let mut sd = b.up(&state);
        let mut od = b.alloc(DType::F32, hc * hd);
        b.add("mamba_ssm", "hc32_hd64_ds16", 200, || {
            mamba_ssm_scan(
                &cuda, &xd, &dtd, &bd, &cd, &ad, &dd, &mut sd, &mut od, hc, hd, ds, gs,
            )
        });
    }
    {
        let dt = b.f32("mamba_dt_dt.bin");
        let bias = b.f32("mamba_dt_bias.bin");
        let mut dtd = b.up(&dt);
        let bd = b.up(&bias);
        b.add("mamba_dt", "n2048", 500, || {
            mamba_dt_softplus_clamp(&cuda, &mut dtd, &bd, 0.0, 1e30, 0.0)
        });
    }
    {
        let (head, heads) = (128, 16);
        let x = b.f32("deltanet_l2_x.bin");
        let mut xd = b.up(&x);
        b.add("deltanet_l2", "hd128_h16", 500, || {
            deltanet_l2norm(&cuda, &mut xd, 1e-5, head, heads)
        });
    }
    {
        let (hkd, hvd, nvh, nkh, gs) = (64, 64, 8, 8, 1);
        let state = b.f32("deltanet_rec_state.bin");
        let q = b.f32("deltanet_rec_q.bin");
        let k = b.f32("deltanet_rec_k.bin");
        let v = b.f32("deltanet_rec_v.bin");
        let al = b.f32("deltanet_rec_a.bin");
        let da = b.f32("deltanet_rec_da.bin");
        let db = b.f32("deltanet_rec_db.bin");
        let dtb = b.f32("deltanet_rec_dtb.bin");
        let mut sd = b.up(&state);
        let (qd, kd, vd) = (b.up(&q), b.up(&k), b.up(&v));
        let (ad, dad, dbd, dtbd) = (b.up(&al), b.up(&da), b.up(&db), b.up(&dtb));
        let mut od = b.alloc(DType::F32, nvh * hvd);
        b.add("deltanet_rec", "hk64_hv64_nv8", 200, || {
            deltanet_recurrent(
                &cuda, &mut sd, &qd, &kd, &vd, &ad, &dad, &dbd, &dtbd, &mut od, 0.5, hkd, hvd, nvh,
                nkh, gs,
            )
        });
    }
    {
        let (experts, k) = (256, 8);
        let raw = b.f32("moe_router_raw.bin");
        let bias = b.f32("moe_router_bias.bin");
        let mut rd = b.up(&raw);
        let bd = b.up(&bias);
        let mut idx = b.alloc(DType::I32, k);
        let mut wd = b.alloc(DType::F32, k);
        b.add("moe_router", "e256_k8", 2000, || {
            moe_router(
                &cuda,
                &mut rd,
                Some(&bd),
                experts,
                k,
                1.0,
                mantle_cuda::MOE_ROUTER_FAST_SIGMOID,
                experts,
                &mut idx,
                &mut wd,
            )
        });
    }
    {
        let n = 2048;
        let accum = b.f32("moe_accumulate_accum.bin");
        let src = b.f32("moe_accumulate_src.bin");
        let mut ad = b.up(&accum);
        let sd = b.up(&src);
        b.add("moe_accumulate", "n2048", 1000, || {
            moe_accumulate(&cuda, &mut ad, &sd, 0.5, n)
        });
    }

    // Vision
    {
        let (n, heads, head_dim) = (256, 8, 64);
        let x = b.f32("vision_rope_x.bin");
        let cos = b.f32("vision_rope_cos.bin");
        let sin = b.f32("vision_rope_sin.bin");
        let mut xd = b.up(&x);
        let cd = b.up(&cos);
        let sd = b.up(&sin);
        b.add("vision_rope", "n256_h8_d64", 200, || {
            vision_rope(&cuda, &mut xd, &cd, &sd, n, heads, head_dim)
        });
    }
    {
        let (n, heads, kv_heads, head_dim) = (256, 8, 8, 64);
        let scale = 1.0 / (head_dim as f32).sqrt();
        let q = b.f32("vision_attn_q.bin");
        let k = b.f32("vision_attn_k.bin");
        let v = b.f32("vision_attn_v.bin");
        let start = read_i32(&inputs.join("vision_attn_start.bin"));
        let len = read_i32(&inputs.join("vision_attn_len.bin"));
        let (qd, kd, vd) = (b.up(&q), b.up(&k), b.up(&v));
        let std = b.up_i32(&start);
        let lnd = b.up_i32(&len);
        let mut od = b.alloc(DType::F32, n * heads * head_dim);
        b.add("vision_attn", "n256_h8_d64", 100, || {
            vision_attn_segments(
                &cuda, &qd, &kd, &vd, &mut od, &std, &lnd, 1, n, heads, kv_heads, head_dim, scale,
            )
        });
    }
    {
        let (height, width, channels, k_size, merge) = (16, 16, 64, 3, 1);
        let n = height * width;
        let input = b.f32("vision_conv_in.bin");
        let conv_w = b.f32("vision_conv_w.bin");
        let start = read_i32(&inputs.join("vision_conv_start.bin"));
        let h = read_i32(&inputs.join("vision_conv_h.bin"));
        let w = read_i32(&inputs.join("vision_conv_wd.bin"));
        let id = b.up(&input);
        let wd = b.up(&conv_w);
        let std = b.up_i32(&start);
        let hd = b.up_i32(&h);
        let wdd = b.up_i32(&w);
        let mut od = b.alloc(DType::F32, n * channels);
        b.add("vision_conv", "h16_w16_c64_k3", 100, || {
            vision_conv2d_gated(
                &cuda, &id, &wd, &mut od, &std, &hd, &wdd, 1, n, n, channels, k_size, merge,
            )
        });
    }
    {
        let (rows, cols) = (256, 512);
        let x = b.f32("layernorm_x.bin");
        let w = b.f32("layernorm_w.bin");
        let bias = b.f32("layernorm_bias.bin");
        let xd = b.up(&x);
        let wd = b.up(&w);
        let bd = b.up(&bias);
        let mut od = b.alloc(DType::F32, rows * cols);
        b.add("layernorm_rows", "r256_c512", 200, || {
            layer_norm_rows(&cuda, &mut od, &xd, &wd, Some(&bd), 1e-5, rows, cols)
        });
        let mut gd = b.up(&x);
        b.add("gelu_exact", "r256_c512", 200, || {
            gelu_exact_bias(&cuda, &mut gd, Some(&bd), rows, cols)
        });
        let mut ad = b.up(&x);
        b.add("add_bias_rows", "r256_c512", 200, || {
            add_bias_rows(&cuda, &mut ad, &bd, rows, cols)
        });
    }

    println!(
        "{:<24} {:>22} {:>12} {:>12} {:>8}",
        "op", "case", "rust_ns", "go_ns", "rust/go"
    );
    for row in &b.rows {
        let go = baseline
            .get(&(row.op.to_owned(), row.case.to_owned()))
            .copied();
        let (go_text, ratio) = match go {
            Some(go) if go > 0 => (go.to_string(), format!("{:.2}x", row.ns as f64 / go as f64)),
            _ => ("-".to_owned(), "-".to_owned()),
        };
        println!(
            "{:<24} {:>22} {:>12} {:>12} {:>8}",
            row.op, row.case, row.ns, go_text, ratio
        );
    }
}
