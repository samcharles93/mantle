//! GPU device tests for Nemotron-Labs-Sigma (`DeviceSigma`) and its CUDA
//! kernels against CPU `Sigma` and `oracle/sigma/tiny-model/tiny.mcf`.

use std::path::{Path, PathBuf};

use mantle_cuda::{
    Cuda, DeviceDenoiseNeed, DeviceError, DeviceKvType, DeviceOptions, DeviceSigma,
    SigmaBlockAttnArgs, SigmaPrefixKv, scale_rows_llama4, sigma_add_prior, sigma_block_attention,
    sigma_softmax_e, store_kv_f16_rows, store_kv_q8_rows,
};
use mantle_engine::diffusion::{
    GammaBounds, NoiseSource, SampleConfig, Sampler, Sigma, SpecConfig, SplitMix64Noise,
    TimeSchedule, acceptance, add_prior, softmax_e, transition,
};
use mantle_engine::prefill::block_guided;
use mantle_model::Llama4QueryScale;
use mcf::{
    FLAG_TENSOR_DATA_ALIGNED64, SectionType, TENSOR_INDEX_VERSION, TensorIndex, TensorIndexRecord,
    Writer, encode_tensor_index_section,
};

fn tiny_mcf() -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR")).join("../oracle/sigma/tiny-model/tiny.mcf")
}

fn max_abs_f32(got: &[f32], want: &[f32]) -> f32 {
    assert_eq!(got.len(), want.len(), "f32 length mismatch");
    got.iter()
        .zip(want)
        .map(|(a, b)| (a - b).abs())
        .fold(0.0f32, f32::max)
}

fn max_abs_f64(got: &[f64], want: &[f64]) -> f64 {
    assert_eq!(got.len(), want.len(), "f64 length mismatch");
    got.iter()
        .zip(want)
        .map(|(a, b)| (a - b).abs())
        .fold(0.0f64, f64::max)
}

fn argmax_rows(logits: &[f32], rows: usize, vocab: usize) -> Vec<i32> {
    (0..rows)
        .map(|r| {
            let row = &logits[r * vocab..(r + 1) * vocab];
            let mut best = 0usize;
            for (i, &v) in row.iter().enumerate() {
                if v > row[best] {
                    best = i;
                }
            }
            best as i32
        })
        .collect()
}

fn pseudo_vec_f32(len: usize, seed: u64) -> Vec<f32> {
    let mut state = seed;
    (0..len)
        .map(|_| {
            state = state
                .wrapping_mul(6364136223846793005)
                .wrapping_add(1442695040888963407);
            (((state >> 33) as f32) / 2147483648.0 - 0.5) * 2.0
        })
        .collect()
}

fn pseudo_vec_f64(len: usize, seed: u64) -> Vec<f64> {
    pseudo_vec_f32(len, seed)
        .into_iter()
        .map(f64::from)
        .collect()
}

/// Temp-file guard that deletes the temporary MCF on drop.
struct TempFile(PathBuf);

impl Drop for TempFile {
    fn drop(&mut self) {
        let _ = std::fs::remove_file(&self.0);
    }
}

/// Repacks `oracle/sigma/tiny-model/tiny.mcf` changing ONLY the head geometry
/// (`num_attention_heads: 4 -> 2`, `num_key_value_heads: 2 -> 1`,
/// `head_dim: 16 -> 32`) so `q_proj` (`[64,64]`) and `k_proj`/`v_proj`
/// (`[32,64]`) keep identical shapes while `head_dim = 32` enables end-to-end
/// `DeviceKvType::Q8` testing.
fn make_head_dim32_sigma_mcf(tag: &str) -> TempFile {
    let src = mcf::File::open(tiny_mcf()).expect("open tiny.mcf");
    let pid = std::process::id();
    let dst_path = std::env::temp_dir().join(format!("mantle-sigma-hd32-{tag}-{pid}.mcf"));
    let out = std::fs::File::create(&dst_path).expect("create temp mcf");
    let mut writer = Writer::new(out).expect("writer");
    writer.require_minor(4).expect("minor 4");
    writer
        .add_flags(FLAG_TENSOR_DATA_ALIGNED64)
        .expect("align64 flag");

    for sec in src.sections() {
        if matches!(
            sec.ty,
            SectionType::TENSOR_DATA | SectionType::TENSOR_INDEX | SectionType::QUANT_INFO
        ) {
            continue;
        }
        let mut payload = src.read_section(sec).expect("read section");
        if sec.ty == SectionType::HF_CONFIG_JSON {
            let text = String::from_utf8(payload).expect("utf8 config");
            let patched = text
                .replace("\"head_dim\": 16", "\"head_dim\": 32")
                .replace("\"num_attention_heads\": 4", "\"num_attention_heads\": 2")
                .replace("\"num_key_value_heads\": 2", "\"num_key_value_heads\": 1");
            assert!(
                patched.contains("\"head_dim\": 32")
                    && patched.contains("\"num_attention_heads\": 2")
                    && patched.contains("\"num_key_value_heads\": 1"),
                "failed to patch tiny.mcf config for head_dim=32"
            );
            payload = patched.into_bytes();
        }
        writer
            .write_section(sec.ty, sec.version, &payload)
            .expect("write metadata section");
    }

    let index_sec = src
        .section(SectionType::TENSOR_INDEX)
        .expect("tensor index");
    let index_bytes = src.read_section(index_sec).expect("read index");
    let src_index = TensorIndex::parse(&index_bytes).expect("parse tensor index");
    let mut td = writer
        .begin_section(SectionType::TENSOR_DATA, 1)
        .expect("begin tensor data");
    let mut new_records = Vec::with_capacity(src_index.count());
    for i in 0..src_index.count() {
        let entry = src_index.entry(i).expect("entry");
        let name = src_index.name(i).expect("name");
        let shape = src_index.shape(i).expect("shape");
        let bytes = src
            .read_range(entry.data_off, entry.data_size)
            .expect("read tensor bytes");
        td.align(64).expect("align64");
        let off = td.current_abs_offset().expect("abs offset");
        td.write_all(&bytes).expect("write tensor bytes");
        new_records.push(TensorIndexRecord {
            name: name.to_string(),
            dtype: entry.dtype,
            shape,
            shard_index: 0,
            data_off: off,
            data_size: bytes.len() as u64,
        });
    }
    td.end().expect("end tensor data");
    let index = encode_tensor_index_section(&new_records).expect("encode index");
    writer
        .write_section(SectionType::TENSOR_INDEX, TENSOR_INDEX_VERSION, &index)
        .expect("write index");
    writer.finalise().expect("finalise");
    TempFile(dst_path)
}

/// Reference CPU bidirectional block attention matching `sigma_block_attention`.
#[allow(clippy::too_many_arguments)]
fn cpu_sigma_block_attn(
    q: &[f32],
    k_blk: &[f32],
    v_blk: &[f32],
    k_prefix: &[f32],
    v_prefix: &[f32],
    block_len: usize,
    prefix_len: usize,
    guided: bool,
    n_head: usize,
    kv_heads: usize,
    head_dim: usize,
    scale: f32,
) -> Vec<f32> {
    let total_rows = if guided { block_len * 2 } else { block_len };
    let kv_stride = kv_heads * head_dim;
    let group = n_head / kv_heads;
    let mut out = vec![0.0f32; total_rows * n_head * head_dim];
    for row in 0..total_rows {
        let branch = if guided && row >= block_len { 1 } else { 0 };
        let blk_start = branch * block_len;
        let use_prefix = branch == 0 && prefix_len > 0;
        for h in 0..n_head {
            let kv_h = h / group;
            let kv_off = kv_h * head_dim;
            let q_slice = &q[(row * n_head + h) * head_dim..(row * n_head + h + 1) * head_dim];
            let mut scores = Vec::with_capacity(prefix_len + block_len);
            if use_prefix {
                for t in 0..prefix_len {
                    let ks = &k_prefix[t * kv_stride + kv_off..t * kv_stride + kv_off + head_dim];
                    let dot: f32 = q_slice.iter().zip(ks).map(|(a, b)| a * b).sum();
                    scores.push(dot * scale);
                }
            }
            for j in 0..block_len {
                let ks = &k_blk[(blk_start + j) * kv_stride + kv_off
                    ..(blk_start + j) * kv_stride + kv_off + head_dim];
                let dot: f32 = q_slice.iter().zip(ks).map(|(a, b)| a * b).sum();
                scores.push(dot * scale);
            }
            let max_s = scores.iter().copied().fold(f32::NEG_INFINITY, f32::max);
            let exps: Vec<f32> = scores.iter().map(|&s| (s - max_s).exp()).collect();
            let sum: f32 = exps.iter().sum();
            let out_slice =
                &mut out[(row * n_head + h) * head_dim..(row * n_head + h + 1) * head_dim];
            let mut idx = 0usize;
            if use_prefix {
                for t in 0..prefix_len {
                    let w = exps[idx] / sum;
                    idx += 1;
                    let vs = &v_prefix[t * kv_stride + kv_off..t * kv_stride + kv_off + head_dim];
                    for d in 0..head_dim {
                        out_slice[d] += w * vs[d];
                    }
                }
            }
            for j in 0..block_len {
                let w = exps[idx] / sum;
                idx += 1;
                let vs = &v_blk[(blk_start + j) * kv_stride + kv_off
                    ..(blk_start + j) * kv_stride + kv_off + head_dim];
                for d in 0..head_dim {
                    out_slice[d] += w * vs[d];
                }
            }
        }
    }
    out
}

#[test]
fn sigma_cuda_kernels_match_cpu_reference() {
    let Ok(cuda) = Cuda::new() else {
        eprintln!("skip: no CUDA device");
        return;
    };
    let _gpu_guard = mantle_testkit::gpu_lock();

    // 1. Llama 4 query scale across `original_max = 8` (including guided period = 4).
    let beta = 0.1f64;
    let original_max = 8i64;
    let q_scale = Llama4QueryScale { beta, original_max };
    let n_rows = 8usize;
    let period = 4usize;
    let q_dim = 64usize;
    let start_pos = 6usize;
    let q_host = pseudo_vec_f32(n_rows * q_dim, 101);
    let mut q_cpu = q_host.clone();
    for r in 0..n_rows {
        let pos = start_pos + (r % period);
        let f = q_scale.at(pos);
        for v in &mut q_cpu[r * q_dim..(r + 1) * q_dim] {
            *v *= f;
        }
    }
    let mut q_dev = cuda.alloc_from(&q_host).expect("upload q");
    scale_rows_llama4(
        &cuda,
        &mut q_dev,
        n_rows,
        period,
        q_dim,
        start_pos,
        beta,
        original_max,
    )
    .expect("scale_rows_llama4");
    let mut q_gpu = vec![0.0f32; n_rows * q_dim];
    q_dev
        .download_f32_prefix(&cuda, &mut q_gpu)
        .expect("download q");
    let scale_err = max_abs_f32(&q_gpu, &q_cpu);
    let unscaled_err = max_abs_f32(&q_host, &q_cpu);
    eprintln!("llama4_scale: err={scale_err:.2e}, unscaled_disc={unscaled_err:.2e}");
    assert!(scale_err < 1e-6, "llama4 scale mismatch: {scale_err:.2e}");
    assert!(
        unscaled_err > 1e-2,
        "test did not cross original_max boundary ({unscaled_err:.2e})"
    );

    // 2. Output prior + fused softmax(logits) @ E for both ed=16 (fast path) and
    //    ed=24 (general path), guided=true, and padded vocab_stride > vocab.
    for (ed, guided, vocab, vocab_stride) in
        [(16usize, true, 127usize, 128usize), (24, false, 95, 96)]
    {
        let z_rows = 5usize;
        let total_rows = if guided { z_rows * 2 } else { z_rows };
        let coef = 180.0f64;
        let z = pseudo_vec_f64(z_rows * ed, 202 + ed as u64);
        let e = pseudo_vec_f32(vocab * ed, 303 + ed as u64);
        let logits_init = pseudo_vec_f32(total_rows * vocab, 404 + ed as u64);

        let mut logits_cpu = logits_init.clone();
        add_prior(
            &mut logits_cpu[..z_rows * vocab],
            &z,
            z_rows,
            vocab,
            ed,
            coef,
            &e,
        );
        if guided {
            add_prior(
                &mut logits_cpu[z_rows * vocab..],
                &z,
                z_rows,
                vocab,
                ed,
                coef,
                &e,
            );
        }
        let x_cpu = softmax_e(&logits_cpu, &e, total_rows, vocab, ed);

        // Pack into padded `vocab_stride` rows with sentinel padding to verify stride handling.
        let mut logits_padded = vec![-1e9f32; total_rows * vocab_stride];
        for r in 0..total_rows {
            logits_padded[r * vocab_stride..r * vocab_stride + vocab]
                .copy_from_slice(&logits_init[r * vocab..(r + 1) * vocab]);
        }
        let mut logits_dev = cuda.alloc_from(&logits_padded).expect("upload logits");
        let z_dev = cuda.alloc_from_f64(&z).expect("upload z");
        let e_dev = cuda.alloc_from(&e).expect("upload e");
        let mut out_dev = cuda.alloc_f64(total_rows * ed).expect("alloc out");

        sigma_add_prior(
            &cuda,
            &mut logits_dev,
            &z_dev,
            &e_dev,
            z_rows,
            guided,
            vocab,
            vocab_stride,
            ed,
            coef,
        )
        .expect("sigma_add_prior");
        sigma_softmax_e(
            &cuda,
            &logits_dev,
            &e_dev,
            &mut out_dev,
            total_rows,
            vocab,
            vocab_stride,
            ed,
        )
        .expect("sigma_softmax_e");

        let mut logits_gpu_padded = vec![0.0f32; total_rows * vocab_stride];
        logits_dev
            .download_f32_prefix(&cuda, &mut logits_gpu_padded)
            .expect("download logits");
        let mut logits_gpu = Vec::with_capacity(total_rows * vocab);
        for r in 0..total_rows {
            logits_gpu
                .extend_from_slice(&logits_gpu_padded[r * vocab_stride..r * vocab_stride + vocab]);
        }
        let mut x_gpu = vec![0.0f64; total_rows * ed];
        out_dev
            .download_f64_prefix(&cuda, &mut x_gpu)
            .expect("download x");

        let prior_err = max_abs_f32(&logits_gpu, &logits_cpu);
        let no_prior_disc = max_abs_f32(&logits_init, &logits_cpu);
        let softmax_err = max_abs_f64(&x_gpu, &x_cpu);
        eprintln!(
            "sigma kernels (ed={ed}, guided={guided}): prior_err={prior_err:.2e} \
             (no_prior={no_prior_disc:.2e}), softmax_e_err={softmax_err:.2e}"
        );
        assert!(prior_err < 1e-4, "prior mismatch: {prior_err:.2e}");
        assert!(
            no_prior_disc > 1.0,
            "prior did not move logits ({no_prior_disc:.2e})"
        );
        assert!(softmax_err < 1e-6, "softmax_e mismatch: {softmax_err:.2e}");
    }

    // 3. Bidirectional block attention kernel at Sigma-3B `head_dim = 128` for
    //    F16 and Q8 prefix KV, guided and unguided, and isolated (`prefix_len = 0`).
    let head_dim = 128usize;
    let n_head = 6usize;
    let kv_heads = 2usize;
    let kv_stride = kv_heads * head_dim;
    let blocks_per_row = kv_stride / 32;
    let cache_len = 32usize;
    let prefix_len = 13usize;
    let block_len = 7usize;
    let scale = 1.0 / (head_dim as f32).sqrt();

    let k_pref = pseudo_vec_f32(prefix_len * kv_stride, 501);
    let v_pref = pseudo_vec_f32(prefix_len * kv_stride, 502);
    let k_pref_dev = cuda.alloc_from(&k_pref).expect("k_pref");
    let v_pref_dev = cuda.alloc_from(&v_pref).expect("v_pref");

    let mut cache_k_f16 = cuda.alloc_f16(cache_len * kv_stride).expect("ck_f16");
    let mut cache_v_f16 = cuda.alloc_f16(cache_len * kv_stride).expect("cv_f16");
    store_kv_f16_rows(
        &cuda,
        &mut cache_k_f16,
        &mut cache_v_f16,
        &k_pref_dev,
        &v_pref_dev,
        0,
        0,
        prefix_len,
        kv_stride,
        cache_len,
    )
    .expect("store_kv_f16_rows");

    let mut cache_k_q8 = cuda.alloc_i8(cache_len * kv_stride).expect("ck_q8");
    let mut cache_v_q8 = cuda.alloc_i8(cache_len * kv_stride).expect("cv_q8");
    let mut cache_k_sc = cuda.alloc_f32(cache_len * blocks_per_row).expect("cks");
    let mut cache_v_sc = cuda.alloc_f32(cache_len * blocks_per_row).expect("cvs");
    store_kv_q8_rows(
        &cuda,
        &mut cache_k_q8,
        &mut cache_k_sc,
        &mut cache_v_q8,
        &mut cache_v_sc,
        &k_pref_dev,
        &v_pref_dev,
        0,
        0,
        prefix_len,
        kv_stride,
        blocks_per_row,
        cache_len,
    )
    .expect("store_kv_q8_rows");

    for (guided, p_len) in [(false, prefix_len), (true, prefix_len), (false, 0)] {
        let total_rows = if guided { block_len * 2 } else { block_len };
        let q = pseudo_vec_f32(total_rows * n_head * head_dim, 601 + total_rows as u64);
        let kb = pseudo_vec_f32(total_rows * kv_stride, 602 + total_rows as u64);
        let vb = pseudo_vec_f32(total_rows * kv_stride, 603 + total_rows as u64);
        let cpu_ref = cpu_sigma_block_attn(
            &q, &kb, &vb, &k_pref, &v_pref, block_len, p_len, guided, n_head, kv_heads, head_dim,
            scale,
        );
        let q_dev = cuda.alloc_from(&q).expect("q");
        let kb_dev = cuda.alloc_from(&kb).expect("kb");
        let vb_dev = cuda.alloc_from(&vb).expect("vb");
        let mut out_dev = cuda.alloc_f32(cpu_ref.len()).expect("out");

        for use_q8 in [false, true] {
            let prefix = if p_len == 0 {
                SigmaPrefixKv::None
            } else if use_q8 {
                SigmaPrefixKv::Q8 {
                    k: &cache_k_q8,
                    v: &cache_v_q8,
                    k_scales: &cache_k_sc,
                    v_scales: &cache_v_sc,
                    blocks_per_row,
                    cache_len,
                }
            } else {
                SigmaPrefixKv::F16 {
                    k: &cache_k_f16,
                    v: &cache_v_f16,
                    cache_len,
                }
            };
            sigma_block_attention(
                &cuda,
                SigmaBlockAttnArgs {
                    q: &q_dev,
                    k_blk: &kb_dev,
                    v_blk: &vb_dev,
                    prefix,
                    out: &mut out_dev,
                    block_len,
                    prefix_len: p_len,
                    guided,
                    kv_stride,
                    head_dim,
                    n_head,
                    kv_heads,
                    scale,
                    softcap: 0.0,
                    window: 0,
                },
            )
            .expect("sigma_block_attention");
            let mut gpu_out = vec![0.0f32; cpu_ref.len()];
            out_dev
                .download_f32_prefix(&cuda, &mut gpu_out)
                .expect("download attn");
            let err = max_abs_f32(&gpu_out, &cpu_ref);
            let tol = if p_len == 0 {
                1e-5
            } else if use_q8 {
                2e-2
            } else {
                2e-3
            };
            eprintln!(
                "sigma_block_attn (d=128, guided={guided}, prefix={p_len}, q8={use_q8}): err={err:.2e}"
            );
            assert!(err < tol, "block attn err {err:.2e} >= {tol:.2e}");
        }
    }
}

fn check_device_parity(path: &Path, kv_type: DeviceKvType, label: &str) {
    // 10-token prompt crosses `original_max = 8`, exercising `llama4_query_scale`
    // in both causal prefill and bidirectional block attention.
    let prompt: Vec<i32> = vec![3, 17, 5, 29, 11, 41, 7, 53, 19, 31];
    let block_rows = 4usize;

    let mut cpu = Sigma::load(path, 64).expect("cpu sigma load");
    cpu.capture = true;
    for &tok in &prompt {
        let _ = cpu.model.forward_token(tok).expect("cpu prompt");
    }
    let hidden = cpu.model.instance().config.embedding_length;
    let ed = cpu.embed_dim();
    let vocab = cpu.vocab();

    let h_cond = pseudo_vec_f32(block_rows * hidden, 701);
    let h_uncond = pseudo_vec_f32(block_rows * hidden, 702);
    let mut h_both = h_cond.clone();
    h_both.extend_from_slice(&h_uncond);

    let cpu_cond = cpu.block_cond(&h_cond).expect("cpu block_cond");
    let cpu_iso = cpu.block_isolated(&h_uncond).expect("cpu block_isolated");
    let cpu_guided = block_guided(&mut cpu.model, &h_both).expect("cpu block_guided");

    let z = pseudo_vec_f64(block_rows * ed, 801);
    let z_wrong = pseudo_vec_f64(block_rows * ed, 999);
    let x_sc = pseudo_vec_f64(block_rows * ed, 802);
    let gamma = -1.25f64;

    let cpu_d1 = cpu
        .denoise(&z, block_rows, gamma, Some(&x_sc), 1.0)
        .expect("cpu denoise cfg=1");
    let cpu_d2 = cpu
        .denoise(&z, block_rows, gamma, Some(&x_sc), 2.5)
        .expect("cpu denoise cfg=2.5");
    let cpu_d2_wrong = cpu
        .denoise(&z_wrong, block_rows, gamma, Some(&x_sc), 2.5)
        .expect("cpu denoise wrong z");
    let cpu_argmax = argmax_rows(&cpu_d1.logits, block_rows, vocab);

    let opts = DeviceOptions {
        max_context: 64,
        kv_type,
        ..DeviceOptions::default()
    };
    let mut gpu =
        DeviceSigma::load(Cuda::new().expect("cuda"), path, &opts).expect("gpu sigma load");
    gpu.capture = true;
    assert_eq!(gpu.vocab(), vocab);
    assert_eq!(gpu.embed_dim(), ed);
    assert_eq!(gpu.hidden(), hidden);
    assert!(gpu.has_ar_head());
    assert!(gpu.has_selfcond());

    gpu.encode_clean(&prompt).expect("gpu encode_clean");
    assert_eq!(gpu.pos(), prompt.len());

    // Block ops must not advance `pos()`.
    let gpu_cond = gpu.block_cond(&h_cond).expect("gpu block_cond");
    let gpu_iso = gpu.block_isolated(&h_uncond).expect("gpu block_isolated");
    let gpu_guided = gpu.block_guided(&h_both).expect("gpu block_guided");
    assert_eq!(gpu.pos(), prompt.len());

    let cond_err = max_abs_f32(&gpu_cond, &cpu_cond);
    let iso_err = max_abs_f32(&gpu_iso, &cpu_iso);
    let guided_err = max_abs_f32(&gpu_guided, &cpu_guided);
    let prefix_disc = max_abs_f32(
        &gpu_cond,
        &gpu.block_isolated(&h_cond).expect("iso on cond"),
    );

    // Denoise parity: cfg=1 and cfg=2.5 (Logits, Mean, Argmax).
    let gpu_d1 = gpu
        .denoise_step(
            &z,
            block_rows,
            gamma,
            Some(&x_sc),
            1.0,
            DeviceDenoiseNeed::Logits,
        )
        .expect("gpu denoise cfg=1");
    let gpu_d2_logits = gpu
        .denoise_step(
            &z,
            block_rows,
            gamma,
            Some(&x_sc),
            2.5,
            DeviceDenoiseNeed::Logits,
        )
        .expect("gpu denoise cfg=2.5 logits");
    let gpu_d2_mean = gpu
        .denoise_step(
            &z,
            block_rows,
            gamma,
            Some(&x_sc),
            2.5,
            DeviceDenoiseNeed::Mean,
        )
        .expect("gpu denoise cfg=2.5 mean");
    let gpu_d2_argmax = gpu
        .denoise_step(
            &z,
            block_rows,
            gamma,
            Some(&x_sc),
            2.5,
            DeviceDenoiseNeed::Argmax,
        )
        .expect("gpu denoise cfg=2.5 argmax");
    assert_eq!(gpu.pos(), prompt.len());

    assert_eq!(gpu_d1.nfe, 1);
    assert_eq!(gpu_d2_logits.nfe, 2);
    assert_eq!(gpu_d2_mean.nfe, 2);
    assert_eq!(gpu_d2_argmax.nfe, 1);
    assert!(gpu_d2_mean.logits.is_empty());
    assert!(gpu_d2_mean.argmax.is_empty());
    assert!(gpu_d2_argmax.logits.is_empty());
    assert_eq!(gpu_d2_argmax.argmax, cpu_argmax);

    let h_err = max_abs_f32(&gpu_d2_logits.h, &cpu_d2.h);
    let hidden_err = max_abs_f32(&gpu_d2_logits.hidden, &cpu_d2.hidden);
    let logits_err = max_abs_f32(&gpu_d2_logits.logits, &cpu_d2.logits);
    let x_cond_err = max_abs_f64(&gpu_d2_logits.x_cond, &cpu_d2.x_cond);
    let x_guided_err = max_abs_f64(&gpu_d2_logits.x_guided, &cpu_d2.x_guided);
    let mean_vs_logits = max_abs_f64(&gpu_d2_mean.x_guided, &gpu_d2_logits.x_guided);
    let wrong_z_disc = max_abs_f64(&gpu_d2_logits.x_guided, &cpu_d2_wrong.x_guided);

    eprintln!(
        "sigma parity ({label}, {kv_type:?}): cond={cond_err:.2e} (prefix_disc={prefix_disc:.2e}), \
         iso={iso_err:.2e}, guided={guided_err:.2e}, h={h_err:.2e}, hidden={hidden_err:.2e}, \
         logits={logits_err:.2e}, x_cond={x_cond_err:.2e}, x_guided={x_guided_err:.2e} \
         (wrong_z_disc={wrong_z_disc:.2e})"
    );

    let (blk_tol, logit_tol, x_tol) = match kv_type {
        DeviceKvType::F16 => (2e-3f32, 5e-3f32, 2e-3f64),
        DeviceKvType::Q8 => (2e-2f32, 3e-2f32, 1e-2f64),
        DeviceKvType::Fp4 => unreachable!("sigma bidirectional block attention rejects FP4 KV"),
    };
    assert!(cond_err < blk_tol, "{label} block_cond err {cond_err:.2e}");
    assert!(iso_err < 1e-4, "{label} block_isolated err {iso_err:.2e}");
    assert!(
        guided_err < blk_tol,
        "{label} block_guided err {guided_err:.2e}"
    );
    assert!(
        prefix_disc > 5e-2,
        "{label} prefix discrimination too small ({prefix_disc:.2e})"
    );
    assert!(h_err < 1e-4, "{label} h err {h_err:.2e}");
    assert!(hidden_err < blk_tol, "{label} hidden err {hidden_err:.2e}");
    assert!(
        logits_err < logit_tol,
        "{label} logits err {logits_err:.2e}"
    );
    assert!(x_cond_err < x_tol, "{label} x_cond err {x_cond_err:.2e}");
    assert!(
        x_guided_err < x_tol,
        "{label} x_guided err {x_guided_err:.2e}"
    );
    assert_eq!(
        mean_vs_logits, 0.0,
        "Mean and Logits must produce identical x_guided"
    );
    assert!(
        wrong_z_disc > 1e-1,
        "{label} wrong_z discrimination too small ({wrong_z_disc:.2e})"
    );
}

#[test]
fn sigma_device_block_and_denoise_parity_f16_and_q8() {
    if Cuda::new().is_err() {
        eprintln!("skip: no CUDA device");
        return;
    }
    let _gpu_guard = mantle_testkit::gpu_lock();

    // 1. Original `tiny.mcf` (`head_dim = 16`): F16 parity + Q8 clean refusal.
    let tiny = tiny_mcf();
    check_device_parity(&tiny, DeviceKvType::F16, "tiny-hd16");
    let q8_err = DeviceSigma::load(
        Cuda::new().expect("cuda"),
        &tiny,
        &DeviceOptions {
            max_context: 64,
            kv_type: DeviceKvType::Q8,
            ..DeviceOptions::default()
        },
    )
    .err()
    .expect("head_dim=16 must reject Q8 KV cleanly");
    assert!(
        matches!(q8_err, DeviceError::Unsupported(_)),
        "expected Unsupported for head_dim=16 Q8 KV, got {q8_err:?}"
    );

    // 2. Repacked `head_dim = 32` Sigma checkpoint: BOTH F16 and Q8 KV end-to-end.
    let hd32 = make_head_dim32_sigma_mcf("parity");
    check_device_parity(&hd32.0, DeviceKvType::F16, "tiny-hd32");
    check_device_parity(&hd32.0, DeviceKvType::Q8, "tiny-hd32");
}

#[test]
fn sigma_device_encode_clean_ar_and_rewind_parity() {
    if Cuda::new().is_err() {
        eprintln!("skip: no CUDA device");
        return;
    }
    let _gpu_guard = mantle_testkit::gpu_lock();

    let hd32 = make_head_dim32_sigma_mcf("rewind");
    let prefix: Vec<i32> = vec![4, 12, 28, 7, 19, 35, 9, 44, 2, 15];
    let suffix_a: Vec<i32> = vec![21, 33, 6, 48];
    let suffix_b: Vec<i32> = vec![10, 22, 34, 46];
    let z = pseudo_vec_f64(4 * 16, 1234);

    for kv_type in [DeviceKvType::F16, DeviceKvType::Q8] {
        let opts = DeviceOptions {
            max_context: 64,
            kv_type,
            ..DeviceOptions::default()
        };
        let mut rewound =
            DeviceSigma::load(Cuda::new().expect("cuda"), &hd32.0, &opts).expect("load rewound");
        let mut fresh =
            DeviceSigma::load(Cuda::new().expect("cuda"), &hd32.0, &opts).expect("load fresh");

        // Encode prefix + suffix_a, rewind to prefix.len(), then encode suffix_b.
        rewound.encode_clean(&prefix).expect("prefix");
        let ar_a = rewound
            .encode_clean_ar(&suffix_a, false)
            .expect("suffix_a ar");
        assert_eq!(ar_a.len(), suffix_a.len());
        assert_eq!(rewound.pos(), prefix.len() + suffix_a.len());

        rewound.rewind_to(prefix.len()).expect("rewind");
        assert_eq!(rewound.pos(), prefix.len());
        let ar_b_rewound = rewound
            .encode_clean_ar(&suffix_b, false)
            .expect("suffix_b rewound ar");

        // Fresh instance encodes prefix + suffix_b directly.
        fresh.encode_clean(&prefix).expect("fresh prefix");
        let ar_b_fresh = fresh
            .encode_clean_ar(&suffix_b, false)
            .expect("suffix_b fresh ar");
        assert_eq!(ar_b_rewound, ar_b_fresh, "{kv_type:?} rewind AR mismatch");

        // Denoise after rewind must match fresh bit-for-bit.
        let out_rewound = rewound
            .denoise_step(&z, 4, -1.0, None, 2.0, DeviceDenoiseNeed::Logits)
            .expect("rewound denoise");
        let out_fresh = fresh
            .denoise_step(&z, 4, -1.0, None, 2.0, DeviceDenoiseNeed::Logits)
            .expect("fresh denoise");
        let rewind_err = max_abs_f32(&out_rewound.logits, &out_fresh.logits);
        let rewind_x_err = max_abs_f64(&out_rewound.x_guided, &out_fresh.x_guided);
        eprintln!(
            "sigma rewind ({kv_type:?}): logits_err={rewind_err:.2e}, x_err={rewind_x_err:.2e}"
        );
        assert!(
            rewind_err < 1e-5,
            "{kv_type:?} rewind logits mismatch: {rewind_err:.2e}"
        );
        assert!(
            rewind_x_err < 1e-6,
            "{kv_type:?} rewind x_guided mismatch: {rewind_x_err:.2e}"
        );

        // Reset + single-token `encode_clean_ar(&[tok], true)` matches fresh.
        rewound.reset().expect("reset");
        assert_eq!(rewound.pos(), 0);
        let mut fresh2 =
            DeviceSigma::load(Cuda::new().expect("cuda"), &hd32.0, &opts).expect("load fresh2");
        let first_rewound = rewound
            .encode_clean_ar(&[prefix[0]], true)
            .expect("single-token ar");
        let first_fresh = fresh2
            .encode_clean_ar(&[prefix[0]], true)
            .expect("single-token fresh ar");
        assert_eq!(first_rewound, first_fresh);
        assert_eq!(rewound.pos(), 1);
    }
}

#[test]
fn sigma_device_full_ddim_and_spec_loop_matches_cpu() {
    if Cuda::new().is_err() {
        eprintln!("skip: no CUDA device");
        return;
    }
    let _gpu_guard = mantle_testkit::gpu_lock();

    let path = tiny_mcf();
    // 10-token prompt crosses `original_max = 8`.
    let prompt: Vec<i32> = vec![3, 17, 5, 29, 11, 41, 7, 53, 19, 31];
    let max_new = 8usize;
    let sample_cfg = SampleConfig {
        steps: 4,
        block_length: 4,
        sampler: Sampler::Ddim,
        time_schedule: TimeSchedule::LogSnr,
        cfg: 2.0,
        ..SampleConfig::default()
    };

    let mut cpu = Sigma::load(&path, 64).expect("cpu sigma");
    let mut cpu_noise = SplitMix64Noise::new(77);
    let (want_ddim, _) = cpu
        .generate(&prompt, max_new, &sample_cfg, &mut cpu_noise, &mut |_| true)
        .expect("cpu generate");

    let spec_cfg = SpecConfig {
        draft_width: 4,
        diffusion_calls: 2,
        gamma_bounds: GammaBounds::Checkpoint,
    };
    let mut cpu_spec_noise = SplitMix64Noise::new(99);
    let (want_spec, _) = cpu
        .generate_speculative(
            &prompt,
            max_new,
            &spec_cfg,
            &mut cpu_spec_noise,
            &mut |_| true,
        )
        .expect("cpu generate_speculative");

    let opts = DeviceOptions {
        max_context: 64,
        kv_type: DeviceKvType::F16,
        ..DeviceOptions::default()
    };
    let mut gpu =
        DeviceSigma::load(Cuda::new().expect("cuda"), &path, &opts).expect("load gpu sigma");
    let [gamma_0, gamma_1] = gpu.gamma_bounds();
    let grid =
        sample_cfg
            .time_schedule
            .grid(sample_cfg.steps, gamma_0, gamma_1, sample_cfg.time_rho);

    // 1. Two-block guided DDIM loop matching CPU `Sigma::generate`.
    gpu.encode_clean(&prompt).expect("encode prompt");
    let mut gpu_noise = SplitMix64Noise::new(77);
    let mut committed = Vec::new();
    let mut z = vec![0.0f64; sample_cfg.block_length * gpu.embed_dim()];
    while committed.len() < max_new {
        gpu_noise.fill_normal(&mut z);
        let mut x_sc: Option<Vec<f64>> = None;
        let mut tokens = Vec::new();
        for (i, &gamma) in grid.iter().enumerate() {
            let is_last = i + 1 == grid.len();
            let need = if is_last {
                DeviceDenoiseNeed::Argmax
            } else {
                DeviceDenoiseNeed::Mean
            };
            let out = gpu
                .denoise_step(
                    &z,
                    sample_cfg.block_length,
                    gamma,
                    x_sc.as_deref(),
                    sample_cfg.cfg,
                    need,
                )
                .expect("denoise_step");
            if is_last {
                tokens = out.argmax;
                break;
            }
            if gpu.has_selfcond() {
                x_sc = Some(out.x_cond.iter().map(|v| f64::from(*v as f32)).collect());
            }
            transition(
                sample_cfg.sampler,
                &mut z,
                &out.x_guided,
                gamma,
                grid[i + 1],
                sample_cfg.score_temp,
                &mut gpu_noise,
            );
        }
        let take = (max_new - committed.len()).min(tokens.len());
        committed.extend_from_slice(&tokens[..take]);
        if committed.len() < max_new {
            gpu.encode_clean(&tokens[..take]).expect("commit block");
        }
    }
    assert_eq!(
        committed, want_ddim,
        "CUDA guided DDIM committed tokens diverged from CPU Sigma"
    );

    // 2. Self-speculative decoding loop matching CPU greedy AR tokens exactly.
    gpu.reset().expect("reset for spec");
    let spec_grid = TimeSchedule::LogSnr.grid(spec_cfg.diffusion_calls, gamma_0, gamma_1, 7.0);
    let mut next_ar = gpu.encode_clean_ar(&prompt, true).expect("prompt ar")[0];
    let mut spec_committed = Vec::new();
    let mut noise = SplitMix64Noise::new(99);
    let mut z = vec![0.0f64; spec_cfg.draft_width * gpu.embed_dim()];
    while spec_committed.len() < max_new {
        let base = gpu.pos();
        noise.fill_normal(&mut z);
        let mut draft = Vec::new();
        for i in 0..spec_cfg.diffusion_calls {
            let is_last = i + 1 == spec_cfg.diffusion_calls;
            let need = if is_last {
                DeviceDenoiseNeed::Argmax
            } else {
                DeviceDenoiseNeed::Mean
            };
            let out = gpu
                .denoise_step(&z, spec_cfg.draft_width, spec_grid[i], None, 1.0, need)
                .expect("spec draft");
            if is_last {
                draft = out.argmax;
                break;
            }
            transition(
                Sampler::FreshX0,
                &mut z,
                &out.x_guided,
                spec_grid[i],
                spec_grid[i + 1],
                1.0,
                &mut noise,
            );
        }
        let ar_pred = gpu.encode_clean_ar(&draft, false).expect("spec verify");
        let (k, bonus) = acceptance(&draft, next_ar, &ar_pred);
        let take = (max_new - spec_committed.len()).min(k + 1);
        let mut new_ids: Vec<i32> = draft[..k].to_vec();
        new_ids.push(bonus);
        new_ids.truncate(take);
        spec_committed.extend_from_slice(&new_ids);
        if spec_committed.len() >= max_new {
            break;
        }
        gpu.rewind_to(base + k.min(take)).expect("spec rewind");
        if take == k + 1 {
            next_ar = gpu.encode_clean_ar(&[bonus], true).expect("bonus ar")[0];
        } else if k > 0 {
            next_ar = ar_pred[take - 1];
        }
    }
    assert_eq!(
        spec_committed, want_spec,
        "CUDA self-speculative decoding diverged from CPU greedy AR"
    );
}
