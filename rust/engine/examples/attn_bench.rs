//! Decode-attention throughput against context length and KV dtype.
//!
//! Builds a real `AttnCache`, fills it with plausible K/V rows, and times
//! `run_attn_heads` for one query token at a given context length. This is the
//! kernel the per-token profile attributes a fifth of a decode step to, and the
//! measurement behind `PARALLEL_MIN_WINDOW`.
//!
//! Usage: `attn_bench [dtype] [contexts...]`, dtype one of f32, f16, q8.

use std::time::Instant;

use mantle_engine::kv::{AttnCache, KvDtype};
use mantle_ops::attn::{AttnContext, run_attn_heads};

const N_HEAD: usize = 16;
const KV_HEAD: usize = 8;
const HEAD_DIM: usize = 128;

fn main() {
    let args: Vec<String> = std::env::args().skip(1).collect();
    let dtypes: Vec<KvDtype> = match args.first().map(String::as_str) {
        Some("f16") => vec![KvDtype::F16],
        Some("q8") => vec![KvDtype::Q8],
        Some("all") | None => vec![KvDtype::F32, KvDtype::F16, KvDtype::Q8],
        _ => vec![KvDtype::F32],
    };
    let contexts: Vec<usize> = args
        .iter()
        .filter_map(|a| a.parse().ok())
        .collect::<Vec<_>>();
    let contexts = if contexts.is_empty() {
        vec![32, 128, 512, 2048, 8192]
    } else {
        contexts
    };

    println!(
        "{:<5} {:>7} {:>10} {:>10} {:>12} {:>10}",
        "kv", "ctx", "best us", "med us", "us/position", "GB/s"
    );
    for dtype in dtypes {
        for &ctx in &contexts {
            measure(dtype, ctx);
        }
    }
}

fn measure(dtype: KvDtype, ctx_len: usize) {
    let kv_stride = KV_HEAD * HEAD_DIM;
    let mut cache = AttnCache::new(dtype, kv_stride, ctx_len);
    let mut k = vec![0.0f32; kv_stride];
    let mut v = vec![0.0f32; kv_stride];
    for pos in 0..ctx_len {
        for i in 0..kv_stride {
            k[i] = (((pos + i) % 37) as f32 - 18.0) * 0.02;
            v[i] = (((pos * 3 + i) % 23) as f32 - 11.0) * 0.03;
        }
        cache.ensure_pos(pos);
        cache.store(pos, &k, &v);
    }
    let q: Vec<f32> = (0..N_HEAD * HEAD_DIM)
        .map(|i| ((i % 17) as f32 - 8.0) * 0.04)
        .collect();
    let mut out = vec![0.0f32; N_HEAD * HEAD_DIM];
    // One window-long score row per head, the shape `run_attn_heads` expects.
    let mut scores = vec![0.0f32; N_HEAD * ctx_len];
    let pos = ctx_len - 1;

    let mut call = || {
        let mut c = AttnContext {
            q: &q,
            cache_k: cache.k_f32(),
            cache_v: cache.v_f32(),
            cache_k16: cache.k_f16(),
            cache_v16: cache.v_f16(),
            cache_kq8: cache.k_q8().map(|(q, _)| q),
            cache_vq8: cache.v_q8().map(|(q, _)| q),
            cache_kq8s: cache.k_q8().map(|(_, s)| s),
            cache_vq8s: cache.v_q8().map(|(_, s)| s),
            attn_out: &mut out,
            ops: None,
            pos,
            start: 0,
            kv_stride,
            head_dim: HEAD_DIM,
            n_head: N_HEAD,
            kv_heads: KV_HEAD,
            cache_len: cache.cache_len(),
            scale: 1.0 / (HEAD_DIM as f32).sqrt(),
            softcap: 0.0,
        };
        run_attn_heads(&mut c, &mut scores, 0, N_HEAD);
    };

    call();
    let reps = (2_000_000 / (ctx_len * N_HEAD)).clamp(20, 20_000);
    let mut best = f64::INFINITY;
    let mut samples = Vec::with_capacity(reps);
    for _ in 0..reps {
        let t = Instant::now();
        call();
        let secs = t.elapsed().as_secs_f64();
        best = best.min(secs);
        samples.push(secs);
    }
    samples.sort_by(|a, b| a.partial_cmp(b).unwrap());
    let median = samples[samples.len() / 2];
    // K plus V traffic for one head pass over the whole window.
    let per_pos_bytes = match dtype {
        KvDtype::F32 => 2 * kv_stride * 4,
        KvDtype::F16 => 2 * kv_stride * 2,
        KvDtype::Q8 => 2 * kv_stride + 2 * KV_HEAD * 4,
    };
    let bytes = (per_pos_bytes * ctx_len) as f64;
    println!(
        "{:<5} {:>7} {:>10.2} {:>10.2} {:>12.1} {:>10.1}",
        match dtype {
            KvDtype::F32 => "f32",
            KvDtype::F16 => "f16",
            KvDtype::Q8 => "q8",
        },
        ctx_len,
        best * 1e6,
        median * 1e6,
        best * 1e9 / ctx_len as f64,
        bytes / best / 1e9
    );
}
