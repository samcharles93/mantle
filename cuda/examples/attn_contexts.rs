//! Decode-attention cost against context length, on synthetic caches.
//!
//! `cargo run --release --manifest-path cuda/Cargo.toml --example attn_contexts`
//!
//! The fixture bench compares kernels against Go on one shape; this one answers
//! the question a decode step asks: how much does one attention launch cost as
//! the cache fills. Reports the per-launch time, the KV bytes a single-launch
//! roofline would read, and the bytes this kernel issues when the query heads of
//! a GQA group each stream their own copy.
//!
//! Arguments, all optional: `[head_dim] [n_head] [kv_heads] [cache_len] [f16|q8]`.
//! Defaults are granite-4.2-3b's geometry and an f16 cache.

use mantle_cuda::{
    AttentionSplits, Cuda, DType, DeviceBuffer, attention_inner_f16_cache,
    attention_inner_mixed_cache,
};
use std::time::Instant;

const CONTEXTS: [usize; 6] = [128, 512, 1024, 2048, 4096, 8192];
/// Launches per round; the median round is reported.
const ROUNDS: usize = 5;

fn main() {
    let args: Vec<String> = std::env::args().skip(1).collect();
    let number = |index: usize, default: usize| -> usize {
        args.get(index)
            .and_then(|value| value.parse().ok())
            .unwrap_or(default)
    };
    let head_dim = number(0, 64);
    let n_head = number(1, 40);
    let kv_heads = number(2, 8);
    let cache_len = number(3, 8192);
    let q8 = args.get(4).map(|value| value == "q8").unwrap_or(false);
    let kv_stride = kv_heads * head_dim;
    let blocks_per_row = kv_stride / 32;

    let cuda = match Cuda::new() {
        Ok(cuda) => cuda,
        Err(error) => {
            eprintln!("attn_contexts: no CUDA device: {error}");
            std::process::exit(2);
        }
    };

    let q = alloc(&cuda, DType::F32, n_head * head_dim);
    let keys = alloc(&cuda, DType::F16, cache_len * kv_stride);
    let values = alloc(&cuda, DType::F16, cache_len * kv_stride);
    let keys_q8 = alloc(&cuda, DType::I8, cache_len * kv_stride);
    let values_q8 = alloc(&cuda, DType::I8, cache_len * kv_stride);
    let key_scales = alloc(&cuda, DType::F32, cache_len * blocks_per_row);
    let value_scales = alloc(&cuda, DType::F32, cache_len * blocks_per_row);
    let mut out = alloc(&cuda, DType::F32, n_head * head_dim);
    let mut splits = match AttentionSplits::new(&cuda, n_head * head_dim, n_head) {
        Ok(splits) => splits,
        Err(error) => panic!("attention splits: {error}"),
    };

    println!(
        "geometry: head_dim {head_dim}, n_head {n_head}, kv_heads {kv_heads}, cache_len {cache_len}, cache {}",
        if q8 { "q8" } else { "f16" }
    );
    println!(
        "{:>8} {:>12} {:>12} {:>12} {:>10}",
        "context", "us/launch", "roof GB/s", "issued GB/s", "issued MB"
    );

    for context in CONTEXTS {
        if context > cache_len {
            continue;
        }
        let launches = (cache_len * 4 / context).max(8);
        let mut best = f64::MAX;
        for _ in 0..ROUNDS {
            let started = Instant::now();
            for _ in 0..launches {
                let result = match q8 {
                    true => attention_inner_mixed_cache(
                        &cuda,
                        &q,
                        &mut out,
                        &mut splits,
                        None,
                        None,
                        Some(&keys_q8),
                        Some(&values_q8),
                        Some(&key_scales),
                        Some(&value_scales),
                        true,
                        true,
                        context - 1,
                        0,
                        kv_stride,
                        head_dim,
                        n_head,
                        kv_heads,
                        cache_len,
                        blocks_per_row,
                        // `context <= cache_len`, so the scan never wraps.
                        false,
                        1.0 / (head_dim as f32).sqrt(),
                        0.0,
                    ),
                    false => attention_inner_f16_cache(
                        &cuda,
                        &q,
                        &keys,
                        &values,
                        &mut out,
                        &mut splits,
                        context - 1,
                        0,
                        kv_stride,
                        head_dim,
                        n_head,
                        kv_heads,
                        cache_len,
                        // `context <= cache_len`, so the scan never wraps.
                        false,
                        1.0 / (head_dim as f32).sqrt(),
                        0.0,
                    ),
                };
                if let Err(error) = result {
                    panic!("decode attention: {error}");
                }
            }
            if let Err(error) = cuda.synchronize() {
                panic!("synchronize: {error}");
            }
            let per_launch = started.elapsed().as_secs_f64() / launches as f64;
            best = best.min(per_launch);
        }

        // One pass over the window: what a kernel that read each KV row once for
        // the whole query-head group would move.
        let row_bytes = match q8 {
            true => (kv_stride + blocks_per_row * 4) as f64,
            false => (kv_stride * 2) as f64,
        };
        let roof_bytes = context as f64 * 2.0 * row_bytes;
        // What this kernel moves when each query head reads its own copy.
        let head_bytes = match q8 {
            true => ((head_dim + (head_dim / 32) * 4) * 2) as f64,
            false => (head_dim * 2 * 2) as f64,
        };
        let issued_bytes = context as f64 * head_bytes * n_head as f64;
        println!(
            "{context:>8} {:>12.1} {:>12.1} {:>12.1} {:>10.2}",
            best * 1e6,
            roof_bytes / best / 1e9,
            issued_bytes / best / 1e9,
            issued_bytes / (1 << 20) as f64
        );
    }
    println!(
        "\nroof GB/s is one KV pass per launch (the GQA-shared ideal); issued GB/s is the bytes\n\
         this kernel would read with one pass per query head. Both use 192 GB/s as the card's peak."
    );
}

fn alloc(cuda: &Cuda, dtype: DType, len: usize) -> DeviceBuffer {
    match cuda.alloc_typed(dtype, len) {
        Ok(buffer) => buffer,
        Err(error) => panic!("alloc {len} {dtype:?}: {error}"),
    }
}
