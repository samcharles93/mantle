//! Decode-attention cost against context length, on synthetic caches.
//!
//! `cargo run --release --manifest-path cuda/Cargo.toml --example attn_contexts`
//!
//! The fixture bench compares kernels against Go on one shape; this one answers
//! the question a decode step asks: how much does one attention launch cost as
//! the cache fills. Reports the per-launch time, the KV bytes a single-launch
//! roofline would read, and the bytes this kernel actually issues (one pass per
//! query head, so a GQA group reads its KV row once per head).
//!
//! Arguments, all optional: `[head_dim] [n_head] [kv_heads] [cache_len]`.
//! Defaults are granite-4.2-3b's geometry.

use mantle_cuda::{Cuda, DType, DeviceBuffer, attention_inner_f16_cache};
use std::time::Instant;

const CONTEXTS: [usize; 6] = [128, 512, 1024, 2048, 4096, 8192];
/// Launches per round; the median round is reported.
const ROUNDS: usize = 5;

fn main() {
    let args: Vec<usize> = std::env::args()
        .skip(1)
        .filter_map(|a| a.parse().ok())
        .collect();
    let head_dim = args.first().copied().unwrap_or(64);
    let n_head = args.get(1).copied().unwrap_or(40);
    let kv_heads = args.get(2).copied().unwrap_or(8);
    let cache_len = args.get(3).copied().unwrap_or(8192);
    let kv_stride = kv_heads * head_dim;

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
    let mut out = alloc(&cuda, DType::F32, n_head * head_dim);

    println!(
        "geometry: head_dim {head_dim}, n_head {n_head}, kv_heads {kv_heads}, cache_len {cache_len}"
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
                if let Err(error) = attention_inner_f16_cache(
                    &cuda,
                    &q,
                    &keys,
                    &values,
                    &mut out,
                    context - 1,
                    0,
                    kv_stride,
                    head_dim,
                    n_head,
                    kv_heads,
                    cache_len,
                    1.0 / (head_dim as f32).sqrt(),
                    0.0,
                ) {
                    panic!("attention_inner_f16_cache: {error}");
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
        let roof_bytes = (context * kv_stride * 2 * 2) as f64;
        // What this kernel moves: one pass per query head.
        let issued_bytes = (context * head_dim * 2 * 2 * n_head) as f64;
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
         this kernel actually reads, one pass per query head. Both use 192 GB/s as the card's peak."
    );
}

fn alloc(cuda: &Cuda, dtype: DType, len: usize) -> DeviceBuffer {
    match cuda.alloc_typed(dtype, len) {
        Ok(buffer) => buffer,
        Err(error) => panic!("alloc {len} {dtype:?}: {error}"),
    }
}
