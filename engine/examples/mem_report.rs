//! Resident-memory report for a loaded model, split by where the pages live.
//!
//! Prints `/proc/self/smaps_rollup` after load, which separates file-backed
//! pages (the mapping can be dropped under pressure) from anonymous ones (the
//! heap cannot). `--cache-q8` builds the resident int8 `q8` copy, which is the
//! duplicate this exists to measure.
//!
//! Usage: `mem_report <model.mcf> [--cache-q8] [--tokens N]`

use mantle_engine::forward::Model as ForwardModel;
use mantle_engine::kv::KvDtype;
use mantle_engine::loader::{LoadOptions, load_model};

fn main() {
    let args: Vec<String> = std::env::args().skip(1).collect();
    let path = args
        .first()
        .expect("usage: <model.mcf> [--cache-q8]")
        .clone();
    let cache_q8 = args.iter().any(|a| a == "--cache-q8");
    let tokens: usize = args
        .iter()
        .position(|a| a == "--tokens")
        .and_then(|i| args.get(i + 1))
        .and_then(|v| v.parse().ok())
        .unwrap_or(0);
    let prefill: Option<usize> = args
        .iter()
        .position(|a| a == "--prefill")
        .and_then(|i| args.get(i + 1))
        .and_then(|v| v.parse().ok());

    let instance = load_model(
        &path,
        tokens + prefill.unwrap_or(0) + 32,
        &LoadOptions {
            build_quant_cache: true,
            cache_q8,
            cache_type: KvDtype::F32,
            ..LoadOptions::default()
        },
    )
    .expect("load");
    let mut model = ForwardModel::new(instance).expect("model");
    for _ in 0..tokens {
        model.forward_token(1000).expect("token");
    }

    let file = std::fs::read_to_string("/proc/self/smaps_rollup").expect("smaps_rollup");
    let get = |key: &str| -> Option<f64> {
        file.lines()
            .find(|l| l.starts_with(key))
            .and_then(|l| l.split_whitespace().nth(1))
            .and_then(|v| v.parse::<f64>().ok())
            .map(|kb| kb / 1e6)
    };
    let size = std::fs::metadata(&path).map(|m| m.len()).unwrap_or(0) as f64 / 1e9;
    println!(
        "{:<34} file={:.2}GB cache_q8={} tokens={}",
        path.rsplit('/').next().unwrap_or(&path),
        size,
        cache_q8,
        tokens
    );
    let (rss, pss) = (get("Rss:").unwrap_or(0.0), get("Pss:").unwrap_or(0.0));
    let anon = get("Anonymous:").unwrap_or(0.0);
    let priv_dirty = get("Private_Dirty:").unwrap_or(0.0);
    let priv_clean = get("Private_Clean:").unwrap_or(0.0);
    let pss_file = get("Pss_File:").unwrap_or(0.0);
    let pss_anon = get("Pss_Anon:").unwrap_or(0.0);
    println!(
        "  rss={rss:.2}GB pss={pss:.2}GB  anonymous(heap)={anon:.2}GB  \
         private_dirty={priv_dirty:.2}GB private_clean={priv_clean:.2}GB"
    );
    println!("  pss_file={pss_file:.2}GB  pss_anon={pss_anon:.2}GB");
    // Whether the batched prefill path can run, and why not when it cannot.
    println!("  can_batch(64)={}", model.can_batch(64));
    if let Some(n) = prefill {
        let probe = vec![1000i32; n];
        let started = std::time::Instant::now();
        let logits = model.prefill(&probe).expect("prefill");
        let secs = started.elapsed().as_secs_f64();
        let stats = model.prefill_stats();
        println!(
            "  prefill {n} tokens: {:.1} ms = {:.1} tok/s batched={} reason={:?}",
            secs * 1e3,
            n as f64 / secs,
            stats.batched,
            stats.fallback_reason
        );
        // A bit hash of the final logits, so the two weight arrangements can be
        // compared through the batched path as well as through `forward_token`.
        let mut hash = 0xcbf2_9ce4_8422_2325u64;
        for v in &logits {
            for byte in v.to_bits().to_le_bytes() {
                hash ^= u64::from(byte);
                hash = hash.wrapping_mul(0x0000_0100_0000_01b3);
            }
        }
        println!("  prefill logits fnv={hash:016x}");
    }
}
