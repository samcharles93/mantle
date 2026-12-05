//! Per-token phase profile of the decode path.
//!
//! Loads a model, runs `tokens` decode steps of `forward_token`, and prints the
//! accumulated phase table when `MANTLE_PROFILE=1`. Without the variable it
//! prints only the end-to-end rate, which is the control: the instrumented and
//! uninstrumented runs must agree.
//!
//! Usage: `token_profile <model.mcf> [tokens] [warmup] [prefix] [f32|f16|q8]`
//!
//! `prefix` feeds that many tokens before the counters are reset, so the
//! measured tokens run at a realistic context length.

use std::time::Instant;

use mantle_engine::forward::Model as ForwardModel;
use mantle_engine::kv::KvDtype;
use mantle_engine::loader::{LoadOptions, load_model};

fn main() {
    let path = std::env::args()
        .nth(1)
        .expect("usage: <model.mcf> [tokens]");
    let tokens: usize = std::env::args()
        .nth(2)
        .and_then(|v| v.parse().ok())
        .unwrap_or(128);
    let warmup: usize = std::env::args()
        .nth(3)
        .and_then(|v| v.parse().ok())
        .unwrap_or(8);
    let prefix: usize = std::env::args()
        .nth(4)
        .and_then(|v| v.parse().ok())
        .unwrap_or(0);
    let cache_type = match std::env::args().nth(5).as_deref() {
        Some("f16") => KvDtype::F16,
        Some("q8") => KvDtype::Q8,
        _ => KvDtype::F32,
    };

    // Measurement switch: `MANTLE_CACHE_Q8=1` restores the resident int8 copy
    // so the two q8 layouts can be compared in one binary.
    let cache_q8 = std::env::var("MANTLE_CACHE_Q8").is_ok_and(|v| v != "0");
    let max_context = (prefix + tokens + 8).max(1024);
    let instance = load_model(
        &path,
        max_context,
        &LoadOptions {
            build_quant_cache: true,
            cache_q8,
            cache_type,
            ..LoadOptions::default()
        },
    )
    .expect("load");
    let mut model = ForwardModel::new(instance).expect("model");
    // A token id every vocabulary has, kept fixed so runs are comparable.
    let token = 1000i32;

    for _ in 0..warmup {
        model.forward_token(token).expect("warmup");
    }
    for _ in 0..prefix {
        model.forward_token(token).expect("prefix");
    }
    if prefix > 0 {
        mantle_engine::profile::reset();
    }

    let started = Instant::now();
    for _ in 0..tokens {
        model.forward_token(token).expect("token");
    }
    let elapsed = started.elapsed().as_secs_f64();
    println!(
        "tokens={tokens} prefix={prefix} context={} -> {:.3}s = {:.3} ms/token = {:.2} tok/s",
        prefix + tokens,
        elapsed,
        elapsed * 1e3 / tokens as f64,
        tokens as f64 / elapsed
    );
    mantle_engine::profile::dump(tokens as u64);
}
