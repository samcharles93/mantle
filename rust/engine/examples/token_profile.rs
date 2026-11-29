//! Per-token phase profile of the decode path.
//!
//! Loads a model, runs `tokens` decode steps of `forward_token`, and prints the
//! accumulated phase table when `MANTLE_PROFILE=1`. Without the variable it
//! prints only the end-to-end rate, which is the control: the instrumented and
//! uninstrumented runs must agree.
//!
//! Usage: `token_profile <model.mcf> [tokens] [warmup]`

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

    let instance = load_model(
        &path,
        1024,
        &LoadOptions {
            build_quant_cache: true,
            cache_type: KvDtype::F32,
        },
    )
    .expect("load");
    let mut model = ForwardModel::new(instance).expect("model");
    // A token id every vocabulary has, kept fixed so runs are comparable.
    let token = 1000i32;

    for _ in 0..warmup {
        model.forward_token(token).expect("warmup");
    }
    model.reset();

    let started = Instant::now();
    for _ in 0..tokens {
        model.forward_token(token).expect("token");
    }
    let elapsed = started.elapsed().as_secs_f64();
    println!(
        "{tokens} tokens in {:.3}s = {:.3} ms/token = {:.2} tok/s",
        elapsed,
        elapsed * 1e3 / tokens as f64,
        tokens as f64 / elapsed
    );
    mantle_engine::profile::dump(tokens as u64);
}
