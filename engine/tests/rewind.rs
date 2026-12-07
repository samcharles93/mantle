//! Rewinding keeps a prefix of the KV cache, so a prompt that changes partway
//! prefills only its tail. The tail's logits must match a fresh prefill of the
//! whole prompt, and must not match running the tail on top of the old one,
//! which is what a rewind that failed to move the position would do.
//!
//! The tiny MiniCPM5 checkpoint is attention-only, so it rewinds. The tiny
//! LFM2-MoE checkpoint has short-conv layers, whose state has already absorbed
//! the dropped tokens, so it refuses. Neither checkpoint has a sliding window;
//! the wrapped-ring refusal is covered with a window set on the MiniCPM5 layers.

use std::path::{Path, PathBuf};

use mantle_engine::generate::Model;
use mantle_engine::kv::AttnCache;
use mantle_engine::loader::{LoadOptions, load_model};
use mantle_engine::runner::Runner;
use mantle_engine::runtime::Instance;

const CONTEXT: usize = 64;

fn fixture(name: &str) -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("../oracle")
        .join(name)
        .join("tiny-model/tiny.mcf")
}

fn load(name: &str) -> Instance {
    load_model(fixture(name), CONTEXT, &LoadOptions::default()).expect("load")
}

fn tokens(seed: i32, n: i32) -> Vec<i32> {
    (0..n).map(|i| (seed + i * 7) % 60 + 2).collect()
}

/// Largest absolute difference over the largest reference magnitude.
fn relative(got: &[f32], want: &[f32]) -> f32 {
    let scale = want.iter().fold(0.0f32, |m, v| m.max(v.abs())).max(1e-30);
    mantle_testkit::max_abs_diff_checked(got, want, "logits") / scale
}

#[test]
fn a_rewound_prefill_matches_a_fresh_one() {
    let (kept, dropped, tail) = (tokens(1, 12), tokens(30, 10), tokens(50, 8));

    let mut fresh = Runner::load(load("minicpm5_moe")).expect("model");
    let want = fresh
        .prefill(&[kept.as_slice(), &tail].concat())
        .expect("fresh prefill");

    let mut rewound = Runner::load(load("minicpm5_moe")).expect("model");
    rewound
        .prefill(&[kept.as_slice(), &dropped].concat())
        .expect("first prefill");
    assert!(
        rewound.rewind(kept.len()),
        "an attention-only model rewinds"
    );
    let got = rewound.prefill(&tail).expect("tail prefill");

    let mut stale = Runner::load(load("minicpm5_moe")).expect("model");
    stale
        .prefill(&[kept.as_slice(), &dropped].concat())
        .expect("first prefill");
    let wrong = stale.prefill(&tail).expect("stale tail");

    let residual = relative(&got, &want);
    let without_rewind = relative(&wrong, &want);
    eprintln!("rewound {residual:.2e}, without the rewind {without_rewind:.2e}");
    assert!(residual < 1e-5, "rewound residual {residual:.2e}");
    assert!(
        without_rewind > 1e-2,
        "the check cannot tell: {without_rewind:.2e}"
    );

    // A position past the current one is not a rewind.
    assert!(!rewound.rewind(kept.len() + tail.len() + 1));
}

#[test]
fn a_recurrent_model_refuses_to_rewind() {
    let mut model = Runner::load(load("lfm2_moe")).expect("model");
    model.prefill(&tokens(1, 12)).expect("prefill");
    assert!(!model.rewind(4), "short-conv state has no earlier copy");
}

/// A sliding-window ring of `window` rows on every layer.
fn windowed(window: usize) -> Instance {
    let mut instance = load("minicpm5_moe");
    let dtype = instance.config.cache_type;
    for layer in &mut instance.layers {
        layer.attn_type = "sliding_attention".to_string();
        layer.attn_window = window;
        layer.attn_cache = AttnCache::new(dtype, layer.kv_stride(), window);
    }
    instance
}

#[test]
fn a_wrapped_ring_refuses_to_rewind() {
    let mut within = Runner::load(windowed(8)).expect("model");
    within.prefill(&tokens(1, 8)).expect("prefill");
    assert!(within.rewind(4), "nothing overwritten yet");

    let mut wrapped = Runner::load(windowed(8)).expect("model");
    wrapped.prefill(&tokens(1, 9)).expect("prefill");
    assert!(!wrapped.rewind(4), "position 8 overwrote position 0's slot");
}
