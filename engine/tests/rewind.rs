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

fn check_checkpoint_rewind_cpu(label: &str, make_instance: impl Fn() -> Instance, tol: f32) {
    let (kept, dropped, tail) = (tokens(3, 12), tokens(29, 10), tokens(47, 8));

    let mut fresh = Runner::load(make_instance()).expect("fresh");
    let want = fresh
        .prefill(&[kept.as_slice(), &tail].concat())
        .expect("fresh prefill");

    let mut model = Runner::load(make_instance()).expect("model");
    assert!(model.needs_checkpoint(), "{label} needs checkpoint");
    model.prefill(&kept).expect("kept prefill");
    model.checkpoint();
    model.prefill(&dropped).expect("dropped prefill");
    assert_eq!(model.rewind_to(kept.len() + 3), Some(kept.len()));
    let got = model.prefill(&tail).expect("tail prefill");

    let mut stale = Runner::load(make_instance()).expect("stale");
    stale
        .prefill(&[kept.as_slice(), &dropped].concat())
        .expect("stale prefill");
    let wrong = stale.prefill(&tail).expect("stale tail");

    let residual = relative(&got, &want);
    let without_rewind = relative(&wrong, &want);
    eprintln!("{label}: checkpoint rewind {residual:.2e}, stale {without_rewind:.2e}");
    assert!(residual < tol, "{label}: residual {residual:.2e}");
    assert!(
        without_rewind > 1e-2,
        "{label}: check cannot discriminate ({without_rewind:.2e})"
    );
}

#[test]
fn checkpoints_enable_rewind_for_recurrent_qsa_and_wrapped_ring_cpu() {
    check_checkpoint_rewind_cpu("lfm2_moe", || load("lfm2_moe"), 1e-5);
    check_checkpoint_rewind_cpu("qwen4_moe", || load("qwen4_moe"), 1e-5);
    check_checkpoint_rewind_cpu("windowed(8)", || windowed(8), 1e-5);
}

#[test]
fn excise_kv_compacts_attention_tail_and_refuses_sink_or_stateful_models() {
    let prefix = tokens(1, 6);
    let dropped = tokens(20, 8);
    let tail = tokens(40, 6);
    let query = tokens(55, 1);

    let mut model = Runner::load(load("minicpm5_moe")).expect("model");
    model
        .prefill(&[prefix.as_slice(), &dropped, &tail].concat())
        .expect("prefill");

    // Sink protection (< 4 tokens) and invalid ranges must be refused.
    assert!(!model.excise_kv(0, 4), "sink tokens must not be excised");
    assert!(!model.excise_kv(3, 6), "cut_start < 4 must be refused");
    assert!(!model.excise_kv(6, 6), "empty cut must be refused");
    assert!(!model.excise_kv(6, 25), "cut past pos must be refused");

    assert!(
        model.excise_kv(prefix.len(), prefix.len() + dropped.len()),
        "attention-only model supports mid-history RoPE-shifted excision"
    );
    let excised_logits = model.prefill(&query).expect("query after excise");
    assert!(excised_logits.iter().all(|v| v.is_finite()));

    // Verify excision changed the effective cache relative to leaving `dropped` in place.
    let mut unexcised = Runner::load(load("minicpm5_moe")).expect("unexcised");
    unexcised
        .prefill(&[prefix.as_slice(), &dropped, &tail].concat())
        .expect("prefill");
    let unexcised_logits = unexcised.prefill(&query).expect("unexcised query");
    let diff = relative(&excised_logits, &unexcised_logits);
    assert!(
        diff > 1e-3,
        "excised logits did not diverge from unexcised cache ({diff:.2e})"
    );

    // Stateful and sliding-window models refuse excision and fall back to checkpoints.
    for (label, instance) in [
        ("lfm2_moe", load("lfm2_moe")),
        ("qwen4_moe", load("qwen4_moe")),
        ("windowed(8)", windowed(8)),
    ] {
        let mut m = Runner::load(instance).expect("stateful");
        m.prefill(&tokens(1, 12)).expect("prefill");
        assert!(
            !m.excise_kv(4, 8),
            "{label} must refuse KV excision when stateful/windowed"
        );
    }
}
