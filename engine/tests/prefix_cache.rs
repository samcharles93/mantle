//! Shared prefix KV cache parity: a sequence seeded from a cached prefix must
//! produce the same logits as a fresh single-sequence prefill of the whole
//! prompt, and a control that skips the prefix must disagree.

use std::path::{Path, PathBuf};

use mantle_engine::batch_decode::{ContinuousBatcher, PrefixCache, SequenceState};
use mantle_engine::forward::Model as DenseModel;
use mantle_engine::loader::{LoadOptions, load_model};

fn fixture(name: &str) -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("../oracle")
        .join(name)
        .join("tiny-model/tiny.mcf")
}

fn load(name: &str) -> DenseModel {
    DenseModel::new(load_model(fixture(name), 128, &LoadOptions::default()).expect("load"))
        .expect("dense")
}

fn relative(got: &[f32], want: &[f32]) -> f32 {
    let scale = want.iter().fold(0.0f32, |m, v| m.max(v.abs())).max(1e-30);
    mantle_testkit::max_abs_diff_checked(got, want, "logits") / scale
}

#[test]
fn a_seeded_sequence_matches_a_fresh_full_prefill() {
    let prefix: Vec<i32> = vec![2, 3, 4, 5, 6, 7, 8, 9, 10, 11];
    let suffix: Vec<i32> = vec![20, 21, 22, 23];
    let whole: Vec<i32> = [prefix.as_slice(), suffix.as_slice()].concat();

    let mut reference = load("minicpm5_moe");
    let want = reference.prefill(&whole).expect("ref prefill");

    let mut control = load("minicpm5_moe");
    let without_prefix = control.prefill(&suffix).expect("control prefill");

    let mut batcher = ContinuousBatcher::new(load("minicpm5_moe")).expect("batcher");
    let mut probe = SequenceState::new(batcher.model());
    batcher
        .prefill_sequence(&mut probe, &prefix)
        .expect("prefix prefill");
    let mut cache = PrefixCache::new(64);
    cache.observe(batcher.model(), &probe, &prefix, 0);
    assert_eq!(cache.cached_tokens(), prefix.len());

    let (mut seeded, matched) = cache
        .seed(batcher.model(), &whole)
        .expect("prefix hits the cache");
    assert_eq!(matched, prefix.len());
    let got = batcher
        .prefill_sequence(&mut seeded, &whole[matched..])
        .expect("suffix prefill");
    assert_eq!(seeded.position(), whole.len());

    let residual = relative(&got, &want);
    let control_diff = relative(&got, &without_prefix);
    eprintln!("seeded residual {residual:.2e}, control {control_diff:.2e}");
    assert!(
        control_diff > 1e-2,
        "control without the prefix is too close: {control_diff:.2e}"
    );
    assert!(residual < 1e-4, "seeded residual {residual:.2e}");
}

#[test]
fn a_mismatched_or_short_prefix_is_refused() {
    let prefix: Vec<i32> = vec![2, 3, 4, 5, 6, 7, 8, 9, 10, 11];
    let mut batcher = ContinuousBatcher::new(load("minicpm5_moe")).expect("batcher");
    let mut probe = SequenceState::new(batcher.model());
    batcher
        .prefill_sequence(&mut probe, &prefix)
        .expect("prefix prefill");
    let mut cache = PrefixCache::new(64);
    cache.observe(batcher.model(), &probe, &prefix, 0);

    let other: Vec<i32> = vec![30, 31, 32, 33, 34, 35, 36, 37, 38, 39];
    assert!(cache.seed(batcher.model(), &other).is_none());

    let short: Vec<i32> = vec![2, 3, 4, 5, 6, 7];
    assert!(cache.seed(batcher.model(), &short).is_none());

    // A prompt equal to the cached prefix still runs its last token.
    let (_, matched) = cache.seed(batcher.model(), &prefix).expect("prefix reuse");
    assert_eq!(matched, prefix.len() - 1);

    let mut disabled = PrefixCache::new(0);
    disabled.observe(batcher.model(), &probe, &prefix, 0);
    assert_eq!(disabled.cached_tokens(), 0);
    assert!(disabled.seed(batcher.model(), &prefix).is_none());
}

#[test]
fn recurrent_and_indexed_models_stay_uncached() {
    for name in ["lfm2_moe", "qwen3_5", "qwen4_moe"] {
        let prefix: Vec<i32> = vec![2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13];
        let mut batcher = ContinuousBatcher::new(load(name)).expect("batcher");
        let mut probe = SequenceState::new(batcher.model());
        batcher
            .prefill_sequence(&mut probe, &prefix)
            .expect("prefix prefill");
        let mut cache = PrefixCache::new(64);
        cache.observe(batcher.model(), &probe, &prefix, 0);
        assert_eq!(cache.cached_tokens(), 0, "{name} must not be cached");
        assert!(cache.seed(batcher.model(), &prefix).is_none());
    }
}
