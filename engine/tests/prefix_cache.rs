//! Shared prefix KV cache parity: a sequence seeded from a cached prefix must
//! produce the same logits as a fresh single-sequence prefill of the whole
//! prompt, and a control that skips the prefix must disagree.

use std::path::{Path, PathBuf};

use mantle_engine::batch_decode::{ContinuousBatcher, PrefixCache, SequenceState};
use mantle_engine::forward::Model as DenseModel;
use mantle_engine::kv::{AttnCache, KvDtype};
use mantle_engine::loader::{LoadOptions, load_model};

fn fixture(name: &str) -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("../oracle")
        .join(name)
        .join("tiny-model/tiny.mcf")
}

fn load_with(name: &str, cache_type: KvDtype) -> DenseModel {
    let options = LoadOptions {
        cache_type,
        ..LoadOptions::default()
    };
    DenseModel::new(load_model(fixture(name), 128, &options).expect("load")).expect("dense")
}

fn load(name: &str) -> DenseModel {
    load_with(name, KvDtype::F32)
}

fn relative(got: &[f32], want: &[f32]) -> f32 {
    let scale = want.iter().fold(0.0f32, |m, v| m.max(v.abs())).max(1e-30);
    mantle_testkit::max_abs_diff_checked(got, want, "logits") / scale
}

fn check_seeded_parity(cache_type: KvDtype) {
    let prefix: Vec<i32> = vec![2, 3, 4, 5, 6, 7, 8, 9, 10, 11];
    let suffix: Vec<i32> = vec![20, 21, 22, 23];
    let whole: Vec<i32> = [prefix.as_slice(), suffix.as_slice()].concat();

    let mut reference = load_with("minicpm5_moe", cache_type);
    let want = reference.prefill(&whole).expect("ref prefill");

    let mut control = load_with("minicpm5_moe", cache_type);
    let without_prefix = control.prefill(&suffix).expect("control prefill");

    let mut batcher =
        ContinuousBatcher::new(load_with("minicpm5_moe", cache_type)).expect("batcher");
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
    eprintln!("{cache_type:?}: seeded residual {residual:.2e}, control {control_diff:.2e}");
    assert!(
        control_diff > 1e-2,
        "control without the prefix is too close: {control_diff:.2e}"
    );
    assert!(residual < 1e-4, "seeded residual {residual:.2e}");
}

#[test]
fn a_seeded_sequence_matches_a_fresh_full_prefill() {
    check_seeded_parity(KvDtype::F32);
    check_seeded_parity(KvDtype::F16);
}

#[test]
fn a_live_solo_prefill_seeds_the_same_prefix() {
    let prefix: Vec<i32> = vec![2, 3, 4, 5, 6, 7, 8, 9, 10, 11];
    let suffix: Vec<i32> = vec![20, 21, 22, 23];
    let whole: Vec<i32> = [prefix.as_slice(), suffix.as_slice()].concat();

    let mut reference = load("minicpm5_moe");
    let want = reference.prefill(&whole).expect("ref prefill");

    let mut live = load("minicpm5_moe");
    live.prefill(&prefix).expect("live prefix prefill");
    let mut cache = PrefixCache::new(64);
    cache.observe_live(&live, &prefix, 0);
    assert_eq!(cache.cached_tokens(), prefix.len());

    let mut batcher = ContinuousBatcher::new(live).expect("batcher");
    let (mut seeded, matched) = cache
        .seed(batcher.model(), &whole)
        .expect("prefix hits the live cache");
    assert_eq!(matched, prefix.len());
    let got = batcher
        .prefill_sequence(&mut seeded, &whole[matched..])
        .expect("suffix prefill");
    let residual = relative(&got, &want);
    eprintln!("live seeded residual {residual:.2e}");
    assert!(residual < 1e-4, "live seeded residual {residual:.2e}");
}

#[test]
fn multi_entry_lru_retains_tenants_evicts_oldest_and_picks_longest_match() {
    let first: Vec<i32> = vec![2, 3, 4, 5, 6, 7, 8, 9, 10, 11];
    let second: Vec<i32> = vec![30, 31, 32, 33, 34, 35, 36, 37, 38, 39];
    let third: Vec<i32> = vec![50, 51, 52, 53, 54, 55, 56, 57, 58, 59];
    let mut batcher = ContinuousBatcher::new(load("minicpm5_moe")).expect("batcher");

    let mut p1 = SequenceState::new(batcher.model());
    batcher.prefill_sequence(&mut p1, &first).expect("first");
    let mut p2 = SequenceState::new(batcher.model());
    batcher.prefill_sequence(&mut p2, &second).expect("second");
    let mut p3 = SequenceState::new(batcher.model());
    batcher.prefill_sequence(&mut p3, &third).expect("third");

    // Budget fits two 10-token entries (20 tokens), not three (30 tokens).
    let mut cache = PrefixCache::new(22);
    cache.observe(batcher.model(), &p1, &first, 0);
    assert_eq!(cache.entry_count(), 1);
    assert_eq!(cache.cached_tokens(), first.len());

    // A warm hit that does not extend any cached entry skips copying.
    cache.observe(batcher.model(), &p2, &second, 16);
    assert_eq!(cache.entry_count(), 1);
    assert!(cache.seed(batcher.model(), &second).is_none());

    // A miss adds the second tenant alongside the first.
    cache.observe(batcher.model(), &p2, &second, 0);
    assert_eq!(cache.entry_count(), 2);
    assert_eq!(cache.cached_tokens(), first.len() + second.len());

    // Touch `first` so `second` becomes the LRU entry.
    let (_, matched1) = cache.seed(batcher.model(), &first).expect("first seeds");
    assert_eq!(matched1, first.len() - 1);

    // Adding `third` overflows 22 tokens and evicts `second` (LRU), keeping
    // `first` and `third`.
    cache.observe(batcher.model(), &p3, &third, 0);
    assert_eq!(cache.entry_count(), 2);
    assert!(cache.seed(batcher.model(), &second).is_none());
    let (_, m1) = cache.seed(batcher.model(), &first).expect("first kept");
    let (_, m3) = cache.seed(batcher.model(), &third).expect("third kept");
    assert_eq!(m1, first.len() - 1);
    assert_eq!(m3, third.len() - 1);

    // Longest-prefix selection: when a longer prefix shares a base with a
    // shorter one, `seed` picks the longer match.
    let mut wide = PrefixCache::new(64);
    let long: Vec<i32> = vec![2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15];
    let mut p_long = SequenceState::new(batcher.model());
    batcher.prefill_sequence(&mut p_long, &long).expect("long");
    wide.observe(batcher.model(), &p1, &first, 0);
    wide.observe(batcher.model(), &p_long, &long, first.len());
    // Upgrading in place replaces `first` with `long` without duplicating.
    assert_eq!(wide.entry_count(), 1);
    assert_eq!(wide.cached_tokens(), long.len());
    let query: Vec<i32> = [long.as_slice(), &[99]].concat();
    let (_, matched) = wide.seed(batcher.model(), &query).expect("long matches");
    assert_eq!(matched, long.len());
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
fn recurrent_and_indexed_models_reuse_exact_prefix_snapshots_and_refuse_partial() {
    let prefix: Vec<i32> = vec![2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13];
    let suffix: Vec<i32> = vec![20, 21, 22, 23];
    let whole: Vec<i32> = [prefix.as_slice(), suffix.as_slice()].concat();
    // Shares 10 tokens (< prefix.len()) then diverges: cannot slice recurrent state.
    let partial: Vec<i32> = [prefix[..10].as_ref(), &[99, 100, 101]].concat();

    for name in ["lfm2_moe", "qwen3_5", "qwen3_5_moe", "qwen4_moe"] {
        let mut reference = load(name);
        let want = reference.prefill(&whole).expect("ref prefill");

        let mut control = load(name);
        let without_prefix = control.prefill(&suffix).expect("control prefill");

        let mut batcher = ContinuousBatcher::new(load(name)).expect("batcher");
        let mut probe = SequenceState::new(batcher.model());
        batcher
            .prefill_sequence(&mut probe, &prefix)
            .expect("prefix prefill");
        let mut cache = PrefixCache::new(64);
        cache.observe(batcher.model(), &probe, &prefix, 0);
        assert_eq!(cache.cached_tokens(), prefix.len(), "{name} should cache");

        // Partial prefix (shorter than snapshot) and exact-length prompt (no
        // trailing token left for logits) must both be refused.
        assert!(
            cache.seed(batcher.model(), &partial).is_none(),
            "{name} must refuse partial prefix"
        );
        assert!(
            cache.seed(batcher.model(), &prefix).is_none(),
            "{name} must refuse prompt equal to snapshot"
        );

        // Exact prefix continuation reuses the snapshot and matches fresh prefill.
        let (mut seeded, matched) = cache
            .seed(batcher.model(), &whole)
            .expect("exact prefix must hit");
        assert_eq!(matched, prefix.len());
        let got = batcher
            .prefill_sequence(&mut seeded, &whole[matched..])
            .expect("suffix prefill");
        let residual = relative(&got, &want);
        let control_diff = relative(&got, &without_prefix);
        eprintln!("{name}: recurrent seeded residual {residual:.2e}, control {control_diff:.2e}");
        assert!(
            control_diff > 1e-2,
            "{name} control too close: {control_diff:.2e}"
        );
        assert!(
            residual < 1e-4,
            "{name} seeded residual too large: {residual:.2e}"
        );
    }
}

#[test]
fn a_sliding_window_model_reuses_exact_wrapped_ring_snapshot() {
    // Prefix of 12 tokens wraps an 8-slot sliding window ring.
    let prefix: Vec<i32> = vec![2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13];
    let suffix: Vec<i32> = vec![20, 21, 22];
    let whole: Vec<i32> = [prefix.as_slice(), suffix.as_slice()].concat();

    let make_windowed = || {
        let mut instance = load_model(fixture("minicpm5_moe"), 128, &LoadOptions::default())
            .expect("load instance");
        let dtype = instance.config.cache_type;
        for layer in &mut instance.layers {
            layer.attn_type = "sliding_attention".to_string();
            layer.attn_window = 8;
            layer.attn_cache = AttnCache::new(dtype, layer.kv_stride(), 8);
        }
        DenseModel::new(instance).expect("windowed dense")
    };

    let mut reference = make_windowed();
    let want = reference.prefill(&whole).expect("ref prefill");

    let mut control = make_windowed();
    let without_prefix = control.prefill(&suffix).expect("control prefill");

    let mut batcher = ContinuousBatcher::new(make_windowed()).expect("windowed batcher");
    let mut probe = SequenceState::new(batcher.model());
    batcher
        .prefill_sequence(&mut probe, &prefix)
        .expect("prefix prefill");
    let mut cache = PrefixCache::new(64);
    cache.observe(batcher.model(), &probe, &prefix, 0);
    assert_eq!(cache.cached_tokens(), prefix.len());

    // Partial prefix before wrap is refused.
    let partial: Vec<i32> = [prefix[..10].as_ref(), &[99, 100]].concat();
    assert!(cache.seed(batcher.model(), &partial).is_none());

    // Exact wrapped ring snapshot matches fresh full prefill.
    let (mut seeded, matched) = cache
        .seed(batcher.model(), &whole)
        .expect("wrapped ring snapshot must hit");
    assert_eq!(matched, prefix.len());
    let got = batcher
        .prefill_sequence(&mut seeded, &whole[matched..])
        .expect("suffix prefill");
    let residual = relative(&got, &want);
    let control_diff = relative(&got, &without_prefix);
    eprintln!("windowed: seeded residual {residual:.2e}, control {control_diff:.2e}");
    assert!(
        control_diff > 1e-2,
        "windowed control too close: {control_diff:.2e}"
    );
    assert!(
        residual < 1e-4,
        "windowed seeded residual too large: {residual:.2e}"
    );
}

#[test]
fn a_rewind_before_the_window_wraps_drops_abandoned_checkpoints() {
    let mut instance =
        load_model(fixture("minicpm5_moe"), 128, &LoadOptions::default()).expect("load instance");
    let dtype = instance.config.cache_type;
    for layer in &mut instance.layers {
        layer.attn_type = "sliding_attention".to_string();
        layer.attn_window = 32;
        layer.attn_cache = AttnCache::new(dtype, layer.kv_stride(), 32);
    }
    let mut model = DenseModel::new(instance).expect("windowed dense");

    let branch_a: Vec<i32> = (2..=21).collect();
    model.prefill(&branch_a[..12]).expect("branch a prefix");
    model.checkpoint();
    model.prefill(&branch_a[12..]).expect("branch a suffix");
    assert_eq!(model.position(), 20);

    // Unwrapped fast-path rewind: the checkpoint at 12 belongs to branch A.
    assert_eq!(model.rewind_to(5), Some(5));

    // Branch B runs past the 32-token window, so later rewinds consult checkpoints.
    let branch_b: Vec<i32> = (2..37).collect();
    model.prefill(&branch_b).expect("branch b");
    assert_eq!(model.position(), 40);

    // No checkpoint on branch B exists at or before 15; the branch-A checkpoint
    // at 12 must have been dropped by the rewind to 5.
    assert_eq!(
        model.rewind_to(15),
        None,
        "rewind restored a checkpoint from the abandoned branch"
    );
}
