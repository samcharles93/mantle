//! KV cache sizing on loaded models, the numbers context fitting is built on.
//!
//! Expected byte counts are worked out by hand from each model's geometry, so
//! a change that miscounts a window, a dtype, a loop pass or the K and V halves
//! shows up as a wrong number rather than a matching recomputation.

use std::path::Path;

use mantle_engine::kv::KvDtype;
use mantle_engine::loader::{LoadOptions, load_model};
use mantle_engine::runner::Runner;
use mantle_engine::runtime::{Instance, largest_context_within};

fn load(path: &Path, cache_type: KvDtype) -> Instance {
    let options = LoadOptions {
        build_quant_cache: false,
        cache_type,
        ..LoadOptions::default()
    };
    load_model(path, 0, &options).expect("load")
}

fn tiny_inkling() -> Instance {
    let path = Path::new(env!("CARGO_MANIFEST_DIR")).join("../oracle/inkling/tiny-model/tiny.mcf");
    load(&path, KvDtype::F32)
}

/// The tiny Inkling checkpoint: 12 layers with a 32-element f32 KV row
/// (32 x 4 bytes x K and V = 256 bytes per position per cache), layers 3..9
/// looped, 64 positions. Its execution plan holds one cache per layer per
/// visit and does not cap its sliding layers at the window.
#[test]
fn inkling_counts_one_cache_per_layer_per_visit() {
    let instance = tiny_inkling();
    assert_eq!(instance.max_context, 64);
    assert!(instance.config.loop_passes_max >= 2, "fixture loops");
    // The layers own no caches; the driver does.
    assert_eq!(instance.kv_cache_bytes(64), Some(0));

    let one = Runner::load_with_passes(tiny_inkling(), 1).expect("one pass");
    assert_eq!(one.kv_cache_bytes(1), Some(12 * 256));
    assert_eq!(one.kv_cache_bytes(64), Some(12 * 256 * 64));
    // No cache grows past its length.
    assert_eq!(one.kv_cache_bytes(10_000), one.kv_cache_bytes(64));

    // A second pass revisits the 6 looped layers, each with its own cache.
    let two = Runner::load_with_passes(tiny_inkling(), 2).expect("two passes");
    assert_eq!(two.kv_cache_bytes(64), Some(18 * 256 * 64));
}

#[test]
fn largest_context_is_the_last_one_inside_the_budget() {
    let runner = Runner::load_with_passes(tiny_inkling(), 1).expect("load");
    let max = runner.instance().max_context;
    let bytes = |context| runner.kv_cache_bytes(context);
    let at = |context| bytes(context).unwrap();
    let fit = |budget| largest_context_within(max, budget, bytes);

    assert_eq!(fit(usize::MAX), Some(64));
    assert_eq!(fit(at(64)), Some(64));
    assert_eq!(fit(at(64) - 1), Some(63));
    assert_eq!(fit(at(20)), Some(20));
    assert_eq!(fit(at(21) - 1), Some(20));
    assert_eq!(fit(at(1)), Some(1));
    assert_eq!(fit(at(1) - 1), None);
    assert_eq!(largest_context_within(0, usize::MAX, bytes), None);
}

#[test]
fn a_lowered_limit_bounds_the_runner_and_never_raises() {
    let mut runner = Runner::load_with_passes(tiny_inkling(), 1).expect("load");
    runner.limit_context(20);
    assert_eq!(runner.instance().max_context, 20);
    runner.limit_context(40);
    assert_eq!(runner.instance().max_context, 20, "a limit only lowers");
}

/// gemma-3-270m-it: 18 layers, 15 sliding (512-position window) and 3 full,
/// one KV head of 256 dimensions. F16 is 256 x 2 x 2 = 1024 bytes per position
/// per layer; Q8 is (256 + 8 scales x 4) x 2 = 576.
#[cfg(feature = "full-parity")]
#[test]
fn gemma3_caps_sliding_layers_at_the_window() {
    let path = mantle_testkit::model_dir().join("gemma-3-270m-it.mcf");
    if !path.exists() {
        mantle_testkit::skip!("skip: {} not present", path.display());
        return;
    }
    let f16 = load(&path, KvDtype::F16);
    assert_eq!(f16.max_context, 32768);
    assert_eq!(f16.kv_cache_bytes(100), Some(18 * 100 * 1024));
    assert_eq!(f16.kv_cache_bytes(512), Some(18 * 512 * 1024));
    assert_eq!(
        f16.kv_cache_bytes(32768),
        Some(15 * 512 * 1024 + 3 * 32768 * 1024)
    );

    let q8 = load(&path, KvDtype::Q8);
    assert_eq!(
        q8.kv_cache_bytes(32768),
        Some(15 * 512 * 576 + 3 * 32768 * 576)
    );
}
