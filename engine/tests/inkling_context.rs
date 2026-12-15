//! The context limit on the CPU Inkling driver.
//!
//! Inkling has its own decoder, so the shared `ContextExceeded` check in
//! `Model::run_token_inner` never ran for it: past the limit the cache refused
//! to grow and `AttnCache::store` panicked. These gates hold the driver to the
//! shared contract instead: a refusal, the same wording the serve error map
//! keys on, and no state moved by the refused call.

use std::path::Path;

use mantle_engine::generate::Model as _;
use mantle_engine::inkling::InklingModel;
use mantle_engine::kv::KvDtype;
use mantle_engine::loader::{LoadOptions, load_model};
use mantle_engine::runner::Runner;
use mantle_engine::runtime::Instance;

fn tiny_inkling() -> Instance {
    let path = Path::new(env!("CARGO_MANIFEST_DIR")).join("../oracle/inkling/tiny-model/tiny.mcf");
    let options = LoadOptions {
        build_quant_cache: false,
        cache_type: KvDtype::F32,
        ..LoadOptions::default()
    };
    load_model(&path, 0, &options).expect("load tiny Inkling")
}

#[test]
fn decode_past_the_limit_is_refused_and_moves_nothing() {
    let mut model = InklingModel::new(tiny_inkling(), 1).expect("load");
    let max = model.max_context();
    assert_eq!(max, 64, "fixture geometry");

    for _ in 0..max {
        model.forward_token(1).expect("position inside the limit");
    }
    assert_eq!(model.position(), max);

    let err = model.forward_token(1).expect_err("position at the limit");
    assert!(
        err.contains("context length exceeded"),
        "the serve error map keys on this wording: {err}"
    );
    assert_eq!(model.position(), max, "a refused token leaves the position");

    let again = model.forward_token(1).expect_err("still at the limit");
    assert_eq!(again, err, "the refusal is stable");
}

#[test]
fn prefill_past_the_limit_is_refused_before_any_token_runs() {
    let mut model = InklingModel::new(tiny_inkling(), 1).expect("load");
    let max = model.max_context();

    let over = vec![1i32; max + 1];
    let err = model
        .prefill_chunk_step(&over)
        .expect_err("over-long prompt");
    assert!(err.contains("context length exceeded"), "{err}");
    assert_eq!(model.position(), 0, "no position was consumed");

    let exact = vec![1i32; max];
    model
        .prefill_chunk_step(&exact)
        .expect("prompt that fits exactly");
    assert_eq!(model.position(), max);

    let err = model
        .prefill_chunk_step(&[1])
        .expect_err("one more token past a full context");
    assert!(err.contains("context length exceeded"), "{err}");
    assert_eq!(model.position(), max);
}

#[test]
fn a_prefill_crossing_the_limit_from_a_used_context_is_refused() {
    let mut model = InklingModel::new(tiny_inkling(), 1).expect("load");
    let max = model.max_context();
    model
        .prefill_chunk_step(&vec![1i32; max - 2])
        .expect("fits");

    let err = model
        .prefill_chunk_step(&[1, 1, 1])
        .expect_err("three rows into two positions");
    assert!(err.contains("context length exceeded"), "{err}");
    assert_eq!(model.position(), max - 2);
}

#[test]
fn a_lowered_limit_is_the_limit_decode_and_prefill_enforce() {
    let mut runner = Runner::load_with_passes(tiny_inkling(), 1).expect("load");
    runner.limit_context(4);
    assert_eq!(runner.instance().max_context, 4);

    for _ in 0..4 {
        runner.forward_token(1).expect("inside the lowered limit");
    }
    let err = runner.forward_token(1).expect_err("at the lowered limit");
    assert!(err.contains("context length exceeded"), "{err}");

    let mut runner = Runner::load_with_passes(tiny_inkling(), 1).expect("load");
    runner.limit_context(4);
    runner.prefill(&[1]).expect("one token fits");
    let err = runner
        .prefill(&[1; 4])
        .expect_err("crossing the lowered limit");
    assert!(err.contains("context length exceeded"), "{err}");
}
