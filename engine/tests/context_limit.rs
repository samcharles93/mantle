//! Every architecture with a tiny fixture refuses a token past its context
//! limit, instead of panicking on the KV store.
//!
//! The shared decoder checks the limit in `Model::run_token_inner`; Inkling has
//! its own driver and did not, so the same refusal is a contract every fixture
//! has to honour, not a property of one code path.

use std::path::PathBuf;

use mantle_engine::generate::Model as _;
use mantle_engine::loader::{LoadOptions, load_model};
use mantle_engine::runner::Runner;

fn fixtures() -> Vec<(&'static str, PathBuf)> {
    let root = PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../oracle");
    vec![
        ("inkling", root.join("inkling/tiny-model/tiny.mcf")),
        ("lfm2_moe", root.join("lfm2_moe/tiny-model/tiny.mcf")),
        (
            "minicpm5_moe",
            root.join("minicpm5_moe/tiny-model/tiny.mcf"),
        ),
        ("qwen3_5", root.join("qwen3_5/tiny-model/tiny.mcf")),
        ("qwen3_5_moe", root.join("qwen3_5_moe/tiny-model/tiny.mcf")),
        ("qwen4_moe", root.join("qwen4_moe/tiny-model/tiny.mcf")),
    ]
}

fn load_runner(path: &PathBuf) -> Runner {
    let instance = load_model(path, 0, &LoadOptions::default()).expect("load tiny fixture");
    Runner::load_with_passes(instance, 1).expect("load runner")
}

#[test]
fn every_tiny_fixture_refuses_decode_past_its_context_limit() {
    for (name, path) in fixtures() {
        let mut runner = load_runner(&path);
        let max = runner.instance().max_context;
        assert!(max > 0, "{name}: fixture has a context limit");

        for _ in 0..max {
            runner
                .forward_token(1)
                .unwrap_or_else(|err| panic!("{name}: inside the limit: {err}"));
        }
        let err = runner
            .forward_token(1)
            .expect_err("a token at the limit must be refused");
        assert!(
            err.contains("context length exceeded"),
            "{name}: the refusal must carry the shared wording, got: {err}"
        );
        let again = runner.forward_token(1).expect_err("still at the limit");
        assert_eq!(again, err, "{name}: the refusal is stable");
    }
}

#[test]
fn oversized_prefill_reports_the_requested_last_position_without_advancing() {
    let path =
        PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../oracle/lfm2_moe/tiny-model/tiny.mcf");
    let mut runner = load_runner(&path);
    runner.limit_context(4);
    runner.forward_token(1).unwrap();
    let err = runner.prefill(&[1; 5]).unwrap_err();
    assert_eq!(err, "context length exceeded: 5 >= 4");
    runner.prefill(&[1; 3]).expect("remaining space is intact");
}

#[test]
fn every_tiny_fixture_refuses_a_prompt_past_its_context_limit() {
    for (name, path) in fixtures() {
        let mut runner = load_runner(&path);
        let max = runner.instance().max_context;
        let over = vec![1i32; max + 1];
        let err = runner
            .prefill(&over)
            .expect_err("an over-long prompt must be refused");
        assert!(
            err.contains("context length exceeded"),
            "{name}: the refusal must carry the shared wording, got: {err}"
        );
    }
}

#[test]
fn every_tiny_fixture_lowers_context_without_raising_it() {
    for (name, path) in fixtures() {
        let mut runner = load_runner(&path);
        let max = runner.instance().max_context;

        runner.limit_context(0);
        assert_eq!(runner.instance().max_context, 1, "{name}: zero clamps");
        runner.limit_context(max);
        assert_eq!(
            runner.instance().max_context,
            1,
            "{name}: a later limit cannot raise"
        );
    }
}
