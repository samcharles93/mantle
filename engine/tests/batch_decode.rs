//! Parity verification for continuous batching (`B > 1` concurrent
//! sequences with staggered positions) against independent single-sequence runs.

use std::path::Path;

use mantle_engine::batch_decode::{ContinuousBatcher, SequenceState};
use mantle_engine::forward::Model as DenseModel;
use mantle_engine::loader::{LoadOptions, load_model};

fn argmax(logits: &[f32]) -> i32 {
    logits
        .iter()
        .enumerate()
        .max_by(|(_, a), (_, b)| a.total_cmp(b))
        .map(|(idx, _)| idx as i32)
        .unwrap_or(0)
}

fn max_rel_diff(got: &[f32], want: &[f32]) -> f32 {
    let scale = want.iter().fold(0.0f32, |m, v| m.max(v.abs())).max(1e-30);
    mantle_testkit::max_abs_diff_checked(got, want, "logits") / scale
}

fn assert_staggered_batch_parity(fixture: &str) {
    let path = Path::new(env!("CARGO_MANIFEST_DIR")).join(fixture);

    let prompts = vec![
        vec![2, 3, 4, 5, 6],
        vec![10, 11, 12, 13, 14, 15, 16, 17, 18],
        vec![20, 21, 22, 23, 24, 25, 26, 27, 28, 29, 30, 31, 32],
    ];
    let decode_steps = 12;

    // Ground truth: 3 independent single-sequence models.
    let mut ref_tokens: Vec<Vec<i32>> = Vec::with_capacity(prompts.len());
    let mut ref_last_logits: Vec<Vec<f32>> = Vec::with_capacity(prompts.len());
    for prompt in &prompts {
        let mut model =
            DenseModel::new(load_model(&path, 128, &LoadOptions::default()).expect("load ref"))
                .expect("dense ref");
        let mut logits = model.prefill(prompt).expect("ref prefill");
        let mut generated = Vec::with_capacity(decode_steps);
        for _ in 0..decode_steps {
            let tok = argmax(&logits);
            generated.push(tok);
            logits = model.forward_token(tok).expect("ref forward_token");
        }
        ref_tokens.push(generated);
        ref_last_logits.push(logits);
    }

    // Continuous batcher: 1 shared model, 3 independent SequenceStates.
    let mut batcher = ContinuousBatcher::new(
        DenseModel::new(load_model(&path, 128, &LoadOptions::default()).expect("load batch"))
            .expect("dense batch"),
    )
    .expect("batcher");

    let mut seqs: Vec<SequenceState> = (0..prompts.len())
        .map(|_| SequenceState::new(batcher.model()))
        .collect();

    let mut next_toks = Vec::with_capacity(prompts.len());
    for (seq, prompt) in seqs.iter_mut().zip(prompts.iter()) {
        let logits = batcher.prefill_sequence(seq, prompt).expect("seq prefill");
        next_toks.push(argmax(&logits));
    }

    let mut batch_tokens: Vec<Vec<i32>> = vec![Vec::with_capacity(decode_steps); prompts.len()];
    let mut last_logits = Vec::new();
    for step in 0..decode_steps {
        for (i, &tok) in next_toks.iter().enumerate() {
            batch_tokens[i].push(tok);
        }
        let mut seq_refs: Vec<&mut SequenceState> = seqs.iter_mut().collect();
        let logits_batch = batcher
            .step_batch(&mut seq_refs, &next_toks)
            .expect("step_batch");
        for (i, logits) in logits_batch.iter().enumerate() {
            next_toks[i] = argmax(logits);
        }
        if step + 1 == decode_steps {
            last_logits = logits_batch;
        }
    }

    for i in 0..prompts.len() {
        assert_eq!(
            batch_tokens[i], ref_tokens[i],
            "sequence {i} tokens diverged from single-sequence reference"
        );
        let rel = max_rel_diff(&last_logits[i], &ref_last_logits[i]);
        assert!(
            rel < 1e-4,
            "sequence {i} final logits relative diff {rel} exceeded 1e-4"
        );
    }
}

#[test]
fn continuous_batching_staggered_sequences_match_single_sequence_runs() {
    assert_staggered_batch_parity("../oracle/minicpm5_moe/tiny-model/tiny.mcf");
}

#[test]
fn continuous_batching_hybrid_shortconv_moe_matches_single_sequence_runs() {
    assert_staggered_batch_parity("../oracle/lfm2_moe/tiny-model/tiny.mcf");
}

#[test]
fn continuous_batching_deltanet_hybrid_matches_single_sequence_runs() {
    assert_staggered_batch_parity("../oracle/qwen3_5/tiny-model/tiny.mcf");
}

#[test]
fn continuous_batching_deltanet_moe_matches_single_sequence_runs() {
    assert_staggered_batch_parity("../oracle/qwen3_5_moe/tiny-model/tiny.mcf");
}

/// Residual streams, an n-gram block, indexed attention and DeltaNet layers,
/// each sequence with its own state. The prompts and steps run past the
/// indexer's budget, so later steps attend a per-sequence selection.
#[test]
fn continuous_batching_stream_model_matches_single_sequence_runs() {
    assert_staggered_batch_parity("../oracle/qwen4_moe/tiny-model/tiny.mcf");
}
