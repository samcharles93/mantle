//! Parity verification for GPU continuous batching (`DeviceModel::step_batch`
//! across staggered sequences) against independent single-sequence device runs.

use std::path::Path;

use mantle_cuda::{Cuda, DeviceModel, DeviceOptions, DeviceSequenceState};

fn argmax(logits: &[f32]) -> u32 {
    logits
        .iter()
        .enumerate()
        .max_by(|(_, a), (_, b)| a.total_cmp(b))
        .map(|(idx, _)| idx as u32)
        .unwrap_or(0)
}

fn max_rel_diff(got: &[f32], want: &[f32]) -> f32 {
    let scale = want.iter().fold(0.0f32, |m, v| m.max(v.abs())).max(1e-30);
    mantle_testkit::max_abs_diff_checked(got, want, "logits") / scale
}

#[test]
fn cuda_continuous_batching_staggered_sequences_match_single_sequence_runs() {
    let Ok(cuda) = Cuda::new() else {
        eprintln!(
            "skipping cuda_continuous_batching_staggered_sequences_match_single_sequence_runs: no CUDA device"
        );
        return;
    };
    drop(cuda);

    let path =
        Path::new(env!("CARGO_MANIFEST_DIR")).join("../oracle/minicpm5_moe/tiny-model/tiny.mcf");
    let options = DeviceOptions {
        max_context: 128,
        host_routed_experts: true,
        ..DeviceOptions::default()
    };

    let prompts: Vec<Vec<u32>> = vec![
        vec![2, 3, 4, 5, 6],
        vec![10, 11, 12, 13, 14, 15, 16, 17, 18],
        vec![20, 21, 22, 23, 24, 25, 26, 27, 28, 29, 30, 31, 32],
    ];
    let decode_steps = 8;

    let mut ref_tokens: Vec<Vec<u32>> = Vec::with_capacity(prompts.len());
    let mut ref_last_logits: Vec<Vec<f32>> = Vec::with_capacity(prompts.len());
    for prompt in &prompts {
        let mut model =
            DeviceModel::load(Cuda::new().expect("CUDA"), &path, &options).expect("load ref");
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

    let mut batch_model =
        DeviceModel::load(Cuda::new().expect("CUDA"), &path, &options).expect("load batch");
    assert!(batch_model.supports_continuous_batch());

    let mut seqs: Vec<DeviceSequenceState> = (0..prompts.len())
        .map(|_| DeviceSequenceState::new(&batch_model).expect("seq state"))
        .collect();

    let mut next_toks = Vec::with_capacity(prompts.len());
    for (seq, prompt) in seqs.iter_mut().zip(prompts.iter()) {
        let logits = batch_model
            .prefill_sequence(seq, prompt)
            .expect("seq prefill");
        next_toks.push(argmax(&logits));
    }

    let mut batch_tokens: Vec<Vec<u32>> = vec![Vec::with_capacity(decode_steps); prompts.len()];
    let mut last_logits = Vec::new();
    for step in 0..decode_steps {
        for (i, &tok) in next_toks.iter().enumerate() {
            batch_tokens[i].push(tok);
        }
        let mut seq_refs: Vec<&mut DeviceSequenceState> = seqs.iter_mut().collect();
        let logits_batch = batch_model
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
            "sequence {i} tokens diverged from single-sequence device reference"
        );
        let rel = max_rel_diff(&last_logits[i], &ref_last_logits[i]);
        assert!(
            rel < 5e-3,
            "sequence {i} final logits relative diff {rel} exceeded 5e-3"
        );
    }
}
