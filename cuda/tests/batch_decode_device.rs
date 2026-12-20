//! Parity verification for GPU continuous batching (`DeviceModel::step_batch`
//! across staggered sequences) against independent single-sequence device runs,
//! covering attention-only, short-conv (LFM2/LFM3), Gated DeltaNet (Qwen3.5),
//! and QSA / n-gram / multi-stream (Qwen4).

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

fn assert_staggered_batch_parity(
    label: &str,
    path: &Path,
    options: &DeviceOptions,
    prompts: &[Vec<u32>],
    decode_steps: usize,
    rel_bound: f32,
    check_reset: bool,
) {
    let Ok(cuda) = Cuda::new() else {
        eprintln!("skipping {label}: no CUDA device");
        return;
    };
    drop(cuda);
    let _gpu_guard = mantle_testkit::gpu_lock();

    let mut ref_model =
        DeviceModel::load(Cuda::new().expect("CUDA"), path, options).expect("load ref");
    let mut ref_tokens: Vec<Vec<u32>> = Vec::with_capacity(prompts.len());
    let mut ref_last_logits: Vec<Vec<f32>> = Vec::with_capacity(prompts.len());
    for prompt in prompts {
        ref_model.reset().expect("ref reset");
        let mut logits = ref_model.prefill(prompt).expect("ref prefill");
        let mut generated = Vec::with_capacity(decode_steps);
        for _ in 0..decode_steps {
            let tok = argmax(&logits);
            generated.push(tok);
            logits = ref_model.forward_token(tok).expect("ref forward_token");
        }
        ref_tokens.push(generated);
        ref_last_logits.push(logits);
    }
    drop(ref_model);

    let mut batch_model =
        DeviceModel::load(Cuda::new().expect("CUDA"), path, options).expect("load batch");
    assert!(
        batch_model.supports_continuous_batch(),
        "{label}: expected supports_continuous_batch() == true"
    );

    let mut seqs: Vec<DeviceSequenceState> = (0..prompts.len())
        .map(|_| DeviceSequenceState::new(&batch_model).expect("seq state"))
        .collect();

    let rounds = if check_reset { 2 } else { 1 };
    for round in 0..rounds {
        if round > 0 {
            for seq in &mut seqs {
                seq.reset();
            }
        }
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
            let rel = max_rel_diff(&last_logits[i], &ref_last_logits[i]);
            let wrong = max_rel_diff(&last_logits[i], &ref_last_logits[(i + 1) % prompts.len()]);
            eprintln!(
                "{label} round {round} seq {i} (prompt len {}): rel={rel:.3e} wrong_seq={wrong:.3e} tokens_match={}",
                prompts[i].len(),
                batch_tokens[i] == ref_tokens[i]
            );
            assert!(
                wrong > rel_bound,
                "{label} round {round} seq {i}: cross-sequence discrimination too small ({wrong:.3e})"
            );
            assert_eq!(
                batch_tokens[i], ref_tokens[i],
                "{label} round {round} seq {i} tokens diverged from single-sequence device reference"
            );
            assert!(
                rel < rel_bound,
                "{label} round {round} seq {i} final logits relative diff {rel:.3e} exceeded {rel_bound:.3e} (wrong_seq {wrong:.3e})"
            );
        }
    }
}

#[test]
fn cuda_continuous_batching_staggered_sequences_match_single_sequence_runs() {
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
    assert_staggered_batch_parity("minicpm5_moe", &path, &options, &prompts, 8, 5e-3, true);
}

#[test]
fn cuda_continuous_batching_shortconv_staggered_sequences_match_single_sequence_runs() {
    let path = Path::new(env!("CARGO_MANIFEST_DIR")).join("../oracle/lfm2_moe/tiny-model/tiny.mcf");
    let options = DeviceOptions {
        max_context: 128,
        host_routed_experts: true,
        ..DeviceOptions::default()
    };
    let prompts: Vec<Vec<u32>> = vec![
        vec![2, 3, 4, 5],
        vec![7, 8, 9, 10, 11, 12, 13],
        vec![15, 16, 17, 18, 19, 20, 21, 22, 23, 24],
        vec![30, 31, 32, 33, 34, 35, 36, 37, 38, 39, 40, 41, 42, 43],
    ];
    assert_staggered_batch_parity("lfm2_moe", &path, &options, &prompts, 8, 5e-3, true);
}

#[test]
fn cuda_continuous_batching_deltanet_staggered_sequences_match_single_sequence_runs() {
    let path = Path::new(env!("CARGO_MANIFEST_DIR")).join("../oracle/qwen3_5/tiny-model/tiny.mcf");
    let options = DeviceOptions {
        max_context: 128,
        ..DeviceOptions::default()
    };
    let prompts: Vec<Vec<u32>> = vec![
        vec![2, 3, 4, 5],
        vec![7, 8, 9, 10, 11, 12, 13],
        vec![15, 16, 17, 18, 19, 20, 21, 22, 23, 24],
        vec![30, 31, 32, 33, 34, 35, 36, 37, 38, 39, 40, 41, 42, 43],
    ];
    assert_staggered_batch_parity("qwen3_5_tiny", &path, &options, &prompts, 8, 5e-3, true);
}

#[test]
fn cuda_continuous_batching_qwen4_staggered_sequences_match_single_sequence_runs() {
    let path =
        Path::new(env!("CARGO_MANIFEST_DIR")).join("../oracle/qwen4_moe/tiny-model/tiny.mcf");
    let options = DeviceOptions {
        max_context: 128,
        host_routed_experts: true,
        ..DeviceOptions::default()
    };
    let prompts: Vec<Vec<u32>> = vec![
        vec![2, 3, 4, 5],
        vec![7, 8, 9, 10, 11, 12, 13, 14, 15, 16, 17, 18],
        vec![
            15, 16, 17, 18, 19, 20, 21, 22, 23, 24, 25, 26, 27, 28, 29, 30,
        ],
        vec![
            30, 31, 32, 33, 34, 35, 36, 37, 38, 39, 40, 41, 42, 43, 44, 45, 46, 47, 48, 49, 50, 51,
            52, 53, 54,
        ],
    ];
    assert_staggered_batch_parity("qwen4_moe", &path, &options, &prompts, 8, 5e-3, true);

    // Also exercise a shrinking batch (`n < cap`) after the 4-row scratch is
    // allocated, verifying pointer-table slicing when sequences leave the batch.
    let Ok(cuda) = Cuda::new() else {
        return;
    };
    let _gpu_guard = mantle_testkit::gpu_lock();
    let mut model = DeviceModel::load(cuda, &path, &options).expect("load qwen4");
    let mut seqs: Vec<DeviceSequenceState> = (0..4)
        .map(|_| DeviceSequenceState::new(&model).expect("seq"))
        .collect();
    let mut next_toks = Vec::new();
    for (seq, prompt) in seqs.iter_mut().zip(&prompts) {
        let logits = model.prefill_sequence(seq, prompt).expect("prefill");
        next_toks.push(argmax(&logits));
    }
    let mut all_refs: Vec<&mut DeviceSequenceState> = seqs.iter_mut().collect();
    let batch4 = model.step_batch(&mut all_refs, &next_toks).expect("step 4");
    for (i, logits) in batch4.iter().enumerate() {
        next_toks[i] = argmax(logits);
    }
    let keep = [1usize, 3usize];
    let sub_toks = [next_toks[keep[0]], next_toks[keep[1]]];
    let (left, right) = seqs.split_at_mut(2);
    let mut sub_refs: Vec<&mut DeviceSequenceState> = vec![&mut left[1], &mut right[1]];
    let got2 = model.step_batch(&mut sub_refs, &sub_toks).expect("step 2");
    drop(model);

    let mut ref_model =
        DeviceModel::load(Cuda::new().expect("CUDA"), &path, &options).expect("load ref");
    for (slot, &idx) in keep.iter().enumerate() {
        ref_model.reset().expect("reset");
        let l0 = ref_model.prefill(&prompts[idx]).expect("ref prefill");
        let t0 = argmax(&l0);
        let l1 = ref_model.forward_token(t0).expect("ref step 1");
        let t1 = argmax(&l1);
        let want = ref_model.forward_token(t1).expect("ref step 2");
        let rel = max_rel_diff(&got2[slot], &want);
        assert!(rel < 5e-3, "shrinking qwen4 batch seq {idx}: rel={rel:.3e}");
    }
}

#[cfg(feature = "full-parity")]
#[test]
fn cuda_continuous_batching_lfm3_k4_matches_single_sequence_runs() {
    let path = std::env::var("MANTLE_LFM3_K4_MODEL")
        .unwrap_or_else(|_| "/work/models/mcf/LFM3-1.7B.k4.mcf".to_string());
    let path = Path::new(&path);
    assert!(path.exists(), "missing model {}", path.display());
    let options = DeviceOptions {
        max_context: 256,
        ..DeviceOptions::default()
    };
    let prompts: Vec<Vec<u32>> = vec![
        vec![1, 6, 6423, 708, 7],
        vec![1, 6, 400, 501, 602, 703, 804, 905, 7],
        vec![
            1, 6, 1200, 1300, 1400, 1500, 1600, 1700, 1800, 1900, 2000, 2100, 7,
        ],
        vec![
            1, 6, 3100, 3200, 3300, 3400, 3500, 3600, 3700, 3800, 3900, 4000, 4100, 4200, 4300,
            4400, 7,
        ],
    ];
    assert_staggered_batch_parity("LFM3-1.7B.k4", path, &options, &prompts, 8, 2e-2, true);
}

#[cfg(feature = "full-parity")]
#[test]
fn cuda_continuous_batching_qwen35_k4_matches_single_sequence_runs() {
    let path = std::env::var("MANTLE_QWEN35_K4_MODEL")
        .unwrap_or_else(|_| "/work/models/mcf/Qwen3.5-2B.k4.mcf".to_string());
    let path = Path::new(&path);
    assert!(path.exists(), "missing model {}", path.display());
    let options = DeviceOptions {
        max_context: 256,
        ..DeviceOptions::default()
    };
    let prompts: Vec<Vec<u32>> = vec![
        vec![151644, 872, 198, 3838, 374, 220, 17, 10, 17, 30],
        vec![
            151644, 872, 198, 9707, 11, 1246, 525, 498, 3351, 30, 151645, 198,
        ],
        vec![
            151644, 872, 198, 13048, 264, 2805, 3255, 911, 279, 5780, 13, 151645, 198, 151644,
            77091, 198,
        ],
        vec![
            151644, 872, 198, 785, 5338, 315, 279, 1879, 374, 387, 369, 678, 13, 40, 1366, 311,
            1414, 803, 13, 151645, 198,
        ],
    ];
    assert_staggered_batch_parity("Qwen3.5-2B.k4", path, &options, &prompts, 8, 2e-2, true);
}
