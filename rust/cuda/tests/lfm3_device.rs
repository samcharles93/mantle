//! Milestone B parity gate: quantized residency and the LFM3 hybrid.
//!
//! The Go CUDA fixture (`tools/cuda-fixtures -only lfm3_device -backend cuda`)
//! records, for a fixed prompt on each LFM3-1.7B container: the residual after
//! the embedding and every decoder layer, the prompt logits, the f16 K/V cache
//! of every attention layer at two positions, a sixteen-token greedy
//! continuation and the logits after each of those forwards.
//!
//! This test asserts raw-bit equality on every value and 16/16 greedy tokens.
//! When the dense BF16 model does not fit in device memory (the RTX 3050 has
//! 4 GB), the load error's residency numbers are printed and that model is
//! reported as deferred rather than silently degraded.
//!
//! Without a CUDA device or the generated fixtures the test prints why it
//! skipped.

// Model-loading parity: seconds to minutes per model and gigabytes of RSS.
// Run with `--features full-parity`.
#![cfg(feature = "full-parity")]

use std::collections::HashMap;
use std::fs;
use std::path::{Path, PathBuf};
use std::sync::Mutex;
use std::time::Instant;

use mantle_cuda::{Cuda, DeviceError, DeviceModel, DeviceOptions, Int8Decode};

const Q8_MODEL: &str = "/work/models/mcf/LFM3-1.7B.q8.mcf";
const K4_MODEL: &str = "/work/models/mcf/LFM3-1.7B.k4.mcf";
const BF16_MODEL: &str = "/work/models/mcf/LFM3-1.7B.mcf";

fn fixture_root() -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("fixtures")
        .join("lfm3_device")
}

fn model_for(tag: &str) -> PathBuf {
    let (env_key, fallback) = match tag {
        "q8" => ("MANTLE_LFM3_Q8_MODEL", Q8_MODEL),
        "k4" => ("MANTLE_LFM3_K4_MODEL", K4_MODEL),
        "bf16" => ("MANTLE_LFM3_BF16_MODEL", BF16_MODEL),
        other => panic!("unknown fixture tag {other}"),
    };
    PathBuf::from(std::env::var(env_key).unwrap_or_else(|_| fallback.to_string()))
}

fn device_or_skip() -> Option<Cuda> {
    match Cuda::new() {
        Ok(cuda) => Some(cuda),
        Err(error) if error.is_unavailable() => {
            eprintln!("skipping LFM3 device parity: {error}");
            None
        }
        Err(error) => panic!("CUDA device exists but initialization failed: {error}"),
    }
}

fn read_f32(path: &Path) -> Vec<f32> {
    let bytes = fs::read(path).unwrap_or_else(|error| panic!("{}: {error}", path.display()));
    bytes
        .as_chunks::<4>()
        .0
        .iter()
        .map(|chunk| f32::from_le_bytes(*chunk))
        .collect()
}

fn read_u16(path: &Path) -> Vec<u16> {
    let bytes = fs::read(path).unwrap_or_else(|error| panic!("{}: {error}", path.display()));
    bytes
        .as_chunks::<2>()
        .0
        .iter()
        .map(|chunk| u16::from_le_bytes(*chunk))
        .collect()
}

fn read_i32(path: &Path) -> Vec<i32> {
    let bytes = fs::read(path).unwrap_or_else(|error| panic!("{}: {error}", path.display()));
    bytes
        .as_chunks::<4>()
        .0
        .iter()
        .map(|chunk| i32::from_le_bytes(*chunk))
        .collect()
}

fn read_meta(path: &Path) -> HashMap<String, String> {
    let text =
        fs::read_to_string(path).unwrap_or_else(|error| panic!("{}: {error}", path.display()));
    let mut meta = HashMap::new();
    for line in text.lines() {
        if let Some((key, value)) = line.split_once('=') {
            meta.insert(key.to_string(), value.to_string());
        }
    }
    meta
}

fn argmax(values: &[f32]) -> usize {
    let mut best = 0;
    for index in 1..values.len() {
        if values[index] > values[best] {
            best = index;
        }
    }
    best
}

/// Raw-bit difference count and the first index that differs.
fn bit_mismatches(a: &[f32], b: &[f32]) -> (usize, Option<usize>) {
    assert_eq!(a.len(), b.len(), "compared vectors differ in length");
    let mut count = 0;
    let mut first = None;
    for (index, (x, y)) in a.iter().zip(b).enumerate() {
        if x.to_bits() != y.to_bits() {
            count += 1;
            first.get_or_insert(index);
        }
    }
    (count, first)
}

fn max_abs_diff(a: &[f32], b: &[f32]) -> f32 {
    a.iter()
        .zip(b)
        .map(|(x, y)| (x - y).abs())
        .fold(0.0f32, f32::max)
}

/// The three models cannot be resident together on a 4 GB card, so the test
/// binary's cases take this lock in turn.
static GPU_LOCK: Mutex<()> = Mutex::new(());

fn run_lfm3(tag: &str) {
    let _guard = GPU_LOCK.lock().unwrap_or_else(|error| error.into_inner());
    let dir = fixture_root().join(tag);
    if !dir.join("meta.txt").exists() {
        eprintln!("skipping LFM3 {tag}: no fixture at {}", dir.display());
        return;
    }
    let model_path = model_for(tag);
    if !model_path.exists() {
        eprintln!(
            "skipping LFM3 {tag}: model {} does not exist",
            model_path.display()
        );
        return;
    }
    let Some(cuda) = device_or_skip() else {
        return;
    };

    let meta = read_meta(&dir.join("meta.txt"));
    assert_eq!(meta.get("backend").map(String::as_str), Some("cuda"));
    let context: usize = meta["context"].parse().expect("context");
    let prompt: Vec<u32> = meta["prompt_tokens"]
        .split(',')
        .map(|token| token.parse().expect("prompt token"))
        .collect();
    let attention_layers: Vec<usize> = meta["attention_layers"]
        .split(',')
        .filter(|value| !value.is_empty())
        .map(|value| value.parse().expect("attention layer"))
        .collect();
    let kv_pos1: usize = meta["kv_pos1"].parse().expect("kv_pos1");
    let kv_pos2: usize = meta["kv_pos2"].parse().expect("kv_pos2");
    let expected_greedy: Vec<i32> = read_i32(&dir.join("greedy.i32"));
    let expected_logits = read_f32(&dir.join("logits.f32"));
    let expected_steps = read_f32(&dir.join("step_logits.f32"));
    let expected_greedy_count: usize = meta["greedy_count"].parse().expect("greedy_count");
    let vocab = expected_logits.len();
    assert_eq!(expected_greedy.len(), expected_greedy_count);

    let options = DeviceOptions {
        max_context: context,
        vram_budget: None,
        int8_decode: Int8Decode::Exact,
    };
    let loaded = DeviceModel::load(cuda, &model_path, &options);
    let mut model = match loaded {
        Ok(model) => model,
        Err(DeviceError::InsufficientVram { needed, free }) => {
            eprintln!(
                "LFM3 {tag}: DEFERRED to the streaming milestone — model needs {} MiB, \
                 {} MiB free (no silent degradation)",
                needed / 1048576,
                free / 1048576,
            );
            return;
        }
        Err(other) => panic!("load LFM3 {tag}: {other}"),
    };
    let residency = *model.residency();
    eprintln!(
        "LFM3 {tag} residency: {} tensors, {:.1} MiB weights, {:.1} MiB KV, {:.1} MiB scratch, \
         {:.1} MiB needed of {:.0} MiB free",
        residency.weight_tensors,
        residency.weight_bytes as f64 / 1048576.0,
        residency.kv_bytes as f64 / 1048576.0,
        residency.scratch_bytes as f64 / 1048576.0,
        residency.total_needed as f64 / 1048576.0,
        residency.free_before as f64 / 1048576.0,
    );
    assert_eq!(model.vocab_size(), vocab);

    // Prompt, keeping the per-layer residuals of the final token.
    let mut prompt_logits = Vec::new();
    let mut taps = Vec::new();
    for (index, token) in prompt.iter().enumerate() {
        if index + 1 == prompt.len() {
            let (logits, captured) = model
                .forward_token_with_taps(*token)
                .unwrap_or_else(|error| panic!("prompt token {token}: {error}"));
            prompt_logits = logits;
            taps = captured;
        } else {
            prompt_logits = model
                .forward_token(*token)
                .unwrap_or_else(|error| panic!("prompt token {token}: {error}"));
        }
    }
    assert_eq!(
        taps.len(),
        meta["layers"].parse::<usize>().expect("layers") + 1,
        "one embedding tap plus one tap per layer"
    );

    let mut tap_failures = 0usize;
    for (slot, actual) in taps.iter().enumerate() {
        let name = if slot == 0 {
            "embedding.f32".to_string()
        } else {
            format!("layer_{:02}.f32", slot - 1)
        };
        let expected = read_f32(&dir.join(&name));
        let (count, first) = bit_mismatches(actual, &expected);
        let label = if slot == 0 {
            "embedding".to_string()
        } else {
            format!("layer {}", slot - 1)
        };
        let diff = max_abs_diff(actual, &expected);
        eprintln!("tap {label:>9}: {count} bit mismatches, max |diff| = {diff:.6e}");
        if count != 0 {
            tap_failures += 1;
            eprintln!("  first mismatch at index {first:?}");
        }
    }

    let prompt_mismatch = bit_mismatches(&prompt_logits, &expected_logits);
    eprintln!(
        "prompt logits: {} bit mismatches (first {:?}), argmax {} vs {}",
        prompt_mismatch.0,
        prompt_mismatch.1,
        argmax(&prompt_logits),
        argmax(&expected_logits),
    );

    // KV at the first position, immediately after the prompt.
    let mut kv_failures = 0usize;
    for &layer in &attention_layers {
        let (k, v) = model
            .kv_snapshot(layer, kv_pos1 + 1)
            .unwrap_or_else(|error| panic!("KV snapshot layer {layer}: {error}"));
        let want_k = read_u16(&dir.join(format!("kv_{layer:02}_p1_{kv_pos1}_k.u16")));
        let want_v = read_u16(&dir.join(format!("kv_{layer:02}_p1_{kv_pos1}_v.u16")));
        if k != want_k || v != want_v {
            kv_failures += 1;
            let k_diff = k.iter().zip(&want_k).filter(|(a, b)| a != b).count();
            let v_diff = v.iter().zip(&want_v).filter(|(a, b)| a != b).count();
            eprintln!("KV layer {layer} pos {kv_pos1}: {k_diff} K / {v_diff} V mismatches");
        }
    }
    eprintln!(
        "KV at pos {kv_pos1}: {} of {} layers exact",
        attention_layers.len() - kv_failures,
        attention_layers.len()
    );

    // Device-side greedy: only the selected index crosses the bus.
    let mut greedy = Vec::with_capacity(expected_greedy_count);
    let start = Instant::now();
    let mut next = argmax(&prompt_logits) as u32;
    for _ in 0..expected_greedy_count {
        greedy.push(next as i32);
        next = model
            .forward_token_argmax(next)
            .unwrap_or_else(|error| panic!("greedy forward: {error}"));
    }
    let device_elapsed = start.elapsed();

    // KV at the second position, after the greedy continuation.
    for &layer in &attention_layers {
        let (k, v) = model
            .kv_snapshot(layer, kv_pos2 + 1)
            .unwrap_or_else(|error| panic!("KV snapshot layer {layer}: {error}"));
        let want_k = read_u16(&dir.join(format!("kv_{layer:02}_p2_{kv_pos2}_k.u16")));
        let want_v = read_u16(&dir.join(format!("kv_{layer:02}_p2_{kv_pos2}_v.u16")));
        if k != want_k || v != want_v {
            kv_failures += 1;
            let k_diff = k.iter().zip(&want_k).filter(|(a, b)| a != b).count();
            let v_diff = v.iter().zip(&want_v).filter(|(a, b)| a != b).count();
            let first = k.iter().zip(&want_k).position(|(a, b)| a != b).unwrap_or(0);
            eprintln!(
                "KV layer {layer} pos {kv_pos2}: {k_diff} K / {v_diff} V mismatches; \
                 first K[{first}] rust {:#06x} go {:#06x}",
                k[first], want_k[first]
            );
        }
    }

    let matching = greedy
        .iter()
        .zip(&expected_greedy)
        .filter(|(actual, expected)| actual == expected)
        .count();

    // Second pass down the logits path: proves the host argmax agrees and
    // gives step-logit parity plus a like-for-like TPS figure against Go.
    // The first model is dropped so both resident sets are never live at once.
    drop(model);
    let cuda = Cuda::new().expect("create a second CUDA stream");
    let mut logits_model =
        DeviceModel::load(cuda, &model_path, &options).expect("reload device model");
    let mut logits_prompt = Vec::new();
    for token in &prompt {
        logits_prompt = logits_model.forward_token(*token).expect("prompt forward");
    }
    let reload_prompt = bit_mismatches(&logits_prompt, &expected_logits);
    let mut step_logits = Vec::with_capacity(expected_steps.len());
    let mut host_greedy = Vec::with_capacity(expected_greedy_count);
    let logits_start = Instant::now();
    let mut current = logits_prompt;
    for _ in 0..expected_greedy_count {
        let token = argmax(&current);
        host_greedy.push(token as i32);
        current = logits_model
            .forward_token(token as u32)
            .expect("greedy forward");
        step_logits.extend_from_slice(&current);
    }
    let logits_elapsed = logits_start.elapsed();

    let step_mismatch = bit_mismatches(&step_logits, &expected_steps);
    for step in 0..expected_greedy_count {
        let start = step * vocab;
        let actual = &step_logits[start..start + vocab];
        let expected = &expected_steps[start..start + vocab];
        let (count, first) = bit_mismatches(actual, expected);
        if count > 0 {
            eprintln!(
                "  step {step}: {count} mismatches, first {first:?}, max |diff| {:.3e}, \
                 rust {:.9e} go {:.9e}",
                max_abs_diff(actual, expected),
                actual[first.unwrap()],
                expected[first.unwrap()],
            );
        }
    }
    eprintln!("reloaded prompt logits: {} bit mismatches", reload_prompt.0);

    eprintln!(
        "greedy: {matching}/{} device-argmax tokens identical; host logits path {}",
        expected_greedy.len(),
        if host_greedy == greedy {
            "agrees".to_string()
        } else {
            format!("DISAGREES: {host_greedy:?}")
        },
    );
    eprintln!(
        "step logits: {} bit mismatches (first {:?})",
        step_mismatch.0, step_mismatch.1
    );
    let device_tps = expected_greedy_count as f64 / device_elapsed.as_secs_f64();
    let logits_tps = expected_greedy_count as f64 / logits_elapsed.as_secs_f64();
    let go_tps: f64 = meta
        .get("decode_tps")
        .and_then(|value| value.parse().ok())
        .unwrap_or(f64::NAN);
    eprintln!(
        "decode: device-argmax {device_tps:.2} tok/s, logits-path {logits_tps:.2} tok/s, \
         Go CUDA {go_tps:.2} tok/s"
    );

    assert_eq!(tap_failures, 0, "layer residuals are not bit-identical");
    assert_eq!(
        prompt_mismatch.0, 0,
        "prompt logits are not bit-identical (first {:?})",
        prompt_mismatch.1
    );
    assert_eq!(kv_failures, 0, "KV cache is not bit-identical");
    assert_eq!(
        greedy, expected_greedy,
        "device greedy tokens differ:\n  rust {greedy:?}\n  go   {expected_greedy:?}"
    );
    assert_eq!(
        host_greedy, expected_greedy,
        "host greedy tokens differ from the fixture"
    );
    assert_eq!(
        step_mismatch.0, 0,
        "step logits are not bit-identical (first {:?})",
        step_mismatch.1
    );
    assert_eq!(
        reload_prompt.0, 0,
        "reloaded prompt logits are not bit-identical (first {:?})",
        reload_prompt.1
    );
}

#[test]
fn lfm3_q8_matches_go_cuda() {
    run_lfm3("q8");
}

#[test]
fn lfm3_k4_matches_go_cuda() {
    run_lfm3("k4");
}

#[test]
fn lfm3_bf16_matches_go_cuda() {
    run_lfm3("bf16");
}
