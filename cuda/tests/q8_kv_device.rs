//! Device Q8 KV cache parity and discrimination gate.
//!
//! Compares [`DeviceModel`] loaded with [`DeviceKvType::Q8`] and
//! [`Int8Decode::Exact`] against the CPU reference (`mantle_engine::forward::Model`
//! loaded with [`KvDtype::Q8`]) across:
//!
//! - Qwen3-0.6B K4: whole prefill (`BatchRows`), split prefill across two calls
//!   (`37 + 63`), 16 decode steps, prefill vs token-by-token consistency on Q8,
//!   KV residency reduction against F16, and logit discrimination against a
//!   device F16 run.
//! - LFM3-1.7B K4: 328-token sliding-window ring wrap (`PerRow` on sliding
//!   layers, `BatchRows` on full layers, and `short_conv` on recurrent layers),
//!   split prefill across the ring wrap (`180 + 148`), 16 hybrid decode steps,
//!   prefill vs token-by-token consistency on Q8, KV residency reduction, and
//!   non-zero device Q8 vs F16 logit separation.
//!
//! On Qwen3-0.6B.k4, per-row absmax Q8 KV quantization shifts logits by ~32%
//! relative to F16, so `device Q8 vs CPU Q8` separates cleanly (3.4x) from
//! `device F16 vs CPU Q8`. On LFM3-1.7B.k4 (13 short-conv layers, 11 attention
//! layers), the F16-vs-Q8 KV delta (~0.86% rel) is smaller than the K4
//! CPU-vs-CUDA matvec difference (~2.0% rel), so LFM3 proves Q8 activation
//! through exact 9/16 KV residency, `kv_snapshot` refusal, and strictly
//! non-zero `device Q8 vs device F16` logit separation on identical weights.
//!
//! Without a CUDA device or a model container the test prints why it skipped.

// Model-loading parity: seconds to minutes per model and gigabytes of RSS.
// Run with `--features full-parity`.
#![cfg(feature = "full-parity")]

use std::path::{Path, PathBuf};
use std::sync::Mutex;

use mantle_cuda::{Cuda, DeviceError, DeviceKvType, DeviceModel, DeviceOptions, Int8Decode};
use mantle_engine::forward::Model as CpuModel;
use mantle_engine::kv::KvDtype;
use mantle_engine::loader::{self, LoadOptions};
use mantle_testkit::{argmax, max_abs_diff};

const DECODE_STEPS: usize = 16;

/// Bound on max |logit delta| / max |logit| between device Q8 and CPU Q8 on
/// Qwen3-0.6B.k4 (ADR-010). Measured 9.000e-2 (max |delta| 1.720e0, 10/16
/// greedy; wrong-cache device F16 vs CPU Q8 is 3.069e-1) on RTX 3050 Laptop,
/// release.
const MAX_REL_DELTA: f32 = 0.15;

/// Tighter bound on max |logit delta| / max |logit| between device Q8 and CPU
/// Q8 on LFM3-1.7B.k4 (ADR-010). Measured 2.336e-2 (max |delta| 5.212e-1,
/// 16/16 greedy; device Q8 vs device F16 is 8.615e-3) on RTX 3050 Laptop,
/// release.
const LFM3_MAX_REL_DELTA: f32 = 0.05;

/// Bound on max |logit delta| / max |logit| between Q8 batched prefill and
/// token-by-token Q8 decode on Qwen3-0.6B.k4 (ADR-010). Measured 3.873e-2
/// (max |delta| 8.915e-1; split 37+63 vs whole 100 is 0.000e0) on RTX 3050
/// Laptop, release.
const QWEN3_MAX_PREFILL_TBT_REL_DELTA: f32 = 0.08;

/// Bound on max |logit delta| / max |logit| between Q8 ring-wrapping prefill
/// and token-by-token Q8 decode on LFM3-1.7B.k4 (ADR-010). Measured 4.903e-3
/// (max |delta| 1.206e-1) on RTX 3050 Laptop, release.
const LFM3_MAX_PREFILL_TBT_REL_DELTA: f32 = 0.02;

/// 100-token Qwen3 prompt (split 37 + 63 exercises non-zero `start_pos` in
/// `BatchRows` with both halves above the tensor-core GEMM threshold).
const QWEN3_PROMPT: [u32; 100] = [
    9620, 220, 16, 13, 576, 3974, 13876, 38835, 34208, 916, 279, 15678, 5562, 1393, 279, 7015,
    7289, 13970, 4815, 279, 28727, 34131, 11, 323, 264, 9255, 9956, 23377, 279, 22068, 315, 11174,
    3941, 279, 11340, 33581, 13, 11113, 220, 17, 13, 576, 3974, 13876, 38835, 34208, 916, 279,
    15678, 5562, 1393, 279, 7015, 7289, 13970, 4815, 279, 28727, 34131, 11, 323, 264, 9255, 9956,
    23377, 279, 22068, 315, 11174, 3941, 279, 11340, 33581, 13, 11113, 220, 18, 13, 576, 3974,
    13876, 38835, 34208, 916, 279, 15678, 5562, 1393, 279, 7015, 7289, 13970, 4815, 279, 28727,
    34131, 11, 323, 264, 9255,
];

/// 328-token LFM3 prompt: exceeds the 256-slot sliding-window ring so sliding
/// attention layers run `PerRow` Q8 prefill while full attention layers run
/// `BatchRows` Q8 prefill.
const LFM3_RING_PROMPT: [u32; 328] = [
    21101, 229, 25, 22, 440, 4104, 10299, 35886, 56085, 890, 278, 45698, 4448, 1657, 278, 4478,
    8252, 11597, 5097, 278, 19367, 23319, 20, 309, 267, 6206, 3347, 22331, 278, 19443, 302, 7624,
    3147, 278, 14086, 20109, 22, 11184, 229, 26, 22, 440, 4104, 10299, 35886, 56085, 890, 278,
    45698, 4448, 1657, 278, 4478, 8252, 11597, 5097, 278, 19367, 23319, 20, 309, 267, 6206, 3347,
    22331, 278, 19443, 302, 7624, 3147, 278, 14086, 20109, 22, 11184, 229, 27, 22, 440, 4104,
    10299, 35886, 56085, 890, 278, 45698, 4448, 1657, 278, 4478, 8252, 11597, 5097, 278, 19367,
    23319, 20, 309, 267, 6206, 3347, 22331, 278, 19443, 302, 7624, 3147, 278, 14086, 20109, 22,
    11184, 229, 28, 22, 440, 4104, 10299, 35886, 56085, 890, 278, 45698, 4448, 1657, 278, 4478,
    8252, 11597, 5097, 278, 19367, 23319, 20, 309, 267, 6206, 3347, 22331, 278, 19443, 302, 7624,
    3147, 278, 14086, 20109, 22, 11184, 229, 29, 22, 440, 4104, 10299, 35886, 56085, 890, 278,
    45698, 4448, 1657, 278, 4478, 8252, 11597, 5097, 278, 19367, 23319, 20, 309, 267, 6206, 3347,
    22331, 278, 19443, 302, 7624, 3147, 278, 14086, 20109, 22, 11184, 229, 30, 22, 440, 4104,
    10299, 35886, 56085, 890, 278, 45698, 4448, 1657, 278, 4478, 8252, 11597, 5097, 278, 19367,
    23319, 20, 309, 267, 6206, 3347, 22331, 278, 19443, 302, 7624, 3147, 278, 14086, 20109, 22,
    11184, 229, 31, 22, 440, 4104, 10299, 35886, 56085, 890, 278, 45698, 4448, 1657, 278, 4478,
    8252, 11597, 5097, 278, 19367, 23319, 20, 309, 267, 6206, 3347, 22331, 278, 19443, 302, 7624,
    3147, 278, 14086, 20109, 22, 11184, 229, 32, 22, 440, 4104, 10299, 35886, 56085, 890, 278,
    45698, 4448, 1657, 278, 4478, 8252, 11597, 5097, 278, 19367, 23319, 20, 309, 267, 6206, 3347,
    22331, 278, 19443, 302, 7624, 3147, 278, 14086, 20109, 22, 11184, 229, 33, 22, 440, 4104,
    10299, 35886, 56085, 890, 278, 45698, 4448, 1657, 278, 4478, 8252, 11597, 5097, 278, 19367,
    23319, 20, 309, 267, 6206, 3347, 22331, 278, 19443, 302, 7624,
];

/// Serialize GPU tests so resident models never share the 4 GB card.
static GPU_LOCK: Mutex<()> = Mutex::new(());

fn model_path(env_key: &str, fallback: &str) -> PathBuf {
    PathBuf::from(std::env::var(env_key).unwrap_or_else(|_| fallback.to_string()))
}

fn cuda_available() -> bool {
    match Cuda::new() {
        Ok(_) => true,
        Err(error) if error.is_unavailable() => {
            mantle_testkit::skip!("skipping Q8 KV device gate: {error}");
            false
        }
        Err(error) => panic!("CUDA device exists but initialization failed: {error}"),
    }
}

fn rel_delta(actual: &[f32], reference: &[f32]) -> (f32, f32) {
    let diff = max_abs_diff(actual, reference);
    let scale = reference.iter().fold(0f32, |m, v| m.max(v.abs()));
    let rel = if scale > 0.0 { diff / scale } else { diff };
    (diff, rel)
}

fn worst_rel_delta(actual: &[Vec<f32>], reference: &[Vec<f32>]) -> (f32, f32) {
    assert_eq!(actual.len(), reference.len());
    let mut max_diff = 0f32;
    let mut max_rel = 0f32;
    for (a, b) in actual.iter().zip(reference) {
        let (diff, rel) = rel_delta(a, b);
        max_diff = max_diff.max(diff);
        max_rel = max_rel.max(rel);
    }
    (max_diff, max_rel)
}

struct Trace {
    prompt_logits: Vec<f32>,
    step_logits: Vec<Vec<f32>>,
    greedy_tokens: Vec<u32>,
}

/// Run CPU reference with `KvDtype::Q8`: prefill `prompt`, then decode
/// `DECODE_STEPS` greedy tokens.
fn run_cpu_q8(path: &Path, context: usize, prompt: &[u32]) -> (CpuModel, Trace) {
    let opts = LoadOptions {
        cache_type: KvDtype::Q8,
        ..LoadOptions::default()
    };
    let instance = loader::load_model(path, context, &opts).expect("load CPU Q8 model");
    let mut model = CpuModel::new(instance).expect("init CPU Q8 model");
    let ids: Vec<i32> = prompt.iter().map(|&t| t as i32).collect();
    let prompt_logits = model.prefill(&ids).expect("CPU Q8 prefill");

    let mut greedy_tokens = Vec::with_capacity(DECODE_STEPS);
    let mut step_logits = Vec::with_capacity(DECODE_STEPS);
    let mut current = prompt_logits.clone();
    for _ in 0..DECODE_STEPS {
        let next = argmax(&current) as u32;
        greedy_tokens.push(next);
        current = model
            .forward_token(next as i32)
            .expect("CPU Q8 decode step");
        step_logits.push(current.clone());
    }
    (
        model,
        Trace {
            prompt_logits,
            step_logits,
            greedy_tokens,
        },
    )
}

/// Run device prefill + `DECODE_STEPS` teacher-forced decode steps (fed the same
/// token sequence as CPU) and also collect self-greedy tokens after reset.
fn run_device_trace(
    model: &mut DeviceModel,
    prompt: &[u32],
    cpu_tokens: &[u32],
) -> (Vec<f32>, Vec<Vec<f32>>, Vec<u32>) {
    model.reset().expect("reset device model");
    let prompt_logits = model.prefill(prompt).expect("device prefill");
    assert!(
        model.last_prefill().batched,
        "expected batched device prefill, fell back: {:?}",
        model.last_prefill().fallback_reason
    );

    // Teacher-forced logits over the exact CPU token sequence so every step is
    // directly comparable on identical history.
    let mut forced_logits = Vec::with_capacity(cpu_tokens.len());
    for &tok in cpu_tokens {
        forced_logits.push(model.forward_token(tok).expect("device decode step"));
    }

    // Self-greedy continuation from the same prefill.
    model.reset().expect("reset for greedy");
    let mut current = model.prefill(prompt).expect("device prefill greedy");
    let mut greedy = Vec::with_capacity(cpu_tokens.len());
    for _ in 0..cpu_tokens.len() {
        let next = argmax(&current) as u32;
        greedy.push(next);
        current = model.forward_token(next).expect("device greedy step");
    }

    (prompt_logits, forced_logits, greedy)
}

fn run_device_token_by_token(model: &mut DeviceModel, prompt: &[u32]) -> Vec<f32> {
    model.reset().expect("reset for token-by-token");
    let mut logits = Vec::new();
    for &tok in prompt {
        logits = model.forward_token(tok).expect("device token-by-token");
    }
    logits
}

#[test]
fn qwen3_k4_q8_kv_matches_cpu_q8_and_discriminates_from_f16() {
    let _gpu_guard = mantle_testkit::gpu_lock();
    let _guard = GPU_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    let path = model_path(
        "MANTLE_QWEN3_K4_MODEL",
        "/work/models/mcf/Qwen3-0.6B.k4.mcf",
    );
    if !path.exists() {
        mantle_testkit::skip!(
            "skipping Qwen3 Q8 KV gate: model {} does not exist",
            path.display()
        );
        return;
    }
    if !cuda_available() {
        return;
    }

    let context = 256;
    let (_cpu_model, cpu_q8) = run_cpu_q8(&path, context, &QWEN3_PROMPT);

    // Baseline F16 device run for residency comparison and wrong-cache discrimination.
    let f16_options = DeviceOptions {
        max_context: context,
        vram_budget: None,
        int8_decode: Int8Decode::Exact,
        kv_type: DeviceKvType::F16,
        ..DeviceOptions::default()
    };
    let mut f16_model =
        DeviceModel::load(Cuda::new().expect("cuda"), &path, &f16_options).expect("load F16 model");
    assert_eq!(f16_model.kv_type(), DeviceKvType::F16);
    let f16_kv_bytes = f16_model.residency().kv_bytes;
    let (f16_prompt_logits, f16_step_logits, _) =
        run_device_trace(&mut f16_model, &QWEN3_PROMPT, &cpu_q8.greedy_tokens);
    drop(f16_model);

    // Target Q8 device run.
    let q8_options = DeviceOptions {
        max_context: context,
        vram_budget: None,
        int8_decode: Int8Decode::Exact,
        kv_type: DeviceKvType::Q8,
        ..DeviceOptions::default()
    };
    let mut q8_model =
        DeviceModel::load(Cuda::new().expect("cuda"), &path, &q8_options).expect("load Q8 model");
    assert_eq!(q8_model.kv_type(), DeviceKvType::Q8);
    let q8_kv_bytes = q8_model.residency().kv_bytes;

    // Q8 cache refuses f16 KV snapshot cleanly.
    match q8_model.kv_snapshot(0, 1) {
        Err(DeviceError::Unsupported(_)) => {}
        other => panic!("expected Unsupported for kv_snapshot on Q8 cache, got {other:?}"),
    }

    // Whole prefill + 16 decode steps.
    let (q8_prompt_logits, q8_step_logits, q8_greedy) =
        run_device_trace(&mut q8_model, &QWEN3_PROMPT, &cpu_q8.greedy_tokens);

    // Split prefill across two batched calls (37 + 63).
    q8_model.reset().expect("reset for split prefill");
    let _first = q8_model
        .prefill(&QWEN3_PROMPT[..37])
        .expect("split prefill part 1");
    assert!(
        q8_model.last_prefill().batched,
        "split prefill part 1 must be batched"
    );
    let split_prompt_logits = q8_model
        .prefill(&QWEN3_PROMPT[37..])
        .expect("split prefill part 2");
    assert!(
        q8_model.last_prefill().batched,
        "split prefill part 2 must be batched"
    );

    // Token-by-token decode across the same prompt on Q8.
    let tbt_prompt_logits = run_device_token_by_token(&mut q8_model, &QWEN3_PROMPT);

    let agree = q8_greedy
        .iter()
        .zip(&cpu_q8.greedy_tokens)
        .take_while(|(a, b)| a == b)
        .count();

    let mut q8_all = vec![q8_prompt_logits.clone()];
    q8_all.extend(q8_step_logits.iter().cloned());
    let mut f16_all = vec![f16_prompt_logits.clone()];
    f16_all.extend(f16_step_logits.iter().cloned());
    let mut cpu_all = vec![cpu_q8.prompt_logits.clone()];
    cpu_all.extend(cpu_q8.step_logits.iter().cloned());

    let (q8_cpu_diff, q8_cpu_rel) = worst_rel_delta(&q8_all, &cpu_all);
    let (f16_cpu_diff, f16_cpu_rel) = worst_rel_delta(&f16_all, &cpu_all);
    let (q8_f16_diff, q8_f16_rel) = worst_rel_delta(&q8_all, &f16_all);
    let (split_whole_diff, split_whole_rel) = rel_delta(&split_prompt_logits, &q8_prompt_logits);
    let (split_cpu_diff, split_cpu_rel) = rel_delta(&split_prompt_logits, &cpu_q8.prompt_logits);
    let (prefill_tbt_diff, prefill_tbt_rel) = rel_delta(&q8_prompt_logits, &tbt_prompt_logits);

    eprintln!(
        "Qwen3-0.6B.k4 Q8 KV residency: q8={} B vs f16={} B ({:.2}%)",
        q8_kv_bytes,
        f16_kv_bytes,
        100.0 * q8_kv_bytes as f64 / f16_kv_bytes as f64,
    );
    eprintln!(
        "Qwen3-0.6B.k4 Q8 vs CPU Q8: greedy {agree}/{DECODE_STEPS}, \
         max|diff| {q8_cpu_diff:.3e} ({q8_cpu_rel:.3e} rel); \
         discrimination: device F16 vs CPU Q8 {f16_cpu_diff:.3e} ({f16_cpu_rel:.3e} rel), \
         device Q8 vs device F16 {q8_f16_diff:.3e} ({q8_f16_rel:.3e} rel)"
    );
    eprintln!(
        "Qwen3-0.6B.k4 Q8 prefill consistency: split vs whole {split_whole_diff:.3e} \
         ({split_whole_rel:.3e} rel), split vs CPU Q8 {split_cpu_diff:.3e} ({split_cpu_rel:.3e} rel), \
         whole prefill vs token-by-token {prefill_tbt_diff:.3e} ({prefill_tbt_rel:.3e} rel)"
    );

    assert!(
        q8_kv_bytes < f16_kv_bytes,
        "Q8 KV bytes ({q8_kv_bytes}) must be smaller than F16 ({f16_kv_bytes})"
    );
    assert_eq!(
        q8_kv_bytes * 16,
        f16_kv_bytes * 9,
        "Q8 KV (i8 + f32/32) must be 9/16 of F16 KV"
    );
    assert!(
        q8_cpu_rel <= MAX_REL_DELTA,
        "Qwen3 Q8 device vs CPU Q8 rel delta {q8_cpu_rel:.3e} exceeds {MAX_REL_DELTA}"
    );
    assert!(
        split_cpu_rel <= MAX_REL_DELTA,
        "Qwen3 Q8 split prefill vs CPU Q8 rel delta {split_cpu_rel:.3e} exceeds {MAX_REL_DELTA}"
    );
    assert!(
        q8_f16_rel > 0.0 && q8_cpu_rel < f16_cpu_rel,
        "discrimination failed: device Q8 vs CPU Q8 ({q8_cpu_rel:.3e}) is not separated from \
         device F16 vs CPU Q8 ({f16_cpu_rel:.3e}); device Q8 vs F16 ({q8_f16_rel:.3e})"
    );
    assert!(
        split_whole_rel <= QWEN3_MAX_PREFILL_TBT_REL_DELTA,
        "Qwen3 Q8 split vs whole prefill rel delta {split_whole_rel:.3e} exceeds {QWEN3_MAX_PREFILL_TBT_REL_DELTA}"
    );
    assert!(
        prefill_tbt_rel <= QWEN3_MAX_PREFILL_TBT_REL_DELTA,
        "Qwen3 Q8 prefill vs token-by-token rel delta {prefill_tbt_rel:.3e} exceeds {QWEN3_MAX_PREFILL_TBT_REL_DELTA}"
    );
}

#[test]
fn lfm3_k4_q8_kv_sliding_ring_wrap_and_hybrid_decode() {
    let _gpu_guard = mantle_testkit::gpu_lock();
    let _guard = GPU_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    let path = model_path("MANTLE_LFM3_K4_MODEL", "/work/models/mcf/LFM3-1.7B.k4.mcf");
    if !path.exists() {
        mantle_testkit::skip!(
            "skipping LFM3 Q8 KV gate: model {} does not exist",
            path.display()
        );
        return;
    }
    if !cuda_available() {
        return;
    }

    let context = 512;
    let (cpu_model, cpu_q8) = run_cpu_q8(&path, context, &LFM3_RING_PROMPT);

    // Derive from the loaded model that the prompt actually wraps at least one
    // sliding-window ring and leaves at least one full-attention layer unwrapped.
    let instance = cpu_model.instance();
    let wrapped_layers = instance
        .layers
        .iter()
        .filter(|l| !l.is_recurrent && l.attn_cache.cache_len() < LFM3_RING_PROMPT.len())
        .count();
    let unwrapped_layers = instance
        .layers
        .iter()
        .filter(|l| !l.is_recurrent && l.attn_cache.cache_len() >= LFM3_RING_PROMPT.len())
        .count();
    let recurrent_layers = instance.layers.iter().filter(|l| l.is_recurrent).count();
    let first_attn_layer = instance
        .layers
        .iter()
        .position(|l| !l.is_recurrent)
        .expect("at least one attention layer");
    assert!(
        wrapped_layers > 0 && unwrapped_layers > 0 && recurrent_layers > 0,
        "expected hybrid model with sliding wrap ({wrapped_layers}), full ({unwrapped_layers}), \
         and recurrent ({recurrent_layers}) layers"
    );
    drop(cpu_model);

    // Baseline F16 device run for residency comparison and Q8-vs-F16 discrimination.
    let f16_options = DeviceOptions {
        max_context: context,
        vram_budget: None,
        int8_decode: Int8Decode::Exact,
        kv_type: DeviceKvType::F16,
        ..DeviceOptions::default()
    };
    let mut f16_model =
        DeviceModel::load(Cuda::new().expect("cuda"), &path, &f16_options).expect("load F16 LFM3");
    let f16_kv_bytes = f16_model.residency().kv_bytes;
    let (f16_prompt_logits, f16_step_logits, _) =
        run_device_trace(&mut f16_model, &LFM3_RING_PROMPT, &cpu_q8.greedy_tokens);
    drop(f16_model);

    // Target Q8 device run.
    let q8_options = DeviceOptions {
        max_context: context,
        vram_budget: None,
        int8_decode: Int8Decode::Exact,
        kv_type: DeviceKvType::Q8,
        ..DeviceOptions::default()
    };
    let mut q8_model =
        DeviceModel::load(Cuda::new().expect("cuda"), &path, &q8_options).expect("load Q8 LFM3");
    assert_eq!(q8_model.kv_type(), DeviceKvType::Q8);
    let q8_kv_bytes = q8_model.residency().kv_bytes;

    match q8_model.kv_snapshot(first_attn_layer, 1) {
        Err(DeviceError::Unsupported(_)) => {}
        other => panic!("expected Unsupported for kv_snapshot on Q8 cache, got {other:?}"),
    }

    let (q8_prompt_logits, q8_step_logits, q8_greedy) =
        run_device_trace(&mut q8_model, &LFM3_RING_PROMPT, &cpu_q8.greedy_tokens);

    // Split prefill across the 256-slot sliding ring boundary (180 + 148 = 328):
    // call 1 takes BatchRows on all attention layers; call 2 wraps sliding layers
    // into PerRow while full layers stay on BatchRows.
    q8_model.reset().expect("reset for split ring prefill");
    let _part1 = q8_model
        .prefill(&LFM3_RING_PROMPT[..180])
        .expect("LFM3 split prefill part 1");
    assert!(
        q8_model.last_prefill().batched,
        "LFM3 split prefill part 1 must be batched"
    );
    let split_ring_logits = q8_model
        .prefill(&LFM3_RING_PROMPT[180..])
        .expect("LFM3 split prefill part 2");
    assert!(
        q8_model.last_prefill().batched,
        "LFM3 split prefill part 2 must be batched"
    );

    // Token-by-token Q8 decode across the 328-token ring-wrapping prompt.
    let tbt_prompt_logits = run_device_token_by_token(&mut q8_model, &LFM3_RING_PROMPT);

    let agree = q8_greedy
        .iter()
        .zip(&cpu_q8.greedy_tokens)
        .take_while(|(a, b)| a == b)
        .count();

    let mut q8_all = vec![q8_prompt_logits.clone()];
    q8_all.extend(q8_step_logits.iter().cloned());
    let mut f16_all = vec![f16_prompt_logits.clone()];
    f16_all.extend(f16_step_logits.iter().cloned());
    let mut cpu_all = vec![cpu_q8.prompt_logits.clone()];
    cpu_all.extend(cpu_q8.step_logits.iter().cloned());

    let (q8_cpu_diff, q8_cpu_rel) = worst_rel_delta(&q8_all, &cpu_all);
    let (f16_cpu_diff, f16_cpu_rel) = worst_rel_delta(&f16_all, &cpu_all);
    let (q8_f16_diff, q8_f16_rel) = worst_rel_delta(&q8_all, &f16_all);
    let (split_whole_diff, split_whole_rel) = rel_delta(&split_ring_logits, &q8_prompt_logits);
    let (prefill_tbt_diff, prefill_tbt_rel) = rel_delta(&q8_prompt_logits, &tbt_prompt_logits);

    eprintln!(
        "LFM3-1.7B.k4 Q8 KV residency: q8={} B vs f16={} B ({:.2}%), \
         layers: {wrapped_layers} wrapped + {unwrapped_layers} unwrapped + {recurrent_layers} conv",
        q8_kv_bytes,
        f16_kv_bytes,
        100.0 * q8_kv_bytes as f64 / f16_kv_bytes as f64,
    );
    eprintln!(
        "LFM3-1.7B.k4 Q8 vs CPU Q8: greedy {agree}/{DECODE_STEPS}, \
         max|diff| {q8_cpu_diff:.3e} ({q8_cpu_rel:.3e} rel); \
         discrimination: device Q8 vs device F16 {q8_f16_diff:.3e} ({q8_f16_rel:.3e} rel), \
         device F16 vs CPU Q8 {f16_cpu_diff:.3e} ({f16_cpu_rel:.3e} rel)"
    );
    eprintln!(
        "LFM3-1.7B.k4 Q8 ring-wrap prefill consistency: split(180+148) vs whole {split_whole_diff:.3e} \
         ({split_whole_rel:.3e} rel), whole prefill vs token-by-token {prefill_tbt_diff:.3e} \
         ({prefill_tbt_rel:.3e} rel)"
    );

    assert!(
        q8_kv_bytes < f16_kv_bytes,
        "Q8 KV bytes ({q8_kv_bytes}) must be smaller than F16 ({f16_kv_bytes})"
    );
    assert_eq!(
        q8_kv_bytes * 16,
        f16_kv_bytes * 9,
        "Q8 KV (i8 + f32/32) must be 9/16 of F16 KV"
    );
    assert!(
        q8_cpu_rel <= LFM3_MAX_REL_DELTA,
        "LFM3 Q8 device vs CPU Q8 rel delta {q8_cpu_rel:.3e} exceeds {LFM3_MAX_REL_DELTA}"
    );
    assert!(
        q8_f16_rel > 0.0,
        "LFM3 device Q8 vs device F16 logits must differ (got {q8_f16_rel:.3e})"
    );
    assert!(
        split_whole_rel <= LFM3_MAX_PREFILL_TBT_REL_DELTA,
        "LFM3 Q8 split vs whole ring-wrap prefill rel delta {split_whole_rel:.3e} exceeds {LFM3_MAX_PREFILL_TBT_REL_DELTA}"
    );
    assert!(
        prefill_tbt_rel <= LFM3_MAX_PREFILL_TBT_REL_DELTA,
        "LFM3 Q8 ring-wrap prefill vs token-by-token rel delta {prefill_tbt_rel:.3e} exceeds {LFM3_MAX_PREFILL_TBT_REL_DELTA}"
    );
}
