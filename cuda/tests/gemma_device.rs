//! Device gate for the Gemma 3 and Gemma 4 text decoders (closeout unit U2).
//!
//! The gate is the plan's: device logits equal the CPU path per layer. There is
//! no Go CUDA fixture to compare against, because Go's CUDA backend runs the
//! per-op host fallback for these architectures; the reference here is
//! `mantle_engine::forward::Model` on the same container, which is itself
//! bit-identical to Go (see `engine/tests/gemma_parity.rs`).
//!
//! Coverage:
//!
//! - `gemma-3-270m-it` (bf16): GELU FFN, per-head Q/K norms, sandwich norms,
//!   local/global RoPE split and sliding windows, 4:1 GQA.
//! - `gemma-4-E2B-it.k4`: the same plus per-layer head dimensions
//!   (`global_head_dim`), per-layer FFN widths, shared KV consumers, the
//!   `value_from_key` value stream, the weightless V head norm, the per-layer
//!   input (PLE) residual, per-layer BF16 activation rounding and the
//!   per-layer scale.
//!
//! # What the bounds mean
//!
//! The device cannot reproduce the CPU bit for bit, and neither can the existing
//! device gates: a BF16 matvec accumulates in a different order on the GPU
//! (cuBLAS) than on the host. Measured on the same harness and prompt,
//! Qwen3-0.6B bf16 (`dense`, one gate that already passes against Go CUDA) sits
//! at `1.0e-2` relative logits and `1.4e-2` per layer against this CPU
//! reference, so that is the noise floor of the comparison, not zero.
//!
//! Gemma adds two things on top: a `sqrt(hidden)` embedding scale that makes
//! every residual an order of magnitude larger, so the same relative noise is a
//! larger absolute delta, and for Gemma 4 a rounding order the device cannot
//! match. The reference rounds the activation to BF16 *before* multiplying it by
//! the gate projection (`runGemma4FFNBlock`); the device fuses activation and
//! multiply in one launch and rounds the product, so a value only moves when it
//! sits within one f32 ulp of a BF16 boundary. The bounds below are measured and
//! carry roughly 2x headroom over the worst observed value.
//!
//! Without a CUDA device or a model container the test prints why it skipped.

// Model-loading parity: seconds to minutes per model and gigabytes of RSS.
// Run with `--features full-parity`.
#![cfg(feature = "full-parity")]

use std::path::PathBuf;
use std::sync::Mutex;

use mantle_cuda::{Cuda, DeviceError, DeviceModel, DeviceOptions};
use mantle_engine::forward::Model as CpuModel;
use mantle_engine::kv::KvDtype;
use mantle_engine::loader::{self, LoadOptions};
use mantle_testkit::{argmax, max_abs_diff};

/// Bound on `max |residual delta| / max |residual|` at any layer and position.
/// Worst measured: 5.08e-2 (gemma-3-270m-it), 1.39e-2 (gemma-4-E2B-it.k4).
const LAYER_BOUND: f32 = 1.0e-1;
/// Greedy tokens the device and the CPU must agree on, out of [`GREEDY_STEPS`].
const GREEDY_STEPS: usize = 8;

/// `<bos> The capital of France is` in the Gemma 3/4 vocabularies. A natural
/// prompt avoids the near-tie attention scores an arbitrary token sequence can
/// produce, where one f16 KV ulp can flip the greedy token.
const PROMPT: [u32; 6] = [2, 818, 5279, 529, 7001, 563];

/// Serialize GPU tests so resident models never share device memory.
static GPU_LOCK: Mutex<()> = Mutex::new(());

fn cuda_available() -> bool {
    match Cuda::new() {
        Ok(_) => true,
        Err(error) if error.is_unavailable() => {
            mantle_testkit::skip!("skipping Gemma device gate: {error}");
            false
        }
        Err(error) => panic!("CUDA device exists but initialization failed: {error}"),
    }
}

/// One container under the gate.
struct Case {
    name: &'static str,
    env: &'static str,
    fallback: &'static str,
    /// Bound on `max |logit delta| / max |logit|`, with headroom over the
    /// worst measured value on the RTX 3050 and Carina.
    logit_bound: f32,
}

const CASES: &[Case] = &[
    Case {
        name: "gemma-3-270m-it",
        env: "MANTLE_GEMMA3_DEVICE_MODEL",
        fallback: "/work/models/mcf/gemma-3-270m-it.mcf",
        // Measured up to 8.43e-2 (gemma-3-270m-it.k4).
        logit_bound: 2.0e-1,
    },
    Case {
        name: "gemma-4-E2B-it.k4",
        env: "MANTLE_GEMMA4_DEVICE_MODEL",
        fallback: "/work/models/mcf/gemma-4-E2B-it.k4.mcf",
        // Measured up to 1.04e-1 (gemma-4-E4B-it.k4).
        logit_bound: 2.0e-1,
    },
];

/// `max |a - b| / max |a|`, the scale the bounds are quoted in.
fn relative_delta(reference: &[f32], other: &[f32]) -> f32 {
    let scale = reference
        .iter()
        .fold(0.0f32, |acc, value| acc.max(value.abs()))
        .max(1e-30);
    max_abs_diff(reference, other) / scale
}

fn cpu_model(path: &PathBuf, max_context: usize) -> CpuModel {
    // The device keeps its KV cache in f16; the CPU reference must store the
    // same truncation or the attention softmax sees different K/V values.
    let options = LoadOptions {
        build_quant_cache: true,
        cache_q8: true,
        cache_type: KvDtype::F16,
        ..LoadOptions::default()
    };
    let instance = loader::load_model(path, max_context, &options).expect("CPU model loads");
    CpuModel::new(instance).expect("CPU forward initialises")
}

#[test]
fn gemma_device_matches_cpu_per_layer() {
    let _gpu_guard = mantle_testkit::gpu_lock();
    let _guard = GPU_LOCK.lock().unwrap_or_else(|error| error.into_inner());
    if !cuda_available() {
        return;
    }
    for case in CASES {
        let path = PathBuf::from(std::env::var(case.env).unwrap_or_else(|_| case.fallback.into()));
        if !path.exists() {
            mantle_testkit::skip!("skipping {}: {} not present", case.name, path.display());
            continue;
        }
        let max_context = 64;
        let options = DeviceOptions {
            max_context,
            ..DeviceOptions::default()
        };
        let mut device = match DeviceModel::load(Cuda::new().expect("device"), &path, &options) {
            Ok(model) => model,
            Err(DeviceError::InsufficientVram { needed, free, .. }) => {
                mantle_testkit::skip!(
                    "skipping {}: resident plan needs {needed} bytes, {free} free",
                    case.name
                );
                continue;
            }
            Err(error) => panic!("{}: device load failed: {error}", case.name),
        };
        let mut cpu = cpu_model(&path, max_context);

        let mut worst_layer = 0.0f32;
        let mut worst_logit = 0.0f32;
        let mut prompt_logits = None;
        for (position, &token) in PROMPT.iter().enumerate() {
            let mut cpu_taps: Vec<Vec<f32>> = Vec::new();
            let cpu_logits = cpu
                .forward_token_with_taps(token as i32, &mut |layer, values| {
                    assert_eq!(layer, cpu_taps.len() as i32 - 1, "tap order");
                    cpu_taps.push(values.to_vec());
                })
                .expect("CPU forward");
            let (device_logits, device_taps) = device
                .forward_token_with_taps(token)
                .expect("device forward");
            assert_eq!(
                cpu_taps.len(),
                device_taps.len(),
                "{}: tap count",
                case.name
            );
            for (index, (cpu_row, device_row)) in
                cpu_taps.iter().zip(device_taps.iter()).enumerate()
            {
                let delta = relative_delta(cpu_row, device_row);
                assert!(
                    delta <= LAYER_BOUND,
                    "{}: position {position} tap {index} diverges by {delta:e} relative (bound {LAYER_BOUND:e})",
                    case.name
                );
                worst_layer = worst_layer.max(delta);
            }
            let relative = relative_delta(&cpu_logits, &device_logits);
            assert!(
                relative <= case.logit_bound,
                "{}: position {position} logits diverge by {relative:e} relative (bound {:e})",
                case.name,
                case.logit_bound
            );
            worst_logit = worst_logit.max(relative);
            prompt_logits = Some((cpu_logits, device_logits));
        }
        let (cpu_logits, device_logits) = prompt_logits.expect("prompt ran");
        assert_eq!(
            argmax(&cpu_logits),
            argmax(&device_logits),
            "{}: prompt argmax differs",
            case.name
        );

        // Greedy continuation: the device and the CPU must pick the same tokens,
        // which is the end-to-end consequence of matching logits.
        let mut cpu_next = argmax(&cpu_logits) as u32;
        let mut device_next = argmax(&device_logits) as u32;
        let mut agreed = 0usize;
        for step in 0..GREEDY_STEPS {
            assert_eq!(
                cpu_next, device_next,
                "{}: greedy token {step} differs (cpu {cpu_next}, device {device_next})",
                case.name
            );
            agreed += 1;
            let cpu_logits = cpu
                .forward_token(cpu_next as i32)
                .expect("CPU greedy forward");
            let device_logits = device
                .forward_token(device_next)
                .expect("device greedy forward");
            cpu_next = argmax(&cpu_logits) as u32;
            device_next = argmax(&device_logits) as u32;
        }
        assert_eq!(agreed, GREEDY_STEPS, "{}: greedy agreement", case.name);

        let model_name = path
            .file_stem()
            .map(|stem| stem.to_string_lossy().into_owned())
            .unwrap_or_else(|| case.name.to_string());
        println!(
            "{model_name}: worst layer {worst_layer:e}, worst logit {worst_logit:e} relative, {agreed}/{GREEDY_STEPS} greedy"
        );
        assert!(
            worst_logit <= case.logit_bound,
            "{}: worst relative logit divergence {worst_logit:e} exceeds {:e}",
            case.name,
            case.logit_bound
        );
    }
}

/// A prompt must take the exact per-token path (the batch kernels run one SiLU
/// FFN, one shared head geometry and its own KV per layer), and its last logits
/// must still match the CPU prompt.
#[test]
fn gemma_device_prefill_falls_back_to_the_token_path() {
    let _gpu_guard = mantle_testkit::gpu_lock();
    let _guard = GPU_LOCK.lock().unwrap_or_else(|error| error.into_inner());
    if !cuda_available() {
        return;
    }
    for case in CASES {
        let path = PathBuf::from(std::env::var(case.env).unwrap_or_else(|_| case.fallback.into()));
        if !path.exists() {
            continue;
        }
        let max_context = 64;
        let options = DeviceOptions {
            max_context,
            ..DeviceOptions::default()
        };
        let mut device = match DeviceModel::load(Cuda::new().expect("device"), &path, &options) {
            Ok(model) => model,
            Err(DeviceError::InsufficientVram { .. }) => continue,
            Err(error) => panic!("{}: device load failed: {error}", case.name),
        };
        let mut cpu = cpu_model(&path, max_context);
        let device_logits = device.prefill(&PROMPT).expect("device prefill");
        let stats = device.last_prefill().clone();
        assert!(!stats.batched, "{}: prefill must not batch", case.name);
        assert!(
            stats.fallback_reason.is_some(),
            "{}: prefill must record why it fell back",
            case.name
        );
        let cpu_logits = cpu
            .prefill(&PROMPT.iter().map(|&token| token as i32).collect::<Vec<_>>())
            .expect("CPU prefill");
        let relative = relative_delta(&cpu_logits, &device_logits);
        assert!(
            relative <= case.logit_bound,
            "{}: prefill logits diverge by {relative:e} relative (bound {:e}): {}",
            case.name,
            case.logit_bound,
            stats.fallback_reason.unwrap_or_default()
        );
    }
}

/// The residency report must stay consistent with the per-layer scratch the
/// Gemma 4 path sizes: the assertion inside `DeviceModel::from_instance` is a
/// `debug_assert`, so a debug run of this test is what proves the accounting.
#[test]
fn gemma_device_residency_report_is_consistent() {
    let _gpu_guard = mantle_testkit::gpu_lock();
    let _guard = GPU_LOCK.lock().unwrap_or_else(|error| error.into_inner());
    if !cuda_available() {
        return;
    }
    for case in CASES {
        let path = PathBuf::from(std::env::var(case.env).unwrap_or_else(|_| case.fallback.into()));
        if !path.exists() {
            continue;
        }
        let options = DeviceOptions {
            max_context: 64,
            ..DeviceOptions::default()
        };
        match DeviceModel::load(Cuda::new().expect("device"), &path, &options) {
            Ok(model) => {
                let report = model.residency();
                assert_eq!(
                    report.total_needed,
                    report.weight_bytes + report.kv_bytes + report.scratch_bytes,
                    "{}: residency total",
                    case.name
                );
            }
            Err(DeviceError::InsufficientVram { .. }) => continue,
            Err(error) => panic!("{}: device load failed: {error}", case.name),
        }
    }
}
