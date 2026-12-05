//! Device gate for Qwen3.5 hybrid decoders (Gated DeltaNet + fused Q+gate).
//!
//! Compares `DeviceModel` against `mantle_engine::forward::Model` per layer and
//! per output logit across prompt processing, greedy generation, `prefill`, and
//! `reset`.

#![cfg(feature = "full-parity")]

use std::path::{Path, PathBuf};

use mantle_cuda::{Cuda, DeviceError, DeviceModel, DeviceOptions};
use mantle_engine::forward::Model as CpuModel;
use mantle_engine::kv::KvDtype;
use mantle_engine::loader::{self, LoadOptions};
use mantle_testkit::{argmax, max_abs_diff};

const PROMPT: [u32; 5] = [760, 6511, 314, 9338, 369];
const GREEDY_STEPS: usize = 8;
const LAYER_BOUND: f32 = 1.0e-1;
const LOGIT_BOUND: f32 = 2.0e-1;

struct Fixture {
    name: &'static str,
    env: &'static str,
    default_path: &'static str,
}

const FIXTURES: &[Fixture] = &[
    Fixture {
        name: "Qwen3.5-0.8B",
        env: "MANTLE_QWEN35_08B_MODEL",
        default_path: "/work/models/mcf/Qwen3.5-0.8B.mcf",
    },
    Fixture {
        name: "Qwen3.5-2B.k4",
        env: "MANTLE_QWEN35_2B_K4_MODEL",
        default_path: "/work/models/mcf/Qwen3.5-2B.k4.mcf",
    },
];

fn rel_err(expected: &[f32], actual: &[f32]) -> f32 {
    let denom = expected
        .iter()
        .fold(0.0f32, |acc, v| acc.max(v.abs()))
        .max(1e-30);
    max_abs_diff(expected, actual) / denom
}

fn load_pair(path: &Path, max_context: usize) -> Option<(DeviceModel, CpuModel)> {
    let cuda = match Cuda::new() {
        Ok(c) => c,
        Err(err) if err.is_unavailable() => {
            mantle_testkit::skip!("skipping Qwen3.5 device gate: {err}");
            return None;
        }
        Err(err) => panic!("CUDA init failed: {err}"),
    };
    let dev_opts = DeviceOptions {
        max_context,
        ..DeviceOptions::default()
    };
    let device = match DeviceModel::load(cuda, path, &dev_opts) {
        Ok(m) => m,
        Err(DeviceError::InsufficientVram { needed, free, .. }) => {
            mantle_testkit::skip!(
                "skipping {}: needs {needed} bytes, {free} free",
                path.display()
            );
            return None;
        }
        Err(err) => panic!("{} device load failed: {err}", path.display()),
    };
    let cpu_opts = LoadOptions {
        build_quant_cache: true,
        cache_q8: true,
        cache_type: KvDtype::F16,
        ..LoadOptions::default()
    };
    let instance = loader::load_model(path, max_context, &cpu_opts).expect("CPU model loads");
    let cpu = CpuModel::new(instance).expect("CPU forward init");
    Some((device, cpu))
}

#[test]
fn qwen35_device_matches_cpu_and_resets_cleanly() {
    let _gpu_guard = mantle_testkit::gpu_lock();
    for fixture in FIXTURES {
        let path = PathBuf::from(
            std::env::var(fixture.env).unwrap_or_else(|_| fixture.default_path.to_string()),
        );
        if !path.exists() {
            mantle_testkit::skip!("skipping {}: {} absent", fixture.name, path.display());
            continue;
        }
        let Some((mut device, mut cpu)) = load_pair(&path, 64) else {
            continue;
        };

        let mut worst_layer = 0.0f32;
        let mut worst_logit = 0.0f32;
        let mut last_cpu = Vec::new();
        let mut last_dev = Vec::new();
        for (pos, &tok) in PROMPT.iter().enumerate() {
            let mut cpu_taps = Vec::new();
            last_cpu = cpu
                .forward_token_with_taps(tok as i32, &mut |layer, row| {
                    assert_eq!(layer, cpu_taps.len() as i32 - 1);
                    cpu_taps.push(row.to_vec());
                })
                .expect("CPU forward");
            let (dev_logits, dev_taps) =
                device.forward_token_with_taps(tok).expect("device forward");
            last_dev = dev_logits;

            assert_eq!(
                cpu_taps.len(),
                dev_taps.len(),
                "{}: tap count",
                fixture.name
            );
            for (layer_idx, (c_row, d_row)) in cpu_taps.iter().zip(dev_taps.iter()).enumerate() {
                let err = rel_err(c_row, d_row);
                assert!(
                    err <= LAYER_BOUND,
                    "{}: pos {pos} tap {layer_idx} rel err {err:e} > {LAYER_BOUND:e}",
                    fixture.name
                );
                worst_layer = worst_layer.max(err);
            }
            let logit_err = rel_err(&last_cpu, &last_dev);
            assert!(
                logit_err <= LOGIT_BOUND,
                "{}: pos {pos} logit rel err {logit_err:e} > {LOGIT_BOUND:e}",
                fixture.name
            );
            worst_logit = worst_logit.max(logit_err);
        }

        let mut c_tok = argmax(&last_cpu) as u32;
        let mut d_tok = argmax(&last_dev) as u32;
        for step in 0..GREEDY_STEPS {
            assert_eq!(
                c_tok, d_tok,
                "{}: greedy token {step} differs",
                fixture.name
            );
            let c_logits = cpu.forward_token(c_tok as i32).expect("CPU step");
            let d_logits = device.forward_token(d_tok).expect("device step");
            let logit_err = rel_err(&c_logits, &d_logits);
            assert!(
                logit_err <= LOGIT_BOUND,
                "{}: greedy step {step} logit rel err {logit_err:e} > {LOGIT_BOUND:e}",
                fixture.name
            );
            worst_logit = worst_logit.max(logit_err);
            c_tok = argmax(&c_logits) as u32;
            d_tok = argmax(&d_logits) as u32;
        }

        // Verify `reset` zeros DeltaNet recurrent & conv states and batched
        // `prefill` matches token-by-token logits cleanly.
        device.reset().expect("device reset");
        let prefill_logits = device.prefill(&PROMPT).expect("device prefill");
        assert!(
            device.last_prefill().batched,
            "{}: Qwen3.5 should use batched prefill (fallback: {:?})",
            fixture.name,
            device.last_prefill().fallback_reason
        );
        let prefill_rel = rel_err(&last_dev, &prefill_logits);
        assert!(
            prefill_rel <= 5.0e-2,
            "{}: batched prefill differed from token-by-token prompt by {prefill_rel:e}",
            fixture.name
        );
        assert_eq!(
            argmax(&last_dev),
            argmax(&prefill_logits),
            "{}: batched prefill argmax differs from token-by-token prompt",
            fixture.name
        );

        // Verify a second `reset` + chunked batched `prefill` matches single-shot.
        device.reset().expect("second device reset");
        device.cap_prefill_batch_rows(2);
        let prefill_chunked = device.prefill(&PROMPT).expect("chunked device prefill");
        assert!(device.last_prefill().batched);
        assert_eq!(device.last_prefill().chunks, 3);
        let chunk_rel = rel_err(&prefill_logits, &prefill_chunked);
        assert!(
            chunk_rel <= 5.0e-2,
            "{}: chunked prefill differed from single-shot by {chunk_rel:e}",
            fixture.name
        );

        // Verify a third `reset` + single-shot `prefill` is bit-identical to the first.
        device.reset().expect("third device reset");
        device.cap_prefill_batch_rows(0);
        let prefill_logits_2 = device.prefill(&PROMPT).expect("second device prefill");
        assert_eq!(
            max_abs_diff(&prefill_logits, &prefill_logits_2),
            0.0,
            "{}: reset + batched prefill was not bit-identical",
            fixture.name
        );

        println!(
            "{}: worst layer {worst_layer:e}, worst logit {worst_logit:e}, prefill rel {prefill_rel:e}, chunk rel {chunk_rel:e}, {GREEDY_STEPS}/{GREEDY_STEPS} greedy, reset exact",
            fixture.name
        );
    }
}
