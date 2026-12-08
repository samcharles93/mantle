//! Real-checkpoint CUDA vs CPU parity gate for Qwen4-35B-A3B (`nq4-32-q8`).
//!
//! Runs the shipped container with routed experts on host memory
//! (`host_routed_experts: true`), both on a real-text 37-token sequence (in
//! default `Int8Decode::Fast` and `Int8Decode::Exact`) and past the 2,048-token
//! QSA sparse selection threshold.
//!
//! Exact CUDA arithmetic on BF16/F32 weights (`streams`, DeltaNet sigmoid gate,
//! PLE n-gram block, and QSA Top-K selection and gather) is gated below `1e-4`
//! in `qwen4_device.rs`. On the shipped `nq4-32-q8` checkpoint, 413 trunk
//! weights are Q8 (CPU quantizes activations to int8 blocks while CUDA `Fast`
//! uses `dp4a` and `Exact` uses f32 activations) and the 512-expert top-8
//! routers have 8th-vs-9th softmax gaps as small as `8.4e-6`, so sub-percent
//! rounding can flip occasional borderline experts. This gate verifies exact
//! embedding (`pos = 0` tap 0), bounded per-layer stream state (`rel_l2`),
//! tight next-token distribution agreement (mean KL), logit residual bounds
//! with position-discrimination checks for both residual and KL, and top-1
//! agreement rate.
//!
//! Measured on carina (RTX 3060 12 GiB, `KvDtype::F16`):
//! - Short (37 tokens, pos 0..36): `Fast` `max_layer_l2 9.120e-3`, max residual
//!   `1.06e-1` (wrong pos `4.72e-1`), mean KL `0.0100` (wrong pos `11.6558`),
//!   argmax `36/37`, batched prefill (`chunks 1, chunk_rows 37`) `rel 8.39e-2`
//!   (wrong pos `7.32e-1`), KL `0.0244` (wrong pos `15.3449`), argmax
//!   `cpu=9284 prefill=9284`; `Exact` `max_layer_l2 2.558e-2`, max residual
//!   `1.50e-1` (wrong pos `4.95e-1`), mean KL `0.0167` (wrong pos `11.6509`),
//!   argmax `35/37`, batched prefill `rel 8.38e-2` (wrong pos `7.31e-1`), KL
//!   `0.0251` (wrong pos `15.3050`), argmax `cpu=9284 prefill=9284`.
//! - Sparse QSA past threshold (2,060 tokens, checked 12 from pos 2,048,
//!   `Fast`): max residual `1.48e-1` (wrong pos `5.68e-1`), mean KL `0.0001`
//!   (wrong pos `17.6448`), argmax `12/12`.
//!
//! Run on a GPU with at least ~10 GiB free VRAM for long-context QSA (e.g.
//! carina's RTX 3060); the short 128-context gate also fits on a 4 GiB card:
//!
//! ```sh
//! cargo test --release --manifest-path cuda/Cargo.toml --features full-parity --test qwen4_real_device -- --test-threads=1 --nocapture
//! ```

#![cfg(feature = "full-parity")]

use std::path::{Path, PathBuf};

use mantle_cuda::{Cuda, DeviceKvType, DeviceModel, DeviceOptions, Int8Decode};
use mantle_engine::forward::Model;
use mantle_engine::kv::KvDtype;
use mantle_engine::loader::{LoadOptions, load_model};
use mantle_testkit::{max_abs_diff_checked, model_dir};

const MODEL: &str = "Qwen4-35B-A3B.nq4-32-q8.mcf";
const QSA_SPARSITY_TOKENS: usize = 2060;

/// Real 37-token prompt + greedy continuation ("The capital of France is...")
/// from `oracle/qwen4_moe/real_parity.py`.
const REAL_IDS: [u32; 37] = [
    760, 6511, 314, 9338, 369, 11751, 13, 561, 6511, 314, 9564, 369, 19241, 13, 14833, 11, 279,
    6511, 314, 9564, 369, 524, 11751, 13, 1061, 16198, 10695, 70561, 494, 279, 32800, 321, 25133,
    264, 15346, 16988, 314,
];

fn resolve_model() -> PathBuf {
    if let Some(override_path) = std::env::var_os("MANTLE_QWEN4_Q8_MODEL") {
        let path = PathBuf::from(override_path);
        assert!(
            path.exists(),
            "MANTLE_QWEN4_Q8_MODEL points to missing file {}",
            path.display()
        );
        return path;
    }
    let primary = model_dir().join(MODEL);
    if primary.exists() {
        return primary;
    }
    let carina_fallback = PathBuf::from("/mnt/ai_models/mcf").join(MODEL);
    assert!(
        carina_fallback.exists(),
        "shipped Qwen4 container not found at {} or {}; set MANTLE_QWEN4_Q8_MODEL",
        primary.display(),
        carina_fallback.display()
    );
    carina_fallback
}

fn tiled_real_tokens(count: usize) -> Vec<u32> {
    REAL_IDS.iter().copied().cycle().take(count).collect()
}

fn relative(got: &[f32], want: &[f32]) -> f32 {
    let scale = want.iter().fold(0.0f32, |m, v| m.max(v.abs())).max(1e-30);
    max_abs_diff_checked(got, want, "logits") / scale
}

fn rel_l2(got: &[f32], want: &[f32]) -> f64 {
    let mut num = 0.0f64;
    let mut den = 0.0f64;
    for (&g, &w) in got.iter().zip(want) {
        let d = (g - w) as f64;
        let wf = w as f64;
        num += d * d;
        den += wf * wf;
    }
    num.sqrt() / den.sqrt().max(1e-30)
}

fn argmax(values: &[f32]) -> usize {
    values
        .iter()
        .enumerate()
        .max_by(|a, b| a.1.total_cmp(b.1))
        .expect("non-empty logits")
        .0
}

fn kl_divergence(want_logits: &[f32], got_logits: &[f32]) -> f64 {
    let max_w = want_logits
        .iter()
        .copied()
        .fold(f32::NEG_INFINITY, f32::max);
    let max_g = got_logits.iter().copied().fold(f32::NEG_INFINITY, f32::max);
    let log_zw = max_w as f64
        + want_logits
            .iter()
            .map(|&v| ((v - max_w) as f64).exp())
            .sum::<f64>()
            .ln();
    let log_zg = max_g as f64
        + got_logits
            .iter()
            .map(|&v| ((v - max_g) as f64).exp())
            .sum::<f64>()
            .ln();
    let mut kl = 0.0f64;
    for (&w, &g) in want_logits.iter().zip(got_logits) {
        let lp = w as f64 - log_zw;
        let p = lp.exp();
        if p > 0.0 {
            let lq = g as f64 - log_zg;
            kl += p * (lp - lq);
        }
    }
    kl.max(0.0)
}

struct EvalMetrics {
    worst_rel: f32,
    wrong_position: f32,
    mean_kl: f64,
    wrong_pos_kl: f64,
    agreements: usize,
    checked: usize,
    max_layer_l2: f64,
}

fn eval_mode(
    model_path: &Path,
    tokens: &[u32],
    cpu_logits: &[Vec<f32>],
    cpu_pos0_taps: Option<&[Vec<f32>]>,
    context: usize,
    mode: Int8Decode,
) -> EvalMetrics {
    let check_from = tokens.len() - cpu_logits.len();
    let cuda = Cuda::new().expect("CUDA device required for qwen4_real_device");
    let mut device = DeviceModel::load(
        cuda,
        model_path,
        &DeviceOptions {
            max_context: context,
            host_routed_experts: true,
            int8_decode: mode,
            kv_type: DeviceKvType::F16,
            ..DeviceOptions::default()
        },
    )
    .expect("device load");

    let mut worst_rel = 0.0f32;
    let mut wrong_position = f32::INFINITY;
    let mut kl_sum = 0.0f64;
    let mut wrong_kl_sum = 0.0f64;
    let mut wrong_kl_count = 0usize;
    let mut agreements = 0usize;
    let mut checked = 0usize;
    let mut max_layer_l2 = 0.0f64;

    for (pos, &token) in tokens.iter().enumerate() {
        let got = if pos == 0 {
            if let Some(ref_taps) = cpu_pos0_taps {
                let (logits, dev_taps) = device
                    .forward_token_with_taps(token)
                    .expect("device pos 0 taps");
                assert_eq!(dev_taps.len(), ref_taps.len(), "tap count");
                let embed_l2 = rel_l2(&dev_taps[0], &ref_taps[0]);
                assert!(embed_l2 == 0.0, "pos 0 embed rel_l2 {embed_l2:.3e} != 0");
                for (layer_idx, (dev_row, cpu_row)) in
                    dev_taps[1..].iter().zip(&ref_taps[1..]).enumerate()
                {
                    let err = rel_l2(dev_row, cpu_row);
                    assert!(
                        err < 0.06,
                        "[{mode:?}] pos 0 layer {layer_idx} rel_l2 {err:.3e} >= 0.06"
                    );
                    max_layer_l2 = max_layer_l2.max(err);
                }
                logits
            } else {
                device.forward_token(token).expect("device token")
            }
        } else {
            device.forward_token(token).expect("device token")
        };
        if pos >= check_from {
            let want = &cpu_logits[pos - check_from];
            let r = relative(&got, want);
            worst_rel = worst_rel.max(r);
            kl_sum += kl_divergence(want, &got);
            if argmax(&got) == argmax(want) {
                agreements += 1;
            }
            checked += 1;
            if pos > check_from {
                let wrong_want = &cpu_logits[pos - check_from - 1];
                wrong_position = wrong_position.min(relative(&got, wrong_want));
                wrong_kl_sum += kl_divergence(wrong_want, &got);
                wrong_kl_count += 1;
            }
        }
    }

    let mean_kl = kl_sum / checked.max(1) as f64;
    let wrong_pos_kl = wrong_kl_sum / wrong_kl_count.max(1) as f64;
    eprintln!(
        "qwen4 real device [{mode:?}] ({} tokens, checked {checked} from pos {check_from}): max_layer_l2 {max_layer_l2:.3e}, max residual {worst_rel:.2e} (wrong pos {wrong_position:.2e}), mean KL {mean_kl:.4} (wrong pos {wrong_pos_kl:.4}), argmax {agreements}/{checked}",
        tokens.len()
    );
    if check_from == 0 {
        device.reset().expect("reset before batched prefill");
        let prefilled = device.prefill(tokens).expect("batched prefill");
        let stats = device.last_prefill();
        assert!(
            stats.batched,
            "[{mode:?}] expected batched prefill: {stats:?}"
        );
        assert!(
            stats.fallback_reason.is_none(),
            "[{mode:?}] unexpected fallback reason: {stats:?}"
        );
        let want_last = &cpu_logits[tokens.len() - 1];
        let want_prev = &cpu_logits[tokens.len() - 2];
        let p_rel = relative(&prefilled, want_last);
        let p_wrong_rel = relative(&prefilled, want_prev);
        let p_kl = kl_divergence(want_last, &prefilled);
        let p_wrong_kl = kl_divergence(want_prev, &prefilled);
        eprintln!(
            "qwen4 real batched prefill [{mode:?}] ({} tokens, chunks {}, chunk_rows {}): rel {p_rel:.2e} (wrong pos {p_wrong_rel:.2e}), KL {p_kl:.4} (wrong pos {p_wrong_kl:.4}), argmax cpu={} prefill={}",
            stats.prompt_tokens,
            stats.chunks,
            stats.chunk_rows,
            argmax(want_last),
            argmax(&prefilled)
        );
        assert!(
            p_rel < 0.25,
            "[{mode:?}] batched prefill rel {p_rel:.2e} >= 0.25"
        );
        assert!(
            p_wrong_rel > 2.0 * p_rel,
            "[{mode:?}] batched prefill residual cannot discriminate positions: {p_rel:.2e} vs {p_wrong_rel:.2e}"
        );
        assert!(
            p_kl < 0.05,
            "[{mode:?}] batched prefill KL {p_kl:.4} >= 0.05"
        );
        assert!(
            p_wrong_kl > 50.0 * p_kl,
            "[{mode:?}] batched prefill KL cannot discriminate positions: {p_kl:.4} vs {p_wrong_kl:.4}"
        );
    }
    EvalMetrics {
        worst_rel,
        wrong_position,
        mean_kl,
        wrong_pos_kl,
        agreements,
        checked,
        max_layer_l2,
    }
}

fn assert_common_gates(label: &str, m: &EvalMetrics, min_agreement_pct: usize) {
    assert!(
        m.worst_rel < 0.25,
        "{label} CUDA vs CPU logit residual {:.2e} >= 0.25",
        m.worst_rel
    );
    assert!(
        m.wrong_position > 2.0 * m.worst_rel,
        "{label} residual cannot discriminate positions: {:.2e} vs {:.2e}",
        m.worst_rel,
        m.wrong_position
    );
    assert!(m.mean_kl < 0.05, "{label} mean KL {:.4} >= 0.05", m.mean_kl);
    assert!(
        m.wrong_pos_kl > 50.0 * m.mean_kl,
        "{label} KL cannot discriminate positions: {:.4} vs {:.4}",
        m.mean_kl,
        m.wrong_pos_kl
    );
    assert!(
        m.agreements * 100 >= m.checked * min_agreement_pct,
        "{label} greedy argmax agreement {}/{} < {min_agreement_pct}%",
        m.agreements,
        m.checked
    );
}

#[test]
fn qwen4_real_device_matches_cpu_short() {
    let model_path = resolve_model();
    let _gpu_guard = mantle_testkit::gpu_lock();
    let tokens = &REAL_IDS;
    let cpu_opts = LoadOptions {
        cache_type: KvDtype::F16,
        ..LoadOptions::default()
    };
    let cpu_instance = load_model(&model_path, 128, &cpu_opts).expect("cpu load");
    let mut cpu = Model::new(cpu_instance).expect("cpu model");
    let mut cpu_pos0_taps = Vec::new();
    let mut cpu_logits = Vec::with_capacity(tokens.len());
    for (pos, &t) in tokens.iter().enumerate() {
        let out = if pos == 0 {
            cpu.forward_token_with_taps(t as i32, &mut |_layer, row| {
                cpu_pos0_taps.push(row.to_vec());
            })
            .expect("cpu pos 0 taps")
        } else {
            cpu.forward_token(t as i32).expect("cpu token")
        };
        cpu_logits.push(out);
    }
    drop(cpu);

    for mode in [Int8Decode::Fast, Int8Decode::Exact] {
        let m = eval_mode(
            &model_path,
            tokens,
            &cpu_logits,
            Some(&cpu_pos0_taps),
            128,
            mode,
        );
        assert!(
            m.max_layer_l2 < 0.06,
            "[{mode:?}] pos 0 max layer rel_l2 {:.3e} >= 0.06",
            m.max_layer_l2
        );
        assert_common_gates(&format!("short [{mode:?}]"), &m, 85);
    }
}

#[test]
fn qwen4_real_device_matches_cpu_past_qsa_threshold() {
    let model_path = resolve_model();
    let _gpu_guard = mantle_testkit::gpu_lock();
    let tokens = tiled_real_tokens(QSA_SPARSITY_TOKENS);
    let cpu_opts = LoadOptions {
        cache_type: KvDtype::F16,
        ..LoadOptions::default()
    };
    let cpu_instance = load_model(&model_path, 2560, &cpu_opts).expect("cpu load");
    let mut cpu = Model::new(cpu_instance).expect("cpu model");
    let mut cpu_logits = Vec::with_capacity(tokens.len() - 2048);
    for (pos, &token) in tokens.iter().enumerate() {
        let out = cpu.forward_token(token as i32).expect("cpu token");
        if pos >= 2048 {
            cpu_logits.push(out);
        }
    }
    drop(cpu);

    let m = eval_mode(
        &model_path,
        &tokens,
        &cpu_logits,
        None,
        2560,
        Int8Decode::Fast,
    );
    assert_common_gates("sparse QSA [Fast]", &m, 80);
}
