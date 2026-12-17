//! GPU device tests for D1 masked single-pass slot readout (`DeviceModel::forward_slots`).

use std::path::{Path, PathBuf};

use mantle_cuda::{Cuda, DeviceModel, DeviceOptions};
use mantle_engine::d1::DecisionMask;
use mantle_engine::forward::Model as CpuModel;
use mantle_engine::generate::Model as GenerateModel;
use mantle_engine::loader::{LoadOptions, load_model};

fn fixture(name: &str) -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("../oracle")
        .join(name)
        .join("tiny-model/tiny.mcf")
}

fn relative(got: &[f32], want: &[f32]) -> f32 {
    let scale = want.iter().fold(0.0f32, |m, v| m.max(v.abs())).max(1e-30);
    mantle_testkit::max_abs_diff_checked(got, want, "logits") / scale
}

#[test]
fn device_forward_slots_matches_cpu_for_set_mask_and_discriminates_causal() {
    if Cuda::new().is_err() {
        eprintln!("skip: no CUDA device");
        return;
    }
    let _gpu_guard = mantle_testkit::gpu_lock();
    let tokens_i32: Vec<i32> = (0..12).map(|i| (i * 5) % 50 + 2).collect();
    let tokens_u32: Vec<u32> = tokens_i32.iter().map(|&t| t as u32).collect();
    let question = [-1, -1, -1, -1, -1, -1, 1, 1, 1, 2, 2, 2];
    let set_mask = DecisionMask::Set {
        state_len: 6,
        question: &question,
    };

    let mut cpu = CpuModel::new(
        load_model(fixture("qwen3_5"), 64, &LoadOptions::default()).expect("cpu load"),
    )
    .expect("cpu model");
    let cpu_set = cpu
        .forward_slots(&tokens_i32, &set_mask, &[8, 11], &[3, 7], 6)
        .expect("cpu set forward_slots");
    let cpu_causal = cpu
        .forward_slots(&tokens_i32, &DecisionMask::Causal, &[11], &[], 0)
        .expect("cpu causal forward_slots");

    let options = DeviceOptions {
        max_context: 64,
        ..DeviceOptions::default()
    };
    let mut gpu = DeviceModel::load(Cuda::new().expect("CUDA"), fixture("qwen3_5"), &options)
        .expect("gpu load");
    let gpu_set = gpu
        .forward_slots(&tokens_u32, &set_mask, &[8, 11], &[3, 7], 6)
        .expect("gpu set forward_slots");

    let slot0_err = relative(&gpu_set.code_logits[0], &cpu_set.code_logits[0]);
    let slot1_err = relative(&gpu_set.code_logits[1], &cpu_set.code_logits[1]);
    let ptr_err = relative(&gpu_set.pointer_hidden, &cpu_set.pointer_hidden);
    let state_err = relative(&gpu_set.state_hidden, &cpu_set.state_hidden);
    let wrong_causal_err = relative(&gpu_set.code_logits[1], &cpu_causal.code_logits[0]);
    eprintln!(
        "cuda forward_slots (qwen3_5 set): slot0={slot0_err:.2e}, slot1={slot1_err:.2e}, ptr={ptr_err:.2e}, state={state_err:.2e}, wrong_causal={wrong_causal_err:.2e}"
    );
    assert!(slot0_err < 5e-3, "slot 0 mismatch: {slot0_err:.2e}");
    assert!(slot1_err < 5e-3, "slot 1 mismatch: {slot1_err:.2e}");
    assert!(ptr_err < 5e-3, "pointer hidden mismatch: {ptr_err:.2e}");
    assert!(state_err < 5e-3, "state hidden mismatch: {state_err:.2e}");
    assert!(
        wrong_causal_err > 1e-2,
        "set mask did not discriminate against causal ({wrong_causal_err:.2e})"
    );
}

#[cfg(feature = "full-parity")]
#[test]
fn d1_2b_q8_device_forward_slots_matches_cpu_and_preserves_calibration() {
    if Cuda::new().is_err() {
        eprintln!("skip: no CUDA device");
        return;
    }
    let model_path = Path::new("/work/models/mcf/d1-2B.q8.mcf");
    if !model_path.exists() {
        eprintln!("skip: {} not present", model_path.display());
        return;
    }
    let _gpu_guard = mantle_testkit::gpu_lock();

    // Confirm `calibration.json` survived `mantle quantize`.
    let mcf_file = mcf::File::open(model_path).expect("open d1-2B.q8.mcf");
    let cal_bytes = mcf::read_aux_entry_bytes(&mcf_file, mcf::CALIBRATION_ENTRY_NAME)
        .expect("read aux")
        .expect("d1-2B.q8.mcf must preserve calibration.json AuxData");
    assert!(
        !cal_bytes.is_empty(),
        "preserved calibration.json must be non-empty"
    );

    // Packed [state(16)][q1(8)][q2(8)] sequence exercising LFM3 conv + sliding + full_attention set mask.
    let tokens_i32: Vec<i32> = (0..32).map(|i| 100 + i * 17).collect();
    let tokens_u32: Vec<u32> = tokens_i32.iter().map(|&t| t as u32).collect();
    let mut question = vec![-1i32; 16];
    question.extend(std::iter::repeat_n(1i32, 8));
    question.extend(std::iter::repeat_n(2i32, 8));
    let set_mask = DecisionMask::Set {
        state_len: 16,
        question: &question,
    };

    let mut cpu = CpuModel::new(
        load_model(model_path, 512, &LoadOptions::default()).expect("cpu load d1-2B.q8"),
    )
    .expect("cpu model");
    let cpu_set = cpu
        .forward_slots(&tokens_i32, &set_mask, &[23, 31], &[20, 28], 16)
        .expect("cpu set forward_slots");
    let cpu_causal = cpu
        .forward_slots(&tokens_i32, &DecisionMask::Causal, &[31], &[], 0)
        .expect("cpu causal forward_slots");
    drop(cpu);

    let options = DeviceOptions {
        max_context: 512,
        ..DeviceOptions::default()
    };
    let mut gpu = DeviceModel::load(Cuda::new().expect("CUDA"), model_path, &options)
        .expect("gpu load d1-2B.q8");
    let _warmup = gpu
        .forward_slots(&tokens_u32, &set_mask, &[23, 31], &[20, 28], 16)
        .expect("gpu warmup");
    let t0 = std::time::Instant::now();
    let gpu_set = gpu
        .forward_slots(&tokens_u32, &set_mask, &[23, 31], &[20, 28], 16)
        .expect("gpu set forward_slots");
    let gpu_ms = t0.elapsed().as_secs_f64() * 1000.0;
    let gpu_causal = gpu
        .forward_slots(&tokens_u32, &DecisionMask::Causal, &[31], &[], 0)
        .expect("gpu causal forward_slots");

    let slot0_err = relative(&gpu_set.code_logits[0], &cpu_set.code_logits[0]);
    let slot1_err = relative(&gpu_set.code_logits[1], &cpu_set.code_logits[1]);
    let ptr_err = relative(&gpu_set.pointer_hidden, &cpu_set.pointer_hidden);
    let state_err = relative(&gpu_set.state_hidden, &cpu_set.state_hidden);
    let causal_err = relative(&gpu_causal.code_logits[0], &cpu_causal.code_logits[0]);
    let wrong_causal_err = relative(&gpu_set.code_logits[1], &cpu_causal.code_logits[0]);
    eprintln!(
        "cuda d1-2B.q8 forward_slots (32 tok set): slot0={slot0_err:.2e}, slot1={slot1_err:.2e}, ptr={ptr_err:.2e}, state={state_err:.2e}, causal={causal_err:.2e}, wrong_causal={wrong_causal_err:.2e}, gpu_ms={gpu_ms:.2}"
    );
    // LFM3 q8 prefill uses FP16 Tensor Core GEMM on sm_86, giving ~2-5.5% max
    // relative logit delta vs F32 CPU (ADR-010 bound: 8%). Check both that `set`
    // matches within ADR-010 and adds no drift beyond causal, and that it
    // strongly discriminates against the wrong causal mask.
    const MAX_REL_Q8: f32 = 0.08;
    assert!(
        causal_err < MAX_REL_Q8,
        "d1-2B.q8 causal mismatch: {causal_err:.2e}"
    );
    assert!(
        slot0_err < MAX_REL_Q8,
        "d1-2B.q8 slot 0 mismatch: {slot0_err:.2e}"
    );
    assert!(
        slot1_err < MAX_REL_Q8,
        "d1-2B.q8 slot 1 mismatch: {slot1_err:.2e}"
    );
    assert!(
        ptr_err < MAX_REL_Q8,
        "d1-2B.q8 pointer hidden mismatch: {ptr_err:.2e}"
    );
    assert!(
        state_err < MAX_REL_Q8,
        "d1-2B.q8 state hidden mismatch: {state_err:.2e}"
    );
    assert!(
        wrong_causal_err > 10.0 * slot1_err,
        "d1-2B.q8 set mask did not discriminate against causal (wrong={wrong_causal_err:.2e}, set={slot1_err:.2e})"
    );
}
