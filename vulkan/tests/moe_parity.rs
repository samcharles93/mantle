//! CPU-versus-Vulkan parity for routed mixture-of-experts models, on the tiny
//! oracle fixtures, in their stored dtype and with the expert matrices
//! re-encoded into every format the Vulkan kernels read.

use mantle_engine::generate::Model;
use mantle_engine::kv::KvDtype;
use mantle_engine::loader::{LoadOptions, load_model, weight_from_mat};
use mantle_engine::model::Mat;
use mantle_engine::runner::Runner;
use mantle_engine::runtime::{Instance, MoEExperts, StackedMat};
use mantle_kernels::gemm::quant::{QuantMat, dequantize_row};
use mantle_vulkan::{VulkanDevice, VulkanDeviceOptions, VulkanModel};
use mcf::DType;

const MAX_CONTEXT: usize = 64;

/// The options `VulkanModel::load` uses, so a re-encoded 4-bit weight stays in
/// the payload layout the device kernels read.
fn options() -> LoadOptions {
    LoadOptions {
        build_quant_cache: false,
        cache_q8: false,
        cache_type: KvDtype::F16,
        disable_swa: false,
        load_mtp: false,
    }
}

fn load(fixture: &str) -> Instance {
    let path = std::path::Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("../oracle")
        .join(fixture)
        .join("tiny-model/tiny.mcf");
    load_model(path, MAX_CONTEXT, &options()).expect("load tiny fixture")
}

fn max_diff(a: &[f32], b: &[f32]) -> f32 {
    assert!(a.iter().chain(b).all(|x| x.is_finite()));
    mantle_testkit::max_abs_diff_checked(a, b, "MoE logits")
}

fn argmax(row: &[f32]) -> i32 {
    row.iter()
        .enumerate()
        .max_by(|a, b| a.1.total_cmp(b.1))
        .unwrap()
        .0 as i32
}

fn prompt(instance: &Instance) -> Vec<i32> {
    let vocab = instance.config.vocab_size as i32;
    (0..40).map(|i| (i * 7 + 3) % vocab).collect()
}

/// Logits after a batched prefill, after four greedy decode steps, and after
/// a token-by-token replay of the prompt.
struct Trace {
    prefill: Vec<f32>,
    decode: Vec<Vec<f32>>,
    replay: Vec<f32>,
}

fn trace_cpu(instance: Instance, prompt: &[i32]) -> Trace {
    let mut cpu = Runner::load(instance).expect("cpu runner");
    let prefill = cpu.prefill(prompt).expect("cpu prefill");
    let mut next = argmax(&prefill);
    let mut decode = Vec::new();
    for _ in 0..4 {
        let row = cpu.forward_token(next).expect("cpu step");
        next = argmax(&row);
        decode.push(row);
    }
    cpu.reset();
    let mut replay = Vec::new();
    for &t in prompt {
        replay = cpu.forward_token(t).expect("cpu token");
    }
    Trace {
        prefill,
        decode,
        replay,
    }
}

/// Drives the device with the CPU's own greedy tokens so a near-tie cannot
/// put the two runs on different continuations.
fn trace_vulkan(instance: Instance, prompt: &[i32], cpu: &Trace) -> Trace {
    let mut vk = VulkanModel::from_instance(instance, &VulkanDeviceOptions::default())
        .expect("vulkan model accepts the routed fixture");
    let prefill = Model::prefill(&mut vk, prompt).expect("vk prefill");
    let mut next = argmax(&cpu.prefill);
    let mut decode = Vec::new();
    for want in &cpu.decode {
        decode.push(Model::forward_token(&mut vk, next).expect("vk step"));
        next = argmax(want);
    }
    Model::reset(&mut vk);
    let mut replay = Vec::new();
    for &t in prompt {
        replay = Model::forward_token(&mut vk, t).expect("vk token");
    }
    Trace {
        prefill,
        decode,
        replay,
    }
}

fn worst(cpu: &Trace, vk: &Trace) -> f32 {
    let steps = cpu
        .decode
        .iter()
        .zip(&vk.decode)
        .map(|(c, v)| max_diff(c, v));
    [
        max_diff(&cpu.prefill, &vk.prefill),
        max_diff(&cpu.replay, &vk.replay),
    ]
    .into_iter()
    .chain(steps)
    .fold(0.0, f32::max)
}

fn has_device() -> bool {
    VulkanDevice::new().is_ok()
}

/// One fixture in its stored dtype: the batched prefill goes through
/// gather/scatter, the single-token steps through the decode path.
fn check_stored(fixture: &str, tol: f32) {
    if !has_device() {
        eprintln!("skipping {fixture}: no Vulkan device");
        return;
    }
    let p = prompt(&load(fixture));
    let cpu = trace_cpu(load(fixture), &p);
    let vk = trace_vulkan(load(fixture), &p, &cpu);
    let diff = worst(&cpu, &vk);
    println!("{fixture}: stored dtype worst max_abs_diff {diff:.3e}");
    assert!(diff < tol, "{fixture} diff {diff} >= {tol}");
    assert_eq!(
        argmax(&cpu.prefill),
        argmax(&vk.prefill),
        "{fixture} argmax"
    );
    for (i, (expected, actual)) in cpu.decode.iter().zip(&vk.decode).enumerate() {
        assert_eq!(
            argmax(expected),
            argmax(actual),
            "{fixture} greedy step {i}"
        );
    }
}

#[test]
fn rejects_inconsistent_expert_counts_and_widths_before_upload() {
    for fixture in ["lfm2_moe", "qwen3_5_moe"] {
        let mut instance = load(fixture);
        let block = instance
            .layers
            .iter_mut()
            .find_map(|l| l.moe.as_mut())
            .unwrap();
        match &mut block.experts {
            MoEExperts::Separate(list) => {
                list.pop();
            }
            MoEExperts::Stacked(stack) => stack.intermediate += 1,
        }
        let error = VulkanModel::from_instance(instance, &VulkanDeviceOptions::default())
            .err()
            .expect("invalid expert geometry must be rejected");
        assert!(
            error.to_string().contains("router or expert dimensions"),
            "{error}"
        );
    }
}

#[test]
fn lfm2_moe_matches_cpu() {
    check_stored("lfm2_moe", 2e-3);
}

#[test]
fn qwen3_5_moe_matches_cpu() {
    check_stored("qwen3_5_moe", 2e-3);
}

#[test]
fn minicpm5_moe_matches_cpu() {
    check_stored("minicpm5_moe", 2e-3);
}

fn f16_bits(v: f32) -> u16 {
    let bits = v.to_bits();
    let sign = ((bits >> 31) & 1) as u16;
    let exp = ((bits >> 23) & 0xFF) as i32;
    if exp == 0 {
        return sign << 15;
    }
    let h_exp = (exp - 127 + 15).clamp(1, 30) as u16;
    (sign << 15) | (h_exp << 10) | (((bits >> 13) & 0x3FF) as u16)
}

fn source(rows: usize, cols: usize, seed: usize) -> Vec<f32> {
    (0..rows * cols)
        .map(|i| {
            let h = (i + seed * 7919).wrapping_mul(2_654_435_761) >> 7;
            ((h % 509) as f32 / 254.0 - 1.0) * 0.08
        })
        .collect()
}

/// Payload for a `[rows, cols]` matrix of `dtype`. Block formats without an
/// encoder are filled with small scales and arbitrary codes, which is all a
/// parity check needs: both sides read the same bytes.
fn encode(dtype: DType, rows: usize, cols: usize, seed: usize) -> (DType, Vec<u8>) {
    let src = source(rows, cols, seed);
    match dtype {
        DType::F16 => (
            dtype,
            src.iter()
                .flat_map(|&v| f16_bits(v).to_le_bytes())
                .collect(),
        ),
        DType::BF16 => (
            dtype,
            src.iter()
                .flat_map(|&v| mcf::bf16_from_f32(v).to_le_bytes())
                .collect(),
        ),
        DType::Q8 | DType::K4 => {
            let size =
                mcf::quant_payload_size(&[rows as u64, cols as u64], dtype).unwrap() as usize;
            let layout =
                mantle_kernels::gemm::layout::quant_layout(rows, cols, dtype, size).unwrap();
            let mut raw = vec![0u8; size];
            for s in 0..layout.scale_count {
                let at = layout.scale_off + s * 2;
                let scale = 0.0004 + (s % 5) as f32 * 1e-4;
                raw[at..at + 2].copy_from_slice(&f16_bits(scale).to_le_bytes());
            }
            for s in 0..layout.sub_scale_count {
                raw[layout.sub_scale_off + s] = 1 + ((s * 29 + seed) % 63) as u8;
            }
            for (i, b) in raw[layout.data_off..].iter_mut().enumerate() {
                *b = ((i + seed).wrapping_mul(0x9e37_79b9) >> 11) as u8;
            }
            (dtype, raw)
        }
        d if d.is_nq() => mcf::encode_nq_tensor(&src, rows, cols, 32).unwrap(),
        d if d.is_aq() => (d, mcf::encode_aq_tensor(&src, rows, cols, d).unwrap()),
        d if d.is_tq() => mcf::encode_tq_tensor(&src, rows, cols, 64).unwrap(),
        d if d.is_tc() => {
            let (bits, group) = mcf::tc_params(d).unwrap();
            mcf::encode_tc_tensor(&src, rows, cols, bits, group).unwrap()
        }
        other => panic!("no encoder for {other}"),
    }
}

fn mat(dtype: DType, rows: usize, cols: usize, seed: usize) -> Mat {
    let (dtype, raw) = encode(dtype, rows, cols, seed);
    Mat::from_owned_raw(rows, cols, dtype, raw).expect("encoded matrix")
}

/// Re-encodes every separately stored expert matrix whose width suits the
/// format. The tiny fixtures' 16-wide down projections do not, and stay as
/// stored.
fn swap_separate(instance: &mut Instance, dtype: DType) -> usize {
    let mut swapped = 0;
    for slot in instance.weight_slots() {
        let name = slot.weight.name().to_string();
        let (rows, cols) = (slot.weight.rows(), slot.weight.cols());
        if !name.contains(".experts.") || cols % 64 != 0 {
            continue;
        }
        let m = mat(dtype, rows, cols, swapped);
        *slot.weight = weight_from_mat(&name, m, slot.allow_repack, &options()).expect("weight");
        swapped += 1;
    }
    swapped
}

fn swap_stacked(instance: &mut Instance, dtype: DType) -> usize {
    let names: Vec<String> = instance
        .layers
        .iter()
        .filter_map(|l| l.moe.as_ref())
        .filter_map(|m| match &m.experts {
            MoEExperts::Stacked(s) => Some(s.gate_up_name.clone()),
            MoEExperts::Separate(_) => None,
        })
        .collect();
    let mut swapped = 0;
    for name in names {
        for slot in instance.stacked_slots_named(&name) {
            let rows = slot.experts * slot.rows_per_expert;
            let m = mat(dtype, rows, slot.cols, swapped);
            *slot.weight = if matches!(dtype, DType::F16 | DType::BF16) {
                StackedMat::Dense(m)
            } else {
                StackedMat::Quant(m)
            };
            swapped += 1;
        }
    }
    swapped
}

/// Runs `fixture` with its expert matrices re-encoded as `dtype`, and checks
/// that the re-encoding moved the CPU logits, so a pass cannot come from the
/// swap being a no-op.
fn check_swapped(fixture: &str, dtype: DType, stacked: bool) {
    if !has_device() {
        eprintln!("skipping {fixture} {dtype}: no Vulkan device");
        return;
    }
    let swap = |mut i: Instance| {
        let n = if stacked {
            swap_stacked(&mut i, dtype)
        } else {
            swap_separate(&mut i, dtype)
        };
        assert!(n > 0, "{fixture}: nothing to re-encode as {dtype}");
        i
    };
    let p = prompt(&load(fixture));
    let stored = trace_cpu(load(fixture), &p);
    let cpu = trace_cpu(swap(load(fixture)), &p);
    let vk = trace_vulkan(swap(load(fixture)), &p, &cpu);
    let diff = worst(&cpu, &vk);
    let moved = max_diff(&stored.prefill, &cpu.prefill);
    println!("{fixture} {dtype}: cpu-vs-vulkan {diff:.3e}, swap moved cpu logits by {moved:.3e}");
    // The two sides quantise activations differently, so the bound is a share
    // of how far the re-encoding moved the logits, which a wrong kernel would
    // exceed by an order of magnitude.
    assert!(
        moved > 1e-2,
        "{fixture} {dtype}: swap barely changed the logits"
    );
    assert!(
        diff < 0.08 * moved,
        "{fixture} {dtype}: diff {diff} against a swap of {moved}"
    );
}

#[test]
fn separate_experts_match_cpu_in_every_format() {
    for dtype in [
        DType::F16,
        DType::BF16,
        DType::Q8,
        DType::K4,
        mcf::nq_dtype(32).unwrap(),
        mcf::aq_dtype(mcf::AqForm::Offset),
        mcf::aq_dtype(mcf::AqForm::Min),
        mcf::tq_dtype(64).unwrap(),
        mcf::tc_dtype(2, 64).unwrap(),
        mcf::tc_dtype(3, 64).unwrap(),
    ] {
        check_swapped("lfm2_moe", dtype, false);
    }
}

#[test]
fn stacked_experts_match_cpu_in_every_format() {
    for dtype in [
        DType::F16,
        DType::BF16,
        DType::Q8,
        mcf::nq_dtype(32).unwrap(),
        mcf::tq_dtype(64).unwrap(),
        mcf::tc_dtype(2, 64).unwrap(),
        mcf::tc_dtype(3, 64).unwrap(),
    ] {
        check_swapped("qwen3_5_moe", dtype, true);
    }
}

/// K4 and AQ are rank-2 runtime replacements, not on-disk rank-3 formats.
/// Decode the unsplit rows for the CPU; rotate by one expert for a wrong input.
fn stacked_with_reference(dtype: DType) -> (Instance, Instance, Instance) {
    let mut gpu = load("qwen3_5_moe");
    let mut cpu = load("qwen3_5_moe");
    let mut wrong = load("qwen3_5_moe");
    for (seed, layer) in gpu.layers.iter_mut().enumerate() {
        let Some(moe) = &mut layer.moe else { continue };
        let MoEExperts::Stacked(s) = &mut moe.experts else {
            continue;
        };
        for (name, slot) in [
            (&s.gate_up_name, &mut s.gate_up),
            (&s.down_name, &mut s.down),
        ] {
            let (rows, cols) = (slot.rows(), slot.cols());
            let mut src = source(rows, cols, seed);
            // Vary magnitudes between blocks so K4 sub-scales are not flat.
            for (i, v) in src.iter_mut().enumerate() {
                *v *= 0.5 + (i / 32 % 7) as f32 / 6.0;
            }
            let raw = if dtype == DType::K4 {
                mcf::encode_k_tensor(&src, rows, cols, 4).unwrap()
            } else {
                mcf::encode_aq_tensor(&src, rows, cols, dtype).unwrap()
            };
            let q = QuantMat {
                rows,
                cols,
                dtype,
                raw: &raw,
                cache: None,
                packed4x8: None,
            };
            for (r, row) in src.chunks_exact_mut(cols).enumerate() {
                dequantize_row(row, &q, r).unwrap();
            }
            for (model, shift) in [(&mut cpu, 0), (&mut wrong, rows / s.experts)] {
                src.rotate_left(shift * cols);
                let bytes = src.iter().flat_map(|v| v.to_le_bytes()).collect();
                *model.stacked_slots_named(name)[0].weight =
                    StackedMat::Dense(Mat::from_owned(rows, cols, DType::F32, bytes).unwrap());
            }
            *slot = StackedMat::Quant(Mat::from_owned_raw(rows, cols, dtype, raw).unwrap());
        }
    }
    (gpu, cpu, wrong)
}

#[test]
fn stacked_k4_and_affine_match_unsplit_dequantized_rows() {
    let Ok(dev) = VulkanDevice::new() else {
        eprintln!("skipping stacked K4 and AQ: no Vulkan device");
        return;
    };
    println!("stacked K4 and AQ on {}", dev.info().name);
    drop(dev);
    for dtype in [
        DType::K4,
        mcf::aq_dtype(mcf::AqForm::Offset),
        mcf::aq_dtype(mcf::AqForm::Min),
    ] {
        let (gpu, cpu, wrong) = stacked_with_reference(dtype);
        let p = prompt(&cpu);
        let cpu = trace_cpu(cpu, &p);
        let shifted = max_diff(&cpu.prefill, &trace_cpu(wrong, &p).prefill);
        let diff = worst(&cpu, &trace_vulkan(gpu, &p, &cpu));
        println!("{dtype}: worst max_abs_diff {diff:.3e}, shifted experts {shifted:.3e}");
        // K4 decode uses Q8 activations. AQ reads the same f32 values as the reference.
        let tol = if dtype == DType::K4 { 1e-2 } else { 2e-3 };
        assert!(
            shifted > 1e-2 && diff < tol && diff < 0.08 * shifted,
            "{dtype}: {diff} vs {shifted}"
        );
    }
}
