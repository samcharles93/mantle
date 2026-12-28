//! Tiny Muse Glimmer: native mixed weights against the same payloads decoded to f32.

use std::path::Path;

use mantle_engine::forward::Model as CpuModel;
use mantle_engine::generate::Model;
use mantle_engine::kv::KvDtype;
use mantle_engine::loader::{LoadOptions, load_model, weight_from_mat};
use mantle_engine::model::Mat;
use mantle_engine::runtime::Instance;
use mantle_kernels::gemm::quant::{QuantMat, dequantize_row};
use mantle_testkit::{argmax, max_abs_diff};
use mantle_vulkan::{VulkanDevice, VulkanDeviceOptions, VulkanKvType, VulkanModel};
use mcf::{AqForm, DType, aq_dtype, encode_aq_tensor, encode_tc_tensor};

const TOKENS: [i32; 7] = [3, 17, 42, 7, 55, 15, 61];

enum Mix {
    TcEmbeddingAndValue,
    TcFirstFfn,
}

fn mixed_glimmer(mix: Mix, cache_type: KvDtype) -> (Instance, Instance) {
    let path = Path::new(env!("CARGO_MANIFEST_DIR")).join("../oracle/muse_glimmer/tiny.mcf");
    let opts = LoadOptions {
        cache_type,
        ..Default::default()
    };
    let mut device = load_model(&path, 64, &opts).expect("load tiny Glimmer");
    let mut reference = load_model(&path, 64, &opts).unwrap();

    let embedding = device.embeddings.name().to_owned();
    let head = device.output.name().to_owned();
    let layer = &device.layers[0];
    // Limit trellis encoding to one representative FFN or two small matrices.
    let tc_names: Vec<String> = match mix {
        Mix::TcEmbeddingAndValue => vec![
            embedding.clone(),
            layer.wv.as_ref().unwrap().name().to_owned(),
        ],
        Mix::TcFirstFfn => [&layer.ffn_gate, &layer.ffn_up, &layer.ffn_down]
            .map(|w| w.as_ref().unwrap().name().to_owned())
            .into(),
    };
    for (gpu, cpu) in device
        .weight_slots()
        .into_iter()
        .zip(reference.weight_slots())
    {
        let name = cpu.weight.name();
        assert_eq!(gpu.weight.name(), name);
        let tc = tc_names.iter().any(|n| n == name);
        if matches!(mix, Mix::TcFirstFfn) && !tc && name != embedding && name != head {
            continue;
        }
        let mat = gpu.weight.mat();
        assert_eq!(mat.dtype, DType::F32);
        let (rows, cols) = (mat.rows, mat.cols);
        let mut values: Vec<_> = mat
            .raw()
            .as_chunks::<4>()
            .0
            .iter()
            .copied()
            .map(f32::from_le_bytes)
            .collect();
        let (dtype, raw) = if tc {
            encode_tc_tensor(&values, rows, cols, 3, 64).unwrap()
        } else {
            let dtype = aq_dtype(if matches!(mix, Mix::TcEmbeddingAndValue) && name == head {
                AqForm::Min
            } else {
                AqForm::Offset
            });
            (dtype, encode_aq_tensor(&values, rows, cols, dtype).unwrap())
        };

        // Match weight quantization exactly without the CPU quantized kernels' activation rounding.
        let quant = QuantMat {
            rows,
            cols,
            dtype,
            raw: &raw,
            cache: None,
            packed4x8: None,
        };
        for (i, row) in values.chunks_exact_mut(cols).enumerate() {
            dequantize_row(row, &quant, i).unwrap();
        }
        let bytes = values.into_iter().flat_map(f32::to_le_bytes).collect();
        let dense = Mat::from_owned(rows, cols, DType::F32, bytes).unwrap();
        let packed = Mat::from_owned_raw(rows, cols, dtype, raw).unwrap();
        *gpu.weight = weight_from_mat(name, packed, gpu.allow_repack, &opts).unwrap();
        *cpu.weight = weight_from_mat(name, dense, cpu.allow_repack, &opts).unwrap();
    }
    (device, reference)
}

fn run(model: &mut impl Model, tokens: &[i32]) -> [Vec<f32>; 2] {
    let (&next, prompt) = tokens.split_last().unwrap();
    let prefill = model.prefill(prompt).expect("prefill");
    let decode = model.forward_token(next).expect("decode");
    assert!(prefill.iter().chain(&decode).all(|x| x.is_finite()));
    [prefill, decode]
}

fn wrong_input(cpu: &mut CpuModel) -> [Vec<f32>; 2] {
    cpu.reset();
    let mut reversed = TOKENS;
    reversed.reverse();
    run(cpu, &reversed)
}

fn check_logits(phase: &str, got: &[f32], expected: &[f32], wrong: &[f32]) {
    assert!(
        got.iter()
            .chain(expected)
            .chain(wrong)
            .all(|x| x.is_finite())
    );
    let err = max_abs_diff(got, expected);
    let wrong_err = max_abs_diff(wrong, expected);
    eprintln!("Glimmer {phase}: max_err={err:.3e} wrong_input={wrong_err:.3e}");
    assert!(err < 2e-3, "{phase}: max_err={err}");
    assert!(wrong_err > 1e-2, "{phase}: weak wrong-input control");
    assert_eq!(argmax(got), argmax(expected), "{phase}: greedy token");
}

#[test]
fn tiny_glimmer_mixed_tc3_aq4_aq4m_prefill_and_decode() {
    if let Err(err) = VulkanDevice::new() {
        eprintln!("skipping Glimmer: {err}");
        return;
    }
    let (device, reference) = mixed_glimmer(Mix::TcEmbeddingAndValue, KvDtype::F32);
    let mut vk = VulkanModel::from_instance(device, &VulkanDeviceOptions::default()).unwrap();
    let mut cpu = CpuModel::new(reference).unwrap();

    // The oracle prefix is longer than the sliding attention window.
    let expected = run(&mut cpu, &TOKENS);
    let got = run(&mut vk, &TOKENS);
    let wrong = wrong_input(&mut cpu);
    let mut unnormalized = cpu.into_instance();
    assert!(unnormalized.embedding_norm.take().is_some());
    let no_norm = run(&mut CpuModel::new(unnormalized).unwrap(), &TOKENS);

    for (i, phase) in ["prefill", "decode"].into_iter().enumerate() {
        check_logits(phase, &got[i], &expected[i], &wrong[i]);
        let norm_err = max_abs_diff(&no_norm[i], &expected[i]);
        eprintln!("Glimmer {phase}: no_embed_norm={norm_err:.3e}");
        assert!(norm_err > 1e-2, "{phase}: weak embedding norm control");
    }
}

#[test]
fn tiny_glimmer_aq4_tc3_ffn_q8_kv_greedy_then_decode() {
    if let Err(err) = VulkanDevice::new() {
        eprintln!("skipping Glimmer: {err}");
        return;
    }
    let (device, reference) = mixed_glimmer(Mix::TcFirstFfn, KvDtype::Q8);
    let options = VulkanDeviceOptions {
        kv_type: VulkanKvType::Q8,
        ..Default::default()
    };
    let mut vk = VulkanModel::from_instance(device, &options).unwrap();
    let mut cpu = CpuModel::new(reference).unwrap();

    let (&last, prompt) = TOKENS.split_last().unwrap();
    let [expected_prefill, greedy_logits] = run(&mut cpu, &TOKENS);
    let got_prefill = Model::prefill(&mut vk, prompt).unwrap();
    let next = vk.forward_token_greedy(last as u32).unwrap();
    assert_eq!(
        next as usize,
        argmax(&greedy_logits),
        "Q8 fast greedy token"
    );
    let expected_decode = cpu.forward_token(next as i32).unwrap();
    let got_decode = vk.forward_token(next).unwrap();

    // Keep the final input fixed so the decode control depends on the cached history.
    let [wrong_prefill, _] = wrong_input(&mut cpu);
    let wrong_decode = cpu.forward_token(next as i32).unwrap();
    check_logits(
        "Q8 prefill",
        &got_prefill,
        &expected_prefill,
        &wrong_prefill,
    );
    check_logits(
        "Q8 after greedy",
        &got_decode,
        &expected_decode,
        &wrong_decode,
    );
}
