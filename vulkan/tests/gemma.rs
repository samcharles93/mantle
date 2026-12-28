//! Exercise the loaded Gemma mechanisms on a tiny dense trunk. This is not a
//! checkpoint test: the trunk alone has no PLE, value norm or BF16 rounding.

use std::path::Path;

use mantle_engine::forward::Model as CpuModel;
use mantle_engine::kv::KvDtype;
use mantle_engine::loader::{LoadOptions, load_model};
use mantle_engine::model::Mat;
use mantle_engine::runtime::{Instance, LoadedVec, PerLayerInputLayer, PerLayerInputs, Weight};
use mantle_testkit::{argmax, max_abs_diff};
use mantle_vulkan::{VulkanDevice, VulkanDeviceOptions, VulkanError, VulkanModel};
use mcf::{AqForm, DType, aq_dtype, encode_aq_tensor};

const TOKENS: [u32; 6] = [3, 23, 7, 3, 47, 29];

fn vector(len: usize, base: f32, step: f32) -> LoadedVec {
    LoadedVec {
        name: "test vector".into(),
        dtype: DType::F32,
        values: (0..len).map(|i| base + (i % 13) as f32 * step).collect(),
    }
}

fn matrix(rows: usize, cols: usize, mut seed: u32, quant: bool) -> Weight {
    let values: Vec<_> = (0..rows * cols)
        .map(|_| {
            seed = seed.wrapping_mul(1664525).wrapping_add(1013904223);
            ((seed >> 16) as f32 - 32768.) / 262144.
        })
        .collect();
    if quant {
        let dtype = aq_dtype(AqForm::Min);
        let raw = encode_aq_tensor(&values, rows, cols, dtype).unwrap();
        Weight::QuantRaw {
            name: "PLE rows".into(),
            mat: Mat::from_owned_raw(rows, cols, dtype, raw).unwrap(),
        }
    } else {
        let raw = values.into_iter().flat_map(f32::to_le_bytes).collect();
        Weight::Dense {
            name: "PLE matrix".into(),
            mat: Mat::from_owned(rows, cols, DType::F32, raw).unwrap(),
        }
    }
}

fn trunk() -> Instance {
    let path = Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("..")
        .join("oracle")
        .join("muse_glimmer")
        .join("tiny.mcf");
    let mut inst = load_model(
        path,
        64,
        &LoadOptions {
            cache_type: KvDtype::F16,
            ..Default::default()
        },
    )
    .unwrap();
    let hidden = inst.config.embedding_length;
    inst.config.embedding_multiplier = 1.35;
    inst.config.residual_scale = 0.73;
    inst.config.post_norm_eps = 0.0003;
    inst.config.rms_epsilon = 0.007;
    inst.rms_epsilon = inst.config.rms_epsilon as f32;
    for (i, layer) in inst.layers.iter_mut().enumerate() {
        layer.post_attn_norm = Some(vector(hidden, 0.27, 0.032));
        layer.post_ffn_norm = Some(vector(hidden, 0.42, 0.021));
        layer.ffn_activation = if i % 2 == 0 {
            "gelu_pytorch_tanh"
        } else {
            "silu"
        }
        .into();
        layer.layer_scale = 0.83 + i as f32 * 0.09;
    }
    inst
}

fn with_ple(quantized_table: bool) -> Instance {
    let mut inst = trunk();
    let hidden = inst.config.embedding_length;
    let width = hidden / 2 + if quantized_table { 0 } else { 3 };
    let total = width * inst.layers.len();
    inst.per_layer_inputs = Some(PerLayerInputs {
        embeddings: matrix(inst.config.vocab_size, total, 5, quantized_table),
        projection: matrix(total, hidden, 17, false),
        projection_norm: vector(width, 0.31, 0.048),
        hidden_size: width,
        layer_count: inst.layers.len(),
        embedding_scale: 2.85,
        projection_scale: 0.17,
        input_scale: 0.56,
    });
    for (i, layer) in inst.layers.iter_mut().enumerate() {
        layer.round_activations_bf16 = i != 1;
        layer.apply_v_norm = true;
        layer.per_layer_input = Some(PerLayerInputLayer {
            input_gate: matrix(width, hidden, 100 + i as u32, false),
            projection: matrix(hidden, width, 200 + i as u32, false),
            post_norm: vector(hidden, 0.29, 0.035),
        });
    }
    // Eligible for the ordinary fused residual if the PLE tail is overlooked.
    inst.layers[1].layer_scale = 1.0;
    inst.layers[1].post_ffn_norm = None;
    inst
}

fn cpu_rows(instance: Instance) -> Vec<Vec<f32>> {
    let mut model = CpuModel::new(instance).unwrap();
    TOKENS
        .iter()
        .map(|&t| model.forward_token(t as i32).unwrap())
        .collect()
}

fn difference(rows: &[Vec<f32>], expected: &[Vec<f32>]) -> f32 {
    assert_eq!(rows.len(), expected.len());
    rows.iter()
        .zip(expected)
        .map(|(row, want)| {
            assert!(row.iter().chain(want).all(|x| x.is_finite()));
            max_abs_diff(row, want)
        })
        .fold(0.0, f32::max)
}

fn check(name: &str, make: impl Fn() -> Instance, disable: impl Fn(&mut Instance), tol: f32) {
    let expected = cpu_rows(make());
    let mut wrong = make();
    disable(&mut wrong);
    let wrong_err = difference(&cpu_rows(wrong), &expected);
    assert!(wrong_err > tol * 2.0, "{name}: weak control {wrong_err}");
    if let Err(e) = VulkanDevice::new() {
        eprintln!("skipping {name}: {e}; CPU control={wrong_err:.3e}");
        return;
    }
    let mut vk = VulkanModel::from_instance(make(), &VulkanDeviceOptions::default()).unwrap();
    let (&last, prompt) = TOKENS.split_last().unwrap();
    let mut rows = vk.forward_block(prompt).unwrap().unwrap();
    vk.commit_block(prompt.len()).unwrap();
    rows.push(vk.forward_token(last).unwrap());
    let err = difference(&rows, &expected);
    eprintln!("{name}: max_abs={err:.3e} disabled={wrong_err:.3e}");
    assert!(err < tol);
    for (row, want) in rows.iter().zip(&expected) {
        assert_eq!(argmax(row), argmax(want), "{name} greedy");
    }
    vk.reset();
    let prefill = vk.prefill(prompt).unwrap();
    assert!(max_abs_diff(&prefill, &expected[prompt.len() - 1]) < tol);
}

#[test]
fn ple_segments_and_layer_scale_follow_the_ffn_residual() {
    for quantized in [false, true] {
        check(
            if quantized { "PLE AQ4M" } else { "PLE dense" },
            || with_ple(quantized),
            |inst| {
                inst.per_layer_inputs = None;
                for layer in &mut inst.layers {
                    layer.per_layer_input = None;
                }
            },
            5e-4,
        );
    }
}

#[test]
fn v_norm_uses_each_raw_value_head_before_k_norm_and_rope() {
    check(
        "V norm",
        || {
            let mut inst = trunk();
            for layer in &mut inst.layers {
                layer.apply_v_norm = true;
                let kv = layer.head_kv * layer.head_dim;
                layer.attn_k_norm = Some(vector(layer.head_dim, 0.61, 0.09));
                layer.wk_bias = Some(vector(kv, -0.17, 0.023));
                layer.wv_bias = Some(vector(kv, 0.07, -0.013));
            }
            inst.layers[1].value_from_key = true;
            inst.layers[1].wv = None;
            inst.layers[2].shared_kv_source = Some(1);
            inst.layers[3].value_from_key = true; // explicit V overrides K
            inst
        },
        |inst| {
            for layer in &mut inst.layers {
                layer.apply_v_norm = false;
            }
        },
        5e-4,
    );
}

#[test]
fn rounded_ffn_is_independent_of_ple() {
    check(
        "BF16 FFN",
        || {
            let mut inst = trunk();
            // Remove KV precision as a competing cause of BF16 boundary crossings.
            for layer in &mut inst.layers {
                layer.round_activations_bf16 = true;
                layer.post_attn_norm.as_mut().unwrap().values.fill(0.0);
            }
            inst
        },
        |inst| {
            for layer in &mut inst.layers {
                layer.round_activations_bf16 = false;
            }
        },
        0.00005,
    );
}

#[test]
fn incomplete_or_overflowing_ple_is_refused_before_device_creation() {
    for mutate in [
        (|i: &mut Instance| i.per_layer_inputs = None) as fn(&mut Instance),
        |i| i.layers[0].per_layer_input = None,
        |i| i.per_layer_inputs.as_mut().unwrap().hidden_size = usize::MAX,
        |i| {
            i.per_layer_inputs
                .as_mut()
                .unwrap()
                .projection_norm
                .values
                .clear()
        },
    ] {
        let mut inst = with_ple(false);
        mutate(&mut inst);
        assert!(matches!(
            VulkanModel::from_instance(inst, &VulkanDeviceOptions::default()),
            Err(VulkanError::Unsupported(reason)) if reason.contains("per-layer inputs")
        ));
    }
}
