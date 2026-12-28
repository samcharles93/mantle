//! Production-loader gate for dense Gemma 3n PLE, not the full AltUp decoder.

use std::path::PathBuf;

use mantle_engine::forward::Model;
use mantle_engine::loader::{LoadError, LoadOptions, load_model, load_model_with_config};
use mantle_engine::model::ModelFile;
use mantle_engine::runtime::Instance;
use mantle_testkit::max_abs_diff;
use mcf::{DType, SectionType, TensorIndexRecord, Writer};
use serde_json::{Value, json};

const HIDDEN: u64 = 16;
const WIDTH: u64 = 5;
const VOCAB: u64 = 24;
const LAYERS: u64 = 2;

fn config(arch: &str) -> Value {
    json!({
        "model_type": arch,
        "text_config": {
            "model_type": format!("{arch}_text"),
            "hidden_size": HIDDEN,
            "vocab_size": VOCAB,
            "hidden_size_per_layer_input": WIDTH,
            "vocab_size_per_layer_input": VOCAB,
            "num_hidden_layers": LAYERS,
            "intermediate_size": HIDDEN * 2,
            "num_attention_heads": 2,
            "num_key_value_heads": 1,
            "head_dim": HIDDEN / 2,
            "layer_types": ["sliding_attention", "full_attention"],
            "sliding_window": 4,
            "max_position_embeddings": 16,
            "rope_theta": 1_000_000.0,
            "rope_local_base_freq": 1_000_000.0,
            "rms_norm_eps": 0.001,
            "hidden_activation": "gelu_pytorch_tanh",
            "tie_word_embeddings": true
        }
    })
}

struct Fixture(PathBuf);

impl Drop for Fixture {
    fn drop(&mut self) {
        std::fs::remove_file(&self.0).unwrap();
    }
}

impl Fixture {
    fn write(arch: &str, case: &str) -> Self {
        let path = PathBuf::from(format!(
            "gemma-ple-{arch}-{case}-{}.mcf",
            std::process::id()
        ));
        let out = std::fs::File::create_new(&path).unwrap();
        let fixture = Self(path);
        let mut writer = Writer::new(out).unwrap();
        let cfg = serde_json::to_vec(&config(arch)).unwrap();
        writer
            .write_section(SectionType::HF_CONFIG_JSON, 1, &cfg)
            .unwrap();
        let mut td = writer.begin_section(SectionType::TENSOR_DATA, 1).unwrap();
        let mut records = Vec::new();
        let mut seed = 17_u32;
        let mut tensor = |name: &str, shape: &[u64]| {
            let count = shape.iter().product::<u64>();
            let data: Vec<u8> = (0..count)
                .flat_map(|_| {
                    seed = seed.wrapping_mul(1664525).wrapping_add(1013904223);
                    let offset = ((seed >> 16) as f32 - 32768.) / 131072.;
                    let value = if count == 1 {
                        1.0
                    } else if shape.len() == 1 {
                        1.0 + offset
                    } else {
                        offset
                    };
                    value.to_le_bytes()
                })
                .collect();
            td.align(8).unwrap();
            records.push(TensorIndexRecord {
                name: format!("model.language_model.{name}"),
                dtype: DType::F32,
                shape: shape.to_owned(),
                shard_index: 0,
                data_off: td.current_abs_offset().unwrap(),
                data_size: data.len() as u64,
            });
            td.write_all(&data).unwrap();
        };
        let total = WIDTH * LAYERS;
        tensor("embed_tokens.weight", &[VOCAB, HIDDEN]);
        tensor("norm.weight", &[HIDDEN]);
        tensor("embed_tokens_per_layer.weight", &[VOCAB, total]);
        tensor("per_layer_model_projection.weight", &[total, HIDDEN]);
        tensor("per_layer_projection_norm.weight", &[WIDTH]);
        for index in 0..LAYERS {
            let mut weight =
                |name: &str, shape: &[u64]| tensor(&format!("layers.{index}.{name}.weight"), shape);
            for name in [
                "input_layernorm",
                "pre_feedforward_layernorm",
                "post_attention_layernorm",
                "post_feedforward_layernorm",
            ] {
                weight(name, &[HIDDEN]);
            }
            for name in ["self_attn.q_norm", "self_attn.k_norm"] {
                weight(name, &[HIDDEN / 2]);
            }
            for name in ["self_attn.q_proj", "self_attn.o_proj"] {
                weight(name, &[HIDDEN, HIDDEN]);
            }
            for name in ["self_attn.k_proj", "self_attn.v_proj"] {
                weight(name, &[HIDDEN / 2, HIDDEN]);
            }
            weight("mlp.gate_proj", &[HIDDEN * 2, HIDDEN]);
            weight("mlp.up_proj", &[HIDDEN * 2, HIDDEN]);
            weight("mlp.down_proj", &[HIDDEN, HIDDEN * 2]);
            if index != 1 || case != "missing" {
                weight("per_layer_input_gate", &[WIDTH, HIDDEN]);
            }
            weight("per_layer_projection", &[HIDDEN, WIDTH]);
            weight("post_per_layer_input_norm", &[HIDDEN]);
        }
        if arch == "gemma4" {
            for index in 0..LAYERS {
                tensor(&format!("layers.{index}.layer_scalar"), &[1]);
            }
        }
        if case == "residual" {
            tensor("layers.1.laurel.linear_left.weight", &[WIDTH, HIDDEN]);
        }
        td.end().unwrap();
        let index = mcf::encode_tensor_index_section(&records).unwrap();
        writer
            .write_section(SectionType::TENSOR_INDEX, mcf::TENSOR_INDEX_VERSION, &index)
            .unwrap();
        writer.finalise().unwrap();
        fixture
    }

    fn load(&self) -> Result<Instance, LoadError> {
        load_model(&self.0, 8, &LoadOptions::default())
    }
}

fn logits(instance: Instance) -> Vec<f32> {
    let mut model = Model::new(instance).unwrap();
    model.prefill(&[3, 7, 12, 9, 19]).unwrap()
}

#[test]
fn dense_gemma3n_uses_every_ple_segment_like_unit_scale_gemma4() {
    let fixture = Fixture::write("gemma3n", "dense");
    let reference = Fixture::write("gemma4", "dense");
    let instance = fixture.load().unwrap();
    assert_eq!(instance.config.arch, "gemma3n_text");
    assert!(
        instance
            .layers
            .iter()
            .all(|l| l.apply_v_norm && l.round_activations_bf16)
    );
    let got = logits(instance);
    let expected = logits(reference.load().unwrap());
    assert!(got.iter().chain(&expected).all(|x| x.is_finite()));
    let err = max_abs_diff(&got, &expected);
    for layer in 0..LAYERS as usize {
        let mut wrong = fixture.load().unwrap();
        assert!(wrong.layers[layer].per_layer_input.take().is_some());
        let disabled = max_abs_diff(&logits(wrong), &expected);
        eprintln!("Gemma 3n PLE max_abs={err:.3e} without segment {layer}={disabled:.3e}");
        assert!(err < 1e-5 && disabled > 1e-3);
    }
}

#[test]
fn unsupported_gemma3n_features_and_incomplete_ple_do_not_fall_back_to_dense() {
    let fixture = Fixture::write("gemma3n", "guard");
    let model = ModelFile::map(&fixture.0).unwrap();
    for (field, value) in [
        ("altup_num_inputs", json!(4)),
        ("laurel_rank", json!(8)),
        ("activation_sparsity_pattern", json!([0.95, 0.])),
        ("hidden_size_per_layer_input", json!(0)),
        ("vocab_size_per_layer_input", json!(VOCAB - 1)),
    ] {
        let mut cfg = config("gemma3n");
        cfg["text_config"][field] = value;
        let cfg = serde_json::to_vec(&cfg).unwrap();
        assert!(
            matches!(
                load_model_with_config(&model, &cfg, 8, &LoadOptions::default()),
                Err(LoadError::Unsupported(_))
            ),
            "{field}"
        );
    }
    let extra = Fixture::write("gemma3n", "residual");
    assert!(
        matches!(extra.load(), Err(LoadError::Unsupported(message)) if message.contains("laurel"))
    );
    let missing = Fixture::write("gemma3n", "missing");
    assert!(
        matches!(missing.load(), Err(LoadError::MissingTensor { name }) if name.ends_with("layers.1.per_layer_input_gate.weight"))
    );
}
