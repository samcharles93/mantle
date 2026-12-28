//! Synthetic AFMoE backend parity, not a Transformers or checkpoint oracle.
//! Exercises a single full-attention routed layer, not sliding attention or quantization.

use std::fs;
use std::path::PathBuf;

use mantle_engine::generate::Model;
use mantle_engine::kv::KvDtype;
use mantle_engine::loader::{LoadOptions, load_model};
use mantle_engine::runner::Runner;
use mantle_engine::runtime::{Instance, MoEExperts, MoELayer};
use mantle_ops::RouterScore;
use mantle_testkit::{argmax, max_abs_diff};
use mantle_vulkan::{VulkanDevice, VulkanDeviceOptions, VulkanModel};
use mcf::{DType, SectionType, TensorIndexRecord, Writer};

const CONFIG: &[u8] = br#"{
    "model_type": "afmoe", "vocab_size": 64, "hidden_size": 64,
    "num_hidden_layers": 1, "num_attention_heads": 4, "num_key_value_heads": 2,
    "head_dim": 16, "max_position_embeddings": 64, "rms_norm_eps": 0.00001,
    "hidden_act": "silu", "intermediate_size": 64, "num_dense_layers": 0,
    "num_experts": 4, "num_experts_per_tok": 2, "moe_intermediate_size": 16,
    "num_shared_experts": 2, "norm_topk_prob": true, "use_expert_bias": true,
    "routed_scaling_factor": 2.5
}"#;
const BIAS: [f32; 4] = [0.0, 0.0, 0.55, 0.0];

struct Fixture(PathBuf);

impl Drop for Fixture {
    fn drop(&mut self) {
        let _ = fs::remove_file(&self.0);
    }
}

fn tiny_afmoe() -> Fixture {
    let cfg = mantle_model::load_hf_config_bytes(CONFIG).unwrap();
    let (h, vocab, d) = (cfg.hidden_size, cfg.vocab_size, cfg.head_dim);
    let kv = cfg.num_key_value_heads * d;
    let width = cfg.moe_intermediate_size;
    let dir = PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("target");
    fs::create_dir_all(&dir).unwrap();
    let path = dir.join(format!("afmoe-{}.mcf", std::process::id()));
    let file = fs::File::create_new(&path).unwrap();
    let fixture = Fixture(path);
    let mut writer = Writer::new(file).unwrap();
    writer
        .write_section(SectionType::HF_CONFIG_JSON, 1, CONFIG)
        .unwrap();
    writer.add_flags(mcf::FLAG_TENSOR_DATA_ALIGNED64).unwrap();
    let mut data = writer.begin_section(SectionType::TENSOR_DATA, 1).unwrap();
    let mut records = Vec::new();
    let mut tensor = |name: &str, shape: &[i64], values: Vec<f32>| {
        assert_eq!(shape.iter().product::<i64>() as usize, values.len());
        data.align(64).unwrap();
        let raw: Vec<_> = values.into_iter().flat_map(f32::to_le_bytes).collect();
        records.push(TensorIndexRecord {
            name: name.to_owned(),
            dtype: DType::F32,
            shape: shape.iter().map(|&n| n as u64).collect(),
            shard_index: 0,
            data_off: data.current_abs_offset().unwrap(),
            data_size: raw.len() as u64,
        });
        data.write_all(&raw).unwrap();
    };
    let mut seed = 197u32;
    let mut matrix = |rows, cols| -> Vec<f32> {
        (0..rows * cols)
            .map(|_| {
                seed = seed.wrapping_mul(1664525).wrapping_add(1013904223);
                (seed >> 16) as f32 / 262144.0 - 0.125
            })
            .collect()
    };

    // Keep the first two channels intact through attention. Token parity swaps
    // experts 0 and 1; expert 2 beats 3 only with the selection bias.
    let mut embed = matrix(vocab, h);
    for (id, row) in embed.chunks_exact_mut(h as usize).enumerate() {
        row[0] = if id % 2 == 0 { 0.25 } else { -0.25 };
        row[1] = 0.125;
    }
    tensor("model.embed_tokens.weight", &[vocab, h], embed);
    tensor("model.norm.weight", &[h], vec![1.0; h as usize]);
    tensor("lm_head.weight", &[vocab, h], matrix(vocab, h));
    for (name, len, scale) in [
        ("input_layernorm", h, 1.0),
        ("post_attention_layernorm", h, 0.125),
        ("pre_mlp_layernorm", h, 1.0),
        ("post_mlp_layernorm", h, 0.25),
        ("self_attn.q_norm", d, 1.0),
        ("self_attn.k_norm", d, 1.0),
    ] {
        tensor(
            &format!("model.layers.0.{name}.weight"),
            &[len],
            vec![scale; len as usize],
        );
    }
    for (proj, rows) in [("q", h), ("k", kv), ("v", kv), ("gate", h), ("o", h)] {
        let mut weight = matrix(rows, h);
        if proj == "o" {
            weight[..2 * h as usize].fill(0.0);
        }
        tensor(
            &format!("model.layers.0.self_attn.{proj}_proj.weight"),
            &[rows, h],
            weight,
        );
    }
    let mut router = vec![0.0; (cfg.num_experts * h) as usize];
    router[0] = 1.0;
    router[h as usize] = -1.0;
    router[3 * h as usize + 1] = 1.0;
    tensor(
        "model.layers.0.mlp.router.gate.weight",
        &[cfg.num_experts, h],
        router,
    );
    tensor(
        "model.layers.0.mlp.expert_bias",
        &[cfg.num_experts],
        BIAS.to_vec(),
    );
    let mut expert = |name: &str, size| {
        for (proj, rows, cols) in [("gate", size, h), ("up", size, h), ("down", h, size)] {
            tensor(
                &format!("model.layers.0.mlp.{name}.{proj}_proj.weight"),
                &[rows, cols],
                matrix(rows, cols),
            );
        }
    };
    for i in 0..cfg.num_experts {
        expert(&format!("experts.{i}"), width);
    }
    expert("shared_experts", cfg.num_shared_experts * width);
    data.end().unwrap();
    let index = mcf::encode_tensor_index_section(&records).unwrap();
    writer
        .write_section(SectionType::TENSOR_INDEX, mcf::TENSOR_INDEX_VERSION, &index)
        .unwrap();
    writer.finalise().unwrap();
    fixture
}

fn trace(mut model: impl Model) -> [Vec<f32>; 3] {
    let rows = [
        model.prefill(&[3, 8, 5, 2, 13, 25, 6, 19]).unwrap(),
        model.forward_token(10).unwrap(),
        model.forward_token(7).unwrap(),
    ];
    assert!(rows.iter().flatten().all(|x| x.is_finite()));
    rows
}

#[test]
fn afmoe_routed_prefill_and_decode_match_cpu() {
    let fixture = tiny_afmoe();
    let opts = LoadOptions {
        cache_type: KvDtype::F16,
        ..Default::default()
    };
    let load = || load_model(&fixture.0, 0, &opts).expect("load routed AFMoE");
    let instance = load();
    assert_eq!(instance.config.arch, "afmoe");
    let block = instance.layers[0].moe.as_ref().expect("routed layer");
    assert!(matches!(block.experts, MoEExperts::Separate(_)));
    assert_eq!(block.router_score, RouterScore::FastSigmoid);
    assert_eq!(block.expert_bias.values, BIAS);
    assert_eq!(block.top_k, 2);
    assert_eq!(block.route_scale, 2.5);
    assert_eq!(block.norm_eps, 0.0);
    assert!(block.shared.as_ref().unwrap().output_gate.is_none());

    let cpu = |instance: Instance| trace(Runner::load(instance).unwrap());
    let expected = cpu(instance);
    let changed = |change: fn(&mut MoELayer)| {
        let mut instance = load();
        change(instance.layers[0].moe.as_mut().unwrap());
        cpu(instance)
    };
    // Raising an already winning selection bias must not change the mixture.
    let stronger_bias = changed(|m| m.expert_bias.values[2] += 1.0);
    let mut no_norm = load();
    assert!(no_norm.layers[0].post_ffn_norm.take().is_some());
    let controls = [
        (
            "softmax",
            changed(|m| m.router_score = RouterScore::Softmax),
        ),
        ("no_bias", changed(|m| m.expert_bias.values.fill(0.0))),
        ("wrong_denominator", changed(|m| m.norm_eps = 1.0)),
        ("unit_scale", changed(|m| m.route_scale = 1.0)),
        ("no_shared", changed(|m| m.shared = None)),
        ("no_post_mlp_norm", cpu(no_norm)),
    ];
    for (i, row) in expected.iter().enumerate() {
        assert_eq!(row, &stronger_bias[i], "bias leaked into expert weights");
        for (name, rows) in &controls {
            let delta = max_abs_diff(row, &rows[i]);
            assert!(delta > 1e-2, "row {i}: weak {name} control: {delta}");
        }
    }
    if let Err(err) = VulkanDevice::new() {
        mantle_testkit::skip!("skipping AFMoE: {err}");
        return;
    }
    let vk = VulkanModel::load(&fixture.0, &VulkanDeviceOptions::default()).unwrap();
    let got = trace(vk);
    for (i, phase) in ["prefill", "decode even", "decode odd"]
        .into_iter()
        .enumerate()
    {
        let residual = max_abs_diff(&expected[i], &got[i]);
        for (name, rows) in &controls {
            let delta = max_abs_diff(&expected[i], &rows[i]);
            eprintln!("AFMoE {phase}: max_abs={residual:.3e} {name}={delta:.3e}");
        }
        assert!(residual < 2e-3, "{phase}: {residual}");
        assert_eq!(
            argmax(&expected[i]),
            argmax(&got[i]),
            "{phase}: greedy token"
        );
    }
}
