//! NVIDIA Nemotron Labs Dory 2.0 (`dory2`) config parsing, detection and
//! tensor inventory verification.
//!
//! Fixtures are the published `config.json` files for
//! `NVIDIA-Nemotron-Labs-Dory2.0-4B-BF16` and
//! `NVIDIA-Nemotron-Labs-Dory2.0-4B-NVFP4`, plus the NVFP4 checkpoint's
//! `quantization_allocation.json`.

use std::collections::BTreeSet;

use mantle_model::dory2::{
    Dory2QuantAllocation, Dory2QuantFormat, mxfp8_scale_shape, nvfp4_scale_shape,
};
use mantle_model::{
    LayerGeometry, TensorWidth, detect_arch, is_dory2_config, load_hf_config_bytes,
};

const BF16: &str = include_str!("../../testdata/dory2/config-bf16.json");
const NVFP4: &str = include_str!("../../testdata/dory2/config-nvfp4.json");
const NVFP4_ALLOC: &str = include_str!("../../testdata/dory2/quantization-allocation-nvfp4.json");

fn parse(raw: &str) -> mantle_model::HFConfig {
    load_hf_config_bytes(raw.as_bytes()).expect("parse dory2 config")
}

#[test]
fn bf16_and_nvfp4_configs_parse_and_detect() {
    let mut bf16 = parse(BF16);
    assert!(is_dory2_config(&bf16));
    assert_eq!(bf16.model_type, "dory2");
    assert_eq!(bf16.hidden_size, 3072);
    assert_eq!(bf16.intermediate_size.value(), 12_288);
    assert_eq!(bf16.vocab_size, 131_072);
    assert_eq!(bf16.max_position_embeddings, 262_144);
    assert_eq!(bf16.rms_norm_eps, 1e-5);
    assert_eq!(bf16.tie_word_embeddings, Some(false));
    assert_eq!(bf16.hidden_activation, "relu2");
    assert_eq!(bf16.num_hidden_layers, 52);
    assert_eq!(bf16.num_attention_heads, 24);
    assert_eq!(bf16.num_key_value_heads, 8);
    assert_eq!(bf16.head_dim, 128);
    assert_eq!(bf16.linear_num_value_heads, 96);
    assert_eq!(bf16.linear_value_head_dim, 32);
    assert_eq!(bf16.linear_num_key_heads, 8);
    assert_eq!(bf16.linear_key_head_dim, 64);
    assert_eq!(bf16.linear_conv_kernel_dim, 4);
    assert_eq!(bf16.linear_num_householder, 3);
    assert_eq!(bf16.layer_types.len(), 52);
    assert_eq!(
        bf16.layer_types
            .iter()
            .filter(|t| t.as_str() == "linear_attention")
            .count(),
        23
    );
    assert_eq!(
        bf16.layer_types
            .iter()
            .filter(|t| t.as_str() == "mlp")
            .count(),
        23
    );
    assert_eq!(
        bf16.layer_types
            .iter()
            .filter(|t| t.as_str() == "full_attention")
            .count(),
        6
    );

    let d_bf16 = bf16.dory2.as_ref().expect("dory2 block");
    assert_eq!(d_bf16.n_input_layers, 14);
    assert_eq!(d_bf16.n_recurrent_layers, 24);
    assert_eq!(d_bf16.n_output_layers, 14);
    assert_eq!(d_bf16.n_recurrent_loops, 4);
    assert_eq!(d_bf16.loop_conditioning_hidden_size, 256);
    assert_eq!(d_bf16.loop_conditioning_max_loops, 4);
    assert_eq!(d_bf16.loop_adapter_rank, 256);
    assert!(d_bf16.loop_input_mixing);
    assert!(d_bf16.per_tensor_quantization.is_none());

    let spec = detect_arch(&mut bf16).expect("detect dory2");
    assert_eq!(spec.name, "dory2");
    assert!(spec.use_layer_types);
    assert!(spec.inventory.is_some());
    assert_eq!(spec.names.embedding, "model.embed_tokens.weight");
    assert_eq!(spec.names.output_norm, "model.norm_f.weight");
    assert_eq!(
        spec.names.attn_norm.as_ref().expect("attn_norm")(0),
        "model.layers.0.norm.weight"
    );
    assert_eq!(
        spec.names.wq.as_ref().expect("wq")(5),
        "model.layers.5.mixer.q_proj.weight"
    );
    assert_eq!(
        spec.names.ffn_up.as_ref().expect("ffn_up")(1),
        "model.layers.1.mixer.up_proj.weight"
    );
    assert_eq!(
        spec.names.delta_conv.as_ref().expect("delta_conv")(0),
        "model.layers.0.mixer.conv1d.weight"
    );
    let lp_names = spec.names.latent_loop.as_ref().expect("latent_loop names");
    assert_eq!(
        lp_names.loop_cond_mlp_0_weight,
        "model.loop_conditioner.mlp.0.weight"
    );
    assert_eq!(
        lp_names.state_update_base_alpha_raw,
        "model.state_update.base_alpha_raw"
    );
    assert_eq!(
        lp_names
            .layer_loop_down_proj
            .as_ref()
            .expect("layer_loop_down_proj")(14),
        "model.layers.14.loop_conditioning.down_proj.weight"
    );

    let mut nvfp4 = parse(NVFP4);
    assert!(is_dory2_config(&nvfp4));
    let d_nvfp4 = nvfp4.dory2.as_ref().expect("nvfp4 dory2 block");
    assert_eq!(d_nvfp4.recurrent_kv_cache_mode, "per_loop");
    let quant = d_nvfp4
        .per_tensor_quantization
        .as_ref()
        .expect("per_tensor_quantization");
    assert_eq!(quant.version, 1);
    assert_eq!(quant.recipe, "searched-3p5gb");
    assert_eq!(quant.allocation, "quantization_allocation.json");
    assert_eq!(quant.activations, "bfloat16");
    let nvfp4_spec = detect_arch(&mut nvfp4).expect("detect nvfp4");
    assert_eq!(nvfp4_spec.name, "dory2");
}

#[test]
fn bf16_inventory_names_and_shapes() {
    let mut cfg = parse(BF16);
    let spec = detect_arch(&mut cfg).expect("detect");
    let inventory = spec.inventory.as_ref().expect("inventory");
    let names = inventory.tensor_names(&cfg);
    // 19 global + 52 norms + 23*11 linear + 6*4 full + 23*2 mlp + 38*10 loop_conditioning = 774.
    assert_eq!(names.len(), 774);
    assert!(inventory.validate_config(&cfg).is_ok());

    let shape = |name: &str, width: TensorWidth| {
        inventory
            .expected_shape(&cfg, &[], name, width)
            .unwrap_or_else(|err| panic!("{name}: {err}"))
    };
    let l = TensorWidth::Logical;
    let p = TensorWidth::Nvfp4Packed;

    // Global tensors.
    assert_eq!(shape("model.embed_tokens.weight", l), vec![131_072, 3072]);
    assert_eq!(shape("model.embed_tokens.weight", p), vec![131_072, 3072]);
    assert_eq!(shape("lm_head.weight", l), vec![131_072, 3072]);
    assert_eq!(shape("lm_head.weight", p), vec![131_072, 1536]);
    assert_eq!(shape("model.norm_f.weight", l), vec![3072]);
    assert_eq!(
        shape("model.loop_conditioner.mlp.0.weight", l),
        vec![256, 512]
    );
    assert_eq!(
        shape("model.loop_conditioner.mlp.0.weight", p),
        vec![256, 256]
    );
    assert_eq!(shape("model.loop_conditioner.mlp.0.bias", l), vec![256]);
    assert_eq!(
        shape("model.loop_conditioner.mlp.2.weight", l),
        vec![256, 256]
    );
    assert_eq!(shape("model.loop_seam.entry_norm.weight", l), vec![3072]);
    assert_eq!(
        shape("model.loop_seam.entry_gamma.weight", l),
        vec![3072, 256]
    );
    assert_eq!(shape("model.loop_seam.input_mix.bias", l), vec![3072]);
    assert_eq!(shape("model.state_update.base_alpha_raw", l), vec![3072]);
    assert_eq!(shape("model.state_update.proj.weight", l), vec![3072, 3072]);

    // Input GDP linear_attention layer 0 (no loop_conditioning).
    assert_eq!(shape("model.layers.0.norm.weight", l), vec![3072]);
    assert_eq!(
        shape("model.layers.0.mixer.q_proj.weight", l),
        vec![512, 3072]
    );
    assert_eq!(
        shape("model.layers.0.mixer.k_proj.weight", l),
        vec![1536, 3072]
    );
    assert_eq!(
        shape("model.layers.0.mixer.v_proj.weight", l),
        vec![9216, 3072]
    );
    assert_eq!(
        shape("model.layers.0.mixer.conv1d.weight", l),
        vec![11_264, 1, 4]
    );
    assert_eq!(
        shape("model.layers.0.mixer.a_proj.weight", l),
        vec![96, 3072]
    );
    assert_eq!(
        shape("model.layers.0.mixer.b_proj.weight", l),
        vec![288, 3072]
    );
    assert_eq!(
        shape("model.layers.0.mixer.z_proj.weight", l),
        vec![3072, 3072]
    );
    assert_eq!(
        shape("model.layers.0.mixer.out_proj.weight", l),
        vec![3072, 3072]
    );
    assert_eq!(shape("model.layers.0.mixer.norm.weight", l), vec![3072]);
    assert_eq!(shape("model.layers.0.mixer.A_log", l), vec![96]);
    assert_eq!(shape("model.layers.0.mixer.dt_bias", l), vec![96]);

    // Input MLP layer 1 (no loop_conditioning).
    assert_eq!(
        shape("model.layers.1.mixer.up_proj.weight", l),
        vec![12_288, 3072]
    );
    assert_eq!(
        shape("model.layers.1.mixer.down_proj.weight", l),
        vec![3072, 12_288]
    );
    assert_eq!(
        shape("model.layers.1.mixer.down_proj.weight", p),
        vec![3072, 6144]
    );

    // Input full_attention layer 5 (no loop_conditioning).
    assert_eq!(
        shape("model.layers.5.mixer.q_proj.weight", l),
        vec![3072, 3072]
    );
    assert_eq!(
        shape("model.layers.5.mixer.k_proj.weight", l),
        vec![1024, 3072]
    );
    assert_eq!(
        shape("model.layers.5.mixer.v_proj.weight", l),
        vec![1024, 3072]
    );
    assert_eq!(
        shape("model.layers.5.mixer.o_proj.weight", l),
        vec![3072, 3072]
    );

    // Recurrent layer 14 and output layer 51 both carry loop_conditioning.
    for layer in [14, 51] {
        assert_eq!(
            shape(
                &format!("model.layers.{layer}.loop_conditioning.adapter_gate.weight"),
                l
            ),
            vec![256, 256]
        );
        assert_eq!(
            shape(
                &format!("model.layers.{layer}.loop_conditioning.adapter_gate.bias"),
                l
            ),
            vec![256]
        );
        assert_eq!(
            shape(
                &format!("model.layers.{layer}.loop_conditioning.down_proj.weight"),
                l
            ),
            vec![256, 3072]
        );
        assert_eq!(
            shape(
                &format!("model.layers.{layer}.loop_conditioning.up_proj.weight"),
                l
            ),
            vec![3072, 256]
        );
        assert_eq!(
            shape(
                &format!("model.layers.{layer}.loop_conditioning.gamma_head.weight"),
                l
            ),
            vec![3072, 256]
        );
        assert_eq!(
            shape(
                &format!("model.layers.{layer}.loop_conditioning.beta_head.bias"),
                l
            ),
            vec![3072]
        );
        assert_eq!(
            shape(
                &format!("model.layers.{layer}.loop_conditioning.gate_head.weight"),
                p
            ),
            vec![3072, 128]
        );
    }

    assert!(inventory.refuses_unlisted(&cfg, "model.layers.0.unknown.weight"));
    assert!(inventory.refuses_unlisted(&cfg, "lm_head.weight"));
    assert!(!inventory.refuses_unlisted(&cfg, "vision_tower.weight"));
}

#[test]
fn nvfp4_inventory_matches_quantization_allocation() {
    let mut cfg = parse(NVFP4);
    let spec = detect_arch(&mut cfg).expect("detect");
    let inventory = spec.inventory.as_ref().expect("inventory");
    let names: BTreeSet<String> = inventory.tensor_names(&cfg).into_iter().collect();
    let alloc: Dory2QuantAllocation =
        serde_json::from_str(NVFP4_ALLOC).expect("parse quantization_allocation.json");

    assert_eq!(alloc.name, "searched-3p5gb");
    assert_eq!(alloc.formats.len(), 774);
    let alloc_names: BTreeSet<String> = alloc.formats.keys().cloned().collect();
    assert_eq!(
        names, alloc_names,
        "inventory tensor_names must match quantization_allocation.json 1:1"
    );

    let mut bf16_count = 0usize;
    let mut mxfp8_count = 0usize;
    let mut nvfp4_count = 0usize;
    for (name, &fmt) in &alloc.formats {
        let logical = inventory
            .expected_shape(&cfg, &[], name, TensorWidth::Logical)
            .unwrap_or_else(|err| panic!("logical {name}: {err}"));
        match fmt {
            Dory2QuantFormat::Bf16 => {
                bf16_count += 1;
            }
            Dory2QuantFormat::Mxfp8 => {
                mxfp8_count += 1;
                assert_eq!(logical.len(), 2, "MXFP8 tensor {name} must be 2D");
                let scale = mxfp8_scale_shape(logical[0], logical[1]);
                assert_eq!(scale, vec![logical[0], logical[1].div_ceil(32)]);
            }
            Dory2QuantFormat::Nvfp4 => {
                nvfp4_count += 1;
                assert_eq!(logical.len(), 2, "NVFP4 tensor {name} must be 2D");
                let packed = inventory
                    .expected_shape(&cfg, &[], name, TensorWidth::Nvfp4Packed)
                    .unwrap_or_else(|err| panic!("packed {name}: {err}"));
                assert_eq!(packed, vec![logical[0], logical[1] / 2]);
                let scale = nvfp4_scale_shape(logical[0], logical[1]);
                assert_eq!(scale, vec![logical[0], logical[1].div_ceil(16)]);
            }
        }
    }
    assert_eq!(bf16_count, 374);
    assert_eq!(mxfp8_count, 192);
    assert_eq!(nvfp4_count, 208);
    // 774 base + 192 MXFP8 weight_scale + 208 NVFP4 (weight_scale + weight_scale_2) = 1382.
    assert_eq!(alloc.formats.len() + mxfp8_count + nvfp4_count * 2, 1382);
}

#[test]
fn every_listed_tensor_has_valid_shape_for_bf16_and_nvfp4() {
    for (label, raw) in [("bf16", BF16), ("nvfp4", NVFP4)] {
        let mut cfg = parse(raw);
        let spec = detect_arch(&mut cfg).expect("detect");
        let inventory = spec.inventory.as_ref().expect("inventory");
        let names = inventory.tensor_names(&cfg);
        assert_eq!(names.len(), 774, "{label} tensor count");
        for name in &names {
            let logical = inventory
                .expected_shape(&cfg, &[], name, TensorWidth::Logical)
                .unwrap_or_else(|err| panic!("{label} logical {name}: {err}"));
            assert!(
                logical.iter().all(|&dim| dim > 0),
                "{label} {name} had zero dim: {logical:?}"
            );
            let packed = inventory
                .expected_shape(&cfg, &[], name, TensorWidth::Nvfp4Packed)
                .unwrap_or_else(|err| panic!("{label} packed {name}: {err}"));
            if logical.len() == 2 && name != "model.embed_tokens.weight" {
                assert_eq!(packed[0], logical[0], "{label} {name} rows");
                assert_eq!(packed[1] * 2, logical[1], "{label} {name} packed cols");
            } else {
                assert_eq!(packed, logical, "{label} {name} unchanged under packed");
            }
        }
    }
}

#[test]
fn inventory_uses_layer_geometry_when_provided() {
    let mut cfg = parse(BF16);
    let spec = detect_arch(&mut cfg).expect("detect");
    let inventory = spec.inventory.as_ref().expect("inventory");

    let mut layers = vec![
        LayerGeometry {
            full_attention: false,
            heads: 24,
            kv_heads: 0,
            head_dim: 128,
            rel_bias_extent: 0,
        };
        cfg.num_hidden_layers as usize
    ];
    layers[5] = LayerGeometry {
        full_attention: true,
        heads: 16,
        kv_heads: 4,
        head_dim: 64,
        rel_bias_extent: 0,
    };

    assert_eq!(
        inventory
            .expected_shape(
                &cfg,
                &layers,
                "model.layers.5.mixer.q_proj.weight",
                TensorWidth::Logical
            )
            .expect("q_proj with layers"),
        vec![1024, 3072]
    );
    assert_eq!(
        inventory
            .expected_shape(
                &cfg,
                &layers,
                "model.layers.5.mixer.k_proj.weight",
                TensorWidth::Logical
            )
            .expect("k_proj with layers"),
        vec![256, 3072]
    );
    assert_eq!(
        inventory
            .expected_shape(
                &cfg,
                &layers,
                "model.layers.5.mixer.o_proj.weight",
                TensorWidth::Logical
            )
            .expect("o_proj with layers"),
        vec![3072, 1024]
    );
}

#[test]
fn inventory_handles_optional_flags_and_rejects_mismatched_tensors() {
    let mut cfg = parse(BF16);
    let spec = detect_arch(&mut cfg).expect("detect");
    let inventory = spec.inventory.as_ref().expect("inventory");

    // loop_input_mixing == false omits input_mix.{weight,bias} from both tensor_names and expected_shape.
    let mut no_mix = cfg.clone();
    no_mix.dory2.as_mut().unwrap().loop_input_mixing = false;
    let no_mix_names = inventory.tensor_names(&no_mix);
    assert_eq!(no_mix_names.len(), 772);
    for name in [
        "model.loop_seam.input_mix.weight",
        "model.loop_seam.input_mix.bias",
    ] {
        assert!(!no_mix_names.iter().any(|n| n == name));
        assert!(
            inventory
                .expected_shape(&no_mix, &[], name, TensorWidth::Logical)
                .is_err()
        );
    }

    // tie_word_embeddings == Some(true) omits lm_head.weight from both.
    let mut tied = cfg.clone();
    tied.tie_word_embeddings = Some(true);
    let tied_names = inventory.tensor_names(&tied);
    assert_eq!(tied_names.len(), 773);
    assert!(!tied_names.iter().any(|n| n == "lm_head.weight"));
    assert!(
        inventory
            .expected_shape(&tied, &[], "lm_head.weight", TensorWidth::Logical)
            .is_err()
    );

    // Reject input-layer loop_conditioning, out-of-range layers, and wrong mixer tensors.
    for bad in [
        "model.layers.0.loop_conditioning.down_proj.weight",
        "model.layers.13.loop_conditioning.adapter_gate.weight",
        "model.layers.52.norm.weight",
        "model.layers.999.norm.weight",
        "model.layers.0.mixer.o_proj.weight",
        "model.layers.0.mixer.up_proj.weight",
        "model.layers.1.mixer.A_log",
        "model.layers.5.mixer.up_proj.weight",
        "model.layers.5.mixer.conv1d.weight",
        "model.layers.14.loop_conditioning.unknown.weight",
    ] {
        assert!(
            inventory
                .expected_shape(&cfg, &[], bad, TensorWidth::Logical)
                .is_err(),
            "expected {bad} to be rejected"
        );
    }

    // Odd inner width rejected under Nvfp4Packed without silent truncation.
    let mut odd = cfg.clone();
    odd.hidden_size = 3071;
    assert!(
        inventory
            .expected_shape(
                &odd,
                &[],
                "model.layers.0.mixer.q_proj.weight",
                TensorWidth::Nvfp4Packed
            )
            .is_err()
    );
}

#[test]
fn validate_config_rejects_overflow_bad_splits_and_invalid_dims() {
    let mut base = parse(BF16);
    let spec = detect_arch(&mut base).expect("detect");
    let inventory = spec.inventory.as_ref().expect("inventory");

    // Huge num_hidden_layers fails fast in validate_config and does not OOM in tensor_names.
    let mut huge = base.clone();
    huge.num_hidden_layers = 1_000_000;
    let err = inventory.validate_config(&huge).expect_err("huge layers");
    assert!(err.contains("exceeds maximum"), "{err}");
    assert!(inventory.tensor_names(&huge).is_empty());

    // Bad layer split sum.
    let mut bad_split = base.clone();
    bad_split.dory2.as_mut().unwrap().n_output_layers = 13;
    let err = inventory
        .validate_config(&bad_split)
        .expect_err("bad split");
    assert!(err.contains("num_hidden_layers"), "{err}");
    assert!(inventory.tensor_names(&bad_split).is_empty());

    // Zero recurrent layers.
    let mut zero_rec = base.clone();
    zero_rec.dory2.as_mut().unwrap().n_recurrent_layers = 0;
    assert!(inventory.validate_config(&zero_rec).is_err());

    // Loop count exceeding max_loops or MAX_LOOPS.
    let mut bad_loops = base.clone();
    bad_loops.dory2.as_mut().unwrap().n_recurrent_loops = 5;
    assert!(inventory.validate_config(&bad_loops).is_err());

    let mut huge_loops = base.clone();
    huge_loops.dory2.as_mut().unwrap().n_recurrent_loops = 2000;
    huge_loops
        .dory2
        .as_mut()
        .unwrap()
        .loop_conditioning_max_loops = 2000;
    assert!(inventory.validate_config(&huge_loops).is_err());

    // Unknown recurrent_kv_cache_mode.
    let mut bad_kv_mode = base.clone();
    bad_kv_mode.dory2.as_mut().unwrap().recurrent_kv_cache_mode = "bogus".to_string();
    assert!(inventory.validate_config(&bad_kv_mode).is_err());

    // Unknown layer_types entry.
    let mut bad_layer_type = base.clone();
    bad_layer_type.layer_types[0] = "sliding_attention".to_string();
    assert!(inventory.validate_config(&bad_layer_type).is_err());

    // Overflowing GDP dims rejected in both validate_config and expected_shape.
    let mut gdp_overflow = base.clone();
    gdp_overflow.linear_num_key_heads = i64::MAX / 2;
    gdp_overflow.linear_key_head_dim = 64;
    let err = inventory
        .validate_config(&gdp_overflow)
        .expect_err("gdp overflow");
    assert!(err.contains("overflow"), "{err}");
    let err = inventory
        .expected_shape(
            &gdp_overflow,
            &[],
            "model.layers.0.mixer.q_proj.weight",
            TensorWidth::Logical,
        )
        .expect_err("gdp shape overflow");
    assert!(err.contains("overflow"), "{err}");

    // Overflowing full-attention dims rejected in both validate_config and expected_shape.
    let mut attn_overflow = base.clone();
    attn_overflow.num_attention_heads = i64::MAX / 2;
    attn_overflow.head_dim = 128;
    let err = inventory
        .validate_config(&attn_overflow)
        .expect_err("attn overflow");
    assert!(err.contains("overflow"), "{err}");
    let err = inventory
        .expected_shape(
            &attn_overflow,
            &[],
            "model.layers.5.mixer.q_proj.weight",
            TensorWidth::Logical,
        )
        .expect_err("attn shape overflow");
    assert!(err.contains("overflow"), "{err}");

    // Overflowing loop_conditioning_hidden_size * 2.
    let mut lc_overflow = base.clone();
    lc_overflow
        .dory2
        .as_mut()
        .unwrap()
        .loop_conditioning_hidden_size = i64::MAX;
    let err = inventory
        .validate_config(&lc_overflow)
        .expect_err("lc overflow");
    assert!(err.contains("overflow"), "{err}");

    // Negative / NaN rope_theta.
    let mut bad_rope = base.clone();
    bad_rope.rope_theta = -1.0;
    assert!(inventory.validate_config(&bad_rope).is_err());

    // Non-positive required dimensions.
    type Mutator = fn(&mut mantle_model::HFConfig);
    let bad_cases: &[(&str, Mutator)] = &[
        ("hidden_size", |c| c.hidden_size = 0),
        ("vocab_size", |c| c.vocab_size = 0),
        ("intermediate_size", |c| {
            c.intermediate_size = mantle_model::FlexInt::default()
        }),
        ("num_attention_heads", |c| c.num_attention_heads = 0),
        ("num_key_value_heads", |c| c.num_key_value_heads = 0),
        ("head_dim", |c| c.head_dim = 0),
        ("linear_num_key_heads", |c| c.linear_num_key_heads = 0),
        ("linear_key_head_dim", |c| c.linear_key_head_dim = 0),
        ("linear_num_value_heads", |c| c.linear_num_value_heads = 0),
        ("linear_value_head_dim", |c| c.linear_value_head_dim = 0),
        ("linear_conv_kernel_dim", |c| c.linear_conv_kernel_dim = 0),
        ("linear_num_householder", |c| c.linear_num_householder = 0),
        ("n_recurrent_loops", |c| {
            c.dory2.as_mut().unwrap().n_recurrent_loops = 0
        }),
        ("loop_conditioning_hidden_size", |c| {
            c.dory2.as_mut().unwrap().loop_conditioning_hidden_size = 0
        }),
        ("loop_conditioning_max_loops", |c| {
            c.dory2.as_mut().unwrap().loop_conditioning_max_loops = 0
        }),
        ("loop_adapter_rank", |c| {
            c.dory2.as_mut().unwrap().loop_adapter_rank = 0
        }),
    ];
    for &(label, mutate) in bad_cases {
        let mut cfg = base.clone();
        mutate(&mut cfg);
        assert!(
            inventory.validate_config(&cfg).is_err(),
            "expected validate_config to reject zero {label}"
        );
    }
}
