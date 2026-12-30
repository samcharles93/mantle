//! NemoChonk / Mistral 5 params conversion, detection and inventory.
//!
//! The fixtures are the two published `params.json` files. The inventory
//! assertions pin the sublayer-to-block mapping and the MXFP4/MXFP8 widths the
//! consolidated checkpoints store.

use mantle_model::mistral5::{FfnKind, MixerKind, params_to_config, parse_layer_pattern};
use mantle_model::{
    LayerGeometry, TensorWidth, detect_arch, is_mistral5_config, load_hf_config_bytes,
};
use serde_json::Value;

const NANO: &str = include_str!("../../testdata/mistral5/params-nano.json");
const FLASH: &str = include_str!("../../testdata/mistral5/params-flash.json");

fn parse(raw: &str) -> mantle_model::HFConfig {
    load_hf_config_bytes(raw.as_bytes()).expect("parse params")
}

#[test]
fn nano_params_convert_to_blocks_and_fields() {
    let cfg = parse(NANO);
    assert_eq!(cfg.model_type, "mistral_large5");
    assert_eq!(cfg.hidden_size, 3072);
    assert_eq!(cfg.intermediate_size.value(), 12288);
    assert_eq!(cfg.num_attention_heads, 16);
    assert_eq!(cfg.head_dim, 256);
    assert_eq!(cfg.num_key_value_heads, 1);
    assert_eq!(cfg.vocab_size, 262_144);
    assert_eq!(cfg.max_position_embeddings, 1_048_576);
    assert_eq!(cfg.rms_norm_eps, 1e-5);
    assert_eq!(cfg.hidden_activation, "clamped_relu2");
    assert_eq!(cfg.num_hidden_layers, 40);
    assert_eq!(cfg.layer_types.len(), 40);
    assert_eq!(cfg.ffn_layer_types.len(), 40);
    assert_eq!(
        cfg.layer_types
            .iter()
            .filter(|kind| kind.as_str() == "linear_attention")
            .count(),
        32
    );
    assert_eq!(
        cfg.layer_types
            .iter()
            .filter(|kind| kind.as_str() == "full_attention")
            .count(),
        8
    );
    assert_eq!(
        cfg.ffn_layer_types
            .iter()
            .filter(|kind| kind.as_str() == "moe")
            .count(),
        28
    );
    assert_eq!(
        cfg.ffn_layer_types
            .iter()
            .filter(|kind| kind.as_str() == "dense")
            .count(),
        4
    );
    assert_eq!(
        cfg.ffn_layer_types
            .iter()
            .filter(|kind| kind.as_str() == "none")
            .count(),
        8
    );
    assert!(!cfg.is_full_attention_layer(0));
    assert!(
        cfg.is_full_attention_layer(3),
        "block 3 is the first DSA block"
    );

    assert_eq!(cfg.num_experts, 512);
    assert_eq!(cfg.num_experts_per_tok, 10);
    assert_eq!(cfg.moe_intermediate_size, 4096);
    assert_eq!(cfg.num_shared_experts, 1);
    assert_eq!(cfg.n_group, 1);
    assert_eq!(cfg.topk_group, 1);
    assert!((cfg.route_scale - 3.16).abs() < 1e-9);
    assert_eq!(cfg.linear_num_key_heads, 24);
    assert_eq!(cfg.linear_num_value_heads, 24);
    assert_eq!(cfg.linear_key_head_dim, 128);
    assert_eq!(cfg.linear_value_head_dim, 64);
    assert_eq!(cfg.linear_conv_kernel_dim, 4);

    let m = cfg.mistral5.as_ref().expect("mistral5 block");
    assert_eq!(m.num_residual_streams, 3);
    assert_eq!(m.linear_num_householder, 3);
    assert_eq!(cfg.linear_num_householder, m.linear_num_householder);
    assert_eq!(m.moe_latent_size, 768);
    let dsa = m.dsa.as_ref().expect("dsa block");
    assert_eq!(dsa.n_heads, 4);
    assert_eq!(dsa.head_dim, 128);
    assert_eq!(dsa.topk, 2048);
    assert_eq!(m.activ_tanh_clamp_scale, 16.0);
    assert_eq!(m.index_topk_pattern.len(), 40);
    assert_eq!(
        m.index_topk_pattern
            .iter()
            .filter(|mode| *mode == "F")
            .count(),
        8
    );
    assert_eq!(
        m.index_topk_pattern
            .iter()
            .filter(|mode| *mode == "D")
            .count(),
        32
    );
    let mtp = m.mtp.as_ref().expect("mtp block");
    assert_eq!((mtp.n_layers, mtp.depth), (1, 3));
    assert!(mtp.is_moe);
    let vision = m.vision.as_ref().expect("vision block");
    assert_eq!(vision.hidden_size, 2048);
    assert_eq!(vision.num_hidden_layers, 30);
    assert_eq!(vision.image_token_id, 10);
}

#[test]
fn flash_params_convert_to_blocks_and_fields() {
    let cfg = parse(FLASH);
    assert_eq!(cfg.hidden_size, 5632);
    assert_eq!(cfg.intermediate_size.value(), 22528);
    assert_eq!(cfg.num_attention_heads, 32);
    assert_eq!(cfg.num_hidden_layers, 52);
    assert_eq!(
        cfg.layer_types
            .iter()
            .filter(|kind| kind.as_str() == "linear_attention")
            .count(),
        40
    );
    assert_eq!(
        cfg.layer_types
            .iter()
            .filter(|kind| kind.as_str() == "full_attention")
            .count(),
        12
    );
    assert_eq!(
        cfg.ffn_layer_types
            .iter()
            .filter(|kind| kind.as_str() == "moe")
            .count(),
        36
    );
    assert_eq!(cfg.moe_intermediate_size, 7168);
    assert_eq!(cfg.linear_num_key_heads, 40);
    assert_eq!(cfg.linear_num_value_heads, 40);
    let m = cfg.mistral5.as_ref().expect("mistral5 block");
    assert_eq!(m.moe_latent_size, 1536);
    let dsa = m.dsa.as_ref().expect("dsa block");
    assert_eq!(dsa.n_heads, 8);
    assert_eq!(m.index_topk_pattern.len(), 52);
    assert_eq!(
        m.index_topk_pattern
            .iter()
            .filter(|mode| *mode == "F")
            .count(),
        12
    );
}

#[test]
fn detect_arch_names_mistral_large5() {
    let mut cfg = parse(NANO);
    assert!(is_mistral5_config(&cfg));
    let spec = detect_arch(&mut cfg).expect("detect");
    assert_eq!(spec.name, "mistral_large5");
    assert!(spec.no_rope);
    assert_eq!(
        spec.moe_activation,
        mantle_model::MoEActivationKind::ClampedRelu2
    );
    assert_eq!(spec.gdp.unwrap().decay_lower_bound, None);
    let flash = detect_arch(&mut parse(FLASH)).unwrap();
    assert_eq!(flash.gdp.unwrap().decay_lower_bound, Some(-20.0));
    assert!(spec.use_layer_types);
    assert!(spec.inventory.is_some());
    let names = spec.names.mistral5.as_ref().expect("mistral5 names");
    let readout = names.wide_residual_readout.as_str();
    assert_eq!(readout, "wide_residual_readout.read_logit");
    let wq = spec.names.wq.as_ref().expect("wq closure");
    assert_eq!(wq(0), "layers.0.attention.wq.weight");
    assert_eq!(wq(3), "layers.5.attention.wq.weight");
    let ffn_norm = spec.names.ffn_norm.as_ref().expect("ffn_norm closure");
    assert_eq!(ffn_norm(0), "layers.1.ffn_norm.weight");
    assert_eq!(ffn_norm(3), "layers.5.ffn_norm.weight");
}

#[test]
fn pattern_parser_maps_blocks_to_sublayers() {
    let pattern = parse_layer_pattern("M-M-M*EMEM", 10).expect("pattern");
    assert_eq!(
        pattern.mixers,
        vec![
            MixerKind::LinearAttention,
            MixerKind::LinearAttention,
            MixerKind::LinearAttention,
            MixerKind::FullAttention,
            MixerKind::LinearAttention,
            MixerKind::LinearAttention,
        ]
    );
    assert_eq!(
        pattern.ffn,
        vec![
            FfnKind::Dense,
            FfnKind::Dense,
            FfnKind::None,
            FfnKind::Moe,
            FfnKind::Moe,
            FfnKind::None,
        ]
    );
    assert_eq!(pattern.mixer_sublayer, vec![0, 2, 4, 5, 7, 9]);
    assert_eq!(
        pattern.ffn_sublayer,
        vec![Some(1), Some(3), None, Some(5), Some(7), None]
    );

    assert!(parse_layer_pattern("-M", 2).is_err(), "leading FFN");
    assert!(
        parse_layer_pattern("M--", 3).is_err(),
        "two FFNs in one block"
    );
    assert!(parse_layer_pattern("MX", 2).is_err(), "unknown symbol");
    assert!(parse_layer_pattern("M-", 3).is_err(), "n_layers mismatch");
}

#[test]
fn nano_inventory_names_and_shapes() {
    let cfg = parse(NANO);
    let spec = detect_arch(&mut cfg.clone()).expect("detect");
    let inventory = spec.inventory.as_ref().expect("inventory");
    let names = inventory.tensor_names(&cfg);
    assert_eq!(names.len(), 58_504);

    let shape = |name: &str, width: TensorWidth| {
        inventory
            .expected_shape(&cfg, &[], name, width)
            .unwrap_or_else(|err| panic!("{name}: {err}"))
    };
    let l = TensorWidth::Logical;
    let p = TensorWidth::Mxfp4Packed;

    assert_eq!(shape("tok_embeddings.weight", l), vec![262_144, 3072]);
    assert_eq!(shape("output.weight", l), vec![262_144, 3072]);
    assert_eq!(shape("norm.weight", l), vec![3072]);
    assert_eq!(shape("wide_residual_readout.read_logit", l), vec![3]);

    // GDP block 0 (sublayer 0) and its dense FFN (sublayer 1).
    assert_eq!(shape("layers.0.attention.wq.weight", l), vec![3072, 3072]);
    assert_eq!(shape("layers.0.attention.wk.weight", l), vec![9216, 3072]);
    assert_eq!(shape("layers.0.attention.wv.weight", l), vec![4608, 3072]);
    assert_eq!(shape("layers.0.attention.wo.weight", l), vec![3072, 1536]);
    assert_eq!(shape("layers.0.attention.w_beta.weight", l), vec![72, 3072]);
    assert_eq!(
        shape("layers.0.attention.w_decay.weight", l),
        vec![24, 3072]
    );
    assert_eq!(
        shape("layers.0.attention.q_conv1d.weight", l),
        vec![3072, 4]
    );
    assert_eq!(
        shape("layers.0.attention.k_conv1d.weight", l),
        vec![9216, 4]
    );
    assert_eq!(shape("layers.0.attention.o_norm.weight", l), vec![1536]);
    assert_eq!(shape("layers.0.attention.decay.A_log", l), vec![24]);
    assert_eq!(shape("layers.1.ffn_norm.weight", l), vec![3072]);
    assert_eq!(shape("layers.1.ffn.ffn.w1.weight", l), vec![12_288, 3072]);
    assert_eq!(
        shape("layers.1.ffn.ffn.w1.qscale_weight", l),
        vec![12_288, 96]
    );
    assert_eq!(shape("layers.1.ffn.ffn.w2.weight", l), vec![3072, 12_288]);
    assert_eq!(
        shape("layers.1.ffn_connection.reader.read_logit", l),
        vec![3]
    );

    // Block 2 is a GDP mixer with no FFN (sublayer 2); its tensors must not
    // claim a dense FFN namespace.
    assert!(shape("layers.2.attention.wq.weight", l).len() == 2);
    assert!(
        inventory
            .expected_shape(&cfg, &[], "layers.2.ffn_norm.weight", l)
            .is_err()
    );

    // DSA block 3 (sublayer 5) with MoE FFN on the same sublayer.
    assert_eq!(shape("layers.5.attention.wq.weight", l), vec![4096, 3072]);
    assert_eq!(
        shape("layers.5.attention.wq.qscale_weight", l),
        vec![4096, 96]
    );
    assert_eq!(shape("layers.5.attention.wk.weight", l), vec![256, 3072]);
    assert_eq!(shape("layers.5.attention.wo.weight", l), vec![3072, 4096]);
    assert_eq!(
        shape("layers.5.attention.wo.qscale_weight", l),
        vec![3072, 128]
    );
    assert_eq!(
        shape("layers.5.attention.indexer.wq_b.weight", l),
        vec![512, 3072]
    );
    assert_eq!(
        shape("layers.5.attention.indexer.wq_b.qscale_weight", l),
        vec![512, 96]
    );
    assert_eq!(
        shape("layers.5.attention.indexer.weights_proj.weight", l),
        vec![4, 3072]
    );
    assert_eq!(shape("layers.5.gate.weight", l), vec![512, 3072]);
    assert_eq!(shape("layers.5.router_biases", l), vec![512]);
    assert_eq!(
        shape("layers.5.routed_expert_down_proj.weight", l),
        vec![768, 3072]
    );
    assert_eq!(
        shape("layers.5.routed_expert_up_proj.weight", l),
        vec![3072, 768]
    );
    assert_eq!(
        shape("layers.5.shared_experts.w1.weight", l),
        vec![4096, 3072]
    );
    assert_eq!(
        shape("layers.5.shared_experts.w2.qscale_weight", l),
        vec![3072, 128]
    );

    // MXFP4 experts: two codes per byte when packed, logical width otherwise.
    assert_eq!(shape("layers.5.experts.0.w1.weight", p), vec![4096, 384]);
    assert_eq!(shape("layers.5.experts.0.w1.weight", l), vec![4096, 768]);
    assert_eq!(shape("layers.5.experts.511.w2.weight", p), vec![768, 2048]);
    assert_eq!(shape("layers.5.experts.511.w2.weight", l), vec![768, 4096]);

    assert_eq!(
        shape("layers.5.experts.0.w1.weight_scale", l),
        vec![4096, 24]
    );
    assert_eq!(
        shape("layers.5.experts.0.w2.weight_scale", l),
        vec![768, 128]
    );
    assert!(inventory.is_expert_tensor(&cfg, "layers.5.experts.0.w1.weight"));
    assert!(!inventory.is_expert_tensor(&cfg, "layers.5.experts.0.w1.weight_scale"));
    assert!(!inventory.is_expert_tensor(&cfg, "layers.5.gate.weight"));
    assert!(inventory.refuses_unlisted(&cfg, "layers.5.gate.weight"));
    assert!(!inventory.refuses_unlisted(&cfg, "mtp_layers.0.gate.weight"));
    assert!(!inventory.refuses_unlisted(&cfg, "vision_encoder.ln_pre.weight"));
    assert!(inventory.validate_config(&cfg).is_ok());
}

#[test]
fn flash_inventory_shapes() {
    let cfg = parse(FLASH);
    let spec = detect_arch(&mut cfg.clone()).expect("detect");
    let inventory = spec.inventory.as_ref().expect("inventory");
    let names = inventory.tensor_names(&cfg);
    assert_eq!(names.len(), 75_084);
    let shape = |name: &str, width: TensorWidth| {
        inventory
            .expected_shape(&cfg, &[], name, width)
            .unwrap_or_else(|err| panic!("{name}: {err}"))
    };
    let l = TensorWidth::Logical;
    let p = TensorWidth::Mxfp4Packed;
    assert_eq!(shape("layers.0.attention.wq.weight", l), vec![5120, 5632]);
    assert_eq!(shape("layers.0.attention.wk.weight", l), vec![15_360, 5632]);
    assert_eq!(shape("layers.0.attention.wv.weight", l), vec![7680, 5632]);
    assert_eq!(shape("layers.0.attention.wo.weight", l), vec![5632, 2560]);
    assert_eq!(
        shape("layers.0.attention.w_beta.weight", l),
        vec![120, 5632]
    );
    assert_eq!(shape("layers.0.attention.o_norm.weight", l), vec![2560]);
    assert_eq!(shape("layers.5.attention.wq.weight", l), vec![8192, 5632]);
    assert!(
        inventory
            .expected_shape(&cfg, &[], "layers.5.attention.wq.qscale_weight", l)
            .is_err(),
        "Flash stores BF16 attention weights without qscale companions"
    );
    assert_eq!(
        shape("layers.5.attention.indexer.wq_b.weight", l),
        vec![1024, 5632]
    );
    assert_eq!(
        shape("layers.5.attention.indexer.weights_proj.weight", l),
        vec![8, 5632]
    );
    assert_eq!(shape("layers.1.ffn.ffn.w1.weight", l), vec![22_528, 5632]);
    assert_eq!(
        shape("layers.5.shared_experts.w1.weight", l),
        vec![7168, 5632]
    );
    assert_eq!(
        shape("layers.5.routed_expert_down_proj.weight", l),
        vec![1536, 5632]
    );
    assert_eq!(shape("layers.5.experts.0.w1.weight", p), vec![7168, 768]);
    assert_eq!(shape("layers.5.experts.0.w2.weight", p), vec![1536, 3584]);
}

#[test]
fn invalid_params_are_refused() {
    let case = |edit: &dyn Fn(&mut Value)| {
        let mut value: Value = serde_json::from_str(NANO).expect("fixture json");
        edit(&mut value);
        load_hf_config_bytes(value.to_string().as_bytes()).map(|_| ())
    };
    let err = case(&|v| v["tied_embeddings"] = Value::Bool(true)).expect_err("tied");
    assert!(err.to_string().contains("tied_embeddings"), "{err}");
    let err = case(&|v| v["gdp"]["n_v_heads"] = Value::from(12)).expect_err("gdp");
    assert!(err.to_string().contains("GDP"), "{err}");
    let err = case(&|v| {
        let pattern = v["hybrid_layer_pattern"]
            .as_str()
            .unwrap()
            .replace('M', "X");
        v["hybrid_layer_pattern"] = Value::from(pattern);
    })
    .expect_err("symbol");
    assert!(err.to_string().contains("unexpected"), "{err}");
    let err = case(&|v| v["n_layers"] = Value::from(70)).expect_err("count");
    assert!(err.to_string().contains("sublayers"), "{err}");
}

#[test]
fn params_to_config_works_standalone_with_canonical_fields() {
    let mut value: Value = serde_json::from_str(NANO).expect("fixture json");
    value["vision_encoder"]["spatial_merge_size"] = Value::from(4);
    params_to_config(&mut value).expect("params_to_config");
    assert_eq!(value["num_experts"], 512);
    assert_eq!(value["route_scale"], 3.16);
    assert_eq!(value["downsample_factor"], 4);
    let cfg: mantle_model::HFConfig = serde_json::from_value(value).expect("deserialize HFConfig");
    assert_eq!(cfg.num_experts, 512);
    assert!((cfg.route_scale - 3.16).abs() < 1e-9);
    assert_eq!(cfg.downsample_factor, 4);
}

#[test]
fn every_listed_tensor_has_valid_shape_for_nano_and_flash() {
    for (label, raw) in [("nano", NANO), ("flash", FLASH)] {
        let mut cfg = parse(raw);
        let spec = detect_arch(&mut cfg).expect("detect");
        let inventory = spec.inventory.as_ref().expect("inventory");
        let names = inventory.tensor_names(&cfg);
        assert!(!names.is_empty(), "{label} names empty");
        for name in &names {
            let logical = inventory
                .expected_shape(&cfg, &[], name, TensorWidth::Logical)
                .unwrap_or_else(|err| panic!("{label} logical {name}: {err}"));
            assert!(
                logical.iter().all(|&dim| dim > 0),
                "{label} {name} had zero dim: {logical:?}"
            );
            if inventory.is_expert_tensor(&cfg, name) {
                let packed = inventory
                    .expected_shape(&cfg, &[], name, TensorWidth::Mxfp4Packed)
                    .unwrap_or_else(|err| panic!("{label} packed {name}: {err}"));
                assert_eq!(packed[0], logical[0], "{label} {name} rows");
                assert_eq!(packed[1] * 2, logical[1], "{label} {name} packed cols");
            }
        }
    }
}

#[test]
fn inventory_rejects_out_of_range_expert_and_disabled_indexer() {
    let mut cfg = parse(NANO);
    let spec = detect_arch(&mut cfg).expect("detect");
    let inventory = spec.inventory.as_ref().expect("inventory");

    // Out-of-range expert index (valid range is 0..512).
    for name in [
        "layers.5.experts.512.w1.weight",
        "layers.5.experts.512.w2.weight",
        "layers.5.experts.512.w1.weight_scale",
        "layers.5.experts.9999.w2.weight_scale",
    ] {
        assert!(
            inventory
                .expected_shape(&cfg, &[], name, TensorWidth::Logical)
                .is_err(),
            "expected out-of-range expert {name} to be rejected"
        );
    }

    // Disabled DSA indexer block (`index_topk_pattern[3] == "D"`).
    let mut disabled = cfg.clone();
    disabled.mistral5.as_mut().unwrap().index_topk_pattern[3] = "D".to_string();
    let names = inventory.tensor_names(&disabled);
    for leaf in [
        "attention.indexer.wq_b.weight",
        "attention.indexer.wq_b.qscale_weight",
        "attention.indexer.wk.weight",
        "attention.indexer.k_norm.weight",
        "attention.indexer.k_norm.bias",
        "attention.indexer.q_input_norm.weight",
        "attention.indexer.q_input_norm.bias",
        "attention.indexer.weights_proj.weight",
    ] {
        let full = format!("layers.5.{leaf}");
        assert!(
            !names.contains(&full),
            "disabled indexer tensor {full} must be omitted from tensor_names"
        );
        assert!(
            inventory
                .expected_shape(&disabled, &[], &full, TensorWidth::Logical)
                .is_err(),
            "disabled indexer tensor {full} must be rejected by expected_shape"
        );
    }
}

#[test]
fn inventory_uses_layer_geometry_when_provided() {
    let mut cfg = parse(NANO);
    let spec = detect_arch(&mut cfg).expect("detect");
    let inventory = spec.inventory.as_ref().expect("inventory");

    let mut layers = vec![
        LayerGeometry {
            full_attention: false,
            heads: 16,
            kv_heads: 1,
            head_dim: 256,
            rel_bias_extent: 0,
        };
        cfg.num_hidden_layers as usize
    ];
    layers[3] = LayerGeometry {
        full_attention: true,
        heads: 8,
        kv_heads: 2,
        head_dim: 128,
        rel_bias_extent: 0,
    };

    assert_eq!(
        inventory
            .expected_shape(
                &cfg,
                &layers,
                "layers.5.attention.wq.weight",
                TensorWidth::Logical
            )
            .expect("wq with layers"),
        vec![1024, 3072]
    );
    assert_eq!(
        inventory
            .expected_shape(
                &cfg,
                &layers,
                "layers.5.attention.wk.weight",
                TensorWidth::Logical
            )
            .expect("wk with layers"),
        vec![256, 3072]
    );
}

#[test]
fn inventory_handles_shared_experts_and_odd_mxfp4_width() {
    let mut cfg = parse(NANO);
    let spec = detect_arch(&mut cfg).expect("detect");
    let inventory = spec.inventory.as_ref().expect("inventory");

    // `num_shared_experts == 0` omits shared_experts.* from both tensor_names and expected_shape.
    let mut no_shared = cfg.clone();
    no_shared.num_shared_experts = 0;
    assert!(inventory.validate_config(&no_shared).is_ok());
    let names = inventory.tensor_names(&no_shared);
    assert!(
        !names.iter().any(|n| n.contains(".shared_experts.")),
        "shared_experts.* must not be listed when num_shared_experts == 0"
    );
    assert!(
        inventory
            .expected_shape(
                &no_shared,
                &[],
                "layers.5.shared_experts.w1.weight",
                TensorWidth::Logical
            )
            .is_err()
    );

    // `num_shared_experts == 2` is rejected.
    let mut two_shared = cfg.clone();
    two_shared.num_shared_experts = 2;
    assert!(inventory.validate_config(&two_shared).is_err());

    // Odd MXFP4 width is rejected without silent truncation.
    let mut odd_latent = cfg.clone();
    odd_latent.mistral5.as_mut().unwrap().moe_latent_size = 767;
    assert!(inventory.validate_config(&odd_latent).is_err());
    assert!(
        inventory
            .expected_shape(
                &odd_latent,
                &[],
                "layers.5.experts.0.w1.weight",
                TensorWidth::Mxfp4Packed
            )
            .is_err()
    );
}

#[test]
fn validate_config_rejects_huge_experts_overflow_and_bad_dims() {
    let mut base = parse(NANO);
    let spec = detect_arch(&mut base).expect("detect");
    let inventory = spec.inventory.as_ref().expect("inventory");

    // Huge num_experts fails fast in validate_config and does not OOM in tensor_names.
    let mut huge = base.clone();
    huge.num_experts = 1_000_000;
    let err = inventory.validate_config(&huge).expect_err("huge experts");
    assert!(err.contains("exceeds maximum"), "{err}");
    assert!(inventory.tensor_names(&huge).is_empty());

    // Overflowing GDP dims rejected in both validate_config and expected_shape.
    let mut gdp_overflow = base.clone();
    gdp_overflow.linear_num_key_heads = i64::MAX / 2;
    gdp_overflow.linear_key_head_dim = 128;
    let err = inventory
        .validate_config(&gdp_overflow)
        .expect_err("gdp overflow");
    assert!(err.contains("overflow"), "{err}");
    let err = inventory
        .expected_shape(
            &gdp_overflow,
            &[],
            "layers.0.attention.wq.weight",
            TensorWidth::Logical,
        )
        .expect_err("gdp shape overflow");
    assert!(err.contains("overflow"), "{err}");

    // Overflowing DSA dims rejected in both validate_config and expected_shape.
    let mut dsa_overflow = base.clone();
    dsa_overflow.num_attention_heads = i64::MAX / 2;
    dsa_overflow.head_dim = 256;
    let err = inventory
        .validate_config(&dsa_overflow)
        .expect_err("dsa overflow");
    assert!(err.contains("overflow"), "{err}");
    let err = inventory
        .expected_shape(
            &dsa_overflow,
            &[],
            "layers.5.attention.wq.weight",
            TensorWidth::Logical,
        )
        .expect_err("dsa shape overflow");
    assert!(err.contains("overflow"), "{err}");

    for bound in [1.0, f64::NEG_INFINITY, f64::NAN, -f64::MAX] {
        let mut cfg = base.clone();
        cfg.mistral5.as_mut().unwrap().linear_decay_lower_bound = Some(bound);
        assert!(inventory.validate_config(&cfg).is_err(), "bound {bound}");
    }

    // Non-positive required dimensions rejected by validate_config.
    type Mutator = fn(&mut mantle_model::HFConfig);
    let bad_cases: &[(&str, Mutator)] = &[
        ("hidden_size", |c| c.hidden_size = 0),
        ("vocab_size", |c| c.vocab_size = 0),
        ("moe_intermediate_size", |c| c.moe_intermediate_size = 0),
        ("num_attention_heads", |c| c.num_attention_heads = 0),
        ("num_key_value_heads", |c| c.num_key_value_heads = 0),
        ("linear_num_key_heads", |c| c.linear_num_key_heads = 0),
        ("linear_key_head_dim", |c| c.linear_key_head_dim = 0),
        ("linear_value_head_dim", |c| c.linear_value_head_dim = 0),
        ("linear_conv_kernel_dim", |c| c.linear_conv_kernel_dim = 0),
        ("linear_num_householder", |c| {
            c.mistral5.as_mut().unwrap().linear_num_householder = 0
        }),
        ("dsa.n_heads", |c| {
            c.mistral5.as_mut().unwrap().dsa.as_mut().unwrap().n_heads = 0
        }),
        ("dsa.head_dim", |c| {
            c.mistral5.as_mut().unwrap().dsa.as_mut().unwrap().head_dim = 0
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

#[test]
fn nano_container_inventory_supports_stacked_experts_and_omitted_qscales() {
    let mut cfg = parse(NANO);
    let spec = detect_arch(&mut cfg).expect("detect");
    let inventory = spec.inventory.as_ref().expect("inventory");

    // Simulate a packed MCF container: stacked `experts.w{1,2}.weight`, no
    // `.weight_scale`, no `.qscale_weight`.
    let stacked = inventory.container_tensor_names(&cfg, &|name| {
        name.ends_with(".experts.w1.weight") || name.ends_with(".experts.w2.weight")
    });
    assert!(stacked.contains(&"layers.5.experts.w1.weight".to_string()));
    assert!(stacked.contains(&"layers.5.experts.w2.weight".to_string()));
    assert!(!stacked.iter().any(|n| n.ends_with(".weight_scale")));
    assert!(!stacked.iter().any(|n| n.ends_with(".qscale_weight")));
    assert!(!stacked.iter().any(|n| n.contains(".experts.0.")));
    assert_eq!(
        stacked
            .iter()
            .filter(|n| n.ends_with(".experts.w1.weight"))
            .count(),
        28
    );

    assert_eq!(
        inventory
            .expected_shape(
                &cfg,
                &[],
                "layers.5.experts.w1.weight",
                TensorWidth::Logical
            )
            .expect("stacked w1 logical"),
        vec![512, 4096, 768]
    );
    assert_eq!(
        inventory
            .expected_shape(
                &cfg,
                &[],
                "layers.5.experts.w2.weight",
                TensorWidth::Logical
            )
            .expect("stacked w2 logical"),
        vec![512, 768, 4096]
    );
    assert_eq!(
        inventory
            .expected_shape(
                &cfg,
                &[],
                "layers.5.experts.w1.weight",
                TensorWidth::Mxfp4Packed
            )
            .expect("stacked w1 mxfp4"),
        vec![512, 4096, 384]
    );
}
