//! NemoChonk / Mistral 5 params conversion, detection and inventory.
//!
//! The fixtures are the two published `params.json` files. The inventory
//! assertions pin the sublayer-to-block mapping and the MXFP4/MXFP8 widths the
//! consolidated checkpoints store.

use mantle_model::mistral5::{FfnKind, MixerKind, parse_layer_pattern};
use mantle_model::{TensorWidth, detect_arch, load_hf_config_bytes};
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
            .filter(|kind| kind == &&"moe".to_string())
            .count(),
        28
    );
    assert_eq!(
        cfg.ffn_layer_types
            .iter()
            .filter(|kind| kind == &&"dense".to_string())
            .count(),
        4
    );
    assert_eq!(
        cfg.ffn_layer_types
            .iter()
            .filter(|kind| kind == &&"none".to_string())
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
    assert_eq!(m.moe_latent_size, 768);
    assert_eq!(m.dsa_n_heads, 4);
    assert_eq!(m.dsa_head_dim, 128);
    assert_eq!(m.dsa_topk, 2048);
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
            .filter(|kind| kind == &&"moe".to_string())
            .count(),
        36
    );
    assert_eq!(cfg.moe_intermediate_size, 7168);
    assert_eq!(cfg.linear_num_key_heads, 40);
    assert_eq!(cfg.linear_num_value_heads, 40);
    let m = cfg.mistral5.as_ref().expect("mistral5 block");
    assert_eq!(m.moe_latent_size, 1536);
    assert_eq!(m.dsa_n_heads, 8);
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
    let spec = detect_arch(&mut cfg).expect("detect");
    assert_eq!(spec.name, "mistral_large5");
    assert!(spec.use_layer_types);
    assert!(spec.inventory.is_some());
    let names = spec.names.mistral5.as_ref().expect("mistral5 names");
    let readout = names.wide_residual_readout.as_str();
    assert_eq!(readout, "wide_residual_readout.read_logit");
    let wq = spec.names.wq.as_ref().expect("wq closure");
    assert_eq!(wq(0), "layers.0.attention.wq.weight");
    assert_eq!(wq(3), "layers.5.attention.wq.weight");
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
