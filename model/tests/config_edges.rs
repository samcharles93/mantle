//! Tolerance and precedence tests for the config parser and detector.
//!
//! Unknown keys are ignored, `null` fields become defaults, and a `null`
//! top-level config yields the default config. These tests pin that behaviour
//! plus the merge/default precedence rules that the corpus does not reach.

use mantle_model::arch::is_full_attention_layer_type;
use mantle_model::{ModelError, RopeParams, detect_arch, has_moe, load_hf_config_bytes};

#[test]
fn null_top_level_config_is_the_zero_value() {
    let cfg = load_hf_config_bytes(b"null").expect("null config");
    assert_eq!(cfg, mantle_model::HFConfig::default());
    assert!(
        load_hf_config_bytes(b"").is_err(),
        "empty input is an error"
    );
}

#[test]
fn unknown_fields_ignored_and_nulls_default() {
    let raw = br#"{
        "hidden_size": null,
        "rope_theta": null,
        "layer_types": null,
        "architectures": null,
        "something_unknown": {"nested": [1, 2, 3]}
    }"#;
    let cfg = load_hf_config_bytes(raw).expect("load");
    assert_eq!(cfg.hidden_size, 0);
    assert_eq!(cfg.rope_theta, 0.0);
    assert!(cfg.layer_types.is_empty());
    assert!(cfg.architectures.is_empty());
}

#[test]
fn nested_text_config_carries_hidden_activation() {
    // Gemma 3 4B keeps its activation under `text_config`; reading only the
    // top level left it on the SiLU default.
    let raw = br#"{
        "model_type": "gemma3",
        "text_config": {
            "model_type": "gemma3_text", "hidden_size": 2560, "num_attention_heads": 8,
            "head_dim": 256, "num_hidden_layers": 34,
            "hidden_activation": "gelu_pytorch_tanh"
        }
    }"#;
    let cfg = load_hf_config_bytes(raw).expect("load");
    assert_eq!(cfg.hidden_activation, "gelu_pytorch_tanh");

    // A top-level activation still wins over the nested one.
    let raw = br#"{
        "model_type": "gemma3", "hidden_activation": "silu",
        "text_config": {"hidden_activation": "gelu_pytorch_tanh"}
    }"#;
    let cfg = load_hf_config_bytes(raw).expect("load");
    assert_eq!(cfg.hidden_activation, "silu");
}

#[test]
fn flex_int_takes_the_max_of_an_array() {
    let raw = br#"{"intermediate_size": [1024, 4096, 2048]}"#;
    let cfg = load_hf_config_bytes(raw).expect("load");
    assert_eq!(cfg.intermediate_size.value(), 4096);

    let raw = br#"{"intermediate_size": [-5, -1]}"#;
    let cfg = load_hf_config_bytes(raw).expect("load");
    assert_eq!(cfg.intermediate_size.value(), 0);

    let raw = br#"{"intermediate_size": 3072}"#;
    let cfg = load_hf_config_bytes(raw).expect("load");
    assert_eq!(cfg.intermediate_size.value(), 3072);
}

#[test]
fn flex_int_rejects_non_integers() {
    for raw in [
        br#"{"intermediate_size": 1.5}"#.as_slice(),
        br#"{"intermediate_size": [1.5, 2]}"#.as_slice(),
        br#"{"intermediate_size": "4096"}"#.as_slice(),
        br#"{"intermediate_size": true}"#.as_slice(),
    ] {
        let error = load_hf_config_bytes(raw).expect_err("must reject");
        assert!(
            matches!(error, ModelError::Json(_)),
            "unexpected error {error:?}"
        );
    }
}

#[test]
fn sliding_window_pattern_accepts_int_or_mask() {
    let cfg = load_hf_config_bytes(br#"{"sliding_window_pattern": 4}"#).expect("int");
    assert_eq!(cfg.sliding_window_pattern.every_n, 4);
    assert!(cfg.sliding_window_pattern.pattern.is_empty());
    // Detection copies the period into global_attn_every_n_layers.
    assert_eq!(cfg.global_attn_every_n_layers, 4);

    let cfg =
        load_hf_config_bytes(br#"{"sliding_window_pattern": [true, null, false]}"#).expect("mask");
    assert_eq!(cfg.sliding_window_pattern.pattern, vec![true, false, false]);

    assert!(load_hf_config_bytes(br#"{"sliding_window_pattern": "4"}"#).is_err());
}

#[test]
fn text_config_merges_pattern_mask_and_never_overrides() {
    let raw = br#"{
        "model_type": "gemma3",
        "hidden_size": 1024,
        "global_attn_every_n_layers": 0,
        "text_config": {
            "hidden_size": 2048,
            "num_hidden_layers": 4,
            "sliding_window": 512,
            "sliding_window_pattern": [true, false, true, false],
            "global_attn_every_n_layers": 0
        }
    }"#;
    let cfg = load_hf_config_bytes(raw).expect("load");
    assert_eq!(
        cfg.hidden_size, 1024,
        "top-level hidden_size is not overridden"
    );
    assert_eq!(cfg.num_hidden_layers, 4, "missing fields are filled");
    assert_eq!(cfg.sliding_window, 512);
    assert_eq!(
        cfg.sliding_window_pattern.pattern,
        vec![true, false, true, false]
    );
    assert_eq!(cfg.global_attn_every_n_layers, 0);
}

#[test]
fn shared_kv_layers_precedence() {
    let cfg = load_hf_config_bytes(
        br#"{"shared_kv_layers": 0, "attention.shared_kv_layers": 5, "num_kv_shared_layers": 7}"#,
    )
    .expect("load");
    assert_eq!(cfg.shared_kv_layers_alt, 5);
    assert_eq!(cfg.shared_kv_layers, 5, "the alt spelling wins");

    let cfg =
        load_hf_config_bytes(br#"{"attention.shared_kv_layers": 0, "num_kv_shared_layers": 7}"#)
            .expect("load");
    assert_eq!(
        cfg.shared_kv_layers, 7,
        "num_kv_shared_layers is the fallback"
    );
}

#[test]
fn block_dim_fills_hidden_size() {
    let cfg = load_hf_config_bytes(br#"{"block_dim": 768}"#).expect("load");
    assert_eq!(cfg.hidden_size, 768);
    let cfg = load_hf_config_bytes(br#"{"block_dim": 768, "hidden_size": 1024}"#).expect("load");
    assert_eq!(cfg.hidden_size, 1024, "an explicit hidden_size wins");
}

#[test]
fn unsupported_architecture_reports_the_names() {
    let mut cfg = mantle_model::HFConfig {
        model_type: "nonesuch".to_string(),
        architectures: vec!["NoSuchForCausalLM".to_string()],
        ..mantle_model::HFConfig::default()
    };
    let error = match detect_arch(&mut cfg) {
        Ok(_) => panic!("must reject the unsupported architecture"),
        Err(error) => error,
    };
    match error {
        ModelError::UnsupportedArchitecture {
            model_type,
            architectures,
        } => {
            assert_eq!(model_type, "nonesuch");
            assert_eq!(architectures, vec!["NoSuchForCausalLM".to_string()]);
        }
        other => panic!("unexpected error {other:?}"),
    }
}

#[test]
fn lfm2_moe_aliases_and_router_flags() {
    let raw = br#"{
        "model_type": "lfm2_moe",
        "num_experts": 32,
        "num_experts_per_tok": 4,
        "num_dense_layers": 2,
        "moe_intermediate_size": 1792,
        "routed_scaling_factor": 2.5,
        "use_expert_bias": true
    }"#;
    let cfg = load_hf_config_bytes(raw).expect("load");
    assert_eq!(cfg.route_scale, 2.5, "routed_scaling_factor is route_scale");
    assert!(cfg.norm_topk_prob, "an absent norm_topk_prob normalises");
    assert!(cfg.use_expert_bias);

    let raw = br#"{"model_type": "lfm2_moe", "norm_topk_prob": false}"#;
    let cfg = load_hf_config_bytes(raw).expect("load");
    assert!(!cfg.norm_topk_prob, "the flag is read, not defaulted");

    // The alias leaves an explicit route_scale alone.
    let raw = br#"{"route_scale": 8.0, "routed_scaling_factor": 2.5}"#;
    let cfg = load_hf_config_bytes(raw).expect("load");
    assert_eq!(cfg.route_scale, 8.0);
}

#[test]
fn minicpm5_moe_aliases_and_routed_shape() {
    // The published config.json spells four fields the loader reads under other
    // names, sets `norm_topk_prob` by default, and nests its expert count under
    // `n_routed_experts`, which is what makes the model look MoE at all.
    let raw = br#"{
        "model_type": "minicpm5_moe",
        "architectures": ["MiniCPM5MoEForCausalLM"],
        "n_routed_experts": 160,
        "n_shared_experts": 1,
        "num_experts_per_tok": 16,
        "first_k_dense_replace": 1,
        "moe_intermediate_size": 512,
        "intermediate_size": 8192,
        "routed_scaling_factor": 3.66,
        "use_gated_attention": true
    }"#;
    let cfg = load_hf_config_bytes(raw).expect("load");
    assert_eq!(cfg.num_experts, 160, "n_routed_experts is num_experts");
    assert_eq!(cfg.num_shared_experts, 1);
    assert_eq!(cfg.num_dense_layers, 1, "first_k_dense_replace");
    assert_eq!(cfg.moe_intermediate_size, 512);
    assert_eq!(
        cfg.intermediate_size.0, 8192,
        "the dense layer keeps its own"
    );
    assert_eq!(cfg.route_scale, 3.66);
    assert!(cfg.attn_output_gate, "use_gated_attention");
    assert!(cfg.norm_topk_prob, "an absent norm_topk_prob normalises");
    assert!(has_moe(&cfg), "the routed shape has to be visible");

    // An explicit value under the canonical name wins over the alias.
    let raw = br#"{
        "n_routed_experts": 160,
        "num_experts": 8,
        "first_k_dense_replace": 1,
        "num_dense_layers": 3,
        "use_gated_attention": false,
        "attn_output_gate": true
    }"#;
    let cfg = load_hf_config_bytes(raw).expect("load");
    assert_eq!(cfg.num_experts, 8);
    assert_eq!(cfg.num_dense_layers, 3);
    assert!(cfg.attn_output_gate);

    // A re-saved checkpoint carries the derived per-layer list and drops the
    // scalar: the leading dense run is the same information.
    let raw = br#"{
        "model_type": "minicpm5_moe",
        "mlp_layer_types": ["dense", "sparse", "sparse", "sparse"]
    }"#;
    let cfg = load_hf_config_bytes(raw).expect("load");
    assert_eq!(cfg.num_dense_layers, 1);

    // A dense layer after a sparse one is not a leading run and the loader
    // chooses the block by index, so it is refused rather than mis-routed.
    let raw = br#"{"mlp_layer_types": ["dense", "sparse", "dense"]}"#;
    let error = load_hf_config_bytes(raw).expect_err("a dense layer after a sparse one");
    assert!(
        format!("{error}").contains("mlp_layer_types[2]"),
        "the refusal has to name the key it read and the layer: {error}"
    );
}

#[test]
fn detection_order_falcon_then_lfm_then_qwen_then_gemma() {
    for (model_type, want) in [
        ("falcon_h1", "falcon_h1"),
        ("lfm", "lfm2"),
        ("lfm3", "lfm3"),
        ("lfm3_vl", "lfm3_vl"),
        ("lfm3_omni", "lfm3_omni"),
        ("qwen3_5", "qwen3_5"),
        ("qwen3_5_moe", "qwen3_5_moe"),
        ("qwen3_5_moe_text", "qwen3_5_moe"),
        ("qwen3", "qwen3"),
        ("gemma4", "gemma4"),
        ("gemma3_text", "gemma3_text"),
        ("gemma", "gemma"),
    ] {
        let mut cfg = mantle_model::HFConfig {
            model_type: model_type.to_string(),
            ..mantle_model::HFConfig::default()
        };
        let spec = detect_arch(&mut cfg).unwrap_or_else(|err| panic!("{model_type}: {err}"));
        assert_eq!(spec.name, want, "model_type {model_type}");
    }
}

#[test]
fn moe_rejection_precedes_every_arch_except_the_supported_ones() {
    let mut llama = mantle_model::HFConfig {
        model_type: "llama".to_string(),
        num_experts: 8,
        ..mantle_model::HFConfig::default()
    };
    assert!(matches!(
        detect_arch(&mut llama),
        Err(ModelError::MoeUnsupported)
    ));

    let mut layer_type_moe = mantle_model::HFConfig {
        model_type: "qwen3".to_string(),
        layer_types: vec!["MoE".to_string()],
        ..mantle_model::HFConfig::default()
    };
    assert!(has_moe(&layer_type_moe));
    assert!(matches!(
        detect_arch(&mut layer_type_moe),
        Err(ModelError::MoeUnsupported)
    ));

    let mut afmoe = mantle_model::HFConfig {
        model_type: "afmoe".to_string(),
        num_experts: 64,
        ..mantle_model::HFConfig::default()
    };
    assert_eq!(detect_arch(&mut afmoe).expect("afmoe").name, "afmoe");

    // A DSpark MoE model is rejected as MoE first: MoE is checked before the
    // DSpark branch.
    let mut dspark_moe = mantle_model::HFConfig {
        model_type: "dspark".to_string(),
        num_experts: 8,
        ..mantle_model::HFConfig::default()
    };
    assert!(matches!(
        detect_arch(&mut dspark_moe),
        Err(ModelError::MoeUnsupported)
    ));

    // LFM2-MoE is routed, so it is only reachable through the allowlist.
    for model_type in ["lfm2_moe", "lfm2moe"] {
        let mut lfm2_moe = mantle_model::HFConfig {
            model_type: model_type.to_string(),
            num_experts: 32,
            ..mantle_model::HFConfig::default()
        };
        assert_eq!(
            detect_arch(&mut lfm2_moe).expect("lfm2_moe").name,
            "lfm2_moe"
        );
    }
    let mut lfm2_moe_arch = mantle_model::HFConfig {
        model_type: "lfm2".to_string(),
        architectures: vec!["Lfm2MoeForCausalLM".to_string()],
        num_experts: 32,
        ..mantle_model::HFConfig::default()
    };
    assert_eq!(
        detect_arch(&mut lfm2_moe_arch).expect("lfm2_moe").name,
        "lfm2_moe"
    );
}

#[test]
fn vision_config_fields_are_parsed() {
    let raw = br#"{
        "model_type": "lfm3_vl",
        "vision_config": {
            "model_type": "lfm3_vision",
            "hidden_size": 1024,
            "in_channels": 3,
            "patch_size": 14,
            "conv_kernel_size": 3,
            "intermediate_size": 4096,
            "num_hidden_layers": 12,
            "num_attention_heads": 8,
            "num_key_value_heads": 4,
            "layer_types": ["full_attention", "conv"],
            "norm_eps": 1e-5,
            "spatial_merge_size": 2,
            "temporal_patch_size": 1,
            "rope_parameters": {"rope_type": "default", "rope_theta": 10000.0}
        }
    }"#;
    let cfg = load_hf_config_bytes(raw).expect("load");
    let vision = cfg.vision_config.as_ref().expect("vision config");
    assert_eq!(vision.model_type, "lfm3_vision");
    assert_eq!(vision.hidden_size, 1024);
    assert_eq!(vision.in_channels, 3);
    assert_eq!(vision.patch_size, 14);
    assert_eq!(vision.conv_kernel_size, 3);
    assert_eq!(vision.intermediate_size, 4096);
    assert_eq!(vision.num_hidden_layers, 12);
    assert_eq!(vision.num_attention_heads, 8);
    assert_eq!(vision.num_key_value_heads, 4);
    assert_eq!(vision.layer_types, vec!["full_attention", "conv"]);
    assert_eq!(vision.norm_eps, 1e-5);
    assert_eq!(vision.spatial_merge_size, 2);
    assert_eq!(vision.temporal_patch_size, 1);
    let rope = vision.rope_parameters.as_ref().expect("vision rope");
    assert_eq!(rope.rope_type, "default");
    assert_eq!(rope.rope_theta, 10_000.0);
}

#[test]
fn rope_parameters_keys_are_normalized_and_nulls_skipped() {
    let raw = br#"{
        "rope_parameters": {
            " Full_Attention ": {"rope_type": "default", "rope_theta": 1000000.0},
            "sliding_attention": null,
            "Sliding_Attention": {"rope_type": "default", "rope_theta": 10000.0}
        }
    }"#;
    let cfg = load_hf_config_bytes(raw).expect("load");
    let by_type = cfg.rope_parameters_by_type.as_ref().expect("profiles");
    assert_eq!(by_type.len(), 2);
    assert_eq!(by_type["full_attention"].rope_theta, 1_000_000.0);
    assert_eq!(by_type["sliding_attention"].rope_theta, 10_000.0);
    // A keyed rope_parameters object also populates the flat `rope_parameters`
    // field with a default profile since all keys are unknown to `RopeParams`.
    assert_eq!(cfg.rope_parameters, Some(RopeParams::default()));
}

#[test]
fn gemma3n_synthesis_preserves_existing_profiles() {
    let raw = br#"{
        "model_type": "gemma3n",
        "rope_theta": 500000.0,
        "rope_local_base_freq": 20000.0,
        "rope_parameters": {
            "full_attention": {"rope_type": "yarn", "rope_theta": 2000000.0, "factor": 2.0}
        }
    }"#;
    let cfg = load_hf_config_bytes(raw).expect("load");
    let by_type = cfg.rope_parameters_by_type.as_ref().expect("profiles");
    assert_eq!(by_type["full_attention"].rope_type, "yarn");
    assert_eq!(by_type["full_attention"].rope_theta, 2_000_000.0);
    assert_eq!(by_type["sliding_attention"].rope_theta, 20_000.0);
    // The keyed object also populated the flat pointer with its zero value,
    // so synthesis does not replace it.
    let flat = cfg.rope_parameters.as_ref().expect("flat profile");
    assert!(flat.rope_type.is_empty());
    assert_eq!(flat.rope_theta, 0.0);
}

#[test]
fn minicpm5_detection_covers_every_spelling() {
    // `has_arch` is a substring test, so both the model_type spellings, both
    // class names and the plain `minicpm5` family have to land on the spec.
    for model_type in ["minicpm5_moe", "minicpm5", "MiniCPM5Moe"] {
        let mut cfg = mantle_model::HFConfig {
            model_type: model_type.to_string(),
            num_experts: 160,
            ..mantle_model::HFConfig::default()
        };
        assert_eq!(
            detect_arch(&mut cfg).expect("minicpm5_moe").name,
            "minicpm5_moe",
            "{model_type}"
        );
    }
    for arch in ["MiniCPM5MoeForCausalLM", "MiniCPM5MoEForCausalLM"] {
        let mut cfg = mantle_model::HFConfig {
            model_type: "minicpm5_moe".to_string(),
            architectures: vec![arch.to_string()],
            num_experts: 160,
            ..mantle_model::HFConfig::default()
        };
        assert_eq!(
            detect_arch(&mut cfg).expect("minicpm5_moe").name,
            "minicpm5_moe",
            "{arch}"
        );
    }

    // The MoE allowlist has to admit it: without the exception the router field
    // makes it an unsupported mixture-of-experts model.
    let mut routed = mantle_model::HFConfig {
        model_type: "minicpm5_moe".to_string(),
        num_experts: 160,
        ..mantle_model::HFConfig::default()
    };
    assert_eq!(
        detect_arch(&mut routed).expect("allowed").name,
        "minicpm5_moe"
    );

    // And the spec's own claims about the reference, which no fixture can see.
    let spec = detect_arch(&mut routed).expect("spec");
    assert_eq!(
        spec.moe_router_score,
        mantle_model::RouterScoreKind::ExactSigmoid,
        "the reference computes torch.sigmoid on float32 logits"
    );
    assert_eq!(
        spec.moe_router_norm_eps, 0.0,
        "the reference divides by sum + 1e-20, which is the bare sum in f32"
    );
    assert_eq!(
        spec.moe_expert_layout,
        mantle_model::MoEExpertLayout::Separate
    );
    assert!(!spec.has_qk_norm, "no q/k norm in the checkpoint");
}

#[test]
fn zaya_config_parses_mixed_rope_parameters_and_single_forward() {
    let raw = br#"{
        "architectures": ["ZayaForCausalLM"],
        "model_type": "zaya",
        "hidden_size": 2048,
        "num_hidden_layers": 2,
        "num_attention_heads": 8,
        "num_key_value_heads": 2,
        "head_dim": 128,
        "num_experts": 16,
        "num_experts_per_tok": 1,
        "moe_intermediate_size": 2048,
        "router_hidden_size": 256,
        "cca_time0": 2,
        "cca_time1": 2,
        "partial_rotary_factor": 0.5,
        "rope_theta": 5000000,
        "layer_types": ["hybrid", "hybrid_sliding"],
        "sliding_window": 4096,
        "rope_parameters": {
            "hybrid": {
                "partial_rotary_factor": 0.5,
                "rope_theta": 5000000,
                "rope_type": "default"
            },
            "hybrid_sliding": {
                "partial_rotary_factor": 0.5,
                "rope_theta": 10000,
                "rope_type": "default"
            },
            "rope_type": "default"
        },
        "single_forward": {
            "block_size": 16,
            "draft_head_type": "dspark_markov",
            "markov_rank": 256,
            "mask_token_id": 4
        }
    }"#;

    let mut cfg = load_hf_config_bytes(raw).expect("zaya config");
    assert_eq!(cfg.layer_types, vec!["full_attention", "sliding_attention"]);
    let by_type = cfg.rope_parameters_by_type.as_ref().expect("by_type");
    assert_eq!(by_type["full_attention"].rope_theta, 5_000_000.0);
    assert_eq!(by_type["full_attention"].partial_rotary_factor, 0.5);
    assert_eq!(by_type["sliding_attention"].rope_theta, 10_000.0);
    assert_eq!(by_type["sliding_attention"].partial_rotary_factor, 0.5);

    let (full_freq, full_scale) =
        mantle_model::layer_rope_for_config(&cfg, "full_attention", 128).expect("full rope");
    let (slide_freq, slide_scale) =
        mantle_model::layer_rope_for_config(&cfg, "sliding_attention", 128).expect("slide rope");
    assert_eq!(full_freq.len(), 32, "partial_rotary_factor=0.5 of 128");
    assert_eq!(slide_freq.len(), 32);
    assert_eq!(full_scale, 1.0);
    assert_eq!(slide_scale, 1.0);
    assert!(
        full_freq[1] < slide_freq[1],
        "theta 5e6 must decay faster than theta 1e4"
    );

    let sf = cfg.single_forward.as_ref().expect("single_forward");
    assert_eq!(sf.block_size, 16);
    assert_eq!(sf.draft_head_type, "dspark_markov");
    assert_eq!(sf.markov_rank, 256);
    assert_eq!(sf.mask_token_id, 4);

    let spec = detect_arch(&mut cfg).expect("detect zaya");
    assert_eq!(spec.name, "zaya");
    assert_eq!(
        spec.moe_expert_layout,
        mantle_model::MoEExpertLayout::StackedHalves
    );
    assert_eq!(
        spec.moe_router_score,
        mantle_model::RouterScoreKind::Softmax
    );
    assert!(spec.names.zaya.is_some());
}

#[test]
fn zaya_defaults_and_unknown_layer_type_rejection() {
    let minimal = br#"{
        "model_type": "zaya",
        "num_hidden_layers": 3,
        "num_experts": 16
    }"#;
    let cfg = load_hf_config_bytes(minimal).expect("minimal zaya");
    assert_eq!(cfg.router_hidden_size, 256);
    assert_eq!(cfg.cca_time0, 2);
    assert_eq!(cfg.cca_time1, 2);
    assert_eq!(cfg.num_experts_per_tok, 1);
    assert_eq!(cfg.partial_rotary_factor, 0.5);
    assert_eq!(cfg.layer_types.len(), 3);
    assert!(cfg.layer_types.iter().all(|t| t == "full_attention"));

    let bad = br#"{
        "model_type": "zaya",
        "layer_types": ["hybrid", "mamba"]
    }"#;
    let err = load_hf_config_bytes(bad).expect_err("unknown layer type");
    assert!(err.to_string().contains("mamba"), "unexpected error: {err}");
}

#[test]
fn qwen35_moe_applies_text_config_defaults_and_moe_spec() {
    let raw = br#"{
        "architectures": ["Qwen3_5MoeForConditionalGeneration"],
        "model_type": "qwen3_5_moe",
        "tie_word_embeddings": false,
        "text_config": {
            "model_type": "qwen3_5_moe_text",
            "hidden_size": 2048,
            "num_hidden_layers": 8,
            "num_attention_heads": 16,
            "num_key_value_heads": 2,
            "head_dim": 256,
            "num_experts": 256,
            "num_experts_per_tok": 8,
            "moe_intermediate_size": 512,
            "shared_expert_intermediate_size": 512,
            "linear_conv_kernel_dim": 4,
            "linear_key_head_dim": 128,
            "linear_value_head_dim": 128,
            "linear_num_key_heads": 16,
            "linear_num_value_heads": 32,
            "rms_norm_eps": 1e-6,
            "rope_parameters": {
                "rope_theta": 10000000,
                "rope_type": "default"
            }
        }
    }"#;
    let mut cfg = load_hf_config_bytes(raw).expect("qwen3_5_moe config");
    assert!(cfg.attn_output_gate, "gated Q must default to enabled");
    assert!((cfg.partial_rotary_factor - 0.25).abs() < 1e-12);
    assert_eq!(
        cfg.layer_types,
        vec![
            "linear_attention",
            "linear_attention",
            "linear_attention",
            "full_attention",
            "linear_attention",
            "linear_attention",
            "linear_attention",
            "full_attention",
        ]
    );
    let spec = detect_arch(&mut cfg).expect("detect qwen3_5_moe");
    assert_eq!(spec.name, "qwen3_5_moe");
    assert!(spec.has_qk_norm);
    assert!(spec.use_layer_types);
    assert_eq!(
        spec.moe_expert_layout,
        mantle_model::MoEExpertLayout::StackedHalves
    );
    assert_eq!(spec.moe_activation, mantle_model::MoEActivationKind::Silu);
    assert_eq!(
        spec.moe_router_score,
        mantle_model::RouterScoreKind::Softmax
    );
    assert_eq!(spec.moe_router_norm_eps, 0.0);
}

#[test]
fn qwen35_vision_and_mrope_config_fields_are_parsed() {
    let qwen35_4b = br#"{
        "architectures": ["Qwen3_5ForConditionalGeneration"],
        "model_type": "qwen3_5",
        "image_token_id": 248056,
        "video_token_id": 248057,
        "vision_start_token_id": 248053,
        "vision_end_token_id": 248054,
        "tie_word_embeddings": true,
        "text_config": {
            "model_type": "qwen3_5_text",
            "hidden_size": 2560,
            "num_hidden_layers": 32,
            "num_attention_heads": 16,
            "num_key_value_heads": 4,
            "head_dim": 256,
            "intermediate_size": 9216,
            "rms_norm_eps": 1e-6,
            "vocab_size": 248320,
            "rope_parameters": {
                "mrope_interleaved": true,
                "mrope_section": [11, 11, 10],
                "rope_type": "default",
                "rope_theta": 10000000,
                "partial_rotary_factor": 0.25
            }
        },
        "vision_config": {
            "deepstack_visual_indexes": [],
            "depth": 24,
            "hidden_act": "gelu_pytorch_tanh",
            "hidden_size": 1024,
            "in_channels": 3,
            "intermediate_size": 4096,
            "model_type": "qwen3_5",
            "num_heads": 16,
            "num_position_embeddings": 2304,
            "out_hidden_size": 2560,
            "patch_size": 16,
            "spatial_merge_size": 2,
            "temporal_patch_size": 2
        }
    }"#;
    let cfg = load_hf_config_bytes(qwen35_4b).expect("load qwen3.5-4b");
    let vision = cfg.vision_config.as_ref().expect("vision_config");
    assert_eq!(vision.model_type, "qwen3_5");
    assert_eq!(vision.depth, 24);
    assert_eq!(vision.num_heads, 16);
    assert_eq!(vision.hidden_size, 1024);
    assert_eq!(vision.intermediate_size, 4096);
    assert_eq!(vision.out_hidden_size, 2560);
    assert_eq!(vision.num_position_embeddings, 2304);
    assert_eq!(vision.hidden_act, "gelu_pytorch_tanh");
    assert_eq!(vision.patch_size, 16);
    assert_eq!(vision.spatial_merge_size, 2);
    assert_eq!(vision.temporal_patch_size, 2);
    let rope = cfg.rope_parameters.as_ref().expect("rope_parameters");
    assert_eq!(rope.mrope_section, vec![11, 11, 10]);
    assert!(rope.mrope_interleaved);
    assert_eq!(rope.partial_rotary_factor, 0.25);
    assert_eq!(rope.rope_theta, 1e7);

    let qwen35_35b_moe = br#"{
        "architectures": ["Qwen3_5MoeForConditionalGeneration"],
        "model_type": "qwen3_5_moe",
        "image_token_id": 248056,
        "video_token_id": 248057,
        "vision_start_token_id": 248053,
        "vision_end_token_id": 248054,
        "tie_word_embeddings": false,
        "text_config": {
            "model_type": "qwen3_5_moe_text",
            "hidden_size": 2048,
            "num_hidden_layers": 40,
            "num_attention_heads": 16,
            "num_key_value_heads": 2,
            "head_dim": 256,
            "num_experts": 256,
            "num_experts_per_tok": 8,
            "moe_intermediate_size": 512,
            "shared_expert_intermediate_size": 512,
            "rms_norm_eps": 1e-6,
            "vocab_size": 248320,
            "rope_parameters": {
                "mrope_interleaved": true,
                "mrope_section": [11, 11, 10],
                "rope_type": "default",
                "rope_theta": 10000000,
                "partial_rotary_factor": 0.25
            }
        },
        "vision_config": {
            "deepstack_visual_indexes": [],
            "depth": 27,
            "hidden_act": "gelu_pytorch_tanh",
            "hidden_size": 1152,
            "in_channels": 3,
            "intermediate_size": 4304,
            "model_type": "qwen3_5_moe",
            "num_heads": 16,
            "num_position_embeddings": 2304,
            "out_hidden_size": 2048,
            "patch_size": 16,
            "spatial_merge_size": 2,
            "temporal_patch_size": 2
        }
    }"#;
    let cfg = load_hf_config_bytes(qwen35_35b_moe).expect("load qwen3.5-35b-a3b");
    let vision = cfg.vision_config.as_ref().expect("vision_config");
    assert_eq!(vision.model_type, "qwen3_5_moe");
    assert_eq!(vision.depth, 27);
    assert_eq!(vision.num_heads, 16);
    assert_eq!(vision.hidden_size, 1152);
    assert_eq!(vision.intermediate_size, 4304);
    assert_eq!(vision.out_hidden_size, 2048);
    assert_eq!(vision.num_position_embeddings, 2304);
    assert_eq!(vision.hidden_act, "gelu_pytorch_tanh");
    assert_eq!(vision.patch_size, 16);
    assert_eq!(vision.spatial_merge_size, 2);
    assert_eq!(vision.temporal_patch_size, 2);
    let rope = cfg.rope_parameters.as_ref().expect("rope_parameters");
    assert_eq!(rope.mrope_section, vec![11, 11, 10]);
    assert!(rope.mrope_interleaved);
    assert_eq!(rope.partial_rotary_factor, 0.25);
    assert_eq!(rope.rope_theta, 1e7);
}

#[test]
fn multi_tower_vision_fields_and_top_level_mrope_preserve_defaults_on_null() {
    let raw = br#"{
        "model_type": "gemma4",
        "rope_parameters": {
            "mrope_section": [11, 11, 10],
            "mrope_interleaved": true
        },
        "vision_config": {
            "model_type": "gemma4_vision",
            "hidden_activation": "gelu_pytorch_tanh",
            "layer_norm_eps": 1e-6,
            "rms_norm_eps": 1e-5,
            "image_size": 896,
            "num_channels": 3,
            "pooling_kernel_size": 3,
            "default_output_length": 280,
            "position_embedding_size": 10240,
            "head_dim": 64,
            "depth": null,
            "num_heads": null,
            "out_hidden_size": null,
            "num_position_embeddings": null,
            "hidden_act": null
        }
    }"#;
    let cfg = load_hf_config_bytes(raw).expect("load multi-tower vision");
    let rope = cfg.rope_parameters.as_ref().expect("flat mrope");
    assert_eq!(rope.mrope_section, vec![11, 11, 10]);
    assert!(rope.mrope_interleaved);
    let vision = cfg.vision_config.as_ref().expect("vision_config");
    assert_eq!(vision.hidden_activation, "gelu_pytorch_tanh");
    assert_eq!(vision.layer_norm_eps, 1e-6);
    assert_eq!(vision.rms_norm_eps, 1e-5);
    assert_eq!(vision.image_size, 896);
    assert_eq!(vision.num_channels, 3);
    assert_eq!(vision.pooling_kernel_size, 3);
    assert_eq!(vision.default_output_length, 280);
    assert_eq!(vision.position_embedding_size, 10240);
    assert_eq!(vision.head_dim, 64);
    assert_eq!(vision.depth, 0);
    assert_eq!(vision.num_heads, 0);
    assert_eq!(vision.out_hidden_size, 0);
    assert_eq!(vision.num_position_embeddings, 0);
    assert!(vision.hidden_act.is_empty());

    // Keyed `rope_parameters` with stray flat MRoPE keys must still parse cleanly.
    let keyed = br#"{
        "rope_parameters": {
            "full_attention": {
                "rope_type": "default",
                "rope_theta": 10000000,
                "mrope_section": [11, 11, 10],
                "mrope_interleaved": true
            },
            "mrope_section": [11, 11, 10],
            "mrope_interleaved": true
        }
    }"#;
    let cfg = load_hf_config_bytes(keyed).expect("load keyed with stray mrope");
    let full = &cfg.rope_parameters_by_type.as_ref().expect("by_type")["full_attention"];
    assert_eq!(full.mrope_section, vec![11, 11, 10]);
    assert!(full.mrope_interleaved);

    // Legacy `rope_scaling` also parses MRoPE fields and handles nulls.
    let legacy = br#"{
        "rope_scaling": {
            "rope_type": "default",
            "mrope_section": [16, 24, 24],
            "mrope_interleaved": true
        }
    }"#;
    let cfg = load_hf_config_bytes(legacy).expect("load legacy rope_scaling mrope");
    let rs = cfg.rope_scaling.as_ref().expect("rope_scaling");
    assert_eq!(rs.mrope_section, vec![16, 24, 24]);
    assert!(rs.mrope_interleaved);

    let legacy_null = br#"{
        "rope_scaling": {
            "mrope_section": null,
            "mrope_interleaved": null
        }
    }"#;
    let cfg = load_hf_config_bytes(legacy_null).expect("load null rope_scaling mrope");
    let rs = cfg.rope_scaling.as_ref().expect("rope_scaling");
    assert!(rs.mrope_section.is_empty());
    assert!(!rs.mrope_interleaved);
}

#[test]
fn minicpmo_published_config_detects_the_wrapped_qwen35_moe_spec() {
    let raw = br#"{
        "architectures": ["MiniCPMO"],
        "model_type": "minicpmo",
        "text_model_type": "qwen3_5_moe_text",
        "mrope_mode": "canvas",
        "attn_output_gate": true,
        "hidden_size": 2048,
        "num_hidden_layers": 40,
        "num_attention_heads": 16,
        "num_key_value_heads": 2,
        "head_dim": 256,
        "num_experts": 256,
        "num_experts_per_tok": 8,
        "moe_intermediate_size": 512,
        "shared_expert_intermediate_size": 512,
        "linear_conv_kernel_dim": 4,
        "linear_key_head_dim": 128,
        "linear_value_head_dim": 128,
        "linear_num_key_heads": 16,
        "linear_num_value_heads": 32,
        "layer_types": [
            "linear_attention", "linear_attention", "linear_attention", "full_attention"
        ],
        "rms_norm_eps": 1e-6,
        "tie_word_embeddings": false,
        "rope_parameters": {
            "rope_theta": 10000000,
            "rope_type": "default",
            "partial_rotary_factor": 0.25,
            "mrope_interleaved": true,
            "mrope_section": [11, 11, 10]
        }
    }"#;
    let mut cfg = load_hf_config_bytes(raw).expect("minicpmo config");
    assert_eq!(cfg.text_model_type, "qwen3_5_moe_text");
    assert!(cfg.attn_output_gate);
    assert!((cfg.partial_rotary_factor - 0.25).abs() < 1e-12);
    let rope = cfg.rope_parameters.as_ref().expect("rope_parameters");
    assert_eq!(rope.rope_theta, 10_000_000.0);
    assert_eq!(rope.mrope_section, vec![11, 11, 10]);
    let spec = detect_arch(&mut cfg).expect("detect minicpmo");
    assert_eq!(spec.name, "minicpmo");
    assert_eq!(
        spec.moe_expert_layout,
        mantle_model::MoEExpertLayout::Separate
    );
    assert_eq!(
        spec.moe_router_score,
        mantle_model::RouterScoreKind::Softmax
    );
    assert_eq!(spec.moe_router_norm_eps, 0.0);
}

#[test]
fn full_attention_lookup_uses_the_normalized_layer_type() {
    let layer_types = vec!["conv".to_string(), "full_attention".to_string()];
    assert!(!is_full_attention_layer_type(&layer_types, 0));
    assert!(is_full_attention_layer_type(&layer_types, 1));
    assert!(!is_full_attention_layer_type(&layer_types, 2));

    let cfg = mantle_model::HFConfig {
        layer_types,
        ..mantle_model::HFConfig::default()
    };
    assert!(!cfg.is_full_attention_layer(0));
    assert!(cfg.is_full_attention_layer(1));
    assert!(!cfg.is_full_attention_layer(2));
}

#[test]
fn agnes_moe_detection_layer_types_and_inventory() {
    let raw = br#"{
        "architectures": ["AgnesMoeForConditionalGeneration"],
        "model_type": "agnes_moe",
        "tie_word_embeddings": false,
        "text_config": {
            "model_type": "agnes_moe_text",
            "hidden_size": 2048,
            "vocab_size": 248320,
            "num_hidden_layers": 8,
            "num_attention_heads": 16,
            "num_key_value_heads": 2,
            "head_dim": 256,
            "linear_conv_kernel_dim": 4,
            "linear_key_head_dim": 128,
            "linear_num_key_heads": 16,
            "linear_num_value_heads": 32,
            "linear_value_head_dim": 128,
            "hc_count": 4,
            "hc_lowrank": 256,
            "num_experts": 256,
            "num_experts_per_tok": 8,
            "moe_intermediate_size": 512,
            "shared_expert_intermediate_size": 512,
            "output_gate_type": "sigmoid",
            "eos_token_id": 248044,
            "ple_layer_ids": [2],
            "ple_conv_kernel_size": 4,
            "ngram_size": 3,
            "heads_per_ngram": 8,
            "ngram_vocab_size_base": 10000000,
            "make_ngram_vocab_size_divisible_by": 512,
            "split_ngram_parts": 128,
            "indexer_n_heads": 4,
            "indexer_kv_heads": 1,
            "indexer_head_dim": 128,
            "indexer_budget": 2048,
            "indexer_compress_ratio": 4,
            "layer_types": [
                "agnes_delta_attention",
                "agnes_delta_attention",
                "agnes_delta_attention",
                "agnes_global_attention",
                "agnes_delta_attention",
                "agnes_delta_attention",
                "agnes_delta_attention",
                "agnes_global_attention"
            ],
            "mtp_num_hidden_layers": 1,
            "mtp_use_dedicated_embeddings": false,
            "mtp": {
                "hybrid": true,
                "layer_types": ["agnes_global_attention"],
                "num_hidden_layers": 1,
                "rope_theta": 10000000
            }
        }
    }"#;
    let mut cfg = load_hf_config_bytes(raw).expect("load agnes_moe config");
    assert!(cfg.attn_output_gate, "Agnes-MoE attention is always gated");
    assert!(cfg.norm_topk_prob, "absent norm_topk_prob defaults to true");
    assert_eq!(
        cfg.ple_embed_dim, 2048,
        "omitted ple_embed_dim defaults to hidden_size"
    );
    assert_eq!(cfg.num_mtp_layers, 1);
    assert_eq!(cfg.indexer_head_dim, 128);
    assert!(!cfg.is_full_attention_layer(0));
    assert!(cfg.is_full_attention_layer(3));
    assert!(!cfg.is_full_attention_layer(6));
    assert!(cfg.is_full_attention_layer(7));
    assert_eq!(
        cfg.mtp.as_ref().expect("mtp").layer_types,
        vec!["full_attention".to_string()]
    );

    let spec = detect_arch(&mut cfg).expect("detect agnes_moe");
    assert_eq!(spec.name, "agnes_moe");
    assert!(spec.prediction.is_some(), "inherits MTP prediction spec");
    let inventory = spec.inventory.as_ref().expect("inventory");
    inventory
        .validate_config(&cfg)
        .expect("inventory validates");
    // 5 root/head-mixer + 8*15 mixers/MoE + 6*9 DeltaNet + 2*9 attn/indexer + 9 PLE + 128 shards
    assert_eq!(
        inventory.tensor_names(&cfg).len(),
        5 + 8 * 15 + 6 * 9 + 2 * 9 + 9 + 128
    );

    // Every spelling (`agnes_moe_text`, `AgnesMoeForCausalLM`) routes to agnes_moe.
    for (model_type, arch) in [
        ("agnes_moe_text", "AgnesMoeForCausalLM"),
        ("agnes_moe", "AgnesMoeForConditionalGeneration"),
        ("", "AgnesMoeForCausalLM"),
    ] {
        let mut alt = mantle_model::HFConfig {
            model_type: model_type.to_string(),
            architectures: vec![arch.to_string()],
            num_experts: 256,
            num_experts_per_tok: 8,
            ..mantle_model::HFConfig::default()
        };
        let detected = detect_arch(&mut alt).expect("detect alt spelling");
        assert_eq!(detected.name, "agnes_moe");
    }

    // Flat `mtp_layer_types` also normalises Agnes layer-type spellings.
    let flat_mtp = br#"{
        "model_type": "agnes_moe_text",
        "num_mtp_layers": 1,
        "mtp_layer_types": ["agnes_global_attention"],
        "layer_types": ["agnes_delta_attention", "agnes_global_attention"]
    }"#;
    let cfg = load_hf_config_bytes(flat_mtp).expect("flat mtp");
    assert_eq!(cfg.layer_types, vec!["linear_attention", "full_attention"]);
    assert_eq!(
        cfg.mtp.as_ref().expect("synthesised mtp").layer_types,
        vec!["full_attention"]
    );

    // An unknown layer type in an Agnes-MoE config is refused loudly.
    let bad = br#"{
        "model_type": "agnes_moe",
        "layer_types": ["agnes_unknown_attention"]
    }"#;
    let err = load_hf_config_bytes(bad).expect_err("reject unknown layer type");
    assert!(
        matches!(err, ModelError::UnsupportedLayerType { layer: 0, .. }),
        "unexpected error: {err:?}"
    );
}
