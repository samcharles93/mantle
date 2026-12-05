//! The Go reference's `arch_test.go` and `rope_test.go`, ported one to one.

use std::collections::BTreeMap;

use mantle_model::{
    HFConfig, RopeParams, RopeScaling, RopeScalingConfig, apply_rope_scaling, detect_arch, gomath,
    layer_rope_for_config, layer_zero_tail_rope_for_config, load_hf_config_bytes,
    rope_scaling_for_config, rotary_dim_for_config, round_float32_to_bf16,
};

fn cfg(model_type: &str, architectures: &[&str]) -> HFConfig {
    HFConfig {
        model_type: model_type.to_string(),
        architectures: architectures.iter().map(|arch| arch.to_string()).collect(),
        ..HFConfig::default()
    }
}

fn name(function: &Option<mantle_model::NameFn>, layer: i64) -> String {
    function.as_ref().expect("name function")(layer)
}

fn listing(function: &Option<mantle_model::NameListFn>, layer: i64) -> Vec<String> {
    function.as_ref().expect("candidate function")(layer)
}

#[test]
fn detect_minicpm5_base_and_dspark() {
    let mut base = cfg("llama", &["LlamaForCausalLM"]);
    let spec = detect_arch(&mut base).expect("detect base model");
    assert_eq!(spec.name, "llama");
    assert_eq!(
        name(&spec.names.wq, 0),
        "model.layers.0.self_attn.q_proj.weight"
    );

    let mut draft = cfg("qwen3", &["Qwen3DSparkModel"]);
    let error = match detect_arch(&mut draft) {
        Ok(_) => panic!("DSpark draft must be rejected"),
        Err(error) => error,
    };
    assert!(error.to_string().contains("DSpark"), "got {error}");
}

#[test]
fn load_merges_text_config_attn_output_gate() {
    let raw = br#"{
        "model_type": "qwen3_5",
        "architectures": ["Qwen3_5ForConditionalGeneration"],
        "text_config": {
            "hidden_size": 2048,
            "num_attention_heads": 8,
            "attn_output_gate": true
        }
    }"#;
    let cfg = load_hf_config_bytes(raw).expect("load");
    assert!(cfg.attn_output_gate, "attn_output_gate from text_config");
    assert_eq!(cfg.hidden_size, 2048);
    assert_eq!(cfg.num_attention_heads, 8);
}

#[test]
fn load_merges_gemma4_text_config_and_rope_profiles() {
    let raw = br#"{
        "model_type": "gemma4",
        "architectures": ["Gemma4ForConditionalGeneration"],
        "text_config": {
            "hidden_size": 2560,
            "global_head_dim": 512,
            "hidden_size_per_layer_input": 256,
            "vocab_size_per_layer_input": 262144,
            "num_attention_heads": 8,
            "num_key_value_heads": 2,
            "num_global_key_value_heads": 2,
            "num_hidden_layers": 4,
            "num_kv_shared_layers": 2,
            "attention_k_eq_v": true,
            "enable_moe_block": true,
            "top_k_experts": 8,
            "rope_parameters": {
                "full_attention": {
                    "rope_type": "proportional",
                    "rope_theta": 1000000.0,
                    "partial_rotary_factor": 0.25
                },
                "sliding_attention": {
                    "rope_type": "default",
                    "rope_theta": 10000.0
                }
            }
        }
    }"#;
    let cfg = load_hf_config_bytes(raw).expect("load");
    assert_eq!(cfg.global_head_dim, 512);
    assert_eq!(cfg.hidden_size_per_layer_input, 256);
    assert_eq!(cfg.vocab_size_per_layer_input, 262144);
    assert_eq!(cfg.num_kv_shared_layers, 2);
    assert_eq!(cfg.shared_kv_layers, 2);
    assert!(cfg.attention_k_eq_v);
    assert!(cfg.enable_moe_block);
    assert_eq!(cfg.top_k_experts, 8);
    let by_type = cfg.rope_parameters_by_type.as_ref().expect("rope profiles");
    assert_eq!(by_type.len(), 2);
    let full = by_type.get("full_attention").expect("full profile");
    assert_eq!(full.rope_type, "proportional");
    assert_eq!(full.rope_theta, 1_000_000.0);
    assert_eq!(full.partial_rotary_factor, 0.25);
    let sliding = by_type.get("sliding_attention").expect("sliding profile");
    assert_eq!(sliding.rope_type, "default");
    assert_eq!(sliding.rope_theta, 10_000.0);
}

#[test]
fn detect_allows_gemma4_moe() {
    let mut config = HFConfig {
        model_type: "gemma4".to_string(),
        architectures: vec!["Gemma4ForConditionalGeneration".to_string()],
        enable_moe_block: true,
        num_experts: 128,
        top_k_experts: 8,
        hidden_size: 2816,
        num_hidden_layers: 30,
        ..HFConfig::default()
    };
    let spec = detect_arch(&mut config).expect("detect");
    assert_eq!(spec.name, "gemma4");
    assert_eq!(config.embedding_multiplier as f32, 53.0_f32);
}

#[test]
fn load_synthesizes_gemma3n_rope_profiles_and_fields() {
    let raw = br#"{
        "model_type": "gemma3n",
        "architectures": ["Gemma3nForConditionalGeneration"],
        "text_config": {
            "model_type": "gemma3n_text",
            "hidden_size": 2048,
            "hidden_size_per_layer_input": 256,
            "vocab_size_per_layer_input": 262144,
            "num_attention_heads": 8,
            "num_key_value_heads": 2,
            "num_hidden_layers": 4,
            "num_kv_shared_layers": 2,
            "head_dim": 256,
            "sliding_window": 512,
            "layer_types": ["sliding_attention", "full_attention", "sliding_attention", "full_attention"],
            "rope_theta": 1000000.0,
            "rope_local_base_freq": 10000.0,
            "activation_sparsity_pattern": [0.95, 0.95, 0.0, 0.0],
            "altup_active_idx": 0,
            "altup_coef_clip": 120.0,
            "altup_correct_scale": true,
            "altup_num_inputs": 4,
            "laurel_rank": 64
        }
    }"#;
    let cfg = load_hf_config_bytes(raw).expect("load");
    assert_eq!(cfg.hidden_size_per_layer_input, 256);
    assert_eq!(cfg.vocab_size_per_layer_input, 262144);
    assert_eq!(cfg.activation_sparsity_pattern.len(), 4);
    assert_eq!(cfg.altup_coef_clip, 120.0);
    assert!(cfg.altup_correct_scale);
    assert_eq!(cfg.altup_num_inputs, 4);
    assert_eq!(cfg.laurel_rank, 64);
    assert_eq!(cfg.num_kv_shared_layers, 2);
    let by_type = cfg.rope_parameters_by_type.as_ref().expect("profiles");
    let full = by_type.get("full_attention").expect("full");
    assert_eq!(full.rope_type, "default");
    assert_eq!(full.rope_theta, 1_000_000.0);
    let sliding = by_type.get("sliding_attention").expect("sliding");
    assert_eq!(sliding.rope_type, "default");
    assert_eq!(sliding.rope_theta, 10_000.0);
}

#[test]
fn detect_rounds_gemma3n_embedding_multiplier_to_bf16() {
    let mut config = cfg("gemma3n", &["Gemma3nForConditionalGeneration"]);
    config.hidden_size = 2048;
    let spec = detect_arch(&mut config).expect("detect");
    assert_eq!(spec.name, "gemma3n_text");
    let want = round_float32_to_bf16(2048.0_f64.sqrt() as f32);
    assert_eq!(config.embedding_multiplier as f32, want);
}

#[test]
fn round_float32_to_bf16_table() {
    let cases = [
        (50.596_442_f32, 50.5_f32),
        (1.0_f32 / 50.596_442, 0.019_775_39),
        (0.707_106_77_f32, 0.707_031_25),
    ];
    for (input, want) in cases {
        assert_eq!(round_float32_to_bf16(input), want, "input {input}");
    }
}

#[test]
fn detect_lfm3_names_and_keeps_lfm2() {
    let mut config = cfg("lfm3", &["Lfm3ForCausalLM"]);
    let spec = detect_arch(&mut config).expect("detect");
    assert_eq!(spec.name, "lfm3");
    assert!(spec.zero_tail_partial_rope);
    let names = &spec.names;
    let got = [
        listing(&names.q_norm_candidates, 2)[0].clone(),
        listing(&names.k_norm_candidates, 2)[0].clone(),
        name(&names.wo, 2),
        name(&names.attn_gate, 2),
        listing(&names.post_attn_norm_candidates, 2)[0].clone(),
        listing(&names.post_ffn_norm_candidates, 2)[0].clone(),
        names.output_norm.clone(),
    ];
    let want = [
        "model.layers.2.self_attn.q_norm.weight",
        "model.layers.2.self_attn.k_norm.weight",
        "model.layers.2.self_attn.o_proj.weight",
        "model.layers.2.self_attn.gate_proj.weight",
        "model.layers.2.post_operator_norm.weight",
        "model.layers.2.post_ffn_norm.weight",
        "model.embedding_norm.weight",
    ];
    assert_eq!(got, want);
    let mut lfm2 = cfg("lfm2", &[]);
    let lfm2 = detect_arch(&mut lfm2).expect("lfm2");
    assert_eq!(lfm2.name, "lfm2");
}

#[test]
fn detect_lfm2_moe_names() {
    // The MoE gate rejects most routed configs; lfm2_moe is one of the ones
    // that gets through, and it must not fall through to plain lfm2.
    for (model_type, architectures) in [
        ("lfm2_moe", vec![]),
        ("lfm2", vec!["Lfm2MoeForCausalLM"]),
        ("lfm2moe", vec![]),
    ] {
        let mut config = cfg(model_type, &architectures);
        config.num_experts = 32;
        config.num_experts_per_tok = 4;
        let spec = detect_arch(&mut config).expect("detect lfm2_moe");
        assert_eq!(spec.name, "lfm2_moe", "{model_type} {architectures:?}");
        assert_eq!(
            spec.moe_router_score,
            mantle_model::RouterScoreKind::ExactSigmoid
        );
        assert_eq!(spec.moe_activation, mantle_model::MoEActivationKind::Silu);
        assert_eq!(
            spec.moe_expert_layout,
            mantle_model::MoEExpertLayout::Separate
        );
        assert_eq!(spec.moe_router_norm_eps, 1e-6);
        assert!(spec.names.moe_shared_up.is_none(), "no shared experts");
    }

    let mut config = cfg("lfm2_moe", &[]);
    let spec = detect_arch(&mut config).expect("detect");
    let names = &spec.names;
    let expert = |function: &Option<mantle_model::ExpertFn>| {
        function.as_ref().expect("expert function")(2, 5)
    };
    let got = [
        name(&names.moe_router, 2),
        name(&names.moe_expert_bias, 2),
        expert(&names.moe_expert_gate),
        expert(&names.moe_expert_up),
        expert(&names.moe_expert_down),
        name(&names.ffn_gate, 2),
        name(&names.ffn_up, 2),
        name(&names.ffn_down, 2),
        name(&names.short_conv_kernel, 2),
        listing(&names.q_norm_candidates, 2)[0].clone(),
        names.output_norm.clone(),
    ];
    let want = [
        "model.layers.2.feed_forward.gate.weight",
        "model.layers.2.feed_forward.expert_bias",
        "model.layers.2.feed_forward.experts.5.w1.weight",
        "model.layers.2.feed_forward.experts.5.w3.weight",
        "model.layers.2.feed_forward.experts.5.w2.weight",
        "model.layers.2.feed_forward.w1.weight",
        "model.layers.2.feed_forward.w3.weight",
        "model.layers.2.feed_forward.w2.weight",
        "model.layers.2.conv.conv.weight",
        "model.layers.2.self_attn.q_layernorm.weight",
        "model.embedding_norm.weight",
    ];
    assert_eq!(got, want);
}

#[test]
fn layer_zero_tail_rope() {
    let raw = br#"{
        "model_type": "lfm3", "hidden_size": 2048, "num_attention_heads": 16, "head_dim": 128,
        "rope_parameters": {
            "full_attention": {"partial_rotary_factor": 0.5, "rope_theta": 1000000.0, "rope_type": "default"},
            "sliding_attention": {"rope_theta": 10000, "rope_type": "default"}
        }
    }"#;
    let cfg = load_hf_config_bytes(raw).expect("load");
    let (full, scale) = layer_zero_tail_rope_for_config(&cfg, "full_attention", 128).expect("full");
    assert_eq!(scale, 1.0);
    let (sliding, _) =
        layer_zero_tail_rope_for_config(&cfg, "sliding_attention", 128).expect("sliding");
    assert_eq!(full.len(), 64);
    assert_eq!(sliding.len(), 64);
    for i in 0..64 {
        let want_full = if i < 32 {
            1.0 / gomath::pow(1e6, (2.0 * i as f64) / 128.0)
        } else {
            0.0
        };
        let want_sliding = 1.0 / gomath::pow(1e4, (2.0 * i as f64) / 128.0);
        assert!(
            (full[i] - want_full).abs() <= 1e-12,
            "full[{i}]={} want {want_full}",
            full[i]
        );
        assert!(
            (sliding[i] - want_sliding).abs() <= 1e-12,
            "sliding[{i}]={} want {want_sliding}",
            sliding[i]
        );
    }
}

#[test]
fn detect_lfm3_omni() {
    let raw = br#"{
        "model_type": "lfm3_omni",
        "architectures": ["Lfm3OmniForConditionalGeneration"],
        "image_token_id": 125030, "video_token_id": 125029,
        "audio_token_id": 125031, "audio_start_token_id": 125012, "audio_out_token_id": 125032,
        "text_config": {"hidden_size": 2048, "num_hidden_layers": 24, "vocab_size": 128000,
            "bos_token_id": 124894, "eos_token_id": 124900, "pad_token_id": 124893},
        "audio_encoder_config": {
            "model_type": "lfm3_omni_encoder", "conv_channels": 256, "hidden_size": 768,
            "num_mel_bins": 128, "sliding_window": 32,
            "text_config": {"model_type": "lfm2", "hidden_size": 768, "intermediate_size": 2560,
                "block_auto_adjust_ff_dim": true, "block_ffn_dim_multiplier": 1.0, "block_multiple_of": 256,
                "num_hidden_layers": 17, "num_attention_heads": 8, "num_key_value_heads": 4,
                "conv_L_cache": 3, "conv_bias": false, "norm_eps": 1e-5,
                "layer_types": ["conv", "conv", "full_attention"],
                "rope_parameters": {"rope_type": "default", "rope_theta": 1000000.0}}
        }
    }"#;
    let mut config = load_hf_config_bytes(raw).expect("load");
    let spec = detect_arch(&mut config).expect("detect");
    assert_eq!(spec.name, "lfm3_omni");
    assert_eq!(
        spec.names.embedding,
        "model.language_model.embed_tokens.weight"
    );
    assert_eq!(
        name(&spec.names.wo, 2),
        "model.language_model.layers.2.self_attn.o_proj.weight"
    );
    assert!(spec.zero_tail_partial_rope);
    assert_eq!(config.audio_token_id, 125031);
    assert_eq!(config.audio_out_token_id, 125032);
    assert_eq!(config.audio_start_token_id, 125012);
    assert_eq!(config.vision_start_token_id, 125009);
    assert_eq!(config.vision_end_token_id, 125010);
    let audio = config.audio_encoder_config.as_ref().expect("audio encoder");
    assert_eq!(audio.hidden_size, 768);
    assert_eq!(audio.conv_channels, 256);
    assert_eq!(audio.num_mel_bins, 128);
    assert_eq!(audio.sliding_window, 32);
    let tower = audio.text_config.as_ref().expect("audio text config");
    assert_eq!(tower.num_hidden_layers, 17);
    assert_eq!(tower.num_attention_heads, 8);
    assert_eq!(tower.num_key_value_heads, 4);
    assert_eq!(tower.conv_l_cache, 3);
    assert!(!tower.conv_bias);
    assert_eq!(config.hidden_size, 2048);
    assert_eq!(config.num_hidden_layers, 24);
    assert_eq!(config.vocab_size, 128000);

    let mut plain = cfg("lfm3", &["Lfm3ForCausalLM"]);
    assert_eq!(detect_arch(&mut plain).expect("lfm3").name, "lfm3");
    let mut vl = cfg("lfm3_vl", &["Lfm3VlForConditionalGeneration"]);
    assert_eq!(detect_arch(&mut vl).expect("lfm3_vl").name, "lfm3_vl");
}

#[test]
fn rope_scaling_linear() {
    let config = HFConfig {
        max_position_embeddings: 4096,
        rope_scaling: Some(RopeScalingConfig {
            type_field: "linear".to_string(),
            factor: 2.0,
            ..RopeScalingConfig::default()
        }),
        ..HFConfig::default()
    };
    let scaling = rope_scaling_for_config(&config).expect("rope scaling");
    assert_eq!(scaling.type_field, "linear");

    let mut inv = vec![1.0, 0.5, 0.25];
    let attention = apply_rope_scaling(&mut inv, 10_000.0, 4096, Some(&scaling));
    assert!((attention - 1.0).abs() <= 1e-9);
    let want = [0.5, 0.25, 0.125];
    for (index, value) in inv.iter().enumerate() {
        assert!(
            (*value - want[index]).abs() <= 1e-9,
            "inv[{index}]={value} want {}",
            want[index]
        );
    }
}

#[test]
fn rope_scaling_llama3_band() {
    let scaling = RopeScaling {
        type_field: "llama3".to_string(),
        factor: 4.0,
        orig_max_ctx: 8192,
        low_factor: 1.0,
        high_factor: 4.0,
        ..RopeScaling::default()
    };
    let long = 2.0 * gomath::PI / 9000.0;
    let short = 2.0 * gomath::PI / 1024.0;
    let mut inv = vec![long, short];
    apply_rope_scaling(&mut inv, 10_000.0, 131_072, Some(&scaling));
    assert!(inv[0] < long, "long wavelength not scaled down");
    assert!((inv[1] - short).abs() <= 1e-9, "short wavelength changed");
}

#[test]
fn rope_scaling_yarn_attention_factor() {
    let scaling = RopeScaling {
        type_field: "yarn".to_string(),
        factor: 16.0,
        orig_max_ctx: 8192,
        beta_fast: 32.0,
        beta_slow: 1.0,
        ..RopeScaling::default()
    };
    let original = [1.0, 0.5, 0.25, 0.125];
    let mut inv = original.to_vec();
    let attention = apply_rope_scaling(&mut inv, 10_000.0, 131_072, Some(&scaling));
    let want = 1.0 + 0.1 * gomath::log(scaling.factor);
    assert!(
        (attention - want).abs() <= 1e-9,
        "attention_factor={attention} want {want}"
    );
    let changed = inv
        .iter()
        .zip(original.iter())
        .any(|(left, right)| (*left - *right).abs() > 1e-12);
    assert!(changed, "yarn scaling changed no frequency");
}

#[test]
fn rotary_dim_for_config_partial_factor() {
    let config = HFConfig {
        head_dim: 256,
        rope_parameters: Some(RopeParams {
            partial_rotary_factor: 0.25,
            ..RopeParams::default()
        }),
        ..HFConfig::default()
    };
    assert_eq!(rotary_dim_for_config(&config), 64);
}

#[test]
fn layer_rope_proportional_uses_full_head_dim_exponent() {
    let mut by_type = BTreeMap::new();
    by_type.insert(
        "full_attention".to_string(),
        RopeParams {
            rope_type: "proportional".to_string(),
            rope_theta: 1_000_000.0,
            partial_rotary_factor: 0.25,
            ..RopeParams::default()
        },
    );
    let config = HFConfig {
        max_position_embeddings: 131_072,
        rope_parameters_by_type: Some(by_type),
        ..HFConfig::default()
    };

    let (inv_freq, attn_scale) =
        layer_rope_for_config(&config, "full_attention", 512).expect("layer rope");
    assert_eq!(attn_scale, 1.0);
    assert_eq!(inv_freq.len(), 256);
    assert_eq!(inv_freq[0], 1.0);

    let want_first_tail = 1.0 / gomath::pow(1_000_000.0, 2.0 / 512.0);
    assert!(
        (inv_freq[1] - want_first_tail).abs() <= 1e-12,
        "inv_freq[1]={}",
        inv_freq[1]
    );
    assert!(
        (inv_freq[63] - 1.0 / gomath::pow(1_000_000.0, 126.0 / 512.0)).abs() <= 1e-12,
        "inv_freq[63]={}",
        inv_freq[63]
    );
    for (index, value) in inv_freq.iter().enumerate().skip(64) {
        assert_eq!(*value, 0.0, "expected zero tail at {index}");
    }
}

#[test]
fn rope_tables_update_recomputes_in_place() {
    let inv = vec![1.0, 0.5];
    let mut tables = mantle_model::precompute_rope_tables(&inv, 4, 1.0);
    assert_eq!(tables.max_context, 4);
    let first = tables.row(1).expect("row 1").0.to_vec();
    tables.update(&[2.0, 0.25], 0.5);
    assert_eq!(tables.max_context, 4);
    let (cos, sin) = mantle_model::rope_table_row(&[2.0, 0.25], 1, 0.5);
    assert_eq!(tables.row(1).expect("row 1").0, cos.as_slice());
    assert_eq!(tables.row(1).expect("row 1").1, sin.as_slice());
    assert_ne!(first, cos);
}
