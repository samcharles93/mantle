use std::collections::BTreeMap;
use std::f64::consts::PI;

use mantle_model::{
    HFConfig, ModelError, RopeParams, RopeScaling, RopeScalingConfig, apply_rope_scaling,
    layer_rope_for_config, layer_zero_tail_rope_for_config, llama4_query_scale_for_config,
    load_hf_config_bytes, rope_scaling_for_config, rotary_dim_for_config,
};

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
            1.0 / 1e6_f64.powf((2.0 * i as f64) / 128.0)
        } else {
            0.0
        };
        let want_sliding = 1.0 / 1e4_f64.powf((2.0 * i as f64) / 128.0);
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
    let scaling = rope_scaling_for_config(&config)
        .expect("supported type")
        .expect("rope scaling");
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
    let long = 2.0 * PI / 9000.0;
    let short = 2.0 * PI / 1024.0;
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
    let want = 1.0 + 0.1 * scaling.factor.ln();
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

    let want_first_tail = 1.0 / 1_000_000_f64.powf(2.0 / 512.0);
    assert!(
        (inv_freq[1] - want_first_tail).abs() <= 1e-12,
        "inv_freq[1]={}",
        inv_freq[1]
    );
    assert!(
        (inv_freq[63] - 1.0 / 1_000_000_f64.powf(126.0 / 512.0)).abs() <= 1e-12,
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

fn default_inv_freq(base: f64, dim: usize) -> Vec<f64> {
    (0..dim / 2)
        .map(|i| 1.0 / base.powf((2 * i) as f64 / dim as f64))
        .collect()
}

/// Gemma 3 4B's legacy shape: `rope_scaling` beside `rope_local_base_freq`.
const GEMMA3_LEGACY: &[u8] = br#"{
    "model_type": "gemma3",
    "architectures": ["Gemma3ForConditionalGeneration"],
    "text_config": {
        "model_type": "gemma3_text", "hidden_size": 2560, "num_attention_heads": 8,
        "head_dim": 256, "max_position_embeddings": 131072,
        "rope_theta": 1000000.0, "rope_local_base_freq": 10000.0,
        "rope_scaling": {"factor": 8.0, "rope_type": "linear"}
    }
}"#;

#[test]
fn gemma3_rope_scaling_applies_to_global_layers_only() {
    let cfg = load_hf_config_bytes(GEMMA3_LEGACY).expect("load");
    let (full, full_scale) = layer_rope_for_config(&cfg, "full_attention", 256).expect("full");
    let (sliding, sliding_scale) =
        layer_rope_for_config(&cfg, "sliding_attention", 256).expect("sliding");
    let want_full: Vec<f64> = default_inv_freq(1e6, 256).iter().map(|f| f / 8.0).collect();
    assert_eq!(full, want_full, "global layers rotate at 1e6 / 8");
    assert_eq!(
        sliding,
        default_inv_freq(1e4, 256),
        "sliding layers rotate at 1e4, unscaled"
    );
    // The discriminating case: the old behaviour scaled the local base too.
    let scaled_local: Vec<f64> = default_inv_freq(1e4, 256).iter().map(|f| f / 8.0).collect();
    assert_ne!(sliding, scaled_local);
    assert_eq!((full_scale, sliding_scale), (1.0, 1.0));
}

#[test]
fn gemma3_nested_profiles_without_top_level_theta() {
    let raw = br#"{
        "model_type": "gemma3_text", "hidden_size": 640, "num_attention_heads": 4, "head_dim": 256,
        "rope_parameters": {
            "full_attention": {"rope_theta": 1000000.0, "rope_type": "default"},
            "sliding_attention": {"rope_theta": 10000.0, "rope_type": "default"}
        }
    }"#;
    let cfg = load_hf_config_bytes(raw).expect("load");
    let (full, _) = layer_rope_for_config(&cfg, "full_attention", 256).expect("full");
    assert_eq!(full, default_inv_freq(1e6, 256));
    assert_eq!(rope_scaling_for_config(&cfg), Ok(None));
}

#[test]
fn unimplemented_rope_types_fail_by_name() {
    for name in ["dynamic", "longrope", "su", "ntk"] {
        let legacy = format!(
            r#"{{"model_type": "llama", "rope_scaling": {{"rope_type": "{name}", "factor": 4.0}}}}"#
        );
        let cfg = load_hf_config_bytes(legacy.as_bytes()).expect("load");
        let err = rope_scaling_for_config(&cfg).expect_err("legacy must fail");
        assert_eq!(err, ModelError::UnsupportedRopeType(name.to_string()));
        assert!(err.to_string().contains(name), "{err}");

        let flat = format!(
            r#"{{"model_type": "llama", "rope_parameters": {{"type": "{name}", "factor": 4.0, "rope_theta": 1e6}}}}"#
        );
        let cfg = load_hf_config_bytes(flat.as_bytes()).expect("load");
        assert_eq!(
            rope_scaling_for_config(&cfg),
            Err(ModelError::UnsupportedRopeType(name.to_string()))
        );

        let by_type = format!(
            r#"{{"model_type": "gemma4", "rope_parameters": {{
                "full_attention": {{"rope_type": "{name}", "factor": 4.0, "rope_theta": 1e6}}}}}}"#
        );
        let cfg = load_hf_config_bytes(by_type.as_bytes()).expect("load");
        assert_eq!(
            layer_rope_for_config(&cfg, "full_attention", 128),
            Err(ModelError::UnsupportedRopeType(name.to_string()))
        );
    }
}

#[test]
fn default_rope_ignores_a_stray_factor() {
    // HF's default rope never reads `factor`, so a config that carries one
    // still rotates unscaled.
    let legacy =
        br#"{"model_type": "llama", "rope_scaling": {"rope_type": "default", "factor": 8.0}}"#;
    let cfg = load_hf_config_bytes(legacy).expect("load");
    assert_eq!(rope_scaling_for_config(&cfg), Ok(None));

    let untyped = br#"{"model_type": "llama", "rope_scaling": {"type": "", "factor": 8.0}}"#;
    let cfg = load_hf_config_bytes(untyped).expect("load");
    assert_eq!(rope_scaling_for_config(&cfg), Ok(None));

    let nested = br#"{
        "model_type": "gemma4", "hidden_size": 128, "num_attention_heads": 2, "head_dim": 64,
        "rope_parameters": {
            "full_attention": {"rope_type": "default", "factor": 8.0, "rope_theta": 1e6}
        }
    }"#;
    let cfg = load_hf_config_bytes(nested).expect("load");
    let (inv, _) = layer_rope_for_config(&cfg, "full_attention", 64).expect("layer");
    let unscaled = default_inv_freq(1e6, 64);
    assert_eq!(inv, unscaled, "a default profile must not scale");
}

#[test]
fn proportional_rope_divides_by_factor() {
    let profile = |factor: f64| RopeParams {
        rope_type: "proportional".to_string(),
        rope_theta: 1e6,
        partial_rotary_factor: 0.25,
        factor,
        ..RopeParams::default()
    };
    let cfg_for = |factor: f64| HFConfig {
        rope_parameters_by_type: Some(BTreeMap::from([(
            "full_attention".to_string(),
            profile(factor),
        )])),
        ..HFConfig::default()
    };
    let (unscaled, _) = layer_rope_for_config(&cfg_for(0.0), "full_attention", 512).expect("1");
    let (scaled, _) = layer_rope_for_config(&cfg_for(4.0), "full_attention", 512).expect("4");
    let want: Vec<f64> = unscaled.iter().map(|f| f / 4.0).collect();
    assert_eq!(scaled, want);
    assert_ne!(scaled, unscaled);
}

#[test]
fn llama4_scaling_beta_is_read_from_both_profiles() {
    let with_beta = |beta: f64| {
        format!(
            r#"{{"model_type": "mistral3", "text_config": {{"rope_parameters": {{
                "rope_type": "yarn", "factor": 16.0, "rope_theta": 1e6,
                "original_max_position_embeddings": 16384, "llama_4_scaling_beta": {beta}}}}}}}"#
        )
    };
    let cfg = load_hf_config_bytes(with_beta(0.1).as_bytes()).expect("load");
    let scale = llama4_query_scale_for_config(&cfg, "full_attention").expect("beta is set");
    assert_eq!(scale.beta, 0.1);
    assert_eq!(scale.original_max, 16384);
    assert_eq!(scale.at(16383), 1.0);
    assert_eq!(scale.at(16384), (1.0 + 0.1 * 2.0f64.ln()) as f32);
    assert_eq!(
        rope_scaling_for_config(&cfg)
            .expect("supported type")
            .expect("yarn")
            .type_field,
        "yarn"
    );

    let cfg = load_hf_config_bytes(with_beta(0.0).as_bytes()).expect("load");
    assert!(llama4_query_scale_for_config(&cfg, "full_attention").is_none());
    let scaling = rope_scaling_for_config(&cfg).expect("beta 0 loads");
    assert_eq!(scaling.expect("yarn").type_field, "yarn");

    let legacy = br#"{"model_type": "llama", "rope_scaling": {"rope_type": "yarn", "factor": 4.0, "original_max_position_embeddings": 16384, "llama_4_scaling_beta": 0.1}}"#;
    let cfg = load_hf_config_bytes(legacy).expect("load");
    let scale = llama4_query_scale_for_config(&cfg, "full_attention").expect("legacy beta");
    assert_eq!(scale.beta, 0.1);
    assert_eq!(scale.original_max, 16384);
    assert_eq!(scale.at(16384), (1.0 + 0.1 * 2.0f64.ln()) as f32);
}
