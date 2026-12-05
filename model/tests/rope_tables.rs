use std::collections::BTreeMap;
use std::f64::consts::PI;

use mantle_model::{
    HFConfig, RopeParams, RopeScaling, RopeScalingConfig, apply_rope_scaling,
    layer_rope_for_config, layer_zero_tail_rope_for_config, load_hf_config_bytes,
    rope_scaling_for_config, rotary_dim_for_config,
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
