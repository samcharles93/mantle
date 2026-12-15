//! The `nemotron_labs_sigma` arch spec and its YaRN geometry.
//!
//! `_yarn_inv_freq` in `modeling_nemotron_labs_sigma.py` ignores the config's
//! nominal `factor` of 16 and uses `max_position_embeddings /
//! original_max_position_embeddings`. The expected inverse frequencies below
//! were printed from that function in the reference environment (torch 2.15,
//! fp32) for both shipped geometries, so a naive spec that took the explicit
//! factor would fail this test rather than pass silently.

use mantle_model::{
    detect_arch, layer_rope_for_config, load_hf_config_bytes, rope_scaling_for_config,
};

const CONFIG_4096: &str = r#"{
  "architectures": ["NemotronLabsSigmaModel"],
  "model_type": "nemotron_labs_sigma",
  "vocab_size": 131072,
  "hidden_size": 3072,
  "intermediate_size": 9216,
  "num_hidden_layers": 26,
  "num_attention_heads": 32,
  "num_key_value_heads": 8,
  "head_dim": 128,
  "hidden_act": "silu",
  "max_position_embeddings": 4096,
  "rms_norm_eps": 1e-05,
  "rope_theta": 1000000.0,
  "rope_parameters": {
    "rope_type": "yarn",
    "type": "yarn",
    "rope_theta": 1000000.0,
    "factor": 16.0,
    "original_max_position_embeddings": 16384,
    "beta_fast": 32.0,
    "beta_slow": 1.0,
    "mscale": 1.0,
    "mscale_all_dim": 1.0,
    "llama_4_scaling_beta": 0.1
  },
  "embed_dim": 16,
  "block_size": 32,
  "replaid_selfcond": true,
  "tie_word_embeddings": false
}"#;

const CONFIG_8192: &str = r#"{
  "architectures": ["NemotronLabsSigmaModel"],
  "model_type": "nemotron_labs_sigma",
  "vocab_size": 131072,
  "hidden_size": 3072,
  "intermediate_size": 9216,
  "num_hidden_layers": 26,
  "num_attention_heads": 32,
  "num_key_value_heads": 8,
  "head_dim": 128,
  "hidden_act": "silu",
  "max_position_embeddings": 8192,
  "rms_norm_eps": 1e-05,
  "rope_theta": 1000000.0,
  "rope_parameters": {
    "rope_type": "yarn",
    "type": "yarn",
    "rope_theta": 1000000.0,
    "factor": 16.0,
    "original_max_position_embeddings": 16384,
    "beta_fast": 32.0,
    "beta_slow": 1.0,
    "mscale": 1.0,
    "mscale_all_dim": 1.0,
    "llama_4_scaling_beta": 0.1
  },
  "embed_dim": 16,
  "block_size": 32,
  "replaid_selfcond": true,
  "tie_word_embeddings": false
}"#;

/// `_yarn_inv_freq` output for 4096 context (factor 0.25), fp32 as printed by
/// the reference. The generator is a monotonic sequence, so a moved index is
/// visible.
const INV_FREQ_4096: [f64; 64] = [
    1.0,
    0.8058422207832336,
    0.6493816375732422,
    0.5232991576194763,
    0.4216965138912201,
    0.33982083201408386,
    0.2738419771194458,
    0.22067339718341827,
    0.17782793939113617,
    0.14330126345157623,
    0.11547820270061493,
    0.09305720031261444,
    0.07498941570520401,
    0.0604296438395977,
    0.04869675263762474,
    0.03924189880490303,
    0.03162277862429619,
    0.025482967495918274,
    0.02053525112569332,
    0.016548171639442444,
    0.01333521492779255,
    0.012642445042729378,
    0.01171598769724369,
    0.010672703385353088,
    0.009592881426215172,
    0.008530041202902794,
    0.007518291007727385,
    0.006577861029654741,
    0.005719195120036602,
    0.004945995751768351,
    0.004257443826645613,
    0.0036498173139989376,
    0.0031176472548395395,
    0.002654538955539465,
    0.0022537363693118095,
    0.0019085026578977704,
    0.0016123689711093903,
    0.001359283342026174,
    0.0010953678283840418,
    0.0008826936827972531,
    0.0007113117608241737,
    0.0005732050631195307,
    0.00046191277215257287,
    0.0003722288238350302,
    0.0002999576972797513,
    0.0002417185460217297,
    0.0001947870186995715,
    0.0001569675951031968,
    0.00012649109703488648,
    0.00010193186608375981,
    8.214099943870679e-05,
    6.619268242502585e-05,
    5.334085653885268e-05,
    4.2984313040506095e-05,
    3.463857501628809e-05,
    2.791322549455799e-05,
    2.249365388706792e-05,
    1.8126334907719865e-05,
    1.4606965123675764e-05,
    1.1770908713515382e-05,
    9.485494956606999e-06,
    7.643811841262504e-06,
    6.159706117614405e-06,
    4.963751052855514e-06,
];

/// `_yarn_inv_freq` output for 8192 context (factor 0.5).
const INV_FREQ_8192: [f64; 64] = [
    1.0,
    0.8058422207832336,
    0.6493816375732422,
    0.5232991576194763,
    0.4216965138912201,
    0.33982083201408386,
    0.2738419771194458,
    0.22067339718341827,
    0.17782793939113617,
    0.14330126345157623,
    0.11547820270061493,
    0.09305720031261444,
    0.07498941570520401,
    0.0604296438395977,
    0.04869675263762474,
    0.03924189880490303,
    0.03162277862429619,
    0.025482967495918274,
    0.02053525112569332,
    0.016548171639442444,
    0.01333521492779255,
    0.011378200724720955,
    0.009678424336016178,
    0.008209772408008575,
    0.006946569308638573,
    0.005864402744919062,
    0.004940591286867857,
    0.004154438618570566,
    0.0034873143304139376,
    0.0029226336628198624,
    0.002445765770971775,
    0.0020438977517187595,
    0.0017058823723345995,
    0.0014220745069906116,
    0.0011841666419059038,
    0.0009850335773080587,
    0.0008185873157344759,
    0.000679641671013087,
    0.0005476839141920209,
    0.00044134684139862657,
    0.00035565588041208684,
    0.00028660253155976534,
    0.00023095638607628644,
    0.0001861144119175151,
    0.00014997884863987565,
    0.00012085927301086485,
    9.739350934978575e-05,
    7.84837975515984e-05,
    6.324554851744324e-05,
    5.096593304187991e-05,
    4.107049971935339e-05,
    3.3096341212512925e-05,
    2.667042826942634e-05,
    2.1492156520253047e-05,
    1.7319287508144043e-05,
    1.3956612747278996e-05,
    1.124682694353396e-05,
    9.063167453859933e-06,
    7.303482561837882e-06,
    5.885454356757691e-06,
    4.7427474783034995e-06,
    3.821905920631252e-06,
    3.0798530588072026e-06,
    2.481875526427757e-06,
];

fn sigma_config(json: &str) -> (mantle_model::HFConfig, mantle_model::ArchSpec) {
    let mut cfg = load_hf_config_bytes(json.as_bytes()).expect("config");
    let spec = detect_arch(&mut cfg).expect("detect");
    (cfg, spec)
}

fn check_inv_freq(json: &str, expected: &[f64; 64], factor: f64) {
    let (cfg, spec) = sigma_config(json);
    assert_eq!(spec.name, "nemotron_labs_sigma");
    assert_eq!(spec.names.embedding, "encoder.embed_tokens.weight");
    assert_eq!(spec.names.output_norm, "encoder.norm.weight");
    assert_eq!(
        (spec.names.attn_norm.as_ref().unwrap())(3),
        "encoder.layers.3.input_layernorm.weight"
    );
    assert_eq!(
        (spec.names.ffn_norm.as_ref().unwrap())(3),
        "encoder.layers.3.post_attention_layernorm.weight"
    );
    assert_eq!(
        (spec.names.wo.as_ref().unwrap())(0),
        "encoder.layers.0.self_attn.o_proj.weight"
    );
    let outputs = (spec.names.output_candidates.as_ref().unwrap())();
    assert_eq!(outputs[0], "ar_head.weight");
    assert_eq!(outputs[1], "diffusion_head.weight");

    let scaling = rope_scaling_for_config(&cfg)
        .expect("supported type")
        .expect("yarn scaling");
    assert!(
        (scaling.factor - factor).abs() < 1e-12,
        "{}",
        scaling.factor
    );
    assert_eq!(scaling.orig_max_ctx, 16384);

    let (inv_freq, attn_scale) = layer_rope_for_config(&cfg, "full_attention", 128).expect("rope");
    assert_eq!(inv_freq.len(), expected.len());
    assert!((attn_scale - 1.0).abs() < 1e-12, "{attn_scale}");
    for (index, (got, want)) in inv_freq.iter().zip(expected).enumerate() {
        let delta = (got - want).abs() / want.abs().max(f64::MIN_POSITIVE);
        assert!(
            delta < 1e-6,
            "index {index}: {got} vs {want} (relative {delta})"
        );
    }
}

#[test]
fn sigma_declares_the_llama4_query_scale() {
    let (cfg, _) = sigma_config(CONFIG_4096);
    let scale =
        mantle_model::llama4_query_scale_for_config(&cfg, "full_attention").expect("beta is set");
    assert_eq!(scale.beta, 0.1);
    assert_eq!(scale.original_max, 16384);
    // Identity below original_max, which covers both shipped contexts.
    assert_eq!(scale.at(0), 1.0);
    assert_eq!(scale.at(16383), 1.0);
    // One block past it: 1 + 0.1 * ln 2.
    assert_eq!(scale.at(16384), (1.0 + 0.1 * 2.0f64.ln()) as f32);
    assert!(scale.at(16384) > 1.0);
}

/// A config that carries the beta only in the legacy `rope_scaling` object is
/// scaled too: the field is read from both rope profiles.
#[test]
fn legacy_rope_scaling_carries_the_llama4_scale() {
    let legacy_only = r#"{
      "architectures": ["NemotronLabsSigmaModel"],
      "model_type": "nemotron_labs_sigma",
      "vocab_size": 64,
      "hidden_size": 64,
      "intermediate_size": 128,
      "num_hidden_layers": 2,
      "num_attention_heads": 4,
      "num_key_value_heads": 2,
      "head_dim": 16,
      "max_position_embeddings": 4096,
      "rope_scaling": {
        "rope_type": "yarn",
        "type": "yarn",
        "factor": 16.0,
        "original_max_position_embeddings": 16384,
        "beta_fast": 32.0,
        "beta_slow": 1.0,
        "mscale": 1.0,
        "mscale_all_dim": 1.0,
        "llama_4_scaling_beta": 0.1
      }
    }"#;
    let (cfg, _) = sigma_config(legacy_only);
    let scale = mantle_model::llama4_query_scale_for_config(&cfg, "full_attention")
        .expect("beta in rope_scaling is read");
    assert_eq!(scale.beta, 0.1);
    assert_eq!(scale.original_max, 16384);
    assert_eq!(scale.at(16384), (1.0 + 0.1 * 2.0f64.ln()) as f32);
    // The same beta in either spelling yields the same scale.
    let (full_cfg, _) = sigma_config(CONFIG_4096);
    assert_eq!(
        mantle_model::llama4_query_scale_for_config(&full_cfg, "full_attention"),
        Some(scale)
    );

    // No beta anywhere leaves the scale unset rather than defaulting it.
    let no_beta = legacy_only.replace(",\n        \"llama_4_scaling_beta\": 0.1", "");
    assert!(!no_beta.contains("llama_4_scaling_beta"));
    let (plain, _) = sigma_config(&no_beta);
    assert!(mantle_model::llama4_query_scale_for_config(&plain, "full_attention").is_none());
}

#[test]
fn distill_spec_geometry_uses_the_context_ratio() {
    check_inv_freq(CONFIG_4096, &INV_FREQ_4096, 0.25);
}

#[test]
fn instruct_geometry_uses_the_context_ratio() {
    check_inv_freq(CONFIG_8192, &INV_FREQ_8192, 0.5);
}
