//! Oracle parity and discrimination gates for Muse Glimmer 1.5 (`muse_glimmer`).

use std::path::PathBuf;

use mantle_engine::forward::{ForwardConfig, Model as DenseModel};
use mantle_engine::loader::{LoadOptions, load_model, weight_from_mat};
use mantle_engine::model::Mat;
use mantle_engine::runtime::{HeadInput, Instance, Weight};
use mantle_ops::norm::rms_norm;
use mcf::{AqForm, DType, aq_dtype, aq_payload_layout_for, decode_aq_row, encode_aq_tensor};
use serde::Deserialize;

#[derive(Deserialize)]
struct TinyOracle {
    prompt: Vec<i32>,
    logits: Vec<Vec<f32>>,
    greedy_tokens: Vec<i32>,
}

fn oracle_dir() -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .parent()
        .expect("repo root")
        .join("oracle")
        .join("muse_glimmer")
}

fn load_oracle() -> (PathBuf, TinyOracle) {
    let dir = oracle_dir();
    let json = std::fs::read_to_string(dir.join("tiny.json")).expect("read tiny.json");
    let oracle: TinyOracle = serde_json::from_str(&json).expect("parse tiny.json");
    (dir.join("tiny.mcf"), oracle)
}

fn argmax(xs: &[f32]) -> i32 {
    xs.iter()
        .enumerate()
        .max_by(|(_, a), (_, b)| a.total_cmp(b))
        .map(|(i, _)| i as i32)
        .unwrap_or(0)
}

fn max_logit_err(got: &[Vec<f32>], want: &[Vec<f32>]) -> f32 {
    got.iter()
        .zip(want.iter())
        .flat_map(|(a, b)| a.iter().zip(b.iter()).map(|(x, y)| (x - y).abs()))
        .fold(0.0f32, f32::max)
}

fn run_forward_all(mut model: DenseModel, prompt: &[i32]) -> Vec<Vec<f32>> {
    model
        .forward_block(prompt)
        .expect("prefill path enabled")
        .expect("forward_block")
}

fn run_decode_one_by_one(mut model: DenseModel, prompt: &[i32]) -> Vec<Vec<f32>> {
    prompt
        .iter()
        .map(|&tok| model.forward_token(tok).expect("forward_token"))
        .collect()
}

#[test]
fn tiny_glimmer_decode_and_prefill_match_hf_oracle_with_discrimination() {
    let (mcf_path, oracle) = load_oracle();
    let opts = LoadOptions::default();

    // 1) Single-token decode
    let inst_dec = load_model(&mcf_path, 64, &opts).expect("load tiny");
    let cfg_dec = ForwardConfig {
        prefill_enabled: false,
        ..ForwardConfig::from_instance(&inst_dec)
    };
    let dec_logits = run_decode_one_by_one(
        DenseModel::with_config(inst_dec, cfg_dec).expect("model"),
        &oracle.prompt,
    );
    let dec_err = max_logit_err(&dec_logits, &oracle.logits);
    let dec_tokens: Vec<i32> = dec_logits.iter().map(|v| argmax(v)).collect();
    assert_eq!(dec_tokens, oracle.greedy_tokens, "decode greedy mismatch");
    assert!(dec_err < 1e-4, "decode max_err={dec_err} >= 1e-4");

    // 2) Batched prefill
    let inst_pre = load_model(&mcf_path, 64, &opts).expect("load tiny");
    let pre_logits = run_forward_all(DenseModel::new(inst_pre).expect("model"), &oracle.prompt);
    let pre_err = max_logit_err(&pre_logits, &oracle.logits);
    let pre_vs_dec = max_logit_err(&pre_logits, &dec_logits);
    let pre_tokens: Vec<i32> = pre_logits.iter().map(|v| argmax(v)).collect();
    assert_eq!(pre_tokens, oracle.greedy_tokens, "prefill greedy mismatch");
    assert!(pre_err < 1e-4, "prefill max_err={pre_err} >= 1e-4");
    assert!(
        pre_vs_dec < 1e-4,
        "prefill vs decode max_err={pre_vs_dec} >= 1e-4"
    );

    // 3) Discrimination checks: each Glimmer-specific mechanism must visibly move logits.
    let assert_discriminates = |label: &str, mutate: &dyn Fn(&mut Instance, &mut ForwardConfig)| {
        let mut inst = load_model(&mcf_path, 64, &opts).expect("load tiny");
        let mut cfg = ForwardConfig::from_instance(&inst);
        mutate(&mut inst, &mut cfg);
        let bad_logits = run_forward_all(
            DenseModel::with_config(inst, cfg).expect("model"),
            &oracle.prompt,
        );
        let bad_err = max_logit_err(&bad_logits, &oracle.logits);
        eprintln!("muse_glimmer {label}: pass_err={pre_err:.3e}, wrong_err={bad_err:.3e}");
        assert!(
            bad_err > 1e-2,
            "{label} did not discriminate: bad_err={bad_err} vs pass_err={pre_err}"
        );
    };

    assert_discriminates("drop_embed_norm", &|inst, _| {
        inst.embedding_norm = None;
    });
    assert_discriminates("qk_scale_factor_1.0", &|inst, _| {
        for layer in &mut inst.layers {
            if let Some(q_norm) = &mut layer.attn_q_norm {
                q_norm.values.fill(1.0);
            }
        }
    });
    assert_discriminates("rope_on_nope_layer", &|inst, _| {
        inst.layers[3].no_rope = false;
    });
    assert_discriminates("drop_output_multiplier", &|_, cfg| {
        cfg.lm_head_multiplier = 1.0;
    });
    assert_discriminates("one_center_output_norm", &|inst, _| {
        if let HeadInput::Norm(norm) = &mut inst.head_input {
            for v in &mut norm.values {
                *v += 1.0;
            }
        }
    });

    // 4) Discriminate post_norm_eps (1e-8 vs 1e-5) directly on a small-magnitude residual.
    let small_x = vec![1e-3f32; 64];
    let w = vec![1.0f32; 64];
    let mut out_1e8 = vec![0.0f32; 64];
    let mut out_1e5 = vec![0.0f32; 64];
    rms_norm(&mut out_1e8, &small_x, &w, 1e-8);
    rms_norm(&mut out_1e5, &small_x, &w, 1e-5);
    let eps_gap = (out_1e8[0] - out_1e5[0]).abs();
    assert!(eps_gap > 0.5, "post_norm_eps gap too small: {eps_gap}");
}

fn mat_to_f32_vec(mat: &Mat) -> Vec<f32> {
    assert_eq!(mat.dtype, DType::F32);
    mat.raw()
        .as_chunks::<4>()
        .0
        .iter()
        .map(|&b| f32::from_le_bytes(b))
        .collect()
}

fn encode_weight_as_aq4(weight: &Weight, opts: &LoadOptions) -> (Weight, Weight) {
    let mat = weight.mat();
    let f32_vals = mat_to_f32_vec(mat);
    let aq_dt = aq_dtype(AqForm::Offset);
    let payload = encode_aq_tensor(&f32_vals, mat.rows, mat.cols, aq_dt).expect("encode aq4");
    let aq_layout =
        aq_payload_layout_for(&[mat.rows as u64, mat.cols as u64], aq_dt).expect("layout");

    // Reference f32 matrix decoded from the exact aq4 payload.
    let mut ref_f32 = vec![0.0f32; mat.rows * mat.cols];
    for r in 0..mat.rows {
        decode_aq_row(
            &payload,
            &aq_layout,
            r,
            &mut ref_f32[r * mat.cols..(r + 1) * mat.cols],
        )
        .expect("decode aq row");
    }
    let ref_bytes: Vec<u8> = ref_f32.iter().flat_map(|v| v.to_le_bytes()).collect();
    let ref_mat = Mat::from_owned(mat.rows, mat.cols, DType::F32, ref_bytes).expect("ref mat");
    let ref_weight = weight_from_mat(weight.name(), ref_mat, false, opts).expect("ref weight");

    let aq_mat = Mat::from_owned_raw(mat.rows, mat.cols, aq_dt, payload).expect("aq mat");
    let aq_weight = weight_from_mat(weight.name(), aq_mat, false, opts).expect("aq weight");
    (aq_weight, ref_weight)
}

#[test]
fn tiny_glimmer_aq4_256_matches_dequantized_f32_reference() {
    let (mcf_path, oracle) = load_oracle();
    let opts = LoadOptions::default();

    let mut inst_aq = load_model(&mcf_path, 64, &opts).expect("load aq");
    let mut inst_ref = load_model(&mcf_path, 64, &opts).expect("load ref");

    let (emb_aq, emb_ref) = encode_weight_as_aq4(&inst_aq.embeddings, &opts);
    inst_aq.embeddings = emb_aq;
    inst_ref.embeddings = emb_ref;

    let (out_aq, out_ref) = encode_weight_as_aq4(&inst_aq.output, &opts);
    inst_aq.output = out_aq;
    inst_ref.output = out_ref;

    for (la, lr) in inst_aq.layers.iter_mut().zip(inst_ref.layers.iter_mut()) {
        for (wa, wr) in [
            (&mut la.wq, &mut lr.wq),
            (&mut la.wk, &mut lr.wk),
            (&mut la.wv, &mut lr.wv),
            (&mut la.wo, &mut lr.wo),
            (&mut la.attn_gate, &mut lr.attn_gate),
            (&mut la.ffn_gate, &mut lr.ffn_gate),
            (&mut la.ffn_up, &mut lr.ffn_up),
            (&mut la.ffn_down, &mut lr.ffn_down),
        ] {
            let (Some(a), Some(r)) = (wa.as_mut(), wr.as_mut()) else {
                continue;
            };
            let (aq_w, ref_w) = encode_weight_as_aq4(a, &opts);
            *a = aq_w;
            *r = ref_w;
        }
    }

    let aq_cfg = ForwardConfig {
        prefill_enabled: false,
        ..ForwardConfig::from_instance(&inst_aq)
    };
    let aq_dec = run_decode_one_by_one(
        DenseModel::with_config(inst_aq, aq_cfg).expect("aq dec"),
        &oracle.prompt,
    );
    let ref_dec =
        run_decode_one_by_one(DenseModel::new(inst_ref).expect("ref dec"), &oracle.prompt);
    let aq_tokens: Vec<i32> = aq_dec.iter().map(|v| argmax(v)).collect();
    let ref_tokens: Vec<i32> = ref_dec.iter().map(|v| argmax(v)).collect();
    assert_eq!(aq_tokens, ref_tokens, "aq4-256 decode greedy mismatch");
    let err = max_logit_err(&aq_dec, &ref_dec);
    eprintln!("muse_glimmer aq4-256 vs dequantized f32 max_err={err:.3e}");
    // `matvec_aq4` quantizes activations to int8 per 32-element block, so a
    // 4-layer stack differs from f32 activations by ~O(1e-2) while keeping
    // greedy parity.
    assert!(err < 2e-2, "aq4-256 max_err={err} >= 2e-2");
}
