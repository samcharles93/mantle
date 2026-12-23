#![cfg(feature = "full-parity")]

use std::path::{Path, PathBuf};

use mantle_engine::forward::Model;
use mantle_engine::loader::{LoadOptions, load_model};
use mantle_engine::multimodal::{MediaInput, expand_prompt};
use mantle_engine::vision::VisionTowerKind;
use serde::Deserialize;

#[derive(Deserialize)]
struct Real4BRef {
    prompt_tokens: Vec<i32>,
    position_ids_3d: Vec<Vec<usize>>,
    rope_delta: isize,
    grid_thw: Vec<[usize; 3]>,
    top_ids: Vec<i32>,
    top_logits: Vec<f32>,
    greedy: Vec<i32>,
    mrope_1d_top_diff: f32,
}

fn find_qwen35_4b_mcf() -> Option<PathBuf> {
    if let Ok(path) = std::env::var("MANTLE_QWEN35_4B_MCF") {
        let p = PathBuf::from(path);
        if p.exists() {
            return Some(p);
        }
    }
    for candidate in [
        "/work/models/mcf/Qwen3.5-4B.mcf",
        "/work/agent-scratch/vision-qwen35/Qwen3.5-4B.mcf",
    ] {
        let p = PathBuf::from(candidate);
        if p.exists() {
            return Some(p);
        }
    }
    None
}

fn cosine_sim(a: &[f32], b: &[f32]) -> f64 {
    let mut dot = 0.0f64;
    let mut na = 0.0f64;
    let mut nb = 0.0f64;
    for (&x, &y) in a.iter().zip(b) {
        let xf = f64::from(x);
        let yf = f64::from(y);
        dot += xf * yf;
        na += xf * xf;
        nb += yf * yf;
    }
    dot / (na.sqrt() * nb.sqrt())
}

fn argmax(logits: &[f32]) -> i32 {
    logits
        .iter()
        .enumerate()
        .max_by(|(_, a), (_, b)| a.total_cmp(b))
        .map(|(i, _)| i as i32)
        .expect("non-empty logits")
}

fn transpose_pos3d(rows: &[Vec<usize>]) -> Vec<[usize; 3]> {
    let len = rows[0].len();
    (0..len)
        .map(|i| [rows[0][i], rows[1][i], rows[2][i]])
        .collect()
}

#[test]
fn qwen35_4b_real_vision_and_multimodal_parity() {
    let Some(mcf_path) = find_qwen35_4b_mcf() else {
        eprintln!("skipping qwen35_4b_real_vision_and_multimodal_parity: Qwen3.5-4B.mcf not found");
        return;
    };
    let testdata = Path::new(env!("CARGO_MANIFEST_DIR")).join("../testdata/vision");
    let image_bytes =
        std::fs::read(testdata.join("lfm3vl_test_100x70.png")).expect("read test image");
    let feats_bytes =
        std::fs::read(testdata.join("qwen35_4b_100x70_feats.f32")).expect("read f32 feats");
    let want_feats: Vec<f32> = feats_bytes
        .chunks_exact(4)
        .map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]]))
        .collect();
    let ref_bytes =
        std::fs::read(testdata.join("qwen35_4b_reference.json")).expect("read reference json");
    let reference: Real4BRef = serde_json::from_slice(&ref_bytes).expect("parse reference json");

    let instance = load_model(&mcf_path, 0, &LoadOptions::default()).expect("load Qwen3.5-4B.mcf");
    assert!(instance.mrope.is_some());
    let tower = instance.vision.as_ref().expect("vision tower");
    assert_eq!(tower.config().kind, VisionTowerKind::Qwen35);

    let (pixels, grids) = mantle_ops::vision::process_images(
        std::slice::from_ref(&image_bytes),
        &tower.config().preprocess,
    )
    .expect("preprocess image");
    assert_eq!(grids, reference.grid_thw);
    let encoded = tower.encode(&pixels, &grids).expect("encode image");
    assert_eq!(encoded.len(), 1);
    let got_feats: Vec<f32> = encoded[0].iter().flat_map(|r| r.iter().copied()).collect();
    assert_eq!(got_feats.len(), want_feats.len());
    let vis_max_diff = got_feats
        .iter()
        .zip(&want_feats)
        .map(|(a, b)| (a - b).abs())
        .fold(0.0f32, f32::max);
    let vis_cos = cosine_sim(&got_feats, &want_feats);
    println!("Qwen3.5-4B vision feats: max_abs_diff={vis_max_diff:.5} cosine={vis_cos:.8}");
    assert!(
        vis_max_diff < 0.05,
        "BF16 vs f32 vision max diff {vis_max_diff:.5} >= 0.05"
    );
    assert!(vis_cos > 0.9999, "vision cosine {vis_cos:.8} <= 0.9999");

    // Build collapsed prompt matching gen_real_4b.py (single image placeholder inside vision markers).
    let vcfg = tower.config();
    let mut prompt = Vec::new();
    let mut in_img = false;
    for &tok in &reference.prompt_tokens {
        if tok == vcfg.image_token_id {
            if !in_img {
                prompt.push(tok);
                in_img = true;
            }
        } else {
            in_img = false;
            prompt.push(tok);
        }
    }
    let media = MediaInput {
        images: vec![image_bytes],
        ..Default::default()
    };
    let expanded =
        expand_prompt(&instance, &media, &prompt, &mut |_| Ok(vec![])).expect("expand 4B prompt");
    assert_eq!(expanded.tokens, reference.prompt_tokens);
    assert_eq!(expanded.rope_delta, reference.rope_delta);
    assert_eq!(
        expanded.positions_3d,
        Some(transpose_pos3d(&reference.position_ids_3d))
    );

    let mut model = Model::new(instance).expect("build 4B model");
    let prefill_logits = model
        .prefill_multimodal(&expanded)
        .expect("4B prefill_multimodal");
    let top_diff = reference
        .top_ids
        .iter()
        .zip(&reference.top_logits)
        .map(|(&id, &want)| (prefill_logits[id as usize] - want).abs())
        .fold(0.0f32, f32::max);
    let mut greedy = Vec::with_capacity(reference.greedy.len());
    let mut tok = argmax(&prefill_logits);
    greedy.push(tok);
    for _ in 1..reference.greedy.len() {
        let logits = model.forward_token(tok).expect("4B decode step");
        tok = argmax(&logits);
        greedy.push(tok);
    }

    model.reset();
    let plain_logits = model
        .prefill_embeds(&expanded.tokens, &expanded.embeds)
        .expect("4B 1d prefill");
    let plain_top_diff = reference
        .top_ids
        .iter()
        .zip(&reference.top_logits)
        .map(|(&id, &want)| (plain_logits[id as usize] - want).abs())
        .fold(0.0f32, f32::max);
    println!(
        "Qwen3.5-4B prefill top-10 max diff: mrope={top_diff:.5} 1d_control={plain_top_diff:.5} (hf_1d_ref={:.5})",
        reference.mrope_1d_top_diff
    );
    println!("Qwen3.5-4B greedy={greedy:?} want={:?}", reference.greedy);
    assert_eq!(greedy, reference.greedy);
    assert!(
        top_diff < plain_top_diff,
        "MRoPE top-10 diff {top_diff:.5} must beat 1D control {plain_top_diff:.5}"
    );
}

#[test]
fn qwen35_35b_a3b_vision_load_and_encode_smoke() {
    let path = Path::new("/work/models/mcf/Qwen3.5-35B-A3B.nq4-32-q8.mcf");
    if !path.exists() {
        eprintln!("skipping qwen35_35b_a3b_vision_load_and_encode_smoke: model not found");
        return;
    }
    let testdata = Path::new(env!("CARGO_MANIFEST_DIR")).join("../testdata/vision");
    let image_bytes =
        std::fs::read(testdata.join("lfm3vl_test_100x70.png")).expect("read test image");

    let instance = load_model(path, 0, &LoadOptions::default()).expect("load Qwen3.5-35B-A3B");
    let tower = instance.vision.as_ref().expect("35B vision tower");
    let cfg = tower.config();
    assert_eq!(cfg.kind, VisionTowerKind::Qwen35);
    assert_eq!(cfg.num_layers, 27);
    assert_eq!(cfg.head_dim, 72);
    assert_eq!(cfg.hidden_size, 1152);
    assert_eq!(cfg.text_hidden_size, 2048);

    let (pixels, grids) =
        mantle_ops::vision::process_images(std::slice::from_ref(&image_bytes), &cfg.preprocess)
            .expect("preprocess image");
    let encoded = tower.encode(&pixels, &grids).expect("encode 35B image");
    assert_eq!(encoded.len(), 1);
    assert_eq!(encoded[0].len(), 70);
    assert!(encoded[0].iter().all(|row| row.len() == 2048));
    assert!(
        encoded[0]
            .iter()
            .flat_map(|r| r.iter())
            .all(|v| v.is_finite()),
        "all 35B vision output values must be finite"
    );
    println!("Qwen3.5-35B-A3B vision smoke: [70, 2048] all finite");
}
