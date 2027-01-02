//! MiniCPM-o 5.5 media tower and canvas MRoPE parity against the tiny
//! reference fixture in oracle/minicpmo/media_tiny.json.

use std::path::{Path, PathBuf};

use mantle_audio::{WhisperFeatureExtractor, decode_wav};
use mantle_engine::audio::{AudioTowerKind, audio_config_from_hf_config, load_audio_tower};
use mantle_engine::canvas::{CanvasImage, assign_canvas_positions};
use mantle_engine::loader::{LoadOptions, open_container};
use mantle_engine::multimodal::MiniCpmoSyntax;
use mantle_engine::vision::{VisionTowerKind, load_vision_tower, vision_config_from_hf_config};
use mantle_model::load_processor_config_bytes;
use mantle_ops::vision::{MiniCpmoPreprocessConfig, nearest_position_ids, process_minicpm_image};
use mcf::SectionType;
use serde_json::Value;

fn fixture_dir() -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR")).join("../oracle/minicpmo")
}

fn load_fixture() -> Value {
    let path = fixture_dir().join("media_tiny.json");
    let raw = std::fs::read(&path).unwrap_or_else(|e| panic!("{}: {e}", path.display()));
    serde_json::from_slice(&raw).expect("media_tiny.json")
}

fn f64_rows(value: &Value) -> Vec<Vec<f64>> {
    value
        .as_array()
        .expect("rows")
        .iter()
        .map(|row| {
            row.as_array()
                .expect("row")
                .iter()
                .map(|v| v.as_f64().expect("number"))
                .collect()
        })
        .collect()
}

fn f32_rows(value: &Value) -> Vec<Vec<f32>> {
    value
        .as_array()
        .expect("rows")
        .iter()
        .map(|row| {
            row.as_array()
                .expect("row")
                .iter()
                .map(|v| v.as_f64().expect("number") as f32)
                .collect()
        })
        .collect()
}

fn f32_triples(value: &Value) -> Vec<Vec<f32>> {
    value
        .as_array()
        .expect("rows")
        .iter()
        .map(|row| {
            row.as_array()
                .expect("row")
                .iter()
                .map(|v| v.as_f64().expect("number") as f32)
                .collect()
        })
        .collect()
}

fn max_diff_f32(got: &[f32], want: &[f32]) -> f32 {
    assert_eq!(got.len(), want.len(), "length mismatch");
    got.iter()
        .zip(want)
        .map(|(a, b)| (a - b).abs())
        .fold(0.0f32, f32::max)
}

fn flatten_f32(rows: &[Vec<f32>]) -> Vec<f32> {
    rows.iter().flatten().copied().collect()
}

fn pixel_config(cfg: &MiniCpmoPreprocessConfig, max_slice_nums: usize) -> MiniCpmoPreprocessConfig {
    let mut out = cfg.clone();
    out.max_slice_nums = max_slice_nums;
    out
}

#[test]
fn minicpmo_vision_preprocess_and_tower_match_the_reference() {
    let doc = load_fixture();
    let container = fixture_dir().join("media-model/media.mcf");
    let opened = open_container(&container).expect("open media container");
    let processor = opened
        .model
        .section_bytes(SectionType::PROCESSOR_CONFIG_JSON)
        .map(load_processor_config_bytes)
        .transpose()
        .expect("processor config")
        .flatten();
    let vision_cfg = vision_config_from_hf_config(&opened.config, processor.as_ref())
        .expect("vision config")
        .expect("vision tower configured");
    assert_eq!(vision_cfg.kind, VisionTowerKind::MiniCpmo);
    let pre = vision_cfg
        .minicpm_preprocess
        .as_ref()
        .expect("minicpm preprocess");
    let tower = load_vision_tower(&opened.model, &vision_cfg, &LoadOptions::default())
        .expect("load vision tower");
    let png = std::fs::read(fixture_dir().join("test_image.png")).expect("test image");

    for (case_name, max_slices) in [("unsliced", 1usize), ("sliced", 2usize)] {
        let case = &doc["vision"]["cases"][case_name];
        let cfg = pixel_config(pre, max_slices);
        let image = process_minicpm_image(&png, &cfg).expect("preprocess image");

        let want_tgt: Vec<[usize; 2]> = case["tgt_sizes"]
            .as_array()
            .expect("tgt_sizes")
            .iter()
            .map(|pair| {
                let a = pair.as_array().expect("pair");
                [
                    a[0].as_u64().expect("h") as usize,
                    a[1].as_u64().expect("w") as usize,
                ]
            })
            .collect();
        assert_eq!(image.tgt_sizes, want_tgt, "{case_name}: tgt_sizes");
        let want_grids: Vec<[usize; 3]> = case["grid_thw"]
            .as_array()
            .expect("grid_thw")
            .iter()
            .map(|triple| {
                let a = triple.as_array().expect("triple");
                [
                    a[0].as_u64().expect("t") as usize,
                    a[1].as_u64().expect("h") as usize,
                    a[2].as_u64().expect("w") as usize,
                ]
            })
            .collect();
        assert_eq!(image.grids, want_grids, "{case_name}: grid_thw");

        let want_rows = f32_triples(&case["patch_rows"]);
        assert_eq!(
            image.pixels.len(),
            flatten_f32(&want_rows).len(),
            "{case_name}: pixel count"
        );
        let pixel_diff = max_diff_f32(&image.pixels, &flatten_f32(&want_rows));
        println!("minicpmo vision {case_name}: pixel max diff {pixel_diff:.3e}");
        assert!(pixel_diff < 1e-6, "{case_name}: pixels {pixel_diff:.3e}");

        let want_pos: Vec<usize> = case["pos_ids"]
            .as_array()
            .expect("pos_ids")
            .iter()
            .map(|v| v.as_u64().expect("id") as usize)
            .collect();
        let side = 4usize; // tiny image_size 16 / patch 4
        let pos = nearest_position_ids(&image.tgt_sizes, side).expect("pos ids");
        assert_eq!(pos, want_pos, "{case_name}: nearest position ids");

        let rows = tower
            .encode(&image.pixels, &image.grids)
            .expect("encode vision");
        let want_outputs = case["resampler"]["outputs"].as_array().expect("outputs");
        assert_eq!(rows.len(), want_outputs.len(), "{case_name}: block count");
        let mut worst = 0.0f32;
        for (block, (got, want)) in rows.iter().zip(want_outputs).enumerate() {
            let want_rows = f32_rows(want);
            assert_eq!(
                got.len(),
                want_rows.len(),
                "{case_name} block {block}: rows"
            );
            let diff = max_diff_f32(&flatten_f32(got), &flatten_f32(&want_rows));
            worst = worst.max(diff);
        }
        println!("minicpmo vision {case_name}: tower output max diff {worst:.3e}");
        assert!(worst < 5e-5, "{case_name}: tower output {worst:.3e}");
    }
}

#[test]
fn minicpmo_audio_frontend_and_tower_match_the_reference() {
    let doc = load_fixture();
    let container = fixture_dir().join("media-model/media.mcf");
    let opened = open_container(&container).expect("open media container");
    let processor = opened
        .model
        .section_bytes(SectionType::PROCESSOR_CONFIG_JSON)
        .map(load_processor_config_bytes)
        .transpose()
        .expect("processor config")
        .flatten();
    let audio_cfg = audio_config_from_hf_config(&opened.config, processor.as_ref())
        .expect("audio config")
        .expect("audio tower configured");
    assert_eq!(audio_cfg.kind, AudioTowerKind::MiniCpmoWhisper);
    let whisper = audio_cfg.whisper.clone().expect("whisper config");
    let extractor = WhisperFeatureExtractor::new(whisper).expect("extractor");
    let wav = std::fs::read(fixture_dir().join("test_audio.wav")).expect("test audio");
    let (samples, rate) = decode_wav(&wav).expect("decode wav");
    assert_eq!(rate, 16000);
    let mel = extractor.log_mel(&samples).expect("log mel");
    let want_mel = f64_rows(&doc["audio"]["mel"]["rows"]);
    assert_eq!(mel.len(), want_mel.len(), "mel rows");
    assert_eq!(mel[0].len(), want_mel[0].len(), "mel cols");
    let mel_diff = mel
        .iter()
        .zip(&want_mel)
        .flat_map(|(a, b)| a.iter().zip(b).map(|(x, y)| (x - y).abs()))
        .fold(0.0f64, f64::max);
    println!("minicpmo audio mel: max diff {mel_diff:.3e}");
    assert!(mel_diff < 5e-5, "mel {mel_diff:.3e}");

    let tower = load_audio_tower(&opened.model, &audio_cfg, &LoadOptions::default())
        .expect("load audio tower");
    let rows = tower
        .encode(std::slice::from_ref(&mel))
        .expect("encode audio");
    assert_eq!(rows.len(), 1, "one clip");
    let want_rows = f32_rows(&doc["audio"]["tower"]["pooled"]);
    assert_eq!(rows[0].len(), want_rows.len(), "audio token rows");
    let diff = max_diff_f32(&flatten_f32(&rows[0]), &flatten_f32(&want_rows));
    println!("minicpmo audio tower: max diff {diff:.3e}");
    assert!(diff < 5e-5, "audio tower {diff:.3e}");
}

fn syntax_for_canvas(doc: &Value) -> MiniCpmoSyntax {
    let ids = &doc["canvas"]["special_token_ids"];
    let image_ids = &doc["canvas"]["image_id_tokens"];
    let id = |v: &Value| v.as_i64().expect("id") as i32;
    MiniCpmoSyntax {
        image: id(&ids["im_start_id"]),
        image_end: id(&ids["im_end_id"]),
        slice: id(&ids["slice_start_id"]),
        slice_end: id(&ids["slice_end_id"]),
        image_id_start: id(&image_ids["<image_id>"]),
        image_id_end: id(&image_ids["</image_id>"]),
        audio_start: 248070,
        audio_end: 248071,
        unk: 248077,
        listen: None,
        newline: Some(id(&ids["newline_id"])),
        use_image_id: true,
        slice_mode: true,
    }
}

fn canvas_images(case_name: &str, case: &Value) -> Vec<CanvasImage> {
    let bounds: Vec<(usize, usize)> = case["image_bounds"]
        .as_array()
        .expect("bounds")
        .iter()
        .map(|pair| {
            let a = pair.as_array().expect("pair");
            (
                a[0].as_u64().expect("s") as usize,
                a[1].as_u64().expect("e") as usize,
            )
        })
        .collect();
    let targets: Vec<(usize, usize)> = case["target_sizes"]
        .as_array()
        .expect("targets")
        .iter()
        .map(|pair| {
            let a = pair.as_array().expect("pair");
            (
                a[0].as_u64().expect("h") as usize,
                a[1].as_u64().expect("w") as usize,
            )
        })
        .collect();
    match case_name {
        "image_unsliced_32x16" => vec![CanvasImage {
            source_start: bounds[0].0,
            source_end: bounds[0].1,
            target: targets[0],
            slices: Vec::new(),
            slice_grid: None,
        }],
        "image_sliced_32x16" | "image_sliced_portrait_16x32" => {
            let slices = bounds[1..]
                .iter()
                .zip(&targets[1..])
                .map(|(&(start, end), &target)| (start, end, target))
                .collect();
            vec![CanvasImage {
                source_start: bounds[0].0,
                source_end: bounds[0].1,
                target: targets[0],
                slices,
                slice_grid: None,
            }]
        }
        "two_images_text_separated" => bounds
            .iter()
            .zip(&targets)
            .map(|(&(start, end), &target)| CanvasImage {
                source_start: start,
                source_end: end,
                target,
                slices: Vec::new(),
                slice_grid: None,
            })
            .collect(),
        "pure_text" => Vec::new(),
        other => panic!("unhandled canvas case {other}"),
    }
}

#[test]
fn minicpmo_canvas_mrope_matches_the_reference() {
    let doc = load_fixture();
    let syntax = syntax_for_canvas(&doc);
    for (case_name, case) in doc["canvas"]["cases"].as_object().expect("cases") {
        let tokens: Vec<i32> = case["tokens"]
            .as_array()
            .expect("tokens")
            .iter()
            .map(|v| v.as_i64().expect("token") as i32)
            .collect();
        let images = canvas_images(case_name, case);
        let (positions, rope_delta, decode_axis_delta) =
            assign_canvas_positions(&tokens, &images, &syntax, 0);
        assert_eq!(positions.len(), tokens.len(), "{case_name}: position count");
        let want = case["position_ids"].as_array().expect("position_ids");
        assert_eq!(want.len(), 3, "{case_name}: three axes");
        for axis in 0..3 {
            let want_axis: Vec<usize> = want[axis]
                .as_array()
                .expect("axis")
                .iter()
                .map(|v| v.as_u64().expect("pos") as usize)
                .collect();
            let got_axis: Vec<usize> = positions.iter().map(|p| p[axis]).collect();
            assert_eq!(got_axis, want_axis, "{case_name}: axis {axis}");
        }
        let want_delta = case["rope_delta"].as_i64().expect("delta") as isize;
        assert_eq!(rope_delta, want_delta, "{case_name}: rope_delta");
        if !images.is_empty() {
            assert!(
                decode_axis_delta.is_some(),
                "{case_name}: expected a per-axis decode delta"
            );
        }
        println!("minicpmo canvas {case_name}: rope_delta {rope_delta}");
    }
}
