use std::path::{Path, PathBuf};

use mantle_decoding::sampler::{Sampler, SamplerConfig};
use mantle_engine::forward::{ForwardConfig, Model};
use mantle_engine::loader::{LoadOptions, load_model};
use mantle_engine::multimodal::{MediaInput, expand_prompt, expand_with_towers};
use mantle_engine::session::{Encoder, Session};
use mantle_ops::vision::process_images;
use serde::Deserialize;

#[derive(Deserialize)]
struct TinyFixture {
    image: ImageFixture,
    video: VideoFixture,
    multimodal: MultimodalFixture,
}

#[derive(Deserialize)]
struct ImageFixture {
    grid_thw: Vec<[usize; 3]>,
    pixel_values: Vec<Vec<f32>>,
    pooler_output: Vec<Vec<f32>>,
}

#[derive(Deserialize)]
struct VideoFixture {
    grid_thw: Vec<[usize; 3]>,
    pixel_values: Vec<Vec<f32>>,
    pooler_output: Vec<Vec<f32>>,
    input_ids: Vec<i32>,
    position_ids_3d: Vec<Vec<usize>>,
    rope_delta: isize,
}

#[derive(Deserialize)]
struct MultimodalFixture {
    input_ids: Vec<i32>,
    position_ids_3d: Vec<Vec<usize>>,
    rope_delta: isize,
    prefill_logits: Vec<f32>,
    greedy_ids: Vec<i32>,
    decode_logits: Vec<Vec<f32>>,
}

fn fixture_dir() -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR")).join("../oracle/qwen3_5_vision")
}

fn flatten_rows(rows: &[Vec<f32>]) -> Vec<f32> {
    let mut out = Vec::new();
    for row in rows {
        out.extend_from_slice(row);
    }
    out
}

fn max_abs_diff(a: &[f32], b: &[f32]) -> f32 {
    assert_eq!(a.len(), b.len(), "slice lengths differ");
    a.iter()
        .zip(b)
        .map(|(x, y)| (x - y).abs())
        .fold(0.0f32, f32::max)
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
    assert_eq!(rows.len(), 3);
    let len = rows[0].len();
    assert_eq!(rows[1].len(), len);
    assert_eq!(rows[2].len(), len);
    (0..len)
        .map(|i| [rows[0][i], rows[1][i], rows[2][i]])
        .collect()
}

fn reorder_blocks_to_raster(
    pixels: &[f32],
    patch_dim: usize,
    height: usize,
    width: usize,
    merge: usize,
) -> Vec<f32> {
    let mut out = vec![0.0f32; pixels.len()];
    let blocks_per_row = width / merge;
    for idx in 0..(height * width) {
        let block = idx / (merge * merge);
        let in_block = idx % (merge * merge);
        let y = (block / blocks_per_row) * merge + in_block / merge;
        let x = (block % blocks_per_row) * merge + in_block % merge;
        let raster_idx = y * width + x;
        out[raster_idx * patch_dim..(raster_idx + 1) * patch_dim]
            .copy_from_slice(&pixels[idx * patch_dim..(idx + 1) * patch_dim]);
    }
    out
}

fn crc32(data: &[u8]) -> u32 {
    let mut crc = 0xffff_ffffu32;
    for &b in data {
        crc ^= u32::from(b);
        for _ in 0..8 {
            let mask = (crc & 1).wrapping_neg() & 0xedb8_8320;
            crc = (crc >> 1) ^ mask;
        }
    }
    !crc
}

fn adler32(data: &[u8]) -> u32 {
    let (mut a, mut b) = (1u32, 0u32);
    for &byte in data {
        a = (a + u32::from(byte)) % 65_521;
        b = (b + a) % 65_521;
    }
    (b << 16) | a
}

fn png_chunk(out: &mut Vec<u8>, tag: &[u8; 4], payload: &[u8]) {
    out.extend_from_slice(&(payload.len() as u32).to_be_bytes());
    let start = out.len();
    out.extend_from_slice(tag);
    out.extend_from_slice(payload);
    out.extend_from_slice(&crc32(&out[start..]).to_be_bytes());
}

fn synthetic_rgb_png(width: usize, height: usize, seed: u8) -> Vec<u8> {
    let mut raw = Vec::with_capacity(height * (1 + width * 3));
    for y in 0..height {
        raw.push(0);
        for x in 0..width {
            let v = seed.wrapping_add((x * 3 + y * 5) as u8);
            raw.extend_from_slice(&[v, v.wrapping_add(17), v.wrapping_add(41)]);
        }
    }
    let mut zlib = Vec::with_capacity(raw.len() + 32);
    zlib.extend_from_slice(&[0x78, 0x01]);
    let mut pos = 0;
    while pos < raw.len() {
        let end = (pos + 65_535).min(raw.len());
        let chunk = &raw[pos..end];
        zlib.push(u8::from(end == raw.len()));
        let len = chunk.len() as u16;
        zlib.extend_from_slice(&len.to_le_bytes());
        zlib.extend_from_slice(&(!len).to_le_bytes());
        zlib.extend_from_slice(chunk);
        pos = end;
    }
    zlib.extend_from_slice(&adler32(&raw).to_be_bytes());

    let mut ihdr = Vec::with_capacity(13);
    ihdr.extend_from_slice(&(width as u32).to_be_bytes());
    ihdr.extend_from_slice(&(height as u32).to_be_bytes());
    ihdr.extend_from_slice(&[8, 2, 0, 0, 0]);

    let mut png = vec![137, 80, 78, 71, 13, 10, 26, 10];
    png_chunk(&mut png, b"IHDR", &ihdr);
    png_chunk(&mut png, b"IDAT", &zlib);
    png_chunk(&mut png, b"IEND", &[]);
    png
}

struct IdentityCodec;

impl Encoder for IdentityCodec {
    fn encode(&self, _text: &str) -> Result<Vec<i32>, String> {
        Ok(vec![])
    }
}

impl mantle_engine::generate::Decoder for IdentityCodec {
    fn decode(&self, ids: &[i32]) -> Result<String, String> {
        Ok(ids.iter().map(i32::to_string).collect::<Vec<_>>().join(","))
    }
}

#[test]
fn qwen35_tiny_vision_video_mrope_and_lifecycle_parity() {
    let dir = fixture_dir();
    let mcf_path = dir.join("tiny-model/tiny.mcf");
    let json_bytes = std::fs::read(dir.join("tiny.json")).expect("read tiny.json");
    let fixture: TinyFixture = serde_json::from_slice(&json_bytes).expect("parse tiny.json");
    let image_bytes = std::fs::read(dir.join("test_50x34.png")).expect("read test_50x34.png");

    let instance = load_model(&mcf_path, 0, &LoadOptions::default()).expect("load tiny.mcf");
    assert!(
        instance.mrope.is_some(),
        "tiny Qwen3.5 must load mrope spec"
    );
    let tower = instance.vision.as_ref().expect("vision tower loaded");
    let vcfg = tower.config();
    assert_eq!(vcfg.rope_theta, 10_000.0);
    assert_eq!(vcfg.num_position_embeddings, 16);

    // 1. Image preprocess bit-exact check.
    let (pixels, grids) =
        process_images(std::slice::from_ref(&image_bytes), &vcfg.preprocess).expect("preprocess");
    assert_eq!(grids, fixture.image.grid_thw);
    let want_pixels = flatten_rows(&fixture.image.pixel_values);
    let pixel_diff = max_abs_diff(&pixels, &want_pixels);
    println!("tiny image pixel_values max_abs_diff={pixel_diff:e}");
    assert_eq!(pixel_diff, 0.0, "pixel_values must be bit-exact");

    // 2. VisionTower::encode image check + raster-order discrimination.
    let encoded = tower.encode(&pixels, &grids).expect("encode image");
    assert_eq!(encoded.len(), 1);
    let got_feats = flatten_rows(&encoded[0]);
    let want_feats = flatten_rows(&fixture.image.pooler_output);
    let vis_diff = max_abs_diff(&got_feats, &want_feats);
    let raster_pixels = reorder_blocks_to_raster(
        &pixels,
        vcfg.patch_dim(),
        grids[0][1],
        grids[0][2],
        vcfg.preprocess.merge_size,
    );
    let raster_feats =
        flatten_rows(&tower.encode(&raster_pixels, &grids).expect("encode raster")[0]);
    let raster_diff = max_abs_diff(&raster_feats, &want_feats);
    println!("tiny image pooler max_abs_diff={vis_diff:e} (raster_wrong_diff={raster_diff:e})");
    assert!(vis_diff < 1e-5, "image pooler diff {vis_diff:e} >= 1e-5");
    assert!(
        raster_diff > 1e-2,
        "raster discrimination {raster_diff:e} must exceed 1e-2"
    );

    // 3. Video VisionTower::encode check against tiny.json["video"].
    let vid_pixels = flatten_rows(&fixture.video.pixel_values);
    let vid_encoded = tower
        .encode(&vid_pixels, &fixture.video.grid_thw)
        .expect("encode video");
    let vid_diff = max_abs_diff(
        &flatten_rows(&vid_encoded[0]),
        &flatten_rows(&fixture.video.pooler_output),
    );
    println!("tiny video pooler max_abs_diff={vid_diff:e}");
    assert!(vid_diff < 1e-5, "video pooler diff {vid_diff:e} >= 1e-5");

    // 4. expand_prompt image & video checks (including collapsed outer wrapper).
    let img_media = MediaInput {
        images: vec![image_bytes],
        ..Default::default()
    };
    let expanded_img = expand_prompt(
        &instance,
        &img_media,
        &[2, 3, 58, 60, 59, 4, 5, 6],
        &mut |_| Ok(vec![]),
    )
    .expect("expand image");
    assert_eq!(expanded_img.tokens, fixture.multimodal.input_ids);
    assert_eq!(
        expanded_img.positions_3d,
        Some(transpose_pos3d(&fixture.multimodal.position_ids_3d))
    );
    assert_eq!(expanded_img.rope_delta, fixture.multimodal.rope_delta);

    // `process_video_frames` uses per-frame `smart_resize` rather than HF's
    // temporal `t * h * w` scaling, so test the exact `[2, 4, 2]` video fixture
    // via `video_min_pixels = 512` (giving `32x16` frames) while also verifying
    // `expand_prompt` collapses the wrapper with the container's own config.
    let vid_media = MediaInput {
        videos: vec![vec![
            synthetic_rgb_png(16, 32, 1),
            synthetic_rgb_png(16, 32, 2),
            synthetic_rgb_png(16, 32, 3),
            synthetic_rgb_png(16, 32, 4),
        ]],
        ..Default::default()
    };
    let mut vid_cfg = vcfg.clone();
    vid_cfg.preprocess.video_min_pixels = 512;
    let mut call = 0usize;
    let expanded_vid = expand_with_towers(
        Some(&vid_cfg),
        None,
        &vid_media,
        &[2, 58, 61, 59, 4],
        &mut |_| {
            call += 1;
            Ok(if call == 2 { vec![7] } else { vec![] })
        },
        |pixels, grids| tower.encode(pixels, grids).map_err(|e| e.to_string()),
        |_| Ok(vec![]),
    )
    .expect("expand video [2,4,2]");
    assert_eq!(expanded_vid.tokens, fixture.video.input_ids);
    assert_eq!(
        expanded_vid.positions_3d,
        Some(transpose_pos3d(&fixture.video.position_ids_3d))
    );
    assert_eq!(expanded_vid.rope_delta, fixture.video.rope_delta);

    let mut call_live = 0usize;
    let expanded_vid_live = expand_prompt(&instance, &vid_media, &[2, 58, 61, 59, 4], &mut |_| {
        call_live += 1;
        Ok(if call_live == 2 { vec![7] } else { vec![] })
    })
    .expect("expand video via instance");
    assert_eq!(expanded_vid_live.tokens[0], 2);
    assert_eq!(expanded_vid_live.tokens[1], 58);
    assert_ne!(
        expanded_vid_live.tokens[2], 58,
        "outer vision_start wrapper must collapse"
    );
    assert!(expanded_vid_live.positions_3d.is_some());

    // 5. End-to-end prefill_multimodal + 4-step decode on both batched and serial paths.
    for batched in [true, false] {
        let inst = load_model(&mcf_path, 0, &LoadOptions::default()).expect("reload tiny");
        let mut cfg = ForwardConfig::from_instance(&inst);
        cfg.prefill_enabled = batched;
        let mut model = Model::with_config(inst, cfg).expect("build model");
        let prefill_logits = model
            .prefill_multimodal(&expanded_img)
            .expect("prefill_multimodal");
        assert_eq!(model.prefill_stats().batched, batched);
        let prefill_diff = max_abs_diff(&prefill_logits, &fixture.multimodal.prefill_logits);
        let mut greedy = Vec::with_capacity(4);
        let mut tok = argmax(&prefill_logits);
        greedy.push(tok);
        let mut max_decode_diff = 0.0f32;
        for step in 0..fixture.multimodal.decode_logits.len() {
            let logits = model.forward_token(tok).expect("decode step");
            let d = max_abs_diff(&logits, &fixture.multimodal.decode_logits[step]);
            max_decode_diff = max_decode_diff.max(d);
            tok = argmax(&logits);
            if step + 1 < fixture.multimodal.greedy_ids.len() {
                greedy.push(tok);
            }
        }
        println!(
            "tiny multimodal batched={batched}: prefill_diff={prefill_diff:e} decode_max_diff={max_decode_diff:e} greedy={greedy:?}"
        );
        assert!(prefill_diff < 1e-4, "prefill diff {prefill_diff:e} >= 1e-4");
        assert!(
            max_decode_diff < 1e-4,
            "decode diff {max_decode_diff:e} >= 1e-4"
        );
        assert_eq!(greedy, fixture.multimodal.greedy_ids);

        // Discrimination: plain 1D prefill_embeds (and decode with rope_delta=0).
        model.reset();
        let plain_prefill = model
            .prefill_embeds(&expanded_img.tokens, &expanded_img.embeds)
            .expect("1d prefill_embeds");
        let plain_prefill_diff = max_abs_diff(&plain_prefill, &fixture.multimodal.prefill_logits);
        let plain_decode0 = model
            .forward_token(fixture.multimodal.greedy_ids[0])
            .expect("1d decode step 0");
        let plain_decode_diff = max_abs_diff(&plain_decode0, &fixture.multimodal.decode_logits[0]);
        println!(
            "tiny discrimination batched={batched}: 1d_prefill_diff={plain_prefill_diff:e} 1d_decode0_diff={plain_decode_diff:e}"
        );
        assert!(
            plain_prefill_diff > 1e-2,
            "1D prefill discrimination {plain_prefill_diff:e} must exceed 1e-2"
        );
        assert!(
            plain_decode_diff > 1e-2,
            "1D/rope_delta=0 decode discrimination {plain_decode_diff:e} must exceed 1e-2"
        );
    }

    // 6. Lifecycle checks: rewind, checkpoint, excise_kv with rope_delta != 0.
    let inst = load_model(&mcf_path, 0, &LoadOptions::default()).expect("reload lifecycle");
    let mut model = Model::new(inst).expect("lifecycle model");
    model.checkpoint(); // pos 0
    model
        .prefill_multimodal(&expanded_img)
        .expect("prefill for lifecycle");
    let end = expanded_img.tokens.len();
    assert!(!model.rewind(3), "cannot rewind inside MRoPE prefill span");
    let excise_err = model
        .excise_kv(4, 6)
        .expect_err("excise_kv must refuse non-zero rope_delta");
    assert!(
        excise_err.to_string().contains("rope_delta"),
        "unexpected excise_kv error: {excise_err}"
    );
    model.checkpoint();
    let d0 = model
        .forward_token(fixture.multimodal.greedy_ids[0])
        .expect("first decode");
    assert!(model.rewind(end), "rewind to post-prefill checkpoint");
    let d0_replay = model
        .forward_token(fixture.multimodal.greedy_ids[0])
        .expect("replayed decode");
    assert_eq!(max_abs_diff(&d0, &d0_replay), 0.0);
    assert!(model.rewind(0), "rewind to checkpoint at 0");
    let re_prefill = model
        .prefill_multimodal(&expanded_img)
        .expect("prefill_multimodal after rewind(0)");
    assert!(max_abs_diff(&re_prefill, &fixture.multimodal.prefill_logits) < 1e-4);

    // 7. Session::generate_with_expanded end-to-end.
    let inst = load_model(&mcf_path, 0, &LoadOptions::default()).expect("reload session");
    let model = Model::new(inst).expect("session model");
    let sampler = Sampler::new(SamplerConfig {
        temperature: 0.0,
        ..Default::default()
    });
    let mut session = Session::new(model, sampler, IdentityCodec, vec![1]);
    let turn = session
        .generate_with_expanded("unused", &expanded_img, 4, None, None)
        .expect("generate_with_expanded");
    assert_eq!(
        &turn.tokens[expanded_img.tokens.len()..],
        fixture.multimodal.greedy_ids.as_slice()
    );
    assert_eq!(turn.stats.prompt_tokens, expanded_img.tokens.len());
    assert_eq!(turn.stats.tokens_generated, 4);
}
