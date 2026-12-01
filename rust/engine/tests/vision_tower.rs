//! Gates the vision tower and projector against the HF reference fixtures.
//!
//! `testdata/vision/` carries three files copied from the Go tree, all produced
//! by HF transformers (LiquidAI/LFM3-VL-2B, float32 CPU) rather than by either
//! implementation:
//!
//! - `lfm3vl_image_256_feats.f32`: the projected image rows for the 256x256
//!   test image, `[64][2048]`;
//! - `lfm3vl_image_100x70_feats.f32`: the same for the 100x70 image, which
//!   `smart_resize` enlarges to 320x224, so this case also forces the resize
//!   and a patch grid that is not square, `[70][2048]`;
//! - `lfm3vl_reference.json`: the prompt cases with their patch grids, and a
//!   text-only prompt with last-position top-10 logits and an eight-token
//!   greedy continuation.
//!
//! The tower runs the production load path: `load_model` on `LFM3-VL-2B.mcf`,
//! then `process_images` and `VisionTower::encode`. Each residual is printed
//! beside the error a deliberately mis-ordered payload produces, so the
//! tolerance is never the only evidence.
//!
//! Limits the fixtures cannot see: every tensor in this checkpoint is bf16, so
//! the quantized matvec path is untested here, and no fixture carries a
//! `projector_bias: false` projector or a single-head attention layer.

// Model-loading parity: a 3.6 GiB container to map and gigabytes of RSS.
// Run with `--features full-parity`.
#![cfg(feature = "full-parity")]

use std::path::{Path, PathBuf};

use mantle_engine::forward::Model;
use mantle_engine::loader::{LoadOptions, load_model};
use mantle_engine::runtime::{Instance, Tower};
use mantle_ops::vision::{PreprocessConfig, process_images, process_video_frames};
use mantle_testkit::{argmax_i32, max_abs_diff_checked, model_dir, read_f32};
use serde::Deserialize;

/// Projected-feature tolerance, from the Go reference test. The reference is
/// f32 on both sides, but the tower accumulates over 14 layers in a different
/// summation order than torch, and bf16 weights are widened on both. Go
/// observed about 2e-6; bring-up bugs measured 0.07 and up.
const FEATURE_TOLERANCE: f32 = 1e-4;
/// Last-position logit tolerance for a text prompt (bf16 weights in f32 on both
/// sides).
const LOGIT_TOLERANCE: f32 = 2e-3;

fn fixture(name: &str) -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("../testdata/vision")
        .join(name)
}

fn read_fixture(name: &str) -> Vec<u8> {
    let path = fixture(name);
    std::fs::read(&path).unwrap_or_else(|error| panic!("{}: {error}", path.display()))
}

#[derive(Deserialize)]
struct ReferenceCase {
    name: String,
    tokens: Vec<i32>,
    top_ids: Vec<i32>,
    top_logits: Vec<f64>,
    greedy: Vec<i32>,
    #[serde(default)]
    pixels_file: String,
    #[serde(default)]
    pixels_shape: Vec<usize>,
    #[serde(default)]
    grid_thw: Vec<Vec<usize>>,
    #[serde(default)]
    image_file: String,
    #[serde(default)]
    feats_file: String,
    #[serde(default)]
    feats_shape: Vec<usize>,
}

#[derive(Deserialize)]
struct Reference {
    cases: Vec<ReferenceCase>,
}

fn reference() -> Reference {
    let path = fixture("lfm3vl_reference.json");
    let raw = std::fs::read(&path).unwrap_or_else(|error| panic!("{}: {error}", path.display()));
    serde_json::from_slice(&raw).unwrap_or_else(|error| panic!("{}: {error}", path.display()))
}

impl ReferenceCase {
    fn grid(&self) -> [usize; 3] {
        let grid = &self.grid_thw[0];
        [grid[0], grid[1], grid[2]]
    }

    /// The test image this case was captured from. The 100x70 case is the one
    /// that resizes; every other image case is the 256x256 one.
    fn image_fixture(&self) -> String {
        if self.image_file.is_empty() {
            if self.name == "image_100x70" {
                "lfm3vl_test_100x70.png".to_string()
            } else {
                "lfm3vl_test_256.png".to_string()
            }
        } else {
            self.image_file.clone()
        }
    }
}

/// Loads `LFM3-VL-2B.mcf` through the production loader, or skips.
fn load_lfm3vl() -> Option<Instance> {
    let path = model_dir().join("LFM3-VL-2B.mcf");
    if !path.exists() {
        mantle_testkit::skip!("{}: model not present", path.display());
        return None;
    }
    let instance = load_model(&path, 0, &LoadOptions::default())
        .unwrap_or_else(|error| panic!("{}: {error}", path.display()));
    Some(instance)
}

/// Reorders a patch payload from merge-block-major into raster order.
///
/// This is what a patchifier that ignored the merge grouping would produce. It
/// is derived here rather than called from the tower so the wrong input is
/// independent of the code under test.
fn raster_ordered(pixels: &[f32], grid: [usize; 3], patch_dim: usize, merge: usize) -> Vec<f32> {
    let (steps, height, width) = (grid[0], grid[1], grid[2]);
    let per_frame = height * width;
    let blocks_per_row = width / merge;
    let mut out = vec![0.0f32; pixels.len()];
    for step in 0..steps {
        for index in 0..per_frame {
            let block = index / (merge * merge);
            let in_block = index % (merge * merge);
            let y = (block / blocks_per_row) * merge + in_block / merge;
            let x = (block % blocks_per_row) * merge + in_block % merge;
            let source = (step * per_frame + index) * patch_dim;
            let target = (step * per_frame + y * width + x) * patch_dim;
            out[target..target + patch_dim].copy_from_slice(&pixels[source..source + patch_dim]);
        }
    }
    out
}

fn flatten(images: &[Vec<Vec<f32>>]) -> Vec<f32> {
    images.iter().flatten().flatten().copied().collect()
}

#[test]
fn the_tower_reproduces_the_reference_projections() {
    let Some(instance) = load_lfm3vl() else {
        return;
    };
    let tower = instance
        .vision
        .as_ref()
        .expect("the VL container declares a vision encoder");
    let config = tower.config();
    let preprocess: &PreprocessConfig = &config.preprocess;
    let patch_dim = config.patch_dim();
    let merge = preprocess.merge_size;

    let mut worst = 0.0f32;
    let mut worst_name = String::new();
    for case in reference()
        .cases
        .iter()
        .filter(|case| !case.feats_file.is_empty())
    {
        let image = read_fixture(&case.image_fixture());
        let (pixels, grids) = process_images(&[image], preprocess).expect("preprocess the image");
        assert_eq!(grids, vec![case.grid()], "{}: patch grid", case.name);
        assert_eq!(
            pixels.len(),
            case.pixels_shape[0] * case.pixels_shape[1],
            "{}: patch payload",
            case.name
        );

        let images = tower
            .encode(&pixels, &grids)
            .unwrap_or_else(|error| panic!("{}: encode: {error}", case.name));
        assert_eq!(images.len(), 1, "{}: one image in, one out", case.name);
        assert_eq!(
            images[0].len(),
            case.feats_shape[0],
            "{}: one projected row per image token",
            case.name
        );
        let features = flatten(&images);
        assert_eq!(features.len(), case.feats_shape[0] * case.feats_shape[1]);

        let want = read_f32(&fixture(&case.feats_file));
        let diff = max_abs_diff_checked(&features, &want, &case.name);
        if case.name == "image_100x70" || diff > worst {
            // The resized case is the one that stresses the port hardest, so
            // report it even when the square image is closer.
            worst_name = case.name.clone();
            worst = diff;
        }

        // Wrong input: the same patches in raster order instead of
        // merge-block-major order. Every layer reads positions from the payload
        // order, so mis-ordering it moves the whole tower.
        let wrong = raster_ordered(&pixels, grids[0], patch_dim, merge);
        let wrong_images = tower
            .encode(&wrong, &grids)
            .expect("encode the mis-ordered payload");
        let wrong_diff =
            max_abs_diff_checked(&flatten(&wrong_images), &want, "mis-ordered payload");

        println!(
            "{}: features max|diff| = {diff:e} (tolerance {FEATURE_TOLERANCE:e}); \
             raster-ordered payload {wrong_diff:e}",
            case.name
        );
        assert!(
            diff <= FEATURE_TOLERANCE,
            "{}: feature max|diff| {diff:e} exceeds {FEATURE_TOLERANCE:e}",
            case.name
        );
        assert!(
            wrong_diff > 20.0 * FEATURE_TOLERANCE,
            "{}: the gate must separate a mis-ordered payload: {wrong_diff:e} is not \
             above {} times the tolerance",
            case.name,
            20.0
        );
    }
    assert!(worst > 0.0, "{worst_name}: the comparison measured nothing");
}

#[test]
fn per_frame_segments_keep_the_frames_independent() {
    let Some(instance) = load_lfm3vl() else {
        return;
    };
    let tower = instance
        .vision
        .as_ref()
        .expect("the VL container declares a vision encoder");
    let config = tower.config();
    let patch_dim = config.patch_dim();

    let frames: Vec<Vec<u8>> = (0..4)
        .map(|index| read_fixture(&format!("lfm3vl_video_frame{index}.png")))
        .collect();
    let (pixels, grid) = process_video_frames(&frames, &config.preprocess).expect("preprocess");
    assert_eq!(
        grid,
        [2, 16, 16],
        "four frames pair into two temporal slots"
    );
    let per_slot = pixels.len() / grid[0] / patch_dim;

    let whole = tower.encode(&pixels, &[grid]).expect("encode the video");
    let whole = &whole[0];
    assert_eq!(whole.len(), config.tokens_per_image(grid));

    let mut alone = Vec::new();
    for slot in 0..grid[0] {
        let payload = &pixels[slot * per_slot * patch_dim..(slot + 1) * per_slot * patch_dim];
        let rows = tower
            .encode(payload, &[[1, 16, 16]])
            .expect("encode one temporal slot");
        alone.extend(rows[0].clone());
    }

    // Every position, convolution window and attention segment is per frame, so
    // encoding the slots together must equal encoding them one at a time. This
    // is the one gate on the temporal axis: no fixture carries reference video
    // features.
    let separated =
        max_abs_diff_checked(&flatten(&[whole.to_vec()]), &flatten(&[alone]), "segments");
    let per_slot_rows = config.tokens_per_image([1, 16, 16]);
    let slots_differ = max_abs_diff_checked(
        &flatten(&[whole[..per_slot_rows].to_vec()]),
        &flatten(&[whole[per_slot_rows..].to_vec()]),
        "slots",
    );
    println!(
        "video: whole-video rows against per-slot rows max|diff| = {separated:e}; \
         the two slots' own rows differ by {slots_differ:e}"
    );
    assert_eq!(separated, 0.0, "a frame must not see the next one");
    assert!(
        slots_differ > FEATURE_TOLERANCE,
        "the two frames project to the same rows, so the equality above proves nothing"
    );
}

#[test]
fn the_text_decoder_matches_the_reference_logits() {
    let Some(instance) = load_lfm3vl() else {
        return;
    };
    let case = reference()
        .cases
        .into_iter()
        .find(|case| case.pixels_file.is_empty())
        .expect("the text-only case");
    let mut model = Model::new(instance).expect("build the forward runtime");
    let mut logits = model.prefill(&case.tokens).expect("prefill the prompt");

    for (index, id) in case.top_ids.iter().enumerate() {
        let got = logits[*id as usize];
        let want = case.top_logits[index] as f32;
        assert!(
            (got - want).abs() <= LOGIT_TOLERANCE,
            "token {id}: logit {got}, reference {want} (diff {})",
            (got - want).abs()
        );
    }
    let worst = case
        .top_ids
        .iter()
        .enumerate()
        .map(|(index, id)| (logits[*id as usize] - case.top_logits[index] as f32).abs())
        .fold(0.0f32, f32::max);
    println!("text prompt: logits max|diff| = {worst:e} (tolerance {LOGIT_TOLERANCE:e})");
    let mut argmax = argmax_i32(&logits);
    assert_eq!(argmax, case.top_ids[0], "argmax");
    for (step, want) in case.greedy.iter().enumerate() {
        assert_eq!(argmax, *want, "greedy token {step}");
        if step + 1 == case.greedy.len() {
            break;
        }
        logits = model.forward_token(argmax).expect("forward token");
        argmax = argmax_i32(&logits);
    }
}

#[test]
fn a_declared_tower_this_build_lacks_is_refused_by_name() {
    let Some(instance) = load_lfm3vl() else {
        return;
    };
    assert!(
        instance.declared_towers.contains(&Tower::Vision),
        "the VL container declares a vision encoder"
    );
    instance
        .require_tower(Tower::Vision)
        .expect("the vision tower is built");

    // A text-only container answers the same request with a different refusal.
    let path = model_dir().join("Qwen3-0.6B.k4.mcf");
    if !path.exists() {
        mantle_testkit::skip!("{}: model not present", path.display());
        return;
    }
    let text_only =
        load_model(&path, 0, &LoadOptions::default()).expect("load the text-only checkpoint");
    let err = text_only
        .require_tower(Tower::Vision)
        .expect_err("no vision tower is declared");
    assert!(
        err.to_string().contains("no vision tower"),
        "unexpected refusal: {err}"
    );

    // A container that declares a vision encoder this build does not construct
    // still loads, and its vision request is refused by name rather than
    // answered with text.
    let path = model_dir().join("gemma-4-E2B-it.k4.mcf");
    if !path.exists() {
        mantle_testkit::skip!("{}: model not present", path.display());
        return;
    }
    let gemma = load_model(&path, 0, &LoadOptions::default()).expect("load the Gemma 4 checkpoint");
    assert!(
        gemma.declared_towers.contains(&Tower::Vision),
        "Gemma 4 declares a vision encoder"
    );
    let err = gemma
        .require_tower(Tower::Vision)
        .expect_err("this build has no Gemma 4 vision tower");
    let message = err.to_string();
    assert!(
        message.contains("gemma4") && message.contains("vision tower declared but not built"),
        "unexpected refusal: {message}"
    );
}
