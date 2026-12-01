//! Gates the audio tower and projector against the HF reference fixtures.
//!
//! `testdata/audio/` carries four files copied from the Go tree, all produced by
//! HF transformers (LiquidAI/LFM3-Omni-2B, float32 CPU) rather than by either
//! implementation:
//!
//! - `lfm3omni_test.wav`: a 3.0 s 16 kHz clip;
//! - `lfm3omni_mel.f32`: its log-mel, `[128][299]` bin-major f32;
//! - `lfm3omni_feats.f32`: the projected audio rows the decoder splices,
//!   `[38][2048]`;
//! - `lfm3omni_reference.json`: a text-only and an audio prompt with expanded
//!   tokens, last-position top-10 logits and an eight-token greedy
//!   continuation.
//!
//! The tower runs the production load path: `load_model` on
//! `LFM3-Omni-2B.mcf`, then `AudioTower::encode` on the front end's log-mel.
//! Both tests print `max|diff|` beside the error a wrong input produces, so the
//! tolerance is never the only evidence.
//!
//! Limits the fixtures cannot see: every tensor in this checkpoint is bf16, so
//! the quantized matvec path, and the short-conv kernel length are exercised
//! only at the values this config declares.

// Model-loading parity: a 4.2 GiB container to map and gigabytes of RSS.
// Run with `--features full-parity`.
#![cfg(feature = "full-parity")]

use std::path::{Path, PathBuf};

use mantle_audio::{FeatureExtractor, decode_wav};
use mantle_engine::forward::Model;
use mantle_engine::loader::{LoadOptions, load_model};
use mantle_engine::runtime::{Instance, Tower};
use mantle_testkit::{argmax_i32, max_abs_diff_checked, model_dir, read_f32, skip};
use serde::Deserialize;

/// Log-domain mel tolerance. Go's figure: it computes the STFT in f64 and torch
/// in f32, and `log10` amplifies that difference at near-floor bins.
const MEL_TOLERANCE: f32 = 5e-2;
/// Projected-feature tolerance, from the Go reference test. f32 accumulation
/// over the 17-layer tower plus the conv stages, with a different summation
/// order than torch and mel inputs that differ by up to 2.5e-2, lands at about
/// 3.7e-4; structural bugs during bring-up produced 0.07 to 0.9.
const FEATURE_TOLERANCE: f32 = 5e-3;
/// Last-position logit tolerance for a text prompt (bf16 weights in f32 on both
/// sides).
const LOGIT_TOLERANCE: f32 = 2e-3;

fn fixture(name: &str) -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("../testdata/audio")
        .join(name)
}

#[derive(Deserialize)]
struct ReferenceCase {
    tokens: Vec<i32>,
    top_ids: Vec<i32>,
    top_logits: Vec<f64>,
    greedy: Vec<i32>,
    #[serde(default)]
    num_audio_tokens: usize,
    #[serde(default)]
    mel_shape: Vec<usize>,
    #[serde(default)]
    feats_shape: Vec<usize>,
}

#[derive(Deserialize)]
struct Reference {
    wav_file: String,
    mel_file: String,
    feats_file: String,
    cases: Vec<ReferenceCase>,
}

fn reference() -> Reference {
    let path = fixture("lfm3omni_reference.json");
    let raw = std::fs::read(&path).unwrap_or_else(|error| panic!("{}: {error}", path.display()));
    serde_json::from_slice(&raw).unwrap_or_else(|error| panic!("{}: {error}", path.display()))
}

/// Loads `LFM3-Omni-2B.mcf` through the production loader, or skips.
fn load_omni() -> Option<Instance> {
    let path = model_dir().join("LFM3-Omni-2B.mcf");
    if !path.exists() {
        skip!("{}: model not present", path.display());
        return None;
    }
    let instance = load_model(&path, 0, &LoadOptions::default())
        .unwrap_or_else(|error| panic!("{}: {error}", path.display()));
    Some(instance)
}

/// The reference log-mel of the fixture clip, `[128][299]`.
fn reference_mel() -> (Vec<Vec<f64>>, Vec<usize>) {
    let fx = reference();
    let mel = read_f32(&fixture(&fx.mel_file));
    let case = fx
        .cases
        .iter()
        .find(|case| !case.mel_shape.is_empty())
        .expect("a case with a mel payload");
    let (bins, frames) = (case.mel_shape[0], case.mel_shape[1]);
    assert_eq!(mel.len(), bins * frames, "mel payload length");
    let rows = (0..bins)
        .map(|bin| {
            (0..frames)
                .map(|frame| mel[bin * frames + frame] as f64)
                .collect::<Vec<f64>>()
        })
        .collect();
    (rows, case.mel_shape.clone())
}

#[test]
fn the_front_end_reproduces_the_reference_log_mel() {
    let Some(instance) = load_omni() else {
        return;
    };
    let tower = instance
        .audio
        .as_ref()
        .expect("the Omni container declares an audio encoder");
    let fx = reference();
    let wav = std::fs::read(fixture(&fx.wav_file)).expect("read the fixture wav");
    let (samples, sample_rate) = decode_wav(&wav).expect("decode the fixture wav");
    assert_eq!(
        sample_rate,
        tower.config().feature_extractor.sampling_rate,
        "the clip is at the front end's rate"
    );

    let extractor = FeatureExtractor::new(tower.config().feature_extractor);
    let mel = extractor.log_mel(&samples);
    let (want, shape) = reference_mel();
    assert_eq!(mel.len(), shape[0], "mel bin count");
    assert_eq!(mel[0].len(), shape[1], "mel frame count");

    let mut worst = 0.0f64;
    for bin in 0..shape[0] {
        for frame in 0..shape[1] {
            worst = worst.max((mel[bin][frame] - want[bin][frame]).abs());
        }
    }
    println!("log-mel max|diff| = {worst:e} (tolerance {MEL_TOLERANCE:e})");
    assert!(
        worst <= MEL_TOLERANCE as f64,
        "log-mel max|diff| {worst:e} exceeds {MEL_TOLERANCE:e}"
    );
    // The clip is 3.0 s: ceil(299 / 8) audio tokens.
    assert_eq!(tower.config().num_encoder_tokens(shape[1]), 38);
}

#[test]
fn the_tower_reproduces_the_reference_projections() {
    let Some(instance) = load_omni() else {
        return;
    };
    let tower = instance
        .audio
        .as_ref()
        .expect("the Omni container declares an audio encoder");
    let fx = reference();
    let case = fx
        .cases
        .iter()
        .find(|case| !case.feats_shape.is_empty())
        .expect("a case with a feature payload");
    let (mel, _) = reference_mel();

    let clips = tower
        .encode(std::slice::from_ref(&mel))
        .expect("encode the fixture clip");
    assert_eq!(clips.len(), 1, "one clip in, one clip out");
    assert_eq!(
        clips[0].len(),
        case.num_audio_tokens,
        "one projected row per audio token"
    );
    let features: Vec<f32> = clips[0].iter().flatten().copied().collect();
    assert_eq!(features.len(), case.feats_shape[0] * case.feats_shape[1]);

    let want = read_f32(&fixture(&fx.feats_file));
    let diff = max_abs_diff_checked(&features, &want, "audio features");

    // Wrong input: the same log-mel with every frame rotated by one. The tower
    // is windowed and causal, so every token's receptive field moves.
    let rotated: Vec<Vec<f64>> = mel
        .iter()
        .map(|row| {
            let mut row = row.clone();
            row.rotate_right(1);
            row
        })
        .collect();
    let wrong = tower.encode(&[rotated]).expect("encode the rotated clip");
    let wrong_features: Vec<f32> = wrong[0].iter().flatten().copied().collect();
    let wrong_diff = max_abs_diff_checked(&wrong_features, &want, "rotated audio features");

    // The production path end to end: the front end's own log-mel, not the
    // reference payload. The difference is larger here because the two mels
    // differ by up to 2.5e-2 in the log domain, which is the number the Go
    // reference test reports.
    let wav = std::fs::read(fixture(&fx.wav_file)).expect("read the fixture wav");
    let (samples, _) = decode_wav(&wav).expect("decode the fixture wav");
    let our_mel = FeatureExtractor::new(tower.config().feature_extractor).log_mel(&samples);
    let end_to_end = tower.encode(&[our_mel]).expect("encode our own log-mel");
    let end_to_end: Vec<f32> = end_to_end[0].iter().flatten().copied().collect();
    let end_to_end_diff = max_abs_diff_checked(&end_to_end, &want, "end-to-end audio features");

    println!(
        "audio features max|diff| = {diff:e} on the reference log-mel, \
         {end_to_end_diff:e} from the WAV (tolerance {FEATURE_TOLERANCE:e}); \
         wrong input {wrong_diff:e}"
    );
    assert!(
        diff <= FEATURE_TOLERANCE,
        "audio feature max|diff| {diff:e} exceeds {FEATURE_TOLERANCE:e}"
    );
    assert!(
        end_to_end_diff <= FEATURE_TOLERANCE,
        "audio feature max|diff| {end_to_end_diff:e} from the WAV exceeds \
         {FEATURE_TOLERANCE:e}"
    );
    assert!(
        wrong_diff > 20.0 * FEATURE_TOLERANCE,
        "the gate must separate a wrong input: rotated clip diff {wrong_diff:e} \
         is not above {} times the tolerance",
        20.0
    );
}

#[test]
fn a_text_prompt_matches_the_reference_logits() {
    let Some(instance) = load_omni() else {
        return;
    };
    let fx = reference();
    let case = fx
        .cases
        .iter()
        .find(|case| case.num_audio_tokens == 0)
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
    let Some(instance) = load_omni() else {
        return;
    };
    assert!(
        instance.declared_towers.contains(&Tower::Vision),
        "the Omni container declares a vision tower"
    );
    instance
        .require_tower(Tower::Audio)
        .expect("the audio tower is built");
    let err = instance
        .require_tower(Tower::Vision)
        .expect_err("no vision tower in this build");
    let message = err.to_string();
    assert!(
        message.contains("lfm3_omni") && message.contains("vision tower declared but not built"),
        "unexpected refusal: {message}"
    );
}
