//! Gates the media prompt path end to end: tower encode, placeholder
//! expansion, and the embedding splice into a real prefill.
//!
//! Two HF reference fixtures, both produced by transformers rather than by
//! either implementation, carry the prompt a media request becomes:
//!
//! - `testdata/vision/lfm3vl_reference.json` on `LFM3-VL-2B.mcf`: the
//!   `image_256` and `video_4frames` cases, whose tokens hold the expanded
//!   `<|image|>` run and the per-segment timestamp and vision blocks;
//! - `testdata/audio/lfm3omni_reference.json` on `LFM3-Omni-2B.mcf`: the
//!   `audio_3s` case, whose tokens hold the expanded `<|audio|>` run.
//!
//! Each case starts from the prompt the chat template renders: the fixture's
//! tokens with the media block between the outermost vision markers collapsed to
//! its single placeholder. Expansion has to reproduce the fixture's tokens
//! exactly, then the spliced prefill has to reproduce its last-position logits
//! and its greedy continuation at the Go reference test's 2e-3.
//!
//! The gate prints its own separation: the same splice with the media rows in
//! reverse order, and the count mismatches that must be errors rather than
//! truncations. A tower the container declares and this build did not construct
//! is refused by name, never answered as text.
//!
//! What the fixtures cannot see: every case carries one media item, so the
//! images-then-videos grid bookkeeping and the consumption order across several
//! items are untested here, and both towers are bf16 throughout, so a quantized
//! tower is untested.

// Model-loading parity: multi-gigabyte containers to map and gigabytes of RSS.
// Run with `--features full-parity`.
#![cfg(feature = "full-parity")]

use std::path::{Path, PathBuf};

use mantle_engine::forward::Model;
use mantle_engine::loader::{LoadOptions, load_model};
use mantle_engine::multimodal::{MediaInput, expand_prompt};
use mantle_engine::runtime::{Instance, Tower};
use mantle_testkit::{argmax_i32, model_dir, skip};
use mantle_tokenizer::Tokenizer;
use mantle_tokenizer::from_mcf::{TokenizerPaths, load_tokenizer_bytes};
use serde::Deserialize;

/// Last-position logit tolerance, from the Go reference test, which splits it:
/// bf16 weights computed in f32 on both sides give ~2e-5 on a text-only prompt,
/// while an audio prompt adds the tower's f32 drift through the spliced rows and
/// reaches ~1.2e-2 with 38 of them, so Go allows 2e-2 there. Both are still more
/// than a thousand times below the error a structural bug produces.
const TEXT_LOGIT_TOLERANCE: f32 = 2e-3;
const AUDIO_LOGIT_TOLERANCE: f32 = 2e-2;

#[derive(Deserialize)]
struct ReferenceCase {
    name: String,
    tokens: Vec<i32>,
    top_ids: Vec<i32>,
    top_logits: Vec<f64>,
    greedy: Vec<i32>,
    #[serde(default)]
    frames: Vec<String>,
}

#[derive(Deserialize)]
struct Reference {
    cases: Vec<ReferenceCase>,
}

fn fixture(dir: &str, name: &str) -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("../testdata")
        .join(dir)
        .join(name)
}

fn reference(dir: &str, name: &str) -> Reference {
    let path = fixture(dir, name);
    let raw = std::fs::read(&path).unwrap_or_else(|error| panic!("{}: {error}", path.display()));
    serde_json::from_slice(&raw).unwrap_or_else(|error| panic!("{}: {error}", path.display()))
}

/// Loads a container through the production loader, with the tokenizer from the
/// same container the way the binary reads it, or skips.
fn load(container: &str) -> Option<(Instance, Tokenizer)> {
    let path = model_dir().join(container);
    if !path.exists() {
        skip!("{}: model not present", path.display());
        return None;
    }
    let instance = load_model(&path, 0, &LoadOptions::default())
        .unwrap_or_else(|error| panic!("{}: {error}", path.display()));
    let file = mcf::File::map(&path).unwrap_or_else(|error| panic!("{}: {error}", path.display()));
    let (tokenizer_json, tokenizer_config) =
        load_tokenizer_bytes(&file, &TokenizerPaths::default())
            .unwrap_or_else(|error| panic!("{}: {error}", path.display()));
    let tokenizer = Tokenizer::from_slices(&tokenizer_json, &tokenizer_config)
        .unwrap_or_else(|error| panic!("{}: {error}", path.display()));
    Some((instance, tokenizer))
}

/// The prompt the case started from: the template's own vision markers with the
/// media block between them collapsed to its single placeholder token.
///
/// Every case attaches one media item, so the outermost marker pair is the
/// template's and everything between it is what the expansion writes.
fn prompt_before_expansion(
    case_tokens: &[i32],
    start_id: i32,
    placeholder: i32,
    end_id: i32,
) -> Vec<i32> {
    let open = case_tokens
        .iter()
        .position(|&id| id == start_id)
        .unwrap_or_else(|| panic!("no vision start marker in the reference tokens"));
    let close = case_tokens
        .iter()
        .rposition(|&id| id == end_id)
        .unwrap_or_else(|| panic!("no vision end marker in the reference tokens"));
    let mut prompt = case_tokens[..=open].to_vec();
    prompt.push(placeholder);
    prompt.extend_from_slice(&case_tokens[close..]);
    prompt
}

/// The tokenizer encoder the expansion needs for a video segment's timestamp.
fn encoder(tokenizer: &Tokenizer) -> impl FnMut(&str) -> Result<Vec<i32>, String> + '_ {
    move |text| {
        tokenizer
            .encode(text)
            .map(|ids| ids.into_iter().map(|id| id as i32).collect())
            .map_err(|error| error.to_string())
    }
}

/// The largest last-position logit difference over the fixture's top-k, on the
/// ids it names: the only positions an HF capture publishes.
fn top_logit_diff(logits: &[f32], case: &ReferenceCase) -> f32 {
    case.top_ids
        .iter()
        .enumerate()
        .map(|(index, id)| (logits[*id as usize] - case.top_logits[index] as f32).abs())
        .fold(0.0f32, f32::max)
}

/// Expands one case, checks the tokens against the fixture, then runs the splice
/// and compares logits and the greedy continuation.
fn check_case(
    model: &mut Model,
    tokenizer: &Tokenizer,
    case: &ReferenceCase,
    media: MediaInput,
    start_id: i32,
    placeholder: i32,
    end_id: i32,
) {
    let prompt = prompt_before_expansion(&case.tokens, start_id, placeholder, end_id);
    let mut encode = encoder(tokenizer);
    let expanded = expand_prompt(model.instance(), &media, &prompt, &mut encode)
        .unwrap_or_else(|error| panic!("{}: expand: {error}", case.name));

    // The prompt tokens, exactly: one placeholder in, the fixture's block out.
    assert_eq!(
        expanded.tokens, case.tokens,
        "{}: expanded prompt tokens",
        case.name
    );
    assert_eq!(
        expanded.embeds.len(),
        expanded.tokens.len(),
        "rows per token"
    );
    let positions: Vec<usize> = expanded
        .embeds
        .iter()
        .enumerate()
        .filter_map(|(index, row)| row.as_ref().map(|_| index))
        .collect();
    assert!(
        !positions.is_empty(),
        "{}: the splice must carry media rows",
        case.name
    );
    let width = expanded.embeds[positions[0]]
        .as_ref()
        .expect("a media row")
        .len();
    assert!(
        expanded
            .embeds
            .iter()
            .flatten()
            .all(|row| row.len() == width),
        "{}: every media row has the same width",
        case.name
    );

    // Wrong form: twice the media the prompt has placeholders for. The refusal
    // names the kind and both counts, so a truncating port cannot pass.
    let mut doubled = media.clone();
    doubled.images.extend(media.images.iter().cloned());
    doubled.videos.extend(media.videos.iter().cloned());
    doubled.audio.extend(media.audio.iter().cloned());
    let count_error = expand_prompt(model.instance(), &doubled, &prompt, &mut encode)
        .err()
        .map(|error| error.to_string())
        .unwrap_or_else(|| "no error: the extra media was accepted".to_string());

    // Wrong form: an embed slice that does not cover the prompt, and a row that
    // is not the decoder's width. Both are refused before any position runs.
    let short = &expanded.embeds[..expanded.embeds.len() - 1];
    let short_error = model
        .prefill_embeds(&expanded.tokens, short)
        .expect_err("a short embed slice must be refused")
        .to_string();
    let narrow_error = {
        let mut narrow = expanded.embeds.clone();
        let position = positions[0];
        let row = narrow[position].as_mut().expect("a media row");
        row.truncate(row.len() / 2);
        model
            .prefill_embeds(&expanded.tokens, &narrow)
            .expect_err("a narrow embed row must be refused")
            .to_string()
    };

    // Wrong form: the same rows in reverse order. The positions, the token ids
    // and the row count are unchanged, so only the splice's order differs.
    let rows: Vec<Vec<f32>> = expanded.embeds.iter().flatten().cloned().collect();
    let mut reversed = rows.clone();
    reversed.reverse();
    let mut wrong = expanded.embeds.clone();
    for (position, row) in positions.iter().zip(reversed) {
        wrong[*position] = Some(row);
    }
    let wrong_logits = model
        .prefill_embeds(&expanded.tokens, &wrong)
        .expect("prefill the reversed splice");
    let reversed_diff = top_logit_diff(&wrong_logits, case);
    model.reset();

    // The real thing.
    let logits = model
        .prefill_embeds(&expanded.tokens, &expanded.embeds)
        .unwrap_or_else(|error| panic!("{}: prefill: {error}", case.name));
    let diff = top_logit_diff(&logits, case);
    // Go raises the bound for a prompt that spliced tower rows, because the
    // tower's own f32 drift rides into the decoder. Same split here.
    let tolerance = if case.name.starts_with("audio") {
        AUDIO_LOGIT_TOLERANCE
    } else {
        TEXT_LOGIT_TOLERANCE
    };
    let stats = model.prefill_stats();
    let path = if stats.batched {
        format!("batched in {} chunk(s)", stats.chunks)
    } else {
        format!(
            "per token ({})",
            stats.fallback_reason.as_deref().unwrap_or("no reason")
        )
    };
    println!(
        "{}: tokens {}/{} exact, {} spliced row(s) {width} wide; logits max|diff| {diff:e} \
         (tolerance {tolerance:e}); reversed rows {reversed_diff:e}; prefill {path}",
        case.name,
        expanded.tokens.len(),
        case.tokens.len(),
        positions.len(),
    );
    println!("  doubled media: {count_error}");
    println!("  short embeds:  {short_error}");
    println!("  narrow row:    {narrow_error}");

    let argmax = argmax_i32(&logits);
    assert_eq!(argmax, case.top_ids[0], "{}: argmax", case.name);
    assert!(
        diff <= tolerance,
        "{}: logits max|diff| {diff:e} exceeds {tolerance:e}",
        case.name
    );
    assert!(
        reversed_diff > 20.0 * tolerance,
        "{}: a reversed splice must move the logits: {reversed_diff:e} is not above \
         {} times the tolerance",
        case.name,
        20.0
    );
    assert!(
        count_error.contains("placeholder(s) for"),
        "{}: unexpected media-count refusal: {count_error}",
        case.name
    );
    assert!(
        short_error.contains(&format!("{} row(s)", expanded.embeds.len() - 1)),
        "{}: unexpected embed-count refusal: {short_error}",
        case.name
    );
    assert!(
        narrow_error.contains("wide"),
        "{}: unexpected embed-width refusal: {narrow_error}",
        case.name
    );

    // The greedy continuation the fixture carries.
    let mut token = argmax;
    for (step, want) in case.greedy.iter().enumerate() {
        assert_eq!(token, *want, "{}: greedy token {step}", case.name);
        if step + 1 == case.greedy.len() {
            break;
        }
        let logits = model.forward_token(token).expect("forward token");
        token = argmax_i32(&logits);
    }
}

#[test]
fn the_vision_cases_expand_to_the_reference_prompts() {
    let Some((instance, tokenizer)) = load("LFM3-VL-2B.mcf") else {
        return;
    };
    instance
        .require_tower(Tower::Vision)
        .expect("the VL container builds its vision tower");
    let config = instance
        .vision
        .as_ref()
        .expect("vision tower")
        .config()
        .clone();
    let (start, end) = (config.vision_start_token_id, config.vision_end_token_id);

    let cases: Vec<(ReferenceCase, MediaInput, i32)> = reference("vision", "lfm3vl_reference.json")
        .cases
        .into_iter()
        .filter(|case| matches!(case.name.as_str(), "image_256" | "video_4frames"))
        .map(|case| {
            let media = if case.frames.is_empty() {
                MediaInput {
                    images: vec![
                        std::fs::read(fixture("vision", "lfm3vl_test_256.png")).expect("image"),
                    ],
                    ..MediaInput::default()
                }
            } else {
                MediaInput {
                    videos: vec![
                        case.frames
                            .iter()
                            .map(|name| std::fs::read(fixture("vision", name)).expect("frame"))
                            .collect(),
                    ],
                    ..MediaInput::default()
                }
            };
            let placeholder = if case.frames.is_empty() {
                config.image_token_id
            } else {
                config.video_token_id
            };
            (case, media, placeholder)
        })
        .collect();
    assert_eq!(cases.len(), 2, "the fixture's image and video cases");

    // One load for both cases: the model is reset between them, which is what
    // a second request on the same model does.
    let mut model = Model::new(instance).expect("build the forward runtime");
    for (case, media, placeholder) in cases {
        check_case(
            &mut model,
            &tokenizer,
            &case,
            media,
            start,
            placeholder,
            end,
        );
        model.reset();
    }
}

#[test]
fn the_audio_case_expands_to_the_reference_prompt() {
    let Some((instance, tokenizer)) = load("LFM3-Omni-2B.mcf") else {
        return;
    };
    instance
        .require_tower(Tower::Audio)
        .expect("the Omni container builds its audio tower");
    let audio = instance.audio.as_ref().expect("audio tower").config();
    let audio_token_id = audio.audio_token_id;
    let vision = instance
        .vision
        .as_ref()
        .expect("the Omni container carries the VL vision tower")
        .config();
    let (start, end) = (vision.vision_start_token_id, vision.vision_end_token_id);

    let case = reference("audio", "lfm3omni_reference.json")
        .cases
        .into_iter()
        .find(|case| case.name == "audio_3s")
        .expect("the audio case");
    let media = MediaInput {
        audio: vec![std::fs::read(fixture("audio", "lfm3omni_test.wav")).expect("wav")],
        ..MediaInput::default()
    };
    let mut model = Model::new(instance).expect("build the forward runtime");
    check_case(
        &mut model,
        &tokenizer,
        &case,
        media,
        start,
        audio_token_id,
        end,
    );
}

#[test]
fn a_tower_the_build_lacks_is_refused_at_the_request() {
    let media = MediaInput {
        images: vec![std::fs::read(fixture("vision", "lfm3vl_test_256.png")).expect("image")],
        ..MediaInput::default()
    };

    // A container that declares a vision encoder this build does not construct
    // still loads, and the request is refused by model and tower.
    let Some((instance, tokenizer)) = load("gemma-4-E2B-it.k4.mcf") else {
        return;
    };
    assert!(
        instance.declared_towers.contains(&Tower::Vision),
        "Gemma 4 declares a vision encoder"
    );
    let mut encode = encoder(&tokenizer);
    let error = expand_prompt(&instance, &media, &[1, 2], &mut encode)
        .expect_err("this build has no Gemma 4 vision tower")
        .to_string();
    println!("declared but not built: {error}");
    assert!(
        error.contains("gemma4") && error.contains("vision tower declared but not built"),
        "unexpected refusal: {error}"
    );

    // A model with no vision tower at all answers the same request differently.
    let Some((instance, tokenizer)) = load("Qwen3-0.6B.k4.mcf") else {
        return;
    };
    let mut encode = encoder(&tokenizer);
    let error = expand_prompt(&instance, &media, &[1, 2], &mut encode)
        .expect_err("a text-only model has no vision tower")
        .to_string();
    println!("no tower at all: {error}");
    assert!(
        error.contains("no vision tower"),
        "unexpected refusal: {error}"
    );
}

/// A text prompt's prefill is unchanged by the splice machinery: the same tokens
/// with no override on any position produce the same logits bit for bit.
#[test]
fn an_all_text_splice_matches_the_text_prefill() {
    let Some((instance, _tokenizer)) = load("LFM3-VL-2B.mcf") else {
        return;
    };
    let case = reference("vision", "lfm3vl_reference.json")
        .cases
        .into_iter()
        .find(|case| case.name == "text_only")
        .expect("the text-only case");
    let rows = vec![None; case.tokens.len()];
    let mut model = Model::new(instance).expect("build the forward runtime");
    let spliced = model
        .prefill_embeds(&case.tokens, &rows)
        .expect("prefill with no overrides");
    model.reset();
    let plain = model.prefill(&case.tokens).expect("prefill the text");
    let diff = spliced
        .iter()
        .zip(&plain)
        .map(|(a, b)| (a - b).abs())
        .fold(0.0f32, f32::max);
    println!(
        "text prompt: {} token(s), logits max|diff| {diff:e} against the plain prefill",
        case.tokens.len()
    );
    assert_eq!(diff, 0.0, "an all-text splice must change nothing");
}
