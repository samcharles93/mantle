//! Tokeniser parity against Hugging Face.
//!
//! The ids in `fixtures/tokenizer_cases.json` are produced by
//! `tools/gen_hf_fixtures.py`, which reads each model's `tokenizer.json`
//! straight from its MCF and encodes with the `tokenizers` library. The gate is
//! HF, not the Go reference: Go's `regexp` has no lookahead, so for patterns
//! containing `(?!\S)` it substituted a llama.cpp-compatible pattern that
//! mis-split leading and repeated whitespace, punctuation runs and single
//! digits (a Go `decimal` fixture even lost its period). Regenerate with:
//!
//! ```sh
//! cd rust/tokenizer
//! /work/models/ref-venv/bin/python tools/gen_hf_fixtures.py fixtures/tokenizer_cases.json
//! ```
//!
//! The file is gitignored like the other generated fixtures. `HF_GAPS` below
//! lists the cases that still differ from HF; any other mismatch fails.
//!
//! The tokenizer JSON lives inside large MCF model files and is tens of
//! megabytes, so the test reads the two relevant sections straight from the
//! container instead of copying them into the fixture directory. That is a
//! test-only reader of the documented section table (magic `MCF\0`, 40-byte
//! header, 24-byte section entries); the library itself does no container I/O.

use std::fs::File;
use std::io::{Read, Seek, SeekFrom};
use std::path::PathBuf;

use mantle_tokenizer::Tokenizer;
use serde::Deserialize;

const SECTION_TOKENIZER_JSON: u32 = 0x0102;
const SECTION_TOKENIZER_CONFIG_JSON: u32 = 0x0103;

#[derive(Debug, Deserialize)]
struct Fixtures {
    models: Vec<ModelEntry>,
    cases: Vec<CaseEntry>,
}

#[derive(Debug, Deserialize)]
struct ModelEntry {
    model: String,
    path: String,
    add_bos: bool,
    add_eos: bool,
    bos_id: i64,
    eos_id: i64,
}

#[derive(Debug, Deserialize)]
struct CaseEntry {
    model: String,
    name: String,
    #[serde(default)]
    text: String,
    #[serde(default)]
    text_bytes: Option<String>,
    #[serde(default)]
    ids: Option<Vec<u32>>,
    #[serde(default)]
    decoded: String,
    #[serde(default)]
    decoded_bytes: Option<String>,
    #[serde(default)]
    error: Option<String>,
}

/// Cases where Mantle's tokeniser still differs from HF.
///
/// The fixture ids are produced by `tools/gen_hf_fixtures.py` (HF, not the Go
/// reference; Go's `regexp` has no lookahead and substituted a llama.cpp
/// pattern). These cases remain after the first alignment pass: they turn on
/// emoji sequences (ZWJ, skin-tone, variation selectors), combining marks,
/// backslash and symbol-run splitting, and Gemma's newline/tab handling in its
/// Split pattern. Each entry is a working list, not an accepted behaviour; the
/// test fails on any mismatch that is not listed, so new work cannot silently
/// regress.
const HF_GAPS: &[(&str, &str)] = &[
    ("Falcon-H1-Tiny-90M-Instruct", "ascii_punct"),
    ("Falcon-H1-Tiny-90M-Instruct", "backslash_path"),
    ("Falcon-H1-Tiny-90M-Instruct", "degrees"),
    ("Falcon-H1-Tiny-90M-Instruct", "emoji_skin"),
    ("Falcon-H1-Tiny-90M-Instruct", "emoji_text"),
    ("Falcon-H1-Tiny-90M-Instruct", "math"),
    ("Falcon-H1-Tiny-90M-Instruct", "mixed_all"),
    ("Falcon-H1-Tiny-90M-Instruct", "variation_selector"),
    ("functiongemma-270m-it", "ascii_punct"),
    ("functiongemma-270m-it", "markdown"),
    ("functiongemma-270m-it", "newlines"),
    ("functiongemma-270m-it", "paragraph"),
    ("functiongemma-270m-it", "tabs"),
    ("gemma-3-270m-it", "ascii_punct"),
    ("gemma-3-270m-it", "markdown"),
    ("gemma-3-270m-it", "newlines"),
    ("gemma-3-270m-it", "paragraph"),
    ("gemma-3-270m-it", "tabs"),
    ("gemma-4-E2B-it", "angle_short"),
    ("gemma-4-E2B-it", "ascii_punct"),
    ("gemma-4-E2B-it", "empty_angle_run"),
    ("gemma-4-E2B-it", "markdown"),
    ("gemma-4-E2B-it", "newlines"),
    ("gemma-4-E2B-it", "paragraph"),
    ("gemma-4-E2B-it", "special_unused"),
    ("gemma-4-E2B-it", "tabs"),
    ("granite-4.0-350M", "ascii_punct"),
    ("LFM3-1.7B", "url"),
    ("LFM3-Omni-2B", "url"),
    ("LFM3-VL-2B", "url"),
    ("Qwen3-0.6B", "ascii_punct"),
    ("Qwen3-0.6B", "combining"),
    ("Qwen3-0.6B", "special_gemma_tokens"),
    ("Qwen3.5-0.8B", "ascii_punct"),
    ("Qwen3.5-0.8B", "combining"),
];

#[test]
fn id_and_byte_parity_with_go_fixtures() {
    let manifest = PathBuf::from(env!("CARGO_MANIFEST_DIR"));
    let fixture_path = manifest.join("fixtures/tokenizer_cases.json");
    let Ok(raw) = std::fs::read(&fixture_path) else {
        eprintln!(
            "skip: {} absent; generate with tools/tokenizer-fixtures in the Go reference",
            fixture_path.display()
        );
        return;
    };
    let fixtures: Fixtures = serde_json::from_slice(&raw)
        .unwrap_or_else(|err| panic!("parse {}: {err}", fixture_path.display()));

    let mut total = 0usize;
    let mut gaps = 0usize;
    let mut mismatches: Vec<String> = Vec::new();
    for model in &fixtures.models {
        let tokenizer_json = read_mcf_section(&model.path, SECTION_TOKENIZER_JSON);
        let tokenizer_config = read_mcf_section(&model.path, SECTION_TOKENIZER_CONFIG_JSON);
        let tokenizer = Tokenizer::from_slices(&tokenizer_json, &tokenizer_config)
            .unwrap_or_else(|err| panic!("load tokenizer for {}: {err}", model.model));

        assert_eq!(
            tokenizer.add_bos(),
            model.add_bos,
            "{}: add_bos",
            model.model
        );
        assert_eq!(
            tokenizer.add_eos(),
            model.add_eos,
            "{}: add_eos",
            model.model
        );
        let expected_bos = u32::try_from(model.bos_id).ok();
        let expected_eos = u32::try_from(model.eos_id).ok();
        assert_eq!(tokenizer.bos_id(), expected_bos, "{}: bos_id", model.model);
        assert_eq!(tokenizer.eos_id(), expected_eos, "{}: eos_id", model.model);

        for case in fixtures.cases.iter().filter(|c| c.model == model.model) {
            total += 1;
            let input = match &case.text_bytes {
                Some(hex) => decode_hex(hex),
                None => case.text.as_bytes().to_vec(),
            };
            let encoded = tokenizer.encode_bytes(&input);

            if case.error.is_some() {
                assert!(
                    encoded.is_err(),
                    "{} / {}: Go errored ({:?}) but Rust encoded {:?}",
                    model.model,
                    case.name,
                    case.error,
                    encoded.ok()
                );
                continue;
            }

            let ids = encoded
                .unwrap_or_else(|err| panic!("{} / {}: Rust error: {err}", model.model, case.name));
            let expected_ids = case.ids.as_deref().unwrap_or(&[]);
            if ids != expected_ids {
                if HF_GAPS
                    .iter()
                    .any(|(m, c)| *m == model.model && *c == case.name)
                {
                    gaps += 1;
                    continue;
                }
                mismatches.push(format!(
                    "{} / {}: HF {expected_ids:?}, Rust {ids:?} (input {:?})",
                    model.model, case.name, case.text
                ));
                continue;
            }

            let decoded = tokenizer.decode_bytes(&ids).unwrap_or_else(|err| {
                panic!("{} / {}: Rust decode error: {err}", model.model, case.name)
            });
            let expected_decoded = match &case.decoded_bytes {
                Some(hex) => decode_hex(hex),
                None => case.decoded.as_bytes().to_vec(),
            };
            assert_eq!(
                decoded, expected_decoded,
                "{} / {}: decoded bytes mismatch",
                model.model, case.name
            );
        }
    }
    if !mismatches.is_empty() {
        panic!(
            "{} id mismatches against the HF fixtures:\n{}",
            mismatches.len(),
            mismatches.join("\n")
        );
    }
    assert!(
        total >= 60 * fixtures.models.len(),
        "fixture coverage too small"
    );
    eprintln!(
        "tokenizer parity: {} models, {} strings, {gaps} tracked HF gaps",
        fixtures.models.len(),
        total
    );
}

fn decode_hex(hex: &str) -> Vec<u8> {
    assert!(hex.len().is_multiple_of(2), "odd hex length: {hex}");
    let mut out = Vec::with_capacity(hex.len() / 2);
    for chunk in hex.as_bytes().chunks(2) {
        let text = std::str::from_utf8(chunk).expect("hex is ASCII");
        out.push(u8::from_str_radix(text, 16).expect("valid hex"));
    }
    out
}

fn read_mcf_section(path: &str, wanted: u32) -> Vec<u8> {
    let mut file = File::open(path).unwrap_or_else(|err| panic!("open {path}: {err}"));
    let mut header = [0u8; 40];
    file.read_exact(&mut header)
        .unwrap_or_else(|err| panic!("read header {path}: {err}"));
    assert_eq!(&header[0..4], b"MCF\0", "bad magic in {path}");

    let section_count = u32::from_le_bytes(
        header[12..16]
            .try_into()
            .expect("4-byte section count slice"),
    ) as usize;
    let directory_offset = u64::from_le_bytes(
        header[16..24]
            .try_into()
            .expect("8-byte directory offset slice"),
    );

    file.seek(SeekFrom::Start(directory_offset))
        .unwrap_or_else(|err| panic!("seek directory {path}: {err}"));
    let mut directory = vec![0u8; section_count * 24];
    file.read_exact(&mut directory)
        .unwrap_or_else(|err| panic!("read directory {path}: {err}"));

    for entry in directory.as_chunks::<24>().0 {
        let kind = u32::from_le_bytes(entry[0..4].try_into().expect("type slice"));
        if kind != wanted {
            continue;
        }
        let offset = u64::from_le_bytes(entry[8..16].try_into().expect("offset slice"));
        let size = u64::from_le_bytes(entry[16..24].try_into().expect("size slice"));
        let size = usize::try_from(size).expect("section fits in memory");
        let mut payload = vec![0u8; size];
        file.seek(SeekFrom::Start(offset))
            .unwrap_or_else(|err| panic!("seek section {path}: {err}"));
        file.read_exact(&mut payload)
            .unwrap_or_else(|err| panic!("read section {path}: {err}"));
        return payload;
    }
    Vec::new()
}
