//! Tokeniser parity against Hugging Face.
//!
//! The ids in `fixtures/tokenizer_cases.json` are produced by
//! `tools/gen_hf_fixtures.py`, which reads each model's `tokenizer.json`
//! straight from its MCF and encodes with the `tokenizers` library. The gate is
//! HF (RE2-style regex engines without lookahead substitute a
//! llama.cpp-compatible pattern for `(?!\S)`, which mis-splits leading and
//! repeated whitespace, punctuation runs and single digits). Regenerate with:
//!
//! ```sh
//! cd tokenizer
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

#![cfg(feature = "full-parity")]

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

/// Cases where Mantle's tokeniser still differs from HF (currently empty:
/// 100% parity across all fixture models and strings). Any unlisted mismatch
/// or stale entry fails the test so parity can only tighten.
const HF_GAPS: &[(&str, &str)] = &[];

#[test]
fn id_and_byte_parity_with_fixtures() {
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
    let mut checked_models = 0usize;
    let mut checked_names: std::collections::BTreeSet<&str> = std::collections::BTreeSet::new();
    let mut gaps = 0usize;
    let mut active_gaps: std::collections::BTreeSet<(String, String)> =
        std::collections::BTreeSet::new();
    let mut mismatches: Vec<String> = Vec::new();
    for model in &fixtures.models {
        if !std::path::Path::new(&model.path).exists() {
            eprintln!("skip: {} not present", model.path);
            continue;
        }
        checked_models += 1;
        checked_names.insert(model.model.as_str());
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
                    active_gaps.insert((model.model.clone(), case.name.clone()));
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
    if checked_models == 0 {
        return;
    }
    assert!(total >= 60 * checked_models, "fixture coverage too small");
    let resolved_gaps: Vec<_> = HF_GAPS
        .iter()
        .filter(|(m, c)| {
            checked_names.contains(*m)
                && !active_gaps.contains(&((*m).to_string(), (*c).to_string()))
        })
        .collect();
    if !resolved_gaps.is_empty() {
        panic!("stale HF_GAPS entries that now pass: {resolved_gaps:#?}");
    }
    eprintln!("tokenizer parity: {checked_models} models, {total} strings, {gaps} tracked HF gaps");
}

#[test]
fn gemma3_and_llama32_whitespace_and_hash_merges_match_hf() {
    let mcf_dir = std::env::var_os("MANTLE_MCF_DIR")
        .map(PathBuf::from)
        .unwrap_or_else(|| PathBuf::from("/work/models/mcf"));

    let gemma3_path = mcf_dir.join("gemma-3-270m-it.mcf");
    if gemma3_path.exists() {
        let path = gemma3_path.to_str().expect("utf-8 path");
        let tok_json = read_mcf_section(path, SECTION_TOKENIZER_JSON);
        let tok_cfg = read_mcf_section(path, SECTION_TOKENIZER_CONFIG_JSON);
        let tok = Tokenizer::from_slices(&tok_json, &tok_cfg).expect("load gemma-3 tokenizer");
        assert_eq!(tok.encode_raw("\n\n").expect("encode \\n\\n"), vec![108]);
        assert_eq!(
            tok.encode_raw("\t\t").expect("encode \\t\\t"),
            vec![255_969]
        );
    }

    let llama32_path = mcf_dir.join("Llama-3.2-1B-Instruct.mcf");
    if llama32_path.exists() {
        let path = llama32_path.to_str().expect("utf-8 path");
        let tok_json = read_mcf_section(path, SECTION_TOKENIZER_JSON);
        let tok_cfg = read_mcf_section(path, SECTION_TOKENIZER_CONFIG_JSON);
        let tok = Tokenizer::from_slices(&tok_json, &tok_cfg).expect("load llama-3.2 tokenizer");
        assert_eq!(tok.encode_raw("#[").expect("encode #["), vec![13_657]);
        assert_eq!(tok.encode_raw("##").expect("encode ##"), vec![567]);
    }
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
