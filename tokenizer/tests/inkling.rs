//! Inkling-2-Mini tokenizer parity against Hugging Face.
//!
//! The expected ids were produced by `transformers` `AutoTokenizer` on
//! 2026-12-01 from the checkpoint's own `tokenizer.json`. The checkpoint also
//! ships `tiktoken/tokenizer.model`; that file was verified separately to hold
//! the same 200,058 entries once `tokenizer.json`'s byte-level alphabet is
//! decoded, so the two tokenizers agree on the vocabulary and `tokenizer.json`
//! (the `PreTrainedTokenizerFast` form, with its 60 added special tokens) is
//! the one the container carries.
//!
//! Skips when the checkpoint, or the packed container, is absent.

#![cfg(feature = "full-parity")]

use std::path::PathBuf;

use mantle_tokenizer::Tokenizer;
use mantle_tokenizer::from_mcf::{TokenizerPaths, load_tokenizer_bytes};

/// Encodings from `AutoTokenizer.from_pretrained("/work/models/hf_repos/Inkling-2-Mini")`.
const SAMPLES: &[(&str, &[u32])] = &[
    ("", &[]),
    ("Hello, world!", &[32269, 11, 150770, 0]),
    (
        "  leading and trailing  ",
        &[220, 154384, 149880, 162610, 279, 149859],
    ),
    (
        "café naïve résumé",
        &[85593, 149946, 5169, 290, 150182, 118188],
    ),
    (
        "日本語のテキスト",
        &[90626, 22912, 6084, 2804, 2064, 3527, 3529],
    ),
    ("emoji 😀🚀", &[40688, 220, 110689, 108185]),
    (
        "numbers 1234567890 and 3.14159",
        &[
            70633, 220, 70904, 81554, 91927, 15, 149880, 220, 18, 13, 73388, 69022,
        ],
    ),
    (
        "don't won't it's",
        &[1630, 6, 83, 153609, 6, 83, 149921, 6, 82],
    ),
    ("line\nbreak\ttab", &[909, 198, 2160, 197, 4338]),
    ("<|endoftext|>", &[199999]),
    ("<|message_user|>", &[200000]),
    (
        "The quick brown fox jumps over the lazy dog. Mantle executes models from single-file containers with explicit offsets.",
        &[
            371, 157021, 161319, 220, 32329, 160581, 82, 150053, 149876, 161703, 153350, 13, 220,
            63826, 159502, 82, 151208, 149920, 150971, 12, 1082, 177724, 149899, 160109, 153700,
            82, 13,
        ],
    ),
];

fn checkpoint() -> PathBuf {
    std::env::var_os("MANTLE_INKLING_DIR")
        .map(PathBuf::from)
        .unwrap_or_else(|| PathBuf::from("/work/models/hf_repos/Inkling-2-Mini"))
}

fn container() -> PathBuf {
    let dir = std::env::var_os("MANTLE_MCF_DIR")
        .map(PathBuf::from)
        .unwrap_or_else(|| PathBuf::from("/work/models/mcf"));
    dir.join("Inkling-2-Mini.mcf")
}

fn check(tokenizer: &Tokenizer, source: &str) {
    for (text, want) in SAMPLES {
        assert_eq!(
            tokenizer.encode(text).expect("encode"),
            *want,
            "{source}: ids for {text:?}"
        );
        assert_eq!(
            tokenizer.decode(want).expect("decode"),
            *text,
            "{source}: round trip for {text:?}"
        );
    }
}

#[test]
fn hf_tokenizer_json_matches_transformers() {
    let dir = checkpoint();
    let json_path = dir.join("tokenizer.json");
    if !json_path.exists() {
        mantle_testkit::skip!("skip: {} not present", json_path.display());
        return;
    }
    let json = std::fs::read(&json_path).expect("tokenizer.json");
    let config = std::fs::read(dir.join("tokenizer_config.json")).unwrap_or_default();
    let tokenizer = Tokenizer::from_slices(&json, &config).expect("load tokenizer");
    check(&tokenizer, "hf");
}

#[test]
fn container_tokenizer_matches_hf() {
    let path = container();
    if !path.exists() {
        mantle_testkit::skip!("skip: {} not present", path.display());
        return;
    }
    let file = mcf::File::map(&path).expect("map container");
    let paths = TokenizerPaths::default();
    let (json, config) = load_tokenizer_bytes(&file, &paths).expect("tokenizer sections");
    let dir = checkpoint();
    if dir.join("tokenizer.json").exists() {
        assert_eq!(
            json,
            std::fs::read(dir.join("tokenizer.json")).expect("hf tokenizer"),
            "the container must carry tokenizer.json unchanged"
        );
    }
    let tokenizer = Tokenizer::from_slices(&json, &config).expect("load tokenizer");
    check(&tokenizer, "container");
}
