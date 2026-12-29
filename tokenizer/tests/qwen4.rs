//! Qwen4-35B-A3B tokenizer parity against Hugging Face.
//!
//! The expected ids were produced by `transformers` `AutoTokenizer` from
//! `/work/models/hf_repos/Qwen4-35B-A3B/tokenizer-compat/` (`tokenizer.json`,
//! `tokenizer_config.json`, and `chat_template.jinja`). Qwen4 ships tiktoken
//! ranks and remote Python tokenizer code at the top level and a Hugging Face
//! fast tokenizer in `tokenizer-compat/`.
//!
//! Skips when the checkpoint directory is absent.

#![cfg(feature = "full-parity")]

use std::path::PathBuf;

use mantle_tokenizer::Tokenizer;
use mantle_tokenizer::from_mcf::{TokenizerPaths, load_tokenizer_bytes};
use mcf::{File, SectionType};

/// Encodings from `AutoTokenizer.from_pretrained("/work/models/hf_repos/Qwen4-35B-A3B/tokenizer-compat")`,
/// with `add_special_tokens=False`.
const SAMPLES: &[(&str, &[u32])] = &[
    ("", &[]),
    ("The capital of France is", &[760, 6511, 314, 9338, 369]),
    ("  leading and trailing  ", &[220, 6187, 321, 26849, 256]),
    (
        "numbers 1234567890 and 3.14159",
        &[
            36142, 220, 16, 17, 18, 19, 20, 21, 22, 23, 24, 15, 321, 220, 18, 13, 16, 19, 16, 20,
            24,
        ],
    ),
    ("don't won't it's", &[14572, 914, 2677, 914, 424, 579]),
    (
        "line\nbreak\ttab\r\n  indent",
        &[1021, 198, 8689, 56196, 317, 220, 16984],
    ),
    (
        "日本語のテキスト café naïve résumé 😀🚀",
        &[
            247359, 15303, 210342, 50203, 91603, 571, 238976, 87209, 9008, 248, 222,
        ],
    ),
    (
        "fn main() {\n    let x: Vec<i32> = (0..10).map(|i| i * 2).collect();\n    println!(\"{x:?}\");\n}\n",
        &[
            8556, 1822, 363, 313, 198, 262, 1042, 830, 25, 10985, 21222, 18, 17, 29, 283, 318, 15,
            486, 16, 15, 553, 2117, 21729, 72, 91, 585, 348, 220, 17, 553, 16873, 2061, 198, 262,
            13356, 85871, 87, 73858, 92, 4876, 198, 92, 198,
        ],
    ),
    (
        "<|endoftext|><|im_start|>user\nhi<|im_end|>\n<|im_start|>assistant\n<think>\n</think>",
        &[
            248044, 248045, 846, 198, 5834, 248046, 198, 248045, 74455, 198, 248068, 198, 248069,
        ],
    ),
    // Output of `apply_chat_template([{"role": "user", "content": "What is the capital of France?"}],
    // tokenize=False, add_generation_prompt=True, enable_thinking=False)`.
    (
        "<|im_start|>system\nReasoning effort is set to off.<|im_end|>\n<|im_start|>user\nWhat is the capital of France?<|im_end|>\n<|im_start|>assistant\n<think></think>",
        &[
            248045, 8678, 198, 24342, 286, 4879, 369, 716, 310, 974, 13, 248046, 198, 248045, 846,
            198, 3710, 369, 279, 6511, 314, 9338, 30, 248046, 198, 248045, 74455, 198, 248068,
            248069,
        ],
    ),
];

fn checkpoint() -> PathBuf {
    std::env::var_os("MANTLE_QWEN4_DIR")
        .map(PathBuf::from)
        .unwrap_or_else(|| PathBuf::from("/work/models/hf_repos/Qwen4-35B-A3B"))
}

fn container() -> PathBuf {
    let dir = std::env::var_os("MANTLE_MCF_DIR")
        .map(PathBuf::from)
        .unwrap_or_else(|| PathBuf::from("/work/models/mcf"));
    dir.join("Qwen4-35B-A3B.nq4-32-q8.mcf")
}

fn check(tokenizer: &Tokenizer, source: &str) {
    assert!(!tokenizer.add_bos(), "{source}: add_bos");
    assert!(!tokenizer.add_eos(), "{source}: add_eos");
    assert_eq!(tokenizer.bos_id(), None, "{source}: bos_id");
    assert_eq!(tokenizer.eos_id(), Some(248046), "{source}: eos_id");
    assert_eq!(tokenizer.token_string(248044), "<|endoftext|>");
    assert_eq!(tokenizer.token_string(248046), "<|im_end|>");
    assert_eq!(
        tokenizer.encode("<|endoftext|>").expect("endoftext"),
        vec![248044],
        "{source}: <|endoftext|> id"
    );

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
fn hf_compat_tokenizer_matches_transformers() {
    let dir = checkpoint();
    let compat = dir.join("tokenizer-compat");
    let json_path = compat.join("tokenizer.json");
    if !json_path.exists() {
        mantle_testkit::skip!("skip: {} not present", json_path.display());
        return;
    }
    let json = std::fs::read(&json_path).expect("tokenizer.json");
    let config =
        std::fs::read(compat.join("tokenizer_config.json")).expect("tokenizer_config.json");
    let tokenizer = Tokenizer::from_slices(&json, &config).expect("load tokenizer");
    check(&tokenizer, "hf-compat");

    let cfg: serde_json::Value =
        serde_json::from_slice(&std::fs::read(dir.join("config.json")).expect("config.json"))
            .expect("parse config.json");
    assert_eq!(cfg["text_config"]["eos_token_id"].as_i64(), Some(248044));
    assert_eq!(cfg["text_config"]["bos_token_id"].as_i64(), Some(248044));

    let gen_cfg: serde_json::Value = serde_json::from_slice(
        &std::fs::read(dir.join("generation_config.json")).expect("generation_config.json"),
    )
    .expect("parse generation_config.json");
    let stop_ids: Vec<i64> = gen_cfg["eos_token_id"]
        .as_array()
        .expect("eos_token_id array")
        .iter()
        .map(|v| v.as_i64().expect("integer stop id"))
        .collect();
    assert_eq!(stop_ids, vec![248046, 248044]);
}

#[test]
fn container_tokenizer_and_generation_config_match_hf() {
    let path = container();
    if !path.exists() {
        mantle_testkit::skip!("skip: {} not present", path.display());
        return;
    }
    let file = File::map(&path).expect("map container");
    if let Some(gen_bytes) = file
        .read_metadata_section(SectionType::HF_GENERATION_CONFIG_JSON)
        .expect("read generation_config section")
    {
        let gen_cfg: serde_json::Value =
            serde_json::from_slice(&gen_bytes).expect("parse generation_config");
        let stop_ids: Vec<i64> = gen_cfg["eos_token_id"]
            .as_array()
            .expect("eos_token_id array")
            .iter()
            .map(|v| v.as_i64().expect("integer stop id"))
            .collect();
        assert_eq!(stop_ids, vec![248046, 248044]);
    }
    if file
        .read_metadata_section(SectionType::TOKENIZER_JSON)
        .expect("read tokenizer section")
        .is_none()
    {
        // Containers packed before tokenizer-compat support omit section 0x0102.
        return;
    }
    let (json, config) =
        load_tokenizer_bytes(&file, &TokenizerPaths::default()).expect("tokenizer sections");
    let compat_json = checkpoint().join("tokenizer-compat/tokenizer.json");
    if compat_json.exists() {
        assert_eq!(
            json,
            std::fs::read(&compat_json).expect("hf tokenizer"),
            "the container must carry tokenizer-compat/tokenizer.json unchanged"
        );
    }
    let tokenizer = Tokenizer::from_slices(&json, &config).expect("load tokenizer");
    check(&tokenizer, "container");
}
