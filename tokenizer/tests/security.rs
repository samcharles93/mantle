//! Adversarial tokenizer security tests: sparse vocab bombs, deep nesting,
//! and exponential replace-chain amplification.

use mantle_tokenizer::{Error, Tokenizer};

#[test]
fn sparse_huge_vocab_id_is_rejected_without_oom() {
    let json = r#"{
        "model": {
            "type": "BPE",
            "vocab": { "a": 0, "boom": 1000000000 },
            "merges": []
        }
    }"#;
    let err = Tokenizer::from_slices(json.as_bytes(), b"")
        .err()
        .expect("must reject sparse huge id");
    assert!(matches!(err, Error::LimitExceeded(_)), "{err}");
}

#[test]
fn exponential_normalizer_replace_bomb_is_bounded() {
    // 25 chained Replace("a" -> "aa") steps would expand 1 byte to 32 MiB+.
    let steps = vec![r#"{"type":"Replace","pattern":{"String":"a"},"content":"aa"}"#; 25];
    let json = format!(
        r#"{{
            "model": {{ "type": "BPE", "vocab": {{ "a": 0 }}, "merges": [] }},
            "normalizer": {{ "type": "Sequence", "normalizers": [{}] }}
        }}"#,
        steps.join(",")
    );
    let tok = Tokenizer::from_slices(json.as_bytes(), b"").expect("build");
    let err = tok
        .encode("a")
        .expect_err("must stop exponential expansion");
    assert!(matches!(err, Error::LimitExceeded(_)), "{err}");
}

#[test]
fn exponential_decoder_replace_bomb_is_bounded() {
    let steps = vec![r#"{"type":"Replace","pattern":{"String":"a"},"content":"aa"}"#; 25];
    let json = format!(
        r#"{{
            "model": {{ "type": "BPE", "vocab": {{ "a": 0 }}, "merges": [] }},
            "decoder": {{ "type": "Sequence", "decoders": [{}] }}
        }}"#,
        steps.join(",")
    );
    let tok = Tokenizer::from_slices(json.as_bytes(), b"").expect("build");
    let err = tok
        .decode_bytes(&[0])
        .expect_err("must stop decoder expansion");
    assert!(matches!(err, Error::LimitExceeded(_)), "{err}");
}

#[test]
fn deeply_nested_normalizer_sequence_is_rejected() {
    let mut node = r#"{"type":"Replace","pattern":{"String":"a"},"content":"b"}"#.to_string();
    for _ in 0..40 {
        node = format!(r#"{{"type":"Sequence","normalizers":[{node}]}}"#);
    }
    let json = format!(
        r#"{{
            "model": {{ "type": "BPE", "vocab": {{ "a": 0 }}, "merges": [] }},
            "normalizer": {node}
        }}"#
    );
    let err = Tokenizer::from_slices(json.as_bytes(), b"")
        .err()
        .expect("must reject deep nesting");
    assert!(matches!(err, Error::LimitExceeded(_)), "{err}");
}
