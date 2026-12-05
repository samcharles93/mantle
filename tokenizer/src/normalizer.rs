//! Normalizers (`buildHFNormalizer` in Go).
//!
//! Only `Replace` (literal or regex pattern) and `Sequence` are implemented,
//! matching the reference. Anything else, notably `NFC`, is ignored: the
//! reference returns `nil` for it, so Qwen's `NFC` normalizer has no effect in
//! either implementation.

use regex::Regex;

use crate::bytes::replace_all_bytes;
use crate::error::Error;
use crate::regex_compat;

pub enum Normalizer {
    ReplaceBytes { from: Vec<u8>, to: Vec<u8> },
    ReplaceRegex { regex: Regex, to: Vec<u8> },
    Chain(Vec<Normalizer>),
}

impl Normalizer {
    pub fn apply(&self, text: &[u8]) -> Vec<u8> {
        match self {
            Self::ReplaceBytes { from, to } => replace_all_bytes(text, from, to),
            Self::ReplaceRegex { regex, to } => regex_compat::replace_spans(regex, text, to),
            Self::Chain(steps) => {
                let mut out = text.to_vec();
                for step in steps {
                    out = step.apply(&out);
                }
                out
            }
        }
    }
}

/// The JSON normalizer node, shared with the loader.
#[derive(Debug, Default, serde::Deserialize)]
pub struct NormalizerSpec {
    #[serde(rename = "type", default)]
    pub kind: String,
    #[serde(default)]
    pub pattern: PatternSpec,
    #[serde(default)]
    pub content: String,
    #[serde(default)]
    pub normalizers: Vec<NormalizerSpec>,
}

#[derive(Debug, Default, serde::Deserialize)]
pub struct PatternSpec {
    #[serde(rename = "String", alias = "string", default)]
    pub string: String,
    #[serde(rename = "Regex", alias = "regex", default)]
    pub regex: String,
}

/// Builds a normalizer, returning `None` for unsupported types as Go does.
pub fn build(spec: &NormalizerSpec) -> Result<Option<Normalizer>, Error> {
    match spec.kind.as_str() {
        "Replace" => {
            if !spec.pattern.string.is_empty() {
                Ok(Some(Normalizer::ReplaceBytes {
                    from: spec.pattern.string.as_bytes().to_vec(),
                    to: spec.content.as_bytes().to_vec(),
                }))
            } else if !spec.pattern.regex.is_empty() {
                match regex_compat::compile(&spec.pattern.regex)? {
                    Some(regex) => Ok(Some(Normalizer::ReplaceRegex {
                        regex,
                        to: spec.content.as_bytes().to_vec(),
                    })),
                    None => Ok(None),
                }
            } else {
                Ok(None)
            }
        }
        "Sequence" => {
            if spec.normalizers.is_empty() {
                return Ok(None);
            }
            let mut chain = Vec::with_capacity(spec.normalizers.len());
            for sub in &spec.normalizers {
                if let Some(normalizer) = build(sub)? {
                    chain.push(normalizer);
                }
            }
            if chain.is_empty() {
                Ok(None)
            } else {
                Ok(Some(Normalizer::Chain(chain)))
            }
        }
        _ => Ok(None),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn spec(json: &str) -> NormalizerSpec {
        serde_json::from_str(json).expect("normalizer json")
    }

    #[test]
    fn literal_replace_matches_strings_replace_all() {
        let n = build(&spec(
            r#"{"type":"Replace","pattern":{"String":" "},"content":"▁"}"#,
        ))
        .expect("build")
        .expect("normalizer");
        assert_eq!(
            n.apply("a b  c".as_bytes()),
            "a\u{2581}b\u{2581}\u{2581}c".as_bytes()
        );
    }

    #[test]
    fn regex_replace_is_literal() {
        let n = build(&spec(
            r#"{"type":"Replace","pattern":{"Regex":"[0-9]+"},"content":"N "}"#,
        ))
        .expect("build")
        .expect("normalizer");
        assert_eq!(n.apply(b"a12b3"), b"aN bN ");
    }

    #[test]
    fn sequence_chains_and_unsupported_types_are_none() {
        let n = build(&spec(
            r#"{"type":"Sequence","normalizers":[
                {"type":"Replace","pattern":{"String":"a"},"content":"b"},
                {"type":"NFC"},
                {"type":"Replace","pattern":{"String":"b"},"content":"c"}
            ]}"#,
        ))
        .expect("build")
        .expect("normalizer");
        assert_eq!(n.apply(b"a"), b"c");

        assert!(build(&spec(r#"{"type":"NFC"}"#)).expect("build").is_none());
        assert!(
            build(&spec(
                r#"{"type":"Sequence","normalizers":[{"type":"NFC"}]}"#
            ))
            .expect("build")
            .is_none()
        );
    }

    #[test]
    fn string_pattern_wins_over_regex() {
        let n = build(&spec(
            r#"{"type":"Replace","pattern":{"String":"x","Regex":"[0-9]"},"content":"y"}"#,
        ))
        .expect("build")
        .expect("normalizer");
        assert_eq!(n.apply(b"x1"), b"y1");
    }
}
