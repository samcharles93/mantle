//! Normalizers (`buildHFNormalizer` in Go).
//!
//! Only `Replace` (literal or regex pattern) and `Sequence` are implemented,
//! matching the reference. Anything else, notably `NFC`, is ignored: the
//! reference returns `nil` for it, so Qwen's `NFC` normalizer has no effect in
//! either implementation.

use regex::Regex;

use crate::bytes::replace_all_bytes_bounded;
use crate::error::Error;
use crate::regex_compat;

const MAX_NORMALIZER_DEPTH: usize = 32;
const MAX_NORMALIZER_NODES: usize = 128;
const MAX_EXPANSION_BYTES: usize = 64 << 20;

pub(crate) fn expansion_cap(input_len: usize) -> usize {
    input_len
        .saturating_mul(16)
        .saturating_add(1 << 20)
        .min(MAX_EXPANSION_BYTES)
}

pub enum Normalizer {
    ReplaceBytes { from: Vec<u8>, to: Vec<u8> },
    ReplaceRegex { regex: Regex, to: Vec<u8> },
    Chain(Vec<Normalizer>),
}

impl Normalizer {
    pub fn apply(&self, text: &[u8]) -> Result<Vec<u8>, Error> {
        let cap = expansion_cap(text.len());
        self.apply_bounded(text, cap)
    }

    fn apply_bounded(&self, text: &[u8], max_bytes: usize) -> Result<Vec<u8>, Error> {
        match self {
            Self::ReplaceBytes { from, to } => replace_all_bytes_bounded(text, from, to, max_bytes),
            Self::ReplaceRegex { regex, to } => {
                regex_compat::replace_spans_bounded(regex, text, to, max_bytes)
            }
            Self::Chain(steps) => {
                let mut out = text.to_vec();
                for step in steps {
                    out = step.apply_bounded(&out, max_bytes)?;
                }
                Ok(out)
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
    let mut nodes = 0usize;
    build_bounded(spec, 0, &mut nodes)
}

fn build_bounded(
    spec: &NormalizerSpec,
    depth: usize,
    nodes: &mut usize,
) -> Result<Option<Normalizer>, Error> {
    if depth > MAX_NORMALIZER_DEPTH {
        return Err(Error::LimitExceeded("normalizer nesting exceeds maximum"));
    }
    *nodes += 1;
    if *nodes > MAX_NORMALIZER_NODES {
        return Err(Error::LimitExceeded(
            "normalizer node count exceeds maximum",
        ));
    }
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
            let mut chain = Vec::with_capacity(spec.normalizers.len().min(MAX_NORMALIZER_NODES));
            for sub in &spec.normalizers {
                if let Some(normalizer) = build_bounded(sub, depth + 1, nodes)? {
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
            n.apply("a b  c".as_bytes()).expect("apply"),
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
        assert_eq!(n.apply(b"a12b3").expect("apply"), b"aN bN ");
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
        assert_eq!(n.apply(b"a").expect("apply"), b"c");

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
        assert_eq!(n.apply(b"x1").expect("apply"), b"y1");
    }
}
