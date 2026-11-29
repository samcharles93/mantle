//! Pre-tokenizers (`buildHFPreTokenizer` in Go).
//!
//! Only `Split` and `Sequence` are implemented, matching the reference.
//! `ByteLevel`, `Punctuation`, `Metaspace` and friends are ignored by the Go
//! builder and are ignored here too; the byte-level transform instead happens
//! in `Encode` via `byteEncode` when `byte_fallback` is false.
//!
//! Pieces are returned owned. Go's `splitPretok` allocates fresh strings for
//! three of its four behaviours, and every downstream step either rewrites the
//! bytes (`byteEncode`) or feeds them to BPE, so borrowing would only add
//! lifetime plumbing.

use regex::Regex;

use crate::bytes::split_bytes;
use crate::error::Error;
use crate::normalizer::PatternSpec;
use crate::regex_compat;

pub enum PreTokenizer {
    /// `regexPretok`: `FindAllString` with a compiled pattern.
    Regex(Regex),
    /// `splitPretok`: `strings.Split` on a literal string plus a behaviour.
    Split {
        pattern: Vec<u8>,
        behavior: SplitBehavior,
        invert: bool,
    },
    /// `chainPretok`: feed every piece through each step in order.
    Chain(Vec<PreTokenizer>),
}

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum SplitBehavior {
    MergedWithPrevious,
    MergedWithNext,
    Isolated,
    Removed,
}

impl PreTokenizer {
    pub fn split(&self, text: &[u8]) -> Vec<Vec<u8>> {
        match self {
            Self::Regex(regex) => {
                let spans = regex_compat::find_spans(regex, text);
                spans
                    .into_iter()
                    .filter_map(|(start, end)| text.get(start..end))
                    .map(<[u8]>::to_vec)
                    .collect()
            }
            Self::Split {
                pattern,
                behavior,
                invert,
            } => {
                if pattern.is_empty() || *invert {
                    return vec![text.to_vec()];
                }
                let parts = split_bytes(text, pattern);
                if parts.len() == 1 {
                    return vec![text.to_vec()];
                }
                match behavior {
                    SplitBehavior::MergedWithPrevious => {
                        let mut out: Vec<Vec<u8>> = Vec::with_capacity(parts.len());
                        for (i, part) in parts.iter().enumerate() {
                            if i > 0
                                && let Some(previous) = out.last_mut()
                            {
                                previous.extend_from_slice(pattern);
                            }
                            out.push(part.to_vec());
                        }
                        out
                    }
                    SplitBehavior::MergedWithNext => {
                        let mut out: Vec<Vec<u8>> = Vec::with_capacity(parts.len());
                        for (i, part) in parts.iter().enumerate() {
                            if i > 0 {
                                let mut with_prefix =
                                    Vec::with_capacity(pattern.len() + part.len());
                                with_prefix.extend_from_slice(pattern);
                                with_prefix.extend_from_slice(part);
                                out.push(with_prefix);
                            } else {
                                out.push(part.to_vec());
                            }
                        }
                        out
                    }
                    SplitBehavior::Isolated => {
                        let mut out: Vec<Vec<u8>> = Vec::with_capacity(parts.len() * 2 - 1);
                        for (i, part) in parts.iter().enumerate() {
                            if i > 0 {
                                out.push(pattern.to_vec());
                            }
                            out.push(part.to_vec());
                        }
                        out
                    }
                    SplitBehavior::Removed => parts.iter().map(|part| part.to_vec()).collect(),
                }
            }
            Self::Chain(steps) => {
                let mut out: Vec<Vec<u8>> = vec![text.to_vec()];
                for step in steps {
                    let mut next: Vec<Vec<u8>> = Vec::new();
                    for piece in &out {
                        if piece.is_empty() {
                            continue;
                        }
                        next.extend(step.split(piece));
                    }
                    out = next;
                }
                if out.is_empty() {
                    vec![text.to_vec()]
                } else {
                    out
                }
            }
        }
    }
}

/// Builds a pre-tokenizer, returning `None` for unsupported types as Go does.
pub fn build(spec: &PreTokenizerSpec) -> Result<Option<PreTokenizer>, Error> {
    match spec.kind.as_str() {
        "Split" => {
            if !spec.pattern.string.is_empty() {
                return Ok(Some(PreTokenizer::Split {
                    pattern: spec.pattern.string.as_bytes().to_vec(),
                    behavior: parse_behavior(&spec.behavior),
                    invert: spec.invert,
                }));
            }
            if !spec.pattern.regex.is_empty()
                && let Some(regex) = regex_compat::compile(&spec.pattern.regex)?
            {
                return Ok(Some(PreTokenizer::Regex(regex)));
            }
            Ok(None)
        }
        "Sequence" => {
            if spec.pretokenizers.is_empty() {
                return Ok(None);
            }
            let mut chain = Vec::with_capacity(spec.pretokenizers.len());
            for sub in &spec.pretokenizers {
                if let Some(pretok) = build(sub)? {
                    chain.push(pretok);
                }
            }
            match chain.len() {
                0 => Ok(None),
                1 => Ok(chain.pop()),
                _ => Ok(Some(PreTokenizer::Chain(chain))),
            }
        }
        _ => Ok(None),
    }
}

/// `strings.ToLower(strings.TrimSpace(behavior))`, restricted to ASCII.
///
/// The comparison in Go is against ASCII literals, so ASCII lowercasing is
/// equivalent. (`strings.ToLower` differs from Rust's Unicode `to_lowercase`
/// on final sigma and dotted I; no behaviour string contains those.)
pub fn parse_behavior(raw: &str) -> SplitBehavior {
    match raw.trim().to_ascii_lowercase().as_str() {
        "mergedwithprevious" => SplitBehavior::MergedWithPrevious,
        "mergedwithnext" => SplitBehavior::MergedWithNext,
        "isolated" => SplitBehavior::Isolated,
        _ => SplitBehavior::Removed,
    }
}

#[derive(Debug, Default, serde::Deserialize)]
pub struct PreTokenizerSpec {
    #[serde(rename = "type", default)]
    pub kind: String,
    #[serde(default)]
    pub pattern: PatternSpec,
    #[serde(default)]
    pub behavior: String,
    #[serde(default)]
    pub invert: bool,
    #[serde(default)]
    pub pretokenizers: Vec<PreTokenizerSpec>,
}

#[cfg(test)]
mod tests {
    use super::*;

    fn split(pattern: &str, behavior: &str, invert: bool, text: &str) -> Vec<String> {
        let spec = PreTokenizerSpec {
            kind: "Split".into(),
            pattern: PatternSpec {
                string: pattern.into(),
                regex: String::new(),
            },
            behavior: behavior.into(),
            invert,
            pretokenizers: Vec::new(),
        };
        let pretok = build(&spec).expect("build").expect("pretokenizer");
        pretok
            .split(text.as_bytes())
            .into_iter()
            .map(|part| String::from_utf8(part).expect("UTF-8"))
            .collect()
    }

    #[test]
    fn split_behaviors_match_go() {
        assert_eq!(
            split(" ", "MergedWithPrevious", false, "a b c"),
            vec!["a ", "b ", "c"]
        );
        assert_eq!(
            split(" ", "MergedWithNext", false, "a b c"),
            vec!["a", " b", " c"]
        );
        assert_eq!(
            split(" ", "Isolated", false, "a b c"),
            vec!["a", " ", "b", " ", "c"]
        );
        assert_eq!(split(" ", "Removed", false, "a b c"), vec!["a", "b", "c"]);
    }

    #[test]
    fn invert_and_no_match_are_no_ops() {
        assert_eq!(split(" ", "Isolated", true, "a b"), vec!["a b"]);
        assert_eq!(split(" ", "Isolated", false, "ab"), vec!["ab"]);
        assert_eq!(split(" ", "Isolated", false, ""), vec![""]);
    }

    #[test]
    fn behavior_strings_are_trimmed_and_ascii_lowercased() {
        assert_eq!(
            parse_behavior(" MergedWithPrevious "),
            SplitBehavior::MergedWithPrevious
        );
        assert_eq!(parse_behavior("ISOLATED"), SplitBehavior::Isolated);
        assert_eq!(
            parse_behavior("mergedwithnext"),
            SplitBehavior::MergedWithNext
        );
        assert_eq!(parse_behavior("nonsense"), SplitBehavior::Removed);
        assert_eq!(parse_behavior(""), SplitBehavior::Removed);
    }

    #[test]
    fn sequence_chain_drops_empty_pieces_and_falls_back() {
        let spec: PreTokenizerSpec = serde_json::from_str(
            r#"{"type":"Sequence","pretokenizers":[
                {"type":"Split","pattern":{"String":" "},"behavior":"Removed"},
                {"type":"Split","pattern":{"Regex":"[0-9]"},"behavior":"Isolated"}
            ]}"#,
        )
        .expect("spec");
        let pretok = build(&spec).expect("build").expect("pretokenizer");
        let parts: Vec<String> = pretok
            .split(b"a1b 2")
            .into_iter()
            .map(|p| String::from_utf8(p).expect("UTF-8"))
            .collect();
        // The second step keeps only its matches, so letters are dropped. This
        // is Go's `regexPretok.Split` behaviour (Falcon-H1 relies on it).
        assert_eq!(parts, vec!["1", "2"]);

        // A chain whose steps match nothing returns the original text.
        let spec: PreTokenizerSpec = serde_json::from_str(
            r#"{"type":"Sequence","pretokenizers":[
                {"type":"Split","pattern":{"Regex":"q"},"behavior":"Isolated"},
                {"type":"Split","pattern":{"Regex":"z"},"behavior":"Isolated"}
            ]}"#,
        )
        .expect("spec");
        let pretok = build(&spec).expect("build").expect("pretokenizer");
        let parts: Vec<String> = pretok
            .split(b"abc")
            .into_iter()
            .map(|p| String::from_utf8(p).expect("UTF-8"))
            .collect();
        assert_eq!(parts, vec!["abc"]);
    }
}
