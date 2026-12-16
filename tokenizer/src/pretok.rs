//! Pre-tokenizers.
//!
//! Only `Split` and `Sequence` are implemented. `ByteLevel`, `Punctuation`,
//! `Metaspace` and friends are ignored; the byte-level transform instead
//! happens in `Encode` via `byteEncode` when `byte_fallback` is false.
//!
//! Pieces are returned owned, and every downstream step either rewrites the
//! bytes (`byteEncode`) or feeds them to BPE, so borrowing would only add
//! lifetime plumbing.

use regex::Regex;

use crate::bytes::split_bytes;
use crate::error::Error;
use crate::normalizer::PatternSpec;
use crate::regex_compat;

pub enum PreTokenizer {
    /// HF `Split` with a regex pattern. `invert` keeps only the matches;
    /// otherwise the unmatched gaps take part according to `behavior`.
    Regex {
        regex: Regex,
        behavior: SplitBehavior,
        invert: bool,
    },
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
            Self::Regex {
                regex,
                behavior,
                invert,
            } => split_regex(regex, text, *behavior, *invert),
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

/// HF `Split` over regex matches: the matches and the unmatched gaps between
/// them are both pieces, merged or dropped according to `behavior`. `invert`
/// keeps only the matches. Empty pieces are dropped, as HF drops them.
fn split_regex(regex: &Regex, text: &[u8], behavior: SplitBehavior, invert: bool) -> Vec<Vec<u8>> {
    let spans = regex_compat::find_spans(regex, text);
    if invert {
        return spans
            .into_iter()
            .filter_map(|(start, end)| text.get(start..end))
            .filter(|piece| !piece.is_empty())
            .map(<[u8]>::to_vec)
            .collect();
    }
    // Ordered (is_match, range) segments.
    let mut segments: Vec<(bool, (usize, usize))> = Vec::with_capacity(spans.len() * 2 + 1);
    let mut position = 0usize;
    for (start, end) in spans {
        if start > position {
            segments.push((false, (position, start)));
        }
        segments.push((true, (start, end)));
        position = end.max(position);
    }
    if position < text.len() {
        segments.push((false, (position, text.len())));
    }
    let piece = |(start, end): (usize, usize)| text.get(start..end).map(<[u8]>::to_vec);
    let mut out: Vec<Vec<u8>> = Vec::with_capacity(segments.len());
    match behavior {
        SplitBehavior::Isolated => {
            for (_, range) in segments {
                if let Some(bytes) = piece(range).filter(|b| !b.is_empty()) {
                    out.push(bytes);
                }
            }
        }
        SplitBehavior::Removed => {
            for (is_match, range) in segments {
                if !is_match && let Some(bytes) = piece(range).filter(|b| !b.is_empty()) {
                    out.push(bytes);
                }
            }
        }
        SplitBehavior::MergedWithPrevious => {
            for (is_match, range) in segments {
                let Some(bytes) = piece(range) else { continue };
                if is_match && !bytes.is_empty() {
                    match out.last_mut() {
                        Some(previous) => previous.extend_from_slice(&bytes),
                        None => out.push(bytes),
                    }
                } else if !bytes.is_empty() {
                    out.push(bytes);
                }
            }
        }
        SplitBehavior::MergedWithNext => {
            let mut pending: Vec<u8> = Vec::new();
            for (is_match, range) in segments {
                let Some(bytes) = piece(range) else { continue };
                if is_match {
                    pending.extend_from_slice(&bytes);
                    continue;
                }
                if !pending.is_empty() {
                    let mut merged = std::mem::take(&mut pending);
                    merged.extend_from_slice(&bytes);
                    if !merged.is_empty() {
                        out.push(merged);
                    }
                } else if !bytes.is_empty() {
                    out.push(bytes);
                }
            }
            if !pending.is_empty() {
                out.push(pending);
            }
        }
    }
    if out.is_empty() {
        vec![text.to_vec()]
    } else {
        out
    }
}

const MAX_PRETOK_DEPTH: usize = 32;
const MAX_PRETOK_NODES: usize = 128;

/// Builds a pre-tokenizer, returning `None` for unsupported types.
pub fn build(spec: &PreTokenizerSpec) -> Result<Option<PreTokenizer>, Error> {
    let mut nodes = 0usize;
    build_bounded(spec, 0, &mut nodes)
}

fn build_bounded(
    spec: &PreTokenizerSpec,
    depth: usize,
    nodes: &mut usize,
) -> Result<Option<PreTokenizer>, Error> {
    if depth > MAX_PRETOK_DEPTH {
        return Err(Error::LimitExceeded(
            "pre-tokenizer nesting exceeds maximum",
        ));
    }
    *nodes += 1;
    if *nodes > MAX_PRETOK_NODES {
        return Err(Error::LimitExceeded(
            "pre-tokenizer node count exceeds maximum",
        ));
    }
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
                return Ok(Some(PreTokenizer::Regex {
                    regex,
                    behavior: parse_behavior(&spec.behavior),
                    invert: spec.invert,
                }));
            }
            Ok(None)
        }
        "Punctuation" => {
            // HF `Punctuation`: runs of Unicode punctuation (`\p{P}`) plus the
            // ASCII punctuation characters that Unicode classifies as symbols
            // (`$+<=>^`|~`), matching `char::is_ascii_punctuation || is_punctuation`.
            // Non-ASCII symbols (emojis, degree sign, math operators) stay
            // outside this class.
            let contiguous = spec.behavior.eq_ignore_ascii_case("contiguous");
            let pattern = if contiguous {
                r"[\p{P}$+<=>^`|~]+"
            } else {
                r"[\p{P}$+<=>^`|~]"
            };
            let regex = Regex::new(pattern).map_err(|err| Error::Regex {
                pattern: pattern.to_string(),
                message: err.to_string(),
            })?;
            Ok(Some(PreTokenizer::Regex {
                regex,
                behavior: split_behavior_of(spec),
                invert: false,
            }))
        }
        "Sequence" => {
            if spec.pretokenizers.is_empty() {
                return Ok(None);
            }
            let mut chain = Vec::with_capacity(spec.pretokenizers.len().min(MAX_PRETOK_NODES));
            for sub in &spec.pretokenizers {
                if let Some(pretok) = build_bounded(sub, depth + 1, nodes)? {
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

/// The piece behaviour for a spec: `Contiguous` (HF's punctuation grouping)
/// keeps every piece, like `Isolated`.
fn split_behavior_of(spec: &PreTokenizerSpec) -> SplitBehavior {
    if spec.behavior.eq_ignore_ascii_case("contiguous") {
        SplitBehavior::Isolated
    } else {
        parse_behavior(&spec.behavior)
    }
}

/// Trims whitespace and ASCII-lowercases `raw` before matching against
/// `SplitBehavior` literals.
///
/// The comparison is against ASCII literals, so ASCII lowercasing is
/// equivalent.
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
    fn split_behaviors_match_spec() {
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
        // HF `Split` keeps the unmatched gaps and the matches, so the second
        // step returns "a","1","b" for "a1b" and "2" for "2".
        assert_eq!(parts, vec!["a", "1", "b", "2"]);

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

    #[test]
    fn punctuation_splits_ascii_punct_but_keeps_non_ascii_symbols() {
        let spec: PreTokenizerSpec =
            serde_json::from_str(r#"{"type":"Punctuation","behavior":"Contiguous"}"#)
                .expect("spec");
        let pretok = build(&spec).expect("build").expect("pretokenizer");
        let split_str = |s: &str| -> Vec<String> {
            pretok
                .split(s.as_bytes())
                .into_iter()
                .map(|p| String::from_utf8(p).expect("UTF-8"))
                .collect()
        };
        // ASCII symbols (`+`, `=`) are punctuation in HF's `Punctuation`.
        assert_eq!(split_str("a+b=c"), vec!["a", "+", "b", "=", "c"]);
        // Non-ASCII symbols (`°`, `×`, emojis) stay attached to surrounding text.
        assert_eq!(split_str("20°C"), vec!["20°C"]);
        assert_eq!(split_str("3 × 4"), vec!["3 × 4"]);
        assert_eq!(split_str("👋🏽 hello"), vec!["👋🏽 hello"]);
    }
}
