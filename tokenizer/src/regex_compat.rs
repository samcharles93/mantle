//! RE2-style regex compatibility for the patterns shipped in `tokenizer.json`.
//!
//! `\s`, `\d` and `\w` are kept ASCII-only (matching the RE2/tokenizer.json
//! convention) rather than the `regex` crate's Unicode default. The
//! pre-tokenizer patterns use `\s` heavily, and the difference is observable on
//! NBSP, vertical tab and other Unicode spaces, so every pattern is rewritten
//! before compilation.
//!
//! `\p{L}`/`\p{N}` remain Unicode categories, and case folding inside
//! `(?i:...)` is Unicode.

use regex::Regex;

use crate::bytes::RuneText;
use crate::error::Error;

/// Default GPT-2-style pre-tokenizer pattern (`ByteLevel { use_regex: true }`).
pub const GPT2_PATTERN: &str =
    r"'s|'t|'re|'ve|'m|'ll|'d| ?\p{L}+| ?\p{N}+| ?[^\s\p{L}\p{N}]+|\s+(?!\S)|\s+";

/// llama.cpp-compatible pattern substituted for PCRE-style patterns that lack
/// RE2 support.
pub const LLAMA_COMPAT_PATTERN: &str = r"(?:'[sS]|'[tT]|'[rR][eE]|'[vV][eE]|'[mM]|'[lL][lL]|'[dD])|[^\r\n\p{L}\p{N}]?\p{L}+|\p{N}{1,3}| ?[^\s\p{L}\p{N}]+[\r\n]*|\s*[\r\n]+|\s+";

/// Lookahead before a non-space, the trailing-whitespace idiom in the
/// GPT-4/o200k pattern family. `\s+(?!\S)` matches a whitespace run that ends
/// the text (a greedy `\s+` followed by "no non-space next" can only satisfy
/// the assertion at the end), so it rewrites to `\s+\z` and the original
/// pattern compiles with the `regex` crate.
const TRAILING_WS_LOOKAHEAD: &str = r"\s+(?!\S)";

/// Named group that replaces `\s+(?!\S)`. A greedy whitespace run followed by
/// "not a non-space" gives back one character when more text follows (the next
/// match is then ` space + word`), and the whole run at end of text. The
/// capture identifies that alternative so [`find_spans`] can adjust the span.
pub const WS_LOOKAHEAD_GROUP: &str = "__mcf_ws_lookahead";

/// Lookahead patterns used in Tekken v15 (`mistral_common`) to group digit runs
/// into chunks of 3 from the right (`1234567` -> `1`, `234`, `567`).
const DIGITS_R2L_PAIR: &str = r"\p{N}{1,3}(?=(?:\p{N}{3})*(?!\p{N}))|\p{N}{1,2}";
const DIGITS_R2L_SINGLE: &str = r"\p{N}{1,3}(?=(?:\p{N}{3})*(?!\p{N}))";

/// Named group that replaces [`DIGITS_R2L_PAIR`] / [`DIGITS_R2L_SINGLE`].
pub const DIGITS_R2L_GROUP: &str = "__mcf_digits_r2l";

/// Substrings still forcing [`LLAMA_COMPAT_PATTERN`] because RE2 lacks
/// lookaround/backtracking; the `regex` crate supports `(?i:...)`, so it is not
/// listed here.
const UNSUPPORTED_TOKENS: [&str; 6] = ["(?=", "(?<", "(?>", r"\G", r"\A", r"(?!"];

/// Compiles a pattern for the `regex` crate.
///
/// PCRE-feature substitution runs first, then ASCII Perl classes are expanded
/// explicitly.
pub fn compile(pattern: &str) -> Result<Option<Regex>, Error> {
    if pattern.is_empty() {
        return Ok(None);
    }
    let digits_rewritten = pattern
        .replace(
            DIGITS_R2L_PAIR,
            &format!(r"(?P<{DIGITS_R2L_GROUP}>\p{{N}}+)"),
        )
        .replace(
            DIGITS_R2L_SINGLE,
            &format!(r"(?P<{DIGITS_R2L_GROUP}>\p{{N}}+)"),
        );
    let lookahead_rewritten = digits_rewritten.replace(
        TRAILING_WS_LOOKAHEAD,
        &format!(r"(?P<{WS_LOOKAHEAD_GROUP}>\s+)"),
    );
    let rewritten = if UNSUPPORTED_TOKENS
        .iter()
        .any(|needle| lookahead_rewritten.contains(needle))
    {
        LLAMA_COMPAT_PATTERN
    } else {
        lookahead_rewritten.as_str()
    };
    let translated = translate_perl_classes(rewritten);
    Regex::new(&translated)
        .map(Some)
        .map_err(|err| Error::Regex {
            pattern: pattern.to_string(),
            message: err.to_string(),
        })
}

/// Rewrites ASCII Perl classes into explicit classes.
///
/// Outside a character class `\s` becomes `[\t\n\x0C\r ]`; inside one it
/// becomes `\t\n\x0C\r `. `\S` always becomes the negated class (the `regex`
/// crate accepts nested classes). `\d`, `\D`, `\w` and `\W` are handled the
/// same way. `\b`/`\B` are made ASCII-only with `(?-u:...)`.
pub fn translate_perl_classes(pattern: &str) -> String {
    let chars: Vec<char> = pattern.chars().collect();
    let mut out = String::with_capacity(pattern.len() + 32);
    let mut in_class = false;
    let mut i = 0;
    while i < chars.len() {
        let ch = chars[i];
        if ch == '\\' && i + 1 < chars.len() {
            let next = chars[i + 1];
            match next {
                's' => {
                    if in_class {
                        out.push_str(r"\t\n\x0C\r ");
                    } else {
                        out.push_str(r"[\t\n\x0C\r ]");
                    }
                    i += 2;
                }
                'S' => {
                    out.push_str(r"[^\t\n\x0C\r ]");
                    i += 2;
                }
                'd' => {
                    out.push_str(if in_class { "0-9" } else { "[0-9]" });
                    i += 2;
                }
                'D' => {
                    out.push_str("[^0-9]");
                    i += 2;
                }
                'w' => {
                    out.push_str(if in_class {
                        "0-9A-Za-z_"
                    } else {
                        "[0-9A-Za-z_]"
                    });
                    i += 2;
                }
                'W' => {
                    out.push_str("[^0-9A-Za-z_]");
                    i += 2;
                }
                'b' | 'B' => {
                    out.push_str("(?-u:\\");
                    out.push(next);
                    out.push(')');
                    i += 2;
                }
                'p' | 'P' => {
                    out.push('\\');
                    out.push(next);
                    i += 2;
                    // Single-letter `\pL` is accepted in RE2; normalise it to
                    // the braced form the regex crate requires.
                    if i < chars.len() && chars[i] != '{' {
                        out.push('{');
                        out.push(chars[i]);
                        out.push('}');
                        i += 1;
                    }
                }
                _ => {
                    out.push('\\');
                    out.push(next);
                    i += 2;
                }
            }
            continue;
        }
        if ch == '[' {
            in_class = true;
        } else if ch == ']' && in_class {
            in_class = false;
        }
        out.push(ch);
        i += 1;
    }
    out
}

/// Runs a compiled regex over lossy-decoded runes and returns spans in `text`.
///
/// Invalid UTF-8 bytes are presented to the engine as U+FFFD, one per byte.
pub fn find_spans(regex: &Regex, text: &[u8]) -> Vec<(usize, usize)> {
    let runes = RuneText::new(text);
    let haystack = runes.as_str();
    let mut spans = Vec::new();
    let needs_capture_dispatch = regex
        .capture_names()
        .any(|name| name == Some(WS_LOOKAHEAD_GROUP) || name == Some(DIGITS_R2L_GROUP));
    if !needs_capture_dispatch {
        for m in regex.find_iter(haystack) {
            if let Some(span) = runes.span_to_orig(m.start(), m.end()) {
                spans.push(span);
            }
        }
        return spans;
    }
    let mut position = 0usize;
    while position < haystack.len() {
        let Some(captures) = regex.captures_at(haystack, position) else {
            break;
        };
        let whole = captures.get(0).expect("the whole match exists");
        let (start, mut end) = (whole.start(), whole.end());
        if end <= start {
            position = if end > position { end } else { position + 1 };
            continue;
        }
        if captures.name(DIGITS_R2L_GROUP).is_some() {
            let matched = &haystack[start..end];
            let mut boundaries: Vec<usize> = matched.char_indices().map(|(i, _)| i).collect();
            let count = boundaries.len();
            boundaries.push(matched.len());
            let first = if count.is_multiple_of(3) {
                3
            } else {
                count % 3
            };
            let mut ci = 0usize;
            let mut step = first.min(count);
            while ci < count {
                let next_ci = (ci + step).min(count);
                if let Some(span) =
                    runes.span_to_orig(start + boundaries[ci], start + boundaries[next_ci])
                {
                    spans.push(span);
                }
                ci = next_ci;
                step = 3;
            }
            position = end;
            continue;
        }
        if captures.name(WS_LOOKAHEAD_GROUP).is_some() && end < haystack.len() {
            // A run of two or more gives its last character back. A single
            // character followed by text makes `\s+(?!\S)` fail in HF, where
            // the following `\s+` alternative matches the same character, so
            // the span is unchanged. Every model pattern in the corpus pairs
            // the lookahead alternative with a trailing `\s+`.
            if haystack[start..end].chars().nth(1).is_some() {
                end -= haystack[start..end]
                    .chars()
                    .next_back()
                    .map_or(1, char::len_utf8);
            }
        }
        if let Some(span) = runes.span_to_orig(start, end) {
            spans.push(span);
        }
        position = if end > position { end } else { position + 1 };
    }
    spans
}

/// `Regexp.ReplaceAllString` with a literal replacement and output byte cap.
pub fn replace_spans_bounded(
    regex: &Regex,
    text: &[u8],
    replacement: &[u8],
    max_bytes: usize,
) -> Result<Vec<u8>, Error> {
    let spans = find_spans(regex, text);
    let mut out = Vec::with_capacity(text.len().min(max_bytes));
    let mut last = 0;
    for (start, end) in spans {
        if start < last {
            continue;
        }
        let seg_len = start - last;
        if out
            .len()
            .saturating_add(seg_len)
            .saturating_add(replacement.len())
            > max_bytes
        {
            return Err(Error::LimitExceeded(
                "regex replacement output exceeded safety cap",
            ));
        }
        out.extend_from_slice(&text[last..start]);
        out.extend_from_slice(replacement);
        last = end;
    }
    let tail = &text[last.min(text.len())..];
    if out.len().saturating_add(tail.len()) > max_bytes {
        return Err(Error::LimitExceeded(
            "regex replacement output exceeded safety cap",
        ));
    }
    out.extend_from_slice(tail);
    Ok(out)
}

/// Replaces all regex matches with a literal byte slice.
///
/// Normalizer replacement content is plain text in every shipped model, so it
/// is treated literally rather than expanding `$1`/`$name` captures.
#[cfg(test)]
pub fn replace_spans(regex: &Regex, text: &[u8], replacement: &[u8]) -> Vec<u8> {
    replace_spans_bounded(regex, text, replacement, usize::MAX).unwrap_or_default()
}

#[cfg(test)]
mod tests {
    use super::*;

    fn translated(pattern: &str) -> Regex {
        compile(pattern)
            .expect("pattern compiles")
            .expect("pattern is non-empty")
    }

    #[test]
    fn ascii_whitespace_only() {
        let re = translated(r"[^\s\p{L}\p{N}]+|\s+");
        // Vertical tab and NBSP are not ASCII `\s`, so they fall to the
        // punctuation alternative on their own.
        let vt = "a\x0Bb".as_bytes();
        let spans = find_spans(&re, vt);
        assert_eq!(spans, vec![(1, 2)]);
        let nbsp = "a\u{a0}b".as_bytes();
        let spans = find_spans(&re, nbsp);
        assert_eq!(spans, vec![(1, 3)]);
        // ASCII space and newline are `\s` and merge into one run.
        let ws = b"a \n b";
        let spans = find_spans(&re, ws);
        assert_eq!(spans, vec![(1, 4)]);

        // A `\s`-only pattern must not match vertical tab or NBSP.
        let only_space = translated(r"\s+");
        assert!(find_spans(&only_space, vt).is_empty());
        assert!(find_spans(&only_space, nbsp).is_empty());
        assert_eq!(find_spans(&only_space, ws), vec![(1, 4)]);
    }

    #[test]
    fn model_patterns_compile_natively() {
        // `(?i:...)` is Rust regex syntax, and `\s+(?!\S)` rewrites to a named
        // greedy-whitespace capture, so the model's own pattern is used.
        let original = r"(?i:'s|'t|\s+(?!\S))";
        let re = compile(original).expect("compile").expect("non-empty");
        assert!(re.as_str().contains("(?i:"));
        assert!(re.as_str().contains(WS_LOOKAHEAD_GROUP));
        let text = b"it's fine";
        let spans = find_spans(&re, text);
        let parts: Vec<&[u8]> = spans.iter().map(|&(s, e)| &text[s..e]).collect();
        // The lone space is the span the trailing `\s+` alternative would take.
        assert_eq!(parts, vec![&b"'s"[..], b" "]);

        // Anything else that needs lookaround still falls back.
        let re = compile("a(?=b)").expect("compile").expect("non-empty");
        assert_eq!(re.as_str(), translated(LLAMA_COMPAT_PATTERN).as_str());

        // A realistic pattern: the letter alternative takes the second space
        // with the word, the rewritten whitespace run keeps one character back
        // when text follows, and it takes the whole run at end of text.
        let ws = translated(r"[^\r\n\p{L}\p{N}]?\p{L}+|\s+(?!\S)|\s+");
        let pieces = |text: &[u8]| -> Vec<Vec<u8>> {
            find_spans(&ws, text)
                .into_iter()
                .map(|(s, e)| text[s..e].to_vec())
                .collect()
        };
        assert_eq!(pieces(b"  x"), vec![b" ".to_vec(), b" x".to_vec()]);
        assert_eq!(pieces(b"x  "), vec![b"x".to_vec(), b"  ".to_vec()]);
    }

    #[test]
    fn invalid_utf8_maps_each_byte_to_rune_error() {
        // U+FFFD is category So, so `[^\r\n\p{L}\p{N}]?\p{L}+` absorbs it
        // before a following letter.
        let re = translated(LLAMA_COMPAT_PATTERN);
        let text = b"a\xFFb";
        let spans = find_spans(&re, text);
        let parts: Vec<&[u8]> = spans.iter().map(|&(s, e)| &text[s..e]).collect();
        assert_eq!(parts, vec![&b"a"[..], b"\xFFb"]);
    }

    #[test]
    fn unicode_letters_and_digits() {
        let re = translated(LLAMA_COMPAT_PATTERN);
        let text = "abc 你好 مرحبا 123".as_bytes();
        let spans = find_spans(&re, text);
        let parts: Vec<&[u8]> = spans.iter().map(|&(s, e)| &text[s..e]).collect();
        assert_eq!(
            parts,
            vec![
                &b"abc"[..],
                " 你好".as_bytes(),
                " مرحبا".as_bytes(),
                b" ",
                b"123"
            ]
        );
    }

    #[test]
    fn replacement_is_literal() {
        let re = translated("x+");
        assert_eq!(replace_spans(&re, b"axxbx", b"Y"), b"aYbY");
        assert_eq!(replace_spans(&re, b"axxbx", b"$1"), b"a$1b$1");
    }

    #[test]
    fn perl_classes_inside_classes_and_boundaries_compile() {
        // Nested classes are how `\s`/`\S` survive inside `[...]`.
        let re = translated(r"[\s\S]+");
        assert_eq!(find_spans(&re, b"a b"), vec![(0, 3)]);
        // `\b` is ASCII-only, expressed with `(?-u:...)`. Greek letters
        // therefore count as non-word characters on both sides.
        let re = translated(r"\bfoo\b");
        assert_eq!(find_spans(&re, b"a foo b"), vec![(2, 5)]);
        assert_eq!(find_spans(&re, "αfooβ".as_bytes()), vec![(2, 5)]);
    }

    #[test]
    fn gpt2_pattern_splits_trailing_newline_before_word() {
        let re = translated(GPT2_PATTERN);
        let pieces = |text: &[u8]| -> Vec<Vec<u8>> {
            find_spans(&re, text)
                .into_iter()
                .map(|(s, e)| text[s..e].to_vec())
                .collect()
        };
        assert_eq!(
            pieces(b"a\n\nb"),
            vec![b"a".to_vec(), b"\n".to_vec(), b"\n".to_vec(), b"b".to_vec()]
        );
        assert_eq!(pieces(b"a\n\n"), vec![b"a".to_vec(), b"\n\n".to_vec()]);
    }

    #[test]
    fn tekken_v15_pattern_compiles_natively_and_groups_digits_right_to_left() {
        let tekken_pattern = concat!(
            r"[^\r\n\p{L}\p{N}]?[\p{Lu}\p{Lt}\p{Lm}\p{Lo}\p{M}]*[\p{Ll}\p{Lm}\p{Lo}\p{M}]+|",
            r"[^\r\n\p{L}\p{N}]?[\p{Lu}\p{Lt}\p{Lm}\p{Lo}\p{M}]+[\p{Ll}\p{Lm}\p{Lo}\p{M}]*|",
            r"\p{N}{1,3}(?=(?:\p{N}{3})*(?!\p{N}))|\p{N}{1,2}|",
            r" ?[^\s\p{L}\p{N}]+[\r\n/]*|\s*[\r\n]+|\s+(?!\S)|\s+",
        );
        let re = compile(tekken_pattern)
            .expect("compile")
            .expect("non-empty");
        assert!(re.as_str().contains(DIGITS_R2L_GROUP));
        assert!(re.as_str().contains(WS_LOOKAHEAD_GROUP));
        let pieces = |text: &str| -> Vec<String> {
            find_spans(&re, text.as_bytes())
                .into_iter()
                .map(|(s, e)| text[s..e].to_string())
                .collect()
        };
        assert_eq!(pieces("1"), vec!["1"]);
        assert_eq!(pieces("12"), vec!["12"]);
        assert_eq!(pieces("123"), vec!["123"]);
        assert_eq!(pieces("1234"), vec!["1", "234"]);
        assert_eq!(pieces("12345"), vec!["12", "345"]);
        assert_eq!(pieces("123456"), vec!["123", "456"]);
        assert_eq!(pieces("1234567"), vec!["1", "234", "567"]);
        assert_eq!(
            pieces("CamelCase foo   bar 4200 a/b\n"),
            vec![
                "Camel", "Case", " foo", "  ", " bar", " ", "4", "200", " a", "/b", "\n"
            ]
        );
    }
}
