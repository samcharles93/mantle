//! Go-`regexp` compatibility for the patterns shipped in `tokenizer.json`.
//!
//! The `regex` crate and Go's `regexp` are both RE2-derived, but they disagree
//! on the Perl classes: Go's `\s`, `\d` and `\w` are ASCII, while the `regex`
//! crate's are Unicode by default. The tokenizer's pre-tokenizer patterns use
//! `\s` heavily, and the difference is observable on NBSP, vertical tab and
//! other Unicode spaces, so every pattern is rewritten before compilation.
//!
//! Go's `\p{L}`/`\p{N}` are Unicode categories in both engines. Case folding
//! inside `(?i:...)` is Unicode in both; no shipped model reaches that path
//! because the reference replaces such patterns first (see below).

use regex::Regex;

use crate::bytes::RuneText;
use crate::error::Error;

/// Default GPT-2-style pre-tokenizer pattern (`buildHFPattern` fallback).
pub const GPT2_PATTERN: &str = r"'s|'t|'re|'ve|'m|'ll|'d| ?\p{L}+| ?\p{N}+| ?[^\s\p{L}\p{N}]+|\s+";

/// llama.cpp-compatible pattern the Go reference substitutes for PCRE-style
/// patterns it cannot compile with Go `regexp`.
pub const LLAMA_COMPAT_PATTERN: &str = r"(?:'[sS]|'[tT]|'[rR][eE]|'[vV][eE]|'[mM]|'[lL][lL]|'[dD])|[^\r\n\p{L}\p{N}]?\p{L}+|\p{N}{1,3}| ?[^\s\p{L}\p{N}]+[\r\n]*|\s*[\r\n]+|\s+";

/// Substrings that make the Go reference swap in [`LLAMA_COMPAT_PATTERN`].
///
/// Kept byte-for-byte identical to `compileHFRegexPattern` so a model that
/// hits the same branch in Go hits it here.
const UNSUPPORTED_TOKENS: [&str; 8] = [r"(?!\S)", "(?i:", "(?=", "(?<", "(?>", r"\G", r"\A", r"\z"];

/// Compiles a Go-style pattern for the `regex` crate.
///
/// `pattern` is transformed exactly like `compileHFRegexPattern` (PCRE-feature
/// substitution first), then Go's ASCII Perl classes are expanded explicitly.
pub fn compile(pattern: &str) -> Result<Option<Regex>, Error> {
    if pattern.is_empty() {
        return Ok(None);
    }
    let rewritten = if UNSUPPORTED_TOKENS
        .iter()
        .any(|needle| pattern.contains(needle))
    {
        LLAMA_COMPAT_PATTERN
    } else {
        pattern
    };
    let translated = translate_perl_classes(rewritten);
    Regex::new(&translated)
        .map(Some)
        .map_err(|err| Error::Regex {
            pattern: pattern.to_string(),
            message: err.to_string(),
        })
}

/// Rewrites Go's ASCII Perl classes into explicit classes.
///
/// Outside a character class `\s` becomes `[\t\n\x0C\r ]`; inside one it
/// becomes `\t\n\x0C\r `. `\S` always becomes the negated class (the `regex`
/// crate accepts nested classes). `\d`, `\D`, `\w` and `\W` are handled the
/// same way. `\b`/`\B` are made ASCII-only with `(?-u:...)`, which is Go's
/// definition of a word boundary.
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
                    // Go also accepts the single-letter form `\pL`. Normalise
                    // it to the braced form the regex crate requires.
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

/// Runs a compiled regex over Go-decoded runes and returns spans in `text`.
///
/// Invalid UTF-8 bytes are presented to the engine as U+FFFD, one per byte,
/// which is what Go's `regexp` does.
pub fn find_spans(regex: &Regex, text: &[u8]) -> Vec<(usize, usize)> {
    let runes = RuneText::new(text);
    let mut spans = Vec::new();
    for m in regex.find_iter(runes.as_str()) {
        if let Some(span) = runes.span_to_orig(m.start(), m.end()) {
            spans.push(span);
        }
    }
    spans
}

/// `Regexp.ReplaceAllString` with a literal replacement.
///
/// Go expands `$1`/`$name` in the replacement template; the tokenizer's
/// normalizer content is plain text in every shipped model, and the Rust port
/// treats it literally. This is the only intentional semantic deviation on the
/// regex path, and it is unreachable for the models under test.
pub fn replace_spans(regex: &Regex, text: &[u8], replacement: &[u8]) -> Vec<u8> {
    let spans = find_spans(regex, text);
    let mut out = Vec::with_capacity(text.len());
    let mut last = 0;
    for (start, end) in spans {
        if start < last {
            continue;
        }
        out.extend_from_slice(&text[last..start]);
        out.extend_from_slice(replacement);
        last = end;
    }
    out.extend_from_slice(&text[last.min(text.len())..]);
    out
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
    fn go_whitespace_is_ascii_only() {
        let re = translated(r"[^\s\p{L}\p{N}]+|\s+");
        // Vertical tab and NBSP are not `\s` in Go, so they fall to the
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
    fn pcre_features_trigger_the_go_fallback() {
        let original = r"(?i:'s|'t|\s+(?!\S))";
        let re = compile(original).expect("compile").expect("non-empty");
        // The fallback separates the upright apostrophe contraction.
        let text = b"it's fine";
        let spans = find_spans(&re, text);
        let parts: Vec<&[u8]> = spans.iter().map(|&(s, e)| &text[s..e]).collect();
        assert_eq!(parts, vec![&b"it"[..], b"'s", b" fine"]);
    }

    #[test]
    fn invalid_utf8_matches_go_rune_error() {
        // U+FFFD is category So, so `[^\r\n\p{L}\p{N}]?\p{L}+` can absorb it
        // before a following letter, exactly as Go's regexp does.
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
        // Go's `\b` is ASCII-only, expressed with `(?-u:...)`. Greek letters
        // therefore count as non-word characters on both sides.
        let re = translated(r"\bfoo\b");
        assert_eq!(find_spans(&re, b"a foo b"), vec![(2, 5)]);
        assert_eq!(find_spans(&re, "αfooβ".as_bytes()), vec![(2, 5)]);
    }
}
