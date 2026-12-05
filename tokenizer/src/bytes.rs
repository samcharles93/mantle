//! Byte/rune helpers that mirror Go string behaviour.
//!
//! Go strings are byte slices. `for range` and `regexp` decode them as UTF-8
//! and turn every invalid byte into `utf8.RuneError` (U+FFFD) with width 1. The
//! tokenizer relies on that in `splitRunes`, in byte fallback, and because the
//! pre-tokenizer runs Go regexes over possibly invalid text.

use std::collections::HashMap;

/// Replacement character Go uses for an invalid byte (`utf8.RuneError`).
pub const RUNE_ERROR: char = '\u{FFFD}';

/// Decodes one Go rune from `bytes` at `offset`.
///
/// Returns the rune and its width in bytes. Invalid sequences return
/// [`RUNE_ERROR`] with width 1, matching `utf8.DecodeRune` and `for range`.
pub fn next_go_char(bytes: &[u8], offset: usize) -> (char, usize) {
    let Some(&first) = bytes.get(offset) else {
        return (RUNE_ERROR, 0);
    };
    if first < 0x80 {
        return (first as char, 1);
    }
    // Try the UTF-8 lengths that start with this leading byte and accept only a
    // slice that decodes to exactly one character. `str::from_utf8` applies the
    // same overlong/surrogate/range checks as Go's decoder.
    let max = 4.min(bytes.len().saturating_sub(offset));
    for width in 2..=max {
        let window = &bytes[offset..offset + width];
        if let Ok(text) = std::str::from_utf8(window) {
            let mut chars = text.chars();
            if let (Some(ch), None) = (chars.next(), chars.next()) {
                return (ch, width);
            }
        }
    }
    (RUNE_ERROR, 1)
}

/// Converts arbitrary bytes to a `String` using Go's `for range` semantics:
/// each invalid byte becomes U+FFFD, valid sequences are preserved.
pub fn go_lossy_string(bytes: &[u8]) -> String {
    let mut out = String::with_capacity(bytes.len());
    let mut i = 0;
    while i < bytes.len() {
        let (ch, width) = next_go_char(bytes, i);
        out.push(ch);
        i += width.max(1);
    }
    out
}

/// Maps the GPT-2 byte alphabet to Unicode code points and back.
///
/// This is `bytesToUnicode` from the Go reference, which is the standard
/// GPT-2 table: printable Latin-1 bytes keep their code point, the rest are
/// shifted into U+0100..U+01FF so every byte is a single printable character.
pub struct ByteMaps {
    encode: [char; 256],
    decode: HashMap<char, u8>,
}

impl ByteMaps {
    pub fn new() -> Self {
        let mut bs: Vec<u32> = Vec::with_capacity(256);
        bs.extend(0x21..=0x7E);
        bs.extend(0xA1..=0xAC);
        bs.extend(0xAE..=0xFF);

        let mut cs: Vec<u32> = bs.clone();
        let mut extra = 0u32;
        for byte in 0..=0xFFu32 {
            if !bs.contains(&byte) {
                bs.push(byte);
                cs.push(256 + extra);
                extra += 1;
            }
        }

        let mut encode = ['\0'; 256];
        let mut decode = HashMap::with_capacity(256);
        for (&byte, &point) in bs.iter().zip(cs.iter()) {
            // All assigned code points are <= 0x1FF, so the conversion cannot
            // fail; fall back to the replacement character rather than panic.
            let ch = char::from_u32(point).unwrap_or(RUNE_ERROR);
            encode[byte as usize] = ch;
            decode.insert(ch, byte as u8);
        }
        Self { encode, decode }
    }

    /// The mapped character for a byte (`byteEncoder` in Go).
    pub fn encode_byte(&self, byte: u8) -> char {
        self.encode[byte as usize]
    }

    /// The inverse of [`Self::encode_byte`] (`byteDecoder` in Go).
    pub fn decode_char(&self, ch: char) -> Option<u8> {
        self.decode.get(&ch).copied()
    }

    /// `byteEncode`: maps every byte of `bytes` to its printable character.
    pub fn byte_encode(&self, bytes: &[u8]) -> String {
        let mut out = String::with_capacity(bytes.len());
        for &byte in bytes {
            out.push(self.encode_byte(byte));
        }
        out
    }
}

impl Default for ByteMaps {
    fn default() -> Self {
        Self::new()
    }
}

/// A UTF-8 view of arbitrary bytes plus maps back to the original offsets.
///
/// Rust's `regex` crate needs a `&str`; Go's `regexp` accepts arbitrary bytes and
/// decodes invalid ones to U+FFFD. Building this view reproduces Go's rune
/// stream, and the offset maps translate match spans back to the original bytes.
pub struct RuneText {
    text: String,
    /// `orig_offsets[i]` is the input byte offset of the i-th rune.
    /// Length is `rune_count + 1`, with the last entry equal to `bytes.len()`.
    orig_offsets: Vec<usize>,
    /// String byte offset of each rune boundary, same shape as `orig_offsets`.
    str_offsets: Vec<usize>,
}

impl RuneText {
    pub fn new(bytes: &[u8]) -> Self {
        let mut text = String::with_capacity(bytes.len());
        let mut orig_offsets = Vec::with_capacity(bytes.len() + 1);
        let mut str_offsets = Vec::with_capacity(bytes.len() + 1);
        orig_offsets.push(0);
        str_offsets.push(0);

        let mut i = 0;
        while i < bytes.len() {
            let (ch, width) = next_go_char(bytes, i);
            let width = width.max(1);
            text.push(ch);
            i += width;
            orig_offsets.push(i);
            str_offsets.push(text.len());
        }
        Self {
            text,
            orig_offsets,
            str_offsets,
        }
    }

    pub fn as_str(&self) -> &str {
        &self.text
    }

    /// Maps a match span in `text` back to a span in the original bytes.
    /// Returns `None` if the span is not on rune boundaries (which the regex
    /// engine guarantees, so this is only a defensive check).
    pub fn span_to_orig(&self, start: usize, end: usize) -> Option<(usize, usize)> {
        let start_idx = self.str_offsets.binary_search(&start).ok()?;
        let end_idx = self.str_offsets.binary_search(&end).ok()?;
        Some((self.orig_offsets[start_idx], self.orig_offsets[end_idx]))
    }
}

/// `strings.ReplaceAll` over bytes, stopping if output would exceed `max_bytes`.
pub fn replace_all_bytes_bounded(
    haystack: &[u8],
    from: &[u8],
    to: &[u8],
    max_bytes: usize,
) -> Result<Vec<u8>, crate::error::Error> {
    if from.is_empty() || haystack.is_empty() {
        return Ok(haystack.to_vec());
    }
    let mut out = Vec::with_capacity(haystack.len().min(max_bytes));
    let mut i = 0;
    while i < haystack.len() {
        if haystack[i..].starts_with(from) {
            if out.len().saturating_add(to.len()) > max_bytes {
                return Err(crate::error::Error::LimitExceeded(
                    "replacement output exceeded safety cap",
                ));
            }
            out.extend_from_slice(to);
            i += from.len();
        } else {
            if out.len() >= max_bytes {
                return Err(crate::error::Error::LimitExceeded(
                    "replacement output exceeded safety cap",
                ));
            }
            out.push(haystack[i]);
            i += 1;
        }
    }
    Ok(out)
}

/// `strings.ReplaceAll` over bytes. `from` is never empty in the tokenizer; an
/// empty `from` returns the input unchanged rather than inventing Go's
/// rune-boundary insertion behaviour (which no caller depends on).
#[cfg(test)]
pub fn replace_all_bytes(haystack: &[u8], from: &[u8], to: &[u8]) -> Vec<u8> {
    replace_all_bytes_bounded(haystack, from, to, usize::MAX).unwrap_or_default()
}

/// `strings.Split` over bytes with a non-empty separator.
pub fn split_bytes<'a>(text: &'a [u8], sep: &[u8]) -> Vec<&'a [u8]> {
    if sep.is_empty() {
        return vec![text];
    }
    let mut parts = Vec::new();
    let mut start = 0;
    let mut i = 0;
    while i + sep.len() <= text.len() {
        if &text[i..i + sep.len()] == sep {
            parts.push(&text[start..i]);
            i += sep.len();
            start = i;
        } else {
            i += 1;
        }
    }
    parts.push(&text[start..]);
    parts
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn byte_maps_are_a_bijection() {
        let maps = ByteMaps::new();
        let mut seen = std::collections::BTreeSet::new();
        for byte in 0..=255u8 {
            let ch = maps.encode_byte(byte);
            assert!(seen.insert(ch), "duplicate mapped char for byte {byte}");
            assert_eq!(maps.decode_char(ch), Some(byte));
        }
        assert_eq!(seen.len(), 256);
        assert_eq!(maps.encode_byte(0), '\u{100}');
        // 0x20 is not in the printable ranges, so space maps to U+0120 (Ġ).
        assert_eq!(maps.encode_byte(b' '), '\u{120}');
        assert_eq!(maps.encode_byte(b'!'), '!');
        assert_eq!(maps.encode_byte(0xFF), 'ÿ');
    }

    #[test]
    fn go_char_decoding_matches_go_range() {
        // Valid sequences keep their width.
        assert_eq!(next_go_char("é".as_bytes(), 0), ('é', 2));
        assert_eq!(next_go_char("€".as_bytes(), 0), ('€', 3));
        assert_eq!(next_go_char("😀".as_bytes(), 0), ('😀', 4));
        // Invalid bytes become one U+FFFD each, width 1.
        assert_eq!(next_go_char(&[0xFF], 0), (RUNE_ERROR, 1));
        assert_eq!(next_go_char(&[0xC3], 0), (RUNE_ERROR, 1));
        assert_eq!(next_go_char(&[0x80], 0), (RUNE_ERROR, 1));
        // Overlong and surrogate encodings are rejected.
        assert_eq!(next_go_char(&[0xC0, 0xAF], 0), (RUNE_ERROR, 1));
        assert_eq!(next_go_char(&[0xED, 0xA0, 0x80], 0), (RUNE_ERROR, 1));
    }

    #[test]
    fn go_lossy_string_replaces_each_invalid_byte() {
        let text = go_lossy_string(b"a\xFFb\xC3");
        assert_eq!(text, "a\u{FFFD}b\u{FFFD}");
    }

    #[test]
    fn rune_text_maps_spans_back() {
        let input = b"a\xFFb";
        let runes = RuneText::new(input);
        assert_eq!(runes.as_str(), "a\u{FFFD}b");
        // "b" in the lossy string is the byte at original offset 2.
        let b_start = runes.as_str().len() - 1;
        assert_eq!(runes.span_to_orig(b_start, b_start + 1), Some((2, 3)));
        assert_eq!(runes.span_to_orig(0, 1), Some((0, 1)));
    }

    #[test]
    fn replace_all_is_bytewise() {
        assert_eq!(replace_all_bytes(b"a b a", b"a", b"XY"), b"XY b XY");
        assert_eq!(replace_all_bytes(b"a\xFF a", b"a", b""), b"\xFF ".to_vec());
        assert_eq!(replace_all_bytes(b"abc", b"", b"x"), b"abc");
    }

    #[test]
    fn split_is_bytewise() {
        assert_eq!(split_bytes(b"a b c", b" "), vec![&b"a"[..], b"b", b"c"]);
        assert_eq!(split_bytes(b"a  b", b" "), vec![&b"a"[..], b"", b"b"]);
        assert_eq!(split_bytes(b"", b" "), vec![&b""[..]]);
        assert_eq!(split_bytes(b"abc", b" "), vec![&b"abc"[..]]);
        assert_eq!(split_bytes(b"a::b", b"::"), vec![&b"a"[..], b"b"]);
    }
}
