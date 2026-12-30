//! Tiktoken rank-file (`.model`) loading.
//!
//! A tiktoken rank file is a line-based format: each line is
//! `<base64 token bytes> <rank>`, where the rank is both the token id and the
//! BPE merge priority. Merge order is rank order: when two adjacent symbols
//! are merged, the pair whose concatenation has the lowest rank fires first.
//!
//! Tokens are arbitrary byte sequences, not Unicode strings. They are stored
//! in the `Tokenizer`'s encoder/decoder through the same `ByteMaps` GPT-2
//! byte-to-Unicode mapping the HF `tokenizer.json` path uses, so the existing
//! BPE engine, special-token splitting, and pre-tokenizer all apply unchanged.
//! Decoding maps the Unicode characters back to the original bytes.

use std::collections::HashMap;

use crate::bpe::BpeRanks;
use crate::bytes::ByteMaps;
use crate::error::Error;
use crate::tokenizer::MAX_VOCAB_ID;

/// Maximum number of rank entries accepted, as a safety bound.
const MAX_RANK_ENTRIES: usize = 4_000_000;

/// Maximum byte length of a single token in the rank file.
const MAX_TOKEN_BYTES: usize = 4_096;

/// One entry of a tiktoken rank file: the raw token bytes and their rank.
pub struct RankEntry {
    pub bytes: Vec<u8>,
    pub rank: u32,
}

/// Parses a tiktoken `.model` rank file.
///
/// Each non-empty line is `<base64> <rank>`. Lines that are empty or contain
/// only whitespace are skipped. The base64 alphabet is the standard RFC 4648
/// alphabet with padding.
pub fn parse_rank_file(data: &[u8]) -> Result<Vec<RankEntry>, Error> {
    let text = std::str::from_utf8(data)
        .map_err(|_| Error::LimitExceeded("tiktoken rank file is not valid UTF-8"))?;
    let mut entries = Vec::new();
    for line in text.lines() {
        let line = line.trim();
        if line.is_empty() {
            continue;
        }
        if entries.len() >= MAX_RANK_ENTRIES {
            return Err(Error::LimitExceeded(
                "tiktoken rank file has too many entries",
            ));
        }
        let (b64, rank_str) = line
            .split_once(' ')
            .ok_or(Error::LimitExceeded("tiktoken rank line missing rank"))?;
        let rank: u32 = rank_str
            .trim()
            .parse()
            .map_err(|_| Error::LimitExceeded("tiktoken rank is not a u32"))?;
        let bytes =
            base64_decode(b64).ok_or(Error::LimitExceeded("tiktoken token is not valid base64"))?;
        if bytes.len() > MAX_TOKEN_BYTES {
            return Err(Error::LimitExceeded(
                "tiktoken token exceeds maximum byte length",
            ));
        }
        entries.push(RankEntry { bytes, rank });
    }
    Ok(entries)
}

/// The tables built from a tiktoken rank file: `(encoder, decoder, bpe_ranks)`.
type TiktokenTables = (HashMap<String, u32>, Vec<String>, BpeRanks);

/// Builds the encoder, decoder, and BPE ranks from parsed tiktoken entries.
///
/// Returns `(encoder, decoder, bpe_ranks)` where:
/// - `encoder` maps the ByteMaps-Unicode-encoded token string to its rank (id)
/// - `decoder` maps rank to the Unicode-encoded token string (gaps are empty)
/// - `bpe_ranks` encodes merge priorities: merging symbols `a` and `b` has the
///   rank of the concatenated token `a ++ b`
pub fn build_tables(entries: &[RankEntry]) -> Result<TiktokenTables, Error> {
    let byte_maps = ByteMaps::new();
    let mut encoder: HashMap<String, u32> = HashMap::with_capacity(entries.len());
    let mut encoded: Vec<String> = Vec::with_capacity(entries.len());
    let mut bytes_to_idx: HashMap<&[u8], usize> = HashMap::with_capacity(entries.len());
    let mut max_rank: u32 = 0;
    for (idx, entry) in entries.iter().enumerate() {
        let token = byte_maps.byte_encode(&entry.bytes);
        if encoder.insert(token.clone(), entry.rank).is_some() {
            return Err(Error::LimitExceeded(
                "duplicate token in tiktoken rank file",
            ));
        }
        bytes_to_idx.insert(entry.bytes.as_slice(), idx);
        encoded.push(token);
        max_rank = max_rank.max(entry.rank);
    }

    if max_rank > MAX_VOCAB_ID {
        return Err(Error::LimitExceeded(
            "tiktoken max rank exceeds maximum vocabulary id",
        ));
    }
    let decoder_len = usize::try_from(u64::from(max_rank) + 1)
        .map_err(|_| Error::LimitExceeded("tiktoken max rank overflows decoder table"))?;
    let mut decoder: Vec<String> = Vec::new();
    decoder
        .try_reserve_exact(decoder_len)
        .map_err(|_| Error::AllocationFailed)?;
    decoder.resize(decoder_len, String::new());
    for (entry, token) in entries.iter().zip(&encoded) {
        decoder[entry.rank as usize] = token.clone();
    }

    // Build BPE merge ranks. For every token of length >= 2, every split into
    // two non-empty parts (a, b) where both a and b are themselves tokens in
    // the rank file gives a merge rule: (a, b) -> token with the token's rank.
    // The BPE engine picks the lowest-rank applicable merge at each step.
    //
    // To keep this tractable we only consider splits where both parts are
    // present in the encoder. The number of such splits per token is bounded
    // by the token length, so the total work is O(total_bytes * avg_token_len).
    let mut bpe_ranks = BpeRanks::new();
    for entry in entries {
        let bytes = &entry.bytes;
        if bytes.len() < 2 {
            continue;
        }
        for split in 1..bytes.len() {
            if let (Some(&ai), Some(&bi)) = (
                bytes_to_idx.get(&bytes[..split]),
                bytes_to_idx.get(&bytes[split..]),
            ) {
                bpe_ranks.insert(&encoded[ai], &encoded[bi], entry.rank);
            }
        }
    }

    Ok((encoder, decoder, bpe_ranks))
}

/// Decodes standard base64 (RFC 4648, with padding) into raw bytes.
/// Returns `None` on invalid input.
pub(crate) fn base64_decode(input: &str) -> Option<Vec<u8>> {
    fn val(byte: u8) -> Option<u32> {
        match byte {
            b'A'..=b'Z' => Some(u32::from(byte - b'A')),
            b'a'..=b'z' => Some(u32::from(byte - b'a') + 26),
            b'0'..=b'9' => Some(u32::from(byte - b'0') + 52),
            b'+' => Some(62),
            b'/' => Some(63),
            _ => None,
        }
    }

    let bytes = input.as_bytes();
    if bytes.is_empty() {
        return Some(Vec::new());
    }
    if !bytes.len().is_multiple_of(4) {
        return None;
    }
    let mut out = Vec::with_capacity(bytes.len() / 4 * 3);
    for chunk in bytes.chunks(4) {
        let pad = if chunk[3] == b'=' {
            if chunk[2] == b'=' { 2 } else { 1 }
        } else {
            0
        };
        let mut n: u32 = 0;
        for (i, &b) in chunk.iter().enumerate() {
            if i >= 4 - pad && b != b'=' {
                return None;
            }
            if b == b'=' {
                if i < 4 - pad {
                    return None;
                }
                n <<= 6;
            } else {
                n = (n << 6) | val(b)?;
            }
        }
        out.push((n >> 16) as u8);
        if pad < 2 {
            out.push((n >> 8) as u8);
        }
        if pad < 1 {
            out.push(n as u8);
        }
    }
    Some(out)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn base64_round_trip() {
        assert_eq!(base64_decode(""), Some(vec![]));
        assert_eq!(base64_decode("IQ=="), Some(vec![0x21]));
        assert_eq!(base64_decode("aGk="), Some(b"hi".to_vec()));
        assert_eq!(base64_decode("aGVsbG8="), Some(b"hello".to_vec()));
        assert_eq!(base64_decode("AAEC"), Some(vec![0, 1, 2]));
        assert_eq!(base64_decode("////"), Some(vec![0xFF, 0xFF, 0xFF]));
        assert_eq!(base64_decode("!!!"), None);
        assert_eq!(base64_decode("IQ="), None);
        assert_eq!(base64_decode("IQ==IQ=="), Some(vec![0x21, 0x21]));
    }

    #[test]
    fn parse_simple_rank_file() {
        let data = b"IQ== 0\nIg== 1\naGk= 100\n";
        let entries = parse_rank_file(data).expect("parse");
        assert_eq!(entries.len(), 3);
        assert_eq!(entries[0].bytes, vec![0x21]);
        assert_eq!(entries[0].rank, 0);
        assert_eq!(entries[1].bytes, vec![0x22]);
        assert_eq!(entries[1].rank, 1);
        assert_eq!(entries[2].bytes, b"hi");
        assert_eq!(entries[2].rank, 100);
    }

    #[test]
    fn parse_skips_empty_lines() {
        let data = b"IQ== 0\n\n  \nIg== 1\n";
        let entries = parse_rank_file(data).expect("parse");
        assert_eq!(entries.len(), 2);
    }

    #[test]
    fn parse_rejects_missing_rank() {
        assert!(parse_rank_file(b"IQ==\n").is_err());
    }

    #[test]
    fn parse_rejects_bad_base64() {
        assert!(parse_rank_file(b"!!! 0\n").is_err());
    }

    #[test]
    fn parse_rejects_bad_rank() {
        assert!(parse_rank_file(b"IQ== abc\n").is_err());
    }

    #[test]
    fn build_tables_single_bytes() {
        let entries = vec![
            RankEntry {
                bytes: vec![b'a'],
                rank: 0,
            },
            RankEntry {
                bytes: vec![b'b'],
                rank: 1,
            },
        ];
        let (encoder, decoder, _) = build_tables(&entries).expect("build");
        assert_eq!(encoder.get("a"), Some(&0));
        assert_eq!(encoder.get("b"), Some(&1));
        assert_eq!(decoder[0], "a");
        assert_eq!(decoder[1], "b");
    }

    #[test]
    fn build_tables_non_printable_bytes() {
        let entries = vec![
            RankEntry {
                bytes: vec![0x00],
                rank: 0,
            },
            RankEntry {
                bytes: vec![0xFF],
                rank: 1,
            },
        ];
        let (encoder, decoder, _) = build_tables(&entries).expect("build");
        let maps = ByteMaps::new();
        let expected_0 = maps.byte_encode(&[0x00]);
        let expected_ff = maps.byte_encode(&[0xFF]);
        assert_eq!(encoder.get(&expected_0), Some(&0));
        assert_eq!(encoder.get(&expected_ff), Some(&1));
        assert_eq!(decoder[0], expected_0);
        assert_eq!(decoder[1], expected_ff);
    }

    #[test]
    fn build_tables_merges_from_splits() {
        // "a"=0, "b"=1, "ab"=2: the only split of "ab" is ("a","b"), both
        // present, so a merge rule (a,b)->2 exists.
        let entries = vec![
            RankEntry {
                bytes: b"a".to_vec(),
                rank: 0,
            },
            RankEntry {
                bytes: b"b".to_vec(),
                rank: 1,
            },
            RankEntry {
                bytes: b"ab".to_vec(),
                rank: 2,
            },
        ];
        let (_, _, bpe_ranks) = build_tables(&entries).expect("build");
        assert_eq!(bpe_ranks.rank("a", "b"), Some(2));
    }

    #[test]
    fn build_tables_multi_split_merges() {
        // "abc"=3 with "a"=0, "b"=1, "c"=2, "ab"=4, "bc"=5.
        // Splits of "abc": ("a","bc") and ("ab","c"), both valid.
        let entries = vec![
            RankEntry {
                bytes: b"a".to_vec(),
                rank: 0,
            },
            RankEntry {
                bytes: b"b".to_vec(),
                rank: 1,
            },
            RankEntry {
                bytes: b"c".to_vec(),
                rank: 2,
            },
            RankEntry {
                bytes: b"abc".to_vec(),
                rank: 3,
            },
            RankEntry {
                bytes: b"ab".to_vec(),
                rank: 4,
            },
            RankEntry {
                bytes: b"bc".to_vec(),
                rank: 5,
            },
        ];
        let (_, _, bpe_ranks) = build_tables(&entries).expect("build");
        assert_eq!(bpe_ranks.rank("a", "b"), Some(4));
        assert_eq!(bpe_ranks.rank("b", "c"), Some(5));
        assert_eq!(bpe_ranks.rank("a", "bc"), Some(3));
        assert_eq!(bpe_ranks.rank("ab", "c"), Some(3));
    }

    #[test]
    fn build_tables_rejects_duplicate_tokens() {
        let entries = vec![
            RankEntry {
                bytes: b"a".to_vec(),
                rank: 0,
            },
            RankEntry {
                bytes: b"a".to_vec(),
                rank: 1,
            },
        ];
        assert!(build_tables(&entries).is_err());
    }

    // -- End-to-end tests through `Tokenizer::from_tiktoken` --

    /// Builds a small synthetic rank file covering bytes that exercise
    /// printable ASCII, non-printable bytes, and multi-byte merges.
    fn synthetic_rank_file() -> Vec<u8> {
        let mut lines = Vec::new();
        // All 256 single-byte tokens get ranks 0..255.
        for byte in 0..=255u8 {
            lines.push(format!("{} {}", base64_encode(&[byte]), byte));
        }
        // Multi-byte tokens for BPE merges.
        let merges: &[(&[u8], u32)] = &[
            (b"he", 256),
            (b"hel", 257),
            (b"hell", 258),
            (b"hello", 259),
            (b"ll", 260),
            (b"el", 261),
            (b"h", 262), // already exists as byte 0x68, skip
        ];
        for (bytes, rank) in merges {
            if bytes.len() == 1 {
                continue; // already covered by single-byte tokens
            }
            lines.push(format!("{} {}", base64_encode(bytes), rank));
        }
        lines.join("\n").into_bytes()
    }

    fn base64_encode(data: &[u8]) -> String {
        const CHARS: &[u8] = b"ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/";
        let mut out = String::new();
        for chunk in data.chunks(3) {
            let mut n: u32 = 0;
            for (i, &b) in chunk.iter().enumerate() {
                n |= u32::from(b) << (16 - i * 8);
            }
            out.push(CHARS[(n >> 18) as usize & 0x3F] as char);
            out.push(CHARS[(n >> 12) as usize & 0x3F] as char);
            if chunk.len() > 1 {
                out.push(CHARS[(n >> 6) as usize & 0x3F] as char);
            } else {
                out.push('=');
            }
            if chunk.len() > 2 {
                out.push(CHARS[n as usize & 0x3F] as char);
            } else {
                out.push('=');
            }
        }
        out
    }

    #[test]
    fn from_tiktoken_encodes_and_decodes() {
        let rank_file = synthetic_rank_file();
        let config = br#"{"eos_token":"<|endoftext|>","additional_special_tokens":["<|endoftext|>","<|im_start|>","<|im_end|>"]}"#;
        let tok = crate::Tokenizer::from_tiktoken(&rank_file, config).expect("load");

        // Special tokens are appended after the base vocab (256 + merges).
        assert_eq!(tok.eos_id(), Some(256 + 6)); // 6 multi-byte merges

        // Single characters encode to their byte rank.
        assert_eq!(tok.encode_raw("a").expect("encode"), vec![b'a' as u32]);
        assert_eq!(tok.encode_raw("h").expect("encode"), vec![b'h' as u32]);

        // "hello" should merge through the BPE ranks.
        let ids = tok.encode_raw("hello").expect("encode hello");
        assert!(!ids.is_empty());
        let decoded = tok.decode(&ids).expect("decode");
        assert_eq!(decoded, "hello");
    }

    #[test]
    fn from_tiktoken_special_tokens_split() {
        let rank_file = synthetic_rank_file();
        let config = br#"{"additional_special_tokens":["<|im_start|>","<|im_end|>"]}"#;
        let tok = crate::Tokenizer::from_tiktoken(&rank_file, config).expect("load");

        let ids = tok.encode_raw("hi<|im_start|>there").expect("encode");
        // "hi" encodes as bytes, then the special token, then "there".
        assert!(ids.len() > 3);
        let has_special = ids.iter().any(|&id| tok.token_string(id) == "<|im_start|>");
        assert!(has_special, "special token should appear in output");
    }

    #[test]
    fn from_tiktoken_round_trip_arbitrary_bytes() {
        let rank_file = synthetic_rank_file();
        let tok = crate::Tokenizer::from_tiktoken(&rank_file, b"{}").expect("load");

        // All 256 byte values should round-trip.
        let all_bytes: Vec<u8> = (0..=255).collect();
        let ids = tok.encode_bytes_raw(&all_bytes).expect("encode bytes");
        let decoded = tok.decode_bytes(&ids).expect("decode bytes");
        assert_eq!(decoded, all_bytes);
    }

    #[test]
    fn from_tiktoken_with_pretokenize_regex() {
        let rank_file = synthetic_rank_file();
        let config = br#"{"pretokenize_regex":"\\p{L}+|\\p{N}+|[^\\s\\p{L}\\p{N}]+"}"#;
        let tok = crate::Tokenizer::from_tiktoken(&rank_file, config).expect("load");

        let ids = tok.encode_raw("hello123").expect("encode");
        let decoded = tok.decode(&ids).expect("decode");
        assert_eq!(decoded, "hello123");
    }

    #[test]
    fn from_tiktoken_explicit_special_ids() {
        let rank_file = synthetic_rank_file();
        let config = br#"{
            "eos_token":"<|endoftext|>",
            "eos_token_id":300,
            "additional_special_tokens":["<|im_start|>"]
        }"#;
        let tok = crate::Tokenizer::from_tiktoken(&rank_file, config).expect("load");
        assert_eq!(tok.eos_id(), Some(300));
        assert_eq!(tok.token_string(300), "<|endoftext|>");
    }

    #[test]
    fn unicode_special_tokens_decode_to_literal_bytes() {
        let rank_file = synthetic_rank_file();
        let config = "{\"eos_token\":\"<|中文|>\",\"additional_special_tokens\":[\"<|émoji🎉|>\"]}"
            .as_bytes();
        let tok = crate::Tokenizer::from_tiktoken(&rank_file, config).expect("load");

        let eos_id = tok.eos_id().expect("eos id");
        let decoded = tok.decode_bytes(&[eos_id]).expect("decode eos");
        assert_eq!(decoded, "<|中文|>".as_bytes());

        let ids = tok.encode_raw("<|émoji🎉|>").expect("encode special");
        assert_eq!(ids.len(), 1);
        let decoded = tok.decode_bytes(&ids).expect("decode special");
        assert_eq!(decoded, "<|émoji🎉|>".as_bytes());
    }

    #[test]
    fn explicit_special_id_advances_next_id_to_avoid_collision() {
        let rank_file = synthetic_rank_file();
        let config = br#"{
            "eos_token":"<|endoftext|>",
            "eos_token_id":300,
            "additional_special_tokens":["<|im_start|>","<|im_end|>"]
        }"#;
        let tok = crate::Tokenizer::from_tiktoken(&rank_file, config).expect("load");

        assert_eq!(tok.eos_id(), Some(300));
        let ids = tok.encode_raw("<|im_start|><|im_end|>").expect("encode");
        assert_eq!(ids.len(), 2);
        assert_ne!(ids[0], 300);
        assert_ne!(ids[1], 300);
        assert_ne!(ids[0], ids[1]);
        assert!(
            ids[0] > 300,
            "auto id {} should be after explicit 300",
            ids[0]
        );
        assert!(
            ids[1] > 300,
            "auto id {} should be after explicit 300",
            ids[1]
        );
    }

    #[test]
    fn tiktoken_rank_exceeding_max_vocab_id_is_rejected() {
        let mut rank_file = synthetic_rank_file();
        rank_file.extend_from_slice(b"\n");
        rank_file.extend_from_slice(
            format!("{} {}", base64_encode(b"boom"), MAX_VOCAB_ID + 1).as_bytes(),
        );
        let err = crate::Tokenizer::from_tiktoken(&rank_file, b"{}")
            .err()
            .expect("must reject rank above MAX_VOCAB_ID");
        assert!(matches!(err, crate::Error::LimitExceeded(_)), "{err}");
    }

    #[test]
    fn tiktoken_explicit_special_id_exceeding_max_vocab_id_is_rejected() {
        let rank_file = synthetic_rank_file();
        let config = format!(
            "{{\"eos_token\":\"<|endoftext|>\",\"eos_token_id\":{}}}",
            MAX_VOCAB_ID + 1
        );
        let tok = crate::Tokenizer::from_tiktoken(&rank_file, config.as_bytes()).expect("load");
        assert_eq!(
            tok.eos_id(),
            None,
            "out-of-bounds explicit id must be skipped"
        );
    }
}
