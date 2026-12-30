//! Mistral Tekken (`tekken.json`) tokenizer loading.
//!
//! Tekken pairs a tiktoken-style base64 BPE vocabulary (`vocab`, sorted by
//! ascending merge rank) with a reserved front block of `special_tokens`
//! (`0..default_num_special_tokens`). Regular vocab ranks are truncated at
//! `default_vocab_size - default_num_special_tokens` and shifted by
//! `+ default_num_special_tokens` to yield final token IDs while preserving BPE
//! merge order.

use std::collections::{HashMap, HashSet};

use serde::Deserialize;

use crate::bpe::BpeRanks;
use crate::error::Error;
use crate::regex_compat::GPT2_PATTERN;
use crate::tiktoken::{self, RankEntry};
use crate::tokenizer::MAX_VOCAB_ID;

#[derive(Debug, Deserialize)]
struct TekkenJson {
    config: TekkenConfig,
    vocab: Vec<TekkenVocabEntry>,
    #[serde(default)]
    special_tokens: Vec<TekkenSpecialEntry>,
}

#[derive(Debug, Deserialize)]
struct TekkenConfig {
    #[serde(default)]
    pattern: String,
    #[serde(default)]
    default_vocab_size: Option<u32>,
    #[serde(default)]
    num_vocab_tokens: Option<u32>,
    #[serde(default)]
    default_num_special_tokens: u32,
}

#[derive(Debug, Deserialize)]
struct TekkenVocabEntry {
    rank: u32,
    token_bytes: String,
}

#[derive(Debug, Deserialize)]
struct TekkenSpecialEntry {
    rank: u32,
    token_str: String,
}

/// Parsed Tekken tables ready to construct a [`crate::Tokenizer`].
pub(crate) struct ParsedTekken {
    pub(crate) encoder: HashMap<String, u32>,
    pub(crate) decoder: Vec<String>,
    pub(crate) bpe_ranks: BpeRanks,
    pub(crate) pattern: String,
    pub(crate) special_entries: Vec<(Vec<u8>, u32)>,
    pub(crate) added_ids: HashSet<u32>,
}

/// Parses `tekken.json` and builds encoder, decoder, merge ranks, and special
/// token tables with regular token IDs shifted by `default_num_special_tokens`.
pub(crate) fn parse_tekken(tekken_json: &[u8]) -> Result<ParsedTekken, Error> {
    let raw: TekkenJson = serde_json::from_slice(tekken_json)?;
    let num_special = raw.config.default_num_special_tokens;
    let total_vocab = raw
        .config
        .default_vocab_size
        .or(raw.config.num_vocab_tokens)
        .ok_or(Error::LimitExceeded(
            "tekken config missing default_vocab_size",
        ))?;
    if total_vocab > MAX_VOCAB_ID.saturating_add(1) {
        return Err(Error::LimitExceeded(
            "tekken vocab size exceeds maximum vocabulary id",
        ));
    }
    let max_regular = total_vocab.saturating_sub(num_special);

    let mut entries = Vec::with_capacity(raw.vocab.len().min(max_regular as usize));
    for item in raw.vocab {
        if item.rank >= max_regular {
            continue;
        }
        let bytes = tiktoken::base64_decode(&item.token_bytes)
            .ok_or(Error::LimitExceeded("tekken token is not valid base64"))?;
        let shifted = item
            .rank
            .checked_add(num_special)
            .ok_or(Error::LimitExceeded("tekken shifted token id overflow"))?;
        entries.push(RankEntry {
            bytes,
            rank: shifted,
        });
    }

    let (mut encoder, mut decoder, bpe_ranks) = tiktoken::build_tables(&entries)?;
    let min_len = total_vocab.max(num_special) as usize;
    if decoder.len() < min_len {
        decoder
            .try_reserve_exact(min_len - decoder.len())
            .map_err(|_| Error::AllocationFailed)?;
        decoder.resize(min_len, String::new());
    }

    let mut special_entries = Vec::with_capacity(raw.special_tokens.len());
    let mut added_ids = HashSet::with_capacity(raw.special_tokens.len());
    for st in raw.special_tokens {
        if st.rank >= num_special || st.token_str.is_empty() {
            continue;
        }
        let id = st.rank;
        encoder.insert(st.token_str.clone(), id);
        decoder[id as usize] = st.token_str.clone();
        special_entries.push((st.token_str.into_bytes(), id));
        added_ids.insert(id);
    }

    let pattern = if raw.config.pattern.is_empty() {
        GPT2_PATTERN.to_string()
    } else {
        raw.config.pattern
    };

    Ok(ParsedTekken {
        encoder,
        decoder,
        bpe_ranks,
        pattern,
        special_entries,
        added_ids,
    })
}

#[cfg(test)]
mod tests {
    use crate::Tokenizer;

    fn sample_tekken_json(extra_vocab: &[(&str, u32)]) -> Vec<u8> {
        use std::fmt::Write;
        fn b64(bytes: &[u8]) -> String {
            const ALPHA: &[u8; 64] =
                b"ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/";
            let mut out = String::new();
            for chunk in bytes.chunks(3) {
                let b0 = chunk[0] as usize;
                let b1 = chunk.get(1).copied().unwrap_or(0) as usize;
                let b2 = chunk.get(2).copied().unwrap_or(0) as usize;
                out.push(ALPHA[b0 >> 2] as char);
                out.push(ALPHA[((b0 & 3) << 4) | (b1 >> 4)] as char);
                out.push(if chunk.len() > 1 {
                    ALPHA[((b1 & 0xF) << 2) | (b2 >> 6)] as char
                } else {
                    '='
                });
                out.push(if chunk.len() > 2 {
                    ALPHA[b2 & 0x3F] as char
                } else {
                    '='
                });
            }
            out
        }

        let mut vocab_entries = Vec::new();
        for b in 0u8..=u8::MAX {
            vocab_entries.push(format!(
                r#"{{"rank":{}, "token_bytes":"{}"}}"#,
                b,
                b64(&[b])
            ));
        }
        for &(tok, rank) in extra_vocab {
            let mut row = String::new();
            write!(
                row,
                r#"{{"rank":{rank}, "token_bytes":"{}"}}"#,
                b64(tok.as_bytes())
            )
            .unwrap();
            vocab_entries.push(row);
        }
        let pattern = concat!(
            r"[^\r\n\p{L}\p{N}]?[\p{Lu}\p{Lt}\p{Lm}\p{Lo}\p{M}]*[\p{Ll}\p{Lm}\p{Lo}\p{M}]+|",
            r"[^\r\n\p{L}\p{N}]?[\p{Lu}\p{Lt}\p{Lm}\p{Lo}\p{M}]+[\p{Ll}\p{Lm}\p{Lo}\p{M}]*|",
            r"\p{N}{1,3}(?=(?:\p{N}{3})*(?!\p{N}))|\p{N}{1,2}|",
            r" ?[^\s\p{L}\p{N}]+[\r\n/]*|\s*[\r\n]+|\s+(?!\S)|\s+",
        )
        .replace('\\', "\\\\");
        // Keep room for 256 byte tokens + extra_vocab, plus 1 truncated rank at 261.
        let json = format!(
            r#"{{
                "config": {{
                    "pattern": "{pattern}",
                    "default_vocab_size": 271,
                    "default_num_special_tokens": 10
                }},
                "special_tokens": [
                    {{"rank": 0, "token_str": "<unk>", "is_control": true}},
                    {{"rank": 1, "token_str": "<s>", "is_control": true}},
                    {{"rank": 2, "token_str": "</s>", "is_control": true}},
                    {{"rank": 3, "token_str": "[INST]", "is_control": true}},
                    {{"rank": 4, "token_str": "[/INST]", "is_control": true}},
                    {{"rank": 5, "token_str": "[THINK]", "is_control": false}},
                    {{"rank": 6, "token_str": "[/THINK]", "is_control": false}}
                ],
                "vocab": [{}]
            }}"#,
            vocab_entries.join(",")
        );
        json.into_bytes()
    }

    #[test]
    fn from_tekken_shifts_ranks_splits_specials_and_truncates_vocab() {
        // default_vocab_size=271, default_num_special_tokens=10 -> regular ranks < 261.
        // Byte rank r maps to ID r + 10.
        // Extra ranks: "ab" (256 -> ID 266), "abc" (257 -> ID 267),
        // "12" (258 -> ID 268), "34" (259 -> ID 269), "345" (260 -> ID 270),
        // "truncated" (261 -> dropped).
        let raw = sample_tekken_json(&[
            ("ab", 256),
            ("abc", 257),
            ("12", 258),
            ("34", 259),
            ("345", 260),
            ("truncated", 261),
        ]);
        let tok = Tokenizer::from_tekken(&raw, b"").expect("load tekken");
        assert_eq!(tok.unk_id(), Some(0));
        assert_eq!(tok.bos_id(), Some(1));
        assert_eq!(tok.eos_id(), Some(2));
        assert!(!tok.add_bos());
        assert_eq!(tok.decoder_len(), 271);
        assert_eq!(tok.token_string(5), "[THINK]");
        assert_eq!(tok.token_string(6), "[/THINK]");

        let ids = tok
            .encode("<s>[INST]abc 12345[/INST][THINK]ok[/THINK]</s>")
            .expect("encode");
        // <s>=1, [INST]=3, "abc"=267, " "=10+32=42, "12"=268, "345"=270,
        // [/INST]=4, [THINK]=5, 'o'=10+111=121, 'k'=10+107=117, [/THINK]=6, </s>=2.
        assert_eq!(ids, vec![1, 3, 267, 42, 268, 270, 4, 5, 121, 117, 6, 2]);
        assert_eq!(
            tok.decode(&ids).expect("decode"),
            "<s>[INST]abc 12345[/INST][THINK]ok[/THINK]</s>"
        );
        // "truncated" rank 261 >= 271 - 10 must be excluded (encodes as 9 single bytes).
        assert_eq!(tok.encode("truncated").expect("encode").len(), 9);
    }
}
