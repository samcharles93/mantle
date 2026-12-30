//! Loader, encoder and decoder (`LoadHFTokenizerBytes`, `Encode`, `Decode`).

use std::collections::{BTreeMap, HashMap, HashSet};

use regex::Regex;
use serde::Deserialize;

use crate::bpe::{BpeModel, BpeRanks};
use crate::bytes::{ByteMaps, lossy_string};
use crate::config::{RawConfig, TokenizerConfig};
use crate::error::Error;
use crate::normalizer::{self, Normalizer, NormalizerSpec};
use crate::pretok::{self, PreTokenizer, PreTokenizerSpec};
use crate::regex_compat::{self, GPT2_PATTERN};
use crate::special::{self, SpecialTrie};
use crate::tekken;
use crate::tiktoken;

/// A loaded Hugging Face BPE tokenizer.
pub struct Tokenizer {
    encoder: HashMap<String, u32>,
    /// `id -> token`; gaps and unknown ids are the empty string.
    decoder: Vec<String>,
    bpe: BpeModel,
    byte_maps: ByteMaps,
    pattern: Option<Regex>,
    pre_tokenizer: Option<PreTokenizer>,
    normalizer: Option<Normalizer>,
    decoder_replacements: Vec<(Vec<u8>, Vec<u8>)>,
    byte_fallback: bool,
    decoder_byte_fallback: bool,
    add_bos: bool,
    add_eos: bool,
    bos_id: Option<u32>,
    eos_id: Option<u32>,
    unk_id: Option<u32>,
    ignore_merges: bool,
    unnormalized_added: SpecialTrie,
    normalized_added: SpecialTrie,
    added_ids: HashSet<u32>,
}

impl Tokenizer {
    /// Port of `LoadHFTokenizerBytes`.
    ///
    /// `tokenizer_config` may be empty. A malformed config is ignored, matching
    /// the reference's `_ = json.Unmarshal`.
    pub fn from_slices(tokenizer_json: &[u8], tokenizer_config: &[u8]) -> Result<Self, Error> {
        let tj: TokenizerJson = serde_json::from_slice(tokenizer_json)?;
        if !tj.model.kind.eq_ignore_ascii_case("bpe") {
            return Err(Error::UnsupportedModel(tj.model.kind.clone()));
        }

        let (encoder, decoder) = build_encoder(&tj)?;
        let mut bpe_ranks = BpeRanks::new();
        let mut rank = 0u32;
        for (first, second) in &tj.model.merges {
            if bpe_ranks.insert(first, second, rank) {
                rank += 1;
            }
        }

        let pattern = build_pattern(tj.pre_tokenizer.as_ref())?;
        let pre_tokenizer = match tj.pre_tokenizer.as_ref() {
            Some(spec) => pretok::build(spec)?,
            None => None,
        };
        let normalizer = match tj.normalizer.as_ref() {
            Some(spec) => normalizer::build(spec)?,
            None => None,
        };
        let (decoder_replacements, decoder_byte_fallback) = match tj.decoder.as_ref() {
            Some(spec) => parse_decoder(spec)?,
            None => (Vec::new(), false),
        };

        let cfg = RawConfig::parse(tokenizer_config);
        let mut add_bos = cfg.add_bos_token.unwrap_or(false);
        let add_eos = cfg.add_eos_token.unwrap_or(false);
        // Load order differs from `ParseHFTokenizerConfigBytes`: in the loader
        // an explicit `*_token_id` overrides a resolvable token string.
        let mut bos_id = resolve_loader(&encoder, cfg.bos_token.as_deref(), cfg.bos_token_id);
        let eos_id = resolve_loader(&encoder, cfg.eos_token.as_deref(), cfg.eos_token_id);
        // A TemplateProcessing post-processor pins BOS deterministically.
        if let Some(id) = bos_id_from_template_processing(tj.post_processor.as_ref()) {
            bos_id = Some(id);
            add_bos = true;
        }
        // The loader resolves `unk` from `model.unk_token` only; the config's
        // `unk_token` feeds the special-token list via `build_specials`.
        let unk_id = tj
            .model
            .unk_token
            .as_deref()
            .filter(|token| !token.is_empty())
            .and_then(|token| encoder.get(token).copied());

        let (unnormalized_added, normalized_added, added_ids) =
            build_added_tries(&encoder, &tj.added_tokens, &cfg, normalizer.as_ref())?;

        Ok(Self {
            encoder,
            decoder,
            bpe: BpeModel::new(bpe_ranks),
            byte_maps: ByteMaps::new(),
            pattern,
            pre_tokenizer,
            normalizer,
            decoder_replacements,
            byte_fallback: tj.model.byte_fallback,
            decoder_byte_fallback,
            add_bos,
            add_eos,
            bos_id,
            eos_id,
            unk_id,
            ignore_merges: tj.model.ignore_merges,
            unnormalized_added,
            normalized_added,
            added_ids,
        })
    }

    /// Loads a tokenizer from a tiktoken `.model` rank file and a
    /// `tokenizer_config.json` payload.
    ///
    /// The rank file provides the base vocabulary and BPE merge priorities.
    /// Special tokens (BOS, EOS, additional special tokens) are appended after
    /// the highest base rank, using explicit `*_token_id` values from the
    /// config when present. The pre-tokenizer pattern comes from the config's
    /// `pretokenize_regex`, falling back to the GPT-2 pattern.
    ///
    /// Remote code (`auto_map`, `tokenization_*.py`) is never executed.
    pub fn from_tiktoken(tiktoken_model: &[u8], tokenizer_config: &[u8]) -> Result<Self, Error> {
        let entries = tiktoken::parse_rank_file(tiktoken_model)?;
        let (mut encoder, mut decoder, bpe_ranks) = tiktoken::build_tables(&entries)?;
        let byte_maps = ByteMaps::new();
        let cfg = RawConfig::parse(tokenizer_config);

        let mut next_id = u32::try_from(decoder.len())
            .map_err(|_| Error::LimitExceeded("tiktoken vocab too large for u32 ids"))?;
        let mut special_entries: Vec<(Vec<u8>, u32)> = Vec::new();
        let mut added_ids: HashSet<u32> = HashSet::new();
        let mut added_map: HashMap<String, u32> = HashMap::new();
        let mut added_entries: Vec<(u32, String)> = cfg
            .added_tokens_decoder
            .iter()
            .flatten()
            .filter_map(|(key, entry)| {
                let id = key.parse::<u32>().ok()?;
                if id > MAX_VOCAB_ID {
                    return None;
                }
                let (content, _) = entry.content_and_special();
                (!content.is_empty()).then_some((id, content.to_string()))
            })
            .collect();
        added_entries.sort_by_key(|(id, _)| *id);
        for (id, content) in added_entries {
            if id as usize >= decoder.len() {
                decoder.resize(id as usize + 1, String::new());
            }
            encoder.insert(content.clone(), id);
            decoder[id as usize] = content.clone();
            added_ids.insert(id);
            special_entries.push((content.as_bytes().to_vec(), id));
            added_map.insert(content, id);
            next_id = next_id.max(id.saturating_add(1));
        }

        let bos_id = add_tiktoken_named(
            cfg.bos_token.as_deref().unwrap_or(""),
            cfg.bos_token_id,
            &added_map,
            &mut encoder,
            &mut decoder,
            &mut next_id,
            &mut special_entries,
            &mut added_ids,
        );
        let eos_id = add_tiktoken_named(
            cfg.eos_token.as_deref().unwrap_or(""),
            cfg.eos_token_id,
            &added_map,
            &mut encoder,
            &mut decoder,
            &mut next_id,
            &mut special_entries,
            &mut added_ids,
        );
        let unk_id = add_tiktoken_named(
            cfg.unk_token.as_deref().unwrap_or(""),
            cfg.unk_token_id,
            &added_map,
            &mut encoder,
            &mut decoder,
            &mut next_id,
            &mut special_entries,
            &mut added_ids,
        );
        add_tiktoken_named(
            cfg.pad_token.as_deref().unwrap_or(""),
            cfg.pad_token_id,
            &added_map,
            &mut encoder,
            &mut decoder,
            &mut next_id,
            &mut special_entries,
            &mut added_ids,
        );
        for token in cfg.additional_special_tokens.iter().flatten() {
            add_tiktoken_named(
                token,
                None,
                &added_map,
                &mut encoder,
                &mut decoder,
                &mut next_id,
                &mut special_entries,
                &mut added_ids,
            );
        }

        let pattern = match &cfg.pretokenize_regex {
            Some(regex) if !regex.is_empty() => regex_compat::compile(regex)?,
            _ => regex_compat::compile(GPT2_PATTERN)?,
        };

        let unnormalized_added = SpecialTrie::from_entries(&special_entries);

        Ok(Self {
            encoder,
            decoder,
            bpe: BpeModel::new(bpe_ranks),
            byte_maps,
            pattern,
            pre_tokenizer: None,
            normalizer: None,
            decoder_replacements: Vec::new(),
            byte_fallback: false,
            decoder_byte_fallback: false,
            add_bos: cfg.add_bos_token.unwrap_or(false),
            add_eos: cfg.add_eos_token.unwrap_or(false),
            bos_id,
            eos_id,
            unk_id,
            ignore_merges: false,
            unnormalized_added,
            normalized_added: SpecialTrie::default(),
            added_ids,
        })
    }

    /// Loads a Mistral Tekken (`tekken.json`) tokenizer with optional
    /// `tokenizer_config.json` overrides.
    ///
    /// Regular vocab ranks are truncated to
    /// `default_vocab_size - default_num_special_tokens` and shifted by
    /// `+ default_num_special_tokens` while leaving `0..num_special` for
    /// `special_tokens`.
    pub fn from_tekken(tekken_json: &[u8], tokenizer_config: &[u8]) -> Result<Self, Error> {
        let mut parsed = tekken::parse_tekken(tekken_json)?;
        let cfg = RawConfig::parse(tokenizer_config);

        let bos_str = cfg
            .bos_token
            .as_deref()
            .filter(|s| !s.is_empty())
            .unwrap_or("<s>");
        let eos_str = cfg
            .eos_token
            .as_deref()
            .filter(|s| !s.is_empty())
            .unwrap_or("</s>");
        let unk_str = cfg
            .unk_token
            .as_deref()
            .filter(|s| !s.is_empty())
            .unwrap_or("<unk>");

        let bos_id = resolve_loader(&parsed.encoder, Some(bos_str), cfg.bos_token_id);
        let eos_id = resolve_loader(&parsed.encoder, Some(eos_str), cfg.eos_token_id);
        let unk_id = resolve_loader(&parsed.encoder, Some(unk_str), cfg.unk_token_id);

        if let Some(tokens) = &cfg.additional_special_tokens {
            let mut next_id = u32::try_from(parsed.decoder.len())
                .map_err(|_| Error::LimitExceeded("tekken vocab too large for u32 ids"))?;
            for token in tokens {
                if !token.is_empty() && !parsed.encoder.contains_key(token) {
                    add_tiktoken_special(
                        token,
                        None,
                        &mut parsed.encoder,
                        &mut parsed.decoder,
                        &mut next_id,
                        &mut parsed.special_entries,
                        &mut parsed.added_ids,
                    );
                }
            }
        }

        let pattern = match &cfg.pretokenize_regex {
            Some(regex) if !regex.is_empty() => regex_compat::compile(regex)?,
            _ => regex_compat::compile(&parsed.pattern)?,
        };
        let unnormalized_added = SpecialTrie::from_entries(&parsed.special_entries);

        Ok(Self {
            encoder: parsed.encoder,
            decoder: parsed.decoder,
            bpe: BpeModel::new(parsed.bpe_ranks),
            byte_maps: ByteMaps::new(),
            pattern,
            pre_tokenizer: None,
            normalizer: None,
            decoder_replacements: Vec::new(),
            byte_fallback: false,
            decoder_byte_fallback: false,
            add_bos: cfg.add_bos_token.unwrap_or(false),
            add_eos: cfg.add_eos_token.unwrap_or(false),
            bos_id,
            eos_id,
            unk_id,
            ignore_merges: false,
            unnormalized_added,
            normalized_added: SpecialTrie::default(),
            added_ids: parsed.added_ids,
        })
    }

    /// Dispatches a [`crate::from_mcf::TokenizerSource`] to the matching loader.
    pub fn from_source(source: &crate::from_mcf::TokenizerSource) -> Result<Self, Error> {
        match source {
            crate::from_mcf::TokenizerSource::Hf {
                tokenizer_json,
                tokenizer_config,
            } => Self::from_slices(tokenizer_json, tokenizer_config),
            crate::from_mcf::TokenizerSource::Tiktoken {
                tiktoken_model,
                tokenizer_config,
            } => Self::from_tiktoken(tiktoken_model, tokenizer_config),
            crate::from_mcf::TokenizerSource::Tekken {
                tekken_json,
                tokenizer_config,
            } => Self::from_tekken(tekken_json, tokenizer_config),
        }
    }

    /// `Encode` for a `&str`.
    pub fn encode(&self, text: &str) -> Result<Vec<u32>, Error> {
        self.encode_bytes(text.as_bytes())
    }

    /// `Encode` for a `&str` without automatically wrapping with BOS/EOS.
    pub fn encode_raw(&self, text: &str) -> Result<Vec<u32>, Error> {
        self.encode_bytes_raw(text.as_bytes())
    }

    /// `Encode` over arbitrary bytes.
    pub fn encode_bytes(&self, text: &[u8]) -> Result<Vec<u32>, Error> {
        let mut ids = self.encode_bytes_raw(text)?;
        if self.add_bos
            && let Some(bos) = self.bos_id
        {
            ids.insert(0, bos);
        }
        if self.add_eos
            && let Some(eos) = self.eos_id
        {
            ids.push(eos);
        }
        Ok(ids)
    }

    /// `Encode` over arbitrary bytes without automatically adding BOS/EOS.
    pub fn encode_bytes_raw(&self, text: &[u8]) -> Result<Vec<u32>, Error> {
        let mut ids = Vec::new();
        for part in special::split_specials(text, &self.unnormalized_added) {
            if let Some(id) = part.token_id {
                ids.push(id);
                continue;
            }

            let normalized = match &self.normalizer {
                Some(normalizer) => normalizer.apply(part.text)?,
                None => part.text.to_vec(),
            };

            for sub in special::split_specials(&normalized, &self.normalized_added) {
                if let Some(id) = sub.token_id {
                    ids.push(id);
                    continue;
                }

                let pieces = match &self.pre_tokenizer {
                    Some(pretok) => pretok.split(sub.text),
                    None => match &self.pattern {
                        Some(pattern) => {
                            let mut pieces = Vec::new();
                            for (start, end) in regex_compat::find_spans(pattern, sub.text) {
                                if let Some(piece) = sub.text.get(start..end) {
                                    pieces.push(piece.to_vec());
                                }
                            }
                            pieces
                        }
                        None => vec![sub.text.to_vec()],
                    },
                };

                for piece in pieces {
                    if piece.is_empty() {
                        continue;
                    }
                    let bpe_input = if self.byte_fallback {
                        // `splitRunes` ranges over the raw string: invalid bytes
                        // become U+FFFD before vocabulary lookup.
                        lossy_string(&piece)
                    } else {
                        self.byte_maps.byte_encode(&piece)
                    };
                    let known = self.ignore_merges && self.encoder.contains_key(&bpe_input);
                    let word = self.bpe.encode(&bpe_input, known);
                    for bpe_token in word.iter() {
                        match self.encoder.get(bpe_token.as_str()) {
                            Some(&id) => ids.push(id),
                            None if self.byte_fallback => {
                                for &byte in bpe_token.as_bytes() {
                                    let fallback = format!("<0x{byte:02X}>");
                                    match self.encoder.get(&fallback) {
                                        Some(&id) => ids.push(id),
                                        None => match self.unk_id {
                                            Some(unk) => ids.push(unk),
                                            None => {
                                                return Err(Error::UnknownByteFallbackToken(
                                                    fallback,
                                                ));
                                            }
                                        },
                                    }
                                }
                            }
                            None => match self.unk_id {
                                Some(unk) => ids.push(unk),
                                None => return Err(Error::UnknownToken(bpe_token.clone())),
                            },
                        }
                    }
                }
            }
        }

        Ok(ids)
    }

    /// `Decode`, requiring valid UTF-8. Use [`Self::decode_bytes`] to handle
    /// arbitrary bytes.
    pub fn decode(&self, ids: &[u32]) -> Result<String, Error> {
        let bytes = self.decode_bytes(ids)?;
        String::from_utf8(bytes).map_err(Error::InvalidUtf8)
    }

    /// `Decode` over arbitrary ids, returning raw bytes.
    pub fn decode_bytes(&self, ids: &[u32]) -> Result<Vec<u8>, Error> {
        let mut out: Vec<u8> = Vec::new();
        for &id in ids {
            let index = usize::try_from(id).map_err(|_| Error::TokenIdOutOfRange(id))?;
            let token = self
                .decoder
                .get(index)
                .ok_or(Error::TokenIdOutOfRange(id))?;
            let token_bytes = token.as_bytes();

            // A `<0xNN>` token is a byte, not text: HF's ByteFallback decoder
            // emits the raw byte. Added tokens (special or non-special) emit
            // their literal bytes without byte-level decoding.
            if self.decoder_byte_fallback {
                if let Some(byte) = decode_byte_fallback(token) {
                    out.push(byte);
                    continue;
                }
                out.extend_from_slice(token_bytes);
                continue;
            }
            if self.added_ids.contains(&id) {
                out.extend_from_slice(token_bytes);
                continue;
            }
            for ch in token.chars() {
                match self.byte_maps.decode_char(ch) {
                    Some(byte) => out.push(byte),
                    None => {
                        let mut buffer = [0u8; 4];
                        out.extend_from_slice(ch.encode_utf8(&mut buffer).as_bytes());
                    }
                }
            }
        }
        let max_bytes = normalizer::expansion_cap(out.len());
        for (from, to) in &self.decoder_replacements {
            if !from.is_empty() {
                out = crate::bytes::replace_all_bytes_bounded(&out, from, to, max_bytes)?;
            }
        }
        Ok(out)
    }

    /// The token string for an id, or `""` when out of range (`TokenString`).
    pub fn token_string(&self, id: u32) -> &str {
        self.decoder
            .get(id as usize)
            .map(String::as_str)
            .unwrap_or("")
    }

    pub fn add_bos(&self) -> bool {
        self.add_bos
    }

    pub fn add_eos(&self) -> bool {
        self.add_eos
    }

    pub fn bos_id(&self) -> Option<u32> {
        self.bos_id
    }

    pub fn eos_id(&self) -> Option<u32> {
        self.eos_id
    }

    pub fn unk_id(&self) -> Option<u32> {
        self.unk_id
    }

    /// Number of entries in the id-to-token table, including gaps.
    pub fn decoder_len(&self) -> usize {
        self.decoder.len()
    }

    /// Returns all added/special token strings sorted longest-first for
    /// deterministic escaping in decision prompts.
    pub fn special_tokens(&self) -> Vec<String> {
        let mut out: Vec<String> = self
            .added_ids
            .iter()
            .filter_map(|&id| self.decoder.get(id as usize).cloned())
            .filter(|s| s.len() > 1)
            .collect();
        out.sort_by(|a, b| b.len().cmp(&a.len()).then_with(|| a.cmp(b)));
        out.dedup();
        out
    }
}

impl TokenizerConfig {
    /// Port of `ParseHFTokenizerConfigBytes`.
    pub fn from_slices(tokenizer_json: &[u8], tokenizer_config: &[u8]) -> Result<Self, Error> {
        let tj: TokenizerJson = serde_json::from_slice(tokenizer_json)?;
        if !tj.model.kind.eq_ignore_ascii_case("bpe") {
            return Err(Error::UnsupportedModel(tj.model.kind.clone()));
        }
        let (encoder, decoder) = build_encoder(&tj)?;
        let cfg = RawConfig::parse(tokenizer_config);

        // In config parsing the token string is resolved before the explicit
        // id, the opposite of the loader's precedence.
        let bos_token_id = resolve_config(&encoder, cfg.bos_token.as_deref(), cfg.bos_token_id);
        let eos_token_id = resolve_config(&encoder, cfg.eos_token.as_deref(), cfg.eos_token_id);
        let pad_token_id = resolve_config(&encoder, cfg.pad_token.as_deref(), cfg.pad_token_id);
        let unk_token_id = resolve_config(&encoder, cfg.unk_token.as_deref(), cfg.unk_token_id);

        let mut out = Self {
            add_bos: cfg.add_bos_token.unwrap_or(false),
            add_eos: cfg.add_eos_token.unwrap_or(false),
            bos_token_id,
            eos_token_id,
            pad_token_id,
            unk_token_id,
            tokens: decoder,
            chat_template: cfg.chat_template.unwrap_or_default(),
        };
        if let Some(id) = bos_id_from_template_processing(tj.post_processor.as_ref()) {
            out.bos_token_id = Some(id);
            out.add_bos = true;
        }
        Ok(out)
    }

    /// The token string for an id, or `""` when out of range.
    pub fn token_string(&self, id: u32) -> &str {
        self.tokens
            .get(id as usize)
            .map(String::as_str)
            .unwrap_or("")
    }
}

#[allow(clippy::too_many_arguments)]
fn add_tiktoken_named(
    token: &str,
    explicit_id: Option<i64>,
    added_map: &HashMap<String, u32>,
    encoder: &mut HashMap<String, u32>,
    decoder: &mut Vec<String>,
    next_id: &mut u32,
    special_entries: &mut Vec<(Vec<u8>, u32)>,
    added_ids: &mut HashSet<u32>,
) -> Option<u32> {
    if token.is_empty() {
        return None;
    }
    if let Some(&id) = added_map.get(token) {
        return Some(id);
    }
    add_tiktoken_special(
        token,
        explicit_id,
        encoder,
        decoder,
        next_id,
        special_entries,
        added_ids,
    )
}

#[allow(clippy::too_many_arguments)]
fn add_tiktoken_special(
    token: &str,
    explicit_id: Option<i64>,
    encoder: &mut HashMap<String, u32>,
    decoder: &mut Vec<String>,
    next_id: &mut u32,
    special_entries: &mut Vec<(Vec<u8>, u32)>,
    added_ids: &mut HashSet<u32>,
) -> Option<u32> {
    if token.is_empty() {
        return None;
    }
    let id = match explicit_id {
        Some(raw) if raw >= 0 => {
            let id = u32::try_from(raw).ok()?;
            if id > MAX_VOCAB_ID {
                return None;
            }
            if id >= *next_id {
                *next_id = id.saturating_add(1);
            }
            id
        }
        _ => {
            let id = *next_id;
            *next_id = next_id.saturating_add(1);
            id
        }
    };
    if id > MAX_VOCAB_ID {
        return None;
    }
    if id as usize >= decoder.len() {
        decoder.resize(id as usize + 1, String::new());
    }
    encoder.insert(token.to_string(), id);
    decoder[id as usize] = token.to_string();
    special_entries.push((token.as_bytes().to_vec(), id));
    added_ids.insert(id);
    Some(id)
}

fn resolve_loader(
    encoder: &HashMap<String, u32>,
    token: Option<&str>,
    id: Option<i64>,
) -> Option<u32> {
    let mut resolved = match token {
        Some(token) if !token.is_empty() => encoder.get(token).copied(),
        _ => None,
    };
    if let Some(id) = id
        && id >= 0
    {
        resolved = u32::try_from(id).ok();
    }
    resolved
}

fn resolve_config(
    encoder: &HashMap<String, u32>,
    token: Option<&str>,
    id: Option<i64>,
) -> Option<u32> {
    if let Some(token) = token
        && !token.is_empty()
        && let Some(&found) = encoder.get(token)
    {
        return Some(found);
    }
    match id {
        Some(id) if id >= 0 => u32::try_from(id).ok(),
        _ => None,
    }
}

/// Maximum token id permitted in the dense decoder lookup table.
/// Prevents a tiny JSON containing a sparse huge id from allocating gigabytes.
pub(crate) const MAX_VOCAB_ID: u32 = 2_000_000;
const MAX_DECODER_DEPTH: usize = 32;
const MAX_DECODER_NODES: usize = 128;

fn build_encoder(tj: &TokenizerJson) -> Result<(HashMap<String, u32>, Vec<String>), Error> {
    let mut encoder: HashMap<String, u32> =
        HashMap::with_capacity(tj.model.vocab.len().saturating_add(tj.added_tokens.len()));
    for (token, &id) in &tj.model.vocab {
        encoder.insert(token.clone(), checked_id(id)?);
    }
    for added in &tj.added_tokens {
        encoder.insert(added.content.clone(), checked_id(added.id)?);
    }

    let max_id = encoder.values().copied().max();
    if let Some(max_id) = max_id
        && max_id > MAX_VOCAB_ID
    {
        return Err(Error::LimitExceeded(
            "token id exceeds maximum allowed vocabulary bound",
        ));
    }
    let len = match max_id {
        Some(max_id) => usize::try_from(u64::from(max_id) + 1)
            .map_err(|_| Error::TokenIdOverflow(i64::from(max_id)))?,
        None => 0,
    };
    let mut decoder: Vec<String> = Vec::new();
    decoder
        .try_reserve_exact(len)
        .map_err(|_| Error::AllocationFailed)?;
    decoder.resize(len, String::new());

    // Deterministic fill. No shipped tokenizer has duplicate ids; sorting by
    // id and token makes the choice reproducible (largest token wins a
    // duplicate id).
    let mut entries: Vec<(u32, &String)> = encoder.iter().map(|(token, &id)| (id, token)).collect();
    entries.sort_by(|a, b| a.0.cmp(&b.0).then_with(|| a.1.cmp(b.1)));
    for (id, token) in entries {
        if let Some(slot) = decoder.get_mut(id as usize) {
            *slot = token.clone();
        }
    }
    Ok((encoder, decoder))
}

fn checked_id(id: i64) -> Result<u32, Error> {
    if id < 0 {
        return Err(Error::NegativeTokenId(id));
    }
    u32::try_from(id).map_err(|_| Error::TokenIdOverflow(id))
}

fn build_pattern(spec: Option<&PreTokenizerSpec>) -> Result<Option<Regex>, Error> {
    let mut pattern = GPT2_PATTERN;
    if let Some(pre) = spec {
        match pre.kind.as_str() {
            "Sequence" => {
                for sub in &pre.pretokenizers {
                    if sub.kind == "Split" && !sub.pattern.regex.is_empty() {
                        pattern = sub.pattern.regex.as_str();
                        break;
                    }
                }
            }
            "Split" if !pre.pattern.regex.is_empty() => {
                pattern = pre.pattern.regex.as_str();
            }
            "Split" => {}
            _ => {}
        }
    }
    regex_compat::compile(pattern)
}

/// `(from, to)` byte replacements applied after decoding.
type DecoderReplacements = Vec<(Vec<u8>, Vec<u8>)>;

fn parse_decoder(spec: &DecoderSpec) -> Result<(DecoderReplacements, bool), Error> {
    let mut replacements = DecoderReplacements::new();
    let mut byte_fallback = false;
    let mut nodes = 0usize;
    walk_decoder(spec, 0, &mut nodes, &mut replacements, &mut byte_fallback)?;
    Ok((replacements, byte_fallback))
}

fn walk_decoder(
    spec: &DecoderSpec,
    depth: usize,
    nodes: &mut usize,
    replacements: &mut DecoderReplacements,
    byte_fallback: &mut bool,
) -> Result<(), Error> {
    if depth > MAX_DECODER_DEPTH {
        return Err(Error::LimitExceeded("decoder nesting exceeds maximum"));
    }
    *nodes += 1;
    if *nodes > MAX_DECODER_NODES {
        return Err(Error::LimitExceeded("decoder node count exceeds maximum"));
    }
    match spec.kind.as_str() {
        "Sequence" => {
            for sub in &spec.decoders {
                walk_decoder(sub, depth + 1, nodes, replacements, byte_fallback)?;
            }
        }
        "Replace" => {
            if !spec.pattern.string.is_empty() {
                replacements.push((
                    spec.pattern.string.as_bytes().to_vec(),
                    spec.content.as_bytes().to_vec(),
                ));
            }
        }
        "ByteFallback" => *byte_fallback = true,
        _ => {}
    }
    Ok(())
}

fn decode_byte_fallback(token: &str) -> Option<u8> {
    let bytes = token.as_bytes();
    if bytes.len() != 6 || !bytes.starts_with(b"<0x") || bytes[5] != b'>' {
        return None;
    }
    let hex = std::str::from_utf8(&bytes[3..5]).ok()?;
    u8::from_str_radix(hex, 16).ok()
}

fn bos_id_from_template_processing(processor: Option<&PostProcessorSpec>) -> Option<u32> {
    let processor = processor?;
    // HF stores either one processor or a `Sequence` of them.
    let entries = if processor.kind == "Sequence" {
        processor.processors.as_slice()
    } else {
        std::slice::from_ref(processor)
    };
    // The single-sequence template is what an encode applies. Only a special
    // token ahead of the sequence is a BOS: one after it (an EOS) is not.
    let entry = entries.iter().find(|e| e.kind == "TemplateProcessing")?;
    let TemplatePiece::SpecialToken { id } = entry.single.first()? else {
        return None;
    };
    let &first = entry.special_tokens.get(id)?.ids.first()?;
    u32::try_from(first).ok()
}

fn build_added_tries(
    encoder: &HashMap<String, u32>,
    added: &[AddedToken],
    cfg: &RawConfig,
    normalizer: Option<&Normalizer>,
) -> Result<(SpecialTrie, SpecialTrie, HashSet<u32>), Error> {
    let mut unnormalized: BTreeMap<Vec<u8>, u32> = BTreeMap::new();
    let mut normalized: BTreeMap<Vec<u8>, u32> = BTreeMap::new();
    let mut added_ids: HashSet<u32> = HashSet::new();

    for token in added {
        if token.content.is_empty() {
            continue;
        }
        let id = u32::try_from(token.id)
            .ok()
            .or_else(|| encoder.get(&token.content).copied());
        let Some(id) = id else {
            continue;
        };
        added_ids.insert(id);
        let use_normalized = token.normalized.unwrap_or(!token.special);
        if use_normalized {
            let key = match normalizer {
                Some(norm) => norm.apply(token.content.as_bytes())?,
                None => token.content.as_bytes().to_vec(),
            };
            if !key.is_empty() {
                normalized.entry(key).or_insert(id);
            }
        } else {
            unnormalized
                .entry(token.content.as_bytes().to_vec())
                .or_insert(id);
        }
    }

    let mut add_cfg_special = |token: &str| {
        if token.is_empty() {
            return;
        }
        if let Some(&id) = encoder.get(token) {
            let key = token.as_bytes().to_vec();
            if !unnormalized.contains_key(&key) && !normalized.contains_key(&key) {
                added_ids.insert(id);
                unnormalized.insert(key, id);
            }
        }
    };
    add_cfg_special(cfg.bos_token.as_deref().unwrap_or(""));
    add_cfg_special(cfg.eos_token.as_deref().unwrap_or(""));
    add_cfg_special(cfg.pad_token.as_deref().unwrap_or(""));
    add_cfg_special(cfg.unk_token.as_deref().unwrap_or(""));
    for token in cfg.additional_special_tokens.iter().flatten() {
        add_cfg_special(token);
    }

    let unnorm_entries: Vec<(Vec<u8>, u32)> = unnormalized.into_iter().collect();
    let norm_entries: Vec<(Vec<u8>, u32)> = normalized.into_iter().collect();
    Ok((
        SpecialTrie::from_entries(&unnorm_entries),
        SpecialTrie::from_entries(&norm_entries),
        added_ids,
    ))
}

#[derive(Debug, Default, Deserialize)]
struct TokenizerJson {
    #[serde(default)]
    model: ModelJson,
    #[serde(default)]
    normalizer: Option<NormalizerSpec>,
    #[serde(default)]
    pre_tokenizer: Option<PreTokenizerSpec>,
    #[serde(default)]
    decoder: Option<DecoderSpec>,
    #[serde(default)]
    post_processor: Option<PostProcessorSpec>,
    #[serde(default)]
    added_tokens: Vec<AddedToken>,
}

#[derive(Debug, Default, Deserialize)]
struct ModelJson {
    #[serde(rename = "type", default)]
    kind: String,
    #[serde(default)]
    vocab: HashMap<String, i64>,
    #[serde(default, deserialize_with = "deserialize_merges")]
    merges: Vec<(String, String)>,
    #[serde(default)]
    ignore_merges: bool,
    #[serde(default)]
    unk_token: Option<String>,
    #[serde(default)]
    byte_fallback: bool,
}

#[derive(Debug, Default, Deserialize)]
struct AddedToken {
    #[serde(default)]
    id: i64,
    #[serde(default)]
    content: String,
    #[serde(default)]
    special: bool,
    #[serde(default)]
    normalized: Option<bool>,
}

#[derive(Debug, Default, Deserialize)]
struct DecoderSpec {
    #[serde(rename = "type", default)]
    kind: String,
    #[serde(default)]
    pattern: normalizer::PatternSpec,
    #[serde(default)]
    content: String,
    #[serde(default)]
    decoders: Vec<DecoderSpec>,
}

/// A `post_processor`: either a bare processor or a `Sequence` holding a list.
#[derive(Debug, Default, Deserialize)]
struct PostProcessorSpec {
    #[serde(rename = "type", default)]
    kind: String,
    #[serde(default)]
    processors: Vec<PostProcessorSpec>,
    #[serde(default)]
    single: Vec<TemplatePiece>,
    #[serde(default)]
    special_tokens: std::collections::BTreeMap<String, SpecialTokensSpec>,
}

/// One element of a `TemplateProcessing` template.
#[derive(Debug, Deserialize)]
enum TemplatePiece {
    SpecialToken { id: String },
    Sequence {},
}

#[derive(Debug, Default, Deserialize)]
struct SpecialTokensSpec {
    #[serde(default)]
    ids: Vec<i64>,
}

/// Deserialises `model.merges`, accepting both shapes in the wild:
/// `"a b"` strings (Qwen3.5) and `["a", "b"]` arrays (everything else).
///
/// Array entries are preserved verbatim: tokens made of whitespace (`"\n"`,
/// `"\t"`, `" "`) and `#`-prefixed tokens (`"#"`) are valid BPE merges and
/// must not be trimmed or stripped. String entries follow HF `tokenizers`:
/// skip `#version` headers (e.g. `#version: 0.2`) and split on a single ASCII
/// space without trimming, preserving both whitespace and `#`-prefixed tokens.
fn deserialize_merges<'de, D>(deserializer: D) -> Result<Vec<(String, String)>, D::Error>
where
    D: serde::Deserializer<'de>,
{
    struct MergesVisitor;

    impl<'de> serde::de::Visitor<'de> for MergesVisitor {
        type Value = Vec<(String, String)>;

        fn expecting(&self, formatter: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
            formatter.write_str("a list of merge strings or [string, string] pairs")
        }

        fn visit_unit<E>(self) -> Result<Self::Value, E> {
            Ok(Vec::new())
        }

        fn visit_seq<A>(self, mut seq: A) -> Result<Self::Value, A::Error>
        where
            A: serde::de::SeqAccess<'de>,
        {
            let mut merges = Vec::new();
            while let Some(raw) = seq.next_element::<serde_json::Value>()? {
                if let Some(pair) = parse_merge_value(&raw) {
                    merges.push(pair);
                }
            }
            Ok(merges)
        }
    }

    deserializer.deserialize_seq(MergesVisitor)
}

fn parse_merge_value(raw: &serde_json::Value) -> Option<(String, String)> {
    match raw {
        serde_json::Value::Array(items) if items.len() == 2 => {
            let first = items[0].as_str()?;
            let second = items[1].as_str()?;
            if first.is_empty() || second.is_empty() {
                return None;
            }
            Some((first.to_string(), second.to_string()))
        }
        serde_json::Value::String(text) => parse_merge_string(text),
        _ => None,
    }
}

fn parse_merge_string(text: &str) -> Option<(String, String)> {
    if text.is_empty() || text.starts_with("#version") {
        return None;
    }
    let (first, second) = text.split_once(' ')?;
    if first.is_empty() || second.is_empty() || second.contains(' ') {
        return None;
    }
    Some((first.to_string(), second.to_string()))
}

#[cfg(test)]
mod tests {
    use super::*;

    fn tokenizer(json: &str) -> Tokenizer {
        Tokenizer::from_slices(json.as_bytes(), b"").expect("load tokenizer")
    }

    // Port of TestParseHFTokenizerConfigBytes.
    #[test]
    fn parse_config_bos_override() {
        let tok_json = br#"{
            "model":{
                "type":"BPE",
                "vocab":{"<s>":1,"</s>":2,"<unk>":3},
                "merges":[],
                "unk_token":"<unk>"
            },
            "post_processor":{
                "type":"Sequence",
                "processors":[
                    {"type":"ByteLevel"},
                    {"type":"TemplateProcessing",
                     "single":[{"SpecialToken":{"id":"bos","type_id":0}},{"Sequence":{"id":"A","type_id":0}}],
                     "special_tokens":{"bos":{"ids":[7]}}}
                ]
            }
        }"#;
        let tok_config = br#"{
            "add_bos_token":false,
            "add_eos_token":true,
            "bos_token":"<s>",
            "eos_token":"</s>",
            "unk_token":"<unk>",
            "chat_template":"{{ messages }}"
        }"#;

        let cfg = TokenizerConfig::from_slices(tok_json, tok_config).expect("parse config");
        assert!(cfg.add_bos, "TemplateProcessing must force AddBOS");
        assert!(cfg.add_eos);
        assert_eq!(cfg.bos_token_id, Some(7));
        assert_eq!(cfg.eos_token_id, Some(2));
        assert_eq!(cfg.unk_token_id, Some(3));
        assert_eq!(cfg.chat_template, "{{ messages }}");
    }

    // Port of TestParseHFTokenizerConfigBytesRejectsUnsupportedModel.
    #[test]
    fn parse_config_rejects_unsupported_model() {
        let tok_json = br#"{"model":{"type":"WordPiece","vocab":{},"merges":[]}}"#;
        let err = TokenizerConfig::from_slices(tok_json, b"").expect_err("must reject");
        assert!(matches!(err, Error::UnsupportedModel(ref kind) if kind == "WordPiece"));
    }

    // Port of TestParseHFTokenizerConfigBytesPopulatesTokenTable. MiniCPM5's
    // ChatML template opens with "{{- bos_token }}"; the id table is what makes
    // that resolve.
    #[test]
    fn parse_config_populates_token_table() {
        let tok_json = br#"{
            "model":{"type":"BPE","vocab":{"a":2,"b":3},"merges":[]},
            "added_tokens":[
                {"id":0,"content":"<s>","special":true},
                {"id":1,"content":"</s>","special":true}
            ]
        }"#;
        let tok_config = br#"{"bos_token":"<s>","eos_token":"</s>"}"#;

        let cfg = TokenizerConfig::from_slices(tok_json, tok_config).expect("parse config");
        assert_eq!(cfg.bos_token_id, Some(0));
        assert_eq!(cfg.token_string(cfg.bos_token_id.expect("bos")), "<s>");
        assert_eq!(cfg.token_string(cfg.eos_token_id.expect("eos")), "</s>");
    }

    #[test]
    fn loader_id_overrides_token_but_config_token_overrides_id() {
        let tok_json = br#"{"model":{"type":"BPE","vocab":{"<s>":1,"</s>":2},"merges":[]}}"#;
        let tok_config = br#"{
            "add_bos_token":true,
            "bos_token":"<s>",
            "bos_token_id":9,
            "eos_token":"</s>"
        }"#;
        let tok = Tokenizer::from_slices(tok_json, tok_config).expect("load");
        assert_eq!(tok.bos_id(), Some(9));
        assert_eq!(tok.eos_id(), Some(2));

        let cfg = TokenizerConfig::from_slices(tok_json, tok_config).expect("config");
        assert_eq!(cfg.bos_token_id, Some(1));
        assert_eq!(cfg.eos_token_id, Some(2));
    }

    /// MiniCPM5's shape: a bare `TemplateProcessing` (no `Sequence`) whose
    /// single template is `<s> $A`, with `add_bos_token` false in the config.
    const BARE_TEMPLATE: &str = r#"{
        "model":{"type":"BPE","vocab":{"<s>":0,"</s>":1,"h":2,"i":3},"merges":[]},
        "added_tokens":[
            {"id":0,"content":"<s>","special":true},
            {"id":1,"content":"</s>","special":true}
        ],
        "post_processor":{
            "type":"TemplateProcessing",
            "single":[{"SpecialToken":{"id":"<s>","type_id":0}},{"Sequence":{"id":"A","type_id":0}}],
            "special_tokens":{"<s>":{"id":"<s>","ids":[0],"tokens":["<s>"]}}
        }
    }"#;

    #[test]
    fn bare_template_processing_adds_its_leading_token() {
        let tok = Tokenizer::from_slices(BARE_TEMPLATE.as_bytes(), br#"{"add_bos_token":false}"#)
            .expect("load");
        assert_eq!(tok.bos_id(), Some(0));
        assert!(tok.add_bos());
        assert_eq!(tok.encode("hi").expect("encode"), [0, 2, 3]);
    }

    #[test]
    fn a_literal_leading_bos_is_kept_as_hf_does() {
        // HF prepends its own BOS even when the text already opens with one;
        // a chat template that writes `bos_token` is deduplicated by the
        // renderer, not here.
        assert_eq!(
            tokenizer(BARE_TEMPLATE).encode("<s>hi").expect("encode"),
            [0, 0, 2, 3]
        );
    }

    #[test]
    fn a_trailing_template_token_is_not_a_bos() {
        let tok_json = br#"{
            "model":{"type":"BPE","vocab":{"</s>":1,"h":2},"merges":[]},
            "post_processor":{"type":"TemplateProcessing",
                "single":[{"Sequence":{"id":"A","type_id":0}},{"SpecialToken":{"id":"</s>","type_id":0}}],
                "special_tokens":{"</s>":{"id":"</s>","ids":[1],"tokens":["</s>"]}}}
        }"#;
        let tok = Tokenizer::from_slices(tok_json, b"").expect("load");
        assert!(!tok.add_bos());
        assert_eq!(tok.encode("h").expect("encode"), [2]);
    }

    #[test]
    fn special_tokens_split_before_bpe_without_pipe_prefix() {
        // The Gemma `<end_of_turn>` regression: no `<|` prefix involved.
        let json = r#"{
            "model":{"type":"BPE","vocab":{"a":0,"b":1,"<end_of_turn>":2},"merges":[]},
            "added_tokens":[{"id":2,"content":"<end_of_turn>","special":true}]
        }"#;
        let tok = tokenizer(json);
        assert_eq!(tok.encode("<end_of_turn>").expect("encode"), vec![2]);
        assert_eq!(
            tok.encode("a<end_of_turn>b").expect("encode"),
            vec![0, 2, 1]
        );
    }

    #[test]
    fn byte_fallback_decodes_to_its_byte() {
        // HF's ByteFallback decoder turns `<0x41>` back into the byte A.
        let json = r#"{
            "model":{"type":"BPE","vocab":{"a":0,"<0x41>":1},"merges":[],"byte_fallback":true},
            "decoder":{"type":"Sequence","decoders":[{"type":"ByteFallback"}]}
        }"#;
        let tok = tokenizer(json);
        assert_eq!(tok.encode("A").expect("encode"), vec![1]);
        assert_eq!(tok.decode(&[1]).expect("decode"), "A");
        assert_eq!(tok.decode_bytes(&[1]).expect("decode"), b"A");
    }

    #[test]
    fn unknown_token_without_unk_is_an_error() {
        let tok = tokenizer(r#"{"model":{"type":"BPE","vocab":{"a":0},"merges":[]}}"#);
        let err = tok.encode("z").expect_err("must fail");
        assert!(matches!(err, Error::UnknownToken(ref token) if token == "z"));
    }

    #[test]
    fn ignore_merges_keeps_known_tokens_whole() {
        let json = r#"{
            "model":{"type":"BPE","vocab":{"ab":0},"merges":[],"ignore_merges":true}
        }"#;
        let tok = tokenizer(json);
        assert_eq!(tok.encode("ab").expect("encode"), vec![0]);
    }

    #[test]
    fn merges_accept_string_and_pair_forms() {
        let pairs = r#"{"model":{"type":"BPE","vocab":{"a":0,"b":1,"ab":2},
            "merges":[["a","b"]]}}"#;
        let strings = r#"{"model":{"type":"BPE","vocab":{"a":0,"b":1,"ab":2},
            "merges":["a b"]}}"#;
        assert_eq!(
            tokenizer(pairs).encode("ab").expect("encode"),
            tokenizer(strings).encode("ab").expect("encode")
        );
        assert_eq!(tokenizer(strings).encode("ab").expect("encode"), vec![2]);
    }

    #[test]
    fn merges_array_preserves_whitespace_and_hash_tokens() {
        let json = r###"{
            "model":{
                "type":"BPE",
                "byte_fallback":true,
                "vocab":{
                    "\n":0,"\n\n":1,
                    "\t":2,"\t\t":3,
                    " ":4,"  ":5,
                    "#":6,"[":7,"#[":8,"##":9
                },
                "merges":[
                    ["\n","\n"],
                    ["\t","\t"],
                    [" "," "],
                    ["#","["],
                    ["#","#"]
                ]
            }
        }"###;
        let tok = tokenizer(json);
        assert_eq!(tok.encode("\n\n").expect("newlines"), vec![1]);
        assert_eq!(tok.encode("\t\t").expect("tabs"), vec![3]);
        assert_eq!(tok.encode("  ").expect("spaces"), vec![5]);
        assert_eq!(tok.encode("#[").expect("hash bracket"), vec![8]);
        assert_eq!(tok.encode("##").expect("double hash"), vec![9]);
    }

    #[test]
    fn merges_string_preserves_hash_and_whitespace_but_skips_version_header() {
        let json = r###"{
            "model":{
                "type":"BPE",
                "byte_fallback":true,
                "vocab":{
                    "\n":0,"\n\n":1,
                    "\t":2,"\t\t":3,
                    "#":4,"[":5,"#[":6,"##":7,
                    "#version:":8,"0.2":9,"#version:0.2":10
                },
                "merges":[
                    "#version: 0.2",
                    "\n \n",
                    "\t \t",
                    "# #",
                    "# ["
                ]
            }
        }"###;
        let tok = tokenizer(json);
        assert_eq!(tok.encode("\n\n").expect("newlines"), vec![1]);
        assert_eq!(tok.encode("\t\t").expect("tabs"), vec![3]);
        assert_eq!(tok.encode("##").expect("double hash"), vec![7]);
        assert_eq!(tok.encode("#[").expect("hash bracket"), vec![6]);

        assert_eq!(
            parse_merge_value(&serde_json::json!("#version: 0.2")),
            None,
            "version header string must be skipped"
        );
        assert_eq!(
            parse_merge_value(&serde_json::json!("# #")),
            Some(("#".to_string(), "#".to_string()))
        );
        assert_eq!(
            parse_merge_value(&serde_json::json!("# [")),
            Some(("#".to_string(), "[".to_string()))
        );
        assert_eq!(
            parse_merge_value(&serde_json::json!("\n \n")),
            Some(("\n".to_string(), "\n".to_string()))
        );
        assert_eq!(
            parse_merge_value(&serde_json::json!("\t \t")),
            Some(("\t".to_string(), "\t".to_string()))
        );
        assert_eq!(
            parse_merge_value(&serde_json::json!("   ")),
            None,
            "ambiguous multi-space string merge is rejected"
        );
    }

    #[test]
    fn decoder_replacements_apply_after_decode() {
        let json = r#"{
            "model":{"type":"BPE","vocab":{"▁a":0},"merges":[]},
            "decoder":{"type":"Sequence","decoders":[
                {"type":"Replace","pattern":{"String":"▁"},"content":" "},
                {"type":"Fuse"}
            ]}
        }"#;
        let tok = tokenizer(json);
        assert_eq!(tok.decode(&[0]).expect("decode"), " a");
    }

    #[test]
    fn decode_rejects_out_of_range_ids_and_invalid_utf8() {
        let tok = tokenizer(r#"{"model":{"type":"BPE","vocab":{"ÿ":0},"merges":[]}}"#);
        assert!(matches!(
            tok.decode_bytes(&[9]),
            Err(Error::TokenIdOutOfRange(9))
        ));
        assert_eq!(tok.decode_bytes(&[0]).expect("bytes"), vec![0xFF]);
        assert!(matches!(tok.decode(&[0]), Err(Error::InvalidUtf8(_))));
        assert_eq!(tok.token_string(9), "");
    }

    #[test]
    fn negative_and_overflowing_ids_are_rejected() {
        let negative = r#"{"model":{"type":"BPE","vocab":{"a":-1},"merges":[]}}"#;
        assert!(matches!(
            Tokenizer::from_slices(negative.as_bytes(), b""),
            Err(Error::NegativeTokenId(-1))
        ));

        let overflow = r#"{"model":{"type":"BPE","vocab":{"a":4294967296},"merges":[]}}"#;
        assert!(matches!(
            Tokenizer::from_slices(overflow.as_bytes(), b""),
            Err(Error::TokenIdOverflow(4294967296))
        ));
    }

    #[test]
    fn normalizer_runs_before_pretokenization_and_not_on_specials() {
        let json = r#"{
            "model":{"type":"BPE","vocab":{"a":0,"_":1,"b":2,"<x>":3},"merges":[]},
            "normalizer":{"type":"Replace","pattern":{"String":"-"},"content":"_"},
            "pre_tokenizer":{"type":"Split","pattern":{"String":"_"},"behavior":"Isolated"},
            "added_tokens":[{"id":3,"content":"<x>","special":true}]
        }"#;
        let tok = tokenizer(json);
        assert_eq!(tok.encode("a-b").expect("encode"), vec![0, 1, 2]);
        assert_eq!(tok.encode("<x>").expect("encode"), vec![3]);
    }

    #[test]
    fn encode_raw_omits_automatic_bos_and_eos() {
        let json = r#"{
            "model":{"type":"BPE","vocab":{"<bos>":1,"<eos>":2,"Yes":3,"No":4},"merges":[],"ignore_merges":true},
            "added_tokens":[
                {"id":1,"content":"<bos>","special":true},
                {"id":2,"content":"<eos>","special":true}
            ]
        }"#;
        let cfg = r#"{"bos_token":"<bos>","eos_token":"<eos>","add_bos_token":true,"add_eos_token":true}"#;
        let tok = Tokenizer::from_slices(json.as_bytes(), cfg.as_bytes()).expect("tokenizer");
        assert_eq!(tok.encode("Yes").expect("encode"), vec![1, 3, 2]);
        assert_eq!(tok.encode_raw("Yes").expect("encode_raw"), vec![3]);
        assert_eq!(tok.encode_raw("No").expect("encode_raw"), vec![4]);
    }

    #[test]
    fn non_special_added_tokens_respect_normalized_flag() {
        let json = r#"{
            "model":{"type":"BPE","vocab":{"a":0,"b":1,"▁":2,"\n":3,"\n\n":4,"a▁b":5},"merges":[],"byte_fallback":true},
            "normalizer":{"type":"Replace","pattern":{"String":" "},"content":"▁"},
            "added_tokens":[
                {"id":3,"content":"\n","special":false,"normalized":false},
                {"id":4,"content":"\n\n","special":false,"normalized":false},
                {"id":5,"content":"a b","special":false,"normalized":true}
            ]
        }"#;
        let tok = tokenizer(json);
        assert_eq!(tok.encode("\n\n").expect("unnormalized"), vec![4]);
        assert_eq!(tok.encode("a b").expect("normalized"), vec![5]);
        assert_eq!(tok.encode("a▁b").expect("pre-normalized"), vec![5]);
    }

    #[test]
    fn regular_angle_bracket_vocab_tokens_do_not_bypass_bpe() {
        // Regular vocab entries shaped like `<...>` must not be treated as
        // special tokens unless declared in `added_tokens` or config.
        let json = r#"{
            "model":{"type":"BPE","vocab":{"<":0,"a":1,">":2,"<a>":3},"merges":[],"byte_fallback":true},
            "added_tokens":[]
        }"#;
        let tok = tokenizer(json);
        assert_eq!(tok.encode("<a>").expect("encode"), vec![0, 1, 2]);
    }

    #[test]
    fn tiktoken_added_tokens_keep_their_declared_ids() {
        let rank_file = b"YQ== 0\nYg== 1\n";
        let config = br#"{
            "eos_token": "<|im_end|>",
            "pad_token": "<|endoftext|>",
            "additional_special_tokens": ["</think>", "<|im_end|>"],
            "added_tokens_decoder": {
                "4": {"content": "<|endoftext|>", "special": true},
                "5": {"content": "<|im_end|>", "special": true},
                "9": {"content": "</think>", "special": true}
            }
        }"#;
        let tok = Tokenizer::from_tiktoken(rank_file, config).expect("load tokenizer");
        assert_eq!(tok.eos_id(), Some(5));
        assert_eq!(tok.token_string(9), "</think>");
        assert_eq!(tok.decode(&[0, 9]).expect("decode"), "a</think>");
        assert_eq!(tok.encode("</think>").expect("encode"), vec![9]);
        assert!(tok.decode(&[10]).is_err());
    }
}
