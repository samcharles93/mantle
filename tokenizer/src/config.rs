//! Tokenizer metadata (`TokenizerConfig` and `tokenizer_config.json`).
//!
//! Chat template rendering is out of scope, but the raw template string is kept
//! so the prompt builder can use it later.

use std::collections::BTreeMap;

use serde::Deserialize;

/// Runtime settings extracted from `tokenizer.json` and `tokenizer_config.json`.
#[derive(Debug, Clone, Default)]
pub struct TokenizerConfig {
    pub add_bos: bool,
    pub add_eos: bool,
    /// `None` when unset or `-1`.
    pub bos_token_id: Option<u32>,
    pub eos_token_id: Option<u32>,
    pub pad_token_id: Option<u32>,
    pub unk_token_id: Option<u32>,
    /// `id -> token`; gaps and unknown ids are the empty string.
    pub tokens: Vec<String>,
    pub chat_template: String,
}

/// One entry from `added_tokens_decoder`.
#[derive(Debug, Clone, Deserialize)]
#[serde(untagged)]
pub(crate) enum AddedTokenConfig {
    Object {
        #[serde(default)]
        content: String,
        #[serde(default)]
        special: Option<bool>,
    },
    Content(String),
}

impl AddedTokenConfig {
    pub(crate) fn content_and_special(&self) -> (&str, bool) {
        match self {
            Self::Object { content, special } => (content, special.unwrap_or(true)),
            Self::Content(content) => (content, true),
        }
    }
}

/// `tokenizer_config.json` raw deserialisation fields.
///
/// Field names match the JSON keys exactly; `null` and a missing key both
/// collapse to `None`.
#[derive(Debug, Default, serde::Deserialize)]
pub(crate) struct RawConfig {
    #[serde(default)]
    pub add_bos_token: Option<bool>,
    #[serde(default)]
    pub add_eos_token: Option<bool>,
    #[serde(default)]
    pub bos_token: Option<String>,
    #[serde(default)]
    pub eos_token: Option<String>,
    #[serde(default)]
    pub pad_token: Option<String>,
    #[serde(default)]
    pub unk_token: Option<String>,
    #[serde(default)]
    pub bos_token_id: Option<i64>,
    #[serde(default)]
    pub eos_token_id: Option<i64>,
    #[serde(default)]
    pub pad_token_id: Option<i64>,
    #[serde(default)]
    pub unk_token_id: Option<i64>,
    #[serde(default)]
    pub additional_special_tokens: Option<Vec<String>>,
    #[serde(default)]
    pub added_tokens_decoder: Option<BTreeMap<String, AddedTokenConfig>>,
    #[serde(default)]
    pub chat_template: Option<String>,
    #[serde(default)]
    pub pretokenize_regex: Option<String>,
}

impl RawConfig {
    /// Parses the config, falling back to defaults on malformed JSON exactly as
    /// the reference ignores the `json.Unmarshal` error.
    pub fn parse(bytes: &[u8]) -> Self {
        if bytes.is_empty() {
            return Self::default();
        }
        serde_json::from_slice(bytes).unwrap_or_default()
    }
}
