//! Tokenizer metadata (`TokenizerConfig` and `tokenizer_config.json`).
//!
//! The Go struct also carries unused `Model`, `Pre`, `Merges` and `TokenTypes`
//! fields that `ParseHFTokenizerConfigBytes` never populates; they are omitted.
//! Chat template rendering is out of scope, but the raw template string is kept
//! so the prompt builder can use it later.

/// Runtime settings extracted from `tokenizer.json` and `tokenizer_config.json`.
#[derive(Debug, Clone, Default)]
pub struct TokenizerConfig {
    pub add_bos: bool,
    pub add_eos: bool,
    /// `-1` in Go's `int` fields is represented as `None`.
    pub bos_token_id: Option<u32>,
    pub eos_token_id: Option<u32>,
    pub pad_token_id: Option<u32>,
    pub unk_token_id: Option<u32>,
    /// `id -> token`; gaps and unknown ids are the empty string.
    pub tokens: Vec<String>,
    pub chat_template: String,
}

/// `tokenizer_config.json`, with Go's zero values expressed as `Option`.
///
/// Field names match the JSON keys exactly; `null` and a missing key both
/// collapse to `None`, which is what Go's non-pointer fields do for `null`.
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
    pub chat_template: Option<String>,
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
