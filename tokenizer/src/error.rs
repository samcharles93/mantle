use std::fmt;

/// Errors returned while loading, encoding or decoding.
///
/// The Go reference returns `error` for unknown tokens and panics on a few
/// impossible states (negative ids, regex compilation). The port returns
/// `Result` in every case instead of panicking.
#[derive(Debug)]
pub enum Error {
    /// `tokenizer.json` or `tokenizer_config.json` could not be parsed.
    Json(serde_json::Error),
    /// `model.type` was not `BPE` (compared case-insensitively, as in Go).
    UnsupportedModel(String),
    /// A token id in `vocab` or `added_tokens` was negative.
    NegativeTokenId(i64),
    /// A token id did not fit in `u32`, or the decoder table length overflowed.
    TokenIdOverflow(i64),
    /// The decoder table could not be allocated.
    AllocationFailed,
    /// A pre-tokenizer or normalizer regex could not be compiled.
    Regex { pattern: String, message: String },
    /// `splitSpecials` matched a special token that is not in the vocabulary.
    UnknownSpecialToken(String),
    /// A BPE token is missing from the vocabulary and there is no `unk` token.
    UnknownToken(String),
    /// A byte-fallback token is missing from the vocabulary and there is no `unk`.
    UnknownByteFallbackToken(String),
    /// `decode` was given an id outside the decoder table.
    TokenIdOutOfRange(u32),
    /// `decode` produced bytes that are not valid UTF-8 (use `decode_bytes`).
    InvalidUtf8(std::string::FromUtf8Error),
    /// A tokenizer structure or expansion exceeded safety limits.
    LimitExceeded(&'static str),
}

impl fmt::Display for Error {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Json(err) => write!(f, "parse tokenizer json: {err}"),
            Self::UnsupportedModel(kind) => {
                write!(f, "unsupported tokenizer model: {kind}")
            }
            Self::NegativeTokenId(id) => write!(f, "negative token id: {id}"),
            Self::TokenIdOverflow(id) => write!(f, "token id out of range: {id}"),
            Self::AllocationFailed => write!(f, "token decoder table allocation failed"),
            Self::Regex { pattern, message } => {
                write!(f, "invalid regex {pattern:?}: {message}")
            }
            Self::UnknownSpecialToken(token) => {
                write!(f, "unknown special token: {token:?}")
            }
            Self::UnknownToken(token) => write!(f, "unknown token: {token:?}"),
            Self::UnknownByteFallbackToken(token) => {
                write!(f, "unknown byte fallback token: {token:?}")
            }
            Self::TokenIdOutOfRange(id) => write!(f, "token id out of range: {id}"),
            Self::InvalidUtf8(err) => write!(f, "decoded bytes are not UTF-8: {err}"),
            Self::LimitExceeded(what) => write!(f, "tokenizer limit exceeded: {what}"),
        }
    }
}

impl std::error::Error for Error {
    fn source(&self) -> Option<&(dyn std::error::Error + 'static)> {
        match self {
            Self::Json(err) => Some(err),
            Self::InvalidUtf8(err) => Some(err),
            _ => None,
        }
    }
}

impl From<serde_json::Error> for Error {
    fn from(err: serde_json::Error) -> Self {
        Self::Json(err)
    }
}
