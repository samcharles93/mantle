//! Byte-oriented BPE tokenizer.
//!
//! Inputs are arbitrary byte sequences (`&[u8]`), with `&str` wrappers for
//! convenience.
//!
//! Chat template rendering lives in the app (`app/src/template`); only the
//! tokenizer's own `TokenizerConfig` values (ids and the raw chat template
//! string) are carried across.
//!
//! # Preserved semantics
//!
//! - Added tokens (both `special: true` and `special: false`) split leftmost-
//!   longest at any byte position: unnormalized entries before normalization,
//!   normalized entries after. Regular vocab entries shaped like `<...>` are
//!   not treated as special tokens unless listed in `added_tokens` or config.
//! - `Replace`, `NFC`, and `Sequence` normalizers are implemented.
//! - Pre-tokenizer patterns follow RE2 semantics where `\s`, `\d` and `\w` are
//!   ASCII, so they are expanded to explicit classes before compilation.
//!   PCRE-style patterns are replaced by the llama.cpp-compatible pattern. See
//!   `regex_compat` for both exact strings.
//! - Invalid UTF-8 is decoded one U+FFFD per byte. Behaviour names are ASCII-folded
//!   and compared against ASCII literals.

mod bpe;
mod bytes;
mod config;
mod error;
pub mod from_mcf;
mod normalizer;
mod pretok;
mod regex_compat;
mod special;
mod tekken;
mod tiktoken;
mod tokenizer;

pub use config::TokenizerConfig;
pub use error::Error;
pub use tokenizer::Tokenizer;
