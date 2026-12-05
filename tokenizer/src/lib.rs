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
//! - Special tokens split before BPE, at any byte position, longest match
//!   first. Gemma's `<end_of_turn>` and ChatML's `<|im_end|>` both work.
//! - Special-shaped tokens (`<...>`, at least three bytes) are emitted literally
//!   by `decode` before byte fallback runs, so Gemma byte-fallback tokens
//!   decode to literal `<0xNN>` text.
//! - `NFC` normalizers are ignored (only `Replace` and `Sequence` are
//!   implemented), so Qwen's text is not NFC-normalised.
//! - Pre-tokenizer patterns follow RE2 semantics where `\s`, `\d` and `\w` are
//!   ASCII, so they are expanded to explicit classes before compilation.
//!   PCRE-style patterns are replaced by the llama.cpp-compatible pattern. See
//!   `regex_compat` for both exact strings.
//! - A chained `Split` regex keeps only its matches and can drop unmatched
//!   text; Falcon-H1's trailing `[0-9]` split relies on this. The chain falls
//!   back to the undivided input only when every piece was dropped.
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
mod tokenizer;

pub use config::TokenizerConfig;
pub use error::Error;
pub use tokenizer::Tokenizer;
