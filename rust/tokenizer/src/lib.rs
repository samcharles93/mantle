//! Tokenizer ported from the frozen Go reference at `internal/tokenizer`.
//!
//! The Go types are byte-oriented: a Go `string` is an arbitrary byte sequence,
//! and the reference implementation ranges over such strings in a handful of
//! places (runes, byte fallback, regex pre-tokenization). The Rust port keeps
//! that distinction explicit: every entry point has a `&[u8]` form, and the
//! `&str` forms are thin wrappers.
//!
//! Chat template rendering (`internal/tplparser`) is out of scope; only the
//! tokenizer's own `TokenizerConfig` values (ids and the raw chat template
//! string) are carried across.
//!
//! # Go behaviour preserved deliberately
//!
//! - Special tokens split before BPE, at any byte position, longest match
//!   first. Gemma's `<end_of_turn>` and ChatML's `<|im_end|>` both work; the old
//!   Go `<|` short-circuit is not reproduced.
//! - Special-shaped tokens (`<...>`, at least three bytes) are emitted literally
//!   by `decode` before byte fallback runs, so Gemma byte-fallback tokens
//!   decode to literal `<0xNN>` text. This is what the reference does.
//! - `NFC` normalizers are ignored (the reference only implements `Replace` and
//!   `Sequence`), so Qwen's text is not NFC-normalised.
//! - Pre-tokenizer patterns are Go `regexp` patterns. Go's `\s`, `\d` and `\w`
//!   are ASCII, so they are expanded to explicit classes before compilation.
//!   PCRE-style patterns are replaced by the same llama.cpp-compatible pattern
//!   the reference uses. See `regex_compat` for both exact strings.
//! - A chained `Split` regex keeps only its matches and can drop unmatched
//!   text; Falcon-H1's trailing `[0-9]` split relies on this. The chain falls
//!   back to the undivided input only when every piece was dropped.
//! - Invalid UTF-8 is decoded one U+FFFD per byte, matching Go's `for range`.
//!   `strings.ToLower`/`ToUpper` are only compared against ASCII literals, so
//!   ASCII folding is equivalent here.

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
