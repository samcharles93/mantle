//! Chat template rendering.
//!
//! ## Two engines
//!
//! [`jinja`] evaluates the model's own template source with `minijinja`, which is
//! what almost every model needs: only a template engine can honour the template
//! variables a checkpoint declares (`enable_thinking`, `reasoning_effort`, tool
//! controls) without code per model.
//!
//! The hand-written renderers here are the second engine, kept for the case the
//! first cannot serve: a model whose prompt arrives without a template, where the
//! architecture name alone decides the format. They were ported from the Go
//! reference and are byte-identical to it, which the committed fixtures pin.
//!
//! | Renderer | Selected by |
//! | --- | --- |
//! | ChatML | `lfm2`, `lfm3`, `lfm3_vl`, `lfm3_omni`; or `<|im_start|>`, `<|im_end|>` and `messages` |
//! | Gemma 3 | `gemma`, `gemma3*`; or `<start_of_turn>` and `<start_of_function_declaration>` |
//! | Gemma 4 | `gemma4`; or `<|turn>` and `<turn|>` |
//! | Qwen3 | `qwen3`, `qwen3_5`; or `<tools>` / `<tool_call>` |
//! | Mistral 3 | `mistral3`; or `[SYSTEM_PROMPT]` and `[INST]` |
//!
//! ## Parity
//!
//! The hand-written renderers match Go byte for byte on every case in
//! `fixtures/render_cases.json`. Because parts of that output are produced by
//! `json.Marshal` and `fmt.Sprint`, those encodings are reimplemented in
//! [`value`] rather than delegated to `serde_json`. The Jinja engine has its own
//! fixtures, generated from `transformers`, because the Go reference never
//! evaluated a template.
//!
//! ## Deviations from the Go reference
//!
//! - [`RenderOptions::today`] makes Mistral's "Current date" input explicit.
//!   Go reads `time.Now()` (local time) inside the renderer; Rust falls back
//!   to the current UTC date when the field is `None`.
//! - The Mistral renderer does not reorder the caller's message content when it
//!   sorts a two-block user message: Go's `sort.Slice` mutates the caller's
//!   backing array. The rendered output is identical.
//! - Architecture matching lowercases with Rust's full Unicode lowercase rather
//!   than Go's simple per-rune lowering. Real architecture names are ASCII.
//! - The `system` role check uses ASCII case-insensitive comparison
//!   (`EqualFold` in Go folds Unicode). Real roles are ASCII.
//! - Error text uses the same wording as Go; `%q` quoting is reproduced for
//!   printable input, with Rust escaping for exotic control characters.
//! - The Jinja engine is new: Go has nothing to compare it to.

mod display;
mod error;
mod jinja;
mod json;
mod render;
mod render_chatml;
mod render_gemma;
mod render_mistral3;
mod render_qwen3;
pub mod resolve;
mod types;
mod value;

pub use display::{DisplayTags, display_tags};
pub use error::{ChatMlError, GemmaError, Mistral3Error, Qwen3Error, RenderError};
pub use jinja::effort_note;
pub use json::{JsonFileError, load_messages_json, load_tools_json};
pub use render::render;

/// Where a fallback from the engine to a ported renderer is reported.
///
/// The templating module cannot print: it does not know whether the caller has a
/// terminal, and a renderer that writes to stdout would corrupt a redirect. The
/// app installs a reporter that sends the line to stderr in its own style.
static FALLBACK_REPORT: std::sync::OnceLock<fn(&RenderError)> = std::sync::OnceLock::new();

/// Installs the reporter for engine fallbacks. Call once, before rendering.
pub fn set_fallback_reporter(report: fn(&RenderError)) {
    let _ = FALLBACK_REPORT.set(report);
}

pub(crate) fn report_fallback(err: &RenderError) {
    if let Some(report) = FALLBACK_REPORT.get() {
        report(err);
    }
}
pub use types::{Engine, Message, RenderOptions, Rendered, ToolCall, ToolCallFunction};
pub use value::{JsonError, Value, go_json_number, go_json_string, go_sprint, go_sprint_number};
