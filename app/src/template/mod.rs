//! Chat template rendering.
//!
//! ## Two engines
//!
//! [`jinja`] evaluates the model's template with `minijinja`.
//!
//! The hand-written renderers are the fallback, selected by architecture
//! name.
//!
//! | Renderer | Selected by |
//! | --- | --- |
//! | ChatML | `lfm2`, `lfm2_moe`, `lfm3`, `lfm3_vl`, `lfm3_omni`; or `<|im_start|>`, `<|im_end|>` and `messages` |
//! | Gemma 3 | `gemma`, `gemma3*`; or `<start_of_turn>` and `<start_of_function_declaration>` |
//! | Gemma 4 | `gemma4`; or `<|turn>` and `<turn|>` |
//! | Qwen3 | `qwen3`, `qwen3_5`, `qwen3_5_moe`, `qwen4_moe`, `agnes_moe`; or `<tools>` / `<tool_call>` |
//! | Mistral 3 | `mistral3`; or `[SYSTEM_PROMPT]` and `[INST]` |
//!
//! ## Fixtures
//!
//! `fixtures/render_cases.json` pins the hand-written renderers' output byte
//! for byte, which is why [`value`] has its own JSON and text encoding. The
//! Jinja engine's fixtures are generated with `transformers`.
//!
//! Without [`RenderOptions::today`], Mistral's "Current date" is today in UTC.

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

/// Reports a fallback from the Jinja engine to a hand-written renderer. The app
/// sets it; this module never prints.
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
pub use value::{JsonError, Value, json_number, json_string, plain_number, plain_text};
