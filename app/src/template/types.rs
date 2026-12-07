//! Message, tool-call and render option types.

use serde::Deserialize;

use crate::template::value::Value;

/// One chat message. `content` is untyped: templates accept strings,
/// content-block arrays, objects and numbers.
#[derive(Clone, Debug, Default, Deserialize)]
pub struct Message {
    #[serde(default)]
    pub role: String,
    /// Missing and JSON `null` both decode to `None`.
    #[serde(default)]
    pub content: Option<Value>,
    /// Reasoning text for assistant turns, exposed to templates that read
    /// `message.reasoning_content`.
    #[serde(default)]
    pub reasoning_content: Option<String>,
    #[serde(default)]
    pub tool_calls: Vec<ToolCall>,
    #[serde(default)]
    pub name: String,
    #[serde(default)]
    pub tool_call_id: String,
}

impl Message {
    /// The content, if it is a string.
    pub fn text(&self) -> Option<&str> {
        self.content.as_ref().and_then(Value::as_str)
    }
}

#[derive(Clone, Debug, Default, PartialEq, Deserialize)]
pub struct ToolCall {
    #[serde(default)]
    pub id: String,
    #[serde(default, rename = "type")]
    pub call_type: String,
    #[serde(default)]
    pub function: ToolCallFunction,
}

#[derive(Clone, Debug, Default, PartialEq, Deserialize)]
pub struct ToolCallFunction {
    #[serde(default)]
    pub name: String,
    /// Missing and JSON `null` both decode to `None`.
    #[serde(default)]
    pub arguments: Option<Value>,
}

/// Which engine renders a prompt.
///
/// `Auto` uses the Jinja engine when the model has a template, and the
/// hand-written renderers otherwise or when the engine fails.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum Engine {
    #[default]
    Auto,
    /// Only the hand-written renderers.
    Ported,
    /// Only the template engine.
    Jinja,
}

/// Inputs to [`crate::template::render`].
#[derive(Clone, Debug, Default)]
pub struct RenderOptions<'a> {
    pub template: &'a str,
    pub arch: &'a str,
    pub bos_token: &'a str,
    pub eos_token: &'a str,
    pub add_bos: bool,
    pub add_generation_prompt: bool,
    /// Render `enable_thinking` as false. No effect on templates without it.
    pub disable_thinking: bool,
    pub messages: &'a [Message],
    pub tools: &'a [Value],
    /// `YYYY-MM-DD` for Mistral's default system prompt; `None` means the
    /// current UTC date.
    pub today: Option<&'a str>,
    /// The effort as the user typed it: a level name (`low`) or a number
    /// (`0.45`). [`crate::template::effort_note`] reports a mismatch.
    pub reasoning_effort: Option<String>,
    /// Which engine to use. See [`Engine`].
    pub engine: Engine,
}

/// The result of a render attempt. When `matched` is false, no renderer
/// matched and `output` is empty.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Rendered {
    pub output: String,
    pub matched: bool,
}
