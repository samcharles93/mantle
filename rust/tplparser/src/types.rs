//! Message, tool-call and option types, mirroring `internal/tplparser/types.go`.

use serde::Deserialize;

use crate::value::Value;

/// One chat message. `content` is untyped because templates accept strings,
/// content-block arrays, objects and numbers, exactly as Go's `any` does.
#[derive(Clone, Debug, Default, Deserialize)]
pub struct Message {
    #[serde(default)]
    pub role: String,
    /// Missing and JSON `null` both decode to `None`, matching a nil `any`.
    #[serde(default)]
    pub content: Option<Value>,
    #[serde(default)]
    pub tool_calls: Vec<ToolCall>,
    #[serde(default)]
    pub name: String,
    #[serde(default)]
    pub tool_call_id: String,
}

impl Message {
    /// Returns the content if it is a string, as `tokenizer.MessageText` does.
    pub fn text(&self) -> Option<&str> {
        self.content.as_ref().and_then(Value::as_str)
    }
}

#[derive(Clone, Debug, Default, Deserialize)]
pub struct ToolCall {
    #[serde(default)]
    pub id: String,
    #[serde(default, rename = "type")]
    pub call_type: String,
    #[serde(default)]
    pub function: ToolCallFunction,
}

#[derive(Clone, Debug, Default, Deserialize)]
pub struct ToolCallFunction {
    #[serde(default)]
    pub name: String,
    /// Missing and JSON `null` both decode to `None`.
    #[serde(default)]
    pub arguments: Option<Value>,
}

/// Inputs to [`crate::render`].
///
/// The Go renderer reads `time.Now()` for Mistral's default system prompt.
/// That is a hidden input, so it is explicit here: `today` is the
/// `YYYY-MM-DD` used for that prompt. When it is `None` the crate falls back
/// to the current UTC date.
#[derive(Clone, Debug, Default)]
pub struct RenderOptions<'a> {
    pub template: &'a str,
    pub arch: &'a str,
    pub bos_token: &'a str,
    pub eos_token: &'a str,
    pub add_bos: bool,
    pub add_generation_prompt: bool,
    /// Ask templates that declare an `enable_thinking` switch to render it as
    /// false. Templates without the switch are unaffected.
    pub disable_thinking: bool,
    pub messages: &'a [Message],
    pub tools: &'a [Value],
    /// `YYYY-MM-DD` for Mistral's default system prompt; `None` means the
    /// current UTC date.
    pub today: Option<&'a str>,
}

/// The result of a render attempt.
///
/// `matched` is false when no architecture or template signature matched. The
/// Go function returns `(output, ok, error)`; `output` is empty whenever
/// `matched` is false or an error is returned.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Rendered {
    pub output: String,
    pub matched: bool,
}
