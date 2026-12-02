//! The template engine.
//!
//! Models ship a Jinja chat template, and honouring it is the only way to support
//! the variables a checkpoint declares (`enable_thinking`, `reasoning_effort`, its
//! own tool format) without a renderer per model. This module evaluates the source
//! with `minijinja`.
//!
//! ## What a HuggingFace template needs beyond stock Jinja
//!
//! - `{% generation %}…{% endgeneration %}`: a block tag from the training path
//!   that marks the assistant span for token masking. It is not a Jinja tag, so
//!   the source is rewritten before evaluation; for prompt rendering the block is
//!   pure passthrough and its inner content is what the reference emits.
//! - `raise_exception(msg)`: templates validate their own inputs with it. Here it
//!   becomes a render error, which is what lets a wrong effort value be caught and
//!   reported rather than silently ignored.
//! - `strftime_now(fmt)`: a date, with the same fixed-date discipline as
//!   [`crate::template::RenderOptions::today`].
//! - `tojson`: `json` with `ensure_ascii=False` separation rules closest to HF's.
//!
//! ## Effort
//!
//! `reasoning_effort` is passed through as the caller typed it. Templates disagree
//! about its type — some compare it to a name, others require a float and raise
//! otherwise — so [`effort_note`] classifies the template by reading its source and
//! says what was used instead when the caller's value cannot be.

use std::collections::BTreeMap;

use std::sync::Arc;

use minijinja::value::{Enumerator, Object, ObjectExt, ObjectRepr};
use minijinja::{Environment, Error as MjError, ErrorKind, Value as MjValue};

use crate::template::error::RenderError;
use crate::template::types::{Message, RenderOptions};
use crate::template::value::Value;

/// Levels accepted on the command line, with the float each means to a template
/// that wants a number. The mid-points are deliberate: they land in the middle of
/// each band the inverse mapping uses, so a round trip is stable.
const LEVELS: [(&str, f64); 6] = [
    ("minimal", 0.1),
    ("low", 0.3),
    ("medium", 0.5),
    ("high", 0.7),
    ("xhigh", 0.9),
    ("max", 0.99),
];

/// The float a level means, if `level` is one of [`LEVELS`].
fn level_float(level: &str) -> Option<f64> {
    LEVELS
        .iter()
        .find(|(name, _)| name.eq_ignore_ascii_case(level))
        .map(|(_, value)| *value)
}

/// The level a float means: the band it falls in, so `0.45` is `low` and `0.55`
/// is `medium`.
fn float_level(value: f64) -> &'static str {
    match value {
        v if v < 0.2 => "minimal",
        v if v < 0.4 => "low",
        v if v < 0.6 => "medium",
        v if v < 0.8 => "high",
        v if v < 0.93 => "xhigh",
        _ => "max",
    }
}

/// A template context: a map the engine can look up by key.
///
/// `minijinja::Value::from_iter` builds a *sequence*, so a map built that way
/// answers every lookup with undefined.
#[derive(Debug)]
struct ContextMap(BTreeMap<String, MjValue>);

impl Object for ContextMap {
    fn repr(self: &Arc<Self>) -> ObjectRepr {
        ObjectRepr::Map
    }

    fn get_value(self: &Arc<Self>, key: &MjValue) -> Option<MjValue> {
        self.0.get(key.as_str()?).cloned()
    }

    fn get_value_by_str(self: &Arc<Self>, key: &str) -> Option<MjValue> {
        self.0.get(key).cloned()
    }

    /// Python dict access: every template in the corpus reads a message with
    /// `message.get("content")`, which Jinja2 supports natively.
    fn call_method(
        self: &Arc<Self>,
        _state: &mut minijinja::State<'_, '_>,
        method: &str,
        args: &[MjValue],
    ) -> Result<MjValue, MjError> {
        match (method, args) {
            ("get", [key]) => Ok(self
                .0
                .get(key.as_str().unwrap_or_default())
                .cloned()
                .unwrap_or(MjValue::UNDEFINED)),
            ("get", [key, fallback]) => Ok(self
                .0
                .get(key.as_str().unwrap_or_default())
                .cloned()
                .unwrap_or_else(|| fallback.clone())),
            ("keys", []) => Ok(MjValue::from_iter(self.0.keys().cloned())),
            ("values", []) => Ok(MjValue::from_iter(self.0.values().cloned())),
            ("items", []) => {
                Ok(MjValue::from_iter(self.0.iter().map(|(key, value)| {
                    (MjValue::from(key.clone()), value.clone())
                })))
            }
            _ => Err(MjError::new(
                ErrorKind::UnknownMethod,
                format!("map has no method named {method}"),
            )),
        }
    }

    fn enumerate(self: &Arc<Self>) -> Enumerator {
        self.mapped_key_value_enumerator(|this| {
            Box::new(
                this.0
                    .iter()
                    .map(|(key, value)| (MjValue::from(key.clone()), value.clone())),
            )
        })
    }
}

/// Wraps a map so the engine reads it as an object.
fn map_value(map: BTreeMap<String, MjValue>) -> MjValue {
    MjValue::from_object(ContextMap(map))
}

/// How a template wants `reasoning_effort`.
#[derive(Clone, Debug, PartialEq)]
enum EffortKind {
    /// The template never mentions it, so nothing it is given can matter.
    Unused,
    /// Named levels: the template compares it against quoted literals, and these
    /// are the literals it names.
    Named(Vec<String>),
    /// A number, optionally with the range the template documents.
    Number(Option<(f64, f64)>),
}

/// Reads the template to see how it uses `reasoning_effort`.
fn effort_kind(template: &str) -> EffortKind {
    if !template.contains("reasoning_effort") && !template.contains("reasoning_strength") {
        return EffortKind::Unused;
    }
    // Named levels appear as comparisons against quoted literals, optionally
    // negated (`!=`). Every such literal is a value the template distinguishes.
    let mut names: Vec<String> = Vec::new();
    for pattern in ["reasoning_effort == \"", "reasoning_effort == '"] {
        let mut rest = template;
        while let Some(at) = rest.find(pattern) {
            rest = &rest[at + pattern.len()..];
            let quote = pattern.chars().last().unwrap_or('"');
            if let Some(end) = rest.find(quote) {
                let name = &rest[..end];
                if !name.is_empty() && name.len() < 24 && !names.iter().any(|n| n == name) {
                    names.push(name.to_string());
                }
            }
        }
    }
    if !names.is_empty() {
        return EffortKind::Named(names);
    }
    // A documented range, as Inkling states in its own error text.
    let range = template
        .find('[')
        .and_then(|at| {
            let tail = &template[at..];
            let end = tail.find(']')?;
            let inner = &tail[1..end];
            let (lo, hi) = inner.split_once(',')?;
            Some((
                lo.trim().parse::<f64>().ok()?,
                hi.trim().parse::<f64>().ok()?,
            ))
        })
        .filter(|(lo, hi)| lo < hi && *lo >= 0.0 && *hi <= 1.0);
    EffortKind::Number(range)
}

/// What to pass to the template, and what to tell the caller when it is not what
/// they asked for.
///
/// Returns `(value, note)`. `value` is the string handed to the engine; `note` is
/// one line in the house style — what the template wants, what was used, and the
/// request it replaces.
pub fn effort_note(template: &str, requested: &str) -> (String, Option<String>) {
    let requested = requested.trim();
    let kind = effort_kind(template);
    match kind {
        EffortKind::Unused => (
            requested.to_string(),
            Some(format!(
                "model template does not read reasoning effort. `{requested}` ignored."
            )),
        ),
        EffortKind::Named(names) => {
            if let Ok(value) = requested.parse::<f64>() {
                let chosen = float_level(value.clamp(0.0, 1.0)).to_string();
                if names.iter().any(|n| n.eq_ignore_ascii_case(&chosen)) {
                    return (
                        chosen.clone(),
                        Some(format!(
                            "model template uses named reasoning effort levels ({}). `{chosen}` used instead of `{requested}`.",
                            named_list(&names)
                        )),
                    );
                }
                // The nearest name the template actually reads.
                let nearest = names
                    .iter()
                    .find(|n| n.eq_ignore_ascii_case("low") || n.eq_ignore_ascii_case("high"))
                    .cloned()
                    .unwrap_or_else(|| names[0].clone());
                return (
                    nearest.clone(),
                    Some(format!(
                        "model template uses named reasoning effort levels ({}). `{nearest}` used instead of `{requested}`.",
                        named_list(&names)
                    )),
                );
            }
            if names.iter().any(|n| n.eq_ignore_ascii_case(requested)) {
                return (requested.to_string(), None);
            }
            // A name the template does not compare against is *not* the same as a
            // name it rejects: every template in the corpus treats "not this
            // literal" as the other branch, so coercing to the nearest name would
            // invert the request. Pass it through and say what it will mean.
            (
                requested.to_string(),
                Some(format!(
                    "model template distinguishes only {}; `{requested}` is passed through and means \
                     anything else.",
                    named_list(&names)
                )),
            )
        }
        EffortKind::Number(range) => {
            if let Some(float) = level_float(requested) {
                let (lo, hi) = range.unwrap_or((0.0, 1.0));
                let clamped = float.clamp(lo, hi);
                let shown = trim_float(clamped);
                return (
                    shown.clone(),
                    Some(format!(
                        "model template uses float reasoning effort. `{shown}` used instead of `{requested}`."
                    )),
                );
            }
            match requested.parse::<f64>() {
                Ok(value) => {
                    let (lo, hi) = range.unwrap_or((0.0, 1.0));
                    let clamped = value.clamp(lo, hi);
                    let shown = trim_float(clamped);
                    let note = (clamped != value).then(|| {
                        format!(
                            "reasoning effort is limited to {}..{}. `{shown}` used instead of `{requested}`.",
                            trim_float(lo),
                            trim_float(hi)
                        )
                    });
                    (shown, note)
                }
                Err(_) => (
                    requested.to_string(),
                    Some(format!(
                        "`{requested}` is neither a level ({}) nor a number. Passed to the template unchanged.",
                        level_list()
                    )),
                ),
            }
        }
    }
}

fn named_list(names: &[String]) -> String {
    names
        .iter()
        .map(|n| format!("'{n}'"))
        .collect::<Vec<_>>()
        .join(", ")
}

fn level_list() -> String {
    LEVELS
        .iter()
        .map(|(name, _)| format!("'{name}'"))
        .collect::<Vec<_>>()
        .join(", ")
}

/// `0.30` prints as `0.3`, so a coerced value reads like one a user would type.
fn trim_float(value: f64) -> String {
    let text = format!("{value:.2}");
    let trimmed = text.trim_end_matches('0').trim_end_matches('.');
    match trimmed.contains('.') {
        true => trimmed.to_string(),
        // `0.0` must not print as `0`, so a range still reads as a range.
        false => format!("{trimmed}.0"),
    }
}

/// HuggingFace's `{% generation %}` block is a training-path marker that Jinja
/// does not know. For prompt rendering its content is what the reference emits, so
/// the tags are removed and the body stays.
fn strip_generation_tags(source: &str) -> String {
    let mut out = String::with_capacity(source.len());
    let mut rest = source;
    while let Some(at) = rest.find("{%") {
        let (before, tail) = rest.split_at(at);
        let Some(end) = tail.find("%}") else {
            break;
        };
        let tag = &tail[..end + 2];
        let name = tag
            .trim_start_matches("{%")
            .trim_start_matches('-')
            .trim_end_matches("%}")
            .trim_end_matches('-')
            .trim();
        if name != "generation" && name != "endgeneration" {
            out.push_str(before);
            out.push_str(tag);
        } else {
            out.push_str(before);
        }
        rest = &tail[end + 2..];
    }
    out.push_str(rest);
    out
}

/// Renders `opts.template` with the engine, or returns why it could not.
pub(crate) fn render(opts: &RenderOptions<'_>) -> Result<String, RenderError> {
    let source = strip_generation_tags(opts.template);
    let mut env = Environment::new();
    // HuggingFace templates assume Jinja's `trim_blocks`/`lstrip_blocks`, which is
    // how the reference renders them.
    env.set_syntax(
        minijinja::syntax::SyntaxConfig::builder()
            .trim_blocks(true)
            .lstrip_blocks(true)
            .build()
            .map_err(|err| RenderError::Template(err.to_string()))?,
    );
    env.add_function(
        "raise_exception",
        |message: String| -> Result<MjValue, MjError> {
            Err(MjError::new(ErrorKind::InvalidOperation, message))
        },
    );
    // Owned, because a registered function outlives this scope.
    let today = opts.today.unwrap_or("1970-01-01").to_string();
    env.add_function("strftime_now", move |_format: String| -> String {
        today.clone()
    });
    env.add_filter("tojson", |value: MjValue| -> Result<String, MjError> {
        to_json(&value).ok_or_else(|| MjError::new(ErrorKind::InvalidOperation, "tojson"))
    });

    let template = env
        .template_from_str(&source)
        .map_err(|err| RenderError::Template(err.to_string()))?
        .clone();

    let mut context: BTreeMap<String, MjValue> = BTreeMap::new();
    context.insert("messages".to_string(), messages(opts.messages));
    context.insert("tools".to_string(), tools(opts.tools));
    context.insert(
        "bos_token".to_string(),
        MjValue::from(opts.bos_token.to_string()),
    );
    context.insert(
        "eos_token".to_string(),
        MjValue::from(opts.eos_token.to_string()),
    );
    context.insert("add_bos".to_string(), MjValue::from(opts.add_bos));
    context.insert(
        "add_generation_prompt".to_string(),
        MjValue::from(opts.add_generation_prompt),
    );
    // `enable_thinking` is the name every template in the corpus uses; the
    // negated alias is accepted because some spell it that way.
    context.insert(
        "enable_thinking".to_string(),
        MjValue::from(!opts.disable_thinking),
    );
    context.insert(
        "disable_thinking".to_string(),
        MjValue::from(opts.disable_thinking),
    );
    if let Some(effort) = opts.reasoning_effort.clone() {
        let (value, _) = effort_note(opts.template, &effort);
        context.insert("reasoning_effort".to_string(), effort_value(&value));
        context.insert("reasoning_strength".to_string(), effort_value(&value));
    }

    let rendered = template
        .render(map_value(context))
        .map_err(|err| RenderError::Template(err.to_string()))?;
    Ok(rendered)
}

/// A number when the text parses as one, otherwise a string: a template that wants
/// a float must not receive `0.45` as text.
fn effort_value(text: &str) -> MjValue {
    match text.parse::<f64>() {
        Ok(number) => MjValue::from(number),
        Err(_) => MjValue::from(text),
    }
}

fn messages(messages: &[Message]) -> MjValue {
    MjValue::from_iter(messages.iter().map(|message| {
        let mut map: BTreeMap<String, MjValue> = BTreeMap::new();
        map.insert("role".to_string(), MjValue::from(message.role.as_str()));
        match message.content.as_ref() {
            Some(value) => map.insert("content".to_string(), from_value(value)),
            None => map.insert("content".to_string(), MjValue::from(())),
        };
        if !message.name.is_empty() {
            map.insert("name".to_string(), MjValue::from(message.name.as_str()));
        }
        if !message.tool_call_id.is_empty() {
            map.insert(
                "tool_call_id".to_string(),
                MjValue::from(message.tool_call_id.as_str()),
            );
        }
        if !message.tool_calls.is_empty() {
            map.insert(
                "tool_calls".to_string(),
                MjValue::from_iter(message.tool_calls.iter().map(|call| {
                    let mut call_map: BTreeMap<String, MjValue> = BTreeMap::new();
                    call_map.insert("id".to_string(), MjValue::from(call.id.as_str()));
                    call_map.insert("type".to_string(), MjValue::from(call.call_type.as_str()));
                    let mut function: BTreeMap<String, MjValue> = BTreeMap::new();
                    function.insert(
                        "name".to_string(),
                        MjValue::from(call.function.name.as_str()),
                    );
                    function.insert(
                        "arguments".to_string(),
                        call.function
                            .arguments
                            .as_ref()
                            .map(from_value)
                            .unwrap_or_else(|| MjValue::from(())),
                    );
                    call_map.insert("function".to_string(), map_value(function));
                    map_value(call_map)
                })),
            );
        }
        map_value(map)
    }))
}

fn tools(tools: &[Value]) -> MjValue {
    // An empty sequence, not `none`: templates guard with `is defined` and then
    // take `| length`, and `none` is defined but has no length.
    MjValue::from_iter(tools.iter().map(from_value))
}

/// The crate's JSON value as an engine value.
fn from_value(value: &Value) -> MjValue {
    match value {
        Value::Null => MjValue::from(()),
        Value::Bool(flag) => MjValue::from(*flag),
        Value::Number(number) => MjValue::from(*number),
        Value::String(text) => MjValue::from(text.as_str()),
        Value::Array(items) => MjValue::from_iter(items.iter().map(from_value)),
        Value::Object(map) => map_value(
            map.iter()
                .map(|(key, value)| (key.clone(), from_value(value)))
                .collect(),
        ),
    }
}

/// `tojson`. The crate's own JSON writer already reproduces Go's encoding, which
/// is what the templates were written against, so the engine value is converted
/// back to it and encoded once.
fn to_json(value: &MjValue) -> Option<String> {
    if value.is_none() || value.is_undefined() {
        return Some("null".to_string());
    }
    if let Some(text) = value.as_str() {
        return Some(format!("\"{}\"", escape(text)));
    }
    if value.kind() == minijinja::value::ValueKind::Bool {
        return Some(value.is_true().to_string());
    }
    if let Some(number) = value.as_i64() {
        return crate::template::value::go_json_number(number as f64).ok();
    }
    if let Ok(number) = f64::try_from(value.clone()) {
        return crate::template::value::go_json_number(number).ok();
    }
    if let Ok(items) = value.try_iter() {
        let rendered: Vec<String> = items.filter_map(|item| to_json(&item)).collect();
        return Some(format!("[{}]", rendered.join(",")));
    }
    None
}

fn escape(text: &str) -> String {
    let mut out = String::with_capacity(text.len());
    for ch in text.chars() {
        match ch {
            '"' => out.push_str("\\\""),
            '\\' => out.push_str("\\\\"),
            '\n' => out.push_str("\\n"),
            '\r' => out.push_str("\\r"),
            '\t' => out.push_str("\\t"),
            c if (c as u32) < 0x20 => out.push_str(&format!("\\u{:04x}", c as u32)),
            c => out.push(c),
        }
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    const CHATML: &str = "{% for m in messages %}<|im_start|>{{ m.role }}\n{{ m.content }}<|im_end|>\n{% endfor %}{% if add_generation_prompt %}<|im_start|>assistant\n{% endif %}";

    fn opts<'a>(template: &'a str) -> RenderOptions<'a> {
        RenderOptions {
            template,
            arch: "test",
            bos_token: "",
            eos_token: "",
            add_bos: false,
            add_generation_prompt: true,
            disable_thinking: false,
            messages: &[],
            tools: &[],
            today: Some("2026-12-03"),
            reasoning_effort: None,
            engine: crate::template::types::Engine::Jinja,
        }
    }

    #[test]
    fn a_chatml_template_renders_through_the_engine() {
        let messages = vec![Message {
            role: "user".to_string(),
            content: Some(Value::String("hello".to_string())),
            ..Default::default()
        }];
        let mut options = opts(CHATML);
        options.messages = &messages;
        let out = render(&options).expect("render");
        assert!(out.contains("<|im_start|>user\nhello<|im_end|>"), "{out:?}");
        assert!(out.ends_with("<|im_start|>assistant\n"), "{out:?}");
    }

    #[test]
    fn the_generation_block_is_passthrough() {
        let source = "a{%- generation -%}b{%- endgeneration -%}c";
        assert_eq!(strip_generation_tags(source), "abc");
        // A tag with the same prefix is left alone.
        assert_eq!(
            strip_generation_tags("a{%- generate -%}b"),
            "a{%- generate -%}b"
        );
    }

    #[test]
    fn raise_exception_becomes_a_render_error() {
        let mut options = opts("{{ raise_exception('bad effort') }}");
        options.reasoning_effort = Some("low".to_string());
        let error = render(&options).expect_err("must fail");
        assert!(format!("{error}").contains("bad effort"), "{error:?}");
    }

    #[test]
    fn a_number_reaches_a_number_template_unchanged() {
        let mut options = opts("{{ reasoning_effort }}");
        options.reasoning_effort = Some("0.45".to_string());
        assert_eq!(render(&options).expect("render"), "0.45");
    }

    #[test]
    fn a_level_reaches_a_number_template_as_its_float() {
        // The template mentions effort without naming any level, so it wants a
        // number: `low` cannot reach it as text.
        let mut options = opts("{{ reasoning_effort }}");
        options.reasoning_effort = Some("low".to_string());
        assert_eq!(render(&options).expect("render"), "0.3");
    }

    #[test]
    fn thinking_is_a_boolean_the_template_can_read() {
        let template = "{% if enable_thinking %}thinks{% else %}silent{% endif %}";
        let mut options = opts(template);
        assert_eq!(render(&options).expect("render"), "thinks");
        options.disable_thinking = true;
        assert_eq!(render(&options).expect("render"), "silent");
    }

    #[test]
    fn a_template_that_ignores_effort_says_so() {
        let (value, note) = effort_note("nothing here", "low");
        assert_eq!(value, "low");
        assert_eq!(
            note.unwrap(),
            "model template does not read reasoning effort. `low` ignored."
        );
    }

    #[test]
    fn a_float_template_is_given_a_number_for_a_level() {
        let template = "{% set eff = reasoning_effort if reasoning_effort is defined else 0.9 %}";
        let (value, note) = effort_note(template, "low");
        assert_eq!(value, "0.3");
        assert_eq!(
            note.unwrap(),
            "model template uses float reasoning effort. `0.3` used instead of `low`."
        );
    }

    #[test]
    fn a_named_template_is_given_a_name_for_a_number() {
        let template = "{% set low_effort = reasoning_effort == \"low\" %}";
        let (value, note) = effort_note(template, "0.45");
        assert_eq!(value, "low");
        assert_eq!(
            note.unwrap(),
            "model template uses named reasoning effort levels ('low'). `low` used instead of `0.45`."
        );
    }

    #[test]
    fn a_named_template_accepts_its_own_level_silently() {
        let template = "{% set low_effort = reasoning_effort == \"low\" %}";
        let (value, note) = effort_note(template, "low");
        assert_eq!(value, "low");
        assert_eq!(note, None);
    }

    #[test]
    fn a_name_a_named_template_does_not_distinguish_is_passed_through() {
        // Granite compares to "low" and appends its effort hint only for that
        // literal, so anything else already means "more effort". Coercing "max"
        // to "low" would invert the request.
        let template = "{% set low_effort = reasoning_effort == \"low\" %}";
        let (value, note) = effort_note(template, "max");
        assert_eq!(value, "max");
        assert_eq!(
            note.unwrap(),
            "model template distinguishes only 'low'; `max` is passed through and means anything else."
        );
    }

    #[test]
    fn a_documented_range_clamps_and_says_so() {
        let template = "raise if not in [0.0, 0.99], reasoning_strength";
        let (value, note) = effort_note(template, "1.4");
        assert_eq!(value, "0.99");
        assert_eq!(
            note.unwrap(),
            "reasoning effort is limited to 0.0..0.99. `0.99` used instead of `1.4`."
        );
    }

    #[test]
    fn a_value_that_is_neither_a_level_nor_a_number_is_passed_through() {
        let template = "{% set eff = reasoning_effort if reasoning_effort is defined else 0.9 %}";
        let (value, note) = effort_note(template, "banana");
        assert_eq!(value, "banana");
        assert!(
            note.unwrap().contains("neither a level"),
            "the note has to say what is wrong"
        );
    }

    #[test]
    fn level_and_float_mappings_round_trip() {
        for (level, float) in LEVELS {
            assert_eq!(float_level(float), level, "{level} -> {float} -> ?");
        }
    }
}
