//! The Jinja template engine, using `minijinja`.
//!
//! ## Additions for HuggingFace templates
//!
//! - `{% generation %}…{% endgeneration %}`: a training-only tag. It is removed
//!   before evaluation and its body kept.
//! - `raise_exception(msg)`: becomes a render error, so an invalid effort value
//!   is reported.
//! - `strftime_now(fmt)`: the date, fixed by
//!   [`crate::template::RenderOptions::today`] when set.
//! - `tojson`: JSON with HuggingFace's separators and `ensure_ascii=False`.
//!
//! ## Effort
//!
//! `reasoning_effort` is passed through as typed. Some templates compare it to
//! names and others require a number, so [`effort_note`] reads the template
//! and converts the value when needed.

use std::cell::RefCell;
use std::collections::BTreeMap;
use std::fmt::Write as _;
use std::io::{self, Write};
use std::sync::Arc;

use minijinja::value::{Enumerator, Kwargs, Object, ObjectExt, ObjectRepr, ValueKind};
use minijinja::{Environment, Error as MjError, ErrorKind, State, Value as MjValue};

use crate::template::error::RenderError;
use crate::template::types::{Message, RenderOptions};
use crate::template::value::Value;

/// Maximum chat template source length accepted by the Jinja engine.
pub(crate) const MAX_TEMPLATE_BYTES: usize = 256 * 1024;
/// Maximum Jinja execution fuel per render (stops infinite loops).
const MAX_TEMPLATE_FUEL: u64 = 500_000;
/// Maximum template macro/expression recursion depth.
const MAX_TEMPLATE_RECURSION: usize = 64;
/// Maximum rendered prompt length (stops exponential string-doubling bombs).
const MAX_RENDERED_BYTES: usize = 16 * 1024 * 1024;

/// A bounded UTF-8 byte buffer that rejects writes past `limit`.
struct CappedWriter {
    buf: Vec<u8>,
    limit: usize,
}

impl CappedWriter {
    fn new(limit: usize) -> Self {
        Self {
            buf: Vec::new(),
            limit,
        }
    }

    fn into_string(self) -> Result<String, RenderError> {
        String::from_utf8(self.buf)
            .map_err(|err| RenderError::Template(format!("invalid UTF-8 output: {err}")))
    }
}

impl Write for CappedWriter {
    fn write(&mut self, chunk: &[u8]) -> io::Result<usize> {
        let next = self
            .buf
            .len()
            .checked_add(chunk.len())
            .ok_or_else(|| io::Error::other("rendered prompt exceeded output limit"))?;
        if next > self.limit {
            return Err(io::Error::other(format!(
                "rendered prompt exceeds {} byte limit",
                self.limit
            )));
        }
        self.buf.extend_from_slice(chunk);
        Ok(chunk.len())
    }

    fn flush(&mut self) -> io::Result<()> {
        Ok(())
    }
}

/// Command-line levels and the number each maps to. Each number is the middle
/// of its band in [`float_level`], so converting back gives the same level.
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

/// The level whose band contains `value`: `0.45` is `low`, `0.55` is `medium`.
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
/// (`minijinja::Value::from_iter` builds a sequence, whose lookups all return
/// undefined.)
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
    /// The template does not use it.
    Unused,
    /// Named levels: the quoted literals the template compares it with.
    Named(Vec<String>),
    /// A number, optionally with the range the template documents.
    Number(Option<(f64, f64)>),
}

/// Reads the template to see how it uses `reasoning_effort`.
fn effort_kind(template: &str) -> EffortKind {
    if template.len() > MAX_TEMPLATE_BYTES
        || (!template.contains("reasoning_effort") && !template.contains("reasoning_strength"))
    {
        return EffortKind::Unused;
    }
    // Named levels are quoted literals compared with `==` or `!=`.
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
    // Map-based effort lookup, such as Glimmer's `reasoning_effort_map = {'low': 8, ...}`.
    for map_name in ["reasoning_effort_map", "reasoning_strength_map"] {
        if let Some(at) = template.find(map_name) {
            let tail = &template[at + map_name.len()..];
            if let Some(open) = tail.find('{')
                && let Some(close) = tail[open..].find('}')
            {
                let body = &tail[open + 1..open + close];
                for entry in body.split(',') {
                    let key_part = entry.split(':').next().unwrap_or("").trim();
                    let unquoted = key_part
                        .strip_prefix('\'')
                        .and_then(|s| s.strip_suffix('\''))
                        .or_else(|| key_part.strip_prefix('"').and_then(|s| s.strip_suffix('"')));
                    if let Some(name) = unquoted
                        && !name.is_empty()
                        && name.len() < 24
                        && !names.iter().any(|n| n == name)
                    {
                        names.push(name.to_string());
                    }
                }
            }
        }
    }
    if !names.is_empty() {
        return EffortKind::Named(names);
    }
    // A documented range, as in Inkling's error text.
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

/// Returns the value to pass to the template, and a warning if it differs
/// from the request.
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
            // Pass through a name the template does not compare against.
            // Templates treat "not this literal" as the other branch, so the
            // nearest name could invert the request.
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

/// Formats a number without trailing zeros: `0.30` prints as `0.3`.
fn trim_float(value: f64) -> String {
    let text = format!("{value:.2}");
    let trimmed = text.trim_end_matches('0').trim_end_matches('.');
    match trimmed.contains('.') {
        true => trimmed.to_string(),
        // Keep `0.0`, not `0`.
        false => format!("{trimmed}.0"),
    }
}

/// Removes `{% generation %}` tags and keeps their body. The tag marks training
/// spans, and Jinja does not know it.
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

struct Compiled {
    source: String,
    today: String,
    env: Environment<'static>,
}

thread_local! {
    static COMPILED: RefCell<Option<Compiled>> = const { RefCell::new(None) };
}

fn compile(source: &str, today: &str) -> Result<Compiled, RenderError> {
    let mut env = Environment::new();
    env.set_fuel(Some(MAX_TEMPLATE_FUEL));
    env.set_recursion_limit(MAX_TEMPLATE_RECURSION);
    // HuggingFace templates assume `trim_blocks` and `lstrip_blocks`.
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
    let date = today.to_owned();
    env.add_function("strftime_now", move |_format: String| -> String {
        date.clone()
    });
    env.add_filter(
        "tojson",
        |value: MjValue, kwargs: Kwargs| -> Result<String, MjError> {
            let sort_keys = kwargs.get::<Option<bool>>("sort_keys")?.unwrap_or(false);
            let ensure_ascii = kwargs.get::<Option<bool>>("ensure_ascii")?.unwrap_or(false);
            let indent = parse_indent(kwargs.get::<Option<MjValue>>("indent")?)?;
            let (item_sep, key_sep) = parse_separators(
                kwargs.get::<Option<MjValue>>("separators")?,
                indent.is_some(),
            )?;
            let fmt = JsonFormat {
                sort_keys,
                ensure_ascii,
                item_sep,
                key_sep,
                indent,
            };
            to_json(&value, &fmt)
        },
    );
    env.set_unknown_method_callback(unknown_method);
    env.add_template_owned("<string>", strip_generation_tags(source))
        .map_err(|err| RenderError::Template(err.to_string()))?;
    Ok(Compiled {
        source: source.to_owned(),
        today: today.to_owned(),
        env,
    })
}

pub(crate) fn render(opts: &RenderOptions<'_>) -> Result<String, RenderError> {
    if opts.template.len() > MAX_TEMPLATE_BYTES {
        return Err(RenderError::Template(format!(
            "chat template is {} bytes, exceeding {} byte limit",
            opts.template.len(),
            MAX_TEMPLATE_BYTES
        )));
    }
    let today = opts.today.unwrap_or("1970-01-01");
    COMPILED.with_borrow_mut(|slot| {
        let compiled = match slot {
            Some(c) if c.source == opts.template && c.today == today => c,
            _ => slot.insert(compile(opts.template, today)?),
        };
        evaluate(&compiled.env, opts)
    })
}

fn evaluate(env: &Environment<'_>, opts: &RenderOptions<'_>) -> Result<String, RenderError> {
    let template = env
        .get_template("<string>")
        .map_err(|err| RenderError::Template(err.to_string()))?;
    let mut context: BTreeMap<String, MjValue> = BTreeMap::new();
    context.insert("messages".to_string(), messages(opts.messages));
    // No tools leaves `tools` undefined, so each template's own
    // `if not tools is defined` default applies: Granite sets `[]` and takes
    // `| length`, Llama 3.2 sets `none` and emits its tool preamble only for a
    // real list. An empty list here would switch that preamble on.
    if !opts.tools.is_empty() {
        context.insert("tools".to_string(), tools(opts.tools));
    }
    context.insert("bos_token".to_string(), MjValue::from(opts.bos_token));
    context.insert("eos_token".to_string(), MjValue::from(opts.eos_token));
    context.insert("add_bos".to_string(), MjValue::from(opts.add_bos));
    context.insert(
        "add_generation_prompt".to_string(),
        MjValue::from(opts.add_generation_prompt),
    );
    // Also set the negated form, which some templates use instead.
    context.insert(
        "enable_thinking".to_string(),
        MjValue::from(!opts.disable_thinking),
    );
    context.insert(
        "disable_thinking".to_string(),
        MjValue::from(opts.disable_thinking),
    );
    if let Some(effort) = &opts.reasoning_effort {
        let (value, _) = effort_note(opts.template, effort);
        context.insert("reasoning_effort".to_string(), effort_value(&value));
        context.insert("reasoning_strength".to_string(), effort_value(&value));
    }

    let mut writer = CappedWriter::new(MAX_RENDERED_BYTES);
    template
        .render_captured_to(map_value(context), &mut writer)
        .map_err(|err| RenderError::Template(err.to_string()))?;
    writer.into_string()
}

/// A number if the text parses as one, otherwise a string, so a template that
/// wants a float gets one.
fn effort_value(text: &str) -> MjValue {
    match text.parse::<f64>() {
        Ok(number) => MjValue::from(number),
        Err(_) => MjValue::from(text),
    }
}

fn messages(messages: &[Message]) -> MjValue {
    MjValue::from_iter(messages.iter().map(message_value))
}

fn message_value(message: &Message) -> MjValue {
    let mut map: BTreeMap<String, MjValue> = BTreeMap::new();
    map.insert("role".to_string(), MjValue::from(message.role.as_str()));
    if let Some(value) = message.content.as_ref().filter(|v| !v.is_null()) {
        map.insert("content".to_string(), from_value(value));
    }
    if let Some(ref text) = message.reasoning_content
        && !text.is_empty()
    {
        map.insert(
            "reasoning_content".to_string(),
            MjValue::from(text.as_str()),
        );
    }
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
                if let Some(args) = call.function.arguments.as_ref().filter(|v| !v.is_null()) {
                    function.insert("arguments".to_string(), from_value(args));
                }
                call_map.insert("function".to_string(), map_value(function));
                map_value(call_map)
            })),
        );
    }
    map_value(map)
}

fn tools(tools: &[Value]) -> MjValue {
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

/// Maximum spaces per indentation level allowed by `tojson(indent=N)`.
const MAX_TOJSON_INDENT: usize = 64;

struct JsonFormat {
    sort_keys: bool,
    ensure_ascii: bool,
    item_sep: String,
    key_sep: String,
    indent: Option<usize>,
}

fn parse_indent(value: Option<MjValue>) -> Result<Option<usize>, MjError> {
    let Some(val) = value else {
        return Ok(None);
    };
    if val.is_none() || val.is_undefined() {
        return Ok(None);
    }
    if val.kind() == ValueKind::Bool {
        return Ok(val.is_true().then_some(2));
    }
    if let Some(n) = val.as_i64() {
        return Ok(Some(n.clamp(0, MAX_TOJSON_INDENT as i64) as usize));
    }
    if let Ok(n) = u64::try_from(val.clone()) {
        return Ok(Some(n.min(MAX_TOJSON_INDENT as u64) as usize));
    }
    Err(MjError::new(
        ErrorKind::InvalidOperation,
        "tojson indent must be an integer or none",
    ))
}

fn parse_separators(value: Option<MjValue>, has_indent: bool) -> Result<(String, String), MjError> {
    let Some(val) = value else {
        let item_sep = if has_indent { "," } else { ", " };
        return Ok((item_sep.to_string(), ": ".to_string()));
    };
    if val.is_none() || val.is_undefined() {
        let item_sep = if has_indent { "," } else { ", " };
        return Ok((item_sep.to_string(), ": ".to_string()));
    }
    let items: Vec<MjValue> = val
        .try_iter()
        .map_err(|_| {
            MjError::new(
                ErrorKind::InvalidOperation,
                "tojson separators must be a 2-tuple",
            )
        })?
        .collect();
    if items.len() != 2 {
        return Err(MjError::new(
            ErrorKind::InvalidOperation,
            "tojson separators must have 2 elements",
        ));
    }
    let item_sep = items[0].as_str().ok_or_else(|| {
        MjError::new(
            ErrorKind::InvalidOperation,
            "tojson separator must be a string",
        )
    })?;
    let key_sep = items[1].as_str().ok_or_else(|| {
        MjError::new(
            ErrorKind::InvalidOperation,
            "tojson separator must be a string",
        )
    })?;
    Ok((item_sep.to_string(), key_sep.to_string()))
}

fn tojson_size_limit_err() -> MjError {
    MjError::new(
        ErrorKind::InvalidOperation,
        "tojson output exceeded size limit",
    )
}

fn push_capped(out: &mut String, text: &str) -> Result<(), MjError> {
    let next = out
        .len()
        .checked_add(text.len())
        .ok_or_else(tojson_size_limit_err)?;
    if next > MAX_RENDERED_BYTES {
        return Err(tojson_size_limit_err());
    }
    out.push_str(text);
    Ok(())
}

fn push_spaces_capped(out: &mut String, count: usize) -> Result<(), MjError> {
    let next = out
        .len()
        .checked_add(count)
        .ok_or_else(tojson_size_limit_err)?;
    if next > MAX_RENDERED_BYTES {
        return Err(tojson_size_limit_err());
    }
    for _ in 0..count {
        out.push(' ');
    }
    Ok(())
}

/// `tojson`, encoding maps, sequences, strings, numbers, bools, and nulls
/// while enforcing [`MAX_RENDERED_BYTES`].
fn to_json(value: &MjValue, fmt: &JsonFormat) -> Result<String, MjError> {
    let mut out = String::new();
    write_json_value(value, fmt, 0, &mut out)?;
    Ok(out)
}

fn write_json_value(
    value: &MjValue,
    fmt: &JsonFormat,
    depth: usize,
    out: &mut String,
) -> Result<(), MjError> {
    if depth > MAX_TEMPLATE_RECURSION {
        return Err(MjError::new(
            ErrorKind::InvalidOperation,
            "tojson exceeded maximum nesting depth",
        ));
    }
    match value.kind() {
        ValueKind::Undefined | ValueKind::None => push_capped(out, "null"),
        ValueKind::Bool => push_capped(out, if value.is_true() { "true" } else { "false" }),
        ValueKind::Number => {
            let rendered = if let Some(number) = value.as_i64() {
                number.to_string()
            } else if let Ok(number) = u64::try_from(value.clone()) {
                number.to_string()
            } else if let Ok(number) = f64::try_from(value.clone()) {
                crate::template::value::json_number(number)
                    .map_err(|_| MjError::new(ErrorKind::InvalidOperation, "tojson"))?
            } else {
                return Err(MjError::new(ErrorKind::InvalidOperation, "tojson"));
            };
            push_capped(out, &rendered)
        }
        ValueKind::String => {
            let text = value
                .as_str()
                .ok_or_else(|| MjError::new(ErrorKind::InvalidOperation, "tojson"))?;
            write_escaped_json_capped(text, fmt.ensure_ascii, out)
        }
        ValueKind::Map => {
            let iter = value
                .try_iter()
                .map_err(|_| MjError::new(ErrorKind::InvalidOperation, "tojson"))?;
            let mut entries: Vec<(String, MjValue)> = Vec::new();
            for key in iter {
                let item = value
                    .get_item(&key)
                    .map_err(|_| MjError::new(ErrorKind::InvalidOperation, "tojson"))?;
                let key_str = key
                    .as_str()
                    .map(str::to_string)
                    .unwrap_or_else(|| key.to_string());
                entries.push((key_str, item));
            }
            if fmt.sort_keys {
                entries.sort_by(|a, b| a.0.cmp(&b.0));
            }
            if entries.is_empty() {
                return push_capped(out, "{}");
            }
            push_capped(out, "{")?;
            let child_indent = fmt
                .indent
                .map(|n| depth.saturating_add(1).saturating_mul(n));
            let close_indent = fmt.indent.map(|n| depth.saturating_mul(n));
            for (i, (k, v)) in entries.iter().enumerate() {
                if i > 0 {
                    push_capped(out, &fmt.item_sep)?;
                }
                if let Some(pad) = child_indent {
                    push_capped(out, "\n")?;
                    push_spaces_capped(out, pad)?;
                }
                write_escaped_json_capped(k, fmt.ensure_ascii, out)?;
                push_capped(out, &fmt.key_sep)?;
                write_json_value(v, fmt, depth + 1, out)?;
            }
            if let Some(pad) = close_indent {
                push_capped(out, "\n")?;
                push_spaces_capped(out, pad)?;
            }
            push_capped(out, "}")
        }
        ValueKind::Seq | ValueKind::Iterable => {
            let items: Vec<MjValue> = value
                .try_iter()
                .map_err(|_| MjError::new(ErrorKind::InvalidOperation, "tojson"))?
                .collect();
            if items.is_empty() {
                return push_capped(out, "[]");
            }
            push_capped(out, "[")?;
            let child_indent = fmt
                .indent
                .map(|n| depth.saturating_add(1).saturating_mul(n));
            let close_indent = fmt.indent.map(|n| depth.saturating_mul(n));
            for (i, item) in items.iter().enumerate() {
                if i > 0 {
                    push_capped(out, &fmt.item_sep)?;
                }
                if let Some(pad) = child_indent {
                    push_capped(out, "\n")?;
                    push_spaces_capped(out, pad)?;
                }
                write_json_value(item, fmt, depth + 1, out)?;
            }
            if let Some(pad) = close_indent {
                push_capped(out, "\n")?;
                push_spaces_capped(out, pad)?;
            }
            push_capped(out, "]")
        }
        _ => Err(MjError::new(ErrorKind::InvalidOperation, "tojson")),
    }
}

fn write_escaped_json_capped(
    text: &str,
    ensure_ascii: bool,
    out: &mut String,
) -> Result<(), MjError> {
    push_capped(out, "\"")?;
    let mut scratch = String::new();
    for ch in text.chars() {
        match ch {
            '"' => push_capped(out, "\\\"")?,
            '\\' => push_capped(out, "\\\\")?,
            '\u{8}' => push_capped(out, "\\b")?,
            '\u{c}' => push_capped(out, "\\f")?,
            '\n' => push_capped(out, "\\n")?,
            '\r' => push_capped(out, "\\r")?,
            '\t' => push_capped(out, "\\t")?,
            c if (c as u32) < 0x20 => {
                scratch.clear();
                let _ = write!(&mut scratch, "\\u{:04x}", c as u32);
                push_capped(out, &scratch)?;
            }
            c if ensure_ascii && !c.is_ascii() => {
                let mut units = [0u16; 2];
                for unit in c.encode_utf16(&mut units) {
                    scratch.clear();
                    let _ = write!(&mut scratch, "\\u{unit:04x}");
                    push_capped(out, &scratch)?;
                }
            }
            c => {
                let mut buf = [0u8; 4];
                push_capped(out, c.encode_utf8(&mut buf))?;
            }
        }
    }
    push_capped(out, "\"")
}

/// Python-compatible methods invoked by HuggingFace chat templates.
fn unknown_method(
    _state: &mut State<'_, '_>,
    value: &MjValue,
    method: &str,
    args: &[MjValue],
) -> Result<MjValue, MjError> {
    match value.kind() {
        ValueKind::String => {
            let text = value.as_str().unwrap_or_default();
            string_method(text, method, args)
        }
        ValueKind::Map => map_method(value, method, args),
        ValueKind::Seq => seq_method(value, method, args),
        _ => Err(MjError::from(ErrorKind::UnknownMethod)),
    }
}

fn string_method(text: &str, method: &str, args: &[MjValue]) -> Result<MjValue, MjError> {
    match method {
        "startswith" => match_affix(text, args, false),
        "endswith" => match_affix(text, args, true),
        "split" => py_split(text, args, false),
        "rsplit" => py_split(text, args, true),
        "strip" => py_strip(text, args, true, true),
        "lstrip" => py_strip(text, args, true, false),
        "rstrip" => py_strip(text, args, false, true),
        "replace" => py_replace(text, args),
        "lower" if args.is_empty() => Ok(MjValue::from(text.to_lowercase())),
        "upper" if args.is_empty() => Ok(MjValue::from(text.to_uppercase())),
        "title" if args.is_empty() => Ok(MjValue::from(py_title(text))),
        "find" => py_find(text, args),
        "splitlines" => py_splitlines(text, args),
        _ => Err(MjError::from(ErrorKind::UnknownMethod)),
    }
}

fn match_affix(text: &str, args: &[MjValue], suffix: bool) -> Result<MjValue, MjError> {
    let [needle] = args else {
        return Err(MjError::new(
            ErrorKind::InvalidOperation,
            "startswith/endswith expects 1 argument",
        ));
    };
    let matches_one = |affix: &str| {
        if suffix {
            text.ends_with(affix)
        } else {
            text.starts_with(affix)
        }
    };
    if let Some(affix) = needle.as_str() {
        return Ok(MjValue::from(matches_one(affix)));
    }
    if matches!(needle.kind(), ValueKind::Seq | ValueKind::Iterable) {
        for item in needle.try_iter()? {
            let Some(affix) = item.as_str() else {
                return Err(MjError::new(
                    ErrorKind::InvalidOperation,
                    "startswith/endswith tuple elements must be strings",
                ));
            };
            if matches_one(affix) {
                return Ok(MjValue::from(true));
            }
        }
        return Ok(MjValue::from(false));
    }
    Err(MjError::new(
        ErrorKind::InvalidOperation,
        "startswith/endswith argument must be a string or sequence of strings",
    ))
}

fn py_split(text: &str, args: &[MjValue], from_right: bool) -> Result<MjValue, MjError> {
    let (sep, maxsplit): (Option<&str>, i64) = match args {
        [] => (None, -1),
        [sep] => {
            let s = if sep.is_none() || sep.is_undefined() {
                None
            } else {
                Some(sep.as_str().ok_or_else(|| {
                    MjError::new(
                        ErrorKind::InvalidOperation,
                        "split separator must be a string",
                    )
                })?)
            };
            (s, -1)
        }
        [sep, max] => {
            let s = if sep.is_none() || sep.is_undefined() {
                None
            } else {
                Some(sep.as_str().ok_or_else(|| {
                    MjError::new(
                        ErrorKind::InvalidOperation,
                        "split separator must be a string",
                    )
                })?)
            };
            let n = max.as_i64().ok_or_else(|| {
                MjError::new(ErrorKind::InvalidOperation, "maxsplit must be an integer")
            })?;
            (s, n)
        }
        _ => {
            return Err(MjError::new(
                ErrorKind::InvalidOperation,
                "split accepts at most 2 arguments",
            ));
        }
    };

    if let Some(sep) = sep {
        if sep.is_empty() {
            return Err(MjError::new(ErrorKind::InvalidOperation, "empty separator"));
        }
        let parts: Vec<MjValue> = if maxsplit < 0 {
            text.split(sep).map(MjValue::from).collect()
        } else if from_right {
            let mut v: Vec<MjValue> = text
                .rsplitn((maxsplit as usize).saturating_add(1), sep)
                .map(MjValue::from)
                .collect();
            v.reverse();
            v
        } else {
            text.splitn((maxsplit as usize).saturating_add(1), sep)
                .map(MjValue::from)
                .collect()
        };
        return Ok(MjValue::from(parts));
    }

    if maxsplit < 0 {
        let parts: Vec<MjValue> = text.split_whitespace().map(MjValue::from).collect();
        return Ok(MjValue::from(parts));
    }
    let limit = maxsplit as usize;
    if from_right {
        let mut rest = text.trim_end();
        if rest.is_empty() {
            return Ok(MjValue::from(Vec::<MjValue>::new()));
        }
        let mut parts = Vec::new();
        for _ in 0..limit {
            let Some((ws_idx, ch)) = rest.char_indices().rev().find(|(_, c)| c.is_whitespace())
            else {
                break;
            };
            parts.push(MjValue::from(&rest[ws_idx + ch.len_utf8()..]));
            rest = rest[..ws_idx].trim_end();
            if rest.is_empty() {
                break;
            }
        }
        if !rest.is_empty() {
            parts.push(MjValue::from(rest));
        }
        parts.reverse();
        Ok(MjValue::from(parts))
    } else {
        let mut rest = text.trim_start();
        if rest.is_empty() {
            return Ok(MjValue::from(Vec::<MjValue>::new()));
        }
        let mut parts = Vec::new();
        for _ in 0..limit {
            let Some((ws_idx, _)) = rest.char_indices().find(|(_, c)| c.is_whitespace()) else {
                break;
            };
            parts.push(MjValue::from(&rest[..ws_idx]));
            rest = rest[ws_idx..].trim_start();
            if rest.is_empty() {
                break;
            }
        }
        if !rest.is_empty() {
            parts.push(MjValue::from(rest));
        }
        Ok(MjValue::from(parts))
    }
}

fn py_strip(text: &str, args: &[MjValue], left: bool, right: bool) -> Result<MjValue, MjError> {
    let chars: Option<&str> = match args {
        [] => None,
        [arg] if arg.is_none() || arg.is_undefined() => None,
        [arg] => Some(arg.as_str().ok_or_else(|| {
            MjError::new(
                ErrorKind::InvalidOperation,
                "strip argument must be a string",
            )
        })?),
        _ => {
            return Err(MjError::new(
                ErrorKind::InvalidOperation,
                "strip accepts at most 1 argument",
            ));
        }
    };
    let out = match (chars, left, right) {
        (None, true, true) => text.trim(),
        (None, true, false) => text.trim_start(),
        (None, false, true) => text.trim_end(),
        (Some(c), true, true) => text.trim_matches(|ch| c.contains(ch)),
        (Some(c), true, false) => text.trim_start_matches(|ch| c.contains(ch)),
        (Some(c), false, true) => text.trim_end_matches(|ch| c.contains(ch)),
        (_, false, false) => text,
    };
    Ok(MjValue::from(out))
}

fn py_replace(text: &str, args: &[MjValue]) -> Result<MjValue, MjError> {
    let (old, new, count): (&str, &str, Option<i64>) = match args {
        [old, new] => (
            old.as_str().ok_or_else(|| {
                MjError::new(ErrorKind::InvalidOperation, "replace old must be a string")
            })?,
            new.as_str().ok_or_else(|| {
                MjError::new(ErrorKind::InvalidOperation, "replace new must be a string")
            })?,
            None,
        ),
        [old, new, count] => (
            old.as_str().ok_or_else(|| {
                MjError::new(ErrorKind::InvalidOperation, "replace old must be a string")
            })?,
            new.as_str().ok_or_else(|| {
                MjError::new(ErrorKind::InvalidOperation, "replace new must be a string")
            })?,
            Some(count.as_i64().ok_or_else(|| {
                MjError::new(
                    ErrorKind::InvalidOperation,
                    "replace count must be an integer",
                )
            })?),
        ),
        _ => {
            return Err(MjError::new(
                ErrorKind::InvalidOperation,
                "replace expects 2 or 3 arguments",
            ));
        }
    };
    let replaced = match count {
        Some(n) if n >= 0 => text.replacen(old, new, n as usize),
        _ => text.replace(old, new),
    };
    Ok(MjValue::from(replaced))
}

fn py_title(text: &str) -> String {
    let mut out = String::with_capacity(text.len());
    let mut prev_cased = false;
    for ch in text.chars() {
        if ch.is_alphabetic() {
            if prev_cased {
                for lc in ch.to_lowercase() {
                    out.push(lc);
                }
            } else {
                for uc in ch.to_uppercase() {
                    out.push(uc);
                }
            }
            prev_cased = true;
        } else {
            out.push(ch);
            prev_cased = false;
        }
    }
    out
}

fn py_find(text: &str, args: &[MjValue]) -> Result<MjValue, MjError> {
    let [sub] = args else {
        return Err(MjError::new(
            ErrorKind::InvalidOperation,
            "find expects 1 argument",
        ));
    };
    let sub = sub.as_str().ok_or_else(|| {
        MjError::new(
            ErrorKind::InvalidOperation,
            "find argument must be a string",
        )
    })?;
    let pos = text
        .find(sub)
        .map(|byte_idx| text[..byte_idx].chars().count() as i64)
        .unwrap_or(-1);
    Ok(MjValue::from(pos))
}

fn py_splitlines(text: &str, args: &[MjValue]) -> Result<MjValue, MjError> {
    let keepends = match args {
        [] => false,
        [arg] => arg.is_true(),
        _ => {
            return Err(MjError::new(
                ErrorKind::InvalidOperation,
                "splitlines accepts at most 1 argument",
            ));
        }
    };
    let mut lines = Vec::new();
    let bytes = text.as_bytes();
    let mut start = 0usize;
    let mut i = 0usize;
    while i < bytes.len() {
        if bytes[i] == b'\r' {
            let next = if i + 1 < bytes.len() && bytes[i + 1] == b'\n' {
                i + 2
            } else {
                i + 1
            };
            let end = if keepends { next } else { i };
            lines.push(MjValue::from(&text[start..end]));
            start = next;
            i = next;
        } else if bytes[i] == b'\n' {
            let next = i + 1;
            let end = if keepends { next } else { i };
            lines.push(MjValue::from(&text[start..end]));
            start = next;
            i = next;
        } else {
            i += 1;
        }
    }
    if start < bytes.len() {
        lines.push(MjValue::from(&text[start..]));
    }
    Ok(MjValue::from(lines))
}

fn map_method(value: &MjValue, method: &str, args: &[MjValue]) -> Result<MjValue, MjError> {
    match (method, args) {
        ("get", [key]) => match value.get_item(key) {
            Ok(v) if !v.is_undefined() => Ok(v),
            _ => Ok(MjValue::from(())),
        },
        ("get", [key, fallback]) => match value.get_item(key) {
            Ok(v) if !v.is_undefined() => Ok(v),
            _ => Ok(fallback.clone()),
        },
        ("keys", []) => Ok(MjValue::from_iter(value.try_iter()?)),
        ("values", []) => {
            let mut vals = Vec::new();
            for key in value.try_iter()? {
                vals.push(value.get_item(&key)?);
            }
            Ok(MjValue::from(vals))
        }
        ("items", []) => {
            let mut pairs = Vec::new();
            for key in value.try_iter()? {
                let item = value.get_item(&key)?;
                pairs.push((key, item));
            }
            Ok(MjValue::from_iter(pairs))
        }
        _ => Err(MjError::from(ErrorKind::UnknownMethod)),
    }
}

fn seq_method(value: &MjValue, method: &str, args: &[MjValue]) -> Result<MjValue, MjError> {
    match (method, args) {
        ("copy", []) => {
            let items: Vec<MjValue> = value.try_iter()?.collect();
            Ok(MjValue::from(items))
        }
        ("index", [target]) => {
            for (i, item) in value.try_iter()?.enumerate() {
                if item == *target {
                    return Ok(MjValue::from(i as i64));
                }
            }
            Err(MjError::new(
                ErrorKind::InvalidOperation,
                "value is not in list",
            ))
        }
        _ => Err(MjError::from(ErrorKind::UnknownMethod)),
    }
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

    /// Both tool guards seen in the corpus: Llama 3.2 defaults a missing
    /// `tools` to `none` and gates its preamble on `is not none`; Granite
    /// defaults it to `[]` and takes `| length`.
    #[test]
    fn templates_see_no_tools_as_undefined() {
        let llama = "{%- if not tools is defined %}{%- set tools = none %}{%- endif %}\
                     {%- if tools is not none %}PREAMBLE{%- endif %}";
        let granite = "{%- if not tools is defined %}{%- set tools = [] %}{%- endif %}\
                       {%- if tools is iterable and tools | length > 0 %}TOOLS{%- endif %}ok";
        assert_eq!(render(&opts(llama)).expect("llama"), "");
        assert_eq!(render(&opts(granite)).expect("granite"), "ok");

        let listed = [Value::Object(BTreeMap::from([(
            "type".to_string(),
            Value::String("function".to_string()),
        )]))];
        let mut options = opts(llama);
        options.tools = &listed;
        assert_eq!(render(&options).expect("llama with tools"), "PREAMBLE");
        let mut options = opts(granite);
        options.tools = &listed;
        assert_eq!(render(&options).expect("granite with tools"), "TOOLSok");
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
    fn repeated_renders_do_not_share_errors_inputs_or_the_wrong_date() {
        let mut options = opts(
            "{% if not enable_thinking %}{{ raise_exception('disabled') }}{% endif %}{{ strftime_now('%Y-%m-%d') }} {{ bos_token }}",
        );
        options.bos_token = "a";
        assert_eq!(render(&options).unwrap(), "2026-12-03 a");
        options.disable_thinking = true;
        assert!(
            render(&options)
                .unwrap_err()
                .to_string()
                .contains("disabled")
        );
        options.disable_thinking = false;
        options.bos_token = "b";
        assert_eq!(render(&options).unwrap(), "2026-12-03 b");
        options.today = Some("2026-12-04");
        assert_eq!(render(&options).unwrap(), "2026-12-04 b");
    }

    #[test]
    fn a_number_reaches_a_number_template_unchanged() {
        let mut options = opts("{{ reasoning_effort }}");
        options.reasoning_effort = Some("0.45".to_string());
        assert_eq!(render(&options).expect("render"), "0.45");
    }

    #[test]
    fn a_level_reaches_a_number_template_as_its_float() {
        // Effort is mentioned but no level is named, so it wants a number.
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
        // Granite only checks for "low"; anything else already means more
        // effort. Converting "max" to "low" would invert the request.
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

    #[test]
    fn tojson_renders_maps_and_kwargs() {
        let mut inner = BTreeMap::new();
        inner.insert("b".to_string(), Value::Number(2.0));
        inner.insert("a".to_string(), Value::String("café 🚀".to_string()));
        let tools = vec![Value::Object(inner)];

        // Default Python separators on ContextMap (not a key array!).
        let mut options = opts("{{ tools[0] | tojson }}");
        options.tools = &tools;
        assert_eq!(
            render(&options).expect("default tojson"),
            r#"{"a": "café 🚀", "b": 2}"#
        );

        // Compact separators + sort_keys + ensure_ascii + extra harmless kwarg on dict literal.
        let tpl = r#"{{ {"z": 1, "a": "é"} | tojson(sort_keys=true, ensure_ascii=true, separators=(",", ":"), allow_nan=false) }}"#;
        let options = opts(tpl);
        assert_eq!(
            render(&options).expect("compact ascii tojson"),
            r#"{"a":"\u00e9","z":1}"#
        );

        // Pretty indent.
        let tpl = r#"{{ {"a": [1, 2]} | tojson(indent=2) }}"#;
        assert_eq!(
            render(&opts(tpl)).expect("indented tojson"),
            "{\n  \"a\": [\n    1,\n    2\n  ]\n}"
        );
    }

    #[test]
    fn python_string_map_and_seq_methods_work() {
        let tpl = concat!(
            "{{ 'hello world'.startswith(('hi', 'hel')) }}|",
            "{{ 'hello world'.endswith(('x', 'rld')) }}|",
            "{{ '  a  b  c  '.split(none, 1) | join('/') }}|",
            "{{ '  a  b  c  '.rsplit(none, 1) | join('/') }}|",
            "{{ 'a:b:c'.rsplit(':', 1) | join('/') }}|",
            "{{ 'xxhelloxx'.strip('x') }}|",
            "{{ 'xxhelloxx'.lstrip('x') }}|",
            "{{ 'xxhelloxx'.rstrip('x') }}|",
            "{{ 'a-b-b'.replace('b', 'c', 1) }}|",
            "{{ 'HeLLo'.lower() }}|",
            "{{ 'HeLLo'.upper() }}|",
            "{{ 'hello world'.title() }}|",
            "{{ 'héllo'.find('l') }}|",
            "{{ 'a\\r\\nb\\n'.splitlines() | join(',') }}|",
            "{% set d = {'k': 1, 'm': 2} %}",
            "{{ d.get('k') }}:{{ d.get('missing', 9) }}:{{ d.keys() | sort | join(',') }}:{{ d.values() | sort | join(',') }}|",
            "{% set items = ['x', 'y', 'z'] %}",
            "{{ items.copy() | join('') }}:{{ items.index('y') }}"
        );
        let out = render(&opts(tpl)).expect("py methods");
        assert_eq!(
            out,
            "True|True|a/b  c  |  a  b/c|a:b/c|hello|helloxx|xxhello|a-c-b|hello|HELLO|Hello World|2|a,b|1:9:k,m:1,2|xyz:1"
        );
    }

    #[test]
    fn reasoning_content_is_exposed_only_when_non_empty() {
        let messages = vec![
            Message {
                role: "assistant".to_string(),
                content: Some(Value::String("answer".to_string())),
                reasoning_content: Some("step by step".to_string()),
                ..Default::default()
            },
            Message {
                role: "assistant".to_string(),
                content: Some(Value::String("plain".to_string())),
                reasoning_content: Some(String::new()),
                ..Default::default()
            },
        ];
        let tpl = "{% for m in messages %}{% if m.reasoning_content is defined %}[{{ m.reasoning_content }}]{% else %}[none]{% endif %}{% endfor %}";
        let mut options = opts(tpl);
        options.messages = &messages;
        assert_eq!(render(&options).expect("render"), "[step by step][none]");
    }

    #[test]
    fn dict_get_missing_returns_none() {
        assert_eq!(
            render(&opts("{{ {}.get('missing') is none }}")).expect("dict get"),
            "True"
        );
        let messages = vec![Message {
            role: "tool".to_string(),
            content: None,
            ..Default::default()
        }];
        let mut options = opts("{{ messages[0].get('content') is none }}");
        options.messages = &messages;
        assert_eq!(render(&options).expect("message get"), "True");
    }

    #[test]
    fn tojson_huge_indent_is_clamped_without_oom() {
        let out = render(&opts(
            r#"{{ {"a": 1} | tojson(indent=9223372036854775807) }}"#,
        ))
        .expect("clamped indent must succeed cleanly");
        let pad = " ".repeat(MAX_TOJSON_INDENT);
        assert_eq!(out, format!("{{\n{pad}\"a\": 1\n}}"));
    }

    #[test]
    fn tojson_output_size_limit_is_enforced() {
        // 10 MiB of `"` expands to 20 MiB of `\"`, exceeding `MAX_RENDERED_BYTES`
        // (16 MiB) inside `to_json` with minimal Jinja fuel use.
        let messages = vec![Message {
            role: "user".to_string(),
            content: Some(Value::String("\"".repeat(10 * 1024 * 1024))),
            ..Default::default()
        }];
        let mut options = opts("{{ messages[0].content | tojson }}");
        options.messages = &messages;
        let err = render(&options).expect_err("oversized tojson must fail cleanly");
        assert!(
            err.to_string().contains("size limit"),
            "expected size limit error: {err}"
        );
    }

    #[test]
    fn glimmer_effort_map_passes_named_levels_instead_of_float() {
        let tpl = concat!(
            "{%- set reasoning_effort = reasoning_effort | default('xhigh', true) -%}",
            "{%- set reasoning_effort_map = {'low': 8, 'medium': 32, 'high': 256, 'xhigh': 512} -%}",
            "{%- if not (reasoning_effort is string and reasoning_effort in reasoning_effort_map) -%}",
            "{{- raise_exception('Unsupported reasoning_effort: ' ~ reasoning_effort) -}}",
            "{%- endif -%}",
            "{{ reasoning_effort_map[reasoning_effort] }}"
        );
        for (level, want) in [
            ("low", "8"),
            ("medium", "32"),
            ("high", "256"),
            ("xhigh", "512"),
        ] {
            let mut options = opts(tpl);
            options.reasoning_effort = Some(level.to_string());
            assert_eq!(render(&options).expect(level), want);
        }
    }

    #[test]
    fn agnes_moe_chat_template_renders_effort_identity_and_thinking_toggle() {
        let tpl = concat!(
            "{%- set enable_thinking = enable_thinking | default(none) -%}",
            "{%- set reasoning_effort = reasoning_effort | default(none) -%}",
            "{%- if enable_thinking is none -%}",
            "{%- set effort = reasoning_effort if reasoning_effort is not none else 'xhigh' -%}",
            "{%- elif enable_thinking -%}",
            "{%- set effort = reasoning_effort if reasoning_effort is not none else 'xhigh' -%}",
            "{%- else -%}",
            "{%- set effort = 'off' -%}",
            "{%- endif -%}",
            "{%- set effort_label = 'high' if effort == 'medium' else effort -%}",
            "{{- '<|im_start|>system\\nReasoning effort is set to ' + effort_label + '.<|im_end|>\\n' -}}",
            "{%- for message in messages -%}",
            "{%- if message.get('role') == 'user' -%}",
            "{{- '<|im_start|>user\\n' + message.get('content') + '<|im_end|>\\n' -}}",
            "{%- elif message.get('role') == 'assistant' -%}",
            "{{- '<|im_start|>assistant\\n<think>' -}}",
            "{%- generation -%}",
            "{{- (message.get('reasoning_content') or '') + '</think>' + (message.get('content') or '') + '<|im_end|>' -}}",
            "{%- endgeneration -%}",
            "{{- '\\n' -}}",
            "{%- endif -%}",
            "{%- endfor -%}",
            "{%- if add_generation_prompt -%}",
            "{{- '<|im_start|>assistant\\n<think>' -}}",
            "{%- if effort == 'off' -%}{{- '</think>' -}}{%- endif -%}",
            "{%- endif -%}"
        );
        let messages = vec![Message {
            role: "user".to_string(),
            content: Some(Value::String("hi".to_string())),
            ..Default::default()
        }];
        let mut options = opts(tpl);
        options.arch = "agnes_moe";
        options.messages = &messages;
        options.add_generation_prompt = true;
        let out = render(&options).expect("default thinking");
        assert!(out.contains("Reasoning effort is set to xhigh."));
        assert!(out.ends_with("<|im_start|>assistant\n<think>"));

        let mut no_think = opts(tpl);
        no_think.arch = "agnes_moe";
        no_think.messages = &messages;
        no_think.add_generation_prompt = true;
        no_think.disable_thinking = true;
        let out = render(&no_think).expect("disabled thinking");
        assert!(out.contains("Reasoning effort is set to off."));
        assert!(out.ends_with("<|im_start|>assistant\n<think></think>"));
    }
}
