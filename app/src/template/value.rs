//! JSON-shaped values and the two text encodings the renderers use.
//!
//! Message content and tool arguments are untyped. Renderers either encode
//! them as JSON (tool schemas, system content, non-string blocks) or print
//! them as plain text (numeric tool arguments, Mistral tool results). Both
//! affect the prompt, so they are implemented here instead of with
//! `serde_json`:
//!
//! - JSON escapes `<`, `>`, `&`, U+2028 and U+2029, sorts object keys, and
//!   picks fixed or scientific float notation by magnitude.
//! - Plain text prints floats in `%g` style and maps as `map[k:v ...]` in key
//!   order.
//!
//! Numbers are always `f64`, so JSON `5.0` and `5` render the same.

use std::collections::BTreeMap;
use std::fmt;

use serde::de::{self, Deserialize, Deserializer, MapAccess, SeqAccess, Visitor};

/// A JSON value.
#[derive(Clone, Debug, PartialEq)]
pub enum Value {
    Null,
    Bool(bool),
    /// Every JSON number, including integers, is stored as `f64`.
    Number(f64),
    String(String),
    Array(Vec<Value>),
    /// A JSON object, with sorted keys.
    Object(BTreeMap<String, Value>),
}

impl Value {
    pub fn as_str(&self) -> Option<&str> {
        match self {
            Self::String(s) => Some(s),
            _ => None,
        }
    }

    pub fn as_array(&self) -> Option<&[Value]> {
        match self {
            Self::Array(items) => Some(items),
            _ => None,
        }
    }

    pub fn as_object(&self) -> Option<&BTreeMap<String, Value>> {
        match self {
            Self::Object(map) => Some(map),
            _ => None,
        }
    }

    /// Object lookup. Returns `None` for a missing key and for a non-object.
    pub fn get(&self, key: &str) -> Option<&Value> {
        self.as_object().and_then(|map| map.get(key))
    }

    /// The key exists and its value is not null.
    pub fn get_non_null(&self, key: &str) -> Option<&Value> {
        self.get(key).filter(|v| !matches!(v, Self::Null))
    }

    pub fn is_null(&self) -> bool {
        matches!(self, Self::Null)
    }
}

/// A value that cannot be encoded as JSON. Only non-finite floats cause this.
#[derive(Clone, Debug, PartialEq)]
pub struct JsonError {
    repr: String,
}

impl JsonError {
    fn non_finite(value: f64) -> Self {
        Self {
            repr: go_sprint_number(value),
        }
    }
}

impl fmt::Display for JsonError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "json: unsupported value: {}", self.repr)
    }
}

impl std::error::Error for JsonError {}

/// Encodes a value as JSON.
pub fn go_json_string(value: &Value) -> Result<String, JsonError> {
    let mut out = String::new();
    write_json(value, &mut out)?;
    Ok(out)
}

fn write_json(value: &Value, out: &mut String) -> Result<(), JsonError> {
    match value {
        Value::Null => out.push_str("null"),
        Value::Bool(true) => out.push_str("true"),
        Value::Bool(false) => out.push_str("false"),
        Value::Number(n) => out.push_str(&go_json_number(*n)?),
        Value::String(s) => write_json_string(s, out),
        Value::Array(items) => {
            out.push('[');
            for (i, item) in items.iter().enumerate() {
                if i > 0 {
                    out.push(',');
                }
                write_json(item, out)?;
            }
            out.push(']');
        }
        Value::Object(map) => {
            out.push('{');
            for (i, (key, item)) in map.iter().enumerate() {
                if i > 0 {
                    out.push(',');
                }
                write_json_string(key, out);
                out.push(':');
                write_json(item, out)?;
            }
            out.push('}');
        }
    }
    Ok(())
}

/// JSON string escaping: quote, backslash, `\b` `\f` `\n` `\r` `\t`, `\u00XX`
/// for other control bytes, and `<`, `>`, `&` as `<`, `>`, `&`.
fn write_json_string(s: &str, out: &mut String) {
    out.push('"');
    for ch in s.chars() {
        match ch {
            '"' => out.push_str("\\\""),
            '\\' => out.push_str("\\\\"),
            '\u{8}' => out.push_str("\\b"),
            '\u{c}' => out.push_str("\\f"),
            '\n' => out.push_str("\\n"),
            '\r' => out.push_str("\\r"),
            '\t' => out.push_str("\\t"),
            '<' => out.push_str("\\u003c"),
            '>' => out.push_str("\\u003e"),
            '&' => out.push_str("\\u0026"),
            '\u{2028}' => out.push_str("\\u2028"),
            '\u{2029}' => out.push_str("\\u2029"),
            c if (c as u32) < 0x20 => {
                out.push_str("\\u00");
                out.push(hex_digit((c as u32) >> 4));
                out.push(hex_digit((c as u32) & 0xF));
            }
            c => out.push(c),
        }
    }
    out.push('"');
}

fn hex_digit(n: u32) -> char {
    match n {
        0..=9 => char::from(b'0' + n as u8),
        _ => char::from(b'a' + (n as u8 - 10)),
    }
}

/// A value as plain text: `<nil>`, `[a b]`, `map[k:v]`.
pub fn go_sprint(value: &Value) -> String {
    match value {
        Value::Null => "<nil>".to_string(),
        Value::Bool(true) => "true".to_string(),
        Value::Bool(false) => "false".to_string(),
        Value::Number(n) => go_sprint_number(*n),
        Value::String(s) => s.clone(),
        Value::Array(items) => {
            let mut out = String::from("[");
            for (i, item) in items.iter().enumerate() {
                if i > 0 {
                    out.push(' ');
                }
                out.push_str(&go_sprint(item));
            }
            out.push(']');
            out
        }
        Value::Object(map) => {
            let mut out = String::from("map[");
            for (i, (key, item)) in map.iter().enumerate() {
                if i > 0 {
                    out.push(' ');
                }
                out.push_str(key);
                out.push(':');
                out.push_str(&go_sprint(item));
            }
            out.push(']');
            out
        }
    }
}

/// [`go_sprint`] for an optional value; `None` prints as `<nil>`.
pub fn go_sprint_opt(value: Option<&Value>) -> String {
    match value {
        Some(value) => go_sprint(value),
        None => "<nil>".to_string(),
    }
}

/// A float in shortest `%g` form.
pub fn go_sprint_number(n: f64) -> String {
    if n.is_nan() {
        return "NaN".to_string();
    }
    if n.is_infinite() {
        return if n.is_sign_negative() { "-Inf" } else { "+Inf" }.to_string();
    }
    let (neg, digits, exp10) = shortest_digits(n);
    // Scientific notation for exponents outside [-4, 6).
    let exp = exp10 - 1;
    if !(-4..6).contains(&exp) {
        format_scientific(neg, &digits, exp, false)
    } else {
        format_fixed(neg, &digits, exp10)
    }
}

/// A float as JSON.
pub fn go_json_number(n: f64) -> Result<String, JsonError> {
    if !n.is_finite() {
        return Err(JsonError::non_finite(n));
    }
    let (neg, digits, exp10) = shortest_digits(n);
    let exp = exp10 - 1;
    let abs = n.abs();
    if abs != 0.0 && (abs < 1e-6 || abs >= 1e21) {
        Ok(format_scientific(neg, &digits, exp, true))
    } else {
        Ok(format_fixed(neg, &digits, exp10))
    }
}

/// Shortest round-trip decimal digits of `n`.
///
/// Returns `(negative, digits, exp10)` where the value is
/// `0.digits * 10^exp10` and `digits[0]` is the most significant digit.
/// Zero is `(sign, "0", 1)`.
fn shortest_digits(n: f64) -> (bool, Vec<u8>, i32) {
    let neg = n.is_sign_negative();
    // Rust's `{:e}` is the shortest representation that round-trips, with a
    // single leading digit, e.g. "3.0000000000000004e-1".
    let repr = format!("{:e}", n.abs());
    let (mantissa, exponent) = match repr.split_once('e') {
        Some(parts) => parts,
        None => (repr.as_str(), "0"),
    };
    let exp: i32 = exponent.parse().unwrap_or(0);
    let mut digits: Vec<u8> = mantissa.bytes().filter(|b| *b != b'.').collect();
    // Strip leading zeros; `{:e}` only produces one before the point for zero.
    let first_nonzero = digits.iter().position(|b| *b != b'0');
    match first_nonzero {
        Some(index) => {
            digits.drain(..index);
            while digits.last() == Some(&b'0') {
                digits.pop();
            }
            (neg, digits, exp + 1)
        }
        None => (neg, vec![b'0'], 1),
    }
}

/// Renders digits with the decimal point after `exp10` digits.
fn format_fixed(neg: bool, digits: &[u8], exp10: i32) -> String {
    let mut out = String::new();
    if neg {
        out.push('-');
    }
    let len = digits.len() as i32;
    if exp10 <= 0 {
        out.push_str("0.");
        for _ in 0..(-exp10) {
            out.push('0');
        }
        out.push_str(digit_str(digits));
    } else if exp10 >= len {
        out.push_str(digit_str(digits));
        for _ in 0..(exp10 - len) {
            out.push('0');
        }
    } else {
        let split = exp10 as usize;
        out.push_str(digit_str(&digits[..split]));
        out.push('.');
        out.push_str(digit_str(&digits[split..]));
    }
    out
}

/// Renders `d[.ddd]e±XX`. With `json`, a single-digit negative exponent drops
/// its leading zero (`e-9`); otherwise the exponent keeps two digits.
fn format_scientific(neg: bool, digits: &[u8], exp: i32, json: bool) -> String {
    let mut out = String::new();
    if neg {
        out.push('-');
    }
    out.push(char::from(digits[0]));
    if digits.len() > 1 {
        out.push('.');
        out.push_str(digit_str(&digits[1..]));
    }
    out.push('e');
    if exp < 0 {
        out.push('-');
    } else {
        out.push('+');
    }
    let magnitude = exp.unsigned_abs();
    let text = magnitude.to_string();
    let mut exponent = String::with_capacity(3);
    if text.len() < 2 {
        exponent.push('0');
    }
    exponent.push_str(&text);
    if json && exp < 0 && exponent.len() == 2 && exponent.starts_with('0') {
        // Drop the leading zero for e-0X only.
        exponent.remove(0);
    }
    out.push_str(&exponent);
    out
}

fn digit_str(digits: &[u8]) -> &str {
    // `digits` only ever holds ASCII b'0'..=b'9'.
    std::str::from_utf8(digits).unwrap_or("")
}

/// Double-quotes a string with `%q`-style escapes, for printable input.
pub(crate) fn go_quote(s: &str) -> String {
    let mut out = String::with_capacity(s.len() + 2);
    out.push('"');
    for ch in s.chars() {
        match ch {
            '"' => out.push_str("\\\""),
            '\\' => out.push_str("\\\\"),
            '\u{7}' => out.push_str("\\a"),
            '\u{8}' => out.push_str("\\b"),
            '\u{c}' => out.push_str("\\f"),
            '\n' => out.push_str("\\n"),
            '\r' => out.push_str("\\r"),
            '\t' => out.push_str("\\t"),
            '\u{b}' => out.push_str("\\v"),
            c if c.is_control() => {
                let code = c as u32;
                if code < 0x80 {
                    out.push_str("\\x");
                    out.push(hex_digit(code >> 4));
                    out.push(hex_digit(code & 0xF));
                } else {
                    out.push_str(&format!("\\u{code:04x}"));
                }
            }
            c => out.push(c),
        }
    }
    out.push('"');
    out
}

impl<'de> Deserialize<'de> for Value {
    fn deserialize<D: Deserializer<'de>>(deserializer: D) -> Result<Self, D::Error> {
        deserializer.deserialize_any(ValueVisitor)
    }
}

struct ValueVisitor;

impl<'de> Visitor<'de> for ValueVisitor {
    type Value = Value;

    fn expecting(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str("any JSON value")
    }

    fn visit_bool<E: de::Error>(self, v: bool) -> Result<Value, E> {
        Ok(Value::Bool(v))
    }

    fn visit_i64<E: de::Error>(self, v: i64) -> Result<Value, E> {
        Ok(Value::Number(v as f64))
    }

    fn visit_u64<E: de::Error>(self, v: u64) -> Result<Value, E> {
        Ok(Value::Number(v as f64))
    }

    fn visit_f64<E: de::Error>(self, v: f64) -> Result<Value, E> {
        Ok(Value::Number(v))
    }

    fn visit_str<E: de::Error>(self, v: &str) -> Result<Value, E> {
        Ok(Value::String(v.to_string()))
    }

    fn visit_string<E: de::Error>(self, v: String) -> Result<Value, E> {
        Ok(Value::String(v))
    }

    fn visit_unit<E: de::Error>(self) -> Result<Value, E> {
        Ok(Value::Null)
    }

    fn visit_none<E: de::Error>(self) -> Result<Value, E> {
        Ok(Value::Null)
    }

    fn visit_some<D: Deserializer<'de>>(self, d: D) -> Result<Value, D::Error> {
        Value::deserialize(d)
    }

    fn visit_seq<A: SeqAccess<'de>>(self, mut seq: A) -> Result<Value, A::Error> {
        let mut items = Vec::new();
        while let Some(item) = seq.next_element::<Value>()? {
            items.push(item);
        }
        Ok(Value::Array(items))
    }

    fn visit_map<A: MapAccess<'de>>(self, mut map: A) -> Result<Value, A::Error> {
        let mut out = BTreeMap::new();
        while let Some((key, value)) = map.next_entry::<String, Value>()? {
            out.insert(key, value);
        }
        Ok(Value::Object(out))
    }
}

#[cfg(test)]
mod escape_tests {
    use super::*;

    /// Short escapes for control characters.
    #[test]
    fn control_escapes() {
        let v = Value::String("\u{7}\u{8}\u{c}\u{b}\u{1}".into());
        assert_eq!(go_json_string(&v).unwrap(), r#""\u0007\b\f\u000b\u0001""#);
        assert_eq!(go_quote("\u{7}\u{8}\u{c}\u{b}\u{1}"), r#""\a\b\f\v\x01""#);
    }
}
