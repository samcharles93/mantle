//! JSON file loaders for messages and tools.

use std::fmt;
use std::fs;
use std::path::Path;

use serde::{Serialize, Serializer};

use crate::template::types::Message;
use crate::template::value::Value;

/// Failure modes of [`load_messages_json`] and [`load_tools_json`].
#[derive(Debug)]
pub enum JsonFileError {
    /// Reading the file failed.
    Io(std::io::Error),
    /// The file was not valid JSON.
    Parse(serde_json::Error),
    /// An object payload had a `messages`/`tools` field that was not an array.
    FieldMustBeArray { field: &'static str },
    /// An object payload did not have a `messages`/`tools` field.
    MissingField { field: &'static str },
    /// The payload was neither an array nor an object.
    MustBeArrayOrObject { what: &'static str },
    /// A message could not be encoded back to JSON. Unreachable for decoded
    /// JSON.
    Encode {
        index: usize,
        source: serde_json::Error,
    },
    /// A message entry was not a JSON object.
    Decode {
        index: usize,
        source: serde_json::Error,
    },
}

impl fmt::Display for JsonFileError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Io(e) => write!(f, "{e}"),
            Self::Parse(e) => write!(f, "parse messages json: {e}"),
            Self::FieldMustBeArray { field } => write!(f, "{field} field must be an array"),
            Self::MissingField { field } => {
                write!(f, "{field} json object missing \"{field}\" field")
            }
            Self::MustBeArrayOrObject { what } => write!(f, "{what} json must be array or object"),
            Self::Encode { index, source } => write!(f, "encode message {index}: {source}"),
            Self::Decode { index, source } => write!(f, "decode message {index}: {source}"),
        }
    }
}

impl std::error::Error for JsonFileError {
    fn source(&self) -> Option<&(dyn std::error::Error + 'static)> {
        match self {
            Self::Io(e) => Some(e),
            Self::Parse(e) | Self::Encode { source: e, .. } | Self::Decode { source: e, .. } => {
                Some(e)
            }
            _ => None,
        }
    }
}

/// Reads a JSON file that is either a messages array or an object with a
/// `messages` field.
pub fn load_messages_json(path: impl AsRef<Path>) -> Result<Vec<Message>, JsonFileError> {
    let payload = read_payload(path)?;
    let items = match payload {
        serde_json::Value::Array(items) => items,
        serde_json::Value::Object(mut map) => match map.remove("messages") {
            Some(serde_json::Value::Array(items)) => items,
            Some(_) => {
                return Err(JsonFileError::FieldMustBeArray { field: "messages" });
            }
            None => return Err(JsonFileError::MissingField { field: "messages" }),
        },
        _ => {
            return Err(JsonFileError::MustBeArrayOrObject { what: "messages" });
        }
    };
    decode_messages(items)
}

/// Reads a JSON file that is either a tools array or an object with a `tools`
/// field.
pub fn load_tools_json(path: impl AsRef<Path>) -> Result<Vec<Value>, JsonFileError> {
    let payload = read_payload(path)?;
    match payload {
        serde_json::Value::Array(items) => Ok(items.into_iter().map(Value::from).collect()),
        serde_json::Value::Object(mut map) => match map.remove("tools") {
            Some(serde_json::Value::Array(items)) => {
                Ok(items.into_iter().map(Value::from).collect())
            }
            Some(_) => Err(JsonFileError::FieldMustBeArray { field: "tools" }),
            None => Err(JsonFileError::MissingField { field: "tools" }),
        },
        _ => Err(JsonFileError::MustBeArrayOrObject { what: "tools" }),
    }
}

fn read_payload(path: impl AsRef<Path>) -> Result<serde_json::Value, JsonFileError> {
    let raw = fs::read(path).map_err(JsonFileError::Io)?;
    serde_json::from_slice(&raw).map_err(JsonFileError::Parse)
}

fn decode_messages(items: Vec<serde_json::Value>) -> Result<Vec<Message>, JsonFileError> {
    let mut msgs = Vec::with_capacity(items.len());
    for (index, item) in items.into_iter().enumerate() {
        // Deserialising directly is equivalent to a JSON round trip here.
        let msg: Message = serde_json::from_value(item)
            .map_err(|source| JsonFileError::Decode { index, source })?;
        msgs.push(msg);
    }
    Ok(msgs)
}

impl From<serde_json::Value> for Value {
    fn from(value: serde_json::Value) -> Self {
        match value {
            serde_json::Value::Null => Self::Null,
            serde_json::Value::Bool(b) => Self::Bool(b),
            serde_json::Value::Number(n) => Self::Number(n.as_f64().unwrap_or(0.0)),
            serde_json::Value::String(s) => Self::String(s),
            serde_json::Value::Array(items) => {
                Self::Array(items.into_iter().map(Self::from).collect())
            }
            serde_json::Value::Object(map) => Self::Object(
                map.into_iter()
                    .map(|(key, value)| (key, Self::from(value)))
                    .collect(),
            ),
        }
    }
}

impl Serialize for Value {
    fn serialize<S: Serializer>(&self, serializer: S) -> Result<S::Ok, S::Error> {
        match self {
            Self::Null => serializer.serialize_none(),
            Self::Bool(b) => serializer.serialize_bool(*b),
            // Reuse the JSON number policy (integral floats as integers,
            // non-finite values as null) without converting whole subtrees.
            Self::Number(_) => serde_json::Value::from(self).serialize(serializer),
            Self::String(s) => serializer.serialize_str(s),
            Self::Array(items) => items.serialize(serializer),
            Self::Object(map) => map.serialize(serializer),
        }
    }
}

impl From<&Value> for serde_json::Value {
    fn from(value: &Value) -> Self {
        match value {
            Value::Null => Self::Null,
            Value::Bool(b) => Self::Bool(*b),
            Value::Number(n) => {
                if n.is_finite()
                    && n.fract() == 0.0
                    && *n >= i64::MIN as f64
                    && *n < i64::MAX as f64
                {
                    Self::Number((*n as i64).into())
                } else {
                    serde_json::Number::from_f64(*n)
                        .map(Self::Number)
                        .unwrap_or(Self::Null)
                }
            }
            Value::String(s) => Self::String(s.clone()),
            Value::Array(items) => Self::Array(items.iter().map(Self::from).collect()),
            Value::Object(map) => Self::Object(
                map.iter()
                    .map(|(key, value)| (key.clone(), Self::from(value)))
                    .collect(),
            ),
        }
    }
}
