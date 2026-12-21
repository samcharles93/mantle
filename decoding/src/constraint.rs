//! Constrained decoding over token vocabularies, starting with JSON and JSON Schema.
//!
//! Provides [`LogitConstraint`] for masking disallowed token logits and
//! advancing constraint state as tokens are selected, [`VocabTable`] for
//! mapping token IDs to byte pieces, [`JsonSchema`] for zero-dependency
//! recursive-descent JSON Schema parsing, and [`JsonConstraint`] for
//! incremental byte-level JSON + schema validation.

use std::collections::BTreeMap;
use std::fmt;
use std::str::FromStr;
use std::sync::Arc;

/// Incremental token-level constraint applied during sampling.
pub trait LogitConstraint: Send {
    /// Mask disallowed token logits to `f32::NEG_INFINITY` in place.
    fn mask_logits(&mut self, logits: &mut [f32]);

    /// Advance the constraint state after `token` has been selected.
    fn advance(&mut self, token: usize);

    /// Whether the constraint has reached an accepting / complete state
    /// (so EOS / stop tokens may be emitted).
    fn is_complete(&self) -> bool;

    /// Reset the constraint back to its initial state.
    fn reset(&mut self);
}

/// Vocabulary byte pieces and EOS token IDs used by byte-level constraints.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct VocabTable {
    pieces: Vec<Vec<u8>>,
    eos_ids: Vec<usize>,
}

impl VocabTable {
    /// Construct from owned token byte pieces and EOS token IDs.
    pub fn new(pieces: Vec<Vec<u8>>, eos_ids: Vec<usize>) -> Self {
        Self { pieces, eos_ids }
    }

    /// Construct from any slice of byte-like pieces and EOS token IDs.
    pub fn from_slices<B: AsRef<[u8]>>(pieces: &[B], eos_ids: &[usize]) -> Self {
        Self {
            pieces: pieces.iter().map(|b| b.as_ref().to_vec()).collect(),
            eos_ids: eos_ids.to_vec(),
        }
    }

    pub fn len(&self) -> usize {
        self.pieces.len()
    }

    pub fn is_empty(&self) -> bool {
        self.pieces.is_empty()
    }

    pub fn piece(&self, id: usize) -> Option<&[u8]> {
        self.pieces.get(id).map(Vec::as_slice)
    }

    pub fn eos_ids(&self) -> &[usize] {
        &self.eos_ids
    }

    pub fn is_eos(&self, id: usize) -> bool {
        self.eos_ids.contains(&id)
    }
}

/// Error returned when parsing a JSON document or JSON Schema fails.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct SchemaError {
    pub message: String,
    pub offset: usize,
}

impl SchemaError {
    fn new(message: impl Into<String>, offset: usize) -> Self {
        Self {
            message: message.into(),
            offset,
        }
    }
}

impl fmt::Display for SchemaError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "schema error at byte {}: {}", self.offset, self.message)
    }
}

impl std::error::Error for SchemaError {}

/// Parsed JSON value produced by the zero-dependency recursive-descent parser.
#[derive(Clone, Debug, PartialEq)]
pub enum JsonValue {
    Null,
    Bool(bool),
    Integer(i64),
    Number(f64),
    String(String),
    Array(Vec<JsonValue>),
    Object(BTreeMap<String, JsonValue>),
}

impl JsonValue {
    /// Parse a JSON value from a string slice.
    pub fn parse(input: &str) -> Result<Self, SchemaError> {
        let mut parser = JsonParser::new(input);
        let value = parser.parse_value()?;
        parser.skip_ws();
        if !parser.is_eof() {
            return Err(SchemaError::new(
                "trailing characters after JSON value",
                parser.pos,
            ));
        }
        Ok(value)
    }

    /// Encode this value into compact canonical JSON bytes for enum matching.
    pub fn to_canonical_bytes(&self) -> Vec<u8> {
        let mut out = Vec::new();
        self.write_canonical(&mut out);
        out
    }

    fn write_canonical(&self, out: &mut Vec<u8>) {
        match self {
            Self::Null => out.extend_from_slice(b"null"),
            Self::Bool(true) => out.extend_from_slice(b"true"),
            Self::Bool(false) => out.extend_from_slice(b"false"),
            Self::Integer(n) => out.extend_from_slice(n.to_string().as_bytes()),
            Self::Number(n) => out.extend_from_slice(n.to_string().as_bytes()),
            Self::String(s) => write_json_string(s, out),
            Self::Array(items) => {
                out.push(b'[');
                for (i, item) in items.iter().enumerate() {
                    if i > 0 {
                        out.push(b',');
                    }
                    item.write_canonical(out);
                }
                out.push(b']');
            }
            Self::Object(map) => {
                out.push(b'{');
                for (i, (k, v)) in map.iter().enumerate() {
                    if i > 0 {
                        out.push(b',');
                    }
                    write_json_string(k, out);
                    out.push(b':');
                    v.write_canonical(out);
                }
                out.push(b'}');
            }
        }
    }
}

fn write_json_string(s: &str, out: &mut Vec<u8>) {
    out.push(b'"');
    for ch in s.chars() {
        match ch {
            '"' => out.extend_from_slice(b"\\\""),
            '\\' => out.extend_from_slice(b"\\\\"),
            '\x08' => out.extend_from_slice(b"\\b"),
            '\x0c' => out.extend_from_slice(b"\\f"),
            '\n' => out.extend_from_slice(b"\\n"),
            '\r' => out.extend_from_slice(b"\\r"),
            '\t' => out.extend_from_slice(b"\\t"),
            c if (c as u32) < 0x20 => {
                let code = c as u32;
                out.extend_from_slice(format!("\\u{code:04x}").as_bytes());
            }
            c => {
                let mut buf = [0u8; 4];
                out.extend_from_slice(c.encode_utf8(&mut buf).as_bytes());
            }
        }
    }
    out.push(b'"');
}

struct JsonParser<'a> {
    bytes: &'a [u8],
    src: &'a str,
    pos: usize,
}

impl<'a> JsonParser<'a> {
    fn new(src: &'a str) -> Self {
        Self {
            bytes: src.as_bytes(),
            src,
            pos: 0,
        }
    }

    fn is_eof(&self) -> bool {
        self.pos >= self.bytes.len()
    }

    fn peek(&self) -> Option<u8> {
        self.bytes.get(self.pos).copied()
    }

    fn skip_ws(&mut self) {
        while let Some(b) = self.peek() {
            if is_json_ws(b) {
                self.pos += 1;
            } else {
                break;
            }
        }
    }

    fn expect_byte(&mut self, expected: u8) -> Result<(), SchemaError> {
        match self.peek() {
            Some(b) if b == expected => {
                self.pos += 1;
                Ok(())
            }
            Some(b) => Err(SchemaError::new(
                format!("expected '{}', found '{}'", expected as char, b as char),
                self.pos,
            )),
            None => Err(SchemaError::new(
                format!("expected '{}', found EOF", expected as char),
                self.pos,
            )),
        }
    }

    fn parse_value(&mut self) -> Result<JsonValue, SchemaError> {
        self.skip_ws();
        match self.peek() {
            Some(b'{') => self.parse_object().map(JsonValue::Object),
            Some(b'[') => self.parse_array().map(JsonValue::Array),
            Some(b'"') => self.parse_string().map(JsonValue::String),
            Some(b't') => self.parse_literal(b"true", JsonValue::Bool(true)),
            Some(b'f') => self.parse_literal(b"false", JsonValue::Bool(false)),
            Some(b'n') => self.parse_literal(b"null", JsonValue::Null),
            Some(b'-' | b'0'..=b'9') => self.parse_number(),
            Some(b) => Err(SchemaError::new(
                format!("unexpected character '{}'", b as char),
                self.pos,
            )),
            None => Err(SchemaError::new("unexpected EOF", self.pos)),
        }
    }

    fn parse_literal(&mut self, lit: &[u8], val: JsonValue) -> Result<JsonValue, SchemaError> {
        if self.bytes[self.pos..].starts_with(lit) {
            self.pos += lit.len();
            Ok(val)
        } else {
            Err(SchemaError::new("invalid literal", self.pos))
        }
    }

    fn parse_object(&mut self) -> Result<BTreeMap<String, JsonValue>, SchemaError> {
        self.expect_byte(b'{')?;
        self.skip_ws();
        let mut map = BTreeMap::new();
        if self.peek() == Some(b'}') {
            self.pos += 1;
            return Ok(map);
        }
        loop {
            self.skip_ws();
            let key = self.parse_string()?;
            self.skip_ws();
            self.expect_byte(b':')?;
            let val = self.parse_value()?;
            map.insert(key, val);
            self.skip_ws();
            match self.peek() {
                Some(b',') => self.pos += 1,
                Some(b'}') => {
                    self.pos += 1;
                    return Ok(map);
                }
                _ => return Err(SchemaError::new("expected ',' or '}' in object", self.pos)),
            }
        }
    }

    fn parse_array(&mut self) -> Result<Vec<JsonValue>, SchemaError> {
        self.expect_byte(b'[')?;
        self.skip_ws();
        let mut items = Vec::new();
        if self.peek() == Some(b']') {
            self.pos += 1;
            return Ok(items);
        }
        loop {
            items.push(self.parse_value()?);
            self.skip_ws();
            match self.peek() {
                Some(b',') => self.pos += 1,
                Some(b']') => {
                    self.pos += 1;
                    return Ok(items);
                }
                _ => return Err(SchemaError::new("expected ',' or ']' in array", self.pos)),
            }
        }
    }

    fn parse_string(&mut self) -> Result<String, SchemaError> {
        self.expect_byte(b'"')?;
        let mut out = String::new();
        while let Some(b) = self.peek() {
            if b == b'"' {
                self.pos += 1;
                return Ok(out);
            }
            if b == b'\\' {
                self.pos += 1;
                let esc = self
                    .peek()
                    .ok_or_else(|| SchemaError::new("unterminated escape", self.pos))?;
                self.pos += 1;
                match esc {
                    b'"' => out.push('"'),
                    b'\\' => out.push('\\'),
                    b'/' => out.push('/'),
                    b'b' => out.push('\x08'),
                    b'f' => out.push('\x0c'),
                    b'n' => out.push('\n'),
                    b'r' => out.push('\r'),
                    b't' => out.push('\t'),
                    b'u' => {
                        let code = self.parse_hex4()?;
                        if (0xD800..=0xDBFF).contains(&code) {
                            if !self.bytes[self.pos..].starts_with(b"\\u") {
                                return Err(SchemaError::new("unpaired high surrogate", self.pos));
                            }
                            self.pos += 2;
                            let low = self.parse_hex4()?;
                            if !(0xDC00..=0xDFFF).contains(&low) {
                                return Err(SchemaError::new("invalid low surrogate", self.pos));
                            }
                            let cp =
                                0x10000 + (((code as u32 - 0xD800) << 10) | (low as u32 - 0xDC00));
                            let ch = char::from_u32(cp)
                                .ok_or_else(|| SchemaError::new("invalid unicode", self.pos))?;
                            out.push(ch);
                        } else {
                            let ch = char::from_u32(code as u32)
                                .ok_or_else(|| SchemaError::new("invalid unicode", self.pos))?;
                            out.push(ch);
                        }
                    }
                    _ => return Err(SchemaError::new("invalid string escape", self.pos - 1)),
                }
            } else if b < 0x20 {
                return Err(SchemaError::new("unescaped control character", self.pos));
            } else if b < 0x80 {
                out.push(b as char);
                self.pos += 1;
            } else {
                let ch = self.src[self.pos..]
                    .chars()
                    .next()
                    .ok_or_else(|| SchemaError::new("invalid UTF-8", self.pos))?;
                out.push(ch);
                self.pos += ch.len_utf8();
            }
        }
        Err(SchemaError::new("unterminated string", self.pos))
    }

    fn parse_hex4(&mut self) -> Result<u16, SchemaError> {
        if self.pos + 4 > self.bytes.len() {
            return Err(SchemaError::new("truncated unicode escape", self.pos));
        }
        let hex = &self.src[self.pos..self.pos + 4];
        let val = u16::from_str_radix(hex, 16)
            .map_err(|_| SchemaError::new("invalid hex in unicode escape", self.pos))?;
        self.pos += 4;
        Ok(val)
    }

    fn parse_number(&mut self) -> Result<JsonValue, SchemaError> {
        let start = self.pos;
        if self.peek() == Some(b'-') {
            self.pos += 1;
        }
        match self.peek() {
            Some(b'0') => self.pos += 1,
            Some(b'1'..=b'9') => {
                while matches!(self.peek(), Some(b'0'..=b'9')) {
                    self.pos += 1;
                }
            }
            _ => return Err(SchemaError::new("invalid number", self.pos)),
        }
        let mut is_float = false;
        if self.peek() == Some(b'.') {
            is_float = true;
            self.pos += 1;
            if !matches!(self.peek(), Some(b'0'..=b'9')) {
                return Err(SchemaError::new("expected digit after '.'", self.pos));
            }
            while matches!(self.peek(), Some(b'0'..=b'9')) {
                self.pos += 1;
            }
        }
        if matches!(self.peek(), Some(b'e' | b'E')) {
            is_float = true;
            self.pos += 1;
            if matches!(self.peek(), Some(b'+' | b'-')) {
                self.pos += 1;
            }
            if !matches!(self.peek(), Some(b'0'..=b'9')) {
                return Err(SchemaError::new("expected exponent digit", self.pos));
            }
            while matches!(self.peek(), Some(b'0'..=b'9')) {
                self.pos += 1;
            }
        }
        let slice = &self.src[start..self.pos];
        if !is_float && let Ok(i) = slice.parse::<i64>() {
            return Ok(JsonValue::Integer(i));
        }
        let f = slice
            .parse::<f64>()
            .map_err(|_| SchemaError::new("number out of range", start))?;
        Ok(JsonValue::Number(f))
    }
}

type SchemaId = usize;
const ANY_SCHEMA_ID: SchemaId = 1;

#[derive(Clone, Debug, PartialEq, Eq)]
enum SchemaType {
    Any,
    Object,
    Array,
    String,
    Integer,
    Number,
    Boolean,
    Null,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum AdditionalProperties {
    AllowAny,
    Deny,
    Schema(SchemaId),
}

#[derive(Clone, Debug, PartialEq)]
struct SchemaNode {
    schema_type: SchemaType,
    properties: BTreeMap<String, SchemaId>,
    required: Vec<String>,
    additional_properties: AdditionalProperties,
    items: Option<SchemaId>,
    enum_values: Option<Vec<Vec<u8>>>,
}

impl SchemaNode {
    fn any() -> Self {
        Self {
            schema_type: SchemaType::Any,
            properties: BTreeMap::new(),
            required: Vec::new(),
            additional_properties: AdditionalProperties::AllowAny,
            items: None,
            enum_values: None,
        }
    }
}

/// Compiled JSON Schema representation for constrained decoding.
#[derive(Clone, Debug, PartialEq)]
pub struct JsonSchema {
    nodes: Arc<Vec<SchemaNode>>,
}

impl JsonSchema {
    /// Schema matching any valid JSON object (`json_object` mode).
    pub fn any_object() -> Self {
        let root = SchemaNode {
            schema_type: SchemaType::Object,
            properties: BTreeMap::new(),
            required: Vec::new(),
            additional_properties: AdditionalProperties::AllowAny,
            items: None,
            enum_values: None,
        };
        Self {
            nodes: Arc::new(vec![root, SchemaNode::any()]),
        }
    }

    /// Parse a JSON Schema from a JSON string.
    pub fn parse(schema_str: &str) -> Result<Self, SchemaError> {
        let root_val = JsonValue::parse(schema_str)?;
        // Reserve index 0 for root and index 1 for the shared `Any` node.
        let mut nodes = vec![SchemaNode::any(), SchemaNode::any()];
        let root_node = compile_schema_node(&root_val, &mut nodes)?;
        nodes[0] = root_node;
        Ok(Self {
            nodes: Arc::new(nodes),
        })
    }

    fn node(&self, id: SchemaId) -> &SchemaNode {
        &self.nodes[id]
    }
}

impl FromStr for JsonSchema {
    type Err = SchemaError;

    fn from_str(s: &str) -> Result<Self, Self::Err> {
        Self::parse(s)
    }
}

fn compile_schema_node(
    val: &JsonValue,
    nodes: &mut Vec<SchemaNode>,
) -> Result<SchemaNode, SchemaError> {
    let JsonValue::Object(obj) = val else {
        return Err(SchemaError::new("schema node must be a JSON object", 0));
    };

    let mut properties = BTreeMap::new();
    if let Some(props_val) = obj.get("properties") {
        let JsonValue::Object(props_map) = props_val else {
            return Err(SchemaError::new("'properties' must be an object", 0));
        };
        for (k, v) in props_map {
            let id = alloc_schema_node(v, nodes)?;
            properties.insert(k.clone(), id);
        }
    }

    let mut required = Vec::new();
    if let Some(req_val) = obj.get("required") {
        let JsonValue::Array(req_arr) = req_val else {
            return Err(SchemaError::new("'required' must be an array", 0));
        };
        for item in req_arr {
            let JsonValue::String(s) = item else {
                return Err(SchemaError::new("'required' items must be strings", 0));
            };
            required.push(s.clone());
        }
        required.sort();
        required.dedup();
    }

    let additional_properties = match obj.get("additionalProperties") {
        None | Some(JsonValue::Bool(true)) => AdditionalProperties::AllowAny,
        Some(JsonValue::Bool(false)) => AdditionalProperties::Deny,
        Some(schema @ JsonValue::Object(_)) => {
            AdditionalProperties::Schema(alloc_schema_node(schema, nodes)?)
        }
        Some(_) => {
            return Err(SchemaError::new(
                "'additionalProperties' must be a boolean or object",
                0,
            ));
        }
    };

    let items = match obj.get("items") {
        None => None,
        Some(schema @ JsonValue::Object(_)) => Some(alloc_schema_node(schema, nodes)?),
        Some(_) => return Err(SchemaError::new("'items' must be an object", 0)),
    };

    let enum_values = match obj.get("enum") {
        None => None,
        Some(JsonValue::Array(vals)) => {
            if vals.is_empty() {
                return Err(SchemaError::new("'enum' must not be empty", 0));
            }
            Some(vals.iter().map(JsonValue::to_canonical_bytes).collect())
        }
        Some(_) => return Err(SchemaError::new("'enum' must be an array", 0)),
    };

    let schema_type = match obj.get("type") {
        Some(JsonValue::String(t)) => match t.as_str() {
            "object" => SchemaType::Object,
            "array" => SchemaType::Array,
            "string" => SchemaType::String,
            "integer" => SchemaType::Integer,
            "number" => SchemaType::Number,
            "boolean" => SchemaType::Boolean,
            "null" => SchemaType::Null,
            other => {
                return Err(SchemaError::new(
                    format!("unsupported schema type '{other}'"),
                    0,
                ));
            }
        },
        Some(_) => return Err(SchemaError::new("'type' must be a string", 0)),
        None => {
            if !properties.is_empty()
                || !required.is_empty()
                || additional_properties != AdditionalProperties::AllowAny
            {
                SchemaType::Object
            } else if items.is_some() {
                SchemaType::Array
            } else {
                SchemaType::Any
            }
        }
    };

    Ok(SchemaNode {
        schema_type,
        properties,
        required,
        additional_properties,
        items,
        enum_values,
    })
}

fn alloc_schema_node(
    val: &JsonValue,
    nodes: &mut Vec<SchemaNode>,
) -> Result<SchemaId, SchemaError> {
    let node = compile_schema_node(val, nodes)?;
    let id = nodes.len();
    nodes.push(node);
    Ok(id)
}

#[inline]
fn is_json_ws(b: u8) -> bool {
    matches!(b, b' ' | b'\t' | b'\n' | b'\r')
}

#[inline]
fn is_value_delimiter(b: u8) -> bool {
    is_json_ws(b) || matches!(b, b',' | b'}' | b']')
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum StringEscape {
    None,
    Backslash,
    Unicode(u8),
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum NumberState {
    AfterMinus,
    LeadingZero,
    IntDigits,
    AfterDot,
    FracDigits,
    AfterExp,
    AfterExpSign,
    ExpDigits,
}

#[derive(Clone, Debug)]
struct ObjectFrame {
    schema: SchemaId,
    seen_props: Vec<bool>,
    seen_required: Vec<bool>,
}

impl ObjectFrame {
    fn new(schema: SchemaId, node: &SchemaNode) -> Self {
        Self {
            schema,
            seen_props: vec![false; node.properties.len()],
            seen_required: vec![false; node.required.len()],
        }
    }

    fn all_required_seen(&self) -> bool {
        self.seen_required.iter().all(|&s| s)
    }

    fn can_start_any_key(&self, schema: &JsonSchema) -> bool {
        let node = schema.node(self.schema);
        node.additional_properties != AdditionalProperties::Deny
            || self.seen_props.iter().any(|&seen| !seen)
    }

    fn mark_key_and_resolve(&mut self, key: &str, schema: &JsonSchema) -> Option<SchemaId> {
        let node = schema.node(self.schema);
        if let Ok(req_idx) = node.required.binary_search_by(|r| r.as_str().cmp(key)) {
            self.seen_required[req_idx] = true;
        }
        for (idx, (prop_name, &prop_schema)) in node.properties.iter().enumerate() {
            if prop_name == key {
                self.seen_props[idx] = true;
                return Some(prop_schema);
            }
        }
        match node.additional_properties {
            AdditionalProperties::AllowAny => Some(ANY_SCHEMA_ID),
            AdditionalProperties::Schema(id) => Some(id),
            AdditionalProperties::Deny => None,
        }
    }
}

#[derive(Clone, Debug)]
struct ArrayFrame {
    item_schema: SchemaId,
}

#[derive(Clone, Debug)]
enum Frame {
    Object(ObjectFrame),
    Array(ArrayFrame),
}

#[derive(Clone, Debug)]
enum Phase {
    ExpectValue {
        schema: SchemaId,
    },
    InString {
        escape: StringEscape,
    },
    InNumber {
        state: NumberState,
        integer_only: bool,
    },
    Literal {
        bytes: &'static [u8],
        pos: usize,
    },
    InEnum {
        schema: SchemaId,
        prefix: Vec<u8>,
    },
    ObjectAfterOpen,
    ObjectExpectKey,
    ObjectKey {
        key_buf: Vec<u8>,
        escape: StringEscape,
        unicode_acc: u16,
    },
    ObjectAfterKey {
        val_schema: SchemaId,
    },
    ObjectAfterValue,
    ArrayAfterOpen,
    ArrayAfterValue,
    Done,
}

#[derive(Clone, Debug)]
struct JsonFsm {
    stack: Vec<Frame>,
    phase: Phase,
}

impl JsonFsm {
    fn new() -> Self {
        Self {
            stack: Vec::new(),
            phase: Phase::ExpectValue { schema: 0 },
        }
    }

    fn is_complete(&self, schema: &JsonSchema) -> bool {
        match &self.phase {
            Phase::Done => true,
            Phase::InNumber { state, .. } if self.stack.is_empty() => matches!(
                state,
                NumberState::LeadingZero
                    | NumberState::IntDigits
                    | NumberState::FracDigits
                    | NumberState::ExpDigits
            ),
            Phase::InEnum {
                schema: sid,
                prefix,
            } if self.stack.is_empty() => schema
                .node(*sid)
                .enum_values
                .as_ref()
                .is_some_and(|vals| vals.iter().any(|v| v == prefix)),
            _ => false,
        }
    }

    fn allowed_first_bytes(&self, schema: &JsonSchema) -> [bool; 256] {
        let mut allowed = [false; 256];
        match &self.phase {
            Phase::ExpectValue { schema: sid } => {
                set_ws(&mut allowed);
                let node = schema.node(*sid);
                if let Some(vals) = &node.enum_values {
                    for v in vals {
                        if let Some(&b) = v.first() {
                            allowed[b as usize] = true;
                        }
                    }
                    return allowed;
                }
                match node.schema_type {
                    SchemaType::Any => {
                        allowed[b'{' as usize] = true;
                        allowed[b'[' as usize] = true;
                        allowed[b'"' as usize] = true;
                        allowed[b't' as usize] = true;
                        allowed[b'f' as usize] = true;
                        allowed[b'n' as usize] = true;
                        allowed[b'-' as usize] = true;
                        for b in b'0'..=b'9' {
                            allowed[b as usize] = true;
                        }
                    }
                    SchemaType::Object => allowed[b'{' as usize] = true,
                    SchemaType::Array => allowed[b'[' as usize] = true,
                    SchemaType::String => allowed[b'"' as usize] = true,
                    SchemaType::Boolean => {
                        allowed[b't' as usize] = true;
                        allowed[b'f' as usize] = true;
                    }
                    SchemaType::Null => allowed[b'n' as usize] = true,
                    SchemaType::Integer | SchemaType::Number => {
                        allowed[b'-' as usize] = true;
                        for b in b'0'..=b'9' {
                            allowed[b as usize] = true;
                        }
                    }
                }
            }
            Phase::InString { escape } => {
                set_string_allowed(&mut allowed, *escape);
            }
            Phase::InNumber {
                state,
                integer_only,
            } => match state {
                NumberState::AfterMinus => {
                    for b in b'0'..=b'9' {
                        allowed[b as usize] = true;
                    }
                }
                NumberState::LeadingZero => {
                    if !integer_only {
                        allowed[b'.' as usize] = true;
                        allowed[b'e' as usize] = true;
                        allowed[b'E' as usize] = true;
                    }
                    self.set_after_value_delimiters(&mut allowed, schema);
                }
                NumberState::IntDigits => {
                    for b in b'0'..=b'9' {
                        allowed[b as usize] = true;
                    }
                    if !integer_only {
                        allowed[b'.' as usize] = true;
                        allowed[b'e' as usize] = true;
                        allowed[b'E' as usize] = true;
                    }
                    self.set_after_value_delimiters(&mut allowed, schema);
                }
                NumberState::AfterDot | NumberState::AfterExpSign => {
                    for b in b'0'..=b'9' {
                        allowed[b as usize] = true;
                    }
                }
                NumberState::FracDigits => {
                    for b in b'0'..=b'9' {
                        allowed[b as usize] = true;
                    }
                    allowed[b'e' as usize] = true;
                    allowed[b'E' as usize] = true;
                    self.set_after_value_delimiters(&mut allowed, schema);
                }
                NumberState::AfterExp => {
                    allowed[b'+' as usize] = true;
                    allowed[b'-' as usize] = true;
                    for b in b'0'..=b'9' {
                        allowed[b as usize] = true;
                    }
                }
                NumberState::ExpDigits => {
                    for b in b'0'..=b'9' {
                        allowed[b as usize] = true;
                    }
                    self.set_after_value_delimiters(&mut allowed, schema);
                }
            },
            Phase::Literal { bytes, pos } => {
                if let Some(&b) = bytes.get(*pos) {
                    allowed[b as usize] = true;
                }
            }
            Phase::InEnum {
                schema: sid,
                prefix,
            } => {
                if let Some(vals) = &schema.node(*sid).enum_values {
                    let mut exact_match = false;
                    for v in vals {
                        if v == prefix {
                            exact_match = true;
                        } else if v.starts_with(prefix) {
                            allowed[v[prefix.len()] as usize] = true;
                        }
                    }
                    if exact_match {
                        self.set_after_value_delimiters(&mut allowed, schema);
                    }
                }
            }
            Phase::ObjectAfterOpen => {
                set_ws(&mut allowed);
                if let Some(Frame::Object(obj)) = self.stack.last() {
                    if obj.all_required_seen() {
                        allowed[b'}' as usize] = true;
                    }
                    if obj.can_start_any_key(schema) {
                        allowed[b'"' as usize] = true;
                    }
                }
            }
            Phase::ObjectExpectKey => {
                set_ws(&mut allowed);
                allowed[b'"' as usize] = true;
            }
            Phase::ObjectKey {
                key_buf, escape, ..
            } => {
                if let Some(Frame::Object(obj)) = self.stack.last()
                    && schema.node(obj.schema).additional_properties == AdditionalProperties::Deny
                {
                    if *escape == StringEscape::None {
                        let node = schema.node(obj.schema);
                        for (idx, (prop, _)) in node.properties.iter().enumerate() {
                            if obj.seen_props[idx] {
                                continue;
                            }
                            let pb = prop.as_bytes();
                            if pb == key_buf.as_slice() {
                                allowed[b'"' as usize] = true;
                            } else if pb.starts_with(key_buf) {
                                let next_b = pb[key_buf.len()];
                                if next_b == b'"' || next_b == b'\\' || next_b < 0x20 {
                                    allowed[b'\\' as usize] = true;
                                } else {
                                    allowed[next_b as usize] = true;
                                }
                            }
                        }
                    } else {
                        set_string_allowed(&mut allowed, *escape);
                    }
                } else {
                    set_string_allowed(&mut allowed, *escape);
                }
            }
            Phase::ObjectAfterKey { .. } => {
                set_ws(&mut allowed);
                allowed[b':' as usize] = true;
            }
            Phase::ObjectAfterValue => {
                set_ws(&mut allowed);
                if let Some(Frame::Object(obj)) = self.stack.last() {
                    if obj.all_required_seen() {
                        allowed[b'}' as usize] = true;
                    }
                    if obj.can_start_any_key(schema) {
                        allowed[b',' as usize] = true;
                    }
                }
            }
            Phase::ArrayAfterOpen => {
                set_ws(&mut allowed);
                allowed[b']' as usize] = true;
                if let Some(Frame::Array(arr)) = self.stack.last() {
                    let item_fsm = JsonFsm {
                        stack: Vec::new(),
                        phase: Phase::ExpectValue {
                            schema: arr.item_schema,
                        },
                    };
                    let item_first = item_fsm.allowed_first_bytes(schema);
                    for (dst, &src) in allowed.iter_mut().zip(item_first.iter()) {
                        *dst |= src;
                    }
                }
            }
            Phase::ArrayAfterValue => {
                set_ws(&mut allowed);
                allowed[b',' as usize] = true;
                allowed[b']' as usize] = true;
            }
            Phase::Done => {
                set_ws(&mut allowed);
            }
        }
        allowed
    }

    fn set_after_value_delimiters(&self, allowed: &mut [bool; 256], schema: &JsonSchema) {
        set_ws(allowed);
        match self.stack.last() {
            None => {}
            Some(Frame::Array(_)) => {
                allowed[b',' as usize] = true;
                allowed[b']' as usize] = true;
            }
            Some(Frame::Object(obj)) => {
                if obj.all_required_seen() {
                    allowed[b'}' as usize] = true;
                }
                if obj.can_start_any_key(schema) {
                    allowed[b',' as usize] = true;
                }
            }
        }
    }

    fn finish_value(&mut self) {
        match self.stack.last() {
            None => self.phase = Phase::Done,
            Some(Frame::Array(_)) => self.phase = Phase::ArrayAfterValue,
            Some(Frame::Object(_)) => self.phase = Phase::ObjectAfterValue,
        }
    }

    fn step_byte(&mut self, b: u8, schema: &JsonSchema) -> Result<(), ()> {
        let phase = std::mem::replace(&mut self.phase, Phase::Done);
        match phase {
            Phase::ExpectValue { schema: sid } => {
                if is_json_ws(b) {
                    self.phase = Phase::ExpectValue { schema: sid };
                    return Ok(());
                }
                let node = schema.node(sid);
                if node.enum_values.is_some() {
                    self.phase = Phase::InEnum {
                        schema: sid,
                        prefix: Vec::new(),
                    };
                    return self.step_byte(b, schema);
                }
                match node.schema_type {
                    SchemaType::Any => self.start_any_value(b, sid, schema),
                    SchemaType::Object => {
                        if b == b'{' {
                            self.stack.push(Frame::Object(ObjectFrame::new(sid, node)));
                            self.phase = Phase::ObjectAfterOpen;
                            Ok(())
                        } else {
                            Err(())
                        }
                    }
                    SchemaType::Array => {
                        if b == b'[' {
                            let item_schema = node.items.unwrap_or(ANY_SCHEMA_ID);
                            self.stack.push(Frame::Array(ArrayFrame { item_schema }));
                            self.phase = Phase::ArrayAfterOpen;
                            Ok(())
                        } else {
                            Err(())
                        }
                    }
                    SchemaType::String => {
                        if b == b'"' {
                            self.phase = Phase::InString {
                                escape: StringEscape::None,
                            };
                            Ok(())
                        } else {
                            Err(())
                        }
                    }
                    SchemaType::Boolean => match b {
                        b't' => {
                            self.phase = Phase::Literal {
                                bytes: b"true",
                                pos: 1,
                            };
                            Ok(())
                        }
                        b'f' => {
                            self.phase = Phase::Literal {
                                bytes: b"false",
                                pos: 1,
                            };
                            Ok(())
                        }
                        _ => Err(()),
                    },
                    SchemaType::Null => {
                        if b == b'n' {
                            self.phase = Phase::Literal {
                                bytes: b"null",
                                pos: 1,
                            };
                            Ok(())
                        } else {
                            Err(())
                        }
                    }
                    SchemaType::Integer => self.start_number(b, true),
                    SchemaType::Number => self.start_number(b, false),
                }
            }
            Phase::InString { escape } => {
                if let Some(next_esc) = step_string_byte(b, escape)? {
                    self.phase = Phase::InString { escape: next_esc };
                } else {
                    self.finish_value();
                }
                Ok(())
            }
            Phase::InNumber {
                state,
                integer_only,
            } => self.step_number(b, state, integer_only, schema),
            Phase::Literal { bytes, pos } => {
                if bytes.get(pos) == Some(&b) {
                    let next = pos + 1;
                    if next == bytes.len() {
                        self.finish_value();
                    } else {
                        self.phase = Phase::Literal { bytes, pos: next };
                    }
                    Ok(())
                } else {
                    Err(())
                }
            }
            Phase::InEnum {
                schema: sid,
                mut prefix,
            } => {
                let Some(vals) = &schema.node(sid).enum_values else {
                    return Err(());
                };
                if is_value_delimiter(b) && vals.iter().any(|v| v == &prefix) {
                    self.finish_value();
                    return self.step_byte(b, schema);
                }
                prefix.push(b);
                let mut exact = false;
                let mut has_longer = false;
                let mut any_match = false;
                for v in vals {
                    if v == &prefix {
                        exact = true;
                        any_match = true;
                    } else if v.starts_with(&prefix) {
                        has_longer = true;
                        any_match = true;
                    }
                }
                if !any_match {
                    return Err(());
                }
                if exact && !has_longer {
                    self.finish_value();
                } else {
                    self.phase = Phase::InEnum {
                        schema: sid,
                        prefix,
                    };
                }
                Ok(())
            }
            Phase::ObjectAfterOpen => {
                if is_json_ws(b) {
                    self.phase = Phase::ObjectAfterOpen;
                    return Ok(());
                }
                let Some(Frame::Object(obj)) = self.stack.last() else {
                    return Err(());
                };
                if b == b'}' && obj.all_required_seen() {
                    self.stack.pop();
                    self.finish_value();
                    Ok(())
                } else if b == b'"' && obj.can_start_any_key(schema) {
                    self.phase = Phase::ObjectKey {
                        key_buf: Vec::new(),
                        escape: StringEscape::None,
                        unicode_acc: 0,
                    };
                    Ok(())
                } else {
                    Err(())
                }
            }
            Phase::ObjectExpectKey => {
                if is_json_ws(b) {
                    self.phase = Phase::ObjectExpectKey;
                    return Ok(());
                }
                if b == b'"' {
                    self.phase = Phase::ObjectKey {
                        key_buf: Vec::new(),
                        escape: StringEscape::None,
                        unicode_acc: 0,
                    };
                    Ok(())
                } else {
                    Err(())
                }
            }
            Phase::ObjectKey {
                mut key_buf,
                escape,
                mut unicode_acc,
            } => {
                let mut finished_key = false;
                let next_escape = match escape {
                    StringEscape::None => match b {
                        b'"' => {
                            finished_key = true;
                            StringEscape::None
                        }
                        b'\\' => StringEscape::Backslash,
                        0x00..=0x1F => return Err(()),
                        _ => {
                            key_buf.push(b);
                            StringEscape::None
                        }
                    },
                    StringEscape::Backslash => match b {
                        b'"' | b'\\' | b'/' => {
                            key_buf.push(b);
                            StringEscape::None
                        }
                        b'b' => {
                            key_buf.push(b'\x08');
                            StringEscape::None
                        }
                        b'f' => {
                            key_buf.push(b'\x0c');
                            StringEscape::None
                        }
                        b'n' => {
                            key_buf.push(b'\n');
                            StringEscape::None
                        }
                        b'r' => {
                            key_buf.push(b'\r');
                            StringEscape::None
                        }
                        b't' => {
                            key_buf.push(b'\t');
                            StringEscape::None
                        }
                        b'u' => {
                            unicode_acc = 0;
                            StringEscape::Unicode(0)
                        }
                        _ => return Err(()),
                    },
                    StringEscape::Unicode(n) => {
                        let digit = hex_val(b).ok_or(())?;
                        unicode_acc = (unicode_acc << 4) | digit;
                        if n == 3 {
                            if let Some(ch) = char::from_u32(unicode_acc as u32) {
                                let mut utf8 = [0u8; 4];
                                key_buf.extend_from_slice(ch.encode_utf8(&mut utf8).as_bytes());
                            }
                            StringEscape::None
                        } else {
                            StringEscape::Unicode(n + 1)
                        }
                    }
                };

                if finished_key {
                    let key_str = std::str::from_utf8(&key_buf).map_err(|_| ())?;
                    let Some(Frame::Object(obj)) = self.stack.last_mut() else {
                        return Err(());
                    };
                    let val_schema = obj.mark_key_and_resolve(key_str, schema).ok_or(())?;
                    self.phase = Phase::ObjectAfterKey { val_schema };
                    return Ok(());
                }

                if let Some(Frame::Object(obj)) = self.stack.last()
                    && schema.node(obj.schema).additional_properties == AdditionalProperties::Deny
                {
                    let node = schema.node(obj.schema);
                    let any_prefix = node.properties.iter().enumerate().any(|(idx, (prop, _))| {
                        !obj.seen_props[idx] && prop.as_bytes().starts_with(&key_buf)
                    });
                    if !any_prefix {
                        return Err(());
                    }
                }

                self.phase = Phase::ObjectKey {
                    key_buf,
                    escape: next_escape,
                    unicode_acc,
                };
                Ok(())
            }
            Phase::ObjectAfterKey { val_schema } => {
                if is_json_ws(b) {
                    self.phase = Phase::ObjectAfterKey { val_schema };
                    Ok(())
                } else if b == b':' {
                    self.phase = Phase::ExpectValue { schema: val_schema };
                    Ok(())
                } else {
                    Err(())
                }
            }
            Phase::ObjectAfterValue => {
                if is_json_ws(b) {
                    self.phase = Phase::ObjectAfterValue;
                    return Ok(());
                }
                let Some(Frame::Object(obj)) = self.stack.last() else {
                    return Err(());
                };
                if b == b'}' && obj.all_required_seen() {
                    self.stack.pop();
                    self.finish_value();
                    Ok(())
                } else if b == b',' && obj.can_start_any_key(schema) {
                    self.phase = Phase::ObjectExpectKey;
                    Ok(())
                } else {
                    Err(())
                }
            }
            Phase::ArrayAfterOpen => {
                if is_json_ws(b) {
                    self.phase = Phase::ArrayAfterOpen;
                    return Ok(());
                }
                if b == b']' {
                    self.stack.pop();
                    self.finish_value();
                    return Ok(());
                }
                let Some(Frame::Array(arr)) = self.stack.last() else {
                    return Err(());
                };
                self.phase = Phase::ExpectValue {
                    schema: arr.item_schema,
                };
                self.step_byte(b, schema)
            }
            Phase::ArrayAfterValue => {
                if is_json_ws(b) {
                    self.phase = Phase::ArrayAfterValue;
                    return Ok(());
                }
                match b {
                    b',' => {
                        let Some(Frame::Array(arr)) = self.stack.last() else {
                            return Err(());
                        };
                        self.phase = Phase::ExpectValue {
                            schema: arr.item_schema,
                        };
                        Ok(())
                    }
                    b']' => {
                        self.stack.pop();
                        self.finish_value();
                        Ok(())
                    }
                    _ => Err(()),
                }
            }
            Phase::Done => {
                if is_json_ws(b) {
                    self.phase = Phase::Done;
                    Ok(())
                } else {
                    Err(())
                }
            }
        }
    }

    fn start_any_value(&mut self, b: u8, sid: SchemaId, schema: &JsonSchema) -> Result<(), ()> {
        let node = schema.node(sid);
        match b {
            b'{' => {
                self.stack.push(Frame::Object(ObjectFrame::new(sid, node)));
                self.phase = Phase::ObjectAfterOpen;
                Ok(())
            }
            b'[' => {
                let item_schema = node.items.unwrap_or(ANY_SCHEMA_ID);
                self.stack.push(Frame::Array(ArrayFrame { item_schema }));
                self.phase = Phase::ArrayAfterOpen;
                Ok(())
            }
            b'"' => {
                self.phase = Phase::InString {
                    escape: StringEscape::None,
                };
                Ok(())
            }
            b't' => {
                self.phase = Phase::Literal {
                    bytes: b"true",
                    pos: 1,
                };
                Ok(())
            }
            b'f' => {
                self.phase = Phase::Literal {
                    bytes: b"false",
                    pos: 1,
                };
                Ok(())
            }
            b'n' => {
                self.phase = Phase::Literal {
                    bytes: b"null",
                    pos: 1,
                };
                Ok(())
            }
            _ => self.start_number(b, false),
        }
    }

    fn start_number(&mut self, b: u8, integer_only: bool) -> Result<(), ()> {
        let state = match b {
            b'-' => NumberState::AfterMinus,
            b'0' => NumberState::LeadingZero,
            b'1'..=b'9' => NumberState::IntDigits,
            _ => return Err(()),
        };
        self.phase = Phase::InNumber {
            state,
            integer_only,
        };
        Ok(())
    }

    fn step_number(
        &mut self,
        b: u8,
        state: NumberState,
        integer_only: bool,
        schema: &JsonSchema,
    ) -> Result<(), ()> {
        let next = match state {
            NumberState::AfterMinus => match b {
                b'0' => NumberState::LeadingZero,
                b'1'..=b'9' => NumberState::IntDigits,
                _ => return Err(()),
            },
            NumberState::LeadingZero => match b {
                b'.' if !integer_only => NumberState::AfterDot,
                b'e' | b'E' if !integer_only => NumberState::AfterExp,
                _ if is_value_delimiter(b) => {
                    self.finish_value();
                    return self.step_byte(b, schema);
                }
                _ => return Err(()),
            },
            NumberState::IntDigits => match b {
                b'0'..=b'9' => NumberState::IntDigits,
                b'.' if !integer_only => NumberState::AfterDot,
                b'e' | b'E' if !integer_only => NumberState::AfterExp,
                _ if is_value_delimiter(b) => {
                    self.finish_value();
                    return self.step_byte(b, schema);
                }
                _ => return Err(()),
            },
            NumberState::AfterDot | NumberState::AfterExpSign => match b {
                b'0'..=b'9' => {
                    if state == NumberState::AfterDot {
                        NumberState::FracDigits
                    } else {
                        NumberState::ExpDigits
                    }
                }
                _ => return Err(()),
            },
            NumberState::FracDigits => match b {
                b'0'..=b'9' => NumberState::FracDigits,
                b'e' | b'E' => NumberState::AfterExp,
                _ if is_value_delimiter(b) => {
                    self.finish_value();
                    return self.step_byte(b, schema);
                }
                _ => return Err(()),
            },
            NumberState::AfterExp => match b {
                b'+' | b'-' => NumberState::AfterExpSign,
                b'0'..=b'9' => NumberState::ExpDigits,
                _ => return Err(()),
            },
            NumberState::ExpDigits => match b {
                b'0'..=b'9' => NumberState::ExpDigits,
                _ if is_value_delimiter(b) => {
                    self.finish_value();
                    return self.step_byte(b, schema);
                }
                _ => return Err(()),
            },
        };
        self.phase = Phase::InNumber {
            state: next,
            integer_only,
        };
        Ok(())
    }
}

fn set_ws(allowed: &mut [bool; 256]) {
    allowed[b' ' as usize] = true;
    allowed[b'\t' as usize] = true;
    allowed[b'\n' as usize] = true;
    allowed[b'\r' as usize] = true;
}

fn set_string_allowed(allowed: &mut [bool; 256], escape: StringEscape) {
    match escape {
        StringEscape::None => {
            for b in 0x20u8..=0xFF {
                allowed[b as usize] = true;
            }
        }
        StringEscape::Backslash => {
            for &b in b"\"\\/bfnrtu" {
                allowed[b as usize] = true;
            }
        }
        StringEscape::Unicode(_) => {
            for b in b'0'..=b'9' {
                allowed[b as usize] = true;
            }
            for b in b'a'..=b'f' {
                allowed[b as usize] = true;
            }
            for b in b'A'..=b'F' {
                allowed[b as usize] = true;
            }
        }
    }
}

fn step_string_byte(b: u8, escape: StringEscape) -> Result<Option<StringEscape>, ()> {
    match escape {
        StringEscape::None => match b {
            b'"' => Ok(None),
            b'\\' => Ok(Some(StringEscape::Backslash)),
            0x00..=0x1F => Err(()),
            _ => Ok(Some(StringEscape::None)),
        },
        StringEscape::Backslash => match b {
            b'"' | b'\\' | b'/' | b'b' | b'f' | b'n' | b'r' | b't' => Ok(Some(StringEscape::None)),
            b'u' => Ok(Some(StringEscape::Unicode(0))),
            _ => Err(()),
        },
        StringEscape::Unicode(n) => {
            if b.is_ascii_hexdigit() {
                if n == 3 {
                    Ok(Some(StringEscape::None))
                } else {
                    Ok(Some(StringEscape::Unicode(n + 1)))
                }
            } else {
                Err(())
            }
        }
    }
}

fn hex_val(b: u8) -> Option<u16> {
    match b {
        b'0'..=b'9' => Some((b - b'0') as u16),
        b'a'..=b'f' => Some((b - b'a' + 10) as u16),
        b'A'..=b'F' => Some((b - b'A' + 10) as u16),
        _ => None,
    }
}

/// Incremental byte-level JSON and JSON Schema constraint.
#[derive(Clone, Debug)]
pub struct JsonConstraint {
    vocab: VocabTable,
    schema: JsonSchema,
    fsm: JsonFsm,
}

impl JsonConstraint {
    /// Create a constraint enforcing `schema` over `vocab`.
    pub fn new(vocab: VocabTable, schema: JsonSchema) -> Self {
        Self {
            vocab,
            schema,
            fsm: JsonFsm::new(),
        }
    }

    /// Create a constraint enforcing any valid JSON object (`json_object` mode).
    pub fn json_object(vocab: VocabTable) -> Self {
        Self::new(vocab, JsonSchema::any_object())
    }

    /// Parse `schema_str` and create a constraint enforcing it over `vocab`.
    pub fn json_schema(vocab: VocabTable, schema_str: &str) -> Result<Self, SchemaError> {
        let schema = JsonSchema::parse(schema_str)?;
        Ok(Self::new(vocab, schema))
    }

    fn is_piece_legal(&self, piece: &[u8]) -> bool {
        if piece.is_empty() {
            return false;
        }
        let mut probe = self.fsm.clone();
        for &b in piece {
            if probe.step_byte(b, &self.schema).is_err() {
                return false;
            }
        }
        true
    }
}

impl LogitConstraint for JsonConstraint {
    fn mask_logits(&mut self, logits: &mut [f32]) {
        if logits.is_empty() {
            return;
        }
        // Record the highest finite original logit so we can fall back without
        // producing NaN if zero tokens are legal under the current state.
        let mut fallback_idx = 0usize;
        let mut fallback_val = f32::NEG_INFINITY;
        for (i, &v) in logits.iter().enumerate() {
            if v.is_finite() && v > fallback_val {
                fallback_val = v;
                fallback_idx = i;
            }
        }
        if !fallback_val.is_finite() {
            fallback_val = 0.0;
        }

        let complete = self.is_complete();
        let first_bytes = self.fsm.allowed_first_bytes(&self.schema);
        let mut any_legal = false;

        for (i, logit) in logits.iter_mut().enumerate() {
            let legal = if self.vocab.is_eos(i) {
                complete
            } else if let Some(piece) = self.vocab.piece(i) {
                !piece.is_empty() && first_bytes[piece[0] as usize] && self.is_piece_legal(piece)
            } else {
                false
            };

            if legal {
                if logit.is_finite() {
                    any_legal = true;
                }
            } else {
                *logit = f32::NEG_INFINITY;
            }
        }

        if !any_legal {
            if let Some(&eos) = self.vocab.eos_ids().iter().find(|&&id| id < logits.len()) {
                logits[eos] = 0.0;
            } else {
                logits[fallback_idx] = fallback_val;
            }
        }
    }

    fn advance(&mut self, token: usize) {
        if self.vocab.is_eos(token) {
            if self.is_complete() {
                self.fsm.stack.clear();
                self.fsm.phase = Phase::Done;
            }
            return;
        }
        let Some(piece) = self.vocab.piece(token) else {
            return;
        };
        let mut next = self.fsm.clone();
        for &b in piece {
            if next.step_byte(b, &self.schema).is_err() {
                return;
            }
        }
        self.fsm = next;
    }

    fn is_complete(&self) -> bool {
        self.fsm.is_complete(&self.schema)
    }

    fn reset(&mut self) {
        self.fsm = JsonFsm::new();
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::sampler::{Sampler, SamplerConfig};

    fn test_vocab() -> VocabTable {
        let mut pieces: Vec<Vec<u8>> = vec![
            b"<eos>".to_vec(),      // 0: EOS
            b"invalid".to_vec(),    // 1: never valid at start
            b"{".to_vec(),          // 2
            b"}".to_vec(),          // 3
            b"[".to_vec(),          // 4
            b"]".to_vec(),          // 5
            b":".to_vec(),          // 6
            b",".to_vec(),          // 7
            b"\"".to_vec(),         // 8
            b" ".to_vec(),          // 9
            b"true".to_vec(),       // 10
            b"false".to_vec(),      // 11
            b"null".to_vec(),       // 12
            b"0".to_vec(),          // 13
            b"1".to_vec(),          // 14
            b"2".to_vec(),          // 15
            b"42".to_vec(),         // 16
            b".".to_vec(),          // 17
            b"-".to_vec(),          // 18
            b"\"id\"".to_vec(),     // 19
            b"\"status\"".to_vec(), // 20
            b"\"active\"".to_vec(), // 21
            b"\"tags\"".to_vec(),   // 22
            b"\"meta\"".to_vec(),   // 23
            b"\"score\"".to_vec(),  // 24
            b"\"note\"".to_vec(),   // 25
            b"\"ok\"".to_vec(),     // 26
            b"\"fail\"".to_vec(),   // 27
            b"\"bad\"".to_vec(),    // 28
            b"\"extra\"".to_vec(),  // 29
            b"\"a\"".to_vec(),      // 30
            b"\"b\"".to_vec(),      // 31
            b"hello".to_vec(),      // 32
        ];
        for b in b'a'..=b'z' {
            pieces.push(vec![b]);
        }
        VocabTable::new(pieces, vec![0])
    }

    fn run_constrained_loop(
        vocab: &VocabTable,
        mut sampler: Sampler,
        bias_invalid: bool,
        max_steps: usize,
    ) -> String {
        let mut out = Vec::new();
        for _ in 0..max_steps {
            let mut logits = vec![0.0f32; vocab.len()];
            logits[9] = -5.0; // Discourage unbounded whitespace padding
            if bias_invalid {
                logits[0] = 50.0; // Strongly prefer premature EOS
                logits[1] = 40.0; // Strongly prefer invalid token
                logits[28] = 30.0; // Disallowed enum value "bad"
                logits[29] = 30.0; // Disallowed additional property "extra"
                logits[3] = 20.0; // Premature closing brace
            }
            let tok = sampler.sample(&mut logits, &[], &[]);
            if vocab.is_eos(tok) {
                break;
            }
            out.extend_from_slice(vocab.piece(tok).unwrap());
        }
        String::from_utf8(out).expect("valid utf8")
    }

    #[test]
    fn json_parser_handles_nested_values_and_escapes() {
        let val = JsonValue::parse(
            r#"{"a": [1, -2.5, true, false, null], "s": "hi\n\"\\u0041\uD83D\uDE00"}"#,
        )
        .expect("valid json");
        let JsonValue::Object(map) = val else {
            panic!("expected object");
        };
        assert_eq!(
            map.get("a").and_then(|v| match v {
                JsonValue::Array(arr) => Some(arr.len()),
                _ => None,
            }),
            Some(5)
        );
        assert!(JsonValue::parse("{bad}").is_err());
        assert!(JsonValue::parse("123 trailing").is_err());
    }

    #[test]
    fn json_object_enforces_valid_object_and_eos_gating() {
        let vocab = test_vocab();
        let mut c = JsonConstraint::json_object(vocab.clone());
        assert!(!c.is_complete());

        // Initially only `{` (or whitespace) is allowed, never EOS.
        let mut logits = vec![10.0f32; vocab.len()];
        c.mask_logits(&mut logits);
        assert_eq!(
            logits[0],
            f32::NEG_INFINITY,
            "EOS must be masked before '{{'"
        );
        assert_eq!(logits[1], f32::NEG_INFINITY);
        assert!(logits[2].is_finite(), "'{{' must be allowed");

        c.advance(2); // '{'
        assert!(!c.is_complete());
        let mut logits = vec![10.0f32; vocab.len()];
        c.mask_logits(&mut logits);
        assert_eq!(
            logits[0],
            f32::NEG_INFINITY,
            "EOS must be masked inside object"
        );
        assert!(logits[3].is_finite(), "'}}' must be allowed");

        c.advance(3); // '}'
        assert!(c.is_complete());
        let mut logits = vec![10.0f32; vocab.len()];
        c.mask_logits(&mut logits);
        assert!(logits[0].is_finite(), "EOS must be allowed once complete");

        // End-to-end greedy & stochastic generation.
        for seed in [1i64, 7, 42] {
            let sampler = Sampler::new(SamplerConfig {
                seed,
                temperature: 0.9,
                top_k: 40,
                top_p: 0.95,
                ..Default::default()
            })
            .with_constraint(Box::new(JsonConstraint::json_object(vocab.clone())));
            let text = run_constrained_loop(&vocab, sampler, true, 64);
            let parsed =
                JsonValue::parse(&text).unwrap_or_else(|e| panic!("invalid JSON {text:?}: {e}"));
            assert!(matches!(parsed, JsonValue::Object(_)));
        }
    }

    #[test]
    fn json_schema_nested_required_enum_integer_boolean_array() {
        let schema_str = r#"{
            "type": "object",
            "additionalProperties": false,
            "required": ["id", "status", "active", "tags", "meta"],
            "properties": {
                "id": { "type": "integer" },
                "status": { "type": "string", "enum": ["ok", "fail"] },
                "active": { "type": "boolean" },
                "tags": { "type": "array", "items": { "type": "string" } },
                "meta": {
                    "type": "object",
                    "additionalProperties": false,
                    "required": ["score"],
                    "properties": {
                        "score": { "type": "number" },
                        "note": { "type": "null" }
                    }
                }
            }
        }"#;
        let vocab = test_vocab();

        // Test both greedy (temperature=0) and multiple stochastic seeds.
        let configs = [
            SamplerConfig {
                seed: 0,
                temperature: 0.0,
                ..Default::default()
            },
            SamplerConfig {
                seed: 11,
                temperature: 0.8,
                top_k: 40,
                top_p: 0.95,
                ..Default::default()
            },
            SamplerConfig {
                seed: 99,
                temperature: 1.0,
                top_k: 20,
                top_p: 0.9,
                ..Default::default()
            },
        ];

        for cfg in configs {
            let constraint = JsonConstraint::json_schema(vocab.clone(), schema_str).unwrap();
            let sampler = Sampler::new(cfg).with_constraint(Box::new(constraint));
            let text = run_constrained_loop(&vocab, sampler, true, 512);
            let parsed = JsonValue::parse(&text)
                .unwrap_or_else(|e| panic!("schema output failed JSON parse: {text:?}: {e}"));
            let JsonValue::Object(obj) = parsed else {
                panic!("expected object, got {parsed:?}");
            };
            for req in ["id", "status", "active", "tags", "meta"] {
                assert!(
                    obj.contains_key(req),
                    "missing required key {req} in {text}"
                );
            }
            assert!(!obj.contains_key("extra"), "disallowed extra key in {text}");
            assert!(
                matches!(obj.get("id"), Some(JsonValue::Integer(_))),
                "id must be integer in {text}"
            );
            assert!(
                matches!(
                    obj.get("status"),
                    Some(JsonValue::String(s)) if s == "ok" || s == "fail"
                ),
                "status must be ok/fail in {text}"
            );
            assert!(
                matches!(obj.get("active"), Some(JsonValue::Bool(_))),
                "active must be boolean in {text}"
            );
            let Some(JsonValue::Array(tags)) = obj.get("tags") else {
                panic!("tags must be array in {text}");
            };
            for t in tags {
                assert!(
                    matches!(t, JsonValue::String(_)),
                    "tag must be string in {text}"
                );
            }
            let Some(JsonValue::Object(meta)) = obj.get("meta") else {
                panic!("meta must be object in {text}");
            };
            assert!(
                matches!(
                    meta.get("score"),
                    Some(JsonValue::Integer(_) | JsonValue::Number(_))
                ),
                "meta.score must be number in {text}"
            );
            if let Some(note) = meta.get("note") {
                assert_eq!(note, &JsonValue::Null, "meta.note must be null in {text}");
            }
        }
    }

    #[test]
    fn numeric_enum_disambiguates_prefix_and_completes() {
        let vocab = test_vocab();
        let mut c = JsonConstraint::json_schema(vocab.clone(), r#"{"enum": [1, 12]}"#).unwrap();
        c.advance(14); // "1"
        assert!(c.is_complete(), "1 is a complete enum value");
        let mut logits = vec![0.0f32; vocab.len()];
        c.mask_logits(&mut logits);
        assert!(logits[0].is_finite(), "EOS allowed after complete 1");
        assert!(logits[15].is_finite(), "'2' allowed to form 12");
        assert_eq!(logits[14], f32::NEG_INFINITY, "'1' not allowed after '1'");

        c.advance(15); // "2" -> "12"
        assert!(c.is_complete());
        let mut logits2 = vec![0.0f32; vocab.len()];
        c.mask_logits(&mut logits2);
        assert!(logits2[0].is_finite(), "EOS allowed after 12");
        assert_eq!(logits2[15], f32::NEG_INFINITY, "no more digits after 12");
    }

    #[test]
    fn fallback_prevents_nan_when_zero_tokens_are_legal() {
        let vocab = VocabTable::from_slices(&[b"<eos>".as_slice(), b"bad".as_slice()], &[0]);
        let mut c = JsonConstraint::json_object(vocab);
        let mut logits = vec![1.0f32, 2.0f32];
        c.mask_logits(&mut logits);
        assert!(logits.iter().any(|x| x.is_finite()));
        assert!(!logits.iter().any(|x| x.is_nan()));
    }

    #[test]
    fn reset_restores_initial_state() {
        let vocab = test_vocab();
        let mut c = JsonConstraint::json_object(vocab);
        c.advance(2); // '{'
        c.advance(3); // '}'
        assert!(c.is_complete());
        c.reset();
        assert!(!c.is_complete());
    }
}
