//! Typed render errors.
//!
//! Go returns `fmt.Errorf` values whose text names the renderer and the failed
//! step. Each Go message has a variant here, so callers can match on the
//! failure instead of parsing a string. [`std::fmt::Display`] reproduces the Go
//! text, including `%q` quoting for the value-carrying variants.

use std::fmt;

use crate::template::value::{JsonError, go_quote};

/// A failed render. Rendering only fails on malformed message or tool data;
/// the template source is never parsed, so no template can cause a failure.
#[derive(Debug)]
pub enum RenderError {
    ChatMl(ChatMlError),
    Gemma(GemmaError),
    Qwen3(Qwen3Error),
    Mistral3(Mistral3Error),
    /// The template engine could not render the source, usually because the
    /// template itself refused an input (`raise_exception`).
    Template(String),
}

impl fmt::Display for RenderError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::ChatMl(e) => write!(f, "chatml: {e}"),
            Self::Gemma(e) => write!(f, "gemma: {e}"),
            Self::Qwen3(e) => write!(f, "qwen3: {e}"),
            Self::Mistral3(e) => write!(f, "mistral3: {e}"),
            Self::Template(message) => write!(f, "template: {message}"),
        }
    }
}

impl std::error::Error for RenderError {
    fn source(&self) -> Option<&(dyn std::error::Error + 'static)> {
        match self {
            Self::ChatMl(ChatMlError::SystemContentToJson(e))
            | Self::ChatMl(ChatMlError::ToolToJson(e))
            | Self::ChatMl(ChatMlError::ContentBlockToJson(e))
            | Self::ChatMl(ChatMlError::ContentToJson(e))
            | Self::Qwen3(Qwen3Error::ToolToJson(e))
            | Self::Qwen3(Qwen3Error::ToolArgumentsToJson(e))
            | Self::Mistral3(Mistral3Error::ToolsToJson(e))
            | Self::Mistral3(Mistral3Error::ToolArgsToJson(e)) => Some(e),
            _ => None,
        }
    }
}

#[derive(Debug)]
pub enum ChatMlError {
    SystemContentToJson(JsonError),
    ToolToJson(JsonError),
    ContentBlockToJson(JsonError),
    ContentToJson(JsonError),
}

impl fmt::Display for ChatMlError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::SystemContentToJson(e) => write!(f, "system content tojson: {e}"),
            Self::ToolToJson(e) => write!(f, "tool tojson: {e}"),
            Self::ContentBlockToJson(e) => write!(f, "content block tojson: {e}"),
            Self::ContentToJson(e) => write!(f, "content tojson: {e}"),
        }
    }
}

#[derive(Debug)]
pub enum GemmaError {
    InvalidSystemContentType,
    InvalidContentItem,
    UnsupportedContentType(String),
    InvalidContentType,
    ToolResponseMappingMissingName,
    ToolResponseStringMissingName,
    InvalidToolResponseItem,
    ToolResponseItemMissingName,
    InvalidToolResponseContent,
    ToolResponseNameMustBeString,
    ToolResponseMustBeMapping,
    ToolMustBeMapping,
    ToolMissingFunction,
    ToolFunctionMustBeMapping,
    FunctionParametersMustBeMapping,
    ParametersPropertiesMustBeMapping,
    ParametersRequiredMustBeArray,
}

impl fmt::Display for GemmaError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::InvalidSystemContentType => f.write_str("invalid system content type"),
            Self::InvalidContentItem => f.write_str("invalid content item"),
            Self::UnsupportedContentType(t) => {
                write!(f, "unsupported content type {}", go_quote(t))
            }
            Self::InvalidContentType => f.write_str("invalid content type"),
            Self::ToolResponseMappingMissingName => {
                f.write_str("tool response mapping missing name")
            }
            Self::ToolResponseStringMissingName => f.write_str("tool response string missing name"),
            Self::InvalidToolResponseItem => f.write_str("invalid tool response item"),
            Self::ToolResponseItemMissingName => f.write_str("tool response item missing name"),
            Self::InvalidToolResponseContent => f.write_str("invalid tool response content"),
            Self::ToolResponseNameMustBeString => f.write_str("tool response name must be string"),
            Self::ToolResponseMustBeMapping => f.write_str("tool response must be mapping"),
            Self::ToolMustBeMapping => f.write_str("tool must be mapping"),
            Self::ToolMissingFunction => f.write_str("tool missing function"),
            Self::ToolFunctionMustBeMapping => f.write_str("tool function must be mapping"),
            Self::FunctionParametersMustBeMapping => {
                f.write_str("function parameters must be mapping")
            }
            Self::ParametersPropertiesMustBeMapping => {
                f.write_str("parameters.properties must be mapping")
            }
            Self::ParametersRequiredMustBeArray => f.write_str("parameters.required must be array"),
        }
    }
}

#[derive(Debug)]
pub enum Qwen3Error {
    ToolToJson(JsonError),
    ToolArgumentsToJson(JsonError),
    InvalidSystemContent,
    InvalidUserContent,
    InvalidAssistantContent,
    InvalidToolContent,
}

impl fmt::Display for Qwen3Error {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::ToolToJson(e) => write!(f, "tool tojson: {e}"),
            Self::ToolArgumentsToJson(e) => write!(f, "tool arguments tojson: {e}"),
            Self::InvalidSystemContent => f.write_str("invalid system content"),
            Self::InvalidUserContent => f.write_str("invalid user content"),
            Self::InvalidAssistantContent => f.write_str("invalid assistant content"),
            Self::InvalidToolContent => f.write_str("invalid tool content"),
        }
    }
}

#[derive(Debug)]
pub enum Mistral3Error {
    ToolsToJson(JsonError),
    UnsupportedRole(String),
    InvalidSystemBlock,
    OnlyTextBlocksSupportedInSystem,
    InvalidSystemContent,
    MustAlternate,
    InvalidUserBlock,
    UnsupportedUserBlockType(String),
    InvalidUserContent,
    AssistantMustHaveContentOrToolCalls,
    InvalidAssistantBlock,
    OnlyTextBlocksSupportedInAssistant,
    ToolArgsToJson(JsonError),
}

impl fmt::Display for Mistral3Error {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::ToolsToJson(e) => write!(f, "tools tojson: {e}"),
            Self::UnsupportedRole(t) => write!(f, "unsupported role {}", go_quote(t)),
            Self::InvalidSystemBlock => f.write_str("invalid system block"),
            Self::OnlyTextBlocksSupportedInSystem => {
                f.write_str("only text blocks supported in system message")
            }
            Self::InvalidSystemContent => f.write_str("invalid system content"),
            Self::MustAlternate => f.write_str("messages must alternate user/assistant roles"),
            Self::InvalidUserBlock => f.write_str("invalid user block"),
            Self::UnsupportedUserBlockType(t) => {
                write!(f, "unsupported user block type {}", go_quote(t))
            }
            Self::InvalidUserContent => f.write_str("invalid user content"),
            Self::AssistantMustHaveContentOrToolCalls => {
                f.write_str("assistant message must have content or tool calls")
            }
            Self::InvalidAssistantBlock => f.write_str("invalid assistant block"),
            Self::OnlyTextBlocksSupportedInAssistant => {
                f.write_str("only text blocks supported in assistant message")
            }
            Self::ToolArgsToJson(e) => write!(f, "tool args tojson: {e}"),
        }
    }
}
