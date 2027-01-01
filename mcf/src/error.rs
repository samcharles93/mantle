use std::fmt;
use std::io;

use crate::dtype::DType;

/// Errors produced by the MCF container code.
#[derive(Debug)]
pub enum McfError {
    /// Magic bytes are not `MCF\0`, or the fixed header failed its structural
    /// validity checks.
    InvalidMagic,
    /// The file's major version is not the version this reader implements.
    UnsupportedMajor(u16),
    /// A file header or section payload minor version this reader does not
    /// implement.
    UnsupportedMinor(u32),
    /// A retired, permanently reserved dtype code (`int8`, `int4`, `q4`, `k2`,
    /// `k3`, `uq2`..`uq8`, `gq*`) was encountered in a container or
    /// quantisation record.
    RemovedDType(DType),
    /// Structurally invalid container or section payload.
    Corrupt(&'static str),
    /// A writer/encoder was given input it cannot encode.
    InvalidInput(&'static str),
    /// A tensor name is not valid UTF-8 (names are stored as raw bytes).
    InvalidUtf8(std::str::Utf8Error),
    /// Audio tokenizer section payload failure.
    AudioTokenizer(String),
    /// Safetensors import and pack failure.
    Import(String),
    /// Cryptographic integrity mismatch (tampering or corruption).
    Integrity(String),
    /// Cryptographic signature verification or key format failure.
    Signature(String),
    /// Underlying I/O failure.
    Io(io::Error),
}

pub(crate) fn import_error(message: impl Into<String>) -> McfError {
    McfError::Import(message.into())
}

impl fmt::Display for McfError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::InvalidMagic => f.write_str("invalid MCF magic"),
            Self::UnsupportedMajor(major) => {
                write!(f, "unsupported MCF major version {major}")
            }
            Self::UnsupportedMinor(version) => {
                write!(f, "unsupported MCF minor version {version}")
            }
            Self::RemovedDType(dtype) => match dtype.removed_name() {
                Some(name) => write!(
                    f,
                    "removed MCF dtype {name} (0x{:04X}): this quantisation format is no longer supported",
                    dtype.0
                ),
                None => write!(
                    f,
                    "removed MCF dtype 0x{:04X}: this quantisation format is no longer supported",
                    dtype.0
                ),
            },
            Self::Corrupt(what) => write!(f, "corrupt MCF file: {what}"),
            Self::InvalidInput(what) => write!(f, "invalid MCF input: {what}"),
            Self::InvalidUtf8(err) => write!(f, "invalid UTF-8: {err}"),
            Self::AudioTokenizer(msg) | Self::Import(msg) => f.write_str(msg),
            Self::Integrity(msg) => write!(f, "integrity check failed: {msg}"),
            Self::Signature(msg) => write!(f, "signature verification failed: {msg}"),
            Self::Io(err) => write!(f, "{err}"),
        }
    }
}

impl std::error::Error for McfError {
    fn source(&self) -> Option<&(dyn std::error::Error + 'static)> {
        match self {
            Self::Io(err) => Some(err),
            Self::InvalidUtf8(err) => Some(err),
            _ => None,
        }
    }
}

impl From<io::Error> for McfError {
    fn from(err: io::Error) -> Self {
        Self::Io(err)
    }
}

impl From<std::str::Utf8Error> for McfError {
    fn from(err: std::str::Utf8Error) -> Self {
        Self::InvalidUtf8(err)
    }
}

/// Result alias used throughout the crate.
pub type Result<T> = std::result::Result<T, McfError>;

#[cfg(test)]
mod tests {
    use super::{McfError, import_error};

    #[test]
    fn import_error_preserves_its_variant_and_message() {
        let error = import_error(String::from("bad tensor"));
        assert!(matches!(&error, McfError::Import(message) if message == "bad tensor"));
        assert_eq!(error.to_string(), "bad tensor");
    }
}
