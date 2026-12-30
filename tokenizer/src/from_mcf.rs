//! Tokenizer payloads from an MCF container.
//!
//! An explicit `tokenizer.json` path replaces the container section; a
//! `tokenizer_config.json` path replaces only the config, even when the
//! tokenizer itself comes from the container.

use std::path::{Path, PathBuf};

use mcf::{File, SectionType};

/// Errors from locating tokenizer payloads.
#[derive(Debug)]
pub enum TokenizerSourceError {
    Io {
        path: PathBuf,
        source: std::io::Error,
    },
    Mcf(mcf::McfError),
    MissingTokenizerJson,
    MissingTokenizer,
}

impl std::fmt::Display for TokenizerSourceError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::Io { path, source } => {
                write!(f, "{}: {source}", path.display())
            }
            Self::Mcf(err) => write!(f, "{err}"),
            Self::MissingTokenizerJson => write!(
                f,
                "tokenizer.json not found in MCF (use --tokenizer-json to override)"
            ),
            Self::MissingTokenizer => write!(
                f,
                "no tokenizer found in MCF (need tokenizer.json, tekken.json, or tiktoken.model; use --tokenizer-json, --tekken-json, or --tiktoken-model to override)"
            ),
        }
    }
}

impl std::error::Error for TokenizerSourceError {}

impl From<mcf::McfError> for TokenizerSourceError {
    fn from(err: mcf::McfError) -> Self {
        Self::Mcf(err)
    }
}

/// Optional path overrides, as the CLI flags provide them.
#[derive(Clone, Debug, Default)]
pub struct TokenizerPaths {
    pub tokenizer_json: Option<PathBuf>,
    pub tokenizer_config: Option<PathBuf>,
    pub tiktoken_model: Option<PathBuf>,
    pub tekken_json: Option<PathBuf>,
}

/// The tokenizer payload source: HF `tokenizer.json`, tiktoken `.model`, or
/// Mistral `tekken.json`, each with its optional `tokenizer_config.json`.
#[derive(Clone, Debug)]
pub enum TokenizerSource {
    Hf {
        tokenizer_json: Vec<u8>,
        tokenizer_config: Vec<u8>,
    },
    Tiktoken {
        tiktoken_model: Vec<u8>,
        tokenizer_config: Vec<u8>,
    },
    Tekken {
        tekken_json: Vec<u8>,
        tokenizer_config: Vec<u8>,
    },
}

impl TokenizerSource {
    /// Returns the raw `tokenizer_config.json` bytes carried by this source.
    pub fn tokenizer_config(&self) -> &[u8] {
        match self {
            Self::Hf {
                tokenizer_config, ..
            }
            | Self::Tiktoken {
                tokenizer_config, ..
            }
            | Self::Tekken {
                tokenizer_config, ..
            } => tokenizer_config,
        }
    }
}

fn read_file(path: &Path) -> Result<Vec<u8>, TokenizerSourceError> {
    std::fs::read(path).map_err(|source| TokenizerSourceError::Io {
        path: path.to_path_buf(),
        source,
    })
}

fn read_section(file: &File, ty: SectionType) -> Result<Vec<u8>, TokenizerSourceError> {
    Ok(file.read_metadata_section(ty)?.unwrap_or_default())
}

/// Return `(tokenizer.json, tokenizer_config.json)` payloads. The config may be
/// empty; the tokenizer may not.
pub fn load_tokenizer_bytes(
    file: &File,
    paths: &TokenizerPaths,
) -> Result<(Vec<u8>, Vec<u8>), TokenizerSourceError> {
    if let Some(path) = &paths.tokenizer_json {
        let tok_json = read_file(path)?;
        let tok_cfg = match &paths.tokenizer_config {
            Some(cfg) => read_file(cfg)?,
            None => Vec::new(),
        };
        return Ok((tok_json, tok_cfg));
    }

    let tok_json = read_section(file, SectionType::TOKENIZER_JSON)?;
    if tok_json.is_empty() {
        return Err(TokenizerSourceError::MissingTokenizerJson);
    }
    let tok_cfg = match &paths.tokenizer_config {
        Some(cfg) => read_file(cfg)?,
        None => read_section(file, SectionType::TOKENIZER_CONFIG_JSON)?,
    };
    Ok((tok_json, tok_cfg))
}

/// Returns the tokenizer payload from the container, preferring an explicit
/// `--tekken-json`, `--tiktoken-model`, or `--tokenizer-json` override, then
/// `TEKKEN_JSON`, `TIKTOKEN_MODEL`, or `TOKENIZER_JSON`.
pub fn load_tokenizer_source(
    file: &File,
    paths: &TokenizerPaths,
) -> Result<TokenizerSource, TokenizerSourceError> {
    let tok_cfg = match &paths.tokenizer_config {
        Some(cfg) => read_file(cfg)?,
        None => read_section(file, SectionType::TOKENIZER_CONFIG_JSON)?,
    };

    if let Some(path) = &paths.tekken_json {
        let tekken_json = read_file(path)?;
        return Ok(TokenizerSource::Tekken {
            tekken_json,
            tokenizer_config: tok_cfg,
        });
    }
    if let Some(path) = &paths.tiktoken_model {
        let model = read_file(path)?;
        return Ok(TokenizerSource::Tiktoken {
            tiktoken_model: model,
            tokenizer_config: tok_cfg,
        });
    }
    if let Some(path) = &paths.tokenizer_json {
        let json = read_file(path)?;
        return Ok(TokenizerSource::Hf {
            tokenizer_json: json,
            tokenizer_config: tok_cfg,
        });
    }

    let tekken = read_section(file, SectionType::TEKKEN_JSON)?;
    if !tekken.is_empty() {
        return Ok(TokenizerSource::Tekken {
            tekken_json: tekken,
            tokenizer_config: tok_cfg,
        });
    }

    let tiktoken = read_section(file, SectionType::TIKTOKEN_MODEL)?;
    if !tiktoken.is_empty() {
        return Ok(TokenizerSource::Tiktoken {
            tiktoken_model: tiktoken,
            tokenizer_config: tok_cfg,
        });
    }

    let tok_json = read_section(file, SectionType::TOKENIZER_JSON)?;
    if !tok_json.is_empty() {
        return Ok(TokenizerSource::Hf {
            tokenizer_json: tok_json,
            tokenizer_config: tok_cfg,
        });
    }

    Err(TokenizerSourceError::MissingTokenizer)
}

#[cfg(test)]
#[cfg(feature = "full-parity")]
mod tests {
    use super::*;
    use crate::Tokenizer;
    use mantle_testkit::model_dir;

    #[test]
    fn loads_sections_and_builds_a_tokenizer() {
        let path = model_dir().join("Qwen3-0.6B.mcf");
        if !path.exists() {
            return;
        }
        let file = File::open(&path).unwrap();
        let (tok_json, tok_cfg) = load_tokenizer_bytes(&file, &TokenizerPaths::default()).unwrap();
        assert!(!tok_json.is_empty());
        let tok = Tokenizer::from_slices(&tok_json, &tok_cfg).unwrap();
        assert!(!tok.encode("hello world").unwrap().is_empty());
    }

    #[test]
    fn explicit_paths_override_sections() {
        let path = model_dir().join("Qwen3-0.6B.mcf");
        if !path.exists() {
            return;
        }
        let file = File::open(&path).unwrap();
        let (tok_json, tok_cfg) = load_tokenizer_bytes(&file, &TokenizerPaths::default()).unwrap();
        let dir = std::env::temp_dir();
        let json_path = dir.join("mantle_tok_override.json");
        std::fs::write(&json_path, &tok_json).unwrap();
        let cfg_path = dir.join("mantle_tok_override_cfg.json");
        std::fs::write(&cfg_path, &tok_cfg).unwrap();

        let paths = TokenizerPaths {
            tokenizer_json: Some(json_path.clone()),
            tokenizer_config: Some(cfg_path.clone()),
            ..TokenizerPaths::default()
        };
        let (json2, cfg2) = load_tokenizer_bytes(&file, &paths).unwrap();
        assert_eq!(json2, tok_json);
        assert_eq!(cfg2, tok_cfg);
        std::fs::remove_file(json_path).ok();
        std::fs::remove_file(cfg_path).ok();
    }

    #[test]
    fn missing_override_path_is_an_io_error() {
        let path = model_dir().join("Qwen3-0.6B.mcf");
        if !path.exists() {
            return;
        }
        let file = File::open(&path).unwrap();
        let paths = TokenizerPaths {
            tokenizer_json: Some(PathBuf::from("/nonexistent/tokenizer.json")),
            ..TokenizerPaths::default()
        };
        assert!(matches!(
            load_tokenizer_bytes(&file, &paths),
            Err(TokenizerSourceError::Io { .. })
        ));
    }
}
