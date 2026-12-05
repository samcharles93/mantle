//! Tokenizer payloads from an MCF container.
//!
//! Port of `Loader.loadTokenizerBytes` (`internal/inference/loader.go:328`).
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
}

fn read_file(path: &Path) -> Result<Vec<u8>, TokenizerSourceError> {
    std::fs::read(path).map_err(|source| TokenizerSourceError::Io {
        path: path.to_path_buf(),
        source,
    })
}

fn read_section(file: &File, ty: SectionType) -> Result<Vec<u8>, TokenizerSourceError> {
    match file.section(ty) {
        Some(section) => Ok(file.read_section(section)?),
        None => Ok(Vec::new()),
    }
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

#[cfg(test)]
mod tests {
    use super::*;
    use crate::Tokenizer;

    fn model_dir() -> PathBuf {
        std::env::var_os("MANTLE_MCF_DIR")
            .map(PathBuf::from)
            .unwrap_or_else(|| PathBuf::from("/work/models/mcf"))
    }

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
            tokenizer_config: None,
        };
        assert!(matches!(
            load_tokenizer_bytes(&file, &paths),
            Err(TokenizerSourceError::Io { .. })
        ));
    }
}
