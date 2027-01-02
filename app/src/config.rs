//! `mantle config` and the config file `run` reads.

use std::collections::BTreeMap;
use std::path::{Path, PathBuf};

use clap::parser::ValueSource;
use clap::{ArgMatches, Args, Subcommand};
use serde::{Deserialize, Serialize};

use crate::inspect::Exit;
use crate::{DraftVerifyRollbackArg, RunArgs, SamplerOverrides, SpecacheCliOpts};

/// SpeCache setting inside a per-model YAML profile: either `true`/`false`
/// or a structured parameter map.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(untagged)]
pub enum SpecacheProfile {
    Enabled(bool),
    Options(SpecacheProfileOptions),
}

/// Optional detailed SpeCache parameters under `models.<name>.specache`.
#[derive(Clone, Debug, Default, PartialEq, Serialize, Deserialize)]
#[serde(default, deny_unknown_fields)]
pub struct SpecacheProfileOptions {
    #[serde(skip_serializing_if = "Option::is_none")]
    pub enabled: Option<bool>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub top_k: Option<usize>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub hot_cache_slots: Option<usize>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub bits: Option<u8>,
}

/// Per-model load and sampling profile under `models.<name>` in `config.yaml`.
///
/// An entry may configure a discovered `.mcf` stem directly or define a
/// named alias by pointing `model` at a target `.mcf` file.
#[derive(Clone, Debug, Default, PartialEq, Serialize, Deserialize)]
#[serde(default, deny_unknown_fields)]
pub struct ModelProfile {
    #[serde(skip_serializing_if = "Option::is_none")]
    pub model: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub backend: Option<String>,
    /// KV cache precision: `f32`, `f16`, `q8` (default), or `fp4`.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub cache_type: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub max_context: Option<usize>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub loops: Option<usize>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub mtp: Option<bool>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub mtp_steps: Option<usize>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub draft_model: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub draft_tokens: Option<usize>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub draft_confidence: Option<f64>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub draft_verify_rollback: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub lookup: Option<usize>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub lookup_index: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub specache: Option<SpecacheProfile>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub temperature: Option<f64>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub top_k: Option<i64>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub top_p: Option<f64>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub min_p: Option<f64>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub repeat_penalty: Option<f64>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub seed: Option<i64>,
}

/// The keys of `config.yaml`, in print order.
#[derive(Debug, Default, PartialEq, Serialize, Deserialize)]
#[serde(default)]
pub struct Config {
    pub models_dir: String,
    /// The model `run` uses when none is named and nobody is at a terminal,
    /// and the one Enter picks in the menu.
    pub default_model: Option<String>,
    pub temperature: Option<f64>,
    pub top_k: Option<i64>,
    pub top_p: Option<f64>,
    pub min_p: Option<f64>,
    pub repeat_penalty: Option<f64>,
    pub max_context: Option<i64>,
    pub steps: Option<i64>,
    pub seed: Option<i64>,
    pub backend: String,
    /// Remote GPU workers (`host:port`), comma-separated for several.
    /// `MANTLE_REMOTE` overrides this when set. Skipped when unset so
    /// existing config files serialise unchanged.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub remote: Option<String>,
    /// Automatically check for and offer updates on interactive startup.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub auto_update: Option<bool>,
    /// Minimum age a GitHub release must reach before `self-update` selects it
    /// (for example `24h`, `2d`, or `0`). Defaults to `24h` when unset.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub min_release_age: Option<String>,
    #[serde(default, skip_serializing_if = "BTreeMap::is_empty")]
    pub models: BTreeMap<String, ModelProfile>,
}

/// Valid configuration keys in print order.
const KEYS: &[&str] = &[
    "models_dir",
    "default_model",
    "temperature",
    "top_k",
    "top_p",
    "min_p",
    "repeat_penalty",
    "max_context",
    "steps",
    "seed",
    "backend",
    "remote",
    "auto_update",
    "min_release_age",
];

fn canonical_key(raw: &str) -> String {
    raw.trim().to_ascii_lowercase().replace('-', "_")
}

fn unknown_key_err(key: &str) -> String {
    format!("unknown key {key:?}; valid keys: {}", KEYS.join(", "))
}

fn is_clear_literal(raw: &str) -> bool {
    matches!(raw.trim().to_ascii_lowercase().as_str(), "null" | "none")
}

fn parse_finite_f64(key: &str, raw: &str) -> Result<f64, String> {
    let v: f64 = raw
        .trim()
        .parse()
        .map_err(|_| format!("{key}: expected a number, got {raw:?}"))?;
    if !v.is_finite() {
        return Err(format!("{key}: must be a finite number"));
    }
    Ok(v)
}

fn parse_i64(key: &str, raw: &str) -> Result<i64, String> {
    raw.trim()
        .parse()
        .map_err(|_| format!("{key}: expected an integer, got {raw:?}"))
}

/// Splits a comma-separated list of remote worker addresses (`host:port`),
/// trimming each entry and dropping empties.
pub fn parse_remote_workers(raw: &str) -> Vec<String> {
    raw.split(',')
        .map(str::trim)
        .filter(|entry| !entry.is_empty())
        .map(str::to_string)
        .collect()
}

impl Config {
    /// What `config init` writes. Unset keys print as `null`. Temperature,
    /// top_k, top_p and repeat_penalty come from the model when unset. An
    /// unset `min_p` disables that filter.
    fn init_defaults() -> Self {
        Self {
            models_dir: "~/models/mcf".to_string(),
            steps: Some(-1),
            backend: "auto".to_string(),
            ..Self::default()
        }
    }

    /// Formats one key's current value (`null` when unset).
    fn get_key(&self, raw_key: &str) -> Result<String, String> {
        let key = canonical_key(raw_key);
        let fmt_opt = |v: Option<String>| v.unwrap_or_else(|| "null".to_string());
        match key.as_str() {
            "models_dir" => Ok(self.models_dir.clone()),
            "default_model" => Ok(fmt_opt(self.default_model.clone())),
            "temperature" => Ok(fmt_opt(self.temperature.map(|v| v.to_string()))),
            "top_k" => Ok(fmt_opt(self.top_k.map(|v| v.to_string()))),
            "top_p" => Ok(fmt_opt(self.top_p.map(|v| v.to_string()))),
            "min_p" => Ok(fmt_opt(self.min_p.map(|v| v.to_string()))),
            "repeat_penalty" => Ok(fmt_opt(self.repeat_penalty.map(|v| v.to_string()))),
            "max_context" => Ok(fmt_opt(self.max_context.map(|v| v.to_string()))),
            "steps" => Ok(fmt_opt(self.steps.map(|v| v.to_string()))),
            "seed" => Ok(fmt_opt(self.seed.map(|v| v.to_string()))),
            "backend" => Ok(self.backend.clone()),
            "remote" => Ok(fmt_opt(self.remote.clone())),
            "auto_update" => Ok(fmt_opt(self.auto_update.map(|v| v.to_string()))),
            "min_release_age" => Ok(fmt_opt(self.min_release_age.clone())),
            _ => Err(unknown_key_err(raw_key)),
        }
    }

    /// Updates one key, returning its canonical name and formatted value.
    fn set_key(&mut self, raw_key: &str, value: &str) -> Result<(String, String), String> {
        let key = canonical_key(raw_key);
        match key.as_str() {
            "models_dir" => {
                self.models_dir = value.to_string();
            }
            "default_model" => {
                self.default_model = if is_clear_literal(value) || value.trim().is_empty() {
                    None
                } else {
                    Some(value.to_string())
                };
            }
            "temperature" => {
                self.temperature = if is_clear_literal(value) {
                    None
                } else {
                    let v = parse_finite_f64(&key, value)?;
                    if v < 0.0 {
                        return Err(format!("{key}: must be >= 0"));
                    }
                    Some(v)
                };
            }
            "top_k" => {
                self.top_k = if is_clear_literal(value) {
                    None
                } else {
                    let v = parse_i64(&key, value)?;
                    if v < 0 {
                        return Err(format!("{key}: must be >= 0"));
                    }
                    Some(v)
                };
            }
            "top_p" | "min_p" => {
                let parsed = if is_clear_literal(value) {
                    None
                } else {
                    let v = parse_finite_f64(&key, value)?;
                    if !(0.0..=1.0).contains(&v) {
                        return Err(format!("{key}: must be between 0 and 1"));
                    }
                    Some(v)
                };
                if key == "top_p" {
                    self.top_p = parsed;
                } else {
                    self.min_p = parsed;
                }
            }
            "repeat_penalty" => {
                self.repeat_penalty = if is_clear_literal(value) {
                    None
                } else {
                    let v = parse_finite_f64(&key, value)?;
                    if v <= 0.0 {
                        return Err(format!("{key}: must be > 0"));
                    }
                    Some(v)
                };
            }
            "max_context" => {
                self.max_context = if is_clear_literal(value) {
                    None
                } else {
                    let v = parse_i64(&key, value)?;
                    if v < 0 {
                        return Err(format!("{key}: must be >= 0"));
                    }
                    Some(v)
                };
            }
            "steps" => {
                self.steps = if is_clear_literal(value) {
                    None
                } else {
                    let v = parse_i64(&key, value)?;
                    if v < -1 {
                        return Err(format!("{key}: must be -1 or >= 0"));
                    }
                    Some(v)
                };
            }
            "seed" => {
                self.seed = if is_clear_literal(value) {
                    None
                } else {
                    Some(parse_i64(&key, value)?)
                };
            }
            "backend" => {
                let norm = value.trim().to_ascii_lowercase();
                if !matches!(norm.as_str(), "auto" | "cpu" | "cuda" | "vulkan") {
                    return Err(format!(
                        "{key}: must be auto, cpu, cuda, or vulkan (got {value:?})"
                    ));
                }
                self.backend = norm;
            }
            "remote" => {
                self.remote = if is_clear_literal(value) || value.trim().is_empty() {
                    None
                } else {
                    Some(value.to_string())
                };
            }
            "auto_update" => {
                self.auto_update = if is_clear_literal(value) || value.trim().is_empty() {
                    None
                } else {
                    match value.trim().to_ascii_lowercase().as_str() {
                        "true" | "yes" | "1" | "on" => Some(true),
                        "false" | "no" | "0" | "off" => Some(false),
                        _ => {
                            return Err(format!("{key}: expected true or false (got {value:?})"));
                        }
                    }
                };
            }
            "min_release_age" => {
                self.min_release_age = if is_clear_literal(value) || value.trim().is_empty() {
                    None
                } else {
                    let trimmed = value.trim();
                    crate::self_update::parse_release_age_secs(trimmed)
                        .map_err(|err| format!("{key}: {err}"))?;
                    Some(trimmed.to_string())
                };
            }
            _ => return Err(unknown_key_err(raw_key)),
        }
        let formatted = self.get_key(&key)?;
        Ok((key, formatted))
    }

    /// Resets one key to unset (`null` or empty string).
    fn unset_key(&mut self, raw_key: &str) -> Result<String, String> {
        let key = canonical_key(raw_key);
        match key.as_str() {
            "models_dir" => self.models_dir.clear(),
            "default_model" => self.default_model = None,
            "temperature" => self.temperature = None,
            "top_k" => self.top_k = None,
            "top_p" => self.top_p = None,
            "min_p" => self.min_p = None,
            "repeat_penalty" => self.repeat_penalty = None,
            "max_context" => self.max_context = None,
            "steps" => self.steps = None,
            "seed" => self.seed = None,
            "backend" => self.backend.clear(),
            "remote" => self.remote = None,
            "auto_update" => self.auto_update = None,
            "min_release_age" => self.min_release_age = None,
            _ => return Err(unknown_key_err(raw_key)),
        }
        Ok(key)
    }
}

fn user_config_dir(xdg: Option<&Path>, home: Option<&Path>) -> Option<PathBuf> {
    if let Some(dir) = xdg {
        return dir.is_absolute().then(|| dir.to_path_buf());
    }
    home.map(|home| home.join(".config"))
}

/// The config file path, or `None` when no config directory resolves.
pub fn config_path() -> Option<PathBuf> {
    let xdg = std::env::var_os("XDG_CONFIG_HOME")
        .filter(|value| !value.is_empty())
        .map(PathBuf::from);
    let home = crate::paths::home_dir();
    user_config_dir(xdg.as_deref(), home.as_deref())
        .map(|dir| dir.join("mantle").join("config.yaml"))
}

/// The cache directory (`$XDG_CACHE_HOME/mantle` or `~/.cache/mantle`), or
/// `None` when no cache directory resolves.
pub fn cache_dir() -> Option<PathBuf> {
    let xdg = std::env::var_os("XDG_CACHE_HOME")
        .filter(|value| !value.is_empty())
        .map(PathBuf::from);
    if let Some(dir) = xdg {
        return dir.is_absolute().then(|| dir.join("mantle"));
    }
    #[cfg(windows)]
    if let Some(local) = std::env::var_os("LOCALAPPDATA")
        .filter(|value| !value.is_empty())
        .map(PathBuf::from)
        && local.is_absolute()
    {
        return Some(local.join("mantle").join("cache"));
    }
    crate::paths::home_dir().map(|home| home.join(".cache").join("mantle"))
}

/// Loads the config file, returning an explicit error when a caller-provided
/// path cannot be read or parsed, or when the default `config.yaml` exists but
/// contains invalid YAML. Returns `(Config::default(), None)` when no config
/// file exists.
pub fn load_config_optional(explicit: Option<&Path>) -> Result<(Config, Option<PathBuf>), String> {
    let path = match explicit {
        Some(p) => {
            if !p.exists() {
                return Err(format!("config file not found: {}", p.display()));
            }
            p.to_path_buf()
        }
        None => {
            let Some(p) = config_path() else {
                return Ok((Config::default(), None));
            };
            if !p.exists() {
                return Ok((Config::default(), None));
            }
            p
        }
    };
    let data = std::fs::read(&path).map_err(|err| format!("read {}: {err}", path.display()))?;
    let cfg: Config = serde_yaml_ng::from_slice(&data)
        .map_err(|err| format!("parse {}: {err}", path.display()))?;
    let dir = path.parent().map(Path::to_path_buf);
    Ok((cfg, dir))
}

fn strip_mcf_ext(raw: &str) -> &str {
    match raw.trim().rsplit_once('.') {
        Some((stem, ext)) if ext.eq_ignore_ascii_case("mcf") => stem,
        _ => raw.trim(),
    }
}

fn has_mcf_ext(path: &Path) -> bool {
    path.extension()
        .is_some_and(|ext| ext.eq_ignore_ascii_case("mcf"))
}

fn with_mcf_ext(path: &Path) -> PathBuf {
    let mut os = path.as_os_str().to_os_string();
    os.push(".mcf");
    PathBuf::from(os)
}

/// Parses `--draft-verify-rollback` values (`auto`, `snapshot`, `replay`).
pub(crate) fn parse_draft_verify_rollback(raw: &str) -> Result<DraftVerifyRollbackArg, String> {
    match raw.trim().to_ascii_lowercase().as_str() {
        "auto" => Ok(DraftVerifyRollbackArg::Auto),
        "snapshot" => Ok(DraftVerifyRollbackArg::Snapshot),
        "replay" => Ok(DraftVerifyRollbackArg::Replay),
        _ => Err(format!(
            "draft_verify_rollback: must be auto, snapshot, or replay (got {raw:?})"
        )),
    }
}

/// Resolves a path from a model profile, expanding `~/` and checking
/// `models_dir` then `config_dir` for relative entries. When `try_mcf_ext`
/// is true, `<entry>.mcf` is also probed if `<entry>` has no `.mcf` suffix.
pub fn resolve_profile_path(
    raw: &str,
    models_dir: Option<&Path>,
    config_dir: Option<&Path>,
    try_mcf_ext: bool,
) -> PathBuf {
    let trimmed = raw.trim();
    let expanded = crate::paths::expand_home(trimmed, crate::paths::home_dir().as_deref());
    let probe_mcf = |candidate: &Path| -> Option<PathBuf> {
        if candidate.exists() {
            return Some(candidate.to_path_buf());
        }
        if try_mcf_ext && !has_mcf_ext(candidate) {
            let with_ext = with_mcf_ext(candidate);
            if with_ext.exists() {
                return Some(with_ext);
            }
        }
        None
    };

    if expanded.is_absolute() {
        return probe_mcf(&expanded).unwrap_or(expanded);
    }
    for base in [models_dir, config_dir].into_iter().flatten() {
        if let Some(found) = probe_mcf(&base.join(&expanded)) {
            return found;
        }
    }
    if let Some(found) = probe_mcf(&expanded) {
        return found;
    }
    if try_mcf_ext
        && !trimmed.contains(std::path::is_separator)
        && let Some(dir) = models_dir
        && let Ok(files) = crate::paths::discover_mcf_models(dir)
    {
        let stem = strip_mcf_ext(trimmed);
        if let Some(found) = files.into_iter().find(|p| {
            crate::catalog::model_name(p).eq_ignore_ascii_case(stem)
                || p.file_name()
                    .is_some_and(|n| n.to_string_lossy().eq_ignore_ascii_case(trimmed))
        }) {
            return found;
        }
    }
    let fallback = if try_mcf_ext && !has_mcf_ext(&expanded) {
        with_mcf_ext(&expanded)
    } else {
        expanded
    };
    models_dir
        .or(config_dir)
        .map_or_else(|| fallback.clone(), |base| base.join(&fallback))
}

impl Config {
    /// Looks up a profile under `models:` case-insensitively, tolerating a
    /// trailing `.mcf` suffix on `name`.
    pub fn find_model_profile(&self, name: &str) -> Option<(&str, &ModelProfile)> {
        let needle = strip_mcf_ext(name);
        if needle.is_empty() {
            return None;
        }
        self.models
            .iter()
            .find(|(k, _)| strip_mcf_ext(k).eq_ignore_ascii_case(needle))
            .map(|(k, v)| (k.as_str(), v))
    }

    /// Looks up a profile under `models:` for a resolved `.mcf` file path,
    /// matching either its container-derived catalog name or its filename stem
    /// (stripping `.mcf` and any split-shard suffix).
    pub fn find_model_profile_for_path(&self, path: &Path) -> Option<(&str, &ModelProfile)> {
        if let Some(found) = self.find_model_profile(&crate::catalog::model_name(path)) {
            return Some(found);
        }
        let file_name = path.file_name()?.to_str()?;
        let stem = match mcf::parse_split_shard_name(file_name) {
            Some((primary, _, _)) => primary,
            None => strip_mcf_ext(file_name),
        };
        self.find_model_profile(stem)
    }

    /// Global sampling overrides parsed from the top-level `config.yaml` keys.
    pub(crate) fn global_sampler_overrides(&self) -> SamplerOverrides {
        SamplerOverrides {
            temperature: self.temperature.map(|v| v as f32),
            top_k: self.top_k.and_then(|v| i32::try_from(v).ok()),
            top_p: self.top_p.map(|v| v as f32),
            min_p: self.min_p.map(|v| v as f32),
            repeat_penalty: self.repeat_penalty.map(|v| v as f32),
            seed: self.seed,
        }
    }

    /// Remote GPU workers to run against: `MANTLE_REMOTE` when set and
    /// non-empty, otherwise the config file's `remote` key. Both take
    /// comma-separated `host:port` entries.
    pub fn remote_workers(&self) -> Vec<String> {
        let raw = std::env::var("MANTLE_REMOTE")
            .ok()
            .map(|value| value.trim().to_string())
            .filter(|value| !value.is_empty())
            .or_else(|| self.remote.clone());
        raw.map_or_else(Vec::new, |value| parse_remote_workers(&value))
    }
}

fn validate_specache_profile(name: &str, specache: &SpecacheProfile) -> Result<(), String> {
    let SpecacheProfile::Options(opts) = specache else {
        return Ok(());
    };
    if let Some(bits) = opts.bits
        && bits != 1
        && bits != 2
    {
        return Err(format!("models.{name}.specache.bits: must be 1 or 2"));
    }
    if opts.top_k == Some(0) {
        return Err(format!("models.{name}.specache.top_k: must be >= 1"));
    }
    if opts.hot_cache_slots == Some(0) {
        return Err(format!(
            "models.{name}.specache.hot_cache_slots: must be >= 1"
        ));
    }
    Ok(())
}

impl ModelProfile {
    /// Validates every configured value and checks intra-profile speculative
    /// flag consistency.
    pub fn validate(&self, name: &str) -> Result<(), String> {
        if let Some(target) = &self.model
            && target.trim().is_empty()
        {
            return Err(format!("models.{name}.model: must not be empty"));
        }
        if let Some(backend) = &self.backend {
            let norm = backend.trim().to_ascii_lowercase();
            if !matches!(norm.as_str(), "auto" | "cpu" | "cuda" | "vulkan") {
                return Err(format!(
                    "models.{name}.backend: must be auto, cpu, cuda, or vulkan (got {backend:?})"
                ));
            }
        }
        if let Some(ct) = &self.cache_type {
            let norm = ct.trim().to_ascii_lowercase();
            if !matches!(norm.as_str(), "f32" | "f16" | "q8" | "fp4") {
                return Err(format!(
                    "models.{name}.cache_type: must be f32, f16, q8, or fp4 (got {ct:?})"
                ));
            }
        }
        if self.loops == Some(0) {
            return Err(format!("models.{name}.loops: must be >= 1"));
        }
        if self.mtp_steps == Some(0) {
            return Err(format!("models.{name}.mtp_steps: must be >= 1"));
        }
        if let Some(rb) = &self.draft_verify_rollback {
            parse_draft_verify_rollback(rb).map_err(|e| format!("models.{name}.{e}"))?;
        }
        if let Some(conf) = self.draft_confidence
            && (!conf.is_finite() || !(0.0..=1.0).contains(&conf))
        {
            return Err(format!(
                "models.{name}.draft_confidence: must be finite and in [0, 1]"
            ));
        }
        if let Some(sc) = &self.specache {
            validate_specache_profile(name, sc)?;
        }
        self.validate_speculative(name)?;
        self.validate_sampling(name)
    }

    fn validate_speculative(&self, name: &str) -> Result<(), String> {
        let has_draft = self
            .draft_model
            .as_deref()
            .is_some_and(|s| !s.trim().is_empty());
        let mtp_on = self.mtp == Some(true);
        let lookup_on = self.lookup.is_some_and(|n| n > 0);

        if mtp_on && has_draft {
            return Err(format!(
                "models.{name}: mtp and draft_model cannot be combined"
            ));
        }
        if lookup_on && (mtp_on || has_draft) {
            return Err(format!(
                "models.{name}: lookup cannot be combined with mtp or draft_model"
            ));
        }
        if self.mtp == Some(false) && self.mtp_steps.is_some() {
            return Err(format!("models.{name}: mtp_steps requires mtp: true"));
        }
        if self.lookup == Some(0)
            && self
                .lookup_index
                .as_deref()
                .is_some_and(|s| !s.trim().is_empty())
        {
            return Err(format!("models.{name}: lookup_index requires lookup > 0"));
        }
        Ok(())
    }

    fn validate_sampling(&self, name: &str) -> Result<(), String> {
        if let Some(t) = self.temperature
            && (!t.is_finite() || t < 0.0)
        {
            return Err(format!("models.{name}.temperature: must be >= 0"));
        }
        if let Some(k) = self.top_k
            && (k < 0 || i32::try_from(k).is_err())
        {
            return Err(format!(
                "models.{name}.top_k: must be between 0 and {}",
                i32::MAX
            ));
        }
        if let Some(p) = self.top_p
            && (!p.is_finite() || p <= 0.0 || p > 1.0)
        {
            return Err(format!("models.{name}.top_p: must be in (0, 1]"));
        }
        if let Some(p) = self.min_p
            && (!p.is_finite() || !(0.0..=1.0).contains(&p))
        {
            return Err(format!("models.{name}.min_p: must be in [0, 1]"));
        }
        if let Some(rp) = self.repeat_penalty
            && (!rp.is_finite() || rp <= 0.0)
        {
            return Err(format!("models.{name}.repeat_penalty: must be > 0"));
        }
        Ok(())
    }

    /// Layers this profile's sampling defaults on top of global `config.yaml` defaults.
    pub(crate) fn sampler_overrides(&self, global: &Config) -> SamplerOverrides {
        let base = global.global_sampler_overrides();
        SamplerOverrides {
            temperature: self.temperature.map(|v| v as f32).or(base.temperature),
            top_k: self
                .top_k
                .and_then(|v| i32::try_from(v).ok())
                .or(base.top_k),
            top_p: self.top_p.map(|v| v as f32).or(base.top_p),
            min_p: self.min_p.map(|v| v as f32).or(base.min_p),
            repeat_penalty: self
                .repeat_penalty
                .map(|v| v as f32)
                .or(base.repeat_penalty),
            seed: self.seed.or(base.seed),
        }
    }

    fn resolve_specache(&self, base: Option<SpecacheCliOpts>) -> Option<SpecacheCliOpts> {
        let Some(spec) = &self.specache else {
            return base;
        };
        match spec {
            SpecacheProfile::Enabled(false) => None,
            SpecacheProfile::Enabled(true) => Some(base.unwrap_or(SpecacheCliOpts {
                top_k: SpecacheCliOpts::DEFAULT_TOP_K,
                hot_cache_slots: SpecacheCliOpts::DEFAULT_HOT_CACHE_SLOTS,
                bits: SpecacheCliOpts::DEFAULT_BITS,
            })),
            SpecacheProfile::Options(opts) => {
                if opts.enabled == Some(false) {
                    return None;
                }
                Some(SpecacheCliOpts {
                    top_k: opts
                        .top_k
                        .or(base.map(|b| b.top_k))
                        .unwrap_or(SpecacheCliOpts::DEFAULT_TOP_K),
                    hot_cache_slots: opts
                        .hot_cache_slots
                        .or(base.map(|b| b.hot_cache_slots))
                        .unwrap_or(SpecacheCliOpts::DEFAULT_HOT_CACHE_SLOTS),
                    bits: opts
                        .bits
                        .or(base.map(|b| b.bits))
                        .unwrap_or(SpecacheCliOpts::DEFAULT_BITS),
                })
            }
        }
    }
}

/// Resolves effective [`crate::turn::ServeLoadOpts`] by layering `profile`
/// over the server-wide `base` options.
pub(crate) fn resolve_serve_load_opts(
    base: &crate::turn::ServeLoadOpts,
    profile: &ModelProfile,
    models_dir: Option<&Path>,
    config_dir: Option<&Path>,
) -> Result<crate::turn::ServeLoadOpts, String> {
    let mut out = base.clone();
    if let Some(backend) = &profile.backend {
        out.backend = backend.trim().to_ascii_lowercase();
    }
    if let Some(ct) = &profile.cache_type {
        out.cache_type = ct.trim().to_ascii_lowercase();
    }
    if profile.max_context.is_some() {
        out.max_context = profile.max_context;
    }
    if profile.loops.is_some() {
        out.loops = profile.loops;
    }
    if let Some(rb) = &profile.draft_verify_rollback {
        out.draft_verify_rollback = parse_draft_verify_rollback(rb)?;
    }
    if let Some(tokens) = profile.draft_tokens {
        out.draft_tokens = tokens;
    }
    if let Some(conf) = profile.draft_confidence {
        out.draft_confidence = conf;
    }
    out.specache = profile.resolve_specache(out.specache);

    // Handle speculative decoding strategy selection and clearing inherited defaults.
    if let Some(raw_draft) = &profile.draft_model {
        let trimmed = raw_draft.trim();
        if trimmed.is_empty() {
            out.draft_model = None;
        } else {
            out.draft_model = Some(resolve_profile_path(trimmed, models_dir, config_dir, true));
            out.mtp = false;
            out.mtp_steps = None;
            out.lookup = 0;
            out.lookup_index = None;
        }
    }
    if let Some(mtp) = profile.mtp {
        out.mtp = mtp;
        if mtp {
            out.draft_model = None;
            out.draft_tokens = 0;
            out.draft_confidence = 0.0;
            out.lookup = 0;
            out.lookup_index = None;
        } else {
            out.mtp_steps = None;
        }
    }
    if let Some(steps) = profile.mtp_steps {
        out.mtp_steps = Some(steps);
    }
    if let Some(lookup) = profile.lookup {
        out.lookup = lookup;
        if lookup > 0 {
            out.mtp = false;
            out.mtp_steps = None;
            out.draft_model = None;
            out.draft_tokens = 0;
            out.draft_confidence = 0.0;
        } else {
            out.lookup_index = None;
        }
    }
    if let Some(idx) = &profile.lookup_index {
        let trimmed = idx.trim();
        out.lookup_index = if trimmed.is_empty() {
            None
        } else {
            Some(resolve_profile_path(trimmed, models_dir, config_dir, false))
        };
    }
    Ok(out)
}

/// Applies per-model profile overrides to `RunArgs` for any flags not set on the
/// CLI or environment.
pub(crate) fn apply_model_profile_to_run(
    cli: &mut RunArgs,
    profile: &ModelProfile,
    models_dir: Option<&Path>,
    config_dir: Option<&Path>,
    is_set: impl Fn(&str) -> bool,
) -> Result<(), String> {
    if let Some(backend) = &profile.backend
        && !is_set("backend")
    {
        cli.backend = backend.trim().to_ascii_lowercase();
    }
    if let Some(ct) = &profile.cache_type
        && !is_set("cache_type")
    {
        cli.cache_type = ct.trim().to_ascii_lowercase();
    }
    if profile.max_context.is_some() && !is_set("max_context") {
        cli.max_context = profile.max_context;
    }
    if profile.loops.is_some() && !is_set("loops") {
        cli.loops = profile.loops;
    }
    if let Some(rb) = &profile.draft_verify_rollback
        && !is_set("draft_verify_rollback")
    {
        cli.draft_verify_rollback = parse_draft_verify_rollback(rb)?;
    }
    if let Some(tokens) = profile.draft_tokens
        && !is_set("draft_tokens")
    {
        cli.draft_tokens = tokens;
    }
    if let Some(conf) = profile.draft_confidence
        && !is_set("draft_confidence")
    {
        cli.draft_confidence = conf;
    }
    if let Some(raw_draft) = &profile.draft_model
        && !is_set("draft_model")
    {
        let trimmed = raw_draft.trim();
        if trimmed.is_empty() {
            cli.draft_model = None;
        } else {
            cli.draft_model = Some(resolve_profile_path(trimmed, models_dir, config_dir, true));
            if !is_set("mtp") {
                cli.mtp = false;
            }
            if !is_set("mtp_steps") {
                cli.mtp_steps = None;
            }
            if !is_set("lookup") {
                cli.lookup = 0;
            }
            if !is_set("lookup_index") {
                cli.lookup_index = None;
            }
        }
    }
    if let Some(mtp) = profile.mtp
        && !is_set("mtp")
    {
        cli.mtp = mtp;
        if mtp {
            if !is_set("draft_model") {
                cli.draft_model = None;
            }
            if !is_set("lookup") {
                cli.lookup = 0;
            }
        } else if !is_set("mtp_steps") {
            cli.mtp_steps = None;
        }
    }
    if profile.mtp_steps.is_some() && !is_set("mtp_steps") {
        cli.mtp_steps = profile.mtp_steps;
    }
    if let Some(lookup) = profile.lookup
        && !is_set("lookup")
    {
        cli.lookup = lookup;
        if lookup > 0 {
            if !is_set("mtp") {
                cli.mtp = false;
            }
            if !is_set("draft_model") {
                cli.draft_model = None;
            }
        } else if !is_set("lookup_index") {
            cli.lookup_index = None;
        }
    }
    if let Some(idx) = &profile.lookup_index
        && !is_set("lookup_index")
    {
        let trimmed = idx.trim();
        cli.lookup_index = if trimmed.is_empty() {
            None
        } else {
            Some(resolve_profile_path(trimmed, models_dir, config_dir, false))
        };
    }
    if let Some(resolved) = profile.resolve_specache(cli.specache.options()) {
        if !is_set("specache") {
            cli.specache.specache = true;
        }
        if !is_set("specache_k") {
            cli.specache.specache_k = resolved.top_k;
        }
        if !is_set("specache_cache") {
            cli.specache.specache_cache = resolved.hot_cache_slots;
        }
        if !is_set("specache_bits") {
            cli.specache.specache_bits = resolved.bits;
        }
    } else if profile.specache.is_some() && !is_set("specache") {
        cli.specache.specache = false;
    }

    if let Some(t) = profile.temperature
        && !is_set("temperature")
    {
        cli.temperature = Some(t as f32);
    }
    if let Some(k) = profile.top_k
        && !is_set("top_k")
    {
        cli.top_k = i32::try_from(k).ok();
    }
    if let Some(p) = profile.top_p
        && !is_set("top_p")
    {
        cli.top_p = Some(p as f32);
    }
    if let Some(rp) = profile.repeat_penalty
        && !is_set("repeat_penalty")
    {
        cli.repeat_penalty = Some(rp as f32);
    }
    if let Some(seed) = profile.seed
        && !is_set("seed")
    {
        cli.seed = Some(seed);
    }
    Ok(())
}

/// Loads the config file, or the empty config if it is missing or invalid.
pub fn load_config() -> Config {
    let Some(path) = config_path() else {
        return Config::default();
    };
    let Ok(data) = std::fs::read(path) else {
        return Config::default();
    };
    serde_yaml_ng::from_slice(&data).unwrap_or_default()
}

fn to_yaml(cfg: &Config) -> Result<String, String> {
    serde_yaml_ng::to_string(cfg).map_err(|err| err.to_string())
}

/// Saves the config. Fails with `file does not exist` if no config directory
/// resolves.
fn save_config(cfg: &Config) -> Result<(), String> {
    let path = config_path().ok_or("file does not exist")?;
    if let Some(dir) = path.parent() {
        std::fs::create_dir_all(dir).map_err(|err| err.to_string())?;
    }
    let data = to_yaml(cfg)?;
    std::fs::write(&path, data).map_err(|err| err.to_string())
}

fn path_display(path: Option<&Path>) -> String {
    path.map(|path| path.display().to_string())
        .unwrap_or_default()
}

/// Loads the config file strictly for editing, failing if the existing file is
/// unreadable or malformed YAML so `config set` / `unset` never clobbers it.
fn load_config_for_edit() -> Result<Config, String> {
    let path = config_path().ok_or("no config directory found")?;
    if !path.exists() {
        return Ok(Config::init_defaults());
    }
    let data = std::fs::read(&path).map_err(|err| format!("read {}: {err}", path.display()))?;
    serde_yaml_ng::from_slice(&data).map_err(|err| format!("parse {}: {err}", path.display()))
}

/// Parses `set <key> <value>` or `set <key>=<value>`.
fn split_set_args(key: &str, value: Option<&str>) -> Result<(String, String), String> {
    match (key.split_once('='), value) {
        (Some((k, v)), None) => Ok((k.to_string(), v.to_string())),
        (Some(_), Some(_)) => {
            Err("pass either `set <key> <value>` or `set <key>=<value>`, not both".to_string())
        }
        (None, Some(v)) => Ok((key.to_string(), v.to_string())),
        (None, None) => Err(format!(
            "missing value for {key:?} (use `set {key} <value>`)"
        )),
    }
}

/// Arguments for `mantle config`.
#[derive(Args, Debug)]
pub struct ConfigArgs {
    #[command(subcommand)]
    command: ConfigCommands,
}

#[derive(Subcommand, Debug)]
enum ConfigCommands {
    /// Write a default config file to ~/.config/mantle/config.yaml
    Init,
    /// Show the current configuration
    Show,
    /// Print the path to the config file
    Path,
    /// Print one configuration value
    Get {
        /// Key name (e.g. repeat_penalty, models_dir)
        key: String,
    },
    /// Set a configuration value (`set <key> <value>` or `set <key>=<value>`)
    Set {
        /// Key name, or `key=value`
        key: String,
        /// Value to store (`null` or `none` clears optional keys)
        #[arg(allow_hyphen_values = true)]
        value: Option<String>,
    },
    /// Clear a configuration value back to unset
    Unset {
        /// Key name to clear
        key: String,
    },
}

/// `mantle config init|show|path|get|set|unset`.
pub fn run(args: ConfigArgs) -> Result<(), Box<dyn std::error::Error>> {
    match args.command {
        ConfigCommands::Init => {
            let path = config_path();
            if let Some(path) = &path
                && path.exists()
            {
                return Err(
                    Exit(format!("config: file already exists at {}", path.display())).into(),
                );
            }
            save_config(&Config::init_defaults())
                .map_err(|err| Exit(format!("config: failed to save: {err}")))?;
            println!(
                "Default configuration created at: {}",
                path_display(path.as_deref())
            );
        }
        ConfigCommands::Show => {
            let path = config_path();
            println!("Configuration Path: {}", path_display(path.as_deref()));
            if !path.is_some_and(|path| path.exists()) {
                println!("(file does not exist, using built-in defaults)");
            }
            let data = to_yaml(&load_config())
                .map_err(|err| Exit(format!("config: failed to marshal: {err}")))?;
            print!("\n{data}");
        }
        ConfigCommands::Path => println!("{}", path_display(config_path().as_deref())),
        ConfigCommands::Get { key } => {
            let cfg = load_config();
            let val = cfg
                .get_key(&key)
                .map_err(|err| Exit(format!("config: {err}")))?;
            println!("{val}");
        }
        ConfigCommands::Set { key, value } => {
            let (k, v) = split_set_args(&key, value.as_deref())
                .map_err(|err| Exit(format!("config: {err}")))?;
            let mut cfg = load_config_for_edit().map_err(|err| Exit(format!("config: {err}")))?;
            let (canon, formatted) = cfg
                .set_key(&k, &v)
                .map_err(|err| Exit(format!("config: {err}")))?;
            save_config(&cfg).map_err(|err| Exit(format!("config: failed to save: {err}")))?;
            println!("{canon}: {formatted}");
        }
        ConfigCommands::Unset { key } => {
            let mut cfg = load_config_for_edit().map_err(|err| Exit(format!("config: {err}")))?;
            let canon = cfg
                .unset_key(&key)
                .map_err(|err| Exit(format!("config: {err}")))?;
            save_config(&cfg).map_err(|err| Exit(format!("config: failed to save: {err}")))?;
            println!("{canon}: unset");
        }
    }
    Ok(())
}

/// Collects the CLI/env argument identifiers explicitly provided on `matches`
/// that take precedence over per-model `models:` profile values.
pub fn profile_set_flags(matches: &ArgMatches) -> std::collections::BTreeSet<&'static str> {
    const PROFILE_IDS: &[&str] = &[
        "backend",
        "cache_type",
        "max_context",
        "loops",
        "draft_verify_rollback",
        "draft_tokens",
        "draft_confidence",
        "draft_model",
        "mtp",
        "mtp_steps",
        "lookup",
        "lookup_index",
        "specache",
        "specache_k",
        "specache_cache",
        "specache_bits",
        "temperature",
        "top_k",
        "top_p",
        "repeat_penalty",
        "seed",
    ];
    PROFILE_IDS
        .iter()
        .copied()
        .filter(|id| was_set(matches, id))
        .collect()
}

/// True when the argument came from the command line or its environment
/// variable, not its default.
pub fn was_set(matches: &ArgMatches, id: &str) -> bool {
    matches!(
        matches.value_source(id),
        Some(ValueSource::CommandLine | ValueSource::EnvVariable)
    )
}

/// Fills in config values for flags that were not set.
pub fn apply_run_config(cli: &mut RunArgs, cfg: &Config, is_set: impl Fn(&str) -> bool) {
    if !cfg.models_dir.is_empty() && !is_set("models_path") {
        cli.models_path = Some(cfg.models_dir.clone());
    }
    if !cfg.backend.is_empty() && !is_set("backend") {
        cli.backend = cfg.backend.clone();
    }
    // A negative context length is ignored.
    if let Some(value) = cfg
        .max_context
        .and_then(|value| usize::try_from(value).ok())
        && !is_set("max_context")
    {
        cli.max_context = Some(value);
    }
    if let Some(value) = cfg.steps
        && !is_set("steps")
    {
        cli.steps = value;
    }
    cli.seed = cli.seed.or(cfg.seed);
    // The sampling flags have no default, so an unset flag is `None`.
    cli.temperature = cli.temperature.or(cfg.temperature.map(|v| v as f32));
    cli.top_k = cli.top_k.or(cfg.top_k.and_then(|v| i32::try_from(v).ok()));
    cli.top_p = cli.top_p.or(cfg.top_p.map(|v| v as f32));
    cli.repeat_penalty = cli.repeat_penalty.or(cfg.repeat_penalty.map(|v| v as f32));
}

#[cfg(test)]
mod tests {
    use super::*;

    /// `config init` writes every key in declaration order, with unset values
    /// as `null`.
    #[test]
    fn init_defaults_serialize() {
        let yaml = to_yaml(&Config::init_defaults()).unwrap();
        let keys: Vec<&str> = yaml
            .lines()
            .filter_map(|line| line.split_once(':'))
            .map(|(key, _)| key)
            .collect();
        assert_eq!(
            keys,
            [
                "models_dir",
                "default_model",
                "temperature",
                "top_k",
                "top_p",
                "min_p",
                "repeat_penalty",
                "max_context",
                "steps",
                "seed",
                "backend",
            ]
        );
        assert!(yaml.contains("seed: null\n"), "{yaml}");
        assert!(yaml.contains("temperature: null\n"), "{yaml}");
        assert!(yaml.contains("min_p: null\n"), "{yaml}");
    }

    /// Saved values load back unchanged, including strings that look like
    /// other YAML types.
    #[test]
    fn values_round_trip() {
        let cfg = Config {
            models_dir: "/a b/c".to_string(),
            min_p: Some(1.0),
            steps: Some(-4),
            backend: "true".to_string(),
            ..Config::default()
        };
        for cfg in [cfg, Config::default(), Config::init_defaults()] {
            let yaml = to_yaml(&cfg).unwrap();
            let loaded: Config = serde_yaml_ng::from_str(&yaml).unwrap();
            assert_eq!(loaded, cfg, "{yaml}");
        }
    }

    #[test]
    fn config_values_parse_and_round_trip() {
        let parsed: Config =
            serde_yaml_ng::from_slice(b"min_p: 0.3\nseed: 7\ntemperature: 0.8\nstream_mode: x\n")
                .expect("parse");
        assert_eq!(parsed.min_p, Some(0.3));
        assert_eq!(parsed.temperature, Some(0.8));
        assert_eq!(parsed.seed, Some(7));
        assert_eq!(parsed.models_dir, "");
        assert!(serde_yaml_ng::from_slice::<Config>(b"min_p: [").is_err());
    }

    #[test]
    fn remote_workers_split_commas_and_drop_empties() {
        assert_eq!(
            parse_remote_workers("carina:9140, helix:9140,,nebula:9140"),
            ["carina:9140", "helix:9140", "nebula:9140"]
        );
        assert_eq!(parse_remote_workers("carina:9140"), ["carina:9140"]);
        assert!(parse_remote_workers(" , ,").is_empty());
    }

    #[test]
    fn config_dir_needs_an_absolute_xdg_or_a_home() {
        let xdg = Path::new(if cfg!(windows) { r"C:\xdg" } else { "/xdg" });
        let home = Path::new("/home/user");
        assert_eq!(user_config_dir(Some(xdg), Some(home)), Some(xdg.to_owned()));
        assert_eq!(
            user_config_dir(None, Some(home)),
            Some(home.join(".config"))
        );
        assert_eq!(
            user_config_dir(Some(Path::new("relative")), Some(home)),
            None
        );
        assert_eq!(user_config_dir(None, None), None);
    }

    #[test]
    fn the_env_source_counts_as_set() {
        assert!(matches!(
            Some(ValueSource::EnvVariable),
            Some(ValueSource::CommandLine | ValueSource::EnvVariable)
        ));
        assert!(!matches!(
            Some(ValueSource::DefaultValue),
            Some(ValueSource::CommandLine | ValueSource::EnvVariable)
        ));
    }

    #[test]
    fn model_profiles_yaml_round_trip_and_unknown_field_rejection() {
        let yaml = r#"
models_dir: /mnt/fast_models
backend: cuda
temperature: 0.8
models:
  Qwen4-35B-A3B.nq4-32-q8-plenq4:
    draft_model: drafters/Qwen4-35B-A3B-DSpine2-b8.nq4-32.mcf
    draft_verify_rollback: replay
    cache_type: q8
    max_context: 16384
    temperature: 0.6
    top_k: 20
    top_p: 0.95
    min_p: 0.05
    repeat_penalty: 1.05
    seed: 42
    specache:
      top_k: 256
      hot_cache_slots: 2048
      bits: 1
  qwen4-plain:
    model: Qwen4-35B-A3B.nq4-32-q8-plenq4
    mtp: true
    mtp_steps: 3
    specache: true
"#;
        let parsed: Config = serde_yaml_ng::from_str(yaml).expect("parse models yaml");
        assert_eq!(parsed.models.len(), 2);
        let serialized = to_yaml(&parsed).expect("serialize");
        let reparsed: Config = serde_yaml_ng::from_str(&serialized).expect("reparse");
        assert_eq!(reparsed, parsed);

        // Typos inside models.<name> must be rejected loudly via deny_unknown_fields.
        let bad = "models:\n  m:\n    draf_model: foo.mcf\n";
        assert!(serde_yaml_ng::from_str::<Config>(bad).is_err());
    }

    #[test]
    fn model_profile_validation_catches_invalid_and_conflicting_fields() {
        let mut p = ModelProfile {
            mtp: Some(true),
            draft_model: Some("draft.mcf".into()),
            ..Default::default()
        };
        assert!(p.validate("m").unwrap_err().contains("cannot be combined"));

        p = ModelProfile {
            cache_type: Some("fp8".into()),
            ..Default::default()
        };
        assert!(p.validate("m").unwrap_err().contains("cache_type"));

        p = ModelProfile {
            draft_confidence: Some(1.5),
            ..Default::default()
        };
        assert!(p.validate("m").unwrap_err().contains("draft_confidence"));

        p = ModelProfile {
            top_p: Some(0.0),
            ..Default::default()
        };
        assert!(p.validate("m").unwrap_err().contains("top_p"));

        p = ModelProfile {
            specache: Some(SpecacheProfile::Options(SpecacheProfileOptions {
                bits: Some(4),
                ..Default::default()
            })),
            ..Default::default()
        };
        assert!(p.validate("m").unwrap_err().contains("bits"));
    }

    #[test]
    fn resolve_profile_path_checks_models_dir_then_config_dir_with_mcf_fallback() {
        let root = std::env::temp_dir().join(format!("mantle-cfg-path-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&root);
        let models_dir = root.join("models");
        let cfg_dir = root.join("cfg");
        std::fs::create_dir_all(models_dir.join("drafters")).expect("mkdir models");
        std::fs::create_dir_all(&cfg_dir).expect("mkdir cfg");
        std::fs::write(models_dir.join("drafters/d.mcf"), b"m").expect("write");
        std::fs::write(cfg_dir.join("local.mcf"), b"c").expect("write");

        assert_eq!(
            resolve_profile_path("drafters/d", Some(&models_dir), Some(&cfg_dir), true),
            models_dir.join("drafters/d.mcf")
        );
        assert_eq!(
            resolve_profile_path("local", Some(&models_dir), Some(&cfg_dir), true),
            cfg_dir.join("local.mcf")
        );
        std::fs::write(models_dir.join("drafters/nested.mcf"), b"n").expect("write");
        assert_eq!(
            resolve_profile_path("nested", Some(&models_dir), Some(&cfg_dir), true),
            models_dir.join("drafters/nested.mcf")
        );
        std::fs::remove_dir_all(&root).ok();
    }

    #[test]
    fn resolve_serve_load_opts_switches_speculative_modes_and_specache() {
        let base = crate::turn::ServeLoadOpts {
            backend: "cuda".into(),
            cache_type: "q8".into(),
            max_context: Some(2048),
            loops: Some(2),
            verify: "off".into(),
            verify_key: None,
            mtp: true,
            mtp_steps: Some(4),
            draft_verify_rollback: DraftVerifyRollbackArg::Auto,
            draft_codebook_placement: crate::DraftCodebookPlacementArg::Auto,
            draft_model: None,
            draft_tokens: 0,
            draft_confidence: 0.0,
            lookup: 0,
            lookup_index: None,
            prefix_cache_tokens: 1024,
            max_parked_sequences: 16,
            specache: Some(SpecacheCliOpts {
                top_k: 128,
                hot_cache_slots: 1024,
                bits: 2,
            }),
            sigma: crate::sigma::Request::default(),
        };
        let dir = Path::new("/models");
        // Setting draft_model clears inherited mtp/mtp_steps and respects specache overrides.
        let p_draft = ModelProfile {
            draft_model: Some("draft.mcf".into()),
            draft_verify_rollback: Some("snapshot".into()),
            cache_type: Some("f16".into()),
            specache: Some(SpecacheProfile::Enabled(false)),
            ..Default::default()
        };
        let resolved = resolve_serve_load_opts(&base, &p_draft, Some(dir), None).expect("resolve");
        assert_eq!(resolved.draft_model, Some(dir.join("draft.mcf")));
        assert!(!resolved.mtp);
        assert_eq!(resolved.mtp_steps, None);
        assert_eq!(
            resolved.draft_verify_rollback,
            DraftVerifyRollbackArg::Snapshot
        );
        assert_eq!(resolved.cache_type, "f16");
        assert_eq!(resolved.specache, None);

        // A profile f32 cache type also overrides the q8 default and normalises case.
        let p_f32 = ModelProfile {
            cache_type: Some("F32".into()),
            ..Default::default()
        };
        let resolved_f32 =
            resolve_serve_load_opts(&base, &p_f32, Some(dir), None).expect("resolve f32");
        assert_eq!(resolved_f32.cache_type, "f32");

        // Specache `true` activates default SpecacheCliOpts when base had None.
        let mut base_no_sc = base.clone();
        base_no_sc.specache = None;
        let p_sc = ModelProfile {
            specache: Some(SpecacheProfile::Enabled(true)),
            ..Default::default()
        };
        let resolved_sc =
            resolve_serve_load_opts(&base_no_sc, &p_sc, Some(dir), None).expect("resolve sc");
        assert_eq!(
            resolved_sc.specache,
            Some(SpecacheCliOpts {
                top_k: SpecacheCliOpts::DEFAULT_TOP_K,
                hot_cache_slots: SpecacheCliOpts::DEFAULT_HOT_CACHE_SLOTS,
                bits: SpecacheCliOpts::DEFAULT_BITS,
            })
        );
    }

    #[test]
    fn profile_cache_type_overrides_q8_default_unless_cli_sets_it() {
        use clap::{CommandFactory, FromArgMatches};

        let parse = |argv: &[&str]| {
            let mut full = vec!["mantle", "run", "--model", "m.mcf"];
            full.extend_from_slice(argv);
            let matches = crate::Cli::command()
                .try_get_matches_from(full)
                .expect("parse run");
            let run_matches = matches.subcommand_matches("run").expect("run matches");
            let args = match crate::Commands::from_arg_matches(&matches).expect("args") {
                crate::Commands::Run(args) => *args,
                other => panic!("expected run, got {other:?}"),
            };
            let set: Vec<String> = ["cache_type"]
                .into_iter()
                .filter(|id| was_set(run_matches, id))
                .map(str::to_string)
                .collect();
            (args, set)
        };

        for cache_type in ["f16", "f32"] {
            let (mut cli, set) = parse(&[]);
            assert_eq!(cli.cache_type, "q8");
            assert!(set.is_empty());
            let profile = ModelProfile {
                cache_type: Some(cache_type.into()),
                ..Default::default()
            };
            apply_model_profile_to_run(&mut cli, &profile, None, None, |id| {
                set.iter().any(|s| s == id)
            })
            .expect("apply profile");
            assert_eq!(cli.cache_type, cache_type);
        }

        let (mut cli, set) = parse(&["--cache-type", "f32"]);
        assert_eq!(cli.cache_type, "f32");
        assert!(set.iter().any(|s| s == "cache_type"));
        let profile = ModelProfile {
            cache_type: Some("f16".into()),
            ..Default::default()
        };
        apply_model_profile_to_run(&mut cli, &profile, None, None, |id| {
            set.iter().any(|s| s == id)
        })
        .expect("apply profile");
        assert_eq!(cli.cache_type, "f32");
    }

    #[test]
    fn find_model_profile_is_case_insensitive_and_strips_mcf() {
        let mut cfg = Config::default();
        cfg.models.insert(
            "Qwen4-35B-A3B.nq4-32".into(),
            ModelProfile {
                loops: Some(2),
                ..Default::default()
            },
        );
        assert!(cfg.find_model_profile("qwen4-35b-a3b.nq4-32.mcf").is_some());
        assert!(cfg.find_model_profile("QWEN4-35B-A3B.NQ4-32").is_some());
        assert!(cfg.find_model_profile("other").is_none());

        // Mixed-quant containers whose catalog::model_name differs from their
        // filename stem still match a profile keyed by filename stem.
        let dir = std::env::temp_dir().join(format!("mantle-cfg-stem-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).expect("mkdir");
        let mcf_path = dir.join("Inkling-2-Mini.nq4-32-q8-gptq.mcf");
        let mut writer =
            mcf::Writer::new(std::fs::File::create(&mcf_path).expect("create")).expect("writer");
        let model_info = mcf::encode_model_info(&mcf::ModelInfo {
            model_name: "Inkling-2-Mini".to_string(),
            ..mcf::ModelInfo::default()
        })
        .expect("model info");
        writer
            .write_section(mcf::SectionType::MODEL_INFO, 1, &model_info)
            .expect("write model info");
        let quant_info = mcf::encode_quant_info_section(&[mcf::QuantRecord {
            tensor_index: 0,
            method: mcf::DType::K4.0 as u8,
            domain: 0,
            block_size: mcf::QUANT_BLOCK_SIZE as u16,
            super_size: mcf::QUANT_SUPER_SIZE as u16,
            min_clip: 0.0,
            max_clip: 0.0,
        }])
        .expect("quant info");
        writer
            .write_section(mcf::SectionType::QUANT_INFO, 1, &quant_info)
            .expect("write quant info");
        writer.finalise().expect("finalise");

        cfg.models.insert(
            "Inkling-2-Mini.nq4-32-q8-gptq".into(),
            ModelProfile {
                draft_model: Some("Inkling-2-Mini-DFlash2.nq4-32.mcf".into()),
                ..Default::default()
            },
        );
        assert_eq!(crate::catalog::model_name(&mcf_path), "Inkling-2-Mini.k4");
        assert!(cfg.find_model_profile_for_path(&mcf_path).is_some());
        std::fs::remove_dir_all(&dir).ok();
    }
}
