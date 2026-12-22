//! `mantle config` and the config file `run` reads.

use std::path::{Path, PathBuf};

use clap::parser::ValueSource;
use clap::{ArgMatches, Args, Subcommand};
use serde::{Deserialize, Serialize};

use crate::RunArgs;
use crate::inspect::Exit;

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
}
