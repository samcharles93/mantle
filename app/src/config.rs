//! `mantle config` and the config file `run` reads.
//!
//! The file is `$XDG_CONFIG_HOME/mantle/config.yaml`, else
//! `$HOME/.config/mantle/config.yaml`. Saving writes every key, with unset
//! values as `null`. A missing or invalid file loads as the empty config.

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

impl Config {
    /// What `config init` writes. Unset keys print as `null`. The sampling
    /// keys other than `min_p` stay unset so each model's
    /// `generation_config` still applies.
    fn init_defaults() -> Self {
        Self {
            models_dir: "~/models/mcf".to_string(),
            min_p: Some(0.05),
            max_context: Some(4096),
            steps: Some(-1),
            backend: "auto".to_string(),
            ..Self::default()
        }
    }
}

fn non_empty_env(name: &str) -> Option<String> {
    std::env::var(name).ok().filter(|value| !value.is_empty())
}

/// `$XDG_CONFIG_HOME` if it is absolute, else `$HOME/.config`.
fn user_config_dir(xdg: Option<&str>, home: Option<&str>) -> Option<PathBuf> {
    if let Some(dir) = xdg {
        return Path::new(dir).is_absolute().then(|| PathBuf::from(dir));
    }
    home.map(|home| Path::new(home).join(".config"))
}

/// The config file path, or `None` when no config directory resolves.
pub fn config_path() -> Option<PathBuf> {
    let xdg = non_empty_env("XDG_CONFIG_HOME");
    let home = non_empty_env("HOME");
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
}

/// `mantle config init|show|path`.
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
            // A blank line before the header and after the document; `data`
            // already ends in a newline.
            println!("\n--- Current Config ---");
            println!("{data}");
        }
        ConfigCommands::Path => println!("{}", path_display(config_path().as_deref())),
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
        cli.max_context = value;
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
        assert_eq!(
            user_config_dir(Some("/xdg"), Some("/home/sam")),
            Some(PathBuf::from("/xdg"))
        );
        assert_eq!(
            user_config_dir(None, Some("/home/sam")),
            Some(PathBuf::from("/home/sam/.config"))
        );
        assert_eq!(user_config_dir(Some("relative"), Some("/home/sam")), None);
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
