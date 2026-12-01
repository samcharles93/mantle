//! `mantle config` and the config-file defaults `run` reads, ported from Go's
//! `cmd/mantle/config.go` and `config_cmd.go`.
//!
//! The file is `$XDG_CONFIG_HOME/mantle/config.yaml`, falling back to
//! `$HOME/.config/mantle/config.yaml`. Every key is written on save, in the
//! order Go's struct declares them, and every optional value is an `Option`,
//! so an absent key prints as `null`. A missing, unreadable or malformed file
//! loads as the zero config rather than an error, as in Go.

use std::path::{Path, PathBuf};

use clap::parser::ValueSource;
use clap::{ArgMatches, Args, Subcommand};
use serde::{Deserialize, Serialize};

use crate::RunArgs;
use crate::inspect::Exit;

/// The keys of `config.yaml`. Field order is the print order and the spelling
/// is Go's YAML tag.
#[derive(Debug, Default, Serialize, Deserialize)]
#[serde(default)]
pub struct Config {
    pub models_dir: String,
    pub temperature: Option<f64>,
    pub top_k: Option<i64>,
    pub top_p: Option<f64>,
    pub min_p: Option<f64>,
    pub repeat_penalty: Option<f64>,
    pub max_context: Option<i64>,
    pub steps: Option<i64>,
    pub seed: Option<i64>,
    pub backend: String,
    pub stream_mode: String,
    pub log_level: String,
    pub log_format: String,
    pub server_address: String,
    pub tooldefs_dir: String,
    pub system_prompt_template: String,
}

impl Config {
    /// What `config init` writes: Go's defaults, with `seed` left unset so it
    /// prints as `null`.
    fn init_defaults() -> Self {
        Self {
            models_dir: "~/models/mcf".to_string(),
            temperature: Some(0.8),
            top_k: Some(40),
            top_p: Some(0.95),
            min_p: Some(0.05),
            repeat_penalty: Some(1.1),
            max_context: Some(4096),
            steps: Some(-1),
            seed: None,
            backend: "auto".to_string(),
            stream_mode: "smooth".to_string(),
            log_level: "info".to_string(),
            log_format: "pretty".to_string(),
            server_address: "127.0.0.1:8080".to_string(),
            tooldefs_dir: String::new(),
            system_prompt_template: String::new(),
        }
    }
}

fn non_empty_env(name: &str) -> Option<String> {
    std::env::var(name).ok().filter(|value| !value.is_empty())
}

/// `os.UserConfigDir` for the two unix variables Go reads: `XDG_CONFIG_HOME`
/// if it is absolute, else `$HOME/.config`. `None` is Go's error, which callers
/// print as an empty path.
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

/// Go's `LoadConfig`: the file's values, or the zero config when it is absent
/// or does not parse.
pub fn load_config() -> Config {
    let Some(path) = config_path() else {
        return Config::default();
    };
    let Ok(data) = std::fs::read(path) else {
        return Config::default();
    };
    serde_yaml_ng::from_slice(&data).unwrap_or_default()
}

const FLOAT_KEYS: [&str; 4] = ["temperature", "top_p", "min_p", "repeat_penalty"];

/// The document as Go's `yaml.Marshal` writes it.
///
/// serde_yaml_ng's scalar style differs in two ways this document can reach:
/// it single-quotes where yaml.v3 double-quotes, and it keeps the fraction on
/// an integral float (yaml.v3 prints `1`, not `1.0`).
///
/// shortcut: a float large or small enough for exponent notation keeps serde's
/// spelling rather than yaml.v3's `1e+21`; config floats are all small
/// probabilities and penalties. Upgrade if a config key takes an unbounded
/// float.
fn go_yaml(cfg: &Config) -> Result<String, String> {
    let yaml = serde_yaml_ng::to_string(cfg).map_err(|err| err.to_string())?;
    let mut out = String::with_capacity(yaml.len());
    for line in yaml.split_inclusive('\n') {
        let (text, newline) = match line.strip_suffix('\n') {
            Some(text) => (text, "\n"),
            None => (line, ""),
        };
        let Some((key, value)) = text.split_once(": ") else {
            out.push_str(line);
            continue;
        };
        let value = if FLOAT_KEYS.contains(&key) {
            match value.parse::<f64>() {
                Ok(number) if number.fract() == 0.0 => format!("{number:.0}"),
                _ => value.to_string(),
            }
        } else {
            value.to_string()
        };
        let value = match value.strip_prefix('\'').and_then(|v| v.strip_suffix('\'')) {
            Some(inner) => format!(
                "\"{}\"",
                inner
                    .replace("''", "'")
                    .replace('\\', "\\\\")
                    .replace('"', "\\\"")
            ),
            None => value,
        };
        out.push_str(key);
        out.push_str(": ");
        out.push_str(&value);
        out.push_str(newline);
    }
    Ok(out)
}

/// Go's `SaveConfig`, whose error text for a config directory that cannot be
/// resolved is `file does not exist` (`os.ErrNotExist`).
fn save_config(cfg: &Config) -> Result<(), String> {
    let path = config_path().ok_or("file does not exist")?;
    if let Some(dir) = path.parent() {
        std::fs::create_dir_all(dir).map_err(|err| err.to_string())?;
    }
    let data = go_yaml(cfg)?;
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
    /// Initialize a default config file in ~/.config/mantle/config.yaml
    Init,
    /// Show the currently active configuration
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
            let data = go_yaml(&load_config())
                .map_err(|err| Exit(format!("config: failed to marshal: {err}")))?;
            // Go prints a blank line before the header and one more after the
            // document, because `data` already ends in a newline.
            println!("\n--- Current Config ---");
            println!("{data}");
        }
        ConfigCommands::Path => println!("{}", path_display(config_path().as_deref())),
    }
    Ok(())
}

/// Go's `cli.Command.IsSet`: true when the argument was given on the command
/// line or by its environment variable, false when it holds only its default.
pub fn was_set(matches: &ArgMatches, id: &str) -> bool {
    matches!(
        matches.value_source(id),
        Some(ValueSource::CommandLine | ValueSource::EnvVariable)
    )
}

/// Go's `applyRunConfig`: config values fill in where the flag was not set.
///
/// `temperature`, `top_k`, `top_p` and `repeat_penalty` are deliberately left
/// out: Go assigns them here and then `inference.ResolveRequest` overwrites
/// them from the model's `generation_config`, so the file's values never reach
/// the sampler (see `NOTES.md`). `stream_mode` has no counterpart here because
/// `run` streams unconditionally; the remaining keys are inert until `serve`
/// is ported.
pub fn apply_run_config(cli: &mut RunArgs, cfg: &Config, is_set: impl Fn(&str) -> bool) {
    if !cfg.models_dir.is_empty() && !is_set("models_path") {
        cli.models_path = Some(cfg.models_dir.clone());
    }
    if !cfg.backend.is_empty() && !is_set("backend") {
        cli.backend = cfg.backend.clone();
    }
    // Go carries the context length as an int64; a negative value has no usize
    // equivalent and is ignored here.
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
    if let Some(value) = cfg.seed
        && !is_set("seed")
    {
        cli.seed = value;
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Byte-identical to Go's `yaml.Marshal` of the same struct, which is what
    /// `mantle config init` writes.
    #[test]
    fn init_defaults_serialize_like_go() {
        let want = "models_dir: ~/models/mcf\n\
                    temperature: 0.8\n\
                    top_k: 40\n\
                    top_p: 0.95\n\
                    min_p: 0.05\n\
                    repeat_penalty: 1.1\n\
                    max_context: 4096\n\
                    steps: -1\n\
                    seed: null\n\
                    backend: auto\n\
                    stream_mode: smooth\n\
                    log_level: info\n\
                    log_format: pretty\n\
                    server_address: 127.0.0.1:8080\n\
                    tooldefs_dir: \"\"\n\
                    system_prompt_template: \"\"\n";
        assert_eq!(go_yaml(&Config::init_defaults()).unwrap(), want);
    }

    #[test]
    fn zero_config_serializes_like_go() {
        let want = "models_dir: \"\"\n\
                    temperature: null\n\
                    top_k: null\n\
                    top_p: null\n\
                    min_p: null\n\
                    repeat_penalty: null\n\
                    max_context: null\n\
                    steps: null\n\
                    seed: null\n\
                    backend: \"\"\n\
                    stream_mode: \"\"\n\
                    log_level: \"\"\n\
                    log_format: \"\"\n\
                    server_address: \"\"\n\
                    tooldefs_dir: \"\"\n\
                    system_prompt_template: \"\"\n";
        assert_eq!(go_yaml(&Config::default()).unwrap(), want);
    }

    /// An integral float and a scalar that needs quoting, as a hand-written
    /// file can carry both.
    #[test]
    fn hand_written_values_serialize_like_go() {
        let cfg = Config {
            models_dir: "/a b/c".to_string(),
            temperature: Some(1.0),
            top_k: Some(-4),
            backend: "true".to_string(),
            ..Config::default()
        };
        let want = "models_dir: /a b/c\n\
                    temperature: 1\n\
                    top_k: -4\n\
                    top_p: null\n\
                    min_p: null\n\
                    repeat_penalty: null\n\
                    max_context: null\n\
                    steps: null\n\
                    seed: null\n\
                    backend: \"true\"\n\
                    stream_mode: \"\"\n\
                    log_level: \"\"\n\
                    log_format: \"\"\n\
                    server_address: \"\"\n\
                    tooldefs_dir: \"\"\n\
                    system_prompt_template: \"\"\n";
        assert_eq!(go_yaml(&cfg).unwrap(), want);
    }

    #[test]
    fn config_values_parse_and_round_trip() {
        let parsed: Config =
            serde_yaml_ng::from_slice(b"temperature: 0.3\nseed: 7\nextra: 1\n").expect("parse");
        assert_eq!(parsed.temperature, Some(0.3));
        assert_eq!(parsed.seed, Some(7));
        assert_eq!(parsed.models_dir, "");
        assert!(serde_yaml_ng::from_slice::<Config>(b"temperature: [").is_err());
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
