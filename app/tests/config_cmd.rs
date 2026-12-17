//! `mantle config` end to end, and `run`'s models-directory precedence.
//!
//! No model is loaded: `run` resolves the models directory and fails on the
//! container it finds.

use std::path::{Path, PathBuf};
use std::process::Command;

/// An unset config: every key, `null` where unset.
const EMPTY: &str = "models_dir: ''\n\
                     default_model: null\n\
                     temperature: null\n\
                     top_k: null\n\
                     top_p: null\n\
                     min_p: null\n\
                     repeat_penalty: null\n\
                     max_context: null\n\
                     steps: null\n\
                     seed: null\n\
                     backend: ''\n";

/// The defaults `config init` writes. The model supplies the unset sampling
/// keys.
const INITIAL: &str = "models_dir: ~/models/mcf\n\
                       default_model: null\n\
                       temperature: null\n\
                       top_k: null\n\
                       top_p: null\n\
                       min_p: 0.05\n\
                       repeat_penalty: null\n\
                       max_context: null\n\
                       steps: -1\n\
                       seed: null\n\
                       backend: auto\n";

fn bin() -> PathBuf {
    PathBuf::from(env!("CARGO_BIN_EXE_mantle"))
}

/// A throwaway root holding an empty `XDG_CONFIG_HOME`.
fn scratch(name: &str) -> PathBuf {
    let root = std::env::temp_dir().join(format!("mantle-config-{name}-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&root);
    std::fs::create_dir_all(root.join("xdg")).expect("mkdir");
    root
}

fn run(xdg: &Path, args: &[&str], env: &[(&str, &str)]) -> (String, String, Option<i32>) {
    let mut command = Command::new(bin());
    // Scrub `MANTLE_*` variables (`just` loads `.env`), so each case sets
    // exactly the environment it tests.
    for (key, _) in std::env::vars() {
        if key.starts_with("MANTLE_") {
            command.env_remove(key);
        }
    }
    command.env("XDG_CONFIG_HOME", xdg).args(args);
    for (key, value) in env {
        command.env(key, value);
    }
    let output = command.output().expect("spawn mantle");
    (
        String::from_utf8_lossy(&output.stdout).into_owned(),
        String::from_utf8_lossy(&output.stderr).into_owned(),
        output.status.code(),
    )
}

fn config_file(xdg: &Path) -> PathBuf {
    xdg.join("mantle").join("config.yaml")
}

#[test]
fn path_prints_the_file_under_xdg() {
    let root = scratch("path");
    let xdg = root.join("xdg");
    let (out, err, code) = run(&xdg, &["config", "path"], &[]);
    assert_eq!(out, format!("{}\n", config_file(&xdg).display()));
    assert_eq!(err, "");
    assert_eq!(code, Some(0));
    std::fs::remove_dir_all(&root).ok();
}

#[test]
fn show_without_a_file_prints_the_built_in_defaults() {
    let root = scratch("show");
    let xdg = root.join("xdg");
    let (out, _, code) = run(&xdg, &["config", "show"], &[]);
    let want = format!(
        "Configuration Path: {}\n\
         (file does not exist, using built-in defaults)\n\
         \n\
         --- Current Config ---\n\
         {EMPTY}\n",
        config_file(&xdg).display()
    );
    assert_eq!(out, want);
    assert_eq!(code, Some(0));
    std::fs::remove_dir_all(&root).ok();
}

#[test]
fn init_writes_the_defaults_and_refuses_to_overwrite() {
    let root = scratch("init");
    let xdg = root.join("xdg");
    let path = config_file(&xdg);

    let (out, _, code) = run(&xdg, &["config", "init"], &[]);
    assert_eq!(
        out,
        format!("Default configuration created at: {}\n", path.display())
    );
    assert_eq!(code, Some(0));
    assert_eq!(
        std::fs::read_to_string(&path).expect("read config"),
        INITIAL
    );

    let (out, err, code) = run(&xdg, &["config", "init"], &[]);
    assert_eq!(out, "");
    assert_eq!(
        err,
        format!("config: file already exists at {}\n", path.display())
    );
    assert_eq!(code, Some(1));

    let (out, _, code) = run(&xdg, &["config", "show"], &[]);
    assert_eq!(
        out,
        format!(
            "Configuration Path: {}\n\n--- Current Config ---\n{INITIAL}\n",
            path.display()
        )
    );
    assert_eq!(code, Some(0));
    std::fs::remove_dir_all(&root).ok();
}

/// A bare `--model` name resolves against the models directory: the flag beats
/// `MANTLE_MODELS_DIR`, which beats the config file. The container is corrupt,
/// so "corrupt MCF file" means it was found and "no model matches" means an empty
/// directory won.
#[test]
fn models_dir_prefers_the_flag_then_the_environment_then_the_config() {
    let root = scratch("models-dir");
    let xdg = root.join("xdg");
    let with_model = root.join("with-model");
    let empty = root.join("empty");
    std::fs::create_dir_all(&with_model).expect("mkdir");
    std::fs::create_dir_all(&empty).expect("mkdir");
    std::fs::write(with_model.join("fake.mcf"), "not an mcf").expect("write");
    std::fs::create_dir_all(xdg.join("mantle")).expect("mkdir");
    std::fs::write(
        config_file(&xdg),
        format!("models_dir: {}\n", with_model.display()),
    )
    .expect("write config");

    let argv = ["run", "--model", "fake.mcf", "--prompt", "hi"];
    let empty = empty.to_str().expect("utf8");
    let with_model = with_model.to_str().expect("utf8");

    let (_, err, _) = run(&xdg, &argv, &[]);
    assert!(err.contains("corrupt MCF file"), "config alone: {err}");

    let (_, err, _) = run(&xdg, &argv, &[("MANTLE_MODELS_DIR", empty)]);
    assert!(
        err.contains("no model matches fake.mcf"),
        "environment over config: {err}"
    );

    let mut with_flag = argv.to_vec();
    with_flag.extend_from_slice(&["--models-path", empty]);
    let (_, err, _) = run(&xdg, &with_flag, &[("MANTLE_MODELS_DIR", with_model)]);
    assert!(
        err.contains("no model matches fake.mcf"),
        "flag over environment: {err}"
    );

    std::fs::remove_dir_all(&root).ok();
}

#[test]
fn unrecognized_subcommands_use_clap_errors() {
    let root = scratch("unknown-subcmd");
    let xdg = root.join("xdg");
    let models = root.join("models");
    std::fs::create_dir_all(&models).expect("mkdir models");
    std::fs::write(models.join("qwen.mcf"), b"").expect("write qwen");
    std::fs::write(models.join("set.mcf"), b"").expect("write set");
    let models = models.to_str().expect("utf8");

    for args in [&["update"][..], &["qwen"][..], &["config", "set"][..]] {
        let (_, err, code) = run(&xdg, args, &[("MANTLE_MODELS_DIR", models)]);
        assert_eq!(code, Some(2), "{args:?}: {err}");
        assert!(
            err.contains("unrecognized subcommand"),
            "{args:?} should use clap error: {err}"
        );
        assert!(
            !err.contains("is a model"),
            "{args:?} must not guess model names: {err}"
        );
    }

    std::fs::remove_dir_all(&root).ok();
}
