//! `show` and `list-models` against the Go reference: identical output for the
//! same containers. `version` is excluded because the two crates carry their
//! own version numbers until the cutover.
//!
//! Skips, with a named reason, when the Go binary (`MANTLE_GO_BIN`, default
//! `/work/apps/mantle-go/bin/mantle`) or the models are absent.

// Runs the Go reference binary: `--features full-parity`.
#![cfg(feature = "full-parity")]

use std::path::PathBuf;
use std::process::Command;

fn go_bin() -> PathBuf {
    std::env::var_os("MANTLE_GO_BIN")
        .map(PathBuf::from)
        .unwrap_or_else(|| PathBuf::from("/work/apps/mantle-go/bin/mantle"))
}

fn model_dir() -> PathBuf {
    std::env::var_os("MANTLE_MCF_DIR")
        .map(PathBuf::from)
        .unwrap_or_else(|| PathBuf::from("/work/models/mcf"))
}

fn run(bin: &PathBuf, args: &[&str], env: &[(&str, &str)]) -> String {
    let mut command = Command::new(bin);
    command.args(args);
    for (key, value) in env {
        command.env(key, value);
    }
    let output = command
        .output()
        .unwrap_or_else(|e| panic!("{}: {e}", bin.display()));
    assert!(
        output.status.success(),
        "{} {:?} failed: {}",
        bin.display(),
        args,
        String::from_utf8_lossy(&output.stderr)
    );
    String::from_utf8_lossy(&output.stdout).into_owned()
}

#[test]
fn show_matches_go() {
    let go = go_bin();
    if !go.exists() {
        eprintln!("skip: Go binary {} not present", go.display());
        return;
    }
    let rust = PathBuf::from(env!("CARGO_BIN_EXE_mantle"));
    let mut checked = 0;
    for name in [
        "LFM3-1.7B.q8.mcf",
        "Qwen3-0.6B.k4.mcf",
        "gemma-3-270m-it.mcf",
    ] {
        let path = model_dir().join(name);
        if !path.exists() {
            eprintln!("skip: {} not present", path.display());
            continue;
        }
        let path = path.to_string_lossy().into_owned();
        let args = ["show", "--model", path.as_str()];
        assert_eq!(run(&rust, &args, &[]), run(&go, &args, &[]), "{name}");
        checked += 1;
    }
    if checked == 0 {
        println!("no model present; skipping");
    }
}

#[test]
fn list_models_matches_go() {
    let go = go_bin();
    if !go.exists() {
        eprintln!("skip: Go binary {} not present", go.display());
        return;
    }
    let dir = model_dir();
    if !dir.is_dir() {
        eprintln!("skip: {} not present", dir.display());
        return;
    }
    let dir = dir.to_string_lossy().into_owned();
    let env = [("MANTLE_MODELS_DIR", dir.as_str())];
    let rust = PathBuf::from(env!("CARGO_BIN_EXE_mantle"));
    assert_eq!(
        run(&rust, &["list-models"], &env),
        run(&go, &["list-models"], &env)
    );
    // The aliases resolve to the same command.
    assert_eq!(run(&rust, &["ls"], &env), run(&go, &["ls"], &env));
}
