//! `mantle compare` against the Go reference: identical stdout for the same
//! reference/candidate pair and text.
//!
//! The printed statistics are rounded to five decimals, which hides the last
//! bits where Go's pure-Go `math.Exp` and the platform libm disagree; the JSON
//! keeps all 17 digits and so is compared by value, not byte, by the tooling
//! that reads it (`CUTOVER.md` records this).
//!
//! Skips, with a named reason, when the Go binary (`MANTLE_GO_BIN`, default
//! `/work/apps/mantle-go/bin/mantle`) or the models are absent.

// Loads two models per side: `--features full-parity`.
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

const TEXT: &str =
    "The quick brown fox jumps over the lazy dog. Mantle executes models from containers.\n";

#[test]
fn compare_prints_what_go_prints() {
    let go = go_bin();
    if !go.exists() {
        eprintln!("skip: Go binary {} not present", go.display());
        return;
    }
    let (reference, candidate) = (
        model_dir().join("Qwen3-0.6B.mcf"),
        model_dir().join("Qwen3-0.6B.k4.mcf"),
    );
    for path in [&reference, &candidate] {
        if !path.exists() {
            eprintln!("skip: {} not present", path.display());
            return;
        }
    }
    let scratch = PathBuf::from(env!("CARGO_TARGET_TMPDIR")).join("compare_parity");
    std::fs::create_dir_all(&scratch).expect("scratch");
    let text = scratch.join("text.txt");
    std::fs::write(&text, TEXT).expect("text");

    let run = |bin: &PathBuf| -> String {
        let output = Command::new(bin)
            .arg("compare")
            .arg("--ref")
            .arg(&reference)
            .arg("--model")
            .arg(&candidate)
            .arg("--text-file")
            .arg(&text)
            .args(["--max-tokens", "16"])
            .output()
            .unwrap_or_else(|e| panic!("{}: {e}", bin.display()));
        assert!(
            output.status.success(),
            "{} failed: {}",
            bin.display(),
            String::from_utf8_lossy(&output.stderr)
        );
        String::from_utf8_lossy(&output.stdout).into_owned()
    };
    let want = run(&go);
    let got = run(&PathBuf::from(env!("CARGO_BIN_EXE_mantle")));
    assert_eq!(got, want);
    std::fs::remove_dir_all(&scratch).ok();
}
