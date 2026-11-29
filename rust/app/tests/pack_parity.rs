//! `mantle pack` against the Go reference: the same checkpoint and flags must
//! produce byte-identical containers.
//!
//! Covers a plain bf16 checkpoint with a `chat_template.jinja` (re-encoded
//! tokenizer config), a compressed-tensors pack-quantized checkpoint (gq*
//! import and the QuantInfo section), an f16 cast, and dedup off with padding
//! disabled. The larger corpus (sharded, audio tokenizer, processor config,
//! bf16 cast) was compared once by hand; see `CUTOVER.md`.
//!
//! Skips, with a named reason, when the Go binary (`MANTLE_GO_BIN`, default
//! `/work/apps/mantle-go/bin/mantle`) or a checkpoint under `MANTLE_HF_DIR`
//! (default `/work/models/hf_repos`) is absent.

// Runs two packers over ~1 GB of checkpoints: `--features full-parity`.
#![cfg(feature = "full-parity")]

use std::path::{Path, PathBuf};
use std::process::Command;

fn go_bin() -> PathBuf {
    std::env::var_os("MANTLE_GO_BIN")
        .map(PathBuf::from)
        .unwrap_or_else(|| PathBuf::from("/work/apps/mantle-go/bin/mantle"))
}

fn hf_dir() -> PathBuf {
    std::env::var_os("MANTLE_HF_DIR")
        .map(PathBuf::from)
        .unwrap_or_else(|| PathBuf::from("/work/models/hf_repos"))
}

fn pack(bin: &Path, input: &Path, output: &Path, flags: &[&str]) {
    let status = Command::new(bin)
        .arg("pack")
        .arg("--input")
        .arg(input)
        .arg("--output")
        .arg(output)
        .args(flags)
        .output()
        .unwrap_or_else(|e| panic!("{}: {e}", bin.display()));
    assert!(
        status.status.success(),
        "{} pack {} failed: {}",
        bin.display(),
        input.display(),
        String::from_utf8_lossy(&status.stderr)
    );
}

#[test]
fn pack_is_byte_identical_to_go() {
    let go = go_bin();
    if !go.exists() {
        eprintln!("skip: Go binary {} not present", go.display());
        return;
    }
    let rust = PathBuf::from(env!("CARGO_BIN_EXE_mantle"));
    let scratch = PathBuf::from(env!("CARGO_TARGET_TMPDIR")).join("pack_parity");
    std::fs::create_dir_all(&scratch).expect("scratch dir");
    let cases: &[(&str, &[&str])] = &[
        ("gemma-3-270m-it", &[]),
        ("nm-testing--Qwen3-0.6B-W4A16-G128", &[]),
        ("gemma-3-270m-it", &["--cast", "f16"]),
        ("gemma-3-270m-it", &["--dedup=false", "--tensor-align", "1"]),
    ];
    let mut checked = 0;
    for (name, flags) in cases {
        let input = hf_dir().join(name);
        if !input.exists() {
            eprintln!("skip: {} not present", input.display());
            continue;
        }
        let want = scratch.join("go.mcf");
        let got = scratch.join("rust.mcf");
        pack(&go, &input, &want, flags);
        pack(&rust, &input, &got, flags);
        let (a, b) = (
            std::fs::read(&want).expect("go"),
            std::fs::read(&got).expect("rust"),
        );
        let first = a.iter().zip(&b).position(|(x, y)| x != y);
        assert!(
            a.len() == b.len() && first.is_none(),
            "{name} {flags:?}: {} vs {} bytes, first difference at {first:?}",
            a.len(),
            b.len()
        );
        checked += 1;
    }
    std::fs::remove_dir_all(&scratch).ok();
    if checked == 0 {
        println!("no checkpoint present; skipping");
    }
}
