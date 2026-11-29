//! Runs `mantle inspect` from the Rust app and the frozen Go binary over many
//! flag combinations and requires byte-identical stdout, stderr and exit code.
//!
//! Skips, with a named reason, when the Go binary (`MANTLE_GO_BIN`, default
//! `/work/apps/mantle-go/bin/mantle`) or a model in `MANTLE_MCF_DIR` (default
//! `/work/models/mcf`) is absent.

// Model-loading parity: seconds to minutes per model and gigabytes of RSS.
// Run with `--features full-parity`.
#![cfg(feature = "full-parity")]

use std::path::PathBuf;
use std::process::{Command, Output};

const MODELS: [&str; 4] = [
    "MiniCPM5-2B.k4m.mcf",
    "Qwen3-0.6B.mcf",
    "LFM3-1.7B.q8.mcf",
    "gemma-3-270m-it.mcf",
];

const BOOL_FLAGS: [&str; 15] = [
    "--all",
    "--sections",
    "--tensors",
    "--quant",
    "--tokenizer",
    "--chat-template",
    "--vocab",
    "--tokenizer-json",
    "--tokenizer-config",
    "--hf-config",
    "--generation-config",
    "--vocab-json",
    "--merges",
    "--modelinfo",
    "--tensor-data",
];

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

fn run(bin: &std::path::Path, args: &[String]) -> Output {
    Command::new(bin)
        .arg("inspect")
        .args(args)
        .output()
        .unwrap_or_else(|err| panic!("spawn {}: {err}", bin.display()))
}

fn strs(items: &[&str]) -> Vec<String> {
    items.iter().map(|s| (*s).to_owned()).collect()
}

/// Byte offset and a short window around the first difference.
fn first_diff(a: &[u8], b: &[u8]) -> String {
    let at = a
        .iter()
        .zip(b)
        .position(|(x, y)| x != y)
        .unwrap_or(a.len().min(b.len()));
    let window = |s: &[u8]| {
        let lo = at.saturating_sub(40);
        let hi = (at + 80).min(s.len());
        String::from_utf8_lossy(&s[lo..hi]).into_owned()
    };
    format!(
        "offset {at} (len rust={} go={})\n  rust: {:?}\n  go:   {:?}",
        a.len(),
        b.len(),
        window(a),
        window(b)
    )
}

#[test]
fn inspect_matches_go() {
    let go = go_bin();
    if !go.exists() {
        eprintln!(
            "SKIP inspect_parity: Go binary not found at {}",
            go.display()
        );
        return;
    }
    let rust = PathBuf::from(env!("CARGO_BIN_EXE_mantle"));
    let (mut same, mut diff) = (0usize, 0usize);

    for name in MODELS {
        let model = model_dir().join(name);
        if !model.exists() {
            eprintln!(
                "SKIP inspect_parity {name}: model not found at {}",
                model.display()
            );
            continue;
        }
        let model_arg = model.to_string_lossy().into_owned();
        let base = |extra: &[String]| {
            let mut v = vec!["-m".to_owned(), model_arg.clone()];
            v.extend(extra.iter().cloned());
            v
        };

        // First tensor name, read from the Rust listing, for --dump-tensor.
        let first = run(&rust, &base(&strs(&["--tensors", "--tensors-limit", "3"])));
        let listing = String::from_utf8_lossy(&first.stdout).into_owned();
        let tensor_names: Vec<String> = listing
            .lines()
            .filter_map(|l| l.split_once("  dtype=").map(|(n, _)| n.to_owned()))
            .collect();

        let mut cases: Vec<Vec<String>> = vec![Vec::new()];
        for f in BOOL_FLAGS {
            cases.push(strs(&[f]));
        }
        for (i, a) in BOOL_FLAGS.iter().enumerate() {
            for b in &BOOL_FLAGS[i + 1..] {
                cases.push(strs(&[a, b]));
            }
        }
        for limit in ["0", "1", "7", "-3"] {
            cases.push(strs(&["--tensors", "--quant", "--tensors-limit", limit]));
            cases.push(strs(&["--vocab", "--vocab-limit", limit]));
        }
        cases.push(strs(&[
            "--all",
            "--tensors-limit",
            "5",
            "--vocab-limit",
            "5",
        ]));
        cases.push(strs(&[
            "--all",
            "--tensors-limit",
            "50",
            "--vocab-limit",
            "50",
        ]));
        for filter in ["norm", "layers.0.", "nonexistent-xyz", "weight"] {
            cases.push(strs(&["--tensors", "--quant", "--tensor-filter", filter]));
            cases.push(strs(&[
                "--tensors",
                "--tensor-filter",
                filter,
                "--tensors-limit",
                "2",
            ]));
        }
        for t in &tensor_names {
            cases.push(vec!["--dump-tensor".into(), t.clone()]);
            cases.push(vec![
                "--tensors".into(),
                "--sections".into(),
                "--dump-tensor".into(),
                t.clone(),
            ]);
        }
        cases.push(strs(&["--dump-tensor", "no.such.tensor"]));
        cases.push(strs(&[
            "--tokenizer",
            "--chat-template",
            "--vocab",
            "--vocab-limit",
            "3",
        ]));

        for args in cases {
            let args = base(&args);
            let r = run(&rust, &args);
            let g = run(&go, &args);
            let label = format!("{name} {}", args[2..].join(" "));
            if r.stdout == g.stdout && r.stderr == g.stderr && r.status.code() == g.status.code() {
                same += 1;
                println!("SAME {label}");
            } else {
                diff += 1;
                println!("DIFF {label}");
                if r.stdout != g.stdout {
                    println!("  stdout {}", first_diff(&r.stdout, &g.stdout));
                }
                if r.stderr != g.stderr {
                    println!(
                        "  stderr rust={:?} go={:?}",
                        String::from_utf8_lossy(&r.stderr),
                        String::from_utf8_lossy(&g.stderr)
                    );
                }
                if r.status.code() != g.status.code() {
                    println!("  exit rust={:?} go={:?}", r.status.code(), g.status.code());
                }
            }
        }

        // Error paths: stdout and exit code must match; stderr too.
        let missing = model_dir().join("does-not-exist.mcf");
        let not_mcf = model_dir().join("parity");
        for bad in [
            missing.to_string_lossy().into_owned(),
            not_mcf.to_string_lossy().into_owned(),
        ] {
            let args = vec!["-m".to_owned(), bad.clone()];
            let (r, g) = (run(&rust, &args), run(&go, &args));
            if r.stdout == g.stdout && r.stderr == g.stderr && r.status.code() == g.status.code() {
                same += 1;
                println!("SAME error-path {bad}");
            } else {
                diff += 1;
                println!(
                    "DIFF error-path {bad}\n  rust={:?} {:?}\n  go={:?} {:?}",
                    String::from_utf8_lossy(&r.stderr),
                    r.status.code(),
                    String::from_utf8_lossy(&g.stderr),
                    g.status.code()
                );
            }
        }
    }

    println!("inspect parity: SAME={same} DIFF={diff}");
    assert_eq!(diff, 0, "{diff} inspect outputs differ from Go");
}
