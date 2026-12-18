//! Positional arguments fill whichever slots their flags left empty, in order.
//!
//! Clap binds positionals by index, so before `Positionals` the documented
//! `compare --ref A --text-file B C` read `C` as the reference and failed with
//! "the argument '--ref' cannot be used with '[REF]'". Each case here fails on
//! a missing file whose path shows which slot the positional landed in.

use std::path::{Path, PathBuf};
use std::process::Command;

fn bin() -> PathBuf {
    PathBuf::from(env!("CARGO_BIN_EXE_mantle"))
}

/// Runs `mantle` with no ambient `MANTLE_*` or user config, returning stderr.
fn stderr(args: &[&str]) -> String {
    let home = std::env::temp_dir().join(format!("mantle-positionals-{}", std::process::id()));
    std::fs::create_dir_all(&home).expect("home");
    let output = Command::new(bin())
        .args(args)
        .env_clear()
        .env("HOME", &home)
        .env("XDG_CONFIG_HOME", home.join("config"))
        .output()
        .expect("run mantle");
    assert!(!output.status.success(), "{args:?} succeeded");
    let text = String::from_utf8_lossy(&output.stderr).into_owned();
    assert!(!text.contains("cannot be used with"), "{args:?}: {text}");
    text
}

fn text_file() -> PathBuf {
    let path = std::env::temp_dir().join(format!("mantle-positionals-{}.txt", std::process::id()));
    std::fs::write(&path, "two tokens or more of sample text").expect("text file");
    path
}

fn s(path: &Path) -> &str {
    path.to_str().expect("utf-8 path")
}

fn assert_missing(out: &str, path: &str) {
    // File-not-found text varies by OS and locale.
    let error = std::fs::metadata(path).unwrap_err();
    assert_eq!(error.kind(), std::io::ErrorKind::NotFound);
    assert!(out.contains(&format!("{path}: {error}")), "{out}");
}

#[test]
fn compare_takes_a_trailing_model_after_flags() {
    let text = text_file();
    let out = stderr(&[
        "compare",
        "--ref",
        "/nonexistent/ref.mcf",
        "--text-file",
        s(&text),
        "/nonexistent/model.mcf",
    ]);
    // Past argument handling: the reference is the flag's, and it is what
    // fails to load.
    assert_missing(&out, "/nonexistent/ref.mcf");

    // With the model slot left empty, the positional goes to the text file.
    let out = stderr(&["compare", "--ref", "/nonexistent/ref.mcf", s(&text)]);
    assert!(out.contains("compare: missing MODEL (or --model)"), "{out}");
}

#[test]
fn probe_fills_the_first_empty_slot_and_refuses_a_leftover() {
    let text = text_file();
    let out = stderr(&[
        "probe",
        "--text-file",
        s(&text),
        "--out",
        "/nonexistent/probe.json",
        "/nonexistent/model.mcf",
    ]);
    assert_missing(&out, "/nonexistent/model.mcf");

    let out = stderr(&[
        "probe",
        "-m",
        "/nonexistent/model.mcf",
        "--text-file",
        s(&text),
        "--out",
        "/nonexistent/probe.json",
        "extra",
    ]);
    assert!(
        out.contains("probe: unexpected argument \"extra\""),
        "{out}"
    );

    let out = stderr(&[
        "probe",
        "--model",
        "/nonexistent/model.mcf",
        "--out",
        "/nonexistent/probe.json",
        s(&text),
    ]);
    assert_missing(&out, "/nonexistent/model.mcf");
}

#[test]
fn quantize_takes_its_input_after_an_output_flag() {
    let out = stderr(&[
        "quantize",
        "--output",
        "/nonexistent/out.mcf",
        "/nonexistent/in.mcf",
    ]);
    assert_missing(&out, "/nonexistent/in.mcf");
}

/// What clap used to refuse is refused at run time: a slot neither form fills,
/// or a positional left over after the flags took its slot.
#[test]
fn missing_and_leftover_arguments_are_refused() {
    let cases: &[(&[&str], &str)] = &[
        (&["quantize"], "quantize: missing INPUT (or --input)"),
        (&["pack"], "pack: missing INPUT (or --input)"),
        (
            &["probe", "m.mcf", "t.txt"],
            "probe: missing OUT (or --out)",
        ),
        (
            &["allocate", "--budget-bytes", "1", "p.json"],
            "allocate: missing OUT (or --out)",
        ),
        (
            &["probe", "m.mcf", "t.txt", "o.json", "--out", "o.json"],
            "probe: unexpected argument \"o.json\"",
        ),
        (
            &["quantize", "a.mcf", "b.mcf", "--output", "c.mcf"],
            "quantize: unexpected argument \"b.mcf\"",
        ),
    ];
    for (argv, want) in cases {
        let out = stderr(argv);
        assert!(out.contains(want), "{argv:?}: {out}");
    }
}
