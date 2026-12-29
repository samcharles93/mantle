//! `mantle benchmark` end to end on one small model: the header, one warmup
//! and one measured run, then the table and its average. Skips, with a named
//! reason, when the model is absent.

#[cfg(feature = "full-parity")]
use mantle_testkit::model_dir;
use std::process::Command;

#[cfg(feature = "full-parity")]
#[test]
fn benchmark_reports_one_run() {
    let model = model_dir().join("Qwen3-0.6B.k4.mcf");
    if !model.exists() {
        mantle_testkit::skip!("skip: {} not present", model.display());
        return;
    }
    let output = Command::new(env!("CARGO_BIN_EXE_mantle"))
        .args(["benchmark", "--backend", "cpu", "--max-context", "256"])
        .arg("--model")
        .arg(&model)
        .args([
            "--warmup", "1", "--runs", "1", "--steps", "4", "-p", "Hello",
        ])
        .output()
        .expect("run benchmark");
    let stdout = String::from_utf8_lossy(&output.stdout);
    assert!(
        output.status.success(),
        "benchmark failed: {}",
        String::from_utf8_lossy(&output.stderr)
    );
    for line in [
        "=== Mantle Benchmark ===",
        "Backend:  cpu",
        "Steps:    4 tokens",
        "Warmup:   1 runs",
        "Runs:     1",
        "=== Results ===",
        "Tokens",
        "Avg",
    ] {
        assert!(stdout.contains(line), "missing {line:?} in:\n{stdout}");
    }
    // Exactly one measured row: a "1" row with the 4-token column.
    let data = stdout
        .lines()
        .find(|l| l.starts_with("1 ") && l.trim_end().ends_with(" 4"))
        .unwrap_or_else(|| panic!("no measured row in:\n{stdout}"));
    assert!(data.starts_with('1'), "{data:?}");
}

#[test]
fn benchmark_rejects_a_directory() {
    let dir = std::env::temp_dir();
    let output = Command::new(env!("CARGO_BIN_EXE_mantle"))
        .arg("benchmark")
        .arg("--model")
        .arg(&dir)
        .args(["--runs", "1", "--warmup", "0", "--steps", "1"])
        .output()
        .expect("run benchmark");
    assert!(!output.status.success(), "a directory must not benchmark");
    let stderr = String::from_utf8_lossy(&output.stderr);
    assert!(
        stderr.contains("is a directory, not an .mcf file"),
        "{stderr}"
    );
    assert_eq!(output.status.code(), Some(2), "a usage error");
}
