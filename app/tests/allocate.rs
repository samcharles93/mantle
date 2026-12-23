//! Tests for `mantle allocate`: metric selection (`auto`, `rel_mse`, `abs_mse`,
//! `kl`) and per-pattern constraints (`--keep`, `--floor`, `--pin`).

use std::path::{Path, PathBuf};
use std::process::{Command, Output};
use std::sync::atomic::{AtomicUsize, Ordering};

struct TempDir(PathBuf);

impl TempDir {
    fn new(prefix: &str) -> Self {
        static NEXT: AtomicUsize = AtomicUsize::new(0);
        let id = NEXT.fetch_add(1, Ordering::Relaxed);
        let path = std::env::temp_dir().join(format!("{prefix}-{}-{id}", std::process::id()));
        std::fs::create_dir_all(&path).expect("create temp dir");
        Self(path)
    }

    fn path(&self) -> &Path {
        &self.0
    }
}

impl Drop for TempDir {
    fn drop(&mut self) {
        let _ = std::fs::remove_dir_all(&self.0);
    }
}

fn run_mantle(args: &[&str], paths: &[&Path]) -> Output {
    let mut command = Command::new(env!("CARGO_BIN_EXE_mantle"));
    command.args(args);
    for path in paths {
        command.arg(path);
    }
    for (key, _) in std::env::vars() {
        if key.starts_with("MANTLE_") {
            command.env_remove(key);
        }
    }
    command.output().expect("run mantle")
}

fn mantle_ok(args: &[&str], paths: &[&Path]) -> serde_json::Value {
    let output = run_mantle(args, paths);
    assert!(
        output.status.success(),
        "mantle {args:?} failed: {}",
        String::from_utf8_lossy(&output.stderr)
    );
    let out_path = paths.last().expect("output path");
    serde_json::from_str(&std::fs::read_to_string(out_path).expect("read assignment"))
        .expect("parse json")
}

fn mup_probe_table() -> serde_json::Value {
    // Simulates muP residual scaling: down_proj has 40x smaller abs_mse than
    // gate_proj/up_proj even though its rel_mse under tq-64 is 17.5%.
    serde_json::json!({
        "tensors": [
            {
                "name": "model.layers.0.mlp.gate_proj.weight",
                "candidates": {
                    "tq-64":  {"bytes": 100, "abs_mse": 0.400, "rel_mse": 0.050},
                    "nq4-32": {"bytes": 200, "abs_mse": 0.040, "rel_mse": 0.005}
                }
            },
            {
                "name": "model.layers.0.mlp.up_proj.weight",
                "candidates": {
                    "tq-64":  {"bytes": 100, "abs_mse": 0.400, "rel_mse": 0.050},
                    "nq4-32": {"bytes": 200, "abs_mse": 0.040, "rel_mse": 0.005}
                }
            },
            {
                "name": "model.layers.0.mlp.down_proj.weight",
                "candidates": {
                    "tq-64":  {"bytes": 100, "abs_mse": 0.010, "rel_mse": 0.175},
                    "nq4-32": {"bytes": 200, "abs_mse": 0.001, "rel_mse": 0.015}
                }
            }
        ]
    })
}

#[test]
fn auto_metric_prefers_rel_mse_to_avoid_mup_down_proj_collapse() {
    let dir = TempDir::new("mantle-alloc-mup");
    let table_path = dir.path().join("probe.json");
    std::fs::write(&table_path, mup_probe_table().to_string()).expect("write table");

    // Budget 400 bytes allows upgrading exactly one of the three tensors.
    let auto_out = dir.path().join("auto.json");
    let auto_assigned = mantle_ok(
        &["allocate", "--budget-bytes", "400"],
        &[&table_path, &auto_out],
    );
    assert_eq!(
        auto_assigned["tensors"]["model.layers.0.mlp.down_proj.weight"], "nq4-32",
        "auto (rel_mse) must upgrade down_proj rather than gate/up"
    );
    assert_eq!(
        auto_assigned["tensors"]["model.layers.0.mlp.gate_proj.weight"],
        "tq-64"
    );
    assert_eq!(
        auto_assigned["tensors"]["model.layers.0.mlp.up_proj.weight"],
        "tq-64"
    );
    assert!(auto_assigned["allocate"]["summed_rel_mse"].is_number());

    // Explicit --metric abs_mse reproduces the old scale-skewed choice.
    let abs_out = dir.path().join("abs.json");
    let abs_assigned = mantle_ok(
        &["allocate", "--metric", "abs_mse", "--budget-bytes", "400"],
        &[&table_path, &abs_out],
    );
    assert_eq!(
        abs_assigned["tensors"]["model.layers.0.mlp.down_proj.weight"],
        "tq-64"
    );
    assert!(abs_assigned["allocate"]["summed_abs_mse"].is_number());
}

#[test]
fn tied_picks_and_rounded_budget_repair_keep_input_order() {
    let dir = TempDir::new("mantle-alloc-tie");
    let input = dir.path().join("probe.json");
    let output = dir.path().join("assign.json");
    let candidates = serde_json::json!({
        "k4": {"bytes": 100001, "kl": 0.5},
        "q8": {"bytes": 150001, "kl": 0.125}
    });
    let table = serde_json::json!({
        "score": "kl",
        "tensors": [
            {"name": "z", "candidates": candidates},
            {"name": "a", "candidates": candidates}
        ]
    });
    std::fs::write(&input, table.to_string()).unwrap();
    // One affordable upgrade goes to the first row. At the larger budget,
    // both fit in scaled units but repair must downgrade the first tied row.
    for (budget, first, second) in [("250002", "q8", "k4"), ("300001", "k4", "q8")] {
        let assignment = mantle_ok(&["allocate", "--budget-bytes", budget], &[&input, &output]);
        assert_eq!(
            assignment["tensors"],
            serde_json::json!({"z": first, "a": second})
        );
        assert_eq!(assignment["budget_bytes"], 250002);
        assert_eq!(assignment["allocate"]["summed_kl"], 0.625);
    }
}

#[test]
fn floor_keep_and_pin_constrain_assignments() {
    let dir = TempDir::new("mantle-alloc-rules");
    let table = serde_json::json!({
        "tensors": [
            {
                "name": "model.embed_tokens.weight",
                "candidates": {
                    "tq-64":  {"bytes": 100, "abs_mse": 0.5, "rel_mse": 0.5},
                    "nq4-32": {"bytes": 200, "abs_mse": 0.1, "rel_mse": 0.1}
                }
            },
            {
                "name": "model.layers.0.self_attn.q_proj.weight",
                "candidates": {
                    "tq-64":  {"bytes": 100, "abs_mse": 0.4, "rel_mse": 0.4},
                    "nq4-32": {"bytes": 200, "abs_mse": 0.1, "rel_mse": 0.1},
                    "q8":     {"bytes": 400, "abs_mse": 0.01, "rel_mse": 0.01}
                }
            },
            {
                "name": "model.layers.1.mlp.down_proj.weight",
                "candidates": {
                    "tq-64":  {"bytes": 100, "abs_mse": 0.01, "rel_mse": 0.01},
                    "nq4-32": {"bytes": 200, "abs_mse": 0.005, "rel_mse": 0.005},
                    "q8":     {"bytes": 400, "abs_mse": 0.001, "rel_mse": 0.001}
                }
            },
            {
                "name": "model.layers.1.mlp.gate_proj.weight",
                "candidates": {
                    "tq-64":  {"bytes": 100, "abs_mse": 0.3, "rel_mse": 0.3},
                    "nq4-32": {"bytes": 200, "abs_mse": 0.1, "rel_mse": 0.1},
                    "keep":   {"bytes": 800, "abs_mse": 0.0, "rel_mse": 0.0}
                }
            }
        ]
    });
    let table_path = dir.path().join("table.json");
    std::fs::write(&table_path, table.to_string()).expect("write table");
    let out = dir.path().join("assign.json");

    // embed is kept unbudgeted (no "keep" candidate in table);
    // layers.0.* pinned to q8 (400B);
    // down_proj has two floors (nq4-32 and q8) -> strictest (q8, 400B) wins;
    // layers.1.*gate_proj pinned via --keep (budgeted "keep" candidate = 800B).
    // Budget 1600B = 400 + 400 + 800.
    let assigned = mantle_ok(
        &[
            "allocate",
            "--budget-bytes",
            "1600",
            "--keep",
            "*embed*",
            "--keep",
            "*gate_proj*",
            "--pin",
            "*layers.0.*=q8",
            "--floor",
            "*down_proj*=nq4-32",
            "--floor",
            "*down_proj*=q8",
        ],
        &[&table_path, &out],
    );
    let tensors = &assigned["tensors"];
    assert_eq!(tensors["model.embed_tokens.weight"], "keep");
    assert_eq!(tensors["model.layers.0.self_attn.q_proj.weight"], "q8");
    assert_eq!(tensors["model.layers.1.mlp.down_proj.weight"], "q8");
    assert_eq!(tensors["model.layers.1.mlp.gate_proj.weight"], "keep");
    assert_eq!(assigned["budget_bytes"].as_u64(), Some(1600));
}

#[test]
fn all_kept_unbudgeted_table_succeeds() {
    let dir = TempDir::new("mantle-alloc-all-keep");
    let table = serde_json::json!({
        "tensors": [
            {
                "name": "model.embed_tokens.weight",
                "candidates": {
                    "tq-64": {"bytes": 100, "abs_mse": 0.5},
                    "q8":    {"bytes": 200, "abs_mse": 0.1}
                }
            }
        ]
    });
    let table_path = dir.path().join("table.json");
    std::fs::write(&table_path, table.to_string()).expect("write table");
    let out = dir.path().join("assign.json");
    let assigned = mantle_ok(
        &["allocate", "--budget-bytes", "100", "--keep", "*"],
        &[&table_path, &out],
    );
    assert_eq!(assigned["tensors"]["model.embed_tokens.weight"], "keep");
    assert_eq!(assigned["budget_bytes"].as_u64(), Some(0));
}

#[test]
fn allocate_rejects_invalid_rules_and_missing_metrics() {
    let dir = TempDir::new("mantle-alloc-err");
    let table = serde_json::json!({
        "tensors": [
            {
                "name": "a",
                "candidates": {
                    "k4": {"bytes": 100, "abs_mse": 0.5},
                    "q8": {"bytes": 200, "abs_mse": 0.1}
                }
            }
        ]
    });
    let table_path = dir.path().join("table.json");
    std::fs::write(&table_path, table.to_string()).expect("write table");
    let out = dir.path().join("assign.json");

    // Explicit --metric rel_mse must fail when table lacks rel_mse.
    let missing_metric = run_mantle(
        &["allocate", "--metric", "rel_mse", "--budget-bytes", "200"],
        &[&table_path, &out],
    );
    assert!(!missing_metric.status.success());
    assert!(String::from_utf8_lossy(&missing_metric.stderr).contains("has no rel_mse"));

    // Invalid PATTERN=METHOD syntax.
    let bad_floor = run_mantle(
        &["allocate", "--floor", "no_equals", "--budget-bytes", "200"],
        &[&table_path, &out],
    );
    assert!(!bad_floor.status.success());
    assert!(String::from_utf8_lossy(&bad_floor.stderr).contains("PATTERN=METHOD"));

    // Unknown method in --floor / --pin.
    let bad_method = run_mantle(
        &["allocate", "--floor", "*=k6", "--budget-bytes", "200"],
        &[&table_path, &out],
    );
    assert!(!bad_method.status.success());
    assert!(String::from_utf8_lossy(&bad_method.stderr).contains("is not in candidates"));
}

#[test]
fn allocate_accepts_human_budget_size_and_requires_one_budget_flag() {
    let dir = TempDir::new("mantle-alloc-budget-size");
    let table = serde_json::json!({
        "tensors": [
            {
                "name": "a",
                "candidates": {
                    "k4": {"bytes": 512, "abs_mse": 0.5},
                    "q8": {"bytes": 1024, "abs_mse": 0.1}
                }
            }
        ]
    });
    let table_path = dir.path().join("table.json");
    std::fs::write(&table_path, table.to_string()).expect("write table");
    let out = dir.path().join("assign.json");

    let assigned = mantle_ok(&["allocate", "--budget", "1KiB"], &[&table_path, &out]);
    assert_eq!(assigned["tensors"]["a"].as_str(), Some("q8"));
    assert_eq!(assigned["allocate"]["target_bytes"].as_u64(), Some(1024));

    let missing = run_mantle(&["allocate"], &[&table_path, &out]);
    assert!(!missing.status.success());
    assert!(String::from_utf8_lossy(&missing.stderr).contains("missing --budget"));

    let conflict = run_mantle(
        &["allocate", "--budget", "1KiB", "--budget-bytes", "1024"],
        &[&table_path, &out],
    );
    assert!(!conflict.status.success());
}
