//! `probe --score kl` measures what `compare` measures on a container with
//! only that tensor quantised, to the bit.
//!
//! Two tensors on two load paths of Falcon-H1-Tiny-90M: the embedding, which
//! it ties to its head and loads without the packed 4-bit repack, at q8 (the
//! raw q8 kernel); and a Mamba input projection at k4 (the int8 cache). Skips,
//! with a named reason, when the model is absent.

use std::path::{Path, PathBuf};
use std::process::Command;

#[cfg(feature = "full-parity")]
use mantle_testkit::model_dir;

#[cfg(feature = "full-parity")]
const EMBEDDING: &str = "model.embed_tokens.weight";
#[cfg(feature = "full-parity")]
const IN_PROJ: &str = "model.layers.0.mamba.in_proj.weight";
/// Positions scored; `compare --max-tokens` counts the extra input token.
const POSITIONS: usize = 6;

fn mantle(args: &[&str], paths: &[&Path]) -> String {
    let mut command = Command::new(env!("CARGO_BIN_EXE_mantle"));
    command.args(args);
    for path in paths {
        command.arg(path);
    }
    // `just` loads `.env`; nothing here may depend on it.
    for (key, _) in std::env::vars() {
        if key.starts_with("MANTLE_") {
            command.env_remove(key);
        }
    }
    let output = command.output().expect("run mantle");
    assert!(
        output.status.success(),
        "mantle {args:?} failed: {}",
        String::from_utf8_lossy(&output.stderr)
    );
    String::from_utf8_lossy(&output.stdout).into_owned()
}

fn read_json(path: &Path) -> serde_json::Value {
    serde_json::from_str(&std::fs::read_to_string(path).expect("read")).expect("json")
}

/// `compare`'s mean KL and top-1 for the source with only `tensor` at `method`.
#[cfg(feature = "full-parity")]
fn container_score(
    dir: &Path,
    model: &Path,
    text: &Path,
    tensor: &str,
    method: &str,
) -> (f64, f64) {
    let assignments = dir.join(format!("{method}.assign.json"));
    std::fs::write(
        &assignments,
        format!("{{\"default\": \"keep\", \"tensors\": {{\"{tensor}\": \"{method}\"}}}}"),
    )
    .expect("write assignments");
    let container = dir.join(format!("{method}.mcf"));
    mantle(
        &["quantize", "--assignments"],
        &[&assignments, model, &container],
    );
    let result = dir.join(format!("{method}.compare.json"));
    let max_tokens = (POSITIONS + 1).to_string();
    mantle(
        &["compare", "--max-tokens", &max_tokens, "--json"],
        &[&result, model, text, &container],
    );
    let stats = read_json(&result);
    (
        stats["mean_kl"].as_f64().expect("mean_kl"),
        stats["top1_agree"].as_f64().expect("top1_agree"),
    )
}

#[cfg(feature = "full-parity")]
#[test]
fn kl_scores_equal_compare_on_a_one_tensor_container() {
    let model = model_dir().join("Falcon-H1-Tiny-90M-Instruct.mcf");
    if !model.exists() {
        mantle_testkit::skip!("skip: {} not present", model.display());
        return;
    }
    let dir: PathBuf = std::env::temp_dir().join(format!("mantle-probe-kl-{}", std::process::id()));
    std::fs::create_dir_all(&dir).expect("temp dir");
    let text = dir.join("text.txt");
    std::fs::write(
        &text,
        "The poller logs a failed transition and retries on the next tick. fn main() { let x = 3; }\n",
    )
    .expect("write text");

    let positions = POSITIONS.to_string();
    let probe = |tensor: &str, methods: &str| {
        let path = dir.join(format!("{methods}.table.json"));
        mantle(
            &[
                "probe",
                "--score",
                "kl",
                "--methods",
                methods,
                "--tokens",
                &positions,
                "--tensors",
                tensor,
            ],
            &[&model, &text, &path],
        );
        let table = read_json(&path);
        assert_eq!(table["score"], "kl");
        assert_eq!(table["tokens"].as_u64(), Some(POSITIONS as u64));
        let row = table["tensors"][0].clone();
        assert_eq!(row["name"], tensor);
        row
    };
    let score = |row: &serde_json::Value, method: &str| {
        let data = &row["candidates"][method];
        (
            data["kl"].as_f64().expect("kl"),
            data["top1"].as_f64().expect("top1"),
        )
    };
    let embedding = probe(EMBEDDING, "q8");
    let in_proj = probe(IN_PROJ, "k4,q8");

    for (tensor, row, method) in [(EMBEDDING, &embedding, "q8"), (IN_PROJ, &in_proj, "k4")] {
        let probed = score(row, method);
        let compared = container_score(&dir, &model, &text, tensor, method);
        assert_eq!(probed, compared, "{tensor} at {method}: probe vs compare");
        assert!(probed.0 > 0.0, "{tensor} at {method} scored no KL at all");
    }
    // The column discriminates: four bits cost more than eight.
    assert!(score(&in_proj, "k4").0 > score(&in_proj, "q8").0);
    let _ = std::fs::remove_dir_all(&dir);
}

const GATE_UP: &str = "model.language_model.layers.0.mlp.experts.gate_up_proj";

fn write_rank3_tokenizer(dir: &Path) {
    std::fs::create_dir_all(dir).expect("tokenizer dir");
    std::fs::write(
        dir.join("tokenizer.json"),
        r#"{"version":"1.0","model":{"type":"BPE","vocab":{"<unk>":1,"a":2,"b":3,"c":4,"d":5," ":6},"merges":[],"unk_token":"<unk>"},"added_tokens":[]}"#,
    )
    .expect("tokenizer.json");
    std::fs::write(
        dir.join("tokenizer_config.json"),
        r#"{"add_bos_token":false,"add_eos_token":false}"#,
    )
    .expect("tokenizer_config.json");
}

#[test]
fn rank3_stacked_kl_scores_equal_compare_on_a_one_tensor_container() {
    let dir: PathBuf =
        std::env::temp_dir().join(format!("mantle-probe-kl-rank3-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(&dir).expect("temp dir");
    let tokenizer_dir = dir.join("tokenizer");
    write_rank3_tokenizer(&tokenizer_dir);
    let source =
        PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../oracle/qwen4_moe/tiny-model/tiny.mcf");
    let model = dir.join("qwen4-tokenized.mcf");
    let tok_arg = tokenizer_dir.to_string_lossy().into_owned();
    mantle(
        &["quantize", "--method", "keep", "--tokenizer-dir", &tok_arg],
        &[&source, &model],
    );
    let text = dir.join("text.txt");
    std::fs::write(
        &text,
        "a b a c b d a b a c b d a b a c b d a b a c b d a b a c b d a b a c b d a b a c b d\n",
    )
    .expect("write text");

    let probe_path = dir.join("probe.json");
    let positions = POSITIONS.to_string();
    mantle(
        &[
            "probe",
            "--score",
            "kl",
            "--methods",
            "nq4-32,nq4-64",
            "--tokens",
            &positions,
            "--tensors",
            GATE_UP,
        ],
        &[&model, &text, &probe_path],
    );
    let table = read_json(&probe_path);
    assert_eq!(table["score"], "kl");
    let row = table["tensors"][0].clone();
    assert_eq!(row["name"], GATE_UP);
    assert_eq!(row["shape"], serde_json::json!([8, 32, 64]));
    let score = |method: &str| {
        let data = &row["candidates"][method];
        (
            data["kl"].as_f64().expect("kl"),
            data["top1"].as_f64().expect("top1"),
        )
    };
    let mut kl_values = Vec::new();
    for method in ["nq4-32", "nq4-64"] {
        let assignments = dir.join(format!("{method}.assign.json"));
        std::fs::write(
            &assignments,
            format!("{{\"default\": \"keep\", \"tensors\": {{\"{GATE_UP}\": \"{method}\"}}}}"),
        )
        .expect("write assignments");
        let container = dir.join(format!("{method}.mcf"));
        mantle(
            &["quantize", "--assignments"],
            &[&assignments, &model, &container],
        );
        let result = dir.join(format!("{method}.compare.json"));
        let max_tokens = (POSITIONS + 1).to_string();
        mantle(
            &["compare", "--max-tokens", &max_tokens, "--json"],
            &[&result, &model, &text, &container],
        );
        let stats = read_json(&result);
        let compared = (
            stats["mean_kl"].as_f64().expect("mean_kl"),
            stats["top1_agree"].as_f64().expect("top1_agree"),
        );
        let probed = score(method);
        assert_eq!(probed, compared, "{method}: probe vs compare");
        assert!(probed.0 > 0.0, "{method}: scored no KL at all");
        kl_values.push(probed.0);
    }
    assert!(
        kl_values.iter().any(|kl| *kl > 0.0),
        "rank-3 KL outputs must be non-zero"
    );
    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
fn allocate_ranks_by_kl_and_writes_every_group_member() {
    let dir = std::env::temp_dir().join(format!("mantle-allocate-kl-{}", std::process::id()));
    std::fs::create_dir_all(&dir).expect("temp dir");
    // The local error says spend the bits on `a`; the KL says on the experts.
    // One upgrade fits the budget.
    let table = serde_json::json!({
        "score": "kl",
        "tensors": [
            {"name": "a", "candidates": {
                "k4": {"bytes": 100, "kl": 0.010, "abs_mse": 9.0},
                "k6": {"bytes": 150, "kl": 0.009, "abs_mse": 1.0}}},
            {"name": "l.experts.*.w1", "members": ["l.experts.0.w1", "l.experts.1.w1"], "candidates": {
                "k4": {"bytes": 100, "kl": 0.500, "abs_mse": 0.2},
                "k6": {"bytes": 150, "kl": 0.050, "abs_mse": 0.1}}}
        ]
    });
    let table_path = dir.join("table.json");
    std::fs::write(&table_path, table.to_string()).expect("write table");
    let out = dir.join("assign.json");
    mantle(&["allocate", "--budget-bytes", "250"], &[&table_path, &out]);
    let assigned = read_json(&out);
    let tensors = &assigned["tensors"];
    assert_eq!(tensors["a"], "k4");
    assert_eq!(tensors["l.experts.0.w1"], "k6");
    assert_eq!(tensors["l.experts.1.w1"], "k6");
    assert!(
        tensors.get("l.experts.*.w1").is_none(),
        "groups are written by member"
    );
    assert!(assigned["allocate"]["summed_kl"].is_number());
    let _ = std::fs::remove_dir_all(&dir);
}
