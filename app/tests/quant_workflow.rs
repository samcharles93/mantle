//! End-to-end workflow coverage: architecture-derived protections, rank-3
//! stacked experts, calibration importance and the help disclosure.

use std::path::{Path, PathBuf};
use std::process::{Command, Output};

const QWEN4_CONFIG: &str = r#"{"model_type":"qwen4_moe","hidden_size":16,"num_hidden_layers":1,"intermediate_size":32,"num_attention_heads":2,"num_key_value_heads":1,"vocab_size":64}"#;

struct TempDir(PathBuf);

impl TempDir {
    fn new(prefix: &str) -> Self {
        let nanos = std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .map(|d| d.as_nanos())
            .unwrap_or(0);
        let path = std::env::temp_dir().join(format!("{prefix}-{}-{nanos}", std::process::id()));
        std::fs::create_dir_all(&path).expect("create temp dir");
        Self(path)
    }
}

impl Drop for TempDir {
    fn drop(&mut self) {
        let _ = std::fs::remove_dir_all(&self.0);
    }
}

fn clean_env(command: &mut Command) {
    for (key, _) in std::env::vars() {
        if key.starts_with("MANTLE_") {
            command.env_remove(key);
        }
    }
}

fn run_mantle(args: &[&str], paths: &[&Path]) -> Output {
    let mut command = Command::new(env!("CARGO_BIN_EXE_mantle"));
    command.args(args);
    for path in paths {
        command.arg(path);
    }
    clean_env(&mut command);
    command.output().expect("run mantle")
}

fn write_container(path: &Path, tensors: &[(&str, Vec<usize>)]) {
    let mut writer = mcf::Writer::new(std::fs::File::create(path).expect("src")).expect("writer");
    writer
        .add_flags(mcf::FLAG_TENSOR_DATA_ALIGNED64)
        .expect("flags");
    let mut data = writer
        .begin_section(mcf::SectionType::TENSOR_DATA, 1)
        .expect("begin");
    let mut records = Vec::new();
    for (name, shape) in tensors {
        let elements: usize = shape.iter().product();
        let values: Vec<u8> = (0..elements)
            .flat_map(|i| {
                let t = ((i as u64).wrapping_mul(2_654_435_761) % 10_007) as f32 / 10_007.0;
                ((t - 0.5) * 2.0).to_le_bytes()
            })
            .collect();
        data.align(64).expect("align");
        let offset = data.current_abs_offset().expect("offset");
        data.write_all(&values).expect("write");
        records.push(mcf::TensorIndexRecord {
            name: (*name).to_string(),
            dtype: mcf::DType::F32,
            shape: shape.iter().map(|&d| d as u64).collect(),
            data_off: offset,
            data_size: values.len() as u64,
        });
    }
    data.end().expect("end");
    let index = mcf::encode_tensor_index_section(&records).expect("index");
    writer
        .write_section(
            mcf::SectionType::TENSOR_INDEX,
            mcf::TENSOR_INDEX_VERSION,
            &index,
        )
        .expect("write index");
    writer
        .write_section(mcf::SectionType::HF_CONFIG_JSON, 1, QWEN4_CONFIG.as_bytes())
        .expect("write config");
    writer.finalise().expect("finalise");
}

fn write_safetensors(path: &Path, entries: &[(&str, Vec<usize>, &[f32])]) {
    let mut header = serde_json::Map::new();
    let mut data = Vec::new();
    for (name, shape, values) in entries {
        let start = data.len();
        for value in *values {
            data.extend_from_slice(&value.to_le_bytes());
        }
        header.insert(
            (*name).to_string(),
            serde_json::json!({
                "dtype": "F32",
                "shape": shape,
                "data_offsets": [start, data.len()],
            }),
        );
    }
    let mut header = serde_json::to_vec(&serde_json::Value::Object(header)).expect("header");
    header.resize(header.len().next_multiple_of(8), b' ');
    let mut out = Vec::new();
    out.extend_from_slice(&(header.len() as u64).to_le_bytes());
    out.extend_from_slice(&header);
    out.extend_from_slice(&data);
    std::fs::write(path, out).expect("write safetensors");
}

fn write_json(path: &Path, value: serde_json::Value) {
    std::fs::write(path, serde_json::to_string_pretty(&value).unwrap()).expect("write json");
}

fn read_json(path: &Path) -> serde_json::Value {
    serde_json::from_str(&std::fs::read_to_string(path).expect("read json")).expect("json")
}

fn candidate(bytes: u64) -> serde_json::Value {
    serde_json::json!({
        "bytes": bytes,
        "abs_mse": 0.01,
        "rel_mse": 0.01,
    })
}

fn tridiagonal(cols: usize, diag: f32, adjacent: f32) -> Vec<f32> {
    let mut h = vec![0f32; cols * cols];
    for i in 0..cols {
        h[i * cols + i] = diag;
        if i + 1 < cols {
            h[i * cols + i + 1] = adjacent;
            h[(i + 1) * cols + i] = adjacent;
        }
    }
    h
}

#[test]
fn allocate_covers_unprobed_protected_tensors_and_rank3_stacked_experts() {
    let dir = TempDir::new("mantle-qworkflow-alloc");
    let dir = dir.0.as_path();
    let model = dir.join("model.mcf");
    write_container(
        &model,
        &[
            ("model.visual.patch_embed.proj.weight", vec![8, 16]),
            ("mtp.layers.0.self_attn.q_proj.weight", vec![8, 16]),
            ("model.layers.0.mlp.gate.weight", vec![4, 16]),
            ("model.layers.0.linear_attn.in_proj_a.weight", vec![2, 16]),
            ("model.layers.0.self_attn.q_proj.weight", vec![8, 16]),
            ("model.layers.0.mlp.experts.gate_up_proj", vec![4, 64, 64]),
            ("model.layers.0.mlp.experts.down_proj", vec![4, 32, 32]),
        ],
    );
    let probe = dir.join("probe.json");
    write_json(
        &probe,
        serde_json::json!({
            "model": model.display().to_string(),
            "score": "output",
            "tensors": [
                {
                    "name": "model.layers.0.self_attn.q_proj.weight",
                    "shape": [8, 16],
                    "rows": 8,
                    "cols": 16,
                    "candidates": {
                        "tq-64": candidate(40),
                        "nq4-32": candidate(80),
                        "q8": candidate(100),
                    }
                },
                {
                    "name": "model.layers.0.mlp.experts.gate_up_proj",
                    "shape": [4, 64, 64],
                    "rows": 256,
                    "cols": 64,
                    "candidates": {
                        "nq4-64": candidate(1000),
                        "nq4-32": candidate(1200),
                        "q8": candidate(1500),
                    }
                },
                {
                    "name": "model.layers.0.mlp.experts.down_proj",
                    "shape": [4, 32, 32],
                    "rows": 128,
                    "cols": 32,
                    "candidates": {
                        "nq4-64": candidate(300),
                        "nq4-32": candidate(400),
                        "q8": candidate(500),
                    }
                }
            ]
        }),
    );
    let out = dir.join("alloc.json");
    let result = run_mantle(
        &[
            "allocate",
            "--budget-bytes",
            "5000",
            "--keep",
            "model.visual.*",
            "--pin",
            "model.layers.0.linear_attn.in_proj_a.weight=keep",
            "--keep",
            "no.such.tensor.*",
        ],
        &[&probe, &out],
    );
    assert!(
        result.status.success(),
        "allocate failed: {}",
        String::from_utf8_lossy(&result.stderr)
    );
    let assigned = read_json(&out);
    let tensors = &assigned["tensors"];
    assert_eq!(tensors["model.visual.patch_embed.proj.weight"], "keep");
    assert_eq!(tensors["mtp.layers.0.self_attn.q_proj.weight"], "keep");
    assert_eq!(tensors["model.layers.0.mlp.gate.weight"], "keep");
    assert_eq!(
        tensors["model.layers.0.linear_attn.in_proj_a.weight"],
        "keep"
    );
    let gate = tensors["model.layers.0.mlp.experts.gate_up_proj"]
        .as_str()
        .expect("rank3 gate assignment");
    assert!(gate.starts_with("nq4-"), "rank3 got {gate}");
    let down = tensors["model.layers.0.mlp.experts.down_proj"]
        .as_str()
        .expect("rank3 down assignment");
    assert!(down.starts_with("nq4-"), "rank3 got {down}");
    assert!(assigned["allocate"]["probed_bytes"].as_u64().is_some());
    assert!(
        assigned["allocate"]["estimated_container_bytes"]
            .as_u64()
            .is_some()
    );
    let stderr = String::from_utf8_lossy(&result.stderr);
    assert!(
        stderr.contains("matched no tensors"),
        "unmatched --keep warning missing: {stderr}"
    );

    let relaxed = dir.join("relaxed.json");
    let result = run_mantle(
        &["allocate", "--budget-bytes", "5000", "--no-arch-defaults"],
        &[&probe, &relaxed],
    );
    assert!(result.status.success());
    let relaxed = read_json(&relaxed);
    assert_ne!(relaxed["tensors"]["model.layers.0.mlp.gate.weight"], "keep");
}

#[test]
fn allocate_precedence_and_floor_overrides() {
    let dir = TempDir::new("mantle-qworkflow-alloc-floor");
    let dir = dir.0.as_path();
    let model = dir.join("model.mcf");
    write_container(
        &model,
        &[
            ("model.embed_tokens.weight", vec![8, 16]),
            ("model.layers.0.mlp.experts.gate_up_proj", vec![4, 32, 32]),
        ],
    );
    let probe = dir.join("probe.json");
    write_json(
        &probe,
        serde_json::json!({
            "model": model.display().to_string(),
            "tensors": [
                {
                    "name": "model.embed_tokens.weight",
                    "shape": [8, 16],
                    "rows": 8,
                    "cols": 16,
                    "candidates": {
                        "k4": candidate(50),
                        "q8": candidate(100),
                    }
                },
                {
                    "name": "model.layers.0.mlp.experts.gate_up_proj",
                    "shape": [4, 32, 32],
                    "rows": 128,
                    "cols": 32,
                    "candidates": {
                        "nq4-32": candidate(100),
                        "q8": candidate(150),
                    }
                }
            ]
        }),
    );
    let out = dir.join("alloc.json");
    let result = run_mantle(
        &[
            "allocate",
            "--budget-bytes",
            "80",
            "--floor",
            "*embed*=k4",
            "--keep",
            "*experts*",
            "--floor",
            "*experts*=k4",
        ],
        &[&probe, &out],
    );
    assert!(
        result.status.success(),
        "allocate failed: {}",
        String::from_utf8_lossy(&result.stderr)
    );
    let assigned = read_json(&out);
    assert_eq!(assigned["tensors"]["model.embed_tokens.weight"], "k4");
    assert_eq!(
        assigned["tensors"]["model.layers.0.mlp.experts.gate_up_proj"],
        "keep"
    );
}

#[test]
fn allocate_refuses_an_unprobed_rank3_expert_under_an_incompatible_default() {
    let dir = TempDir::new("mantle-qworkflow-alloc-r3");
    let dir = dir.0.as_path();
    let model = dir.join("model.mcf");
    write_container(
        &model,
        &[("model.layers.0.mlp.experts.down_proj", vec![4, 32, 32])],
    );
    let probe = dir.join("probe.json");
    write_json(
        &probe,
        serde_json::json!({
            "model": model.display().to_string(),
            "tensors": []
        }),
    );
    let out = dir.join("alloc.json");
    let result = run_mantle(&["allocate", "--budget-bytes", "10000"], &[&probe, &out]);
    assert!(!result.status.success());
    let stderr = String::from_utf8_lossy(&result.stderr);
    assert!(
        stderr.contains("pass --default nq4-32 or --keep for unprobed stacked expert"),
        "error was: {stderr}"
    );
}

fn run_calibrated_quantize(
    dir: &Path,
    model: &Path,
    assignments: &Path,
    importance: &Path,
    calibration: &Path,
    name: &str,
) -> PathBuf {
    let dst = dir.join(format!("{name}.mcf"));
    let mut command = Command::new(env!("CARGO_BIN_EXE_mantle"));
    command
        .args(["quantize", "--method", "keep", "--input"])
        .arg(model)
        .arg("--output")
        .arg(&dst)
        .arg("--assignments")
        .arg(assignments)
        .arg("--importance")
        .arg(importance)
        .arg("--calibration")
        .arg(calibration);
    clean_env(&mut command);
    let result = command.output().expect("run quantize");
    assert!(
        result.status.success(),
        "quantize failed: {}",
        String::from_utf8_lossy(&result.stderr)
    );
    dst
}

fn decode_output_rows(container: &Path, tensor: &str, rows: usize, cols: usize) -> Vec<f32> {
    let file = mcf::File::map(container).expect("map output");
    let section = file
        .section(mcf::SectionType::TENSOR_INDEX)
        .expect("index section");
    let bytes = file.read_section(section).expect("index bytes");
    let index = mcf::TensorIndex::parse(&bytes).expect("parse index");
    let position = index.find(tensor).expect("tensor present");
    let payload = index.tensor_data(&file, position).expect("tensor data");
    let shape = index.shape(position).expect("shape");
    let layout = mcf::nq_payload_layout_for(&shape, mcf::nq_dtype(32).unwrap()).unwrap();
    let mut out = vec![0f32; rows * cols];
    for row in 0..rows {
        mcf::decode_nq_row(
            payload,
            &layout,
            row,
            cols,
            &mut out[row * cols..(row + 1) * cols],
        )
        .unwrap();
    }
    out
}

#[test]
fn quantize_stacked_tensor_uses_slice_importance_and_calibration() {
    let dir = TempDir::new("mantle-qworkflow-quant");
    let dir = dir.0.as_path();
    let model = dir.join("model.mcf");
    let tensors = [
        ("model.layers.0.self_attn.q_proj.weight", vec![8, 64]),
        ("model.layers.0.mlp.experts.gate_up_proj", vec![2, 4, 128]),
        ("model.layers.0.mlp.experts.down_proj", vec![2, 4, 128]),
    ];
    write_container(&model, &tensors);
    let assignments = dir.join("assign.json");
    write_json(
        &assignments,
        serde_json::json!({
            "default": "keep",
            "budget_bytes": 0,
            "tensors": {
                "model.layers.0.self_attn.q_proj.weight": "nq4-32",
                "model.layers.0.mlp.experts.gate_up_proj": "nq4-32",
                "model.layers.0.mlp.experts.down_proj": "nq4-32"
            }
        }),
    );

    let q_imp: Vec<f32> = (0..64).map(|i| 0.5 + (i % 17) as f32).collect();
    let gate_e0: Vec<f32> = (0..128).map(|i| (i + 1) as f32).collect();
    let gate_e1_a: Vec<f32> = (0..128).map(|i| (128 - i) as f32).collect();
    let gate_e1_b: Vec<f32> = (0..128).map(|i| (i + 3) as f32).collect();
    let down_e0: Vec<f32> = (0..128).map(|i| 1.0 + (i % 23) as f32).collect();
    let down_e1_a: Vec<f32> = (0..128).map(|i| (i + 2) as f32).collect();
    let down_e1_b: Vec<f32> = (0..128).map(|i| (131 - i) as f32).collect();
    let build_stack_imp = |first: &[f32], second: &[f32]| -> Vec<f32> {
        first.iter().chain(second).copied().collect()
    };
    let imp_a_values = build_stack_imp(&gate_e0, &gate_e1_a);
    let imp_b_values = build_stack_imp(&gate_e0, &gate_e1_b);
    let down_a_values = build_stack_imp(&down_e0, &down_e1_a);
    let down_b_values = build_stack_imp(&down_e0, &down_e1_b);

    let imp_a = dir.join("imp-a.safetensors");
    write_safetensors(
        &imp_a,
        &[
            ("model.layers.0.self_attn.q_proj.weight", vec![64], &q_imp),
            (
                "model.layers.0.mlp.experts.gate_up_proj",
                vec![2, 128],
                &imp_a_values,
            ),
            (
                "model.layers.0.mlp.experts.down_proj",
                vec![2, 128],
                &down_a_values,
            ),
        ],
    );
    let imp_b = dir.join("imp-b.safetensors");
    write_safetensors(
        &imp_b,
        &[
            ("model.layers.0.self_attn.q_proj.weight", vec![64], &q_imp),
            (
                "model.layers.0.mlp.experts.gate_up_proj",
                vec![2, 128],
                &imp_b_values,
            ),
            (
                "model.layers.0.mlp.experts.down_proj",
                vec![2, 128],
                &down_b_values,
            ),
        ],
    );

    let q_cal = tridiagonal(64, 2.0, 0.5);
    let gate_cal = tridiagonal(128, 2.0, 0.5);
    let down_e0_cal = tridiagonal(128, 2.0, 0.5);
    let down_e1_cal = tridiagonal(128, 2.0, 0.5);
    let mut down_cal_a = down_e0_cal.clone();
    down_cal_a.extend_from_slice(&down_e1_cal);
    let mut down_cal_b = down_e0_cal.clone();
    down_cal_b.extend(std::iter::repeat_n(0.0f32, 128 * 128));
    let cal_a = dir.join("cal-a.safetensors");
    write_safetensors(
        &cal_a,
        &[
            (
                "model.layers.0.self_attn.q_proj.weight",
                vec![64, 64],
                &q_cal,
            ),
            (
                "model.layers.0.mlp.experts.gate_up_proj",
                vec![128, 128],
                &gate_cal,
            ),
            (
                "model.layers.0.mlp.experts.down_proj",
                vec![2, 128, 128],
                &down_cal_a,
            ),
        ],
    );
    let cal_b = dir.join("cal-b.safetensors");
    write_safetensors(
        &cal_b,
        &[
            (
                "model.layers.0.self_attn.q_proj.weight",
                vec![64, 64],
                &q_cal,
            ),
            (
                "model.layers.0.mlp.experts.gate_up_proj",
                vec![128, 128],
                &gate_cal,
            ),
            (
                "model.layers.0.mlp.experts.down_proj",
                vec![2, 128, 128],
                &down_cal_b,
            ),
        ],
    );

    let out_a = run_calibrated_quantize(dir, &model, &assignments, &imp_a, &cal_a, "out-a");
    let out_b = run_calibrated_quantize(dir, &model, &assignments, &imp_b, &cal_b, "out-b");
    for out in [&out_a, &out_b] {
        let verified = run_mantle(&["verify"], &[out]);
        assert!(
            verified.status.success(),
            "verify failed: {}",
            String::from_utf8_lossy(&verified.stderr)
        );
    }

    let gate = "model.layers.0.mlp.experts.gate_up_proj";
    let gate_a = decode_output_rows(&out_a, gate, 8, 128);
    let gate_b = decode_output_rows(&out_b, gate, 8, 128);
    assert_eq!(
        gate_a[..4 * 128],
        gate_b[..4 * 128],
        "gate_up expert 0 changed when only expert 1 importance changed"
    );
    assert_ne!(
        gate_a[4 * 128..],
        gate_b[4 * 128..],
        "gate_up expert 1 did not respond to its importance"
    );

    let down = "model.layers.0.mlp.experts.down_proj";
    let down_a = decode_output_rows(&out_a, down, 8, 128);
    let down_b = decode_output_rows(&out_b, down, 8, 128);
    assert_eq!(
        down_a[..4 * 128],
        down_b[..4 * 128],
        "down expert 0 changed when only expert 1 calibration changed"
    );
    assert_ne!(
        down_a[4 * 128..],
        down_b[4 * 128..],
        "down expert 1 did not respond to its zero-energy calibration fallback and importance"
    );
}

#[test]
fn quantize_rejects_conflicting_keep_pin_combinations() {
    let dir = TempDir::new("mantle-qworkflow-quant-args");
    let dir = dir.0.as_path();
    let model = dir.join("model.mcf");
    write_container(&model, &[("lm_head.weight", vec![8, 64])]);
    let dst = dir.join("out.mcf");
    let assignments = dir.join("assign.json");
    write_json(
        &assignments,
        serde_json::json!({"default": "keep", "tensors": {}}),
    );
    let cases: Vec<(Vec<&str>, &str)> = vec![
        (
            vec!["quantize", "--method", "k4", "--recipe", "mixed"],
            "mutually exclusive",
        ),
        (
            vec!["quantize", "--method", "k4", "--assignments"],
            "mutually exclusive",
        ),
        (
            vec!["quantize", "--method", "k4", "--only", "lm_head.weight"],
            "mutually exclusive",
        ),
    ];
    for (args, needle) in cases {
        let mut command = Command::new(env!("CARGO_BIN_EXE_mantle"));
        command.args(&args);
        if args.contains(&"--assignments") {
            command
                .arg(&assignments)
                .arg("--keep")
                .arg("lm_head.weight");
        } else if args.contains(&"--only") {
            command.arg("--pin").arg("lm_head.weight=keep");
        } else {
            command.arg("--keep").arg("lm_head.weight");
        }
        command.arg("--input").arg(&model).arg("--output").arg(&dst);
        clean_env(&mut command);
        let result = command.output().expect("run quantize");
        assert!(!result.status.success(), "{args:?} unexpectedly succeeded");
        let stderr = String::from_utf8_lossy(&result.stderr);
        assert!(stderr.contains(needle), "{args:?}: {stderr}");
    }
}

#[test]
fn quantize_budget_rejects_rank3_without_stacked_method() {
    let dir = TempDir::new("mantle-qworkflow-budget-r3");
    let dir = dir.0.as_path();
    let model = dir.join("model.mcf");
    write_container(
        &model,
        &[("model.layers.0.mlp.experts.down_proj", vec![4, 32, 32])],
    );
    let dst = dir.join("out.mcf");
    let result = run_mantle(
        &["quantize", "--budget", "1GiB", "--methods", "k4,q8"],
        &[&model, &dst],
    );
    assert!(!result.status.success());
    let stderr = String::from_utf8_lossy(&result.stderr);
    assert!(
        stderr.contains("requires a stacked method"),
        "error was: {stderr}"
    );
}

#[test]
fn help_hides_engine_tools_until_all_help_is_requested() {
    for args in [
        vec!["--help"],
        vec!["--help", "--all"],
        vec!["--help", "-a"],
        vec!["--help", "--verbose"],
        vec!["--help-all"],
    ] {
        let output = run_mantle(&args, &[]);
        assert!(
            output.status.success(),
            "mantle {args:?} failed: {}",
            String::from_utf8_lossy(&output.stderr)
        );
        let text = String::from_utf8_lossy(&output.stdout);
        let commands = text
            .split("Commands:")
            .nth(1)
            .and_then(|rest| rest.split("Options:").next())
            .unwrap_or("");
        let hidden = ["inspect", "probe", "allocate", "compare", "trace"]
            .iter()
            .filter(|name| commands.contains(&format!("  {name}")));
        let count = hidden.count();
        if args.as_slice() == ["--help"] {
            assert_eq!(count, 0, "default help leaked engine tools: {commands}");
        } else {
            assert_eq!(count, 5, "all help missed engine tools: {commands}");
        }
    }
    let quant = run_mantle(&["q", "--help", "--all"], &[]);
    assert!(quant.status.success());
    let text = String::from_utf8_lossy(&quant.stdout);
    assert!(text.contains("--budget <SIZE>"));
    assert!(text.contains("--calibrate"));
    assert!(text.contains("--methods"));
    assert!(!text.contains("Rank-3 expert stacks are coded without it"));
    let version = run_mantle(&["-v"], &[]);
    assert!(version.status.success());
    assert!(String::from_utf8_lossy(&version.stdout).contains("mantle"));
}
