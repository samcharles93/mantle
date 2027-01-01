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
            shard_index: 0,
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
    let result = run_mantle(
        &["allocate", "--budget-bytes", "10000", "--default", "k4"],
        &[&probe, &out],
    );
    assert!(!result.status.success());
    let stderr = String::from_utf8_lossy(&result.stderr);
    assert!(
        stderr.contains("pass --default nq4-32 or --keep for unprobed stacked expert"),
        "error was: {stderr}"
    );
}

fn run_quantize_with_stats(
    dir: &Path,
    model: &Path,
    assignments: &Path,
    importance: Option<&Path>,
    calibration: Option<&Path>,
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
        .arg(assignments);
    if let Some(path) = importance {
        command.arg("--importance").arg(path);
    }
    if let Some(path) = calibration {
        command.arg("--calibration").arg(path);
    }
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
fn quantize_stacked_tensor_uses_slice_importance() {
    let dir = TempDir::new("mantle-qworkflow-quant-importance");
    let dir = dir.0.as_path();
    let model = dir.join("model.mcf");
    write_container(
        &model,
        &[
            ("model.layers.0.self_attn.q_proj.weight", vec![8, 64]),
            ("model.layers.0.mlp.experts.gate_up_proj", vec![2, 4, 128]),
            ("model.layers.0.mlp.experts.down_proj", vec![2, 4, 128]),
        ],
    );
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
    let down_e0: Vec<f32> = (0..128).map(|i| 1.0 + (i % 23) as f32).collect();
    let gate_e1_a: Vec<f32> = (0..128).map(|i| (128 - i) as f32).collect();
    let gate_e1_b: Vec<f32> = (0..128).map(|i| (i + 3) as f32).collect();
    let down_e1_a: Vec<f32> = (0..128).map(|i| (i + 2) as f32).collect();
    let down_e1_b: Vec<f32> = (0..128).map(|i| (131 - i) as f32).collect();
    let stack = |first: &[f32], second: &[f32]| -> Vec<f32> {
        first.iter().chain(second).copied().collect()
    };
    let imp_a = dir.join("imp-a.safetensors");
    write_safetensors(
        &imp_a,
        &[
            ("model.layers.0.self_attn.q_proj.weight", vec![64], &q_imp),
            (
                "model.layers.0.mlp.experts.gate_up_proj",
                vec![2, 128],
                &stack(&gate_e0, &gate_e1_a),
            ),
            (
                "model.layers.0.mlp.experts.down_proj",
                vec![2, 128],
                &stack(&down_e0, &down_e1_a),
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
                &stack(&gate_e0, &gate_e1_b),
            ),
            (
                "model.layers.0.mlp.experts.down_proj",
                vec![2, 128],
                &stack(&down_e0, &down_e1_b),
            ),
        ],
    );
    let q_cal = tridiagonal(64, 2.0, 0.5);
    let gate_cal = tridiagonal(128, 2.0, 0.5);
    let down_e0_cal = tridiagonal(128, 2.0, 0.5);
    let down_e1_cal = tridiagonal(128, 2.0, 0.5);
    let mut down_cal = down_e0_cal.clone();
    down_cal.extend_from_slice(&down_e1_cal);
    let cal = dir.join("cal.safetensors");
    write_safetensors(
        &cal,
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
                &down_cal,
            ),
        ],
    );

    let out_a =
        run_quantize_with_stats(dir, &model, &assignments, Some(&imp_a), Some(&cal), "out-a");
    let out_b =
        run_quantize_with_stats(dir, &model, &assignments, Some(&imp_b), Some(&cal), "out-b");
    for out in [&out_a, &out_b] {
        let verified = run_mantle(&["verify"], &[out]);
        assert!(verified.status.success());
    }

    let gate = "model.layers.0.mlp.experts.gate_up_proj";
    let gate_a = decode_output_rows(&out_a, gate, 8, 128);
    let gate_b = decode_output_rows(&out_b, gate, 8, 128);
    assert_eq!(gate_a[..4 * 128], gate_b[..4 * 128]);
    assert_ne!(gate_a[4 * 128..], gate_b[4 * 128..]);
    let down = "model.layers.0.mlp.experts.down_proj";
    let down_a = decode_output_rows(&out_a, down, 8, 128);
    let down_b = decode_output_rows(&out_b, down, 8, 128);
    assert_eq!(down_a[..4 * 128], down_b[..4 * 128]);
    assert_ne!(down_a[4 * 128..], down_b[4 * 128..]);
}

#[test]
fn quantize_stacked_calibration_isolation_and_own_importance() {
    let dir = TempDir::new("mantle-qworkflow-quant-cal");
    let dir = dir.0.as_path();
    let model = dir.join("model.mcf");
    write_container(
        &model,
        &[
            ("model.layers.0.self_attn.q_proj.weight", vec![8, 64]),
            ("model.layers.0.mlp.experts.gate_up_proj", vec![2, 4, 128]),
            ("model.layers.0.mlp.experts.down_proj", vec![2, 4, 128]),
        ],
    );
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
    let gate_imp: Vec<f32> = (0..2 * 128).map(|i| 1.0 + (i % 31) as f32).collect();
    let down_imp: Vec<f32> = (0..2 * 128).map(|i| 1.0 + (i % 29) as f32).collect();
    let imp = dir.join("imp.safetensors");
    write_safetensors(
        &imp,
        &[
            ("model.layers.0.self_attn.q_proj.weight", vec![64], &q_imp),
            (
                "model.layers.0.mlp.experts.gate_up_proj",
                vec![2, 128],
                &gate_imp,
            ),
            (
                "model.layers.0.mlp.experts.down_proj",
                vec![2, 128],
                &down_imp,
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
    let write_cal = |name: &str, down: &[f32]| {
        let path = dir.join(name);
        write_safetensors(
            &path,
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
                    down,
                ),
            ],
        );
        path
    };
    let cal_a = write_cal("cal-a.safetensors", &down_cal_a);
    let cal_b = write_cal("cal-b.safetensors", &down_cal_b);

    let down = "model.layers.0.mlp.experts.down_proj";
    let out_a =
        run_quantize_with_stats(dir, &model, &assignments, Some(&imp), Some(&cal_a), "out-a");
    let out_b =
        run_quantize_with_stats(dir, &model, &assignments, Some(&imp), Some(&cal_b), "out-b");
    let down_a = decode_output_rows(&out_a, down, 8, 128);
    let down_b = decode_output_rows(&out_b, down, 8, 128);
    assert_eq!(
        down_a[..4 * 128],
        down_b[..4 * 128],
        "expert 0 changed when only expert 1 calibration changed"
    );
    assert_ne!(
        down_a[4 * 128..],
        down_b[4 * 128..],
        "expert 1 did not respond to its calibration slice"
    );

    let out_c = run_quantize_with_stats(dir, &model, &assignments, None, Some(&cal_a), "out-c");
    let out_d = run_quantize_with_stats(dir, &model, &assignments, None, Some(&cal_b), "out-d");
    let down_c = decode_output_rows(&out_c, down, 8, 128);
    let down_d = decode_output_rows(&out_d, down, 8, 128);
    assert_eq!(
        down_c[..4 * 128],
        down_d[..4 * 128],
        "calibration-only changed expert 0"
    );
    assert_ne!(
        down_c[4 * 128..],
        down_d[4 * 128..],
        "stacked calibration without importance did not move expert 1"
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
        &["quantize", "--budget", "1GiB", "--methods", "k4"],
        &[&model, &dst],
    );
    assert!(!result.status.success());
    let stderr = String::from_utf8_lossy(&result.stderr);
    assert!(
        stderr.contains("requires a stacked method"),
        "error was: {stderr}"
    );
}

const QWEN4_TINY: &str = concat!(
    env!("CARGO_MANIFEST_DIR"),
    "/../oracle/qwen4_moe/tiny-model/tiny.mcf"
);

fn write_test_tokenizer(dir: &Path) -> PathBuf {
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
    dir.to_path_buf()
}

fn tokenized_qwen4(dir: &Path) -> PathBuf {
    let tokenizer = write_test_tokenizer(&dir.join("tokenizer-dir"));
    let out = dir.join("qwen4-tokenized.mcf");
    let tokenizer_arg = tokenizer.to_string_lossy().into_owned();
    let source = PathBuf::from(QWEN4_TINY);
    let result = run_mantle(
        &[
            "quantize",
            "--method",
            "keep",
            "--tokenizer-dir",
            &tokenizer_arg,
        ],
        &[&source, &out],
    );
    assert!(
        result.status.success(),
        "tokenize embedded model failed: {}",
        String::from_utf8_lossy(&result.stderr)
    );
    out
}

fn sample_text(dir: &Path) -> PathBuf {
    let path = dir.join("text.txt");
    std::fs::write(
        &path,
        "a b a c b d a b a c b d a b a c b d a b a c b d a b a c b d a b a c b d a b a c b d a b a c b d a b a c b d a b a c b d a b a c b d\n",
    )
    .expect("text");
    path
}

fn tensor_dtype(container: &Path, name: &str) -> mcf::DType {
    let file = mcf::File::map(container).expect("map");
    let bytes = file
        .read_metadata_section(mcf::SectionType::TENSOR_INDEX)
        .expect("read index")
        .expect("index section");
    let index = mcf::TensorIndex::parse(&bytes).expect("parse index");
    let position = index.find(name).expect("tensor present");
    index.entry(position).expect("entry").dtype
}

#[test]
fn quantize_rejects_budget_recipe_conflict_before_probing() {
    let dir = TempDir::new("mantle-qworkflow-budget-recipe");
    let dir = dir.0.as_path();
    let model = dir.join("model.mcf");
    write_container(&model, &[("lm_head.weight", vec![8, 64])]);
    let dst = dir.join("out.mcf");
    let result = run_mantle(
        &[
            "quantize",
            "--budget",
            "1MiB",
            "--methods",
            "k4,q8",
            "--recipe",
            "mixed",
        ],
        &[&model, &dst],
    );
    assert!(!result.status.success());
    let stderr = String::from_utf8_lossy(&result.stderr);
    assert!(
        stderr.contains("--budget and --recipe mixed"),
        "error was: {stderr}"
    );
    assert!(
        !stderr.contains("probe"),
        "conflict should fail before probing: {stderr}"
    );
}

#[test]
fn quantize_budget_skips_prediction_head_and_user_kept_rank3() {
    let dir = TempDir::new("mantle-qworkflow-budget-keep");
    let dir = dir.0.as_path();
    let model = tokenized_qwen4(dir);
    let text = sample_text(dir);
    let text_arg = text.to_string_lossy().into_owned();
    let gate = "model.language_model.layers.0.mlp.experts.gate_up_proj";
    let mtp = "mtp.layers.0.mlp.experts.gate_up_proj";

    let out = dir.join("out.mcf");
    let result = run_mantle(
        &[
            "quantize",
            "--budget",
            "1MiB",
            "--methods",
            "nq4-32,q8",
            "--keep",
            "*shared_expert*",
            "--keep",
            "*input_mix_weight_up*",
            "--keep",
            "*ngram_embedding*",
            "--calib-text",
            &text_arg,
            "--calib-tokens",
            "16",
            "--calib-chunk",
            "8",
        ],
        &[&model, &out],
    );
    assert!(
        result.status.success(),
        "budget quantize failed: {}",
        String::from_utf8_lossy(&result.stderr)
    );
    assert!(run_mantle(&["verify"], &[&out]).status.success());
    assert_eq!(tensor_dtype(&out, gate), mcf::DType::Q8);
    assert_eq!(tensor_dtype(&out, mtp), mcf::DType::F32);

    let out_keep = dir.join("out-keep.mcf");
    let result = run_mantle(
        &[
            "quantize",
            "--budget",
            "1MiB",
            "--methods",
            "k4,q8",
            "--keep",
            "*experts*",
            "--keep",
            "*shared_expert*",
            "--keep",
            "*input_mix_weight_up*",
            "--keep",
            "*ngram_embedding*",
            "--calib-text",
            &text_arg,
            "--calib-tokens",
            "16",
            "--calib-chunk",
            "8",
        ],
        &[&model, &out_keep],
    );
    assert!(
        result.status.success(),
        "budget quantize with kept rank3 failed: {}",
        String::from_utf8_lossy(&result.stderr)
    );
    assert_eq!(tensor_dtype(&out_keep, gate), mcf::DType::F32);
    assert_eq!(tensor_dtype(&out_keep, mtp), mcf::DType::F32);
}

#[test]
fn quantize_budget_calibrate_compare_and_aliases_run_end_to_end() {
    use mantle_engine::forward::Model;
    use mantle_engine::loader::{LoadOptions, load_model};

    let dir = TempDir::new("mantle-qworkflow-budget-cal");
    let dir = dir.0.as_path();
    let model = tokenized_qwen4(dir);
    let saved = dir.join("calibration-files");
    let saved_arg = saved.to_string_lossy().into_owned();
    let out = dir.join("out.mcf");
    let result = run_mantle(
        &[
            "q",
            "--budget",
            "1MiB",
            "--methods",
            "nq4-32,q8",
            "--keep",
            "*shared_expert*",
            "--keep",
            "*input_mix_weight_up*",
            "--keep",
            "*ngram_embedding*",
            "--calibrate",
            "--calib-tokens",
            "16",
            "--calib-chunk",
            "8",
            "--corpus",
            "prose",
            "--compare",
            "--save-calibration",
            &saved_arg,
        ],
        &[&model, &out],
    );
    assert!(
        result.status.success(),
        "budget calibrate compare failed: {}",
        String::from_utf8_lossy(&result.stderr)
    );
    assert!(
        String::from_utf8_lossy(&result.stdout).contains("compare mean_kl"),
        "compare output missing"
    );
    assert!(run_mantle(&["verify"], &[&out]).status.success());
    assert!(manifest_contains_calibration(&saved));

    let instance = load_model(&out, 16, &LoadOptions::default()).expect("load quantized model");
    let mut runner = Model::new(instance).expect("model");
    let logits = runner.forward_token(1).expect("forward");
    assert!(logits.iter().all(|value| value.is_finite()));

    for (alias, file) in [("quant", "quant.mcf"), ("quantise", "quantise.mcf")] {
        let alias_out = dir.join(file);
        let result = run_mantle(&[alias, "--method", "keep"], &[&model, &alias_out]);
        assert!(
            result.status.success(),
            "{alias} alias failed: {}",
            String::from_utf8_lossy(&result.stderr)
        );
    }
}

fn manifest_contains_calibration(dir: &Path) -> bool {
    ["importance.safetensors", "calibration.safetensors"]
        .iter()
        .all(|name| dir.join(name).is_file())
}

#[test]
fn saved_capture_rescores_without_text_for_new_methods() {
    let dir = TempDir::new("mantle-qworkflow-resume");
    let dir = &dir.0;
    let model = tokenized_qwen4(dir);
    let text = sample_text(dir);
    let capture = dir.join("rows.safetensors");
    let importance = dir.join("importance.safetensors");
    let calibration = dir.join("calibration.safetensors");
    let fresh = dir.join("fresh.json");
    let replay = dir.join("replay.json");
    let args = [
        "probe",
        "--tokens",
        "16",
        "--rows",
        "4",
        "--expert-rows",
        "2",
    ];
    let run = |args: &[&str], paths: &[&Path]| {
        let result = run_mantle(args, paths);
        assert!(
            result.status.success(),
            "{}",
            String::from_utf8_lossy(&result.stderr)
        );
        result
    };
    run(
        &[&args[..], &["--methods", "nq4-32,q8"]].concat(),
        &[&model, &text, &fresh],
    );
    run(
        &[
            &args[..],
            &[
                "--capture-only",
                "--capture-out",
                capture.to_str().unwrap(),
                "--methods",
                "q8",
                "--importance-out",
                importance.to_str().unwrap(),
                "--calibration-out",
                calibration.to_str().unwrap(),
            ],
        ]
        .concat(),
        &[&model, &text],
    );
    let gate = "model.language_model.layers.0.mlp.experts.gate_up_proj";
    for path in [&importance, &calibration] {
        assert!(
            mcf::SafetensorsFile::open(path)
                .unwrap()
                .tensors
                .contains_key(gate)
        );
    }
    std::fs::remove_file(text).unwrap();
    let rescore = [
        "probe",
        "--capture-in",
        capture.to_str().unwrap(),
        "--methods",
        "nq4-32,q8",
    ];
    let conflict = run_mantle(&rescore, &[&model, &capture]);
    assert!(!conflict.status.success());
    assert!(String::from_utf8_lossy(&conflict.stderr).contains("overlaps"));
    let result = run(&rescore, &[&model, &replay]);
    assert!(!String::from_utf8_lossy(&result.stderr).contains("capturing"));
    assert_eq!(read_json(&fresh), read_json(&replay));

    let other = dir.join("other.mcf");
    std::fs::copy(&model, &other).unwrap();
    let f = std::fs::OpenOptions::new()
        .write(true)
        .open(&other)
        .unwrap();
    f.set_len(f.metadata().unwrap().len() + 1).unwrap();
    assert!(!run_mantle(&rescore, &[&other, &replay]).status.success());
    std::fs::OpenOptions::new()
        .write(true)
        .open(&capture)
        .unwrap()
        .set_len(20)
        .unwrap();
    assert!(!run_mantle(&rescore, &[&model, &replay]).status.success());
    assert_eq!(read_json(&fresh), read_json(&replay));
}

#[test]
fn scoring_failure_leaves_reusable_inputs_and_statistics() {
    let dir = TempDir::new("mantle-qworkflow-score-failure");
    let model = tokenized_qwen4(&dir.0);
    let text = sample_text(&dir.0);
    let rows = dir.0.join("rows");
    let importance = dir.0.join("importance");
    let calibration = dir.0.join("calibration");
    let table = dir.0.join("table.json");
    let invalid = dir.0.join("bad-importance");
    std::fs::write(&invalid, b"not safetensors").unwrap();
    let failed = run_mantle(
        &[
            "probe",
            "--tokens",
            "8",
            "--rows",
            "4",
            "--capture-out",
            rows.to_str().unwrap(),
            "--importance-out",
            importance.to_str().unwrap(),
            "--calibration-out",
            calibration.to_str().unwrap(),
            "--importance",
            invalid.to_str().unwrap(),
        ],
        &[&model, &text, &table],
    );
    assert!(!failed.status.success());
    assert!(!table.exists());
    let retry = run_mantle(
        &[
            "probe",
            "--capture-in",
            rows.to_str().unwrap(),
            "--importance",
            importance.to_str().unwrap(),
            "--calibration",
            calibration.to_str().unwrap(),
            "--methods",
            "nq4-32,q8",
        ],
        &[&model, &table],
    );
    assert!(
        retry.status.success(),
        "{}",
        String::from_utf8_lossy(&retry.stderr)
    );
    assert!(!read_json(&table)["tensors"].as_array().unwrap().is_empty());
}

#[test]
fn q8_capture_requires_cuda_output_scoring() {
    for (backend, score) in [("cpu", "output"), ("cuda", "kl")] {
        let result = run_mantle(
            &[
                "probe",
                "--backend",
                backend,
                "--score",
                score,
                "--capture-precision",
                "q8",
                "model.mcf",
                "sample.txt",
                "probe.json",
            ],
            &[],
        );
        let err = String::from_utf8_lossy(&result.stderr);
        assert!(!result.status.success());
        assert!(
            err.contains("requires --backend cuda --score output"),
            "{err}"
        );
    }
}

#[cfg(feature = "cuda")]
#[test]
fn cuda_probe_captures_dense_and_stacked_expert_inputs() {
    let dir = TempDir::new("mantle-qworkflow-cuda");
    let model = tokenized_qwen4(&dir.0);
    let text = sample_text(&dir.0);
    let probe = |backend: &str, precision: &str| {
        let label = format!("{backend}-{precision}");
        let table = dir.0.join(format!("{label}.json"));
        let importance = dir.0.join(format!("{label}.importance"));
        let calibration = dir.0.join(format!("{label}.calibration"));
        let capture = dir.0.join(format!("{label}.rows"));
        let result = run_mantle(
            &[
                "probe",
                "--backend",
                backend,
                "--capture-precision",
                precision,
                "--capture-out",
                capture.to_str().unwrap(),
                "--tokens",
                "9",
                "--chunk",
                "4",
                "--rows",
                "4",
                "--methods",
                "nq4-32,q8",
                "--importance-out",
                importance.to_str().unwrap(),
                "--calibration-out",
                calibration.to_str().unwrap(),
            ],
            &[&model, &text, &table],
        );
        assert!(
            result.status.success(),
            "{backend}: {}",
            String::from_utf8_lossy(&result.stderr)
        );
        if precision == "q8" {
            assert!(String::from_utf8_lossy(&result.stderr).contains("Q8 expert layers on CUDA"));
            let replay = dir.0.join("replay.json");
            let cpu = run_mantle(
                &[
                    "probe",
                    "--capture-in",
                    capture.to_str().unwrap(),
                    "--methods",
                    "nq4-32,q8",
                ],
                &[&model, &replay],
            );
            assert!(
                cpu.status.success(),
                "{}",
                String::from_utf8_lossy(&cpu.stderr)
            );
            assert_eq!(read_json(&table), read_json(&replay));
        }
        [importance, calibration].map(|path| mcf::SafetensorsFile::open(path).unwrap())
    };
    let cpu = probe("cpu", "source");
    let cuda = probe("cuda", "source");
    let q8 = probe("cuda", "q8");
    for cuda in [&cuda, &q8] {
        assert_eq!(cuda[1].metadata["rows:lm_head.weight"], "9");
        for (reference, actual) in cpu.iter().zip(cuda) {
            let coverage = |file: &mcf::SafetensorsFile| {
                let mut tensors = std::collections::BTreeMap::new();
                for (name, tensor) in &file.tensors {
                    let rows = file.metadata.get(&format!("rows:{name}")).cloned();
                    tensors.insert(name.clone(), (tensor.shape.clone(), rows));
                }
                for (key, source) in &file.metadata {
                    if let Some(name) = key.strip_prefix("alias:") {
                        tensors.insert(name.to_owned(), tensors[source].clone());
                    }
                }
                tensors
            };
            assert_eq!(coverage(reference), coverage(actual));
            for name in [
                "lm_head.weight",
                "model.language_model.layers.0.linear_attn.in_proj_qkv.weight",
                "model.language_model.layers.0.mlp.shared_expert_gate.weight",
                "model.language_model.layers.0.mlp.experts.gate_up_proj",
            ] {
                let values = |file: &mcf::SafetensorsFile| {
                    let source = file
                        .metadata
                        .get(&format!("alias:{name}"))
                        .map_or(name, String::as_str);
                    let t = &file.tensors[source];
                    let mut bytes = vec![0; t.size() as usize];
                    file.read_at(t.start, &mut bytes).unwrap();
                    bytes
                        .as_chunks::<4>()
                        .0
                        .iter()
                        .map(|&b| f32::from_le_bytes(b))
                        .collect::<Vec<_>>()
                };
                let want = values(reference);
                let got = values(actual);
                assert_eq!(want.len(), got.len());
                let scale = want.iter().map(|v| v * v).sum::<f32>().sqrt();
                let diff = want
                    .iter()
                    .zip(got)
                    .map(|(x, y)| (x - y).powi(2))
                    .sum::<f32>()
                    .sqrt();
                eprintln!("{name}: residual {diff}, zero input {scale}");
                assert!(diff < 0.02 * scale);
            }
        }
    }
}

#[test]
fn probe_allocate_quantize_pipeline_calibrates_and_loads_stacked_experts() {
    use mantle_engine::forward::Model;
    use mantle_engine::loader::{LoadOptions, load_model};
    use mantle_engine::runtime::{MoEExperts, StackedMat};

    let dir = TempDir::new("mantle-qworkflow-pipeline");
    let dir = dir.0.as_path();
    let source = tokenized_qwen4(dir);
    let result = run_mantle(
        &["quantize", "--method", "keep", "--split-size", "512KiB"],
        &[&source, &dir.join("split.mcf")],
    );
    assert!(
        result.status.success(),
        "{}",
        String::from_utf8_lossy(&result.stderr)
    );
    let model = std::fs::read_dir(dir)
        .unwrap()
        .map(|entry| entry.unwrap().path())
        .find(|p| {
            p.file_name()
                .unwrap()
                .to_string_lossy()
                .starts_with("split-00001-of-")
        })
        .expect("split primary");
    let probe = dir.join("probe.json");
    let importance = dir.join("importance.safetensors");
    let calibration = dir.join("calibration.safetensors");
    let imp_arg = importance.to_string_lossy().into_owned();
    let cal_arg = calibration.to_string_lossy().into_owned();
    let result = run_mantle(
        &[
            "probe",
            "--tokens",
            "16",
            "--rows",
            "4",
            "--corpus",
            "prose",
            "--methods",
            "nq4-32,nq4-64,q8",
            "--importance-out",
            &imp_arg,
            "--calibration-out",
            &cal_arg,
        ],
        &[&model, &probe],
    );
    assert!(
        result.status.success(),
        "probe failed: {}",
        String::from_utf8_lossy(&result.stderr)
    );
    let table = read_json(&probe);
    assert!(
        !table["off_route"]
            .as_array()
            .expect("off_route array")
            .is_empty(),
        "the sample should leave some experts on off-route rows"
    );
    let gate = "model.language_model.layers.0.mlp.experts.gate_up_proj";
    let row = table["tensors"]
        .as_array()
        .expect("tensors")
        .iter()
        .find(|row| row["name"] == gate)
        .expect("probe scored gate_up stack");
    assert_eq!(row["shape"], serde_json::json!([8, 32, 64]));
    assert!(row["candidates"].get("nq4-32").is_some());

    let imp_file = mcf::SafetensorsFile::open(&importance).expect("importance file");
    assert_eq!(imp_file.tensors[gate].shape, vec![8, 64]);
    let cal_file = mcf::SafetensorsFile::open(&calibration).expect("calibration file");
    assert_eq!(cal_file.tensors[gate].shape, vec![64, 64]);

    let assignments = dir.join("assignments.json");
    let model_arg = model.to_string_lossy().into_owned();
    let result = run_mantle(
        &[
            "allocate",
            "--budget-bytes",
            "1000000",
            "--model",
            &model_arg,
            "--keep",
            "*shared_expert*",
            "--keep",
            "*input_mix_weight_up*",
            "--keep",
            "*ngram_embedding*",
        ],
        &[&probe, &assignments],
    );
    assert!(
        result.status.success(),
        "allocate failed: {}",
        String::from_utf8_lossy(&result.stderr)
    );
    let assigned = read_json(&assignments);
    let method = assigned["tensors"][gate].as_str().expect("gate assignment");
    assert!(
        method == "q8" || method.starts_with("nq4-"),
        "gate got {method}"
    );
    assert_eq!(
        assigned["tensors"]["mtp.layers.0.mlp.experts.gate_up_proj"],
        "keep"
    );

    let out = run_quantize_with_stats(
        dir,
        &model,
        &assignments,
        Some(&importance),
        Some(&calibration),
        "out",
    );
    assert!(run_mantle(&["verify"], &[&out]).status.success());
    let instance = load_model(&out, 16, &LoadOptions::default()).expect("load output");
    let quantized_stacks = instance
        .layers
        .iter()
        .filter(|layer| {
            matches!(
                layer.moe.as_ref().map(|block| &block.experts),
                Some(MoEExperts::Stacked(stacked))
                    if matches!(stacked.gate_up, StackedMat::Quant(_))
            )
        })
        .count();
    assert!(quantized_stacks > 0);
    let mut runner = Model::new(instance).expect("model");
    let logits = runner.forward_token(3).expect("forward");
    assert!(logits.iter().all(|value| value.is_finite()));
}

#[test]
fn quantize_budget_and_calibrate_use_tokenizer_dir_on_a_bare_container() {
    let dir = TempDir::new("mantle-qworkflow-tokenizer-dir");
    let dir = dir.0.as_path();
    let source = PathBuf::from(QWEN4_TINY);
    let tokenizer = write_test_tokenizer(&dir.join("tokenizer-dir"));
    let tokenizer_arg = tokenizer.to_string_lossy().into_owned();
    let text = sample_text(dir);
    let text_arg = text.to_string_lossy().into_owned();

    let budget_out = dir.join("budget.mcf");
    let result = run_mantle(
        &[
            "quantize",
            "--budget",
            "1MiB",
            "--methods",
            "nq4-32,q8",
            "--keep",
            "*shared_expert*",
            "--keep",
            "*input_mix_weight_up*",
            "--keep",
            "*ngram_embedding*",
            "--tokenizer-dir",
            &tokenizer_arg,
            "--calib-text",
            &text_arg,
            "--calib-tokens",
            "16",
            "--calib-chunk",
            "8",
        ],
        &[&source, &budget_out],
    );
    assert!(
        result.status.success(),
        "budget with --tokenizer-dir failed: {}",
        String::from_utf8_lossy(&result.stderr)
    );
    assert!(run_mantle(&["verify"], &[&budget_out]).status.success());

    let cal_out = dir.join("calibrate.mcf");
    let result = run_mantle(
        &[
            "quantize",
            "--method",
            "keep",
            "--calibrate",
            "--tokenizer-dir",
            &tokenizer_arg,
            "--calib-text",
            &text_arg,
            "--calib-tokens",
            "16",
        ],
        &[&source, &cal_out],
    );
    assert!(
        result.status.success(),
        "calibrate with --tokenizer-dir failed: {}",
        String::from_utf8_lossy(&result.stderr)
    );
    assert!(run_mantle(&["verify"], &[&cal_out]).status.success());
}

#[test]
fn quantize_tokenizer_dir_accepts_a_tiktoken_model_only_directory() {
    let dir = TempDir::new("mantle-qworkflow-tiktoken-dir");
    let dir = dir.0.as_path();
    let source = PathBuf::from(QWEN4_TINY);
    let tokenizer = dir.join("tokenizer-dir");
    std::fs::create_dir_all(&tokenizer).expect("tokenizer dir");
    std::fs::write(tokenizer.join("tiktoken.model"), b"IQ== 0\nIg== 1\n").expect("rank file");
    let tokenizer_arg = tokenizer.to_string_lossy().into_owned();
    let out = dir.join("out.mcf");
    let result = run_mantle(
        &[
            "quantize",
            "--method",
            "keep",
            "--tokenizer-dir",
            &tokenizer_arg,
        ],
        &[&source, &out],
    );
    assert!(
        result.status.success(),
        "tiktoken-only tokenizer dir failed: {}",
        String::from_utf8_lossy(&result.stderr)
    );
    let file = mcf::File::map(&out).expect("map");
    assert!(file.section(mcf::SectionType::TIKTOKEN_MODEL).is_some());
}

#[test]
fn uniform_quantize_keeps_inkling_float_read_controls() {
    use mantle_engine::loader::{LoadOptions, load_model};

    let dir = TempDir::new("mantle-qworkflow-inkling");
    let dir = dir.0.as_path();
    let source =
        PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../oracle/inkling/tiny-model/tiny.mcf");
    let out = dir.join("out.mcf");
    let result = run_mantle(&["quantize", "--method", "nq4-32"], &[&source, &out]);
    assert!(
        result.status.success(),
        "inkling quantize failed: {}",
        String::from_utf8_lossy(&result.stderr)
    );
    assert!(run_mantle(&["verify"], &[&out]).status.success());
    for name in [
        "model.llm.layers.5.attn.k_sconv.static_w",
        "model.llm.layers.5.attn.v_sconv.static_w",
        "model.llm.layers.5.attn.q_l2_clip.scale",
        "model.llm.layers.5.attn.rel_l2_clip.scale",
        "model.llm.layers.5.attn.rel_logits_proj.proj",
        "model.llm.attn_res.attn_queries.4",
        "model.llm.middle_cycle_cross_pass_queries",
        "model.llm.middle_cycle_cross_pass_kv_queries",
    ] {
        assert_eq!(tensor_dtype(&out, name), mcf::DType::F32, "{name}");
    }
    load_model(&out, 0, &LoadOptions::default()).expect("quantized Inkling must load");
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
        let visible = ["pull", "inspect", "compare"]
            .iter()
            .filter(|name| commands.contains(&format!("  {name}")))
            .count();
        assert_eq!(
            visible, 3,
            "help missed visible container/pull tools: {commands}"
        );
        let hidden = ["probe", "allocate", "trace"]
            .iter()
            .filter(|name| commands.contains(&format!("  {name}")));
        let count = hidden.count();
        if args.as_slice() == ["--help"] {
            assert_eq!(count, 0, "default help leaked engine tools: {commands}");
        } else {
            assert_eq!(count, 3, "all help missed engine tools: {commands}");
        }
    }
    let quant = run_mantle(&["q", "--help", "--all"], &[]);
    assert!(quant.status.success());
    let text = String::from_utf8_lossy(&quant.stdout);
    assert!(text.contains("--budget <SIZE>"));
    assert!(text.contains("--calibrate"));
    assert!(text.contains("--methods"));
    assert!(text.contains("--backend"));
    assert!(text.contains("--calib-rows"));
    assert!(!text.contains("Rank-3 expert stacks are coded without it"));
    let version = run_mantle(&["-v"], &[]);
    assert!(version.status.success());
    assert_eq!(
        String::from_utf8_lossy(&version.stdout).trim(),
        format!("mantle {}", mantle_app::VERSION)
    );
}

#[test]
fn quantize_stacked_q8_loads_and_runs_forward() {
    use mantle_engine::forward::Model;
    use mantle_engine::loader::{LoadOptions, load_model};

    let dir = TempDir::new("mantle-qworkflow-stacked-q8");
    let dir = dir.0.as_path();
    let src = Path::new(QWEN4_TINY);
    let out = dir.join("qwen4-q8.mcf");
    let result = run_mantle(
        &["quantize", "--method", "q8", "--only", "*gate_up_proj"],
        &[src, &out],
    );
    assert!(
        result.status.success(),
        "q8 quantize on rank-3 stacked MoE failed: {}",
        String::from_utf8_lossy(&result.stderr)
    );
    let instance = load_model(&out, 16, &LoadOptions::default()).expect("load q8 stacked MoE");
    let q8_stacks = instance
        .layers
        .iter()
        .filter_map(|layer| layer.moe.as_ref())
        .filter(|moe| {
            matches!(
                &moe.experts,
                mantle_engine::runtime::MoEExperts::Stacked(s)
                    if matches!(&s.gate_up, mantle_engine::runtime::StackedMat::Quant(gu) if gu.dtype == mcf::DType::Q8)
            )
        })
        .count();
    assert!(q8_stacks > 0, "expected q8 stacked expert layers");

    let ref_instance = load_model(src, 16, &LoadOptions::default()).expect("load ref");
    let mut ref_model = Model::new(ref_instance).expect("ref model");
    let mut q8_model = Model::new(instance).expect("q8 model");
    let mut max_diff = 0.0f32;
    let mut ref_last = Vec::new();
    for id in [1i32, 2, 3] {
        let r = ref_model.forward_token(id).expect("ref forward");
        let q = q8_model.forward_token(id).expect("q8 forward");
        for (a, b) in r.iter().zip(&q) {
            max_diff = max_diff.max((a - b).abs());
        }
        ref_last = r;
    }
    let wrong_last = ref_model.forward_token(9).expect("wrong forward");
    let wrong_diff = ref_last
        .iter()
        .zip(&wrong_last)
        .map(|(a, b)| (a - b).abs())
        .fold(0.0f32, f32::max);
    assert!(
        max_diff < 0.25 && max_diff * 5.0 < wrong_diff,
        "q8 stacked MoE logits drifted: max_diff={max_diff:.4e}, wrong_diff={wrong_diff:.4e}"
    );
}

#[test]
fn quantize_calibrate_streams_only_target_tensors_and_cleans_up_spools() {
    let dir = TempDir::new("mantle-qworkflow-stream-calib");
    let dir = dir.0.as_path();
    let src = tokenized_qwen4(dir);
    let text = sample_text(dir);
    let out = dir.join("qwen4-stream-calib.mcf");

    let text_arg = text.to_string_lossy().into_owned();
    let result = run_mantle(
        &[
            "quantize",
            "--method",
            "nq4-32",
            "--calibrate",
            "--keep",
            "lm_head.weight",
            "--keep",
            "*.embed_tokens.weight",
            "--calib-text",
            &text_arg,
            "--calib-tokens",
            "32",
            "--calib-chunk",
            "16",
            "--backend",
            "cpu",
        ],
        &[&src, &out],
    );
    assert!(
        result.status.success(),
        "streamed quantize --calibrate failed: {}",
        String::from_utf8_lossy(&result.stderr)
    );
    assert_eq!(
        tensor_dtype(&out, "lm_head.weight"),
        tensor_dtype(&src, "lm_head.weight")
    );
    assert_eq!(
        tensor_dtype(
            &out,
            "model.language_model.layers.0.linear_attn.in_proj_qkv.weight"
        ),
        mcf::nq_dtype(32).expect("nq4-32 dtype")
    );
    let leftover_spools: Vec<_> = std::fs::read_dir(dir)
        .expect("read dir")
        .filter_map(Result::ok)
        .filter(|e| {
            e.file_name()
                .to_string_lossy()
                .starts_with(".mantle-calib-spool-")
        })
        .collect();
    assert!(
        leftover_spools.is_empty(),
        "expected transient spool dirs to be cleaned up, found {leftover_spools:?}"
    );
}

#[test]
fn quantize_calibrate_skips_the_pass_when_every_target_is_a_lookup_table() {
    let dir = TempDir::new("mantle-qworkflow-lookup-only-calib");
    let dir = dir.0.as_path();
    let src = tokenized_qwen4(dir);
    let text = sample_text(dir);
    let out = dir.join("qwen4-shards.mcf");
    let shard = "model.language_model.layers.1.ple.ple_embedding.ngram_embedding.shard_0.weight";

    let text_arg = text.to_string_lossy().into_owned();
    let result = run_mantle(
        &[
            "quantize",
            "--only",
            "*ngram_embedding.shard_*",
            "--method",
            "nq4-32",
            "--calibrate",
            "--calib-text",
            &text_arg,
            "--calib-tokens",
            "32",
            "--backend",
            "cpu",
        ],
        &[&src, &out],
    );
    let stderr = String::from_utf8_lossy(&result.stderr);
    assert!(result.status.success(), "quantize failed: {stderr}");
    assert!(
        stderr.contains("skipping the calibration pass"),
        "expected the skip diagnostic: {stderr}"
    );
    assert!(
        !stderr.contains("probe: loading") && !stderr.contains("probe: capturing"),
        "the model was loaded for a no-op calibration pass: {stderr}"
    );
    assert_eq!(
        tensor_dtype(&out, shard),
        mcf::nq_dtype(32).expect("nq4-32 dtype")
    );
}
