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
            .flat_map(|i| ((i as f32) * 0.03).sin().to_le_bytes())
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

#[test]
fn quantize_stacked_tensor_uses_slice_importance_and_calibration() {
    let dir = TempDir::new("mantle-qworkflow-quant");
    let dir = dir.0.as_path();
    let model = dir.join("model.mcf");
    let tensors = [
        ("model.layers.0.self_attn.q_proj.weight", vec![8, 64]),
        ("model.layers.0.mlp.experts.gate_up_proj", vec![2, 4, 32]),
        ("model.layers.0.mlp.experts.down_proj", vec![2, 4, 32]),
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

    let importance = dir.join("importance.safetensors");
    let ones64 = vec![1.0f32; 64];
    let ones_stack = vec![1.0f32; 2 * 32];
    write_safetensors(
        &importance,
        &[
            ("model.layers.0.self_attn.q_proj.weight", vec![64], &ones64),
            (
                "model.layers.0.mlp.experts.gate_up_proj",
                vec![2, 32],
                &ones_stack,
            ),
            (
                "model.layers.0.mlp.experts.down_proj",
                vec![2, 32],
                &ones_stack,
            ),
        ],
    );
    let calibration = dir.join("calibration.safetensors");
    let ones64x64 = vec![1.0f32; 64 * 64];
    let ones32x32 = vec![1.0f32; 32 * 32];
    let ones32x32x2 = vec![1.0f32; 2 * 32 * 32];
    write_safetensors(
        &calibration,
        &[
            (
                "model.layers.0.self_attn.q_proj.weight",
                vec![64, 64],
                &ones64x64,
            ),
            (
                "model.layers.0.mlp.experts.gate_up_proj",
                vec![32, 32],
                &ones32x32,
            ),
            (
                "model.layers.0.mlp.experts.down_proj",
                vec![2, 32, 32],
                &ones32x32x2,
            ),
        ],
    );
    let dst = dir.join("out.mcf");
    let mut command = Command::new(env!("CARGO_BIN_EXE_mantle"));
    command
        .args(["quantize", "--method", "keep", "--input"])
        .arg(&model)
        .arg("--output")
        .arg(&dst)
        .arg("--assignments")
        .arg(&assignments)
        .arg("--importance")
        .arg(&importance)
        .arg("--calibration")
        .arg(&calibration);
    for (key, _) in std::env::vars() {
        if key.starts_with("MANTLE_") {
            command.env_remove(key);
        }
    }
    let result = command.output().expect("run quantize");
    assert!(
        result.status.success(),
        "quantize assignments failed: {}",
        String::from_utf8_lossy(&result.stderr)
    );
    let verified = run_mantle(&["verify"], &[&dst]);
    assert!(
        verified.status.success(),
        "verify failed: {}",
        String::from_utf8_lossy(&verified.stderr)
    );
    let file = mcf::File::open(&dst).expect("open output");
    let section = file
        .section(mcf::SectionType::TENSOR_INDEX)
        .expect("index section");
    let bytes = file.read_section(section).expect("index bytes");
    let index = mcf::TensorIndex::parse(&bytes).expect("parse index");
    for (name, shape) in tensors {
        let position = index.find(name).expect("tensor present");
        let entry = index.entry(position).expect("entry");
        assert_eq!(entry.dtype, mcf::nq_dtype(32).expect("nq4-32"));
        assert_eq!(
            index.shape(position).expect("shape"),
            shape.iter().map(|&d| d as u64).collect::<Vec<_>>()
        );
    }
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
    let version = run_mantle(&["-v"], &[]);
    assert!(version.status.success());
    assert!(String::from_utf8_lossy(&version.stdout).contains("mantle"));
}
