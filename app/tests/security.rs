//! Adversarial app, template, engine-config, and CLI security tests.

use std::fs;
use std::process::Command;

use mantle_app::template::resolve::resolve_chat_template;
use mantle_app::template::{Engine, Message, RenderOptions, Value, render};
use mantle_engine::loader::{LoadOptions, load_model};
use mcf::{
    DType, SectionType, TENSOR_INDEX_VERSION, TensorIndexRecord, Writer,
    encode_tensor_index_section,
};

#[test]
fn untrusted_container_chat_template_never_reads_local_files() {
    let secret = std::env::temp_dir().join(format!("mantle-sec-secret-{}.txt", std::process::id()));
    fs::write(&secret, "TOP_SECRET_CREDENTIAL_VALUE").expect("write secret");
    let path_str = secret.to_str().expect("utf8 path");

    // When the path arrives via `tokenizer_template` (from an MCF container),
    // it MUST stay literal and NEVER be read from disk.
    let resolved = resolve_chat_template("", path_str, "qwen3", b"");
    assert_eq!(resolved.source, "tokenizer_config");
    assert_eq!(resolved.template, path_str);
    assert!(!resolved.template.contains("TOP_SECRET_CREDENTIAL_VALUE"));

    // Explicit CLI `--chat-template` override still reads a local file.
    let cli_resolved = resolve_chat_template(path_str, "", "qwen3", b"");
    assert_eq!(cli_resolved.source, "flag:file");
    assert_eq!(cli_resolved.template, "TOP_SECRET_CREDENTIAL_VALUE");

    let _ = fs::remove_file(&secret);
}

#[test]
fn jinja_loop_bomb_is_stopped_by_fuel_limit() {
    let messages = vec![Message {
        role: "user".to_string(),
        content: Some(Value::String("hi".to_string())),
        ..Default::default()
    }];
    let bomb = "{% for i in range(1000) %}{% for j in range(1000) %}x{% endfor %}{% endfor %}";
    let err = render(&RenderOptions {
        template: bomb,
        arch: "qwen3",
        bos_token: "",
        eos_token: "",
        add_bos: false,
        add_generation_prompt: true,
        disable_thinking: false,
        messages: &messages,
        tools: &[],
        today: Some("2026-12-05"),
        reasoning_effort: None,
        engine: Engine::Jinja,
    })
    .expect_err("loop bomb must hit fuel limit");
    assert!(
        err.to_string().contains("fuel") || err.to_string().contains("out of"),
        "{err}"
    );
}

#[test]
fn jinja_output_bomb_is_stopped_by_size_limit() {
    let messages = vec![Message {
        role: "user".to_string(),
        content: Some(Value::String("hi".to_string())),
        ..Default::default()
    }];
    // Exponential string doubling: 2^25 bytes = 32 MiB > 16 MiB cap.
    let bomb = "{% set ns = namespace(s='aaaaaaaaaaaaaaaa') %}{% for i in range(22) %}{% set ns.s = ns.s ~ ns.s %}{% endfor %}{{ ns.s }}";
    let err = render(&RenderOptions {
        template: bomb,
        arch: "qwen3",
        bos_token: "",
        eos_token: "",
        add_bos: false,
        add_generation_prompt: true,
        disable_thinking: false,
        messages: &messages,
        tools: &[],
        today: Some("2026-12-05"),
        reasoning_effort: None,
        engine: Engine::Jinja,
    })
    .expect_err("output bomb must hit byte cap");
    assert!(
        err.to_string().contains("limit") || err.to_string().contains("fuel"),
        "{err}"
    );
}

#[test]
fn oversized_chat_template_is_rejected() {
    let huge = "x".repeat(300 * 1024);
    let err = render(&RenderOptions {
        template: &huge,
        arch: "qwen3",
        bos_token: "",
        eos_token: "",
        add_bos: false,
        add_generation_prompt: true,
        disable_thinking: false,
        messages: &[],
        tools: &[],
        today: Some("2026-12-05"),
        reasoning_effort: None,
        engine: Engine::Jinja,
    })
    .expect_err("oversized template must fail");
    assert!(err.to_string().contains("limit"), "{err}");
}

#[test]
fn hostile_hf_config_layer_bomb_is_rejected_before_allocating() {
    let path =
        std::env::temp_dir().join(format!("mantle-sec-layer-bomb-{}.mcf", std::process::id()));
    let mut writer = Writer::new(fs::File::create(&path).expect("create")).expect("writer");
    let cfg = br#"{
        "model_type": "llama",
        "architectures": ["LlamaForCausalLM"],
        "hidden_size": 64,
        "intermediate_size": 128,
        "num_hidden_layers": 1000000000,
        "num_attention_heads": 4,
        "num_key_value_heads": 4,
        "vocab_size": 32,
        "max_position_embeddings": 128,
        "rms_norm_eps": 1e-5
    }"#;
    writer
        .write_section(SectionType::HF_CONFIG_JSON, 1, cfg)
        .expect("cfg");
    let mut td = writer
        .begin_section(SectionType::TENSOR_DATA, 1)
        .expect("td");
    let off = td.current_abs_offset().expect("off");
    td.write_all(&[0u8; 16]).expect("data");
    td.end().expect("end");
    let idx = encode_tensor_index_section(&[TensorIndexRecord {
        name: "dummy".to_string(),
        dtype: DType::F32,
        shape: vec![4],
        shard_index: 0,
        data_off: off,
        data_size: 16,
    }])
    .expect("idx");
    writer
        .write_section(SectionType::TENSOR_INDEX, TENSOR_INDEX_VERSION, &idx)
        .expect("write idx");
    writer.finalise().expect("finalise");

    let err = load_model(&path, 128, &LoadOptions::default())
        .err()
        .expect("must reject 1B layers");
    assert!(err.to_string().contains("exceeds limit"), "{err}");
    let _ = fs::remove_file(&path);
}

#[test]
fn oversized_metadata_section_is_rejected_before_heap_allocation() {
    let root = std::env::temp_dir().join(format!("mantle-sec-metadata-{}", std::process::id()));
    let _ = fs::remove_dir_all(&root);
    fs::create_dir_all(&root).expect("dir");
    let model = root.join("huge-config.mcf");
    let mut writer = Writer::new(fs::File::create(&model).expect("create")).expect("writer");
    let mut td = writer
        .begin_section(SectionType::TENSOR_DATA, 1)
        .expect("td");
    let off = td.current_abs_offset().expect("off");
    td.write_all(&[0u8; 4]).expect("data");
    td.end().expect("end");
    let idx = encode_tensor_index_section(&[TensorIndexRecord {
        name: "w".to_string(),
        dtype: DType::F32,
        shape: vec![1],
        shard_index: 0,
        data_off: off,
        data_size: 4,
    }])
    .expect("idx");
    writer
        .write_section(SectionType::TENSOR_INDEX, TENSOR_INDEX_VERSION, &idx)
        .expect("idx section");
    let huge = vec![b' '; (16usize << 20) + 8];
    writer
        .write_section(SectionType::HF_CONFIG_JSON, 1, &huge)
        .expect("huge config");
    writer.finalise().expect("finalise");

    let probe = root.join("probe.json");
    fs::write(
        &probe,
        serde_json::json!({"model": model.display().to_string(), "tensors": []}).to_string(),
    )
    .expect("probe json");
    let out = root.join("out.json");
    let output = Command::new(env!("CARGO_BIN_EXE_mantle"))
        .args(["allocate", "--budget-bytes", "100"])
        .arg(&probe)
        .arg(&out)
        .output()
        .expect("run allocate");
    assert!(!output.status.success());
    let stderr = String::from_utf8_lossy(&output.stderr);
    assert!(
        stderr.contains("maximum allowed size"),
        "oversized metadata was not bounded: {stderr}"
    );
    let _ = fs::remove_dir_all(&root);
}

#[test]
fn inspect_sanitizes_ansi_escape_sequences_in_untrusted_metadata() {
    let path = std::env::temp_dir().join(format!("mantle-sec-ansi-{}.mcf", std::process::id()));
    let mut writer = Writer::new(fs::File::create(&path).expect("create")).expect("writer");
    let cfg = br#"{"model_type":"evil\u001b]52;c;ZWNobw==\u0007qwen3"}"#;
    writer
        .write_section(SectionType::HF_CONFIG_JSON, 1, cfg)
        .expect("cfg");
    writer.finalise().expect("finalise");

    let output = Command::new(env!("CARGO_BIN_EXE_mantle"))
        .args(["inspect", path.to_str().unwrap()])
        .output()
        .expect("run mantle inspect");
    assert!(
        output.status.success(),
        "{:?}",
        String::from_utf8_lossy(&output.stderr)
    );
    let stdout = String::from_utf8_lossy(&output.stdout);
    assert!(
        !stdout.contains('\x1b'),
        "raw ESC leaked to stdout: {stdout:?}"
    );
    assert!(
        !stdout.contains('\x07'),
        "raw BEL leaked to stdout: {stdout:?}"
    );
    assert!(stdout.contains("\\x1b"), "expected escaped ESC: {stdout:?}");
    let _ = fs::remove_file(&path);
}

#[test]
fn cli_pack_sign_verify_and_tamper_detection_end_to_end() {
    let root = std::env::temp_dir().join(format!("mantle-sec-e2e-sign-{}", std::process::id()));
    let _ = fs::remove_dir_all(&root);
    let ckpt = root.join("ckpt");
    fs::create_dir_all(&ckpt).expect("mkdir ckpt");

    // Minimal valid safetensors + config + tokenizer_config.
    let header = r#"{"w":{"dtype":"F32","shape":[4],"data_offsets":[0,16]}}"#;
    let mut st = (header.len() as u64).to_le_bytes().to_vec();
    st.extend_from_slice(header.as_bytes());
    st.extend_from_slice(&[0u8; 16]);
    fs::write(ckpt.join("model.safetensors"), &st).expect("write st");
    fs::write(ckpt.join("config.json"), br#"{"model_type":"qwen3"}"#).expect("write cfg");
    fs::write(
        ckpt.join("tokenizer_config.json"),
        br#"{"chat_template":"{{ messages }}"}"#,
    )
    .expect("write tok cfg");

    let bin = env!("CARGO_BIN_EXE_mantle");
    let mcf_path = root.join("model.mcf");

    // 1) Pack with provenance metadata -> emits 0x0108 AuxData integrity.v1.
    let pack = Command::new(bin)
        .args([
            "pack",
            ckpt.to_str().unwrap(),
            mcf_path.to_str().unwrap(),
            "--source-repo",
            "example/tiny-qwen3",
            "--source-rev",
            "0123456789abcdef0123456789abcdef01234567",
        ])
        .output()
        .expect("pack");
    assert!(
        pack.status.success(),
        "pack failed: {}",
        String::from_utf8_lossy(&pack.stderr)
    );

    // 2) Write OpenSSL-format RFC 8410 Ed25519 PEM keypair + sign detached bundle.
    let priv_pem = root.join("pub.pem");
    let pub_pem = root.join("pub.pub.pem");
    fs::write(
        &priv_pem,
        "-----BEGIN PRIVATE KEY-----\n\
         MC4CAQAwBQYDK2VwBCIEINTuctv5E1hK1bbY8fdp+K06/nwoy/HU++CXqI9EdVhC\n\
         -----END PRIVATE KEY-----\n",
    )
    .expect("write priv pem");
    fs::write(
        &pub_pem,
        "-----BEGIN PUBLIC KEY-----\n\
         MCowBQYDK2VwAyEAGb9ECWmEzf6FQbrBZ9w7lshQhqowtrbLDFw4rXAxZuE=\n\
         -----END PUBLIC KEY-----\n",
    )
    .expect("write pub pem");

    let sign = Command::new(bin)
        .args([
            "sign",
            mcf_path.to_str().unwrap(),
            "--key",
            priv_pem.to_str().unwrap(),
        ])
        .output()
        .expect("sign");
    assert!(
        sign.status.success(),
        "sign failed: {}",
        String::from_utf8_lossy(&sign.stderr)
    );

    // 3) Verify with public key + SHA-256 + JSON output.
    let verify = Command::new(bin)
        .args([
            "verify",
            mcf_path.to_str().unwrap(),
            "--require-integrity",
            "--sha256",
            "--audit-template",
            "--key",
            pub_pem.to_str().unwrap(),
            "--json",
        ])
        .output()
        .expect("verify");
    assert!(
        verify.status.success(),
        "verify failed: {}",
        String::from_utf8_lossy(&verify.stderr)
    );
    let parsed: serde_json::Value =
        serde_json::from_slice(&verify.stdout).expect("valid json report");
    assert_eq!(parsed["report"]["status"], "verified_full");
    assert_eq!(parsed["signature_verified"], true);
    assert_eq!(
        parsed["report"]["provenance"]["source_repo"],
        "example/tiny-qwen3"
    );
    // Provenance is outside the integrity root and the signature, so even a
    // fully verified, signed file must not present it as verified.
    assert_eq!(parsed["provenance_verified"], false);
    let verify_text = Command::new(bin)
        .args([
            "verify",
            mcf_path.to_str().unwrap(),
            "--key",
            pub_pem.to_str().unwrap(),
        ])
        .output()
        .expect("verify text");
    let text = String::from_utf8_lossy(&verify_text.stdout);
    assert!(text.contains("Signature:  OK"), "{text}");
    assert!(
        text.contains("Source:     example/tiny-qwen3 (unverified)"),
        "{text}"
    );

    // 4) Flip 1 byte in TensorData -> verify MUST fail!
    let opened = mcf::File::open(&mcf_path).expect("open");
    let td_off = opened.section(SectionType::TENSOR_DATA).unwrap().offset as usize;
    let mut tampered = fs::read(&mcf_path).expect("read");
    tampered[td_off] ^= 0xFF;
    fs::write(&mcf_path, &tampered).expect("write tampered");

    let verify_bad = Command::new(bin)
        .args(["verify", mcf_path.to_str().unwrap()])
        .output()
        .expect("verify tampered");
    assert!(
        !verify_bad.status.success(),
        "tampered file must fail verify"
    );
    let stderr = String::from_utf8_lossy(&verify_bad.stderr);
    assert!(
        stderr.contains("integrity"),
        "expected integrity error: {stderr}"
    );

    let _ = fs::remove_dir_all(&root);
}
