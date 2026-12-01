//! Weight views over the tiny Inkling container.
//!
//! `rust/oracle/inkling/tiny-model/tiny.mcf` is packed from the tiny
//! checkpoint (`gen_tiny.py` writes the safetensors, `mantle pack` the
//! container). The loader must accept it, validate every inventory tensor
//! against the config, and hand out zero-copy slices of the tensor-data
//! payload. A hand-built container carrying an expert companion is refused.

use std::path::PathBuf;

use mantle_engine::inkling::{InklingWeights, is_expert_companion};
use mcf::{
    DType, FLAG_TENSOR_DATA_ALIGNED64, SectionType, TENSOR_INDEX_VERSION, TensorIndexRecord,
    Writer, encode_tensor_index_section,
};

fn tiny_container() -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .join("..")
        .join("oracle")
        .join("inkling")
        .join("tiny-model")
        .join("tiny.mcf")
}

#[test]
fn tiny_container_loads_and_validates_every_tensor() {
    let path = tiny_container();
    if !path.exists() {
        eprintln!("skip: {} not present", path.display());
        return;
    }
    let weights = InklingWeights::open(&path).expect("load");
    assert_eq!(weights.config.hidden_size, 64);
    assert_eq!(weights.config.num_hidden_layers, 12);
    assert_eq!(weights.config.loop_layers(), 6);
    assert_eq!(weights.tensor_count(), 350);

    let embed = weights
        .tensor("model.llm.embed.weight")
        .expect("embedding view");
    assert_eq!(embed.dtype, DType::F32);
    assert_eq!(embed.shape, vec![64, 64]);

    let w13 = weights
        .tensor("model.llm.layers.3.mlp.experts.w13_weight")
        .expect("expert view");
    assert_eq!(w13.shape, vec![4, 32, 64]);
    assert!(matches!(w13.dtype, DType::F32 | DType::BF16));

    let data = weights.tensor_data().expect("tensor data");
    let embed_bytes = weights
        .bytes(data, "model.llm.embed.weight")
        .expect("embedding bytes");
    assert_eq!(embed_bytes.len(), 64 * 64 * 4);
    let w13_bytes = weights
        .bytes(data, "model.llm.layers.3.mlp.experts.w13_weight")
        .expect("expert bytes");
    assert_eq!(w13_bytes.len(), 4 * 32 * 64 * 4);
    assert!(weights.bytes(data, "no.such.tensor").is_none());
}

#[test]
fn companions_are_named_and_refused() {
    assert!(is_expert_companion(
        "model.llm.layers.0.mlp.experts.w13_weight_scale"
    ));
    assert!(is_expert_companion(
        "model.llm.layers.0.mlp.experts.w2_weight_amax"
    ));
    assert!(is_expert_companion(
        "model.llm.layers.0.mlp.experts.w2_weight_outer_scale_denominator"
    ));
    assert!(!is_expert_companion(
        "model.llm.layers.0.mlp.experts.w13_weight"
    ));
}

/// A container that still carries a companion tensor is refused, because its
/// payload does not hold what its index claims.
#[test]
fn a_container_with_an_expert_companion_is_refused() {
    let dir = std::env::temp_dir().join(format!("mantle-inkling-bad-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(&dir).expect("mkdir");
    let path = dir.join("bad.mcf");
    let config = br#"{"model_type":"inkling2_loop_text","hidden_size":64,
        "num_hidden_layers":1,"num_attention_heads":4,"num_key_value_heads":2,
        "head_dim":16}"#;
    {
        let out = std::fs::File::create(&path).expect("create");
        let mut writer = Writer::new(out).expect("writer");
        writer
            .write_section(SectionType::HF_CONFIG_JSON, 1, config)
            .expect("config");
        writer.add_flags(FLAG_TENSOR_DATA_ALIGNED64).expect("flags");
        let mut td = writer
            .begin_section(SectionType::TENSOR_DATA, 1)
            .expect("tensor data");
        let offset = td.current_abs_offset().expect("offset");
        td.write_all(&[0u8; 4]).expect("payload");
        td.end().expect("end");
        let name = "model.llm.layers.0.mlp.experts.w13_weight_scale";
        let records = vec![TensorIndexRecord {
            name: name.to_string(),
            dtype: DType::F32,
            shape: vec![1],
            data_off: offset,
            data_size: 4,
        }];
        let index = encode_tensor_index_section(&records).expect("index");
        writer
            .write_section(SectionType::TENSOR_INDEX, TENSOR_INDEX_VERSION, &index)
            .expect("index section");
        writer.finalise().expect("finalise");
    }
    let error = match InklingWeights::open(&path) {
        Ok(_) => panic!("must refuse a container carrying a companion"),
        Err(error) => error,
    };
    assert!(error.contains("companion"), "{error}");
    std::fs::remove_dir_all(&dir).ok();
}
