//! NemoChonk / Mistral 5 configs resolve through the shared loader.
//!
//! Both checkpoints are config-only at this stage: the architecture is
//! detected, its per-block mixer/FFN pattern resolves to layer configs and the
//! inventory validates. The loader's architecture gate still refuses
//! `mistral_large5` until a forward exists, so these tests pin the layer
//! geometry the forward will be built against.

use mantle_engine::loader::{
    LoadError, LoadOptions, load_model, open_container, resolve_layer_configs,
};
use mantle_model::{detect_arch, load_hf_config_bytes};
use mcf::{
    DType, FLAG_TENSOR_DATA_ALIGNED64, SectionType, TENSOR_INDEX_VERSION, TensorIndexRecord,
    Writer, encode_tensor_index_section,
};

const NANO: &str = include_str!("../../testdata/mistral5/params-nano.json");
const FLASH: &str = include_str!("../../testdata/mistral5/params-flash.json");

fn resolved(
    raw: &str,
) -> (
    Vec<mantle_engine::loader::LayerLoadConfig>,
    mantle_model::HFConfig,
    mantle_model::ArchSpec,
) {
    let mut cfg = load_hf_config_bytes(raw.as_bytes()).expect("params");
    let spec = detect_arch(&mut cfg).expect("arch");
    assert_eq!(spec.name, "mistral_large5");
    assert!(spec.use_layer_types);
    let configs = resolve_layer_configs(&cfg, &spec).expect("layer configs");
    (configs, cfg, spec)
}

#[test]
fn nano_layers_resolve_to_mixers() {
    let (configs, cfg, spec) = resolved(NANO);
    assert_eq!(configs.len(), 40);
    let full: Vec<usize> = configs
        .iter()
        .enumerate()
        .filter(|(_, lc)| lc.attn_type == "full_attention")
        .map(|(index, _)| index)
        .collect();
    assert_eq!(full, vec![3, 7, 12, 17, 22, 27, 32, 36]);
    for (index, lc) in configs.iter().enumerate() {
        if lc.attn_type == "full_attention" {
            assert_eq!(lc.head_count, 16, "block {index}");
            assert_eq!(lc.head_kv, 1, "block {index} sparse MQA");
            assert_eq!(lc.head_dim, 256, "block {index}");
        } else {
            assert_eq!(lc.attn_type, "linear_attention", "block {index}");
            assert_eq!(lc.head_kv, 0, "block {index} linear attention");
        }
    }
    spec.inventory
        .as_ref()
        .expect("inventory")
        .validate_config(&cfg)
        .expect("config accepted");
    assert_eq!(spec.names.embedding, "tok_embeddings.weight");
    assert_eq!(spec.names.output_norm, "norm.weight");
}

#[test]
fn flash_layers_resolve_to_mixers() {
    let (configs, cfg, spec) = resolved(FLASH);
    assert_eq!(configs.len(), 52);
    assert_eq!(
        configs
            .iter()
            .filter(|lc| lc.attn_type == "full_attention")
            .count(),
        12
    );
    assert_eq!(
        configs
            .iter()
            .filter(|lc| lc.attn_type == "linear_attention")
            .count(),
        40
    );
    spec.inventory
        .as_ref()
        .expect("inventory")
        .validate_config(&cfg)
        .expect("config accepted");
}

/// Opening or loading a Mistral 5 container refuses the unsupported
/// architecture before checking tensor inventory shapes or missing weights.
#[test]
fn loader_refuses_mistral5_as_unsupported_before_inventory() {
    let dir = std::env::temp_dir().join(format!("mantle-mistral5-refuse-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(&dir).expect("mkdir");
    let path = dir.join("nano.mcf");
    {
        let out = std::fs::File::create(&path).expect("create");
        let mut writer = Writer::new(out).expect("writer");
        writer
            .write_section(SectionType::HF_CONFIG_JSON, 1, NANO.as_bytes())
            .expect("config");
        writer.add_flags(FLAG_TENSOR_DATA_ALIGNED64).expect("flags");
        let mut td = writer
            .begin_section(SectionType::TENSOR_DATA, 1)
            .expect("tensor data");
        let offset = td.current_abs_offset().expect("offset");
        td.write_all(&[0u8; 4]).expect("payload");
        td.end().expect("end");
        let records = vec![TensorIndexRecord {
            name: "tok_embeddings.weight".to_string(),
            dtype: DType::F32,
            shape: vec![1],
            shard_index: 0,
            data_off: offset,
            data_size: 4,
        }];
        let index = encode_tensor_index_section(&records).expect("index");
        writer
            .write_section(SectionType::TENSOR_INDEX, TENSOR_INDEX_VERSION, &index)
            .expect("index section");
        writer.finalise().expect("finalise");
    }

    let open_err = match open_container(&path) {
        Ok(_) => panic!("open_container must refuse mistral_large5"),
        Err(err) => err,
    };
    assert!(
        matches!(
            &open_err,
            LoadError::Unsupported(msg)
                if msg.contains("architecture mistral_large5 is outside the implemented text slice")
        ),
        "unexpected open_container error: {open_err}"
    );

    let load_err = match load_model(&path, 64, &LoadOptions::default()) {
        Ok(_) => panic!("load_model must refuse mistral_large5"),
        Err(err) => err,
    };
    assert!(
        matches!(
            &load_err,
            LoadError::Unsupported(msg)
                if msg.contains("architecture mistral_large5 is outside the implemented text slice")
        ),
        "unexpected load_model error: {load_err}"
    );

    std::fs::remove_dir_all(&dir).ok();
}
