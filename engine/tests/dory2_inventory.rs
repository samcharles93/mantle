//! Dory 2.0 (`dory2`) configs resolve through the shared loader and are
//! refused cleanly before inventory validation while no forward exists.

use mantle_engine::loader::{
    LoadError, LoadOptions, load_model, open_container, resolve_layer_configs,
};
use mantle_model::{detect_arch, load_hf_config_bytes};
use mcf::{
    DType, FLAG_TENSOR_DATA_ALIGNED64, SectionType, TENSOR_INDEX_VERSION, TensorIndexRecord,
    Writer, encode_tensor_index_section,
};

const BF16: &str = include_str!("../../testdata/dory2/config-bf16.json");
const NVFP4: &str = include_str!("../../testdata/dory2/config-nvfp4.json");

fn resolved(
    raw: &str,
) -> (
    Vec<mantle_engine::loader::LayerLoadConfig>,
    mantle_model::HFConfig,
    mantle_model::ArchSpec,
) {
    let mut cfg = load_hf_config_bytes(raw.as_bytes()).expect("dory2 config");
    let spec = detect_arch(&mut cfg).expect("arch");
    assert_eq!(spec.name, "dory2");
    assert!(spec.use_layer_types);
    let configs = resolve_layer_configs(&cfg, &spec).expect("layer configs");
    (configs, cfg, spec)
}

#[test]
fn bf16_and_nvfp4_layers_resolve_through_loader() {
    for (label, raw) in [("bf16", BF16), ("nvfp4", NVFP4)] {
        let (configs, cfg, spec) = resolved(raw);
        assert_eq!(configs.len(), 52, "{label}");
        let full: Vec<usize> = configs
            .iter()
            .enumerate()
            .filter(|(_, lc)| lc.attn_type == "full_attention")
            .map(|(index, _)| index)
            .collect();
        assert_eq!(full, vec![5, 12, 19, 26, 33, 42], "{label}");
        let linear_count = configs
            .iter()
            .filter(|lc| lc.attn_type == "linear_attention")
            .count();
        let mlp_count = configs.iter().filter(|lc| lc.attn_type == "mlp").count();
        assert_eq!(linear_count, 23, "{label}");
        assert_eq!(mlp_count, 23, "{label}");

        for (index, lc) in configs.iter().enumerate() {
            match lc.attn_type.as_str() {
                "full_attention" => {
                    assert_eq!(lc.head_count, 24, "{label} layer {index}");
                    assert_eq!(lc.head_kv, 8, "{label} layer {index}");
                    assert_eq!(lc.head_dim, 128, "{label} layer {index}");
                }
                "linear_attention" | "mlp" => {
                    assert_eq!(lc.head_kv, 0, "{label} layer {index} non-attention");
                }
                other => panic!("{label} layer {index}: unexpected attn_type {other:?}"),
            }
        }
        spec.inventory
            .as_ref()
            .expect("inventory")
            .validate_config(&cfg)
            .expect("config accepted");
        assert_eq!(spec.names.embedding, "model.embed_tokens.weight");
        assert_eq!(spec.names.output_norm, "model.norm_f.weight");
    }
}

/// Opening or loading a Dory 2.0 container refuses the unsupported
/// architecture before checking tensor inventory shapes or missing weights.
#[test]
fn loader_refuses_dory2_as_unsupported_before_inventory() {
    let dir = std::env::temp_dir().join(format!("mantle-dory2-refuse-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(&dir).expect("mkdir");
    let path = dir.join("nvfp4.mcf");
    {
        let out = std::fs::File::create(&path).expect("create");
        let mut writer = Writer::new(out).expect("writer");
        writer
            .write_section(SectionType::HF_CONFIG_JSON, 1, NVFP4.as_bytes())
            .expect("config");
        writer.add_flags(FLAG_TENSOR_DATA_ALIGNED64).expect("flags");
        let mut td = writer
            .begin_section(SectionType::TENSOR_DATA, 1)
            .expect("tensor data");
        let offset = td.current_abs_offset().expect("offset");
        td.write_all(&[0u8; 4]).expect("payload");
        td.end().expect("end");
        let records = vec![TensorIndexRecord {
            name: "model.embed_tokens.weight".to_string(),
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
        Ok(_) => panic!("open_container must refuse dory2"),
        Err(err) => err,
    };
    assert!(
        matches!(
            &open_err,
            LoadError::Unsupported(msg)
                if msg.contains("architecture dory2 is outside the implemented text slice")
        ),
        "unexpected open_container error: {open_err}"
    );

    let load_err = match load_model(&path, 64, &LoadOptions::default()) {
        Ok(_) => panic!("load_model must refuse dory2"),
        Err(err) => err,
    };
    assert!(
        matches!(
            &load_err,
            LoadError::Unsupported(msg)
                if msg.contains("architecture dory2 is outside the implemented text slice")
        ),
        "unexpected load_model error: {load_err}"
    );

    std::fs::remove_dir_all(&dir).ok();
}
