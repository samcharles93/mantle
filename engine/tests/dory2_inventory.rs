//! Dory 2.0 (`dory2`) configs resolve through the shared loader, validate
//! against the tensor inventory, and load cleanly when complete.

#[cfg(feature = "full-parity")]
use std::path::Path;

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

/// Opening or loading an incomplete Dory 2.0 container reports the first
/// missing tensor from `Dory2Inventory`.
#[test]
fn loader_rejects_incomplete_dory2_container_via_inventory() {
    let dir = std::env::temp_dir().join(format!("mantle-dory2-incomplete-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(&dir).expect("mkdir");
    let path = dir.join("incomplete.mcf");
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
        Ok(_) => panic!("open_container must reject incomplete dory2 container"),
        Err(err) => err,
    };
    assert!(
        matches!(&open_err, LoadError::MissingTensor { name } if name == "lm_head.weight"),
        "unexpected open_container error: {open_err}"
    );

    let load_err = match load_model(&path, 64, &LoadOptions::default()) {
        Ok(_) => panic!("load_model must reject incomplete dory2 container"),
        Err(err) => err,
    };
    assert!(
        matches!(&load_err, LoadError::MissingTensor { name } if name == "lm_head.weight"),
        "unexpected load_model error: {load_err}"
    );

    std::fs::remove_dir_all(&dir).ok();
}

#[cfg(feature = "full-parity")]
#[test]
fn real_bf16_checkpoint_loads_and_exposes_all_2d_weight_slots() {
    let path = Path::new("/work/models/mcf/NVIDIA-Nemotron-Labs-Dory2.0-4B-BF16.mcf");
    if !path.is_file() {
        return;
    }
    let mut instance = load_model(path, 128, &LoadOptions::default()).expect("load dory2 4B BF16");
    assert_eq!(instance.config.arch, "dory2");
    assert_eq!(instance.layers.len(), 52);
    let lp = instance
        .config
        .latent_loop
        .as_ref()
        .expect("latent_loop runtime config");
    assert_eq!(lp.n_input_layers, 14);
    assert_eq!(lp.n_recurrent_layers, 24);
    assert_eq!(lp.n_output_layers, 14);
    assert_eq!(lp.default_loops, 4);
    assert_eq!(lp.max_loops, 4);
    assert!(instance.latent_loop.is_some());

    // Every 2D weight in the container (2 global embed/head + 7 global loop
    // matrices + 23*7 GDP + 6*4 full_attn + 23*2 MLP + 38*6 loop_conditioning)
    // must be reachable through `weight_slots` for `mantle probe` and `quantize`.
    let slots = instance.weight_slots();
    assert_eq!(slots.len(), 2 + 7 + 23 * 7 + 6 * 4 + 23 * 2 + 38 * 6);
}
