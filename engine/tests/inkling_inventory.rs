//! The Inkling inventory against the tiny reference checkpoint.
//!
//! `oracle/inkling/tiny-model` was written by `save_pretrained` in the
//! published checkpoint's naming, so an exact set comparison here pins every
//! naming rule (attention-residual queries, full versus sliding layers, looped
//! controllers, convolutions, stacked experts). The rules live behind
//! `inkling2_spec`'s inventory and the per-layer geometry the loader resolves;
//! this test and the loader validate against the same code. Skips when the
//! oracle has not been generated.

use std::collections::{BTreeMap, BTreeSet};
use std::path::PathBuf;

use mantle_engine::loader::{LayerLoadConfig, resolve_layer_configs};
use mantle_model::{
    ArchSpec, HFConfig, LayerGeometry, TensorWidth, detect_arch, load_hf_config_bytes,
};

fn model_dir() -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .join("..")
        .join("oracle")
        .join("inkling")
        .join("tiny-model")
}

/// Detect the architecture and resolve the per-layer geometry through the
/// shared loader.
fn resolve(cfg: &HFConfig) -> (ArchSpec, Vec<LayerLoadConfig>) {
    let mut detected = cfg.clone();
    let spec = detect_arch(&mut detected).expect("architecture");
    let configs = resolve_layer_configs(cfg, &spec).expect("layer configs");
    (spec, configs)
}

fn geometries(configs: &[LayerLoadConfig]) -> Vec<LayerGeometry> {
    configs.iter().map(LayerLoadConfig::geometry).collect()
}

fn inventory_diff(
    cfg: &HFConfig,
    spec: &ArchSpec,
    available: &BTreeMap<String, ()>,
) -> (Vec<String>, Vec<String>) {
    let inventory = spec.inventory.as_ref().expect("inventory");
    let expected: BTreeSet<String> = inventory.tensor_names(cfg).into_iter().collect();
    let missing = expected
        .iter()
        .filter(|name| !available.contains_key(*name))
        .cloned()
        .collect();
    let extra = available
        .keys()
        .filter(|name| !expected.contains(*name))
        .cloned()
        .collect();
    (missing, extra)
}

#[test]
fn tiny_checkpoint_matches_the_inventory_exactly() {
    let dir = model_dir();
    let config_path = dir.join("config.json");
    let weights_path = dir.join("model.safetensors");
    if !config_path.exists() || !weights_path.exists() {
        mantle_testkit::skip!(
            "skip: {} not present; run oracle/inkling/gen_tiny.py",
            dir.display()
        );
        return;
    }
    let config =
        load_hf_config_bytes(&std::fs::read(&config_path).expect("config")).expect("parse");
    assert_eq!(config.num_hidden_layers, 12);
    assert_eq!(config.loop_layers(), 6);
    assert!(config.is_full_attention_layer(5));
    assert!(!config.is_full_attention_layer(0));

    let (spec, configs) = resolve(&config);
    assert_eq!(configs.len(), 12);
    let sliding = &configs[0];
    assert_eq!(sliding.attn_type, "sliding_attention");
    assert_eq!(sliding.attn_window, 8);
    assert_eq!(
        (sliding.head_count, sliding.head_kv, sliding.head_dim),
        (4, 2, 16)
    );
    let full = &configs[5];
    assert_eq!(full.attn_type, "full_attention");
    assert_eq!(full.attn_window, 0);
    assert_eq!((full.head_count, full.head_kv, full.head_dim), (4, 2, 16));

    let model = mcf::SafetensorsModel::open(&weights_path).expect("safetensors");
    let available: BTreeMap<String, ()> = model
        .sorted_names()
        .into_iter()
        .map(|name| (name, ()))
        .collect();
    let (missing, extra) = inventory_diff(&config, &spec, &available);
    assert!(
        missing.is_empty() && extra.is_empty(),
        "inventory differs:\n  missing: {missing:#?}\n  extra: {extra:#?}"
    );
    assert_eq!(available.len(), 350, "the reference checkpoint's tensors");
    println!(
        "tiny checkpoint: {} tensors checked against {}",
        available.len(),
        dir.display()
    );
    let names: Vec<&String> = available.keys().collect();
    check_shapes(&model, &config, &spec, &configs, &names);
}

fn check_shapes(
    model: &mcf::SafetensorsModel,
    cfg: &HFConfig,
    spec: &ArchSpec,
    configs: &[LayerLoadConfig],
    names: &[&String],
) {
    let inventory = spec.inventory.as_ref().expect("inventory");
    let geometry = geometries(configs);
    for name in names {
        let tensor = model.tensor(name).unwrap_or_else(|| panic!("{name}"));
        let width =
            if tensor.info.dtype.eq_ignore_ascii_case("U8") && name.contains(".mlp.experts.") {
                TensorWidth::Nvfp4Packed
            } else {
                TensorWidth::Logical
            };
        let want = inventory
            .expected_shape(cfg, &geometry, name, width)
            .unwrap_or_else(|err| panic!("{err}"));
        let got: Vec<u64> = tensor.info.shape.iter().map(|&dim| dim as u64).collect();
        assert_eq!(got, want, "{name} shape (dtype {})", tensor.info.dtype);
    }
}

#[cfg(feature = "full-parity")]
fn published_checkpoint() -> PathBuf {
    std::env::var_os("MANTLE_INKLING_DIR")
        .map(PathBuf::from)
        .unwrap_or_else(|| PathBuf::from("/work/models/hf_repos/Inkling-2-Mini"))
}

/// The published 20 GB checkpoint, where `config.json` uses the HF aliases and
/// nests the loop topology. Catches config-parsing drift that the tiny model
/// cannot: it is flat and complete, so it never exercised the aliases.
#[cfg(feature = "full-parity")]
#[test]
fn published_checkpoint_matches_the_inventory_exactly() {
    let dir = published_checkpoint();
    let config_path = dir.join("config.json");
    // The published checkpoint is sharded: the directory holds one shard plus
    // `model.safetensors.index.json`. Opening the directory resolves either
    // layout, and an explicit MANTLE_INKLING_DIR must not skip silently.
    let sharded =
        dir.join("model.safetensors").exists() || dir.join("model.safetensors.index.json").exists();
    if !config_path.exists() || !sharded {
        assert!(
            std::env::var_os("MANTLE_INKLING_DIR").is_none(),
            "MANTLE_INKLING_DIR is set but {} has no config.json or shards",
            dir.display()
        );
        mantle_testkit::skip!("skip: {} not present", dir.display());
        return;
    }
    let config =
        load_hf_config_bytes(&std::fs::read(&config_path).expect("config")).expect("parse");
    // The aliases, the nested loop block and the normalised layer list.
    assert_eq!(config.max_position_embeddings, 1048576, "model_max_length");
    assert_eq!(config.conv_kernel_size, 4, "sconv_kernel_size");
    assert_eq!(config.moe_intermediate_size, 1152, "intermediate_size");
    assert_eq!(config.sliding_window, 1024, "sliding_window_size");
    assert_eq!(config.loop_layers(), 12, "loop_config");
    assert_eq!(config.loop_num_passes, 3);
    assert_eq!(config.scoring_func, "sigmoid");
    assert!(
        config.is_full_attention_layer(5) && config.is_full_attention_layer(23),
        "every sixth layer"
    );
    assert!(!config.is_full_attention_layer(0));
    assert!(!config.is_varloop);
    assert_eq!(config.swa_num_attention_heads, config.num_attention_heads);
    assert_eq!(config.swa_num_key_value_heads, config.num_key_value_heads);
    assert_eq!(config.swa_head_dim, config.head_dim);

    let (spec, configs) = resolve(&config);
    assert_eq!(configs.len(), 24);
    let sliding = &configs[0];
    assert_eq!(sliding.attn_type, "sliding_attention");
    assert_eq!(sliding.attn_window, 1024);
    assert_eq!(
        (sliding.head_count, sliding.head_kv, sliding.head_dim),
        (24, 8, 128)
    );
    let full = &configs[5];
    assert_eq!(full.attn_type, "full_attention");
    assert_eq!(full.attn_window, 0);
    assert_eq!((full.head_count, full.head_kv, full.head_dim), (24, 8, 128));

    let model = mcf::SafetensorsModel::open(&dir).expect("safetensors");
    let names = model.sorted_names();
    let companions: Vec<String> = names
        .iter()
        .filter(|name| {
            name.starts_with("model.llm.")
                && (name.ends_with("_weight_scale")
                    || name.ends_with("_weight_amax")
                    || name.ends_with("_outer_scale_denominator"))
        })
        .cloned()
        .collect();
    assert_eq!(companions.len(), 128, "expert scale companions");
    let available: BTreeMap<String, ()> = names
        .into_iter()
        .filter(|name| name.starts_with("model.llm.") && !companions.contains(name))
        .map(|name| (name, ()))
        .collect();
    let (missing, extra) = inventory_diff(&config, &spec, &available);
    assert!(
        missing.is_empty() && extra.is_empty(),
        "published inventory differs:\n  missing: {missing:#?}\n  extra: {extra:#?}"
    );
    assert_eq!(available.len(), 694, "the published decoder tensors");
    println!(
        "published checkpoint: {} tensors checked against {} ({} companions excluded)",
        available.len(),
        dir.display(),
        companions.len()
    );
    let names: Vec<&String> = available.keys().collect();
    check_shapes(&model, &config, &spec, &configs, &names);
}
