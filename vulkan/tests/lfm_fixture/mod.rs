//! Tiny mixed LFM encoder checkpoint with nonzero biases, GQA, spatial and
//! causal convolutions. No external model corpus or test-only constructors.

use std::path::PathBuf;

use mantle_engine::audio::{AudioConfig, load_audio_tower};
use mantle_engine::loader::{LoadOptions, load_model};
use mantle_engine::model::ModelFile;
use mantle_engine::runtime::{Instance, Tower};
use mantle_engine::vision::{VisionConfig, VisionTowerKind, load_vision_tower};
use mantle_ops::vision::PreprocessConfig;

pub(super) struct File(PathBuf);

impl Drop for File {
    fn drop(&mut self) {
        let _ = std::fs::remove_file(&self.0);
    }
}

impl File {
    pub(super) fn new() -> Self {
        let path = PathBuf::from(format!(".lfm-encoders-{}.mcf", std::process::id()));
        let file = std::fs::OpenOptions::new()
            .create_new(true)
            .read(true)
            .write(true)
            .open(&path)
            .unwrap();
        let fixture = Self(path);
        let mut writer = mcf::Writer::new(file).unwrap();
        writer.add_flags(mcf::FLAG_TENSOR_DATA_ALIGNED64).unwrap();
        let mut section = writer
            .begin_section(mcf::SectionType::TENSOR_DATA, 1)
            .unwrap();
        let mut records = Vec::new();
        let mut seed = 4321u32;
        let mut add = |name: &str, dims: &[u64]| {
            section.align(64).unwrap();
            let data_off = section.current_abs_offset().unwrap();
            let count = dims.iter().product::<u64>();
            let mut bytes = Vec::new();
            for _ in 0..count {
                seed = seed.wrapping_mul(1664525).wrapping_add(1013904223);
                let base = if dims.len() == 1 && name.ends_with(".weight") {
                    1.0
                } else {
                    0.0
                };
                let scale = if name.contains("downsample.") && name.ends_with(".weight") {
                    0.48
                } else {
                    0.16
                };
                let value = base + scale * (seed as i32 as f32 / i32::MAX as f32);
                bytes.extend_from_slice(&value.to_le_bytes());
            }
            section.write_all(&bytes).unwrap();
            records.push(mcf::TensorIndexRecord {
                name: name.to_string(),
                dtype: mcf::DType::F32,
                shape: dims.to_vec(),
                shard_index: 0,
                data_off,
                data_size: count * 4,
            });
        };
        add("model.vision_tower.patchifier.weight", &[32, 48]);
        for conv in ["conv_in", "conv_mid", "conv_end"] {
            let name = format!("model.audio_encoder.downsample.{conv}");
            add(&format!("{name}.weight"), &[4, 1, 3, 3]);
            add(&format!("{name}.bias"), &[4]);
        }
        for (op, out, input) in [("lin_mid", 4, 4), ("lin_end", 4, 4), ("lin_out", 32, 64)] {
            let name = format!("model.audio_encoder.downsample.{op}");
            add(&format!("{name}.weight"), &[out, input, 1, 1]);
            add(&format!("{name}.bias"), &[out]);
        }
        for (prefix, projector, vision) in [
            ("model.vision_tower", "model.multi_modal_projector", true),
            ("model.audio_encoder.lfm", "model.audio_projector", false),
        ] {
            add(&format!("{prefix}.embedding_norm.weight"), &[32]);
            for i in 0..2 {
                let name = format!("{prefix}.layers.{i}");
                for norm in ["operator_norm", "ffn_norm"] {
                    add(&format!("{name}.{norm}.weight"), &[32]);
                }
                for (w, dims) in [("w1", [48, 32]), ("w2", [32, 48]), ("w3", [48, 32])] {
                    add(&format!("{name}.feed_forward.{w}.weight"), &dims);
                }
                if i == 0 {
                    add(&format!("{name}.conv.in_proj.weight"), &[96, 32]);
                    add(&format!("{name}.conv.out_proj.weight"), &[32, 32]);
                    if vision {
                        add(&format!("{name}.conv.spatial_conv.weight"), &[32, 1, 3, 3]);
                    } else {
                        add(&format!("{name}.conv.conv.weight"), &[32, 1, 3]);
                    }
                } else {
                    for (w, width) in [("q", 32), ("k", 16), ("v", 16), ("out", 32)] {
                        add(&format!("{name}.self_attn.{w}_proj.weight"), &[width, 32]);
                    }
                    for w in ["q", "k"] {
                        add(&format!("{name}.self_attn.{w}_layernorm.weight"), &[8]);
                    }
                }
            }
            add(&format!("{projector}.layer_norm.weight"), &[32]);
            add(&format!("{projector}.layer_norm.bias"), &[32]);
            let input = if vision { 128 } else { 32 };
            for (i, width) in [(1, input), (2, 64)] {
                add(&format!("{projector}.linear_{i}.weight"), &[64, width]);
                add(&format!("{projector}.linear_{i}.bias"), &[64]);
            }
        }
        section.end().unwrap();
        writer
            .write_section(
                mcf::SectionType::TENSOR_INDEX,
                1,
                &mcf::encode_tensor_index_section(&records).unwrap(),
            )
            .unwrap();
        writer.finalise().unwrap();
        fixture
    }

    pub(super) fn load(&self) -> Instance {
        let opts = LoadOptions::default();
        let mut instance =
            load_model(super::fixture("oracle/muse_glimmer/tiny.mcf"), 128, &opts).unwrap();
        let file = ModelFile::map(&self.0).unwrap();
        let vision = VisionConfig {
            kind: VisionTowerKind::Lfm3Vl,
            insert_layer_id: 0,
            window_kernel_size: [2, 2],
            merge_kernel_size: [2, 2],
            merger_times: 1,
            image_feature_size: 64,
            slice_mode: true,
            use_image_id: true,
            minicpm_preprocess: None,
            preprocess: PreprocessConfig {
                in_channels: 3,
                patch_size: 4,
                merge_size: 2,
                temporal_patch: 1,
                image_mean: vec![0.5; 3],
                image_std: vec![0.5; 3],
                rescale_factor: 1. / 255.,
                min_pixels: 1024,
                max_pixels: 1024,
                video_min_pixels: 1024,
                video_max_pixels: 1024,
            },
            hidden_size: 32,
            conv_kernel_size: 3,
            intermediate_size: 48,
            num_layers: 2,
            num_heads: 4,
            num_kv_heads: 2,
            head_dim: 8,
            num_position_embeddings: 0,
            layer_types: vec!["conv".into(), "full_attention".into()],
            norm_eps: 1e-5,
            rope_theta: 1e6,
            downsample_factor: 2,
            projector_hidden_size: 64,
            projector_layer_norm_eps: 1e-6,
            projector_bias: true,
            text_hidden_size: 64,
            image_token_id: 10,
            video_token_id: 11,
            vision_start_token_id: 12,
            vision_end_token_id: 13,
            video_fps: 2.,
            uses_mrope: false,
            collapse_video_wrapper: false,
        };
        let audio = AudioConfig {
            feature_extractor: Default::default(),
            conv_channels: 4,
            hidden_size: 32,
            num_mel_bins: 128,
            sliding_window: 5,
            num_layers: 2,
            num_heads: 4,
            num_kv_heads: 2,
            head_dim: 8,
            ffn_dim: 48,
            layer_types: vision.layer_types.clone(),
            norm_eps: 1e-5,
            conv_kernel_size: 3,
            rope_theta: 1e6,
            text_hidden_size: 64,
            audio_token_id: 14,
        };
        instance.vision = Some(load_vision_tower(&file, &vision, &opts).unwrap());
        instance.audio = Some(load_audio_tower(&file, &audio, &opts).unwrap());
        instance.declared_towers = vec![Tower::Vision, Tower::Audio];
        instance
    }
}
