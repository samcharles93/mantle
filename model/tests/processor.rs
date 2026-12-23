//! `processor_config.json` parsing against the LFM3-VL-2B payload.
//!
//! The fixture is the section 0x0106 payload of
//! `/work/models/mcf/LFM3-VL-2B.mcf`, copied verbatim (1535 bytes) out of the
//! container's section directory.

use std::path::{Path, PathBuf};

use mantle_model::{ProcessorSize, load_processor_config_bytes};

fn fixture(name: &str) -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("../testdata/vision")
        .join(name)
}

fn lfm3vl_processor_config() -> Vec<u8> {
    let path = fixture("lfm3vl_processor_config.json");
    std::fs::read(&path).unwrap_or_else(|error| panic!("{}: {error}", path.display()))
}

#[test]
fn parses_the_lfm3vl_image_and_video_processors() {
    let config = load_processor_config_bytes(&lfm3vl_processor_config())
        .expect("parse the packed processor_config.json")
        .expect("the packed payload is not empty");

    let image = config.image_processor.expect("image_processor block");
    assert_eq!(image.patch_size, 16);
    assert_eq!(image.merge_size, 2);
    assert_eq!(image.temporal_patch_size, 2);
    assert_eq!(image.image_mean, vec![0.5, 0.5, 0.5]);
    assert_eq!(image.image_std, vec![0.5, 0.5, 0.5]);
    assert_eq!(
        image.rescale_factor,
        1.0 / 255.0,
        "the JSON literal 0.00392156862745098 is the shortest round trip of 1/255"
    );
    assert_eq!(
        image.size,
        Some(ProcessorSize {
            shortest_edge: 65536,
            longest_edge: 16777216,
            ..ProcessorSize::default()
        })
    );

    let video = config.video_processor.expect("video_processor block");
    assert_eq!(video.fps, 2.0);
    assert_eq!(
        video.size,
        Some(ProcessorSize {
            shortest_edge: 4096,
            longest_edge: 25165824,
            ..ProcessorSize::default()
        })
    );
}

#[test]
fn an_empty_payload_is_absent_rather_than_an_error() {
    assert_eq!(
        load_processor_config_bytes(&[]).expect("empty parses"),
        None
    );
}

#[test]
fn an_absent_block_stays_none() {
    let config = load_processor_config_bytes(br#"{"video_processor":{"fps":1.5}}"#)
        .expect("parse")
        .expect("present");
    assert!(config.image_processor.is_none());
    assert!(config.video_processor.unwrap().size.is_none());
}

#[test]
fn unread_fields_are_tolerated() {
    // The packed payload's own `auto_map` and `do_*` keys (other than
    // `do_normalize`) are ignored, and so is anything a newer HF release adds.
    let config = load_processor_config_bytes(
        br#"{"image_processor":{"patch_size":8,"some_future_key":{"nested":[1,2]}}}"#,
    )
    .expect("parse")
    .expect("present");
    assert_eq!(config.image_processor.unwrap().patch_size, 8);
}

#[test]
fn parses_merged_qwen35_gemma3_and_gemma4_processors() {
    let qwen35 = br#"{
        "image_processor": {
            "size": {"longest_edge": 16777216, "shortest_edge": 65536},
            "patch_size": 16,
            "temporal_patch_size": 2,
            "merge_size": 2,
            "image_mean": [0.5, 0.5, 0.5],
            "image_std": [0.5, 0.5, 0.5],
            "processor_class": "Qwen3VLProcessor",
            "image_processor_type": "Qwen2VLImageProcessorFast"
        },
        "video_processor": {
            "size": {"longest_edge": 25165824, "shortest_edge": 4096},
            "patch_size": 16,
            "temporal_patch_size": 2,
            "merge_size": 2,
            "image_mean": [0.5, 0.5, 0.5],
            "image_std": [0.5, 0.5, 0.5],
            "processor_class": "Qwen3VLProcessor",
            "video_processor_type": "Qwen3VLVideoProcessor"
        }
    }"#;
    let parsed = load_processor_config_bytes(qwen35)
        .expect("parse qwen3.5")
        .expect("present");
    let image = parsed.image_processor.expect("image_processor");
    assert_eq!(image.patch_size, 16);
    assert_eq!(image.merge_size, 2);
    assert_eq!(image.temporal_patch_size, 2);
    assert_eq!(image.image_mean, vec![0.5, 0.5, 0.5]);
    assert_eq!(image.image_std, vec![0.5, 0.5, 0.5]);
    assert_eq!(image.do_normalize, None);
    assert_eq!(image.resample, None);
    assert_eq!(
        image.size,
        Some(ProcessorSize {
            shortest_edge: 65536,
            longest_edge: 16777216,
            height: 0,
            width: 0,
        })
    );
    let video = parsed.video_processor.expect("video_processor");
    assert_eq!(
        video.size,
        Some(ProcessorSize {
            shortest_edge: 4096,
            longest_edge: 25165824,
            height: 0,
            width: 0,
        })
    );

    let gemma3 = br#"{
        "image_seq_length": 256,
        "processor_class": "Gemma3Processor",
        "image_processor": {
            "do_normalize": true,
            "image_mean": [0.5, 0.5, 0.5],
            "image_std": [0.5, 0.5, 0.5],
            "resample": 2,
            "rescale_factor": 0.00392156862745098,
            "size": {"height": 896, "width": 896}
        }
    }"#;
    let parsed = load_processor_config_bytes(gemma3)
        .expect("parse gemma3")
        .expect("present");
    let image = parsed.image_processor.expect("gemma3 image_processor");
    assert_eq!(image.do_normalize, Some(true));
    assert_eq!(image.resample, Some(2));
    assert_eq!(image.rescale_factor, 1.0 / 255.0);
    assert_eq!(
        image.size,
        Some(ProcessorSize {
            shortest_edge: 0,
            longest_edge: 0,
            height: 896,
            width: 896,
        })
    );

    let gemma4 = br#"{
        "image_processor": {
            "do_normalize": false,
            "max_soft_tokens": 280,
            "pooling_kernel_size": 3,
            "patch_size": 16,
            "resample": null
        }
    }"#;
    let parsed = load_processor_config_bytes(gemma4)
        .expect("parse gemma4")
        .expect("present");
    let image = parsed.image_processor.expect("gemma4 image_processor");
    assert_eq!(image.do_normalize, Some(false));
    assert_eq!(image.max_soft_tokens, 280);
    assert_eq!(image.pooling_kernel_size, 3);
    assert_eq!(image.patch_size, 16);
    assert_eq!(image.resample, None);
}

#[test]
fn parses_flat_preprocessor_config_into_image_processor() {
    let raw = br#"{
        "image_mean": [0.5, 0.5, 0.5],
        "image_std": [0.5, 0.5, 0.5],
        "rescale_factor": 0.00392156862745098,
        "patch_size": 16,
        "merge_size": 2,
        "temporal_patch_size": 2,
        "do_normalize": false,
        "max_soft_tokens": 256,
        "pooling_kernel_size": 2,
        "resample": 3,
        "size": {"shortest_edge": 65536, "longest_edge": 1048576}
    }"#;
    let parsed = load_processor_config_bytes(raw)
        .expect("parse flat preprocessor_config")
        .expect("present");
    let image = parsed.image_processor.expect("populated image_processor");
    assert_eq!(image.patch_size, 16);
    assert_eq!(image.merge_size, 2);
    assert_eq!(image.temporal_patch_size, 2);
    assert_eq!(image.image_mean, vec![0.5, 0.5, 0.5]);
    assert_eq!(image.image_std, vec![0.5, 0.5, 0.5]);
    assert_eq!(image.rescale_factor, 1.0 / 255.0);
    assert_eq!(image.do_normalize, Some(false));
    assert_eq!(image.max_soft_tokens, 256);
    assert_eq!(image.pooling_kernel_size, 2);
    assert_eq!(image.resample, Some(3));
    assert_eq!(
        image.size,
        Some(ProcessorSize {
            shortest_edge: 65536,
            longest_edge: 1048576,
            ..ProcessorSize::default()
        })
    );

    // A nested image_processor block takes precedence over stray flat fields.
    let nested = br#"{
        "patch_size": 99,
        "image_processor": {"patch_size": 14}
    }"#;
    let parsed = load_processor_config_bytes(nested)
        .expect("parse nested precedence")
        .expect("present");
    assert_eq!(parsed.image_processor.expect("nested").patch_size, 14);
}

#[test]
fn malformed_json_is_an_error() {
    assert!(load_processor_config_bytes(b"{").is_err());
}
