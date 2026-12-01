//! `processor_config.json` parsing against the LFM3-VL-2B payload.
//!
//! The fixture is the section 0x0106 payload of
//! `/work/models/mcf/LFM3-VL-2B.mcf`, copied verbatim (1535 bytes) out of the
//! container's section directory. It is committed here because the Go tree is
//! deleted at cutover.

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
        })
    );

    let video = config.video_processor.expect("video_processor block");
    assert_eq!(video.fps, 2.0);
    assert_eq!(
        video.size,
        Some(ProcessorSize {
            shortest_edge: 4096,
            longest_edge: 25165824,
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
    // The packed payload's own `auto_map`, `resample` and `do_*` keys are
    // ignored, and so is anything a newer HF release adds.
    let config = load_processor_config_bytes(
        br#"{"image_processor":{"patch_size":8,"some_future_key":{"nested":[1,2]}}}"#,
    )
    .expect("parse")
    .expect("present");
    assert_eq!(config.image_processor.unwrap().patch_size, 8);
}

#[test]
fn malformed_json_is_an_error() {
    assert!(load_processor_config_bytes(b"{").is_err());
}
