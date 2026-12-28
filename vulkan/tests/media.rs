//! Device gates use the shared tower loader and the same prompt expansion and
//! generation interface as the app, not a host encoder paired with GPU decode.

use std::path::{Path, PathBuf};

use mantle_engine::generate::Model;
use mantle_engine::multimodal::{ExpandedPrompt, MediaInput};
use mantle_testkit::{argmax_i32, max_abs_diff};
use mantle_vulkan::{VulkanDevice, VulkanDeviceOptions, VulkanKvType, VulkanModel};
use serde_json::{Value, from_value};

mod lfm_fixture;

fn fixture(name: &str) -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR")).join("..").join(name)
}

fn projection(expanded: &ExpandedPrompt) -> Vec<f32> {
    expanded
        .embeds
        .iter()
        .flatten()
        .flatten()
        .copied()
        .collect()
}

fn diff(got: &[f32], want: &[f32]) -> f32 {
    assert!(got.iter().chain(want).all(|x| x.is_finite()));
    max_abs_diff(got, want)
}

fn check(label: &str, got: &[f32], want: &[f32], control: &[f32], tol: f32) {
    let error = diff(got, want);
    let wrong = diff(control, want);
    eprintln!("{label}: max_abs={error:.3e} wrong_input={wrong:.3e}");
    assert!(error < tol && wrong > 1e-3 && wrong > 10. * error);
}

fn rows(field: &Value) -> Vec<f32> {
    from_value::<Vec<Vec<f32>>>(field.clone())
        .unwrap()
        .into_iter()
        .flatten()
        .collect()
}

fn flatten(items: Vec<Vec<Vec<f32>>>) -> Vec<f32> {
    items.into_iter().flatten().flatten().collect()
}

#[test]
fn qwen35_image_video_mrope_prefill_and_decode() {
    if let Err(e) = VulkanDevice::new() {
        mantle_testkit::skip!("Vulkan: {e}");
        return;
    }
    let dir = fixture("oracle/qwen3_5_vision");
    let data: Value =
        serde_json::from_slice(&std::fs::read(dir.join("tiny.json")).unwrap()).unwrap();
    let mm = &data["multimodal"];
    let prompt = MediaInput {
        images: vec![std::fs::read(dir.join("test_50x34.png")).unwrap()],
        ..Default::default()
    };
    let want: Vec<f32> = from_value(mm["prefill_logits"].clone()).unwrap();
    let decode: Vec<Vec<f32>> = from_value(mm["decode_logits"].clone()).unwrap();
    let greedy: Vec<i32> = from_value(mm["greedy_ids"].clone()).unwrap();
    // Unlike the f32 oracle, Vulkan prefill reads back the reduced-precision
    // KV rows. The F16 threshold still separates swapped H and W axes.
    for (kv_type, tol) in [(VulkanKvType::F16, 2e-4), (VulkanKvType::Q8, 2e-3)] {
        let mut model = VulkanModel::load(
            dir.join("tiny-model/tiny.mcf"),
            &VulkanDeviceOptions {
                kv_type,
                max_context: 128,
                ..Default::default()
            },
        )
        .unwrap();
        let expanded = model
            .expand_media_prompt(&prompt, &[2, 3, 58, 60, 59, 4, 5, 6], &mut |_| Ok(vec![]))
            .unwrap();
        assert_eq!(
            expanded.tokens,
            from_value::<Vec<i32>>(mm["input_ids"].clone()).unwrap()
        );
        assert_eq!(
            expanded.rope_delta,
            mm["rope_delta"].as_i64().unwrap() as isize
        );
        for name in ["image", "video"] {
            let grid: Vec<[usize; 3]> = from_value(data[name]["grid_thw"].clone()).unwrap();
            let mut pixels = rows(&data[name]["pixel_values"]);
            let got = if name == "image" {
                projection(&expanded)
            } else {
                flatten(model.encode_vision(&pixels, &grid).unwrap())
            };
            pixels.reverse();
            let wrong = flatten(model.encode_vision(&pixels, &grid).unwrap());
            check(
                name,
                &got,
                &rows(&data[name]["pooler_output"]),
                &wrong,
                1e-5,
            );
            assert!(model.encode_vision(&pixels[1..], &grid).is_err());
        }
        let mut bad = expanded.clone();
        bad.positions_3d.as_mut().unwrap().pop();
        assert!(model.prefill_multimodal(&bad).is_err());
        bad = expanded.clone();
        bad.bidirectional_image_attn = true;
        assert!(model.prefill_multimodal(&bad).is_err());
        assert!(model.prefill_embeds(&[1], &[Some(vec![1.])]).is_err());
        assert_eq!(model.position(), 0);

        let logits = model.prefill_multimodal(&expanded).unwrap();
        assert!(model.prefill_multimodal(&expanded).is_err());
        let mut next = argmax_i32(&logits);
        let mut worst = 0.0f32;
        for (step, reference) in decode.iter().enumerate() {
            assert_eq!(next, greedy[step]);
            let got = model.forward_token(next as u32).unwrap();
            worst = worst.max(diff(&got, reference));
            next = argmax_i32(&got);
        }
        model.reset();
        let one_d = model
            .prefill_embeds(&expanded.tokens, &expanded.embeds)
            .unwrap();
        let plain = model.forward_token(greedy[0] as u32).unwrap();
        let disc = diff(&plain, &decode[0]);
        model.reset();
        let mut no_offset = expanded.clone();
        no_offset.rope_delta = 0;
        model.prefill_multimodal(&no_offset).unwrap();
        let delta_disc = diff(&model.forward_token(greedy[0] as u32).unwrap(), &decode[0]);
        eprintln!(
            "Qwen {kv_type:?} decode: max_abs={worst:.3e} wrong_1d={disc:.3e} wrong_offset={delta_disc:.3e}"
        );
        check(
            &format!("Qwen {kv_type:?} prefill"),
            &logits,
            &want,
            &one_d,
            tol,
        );
        assert!(worst < tol && disc > 1e-2 && disc > 10. * worst && delta_disc > tol);
        if kv_type == VulkanKvType::F16 {
            let mut swapped = expanded.clone();
            for position in swapped.positions_3d.as_mut().unwrap() {
                position.swap(1, 2);
            }
            model.reset();
            let wrong = diff(&model.prefill_multimodal(&swapped).unwrap(), &want);
            eprintln!("Qwen {kv_type:?} swapped H/W: {wrong:.3e}");
            assert!(wrong > tol);
        }
        model.reset();
        assert_eq!(logits, model.prefill_multimodal(&expanded).unwrap());
    }
}

#[test]
fn unsupported_vision_is_not_a_text_prompt() {
    if let Err(e) = VulkanDevice::new() {
        mantle_testkit::skip!("Vulkan: {e}");
        return;
    }
    let model = VulkanModel::load(
        fixture("oracle/muse_glimmer/tiny.mcf"),
        &VulkanDeviceOptions::default(),
    )
    .unwrap();
    let input = MediaInput {
        images: vec![vec![0]],
        ..Default::default()
    };
    let err = model
        .expand_media_prompt(&input, &[3], &mut |_| Ok(vec![]))
        .unwrap_err();
    assert!(err.contains("no vision tower supported on Vulkan"));
}

#[test]
fn lfm3_vision_and_omni_use_native_projections_and_splice() {
    use mantle_engine::forward::Model as CpuModel;
    use mantle_engine::multimodal::expand_prompt;

    if let Err(e) = VulkanDevice::new() {
        mantle_testkit::skip!("Vulkan: {e}");
        return;
    }
    // The small text fixture has a nontrivial embedding norm that must not
    // be applied to the projected rows. Both towers use the shared loaders.
    let file = lfm_fixture::File::new();
    let reference = file.load();
    let mut model =
        VulkanModel::from_instance(file.load(), &VulkanDeviceOptions::default()).unwrap();
    let raw = [2, 10, 3, 14, 4];
    let media = MediaInput {
        images: vec![std::fs::read(fixture("testdata/vision/lfm3vl_test_256.png")).unwrap()],
        audio: vec![std::fs::read(fixture("testdata/audio/lfm3omni_test.wav")).unwrap()],
        ..Default::default()
    };
    let expected = expand_prompt(&reference, &media, &raw, &mut |_| Ok(vec![])).unwrap();
    let got = model
        .expand_media_prompt(&media, &raw, &mut |_| Ok(vec![]))
        .unwrap();
    assert_eq!(got.tokens, expected.tokens);
    let mut changed = media.clone();
    changed.images[0] = std::fs::read(fixture("testdata/vision/lfm3vl_video_frame2.png")).unwrap();
    changed.audio[0][44..].fill(0);
    let wrong = model
        .expand_media_prompt(&changed, &raw, &mut |_| Ok(vec![]))
        .unwrap();
    for (name, id) in [("LFM3-VL", 10), ("LFM3-Omni", 14)] {
        let rows = |prompt: &ExpandedPrompt| -> Vec<f32> {
            prompt
                .tokens
                .iter()
                .zip(&prompt.embeds)
                .filter(|(t, _)| **t == id)
                .flat_map(|(_, v)| v.as_ref().unwrap().iter().copied())
                .collect()
        };
        check(name, &rows(&got), &rows(&expected), &rows(&wrong), 5e-5);
    }
    let tower = reference.vision.as_ref().unwrap();
    let grid = [[2, 10, 16]];
    let mut pixels: Vec<_> = (0..320 * tower.config().patch_dim())
        .map(|i| (i as f32 * 0.017).sin())
        .collect();
    let target = flatten(tower.encode(&pixels, &grid).unwrap());
    let actual = flatten(model.encode_vision(&pixels, &grid).unwrap());
    pixels.reverse();
    let reordered = flatten(model.encode_vision(&pixels, &grid).unwrap());
    check(
        "LFM3-VL tiled two-frame attention",
        &actual,
        &target,
        &reordered,
        5e-5,
    );

    let mut cpu = CpuModel::new(reference).unwrap();
    let target = cpu.prefill_multimodal(&expected).unwrap();
    let logits = model.prefill_multimodal(&got).unwrap();
    model.reset();
    let dropped = Model::prefill(&mut model, &got.tokens).unwrap();
    check("LFM tower splice", &logits, &target, &dropped, 1e-3);
}
