//! Exercise the production routed decoder and isolate stream mixing and
//! sparse selection with the original transformer captures.

use std::path::Path;

use mantle_engine::forward::Model;
use mantle_engine::kv::KvDtype;
use mantle_engine::loader::{LoadOptions, load_model};
use mantle_engine::runtime::{HeadInput, Instance};
use mantle_testkit::max_abs_diff_checked;
use serde_json::Value;

use super::Step;
use crate::model::{LayerMixer, validate::validate_supported};
use crate::{VulkanDevice, VulkanDeviceOptions, VulkanKvType, VulkanModel, as_bytes, as_bytes_mut};

fn oracle() -> &'static Path {
    Path::new(env!("CARGO_MANIFEST_DIR")).parent().unwrap()
}

fn fixture() -> Value {
    let file = oracle().join("oracle/qwen4_moe/tiny.json");
    serde_json::from_slice(&std::fs::read(file).unwrap()).unwrap()
}

fn routed() -> Instance {
    let opts = LoadOptions {
        cache_type: KvDtype::F16,
        ..Default::default()
    };
    let model = load_model(
        oracle().join("oracle/qwen4_moe/tiny-model/tiny.mcf"),
        64,
        &opts,
    )
    .unwrap();
    assert!(model.layers.iter().any(|l| l.moe.is_some()));
    model
}

fn inputs(f: &Value) -> Vec<u32> {
    serde_json::from_value(f["input_ids"].clone()).unwrap()
}

fn floats(v: &Value) -> Vec<f32> {
    serde_json::from_value(v.clone()).unwrap()
}

fn diff(got: &[f32], want: &[f32]) -> f32 {
    assert!(got.iter().all(|x| x.is_finite()));
    max_abs_diff_checked(got, want, "Qwen4")
}

#[test]
fn validation_requires_coherent_streams_table_and_full_index_cache() {
    let mut instance = routed();
    let validate = |model: &Instance| validate_supported(model, VulkanKvType::F16);
    let plan = validate(&instance).unwrap();
    assert!(plan.weights > 0 && plan.scratch > 0);
    let i = instance
        .layers
        .iter()
        .position(|l| l.qsa_indexer.is_some())
        .unwrap();
    instance.layers[i].attn_window = 4;
    assert!(validate(&instance).is_err());
    instance.layers[i].attn_window = 0;
    let layer = instance
        .layers
        .iter()
        .position(|l| l.ngram_embed.is_some())
        .unwrap();
    instance.layers[layer]
        .ngram_embed
        .as_mut()
        .unwrap()
        .head_sizes[0] = 0;
    assert!(validate(&instance).is_err());
    instance.layers[layer].ngram_embed = None;
    validate(&instance).unwrap();
    let HeadInput::Streams(head) = &mut instance.head_input else {
        unreachable!()
    };
    head.streams += 1;
    assert!(validate(&instance).is_err());
}

#[test]
fn engram_mix_and_head_follow_oracle_across_eos_and_conv_wrap() {
    if let Err(e) = VulkanDevice::new() {
        eprintln!("skipping Qwen4 stream gate: {e}");
        return;
    }
    let f = fixture();
    let ids = inputs(&f);
    let instance = routed();
    let i = instance
        .layers
        .iter()
        .position(|l| l.ngram_embed.is_some())
        .unwrap();
    let mut vk = VulkanModel::from_instance(instance, &VulkanDeviceOptions::default()).unwrap();
    let staging = vk.staging.staging(&vk.dev).unwrap();
    let streams = vk.extras.streams.as_mut().unwrap();
    let step = Step {
        dev: &vk.dev,
        reg: &vk.reg,
        scratch: &vk.scratch,
        eps: vk.rms_epsilon,
    };
    let width = vk.hidden * streams.buffers.count as usize;
    let prev = floats(&f["layers"][i - 1]);
    let last = floats(&f["layers"][vk.layers.len() - 1]);
    let ple = floats(&f["ple"]);
    let mixed = floats(&f["hc_in"][2 * i]["mixed"]);
    let head = floats(&f["final_mix"]);
    let mut worst = 0f32;
    let mut wrong = 0f32;
    let mut got = vec![0f32; width];
    for (pos, &id) in ids.iter().enumerate() {
        let wide = pos * width..(pos + 1) * width;
        let row = pos * vk.hidden..(pos + 1) * vk.hidden;
        streams.layers[i]
            .engram
            .as_mut()
            .unwrap()
            .stage(id, pos as u32)
            .unwrap();
        let state = streams.buffers.state;
        staging
            .upload_bytes(&vk.dev, &mut vk.cmd, state, as_bytes(&prev[wide.clone()]))
            .unwrap();
        vk.cmd.begin(&vk.dev).unwrap();
        streams
            .attention(&step, &mut vk.cmd, i, vk.layers[i].attn_norm, pos as u32)
            .unwrap();
        vk.cmd.submit_and_wait(&vk.dev).unwrap();
        staging
            .download_bytes(&vk.dev, &mut vk.cmd, state, as_bytes_mut(&mut got))
            .unwrap();
        for (v, x) in got.iter_mut().zip(&prev[wide.clone()]) {
            *v -= x;
        }
        worst = worst.max(diff(&got, &ple[wide.clone()]));
        let norm = vk.scratch.norm_buf.as_slice();
        let out = &mut got[..vk.hidden];
        staging
            .download_bytes(&vk.dev, &mut vk.cmd, norm, as_bytes_mut(out))
            .unwrap();
        worst = worst.max(diff(out, &mixed[row.clone()]));
        staging
            .upload_bytes(&vk.dev, &mut vk.cmd, state, as_bytes(&last[wide]))
            .unwrap();
        vk.cmd.begin(&vk.dev).unwrap();
        streams.head(&step, &mut vk.cmd, vk.output_norm).unwrap();
        vk.cmd.submit_and_wait(&vk.dev).unwrap();
        staging
            .download_bytes(&vk.dev, &mut vk.cmd, norm, as_bytes_mut(out))
            .unwrap();
        worst = worst.max(diff(out, &head[row.clone()]));
        wrong = wrong.max(diff(out, &mixed[row]));
    }
    eprintln!("Engram/streams/head max={worst:.3e}, wrong mixer={wrong:.3e}");
    assert!(worst < 1e-5 && wrong > 1e-2);
}

#[test]
fn qsa_gathers_the_oracle_selection_in_both_cache_formats() {
    if let Err(e) = VulkanDevice::new() {
        eprintln!("skipping QSA gate: {e}");
        return;
    }
    let f = fixture();
    let tokens = inputs(&f).len();
    let mut rejected_dense = 0;
    for kv_type in [VulkanKvType::F16, VulkanKvType::Q8] {
        let opts = VulkanDeviceOptions {
            kv_type,
            ..Default::default()
        };
        let instance = routed();
        let mut vk = VulkanModel::from_instance(instance, &opts).unwrap();
        let staging = vk.staging.staging(&vk.dev).unwrap();
        let step = Step {
            dev: &vk.dev,
            reg: &vk.reg,
            scratch: &vk.scratch,
            eps: vk.rms_epsilon,
        };
        for entry in f["indexer"].as_array().unwrap() {
            let i = entry["layer"].as_u64().unwrap() as usize;
            let input = floats(&f["hc_in"][2 * i]["mixed"]);
            let positions: Vec<i32> = serde_json::from_value(entry["indices"].clone()).unwrap();
            let idx = vk.extras.indexer(i).unwrap();
            let LayerMixer::Attention(attn) = &vk.layers[i].mixer else {
                unreachable!()
            };
            let cache = vk.kv_caches[i].as_ref().unwrap();
            let words = cache.kv_stride / if cache.is_q8 { 4 } else { 2 };
            let markers: Vec<u32> = (0..(tokens * words) as u32).collect();
            for buf in [&cache.k_data, &cache.v_data] {
                staging
                    .upload_bytes(&vk.dev, &mut vk.cmd, buf.as_slice(), as_bytes(&markers))
                    .unwrap();
            }
            if cache.is_q8 {
                for buf in [&cache.k_scales, &cache.v_scales].into_iter().flatten() {
                    staging
                        .upload_bytes(
                            &vk.dev,
                            &mut vk.cmd,
                            buf.as_slice(),
                            as_bytes(&markers[..tokens * (words / 8)]),
                        )
                        .unwrap();
                }
            }
            for (pos, row) in positions.chunks_exact(positions.len() / tokens).enumerate() {
                let x = &input[pos * vk.hidden..(pos + 1) * vk.hidden];
                staging
                    .upload_bytes(
                        &vk.dev,
                        &mut vk.cmd,
                        vk.scratch.norm_buf.as_slice(),
                        as_bytes(x),
                    )
                    .unwrap();
                vk.cmd.begin(&vk.dev).unwrap();
                let (chosen, len) = idx
                    .select(&step, &mut vk.cmd, attn, cache, pos as u32)
                    .unwrap();
                vk.cmd.submit_and_wait(&vk.dev).unwrap();
                let mut expected: Vec<_> = row
                    .iter()
                    .filter_map(|&v| usize::try_from(v).ok())
                    .collect();
                expected.sort_unstable();
                assert_eq!(len, expected.len());
                rejected_dense += usize::from(len != pos + 1);
                for (buf, stride) in [
                    (Some(&chosen.k_data), words),
                    (Some(&chosen.v_data), words),
                    (chosen.k_scales.as_ref(), words / 8),
                    (chosen.v_scales.as_ref(), words / 8),
                ] {
                    let Some(buf) = buf else { continue };
                    let mut got = vec![0u32; len * stride];
                    staging
                        .download_bytes(
                            &vk.dev,
                            &mut vk.cmd,
                            buf.as_slice(),
                            as_bytes_mut(&mut got),
                        )
                        .unwrap();
                    for (&src, actual) in expected.iter().zip(got.chunks_exact(stride)) {
                        assert_eq!(
                            actual,
                            &markers[src * stride..(src + 1) * stride],
                            "{kv_type} layer {i} token {pos}"
                        );
                    }
                }
                // The fixture deliberately avoids boundary ties. A zero query
                // instead ties every score at zero and must keep the first blocks.
                staging
                    .upload_bytes(
                        &vk.dev,
                        &mut vk.cmd,
                        vk.scratch.norm_buf.as_slice(),
                        as_bytes(&vec![0.0f32; vk.hidden]),
                    )
                    .unwrap();
                vk.cmd.begin(&vk.dev).unwrap();
                let (chosen, len) = idx
                    .select(&step, &mut vk.cmd, attn, cache, (tokens - 1) as u32)
                    .unwrap();
                vk.cmd.submit_and_wait(&vk.dev).unwrap();
                let mut got = vec![0u32; len * words];
                staging
                    .download_bytes(
                        &vk.dev,
                        &mut vk.cmd,
                        chosen.k_data.as_slice(),
                        as_bytes_mut(&mut got),
                    )
                    .unwrap();
                assert_eq!(got, markers[..len * words], "earlier blocks win ties");
            }
        }
    }
    eprintln!("QSA packed rows exact; always-dense would fail {rejected_dense} selections");
    assert!(rejected_dense > 0);
}

#[test]
fn stream_forward_prefill_and_reset_match_shared_decoder() {
    if let Err(e) = VulkanDevice::new() {
        eprintln!("skipping Qwen4 forward gate: {e}");
        return;
    }
    let ids = inputs(&fixture());
    let mut vk = VulkanModel::from_instance(routed(), &VulkanDeviceOptions::default()).unwrap();
    let mut cpu = Model::new(routed()).unwrap();
    let mut unbounded = routed();
    for q in unbounded
        .layers
        .iter_mut()
        .filter_map(|l| l.qsa_indexer.as_mut())
    {
        q.budget = ids.len();
    }
    let mut control = Model::new(unbounded).unwrap();
    let mut worst = 0f32;
    let mut wrong = 0f32;
    let mut last = Vec::new();
    for &id in &ids {
        let expected = cpu.forward_token(id as i32).unwrap();
        last = vk.forward_token(id).unwrap();
        worst = worst.max(diff(&last, &expected));
        assert_eq!(
            mantle_testkit::argmax(&last),
            mantle_testkit::argmax(&expected)
        );
        wrong = wrong.max(diff(&control.forward_token(id as i32).unwrap(), &expected));
    }
    assert!(!vk.rewind(1));
    assert!(vk.forward_block(&ids[..2]).is_none());
    vk.reset();
    let replay = diff(&vk.prefill(&ids).unwrap(), &last);
    eprintln!("stream decoder max={worst:.3e}, reset/prefill={replay:.3e}, no pruning={wrong:.3e}");
    assert!(worst < 2e-4 && replay < 1e-6 && wrong > 1e-3);
}
