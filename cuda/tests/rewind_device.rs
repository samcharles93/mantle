//! Rewinding the device model keeps a prefix of its KV cache, so a prompt that
//! changes partway prefills only its tail. The tail's logits must match a fresh
//! device prefill of the whole prompt, and must not match running the tail on
//! top of the old prompt, which is what a rewind that failed to move the
//! position would do.
//!
//! The tiny MiniCPM5 checkpoint is attention-only and rewinds; the tiny
//! LFM2-MoE checkpoint has short-conv layers and refuses. Both route their
//! experts on the host, which leaves the attention path on the device.
//!
//! Without a CUDA device the test prints why it skipped.

use std::path::{Path, PathBuf};

use mantle_cuda::{
    Cuda, DType, DeviceKvType, DeviceModel, DeviceOptions, excise_kv_f16, excise_kv_q8,
    store_kv_f16_rows, store_kv_q8_rows,
};
use mantle_decoding::sampler::{Sampler, SamplerConfig};
use mantle_engine::generate::{Decoder, Generator, Model};
use mantle_engine::kv::{AttnCache, KvDtype, RopeShift};
use mcf::{
    FLAG_TENSOR_DATA_ALIGNED64, SectionType, TENSOR_INDEX_VERSION, TensorIndex, TensorIndexRecord,
    Writer, encode_tensor_index_section,
};

fn fixture(name: &str) -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("../oracle")
        .join(name)
        .join("tiny-model/tiny.mcf")
}

fn load(name: &str) -> DeviceModel {
    let options = DeviceOptions {
        max_context: 64,
        host_routed_experts: true,
        ..DeviceOptions::default()
    };
    DeviceModel::load(Cuda::new().expect("CUDA"), fixture(name), &options).expect("device load")
}

fn tokens(seed: i32, n: i32) -> Vec<i32> {
    (0..n).map(|i| (seed + i * 7) % 60 + 2).collect()
}

/// Largest absolute difference over the largest reference magnitude.
fn relative(got: &[f32], want: &[f32]) -> f32 {
    let scale = want.iter().fold(0.0f32, |m, v| m.max(v.abs())).max(1e-30);
    mantle_testkit::max_abs_diff_checked(got, want, "logits") / scale
}

#[test]
fn a_rewound_device_prefill_matches_a_fresh_one() {
    if Cuda::new().is_err() {
        eprintln!("skip: no CUDA device");
        return;
    }
    let _gpu_guard = mantle_testkit::gpu_lock();
    let (kept, dropped, tail) = (tokens(1, 12), tokens(30, 10), tokens(50, 8));

    let mut fresh = load("minicpm5_moe");
    let want = Model::prefill(&mut fresh, &[kept.as_slice(), &tail].concat()).expect("fresh");
    drop(fresh);

    let mut model = load("minicpm5_moe");
    Model::prefill(&mut model, &[kept.as_slice(), &dropped].concat()).expect("first prefill");
    assert!(
        Model::rewind(&mut model, kept.len()),
        "an attention-only model rewinds"
    );
    let got = Model::prefill(&mut model, &tail).expect("tail prefill");
    assert!(
        !Model::rewind(&mut model, 64),
        "a position past the current one"
    );
    drop(model);

    let mut stale = load("minicpm5_moe");
    Model::prefill(&mut stale, &[kept.as_slice(), &dropped].concat()).expect("first prefill");
    let wrong = Model::prefill(&mut stale, &tail).expect("stale tail");

    let residual = relative(&got, &want);
    let without_rewind = relative(&wrong, &want);
    eprintln!("rewound {residual:.2e}, without the rewind {without_rewind:.2e}");
    // Measured 0 on an RTX 3050 Laptop (sm_86). The bound leaves room for a
    // prefill path that attends to the kept rows before rounding them into the
    // F16 cache, where the rewound prefill reads them back from it.
    assert!(residual < 5e-3, "rewound residual {residual:.2e}");
    assert!(
        without_rewind > 5e-2,
        "the check cannot tell: {without_rewind:.2e}"
    );
}

#[test]
fn a_recurrent_device_model_refuses_to_rewind() {
    if Cuda::new().is_err() {
        eprintln!("skip: no CUDA device");
        return;
    }
    let _gpu_guard = mantle_testkit::gpu_lock();
    let mut model = load("lfm2_moe");
    Model::prefill(&mut model, &tokens(1, 12)).expect("prefill");
    assert!(
        !Model::rewind(&mut model, 4),
        "short-conv state has no earlier copy"
    );
}

fn check_checkpoint_rewind_gpu(name: &str, kept_len: usize, tol: f32) {
    if Cuda::new().is_err() {
        eprintln!("skip: no CUDA device");
        return;
    }
    let _gpu_guard = mantle_testkit::gpu_lock();
    let (kept, dropped, tail) = (tokens(3, kept_len as i32), tokens(29, 10), tokens(47, 8));

    let mut fresh = load(name);
    let want = Model::prefill(&mut fresh, &[kept.as_slice(), &tail].concat()).expect("fresh");
    drop(fresh);

    let mut model = load(name);
    assert!(
        Model::needs_checkpoint(&model),
        "{name} requires checkpointing"
    );
    Model::prefill(&mut model, &kept).expect("kept prefill");
    Model::checkpoint(&mut model);
    Model::prefill(&mut model, &dropped).expect("dropped prefill");
    // Uncheckpointed intermediate position refuses exact `rewind`, while
    // `rewind_to` lands cleanly on the saved checkpoint at `kept_len`.
    assert!(!Model::rewind(&mut model, kept_len + 3));
    assert_eq!(Model::rewind_to(&mut model, kept_len + 3), Some(kept_len));
    let got = Model::prefill(&mut model, &tail).expect("tail prefill");
    drop(model);

    let mut stale = load(name);
    Model::prefill(&mut stale, &[kept.as_slice(), &dropped].concat()).expect("stale prefill");
    let wrong = Model::prefill(&mut stale, &tail).expect("stale tail");

    let residual = relative(&got, &want);
    let without_rewind = relative(&wrong, &want);
    eprintln!("{name} gpu checkpoint rewind {residual:.2e}, stale {without_rewind:.2e}");
    assert!(residual < tol, "{name}: rewound residual {residual:.2e}");
    assert!(
        without_rewind > 1e-2,
        "{name}: check cannot tell ({without_rewind:.2e})"
    );
}

#[test]
fn checkpoints_enable_gpu_rewind_for_recurrent_qsa_and_looped() {
    check_checkpoint_rewind_gpu("lfm2_moe", 12, 5e-3);
    // kept_len=12 exceeds qwen4_moe's tiny indexer_budget (8), exercising DeltaNet + QSA + ngram.
    check_checkpoint_rewind_gpu("qwen4_moe", 12, 5e-3);
    // kept_len=12 wraps inkling's tiny sliding_window_size (8), exercising looped + conv + ring KV.
    check_checkpoint_rewind_gpu("inkling", 12, 5e-3);
}

struct TempMcf(PathBuf);

impl Drop for TempMcf {
    fn drop(&mut self) {
        let _ = std::fs::remove_file(&self.0);
    }
}

/// Repacks `oracle/inkling/tiny-model/tiny.mcf` from `head_dim=16` (`4` Q / `2` KV heads)
/// to `head_dim=32` (`2` Q / `1` KV head) so `q_dim=64` and `kv_stride=32` stay unchanged
/// while meeting `DeviceKvType::Q8`'s 32-element head-dimension requirement.
fn make_head_dim32_inkling_mcf(tag: &str) -> TempMcf {
    let src = mcf::File::open(fixture("inkling")).expect("open inkling tiny.mcf");
    let pid = std::process::id();
    let dst_path = std::env::temp_dir().join(format!("mantle-inkling-hd32-{tag}-{pid}.mcf"));
    let out = std::fs::File::create(&dst_path).expect("create temp inkling mcf");
    let mut writer = Writer::new(out).expect("writer");
    writer.require_minor(4).expect("minor 4");
    writer
        .add_flags(FLAG_TENSOR_DATA_ALIGNED64)
        .expect("align64 flag");

    for sec in src.sections() {
        if matches!(
            sec.ty,
            SectionType::TENSOR_DATA
                | SectionType::TENSOR_INDEX
                | SectionType::QUANT_INFO
                | SectionType::AUX_DATA
        ) {
            continue;
        }
        let mut payload = src.read_section(sec).expect("read section");
        if sec.ty == SectionType::HF_CONFIG_JSON {
            let mut cfg: serde_json::Value =
                serde_json::from_slice(&payload).expect("parse inkling hf config");
            for (key, val) in [
                ("head_dim", 32u64),
                ("swa_head_dim", 32),
                ("num_attention_heads", 2),
                ("swa_num_attention_heads", 2),
                ("num_key_value_heads", 1),
                ("swa_num_key_value_heads", 1),
            ] {
                let slot = cfg
                    .get_mut(key)
                    .unwrap_or_else(|| panic!("missing {key} in tiny inkling config"));
                *slot = serde_json::Value::from(val);
            }
            payload = serde_json::to_vec(&cfg).expect("encode inkling hf config");
        }
        writer
            .write_section(sec.ty, sec.version, &payload)
            .expect("write metadata section");
    }

    let index_sec = src
        .section(SectionType::TENSOR_INDEX)
        .expect("tensor index");
    let index_bytes = src.read_section(index_sec).expect("read index");
    let src_index = TensorIndex::parse(&index_bytes).expect("parse tensor index");
    let mut td = writer
        .begin_section(SectionType::TENSOR_DATA, 1)
        .expect("begin tensor data");
    let mut new_records = Vec::with_capacity(src_index.count());
    for i in 0..src_index.count() {
        let entry = src_index.entry(i).expect("entry");
        let name = src_index.name(i).expect("name");
        let shape = src_index.shape(i).expect("shape");
        let bytes = src
            .read_range(entry.data_off, entry.data_size)
            .expect("read tensor bytes");
        let (new_shape, slice): (Vec<u64>, &[u8]) = if name.ends_with(".attn.q_l2_clip.scale") {
            assert_eq!(shape.as_slice(), [4, 16], "unexpected shape for {name}");
            (vec![2, 32], &bytes)
        } else if name.ends_with(".attn.attn_sink_proj.weight") {
            assert_eq!(shape.as_slice(), [4, 64], "unexpected shape for {name}");
            (vec![2, 64], &bytes[..bytes.len() / 2])
        } else if name.ends_with(".attn.wr_du.weight") {
            assert_eq!(shape.as_slice(), [16, 64], "unexpected shape for {name}");
            (vec![8, 64], &bytes[..bytes.len() / 2])
        } else if name.ends_with(".attn.rel_l2_clip.scale") {
            assert_eq!(shape.as_slice(), [4, 4], "unexpected shape for {name}");
            (vec![2, 4], &bytes[..bytes.len() / 2])
        } else if name.ends_with(".attn.k_sconv.weight_proj")
            || name.ends_with(".attn.v_sconv.weight_proj")
        {
            assert_eq!(shape.as_slice(), [8, 64], "unexpected shape for {name}");
            (vec![4, 64], &bytes[..bytes.len() / 2])
        } else {
            (shape, &bytes)
        };
        td.align(64).expect("align64");
        let off = td.current_abs_offset().expect("abs offset");
        td.write_all(slice).expect("write tensor bytes");
        new_records.push(TensorIndexRecord {
            name: name.to_string(),
            dtype: entry.dtype,
            shape: new_shape,
            shard_index: 0,
            data_off: off,
            data_size: slice.len() as u64,
        });
    }
    td.end().expect("end tensor data");
    let index = encode_tensor_index_section(&new_records).expect("encode index");
    writer
        .write_section(SectionType::TENSOR_INDEX, TENSOR_INDEX_VERSION, &index)
        .expect("write index");
    writer.finalise().expect("finalise");
    TempMcf(dst_path)
}

#[test]
fn looped_q8_ring_wrap_checkpoint_rewind_matches_fresh_prefill() {
    if Cuda::new().is_err() {
        eprintln!("skip: no CUDA device");
        return;
    }
    let _gpu_guard = mantle_testkit::gpu_lock();
    let mcf_file = make_head_dim32_inkling_mcf("q8-ring-rewind");
    let load_q8 = || {
        let options = DeviceOptions {
            max_context: 64,
            host_routed_experts: true,
            kv_type: DeviceKvType::Q8,
            ..DeviceOptions::default()
        };
        let model = DeviceModel::load(Cuda::new().expect("CUDA"), &mcf_file.0, &options)
            .expect("device Q8 load");
        assert_eq!(model.kv_type(), DeviceKvType::Q8);
        model
    };

    // sliding_window_size = 8: kept (12) wraps the Q8 ring before checkpoint,
    // dropped (10) + dec_extra (2) overwrite every ring slot past the checkpoint,
    // and tail (8) + final_tok verify both batched Q8 prefill and decode after rewind.
    let kept = tokens(3, 12);
    let dropped = tokens(29, 10);
    let dec_extra = tokens(19, 2);
    let tail = tokens(47, 8);
    let final_tok = 17;

    let mut fresh = load_q8();
    let want_tail =
        Model::prefill(&mut fresh, &[kept.as_slice(), &tail].concat()).expect("fresh Q8 prefill");
    let want_dec = Model::forward_token(&mut fresh, final_tok).expect("fresh Q8 decode");
    drop(fresh);

    let mut model = load_q8();
    assert!(
        Model::needs_checkpoint(&model),
        "looped Q8 ring model requires checkpointing"
    );
    Model::prefill(&mut model, &kept).expect("kept Q8 prefill");
    Model::checkpoint(&mut model);
    Model::prefill(&mut model, &dropped).expect("dropped Q8 prefill");
    for &tok in &dec_extra {
        Model::forward_token(&mut model, tok).expect("dropped Q8 decode");
    }
    assert!(!Model::rewind(&mut model, kept.len() + 3));
    assert_eq!(
        Model::rewind_to(&mut model, kept.len() + 3),
        Some(kept.len())
    );
    let got_tail = Model::prefill(&mut model, &tail).expect("tail Q8 prefill");
    let got_dec = Model::forward_token(&mut model, final_tok).expect("tail Q8 decode");
    drop(model);

    let mut stale = load_q8();
    Model::prefill(
        &mut stale,
        &[kept.as_slice(), &dropped, &dec_extra].concat(),
    )
    .expect("stale Q8 prefill");
    let wrong_tail = Model::prefill(&mut stale, &tail).expect("stale Q8 tail");
    let wrong_dec = Model::forward_token(&mut stale, final_tok).expect("stale Q8 decode");

    let tail_residual = relative(&got_tail, &want_tail);
    let tail_without_rewind = relative(&wrong_tail, &want_tail);
    let dec_residual = relative(&got_dec, &want_dec);
    let dec_without_rewind = relative(&wrong_dec, &want_dec);
    eprintln!(
        "inkling Q8 ring rewind: tail {tail_residual:.2e} (stale {tail_without_rewind:.2e}), \
         decode {dec_residual:.2e} (stale {dec_without_rewind:.2e})"
    );
    assert!(
        tail_residual < 5e-3,
        "inkling Q8 tail rewound residual {tail_residual:.2e}"
    );
    assert!(
        dec_residual < 5e-3,
        "inkling Q8 decode rewound residual {dec_residual:.2e}"
    );
    assert!(
        tail_without_rewind > 1e-2,
        "inkling Q8 tail check cannot tell ({tail_without_rewind:.2e})"
    );
    assert!(
        dec_without_rewind > 1e-2,
        "inkling Q8 decode check cannot tell ({dec_without_rewind:.2e})"
    );
}

struct StubDecoder;

impl Decoder for StubDecoder {
    fn decode(&self, _ids: &[i32]) -> Result<String, String> {
        Ok(String::new())
    }
}

#[test]
fn qwen4_generator_reuses_turn_checkpoint_when_thinking_tags_diverge() {
    if Cuda::new().is_err() {
        eprintln!("skip: no CUDA device");
        return;
    }
    let _gpu_guard = mantle_testkit::gpu_lock();
    let sampler = Sampler::new(SamplerConfig {
        temperature: 0.0,
        ..Default::default()
    });
    let mut generator = Generator::new(load("qwen4_moe"), sampler, StubDecoder, vec![]);

    // Turn 1: 24 tokens; Generator auto-checkpoints at 24 - 8 = 16, then generates 4 tokens.
    let turn1 = tokens(5, 24);
    let (ctx1, stats1) = generator.run(&turn1, 4, None).expect("turn1");
    assert_eq!(stats1.prompt_tokens, 24);
    assert_eq!(ctx1.len(), 28);

    // Turn 2 strips the last 6 tokens of turn 1 (simulating stripped `<think>` + generation
    // suffix) and appends 6 new user-turn tokens. The generator rewinds to checkpoint 16
    // rather than resetting all 22 common tokens.
    let mut turn2 = turn1[..22].to_vec();
    turn2.extend_from_slice(&tokens(40, 6));
    let (ctx2, stats2) = generator.run(&turn2, 2, None).expect("turn2");
    assert_eq!(ctx2.len(), turn2.len() + 2);
    assert_eq!(
        stats2.prompt_tokens,
        turn2.len() - 16,
        "must rewind to checkpoint 16 and prefill only suffix (got {})",
        stats2.prompt_tokens
    );
}

#[test]
fn device_excise_kv_compacts_attention_and_refuses_stateful_models() {
    if Cuda::new().is_err() {
        eprintln!("skip: no CUDA device");
        return;
    }
    let _gpu_guard = mantle_testkit::gpu_lock();
    let prefix = tokens(1, 6);
    let dropped = tokens(20, 8);
    let tail = tokens(40, 6);
    let suffix = tokens(55, 3);

    // `minicpm5_moe/tiny` has head_dim < 32, so it exercises F16 device KV
    // excision end-to-end; Q8 KV excision (requiring head_dim % 32 == 0) is
    // numerically verified in `cuda_excise_kv_f16_and_q8_match_cpu_across_multi_chunk_shift`.
    let options = DeviceOptions {
        max_context: 64,
        host_routed_experts: true,
        kv_type: DeviceKvType::F16,
        ..DeviceOptions::default()
    };
    let model = DeviceModel::load(
        Cuda::new().expect("CUDA"),
        fixture("minicpm5_moe"),
        &options,
    )
    .expect("device load");
    let sampler = Sampler::new(SamplerConfig {
        temperature: 0.0,
        ..Default::default()
    });
    let mut generator = Generator::new(model, sampler, StubDecoder, vec![]);
    let full = [prefix.as_slice(), &dropped, &tail].concat();
    let _ = generator.run(&full, 0, None).expect("full prefill");

    assert!(!generator.excise_range(0, 4), "sink tokens protected");
    assert!(
        generator.excise_range(prefix.len(), prefix.len() + dropped.len()),
        "minicpm5_moe F16 KV excision should succeed"
    );
    let next = [prefix.as_slice(), &tail, &suffix].concat();
    let (_, stats) = generator.run(&next, 1, None).expect("post-excise run");
    assert_eq!(
        stats.prompt_tokens,
        suffix.len(),
        "post-excise run must prefill only the new suffix"
    );

    for name in ["lfm2_moe", "qwen4_moe", "inkling"] {
        let mut model = load(name);
        Model::prefill(&mut model, &tokens(1, 12)).expect("prefill");
        assert!(
            !Model::excise_kv(&mut model, 4, 8),
            "{name} must refuse device KV excision"
        );
    }
}

#[test]
fn cuda_excise_kv_f16_and_q8_match_cpu_across_multi_chunk_shift() {
    let Ok(cuda) = Cuda::new() else {
        eprintln!("skip: no CUDA device");
        return;
    };
    let _gpu_guard = mantle_testkit::gpu_lock();

    let kv_heads = 2usize;
    let head_dim = 64usize;
    let kv_stride = kv_heads * head_dim;
    let half = 24usize; // partial RoPE (48 rotated, 16 pass-through)
    let cur_len = 24usize;
    let cut_start = 5usize;
    let cut_end = 8usize; // delta = 3 < tail_len = 16 -> exercises 6 disjoint chunks
    let new_len = cur_len - (cut_end - cut_start);
    let inv_freq: Vec<f64> = (0..half)
        .map(|i| 10_000.0f64.powf(-(2.0 * i as f64) / (2.0 * half as f64)))
        .collect();

    // Deterministic synthetic K and V rows across cur_len positions.
    let mut k_host = vec![0.0f32; cur_len * kv_stride];
    let mut v_host = vec![0.0f32; cur_len * kv_stride];
    for p in 0..cur_len {
        for c in 0..kv_stride {
            let idx = p * kv_stride + c;
            let x = (idx as f32) * 0.137 + 0.5;
            k_host[idx] = x.sin() * 1.7 + (x * 0.31).cos() * 0.6;
            v_host[idx] = (x * 0.73).cos() * 1.4 - (x * 0.19).sin() * 0.5;
        }
    }

    let k_src = cuda.alloc_from(&k_host).expect("k_src");
    let v_src = cuda.alloc_from(&v_host).expect("v_src");
    let inv_dev = cuda.alloc_from_f64(&inv_freq).expect("inv_freq");
    let shift = RopeShift {
        kv_heads,
        head_dim,
        inv_freq: &inv_freq,
        delta: -((cut_end - cut_start) as isize),
    };

    // --- F16 cache parity ---
    let mut k_f16 = cuda
        .alloc_typed(DType::F16, cur_len * kv_stride)
        .expect("k_f16");
    let mut v_f16 = cuda
        .alloc_typed(DType::F16, cur_len * kv_stride)
        .expect("v_f16");
    store_kv_f16_rows(
        &cuda, &mut k_f16, &mut v_f16, &k_src, &v_src, 0, 0, cur_len, kv_stride, cur_len,
    )
    .expect("store_kv_f16_rows");
    excise_kv_f16(
        &cuda,
        &mut k_f16,
        &mut v_f16,
        Some(&inv_dev),
        cut_start,
        cut_end,
        cur_len,
        kv_heads,
        head_dim,
        half,
    )
    .expect("excise_kv_f16");
    let gpu_k_f16_bytes = k_f16.snapshot_bytes_async(&cuda).expect("dl k_f16");
    let gpu_v_f16_bytes = v_f16.snapshot_bytes_async(&cuda).expect("dl v_f16");
    cuda.synchronize().expect("sync f16");
    let gpu_k_f16: Vec<u16> = gpu_k_f16_bytes
        .as_chunks::<2>()
        .0
        .iter()
        .map(|&c| u16::from_le_bytes(c))
        .collect();
    let gpu_v_f16: Vec<u16> = gpu_v_f16_bytes
        .as_chunks::<2>()
        .0
        .iter()
        .map(|&c| u16::from_le_bytes(c))
        .collect();

    let mut cpu_f16 = AttnCache::new(KvDtype::F16, kv_stride, cur_len);
    cpu_f16.ensure_pos(cur_len - 1);
    for p in 0..cur_len {
        let off = p * kv_stride;
        cpu_f16.store(
            p,
            &k_host[off..off + kv_stride],
            &v_host[off..off + kv_stride],
        );
    }
    cpu_f16
        .excise(cut_start, cut_end, cur_len, Some(shift))
        .expect("cpu f16 excise");
    let cpu_k_f16 = cpu_f16.k_f16().expect("cpu k_f16");
    let cpu_v_f16 = cpu_f16.v_f16().expect("cpu v_f16");

    let mut max_k_f16_diff = 0.0f32;
    let mut max_v_f16_diff = 0.0f32;
    let mut max_unshifted_diff = 0.0f32;
    for p in 0..new_len {
        let orig_p = if p < cut_start {
            p
        } else {
            p + (cut_end - cut_start)
        };
        for c in 0..kv_stride {
            let idx = p * kv_stride + c;
            let gk = mcf::fp16_to_f32(gpu_k_f16[idx]);
            let gv = mcf::fp16_to_f32(gpu_v_f16[idx]);
            let ck = mcf::fp16_to_f32(cpu_k_f16[idx]);
            let cv = mcf::fp16_to_f32(cpu_v_f16[idx]);
            max_k_f16_diff = max_k_f16_diff.max((gk - ck).abs());
            max_v_f16_diff = max_v_f16_diff.max((gv - cv).abs());
            if p >= cut_start {
                max_unshifted_diff =
                    max_unshifted_diff.max((gk - k_host[orig_p * kv_stride + c]).abs());
            }
        }
    }
    eprintln!(
        "cuda excise F16: max_k={max_k_f16_diff:.2e}, max_v={max_v_f16_diff:.2e}, unshifted={max_unshifted_diff:.2e}"
    );
    assert!(
        max_k_f16_diff < 5e-3,
        "F16 K mismatch vs CPU: {max_k_f16_diff:.2e}"
    );
    assert!(
        max_v_f16_diff < 2e-3,
        "F16 V mismatch vs CPU: {max_v_f16_diff:.2e}"
    );
    assert!(
        max_unshifted_diff > 0.5,
        "F16 RoPE shift did not discriminate ({max_unshifted_diff:.2e})"
    );

    // --- Q8 cache parity ---
    let blocks_per_row = kv_stride / 32;
    let mut k_q8 = cuda
        .alloc_typed(DType::I8, cur_len * kv_stride)
        .expect("k_q8");
    let mut k_scales = cuda
        .alloc_typed(DType::F32, cur_len * blocks_per_row)
        .expect("k_scales");
    let mut v_q8 = cuda
        .alloc_typed(DType::I8, cur_len * kv_stride)
        .expect("v_q8");
    let mut v_scales = cuda
        .alloc_typed(DType::F32, cur_len * blocks_per_row)
        .expect("v_scales");
    store_kv_q8_rows(
        &cuda,
        &mut k_q8,
        &mut k_scales,
        &mut v_q8,
        &mut v_scales,
        &k_src,
        &v_src,
        0,
        0,
        cur_len,
        kv_stride,
        blocks_per_row,
        cur_len,
    )
    .expect("store_kv_q8_rows");
    excise_kv_q8(
        &cuda,
        &mut k_q8,
        &mut k_scales,
        &mut v_q8,
        &mut v_scales,
        Some(&inv_dev),
        cut_start,
        cut_end,
        cur_len,
        kv_heads,
        head_dim,
        half,
        blocks_per_row,
    )
    .expect("excise_kv_q8");
    let gpu_k_q8_bytes = k_q8.snapshot_bytes_async(&cuda).expect("dl k_q8");
    let gpu_v_q8_bytes = v_q8.snapshot_bytes_async(&cuda).expect("dl v_q8");
    cuda.synchronize().expect("sync q8");
    let mut gpu_k_sc = vec![0.0f32; cur_len * blocks_per_row];
    let mut gpu_v_sc = vec![0.0f32; cur_len * blocks_per_row];
    k_scales.download(&cuda, &mut gpu_k_sc).expect("dl k_sc");
    v_scales.download(&cuda, &mut gpu_v_sc).expect("dl v_sc");

    let mut cpu_q8 = AttnCache::new(KvDtype::Q8, kv_stride, cur_len);
    cpu_q8.ensure_pos(cur_len - 1);
    for p in 0..cur_len {
        let off = p * kv_stride;
        cpu_q8.store(
            p,
            &k_host[off..off + kv_stride],
            &v_host[off..off + kv_stride],
        );
    }
    cpu_q8
        .excise(cut_start, cut_end, cur_len, Some(shift))
        .expect("cpu q8 excise");
    let (cpu_k_q8, cpu_k_sc) = cpu_q8.k_q8().expect("cpu k_q8");
    let (cpu_v_q8, cpu_v_sc) = cpu_q8.v_q8().expect("cpu v_q8");

    let mut max_k_q8_diff = 0.0f32;
    let mut max_v_q8_diff = 0.0f32;
    let mut max_q8_unshifted = 0.0f32;
    for p in 0..new_len {
        let orig_p = if p < cut_start {
            p
        } else {
            p + (cut_end - cut_start)
        };
        for c in 0..kv_stride {
            let idx = p * kv_stride + c;
            let blk = p * blocks_per_row + c / 32;
            let gk = (gpu_k_q8_bytes[idx] as i8 as f32) * gpu_k_sc[blk];
            let gv = (gpu_v_q8_bytes[idx] as i8 as f32) * gpu_v_sc[blk];
            let ck = (cpu_k_q8[idx] as f32) * cpu_k_sc[blk];
            let cv = (cpu_v_q8[idx] as f32) * cpu_v_sc[blk];
            max_k_q8_diff = max_k_q8_diff.max((gk - ck).abs());
            max_v_q8_diff = max_v_q8_diff.max((gv - cv).abs());
            if p >= cut_start {
                max_q8_unshifted =
                    max_q8_unshifted.max((gk - k_host[orig_p * kv_stride + c]).abs());
            }
        }
    }
    eprintln!(
        "cuda excise Q8:  max_k={max_k_q8_diff:.2e}, max_v={max_v_q8_diff:.2e}, unshifted={max_q8_unshifted:.2e}"
    );
    assert!(
        max_k_q8_diff < 5e-2,
        "Q8 K mismatch vs CPU: {max_k_q8_diff:.2e}"
    );
    assert!(
        max_v_q8_diff < 5e-2,
        "Q8 V mismatch vs CPU: {max_v_q8_diff:.2e}"
    );
    assert!(
        max_q8_unshifted > 0.5,
        "Q8 RoPE shift did not discriminate ({max_q8_unshifted:.2e})"
    );
}
