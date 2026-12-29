//! End-to-end CUDA `DeviceModel` integration tests for `DFlash2DraftModel`.

use std::fs::{self, File};
use std::path::{Path, PathBuf};
use std::time::{SystemTime, UNIX_EPOCH};

use mantle_cuda::{
    Cuda, DeviceKvType, DeviceModel, DeviceOptions, DraftCodebookPlacement, VerifyRollbackPolicy,
};
use mantle_decoding::constraint::LogitConstraint;
use mantle_decoding::sampler::{SampleDist, Sampler, SamplerConfig, SpeculativeDecision};
use mantle_engine::SidecarArch;
use mantle_engine::generate::{
    Decoder, Generator, Model, SpeculateNext, SpeculateOracle, VerifyAction,
};
use mantle_engine::load_hf_config_bytes;
use mantle_engine::model::ModelFile;
use mcf::{
    DType as McfDType, FLAG_TENSOR_DATA_ALIGNED64, SectionType, TENSOR_INDEX_VERSION,
    TensorIndexRecord, Writer, encode_tensor_index_section,
};

struct NoopDecoder;

impl Decoder for NoopDecoder {
    fn decode(&self, _ids: &[i32]) -> Result<String, String> {
        Ok(String::new())
    }
}

fn temp_dir(tag: &str) -> PathBuf {
    let nanos = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .expect("clock")
        .as_nanos();
    let dir = std::env::temp_dir().join(format!("mantle_{tag}_{}_{}", std::process::id(), nanos));
    fs::create_dir_all(&dir).expect("create temp dir");
    dir
}

fn f32_to_bf16_bytes(vals: &[f32]) -> Vec<u8> {
    let mut out = Vec::with_capacity(vals.len() * 2);
    for &v in vals {
        let bits = v.to_bits();
        let half = ((bits >> 16) & 0xffff) as u16;
        out.extend_from_slice(&half.to_le_bytes());
    }
    out
}

fn seeded_vals(len: usize, seed: u64, scale: f32, bias: f32) -> Vec<f32> {
    let mut s = seed ^ 0x9E37_79B9_7F4A_7C15;
    let mut out = Vec::with_capacity(len);
    for _ in 0..len {
        s = s
            .wrapping_mul(6364136223846793005)
            .wrapping_add(1442695040888963407);
        let u = ((s >> 32) as u32) as f32 / (u32::MAX as f32 / 2.0) - 1.0;
        out.push(bias + u * scale);
    }
    out
}

fn write_synthetic_mcf(
    path: &Path,
    config_json: &str,
    tensors: Vec<(String, McfDType, Vec<u64>, Vec<u8>)>,
) {
    let mut writer = Writer::new(File::create(path).expect("create mcf")).expect("mcf writer");
    writer
        .write_section(SectionType::HF_CONFIG_JSON, 1, config_json.as_bytes())
        .expect("write config");
    writer
        .add_flags(FLAG_TENSOR_DATA_ALIGNED64)
        .expect("align64 flag");
    let mut td = writer
        .begin_section(SectionType::TENSOR_DATA, 1)
        .expect("begin tensor data");
    let mut records = Vec::with_capacity(tensors.len());
    for (name, dtype, shape, bytes) in tensors {
        td.align(64).expect("align tensor");
        let off = td.current_abs_offset().expect("tensor offset");
        td.write_all(&bytes).expect("write tensor bytes");
        records.push(TensorIndexRecord {
            name,
            dtype,
            shape,
            shard_index: 0,
            data_off: off,
            data_size: bytes.len() as u64,
        });
    }
    td.end().expect("end tensor data");
    let idx = encode_tensor_index_section(&records).expect("encode index");
    writer
        .write_section(SectionType::TENSOR_INDEX, TENSOR_INDEX_VERSION, &idx)
        .expect("write index");
    writer.finalise().expect("finalise mcf");
}

struct DFlash2SynthOpts<'a> {
    hidden: usize,
    vocab: usize,
    target_layers: &'a [usize],
    block_size: usize,
    is_causal: bool,
    sliding_window: usize,
    use_sliding_window: bool,
    selector_softcap_mode: Option<&'static str>,
    final_logit_softcapping: Option<f64>,
    weight_scale: f32,
}

fn build_synthetic_dflash2_mcf(
    path: &Path,
    hidden: usize,
    vocab: usize,
    target_layers: &[usize],
    block_size: usize,
) {
    build_synthetic_dflash2_mcf_with(
        path,
        &DFlash2SynthOpts {
            hidden,
            vocab,
            target_layers,
            block_size,
            is_causal: true,
            sliding_window: 32,
            use_sliding_window: true,
            selector_softcap_mode: None,
            final_logit_softcapping: None,
            weight_scale: 0.05,
        },
    );
}

fn build_synthetic_dflash2_mcf_with(path: &Path, opts: &DFlash2SynthOpts<'_>) {
    let hidden = opts.hidden;
    let vocab = opts.vocab;
    let inter = hidden * 2;
    let heads = 4usize;
    let kv_heads = 1usize;
    let hd = hidden / heads;
    let rank = 16usize;
    let top_k = 8usize;
    let group_size = 16usize;
    let dyn_rows = 4 * (hidden / group_size);
    let mask_token_id = vocab - 1;
    let w_scale = opts.weight_scale;

    let mut dflash_obj = serde_json::json!({
        "block_size": opts.block_size,
        "target_layer_ids": opts.target_layers,
        "mask_token_id": mask_token_id,
        "conv_kernel_size": 2,
        "conv_group_size": group_size,
        "selector_rank": rank,
        "selector_top_k": top_k,
        "output_multiplier": 1.0
    });
    if let Some(mode) = opts.selector_softcap_mode {
        dflash_obj["selector_softcap_mode"] = serde_json::json!(mode);
    }
    if let Some(cap) = opts.final_logit_softcapping {
        dflash_obj["final_logit_softcapping"] = serde_json::json!(cap);
    }

    let cfg = serde_json::json!({
        "architectures": ["DFlash2DraftModel"],
        "model_type": "qwen3",
        "hidden_size": hidden,
        "vocab_size": vocab,
        "draft_vocab_size": vocab,
        "max_position_embeddings": 128,
        "num_hidden_layers": 2,
        "intermediate_size": inter,
        "hidden_act": "silu",
        "rms_norm_eps": 1e-5,
        "use_gemma_norm": false,
        "num_attention_heads": heads,
        "num_key_value_heads": kv_heads,
        "head_dim": hd,
        "attention_bias": false,
        "is_causal": opts.is_causal,
        "layer_types": ["sliding_attention", "sliding_attention"],
        "sliding_window": opts.sliding_window,
        "use_sliding_window": opts.use_sliding_window,
        "rope_theta": 250000.0,
        "partial_rotary_factor": 1.0,
        "rope_is_neox_style": true,
        "tie_word_embeddings": false,
        "has_embed_tokens": false,
        "block_size": opts.block_size,
        "dflash_config": dflash_obj
    })
    .to_string();

    let mut tensors = Vec::new();
    let mut push_bf16 = |name: String, shape: Vec<u64>, seed: u64, scale: f32, bias: f32| {
        let count: usize = shape.iter().map(|&d| d as usize).product();
        let vals = seeded_vals(count, seed, scale, bias);
        tensors.push((name, McfDType::BF16, shape, f32_to_bf16_bytes(&vals)));
    };

    let fc_in = (opts.target_layers.len() * hidden) as u64;
    push_bf16(
        "fc.weight".into(),
        vec![hidden as u64, fc_in],
        1,
        w_scale,
        0.0,
    );
    push_bf16(
        "hidden_norm.weight".into(),
        vec![hidden as u64],
        2,
        w_scale,
        1.0,
    );
    push_bf16("norm.weight".into(), vec![hidden as u64], 3, w_scale, 1.0);
    push_bf16(
        "candidate_selector.hidden_projection.weight".into(),
        vec![rank as u64, hidden as u64],
        4,
        w_scale,
        0.0,
    );
    push_bf16(
        "candidate_selector.predecessor_codebook".into(),
        vec![vocab as u64, rank as u64],
        5,
        w_scale * 2.0,
        0.0,
    );
    push_bf16(
        "candidate_selector.successor_codebook".into(),
        vec![vocab as u64, rank as u64],
        6,
        w_scale * 2.0,
        0.0,
    );

    for l in 0..2usize {
        let base = (l as u64 + 1) * 100;
        push_bf16(
            format!("layers.{l}.input_layernorm.weight"),
            vec![hidden as u64],
            base + 1,
            w_scale,
            1.0,
        );
        push_bf16(
            format!("layers.{l}.post_attention_layernorm.weight"),
            vec![hidden as u64],
            base + 2,
            w_scale,
            1.0,
        );
        push_bf16(
            format!("layers.{l}.attention_conv.base_kernel"),
            vec![2, 2, hidden as u64],
            base + 3,
            w_scale * 2.0,
            0.5,
        );
        push_bf16(
            format!("layers.{l}.attention_conv.kernel_projection.weight"),
            vec![dyn_rows as u64, hidden as u64],
            base + 4,
            w_scale,
            0.0,
        );
        push_bf16(
            format!("layers.{l}.mlp_conv.base_kernel"),
            vec![2, 2, hidden as u64],
            base + 5,
            w_scale * 2.0,
            0.5,
        );
        push_bf16(
            format!("layers.{l}.mlp_conv.kernel_projection.weight"),
            vec![dyn_rows as u64, hidden as u64],
            base + 6,
            w_scale,
            0.0,
        );
        push_bf16(
            format!("layers.{l}.self_attn.q_proj.weight"),
            vec![(heads * hd) as u64, hidden as u64],
            base + 7,
            w_scale,
            0.0,
        );
        push_bf16(
            format!("layers.{l}.self_attn.k_proj.weight"),
            vec![(kv_heads * hd) as u64, hidden as u64],
            base + 8,
            w_scale,
            0.0,
        );
        push_bf16(
            format!("layers.{l}.self_attn.v_proj.weight"),
            vec![(kv_heads * hd) as u64, hidden as u64],
            base + 9,
            w_scale,
            0.0,
        );
        push_bf16(
            format!("layers.{l}.self_attn.o_proj.weight"),
            vec![hidden as u64, (heads * hd) as u64],
            base + 10,
            w_scale,
            0.0,
        );
        push_bf16(
            format!("layers.{l}.self_attn.q_norm.weight"),
            vec![hd as u64],
            base + 11,
            w_scale,
            1.0,
        );
        push_bf16(
            format!("layers.{l}.self_attn.k_norm.weight"),
            vec![hd as u64],
            base + 12,
            w_scale,
            1.0,
        );
        push_bf16(
            format!("layers.{l}.mlp.gate_proj.weight"),
            vec![inter as u64, hidden as u64],
            base + 13,
            w_scale,
            0.0,
        );
        push_bf16(
            format!("layers.{l}.mlp.up_proj.weight"),
            vec![inter as u64, hidden as u64],
            base + 14,
            w_scale,
            0.0,
        );
        push_bf16(
            format!("layers.{l}.mlp.down_proj.weight"),
            vec![hidden as u64, inter as u64],
            base + 15,
            w_scale,
            0.0,
        );
    }

    write_synthetic_mcf(path, &cfg, tensors);
}

fn tiny_qwen4_path() -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR")).join("../oracle/qwen4_moe/tiny-model/tiny.mcf")
}

fn greedy_sampler() -> Sampler {
    Sampler::new(SamplerConfig {
        temperature: 0.0,
        seed: 42,
        ..SamplerConfig::default()
    })
}

#[test]
fn dflash2_end_to_end_cuda_speculative_parity_and_placements() {
    let Ok(cuda) = Cuda::new() else {
        eprintln!("skip: no CUDA device");
        return;
    };
    let _guard = mantle_testkit::gpu_lock();
    let target_path = tiny_qwen4_path();
    let target_file = ModelFile::map(&target_path).expect("map tiny qwen4");
    let target_hf = load_hf_config_bytes(
        target_file
            .section_bytes(SectionType::HF_CONFIG_JSON)
            .expect("target hf json"),
    )
    .expect("parse target hf config");
    drop(target_file);

    let dir = temp_dir("dflash2_device_e2e");
    let draft_path = dir.join("dflash2_tiny.mcf");
    build_synthetic_dflash2_mcf(&draft_path, 64, 64, &[1, 3, 5], 4);

    let prompt = [5i32, 12, 3, 27, 8, 19];
    let limit = 16i64;
    let base_opts = DeviceOptions {
        max_context: 64,
        host_routed_experts: true,
        draft_verify_rollback: VerifyRollbackPolicy::Replay,
        ..DeviceOptions::default()
    };

    let plain_dev = DeviceModel::load(cuda, &target_path, &base_opts).expect("load plain cuda");
    assert!(!plain_dev.has_sidecar());
    assert_eq!(plain_dev.sidecar_residency_bytes(), 0);
    let mut plain_gen = Generator::new(plain_dev, greedy_sampler(), NoopDecoder, Vec::new());
    let (plain_ids, _) = plain_gen.run(&prompt, limit, None).expect("plain greedy");
    drop(plain_gen);

    // Wrong prompt discrimination check.
    let wrong_dev =
        DeviceModel::load(Cuda::new().expect("cuda"), &target_path, &base_opts).expect("wrong dev");
    let mut wrong_gen = Generator::new(wrong_dev, greedy_sampler(), NoopDecoder, Vec::new());
    let (wrong_ids, _) = wrong_gen
        .run(&[5, 12, 3, 27, 8, 20], limit, None)
        .expect("wrong greedy");
    assert_ne!(wrong_ids[prompt.len()..], plain_ids[prompt.len()..]);
    drop(wrong_gen);

    let mut vram_sizes = Vec::new();
    for placement in [DraftCodebookPlacement::Host, DraftCodebookPlacement::Device] {
        let mut dev = DeviceModel::load(Cuda::new().expect("cuda"), &target_path, &base_opts)
            .expect("load target cuda");
        let arch = dev
            .attach_sidecar(&draft_path, &target_hf, placement)
            .expect("attach dflash2");
        assert_eq!(arch, SidecarArch::DFlash2);
        assert!(dev.has_sidecar());
        let vram = dev.sidecar_residency_bytes();
        assert!(vram > 0);
        vram_sizes.push(vram);
        dev.set_sidecar_draft_tokens(Some(3))
            .expect("set_sidecar_draft_tokens");

        let mut generator = Generator::new(dev, greedy_sampler(), NoopDecoder, Vec::new());
        let (draft_ids, stats) = generator.run(&prompt, limit, None).expect("dflash2 greedy");
        assert!(stats.spec_rounds > 0);
        assert_eq!(
            draft_ids, plain_ids,
            "DFlash2 greedy output diverged under {placement:?}"
        );

        // Reset + replay must stay bit-exact.
        generator.reset();
        let (replayed_ids, _) = generator.run(&prompt, limit, None).expect("dflash2 reset");
        assert_eq!(replayed_ids, plain_ids);

        // Stochastic sampling run must handle partial accepts cleanly without panics.
        let stoch_sampler = Sampler::new(SamplerConfig {
            temperature: 0.6,
            top_k: 16,
            top_p: 0.95,
            seed: 77,
            ..SamplerConfig::default()
        });
        generator.reset();
        generator.set_sampler(stoch_sampler);
        let (stoch_ids, stoch_stats) = generator
            .run(&prompt, 12, None)
            .expect("dflash2 stochastic");
        assert_eq!(stoch_ids.len(), prompt.len() + 12);
        assert!(stoch_stats.spec_rounds > 0);
    }

    assert!(
        vram_sizes[1] > vram_sizes[0],
        "Device codebooks ({}) must take more VRAM than Host ({})",
        vram_sizes[1],
        vram_sizes[0]
    );

    let _ = fs::remove_dir_all(&dir);
}

#[test]
fn dflash2_rejects_mismatched_target_geometry() {
    let Ok(cuda) = Cuda::new() else {
        eprintln!("skip: no CUDA device");
        return;
    };
    let _guard = mantle_testkit::gpu_lock();
    let target_path = tiny_qwen4_path();
    let target_file = ModelFile::map(&target_path).expect("map tiny qwen4");
    let target_hf = load_hf_config_bytes(
        target_file
            .section_bytes(SectionType::HF_CONFIG_JSON)
            .expect("target hf json"),
    )
    .expect("parse target hf config");
    drop(target_file);

    let dir = temp_dir("dflash2_mismatch");
    let bad_hidden = dir.join("bad_hidden.mcf");
    build_synthetic_dflash2_mcf(&bad_hidden, 128, 64, &[1, 3], 4);
    let bad_layer = dir.join("bad_layer.mcf");
    build_synthetic_dflash2_mcf(&bad_layer, 64, 64, &[1, 99], 4);

    let mut dev = DeviceModel::load(
        cuda,
        &target_path,
        &DeviceOptions {
            max_context: 64,
            host_routed_experts: true,
            ..DeviceOptions::default()
        },
    )
    .expect("load target");

    assert!(
        dev.attach_sidecar(&bad_hidden, &target_hf, DraftCodebookPlacement::Host)
            .is_err(),
        "expected hidden_size mismatch refusal"
    );
    assert!(
        dev.attach_sidecar(&bad_layer, &target_hf, DraftCodebookPlacement::Host)
            .is_err(),
        "expected target_layer_ids out-of-range refusal"
    );
    assert!(!dev.has_sidecar());

    let _ = fs::remove_dir_all(&dir);
}

fn f32_to_f32_bytes(vals: &[f32]) -> Vec<u8> {
    let mut out = Vec::with_capacity(vals.len() * 4);
    for &v in vals {
        out.extend_from_slice(&v.to_le_bytes());
    }
    out
}

#[derive(Clone, Copy)]
enum TargetTokenPattern {
    Constant(usize),
    Alternating(usize, usize),
}

fn build_synthetic_qwen3_target_mcf(
    path: &Path,
    hidden: usize,
    vocab: usize,
    num_layers: usize,
    sliding_window: usize,
    pattern: TargetTokenPattern,
) {
    let inter = hidden * 2;
    let heads = 4usize;
    let kv_heads = 2usize;
    let hd = hidden / heads;
    let layer_type = if sliding_window > 0 {
        "sliding_attention"
    } else {
        "full_attention"
    };
    let layer_types = vec![layer_type; num_layers];

    let cfg = serde_json::json!({
        "architectures": ["Qwen3ForCausalLM"],
        "model_type": "qwen3",
        "hidden_size": hidden,
        "vocab_size": vocab,
        "max_position_embeddings": 128,
        "num_hidden_layers": num_layers,
        "intermediate_size": inter,
        "hidden_act": "silu",
        "rms_norm_eps": 1e-5,
        "num_attention_heads": heads,
        "num_key_value_heads": kv_heads,
        "head_dim": hd,
        "attention_bias": false,
        "layer_types": layer_types,
        "sliding_window": sliding_window,
        "use_sliding_window": sliding_window > 0,
        "rope_theta": 250000.0,
        "partial_rotary_factor": 1.0,
        "tie_word_embeddings": false,
        "eos_token_id": 1,
        "bos_token_id": 1
    })
    .to_string();

    let mut tensors = Vec::new();

    let mut embed_vals = seeded_vals(vocab * hidden, 7001, 0.005, 0.0);
    let mut head_vals = seeded_vals(vocab * hidden, 7002, 0.01, 0.0);
    match pattern {
        TargetTokenPattern::Constant(tok) => {
            for r in 0..vocab {
                embed_vals[r * hidden] = 1.0;
            }
            head_vals[tok * hidden] = 6.0;
        }
        TargetTokenPattern::Alternating(tok_a, tok_b) => {
            for r in 0..vocab {
                if r == tok_b {
                    embed_vals[r * hidden + 1] = 1.0;
                } else {
                    embed_vals[r * hidden] = 1.0;
                }
            }
            head_vals[tok_b * hidden] = 6.0;
            head_vals[tok_a * hidden + 1] = 6.0;
        }
    }
    tensors.push((
        "model.embed_tokens.weight".into(),
        McfDType::BF16,
        vec![vocab as u64, hidden as u64],
        f32_to_bf16_bytes(&embed_vals),
    ));
    tensors.push((
        "lm_head.weight".into(),
        McfDType::BF16,
        vec![vocab as u64, hidden as u64],
        f32_to_bf16_bytes(&head_vals),
    ));

    let mut push_bf16 = |name: String, shape: Vec<u64>, seed: u64, scale: f32, bias: f32| {
        let count: usize = shape.iter().map(|&d| d as usize).product();
        let vals = seeded_vals(count, seed, scale, bias);
        tensors.push((name, McfDType::BF16, shape, f32_to_bf16_bytes(&vals)));
    };
    push_bf16(
        "model.norm.weight".into(),
        vec![hidden as u64],
        7003,
        0.0,
        1.0,
    );

    for l in 0..num_layers {
        let base = (l as u64 + 1) * 1000;
        push_bf16(
            format!("model.layers.{l}.input_layernorm.weight"),
            vec![hidden as u64],
            base + 1,
            0.0,
            1.0,
        );
        push_bf16(
            format!("model.layers.{l}.post_attention_layernorm.weight"),
            vec![hidden as u64],
            base + 2,
            0.0,
            1.0,
        );
        push_bf16(
            format!("model.layers.{l}.self_attn.q_proj.weight"),
            vec![(heads * hd) as u64, hidden as u64],
            base + 3,
            0.005,
            0.0,
        );
        push_bf16(
            format!("model.layers.{l}.self_attn.k_proj.weight"),
            vec![(kv_heads * hd) as u64, hidden as u64],
            base + 4,
            0.005,
            0.0,
        );
        push_bf16(
            format!("model.layers.{l}.self_attn.v_proj.weight"),
            vec![(kv_heads * hd) as u64, hidden as u64],
            base + 5,
            0.005,
            0.0,
        );
        push_bf16(
            format!("model.layers.{l}.self_attn.o_proj.weight"),
            vec![hidden as u64, (heads * hd) as u64],
            base + 6,
            0.005,
            0.0,
        );
        push_bf16(
            format!("model.layers.{l}.self_attn.q_norm.weight"),
            vec![hd as u64],
            base + 7,
            0.0,
            1.0,
        );
        push_bf16(
            format!("model.layers.{l}.self_attn.k_norm.weight"),
            vec![hd as u64],
            base + 8,
            0.0,
            1.0,
        );
        push_bf16(
            format!("model.layers.{l}.mlp.gate_proj.weight"),
            vec![inter as u64, hidden as u64],
            base + 9,
            0.005,
            0.0,
        );
        push_bf16(
            format!("model.layers.{l}.mlp.up_proj.weight"),
            vec![inter as u64, hidden as u64],
            base + 10,
            0.005,
            0.0,
        );
        push_bf16(
            format!("model.layers.{l}.mlp.down_proj.weight"),
            vec![hidden as u64, inter as u64],
            base + 11,
            0.005,
            0.0,
        );
    }

    write_synthetic_mcf(path, &cfg, tensors);
}

fn build_synthetic_inkling2_loop_target_mcf(path: &Path) {
    let hidden = 64usize;
    let vocab = 64usize;
    let num_layers = 4usize;
    let loop_start = 1usize;
    let loop_end = 3usize;
    let num_passes = 2usize;
    let loop_layers = loop_end - loop_start;
    let heads = 4usize;
    let kv_heads = 2usize;
    let hd = 16usize;
    let q_dim = heads * hd;
    let kv_dim = kv_heads * hd;
    let d_rel = 4usize;
    let rel_extent = 16usize;
    let sliding_window = 16usize;
    let conv_k = 4usize;
    let num_experts = 4usize;
    let moe_inter = 16usize;
    let gate_rank = 8usize;
    let layer_types = [
        "hybrid_sliding",
        "hybrid_sliding",
        "hybrid_sliding",
        "hybrid",
    ];

    let cfg = serde_json::json!({
        "architectures": ["Inkling2LoopForCausalLM"],
        "model_type": "inkling2_loop_text",
        "dtype": "float32",
        "hidden_size": hidden,
        "vocab_size": vocab,
        "unpadded_vocab_size": vocab,
        "num_hidden_layers": num_layers,
        "loop_layer_index_start": loop_start,
        "loop_layer_index_end": loop_end,
        "loop_num_passes": num_passes,
        "loop_gate_rank": gate_rank,
        "n_layers_per_attn_res_block": 2,
        "layer_types": layer_types,
        "num_attention_heads": heads,
        "num_key_value_heads": kv_heads,
        "head_dim": hd,
        "swa_num_attention_heads": heads,
        "swa_num_key_value_heads": kv_heads,
        "swa_head_dim": hd,
        "sliding_window_size": sliding_window,
        "conv_kernel_size": conv_k,
        "d_rel": d_rel,
        "rel_extent": rel_extent,
        "n_routed_experts": num_experts,
        "num_experts_per_tok": 2,
        "moe_intermediate_size": moe_inter,
        "mlp_gate_softcap": 4.0,
        "mlp_up_softcap": 25.0,
        "final_logit_softcapping": 30.0,
        "qk_l2_clip_threshold": 22.627416997969522,
        "rel_l2_clip_threshold": 8.0,
        "log_scaling_alpha": 0.1,
        "log_scaling_n_floor": 8,
        "route_scale": 8.0,
        "scoring_func": "sigmoid",
        "rms_norm_eps": 1e-6,
        "max_position_embeddings": 64
    })
    .to_string();

    let mut tensors = Vec::new();
    let mut push_f32 = |name: String, shape: &[usize], seed: u64, scale: f32, bias: f32| {
        let count: usize = shape.iter().product();
        let vals = seeded_vals(count, seed, scale, bias);
        tensors.push((
            name,
            McfDType::F32,
            shape.iter().map(|&d| d as u64).collect(),
            f32_to_f32_bytes(&vals),
        ));
    };

    push_f32(
        "model.llm.embed.weight".into(),
        &[vocab, hidden],
        1,
        0.08,
        0.0,
    );
    push_f32(
        "model.llm.embed_norm.weight".into(),
        &[hidden],
        2,
        0.05,
        1.0,
    );
    push_f32("model.llm.norm.weight".into(), &[hidden], 3, 0.05, 1.0);
    push_f32(
        "model.llm.unembed.weight".into(),
        &[vocab, hidden],
        4,
        0.08,
        0.0,
    );
    push_f32(
        "model.llm.attn_res.output_query".into(),
        &[hidden],
        5,
        0.05,
        0.0,
    );
    push_f32(
        "model.llm.middle_cycle_cross_pass_queries".into(),
        &[2 * loop_layers, hidden],
        6,
        0.05,
        0.0,
    );
    push_f32(
        "model.llm.middle_cycle_cross_pass_kv_queries".into(),
        &[2 * loop_layers, hidden],
        7,
        0.05,
        0.0,
    );

    for (l, layer_type) in layer_types.iter().enumerate().take(num_layers) {
        let base = (l as u64 + 1) * 500;
        let is_full = *layer_type == "hybrid";
        push_f32(
            format!("model.llm.attn_res.mlp_queries.{l}"),
            &[hidden],
            base + 1,
            0.05,
            0.0,
        );
        if l > 0 {
            if is_full {
                push_f32(
                    format!("model.llm.attn_res.attn_queries.{}", l - 1),
                    &[3, hidden],
                    base + 2,
                    0.05,
                    0.0,
                );
            } else {
                push_f32(
                    format!("model.llm.attn_res.attn_queries.{}", l - 1),
                    &[hidden],
                    base + 2,
                    0.05,
                    0.0,
                );
            }
        }

        push_f32(
            format!("model.llm.layers.{l}.mlp_norm.weight"),
            &[hidden],
            base + 3,
            0.05,
            1.0,
        );
        push_f32(
            format!("model.llm.layers.{l}.mlp_sconv.weight"),
            &[hidden, 1, conv_k],
            base + 4,
            0.05,
            0.0,
        );
        push_f32(
            format!("model.llm.layers.{l}.attn_sconv.weight"),
            &[hidden, 1, conv_k],
            base + 5,
            0.05,
            0.0,
        );
        push_f32(
            format!("model.llm.layers.{l}.mlp.gate.weight"),
            &[num_experts, hidden],
            base + 6,
            0.05,
            0.0,
        );
        push_f32(
            format!("model.llm.layers.{l}.mlp.gate.bias"),
            &[num_experts],
            base + 7,
            0.05,
            0.0,
        );
        push_f32(
            format!("model.llm.layers.{l}.mlp.experts.w13_weight"),
            &[num_experts, 2 * moe_inter, hidden],
            base + 8,
            0.05,
            0.0,
        );
        push_f32(
            format!("model.llm.layers.{l}.mlp.experts.w2_weight"),
            &[num_experts, hidden, moe_inter],
            base + 9,
            0.05,
            0.0,
        );
        push_f32(
            format!("model.llm.layers.{l}.attn.wq_du.weight"),
            &[q_dim, hidden],
            base + 10,
            0.05,
            0.0,
        );
        push_f32(
            format!("model.llm.layers.{l}.attn.wk_dv.weight"),
            &[kv_dim, hidden],
            base + 11,
            0.05,
            0.0,
        );
        push_f32(
            format!("model.llm.layers.{l}.attn.wv_dv.weight"),
            &[kv_dim, hidden],
            base + 12,
            0.05,
            0.0,
        );
        push_f32(
            format!("model.llm.layers.{l}.attn.wo_ud.weight"),
            &[hidden, q_dim],
            base + 13,
            0.05,
            0.0,
        );
        push_f32(
            format!("model.llm.layers.{l}.attn.gate_attn.weight"),
            &[q_dim, hidden],
            base + 14,
            0.05,
            0.0,
        );
        push_f32(
            format!("model.llm.layers.{l}.attn.wr_du.weight"),
            &[heads * d_rel, hidden],
            base + 15,
            0.05,
            0.0,
        );
        let layer_rel_extent = if is_full { rel_extent } else { sliding_window };
        push_f32(
            format!("model.llm.layers.{l}.attn.rel_logits_proj.proj"),
            &[d_rel, layer_rel_extent],
            base + 16,
            0.05,
            0.0,
        );
        push_f32(
            format!("model.llm.layers.{l}.attn.attn_sink_proj.weight"),
            &[heads, hidden],
            base + 17,
            0.05,
            0.0,
        );
        push_f32(
            format!("model.llm.layers.{l}.attn.q_l2_clip.scale"),
            &[heads, hd],
            base + 18,
            0.05,
            1.0,
        );
        push_f32(
            format!("model.llm.layers.{l}.attn.rel_l2_clip.scale"),
            &[heads, d_rel],
            base + 19,
            0.05,
            1.0,
        );

        if is_full {
            push_f32(
                format!("model.llm.layers.{l}.q_input_norm.weight"),
                &[hidden],
                base + 20,
                0.05,
                1.0,
            );
            push_f32(
                format!("model.llm.layers.{l}.k_input_norm.weight"),
                &[hidden],
                base + 21,
                0.05,
                1.0,
            );
            push_f32(
                format!("model.llm.layers.{l}.v_input_norm.weight"),
                &[hidden],
                base + 22,
                0.05,
                1.0,
            );
            push_f32(
                format!("model.llm.layers.{l}.attn.k_sconv.static_w"),
                &[conv_k, kv_dim],
                base + 23,
                0.05,
                0.0,
            );
            push_f32(
                format!("model.llm.layers.{l}.attn.k_sconv.weight_proj"),
                &[kv_heads * conv_k, hidden],
                base + 24,
                0.05,
                0.0,
            );
            push_f32(
                format!("model.llm.layers.{l}.attn.v_sconv.static_w"),
                &[conv_k, kv_dim],
                base + 25,
                0.05,
                0.0,
            );
            push_f32(
                format!("model.llm.layers.{l}.attn.v_sconv.weight_proj"),
                &[kv_heads * conv_k, hidden],
                base + 26,
                0.05,
                0.0,
            );
        } else {
            push_f32(
                format!("model.llm.layers.{l}.attn_norm.weight"),
                &[hidden],
                base + 20,
                0.05,
                1.0,
            );
            push_f32(
                format!("model.llm.layers.{l}.attn.k_sconv.weight"),
                &[kv_dim, 1, conv_k],
                base + 21,
                0.05,
                0.0,
            );
            push_f32(
                format!("model.llm.layers.{l}.attn.v_sconv.weight"),
                &[kv_dim, 1, conv_k],
                base + 22,
                0.05,
                0.0,
            );
        }

        if l >= loop_start && l < loop_end {
            for (g_idx, gate) in ["attn", "k", "v", "mlp"].iter().enumerate() {
                let gb = base + 100 + g_idx as u64 * 10;
                push_f32(
                    format!("model.llm.layers.{l}.controllers.{gate}.down_weight"),
                    &[gate_rank, 2 * hidden],
                    gb + 1,
                    0.05,
                    0.0,
                );
                push_f32(
                    format!("model.llm.layers.{l}.controllers.{gate}.forget_weight"),
                    &[hidden, gate_rank],
                    gb + 2,
                    0.05,
                    0.0,
                );
                push_f32(
                    format!("model.llm.layers.{l}.controllers.{gate}.gain_weight"),
                    &[hidden, gate_rank],
                    gb + 3,
                    0.05,
                    0.0,
                );
            }
        }
    }

    write_synthetic_mcf(path, &cfg, tensors);
}

struct AllowedTokensConstraint {
    allowed: Vec<bool>,
}

impl AllowedTokensConstraint {
    fn new(vocab: usize, allowed_ids: &[usize]) -> Self {
        let mut allowed = vec![false; vocab];
        for &id in allowed_ids {
            if id < vocab {
                allowed[id] = true;
            }
        }
        Self { allowed }
    }
}

impl LogitConstraint for AllowedTokensConstraint {
    fn mask_logits(&mut self, logits: &mut [f32]) {
        for (id, slot) in logits.iter_mut().enumerate() {
            if !self.allowed.get(id).copied().unwrap_or(false) {
                *slot = f32::NEG_INFINITY;
            }
        }
    }

    fn advance(&mut self, _token: usize) {}

    fn is_complete(&self) -> bool {
        false
    }

    fn reset(&mut self) {}
}

struct ConstrainedSpecOracle<'a> {
    sampler: &'a mut Sampler,
    context: Vec<i32>,
    draft_context: Vec<i32>,
    draft_dists: Vec<SampleDist>,
}

impl SpeculateOracle for ConstrainedSpecOracle<'_> {
    fn needs_draft_logits(&self) -> bool {
        !self.sampler.is_greedy()
    }

    fn sample_draft(&mut self, logits: &mut [f32]) -> i32 {
        let (tok, dist) = self
            .sampler
            .sample_with_dist(logits, &self.draft_context, &[]);
        let tok_i32 = tok as i32;
        self.draft_context.push(tok_i32);
        self.draft_dists.push(dist);
        tok_i32
    }

    fn sample_draft_candidates(&mut self, candidates: &[(usize, f32)]) -> i32 {
        let (tok, dist) =
            self.sampler
                .sample_candidates_with_dist(candidates, &self.draft_context, &[]);
        let tok_i32 = tok as i32;
        self.draft_context.push(tok_i32);
        self.draft_dists.push(dist);
        tok_i32
    }

    fn verify(
        &mut self,
        slot: usize,
        target_logits: &mut [f32],
        drafted: i32,
        _conf: f32,
    ) -> VerifyAction {
        let target_dist = self.sampler.distribution(target_logits, &self.context, &[]);
        let draft_dist = self.draft_dists.get(slot);
        match self
            .sampler
            .verify_speculative(&target_dist, draft_dist, drafted as usize)
        {
            SpeculativeDecision::Accept => {
                self.context.push(drafted);
                VerifyAction::Accept
            }
            SpeculativeDecision::Reject(rep) => VerifyAction::Reject(rep as i32),
        }
    }
}

#[test]
fn dflash2_glimmer15_non_causal_block16_parity_f16_and_ring_kv() {
    let Ok(_cuda) = Cuda::new() else {
        eprintln!("skip: no CUDA device");
        return;
    };
    let _guard = mantle_testkit::gpu_lock();
    let dir = temp_dir("dflash2_glimmer15");
    let hidden = 64usize;
    let vocab = 64usize;
    let num_layers = 4usize;
    let prompt = [5i32, 12, 3, 27, 8, 4];

    for (kv_tag, sliding_window, use_sliding_window) in
        [("f16_full", 0usize, false), ("ring_kv", 20usize, true)]
    {
        for (mode_tag, pattern, expect_full_accept) in [
            ("full_accept", TargetTokenPattern::Constant(4), true),
            (
                "partial_accept",
                TargetTokenPattern::Alternating(4, 6),
                false,
            ),
        ] {
            let target_path = dir.join(format!("target_{kv_tag}_{mode_tag}.mcf"));
            let draft_path = dir.join(format!("draft_{kv_tag}_{mode_tag}.mcf"));
            build_synthetic_qwen3_target_mcf(
                &target_path,
                hidden,
                vocab,
                num_layers,
                sliding_window,
                pattern,
            );
            build_synthetic_dflash2_mcf_with(
                &draft_path,
                &DFlash2SynthOpts {
                    hidden,
                    vocab,
                    target_layers: &[0, 2, 3],
                    block_size: 16,
                    is_causal: false,
                    sliding_window,
                    use_sliding_window,
                    selector_softcap_mode: None,
                    final_logit_softcapping: None,
                    weight_scale: 0.005,
                },
            );

            let target_file = ModelFile::map(&target_path).expect("map target");
            let target_hf = load_hf_config_bytes(
                target_file
                    .section_bytes(SectionType::HF_CONFIG_JSON)
                    .expect("target hf json"),
            )
            .expect("parse target hf");
            drop(target_file);

            let opts = DeviceOptions {
                max_context: 64,
                kv_type: DeviceKvType::F16,
                ..DeviceOptions::default()
            };
            let plain_dev = DeviceModel::load(Cuda::new().expect("cuda"), &target_path, &opts)
                .expect("load plain target");
            let mut plain_gen =
                Generator::new(plain_dev, greedy_sampler(), NoopDecoder, Vec::new());
            let limit = 34i64;
            let (plain_ids, _) = plain_gen.run(&prompt, limit, None).expect("plain greedy");
            drop(plain_gen);

            let mut dev = DeviceModel::load(Cuda::new().expect("cuda"), &target_path, &opts)
                .expect("load target");
            let arch = dev
                .attach_sidecar(&draft_path, &target_hf, DraftCodebookPlacement::Host)
                .expect("attach glimmer15 dflash2");
            assert_eq!(arch, SidecarArch::DFlash2);
            assert_eq!(
                Model::speculative_draft(&mut dev)
                    .expect("sidecar")
                    .speculator()
                    .tokens,
                15,
                "{kv_tag}/{mode_tag}: expected block_size=16 -> max_draft_tokens=15"
            );

            let mut generator = Generator::new(dev, greedy_sampler(), NoopDecoder, Vec::new());
            let (draft_ids, stats) = generator.run(&prompt, limit, None).expect("draft greedy");
            assert!(
                stats.spec_rounds >= 2,
                "{kv_tag}/{mode_tag}: expected multi-round speculation, got {}",
                stats.spec_rounds
            );
            assert!(
                stats.spec_accepted > 0,
                "{kv_tag}/{mode_tag}: expected positive spec_accepted"
            );
            if expect_full_accept {
                assert_eq!(
                    stats.spec_accepted, stats.spec_drafted,
                    "{kv_tag}/{mode_tag}: expected full accept across rounds"
                );
            } else {
                assert!(
                    stats.spec_accepted < stats.spec_drafted,
                    "{kv_tag}/{mode_tag}: expected partial accepts (accepted {} of {})",
                    stats.spec_accepted,
                    stats.spec_drafted
                );
            }
            assert_eq!(
                draft_ids, plain_ids,
                "{kv_tag}/{mode_tag}: greedy tokens diverged from plain target"
            );

            generator.reset();
            let (replayed_ids, _) = generator.run(&prompt, limit, None).expect("reset replay");
            assert_eq!(
                replayed_ids, plain_ids,
                "{kv_tag}/{mode_tag}: post-reset greedy tokens diverged"
            );
        }
    }

    let _ = fs::remove_dir_all(&dir);
}

#[test]
fn dflash2_inkling2_loop_after_correction_softcap_parity() {
    let Ok(_cuda) = Cuda::new() else {
        eprintln!("skip: no CUDA device");
        return;
    };
    let _guard = mantle_testkit::gpu_lock();
    let dir = temp_dir("dflash2_inkling2_loop");
    let target_path = dir.join("inkling_loop_target.mcf");
    let draft_path = dir.join("inkling_dflash2_draft.mcf");

    build_synthetic_inkling2_loop_target_mcf(&target_path);
    build_synthetic_dflash2_mcf_with(
        &draft_path,
        &DFlash2SynthOpts {
            hidden: 64,
            vocab: 64,
            target_layers: &[1, 3, 6],
            block_size: 8,
            is_causal: false,
            sliding_window: 16,
            use_sliding_window: true,
            selector_softcap_mode: Some("after_correction"),
            final_logit_softcapping: Some(30.0),
            weight_scale: 0.05,
        },
    );

    let target_file = ModelFile::map(&target_path).expect("map looped target");
    let target_hf = load_hf_config_bytes(
        target_file
            .section_bytes(SectionType::HF_CONFIG_JSON)
            .expect("target hf json"),
    )
    .expect("parse target hf config");
    drop(target_file);

    let opts = DeviceOptions {
        max_context: 64,
        host_routed_experts: true,
        loop_passes: Some(2),
        ..DeviceOptions::default()
    };
    let prompt = [5i32, 12, 3, 27, 8, 19];
    let limit = 16i64;

    let plain_dev =
        DeviceModel::load(Cuda::new().expect("cuda"), &target_path, &opts).expect("load plain");
    let mut plain_gen = Generator::new(plain_dev, greedy_sampler(), NoopDecoder, Vec::new());
    let (plain_ids, _) = plain_gen.run(&prompt, limit, None).expect("plain greedy");
    drop(plain_gen);

    let wrong_dev =
        DeviceModel::load(Cuda::new().expect("cuda"), &target_path, &opts).expect("load wrong");
    let mut wrong_gen = Generator::new(wrong_dev, greedy_sampler(), NoopDecoder, Vec::new());
    let (wrong_ids, _) = wrong_gen
        .run(&[5, 12, 3, 27, 8, 20], limit, None)
        .expect("wrong greedy");
    assert_ne!(wrong_ids[prompt.len()..], plain_ids[prompt.len()..]);
    drop(wrong_gen);

    for placement in [DraftCodebookPlacement::Host, DraftCodebookPlacement::Device] {
        let mut dev = DeviceModel::load(Cuda::new().expect("cuda"), &target_path, &opts)
            .expect("load looped target");
        let arch = dev
            .attach_sidecar(&draft_path, &target_hf, placement)
            .expect("attach looped dflash2");
        assert_eq!(arch, SidecarArch::DFlash2);
        assert!(dev.has_sidecar());
        assert_eq!(
            Model::speculative_draft(&mut dev)
                .expect("sidecar")
                .speculator()
                .tokens,
            3,
            "host-offloaded MoE targets cap auto sidecar draft tokens to 3"
        );
        dev.set_sidecar_draft_tokens(Some(7))
            .expect("explicit sidecar draft tokens override");
        assert_eq!(
            Model::speculative_draft(&mut dev)
                .expect("sidecar")
                .speculator()
                .tokens,
            7
        );

        let mut generator = Generator::new(dev, greedy_sampler(), NoopDecoder, Vec::new());
        let (draft_ids, stats) = generator.run(&prompt, limit, None).expect("looped greedy");
        assert!(stats.spec_rounds > 0);
        assert!(
            stats.spec_accepted < stats.spec_drafted,
            "expected partial accepts on looped synthetic target"
        );
        assert_eq!(
            draft_ids, plain_ids,
            "looped DFlash2 greedy output diverged under {placement:?}"
        );

        generator.reset();
        let (replayed_ids, _) = generator
            .run(&prompt, limit, None)
            .expect("looped reset replay");
        assert_eq!(replayed_ids, plain_ids);
    }

    let _ = fs::remove_dir_all(&dir);
}

#[test]
fn dflash2_constrained_stochastic_speculative_sampling() {
    let Ok(cuda) = Cuda::new() else {
        eprintln!("skip: no CUDA device");
        return;
    };
    let _guard = mantle_testkit::gpu_lock();
    let target_path = tiny_qwen4_path();
    let target_file = ModelFile::map(&target_path).expect("map tiny qwen4");
    let target_hf = load_hf_config_bytes(
        target_file
            .section_bytes(SectionType::HF_CONFIG_JSON)
            .expect("target hf json"),
    )
    .expect("parse target hf config");
    drop(target_file);

    let dir = temp_dir("dflash2_constrained_spec");
    let draft_path = dir.join("dflash2_tiny.mcf");
    build_synthetic_dflash2_mcf(&draft_path, 64, 64, &[1, 3, 5], 4);

    let allowed_ids: Vec<usize> = (2..64).step_by(2).collect();
    let make_sampler = |seed: i64| {
        Sampler::new(SamplerConfig {
            seed,
            temperature: 0.6,
            top_p: 0.95,
            top_k: 20,
            ..SamplerConfig::default()
        })
        .with_constraint(Box::new(AllowedTokensConstraint::new(64, &allowed_ids)))
    };

    let mut dev = DeviceModel::load(
        cuda,
        &target_path,
        &DeviceOptions {
            max_context: 64,
            host_routed_experts: true,
            draft_verify_rollback: VerifyRollbackPolicy::Replay,
            ..DeviceOptions::default()
        },
    )
    .expect("load target");
    dev.attach_sidecar(&draft_path, &target_hf, DraftCodebookPlacement::Host)
        .expect("attach dflash2");

    let prompt = [5i32, 12, 3, 27, 8, 19];
    let mut logits = Model::prefill(&mut dev, &prompt).expect("prefill");
    let mut sampler = make_sampler(123);
    let mut context = prompt.to_vec();
    let mut anchor = sampler.sample(&mut logits, &context, &[]) as i32;
    let mut emitted = Vec::new();
    let mut rounds = 0usize;

    for _ in 0..5 {
        assert!(
            allowed_ids.contains(&(anchor as usize)),
            "anchor {anchor} violated constraint"
        );
        context.push(anchor);
        emitted.push(anchor);

        let mut oracle = ConstrainedSpecOracle {
            sampler: &mut sampler,
            context: context.clone(),
            draft_context: context.clone(),
            draft_dists: Vec::new(),
        };
        let (accepted, next) = {
            let draft = Model::speculative_draft(&mut dev).expect("sidecar");
            let n = draft.speculator().tokens.min(draft.room());
            draft
                .speculate(anchor, n, &mut oracle)
                .expect("speculate round")
        };
        assert_eq!(accepted.first(), Some(&anchor));
        for &tok in &accepted[1..] {
            assert!(
                allowed_ids.contains(&(tok as usize)),
                "accepted draft token {tok} violated constraint"
            );
            context.push(tok);
            emitted.push(tok);
        }
        anchor = match next {
            SpeculateNext::Token(tok) => tok,
            SpeculateNext::Logits(mut bonus) => sampler.sample(&mut bonus, &context, &[]) as i32,
        };
        rounds += 1;
    }
    assert!(
        allowed_ids.contains(&(anchor as usize)),
        "final continuation token {anchor} violated constraint"
    );
    emitted.push(anchor);
    assert_eq!(rounds, 5);
    assert!(emitted.len() > 5);

    // Also verify Generator with a constrained sampler runs cleanly when a sidecar is attached.
    let mut generator = Generator::new(dev, make_sampler(456), NoopDecoder, Vec::new());
    generator.reset();
    let (gen_ids, _) = generator
        .run(&prompt, 12, None)
        .expect("constrained generator");
    assert_eq!(gen_ids.len(), prompt.len() + 12);
    for &tok in &gen_ids[prompt.len()..] {
        assert!(
            allowed_ids.contains(&(tok as usize)),
            "generator emitted disallowed token {tok}"
        );
    }

    let _ = fs::remove_dir_all(&dir);
}
