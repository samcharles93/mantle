//! End-to-end CUDA `DeviceModel` integration tests for `Qwen4DSpine2DraftModel`.

use std::fs::{self, File};
use std::path::{Path, PathBuf};
use std::time::{SystemTime, UNIX_EPOCH};

use mantle_cuda::{Cuda, DeviceModel, DeviceOptions, DraftCodebookPlacement, VerifyRollbackPolicy};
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

fn f32_bytes(vals: &[f32]) -> Vec<u8> {
    let mut out = Vec::with_capacity(vals.len() * 4);
    for &v in vals {
        out.extend_from_slice(&v.to_le_bytes());
    }
    out
}

fn bf16_bytes(vals: &[f32]) -> Vec<u8> {
    let mut out = Vec::with_capacity(vals.len() * 2);
    for &v in vals {
        out.extend_from_slice(&(((v.to_bits() >> 16) & 0xffff) as u16).to_le_bytes());
    }
    out
}

fn i64_bytes(vals: &[i64]) -> Vec<u8> {
    let mut out = Vec::with_capacity(vals.len() * 8);
    for &v in vals {
        out.extend_from_slice(&v.to_le_bytes());
    }
    out
}

fn seeded_vec(len: usize, seed: u64, scale: f32, bias: f32) -> Vec<f32> {
    let mut s = seed ^ 0xA5A5_5A5A_1234_5678;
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

fn write_mcf(path: &Path, config_json: &str, tensors: Vec<(String, McfDType, Vec<u64>, Vec<u8>)>) {
    let mut writer = Writer::new(File::create(path).expect("create mcf")).expect("writer");
    writer
        .write_section(SectionType::HF_CONFIG_JSON, 1, config_json.as_bytes())
        .expect("write hf config");
    writer
        .add_flags(FLAG_TENSOR_DATA_ALIGNED64)
        .expect("align64");
    let mut td = writer
        .begin_section(SectionType::TENSOR_DATA, 1)
        .expect("tensor data");
    let mut records = Vec::with_capacity(tensors.len());
    for (name, dtype, shape, bytes) in tensors {
        td.align(64).expect("align");
        let off = td.current_abs_offset().expect("offset");
        td.write_all(&bytes).expect("write bytes");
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
    let idx = encode_tensor_index_section(&records).expect("encode idx");
    writer
        .write_section(SectionType::TENSOR_INDEX, TENSOR_INDEX_VERSION, &idx)
        .expect("write idx");
    writer.finalise().expect("finalise");
}

struct TensorPacker {
    items: Vec<(String, McfDType, Vec<u64>, Vec<u8>)>,
}

impl TensorPacker {
    fn new() -> Self {
        Self { items: Vec::new() }
    }

    fn push_f32(
        &mut self,
        name: impl Into<String>,
        shape: &[usize],
        seed: u64,
        scale: f32,
        bias: f32,
    ) {
        let count: usize = shape.iter().product();
        let vals = seeded_vec(count, seed, scale, bias);
        self.items.push((
            name.into(),
            McfDType::F32,
            shape.iter().map(|&d| d as u64).collect(),
            f32_bytes(&vals),
        ));
    }

    fn push_bf16(
        &mut self,
        name: impl Into<String>,
        shape: &[usize],
        seed: u64,
        scale: f32,
        bias: f32,
    ) {
        let count: usize = shape.iter().product();
        let vals = seeded_vec(count, seed, scale, bias);
        self.items.push((
            name.into(),
            McfDType::BF16,
            shape.iter().map(|&d| d as u64).collect(),
            bf16_bytes(&vals),
        ));
    }

    fn push_i64(&mut self, name: impl Into<String>, vals: &[i64]) {
        self.items.push((
            name.into(),
            McfDType::I64,
            vec![vals.len() as u64],
            i64_bytes(vals),
        ));
    }
}

fn build_synthetic_qwen4_target(path: &Path) {
    let vocab = 64usize;
    let hidden = 128usize;
    let hc = 2usize;
    let hc_hidden = hc * hidden;
    let hc_rank = 8usize;
    let inter_moe = 16usize;
    let shared_inter = 24usize;
    let num_experts = 4usize;

    let layer_types = [
        "linear_attention",
        "indexed_attention",
        "linear_attention",
        "indexed_attention",
    ];
    let cfg = serde_json::json!({
        "model_type": "qwen4_moe",
        "tie_word_embeddings": false,
        "text_config": {
            "model_type": "qwen4_moe_text",
            "vocab_size": vocab,
            "hidden_size": hidden,
            "num_hidden_layers": 4,
            "layer_types": layer_types,
            "num_attention_heads": 2,
            "num_key_value_heads": 1,
            "head_dim": 64,
            "linear_num_key_heads": 1,
            "linear_key_head_dim": 128,
            "linear_num_value_heads": 2,
            "linear_value_head_dim": 128,
            "linear_conv_kernel_dim": 4,
            "num_experts": num_experts,
            "num_experts_per_tok": 2,
            "moe_intermediate_size": inter_moe,
            "shared_expert_intermediate_size": shared_inter,
            "hc_count": hc,
            "hc_lowrank": hc_rank,
            "ple_layer_ids": [],
            "indexer_n_heads": 2,
            "indexer_kv_heads": 1,
            "indexer_head_dim": 64,
            "indexer_budget": 8,
            "indexer_compress_ratio": 4,
            "output_gate_type": "sigmoid",
            "eos_token_id": 1,
            "bos_token_id": 1,
            "rms_norm_eps": 1e-5,
            "max_position_embeddings": 128,
            "tie_word_embeddings": false,
            "rope_parameters": {
                "rope_type": "default",
                "rope_theta": 250000.0,
                "partial_rotary_factor": 0.25,
                "mrope_section": [4, 2, 2],
                "mrope_interleaved": true
            }
        }
    })
    .to_string();

    let mut p = TensorPacker::new();
    p.push_f32(
        "model.language_model.embed_tokens.weight",
        &[vocab, hidden],
        11,
        0.08,
        0.0,
    );
    p.push_f32("lm_head.weight", &[vocab, hidden], 12, 0.08, 0.0);
    p.push_f32(
        "model.language_model.hyper_connection_mixer.hc_norm.weight",
        &[hc_hidden],
        13,
        0.05,
        0.0,
    );
    p.push_f32(
        "model.language_model.hyper_connection_mixer.input_mix_weight_down.weight",
        &[hc_rank, hc_hidden],
        14,
        0.05,
        0.0,
    );
    p.push_f32(
        "model.language_model.hyper_connection_mixer.input_mix_weight_up.weight",
        &[hc_hidden, hc_rank],
        15,
        0.05,
        0.0,
    );

    for (l, &ltype) in layer_types.iter().enumerate() {
        let s = (l as u64 + 1) * 500;
        for kind in ["attn_hyper_connection", "mlp_hyper_connection"] {
            let k = s + if kind == "attn_hyper_connection" {
                0
            } else {
                50
            };
            p.push_f32(
                format!("model.language_model.layers.{l}.{kind}.block_inject_weight.weight"),
                &[hc, hc_hidden],
                k + 1,
                0.05,
                0.25,
            );
            p.push_f32(
                format!("model.language_model.layers.{l}.{kind}.hc_norm.weight"),
                &[hc_hidden],
                k + 2,
                0.05,
                0.0,
            );
            p.push_f32(
                format!("model.language_model.layers.{l}.{kind}.input_mix_weight_down.weight"),
                &[hc_rank, hc_hidden],
                k + 3,
                0.05,
                0.0,
            );
            p.push_f32(
                format!("model.language_model.layers.{l}.{kind}.input_mix_weight_up.weight"),
                &[hc_hidden, hc_rank],
                k + 4,
                0.05,
                0.0,
            );
        }

        if ltype == "linear_attention" {
            // k_dim = 1*128 = 128, v_dim = 2*128 = 256, conv_dim = 128 + 128 + 256 = 512.
            let conv_dim = 512usize;
            p.push_f32(
                format!("model.language_model.layers.{l}.linear_attn.A_log"),
                &[2],
                s + 10,
                0.05,
                -2.0,
            );
            p.push_f32(
                format!("model.language_model.layers.{l}.linear_attn.dt_bias"),
                &[2],
                s + 11,
                0.05,
                0.0,
            );
            p.push_f32(
                format!("model.language_model.layers.{l}.linear_attn.conv1d.weight"),
                &[conv_dim, 1, 4],
                s + 12,
                0.05,
                0.0,
            );
            p.push_f32(
                format!("model.language_model.layers.{l}.linear_attn.in_proj_a.weight"),
                &[2, hidden],
                s + 13,
                0.05,
                0.0,
            );
            p.push_f32(
                format!("model.language_model.layers.{l}.linear_attn.in_proj_b.weight"),
                &[2, hidden],
                s + 14,
                0.05,
                0.0,
            );
            p.push_f32(
                format!("model.language_model.layers.{l}.linear_attn.in_proj_qkv.weight"),
                &[conv_dim, hidden],
                s + 15,
                0.05,
                0.0,
            );
            p.push_f32(
                format!("model.language_model.layers.{l}.linear_attn.in_proj_z.weight"),
                &[256, hidden],
                s + 16,
                0.05,
                0.0,
            );
            p.push_f32(
                format!("model.language_model.layers.{l}.linear_attn.norm.weight"),
                &[128],
                s + 17,
                0.05,
                1.0,
            );
            p.push_f32(
                format!("model.language_model.layers.{l}.linear_attn.out_proj.weight"),
                &[hidden, 256],
                s + 18,
                0.05,
                0.0,
            );
        } else {
            // indexed_attention: q_heads=2, kv_heads=1, hd=64 -> fused q_proj [2*2*64, hidden] = [256, 128]
            // indexer: q_heads=2, kv_heads=1, hd=64 -> index_qk_proj [(2+1)*64, hidden] = [192, 128]
            p.push_f32(
                format!("model.language_model.layers.{l}.self_attn.q_proj.weight"),
                &[256, hidden],
                s + 20,
                0.05,
                0.0,
            );
            p.push_f32(
                format!("model.language_model.layers.{l}.self_attn.k_proj.weight"),
                &[64, hidden],
                s + 21,
                0.05,
                0.0,
            );
            p.push_f32(
                format!("model.language_model.layers.{l}.self_attn.v_proj.weight"),
                &[64, hidden],
                s + 22,
                0.05,
                0.0,
            );
            p.push_f32(
                format!("model.language_model.layers.{l}.self_attn.o_proj.weight"),
                &[hidden, 128],
                s + 23,
                0.05,
                0.0,
            );
            p.push_f32(
                format!("model.language_model.layers.{l}.self_attn.q_norm.weight"),
                &[64],
                s + 24,
                0.05,
                0.0,
            );
            p.push_f32(
                format!("model.language_model.layers.{l}.self_attn.k_norm.weight"),
                &[64],
                s + 25,
                0.05,
                0.0,
            );
            p.push_f32(
                format!("model.language_model.layers.{l}.self_attn.indexer.index_qk_proj.weight"),
                &[192, hidden],
                s + 26,
                0.05,
                0.0,
            );
            p.push_f32(
                format!("model.language_model.layers.{l}.self_attn.indexer.q_layernorm.weight"),
                &[64],
                s + 27,
                0.05,
                0.0,
            );
            p.push_f32(
                format!("model.language_model.layers.{l}.self_attn.indexer.k_layernorm.weight"),
                &[64],
                s + 28,
                0.05,
                0.0,
            );
        }

        p.push_f32(
            format!("model.language_model.layers.{l}.mlp.gate.weight"),
            &[num_experts, hidden],
            s + 30,
            0.05,
            0.0,
        );
        p.push_f32(
            format!("model.language_model.layers.{l}.mlp.experts.gate_up_proj"),
            &[num_experts, inter_moe * 2, hidden],
            s + 31,
            0.04,
            0.0,
        );
        p.push_f32(
            format!("model.language_model.layers.{l}.mlp.experts.down_proj"),
            &[num_experts, hidden, inter_moe],
            s + 32,
            0.04,
            0.0,
        );
        p.push_f32(
            format!("model.language_model.layers.{l}.mlp.shared_expert.gate_proj.weight"),
            &[shared_inter, hidden],
            s + 33,
            0.05,
            0.0,
        );
        p.push_f32(
            format!("model.language_model.layers.{l}.mlp.shared_expert.up_proj.weight"),
            &[shared_inter, hidden],
            s + 34,
            0.05,
            0.0,
        );
        p.push_f32(
            format!("model.language_model.layers.{l}.mlp.shared_expert.down_proj.weight"),
            &[hidden, shared_inter],
            s + 35,
            0.05,
            0.0,
        );
        p.push_f32(
            format!("model.language_model.layers.{l}.mlp.shared_expert_gate.weight"),
            &[1, hidden],
            s + 36,
            0.05,
            0.0,
        );
    }

    write_mcf(path, &cfg, p.items);
}

fn build_synthetic_dspine2_mcf(path: &Path, superseded_clusters: bool, bad_gdn_target: bool) {
    let vocab = 64usize;
    let hidden = 128usize;
    let inter = 256usize;
    let block_size = 4usize;
    let proposals = 3usize;
    let n_slots_rest = proposals - 1;
    let aux_rank = 32usize;
    let slot_rank = 32usize;
    let qsa_heads = 2usize;
    let qsa_kv_heads = 1usize;
    let qsa_hd = 64usize;
    let qsa_rotary = 16usize;
    let groups = hidden / 16;
    let dyn_rows = 4 * groups;
    let gdn_v_heads = 2usize;
    let gdn_hd = 128usize;
    let core_k = 32usize;
    let spine_dim = 128usize;
    let trans_rank = 32usize;
    let tail_inter = 128usize;

    let target_layers = [0usize, 1usize];
    let qsa_target_layers = [1usize, 3usize, 3usize];
    let gdn_layer_map: [Option<usize>; 3] = if bad_gdn_target {
        [None, Some(1), Some(3)]
    } else {
        [None, Some(0), Some(2)]
    };

    let mut dspine_obj = serde_json::json!({
        "version": 2,
        "block_size": block_size,
        "num_proposals": proposals,
        "target_layer_ids": target_layers,
        "qsa_target_layers": qsa_target_layers,
        "qsa_head_dim": qsa_hd,
        "qsa_rotary_dim": qsa_rotary,
        "qsa_num_heads": qsa_heads,
        "qsa_num_kv_heads": qsa_kv_heads,
        "qsa_use_qo_adapter": true,
        "use_sublayer_conv": true,
        "conv_kernel_size": 2,
        "conv_group_size": 16,
        "aux_fusion_rank": aux_rank,
        "ctx_slot_rank": slot_rank,
        "use_per_layer_ctx_inject": true,
        "enable_clsm_gdn": true,
        "gdn_layer_map": gdn_layer_map,
        "gdn_modes": ["none", "readonly", "inblock_wy"],
        "gdn_use_conv_silu": true,
        "clsm_gate_mode": "static",
        "clsm_gate_base_init": 0.15,
        "enable_qsp_bridge": true,
        "qsp_core_k": core_k,
        "qsp_top_m": 8,
        "qsp_inject_pos": "pre_mlp",
        "qsp_hop_layers": [1, 2],
        "qsp_translator_rank": trans_rank,
        "qsp_spine_dim": spine_dim,
        "qsp_num_heads": 8,
        "qsp_minimal_spine": true,
        "tail_mode": "causal_dual",
        "tail_intermediate_size": tail_inter,
        "tail_num_heads": qsa_heads,
        "k_sel": 8,
        "w_loc": 8,
        "pass1_topk_cand": 16
    });
    if superseded_clusters {
        dspine_obj["qsp_num_clusters"] = serde_json::json!(16);
    }

    let cfg = serde_json::json!({
        "architectures": ["Qwen4DSpine2DraftModel"],
        "model_type": "qwen3",
        "hidden_size": hidden,
        "vocab_size": vocab,
        "draft_vocab_size": vocab,
        "max_position_embeddings": 128,
        "num_hidden_layers": 3,
        "intermediate_size": inter,
        "hidden_act": "silu",
        "rms_norm_eps": 1e-5,
        "tie_word_embeddings": false,
        "has_embed_tokens": false,
        "num_attention_heads": qsa_heads,
        "num_key_value_heads": qsa_kv_heads,
        "head_dim": qsa_hd,
        "rope_theta": 250000.0,
        "partial_rotary_factor": 0.25,
        "is_causal": true,
        "block_size": block_size,
        "num_proposals": proposals,
        "dflash_config": {
            "block_size": block_size,
            "target_layer_ids": target_layers,
            "num_target_layers": 4,
            "mask_token_id": vocab - 1,
            "conv_kernel_size": 2,
            "conv_group_size": 16,
            "zero_draft_kv": true
        },
        "dspine2_config": dspine_obj
    })
    .to_string();

    let mut p = TensorPacker::new();
    for i in 0..target_layers.len() {
        p.push_bf16(
            format!("aux_fusion.norms.{i}.weight"),
            &[hidden],
            100 + i as u64,
            0.05,
            1.0,
        );
    }
    p.push_bf16(
        "aux_fusion.down.weight",
        &[aux_rank, target_layers.len() * hidden],
        110,
        0.05,
        0.0,
    );
    p.push_bf16("aux_fusion.up.weight", &[hidden, aux_rank], 111, 0.05, 0.0);

    p.push_bf16("mtp_slot0.enorm.weight", &[hidden], 120, 0.05, 1.0);
    p.push_bf16("mtp_slot0.hnorm.weight", &[hidden], 121, 0.05, 1.0);
    p.push_bf16("mtp_slot0.gate", &[hidden], 122, 0.05, 0.5);
    p.push_bf16(
        "mtp_slot0.eh_proj.weight",
        &[hidden, hidden * 2],
        123,
        0.05,
        0.0,
    );

    p.push_bf16("slot_init.enorm.weight", &[hidden], 130, 0.05, 1.0);
    p.push_bf16("slot_init.hnorm.weight", &[hidden], 131, 0.05, 1.0);
    p.push_bf16(
        "slot_init.down.weight",
        &[n_slots_rest * slot_rank, hidden * 2],
        132,
        0.05,
        0.0,
    );
    p.push_bf16(
        "slot_init.up",
        &[n_slots_rest, slot_rank, hidden],
        133,
        0.05,
        0.0,
    );
    p.push_bf16(
        "slot_init.slot_embed",
        &[n_slots_rest, hidden],
        134,
        0.05,
        0.0,
    );

    let n_taps6 = target_layers.len() + 1;
    p.push_bf16("context_norm.weight", &[hidden], 140, 0.05, 1.0);
    p.push_bf16(
        "context_proj.weight",
        &[hidden, n_taps6 * hidden],
        141,
        0.05,
        0.0,
    );
    p.push_f32("layer_fusion_weights", &[3, n_taps6], 142, 0.2, 0.0);
    p.push_bf16("norm.weight", &[hidden], 143, 0.05, 1.0);

    let core_ids: Vec<i64> = (0..core_k as i64).map(|i| (i * 2) % vocab as i64).collect();
    p.push_i64("bridge.core_ids", &core_ids);
    p.push_bf16("bridge.pfx_q.weight", &[spine_dim, hidden], 150, 0.05, 0.0);
    p.push_bf16("bridge.pfx_k.weight", &[spine_dim, hidden], 151, 0.05, 0.0);
    p.push_bf16("bridge.pfx_v.weight", &[spine_dim, hidden], 152, 0.05, 0.0);
    p.push_f32("bridge.raw_inv_temp", &[2], 153, 0.2, 0.0);
    p.push_f32("bridge.read_res_scales", &[2], 154, 0.1, 0.5);
    p.push_f32("bridge.write_scales", &[2], 155, 0.1, 0.5);
    for h in 0..2usize {
        let s = 160 + h as u64 * 10;
        p.push_bf16(
            format!("bridge.emb_norms.{h}.weight"),
            &[hidden],
            s + 1,
            0.05,
            1.0,
        );
        p.push_bf16(
            format!("bridge.read_norms.{h}.weight"),
            &[hidden],
            s + 2,
            0.05,
            1.0,
        );
        p.push_bf16(
            format!("bridge.state_norms.{h}.weight"),
            &[hidden],
            s + 3,
            0.05,
            1.0,
        );
        p.push_bf16(
            format!("bridge.read_down.{h}.weight"),
            &[trans_rank, hidden],
            s + 4,
            0.05,
            0.0,
        );
        p.push_bf16(
            format!("bridge.read_gate.{h}.weight"),
            &[trans_rank, hidden],
            s + 5,
            0.05,
            0.0,
        );
        p.push_bf16(
            format!("bridge.read_up.{h}.weight"),
            &[hidden, trans_rank],
            s + 6,
            0.05,
            0.0,
        );
        p.push_bf16(
            format!("bridge.write_projs.{h}.weight"),
            &[hidden, spine_dim],
            s + 7,
            0.05,
            0.0,
        );
    }

    p.push_bf16("tail_corrector.h_norm.weight", &[hidden], 180, 0.05, 1.0);
    p.push_bf16(
        "tail_corrector.embed_norm.weight",
        &[hidden],
        181,
        0.05,
        1.0,
    );
    p.push_bf16(
        "tail_corrector.gate_proj.weight",
        &[tail_inter, hidden * 2],
        182,
        0.05,
        0.0,
    );
    p.push_bf16(
        "tail_corrector.up_proj.weight",
        &[tail_inter, hidden * 2],
        183,
        0.05,
        0.0,
    );
    p.push_bf16(
        "tail_corrector.down_proj.weight",
        &[hidden, tail_inter],
        184,
        0.05,
        0.0,
    );

    for l in 0..3usize {
        let s = (l as u64 + 1) * 1000;
        p.push_bf16(
            format!("layers.{l}.ctx_inject_gate"),
            &[hidden],
            s + 1,
            0.05,
            0.5,
        );
        p.push_bf16(
            format!("layers.{l}.ctx_inject_proj.weight"),
            &[hidden, hidden],
            s + 2,
            0.05,
            0.0,
        );
        p.push_bf16(
            format!("layers.{l}.input_layernorm.weight"),
            &[hidden],
            s + 3,
            0.05,
            1.0,
        );
        p.push_bf16(
            format!("layers.{l}.post_attention_layernorm.weight"),
            &[hidden],
            s + 4,
            0.05,
            1.0,
        );
        p.push_bf16(
            format!("layers.{l}.attn_conv.base_kernel"),
            &[2, 2, hidden],
            s + 5,
            0.1,
            0.5,
        );
        p.push_bf16(
            format!("layers.{l}.attn_conv.kernel_projection.weight"),
            &[dyn_rows, hidden],
            s + 6,
            0.05,
            0.0,
        );
        p.push_bf16(
            format!("layers.{l}.mlp_conv.base_kernel"),
            &[2, 2, hidden],
            s + 7,
            0.1,
            0.5,
        );
        p.push_bf16(
            format!("layers.{l}.mlp_conv.kernel_projection.weight"),
            &[dyn_rows, hidden],
            s + 8,
            0.05,
            0.0,
        );
        p.push_bf16(
            format!("layers.{l}.mlp.gate_proj.weight"),
            &[inter, hidden],
            s + 9,
            0.05,
            0.0,
        );
        p.push_bf16(
            format!("layers.{l}.mlp.up_proj.weight"),
            &[inter, hidden],
            s + 10,
            0.05,
            0.0,
        );
        p.push_bf16(
            format!("layers.{l}.mlp.down_proj.weight"),
            &[hidden, inter],
            s + 11,
            0.05,
            0.0,
        );

        p.push_bf16(
            format!("layers.{l}.qsa_reader.q_proj.weight"),
            &[qsa_heads * 2 * qsa_hd, hidden],
            s + 20,
            0.05,
            0.0,
        );
        p.push_bf16(
            format!("layers.{l}.qsa_reader.k_proj.weight"),
            &[qsa_kv_heads * qsa_hd, hidden],
            s + 21,
            0.05,
            0.0,
        );
        p.push_bf16(
            format!("layers.{l}.qsa_reader.v_proj.weight"),
            &[qsa_kv_heads * qsa_hd, hidden],
            s + 22,
            0.05,
            0.0,
        );
        p.push_bf16(
            format!("layers.{l}.qsa_reader.o_proj.weight"),
            &[hidden, qsa_heads * qsa_hd],
            s + 23,
            0.05,
            0.0,
        );
        p.push_bf16(
            format!("layers.{l}.qsa_reader.o_adapt_down.weight"),
            &[16, hidden],
            s + 24,
            0.05,
            0.0,
        );
        p.push_bf16(
            format!("layers.{l}.qsa_reader.o_adapt_up.weight"),
            &[hidden, 16],
            s + 25,
            0.05,
            0.0,
        );
        p.push_bf16(
            format!("layers.{l}.qsa_reader.q_norm.weight"),
            &[qsa_hd],
            s + 26,
            0.05,
            0.0,
        );
        p.push_bf16(
            format!("layers.{l}.qsa_reader.k_norm.weight"),
            &[qsa_hd],
            s + 27,
            0.05,
            0.0,
        );
        p.push_bf16(
            format!("layers.{l}.qsa_reader.q_scale"),
            &[qsa_heads, qsa_hd],
            s + 28,
            0.05,
            0.0,
        );
        p.push_f32(
            format!("layers.{l}.qsa_reader.sink_logits"),
            &[qsa_heads],
            s + 29,
            0.1,
            -1.0,
        );

        if l >= 1 {
            let gdn_q = gdn_hd;
            let gdn_v = gdn_v_heads * gdn_hd;
            p.push_f32(
                format!("layers.{l}.clsm_gate.base_scale"),
                &[hidden],
                s + 40,
                0.05,
                0.15,
            );
            p.push_bf16(
                format!("layers.{l}.gdn_reader.q_proj.weight"),
                &[gdn_q, hidden],
                s + 41,
                0.05,
                0.0,
            );
            p.push_bf16(
                format!("layers.{l}.gdn_reader.conv_q_weight"),
                &[gdn_q, 4],
                s + 42,
                0.05,
                0.0,
            );
            p.push_bf16(
                format!("layers.{l}.gdn_reader.in_proj_z.weight"),
                &[gdn_v, hidden],
                s + 43,
                0.05,
                0.0,
            );
            p.push_bf16(
                format!("layers.{l}.gdn_reader.norm.weight"),
                &[gdn_hd],
                s + 44,
                0.05,
                1.0,
            );
            p.push_bf16(
                format!("layers.{l}.gdn_reader.out_proj.weight"),
                &[hidden, gdn_v],
                s + 45,
                0.05,
                0.0,
            );
            if l == 2 {
                let gdn_kv = gdn_hd + gdn_v;
                p.push_bf16(
                    format!("layers.{l}.gdn_reader.kv_proj.weight"),
                    &[gdn_kv, hidden],
                    s + 46,
                    0.05,
                    0.0,
                );
                p.push_bf16(
                    format!("layers.{l}.gdn_reader.conv_kv_weight"),
                    &[gdn_kv, 4],
                    s + 47,
                    0.05,
                    0.0,
                );
                p.push_bf16(
                    format!("layers.{l}.gdn_reader.in_proj_a.weight"),
                    &[gdn_v_heads, hidden],
                    s + 48,
                    0.05,
                    0.0,
                );
                p.push_bf16(
                    format!("layers.{l}.gdn_reader.in_proj_b.weight"),
                    &[gdn_v_heads, hidden],
                    s + 49,
                    0.05,
                    0.0,
                );
                p.push_f32(
                    format!("layers.{l}.gdn_reader.A_log"),
                    &[gdn_v_heads],
                    s + 50,
                    0.05,
                    -2.0,
                );
                p.push_f32(
                    format!("layers.{l}.gdn_reader.dt_bias"),
                    &[gdn_v_heads],
                    s + 51,
                    0.05,
                    0.0,
                );
            }
        }
    }

    write_mcf(path, &cfg, p.items);
}

fn greedy_sampler() -> Sampler {
    Sampler::new(SamplerConfig {
        temperature: 0.0,
        seed: 42,
        ..SamplerConfig::default()
    })
}

#[test]
fn dspine2_end_to_end_cuda_speculative_parity_and_rollback_modes() {
    let Ok(_cuda) = Cuda::new() else {
        eprintln!("skip: no CUDA device");
        return;
    };
    let _guard = mantle_testkit::gpu_lock();
    let dir = temp_dir("dspine2_device_e2e");
    let target_path = dir.join("qwen4_target.mcf");
    let draft_path = dir.join("dspine2_draft.mcf");
    build_synthetic_qwen4_target(&target_path);
    build_synthetic_dspine2_mcf(&draft_path, false, false);

    let target_file = ModelFile::map(&target_path).expect("map target");
    let target_hf = load_hf_config_bytes(
        target_file
            .section_bytes(SectionType::HF_CONFIG_JSON)
            .expect("target config"),
    )
    .expect("parse target config");
    drop(target_file);

    let prompt = [2i32, 7, 15, 29, 3, 18];
    let limit = 16i64;
    let plain_opts = DeviceOptions {
        max_context: 64,
        host_routed_experts: true,
        ..DeviceOptions::default()
    };
    let plain_dev = DeviceModel::load(Cuda::new().expect("cuda"), &target_path, &plain_opts)
        .expect("load plain");
    let mut plain_gen = Generator::new(plain_dev, greedy_sampler(), NoopDecoder, Vec::new());
    let (plain_ids, _) = plain_gen.run(&prompt, limit, None).expect("plain run");
    drop(plain_gen);

    // Wrong prompt discrimination check.
    let wrong_dev = DeviceModel::load(Cuda::new().expect("cuda"), &target_path, &plain_opts)
        .expect("load wrong");
    let mut wrong_gen = Generator::new(wrong_dev, greedy_sampler(), NoopDecoder, Vec::new());
    let (wrong_ids, _) = wrong_gen
        .run(&[2, 7, 15, 29, 3, 19], limit, None)
        .expect("wrong run");
    assert_ne!(wrong_ids[prompt.len()..], plain_ids[prompt.len()..]);
    drop(wrong_gen);

    for rollback in [VerifyRollbackPolicy::Replay, VerifyRollbackPolicy::Snapshot] {
        let opts = DeviceOptions {
            max_context: 64,
            host_routed_experts: true,
            draft_verify_rollback: rollback,
            ..DeviceOptions::default()
        };
        let mut dev = DeviceModel::load(Cuda::new().expect("cuda"), &target_path, &opts)
            .expect("load target");
        let arch = dev
            .attach_sidecar(&draft_path, &target_hf, DraftCodebookPlacement::Auto)
            .expect("attach dspine2");
        assert_eq!(arch, SidecarArch::DSpine2);
        assert!(dev.has_sidecar());
        assert!(dev.sidecar_residency_bytes() > 0);

        let mut generator = Generator::new(dev, greedy_sampler(), NoopDecoder, Vec::new());
        let (draft_ids, stats) = generator.run(&prompt, limit, None).expect("dspine2 greedy");
        assert!(stats.spec_rounds > 0);
        assert_eq!(
            draft_ids, plain_ids,
            "DSpine2 greedy diverged under rollback {rollback:?}"
        );

        generator.reset();
        let stoch = Sampler::new(SamplerConfig {
            temperature: 0.6,
            top_k: 16,
            top_p: 0.95,
            seed: 99,
            ..SamplerConfig::default()
        });
        generator.set_sampler(stoch);
        let (stoch_ids, stoch_stats) = generator
            .run(&prompt, 12, None)
            .expect("dspine2 stochastic");
        assert_eq!(stoch_ids.len(), prompt.len() + 12);
        assert!(stoch_stats.spec_rounds > 0);
    }

    let _ = fs::remove_dir_all(&dir);
}

#[test]
fn dspine2_rejects_superseded_clusters_and_layer_type_mismatch() {
    let Ok(_cuda) = Cuda::new() else {
        eprintln!("skip: no CUDA device");
        return;
    };
    let _guard = mantle_testkit::gpu_lock();
    let dir = temp_dir("dspine2_reject");
    let target_path = dir.join("qwen4_target.mcf");
    let superseded_path = dir.join("superseded.mcf");
    let bad_gdn_path = dir.join("bad_gdn.mcf");
    build_synthetic_qwen4_target(&target_path);
    build_synthetic_dspine2_mcf(&superseded_path, true, false);
    build_synthetic_dspine2_mcf(&bad_gdn_path, false, true);

    let target_file = ModelFile::map(&target_path).expect("map target");
    let target_hf = load_hf_config_bytes(
        target_file
            .section_bytes(SectionType::HF_CONFIG_JSON)
            .expect("target config"),
    )
    .expect("parse target config");
    drop(target_file);

    let mut dev = DeviceModel::load(
        Cuda::new().expect("cuda"),
        &target_path,
        &DeviceOptions {
            max_context: 64,
            host_routed_experts: true,
            ..DeviceOptions::default()
        },
    )
    .expect("load target");

    assert!(
        dev.attach_sidecar(&superseded_path, &target_hf, DraftCodebookPlacement::Auto)
            .is_err(),
        "expected superseded qsp_num_clusters checkpoint refusal"
    );
    assert!(
        dev.attach_sidecar(&bad_gdn_path, &target_hf, DraftCodebookPlacement::Auto)
            .is_err(),
        "expected gdn_layer_map non-linear_attention refusal"
    );
    assert!(!dev.has_sidecar());

    let _ = fs::remove_dir_all(&dir);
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

struct MultiTurnTrace {
    turn1: Vec<i32>,
    turn2: Vec<i32>,
    turn3_edit_ckpt: Vec<i32>,
    turn4_deep_edit: Vec<i32>,
    turn5_explicit_rewind: Vec<i32>,
}

fn run_multiturn_sequence(
    dev: DeviceModel,
    prompt1: &[i32],
    expect_speculative: bool,
) -> MultiTurnTrace {
    let mut generator = Generator::new(dev, greedy_sampler(), NoopDecoder, Vec::new());

    // Turn 1: prompt1 (len 24 >= DEFAULT_MIN_CHECKPOINT_PREFIX + CHECKPOINT_TAIL_MARGIN)
    // auto-checkpoints at pos 16.
    let auto_ckpt = prompt1.len() - 8;
    let (turn1, s1) = generator.run(prompt1, 8, None).expect("turn 1");
    if expect_speculative {
        assert!(s1.spec_rounds > 0, "turn 1 must run speculative rounds");
    }

    // Explicit checkpoint at end of turn 1 before continuing.
    generator.checkpoint();
    let ckpt_len = turn1.len();

    // Turn 2: follow-up extension sharing the full turn 1 prefix.
    let mut follow_up = turn1.clone();
    follow_up.extend_from_slice(&[17, 23, 31]);
    let (turn2, s2) = generator.run(&follow_up, 8, None).expect("turn 2");
    if expect_speculative {
        assert!(s2.spec_rounds > 0, "turn 2 must run speculative rounds");
    }

    // Turn 3: rewind to explicit checkpoint at end of turn 1 via edited suffix.
    let mut edit_ckpt = turn1.clone();
    edit_ckpt.extend_from_slice(&[19, 28, 5, 13]);
    let (turn3_edit_ckpt, s3) = generator
        .run(&edit_ckpt, 8, None)
        .expect("turn 3 edit ckpt");
    assert!(turn3_edit_ckpt.starts_with(&edit_ckpt));
    assert_eq!(turn3_edit_ckpt.len(), ckpt_len + 4 + 8);
    if expect_speculative {
        assert!(s3.spec_rounds > 0, "turn 3 must run speculative rounds");
    }

    // Turn 4: deeper prefix rewind to auto-checkpoint at pos 16.
    let mut deep_edit = prompt1[..auto_ckpt].to_vec();
    deep_edit.extend_from_slice(&[41, 12, 8, 27]);
    let (turn4_deep_edit, s4) = generator
        .run(&deep_edit, 8, None)
        .expect("turn 4 deep edit");
    if expect_speculative {
        assert!(s4.spec_rounds > 0, "turn 4 must run speculative rounds");
    }

    // Turn 5: explicit rewind_to(16) and non-block-aligned generation limit (7).
    assert!(
        generator.rewind_to(auto_ckpt),
        "explicit rewind_to({auto_ckpt}) must restore auto-checkpoint"
    );
    let mut explicit_prompt = prompt1[..auto_ckpt].to_vec();
    explicit_prompt.extend_from_slice(&[9, 30, 11]);
    let (turn5_explicit_rewind, s5) = generator
        .run(&explicit_prompt, 7, None)
        .expect("turn 5 explicit rewind");
    if expect_speculative {
        assert!(s5.spec_rounds > 0, "turn 5 must run speculative rounds");
    }

    assert!(
        generator.model().graph_stats().fallback_reasons.is_empty(),
        "unexpected graph fallback: {:?}",
        generator.model().graph_stats().fallback_reasons
    );

    MultiTurnTrace {
        turn1,
        turn2,
        turn3_edit_ckpt,
        turn4_deep_edit,
        turn5_explicit_rewind,
    }
}

#[test]
fn dspine2_multi_round_rewind_and_graph_replay_consistency() {
    let Ok(_cuda) = Cuda::new() else {
        eprintln!("skip: no CUDA device");
        return;
    };
    let _guard = mantle_testkit::gpu_lock();
    let dir = temp_dir("dspine2_rewind_graph");
    let target_path = dir.join("qwen4_target.mcf");
    let draft_path = dir.join("dspine2_draft.mcf");
    build_synthetic_qwen4_target(&target_path);
    build_synthetic_dspine2_mcf(&draft_path, false, false);

    let target_file = ModelFile::map(&target_path).expect("map target");
    let target_hf = load_hf_config_bytes(
        target_file
            .section_bytes(SectionType::HF_CONFIG_JSON)
            .expect("target config"),
    )
    .expect("parse target config");
    drop(target_file);

    // 24 tokens >= DEFAULT_MIN_CHECKPOINT_PREFIX (16) + CHECKPOINT_TAIL_MARGIN (8).
    let prompt1 = [
        2i32, 7, 15, 29, 3, 18, 9, 21, 14, 6, 33, 11, 25, 4, 17, 22, 8, 30, 12, 19, 5, 28, 13, 10,
    ];

    let plain_trace_graph = run_multiturn_sequence(
        DeviceModel::load(
            Cuda::new().expect("cuda"),
            &target_path,
            &DeviceOptions {
                max_context: 96,
                host_routed_experts: true,
                graph_replay: true,
                ..DeviceOptions::default()
            },
        )
        .expect("load plain graph=true"),
        &prompt1,
        false,
    );
    let plain_trace_direct = run_multiturn_sequence(
        DeviceModel::load(
            Cuda::new().expect("cuda"),
            &target_path,
            &DeviceOptions {
                max_context: 96,
                host_routed_experts: true,
                graph_replay: false,
                ..DeviceOptions::default()
            },
        )
        .expect("load plain graph=false"),
        &prompt1,
        false,
    );
    assert_eq!(plain_trace_graph.turn1, plain_trace_direct.turn1);
    assert_eq!(plain_trace_graph.turn2, plain_trace_direct.turn2);
    assert_eq!(
        plain_trace_graph.turn3_edit_ckpt,
        plain_trace_direct.turn3_edit_ckpt
    );
    assert_eq!(
        plain_trace_graph.turn4_deep_edit,
        plain_trace_direct.turn4_deep_edit
    );
    assert_eq!(
        plain_trace_graph.turn5_explicit_rewind,
        plain_trace_direct.turn5_explicit_rewind
    );

    // Fresh from-scratch control for turn 4 to prove rewind leaves no stale state.
    let mut deep_prompt = prompt1[..prompt1.len() - 8].to_vec();
    deep_prompt.extend_from_slice(&[41, 12, 8, 27]);
    let fresh_dev = DeviceModel::load(
        Cuda::new().expect("cuda"),
        &target_path,
        &DeviceOptions {
            max_context: 96,
            host_routed_experts: true,
            graph_replay: true,
            ..DeviceOptions::default()
        },
    )
    .expect("load fresh");
    let mut fresh_gen = Generator::new(fresh_dev, greedy_sampler(), NoopDecoder, Vec::new());
    let (fresh_deep, _) = fresh_gen.run(&deep_prompt, 8, None).expect("fresh deep");
    assert_eq!(plain_trace_graph.turn4_deep_edit, fresh_deep);
    drop(fresh_gen);

    for rollback in [VerifyRollbackPolicy::Replay, VerifyRollbackPolicy::Snapshot] {
        for graph_replay in [true, false] {
            let mut dev = DeviceModel::load(
                Cuda::new().expect("cuda"),
                &target_path,
                &DeviceOptions {
                    max_context: 96,
                    host_routed_experts: true,
                    graph_replay,
                    draft_verify_rollback: rollback,
                    ..DeviceOptions::default()
                },
            )
            .expect("load sidecar target");
            dev.attach_sidecar(&draft_path, &target_hf, DraftCodebookPlacement::Auto)
                .expect("attach dspine2");

            let trace = run_multiturn_sequence(dev, &prompt1, true);
            assert_eq!(
                trace.turn1, plain_trace_graph.turn1,
                "turn1 mismatch ({rollback:?}, graph_replay={graph_replay})"
            );
            assert_eq!(
                trace.turn2, plain_trace_graph.turn2,
                "turn2 mismatch ({rollback:?}, graph_replay={graph_replay})"
            );
            assert_eq!(
                trace.turn3_edit_ckpt, plain_trace_graph.turn3_edit_ckpt,
                "turn3 mismatch ({rollback:?}, graph_replay={graph_replay})"
            );
            assert_eq!(
                trace.turn4_deep_edit, plain_trace_graph.turn4_deep_edit,
                "turn4 mismatch ({rollback:?}, graph_replay={graph_replay})"
            );
            assert_eq!(
                trace.turn5_explicit_rewind, plain_trace_graph.turn5_explicit_rewind,
                "turn5 mismatch ({rollback:?}, graph_replay={graph_replay})"
            );
        }
    }

    let _ = fs::remove_dir_all(&dir);
}

#[test]
fn dspine2_constrained_stochastic_speculative_sampling() {
    let Ok(_cuda) = Cuda::new() else {
        eprintln!("skip: no CUDA device");
        return;
    };
    let _guard = mantle_testkit::gpu_lock();
    let dir = temp_dir("dspine2_constrained_spec");
    let target_path = dir.join("qwen4_target.mcf");
    let draft_path = dir.join("dspine2_draft.mcf");
    build_synthetic_qwen4_target(&target_path);
    build_synthetic_dspine2_mcf(&draft_path, false, false);

    let target_file = ModelFile::map(&target_path).expect("map target");
    let target_hf = load_hf_config_bytes(
        target_file
            .section_bytes(SectionType::HF_CONFIG_JSON)
            .expect("target config"),
    )
    .expect("parse target config");
    drop(target_file);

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

    // Prompt length 12 > indexer_budget (8), activating QSA + DeltaNet + bridge.
    let prompt = [2i32, 7, 15, 29, 3, 18, 9, 21, 14, 6, 33, 11];

    for rollback in [VerifyRollbackPolicy::Replay, VerifyRollbackPolicy::Snapshot] {
        let mut dev = DeviceModel::load(
            Cuda::new().expect("cuda"),
            &target_path,
            &DeviceOptions {
                max_context: 64,
                host_routed_experts: true,
                draft_verify_rollback: rollback,
                ..DeviceOptions::default()
            },
        )
        .expect("load target");
        dev.attach_sidecar(&draft_path, &target_hf, DraftCodebookPlacement::Auto)
            .expect("attach dspine2");

        let mut logits = Model::prefill(&mut dev, &prompt).expect("prefill");
        let mut sampler = make_sampler(321);
        let mut context = prompt.to_vec();
        let mut anchor = sampler.sample(&mut logits, &context, &[]) as i32;
        let mut emitted = Vec::new();
        let mut rounds = 0usize;

        for _ in 0..5 {
            assert!(
                allowed_ids.contains(&(anchor as usize)),
                "{rollback:?}: anchor {anchor} violated constraint"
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
                    "{rollback:?}: accepted draft token {tok} violated constraint"
                );
                context.push(tok);
                emitted.push(tok);
            }
            anchor = match next {
                SpeculateNext::Token(tok) => tok,
                SpeculateNext::Logits(mut bonus) => {
                    sampler.sample(&mut bonus, &context, &[]) as i32
                }
            };
            rounds += 1;
        }
        assert!(
            allowed_ids.contains(&(anchor as usize)),
            "{rollback:?}: final token {anchor} violated constraint"
        );
        emitted.push(anchor);
        assert_eq!(rounds, 5);
        assert!(emitted.len() >= 5);

        let mut generator = Generator::new(dev, make_sampler(654), NoopDecoder, Vec::new());
        generator.reset();
        let (gen_ids, _) = generator
            .run(&prompt, 12, None)
            .expect("constrained generator");
        assert_eq!(gen_ids.len(), prompt.len() + 12);
        for &tok in &gen_ids[prompt.len()..] {
            assert!(
                allowed_ids.contains(&(tok as usize)),
                "{rollback:?}: generator emitted disallowed token {tok}"
            );
        }
    }

    let _ = fs::remove_dir_all(&dir);
}
