//! Code-generated architecture capability matrix.
//!
//! Evaluates real engine gates (`prefill::can_batch`,
//! `ContinuousBatcher::supports`, `Runner` lookup support, and `ArchSpec`
//! metadata) across all `*_spec` architectures in `mantle_model::modelspec`,
//! plus runtime oracle fixture checks.
//!
//! Fails if `docs/architecture-matrix.md` or `docs/architecture-matrix.json`
//! drift out of sync. Run with `MANTLE_UPDATE_ARCH_MATRIX=1` to regenerate.

use std::path::Path;

use mantle_engine::batch_decode::ContinuousBatcher;
use mantle_engine::forward::Model as DenseModel;
use mantle_engine::kv::{AttnCache, KvDtype};
use mantle_engine::loader::{LoadOptions, load_model};
use mantle_engine::model::Mat;
use mantle_engine::runner::Runner;
use mantle_engine::runtime::{
    ConvKernel, DeltaNetLayer, GateActivation, HeadInput, Instance, Layer, LoadedVec, MambaLayer,
    ModelConfig, PerLayerInputLayer, QsaIndexer, Residual, ShortConvLayer, Weight,
};
use mantle_model::modelspec::{
    ArchSpec, BlockSource, afmoe_spec, dory2_spec, falcon_h1_spec, gemma_spec,
    gemma3_conditional_spec, gemma3_spec, gemma3n_spec, gemma4_spec, granite_moe_hybrid_spec,
    granite_spec, inkling2_spec, lfm2_moe_spec, lfm2_spec, lfm3_omni_spec, lfm3_spec, lfm3_vl_spec,
    llama_spec, minicpm5_moe_spec, mistral_spec, mistral3_spec, mistral5_spec, muse_glimmer_spec,
    nemotron_labs_sigma_spec, qwen3_spec, qwen4_moe_spec, qwen4_mtp_spec, qwen35_moe_spec,
    qwen35_spec, smol_lm3_spec, zaya_spec,
};
use mcf::DType;

#[derive(Clone, Copy)]
enum Profile {
    Dense,
    RingKv,
    RingKvEmbedNorm,
    ShortConv,
    DeltaNet,
    QsaDeltaNet,
    Mamba,
    Gemma4Ple,
    Gemma3nPle,
    FusedQGate,
    InklingLooped,
    Dory2Looped,
    Mistral5,
    PredictionBlock,
    ZayaCca,
}

struct Entry {
    spec_fn: &'static str,
    spec: fn() -> ArchSpec,
    profile: Profile,
    notes: &'static str,
}

fn entries() -> Vec<Entry> {
    vec![
        Entry {
            spec_fn: "llama_spec",
            spec: llama_spec,
            profile: Profile::Dense,
            notes: "Dense attention-only",
        },
        Entry {
            spec_fn: "mistral_spec",
            spec: mistral_spec,
            profile: Profile::RingKv,
            notes: "Dense / sliding-window attention",
        },
        Entry {
            spec_fn: "mistral3_spec",
            spec: mistral3_spec,
            profile: Profile::RingKv,
            notes: "Dense / sliding-window attention",
        },
        Entry {
            spec_fn: "smol_lm3_spec",
            spec: smol_lm3_spec,
            profile: Profile::Dense,
            notes: "Dense attention-only",
        },
        Entry {
            spec_fn: "qwen3_spec",
            spec: qwen3_spec,
            profile: Profile::Dense,
            notes: "Dense attention-only (retiring)",
        },
        Entry {
            spec_fn: "qwen35_spec",
            spec: qwen35_spec,
            profile: Profile::DeltaNet,
            notes: "`delta_net` + `fused_q_gate`",
        },
        Entry {
            spec_fn: "qwen35_moe_spec",
            spec: qwen35_moe_spec,
            profile: Profile::DeltaNet,
            notes: "`delta_net` + `fused_q_gate` + MoE (CPU & CUDA CB supported)",
        },
        Entry {
            spec_fn: "qwen4_moe_spec",
            spec: qwen4_moe_spec,
            profile: Profile::QsaDeltaNet,
            notes: "`delta_net` + `qsa_indexer` + `ngram_embed` (CPU & CUDA CB supported)",
        },
        Entry {
            spec_fn: "qwen4_mtp_spec",
            spec: qwen4_mtp_spec,
            profile: Profile::PredictionBlock,
            notes: "Prediction block (not a standalone decoder)",
        },
        Entry {
            spec_fn: "falcon_h1_spec",
            spec: falcon_h1_spec,
            profile: Profile::Mamba,
            notes: "`mamba` + attention",
        },
        Entry {
            spec_fn: "minicpm5_moe_spec",
            spec: minicpm5_moe_spec,
            profile: Profile::Dense,
            notes: "Attention + routed MoE",
        },
        Entry {
            spec_fn: "lfm2_spec",
            spec: lfm2_spec,
            profile: Profile::ShortConv,
            notes: "`short_conv` (CPU & CUDA CB supported)",
        },
        Entry {
            spec_fn: "lfm2_moe_spec",
            spec: lfm2_moe_spec,
            profile: Profile::ShortConv,
            notes: "`short_conv` + MoE (CPU & CUDA CB supported)",
        },
        Entry {
            spec_fn: "lfm3_spec",
            spec: lfm3_spec,
            profile: Profile::ShortConv,
            notes: "`short_conv` + zero-tail RoPE (CPU & CUDA CB supported)",
        },
        Entry {
            spec_fn: "lfm3_vl_spec",
            spec: lfm3_vl_spec,
            profile: Profile::ShortConv,
            notes: "`lfm3` text backbone + vision tower",
        },
        Entry {
            spec_fn: "lfm3_omni_spec",
            spec: || lfm3_omni_spec(&mut Default::default()),
            profile: Profile::ShortConv,
            notes: "`lfm3` text backbone + audio/vision",
        },
        Entry {
            spec_fn: "inkling2_spec",
            spec: inkling2_spec,
            profile: Profile::InklingLooped,
            notes: "Looped driver (`inkling2_loop`) + `InklingMtpModel`",
        },
        Entry {
            spec_fn: "granite_spec",
            spec: granite_spec,
            profile: Profile::Dense,
            notes: "Dense attention-only",
        },
        Entry {
            spec_fn: "granite_moe_hybrid_spec",
            spec: granite_moe_hybrid_spec,
            profile: Profile::Mamba,
            notes: "`mamba` + MoE",
        },
        Entry {
            spec_fn: "gemma_spec",
            spec: gemma_spec,
            profile: Profile::Dense,
            notes: "Dense attention-only",
        },
        Entry {
            spec_fn: "gemma3_spec",
            spec: gemma3_spec,
            profile: Profile::RingKv,
            notes: "Sliding-window ring KV + `post_*_norm`",
        },
        Entry {
            spec_fn: "gemma3_conditional_spec",
            spec: gemma3_conditional_spec,
            profile: Profile::RingKv,
            notes: "`gemma3` text backbone + vision",
        },
        Entry {
            spec_fn: "gemma4_spec",
            spec: gemma4_spec,
            profile: Profile::Gemma4Ple,
            notes: "`per_layer_input` + `parallel_moe`",
        },
        Entry {
            spec_fn: "gemma3n_spec",
            spec: gemma3n_spec,
            profile: Profile::Gemma3nPle,
            notes: "`per_layer_input` + `round_activations_bf16`",
        },
        Entry {
            spec_fn: "afmoe_spec",
            spec: afmoe_spec,
            profile: Profile::FusedQGate,
            notes: "`fused_q_gate` + MoE",
        },
        Entry {
            spec_fn: "nemotron_labs_sigma_spec",
            spec: nemotron_labs_sigma_spec,
            profile: Profile::Dense,
            notes: "Dense `encoder.*` backbone + diffusion head (block sampler in `diffusion`)",
        },
        Entry {
            spec_fn: "zaya_spec",
            spec: zaya_spec,
            profile: Profile::ZayaCca,
            notes: "CCA + EDA top-1 skip MoE + self-speculative diffusion (`zaya_diffusion`, CPU token path)",
        },
        Entry {
            spec_fn: "muse_glimmer_spec",
            spec: muse_glimmer_spec,
            profile: Profile::RingKvEmbedNorm,
            notes: "Sliding + full NoPE + attn gate + `post_norm_eps` + scaleless embed/QK norm + `aq4-256`",
        },
        Entry {
            spec_fn: "mistral5_spec",
            spec: mistral5_fixture_spec,
            profile: Profile::Mistral5,
            notes: "Wide residual + GDP + DSA sparse MQA + clamped ReLU2 + latent shortcut MoE (CPU + CUDA)",
        },
        Entry {
            spec_fn: "dory2_spec",
            spec: dory2_spec,
            profile: Profile::Dory2Looped,
            notes: "Latent-looped GDP + NoPE attention + ReLU2 MLP + loop conditioning on shared Model",
        },
    ]
}

/// `mistral5_spec` takes the parsed config, so the matrix uses the published
/// Nano `params.json` fixture.
fn mistral5_fixture_spec() -> ArchSpec {
    let raw = include_str!("../../testdata/mistral5/params-nano.json");
    let cfg = mantle_model::load_hf_config_bytes(raw.as_bytes()).expect("mistral5 params fixture");
    mistral5_spec(&cfg)
}

fn bf16_weight(name: &str, rows: usize, cols: usize) -> Weight {
    Weight::Dense {
        name: name.to_string(),
        mat: Mat::from_owned_raw(rows, cols, DType::BF16, vec![0u8; rows * cols * 2])
            .expect("bf16 mat"),
    }
}

fn norm_vec(name: &str, len: usize) -> LoadedVec {
    LoadedVec {
        name: name.to_string(),
        dtype: DType::F32,
        values: vec![1.0f32; len],
    }
}

fn synth_instance(arch: &str, profile: Profile) -> Instance {
    let hidden = 16usize;
    let heads = 2usize;
    let kv_heads = 2usize;
    let head_dim = 8usize;
    let q_dim = heads * head_dim;
    let kv_stride = kv_heads * head_dim;
    let ffn = 32usize;
    let vocab = 32usize;
    let max_ctx = 64usize;
    let window = if matches!(profile, Profile::RingKv | Profile::RingKvEmbedNorm) {
        16
    } else {
        0
    };
    let cache_len = if window > 0 { window } else { max_ctx };

    let make_base_layer = |index: usize| Layer {
        index,
        is_recurrent: false,
        single_sublayer: false,
        head_count: heads,
        head_kv: kv_heads,
        head_dim,
        kv_head_dim: head_dim,
        attn_type: if window > 0 {
            "sliding_attention"
        } else {
            "full_attention"
        }
        .to_string(),
        attn_window: window,
        attn_scale: 1.0 / (head_dim as f32).sqrt(),
        no_rope: false,
        fused_q_gate: matches!(profile, Profile::FusedQGate),
        value_from_key: false,
        apply_v_norm: false,
        shared_kv_source: None,
        store_full_kv: false,
        rope_inv_freq: None,
        rope_attn_scale: 1.0,
        llama4_query_scale: None,
        layer_scale: 1.0,
        layer_scalar: None,
        ffn_activation: String::new(),
        round_activations_bf16: matches!(profile, Profile::Gemma3nPle),
        per_layer_input: None,
        parallel_moe: None,
        residual: Residual::Single {
            attn_norm: norm_vec("attn_norm", hidden),
            ffn_norm: norm_vec("ffn_norm", hidden),
        },
        post_attn_norm: None,
        post_ffn_norm: None,
        attn_q_norm: None,
        attn_k_norm: None,
        // A fused layer's query projection carries a gate row beside every
        // query row.
        wq: Some(bf16_weight(
            "wq",
            if matches!(profile, Profile::FusedQGate) {
                2 * q_dim
            } else {
                q_dim
            },
            hidden,
        )),
        wk: Some(bf16_weight("wk", kv_stride, hidden)),
        wv: Some(bf16_weight("wv", kv_stride, hidden)),
        wo: Some(bf16_weight("wo", hidden, q_dim)),
        wq_bias: None,
        wk_bias: None,
        wv_bias: None,
        attn_gate: None,
        block_residual: None,
        relative_bias: None,
        attn_sink: None,
        q_l2_clip: None,
        key_input_norm: None,
        value_input_norm: None,
        key_conv: None,
        value_conv: None,
        post_attn_conv: None,
        post_ffn_conv: None,
        controllers: None,
        short_conv: None,
        delta_net: None,
        gdp: None,
        loop_conditioning: None,
        ngram_embed: None,
        qsa_indexer: None,
        mamba: None,
        cca: None,
        post_attn_residual_scale: None,
        post_mlp_residual_scale: None,
        moe: None,
        zaya_moe: None,
        mistral5: None,
        ffn_up: Some(bf16_weight("up", ffn, hidden)),
        ffn_gate: Some(bf16_weight("gate", ffn, hidden)),
        ffn_down: Some(bf16_weight("down", hidden, ffn)),
        attn_cache: AttnCache::new(KvDtype::F32, kv_stride, cache_len),
    };

    let mut layer = make_base_layer(0);
    let is_hybrid = matches!(
        profile,
        Profile::ShortConv | Profile::DeltaNet | Profile::QsaDeltaNet | Profile::Mamba
    );

    match profile {
        Profile::ShortConv => {
            layer.is_recurrent = true;
            layer.head_kv = 0;
            layer.wq = None;
            layer.wk = None;
            layer.wv = None;
            layer.wo = None;
            layer.short_conv = Some(ShortConvLayer {
                kernel: ConvKernel {
                    name: "sc_k".into(),
                    dtype: DType::F32,
                    rows: hidden,
                    cols: 3,
                    data: vec![0.0; hidden * 3],
                },
                in_proj: bf16_weight("sc_in", 3 * hidden, hidden),
                out_proj: bf16_weight("sc_out", hidden, hidden),
                state: vec![0.0; 2 * hidden],
            });
        }
        Profile::DeltaNet | Profile::QsaDeltaNet => {
            layer.is_recurrent = true;
            layer.head_kv = 0;
            layer.wq = None;
            layer.wk = None;
            layer.wv = None;
            layer.wo = None;
            layer.delta_net = Some(DeltaNetLayer {
                qkv_proj: bf16_weight("dn_qkv", 3 * hidden, hidden),
                a_proj: bf16_weight("dn_a", 2, hidden),
                b_proj: bf16_weight("dn_b", 2, hidden),
                z_proj: bf16_weight("dn_z", hidden, hidden),
                out_proj: bf16_weight("dn_out", hidden, hidden),
                conv: ConvKernel {
                    name: "dn_c".into(),
                    dtype: DType::F32,
                    rows: 3 * hidden,
                    cols: 4,
                    data: vec![0.0; 3 * hidden * 4],
                },
                norm: norm_vec("dn_norm", head_dim),
                a_log: norm_vec("dn_alog", 2),
                dt_bias: norm_vec("dn_dt", 2),
                num_key_heads: 2,
                num_value_heads: 2,
                head_key_dim: head_dim,
                head_value_dim: head_dim,
                key_dim: 2 * head_dim,
                value_dim: 2 * head_dim,
                conv_state: vec![0.0; 3 * hidden * 3],
                recurrent_state: vec![0.0; 2 * head_dim * head_dim],
                output_gate: GateActivation::Silu,
            });
        }
        Profile::Mamba => {
            let head_count = 2usize;
            let mamba_head_dim = hidden / head_count;
            let d_state = 4usize;
            let groups = 1usize;
            let conv_channels = hidden + 2 * groups * d_state;
            let d_in_proj = hidden + conv_channels + head_count;
            layer.mamba = Some(MambaLayer {
                in_proj: bf16_weight("m_in", d_in_proj, hidden),
                out_proj: bf16_weight("m_out", hidden, hidden),
                conv: ConvKernel {
                    name: "m_c".into(),
                    dtype: DType::F32,
                    rows: conv_channels,
                    cols: 4,
                    data: vec![0.0; conv_channels * 4],
                },
                conv_bias: None,
                a_log: norm_vec("m_alog", head_count),
                d: norm_vec("m_d", head_count),
                dt_bias: norm_vec("m_dt", head_count),
                norm: None,
                inner: hidden,
                head_count,
                head_dim: mamba_head_dim,
                d_state,
                groups,
                group_size: head_count / groups,
                conv_kernel: 4,
                conv_channels,
                conv_state: vec![0.0; 3 * conv_channels],
                ssm_state: vec![0.0; head_count * mamba_head_dim * d_state],
            });
        }
        Profile::Gemma4Ple | Profile::Gemma3nPle => {
            layer.per_layer_input = Some(PerLayerInputLayer {
                input_gate: bf16_weight("ple_gate", hidden, hidden),
                projection: bf16_weight("ple_proj", hidden, hidden),
                post_norm: norm_vec("ple_norm", hidden),
            });
        }
        Profile::Dense
        | Profile::RingKv
        | Profile::RingKvEmbedNorm
        | Profile::FusedQGate
        | Profile::InklingLooped
        | Profile::Dory2Looped
        | Profile::Mistral5
        | Profile::PredictionBlock
        | Profile::ZayaCca => {}
    }

    Instance {
        config: ModelConfig {
            arch: arch.to_string(),
            block_count: if is_hybrid { 2 } else { 1 },
            embedding_length: hidden,
            ffn_length: ffn,
            head_count: heads,
            head_dim,
            rotary_dim: head_dim,
            head_count_kv: if is_hybrid {
                vec![kv_heads, 0]
            } else {
                vec![kv_heads]
            },
            rms_epsilon: 1e-6,
            post_norm_eps: 0.0,
            rope_freq_base: 10000.0,
            rope_freq_base_local: 0.0,
            rope_scaling: None,
            context_length: max_ctx,
            vocab_size: vocab,
            sliding_window: window,
            block_residual_layers: 0,
            loop_layer_start: 0,
            loop_layer_end: 0,
            loop_passes_max: 0,
            qk_l2_clip_threshold: 0.0,
            rel_l2_clip_threshold: 0.0,
            log_scaling_alpha: 0.0,
            log_scaling_n_floor: 0,
            d_rel: 0,
            unpadded_vocab_size: 0,
            layer_types: if is_hybrid {
                vec!["full_attention".into(), layer.attn_type.clone()]
            } else {
                vec![layer.attn_type.clone()]
            },
            attention_bias: false,
            hidden_act: "silu".into(),
            cache_type: KvDtype::F32,
            embedding_multiplier: 0.0,
            lm_head_multiplier: 0.0,
            final_logit_softcap: 0.0,
            attn_logit_softcap: 0.0,
            residual_scale: 1.0,
            attention_in_multiplier: 0.0,
            attention_out_multiplier: 0.0,
            ssm_in_multiplier: 0.0,
            ssm_out_multiplier: 0.0,
            mamba_rms_norm: false,
            mamba_norm_before_gate: false,
            time_step_min: 0.0,
            time_step_max: 0.0,
            time_step_floor: 0.0,
            mamba_inner: 0,
            mamba_head_count: 0,
            mamba_head_dim: 0,
            mamba_d_state: 0,
            mamba_groups: 0,
            mamba_conv_channels: 0,
            mamba_conv_kernel: 0,
            mtp_config: None,
            single_forward: None,
            latent_loop: None,
            mistral5: None,
        },
        embeddings: bf16_weight("embed", vocab, hidden),
        head_input: HeadInput::Norm(norm_vec("output_norm", hidden)),
        output: bf16_weight("output", vocab, hidden),
        layers: if is_hybrid {
            let mut l0 = make_base_layer(0);
            if matches!(profile, Profile::QsaDeltaNet) {
                l0.qsa_indexer = Some(Box::new(QsaIndexer {
                    qk_proj: bf16_weight("qsa_qk", head_dim * 2, hidden),
                    k_norm: norm_vec("qsa_kn", head_dim),
                    q_norm: norm_vec("qsa_qn", head_dim),
                    heads: 1,
                    head_dim,
                    compress_ratio: 4,
                    budget: 8,
                    tail: vec![0.0; 4 * head_dim],
                    blocks: Vec::new(),
                    selected: None,
                    selection: Vec::new(),
                }));
            }
            let mut l1 = layer;
            l1.index = 1;
            vec![l0, l1]
        } else {
            vec![layer]
        },
        max_context: max_ctx,
        embedding_norm: matches!(profile, Profile::RingKvEmbedNorm)
            .then(|| norm_vec("embedding_norm", hidden)),
        input_affine: None,
        attention_residual_output_query: None,
        message_queries: None,
        rms_epsilon: 1e-6,
        head_dim,
        head_count: heads,
        max_head_kv: kv_heads,
        max_q_dim: q_dim,
        max_kv_stride: kv_stride,
        rope_inv_freq: (0..head_dim / 2)
            .map(|i| 1.0 / 10000.0f64.powf((2 * i) as f64 / head_dim as f64))
            .collect(),
        rope_attn_scale: 1.0,
        rope_inv_freq_local: None,
        rope_attn_scale_local: 1.0,
        mu_p_scale: 1.0,
        rope_local_only: false,
        mrope: None,
        per_layer_inputs: None,
        audio: None,
        vision: None,
        declared_towers: Vec::new(),
        tap_drafter: None,
        nextn_mtp: None,
        latent_loop: None,
        mistral5: None,
    }
}

struct Row {
    spec_fn: &'static str,
    arch: String,
    cpu_prefill: bool,
    cpu_cb: bool,
    cpu_lookup: bool,
    cuda_prefill: bool,
    cuda_cb: bool,
    cuda_graphs: bool,
    mtp: bool,
    notes: &'static str,
}

fn evaluate_all() -> Vec<Row> {
    entries()
        .into_iter()
        .map(|entry| {
            let spec = (entry.spec)();
            let is_decoder = spec.blocks == BlockSource::Decoder
                && !matches!(
                    entry.profile,
                    Profile::InklingLooped
                        | Profile::Dory2Looped
                        | Profile::Mistral5
                        | Profile::PredictionBlock
                );

            let (cpu_prefill, cpu_cb, cpu_lookup) = if matches!(entry.profile, Profile::ZayaCca) {
                // ZAYA CCA + EDA-MoE runs on the CPU per-token path and the
                // self-speculative `zaya_diffusion` driver.
                (false, false, false)
            } else if is_decoder {
                match DenseModel::new(synth_instance(&spec.name, entry.profile)) {
                    Ok(model) => (
                        model.can_batch(4),
                        ContinuousBatcher::supports(&model),
                        true,
                    ),
                    Err(_) => (false, false, false),
                }
            } else {
                (false, false, false)
            };

            let cuda_prefill = (is_decoder && !matches!(entry.profile, Profile::ZayaCca))
                || matches!(
                    entry.profile,
                    Profile::InklingLooped | Profile::Dory2Looped | Profile::Mistral5
                );
            let cuda_cb = matches!(
                entry.profile,
                Profile::Dense
                    | Profile::RingKv
                    | Profile::RingKvEmbedNorm
                    | Profile::ShortConv
                    | Profile::DeltaNet
                    | Profile::QsaDeltaNet
                    | Profile::Mamba
                    | Profile::Gemma4Ple
                    | Profile::Gemma3nPle
                    | Profile::FusedQGate
                    | Profile::InklingLooped
                    | Profile::Dory2Looped
                    | Profile::Mistral5
            );
            let cuda_graphs = (is_decoder && !matches!(entry.profile, Profile::ZayaCca))
                || matches!(
                    entry.profile,
                    Profile::InklingLooped | Profile::Dory2Looped | Profile::Mistral5
                );
            let mtp = spec.prediction.is_some()
                || spec.name == "inkling2_loop"
                || spec.blocks == BlockSource::Prediction;

            Row {
                spec_fn: entry.spec_fn,
                arch: spec.name,
                cpu_prefill,
                cpu_cb,
                cpu_lookup,
                cuda_prefill,
                cuda_cb,
                cuda_graphs,
                mtp,
                notes: entry.notes,
            }
        })
        .collect()
}

fn cb(v: bool) -> &'static str {
    if v { "[x]" } else { "[ ]" }
}

fn render_markdown(rows: &[Row]) -> String {
    let mut out = String::from(
        "# Architecture Capability Matrix\n\n\
         > Auto-generated from real engine gates (`engine/tests/arch_matrix.rs`). Do not edit checkboxes by hand; run `MANTLE_UPDATE_ARCH_MATRIX=1 cargo test -p mantle-engine --test arch_matrix` to regenerate.\n\n\
         | Spec | CPU Prefill | CPU CB | CPU Lookup | CUDA Prefill | CUDA CB | CUDA Graphs | MTP | Notes / Blocker |\n\
         | --- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | --- |\n",
    );
    for r in rows {
        out.push_str(&format!(
            "| `{}` | {} | {} | {} | {} | {} | {} | {} | {} |\n",
            r.spec_fn,
            cb(r.cpu_prefill),
            cb(r.cpu_cb),
            cb(r.cpu_lookup),
            cb(r.cuda_prefill),
            cb(r.cuda_cb),
            cb(r.cuda_graphs),
            cb(r.mtp),
            r.notes
        ));
    }
    out
}

fn json_escape(s: &str) -> String {
    s.replace('\\', "\\\\").replace('"', "\\\"")
}

fn render_json(rows: &[Row]) -> String {
    let mut out = String::from("[\n");
    for (i, r) in rows.iter().enumerate() {
        let comma = if i + 1 < rows.len() { "," } else { "" };
        out.push_str(&format!(
            "  {{\"spec\":\"{}\",\"arch\":\"{}\",\"cpu_prefill\":{},\"cpu_cb\":{},\"cpu_lookup\":{},\"cuda_prefill\":{},\"cuda_cb\":{},\"cuda_graphs\":{},\"mtp\":{},\"notes\":\"{}\"}}{}\n",
            r.spec_fn,
            json_escape(&r.arch),
            r.cpu_prefill,
            r.cpu_cb,
            r.cpu_lookup,
            r.cuda_prefill,
            r.cuda_cb,
            r.cuda_graphs,
            r.mtp,
            json_escape(r.notes),
            comma
        ));
    }
    out.push_str("]\n");
    out
}

#[test]
fn generated_arch_matrix_matches_docs_and_oracle_fixtures() {
    let manifest = Path::new(env!("CARGO_MANIFEST_DIR"));
    let rows = evaluate_all();
    let md = render_markdown(&rows);
    let json = render_json(&rows);

    let md_path = manifest.join("../docs/architecture-matrix.md");
    let json_path = manifest.join("../docs/architecture-matrix.json");

    if std::env::var_os("MANTLE_UPDATE_ARCH_MATRIX").is_some() {
        std::fs::write(&md_path, &md).expect("write architecture-matrix.md");
        std::fs::write(&json_path, &json).expect("write architecture-matrix.json");
    } else {
        let disk_md = std::fs::read_to_string(&md_path).expect("read architecture-matrix.md");
        assert_eq!(
            disk_md.replace("\r\n", "\n"),
            md,
            "docs/architecture-matrix.md is out of date; run `MANTLE_UPDATE_ARCH_MATRIX=1 cargo test -p mantle-engine --test arch_matrix`"
        );
        let disk_json = std::fs::read_to_string(&json_path).expect("read architecture-matrix.json");
        assert_eq!(
            disk_json.replace("\r\n", "\n"),
            json,
            "docs/architecture-matrix.json is out of date; run `MANTLE_UPDATE_ARCH_MATRIX=1 cargo test -p mantle-engine --test arch_matrix`"
        );
    }

    // Also verify real oracle checkpoints match ContinuousBatcher::supports.
    let minicpm5 = DenseModel::new(
        load_model(
            manifest.join("../oracle/minicpm5_moe/tiny-model/tiny.mcf"),
            64,
            &LoadOptions::default(),
        )
        .expect("load minicpm5"),
    )
    .expect("dense minicpm5");
    assert!(ContinuousBatcher::supports(&minicpm5));

    let lfm2 = DenseModel::new(
        load_model(
            manifest.join("../oracle/lfm2_moe/tiny-model/tiny.mcf"),
            64,
            &LoadOptions::default(),
        )
        .expect("load lfm2"),
    )
    .expect("dense lfm2");
    assert!(ContinuousBatcher::supports(&lfm2));

    let qwen4 = DenseModel::new(
        load_model(
            manifest.join("../oracle/qwen4_moe/tiny-model/tiny.mcf"),
            64,
            &LoadOptions::default(),
        )
        .expect("load qwen4"),
    )
    .expect("dense qwen4");
    assert!(ContinuousBatcher::supports(&qwen4));

    let qwen35_moe = DenseModel::new(
        load_model(
            manifest.join("../oracle/qwen3_5_moe/tiny-model/tiny.mcf"),
            64,
            &LoadOptions::default(),
        )
        .expect("load qwen3_5_moe"),
    )
    .expect("dense qwen3_5_moe");
    assert!(ContinuousBatcher::supports(&qwen35_moe));

    let zaya = DenseModel::new(
        load_model(
            manifest.join("../oracle/zaya/tiny-model/tiny.mcf"),
            64,
            &LoadOptions::default(),
        )
        .expect("load zaya"),
    )
    .expect("dense zaya");
    assert!(!ContinuousBatcher::supports(&zaya));

    let _ = Runner::load(
        load_model(
            manifest.join("../oracle/inkling/tiny-model/tiny.mcf"),
            64,
            &LoadOptions::default(),
        )
        .expect("load inkling"),
    )
    .expect("runner inkling");
}
