use std::path::PathBuf;

use mantle_engine::kv::{AttnCache, KvDtype};
use mantle_engine::loader::{self, LoadOptions};
use mantle_engine::model::Mat;
use mantle_engine::runtime::{
    BlockResidualQueries, ConvKernel, DepthwiseConv, Instance, Layer, LayerControllers, LoadedVec,
    MessageGate, MessageQueries, ModelConfig, RelativeBias, Tower, Weight,
};
use mcf::DType as ModelDType;

use super::{
    BoundedGraphs, Cuda, DeviceError, DeviceKvType, DeviceModel, DeviceOptions, MoePlacement,
    TableFormat, dims_of, graphs_env_enabled, plan_all_moe_residency, planned_aux_bytes,
    planned_device_moe_footprint, planned_kv_bytes, planned_kv_footprint, planned_weight_bytes,
    planned_weight_bytes_inner, planned_weight_bytes_with, scratch_bytes, validate_supported,
};

#[test]
fn cuda_graph_env_switch_parses_disable_values() {
    assert!(graphs_env_enabled(None));
    assert!(!graphs_env_enabled(Some("0")));
    assert!(!graphs_env_enabled(Some("false")));
    assert!(!graphs_env_enabled(Some("OFF")));
    assert!(graphs_env_enabled(Some("1")));
    assert!(graphs_env_enabled(Some("true")));
    assert!(graphs_env_enabled(Some("unrecognised")));
}

fn tiny_inkling_path() -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../oracle/inkling/tiny-model/tiny.mcf")
}

fn zero_weight(name: &str, rows: usize, cols: usize) -> Weight {
    let mat = Mat::from_owned(rows, cols, ModelDType::F32, vec![0u8; rows * cols * 4])
        .expect("owned f32 mat");
    Weight::Dense {
        name: name.to_string(),
        mat,
    }
}

fn ones_vec(name: &str, len: usize) -> LoadedVec {
    LoadedVec {
        name: name.to_string(),
        dtype: ModelDType::F32,
        values: vec![1.0; len],
    }
}

fn static_conv(name: &str, channels: usize, kernel: usize) -> DepthwiseConv {
    DepthwiseConv::Static(ConvKernel {
        name: name.to_string(),
        dtype: ModelDType::F32,
        rows: channels,
        cols: kernel,
        data: vec![0.0; channels * kernel],
    })
}

fn message_gate(prefix: &str, hidden: usize, rank: usize) -> MessageGate {
    MessageGate {
        down: zero_weight(&format!("{prefix}.down"), rank, hidden * 2),
        forget: zero_weight(&format!("{prefix}.forget"), hidden, rank),
        gain: zero_weight(&format!("{prefix}.gain"), hidden, rank),
    }
}

/// Minimal dense attention instance with parameterized head geometry.
fn supported_instance_with_heads(head_count: usize, head_kv: usize, head_dim: usize) -> Instance {
    let hidden = 16;
    let ffn = 32;
    let vocab = 24;
    let max_context = 16;
    let q_dim = head_count * head_dim;
    let kv_stride = head_kv * head_dim;

    let config = ModelConfig {
        arch: "qwen3".to_string(),
        block_count: 1,
        embedding_length: hidden,
        ffn_length: ffn,
        head_count,
        head_dim,
        rotary_dim: head_dim,
        head_count_kv: vec![head_kv],
        rms_epsilon: 1e-6,
        post_norm_eps: 0.0,
        rope_freq_base: 10_000.0,
        rope_freq_base_local: 10_000.0,
        rope_scaling: None,
        context_length: max_context,
        vocab_size: vocab,
        sliding_window: 0,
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
        layer_types: vec!["full_attention".to_string()],
        attention_bias: false,
        hidden_act: "silu".to_string(),
        cache_type: KvDtype::F16,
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
    };

    let layer = Layer {
        index: 0,
        is_recurrent: false,
        single_sublayer: false,
        head_count,
        head_kv,
        head_dim,
        kv_head_dim: head_dim,
        attn_type: "full_attention".to_string(),
        attn_window: 0,
        attn_scale: 0.5,
        no_rope: false,
        fused_q_gate: false,
        value_from_key: false,
        apply_v_norm: false,
        shared_kv_source: None,
        store_full_kv: false,
        rope_inv_freq: None,
        rope_attn_scale: 1.0,
        llama4_query_scale: None,
        layer_scale: 1.0,
        layer_scalar: None,
        ffn_activation: "silu".to_string(),
        round_activations_bf16: false,
        per_layer_input: None,
        parallel_moe: None,
        residual: mantle_engine::runtime::Residual::Single {
            attn_norm: ones_vec("layers.0.attn_norm", hidden),
            ffn_norm: ones_vec("layers.0.ffn_norm", hidden),
        },
        post_attn_norm: None,
        post_ffn_norm: None,
        attn_q_norm: None,
        attn_k_norm: None,
        wq: Some(zero_weight("layers.0.wq", q_dim, hidden)),
        wk: Some(zero_weight("layers.0.wk", kv_stride, hidden)),
        wv: Some(zero_weight("layers.0.wv", kv_stride, hidden)),
        wo: Some(zero_weight("layers.0.wo", hidden, q_dim)),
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
        ffn_up: Some(zero_weight("layers.0.ffn_up", ffn, hidden)),
        ffn_gate: Some(zero_weight("layers.0.ffn_gate", ffn, hidden)),
        ffn_down: Some(zero_weight("layers.0.ffn_down", hidden, ffn)),
        attn_cache: AttnCache::new(KvDtype::F16, kv_stride, max_context),
    };

    Instance {
        config,
        embeddings: zero_weight("embed_tokens", vocab, hidden),
        head_input: mantle_engine::runtime::HeadInput::Norm(ones_vec("output_norm", hidden)),
        output: zero_weight("lm_head", vocab, hidden),
        layers: vec![layer],
        max_context,
        embedding_norm: None,
        input_affine: None,
        attention_residual_output_query: None,
        message_queries: None,
        rms_epsilon: 1e-6,
        head_dim,
        head_count,
        max_head_kv: head_kv,
        max_q_dim: q_dim,
        max_kv_stride: kv_stride,
        rope_inv_freq: vec![1.0; (head_dim / 2).max(1)],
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

/// Minimal dense attention instance that lies inside the device subset.
/// Individual tests mutate one field at a time to verify that each
/// unsupported mechanism is refused on its own.
fn minimal_supported_instance() -> Instance {
    supported_instance_with_heads(4, 2, 4)
}

fn assert_unsupported(result: Result<(), DeviceError>, label: &str) {
    match result {
        Err(DeviceError::Unsupported(_)) => {}
        Err(other) => panic!("{label}: expected DeviceError::Unsupported, got {other:?}"),
        Ok(()) => panic!("{label}: expected rejection, but validation succeeded"),
    }
}

#[test]
fn validate_supported_accepts_looped_block_residual_checkpoint() {
    let path = tiny_inkling_path();
    assert!(path.exists(), "missing test checkpoint {}", path.display());
    let opts = LoadOptions {
        build_quant_cache: false,
        cache_q8: false,
        cache_type: KvDtype::F16,
        ..LoadOptions::default()
    };
    let instance = loader::load_model(&path, 64, &opts).expect("load looped checkpoint");
    // Dense routed experts require host_routed_experts when not native NVFP4/MXFP8.
    match validate_supported(&instance, DeviceKvType::F16, MoePlacement::DeviceOnly, 3) {
        Err(DeviceError::Unsupported(message)) => {
            assert!(message.contains("mixture-of-experts"), "{message}");
        }
        Err(other) => panic!("expected DeviceError::Unsupported, got {other:?}"),
        Ok(()) => panic!("non-native MoE checkpoint must require host_routed_experts"),
    }
    validate_supported(&instance, DeviceKvType::F16, MoePlacement::HostOnly, 3)
        .expect("looped block-residual checkpoint with host_routed_experts must validate");
    validate_supported(&instance, DeviceKvType::F16, MoePlacement::Auto, 3)
        .expect("looped block-residual checkpoint with Auto placement must validate");
}

#[test]
fn device_load_runs_looped_block_residual_checkpoint() {
    let cuda = match Cuda::new() {
        Ok(cuda) => cuda,
        Err(error) if error.is_unavailable() => return,
        Err(error) => panic!("CUDA initialization failed: {error}"),
    };
    let _gpu_guard = mantle_testkit::gpu_lock();
    let path = tiny_inkling_path();
    let opts = DeviceOptions {
        max_context: 64,
        host_routed_experts: true,
        ..DeviceOptions::default()
    };
    let mut device = DeviceModel::load(cuda, &path, &opts)
        .expect("DeviceModel::load must accept looped block-residual checkpoint");
    let logits = device.forward_token(1).expect("device forward token");
    assert_eq!(logits.len(), device.vocab_size());
    assert!(logits.iter().all(|v| v.is_finite()), "non-finite logits");
}

#[test]
fn baseline_instance_and_multimodal_towers_are_accepted() {
    let mut instance = minimal_supported_instance();
    validate_supported(&instance, DeviceKvType::F16, MoePlacement::DeviceOnly, 1)
        .expect("baseline dense instance should pass");
    dims_of(&instance).expect("dims_of baseline");
    planned_weight_bytes(&instance).expect("planned_weight_bytes baseline");

    // Declared multimodal towers do not prevent text-only decoder execution.
    instance.declared_towers = vec![Tower::Vision, Tower::Audio];
    // A matching or trimmed unpadded_vocab_size and zero per-layer head_count are accepted.
    instance.config.unpadded_vocab_size = instance.config.vocab_size;
    instance.layers[0].head_count = 0;
    validate_supported(&instance, DeviceKvType::F16, MoePlacement::DeviceOnly, 1)
        .expect("text decoder with declared towers should pass");
}

#[test]
fn q8_kv_requires_32_aligned_head_dim_and_kv_stride() {
    // head_dim = 4, kv_stride = 8: valid for F16, rejected for Q8.
    let non_aligned = supported_instance_with_heads(4, 2, 4);
    validate_supported(&non_aligned, DeviceKvType::F16, MoePlacement::DeviceOnly, 1)
        .expect("F16 accepts head_dim not divisible by 32");
    assert_unsupported(
        validate_supported(&non_aligned, DeviceKvType::Q8, MoePlacement::DeviceOnly, 1),
        "Q8 rejects head_dim=4, kv_stride=8",
    );

    // head_dim = 16, head_kv = 2 -> kv_stride = 32 is divisible by 32,
    // but head_dim is not (mixed-cache kernel indexes blocks_per_head = head_dim / 32).
    let unaligned_head = supported_instance_with_heads(4, 2, 16);
    validate_supported(
        &unaligned_head,
        DeviceKvType::F16,
        MoePlacement::DeviceOnly,
        1,
    )
    .expect("F16 accepts head_dim=16, kv_stride=32");
    assert_unsupported(
        validate_supported(
            &unaligned_head,
            DeviceKvType::Q8,
            MoePlacement::DeviceOnly,
            1,
        ),
        "Q8 rejects head_dim=16 even when kv_stride=32",
    );

    // head_dim = 32, head_kv = 2 -> kv_stride = 64: valid for F16, Q8 and FP4.
    let aligned = supported_instance_with_heads(4, 2, 32);
    validate_supported(&aligned, DeviceKvType::F16, MoePlacement::DeviceOnly, 1)
        .expect("F16 accepts head_dim=32");
    validate_supported(&aligned, DeviceKvType::Q8, MoePlacement::DeviceOnly, 1)
        .expect("Q8 accepts head_dim=32");
    validate_supported(&aligned, DeviceKvType::Fp4, MoePlacement::DeviceOnly, 1)
        .expect("FP4 accepts head_dim=32");

    // Non-power-of-two head_dim (48) is rejected by FP4 even though kv_stride is a multiple of 16.
    let non_pow2 = supported_instance_with_heads(4, 2, 48);
    assert_unsupported(
        validate_supported(&non_pow2, DeviceKvType::Fp4, MoePlacement::DeviceOnly, 1),
        "FP4 rejects non-power-of-two head_dim",
    );
}

#[test]
fn planned_kv_bytes_q8_matches_formula_and_is_smaller_than_f16() {
    let instance = supported_instance_with_heads(4, 2, 64);
    let cache_len = instance.layers[0]
        .attn_cache
        .cache_len()
        .min(instance.max_context);
    let kv_stride = instance.layers[0].kv_stride();
    let f16_bytes = planned_kv_bytes(&instance, DeviceKvType::F16, instance.max_context, 1)
        .expect("planned f16 bytes");
    let q8_bytes = planned_kv_bytes(&instance, DeviceKvType::Q8, instance.max_context, 1)
        .expect("planned q8 bytes");
    let fp4_bytes = planned_kv_bytes(&instance, DeviceKvType::Fp4, instance.max_context, 1)
        .expect("planned fp4 bytes");
    let expected_f16 = cache_len * kv_stride * 2 * 2;
    let expected_q8 = cache_len * kv_stride * 2 + cache_len * (kv_stride / 32) * 4 * 2;
    let expected_fp4 = cache_len * (kv_stride / 2) * 2 + cache_len * (kv_stride / 16) * 2;
    assert_eq!(f16_bytes, expected_f16);
    assert_eq!(q8_bytes, expected_q8);
    assert_eq!(fp4_bytes, expected_fp4);
    assert_eq!(fp4_bytes * 2, q8_bytes);
    assert!(
        q8_bytes < f16_bytes,
        "Q8 KV bytes ({q8_bytes}) must be strictly smaller than F16 ({f16_bytes})"
    );
    assert!(
        fp4_bytes < q8_bytes,
        "FP4 KV bytes ({fp4_bytes}) must be strictly smaller than Q8 ({q8_bytes})"
    );

    let unaligned = supported_instance_with_heads(4, 2, 4);
    assert_unsupported(
        planned_kv_bytes(&unaligned, DeviceKvType::Q8, unaligned.max_context, 1).map(|_| ()),
        "planned_kv_bytes Q8 rejects unaligned kv_stride",
    );
    assert_unsupported(
        planned_kv_bytes(&unaligned, DeviceKvType::Fp4, unaligned.max_context, 1).map(|_| ()),
        "planned_kv_bytes FP4 rejects unaligned kv_stride",
    );
}

#[test]
fn missing_dense_ffn_weights_return_unsupported() {
    type Mutator = (&'static str, fn(&mut Layer));
    let cases: &[Mutator] = &[
        ("missing ffn_up", |l| l.ffn_up = None),
        ("missing ffn_gate", |l| l.ffn_gate = None),
        ("missing ffn_down", |l| l.ffn_down = None),
    ];
    for (label, mutate) in cases {
        let mut instance = minimal_supported_instance();
        mutate(&mut instance.layers[0]);
        assert_unsupported(
            validate_supported(&instance, DeviceKvType::F16, MoePlacement::DeviceOnly, 1),
            label,
        );
        assert_unsupported(dims_of(&instance).map(|_| ()), label);
        assert_unsupported(planned_weight_bytes(&instance).map(|_| ()), label);
    }
}

#[test]
fn unsupported_instance_and_config_fields_are_rejected() {
    type Case = (&'static str, fn(&mut Instance));
    let cases: &[Case] = &[
        (
            "attention_residual_output_query without layer block_residual",
            |i| i.attention_residual_output_query = Some(ones_vec("attn_res_out", 16)),
        ),
        ("message_queries", |i| {
            i.message_queries = Some(MessageQueries {
                values: vec![0.0; 64],
                rows: 1,
            })
        }),
        ("block_residual_layers without output query", |i| {
            i.config.block_residual_layers = 3
        }),
        ("loop_passes_max without output query", |i| {
            i.config.loop_passes_max = 2
        }),
        ("loop_layer range invalid", |i| {
            i.config.loop_layer_start = 1;
            i.config.loop_layer_end = 2;
        }),
        ("qk_l2_clip_threshold", |i| {
            i.config.qk_l2_clip_threshold = 22.0
        }),
        ("rel_l2_clip_threshold", |i| {
            i.config.rel_l2_clip_threshold = 8.0
        }),
        ("log_scaling_alpha", |i| i.config.log_scaling_alpha = 0.1),
        ("d_rel", |i| i.config.d_rel = 4),
        ("unpadded_vocab_size exceeds vocab", |i| {
            i.config.unpadded_vocab_size = i.config.vocab_size + 1
        }),
        ("non-finite attention_in_multiplier", |i| {
            i.config.attention_in_multiplier = f32::NAN
        }),
        ("non-finite ssm_out_multiplier", |i| {
            i.config.ssm_out_multiplier = f32::INFINITY
        }),
        ("config hidden_act swish", |i| {
            i.config.hidden_act = "swish".to_string()
        }),
        ("non-finite embedding_multiplier", |i| {
            i.config.embedding_multiplier = f32::NAN
        }),
    ];
    for (label, mutate) in cases {
        let mut instance = minimal_supported_instance();
        mutate(&mut instance);
        assert_unsupported(
            validate_supported(&instance, DeviceKvType::F16, MoePlacement::DeviceOnly, 1),
            label,
        );
    }
}

#[test]
fn bounded_graphs_evict_the_oldest_capture_only() {
    let mut graphs: BoundedGraphs<u32, u32> = BoundedGraphs::new(3);
    for key in 0..3 {
        graphs.insert(key, key * 10);
    }
    // Replacing a cached key keeps its place and evicts nothing.
    graphs.insert(1, 11);
    assert_eq!(graphs.execs.len(), 3);
    graphs.insert(3, 30);
    graphs.insert(4, 40);
    let mut kept: Vec<_> = graphs.execs.iter().map(|(&k, &v)| (k, v)).collect();
    kept.sort_unstable();
    assert_eq!(kept, [(2, 20), (3, 30), (4, 40)]);
    assert_eq!(graphs.order, [2, 3, 4]);
}

#[test]
fn embedding_shorter_than_the_vocab_is_refused() {
    let instance = minimal_supported_instance();
    validate_supported(&instance, DeviceKvType::F16, MoePlacement::DeviceOnly, 1)
        .expect("full-height embedding validates");
    let mut short = minimal_supported_instance();
    let (vocab, hidden) = (short.config.vocab_size, short.config.embedding_length);
    short.embeddings = zero_weight("embed_tokens", vocab - 1, hidden);
    match validate_supported(&short, DeviceKvType::F16, MoePlacement::DeviceOnly, 1) {
        Err(DeviceError::Shape { message, .. }) => {
            assert!(message.contains("rows, vocab is"), "{message}");
        }
        other => panic!("expected a shape refusal, got {other:?}"),
    }
}

#[test]
fn rounded_ffn_block_with_a_routed_ffn_is_refused() {
    let with_moe = || {
        let mut instance = minimal_supported_instance();
        let hidden = instance.config.embedding_length;
        instance.layers[0].moe = Some(synthetic_moe_layer(hidden, 8, 8, false, false));
        instance
    };
    validate_supported(&with_moe(), DeviceKvType::F16, MoePlacement::HostOnly, 1)
        .expect("a routed layer without the rounded block validates");
    let mut rounded = with_moe();
    rounded.layers[0].round_activations_bf16 = true;
    let mut scaled = with_moe();
    scaled.layers[0].layer_scale = 0.5;
    for (label, instance) in [("bf16 rounding", rounded), ("layer scale", scaled)] {
        match validate_supported(&instance, DeviceKvType::F16, MoePlacement::HostOnly, 1) {
            Err(DeviceError::Unsupported(message)) => {
                assert!(message.contains("routed FFN"), "{label}: {message}");
            }
            other => panic!("{label}: expected a refusal, got {other:?}"),
        }
    }
}

/// A rewind that needs no checkpoint must drop the checkpoints after it.
/// Otherwise, once the ring cache wraps, `rewind_to` restores ring KV saved
/// on the abandoned continuation.
#[test]
fn kv_only_rewind_drops_checkpoints_of_the_abandoned_continuation() {
    let Ok(cuda) = Cuda::new() else {
        eprintln!("skip: no CUDA device");
        return;
    };
    let _gpu_guard = mantle_testkit::gpu_lock();
    let window = 4;
    let sliding = || {
        let mut instance = minimal_supported_instance();
        let layer = &mut instance.layers[0];
        layer.attn_type = "sliding_attention".to_string();
        layer.attn_window = window;
        layer.attn_cache = AttnCache::new(KvDtype::F16, layer.kv_stride(), window);
        instance
    };
    let instance = sliding();
    let opts = DeviceOptions {
        max_context: instance.max_context,
        ..DeviceOptions::default()
    };
    let mut model = DeviceModel::from_instance(cuda, instance, &opts).expect("device model");
    assert!(model.needs_checkpoint(), "a ring cache needs checkpoints");
    let feed = |model: &mut DeviceModel, n: u32| {
        for token in 0..n {
            model.forward_token(token + 1).expect("forward");
        }
    };

    // Without the KV-only rewind, the wrapped cache restores the checkpoint.
    feed(&mut model, 3);
    model.checkpoint().expect("checkpoint");
    feed(&mut model, 3);
    assert_eq!(model.rewind_to(window), Some(3), "the check cannot tell");

    model.reset().expect("reset");
    feed(&mut model, 3);
    model.checkpoint().expect("checkpoint");
    assert_eq!(
        model.rewind_to(1),
        Some(1),
        "unwrapped rewinds need no checkpoint"
    );
    feed(&mut model, 5);
    assert_eq!(
        model.rewind_to(window),
        None,
        "the checkpoint at 3 belongs to the abandoned continuation"
    );
}

/// A verify block on a wrapped ring overwrites slots that positions still in
/// the window hold. Keeping a prefix must put those rows back, on the device,
/// so the next token reads what a plain run of the kept tokens would leave.
#[test]
fn a_kept_prefix_restores_the_ring_rows_a_block_overwrote() {
    if Cuda::new().is_err() {
        eprintln!("skip: no CUDA device");
        return;
    }
    let _gpu_guard = mantle_testkit::gpu_lock();
    let window = 8;
    // The prefix fills the ring and one slot more, so the block's five rows
    // land on slots 1..6 that positions 1..6 still occupy.
    let (prefix, block, probe) = ([3u32, 9, 4, 11, 7, 2, 13, 5, 8], [6u32, 12, 1, 10, 14], 15);
    let relative = |got: &[f32], want: &[f32]| {
        let diff = got
            .iter()
            .zip(want)
            .map(|(g, w)| (g - w).abs())
            .fold(0.0f32, f32::max);
        diff / want
            .iter()
            .map(|w| w.abs())
            .fold(0.0f32, f32::max)
            .max(1e-12)
    };
    for (kv_type, dtype) in [
        (DeviceKvType::F16, KvDtype::F16),
        (DeviceKvType::Q8, KvDtype::Q8),
    ] {
        let load = || {
            // Batched prefill needs KV rows a whole number of 32-element blocks.
            let mut instance = supported_instance_with_heads(4, 2, 32);
            let hidden = instance.config.embedding_length;
            let vocab = instance.config.vocab_size;
            instance.embeddings = det_weight("embed_tokens", vocab, hidden, 41);
            instance.output = det_weight("lm_head", vocab, hidden, 42);
            let layer = &mut instance.layers[0];
            let (q_dim, kv_stride) = (4 * layer.head_dim, layer.kv_stride());
            layer.wq = Some(det_weight("l0.wq", q_dim, hidden, 43));
            layer.wk = Some(det_weight("l0.wk", kv_stride, hidden, 44));
            layer.wv = Some(det_weight("l0.wv", kv_stride, hidden, 45));
            layer.wo = Some(det_weight("l0.wo", hidden, q_dim, 46));
            layer.attn_type = "sliding_attention".to_string();
            layer.attn_window = window;
            layer.attn_cache = AttnCache::new(dtype, layer.kv_stride(), window);
            let opts = DeviceOptions {
                max_context: instance.max_context,
                kv_type,
                ..DeviceOptions::default()
            };
            DeviceModel::from_instance(Cuda::new().expect("CUDA"), instance, &opts)
                .expect("device model")
        };
        let run = |tokens: &[u32]| {
            let mut model = load();
            let mut logits = Vec::new();
            for &token in tokens {
                logits = model.forward_token(token).expect("forward");
            }
            logits
        };
        let stale = run(&[&prefix[..], &block, &[probe]].concat());
        for keep in [0, 1, 3, block.len()] {
            let want = run(&[&prefix[..], &block[..keep], &[probe]].concat());
            let mut model = load();
            for &token in &prefix {
                model.forward_token(token).expect("forward");
            }
            model
                .forward_block(&block)
                .unwrap_or_else(|| panic!("{kv_type:?}: the block took no batched path"))
                .expect("block");
            // A fresh model saves ring rows only on the device rollback path.
            assert!(
                !model.ring_saved.is_empty(),
                "{kv_type:?}: the ring took the host snapshot"
            );
            model.commit_block(keep).expect("commit");
            let got = model.forward_token(probe).expect("probe");
            let residual = relative(&got, &want);
            let wrong = relative(&stale, &want);
            eprintln!("{kv_type:?} keep {keep}: {residual:.2e}, whole block kept {wrong:.2e}");
            assert!(residual < 5e-3, "{kv_type:?} keep {keep}: {residual:.2e}");
            if keep < block.len() {
                assert!(
                    wrong > 5e-2,
                    "{kv_type:?} keep {keep}: the check cannot tell ({wrong:.2e})"
                );
            }
        }
    }
}

/// The Gemma 4 per-layer block fields the device path now runs: a GELU
/// activation, a layer scale, BF16 activation rounding, a value stream
/// derived from the key, and the weightless V head norm.
#[test]
fn gemma_style_layer_fields_are_accepted() {
    let mut instance = minimal_supported_instance();
    let layer = &mut instance.layers[0];
    layer.ffn_activation = "gelu_pytorch_tanh".to_string();
    layer.layer_scale = 0.5;
    layer.round_activations_bf16 = true;
    layer.value_from_key = true;
    layer.apply_v_norm = true;
    layer.wv = None;
    layer.attn_q_norm = Some(ones_vec("q_norm", layer.head_dim));
    layer.attn_k_norm = Some(ones_vec("k_norm", layer.head_dim));
    instance.config.hidden_act = "gelu_pytorch_tanh".to_string();
    validate_supported(&instance, DeviceKvType::F16, MoePlacement::DeviceOnly, 1)
        .expect("gemma-style layer is supported");
}

#[test]
fn unsupported_layer_fields_are_rejected() {
    type Case = (&'static str, fn(&mut Layer));
    let cases: &[Case] = &[
        ("block_residual", |l| {
            l.block_residual = Some(BlockResidualQueries {
                attn: None,
                attn_rows: 0,
                ffn: ones_vec("block_res_ffn", 16),
            })
        }),
        ("relative_bias", |l| {
            l.relative_bias = Some(RelativeBias {
                w: zero_weight("rel_w", 16, 16),
                clip_scale: ones_vec("rel_clip", 16),
                proj: ones_vec("rel_proj", 16),
                extent: 4,
            })
        }),
        ("attn_sink", |l| {
            l.attn_sink = Some(zero_weight("attn_sink", 4, 16))
        }),
        ("q_l2_clip", |l| {
            l.q_l2_clip = Some(ones_vec("q_l2_clip", 16))
        }),
        ("key_input_norm", |l| {
            l.key_input_norm = Some(ones_vec("key_input_norm", 16))
        }),
        ("value_input_norm", |l| {
            l.value_input_norm = Some(ones_vec("value_input_norm", 16))
        }),
        ("key_conv", |l| {
            l.key_conv = Some(static_conv("k_conv", 8, 4))
        }),
        ("value_conv", |l| {
            l.value_conv = Some(static_conv("v_conv", 8, 4))
        }),
        ("post_attn_conv", |l| {
            l.post_attn_conv = Some(static_conv("post_attn_conv", 16, 4))
        }),
        ("post_ffn_conv", |l| {
            l.post_ffn_conv = Some(static_conv("post_ffn_conv", 16, 4))
        }),
        ("controllers", |l| {
            l.controllers = Some(LayerControllers {
                attn: message_gate("ctrl.attn", 16, 4),
                key: message_gate("ctrl.key", 16, 4),
                value: message_gate("ctrl.value", 16, 4),
                mlp: message_gate("ctrl.mlp", 16, 4),
            })
        }),
        ("non-finite layer_scale", |l| l.layer_scale = f32::NAN),
        ("layer ffn_activation swish", |l| {
            l.ffn_activation = "swish".to_string()
        }),
        ("shared KV source out of range", |l| {
            l.shared_kv_source = Some(3)
        }),
        ("per-layer input without a per-layer model", |l| {
            l.per_layer_input = Some(mantle_engine::runtime::PerLayerInputLayer {
                input_gate: zero_weight("ple.gate", 4, 16),
                projection: zero_weight("ple.proj", 16, 4),
                post_norm: ones_vec("ple.post", 16),
            })
        }),
        ("unsupported attn_type", |l| {
            l.attn_type = "linear_attention".to_string()
        }),
        ("zero kv cache capacity", |l| {
            l.attn_cache = AttnCache::new(KvDtype::F16, 0, 0)
        }),
    ];
    for (label, mutate) in cases {
        let mut instance = minimal_supported_instance();
        mutate(&mut instance.layers[0]);
        assert_unsupported(
            validate_supported(&instance, DeviceKvType::F16, MoePlacement::DeviceOnly, 1),
            label,
        );
    }
}

/// A raw-view and a cached-int8 `Weight` over the same payload, and the
/// cache the CPU would have built.
fn raw_and_cached_weights(
    dtype: ModelDType,
    tag: &str,
    rows: usize,
    cols: usize,
    payload: &[u8],
) -> (Weight, Weight, mantle_kernels::gemm::quant::BuiltQuantCache) {
    let tensor_name = format!("w.{tag}");
    let temp_path = std::env::temp_dir().join(format!(
        "mantle-cuda-raw-{tag}-{rows}x{cols}-{}.mcf",
        std::process::id()
    ));
    {
        let file = std::fs::OpenOptions::new()
            .create(true)
            .truncate(true)
            .read(true)
            .write(true)
            .open(&temp_path)
            .expect("create mcf");
        let mut writer = mcf::Writer::new(file).expect("writer");
        writer
            .add_flags(mcf::FLAG_TENSOR_DATA_ALIGNED64)
            .expect("add flags");
        let mut sw = writer
            .begin_section(mcf::SectionType::TENSOR_DATA, 1)
            .expect("begin tensor data");
        sw.align(64).expect("align tensor data");
        let data_off = sw.current_abs_offset().expect("offset");
        sw.write_all(payload).expect("write payload");
        sw.end().expect("end tensor data");
        let records = [mcf::TensorIndexRecord {
            name: tensor_name.clone(),
            dtype,
            shape: vec![rows as u64, cols as u64],
            shard_index: 0,
            data_off,
            data_size: payload.len() as u64,
        }];
        let index_bytes = mcf::encode_tensor_index_section(&records).expect("encode index");
        writer
            .write_section(mcf::SectionType::TENSOR_INDEX, 1, &index_bytes)
            .expect("write index");
        writer.finalise().expect("finalise mcf");
    }
    let model_file = mantle_engine::model::ModelFile::map(&temp_path).expect("map mcf");
    let raw_mat = Mat::from_model_raw(&model_file, &tensor_name).expect("from_model_raw");
    let _ = std::fs::remove_file(&temp_path);

    let built = mantle_kernels::gemm::quant::build_quant_cache(&super::QuantMat {
        rows,
        cols,
        dtype,
        raw: payload,
        cache: None,
        packed4x8: None,
    })
    .expect("build cache");
    let raw_weight = Weight::QuantRaw {
        name: tensor_name.clone(),
        mat: raw_mat.clone(),
    };
    let cached_weight = Weight::Quant {
        name: tensor_name,
        mat: raw_mat,
        cache: std::sync::Arc::new(built.clone()),
    };
    (raw_weight, cached_weight, built)
}

fn assert_raw_int8_upload_matches_cached(
    dtype: ModelDType,
    tag: &str,
    rows: usize,
    cols: usize,
    payload: Vec<u8>,
) {
    let (raw_weight, cached_weight, built) =
        raw_and_cached_weights(dtype, tag, rows, cols, &payload);

    if rows == 16 && cols == 16 {
        let mut raw_instance = minimal_supported_instance();
        raw_instance.layers[0].wq = Some(raw_weight.clone());
        let mut cached_instance = minimal_supported_instance();
        cached_instance.layers[0].wq = Some(cached_weight.clone());

        validate_supported(
            &raw_instance,
            DeviceKvType::F16,
            MoePlacement::DeviceOnly,
            1,
        )
        .expect("raw supported");
        let raw_bytes = planned_weight_bytes(&raw_instance).expect("raw bytes");
        let cached_bytes = planned_weight_bytes(&cached_instance).expect("cached bytes");
        assert_eq!(raw_bytes, cached_bytes);
    } else {
        super::require_device_weight(&raw_weight, "test").expect("raw supported");
        let (layout, bytes) =
            super::raw_quant_residency(&raw_weight, raw_weight.mat()).expect("raw residency");
        assert_eq!(
            layout,
            super::ResidentLayout::CachedInt8 {
                blocks_per_row: built.blocks_per_row
            }
        );
        assert_eq!(bytes, built.q.len() + built.scales.len() * 4);
    }

    if let Ok(cuda) = Cuda::new() {
        let mut raw_cache = super::WeightCache::new();
        let mut cached_cache = super::WeightCache::new();
        let r_raw = super::upload_weight(&cuda, &raw_weight, &mut raw_cache).expect("raw up");
        let r_cached =
            super::upload_weight(&cuda, &cached_weight, &mut cached_cache).expect("cached up");
        assert_eq!(r_raw.layout, r_cached.layout);
        let mut got_q = vec![0i8; built.q.len()];
        let mut want_q = vec![0i8; built.q.len()];
        r_raw
            .buffers
            .primary
            .download_i8(&cuda, &mut got_q)
            .expect("dl raw q");
        r_cached
            .buffers
            .primary
            .download_i8(&cuda, &mut want_q)
            .expect("dl cached q");
        assert_eq!(got_q, want_q);
        let mut got_s = vec![0.0f32; built.scales.len()];
        let mut want_s = vec![0.0f32; built.scales.len()];
        r_raw
            .buffers
            .scales
            .as_ref()
            .expect("raw scales")
            .download(&cuda, &mut got_s)
            .expect("dl raw s");
        r_cached
            .buffers
            .scales
            .as_ref()
            .expect("cached scales")
            .download(&cuda, &mut want_s)
            .expect("dl cached s");
        assert_eq!(
            got_s.iter().map(|v| v.to_bits()).collect::<Vec<_>>(),
            want_s.iter().map(|v| v.to_bits()).collect::<Vec<_>>()
        );
    }
}

#[test]
fn raw_q8_matches_cached_q8_residency_and_uploads() {
    let rows = 16;
    let cols = 16;
    let src: Vec<f32> = (0..rows * cols).map(|i| (i as f32) * 0.05 - 3.0).collect();
    let payload = mcf::encode_q_tensor(&src, rows, cols, 8).expect("encode q8");
    assert_raw_int8_upload_matches_cached(ModelDType::Q8, "q8", rows, cols, payload);
}

/// A dense BF16 or F32 table with values in `[-3, 3]`.
fn dense_embedding(dtype: ModelDType, rows: usize, cols: usize) -> Weight {
    let values: Vec<f32> = (0..rows * cols)
        .map(|i| ((i * 37 % 101) as f32 - 50.0) * 0.06)
        .collect();
    let bytes: Vec<u8> = match dtype {
        ModelDType::BF16 => values
            .iter()
            .flat_map(|v| ((v.to_bits() >> 16) as u16).to_le_bytes())
            .collect(),
        _ => values.iter().flat_map(|v| v.to_le_bytes()).collect(),
    };
    Weight::Dense {
        name: format!("embed.{dtype}"),
        mat: Mat::from_owned(rows, cols, dtype, bytes).expect("owned mat"),
    }
}

#[test]
fn device_embedding_gather_matches_host_rows() {
    let Ok(cuda) = Cuda::new() else { return };
    let (rows, cols) = (24usize, 288usize);
    let src: Vec<f32> = (0..rows * cols)
        .map(|i| ((i % 97) as f32 - 48.0) * 0.07)
        .collect();
    let mut weights = vec![
        dense_embedding(ModelDType::BF16, rows, cols),
        dense_embedding(ModelDType::F32, rows, cols),
    ];
    for (dtype, bits, tag) in [(ModelDType::K4, 4, "k4"), (ModelDType::K6, 6, "k6")] {
        let payload = mcf::encode_k_tensor(&src, rows, cols, bits).expect("encode");
        let (raw, cached, _) = raw_and_cached_weights(dtype, tag, rows, cols, &payload);
        weights.push(raw);
        weights.push(cached);
    }
    for weight in &weights {
        assert!(super::embedding_gatherable(weight), "{}", weight.name());
        let mut cache = super::WeightCache::new();
        let table = super::upload_weight(&cuda, weight, &mut cache).expect("upload");
        for (multiplier, mu_p) in [(1.0f32, 1.0f32), (12.0, 1.0), (1.0, 0.7), (3.0, 0.25)] {
            for token in [0usize, 1, 13, rows - 1] {
                let mut want = Vec::new();
                super::host_embedding_row(weight, token as u32, &mut want).expect("host row");
                for value in &mut want {
                    if multiplier != 1.0 {
                        *value *= multiplier;
                    }
                    if mu_p != 1.0 {
                        *value *= mu_p;
                    }
                }
                let mut out = cuda.alloc_f32(cols).expect("alloc");
                super::gather_embedding_row(&cuda, &table, token, &mut out, multiplier, mu_p)
                    .expect("gather");
                let mut got = vec![0.0f32; cols];
                out.download(&cuda, &mut got).expect("download");
                assert_eq!(
                    got.iter().map(|v| v.to_bits()).collect::<Vec<_>>(),
                    want.iter().map(|v| v.to_bits()).collect::<Vec<_>>(),
                    "{} token {token} x{multiplier} x{mu_p}",
                    weight.name()
                );
            }
        }
    }
}

#[test]
fn raw_k6_stays_packed_and_matches_cached_k6_outputs() {
    let Ok(cuda) = Cuda::new() else {
        return;
    };
    let blas = super::Blas::new(&cuda).expect("blas");
    for (rows, cols) in [(16, 16), (64, 256), (16, 288)] {
        let src: Vec<f32> = (0..rows * cols)
            .map(|i| ((i % 97) as f32 - 48.0) * 0.07)
            .collect();
        let payload = mcf::encode_k_tensor(&src, rows, cols, 6).expect("encode k6");
        let (raw, cached, _) = raw_and_cached_weights(ModelDType::K6, "k6", rows, cols, &payload);
        let bpr = cols.div_ceil(32);
        let sbpr = bpr.div_ceil(8);
        let expected_bytes = rows * bpr * 24 + rows * bpr + rows * sbpr * 2;
        let cached_bytes = rows * bpr * 32 + rows * bpr * 4;
        assert!(
            expected_bytes < cached_bytes,
            "raw k6 ({expected_bytes}) must use less VRAM than cached int8 ({cached_bytes})"
        );
        let (layout, planned) = super::raw_quant_residency(&raw, raw.mat()).expect("residency");
        assert_eq!(
            layout,
            super::ResidentLayout::RawK6 {
                blocks_per_row: bpr
            }
        );
        assert_eq!(planned, expected_bytes);

        let mut cache_raw = super::WeightCache::new();
        let mut cache_cached = super::WeightCache::new();
        let res_raw = super::upload_weight(&cuda, &raw, &mut cache_raw).expect("upload raw k6");
        let res_cached =
            super::upload_weight(&cuda, &cached, &mut cache_cached).expect("upload cached k6");

        let x_host: Vec<f32> = (0..cols)
            .map(|i| ((i * 19 + 7) % 41) as f32 * 0.05 - 1.0)
            .collect();
        let x_dev = cuda.alloc_from(&x_host).expect("x");
        let mut bf16 = cuda.alloc_bf16(cols).expect("bf16");
        let mut xq = cuda.alloc_i8(bpr * 32).expect("xq");
        let mut xs = cuda.alloc_f32(bpr).expect("xs");

        // Exact F32 matvec parity (bit-identical or <= 1e-5).
        let mut y_raw_exact = cuda.alloc_f32(rows).expect("y_raw_exact");
        let mut y_cached_exact = cuda.alloc_f32(rows).expect("y_cached_exact");
        res_raw
            .matvec(&cuda, &blas, &mut y_raw_exact, &x_dev, &mut bf16)
            .expect("raw k6 exact");
        res_cached
            .matvec(&cuda, &blas, &mut y_cached_exact, &x_dev, &mut bf16)
            .expect("cached k6 exact");
        let mut got_exact = vec![0.0f32; rows];
        let mut want_exact = vec![0.0f32; rows];
        y_raw_exact.download(&cuda, &mut got_exact).unwrap();
        y_cached_exact.download(&cuda, &mut want_exact).unwrap();
        let exact_err = got_exact
            .iter()
            .zip(&want_exact)
            .map(|(a, b)| (a - b).abs())
            .fold(0.0f32, f32::max);
        assert!(
            exact_err <= 1e-5,
            "k6 exact ({rows}x{cols}): max_err={exact_err:.3e}"
        );

        // Fast DP4A decode parity against cached int8 DP4A.
        let mut y_raw_fast = cuda.alloc_f32(rows).expect("y_raw_fast");
        let mut y_cached_fast = cuda.alloc_f32(rows).expect("y_cached_fast");
        super::matvec_selected(
            &cuda,
            &blas,
            super::Int8Decode::Fast,
            &res_raw,
            &mut y_raw_fast,
            &x_dev,
            &mut bf16,
            &mut xq,
            &mut xs,
        )
        .expect("raw k6 dp4a");
        super::matvec_selected(
            &cuda,
            &blas,
            super::Int8Decode::Fast,
            &res_cached,
            &mut y_cached_fast,
            &x_dev,
            &mut bf16,
            &mut xq,
            &mut xs,
        )
        .expect("cached k6 dp4a");
        let mut got_fast = vec![0.0f32; rows];
        let mut want_fast = vec![0.0f32; rows];
        y_raw_fast.download(&cuda, &mut got_fast).unwrap();
        y_cached_fast.download(&cuda, &mut want_fast).unwrap();
        let fast_err = got_fast
            .iter()
            .zip(&want_fast)
            .map(|(a, b)| (a - b).abs())
            .fold(0.0f32, f32::max);
        assert!(
            fast_err <= 1e-4,
            "k6 dp4a ({rows}x{cols}): max_err={fast_err:.3e}"
        );

        // Multi-segment DP4A decode parity (two K6 segments in one launch).
        let mut y_multi_a = cuda.alloc_f32(rows).expect("y_multi_a");
        let mut y_multi_b = cuda.alloc_f32(rows).expect("y_multi_b");
        let mut pairs = [(&res_raw, &mut y_multi_a), (&res_raw, &mut y_multi_b)];
        assert!(
            super::try_dp4a_group(
                &cuda,
                super::Int8Decode::Fast,
                &mut pairs,
                &x_dev,
                &mut xq,
                &mut xs,
                None,
            )
            .expect("k6 multi dp4a"),
            "two raw k6 matrices must fuse into one dp4a multi launch"
        );
        let mut got_multi = vec![0.0f32; rows];
        y_multi_a.download(&cuda, &mut got_multi).unwrap();
        assert_eq!(
            got_multi.iter().map(|v| v.to_bits()).collect::<Vec<_>>(),
            got_fast.iter().map(|v| v.to_bits()).collect::<Vec<_>>(),
            "k6 multi dp4a must match single dp4a"
        );

        // Batched prefill (F32 + MMA HiLo on whole-block widths).
        let batch_n = 16usize;
        let xb_host: Vec<f32> = (0..batch_n * cols)
            .map(|i| ((i * 29 + 5) % 47) as f32 * 0.04 - 0.9)
            .collect();
        let xb_dev = cuda.alloc_from(&xb_host).expect("xb");
        let (q_raw, sup_raw, sub_raw, _) = res_raw.raw_k6().expect("raw_k6");
        let (q_cac, sc_cac, _) = res_cached.cached_int8().expect("cached_int8");
        let mut yb_raw = cuda.alloc_f32(batch_n * rows).expect("yb_raw");
        let mut yb_cac = cuda.alloc_f32(batch_n * rows).expect("yb_cac");
        crate::quant_matvec_k6_batch(
            &cuda,
            q_raw,
            sup_raw,
            sub_raw,
            &xb_dev,
            &mut yb_raw,
            rows,
            batch_n,
            cols,
            bpr,
        )
        .expect("k6 batch f32");
        crate::quant_matvec_cached_batch(
            &cuda,
            q_cac,
            sc_cac,
            &xb_dev,
            &mut yb_cac,
            rows,
            batch_n,
            cols,
            bpr,
        )
        .expect("cached batch f32");
        let mut got_b = vec![0.0f32; batch_n * rows];
        let mut want_b = vec![0.0f32; batch_n * rows];
        yb_raw.download(&cuda, &mut got_b).unwrap();
        yb_cac.download(&cuda, &mut want_b).unwrap();
        let b_err = got_b
            .iter()
            .zip(&want_b)
            .map(|(a, b)| (a - b).abs())
            .fold(0.0f32, f32::max);
        assert!(
            b_err <= 1e-4,
            "k6 batch f32 ({rows}x{cols}): max_err={b_err:.3e}"
        );

        if cols == bpr * 32 && crate::quant_batch_mma_supported(&cuda) {
            let mut bxq = cuda.alloc_i8(batch_n * bpr * 32).expect("bxq");
            let mut bxsc = cuda.alloc_f32(batch_n * bpr).expect("bxsc");
            let mut bxq2 = cuda.alloc_i8(batch_n * bpr * 32).expect("bxq2");
            let mut bxsc2 = cuda.alloc_f32(batch_n * bpr).expect("bxsc2");
            crate::quant_matvec_k6_batch_mma_hilo(
                &cuda,
                q_raw,
                sup_raw,
                sub_raw,
                &xb_dev,
                &mut bxq,
                &mut bxsc,
                Some(&mut bxq2),
                Some(&mut bxsc2),
                &mut yb_raw,
                rows,
                batch_n,
                cols,
                bpr,
            )
            .expect("k6 batch mma hilo");
            crate::quant_matvec_cached_batch_mma_hilo(
                &cuda,
                q_cac,
                sc_cac,
                &xb_dev,
                &mut bxq,
                &mut bxsc,
                Some(&mut bxq2),
                Some(&mut bxsc2),
                &mut yb_cac,
                rows,
                batch_n,
                cols,
                bpr,
            )
            .expect("cached batch mma hilo");
            yb_raw.download(&cuda, &mut got_b).unwrap();
            yb_cac.download(&cuda, &mut want_b).unwrap();
            let mma_err = got_b
                .iter()
                .zip(&want_b)
                .map(|(a, b)| (a - b).abs())
                .fold(0.0f32, f32::max);
            assert!(
                mma_err <= 1e-4,
                "k6 batch mma hilo ({rows}x{cols}): max_err={mma_err:.3e}"
            );
        }
    }
}

#[test]
fn raw_table_matches_cached_residency_and_uploads() {
    // tq at 320 columns ends in a partial super-block, and its 256-column
    // groups leave the last scale covering a partial group.
    for (format, cols) in [
        (TableFormat::Nq4 { group: 32 }, 64usize),
        (TableFormat::Nq4 { group: 64 }, 128),
        (TableFormat::Nq4 { group: 128 }, 256),
        (TableFormat::Tq { group: 64 }, 64),
        (TableFormat::Tq { group: 128 }, 256),
        (TableFormat::Tq { group: 256 }, 320),
    ] {
        let rows = 16;
        let src: Vec<f32> = (0..rows * cols)
            .map(|i| ((i % 89) as f32 - 44.0) * 0.05)
            .collect();
        let group = format.group() as u32;
        let (dtype, payload) = match format {
            TableFormat::Nq4 { .. } => {
                mcf::encode_nq_tensor(&src, rows, cols, group).expect("encode nq4")
            }
            TableFormat::Tq { .. } => {
                mcf::encode_tq_tensor(&src, rows, cols, group).expect("encode tq")
            }
            TableFormat::Tc { bits, .. } => {
                mcf::encode_tc_tensor(&src, rows, cols, u32::from(bits), group).expect("encode tc")
            }
            TableFormat::Q8 => (
                ModelDType::Q8,
                mcf::encode_q_tensor(&src, rows, cols, 8).expect("encode q8"),
            ),
        };
        let (raw_weight, cached_weight, built) =
            raw_and_cached_weights(dtype, &format!("{format:?}"), rows, cols, &payload);

        // Packed on the device: half a byte (nq4) or 52/256 of a byte
        // (tq, padded to whole 256-column super-blocks) per weight plus
        // the group scales, under the 1.125 bytes of the int8 expansion.
        super::require_device_weight(&raw_weight, "test").expect("raw supported");
        let (layout, bytes) =
            super::raw_quant_residency(&raw_weight, raw_weight.mat()).expect("raw residency");
        let blocks_per_row = cols.div_ceil(32);
        assert_eq!(
            layout,
            super::ResidentLayout::RawTable {
                blocks_per_row,
                format
            }
        );
        let row_bytes = match format {
            TableFormat::Nq4 { .. } => blocks_per_row * 16,
            TableFormat::Tq { .. } => cols.div_ceil(256) * 52,
            TableFormat::Tc { bits, .. } => {
                cols.div_ceil(64) * mcf::tc_block_bytes(u32::from(bits))
            }
            TableFormat::Q8 => blocks_per_row * 32,
        };
        assert_eq!(
            bytes,
            rows * row_bytes + rows * cols.div_ceil(format.group()) * 2
        );
        assert!(bytes < built.q.len() + built.scales.len() * 4);

        if let Ok(cuda) = Cuda::new() {
            let mut cache = super::WeightCache::new();
            let r_raw = super::upload_weight(&cuda, &raw_weight, &mut cache).expect("raw up");
            assert_eq!(r_raw.layout, layout);
            assert_eq!(
                r_raw.buffers.primary.byte_len()
                    + r_raw.buffers.scales.as_ref().expect("scales").byte_len(),
                bytes
            );
            let mut cached_cache = super::WeightCache::new();
            let r_cached =
                super::upload_weight(&cuda, &cached_weight, &mut cached_cache).expect("cached up");

            // The packed matrix and its int8 expansion give the same
            // decode output through the selected-kernel entry point.
            let x: Vec<f32> = (0..cols).map(|i| ((i % 23) as f32 - 11.0) * 0.1).collect();
            let d_x = cuda.alloc_from(&x).expect("x");
            let run = |weight: &super::Resident| {
                let mut out = cuda.alloc_f32(rows).expect("out");
                let mut bf16 = cuda.alloc_typed(crate::DType::BF16, cols).expect("bf16");
                let mut xq = cuda.alloc_i8(blocks_per_row * 32).expect("xq");
                let mut xs = cuda.alloc_f32(blocks_per_row).expect("xs");
                super::matvec_selected(
                    &cuda,
                    &crate::Blas::new(&cuda).expect("blas"),
                    crate::Int8Decode::Fast,
                    weight,
                    &mut out,
                    &d_x,
                    &mut bf16,
                    &mut xq,
                    &mut xs,
                )
                .expect("matvec");
                let mut host = vec![0.0f32; rows];
                out.download(&cuda, &mut host).expect("download");
                host
            };
            let got = run(&r_raw);
            let want = run(&r_cached);
            assert_eq!(
                got.iter().map(|v| v.to_bits()).collect::<Vec<_>>(),
                want.iter().map(|v| v.to_bits()).collect::<Vec<_>>()
            );

            // Exact decode, which a one-token prefill also takes, is the
            // cached exact kernel's fold over packed weights: bit-equal.
            // A deliberately wrong output shows what the gate can see.
            let exact = |weight: &super::Resident| {
                let mut out = cuda.alloc_f32(rows).expect("out");
                let mut bf16 = cuda.alloc_typed(crate::DType::BF16, cols).expect("bf16");
                weight
                    .matvec(
                        &cuda,
                        &crate::Blas::new(&cuda).expect("blas"),
                        &mut out,
                        &d_x,
                        &mut bf16,
                    )
                    .expect("exact matvec");
                let mut host = vec![0.0f32; rows];
                out.download(&cuda, &mut host).expect("download");
                host
            };
            let exact_got = exact(&r_raw);
            let exact_want = exact(&r_cached);
            let residual = exact_got
                .iter()
                .zip(&exact_want)
                .fold(0.0f32, |m, (a, b)| m.max((a - b).abs()));
            let wrong = exact_got
                .iter()
                .zip(&exact_want)
                .fold(0.0f32, |m, (a, b)| m.max((a - (b * 0.9 + 0.1)).abs()));
            println!("{format:?} exact: residual {residual:.3e}, wrong-input error {wrong:.3e}");
            assert_eq!(residual, 0.0);
            assert!(wrong > 1e-3);
        }
    }
}

fn det_values(len: usize, seed: u32) -> Vec<f32> {
    let mut x = seed | 1;
    (0..len)
        .map(|_| {
            x ^= x << 13;
            x ^= x >> 17;
            x ^= x << 5;
            ((x % 2001) as f32 - 1000.0) * 1e-3
        })
        .collect()
}

fn det_weight(name: &str, rows: usize, cols: usize, seed: u32) -> Weight {
    let values = det_values(rows * cols, seed);
    let mut bytes = Vec::with_capacity(values.len() * 4);
    for v in values {
        bytes.extend_from_slice(&v.to_le_bytes());
    }
    let mat = Mat::from_owned(rows, cols, ModelDType::F32, bytes).expect("owned f32 mat");
    Weight::Dense {
        name: name.to_string(),
        mat,
    }
}

#[test]
fn deltanet_and_fused_q_gate_device_matches_cpu_decode_prefill_and_reset() {
    let build_inst = || {
        let mut inst = supported_instance_with_heads(4, 2, 16);
        let hidden = inst.config.embedding_length;
        let vocab = inst.config.vocab_size;
        let head_dim = inst.layers[0].head_dim;
        let q_dim = inst.head_count * head_dim;
        let kv_stride = inst.layers[0].head_kv * head_dim;
        let ffn = inst.layers[0].ffn_up.as_ref().expect("ffn_up").rows();

        // Layer 1 (Attention with fused_q_gate), reuses the minimal layer shell.
        let mut attn_layer = inst.layers.pop().expect("layer 0");
        attn_layer.index = 1;
        attn_layer.fused_q_gate = true;
        attn_layer.wq = Some(det_weight("l1.wq", 2 * q_dim, hidden, 11));
        attn_layer.wk = Some(det_weight("l1.wk", kv_stride, hidden, 12));
        attn_layer.wv = Some(det_weight("l1.wv", kv_stride, hidden, 13));
        attn_layer.wo = Some(det_weight("l1.wo", hidden, q_dim, 14));
        attn_layer.ffn_up = Some(det_weight("l1.up", ffn, hidden, 15));
        attn_layer.ffn_gate = Some(det_weight("l1.gate", ffn, hidden, 16));
        attn_layer.ffn_down = Some(det_weight("l1.down", hidden, ffn, 17));

        // Layer 0 (DeltaNet recurrent with group_size = 2).
        let key_heads = 2;
        let value_heads = 4;
        let head_key_dim = 4;
        let head_value_dim = 4;
        let key_dim = key_heads * head_key_dim;
        let value_dim = value_heads * head_value_dim;
        let conv_dim = 2 * key_dim + value_dim;
        let klen = 3;
        let mut dn_layer = supported_instance_with_heads(4, 2, 16)
            .layers
            .pop()
            .expect("layer 0");
        dn_layer.is_recurrent = true;
        dn_layer.head_kv = 0;
        dn_layer.wq = None;
        dn_layer.wk = None;
        dn_layer.wv = None;
        dn_layer.wo = None;
        dn_layer.ffn_up = Some(det_weight("l0.up", ffn, hidden, 21));
        dn_layer.ffn_gate = Some(det_weight("l0.gate", ffn, hidden, 22));
        dn_layer.ffn_down = Some(det_weight("l0.down", hidden, ffn, 23));
        dn_layer.delta_net = Some(super::DeltaNetLayer {
            qkv_proj: det_weight("l0.qkv", conv_dim, hidden, 31),
            a_proj: det_weight("l0.a", value_heads, hidden, 32),
            b_proj: det_weight("l0.b", value_heads, hidden, 33),
            z_proj: det_weight("l0.z", value_dim, hidden, 34),
            out_proj: det_weight("l0.out", hidden, value_dim, 35),
            conv: ConvKernel {
                name: "l0.conv".to_string(),
                dtype: ModelDType::F32,
                rows: conv_dim,
                cols: klen,
                data: det_values(conv_dim * klen, 36),
            },
            norm: LoadedVec {
                name: "l0.norm".to_string(),
                dtype: ModelDType::F32,
                values: vec![1.0; head_value_dim],
            },
            a_log: LoadedVec {
                name: "l0.a_log".to_string(),
                dtype: ModelDType::F32,
                values: det_values(value_heads, 37),
            },
            dt_bias: LoadedVec {
                name: "l0.dt_bias".to_string(),
                dtype: ModelDType::F32,
                values: det_values(value_heads, 38),
            },
            num_key_heads: key_heads,
            num_value_heads: value_heads,
            head_key_dim,
            head_value_dim,
            key_dim,
            value_dim,
            conv_state: vec![0.0; (klen - 1) * conv_dim],
            recurrent_state: vec![0.0; value_heads * head_key_dim * head_value_dim],
            output_gate: mantle_engine::runtime::GateActivation::Silu,
        });

        inst.embeddings = det_weight("embed", vocab, hidden, 41);
        inst.output = det_weight("lm_head", vocab, hidden, 42);
        inst.layers = vec![dn_layer, attn_layer];
        inst
    };

    let inst = build_inst();
    let hidden = inst.config.embedding_length;
    let q_dim = inst.head_count * inst.layers[1].head_dim;

    // Negative validation check: colliding fused_q_gate + standalone attn_gate.
    let mut bad_colliding = build_inst();
    bad_colliding.layers[1].attn_gate = Some(zero_weight("bad.gate", q_dim, hidden));
    assert_unsupported(
        validate_supported(
            &bad_colliding,
            DeviceKvType::F16,
            MoePlacement::DeviceOnly,
            1,
        ),
        "fused_q_gate + attn_gate",
    );

    // Negative validation check: bad DeltaNet conv channels.
    let mut bad_dn = build_inst();
    bad_dn.layers[0].delta_net.as_mut().unwrap().conv.rows += 1;
    assert_unsupported(
        validate_supported(&bad_dn, DeviceKvType::F16, MoePlacement::DeviceOnly, 1),
        "bad deltanet conv",
    );

    validate_supported(&inst, DeviceKvType::F16, MoePlacement::DeviceOnly, 1)
        .expect("hybrid deltanet+fused_q_gate supported");

    let Ok(cuda) = Cuda::new() else {
        return;
    };
    let opts = DeviceOptions {
        max_context: inst.max_context,
        ..DeviceOptions::default()
    };
    let mut device = DeviceModel::from_instance(cuda, inst, &opts).expect("device model");
    let mut cpu = mantle_engine::forward::Model::new(build_inst()).expect("cpu model");

    let prompt = [1u32, 5, 9, 13];
    let mut dev_last = Vec::new();
    for &tok in &prompt {
        let cpu_last = cpu.forward_token(tok as i32).expect("cpu token");
        dev_last = device.forward_token(tok).expect("dev token");
        let max_abs = cpu_last
            .iter()
            .zip(dev_last.iter())
            .map(|(a, b)| (a - b).abs())
            .fold(0.0f32, f32::max);
        let scale = cpu_last
            .iter()
            .fold(0.0f32, |m, v| m.max(v.abs()))
            .max(1e-30);
        let rel = max_abs / scale;
        assert!(
            rel < 1e-2,
            "decode rel diff {rel} (abs {max_abs}) exceeds 1e-2"
        );
    }

    // Batched prefill (chunked to 2 rows) after reset must agree with decode
    // and re-running after a second reset must be bit-exact.
    device.reset().expect("reset");
    device.cap_prefill_batch_rows(2);
    let prefill1 = device.prefill(&prompt).expect("prefill1");
    assert!(device.last_prefill().batched);
    assert_eq!(device.last_prefill().chunks, 2);
    let prefill_diff = dev_last
        .iter()
        .zip(prefill1.iter())
        .map(|(a, b)| (a - b).abs())
        .fold(0.0f32, f32::max);
    assert!(
        prefill_diff < 1e-5,
        "prefill diff {prefill_diff} exceeds 1e-5"
    );

    device.reset().expect("reset 2");
    let prefill2 = device.prefill(&prompt).expect("prefill2");
    assert_eq!(
        prefill1.iter().map(|v| v.to_bits()).collect::<Vec<_>>(),
        prefill2.iter().map(|v| v.to_bits()).collect::<Vec<_>>(),
    );
}

#[test]
fn deltanet_tc3_batched_prefill_matches_cpu() {
    let Ok(cuda) = Cuda::new() else {
        return;
    };
    let build_inst = || {
        let mut inst = supported_instance_with_heads(4, 2, 16);
        let hidden = inst.config.embedding_length;
        let vocab = inst.config.vocab_size;
        let ffn = inst.layers[0].ffn_up.as_ref().expect("ffn_up").rows();

        // head_value_dim = 32 and value_dim = 64 satisfy both the fused
        // rmsnorm_gated_heads_quant_opt predicate (head_value_dim % 32 == 0)
        // and block-64 RHT for tc3-64 out_proj.
        let key_heads = 2;
        let value_heads = 2;
        let head_key_dim = 32;
        let head_value_dim = 32;
        let key_dim = key_heads * head_key_dim;
        let value_dim = value_heads * head_value_dim;
        let conv_dim = 2 * key_dim + value_dim;
        let klen = 3;

        let out_src = det_values(hidden * value_dim, 35);
        let (tc_dt, tc_raw) =
            mcf::encode_tc_tensor(&out_src, hidden, value_dim, 3, 64).expect("encode tc3-64");
        let out_proj = Weight::QuantRaw {
            name: "l0.out".to_string(),
            mat: Mat::from_owned_raw(hidden, value_dim, tc_dt, tc_raw).expect("tc3 mat"),
        };

        let mut attn_layer = inst.layers.pop().expect("layer 0");
        attn_layer.index = 1;
        let mut dn_layer = supported_instance_with_heads(4, 2, 16)
            .layers
            .pop()
            .expect("layer 0");
        dn_layer.is_recurrent = true;
        dn_layer.head_kv = 0;
        dn_layer.wq = None;
        dn_layer.wk = None;
        dn_layer.wv = None;
        dn_layer.wo = None;
        dn_layer.ffn_up = Some(det_weight("l0.up", ffn, hidden, 21));
        dn_layer.ffn_gate = Some(det_weight("l0.gate", ffn, hidden, 22));
        dn_layer.ffn_down = Some(det_weight("l0.down", hidden, ffn, 23));
        dn_layer.delta_net = Some(super::DeltaNetLayer {
            qkv_proj: det_weight("l0.qkv", conv_dim, hidden, 31),
            a_proj: det_weight("l0.a", value_heads, hidden, 32),
            b_proj: det_weight("l0.b", value_heads, hidden, 33),
            z_proj: det_weight("l0.z", value_dim, hidden, 34),
            out_proj,
            conv: ConvKernel {
                name: "l0.conv".to_string(),
                dtype: ModelDType::F32,
                rows: conv_dim,
                cols: klen,
                data: det_values(conv_dim * klen, 36),
            },
            norm: LoadedVec {
                name: "l0.norm".to_string(),
                dtype: ModelDType::F32,
                values: vec![1.0; head_value_dim],
            },
            a_log: LoadedVec {
                name: "l0.a_log".to_string(),
                dtype: ModelDType::F32,
                values: det_values(value_heads, 37),
            },
            dt_bias: LoadedVec {
                name: "l0.dt_bias".to_string(),
                dtype: ModelDType::F32,
                values: det_values(value_heads, 38),
            },
            num_key_heads: key_heads,
            num_value_heads: value_heads,
            head_key_dim,
            head_value_dim,
            key_dim,
            value_dim,
            conv_state: vec![0.0; (klen - 1) * conv_dim],
            recurrent_state: vec![0.0; value_heads * head_key_dim * head_value_dim],
            output_gate: mantle_engine::runtime::GateActivation::Silu,
        });

        inst.embeddings = det_weight("embed", vocab, hidden, 41);
        inst.output = det_weight("lm_head", vocab, hidden, 42);
        inst.layers = vec![dn_layer, attn_layer];
        inst
    };

    let inst = build_inst();
    let opts = DeviceOptions {
        max_context: inst.max_context,
        ..DeviceOptions::default()
    };
    let mut device = DeviceModel::from_instance(cuda, inst, &opts).expect("device model");
    let mut cpu = mantle_engine::forward::Model::new(build_inst()).expect("cpu model");

    // 16 tokens exceed QUANT_MMA_MIN_ROWS so batched prefill exercises the
    // single-term MMA gate (`can_reuse_single_term`) on `dn.out_proj`.
    let prompt: Vec<u32> = (0..16).map(|i| (i * 3 + 1) % 24).collect();
    let mut cpu_last = Vec::new();
    for &tok in &prompt {
        cpu_last = cpu.forward_token(tok as i32).expect("cpu token");
    }

    let dev_prefill = device.prefill(&prompt).expect("dev prefill");
    assert!(device.last_prefill().batched);
    let max_abs = cpu_last
        .iter()
        .zip(dev_prefill.iter())
        .map(|(a, b)| (a - b).abs())
        .fold(0.0f32, f32::max);
    let scale = cpu_last
        .iter()
        .fold(0.0f32, |m, v| m.max(v.abs()))
        .max(1e-30);
    let rel = max_abs / scale;
    assert!(
        rel < 2e-2,
        "tc3-64 deltanet batched prefill rel diff {rel} (abs {max_abs}) exceeds 2e-2"
    );
}

fn encode_stacked_moe_nq4(moe: &mut mantle_engine::runtime::MoELayer, hidden: usize, width: usize) {
    let mantle_engine::runtime::MoEExperts::Stacked(stacked) = &mut moe.experts else {
        panic!("expected stacked MoE experts");
    };
    let experts = stacked.experts;
    stacked.intermediate = width;
    let (gu_dt, gu_raw) = mcf::encode_nq_tensor(
        &vec![0.1f32; experts * 2 * width * hidden],
        experts * 2 * width,
        hidden,
        32,
    )
    .expect("encode gu");
    let (dn_dt, dn_raw) = mcf::encode_nq_tensor(
        &vec![0.1f32; experts * hidden * width],
        experts * hidden,
        width,
        32,
    )
    .expect("encode dn");
    stacked.gate_up = mantle_engine::runtime::StackedMat::Quant(
        Mat::from_owned_raw(experts * 2 * width, hidden, gu_dt, gu_raw).expect("gu"),
    );
    stacked.down = mantle_engine::runtime::StackedMat::Quant(
        Mat::from_owned_raw(experts * hidden, width, dn_dt, dn_raw).expect("dn"),
    );
}

fn load_tiny_inkling_nq4(max_context: usize) -> Instance {
    let path = tiny_inkling_path();
    let opts = LoadOptions {
        build_quant_cache: false,
        cache_q8: false,
        cache_type: KvDtype::F16,
        ..LoadOptions::default()
    };
    let mut instance = loader::load_model(&path, max_context, &opts).expect("load tiny inkling");
    let hidden = instance.config.embedding_length;
    for layer in &mut instance.layers {
        if let Some(moe) = &mut layer.moe {
            let width = match &moe.experts {
                mantle_engine::runtime::MoEExperts::Stacked(stacked) => stacked.intermediate,
                _ => panic!("expected stacked MoE experts"),
            };
            encode_stacked_moe_nq4(moe, hidden, width);
        }
    }
    instance
}

fn base_moe_plan_bytes(instance: &Instance, loop_passes: usize) -> (usize, usize) {
    let all_host = vec![false; instance.layers.len()];
    let base_w = planned_weight_bytes_with(instance, false, &all_host, &all_host).expect("base w");
    let (base_aux, _) =
        planned_aux_bytes(instance, &all_host, &all_host, loop_passes).expect("base aux");
    let scratch = scratch_bytes(&dims_of(instance).expect("dims")).expect("scratch")
        + super::looped::LoopedScratch::planned_bytes(instance);
    (base_w + base_aux + scratch, scratch)
}

#[test]
fn auto_placement_prioritizes_looped_layers_under_budget() {
    let instance = load_tiny_inkling_nq4(64);
    let hidden = instance.config.embedding_length;
    let loop_passes = 3usize;
    let loop_start = instance.config.loop_layer_start;
    let loop_end = instance.config.loop_layer_end;
    assert!(loop_start > 0 && loop_end > loop_start + 1);

    let (base, scratch) = base_moe_plan_bytes(&instance, loop_passes);
    let kv = planned_kv_bytes(&instance, DeviceKvType::F16, 64, loop_passes).expect("kv");
    let moe0 =
        planned_device_moe_footprint(instance.layers[loop_start].moe.as_ref().unwrap(), hidden)
            .expect("moe0");
    let moe1 = planned_device_moe_footprint(
        instance.layers[loop_start + 1].moe.as_ref().unwrap(),
        hidden,
    )
    .expect("moe1");
    let budget = base + kv + moe0 + moe1;

    let placed = plan_all_moe_residency(
        &instance,
        MoePlacement::Auto,
        DeviceKvType::F16,
        loop_passes,
        budget,
        scratch,
        false,
        true,
        64,
        64,
    )
    .expect("plan placement")
    .0;
    assert!(placed[loop_start], "first looped layer must go on device");
    assert!(
        placed[loop_start + 1],
        "second looped layer must go on device"
    );
    for (idx, &on_dev) in placed.iter().enumerate() {
        if idx != loop_start && idx != loop_start + 1 {
            assert!(!on_dev, "layer {idx} should stay on host");
        }
    }
}

#[test]
fn auto_placement_ranks_by_heat_density() {
    let mut instance = load_tiny_inkling_nq4(64);
    let hidden = instance.config.embedding_length;
    let loop_passes = 3usize;
    let loop_start = instance.config.loop_layer_start;
    let loop_end = instance.config.loop_layer_end;
    let compact_idx = loop_end + 1;
    assert!(loop_start > 0 && compact_idx < instance.layers.len());

    // Looped layers (3x visits) at medium width, one late non-looped layer (1x)
    // at compact width, and all other non-looped layers (including index 0) at
    // wide width so 3x looped > 1x compact > 1x wide in visits/byte.
    for (idx, layer) in instance.layers.iter_mut().enumerate() {
        let moe = layer.moe.as_mut().expect("moe layer");
        let width = if idx >= loop_start && idx < loop_end {
            32
        } else if idx == compact_idx {
            16
        } else {
            48
        };
        encode_stacked_moe_nq4(moe, hidden, width);
    }

    let fp_wide = planned_device_moe_footprint(instance.layers[0].moe.as_ref().unwrap(), hidden)
        .expect("wide fp");
    let fp_looped =
        planned_device_moe_footprint(instance.layers[loop_start].moe.as_ref().unwrap(), hidden)
            .expect("looped fp");
    let fp_compact =
        planned_device_moe_footprint(instance.layers[compact_idx].moe.as_ref().unwrap(), hidden)
            .expect("compact fp");
    assert!(
        fp_looped > fp_compact && (loop_passes * fp_compact) > fp_looped,
        "3x looped ({fp_looped}) must be larger than 1x compact ({fp_compact}) yet higher heat density"
    );
    assert!(
        fp_compact > 0 && fp_wide > fp_compact,
        "1x wide ({fp_wide}) must be larger than 1x compact ({fp_compact})"
    );

    let (base, scratch) = base_moe_plan_bytes(&instance, loop_passes);
    let kv = planned_kv_bytes(&instance, DeviceKvType::F16, 64, loop_passes).expect("kv");

    // Case 1: budget fits either one 3x looped layer or the 1x compact layer, not both.
    // Heat density must pick the 3x looped layer even though it is larger.
    let one_looped = plan_all_moe_residency(
        &instance,
        MoePlacement::Auto,
        DeviceKvType::F16,
        loop_passes,
        base + kv + fp_looped,
        scratch,
        false,
        true,
        64,
        64,
    )
    .expect("plan one looped")
    .0;
    assert!(
        one_looped[loop_start],
        "3x looped layer must outrank 1x compact layer"
    );
    assert!(
        !one_looped[compact_idx],
        "compact layer must not displace 3x looped layer"
    );

    // Case 2: budget fits all 6 looped layers plus one wide layer (enough for either
    // wide layer 0 or compact layer `compact_idx`, but not both). Heat density must
    // pick compact `compact_idx` ahead of lower-index wide layer 0.
    let all_looped_fp: usize = (loop_start..loop_end)
        .map(|i| {
            planned_device_moe_footprint(instance.layers[i].moe.as_ref().unwrap(), hidden)
                .expect("looped fp")
        })
        .sum();
    let with_compact = plan_all_moe_residency(
        &instance,
        MoePlacement::Auto,
        DeviceKvType::F16,
        loop_passes,
        base + kv + all_looped_fp + fp_wide,
        scratch,
        false,
        true,
        64,
        64,
    )
    .expect("plan with compact")
    .0;
    for (idx, &on_dev) in with_compact
        .iter()
        .enumerate()
        .take(loop_end)
        .skip(loop_start)
    {
        assert!(on_dev, "looped layer {idx} must be on device");
    }
    assert!(
        with_compact[compact_idx],
        "1x compact layer {compact_idx} must beat lower-index 1x wide layer 0"
    );
    assert!(
        !with_compact[0],
        "1x wide layer 0 must stay on host after compact layer takes the slot"
    );
}

#[test]
fn auto_placement_reserves_working_context_when_fitting() {
    let mut instance = load_tiny_inkling_nq4(64);
    let hidden = instance.config.embedding_length;
    let loop_passes = 3usize;
    let loop_start = instance.config.loop_layer_start;

    // Widen KV head_dim so the 2 MiB allocator granule distinguishes 256,
    // 16_384, 32_768, and 524_288 token contexts.
    for layer in &mut instance.layers {
        layer.head_dim = 128;
    }

    let floor = 256usize;
    let working = super::AUTO_MOE_FIT_CONTEXT_RESERVE;
    let requested = 524_288usize;
    let kv_floor =
        planned_kv_footprint(&instance, DeviceKvType::F16, floor, loop_passes).expect("floor");
    let kv_working =
        planned_kv_footprint(&instance, DeviceKvType::F16, working, loop_passes).expect("working");
    let kv_requested = planned_kv_footprint(&instance, DeviceKvType::F16, requested, loop_passes)
        .expect("requested");
    assert!(
        kv_floor < kv_working && kv_working < kv_requested,
        "expected kv_floor ({kv_floor}) < kv_working ({kv_working}) < kv_requested ({kv_requested})"
    );

    let (base, scratch) = base_moe_plan_bytes(&instance, loop_passes);
    let moe0 =
        planned_device_moe_footprint(instance.layers[loop_start].moe.as_ref().unwrap(), hidden)
            .expect("moe0");
    assert!(
        kv_working - kv_floor > moe0,
        "working-context KV delta must exceed one MoE layer"
    );

    let overhead = super::FIT_HEADROOM + super::AUTO_MOE_DRIVER_OVERHEAD;

    // Budget that only covers floor KV + 1 MoE must place 0 MoE layers when
    // fitting against real VRAM, protecting the 16k working context.
    let starved = plan_all_moe_residency(
        &instance,
        MoePlacement::Auto,
        DeviceKvType::F16,
        loop_passes,
        base + overhead + kv_floor + moe0,
        scratch,
        true,
        false,
        floor,
        requested,
    )
    .expect("plan starved")
    .0;
    assert!(
        starved.iter().all(|&on_dev| !on_dev),
        "must not starve working-context KV reserve down to 256 tokens"
    );

    // Budget covering working (16k) KV + 1 MoE places the hottest layer without
    // reserving the full 512k requested context.
    let fitted = plan_all_moe_residency(
        &instance,
        MoePlacement::Auto,
        DeviceKvType::F16,
        loop_passes,
        base + overhead + kv_working + moe0,
        scratch,
        true,
        false,
        floor,
        requested,
    )
    .expect("plan fitted")
    .0;
    assert_eq!(fitted.iter().filter(|&&on_dev| on_dev).count(), 1);
    assert!(fitted[loop_start]);

    // A floor larger than the 16k default must still be honoured via `.max(floor_context)`.
    let higher_floor = 32_768usize;
    let kv_higher = planned_kv_footprint(&instance, DeviceKvType::F16, higher_floor, loop_passes)
        .expect("higher floor");
    assert!(kv_higher > kv_working);
    let respects_floor = plan_all_moe_residency(
        &instance,
        MoePlacement::Auto,
        DeviceKvType::F16,
        loop_passes,
        base + overhead + kv_working + moe0,
        scratch,
        true,
        false,
        higher_floor,
        requested,
    )
    .expect("plan higher floor")
    .0;
    assert!(
        respects_floor.iter().all(|&on_dev| !on_dev),
        "floor above 16k must still be reserved"
    );

    // Explicit custom_budget keeps exact floor_context reserve.
    let kv_floor_exact =
        planned_kv_bytes(&instance, DeviceKvType::F16, floor, loop_passes).expect("exact");
    let explicit = plan_all_moe_residency(
        &instance,
        MoePlacement::Auto,
        DeviceKvType::F16,
        loop_passes,
        base + super::FIT_HEADROOM + kv_floor_exact + moe0,
        scratch,
        true,
        true,
        floor,
        requested,
    )
    .expect("plan explicit budget")
    .0;
    assert_eq!(explicit.iter().filter(|&&on_dev| on_dev).count(), 1);
    assert!(explicit[loop_start]);
}

#[test]
fn weight_seen_footprint_rounds_large_buffers_to_alloc_granule() {
    let mut seen = super::WeightSeen::new();
    let large = super::ALLOC_GRANULE + 4096;
    let small = 16 * 1024;
    let aux = 1024;
    seen.insert((1, large, 0), [large, small, 0]);
    let total = large + small + aux;
    let footprint = super::weight_seen_footprint(&seen, total);
    assert_eq!(
        footprint,
        (2 * super::ALLOC_GRANULE) + small + aux,
        "buffers >= ALLOC_GRANULE must round up individually while sub-granule buffers and aux stay exact"
    );
}

#[test]
fn planned_weight_footprint_counts_trunk_granule_rounding() {
    // 1024 x 640 F32 = 2.5 MiB -> cudaMalloc rounds to 4 MiB (+1.5 MiB).
    let mut instance = supported_instance_with_heads(2, 2, 32);
    instance.output = seeded_f32_weight("output", 1024, 640, 7, 0.1);
    let no_moe = vec![false; instance.layers.len()];
    let exact = planned_weight_bytes_with(&instance, false, &no_moe, &no_moe).expect("exact");
    let footprint = super::planned_weight_footprint_with(&instance, false, &no_moe, &no_moe)
        .expect("footprint");
    assert_eq!(
        footprint - exact,
        (4 << 20) - (1024 * 640 * 4),
        "footprint must include 2 MiB granule rounding of the trunk output weight"
    );
}

#[test]
fn insufficient_vram_display_shows_overhead_when_present() {
    let with_overhead = DeviceError::InsufficientVram {
        needed: 2 << 30,
        free: 1 << 30,
        weights: 1 << 30,
        kv: 512 << 20,
        scratch: 256 << 20,
        context: 4096,
    };
    let rendered = with_overhead.to_string();
    assert!(
        rendered.contains("@ 4096 ctx, overhead "),
        "expected floor context and overhead in message: {rendered}"
    );

    let no_overhead = DeviceError::InsufficientVram {
        needed: 1536 << 20,
        free: 1 << 30,
        weights: 1 << 30,
        kv: 512 << 20,
        scratch: 0,
        context: 2048,
    };
    let rendered_no_overhead = no_overhead.to_string();
    assert!(
        !rendered_no_overhead.contains("overhead"),
        "zero overhead should be omitted: {rendered_no_overhead}"
    );
}

#[test]
fn prefill_splices_rows_across_chunks_and_on_single_token_fallback() {
    use mantle_engine::generate::Model;
    let _guard = mantle_testkit::gpu_lock();
    let cuda = match Cuda::new() {
        Ok(cuda) => cuda,
        Err(e) if e.is_unavailable() => {
            mantle_testkit::skip!("no CUDA device: {e}");
            return;
        }
        Err(e) => panic!("{e}"),
    };
    let mut instance = supported_instance_with_heads(2, 2, 32);
    let width = instance.embeddings.cols();
    let vocab = instance.embeddings.rows();
    instance.embeddings = seeded_f32_weight("embed", vocab, width, 17, 0.5);
    instance.output = seeded_f32_weight("output", vocab, width, 31, 0.25);
    let mut row = Vec::new();
    super::host_embedding_row(&instance.embeddings, 3, &mut row).unwrap();
    let mut model = DeviceModel::from_instance(cuda, instance, &DeviceOptions::default()).unwrap();
    assert!(model.prefill_embeds(&[1], &[]).is_err());
    assert!(
        model
            .prefill_embeds(&[1], &[Some(vec![0.; width - 1])])
            .is_err()
    );
    assert_eq!(model.position(), 0);
    model.cap_prefill_batch_rows(2);
    for n in [1, 5] {
        let mut ids = vec![1; n];
        let mut rows = vec![None; n];
        rows[n - 1] = Some(row.clone());
        model.reset().unwrap();
        let got = model.prefill_embeds(&ids, &rows).unwrap();
        model.reset().unwrap();
        let wrong = Model::prefill(&mut model, &ids).unwrap();
        ids[n - 1] = 3;
        model.reset().unwrap();
        let want = Model::prefill(&mut model, &ids).unwrap();
        let diff = mantle_testkit::max_abs_diff(&got, &want);
        let miss = mantle_testkit::max_abs_diff(&wrong, &want);
        eprintln!("{n} rows: max diff {diff}, without override {miss}");
        assert!(diff < 1e-5 && miss > 1e-2);
    }
}

fn seeded_f32_weight(name: &str, rows: usize, cols: usize, seed: u64, scale: f32) -> Weight {
    let mut state = seed.wrapping_add(0x9e37_79b9_7f4a_7c15);
    let mut bytes = Vec::with_capacity(rows * cols * 4);
    for _ in 0..(rows * cols) {
        state = state
            .wrapping_mul(6_364_136_223_846_793_005)
            .wrapping_add(1_442_695_040_888_963_407);
        let unit = ((state >> 40) as f32) / ((1u32 << 24) as f32) * 2.0 - 1.0;
        bytes.extend_from_slice(&(unit * scale).to_le_bytes());
    }
    let mat = Mat::from_owned(rows, cols, ModelDType::F32, bytes).expect("owned f32 mat");
    Weight::Dense {
        name: name.to_string(),
        mat,
    }
}

fn synthetic_moe_layer(
    hidden: usize,
    routed_width: usize,
    shared_width: usize,
    with_shared: bool,
    with_output_gate: bool,
) -> mantle_engine::runtime::MoELayer {
    use mantle_engine::runtime::{MoEActivation, MoEExpert, MoEExperts, MoELayer, MoEShared};
    let experts = (0..4)
        .map(|e| MoEExpert {
            up: seeded_f32_weight(
                &format!("exp.{e}.up"),
                routed_width,
                hidden,
                100 + e as u64,
                0.2,
            ),
            gate: seeded_f32_weight(
                &format!("exp.{e}.gate"),
                routed_width,
                hidden,
                200 + e as u64,
                0.2,
            ),
            down: seeded_f32_weight(
                &format!("exp.{e}.down"),
                hidden,
                routed_width,
                300 + e as u64,
                0.2,
            ),
        })
        .collect();
    let shared = with_shared.then(|| MoEShared {
        up: seeded_f32_weight("shared.up", shared_width, hidden, 401, 0.25),
        gate: seeded_f32_weight("shared.gate", shared_width, hidden, 402, 0.25),
        down: seeded_f32_weight("shared.down", hidden, shared_width, 403, 0.25),
        intermediate: shared_width,
        output_gate: with_output_gate
            .then(|| seeded_f32_weight("shared.output_gate", 1, hidden, 404, 0.4)),
    });
    MoELayer {
        router: seeded_f32_weight("router", 4, hidden, 501, 0.3),
        expert_bias: LoadedVec {
            name: String::new(),
            dtype: ModelDType::F32,
            values: vec![0.0; 4],
        },
        shared,
        experts: MoEExperts::Separate(experts),
        activation: MoEActivation::Silu,
        router_score: mantle_engine::RouterScore::Softmax,
        top_k: 2,
        route_scale: 1.0,
        norm_eps: 0.0,
    }
}

#[test]
fn host_routed_gpu_shared_expert_matches_cpu_single_and_batch() {
    let Ok(cuda) = Cuda::new() else {
        eprintln!("skip: no CUDA device");
        return;
    };
    let _gpu_guard = mantle_testkit::gpu_lock();
    let blas = super::Blas::new(&cuda).expect("blas");
    let hidden = 64usize;
    let routed_width = 32usize;
    let shared_width = 48usize;

    for with_output_gate in [true, false] {
        let moe = synthetic_moe_layer(hidden, routed_width, shared_width, true, with_output_gate);
        let mut routed_only_moe = moe.clone();
        routed_only_moe.shared = None;

        let mut cache = std::collections::HashMap::new();
        let mut gpu_ffn =
            super::HostRoutedFfn::new(&cuda, moe.clone(), hidden, true, true, 0, &mut cache)
                .expect("gpu router + shared HostRoutedFfn");
        let mut cpu_ffn =
            super::HostRoutedFfn::new(&cuda, moe, hidden, false, false, 0, &mut cache)
                .expect("cpu router + shared HostRoutedFfn");
        let mut no_shared_ffn =
            super::HostRoutedFfn::new(&cuda, routed_only_moe, hidden, false, false, 0, &mut cache)
                .expect("no-shared HostRoutedFfn");

        assert!(gpu_ffn.gpu_router.is_some());
        assert!(gpu_ffn.gpu_shared.is_some());
        assert!(gpu_ffn.block.shared.is_none());
        assert!(cpu_ffn.gpu_router.is_none());
        assert!(cpu_ffn.gpu_shared.is_none());
        assert!(cpu_ffn.block.shared.is_some());

        // Single-token decode across consecutive calls (tests event ordering across calls).
        let norm_dev = cuda.alloc_f32(hidden).expect("norm_dev");
        let mut gpu_proj = cuda.alloc_f32(hidden).expect("gpu_proj");
        let mut cpu_proj = cuda.alloc_f32(hidden).expect("cpu_proj");
        let mut routed_proj = cuda.alloc_f32(hidden).expect("routed_proj");
        let mut gpu_out = vec![0.0f32; hidden];
        let mut cpu_out = vec![0.0f32; hidden];
        let mut routed_out = vec![0.0f32; hidden];
        for step in 0..3usize {
            let x: Vec<f32> = (0..hidden)
                .map(|i| (((i + step * 17) as f32) * 0.13).sin() * 0.8)
                .collect();
            norm_dev.upload(&cuda, &x).expect("upload norm");
            gpu_ffn
                .run_with_shared(
                    &cuda,
                    &blas,
                    super::Int8Decode::Fast,
                    &norm_dev,
                    &mut gpu_proj,
                )
                .expect("gpu_ffn run");
            cpu_ffn
                .run_with_shared(
                    &cuda,
                    &blas,
                    super::Int8Decode::Fast,
                    &norm_dev,
                    &mut cpu_proj,
                )
                .expect("cpu_ffn run");
            no_shared_ffn
                .run_with_shared(
                    &cuda,
                    &blas,
                    super::Int8Decode::Fast,
                    &norm_dev,
                    &mut routed_proj,
                )
                .expect("no_shared_ffn run");
            gpu_proj.download(&cuda, &mut gpu_out).expect("dl gpu");
            cpu_proj.download(&cuda, &mut cpu_out).expect("dl cpu");
            routed_proj
                .download(&cuda, &mut routed_out)
                .expect("dl routed");
            let max_diff = mantle_testkit::max_abs_diff_checked(
                &gpu_out,
                &cpu_out,
                "host_routed single decode",
            );
            let shared_contrib = mantle_testkit::max_abs_diff_checked(
                &gpu_out,
                &routed_out,
                "shared expert contribution",
            );
            eprintln!(
                "single decode (output_gate={with_output_gate}, step={step}): max_diff={max_diff:.2e}, shared_contrib={shared_contrib:.2e}"
            );
            assert!(
                max_diff < 1e-4,
                "single decode parity failed (output_gate={with_output_gate}, step={step}): max_diff={max_diff:.2e}"
            );
            assert!(
                shared_contrib > 100.0 * max_diff.max(1e-7),
                "shared expert contribution too small to discriminate: {shared_contrib:.2e} vs {max_diff:.2e}"
            );
        }

        // Batched prefill across growing batch sizes (exercises PinnedBuffer growth).
        let gemm = super::prefill::Gemm::new(&cuda, &blas, super::MmaTerms::One);
        let mut gpu_scratch = super::MoeBatchScratch::default();
        let mut cpu_scratch = super::MoeBatchScratch::default();
        let mut routed_scratch = super::MoeBatchScratch::default();
        for n in [1usize, 5, 12] {
            let elems = n * hidden;
            let xs: Vec<f32> = (0..elems)
                .map(|i| ((i as f32) * 0.07 - 1.5).cos() * 0.7)
                .collect();
            let norm_batch = cuda.alloc_from(&xs).expect("norm_batch");
            let mut gpu_batch = cuda.alloc_f32(elems).expect("gpu_batch");
            let mut cpu_batch = cuda.alloc_f32(elems).expect("cpu_batch");
            let mut routed_batch = cuda.alloc_f32(elems).expect("routed_batch");
            gpu_ffn
                .run_batch_with_shared(&gemm, &mut gpu_scratch, &norm_batch, &mut gpu_batch, n)
                .expect("gpu_ffn run_batch");
            cpu_ffn
                .run_batch_with_shared(&gemm, &mut cpu_scratch, &norm_batch, &mut cpu_batch, n)
                .expect("cpu_ffn run_batch");
            no_shared_ffn
                .run_batch_with_shared(
                    &gemm,
                    &mut routed_scratch,
                    &norm_batch,
                    &mut routed_batch,
                    n,
                )
                .expect("no_shared_ffn run_batch");
            let mut gpu_ys = vec![0.0f32; elems];
            let mut cpu_ys = vec![0.0f32; elems];
            let mut routed_ys = vec![0.0f32; elems];
            gpu_batch
                .download(&cuda, &mut gpu_ys)
                .expect("dl gpu batch");
            cpu_batch
                .download(&cuda, &mut cpu_ys)
                .expect("dl cpu batch");
            routed_batch
                .download(&cuda, &mut routed_ys)
                .expect("dl routed batch");
            let max_diff =
                mantle_testkit::max_abs_diff_checked(&gpu_ys, &cpu_ys, "host_routed batch prefill");
            let shared_contrib = mantle_testkit::max_abs_diff_checked(
                &gpu_ys,
                &routed_ys,
                "batch shared expert contribution",
            );
            eprintln!(
                "batch prefill (output_gate={with_output_gate}, n={n}): max_diff={max_diff:.2e}, shared_contrib={shared_contrib:.2e}"
            );
            assert!(
                max_diff < 1e-4,
                "batch parity failed (output_gate={with_output_gate}, n={n}): max_diff={max_diff:.2e}"
            );
            assert!(
                shared_contrib > 100.0 * max_diff.max(1e-7),
                "batch shared expert contribution too small to discriminate: {shared_contrib:.2e} vs {max_diff:.2e}"
            );
        }
    }
}

fn synthetic_stacked_nq4_moe(
    hidden: usize,
    width: usize,
    experts: usize,
    top_k: usize,
) -> mantle_engine::runtime::MoELayer {
    use mantle_engine::runtime::{
        MoEActivation, MoEExperts, MoELayer, StackedExperts, StackedMat, StackedRows,
    };
    let seeded = |len: usize, seed: u64, scale: f32| -> Vec<f32> {
        let mut state = seed.wrapping_add(0x9e37_79b9_7f4a_7c15);
        (0..len)
            .map(|_| {
                state = state
                    .wrapping_mul(6_364_136_223_846_793_005)
                    .wrapping_add(1_442_695_040_888_963_407);
                let unit = ((state >> 40) as f32) / ((1u32 << 24) as f32) * 2.0 - 1.0;
                unit * scale
            })
            .collect()
    };
    let gate_up = seeded(experts * 2 * width * hidden, 811, 0.35);
    let down = seeded(experts * hidden * width, 823, 0.35);
    let (gu_dt, gu_raw) =
        mcf::encode_nq_tensor(&gate_up, experts * 2 * width, hidden, 32).expect("encode gate_up");
    let (dn_dt, dn_raw) =
        mcf::encode_nq_tensor(&down, experts * hidden, width, 32).expect("encode down");
    let stacked = StackedExperts {
        gate_up: StackedMat::Quant(
            Mat::from_owned_raw(experts * 2 * width, hidden, gu_dt, gu_raw).expect("gate_up mat"),
        ),
        down: StackedMat::Quant(
            Mat::from_owned_raw(experts * hidden, width, dn_dt, dn_raw).expect("down mat"),
        ),
        experts,
        intermediate: width,
        rows: StackedRows::Interleaved,
        gate_up_name: String::new(),
        down_name: String::new(),
    };
    MoELayer {
        router: seeded_f32_weight("router", experts, hidden, 857, 0.3),
        expert_bias: LoadedVec {
            name: String::new(),
            dtype: ModelDType::F32,
            values: vec![0.0; experts],
        },
        shared: None,
        experts: MoEExperts::Stacked(Box::new(stacked)),
        activation: MoEActivation::Silu,
        router_score: mantle_engine::RouterScore::Softmax,
        top_k,
        route_scale: 1.0,
        norm_eps: 0.0,
    }
}

/// A streamed prefill whose experts are split between the CPU and the pool,
/// all of them or about half by the split's own balance, must match the
/// all-CPU reference as closely as the all-streamed run does. The synthetic
/// experts are tiny, so the measured rates would never split; the rates here
/// are chosen so each split mode is what the policy picks.
#[test]
fn host_routed_split_prefill_matches_cpu() {
    let Ok(cuda) = Cuda::new() else {
        eprintln!("skip: no CUDA device");
        return;
    };
    let _gpu_guard = mantle_testkit::gpu_lock();
    let blas = super::Blas::new(&cuda).expect("blas");
    let hidden = 64usize;
    let width = 32usize;
    let experts = 8usize;
    let top_k = 2usize;
    let n = 300usize;
    let moe_no_shared = synthetic_stacked_nq4_moe(hidden, width, experts, top_k);
    let mut moe_with_shared = moe_no_shared.clone();
    moe_with_shared.shared = Some(mantle_engine::runtime::MoEShared {
        gate: seeded_f32_weight("shared.gate", width, hidden, 911, 0.2),
        up: seeded_f32_weight("shared.up", width, hidden, 919, 0.2),
        down: seeded_f32_weight("shared.down", hidden, width, 929, 0.2),
        intermediate: width,
        output_gate: None,
    });
    let xs: Vec<f32> = (0..n * hidden)
        .map(|i| ((i as f32) * 0.037 - 1.2).cos() * 0.6)
        .collect();
    let other: Vec<f32> = (0..n * hidden)
        .map(|i| ((i as f32) * 0.051 + 0.4).sin() * 0.6)
        .collect();
    let gemm = super::prefill::Gemm::new(&cuda, &blas, super::MmaTerms::One);

    for (with_shared, moe) in [(false, &moe_no_shared), (true, &moe_with_shared)] {
        let mut cache = std::collections::HashMap::new();
        let mut cpu =
            super::HostRoutedFfn::new(&cuda, moe.clone(), hidden, false, false, 0, &mut cache)
                .expect("cpu HostRoutedFfn");
        let run_cpu = |cpu: &mut super::HostRoutedFfn, input: &[f32]| {
            let norm = cuda.alloc_from(input).expect("norm");
            let mut out = cuda.alloc_f32(n * hidden).expect("out");
            let mut scratch = super::MoeBatchScratch::default();
            cpu.run_batch_with_shared(&gemm, &mut scratch, &norm, &mut out, n)
                .expect("cpu prefill");
            let mut host = vec![0.0f32; n * hidden];
            out.download(&cuda, &mut host).expect("download cpu");
            host
        };
        let want = run_cpu(&mut cpu, &xs);
        let wrong = run_cpu(&mut cpu, &other);
        let scale = want.iter().fold(0.0f32, |m, v| m.max(v.abs()));
        let wrong_input = mantle_testkit::max_abs_diff_checked(&wrong, &want, "wrong input");

        for mode in ["all host", "balanced"] {
            let mut pooled = super::HostRoutedFfn::new(
                &cuda,
                moe.clone(),
                hidden,
                false,
                with_shared,
                4,
                &mut cache,
            )
            .expect("pooled HostRoutedFfn");
            let (_, _, _, _, expert_bytes) = pooled.arena_stream_info().expect("arena stream info");
            // One streamed expert costs a second. Host rows cost nothing
            // ("all host") or 1/100 s, so an expert with about 75 rows costs
            // 0.75 s and the balance falls near half the experts.
            let row_secs = if mode == "all host" { 1e-9 } else { 1e-2 };
            pooled.split_rates = crate::moe::SplitRates {
                stream_bytes_per_sec: expert_bytes as f64,
                host_expert_bytes_per_sec: f64::INFINITY,
                host_slot_macs_per_sec: (3 * hidden * width) as f64 / row_secs,
                host_fixed_secs: 0.0,
            };
            pooled.pinned_split_rates = pooled.split_rates;
            let norm = cuda.alloc_from(&xs).expect("norm");
            let mut out = cuda.alloc_f32(n * hidden).expect("out");
            let mut scratch = super::MoeBatchScratch::default();
            pooled
                .run_batch_streamed(&gemm, &mut scratch, &norm, &mut out, n, true)
                .expect("split prefill");
            let mut got = vec![0.0f32; n * hidden];
            out.download(&cuda, &mut got).expect("download split");
            let diff = mantle_testkit::max_abs_diff_checked(&got, &want, "split prefill");
            eprintln!(
                "split prefill ({mode}, shared={with_shared}): diff={diff:.2e}, wrong input={wrong_input:.2e}, scale={scale:.2e}"
            );
            assert!(
                diff < 2e-2 * scale && diff * 20.0 < wrong_input,
                "split prefill ({mode}, shared={with_shared}): diff {diff:.2e}, scale {scale:.2e}, wrong input {wrong_input:.2e}"
            );
            let pool = pooled.pool.as_ref().expect("pool");
            assert_eq!(
                pool.counts.iter().sum::<u64>(),
                (n * top_k) as u64,
                "a split prefill still counts every route slot ({mode})"
            );
        }
    }
}

#[test]
fn stacked_q8_moe_device_and_pool_match_cpu() {
    use mantle_engine::runtime::{
        MoEActivation, MoEExperts, MoELayer, StackedExperts, StackedMat, StackedRows,
    };
    let Ok(cuda) = Cuda::new() else {
        eprintln!("skip: no CUDA device");
        return;
    };
    let _gpu_guard = mantle_testkit::gpu_lock();
    let blas = super::Blas::new(&cuda).expect("blas");
    let hidden = 64usize;
    let width = 32usize;
    let experts = 8usize;
    let top_k = 2usize;

    let seeded = |len: usize, seed: u64, scale: f32| -> Vec<f32> {
        let mut state = seed | 1;
        (0..len)
            .map(|_| {
                state = state
                    .wrapping_mul(6_364_136_223_846_793_005)
                    .wrapping_add(1_442_695_040_888_963_407);
                let unit = ((state >> 40) as f32) / ((1u32 << 24) as f32) * 2.0 - 1.0;
                unit * scale
            })
            .collect()
    };
    let gate_up = seeded(experts * 2 * width * hidden, 1811, 0.35);
    let down = seeded(experts * hidden * width, 1823, 0.35);
    let gu_raw = mcf::encode_q_tensor(&gate_up, experts * 2 * width, hidden, 8).expect("q8 gu");
    let dn_raw = mcf::encode_q_tensor(&down, experts * hidden, width, 8).expect("q8 dn");
    let stacked = StackedExperts {
        gate_up: StackedMat::Quant(
            Mat::from_owned_raw(experts * 2 * width, hidden, ModelDType::Q8, gu_raw)
                .expect("q8 gu mat"),
        ),
        down: StackedMat::Quant(
            Mat::from_owned_raw(experts * hidden, width, ModelDType::Q8, dn_raw)
                .expect("q8 dn mat"),
        ),
        experts,
        intermediate: width,
        rows: StackedRows::Interleaved,
        gate_up_name: String::new(),
        down_name: String::new(),
    };
    let moe = MoELayer {
        router: seeded_f32_weight("router", experts, hidden, 1857, 0.3),
        expert_bias: LoadedVec {
            name: String::new(),
            dtype: ModelDType::F32,
            values: vec![0.0; experts],
        },
        shared: None,
        experts: MoEExperts::Stacked(Box::new(stacked)),
        activation: MoEActivation::Silu,
        router_score: mantle_engine::RouterScore::Softmax,
        top_k,
        route_scale: 1.0,
        norm_eps: 0.0,
    };

    assert!(super::supports_table_device_moe(&moe, hidden));
    assert!(super::supports_expert_pool(&moe, hidden, false));

    let mut cache = std::collections::HashMap::new();
    let mut cpu =
        super::HostRoutedFfn::new(&cuda, moe.clone(), hidden, false, false, 0, &mut cache)
            .expect("cpu HostRoutedFfn");
    let mut pooled =
        super::HostRoutedFfn::new(&cuda, moe.clone(), hidden, false, false, 4, &mut cache)
            .expect("pooled HostRoutedFfn");
    let mut device = super::DeviceRoutedFfn::from_moe(&cuda, &moe, hidden, &mut cache)
        .expect("device DeviceRoutedFfn");

    let gemm = super::prefill::Gemm::new(&cuda, &blas, super::MmaTerms::One);
    let n = 64usize;
    let xs: Vec<f32> = (0..n * hidden)
        .map(|i| ((i as f32) * 0.041 - 1.1).cos() * 0.6)
        .collect();
    let other: Vec<f32> = (0..n * hidden)
        .map(|i| ((i as f32) * 0.059 + 0.5).sin() * 0.6)
        .collect();
    let norm = cuda.alloc_from(&xs).expect("norm");
    let norm_other = cuda.alloc_from(&other).expect("norm other");

    let mut cpu_out = cuda.alloc_f32(n * hidden).expect("cpu out");
    let mut wrong_out = cuda.alloc_f32(n * hidden).expect("wrong out");
    let mut scratch = super::MoeBatchScratch::default();
    cpu.run_batch_with_shared(&gemm, &mut scratch, &norm, &mut cpu_out, n)
        .expect("cpu prefill");
    cpu.run_batch_with_shared(&gemm, &mut scratch, &norm_other, &mut wrong_out, n)
        .expect("cpu wrong");
    let mut want = vec![0.0f32; n * hidden];
    let mut wrong = vec![0.0f32; n * hidden];
    cpu_out.download(&cuda, &mut want).unwrap();
    wrong_out.download(&cuda, &mut wrong).unwrap();
    let scale = want.iter().fold(0.0f32, |m, v| m.max(v.abs()));
    let wrong_input = mantle_testkit::max_abs_diff_checked(&wrong, &want, "wrong input");

    // 1. GPU streaming pool prefill matches CPU.
    let mut pool_out = cuda.alloc_f32(n * hidden).expect("pool out");
    pooled
        .run_batch_streamed(&gemm, &mut scratch, &norm, &mut pool_out, n, false)
        .expect("pool prefill");
    let mut got_pool = vec![0.0f32; n * hidden];
    pool_out.download(&cuda, &mut got_pool).unwrap();
    let pool_diff = mantle_testkit::max_abs_diff_checked(&got_pool, &want, "q8 pool prefill");
    assert!(
        pool_diff < 2e-2 * scale && pool_diff * 20.0 < wrong_input,
        "q8 pool prefill: diff={pool_diff:.2e}, wrong={wrong_input:.2e}, scale={scale:.2e}"
    );

    // 2. On-device DeviceRoutedFfn prefill matches CPU.
    let mut dev_out = cuda.alloc_f32(n * hidden).expect("dev out");
    let mut row_in = cuda.alloc_f32(hidden).expect("row in");
    let mut row_out = cuda.alloc_f32(hidden).expect("row out");
    device
        .run_batch(
            &gemm,
            super::Int8Decode::Fast,
            0,
            &mut scratch,
            &norm,
            &mut dev_out,
            &mut row_in,
            &mut row_out,
            hidden,
            n,
            None,
        )
        .expect("device prefill");
    let mut got_dev = vec![0.0f32; n * hidden];
    dev_out.download(&cuda, &mut got_dev).unwrap();
    let dev_diff = mantle_testkit::max_abs_diff_checked(&got_dev, &want, "q8 device prefill");
    assert!(
        dev_diff < 2e-2 * scale && dev_diff * 20.0 < wrong_input,
        "q8 device prefill: diff={dev_diff:.2e}, wrong={wrong_input:.2e}, scale={scale:.2e}"
    );

    // 3. On-device DeviceRoutedFfn single-token decode matches token 0 of CPU.
    let norm0 = cuda.alloc_from(&xs[..hidden]).expect("norm0");
    let mut dec_out = cuda.alloc_f32(hidden).expect("dec out");
    device
        .run(
            &cuda,
            &blas,
            super::Int8Decode::Fast,
            &norm0,
            &mut dec_out,
            None,
        )
        .expect("device decode");
    let mut got_dec = vec![0.0f32; hidden];
    dec_out.download(&cuda, &mut got_dec).unwrap();
    let dec_diff =
        mantle_testkit::max_abs_diff_checked(&got_dec, &want[..hidden], "q8 device decode");
    let dec_wrong =
        mantle_testkit::max_abs_diff_checked(&wrong[..hidden], &want[..hidden], "q8 wrong decode");
    assert!(
        dec_diff < 2e-2 * scale && dec_diff * 20.0 < dec_wrong,
        "q8 device decode: diff={dec_diff:.2e}, wrong={dec_wrong:.2e}, scale={scale:.2e}"
    );
}

#[test]
fn host_routed_expert_pool_matches_cpu_prefill_and_decode() {
    let Ok(cuda) = Cuda::new() else {
        eprintln!("skip: no CUDA device");
        return;
    };
    let _gpu_guard = mantle_testkit::gpu_lock();
    let blas = super::Blas::new(&cuda).expect("blas");
    let hidden = 64usize;
    let width = 32usize;
    let experts = 8usize;
    let top_k = 2usize;
    let pool_cap = 4usize;
    let mut moe_no_shared = synthetic_stacked_nq4_moe(hidden, width, experts, top_k);
    assert!(super::supports_expert_pool(&moe_no_shared, hidden, false));

    let shared_ffn = mantle_engine::runtime::MoEShared {
        gate: seeded_f32_weight("shared.gate", width, hidden, 911, 0.2),
        up: seeded_f32_weight("shared.up", width, hidden, 919, 0.2),
        down: seeded_f32_weight("shared.down", hidden, width, 929, 0.2),
        intermediate: width,
        output_gate: None,
    };
    let mut moe_with_shared = moe_no_shared.clone();
    moe_with_shared.shared = Some(shared_ffn);
    assert!(!super::supports_expert_pool(
        &moe_with_shared,
        hidden,
        false
    ));
    assert!(super::supports_expert_pool(&moe_with_shared, hidden, true));

    // Exercise both plain routed layers and layers with a GPU-resident shared
    // expert so accumulation onto `proj` is verified in both prefill and decode.
    for (with_shared, moe) in [(false, &mut moe_no_shared), (true, &mut moe_with_shared)] {
        let mut cache = std::collections::HashMap::new();
        let mut pooled = super::HostRoutedFfn::new(
            &cuda,
            moe.clone(),
            hidden,
            false,
            with_shared,
            pool_cap,
            &mut cache,
        )
        .expect("pooled HostRoutedFfn");
        let mut cpu =
            super::HostRoutedFfn::new(&cuda, moe.clone(), hidden, false, false, 0, &mut cache)
                .expect("cpu HostRoutedFfn");
        let pool = pooled.pool.as_mut().expect("expert pool");
        assert_eq!(pool.table.cap(), pool_cap);
        assert_eq!(pool.table.experts(), experts);
        assert!(!pool.table.is_hot());

        let gemm = super::prefill::Gemm::new(&cuda, &blas, super::MmaTerms::One);
        let mut pooled_scratch = super::MoeBatchScratch::default();
        let mut cpu_scratch = super::MoeBatchScratch::default();
        let n = 300usize;
        let xs: Vec<f32> = (0..n * hidden)
            .map(|i| ((i as f32) * 0.037 - 1.2).cos() * 0.6)
            .collect();
        let norm_batch = cuda.alloc_from(&xs).expect("norm_batch");
        let mut pooled_out = cuda.alloc_f32(n * hidden).expect("pooled out");
        let mut cpu_out = cuda.alloc_f32(n * hidden).expect("cpu out");
        pooled
            .run_batch_streamed(
                &gemm,
                &mut pooled_scratch,
                &norm_batch,
                &mut pooled_out,
                n,
                true,
            )
            .expect("pooled prefill");
        cpu.run_batch_with_shared(&gemm, &mut cpu_scratch, &norm_batch, &mut cpu_out, n)
            .expect("cpu prefill");
        let mut got = vec![0.0f32; n * hidden];
        let mut want = vec![0.0f32; n * hidden];
        pooled_out.download(&cuda, &mut got).expect("dl pooled");
        cpu_out.download(&cuda, &mut want).expect("dl cpu");
        let diff = mantle_testkit::max_abs_diff_checked(&got, &want, "pooled prefill");
        let scale = want.iter().fold(0.0f32, |m, v| m.max(v.abs()));
        assert!(
            scale > 1e-3,
            "pooled prefill output too small to discriminate (shared={with_shared}): {scale:.2e}"
        );
        assert!(
            diff < 2e-2 * scale,
            "pooled prefill diff {diff:.2e} against scale {scale:.2e} (shared={with_shared})"
        );
        {
            let pool = pooled.pool.as_ref().expect("pool");
            assert_eq!(
                pool.counts.iter().sum::<u64>(),
                (n * top_k) as u64,
                "prefill must count every route slot"
            );
            assert!(
                !pool.table.is_hot(),
                "batch prefill defers hot-set upload until first decode"
            );
        }

        let norm_dev = cuda.alloc_f32(hidden).expect("norm_dev");
        let mut pooled_proj = cuda.alloc_f32(hidden).expect("pooled proj");
        let mut cpu_proj = cuda.alloc_f32(hidden).expect("cpu proj");
        let mut hot_resident = 0usize;
        for step in 0..4usize {
            let x: Vec<f32> = (0..hidden)
                .map(|i| (((i + step * 13) as f32) * 0.11).sin() * 0.7)
                .collect();
            norm_dev.upload(&cuda, &x).expect("upload norm");
            pooled
                .run_with_shared(
                    &cuda,
                    &blas,
                    super::Int8Decode::Fast,
                    &norm_dev,
                    &mut pooled_proj,
                )
                .expect("pooled decode");
            cpu.run_with_shared(
                &cuda,
                &blas,
                super::Int8Decode::Fast,
                &norm_dev,
                &mut cpu_proj,
            )
            .expect("cpu decode");
            let mut got = vec![0.0f32; hidden];
            let mut want = vec![0.0f32; hidden];
            pooled_proj.download(&cuda, &mut got).expect("dl pooled");
            cpu_proj.download(&cuda, &mut want).expect("dl cpu");
            let diff = mantle_testkit::max_abs_diff_checked(&got, &want, "pooled decode");
            let scale = want.iter().fold(0.0f32, |m, v| m.max(v.abs()));
            eprintln!(
                "pooled decode (shared={with_shared}) step {step}: diff={diff:.2e} scale={scale:.2e}"
            );
            assert!(scale > 1e-3, "decode output too small to discriminate");
            assert!(
                diff < 2e-2 * scale,
                "pooled decode diff {diff:.2e} against scale {scale:.2e} (shared={with_shared}, step {step})"
            );
            let pool = pooled.pool.as_ref().expect("pool");
            hot_resident = pool.table.cap().min(experts);
        }
        let pool = pooled.pool.as_ref().expect("pool");
        assert!(pool.table.is_hot(), "decode must load the hot expert set");
        assert!(
            (0..experts).any(|e| pool.table.is_resident(e)),
            "hot set must hold at least one expert"
        );
        assert!(
            pool.gpu_slots > 0,
            "decode must serve at least one route slot from the device pool"
        );
        assert!(
            pool.cpu_slots > 0,
            "decode must leave at least one route slot on the host"
        );
        assert!(hot_resident > 0);
    }
}

#[test]
fn host_routed_expert_pool_placement_uses_leftover_budget() {
    let instance = load_tiny_inkling_nq4(64);
    let hidden = instance.config.embedding_length;
    let layers = instance.layers.len();
    let all_host = vec![false; layers];
    let no_shared = vec![false; layers];
    let scratch = scratch_bytes(&dims_of(&instance).expect("dims")).expect("scratch");
    let mut routers = vec![false; layers];
    let base = super::host_placement_running_base(
        &instance,
        &all_host,
        &no_shared,
        &routers,
        DeviceKvType::F16,
        1,
        None,
        scratch,
        false,
        true,
        64,
        64,
    )
    .expect("host running base");
    let empty = super::plan_host_expert_pools(
        &instance,
        &all_host,
        &no_shared,
        &mut routers,
        DeviceKvType::F16,
        1,
        None,
        base,
        scratch,
        false,
        true,
        64,
        64,
    )
    .expect("pool plan at zero leftover");
    assert!(empty.iter().all(|&cap| cap == 0));
    let mut routers = vec![false; layers];
    let planned = super::plan_host_expert_pools(
        &instance,
        &all_host,
        &no_shared,
        &mut routers,
        DeviceKvType::F16,
        1,
        None,
        base.saturating_add(256 << 20),
        scratch,
        false,
        true,
        64,
        64,
    )
    .expect("pool plan with leftover");
    let mut pooled_layers = 0usize;
    for (index, layer) in instance.layers.iter().enumerate() {
        let Some(moe) = &layer.moe else {
            assert_eq!(planned[index], 0);
            continue;
        };
        if planned[index] > 0 {
            pooled_layers += 1;
            assert!(super::supports_expert_pool(moe, hidden, no_shared[index]));
            assert!(planned[index] <= moe.experts.len());
            assert!(!routers[index], "a pooled layer drops its planned router");
        }
    }
    assert!(
        pooled_layers > 0,
        "leftover VRAM must reach the host MoE layers"
    );
}

fn synthetic_separate_table_moe(
    hidden: usize,
    width: usize,
    experts: usize,
    top_k: usize,
    mixed_group: bool,
) -> mantle_engine::runtime::MoELayer {
    use mantle_engine::runtime::{MoEActivation, MoEExpert, MoEExperts, MoELayer};
    let seeded = |len: usize, seed: u64, scale: f32| -> Vec<f32> {
        let mut state = seed.wrapping_add(0x9e37_79b9_7f4a_7c15);
        (0..len)
            .map(|_| {
                state = state
                    .wrapping_mul(6_364_136_223_846_793_005)
                    .wrapping_add(1_442_695_040_888_963_407);
                let unit = ((state >> 40) as f32) / ((1u32 << 24) as f32) * 2.0 - 1.0;
                unit * scale
            })
            .collect()
    };
    let make_weight = |name: String, rows: usize, cols: usize, seed: u64, group: u32| -> Weight {
        let vals = seeded(rows * cols, seed, 0.35);
        let (dt, raw) = mcf::encode_nq_tensor(&vals, rows, cols, group).expect("encode nq4");
        let mat = Mat::from_owned_raw(rows, cols, dt, raw).expect("nq4 mat");
        Weight::QuantRaw { name, mat }
    };
    let list: Vec<MoEExpert> = (0..experts)
        .map(|e| {
            // Mix group sizes across experts when requested so slot-0 aliasing
            // and per-expert descriptor fields are exercised.
            let group = if mixed_group && e % 2 == 1 { 64 } else { 32 };
            MoEExpert {
                gate: make_weight(
                    format!("exp.{e}.gate"),
                    width,
                    hidden,
                    1100 + e as u64 * 17,
                    group,
                ),
                up: make_weight(
                    format!("exp.{e}.up"),
                    width,
                    hidden,
                    2200 + e as u64 * 19,
                    group,
                ),
                down: make_weight(
                    format!("exp.{e}.down"),
                    hidden,
                    width,
                    3300 + e as u64 * 23,
                    group,
                ),
            }
        })
        .collect();
    MoELayer {
        router: seeded_f32_weight("router", experts, hidden, 947, 0.3),
        expert_bias: LoadedVec {
            name: String::new(),
            dtype: ModelDType::F32,
            values: vec![0.0; experts],
        },
        shared: None,
        experts: MoEExperts::Separate(list),
        activation: MoEActivation::Silu,
        router_score: mantle_engine::RouterScore::Softmax,
        top_k,
        route_scale: 1.0,
        norm_eps: 0.0,
    }
}

#[test]
fn host_routed_expert_pool_separate_matches_cpu_prefill_and_decode() {
    let Ok(cuda) = Cuda::new() else {
        eprintln!("skip: no CUDA device");
        return;
    };
    let _gpu_guard = mantle_testkit::gpu_lock();
    let blas = super::Blas::new(&cuda).expect("blas");
    let hidden = 64usize;
    let width = 32usize;
    let experts = 8usize;
    let top_k = 2usize;
    let pool_cap = 4usize;
    let mut moe_no_shared = synthetic_separate_table_moe(hidden, width, experts, top_k, false);
    assert!(super::supports_expert_pool(&moe_no_shared, hidden, false));

    let shared_ffn = mantle_engine::runtime::MoEShared {
        gate: seeded_f32_weight("shared.gate", width, hidden, 967, 0.2),
        up: seeded_f32_weight("shared.up", width, hidden, 971, 0.2),
        down: seeded_f32_weight("shared.down", hidden, width, 977, 0.2),
        intermediate: width,
        output_gate: None,
    };
    let mut moe_with_shared = moe_no_shared.clone();
    moe_with_shared.shared = Some(shared_ffn);
    assert!(!super::supports_expert_pool(
        &moe_with_shared,
        hidden,
        false
    ));
    assert!(super::supports_expert_pool(&moe_with_shared, hidden, true));

    for (with_shared, moe) in [(false, &mut moe_no_shared), (true, &mut moe_with_shared)] {
        let (planned_pool_bytes, planned_pool_tensors) =
            super::planned_host_pool_bytes(moe, hidden, with_shared, pool_cap)
                .expect("planned separate pool bytes");
        assert!(planned_pool_bytes > 0);
        // 9 table buffers (gate/up/down * {q, scales, desc}) + router + bias + 8 scratch
        assert_eq!(planned_pool_tensors, 19);

        let mut cache = std::collections::HashMap::new();
        let mut pooled = super::HostRoutedFfn::new(
            &cuda,
            moe.clone(),
            hidden,
            false,
            with_shared,
            pool_cap,
            &mut cache,
        )
        .expect("pooled separate HostRoutedFfn");
        let mut cpu =
            super::HostRoutedFfn::new(&cuda, moe.clone(), hidden, false, false, 0, &mut cache)
                .expect("cpu separate HostRoutedFfn");
        let expected_shared_aux = moe.shared.as_ref().filter(|_| with_shared).map_or(0, |s| {
            super::DeviceSharedFfn::planned_aux_bytes(s, hidden).0
        });
        let expected_aux = planned_pool_bytes + expected_shared_aux + hidden * 4;
        assert_eq!(
            pooled.aux_byte_len(),
            expected_aux,
            "planned vs actual aux byte mismatch (shared={with_shared})"
        );
        {
            let pool = pooled.pool.as_ref().expect("separate expert pool");
            assert_eq!(pool.byte_len(), planned_pool_bytes);
            assert_eq!(pool.table.cap(), pool_cap);
            assert_eq!(pool.table.experts(), experts);
            assert!(!pool.table.is_hot());
        }

        let gemm = super::prefill::Gemm::new(&cuda, &blas, super::MmaTerms::One);
        let mut pooled_scratch = super::MoeBatchScratch::default();
        let mut cpu_scratch = super::MoeBatchScratch::default();
        let n = 300usize;
        let xs: Vec<f32> = (0..n * hidden)
            .map(|i| ((i as f32) * 0.037 - 1.2).cos() * 0.6)
            .collect();
        let wrong_xs: Vec<f32> = xs.iter().map(|v| -v).collect();
        let norm_batch = cuda.alloc_from(&xs).expect("norm_batch");
        let wrong_batch = cuda.alloc_from(&wrong_xs).expect("wrong_batch");
        let mut pooled_out = cuda.alloc_f32(n * hidden).expect("pooled out");
        let mut cpu_out = cuda.alloc_f32(n * hidden).expect("cpu out");
        let mut wrong_out = cuda.alloc_f32(n * hidden).expect("wrong out");
        pooled
            .run_batch_streamed(
                &gemm,
                &mut pooled_scratch,
                &norm_batch,
                &mut pooled_out,
                n,
                true,
            )
            .expect("pooled separate prefill");
        cpu.run_batch_with_shared(&gemm, &mut cpu_scratch, &norm_batch, &mut cpu_out, n)
            .expect("cpu separate prefill");
        cpu.run_batch_with_shared(&gemm, &mut cpu_scratch, &wrong_batch, &mut wrong_out, n)
            .expect("wrong separate prefill");
        let mut got = vec![0.0f32; n * hidden];
        let mut want = vec![0.0f32; n * hidden];
        let mut wrong = vec![0.0f32; n * hidden];
        pooled_out.download(&cuda, &mut got).expect("dl pooled");
        cpu_out.download(&cuda, &mut want).expect("dl cpu");
        wrong_out.download(&cuda, &mut wrong).expect("dl wrong");
        let diff = mantle_testkit::max_abs_diff_checked(&got, &want, "separate pooled prefill");
        let wrong_diff =
            mantle_testkit::max_abs_diff_checked(&got, &wrong, "separate wrong prefill");
        let scale = want.iter().fold(0.0f32, |m, v| m.max(v.abs()));
        eprintln!(
            "separate pooled prefill (shared={with_shared}): diff={diff:.2e} wrong={wrong_diff:.2e} scale={scale:.2e}"
        );
        assert!(scale > 1e-3, "prefill output too small to discriminate");
        assert!(
            wrong_diff > 0.1 * scale,
            "prefill wrong-input error {wrong_diff:.2e} too small against scale {scale:.2e}"
        );
        assert!(
            diff < 2e-2 * scale,
            "separate pooled prefill diff {diff:.2e} against scale {scale:.2e} (shared={with_shared})"
        );
        {
            let pool = pooled.pool.as_ref().expect("pool");
            assert_eq!(
                pool.counts.iter().sum::<u64>(),
                (n * top_k) as u64,
                "prefill must count every route slot"
            );
            assert!(
                !pool.table.is_hot(),
                "batch prefill defers hot-set upload until first decode"
            );
        }

        let norm_dev = cuda.alloc_f32(hidden).expect("norm_dev");
        let mut pooled_proj = cuda.alloc_f32(hidden).expect("pooled proj");
        let mut cpu_proj = cuda.alloc_f32(hidden).expect("cpu proj");
        for step in 0..8usize {
            let x: Vec<f32> = (0..hidden)
                .map(|i| (((i + step * 13) as f32) * 0.11).sin() * 0.7)
                .collect();
            norm_dev.upload(&cuda, &x).expect("upload norm");
            pooled
                .run_with_shared(
                    &cuda,
                    &blas,
                    super::Int8Decode::Fast,
                    &norm_dev,
                    &mut pooled_proj,
                )
                .expect("pooled separate decode");
            cpu.run_with_shared(
                &cuda,
                &blas,
                super::Int8Decode::Fast,
                &norm_dev,
                &mut cpu_proj,
            )
            .expect("cpu separate decode");
            let mut got = vec![0.0f32; hidden];
            let mut want = vec![0.0f32; hidden];
            pooled_proj.download(&cuda, &mut got).expect("dl pooled");
            cpu_proj.download(&cuda, &mut want).expect("dl cpu");
            let diff = mantle_testkit::max_abs_diff_checked(&got, &want, "separate pooled decode");
            let scale = want.iter().fold(0.0f32, |m, v| m.max(v.abs()));
            eprintln!(
                "separate pooled decode (shared={with_shared}) step {step}: diff={diff:.2e} scale={scale:.2e}"
            );
            assert!(scale > 1e-3, "decode output too small to discriminate");
            assert!(
                diff < 2e-2 * scale,
                "separate pooled decode diff {diff:.2e} against scale {scale:.2e} (shared={with_shared}, step {step})"
            );
        }
        {
            let pool = pooled.pool.as_ref().expect("pool");
            assert!(pool.table.is_hot(), "decode must load the hot expert set");
            assert!(
                (0..experts).any(|e| pool.table.is_resident(e)),
                "hot set must hold at least one expert"
            );
            assert!(
                pool.gpu_slots > 0,
                "decode must serve at least one route slot from the device pool"
            );
            assert!(
                pool.cpu_slots > 0,
                "decode must leave at least one route slot on the host"
            );
        }

        // Exercise warm decode pool preservation across a second-turn prefill
        // streaming through the shared arena, followed by decode.
        let resident_before: Vec<usize> = {
            let pool = pooled.pool.as_ref().expect("pool");
            (0..experts)
                .filter(|&e| pool.table.is_resident(e))
                .collect()
        };
        assert!(!resident_before.is_empty());
        let n2 = 24usize;
        let xs2: Vec<f32> = (0..n2 * hidden)
            .map(|i| ((i as f32) * 0.071 + 0.5).sin() * 0.55)
            .collect();
        let norm_batch2 = cuda.alloc_from(&xs2).expect("norm_batch2");
        let mut pooled_out2 = cuda.alloc_f32(n2 * hidden).expect("pooled out2");
        let mut cpu_out2 = cuda.alloc_f32(n2 * hidden).expect("cpu out2");
        pooled
            .run_batch_streamed(
                &gemm,
                &mut pooled_scratch,
                &norm_batch2,
                &mut pooled_out2,
                n2,
                true,
            )
            .expect("second-turn pooled prefill");
        cpu.run_batch_with_shared(&gemm, &mut cpu_scratch, &norm_batch2, &mut cpu_out2, n2)
            .expect("second-turn cpu prefill");
        let mut got2 = vec![0.0f32; n2 * hidden];
        let mut want2 = vec![0.0f32; n2 * hidden];
        pooled_out2.download(&cuda, &mut got2).expect("dl pooled2");
        cpu_out2.download(&cuda, &mut want2).expect("dl cpu2");
        let diff2 = mantle_testkit::max_abs_diff_checked(&got2, &want2, "second-turn prefill");
        let scale2 = want2.iter().fold(0.0f32, |m, v| m.max(v.abs()));
        assert!(scale2 > 1e-3);
        assert!(
            diff2 < 2e-2 * scale2,
            "second-turn prefill diff {diff2:.2e} vs scale {scale2:.2e} (shared={with_shared})"
        );
        {
            let pool = pooled.pool.as_ref().expect("pool");
            assert!(
                pool.table.is_hot(),
                "shared-arena second-turn prefill must keep decode hot pool warm"
            );
            let resident_after: Vec<usize> = (0..experts)
                .filter(|&e| pool.table.is_resident(e))
                .collect();
            assert_eq!(
                resident_after, resident_before,
                "shared-arena prefill must not evict resident decode hot experts"
            );
        }
        norm_dev
            .upload(&cuda, &xs2[..hidden])
            .expect("upload norm2");
        pooled
            .run_with_shared(
                &cuda,
                &blas,
                super::Int8Decode::Fast,
                &norm_dev,
                &mut pooled_proj,
            )
            .expect("second-turn decode");
        cpu.run_with_shared(
            &cuda,
            &blas,
            super::Int8Decode::Fast,
            &norm_dev,
            &mut cpu_proj,
        )
        .expect("second-turn cpu decode");
        let mut got_d2 = vec![0.0f32; hidden];
        let mut want_d2 = vec![0.0f32; hidden];
        pooled_proj.download(&cuda, &mut got_d2).expect("dl d2");
        cpu_proj.download(&cuda, &mut want_d2).expect("dl cpu d2");
        let diff_d2 = mantle_testkit::max_abs_diff_checked(&got_d2, &want_d2, "second-turn decode");
        let scale_d2 = want_d2.iter().fold(0.0f32, |m, v| m.max(v.abs()));
        assert!(diff_d2 < 2e-2 * scale_d2);
        assert!(pooled.pool.as_ref().expect("pool").table.is_hot());
    }
}

#[test]
fn host_routed_expert_pool_separate_mixed_formats_and_placement() {
    let Ok(cuda) = Cuda::new() else {
        eprintln!("skip: no CUDA device");
        return;
    };
    let _gpu_guard = mantle_testkit::gpu_lock();
    let blas = super::Blas::new(&cuda).expect("blas");
    let hidden = 64usize;
    let width = 64usize;
    let experts = 8usize;
    let top_k = 2usize;
    let pool_cap = 3usize;

    // Mixed nq4-32 (even experts) and nq4-64 (odd experts). Bias strongly
    // toward experts 1, 3, 5 during prefill so expert 0 (nq4-32) is NOT in the
    // hot set and aliases slot 0 (which holds an nq4-64 expert).
    let mut moe = synthetic_separate_table_moe(hidden, width, experts, top_k, true);
    moe.expert_bias.values = vec![-2.0, 3.0, -2.0, 2.5, -2.0, 2.0, -2.0, -2.0];
    assert!(super::supports_expert_pool(&moe, hidden, false));

    let (planned_pool_bytes, _) =
        super::planned_host_pool_bytes(&moe, hidden, false, pool_cap).expect("planned bytes");
    let mut cache = std::collections::HashMap::new();
    let mut pooled = super::HostRoutedFfn::new(
        &cuda,
        moe.clone(),
        hidden,
        false,
        false,
        pool_cap,
        &mut cache,
    )
    .expect("mixed separate HostRoutedFfn");
    let mut cpu =
        super::HostRoutedFfn::new(&cuda, moe.clone(), hidden, false, false, 0, &mut cache)
            .expect("mixed cpu HostRoutedFfn");
    assert_eq!(
        pooled.pool.as_ref().expect("pool").byte_len(),
        planned_pool_bytes
    );
    assert_eq!(pooled.aux_byte_len(), planned_pool_bytes + hidden * 4);

    let gemm = super::prefill::Gemm::new(&cuda, &blas, super::MmaTerms::One);
    let mut pooled_scratch = super::MoeBatchScratch::default();
    let mut cpu_scratch = super::MoeBatchScratch::default();
    let n = 32usize;
    let xs: Vec<f32> = (0..n * hidden)
        .map(|i| ((i as f32) * 0.053).sin() * 0.5)
        .collect();
    let norm_batch = cuda.alloc_from(&xs).expect("norm_batch");
    let mut pooled_out = cuda.alloc_f32(n * hidden).expect("pooled out");
    let mut cpu_out = cuda.alloc_f32(n * hidden).expect("cpu out");
    pooled
        .run_batch_streamed(
            &gemm,
            &mut pooled_scratch,
            &norm_batch,
            &mut pooled_out,
            n,
            true,
        )
        .expect("mixed prefill");
    cpu.run_batch_with_shared(&gemm, &mut cpu_scratch, &norm_batch, &mut cpu_out, n)
        .expect("mixed cpu prefill");
    let mut got = vec![0.0f32; n * hidden];
    let mut want = vec![0.0f32; n * hidden];
    pooled_out.download(&cuda, &mut got).expect("dl pooled");
    cpu_out.download(&cuda, &mut want).expect("dl cpu");
    let diff = mantle_testkit::max_abs_diff_checked(&got, &want, "mixed prefill");
    let scale = want.iter().fold(0.0f32, |m, v| m.max(v.abs()));
    assert!(scale > 1e-3 && diff < 2e-2 * scale);

    // Lower bias on expert 3 & 5 for decode so some decode slots route to a
    // non-resident nq4-32 expert while slot 0 holds a resident nq4-64 expert.
    let norm_dev = cuda.alloc_from(&xs[..hidden]).expect("norm_dev");
    let mut pooled_proj = cuda.alloc_f32(hidden).expect("pooled proj");
    let mut cpu_proj = cuda.alloc_f32(hidden).expect("cpu proj");
    pooled
        .run_with_shared(
            &cuda,
            &blas,
            super::Int8Decode::Fast,
            &norm_dev,
            &mut pooled_proj,
        )
        .expect("mixed decode");
    cpu.run_with_shared(
        &cuda,
        &blas,
        super::Int8Decode::Fast,
        &norm_dev,
        &mut cpu_proj,
    )
    .expect("mixed cpu decode");
    let mut got_d = vec![0.0f32; hidden];
    let mut want_d = vec![0.0f32; hidden];
    pooled_proj.download(&cuda, &mut got_d).expect("dl mixed");
    cpu_proj.download(&cuda, &mut want_d).expect("dl cpu mixed");
    let diff_d = mantle_testkit::max_abs_diff_checked(&got_d, &want_d, "mixed decode");
    let scale_d = want_d.iter().fold(0.0f32, |m, v| m.max(v.abs()));
    assert!(scale_d > 1e-3 && diff_d < 2e-2 * scale_d);
    let pool = pooled.pool.as_ref().expect("pool");
    assert!(pool.table.is_hot());
    assert!(!pool.table.is_resident(0), "expert 0 must alias slot 0");
    assert!(pool.table.is_resident(1), "biased expert 1 must be hot");

    // Verify `plan_host_expert_pools` and `planned_aux_bytes_with` on an
    // Instance whose MoE layers use `MoEExperts::Separate`.
    let mut instance = load_tiny_inkling_nq4(64);
    let inst_hidden = instance.config.embedding_length;
    let sep_moe = synthetic_separate_table_moe(inst_hidden, 32, 8, 2, false);
    for layer in &mut instance.layers {
        if layer.moe.is_some() {
            layer.moe = Some(sep_moe.clone());
        }
    }
    let layers = instance.layers.len();
    let all_host = vec![false; layers];
    let no_shared = vec![false; layers];
    let scratch = scratch_bytes(&dims_of(&instance).expect("dims")).expect("scratch");
    let mut routers = vec![true; layers];
    let base = super::host_placement_running_base(
        &instance,
        &all_host,
        &no_shared,
        &routers,
        DeviceKvType::F16,
        1,
        None,
        scratch,
        false,
        true,
        64,
        64,
    )
    .expect("separate host base");
    let planned = super::plan_host_expert_pools(
        &instance,
        &all_host,
        &no_shared,
        &mut routers,
        DeviceKvType::F16,
        1,
        None,
        base.saturating_add(256 << 20),
        scratch,
        false,
        true,
        64,
        64,
    )
    .expect("separate pool plan");
    let mut pooled_layers = 0usize;
    for (index, layer) in instance.layers.iter().enumerate() {
        let Some(layer_moe) = &layer.moe else {
            assert_eq!(planned[index], 0);
            continue;
        };
        if planned[index] > 0 {
            pooled_layers += 1;
            assert!(super::supports_expert_pool(
                layer_moe,
                inst_hidden,
                no_shared[index]
            ));
            assert!(planned[index] <= layer_moe.experts.len());
            assert!(!routers[index], "pooled separate layer drops its router");
        }
    }
    assert!(
        pooled_layers > 0,
        "leftover VRAM must pool separate-expert MoE layers"
    );
    let (aux_without_pools, _) = super::planned_aux_bytes_with(
        &instance,
        &all_host,
        &no_shared,
        &vec![false; layers],
        &vec![0; layers],
        1,
    )
    .expect("aux without pools");
    let (aux_with_pools, _) =
        super::planned_aux_bytes_with(&instance, &all_host, &no_shared, &routers, &planned, 1)
            .expect("aux with pools");
    let mut expected_delta = 0usize;
    for (index, layer) in instance.layers.iter().enumerate() {
        if planned[index] > 0
            && let Some(layer_moe) = &layer.moe
        {
            let (pb, _) =
                super::planned_host_pool_bytes(layer_moe, inst_hidden, false, planned[index])
                    .expect("layer pool bytes");
            expected_delta += pb + inst_hidden * 4;
        }
    }
    assert_eq!(aux_with_pools - aux_without_pools, expected_delta);
}

#[test]
fn prefill_batch_rows_stay_within_the_kernel_row_limit() {
    use super::prefill::planned_prefill_rows;
    assert_eq!(planned_prefill_rows(16_384, 0), 16_384);
    assert_eq!(planned_prefill_rows(70_000, 0), 16_384);
    assert_eq!(planned_prefill_rows(70_000, 16), 16);
    assert_eq!(planned_prefill_rows(16, 0), 16);
}

#[test]
fn host_shared_placement_respects_vram_budget_and_falls_back_cleanly() {
    let qwen4_path =
        PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../oracle/qwen4_moe/tiny-model/tiny.mcf");
    let instance =
        loader::load_model(&qwen4_path, 64, &LoadOptions::default()).expect("load tiny qwen4");
    let hidden = instance.config.embedding_length;
    let all_host = vec![false; instance.layers.len()];
    let moe_indices: Vec<usize> = instance
        .layers
        .iter()
        .enumerate()
        .filter_map(|(i, l)| l.moe.as_ref().and_then(|m| m.shared.as_ref()).map(|_| i))
        .collect();
    assert!(
        moe_indices.len() >= 2,
        "expected at least 2 MoE layers with shared experts in tiny qwen4"
    );

    let base_w = planned_weight_bytes_with(&instance, false, &all_host, &all_host).expect("base w");
    let (base_aux, _) = planned_aux_bytes(&instance, &all_host, &all_host, 1).expect("base aux");
    let scratch = scratch_bytes(&dims_of(&instance).expect("dims")).expect("scratch");
    let kv = planned_kv_bytes(&instance, DeviceKvType::F16, 64, 1).expect("kv");
    let base_total = base_w + base_aux + scratch + kv;
    let first_fp = super::planned_host_shared_footprint(
        instance.layers[moe_indices[0]]
            .moe
            .as_ref()
            .unwrap()
            .shared
            .as_ref()
            .unwrap(),
        hidden,
    )
    .expect("shared fp");

    // Tight budget (only base + KV): zero shared experts on GPU (CPU fallback).
    let tight = super::plan_host_shared_placement(
        &instance,
        &all_host,
        DeviceKvType::F16,
        1,
        base_total,
        scratch,
        false,
        true,
        64,
        64,
    )
    .expect("plan tight");
    assert!(
        tight.iter().all(|&on_dev| !on_dev),
        "tight budget must keep all shared experts on host"
    );

    // Partial budget (fits exactly one layer's shared expert).
    let partial = super::plan_host_shared_placement(
        &instance,
        &all_host,
        DeviceKvType::F16,
        1,
        base_total + first_fp,
        scratch,
        false,
        true,
        64,
        64,
    )
    .expect("plan partial");
    assert_eq!(partial.iter().filter(|&&on_dev| on_dev).count(), 1);
    assert!(partial[moe_indices[0]]);

    // Generous budget: every shared expert placed on GPU.
    let full = super::plan_host_shared_placement(
        &instance,
        &all_host,
        DeviceKvType::F16,
        1,
        base_total + first_fp * moe_indices.len() * 2,
        scratch,
        false,
        true,
        64,
        64,
    )
    .expect("plan full");
    assert_eq!(
        full.iter().filter(|&&on_dev| on_dev).count(),
        moe_indices.len()
    );

    // End-to-end DeviceModel fallback check on GPU when available.
    let Ok(cuda) = Cuda::new() else {
        return;
    };
    let _gpu_guard = mantle_testkit::gpu_lock();
    let tight_opts = DeviceOptions {
        max_context: 64,
        vram_budget: Some(base_total),
        host_routed_experts: true,
        ..DeviceOptions::default()
    };
    let mut tight_model =
        DeviceModel::load(cuda, &qwen4_path, &tight_opts).expect("load tight budget");
    assert!(
        tight_model
            .layers
            .iter()
            .filter_map(|l| match &l.ffn {
                super::DeviceFfn::HostRouted(h) => Some(h.gpu_shared.is_some()),
                _ => None,
            })
            .all(|has_gpu| !has_gpu),
        "tight budget model must keep shared experts on host"
    );
    let tight_logits = tight_model.forward_token(1).expect("tight forward");
    let tight_weight_bytes = tight_model.residency().weight_bytes;
    drop(tight_model);

    let cuda = Cuda::new().expect("cuda");
    let full_opts = DeviceOptions {
        max_context: 64,
        host_routed_experts: true,
        ..DeviceOptions::default()
    };
    let mut full_model =
        DeviceModel::load(cuda, &qwen4_path, &full_opts).expect("load full budget");
    let gpu_shared_count = full_model
        .layers
        .iter()
        .filter_map(|l| match &l.ffn {
            super::DeviceFfn::HostRouted(h) => Some(h.gpu_shared.is_some()),
            _ => None,
        })
        .filter(|&has_gpu| has_gpu)
        .count();
    assert_eq!(gpu_shared_count, moe_indices.len());
    assert!(full_model.residency().weight_bytes > tight_weight_bytes);
    let full_logits = full_model.forward_token(1).expect("full forward");

    let max_diff = mantle_testkit::max_abs_diff_checked(
        &full_logits,
        &tight_logits,
        "qwen4 gpu-shared vs cpu-shared logits",
    );
    assert!(
        max_diff < 1e-4,
        "qwen4 GPU shared expert diverged from CPU shared fallback: max_diff={max_diff:.2e}"
    );
}

#[test]
fn cuda_sync_free_mtp_matches_plain_greedy_and_runs_stochastic() {
    use mantle_decoding::sampler::{Sampler, SamplerConfig};
    use mantle_engine::generate::{Decoder, Generator};
    use mantle_engine::runtime::{
        MtpConfig, TapDrafterLayerWeights, TapDrafterMarkovWeights, TapDrafterWeights,
    };

    struct NoopDecoder;
    impl Decoder for NoopDecoder {
        fn decode(&self, _ids: &[i32]) -> Result<String, String> {
            Ok(String::new())
        }
    }

    let Ok(cuda) = Cuda::new() else {
        return;
    };
    let _gpu_guard = mantle_testkit::gpu_lock();

    let path = tiny_inkling_path();
    let load_opts = LoadOptions {
        build_quant_cache: false,
        cache_q8: false,
        cache_type: KvDtype::F16,
        ..LoadOptions::default()
    };
    let base_inst = loader::load_model(&path, 64, &load_opts).expect("load tiny inkling");
    let passes = base_inst.config.loop_passes_max.max(1);
    let hidden = base_inst.config.embedding_length;
    let vocab = base_inst.config.vocab_size;
    let layer_len = base_inst.layers.len();
    let loop_span = base_inst
        .config
        .loop_layer_end
        .min(layer_len)
        .saturating_sub(base_inst.config.loop_layer_start.min(layer_len));
    let total_visits = layer_len + loop_span * passes.saturating_sub(1);

    let det_vec = |name: &str, len: usize, seed: u64, scale: f32| -> LoadedVec {
        let mut s = seed.wrapping_add(0x9e3779b97f4a7c15);
        let values = (0..len)
            .map(|_| {
                s = s
                    .wrapping_mul(6364136223846793005)
                    .wrapping_add(1442695040888963407);
                let u = ((s >> 40) as f32) / ((1u32 << 24) as f32) * 2.0 - 1.0;
                u * scale
            })
            .collect();
        LoadedVec {
            name: name.to_string(),
            dtype: ModelDType::F32,
            values,
        }
    };
    let det_weight = |name: &str, rows: usize, cols: usize, seed: u64, scale: f32| -> Weight {
        let v = det_vec(name, rows * cols, seed, scale);
        let mut bytes = Vec::with_capacity(v.values.len() * 4);
        for val in v.values {
            bytes.extend_from_slice(&val.to_le_bytes());
        }
        Weight::Dense {
            name: name.to_string(),
            mat: Mat::from_owned(rows, cols, ModelDType::F32, bytes).expect("mat"),
        }
    };

    let heads = 4usize;
    let kv_heads = 2usize;
    let head_dim = hidden / heads;
    let q_dim = heads * head_dim;
    let kv_dim = kv_heads * head_dim;
    let inter = hidden * 2;
    let rank = 16usize;
    let num_layers = 2usize;
    let tap_ids = vec![0, total_visits / 2, total_visits];
    let mut fuse_alpha = Vec::new();
    for r in 0..=num_layers {
        let raw: Vec<f32> = (0..tap_ids.len())
            .map(|k| ((r * 3 + k) as f32) * 0.25)
            .collect();
        let max_v = raw.iter().copied().fold(f32::NEG_INFINITY, f32::max);
        let exps: Vec<f32> = raw.iter().map(|&v| (v - max_v).exp()).collect();
        let sum: f32 = exps.iter().sum();
        fuse_alpha.push(exps.into_iter().map(|v| v / sum).collect());
    }
    let layers = (0..num_layers)
        .map(|i| {
            let is_local = i == 0;
            let s = (i as u64 + 1) * 100;
            TapDrafterLayerWeights {
                index: i,
                is_local,
                sliding_window: if is_local { 4 } else { 0 },
                dflare_norm: det_vec("dflare_norm", hidden, s + 1, 1.0),
                input_layernorm: det_vec("input_layernorm", hidden, s + 2, 1.0),
                post_attention_layernorm: det_vec("post_attn_norm", hidden, s + 3, 1.0),
                q_proj: det_weight("q_proj", q_dim, hidden, s + 4, 0.2),
                q_norm: det_vec("q_norm", head_dim, s + 5, 1.0),
                k_proj: det_weight("k_proj", kv_dim, hidden, s + 6, 0.2),
                k_norm: det_vec("k_norm", head_dim, s + 7, 1.0),
                v_proj: det_weight("v_proj", kv_dim, hidden, s + 8, 0.2),
                k_proj_ctx: det_weight("k_proj_ctx", kv_dim, hidden, s + 9, 0.2),
                k_norm_ctx: det_vec("k_norm_ctx", head_dim, s + 10, 1.0),
                v_proj_ctx: det_weight("v_proj_ctx", kv_dim, hidden, s + 11, 0.2),
                o_proj: det_weight("o_proj", hidden, q_dim, s + 12, 0.2),
                gate_proj: det_weight("gate_proj", inter, hidden, s + 13, 0.2),
                up_proj: det_weight("up_proj", inter, hidden, s + 14, 0.2),
                down_proj: det_weight("down_proj", hidden, inter, s + 15, 0.2),
            }
        })
        .collect();
    let mtp_weights = TapDrafterWeights {
        config: MtpConfig {
            hidden_size: hidden,
            num_hidden_layers: num_layers,
            num_attention_heads: heads,
            num_key_value_heads: kv_heads,
            head_dim,
            intermediate_size: inter,
            max_position_embeddings: 4096,
            rms_norm_eps: 1e-6,
            rope_theta: 1_000_000.0,
            local_layer_ids: vec![0],
            sliding_window_size: 4,
            block_size: 4,
            markov_rank: rank,
            target_layer_ids: tap_ids,
        },
        fuse_alpha,
        mask_embed: det_vec("mask_embed", hidden, 777, 0.5),
        norm: det_vec("norm", hidden, 778, 1.0),
        layers,
        markov: TapDrafterMarkovWeights {
            dflare_norm: det_vec("markov_dflare", hidden, 900, 1.0),
            markov_w1: det_weight("markov_w1", vocab, rank, 901, 0.2),
            rnn_proj_weight: det_weight("rnn_proj_w", 3 * rank, 2 * rank + 2 * hidden, 902, 0.1),
            rnn_proj_bias: det_vec("rnn_proj_b", 3 * rank, 903, 0.1),
            hidden_out_weight: det_weight("hidden_out_w", hidden, rank, 904, 0.2),
            hidden_out_bias: det_vec("hidden_out_b", hidden, 905, 0.1),
        },
    };

    let plain_opts = DeviceOptions {
        max_context: 64,
        host_routed_experts: true,
        ..DeviceOptions::default()
    };
    let plain_dev = DeviceModel::from_instance(cuda, base_inst, &plain_opts).expect("plain device");
    let greedy_sampler = || {
        Sampler::new(SamplerConfig {
            temperature: 0.0,
            repeat_penalty: 1.0,
            ..Default::default()
        })
    };
    let prompt = [3i32, 7, 11, 5, 2];
    let mut plain_gen = Generator::new(plain_dev, greedy_sampler(), NoopDecoder, vec![]);
    let (plain_out, _) = plain_gen.run(&prompt, 16, None).expect("plain greedy");
    drop(plain_gen);

    let cuda2 = Cuda::new().expect("cuda");
    let mut mtp_inst = loader::load_model(&path, 64, &load_opts).expect("load tiny inkling 2");
    mtp_inst.tap_drafter = Some(Box::new(mtp_weights));
    let mtp_opts = DeviceOptions {
        max_context: 64,
        host_routed_experts: true,
        mtp: true,
        ..DeviceOptions::default()
    };
    let mtp_dev = DeviceModel::from_instance(cuda2, mtp_inst, &mtp_opts).expect("mtp device");
    let mut mtp_gen = Generator::new(mtp_dev, greedy_sampler(), NoopDecoder, vec![]);
    let (spec_out, spec_stats) = mtp_gen.run(&prompt, 16, None).expect("mtp greedy");
    assert!(spec_stats.spec_rounds > 0);
    assert_eq!(
        spec_out, plain_out,
        "CUDA sync-free MTP greedy must match plain CUDA greedy identically"
    );
    let draft_stats = mtp_gen
        .model()
        .mtp
        .as_deref()
        .expect("mtp loaded")
        .draft_graph_stats();
    assert!(
        draft_stats.graph_launches > 0,
        "expected cached draft_block CUDA graph launches, got {draft_stats:?}"
    );
    assert!(
        draft_stats.fallback_reasons.is_empty(),
        "unexpected draft_block graph fallbacks: {draft_stats:?}"
    );

    mtp_gen.reset();
    mtp_gen.set_sampler(Sampler::new(SamplerConfig {
        seed: 42,
        temperature: 0.8,
        top_k: 40,
        top_p: 0.95,
        repeat_penalty: 1.0,
        ..Default::default()
    }));
    let (stoch_out, stoch_stats) = mtp_gen.run(&prompt, 16, None).expect("mtp stochastic");
    assert_eq!(stoch_out.len(), prompt.len() + 16);
    assert!(stoch_stats.spec_rounds > 0);
    assert!(stoch_stats.spec_drafted > 0);

    // A prompt that falls back to token-by-token prefill must still hand the
    // drafter every position, or the first speculative round finds it behind.
    mtp_gen.reset();
    mtp_gen.set_sampler(greedy_sampler());
    mtp_gen.model_mut().inject_batch_alloc_failure(true);
    let (fallback_out, fallback_stats) = mtp_gen.run(&prompt, 16, None).expect("mtp fallback");
    assert!(
        !mtp_gen.model().last_prefill().batched,
        "the failed batch allocation forced the token-by-token prefill"
    );
    assert!(fallback_stats.spec_rounds > 0);
    assert_eq!(
        fallback_out, plain_out,
        "MTP greedy after a token-by-token prefill must match plain greedy"
    );
}

/// A head padded past the tokenizer's vocabulary returns only the real
/// vocabulary from every logits path, batched prefill included, so a sampler
/// can never pick a padding row.
#[test]
fn batched_prefill_trims_logits_to_the_unpadded_vocab() {
    // Batched prefill needs a KV row that fills whole 32-element blocks.
    let mut inst = supported_instance_with_heads(4, 2, 16);
    let mut row = vec![0.0; inst.config.vocab_size];
    let keep = inst.config.vocab_size - 3;
    inst.config.unpadded_vocab_size = keep;
    let Ok(cuda) = Cuda::new() else {
        return;
    };
    let opts = DeviceOptions {
        max_context: inst.max_context,
        ..DeviceOptions::default()
    };
    let mut device = DeviceModel::from_instance(cuda, inst, &opts).expect("device model");

    let prompt = [1u32, 2, 3];
    let mut decoded = Vec::new();
    for &token in &prompt {
        decoded = device.forward_token(token).expect("decode");
    }
    assert_eq!(decoded.len(), keep, "decode trims to the unpadded vocab");

    device.reset().expect("reset");
    let storage = row.as_ptr();
    for &token in &prompt {
        row.fill(f32::NEG_INFINITY);
        mantle_engine::generate::Model::forward_token_into(&mut device, token as i32, &mut row)
            .expect("decode into masked row");
        assert_eq!(row.as_ptr(), storage, "reuses the sampling row");
        assert_eq!(row.len(), keep);
    }
    assert_eq!(row, decoded);

    device.reset().expect("reset");
    let prefilled = device.prefill(&prompt).expect("prefill");
    assert!(
        device.last_prefill().batched,
        "prompt took the batched path: {:?}",
        device.last_prefill().fallback_reason
    );
    assert_eq!(
        prefilled.len(),
        keep,
        "batched prefill trims to the unpadded vocab"
    );
    let diff = decoded
        .iter()
        .zip(&prefilled)
        .map(|(a, b)| (a - b).abs())
        .fold(0.0f32, f32::max);
    assert!(diff < 1e-5, "prefill differs from decode by {diff}");
}

#[test]
fn dense_ffn_offload_splits_under_tight_vram_and_matches_full_gpu() {
    let Ok(cuda) = Cuda::new() else {
        return;
    };
    let _guard = mantle_testkit::gpu_lock();
    let path =
        PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../oracle/qwen3_5/tiny-model/tiny.mcf");
    let full_opts = DeviceOptions {
        max_context: 64,
        ..DeviceOptions::default()
    };
    let mut full = DeviceModel::load(cuda, &path, &full_opts).expect("full gpu load");
    let full_res = *full.residency();
    assert_eq!(full_res.host_dense_ffn_layers, 0);
    assert!(full_res.device_dense_ffn_layers >= 2);

    // Compute exact non-FFN resident bytes so we can pick a budget that keeps
    // half the dense FFNs on GPU and offloads the rest to host memory.
    let mut inst = loader::load_model(&path, 64, &LoadOptions::default()).expect("load inst");
    inst.max_context = 64;
    let no_moe = vec![false; inst.layers.len()];
    let no_dense = vec![false; inst.layers.len()];
    let base_matrices = planned_weight_bytes_inner(
        &inst,
        false,
        false,
        false,
        &no_moe,
        &no_moe,
        Some(&no_dense),
    )
    .expect("base matrices");
    let full_matrices = planned_weight_bytes_with(&inst, false, &no_moe, &no_moe).expect("full");
    let all_ffn_bytes = full_matrices.saturating_sub(base_matrices);
    let partial_budget = full_res.total_needed.saturating_sub(all_ffn_bytes / 2);

    let prompt = [3u32, 7, 11, 5, 2, 9];
    let full_prefill = full.prefill(&prompt).expect("full prefill");
    let full_next = full.forward_token(4).expect("full decode");
    let full_wrong = full.forward_token(12).expect("wrong token");
    drop(full);

    let split_opts = DeviceOptions {
        max_context: 64,
        vram_budget: Some(partial_budget),
        graph_replay: true,
        ..DeviceOptions::default()
    };
    let mut split =
        DeviceModel::load(Cuda::new().expect("cuda"), &path, &split_opts).expect("split gpu load");
    let split_res = *split.residency();
    assert!(
        split_res.device_dense_ffn_layers > 0 && split_res.host_dense_ffn_layers > 0,
        "expected partial dense FFN split (both GPU and host layers) under budget {partial_budget}, got {split_res:?}"
    );
    assert!(
        split_res.host_weight_bytes > 0,
        "expected non-zero host_weight_bytes, got {split_res:?}"
    );
    let split_prefill = split.prefill(&prompt).expect("split prefill");
    let split_next = split.forward_token(4).expect("split decode");
    // Step past token-graph warmup so HostDense layers would fail with CUDA 900/901 if unguarded.
    for tok in [1u32, 2, 3] {
        let _ = split.forward_token(tok).expect("split multi-step decode");
    }
    assert!(
        split.graph_stats().fallback_reasons.is_empty(),
        "HostDense layers must bypass whole-token graph capture: {:?}",
        split.graph_stats().fallback_reasons
    );

    let rel = |got: &[f32], want: &[f32]| -> f32 {
        let scale = want.iter().fold(0.0f32, |m, v| m.max(v.abs())).max(1e-30);
        mantle_testkit::max_abs_diff_checked(got, want, "logits") / scale
    };
    let prefill_err = rel(&split_prefill, &full_prefill);
    let decode_err = rel(&split_next, &full_next);
    let wrong_err = rel(&split_next, &full_wrong);
    eprintln!(
        "dense_ffn_offload (dev={}, host={}): prefill_err={prefill_err:.2e}, decode_err={decode_err:.2e}, wrong_tok_err={wrong_err:.2e}",
        split_res.device_dense_ffn_layers, split_res.host_dense_ffn_layers
    );
    assert!(prefill_err < 1e-4, "prefill mismatch: {prefill_err:.2e}");
    assert!(decode_err < 1e-4, "decode mismatch: {decode_err:.2e}");
    assert!(
        wrong_err > 1e-2,
        "wrong token did not discriminate ({wrong_err:.2e})"
    );
}

#[test]
fn native_halves_with_shared_output_gate_runs_on_device() {
    use mantle_engine::forward::{moe_block, moe_block_seq, moe_scratch_widths};
    use mantle_engine::model::NativeExpertMat;
    use mantle_engine::runtime::{
        MoEActivation, MoEExperts, MoELayer, MoEShared, StackedExperts, StackedMat, StackedRows,
    };
    use mantle_ops::routing::RouterScore;
    use mcf::ExpertFormat;

    let Ok(cuda) = Cuda::new() else {
        return;
    };
    let _guard = mantle_testkit::gpu_lock();
    let blas = crate::Blas::new(&cuda).expect("blas");

    let (experts, top_k, hidden, width, shared_w, n) =
        (4usize, 2usize, 64usize, 32usize, 24usize, 6usize);
    let f32_mat = |rows: usize, cols: usize, scale: f32, salt: usize| -> Weight {
        let vals: Vec<f32> = (0..rows * cols)
            .map(|i| (((i * 13 + salt) % 37) as f32 * 0.05 - 0.9) * scale)
            .collect();
        let bytes: Vec<u8> = vals.iter().flat_map(|v| v.to_le_bytes()).collect();
        Weight::Dense {
            name: "w".into(),
            mat: Mat::from_owned(rows, cols, ModelDType::F32, bytes).expect("mat"),
        }
    };
    let gu_raw = mcf::encode_native_experts(
        ExpertFormat::NvFp4,
        &[experts as u64, (2 * width) as u64, hidden as u64],
        &(0..experts * 2 * width * hidden / 2)
            .map(|i| ((i.wrapping_mul(31) ^ 0xA5) & 0xFF) as u8)
            .collect::<Vec<_>>(),
        &(0..experts * 2 * width * hidden / 16)
            .map(|i| 0x26 + (i % 6) as u8)
            .collect::<Vec<_>>(),
        Some(
            &(0..experts)
                .map(|e| 0.9 + 0.05 * e as f32)
                .collect::<Vec<_>>(),
        ),
    )
    .expect("gu");
    let dn_raw = mcf::encode_native_experts(
        ExpertFormat::NvFp4,
        &[experts as u64, hidden as u64, width as u64],
        &(0..experts * hidden * width / 2)
            .map(|i| ((i.wrapping_mul(47) ^ 0x3F) & 0xFF) as u8)
            .collect::<Vec<_>>(),
        &(0..experts * hidden * width / 16)
            .map(|i| 0x30 + (i % 9) as u8)
            .collect::<Vec<_>>(),
        Some(
            &(0..experts)
                .map(|e| 0.75 + 0.05 * e as f32)
                .collect::<Vec<_>>(),
        ),
    )
    .expect("dn");

    let moe = MoELayer {
        router: f32_mat(experts, hidden, 0.25, 3),
        expert_bias: LoadedVec {
            name: String::new(),
            dtype: ModelDType::F32,
            values: vec![0.0; experts],
        },
        shared: Some(MoEShared {
            up: f32_mat(shared_w, hidden, 0.2, 5),
            gate: f32_mat(shared_w, hidden, 0.2, 7),
            down: f32_mat(hidden, shared_w, 0.2, 11),
            output_gate: Some(f32_mat(1, hidden, 0.3, 17)),
            intermediate: shared_w,
        }),
        experts: MoEExperts::Stacked(Box::new(StackedExperts {
            gate_up: StackedMat::Native(
                NativeExpertMat::from_owned(
                    ModelDType::NVFP4,
                    [experts, 2 * width, hidden],
                    gu_raw,
                )
                .expect("gu mat"),
            ),
            down: StackedMat::Native(
                NativeExpertMat::from_owned(ModelDType::NVFP4, [experts, hidden, width], dn_raw)
                    .expect("dn mat"),
            ),
            experts,
            intermediate: width,
            rows: StackedRows::Halves,
            gate_up_name: String::new(),
            down_name: String::new(),
        })),
        activation: MoEActivation::Silu,
        router_score: RouterScore::Softmax,
        top_k,
        route_scale: 1.0,
        norm_eps: 0.0,
    };

    assert!(super::supports_device_moe(&moe, hidden));
    let mut cache = super::WeightCache::default();
    let mut dev =
        super::looped::NativeRoutedFfn::from_moe(&cuda, &moe, hidden, &mut cache).expect("native");
    assert!(dev.shared.is_some());

    let xs: Vec<f32> = (0..n * hidden)
        .map(|i| ((i * 17 + 1) % 29) as f32 * 0.07 - 0.95)
        .collect();
    let mut want = vec![0.0f32; n * hidden];
    moe_block_seq(&moe, hidden, &xs, &mut want).expect("cpu seq");

    // Verify decode (`n = 1`) and batch (`n = 6`).
    let d_x0 = cuda.alloc_from(&xs[..hidden]).expect("x0");
    let mut d_y0 = cuda.alloc_f32(hidden).expect("y0");
    dev.run(&cuda, &blas, super::Int8Decode::Exact, &d_x0, &mut d_y0)
        .expect("dev decode");
    let mut got0 = vec![0.0f32; hidden];
    d_y0.download(&cuda, &mut got0).expect("dl0");

    let (act_w, gu_w) = moe_scratch_widths(&moe);
    let (mut q16, mut qs) = (Vec::new(), Vec::new());
    let (mut l_buf, mut i_buf, mut w_buf) = (vec![0.0; experts], vec![0; top_k], vec![0.0; top_k]);
    let (mut gu_b, mut act_b, mut eo_b) = (vec![0.0; gu_w], vec![0.0; act_w], vec![0.0; hidden]);
    let (mut up_b, mut g_b) = (vec![0.0; act_w], vec![0.0; act_w]);
    let mut cpu_tok = vec![0.0f32; hidden];
    {
        let mut scratch = mantle_engine::forward::MoeScratch {
            logits: &mut l_buf,
            indices: &mut i_buf,
            weights: &mut w_buf,
            out: &mut cpu_tok,
            gate_up: &mut gu_b,
            act: &mut act_b,
            expert_out: &mut eo_b,
            up: &mut up_b,
            gate: &mut g_b,
        };
        moe_block(&moe, hidden, &xs[..hidden], &mut q16, &mut qs, &mut scratch)
            .expect("cpu decode");
    }
    let err0 = mantle_testkit::max_abs_diff_checked(&got0, &cpu_tok, "native decode");
    assert!(err0 < 1e-4, "native Halves+shared decode diff {err0:.2e}");

    let gemm = super::prefill::Gemm::new(&cuda, &blas, super::MmaTerms::One);
    let mut batch_scratch = super::MoeBatchScratch::default();
    let d_xs = cuda.alloc_from(&xs).expect("xs");
    let mut d_ys = cuda.alloc_f32(n * hidden).expect("ys");
    dev.run_batch(&gemm, &mut batch_scratch, &d_xs, &mut d_ys, n)
        .expect("dev batch");
    let mut got_batch = vec![0.0f32; n * hidden];
    d_ys.download(&cuda, &mut got_batch).expect("dl batch");
    let errb = mantle_testkit::max_abs_diff_checked(&got_batch, &want, "native batch");
    let mut wrong_want = vec![0.0f32; n * hidden];
    let wrong_xs: Vec<f32> = xs.iter().map(|v| -v).collect();
    moe_block_seq(&moe, hidden, &wrong_xs, &mut wrong_want).expect("wrong seq");
    let wrong_err = mantle_testkit::max_abs_diff_checked(&got_batch, &wrong_want, "wrong");
    assert!(errb < 1e-4, "native Halves+shared batch diff {errb:.2e}");
    assert!(
        wrong_err > 1e-2,
        "native Halves+shared batch failed discrimination ({wrong_err:.2e})"
    );
}

#[test]
fn ple_continuous_batching_matches_single_sequence_runs() {
    let Ok(cuda) = Cuda::new() else {
        eprintln!("skip: no CUDA device");
        return;
    };
    let _gpu_guard = mantle_testkit::gpu_lock();

    let det_weight = |name: &str, rows: usize, cols: usize, salt: usize| -> Weight {
        let mut raw = Vec::with_capacity(rows * cols * 4);
        for i in 0..rows * cols {
            let v = (((i * 19 + salt * 7 + 3) % 31) as f32 - 15.0) * 0.03;
            raw.extend_from_slice(&v.to_le_bytes());
        }
        let mat = Mat::from_owned(rows, cols, ModelDType::F32, raw).expect("mat");
        Weight::Dense {
            name: name.to_string(),
            mat,
        }
    };
    let det_vec = |name: &str, len: usize, salt: usize| -> LoadedVec {
        let values: Vec<f32> = (0..len)
            .map(|i| 0.8 + (((i * 11 + salt * 5) % 13) as f32) * 0.04)
            .collect();
        LoadedVec {
            name: name.to_string(),
            dtype: ModelDType::F32,
            values,
        }
    };

    let build_ple_instance = || {
        let mut inst = supported_instance_with_heads(2, 2, 16);
        let hidden = inst.config.embedding_length;
        let vocab = inst.config.vocab_size;
        let ffn = inst.config.ffn_length;
        let q_dim = inst.max_q_dim;
        let kv_stride = inst.max_kv_stride;
        let ple_hidden = 16usize;

        inst.embeddings = det_weight("embed_tokens", vocab, hidden, 1);
        inst.output = det_weight("lm_head", vocab, hidden, 2);
        inst.head_input =
            mantle_engine::runtime::HeadInput::Norm(det_vec("output_norm", hidden, 3));
        inst.per_layer_inputs = Some(mantle_engine::runtime::PerLayerInputs {
            embeddings: det_weight("embed_tokens_per_layer", vocab, ple_hidden, 4),
            projection: det_weight("per_layer_model_projection", ple_hidden, hidden, 5),
            projection_norm: det_vec("per_layer_projection_norm", ple_hidden, 6),
            hidden_size: ple_hidden,
            layer_count: 1,
            embedding_scale: 1.25,
            projection_scale: 0.5,
            input_scale: std::f32::consts::FRAC_1_SQRT_2,
        });

        let layer = &mut inst.layers[0];
        layer.round_activations_bf16 = true;
        layer.layer_scale = 0.9;
        layer.wq = Some(det_weight("layers.0.wq", q_dim, hidden, 10));
        layer.wk = Some(det_weight("layers.0.wk", kv_stride, hidden, 11));
        layer.wv = Some(det_weight("layers.0.wv", kv_stride, hidden, 12));
        layer.wo = Some(det_weight("layers.0.wo", hidden, q_dim, 13));
        layer.ffn_up = Some(det_weight("layers.0.ffn_up", ffn, hidden, 14));
        layer.ffn_gate = Some(det_weight("layers.0.ffn_gate", ffn, hidden, 15));
        layer.ffn_down = Some(det_weight("layers.0.ffn_down", hidden, ffn, 16));
        layer.post_attn_norm = Some(det_vec("layers.0.post_attn_norm", hidden, 17));
        layer.post_ffn_norm = Some(det_vec("layers.0.post_ffn_norm", hidden, 18));
        layer.per_layer_input = Some(mantle_engine::runtime::PerLayerInputLayer {
            input_gate: det_weight("layers.0.ple.gate", ple_hidden, hidden, 19),
            projection: det_weight("layers.0.ple.proj", hidden, ple_hidden, 20),
            post_norm: det_vec("layers.0.ple.post_norm", hidden, 21),
        });
        inst
    };

    let opts = DeviceOptions::default();
    let prompts: [Vec<u32>; 3] = [vec![1, 2, 3], vec![4, 5, 6, 7, 8], vec![9, 10, 11, 12]];
    let next_toks: [u32; 3] = [13, 14, 15];

    let mut ref_model =
        DeviceModel::from_instance(cuda, build_ple_instance(), &opts).expect("ref ple model");
    let mut want = Vec::new();
    for (prompt, &tok) in prompts.iter().zip(&next_toks) {
        ref_model.reset().expect("reset");
        ref_model.prefill(prompt).expect("ref prefill");
        want.push(ref_model.forward_token(tok).expect("ref forward"));
    }
    drop(ref_model);

    let mut batch_model =
        DeviceModel::from_instance(Cuda::new().expect("CUDA"), build_ple_instance(), &opts)
            .expect("batch ple model");
    assert!(
        batch_model.supports_continuous_batch(),
        "PLE model without shared-KV suffix must support continuous batching"
    );
    let mut seqs: Vec<super::DeviceSequenceState> = (0..prompts.len())
        .map(|_| super::DeviceSequenceState::new(&batch_model).expect("seq"))
        .collect();
    for (seq, prompt) in seqs.iter_mut().zip(&prompts) {
        batch_model
            .prefill_sequence(seq, prompt)
            .expect("prefill seq");
    }
    let mut refs: Vec<&mut super::DeviceSequenceState> = seqs.iter_mut().collect();
    let got = batch_model
        .step_batch(&mut refs, &next_toks)
        .expect("step_batch ple");
    for i in 0..prompts.len() {
        let scale = want[i]
            .iter()
            .fold(0.0f32, |m, v| m.max(v.abs()))
            .max(1e-30);
        let rel = mantle_testkit::max_abs_diff_checked(&got[i], &want[i], "ple logits") / scale;
        let wrong = mantle_testkit::max_abs_diff_checked(
            &got[i],
            &want[(i + 1) % prompts.len()],
            "ple wrong seq",
        ) / scale;
        assert!(
            wrong > 1e-2,
            "PLE batch seq {i} discrimination too small ({wrong:.3e})"
        );
        assert!(
            rel < 5e-3,
            "PLE batch seq {i} rel diff {rel:.3e} (wrong {wrong:.3e})"
        );
    }
}

#[test]
fn shared_kv_ple_continuous_batch_matches_serial_decode() {
    let _gpu = mantle_testkit::gpu_lock();
    let Ok(_) = Cuda::new() else {
        eprintln!("skip: no CUDA device");
        return;
    };

    let det_weight = |name: &str, rows: usize, cols: usize, seed: usize| -> Weight {
        let mut raw = Vec::with_capacity(rows * cols * 2);
        for i in 0..rows * cols {
            let v = (((i * 73 + seed * 131 + 17) % 97) as f32 - 48.0) / 160.0;
            let bf16 = (v.to_bits() >> 16) as u16;
            raw.extend_from_slice(&bf16.to_le_bytes());
        }
        Weight::Dense {
            name: name.to_string(),
            mat: mantle_engine::model::Mat::from_owned_raw(rows, cols, ModelDType::BF16, raw)
                .expect("bf16 mat"),
        }
    };
    let det_vec = |name: &str, len: usize, seed: usize| -> LoadedVec {
        let values: Vec<f32> = (0..len)
            .map(|i| 0.8 + (((i * 29 + seed * 43) % 41) as f32) / 100.0)
            .collect();
        LoadedVec {
            name: name.to_string(),
            dtype: ModelDType::F32,
            values,
        }
    };

    let build_gemma_shared_kv = || {
        // 4 layers: L0 sliding ring KV, L1 full KV (value_from_key + v_norm),
        // L2 shared-KV consumer of L0, L3 shared-KV consumer of L1.
        let mut inst = supported_instance_with_heads(2, 2, 32);
        let hidden = inst.config.embedding_length;
        let vocab = inst.config.vocab_size;
        let ffn = inst.config.ffn_length;
        let q_dim = inst.max_q_dim;
        let kv_stride = inst.max_kv_stride;
        let ple_hidden = 16usize;
        let layer_count = 4usize;

        inst.config.block_count = layer_count;
        inst.config.head_count_kv = vec![2; layer_count];
        inst.config.layer_types = vec![
            "sliding_attention".into(),
            "full_attention".into(),
            "sliding_attention".into(),
            "full_attention".into(),
        ];
        inst.embeddings = det_weight("embed_tokens", vocab, hidden, 1);
        inst.output = det_weight("lm_head", vocab, hidden, 2);
        inst.head_input =
            mantle_engine::runtime::HeadInput::Norm(det_vec("output_norm", hidden, 3));
        inst.per_layer_inputs = Some(mantle_engine::runtime::PerLayerInputs {
            embeddings: det_weight("embed_tokens_per_layer", vocab, ple_hidden * layer_count, 4),
            projection: det_weight(
                "per_layer_model_projection",
                ple_hidden * layer_count,
                hidden,
                5,
            ),
            projection_norm: det_vec("per_layer_projection_norm", ple_hidden, 6),
            hidden_size: ple_hidden,
            layer_count,
            embedding_scale: 1.25,
            projection_scale: 0.5,
            input_scale: std::f32::consts::FRAC_1_SQRT_2,
        });

        inst.layers.clear();
        for idx in 0..layer_count {
            let mut layer = supported_instance_with_heads(2, 2, 32)
                .layers
                .pop()
                .expect("template layer");
            let base = (idx + 1) * 30;
            layer.round_activations_bf16 = true;
            layer.layer_scale = 0.85 + 0.03 * (idx as f32);
            layer.attn_type = inst.config.layer_types[idx].clone();
            layer.attn_window = if idx % 2 == 0 { 4 } else { 0 };
            layer.attn_cache = if idx < 2 {
                AttnCache::new(
                    KvDtype::F16,
                    if idx == 0 { 4 } else { inst.max_context },
                    kv_stride,
                )
            } else {
                AttnCache::new(KvDtype::F16, 0, 0)
            };
            layer.shared_kv_source = if idx >= 2 { Some(idx - 2) } else { None };
            layer.value_from_key = idx == 1 || idx == 3;
            layer.apply_v_norm = idx == 1;
            layer.wq = Some(det_weight(&format!("L{idx}.wq"), q_dim, hidden, base + 1));
            layer.wk = Some(det_weight(
                &format!("L{idx}.wk"),
                kv_stride,
                hidden,
                base + 2,
            ));
            layer.wv = (!layer.value_from_key)
                .then(|| det_weight(&format!("L{idx}.wv"), kv_stride, hidden, base + 3));
            layer.wo = Some(det_weight(&format!("L{idx}.wo"), hidden, q_dim, base + 4));
            layer.ffn_up = Some(det_weight(&format!("L{idx}.up"), ffn, hidden, base + 5));
            layer.ffn_gate = Some(det_weight(&format!("L{idx}.gate"), ffn, hidden, base + 6));
            layer.ffn_down = Some(det_weight(&format!("L{idx}.down"), hidden, ffn, base + 7));
            layer.post_attn_norm = Some(det_vec(&format!("L{idx}.post_attn"), hidden, base + 8));
            layer.post_ffn_norm = Some(det_vec(&format!("L{idx}.post_ffn"), hidden, base + 9));
            layer.per_layer_input = Some(mantle_engine::runtime::PerLayerInputLayer {
                input_gate: det_weight(&format!("L{idx}.ple.gate"), ple_hidden, hidden, base + 10),
                projection: det_weight(&format!("L{idx}.ple.proj"), hidden, ple_hidden, base + 11),
                post_norm: det_vec(&format!("L{idx}.ple.norm"), hidden, base + 12),
            });
            inst.layers.push(layer);
        }
        inst
    };

    let prompts: [Vec<u32>; 3] = [
        vec![1, 2, 3],
        vec![4, 5, 6, 7, 8, 9], // wraps the window=4 sliding ring
        vec![10, 11, 12, 13],
    ];
    let step_toks: [[u32; 3]; 2] = [[14, 15, 16], [17, 18, 19]];

    for kv_type in [DeviceKvType::F16, DeviceKvType::Q8, DeviceKvType::Fp4] {
        let opts = DeviceOptions {
            kv_type,
            ..DeviceOptions::default()
        };
        let mut ref_model =
            DeviceModel::from_instance(Cuda::new().expect("CUDA"), build_gemma_shared_kv(), &opts)
                .expect("ref gemma shared-kv");
        let mut want = vec![Vec::new(); prompts.len()];
        for s in 0..prompts.len() {
            ref_model.reset().expect("reset");
            ref_model.prefill(&prompts[s]).expect("ref prefill");
            for step in &step_toks {
                want[s] = ref_model.forward_token(step[s]).expect("ref forward");
            }
        }
        drop(ref_model);

        let mut batch_model =
            DeviceModel::from_instance(Cuda::new().expect("CUDA"), build_gemma_shared_kv(), &opts)
                .expect("batch gemma shared-kv");
        assert!(
            batch_model.supports_continuous_batch(),
            "shared-KV PLE model ({kv_type:?}) must support continuous batching"
        );
        let mut seqs: Vec<super::DeviceSequenceState> = (0..prompts.len())
            .map(|_| super::DeviceSequenceState::new(&batch_model).expect("seq"))
            .collect();
        for (seq, prompt) in seqs.iter_mut().zip(&prompts) {
            batch_model
                .prefill_sequence(seq, prompt)
                .expect("prefill seq");
        }
        let mut got = Vec::new();
        for step in &step_toks {
            let mut refs: Vec<&mut super::DeviceSequenceState> = seqs.iter_mut().collect();
            got = batch_model
                .step_batch(&mut refs, step)
                .expect("step_batch shared-KV PLE");
        }
        for i in 0..prompts.len() {
            let scale = want[i]
                .iter()
                .fold(0.0f32, |m, v| m.max(v.abs()))
                .max(1e-30);
            let rel =
                mantle_testkit::max_abs_diff_checked(&got[i], &want[i], "shared-kv logits") / scale;
            let wrong = mantle_testkit::max_abs_diff_checked(
                &got[i],
                &want[(i + 1) % prompts.len()],
                "shared-kv wrong seq",
            ) / scale;
            assert!(
                wrong > 1e-2,
                "shared-KV PLE ({kv_type:?}) seq {i} discrimination too small ({wrong:.3e})"
            );
            assert!(
                rel < 5e-3,
                "shared-KV PLE ({kv_type:?}) seq {i} rel diff {rel:.3e} (wrong {wrong:.3e})"
            );
        }
    }
}

#[test]
fn host_routed_online_ema_migration_preserves_decode_parity() {
    let _gpu = mantle_testkit::gpu_lock();
    let cuda = match Cuda::new() {
        Ok(c) => c,
        Err(e) if e.is_unavailable() => {
            mantle_testkit::skip!("skipping EMA migration test: {e}");
            return;
        }
        Err(e) => panic!("CUDA init failed: {e}"),
    };
    let blas = super::Blas::new(&cuda).expect("cuBLAS");
    let hidden = 64usize;
    let width = 64usize;
    let experts = 6usize;
    let top_k = 2usize;
    let pool_cap = 2usize;

    let mut moe = synthetic_stacked_nq4_moe(hidden, width, experts, top_k);
    // Make each expert's router row a unit selector on coordinate `e` so we can
    // steer routing deterministically across decode steps.
    let mut router_bytes = Vec::with_capacity(experts * hidden * 4);
    for e in 0..experts {
        for c in 0..hidden {
            let v = if c == e { 4.0f32 } else { 0.0f32 };
            router_bytes.extend_from_slice(&v.to_le_bytes());
        }
    }
    let router_mat =
        Mat::from_owned(experts, hidden, ModelDType::F32, router_bytes).expect("router mat");
    moe.router = Weight::Dense {
        name: "router".to_string(),
        mat: router_mat,
    };

    let mut cache = super::WeightCache::default();
    let mut pooled = super::HostRoutedFfn::new(
        &cuda,
        moe.clone(),
        hidden,
        false,
        false,
        pool_cap,
        &mut cache,
    )
    .expect("pooled");
    let mut cpu =
        super::HostRoutedFfn::new(&cuda, moe, hidden, false, false, 0, &mut cache).expect("cpu");

    // Seed prefill counts so experts 0 and 1 start resident in the GPU pool.
    pooled.pool.as_mut().expect("pool").counts = vec![4, 3, 0, 0, 0, 0];

    let mut x = vec![0.15f32; hidden];
    x[2] = 4.0;
    x[3] = 3.5;
    let norm_dev = cuda.alloc_from(&x).expect("norm_dev");
    let mut pooled_proj = cuda.alloc_f32(hidden).expect("pooled_proj");
    let mut cpu_proj = cuda.alloc_f32(hidden).expect("cpu_proj");

    let steps = 24usize;
    for step in 0..steps {
        pooled
            .run_with_shared(
                &cuda,
                &blas,
                super::Int8Decode::Fast,
                &norm_dev,
                &mut pooled_proj,
            )
            .expect("pooled decode");
        cpu.run_with_shared(
            &cuda,
            &blas,
            super::Int8Decode::Fast,
            &norm_dev,
            &mut cpu_proj,
        )
        .expect("cpu decode");
        let mut got = vec![0.0f32; hidden];
        let mut want = vec![0.0f32; hidden];
        pooled_proj.download(&cuda, &mut got).expect("dl pooled");
        cpu_proj.download(&cuda, &mut want).expect("dl cpu");
        let diff = mantle_testkit::max_abs_diff_checked(&got, &want, "ema migration decode");
        let scale = want.iter().fold(0.0f32, |m, v| m.max(v.abs()));
        assert!(scale > 1e-3, "step {step}: scale too small ({scale:.2e})");
        assert!(
            diff < 2e-2 * scale,
            "step {step}: diff {diff:.2e} vs scale {scale:.2e}"
        );
    }

    let pool = pooled.pool.as_ref().expect("pool");
    assert_eq!(pool.gpu_slots + pool.cpu_slots, steps * top_k);
    assert!(pool.tracker.migrations > 0, "expected online migration");
    assert!(pool.gpu_slots > 0, "migrated expert must serve GPU slots");
    assert!(
        pool.table.is_resident(2) || pool.table.is_resident(3),
        "rising experts 2/3 must be promoted into the GPU pool"
    );
}

#[test]
fn host_routed_lookahead_prefetch_and_batch_prestaging_preserve_parity() {
    let _gpu = mantle_testkit::gpu_lock();
    let cuda = match Cuda::new() {
        Ok(c) => c,
        Err(e) if e.is_unavailable() => {
            mantle_testkit::skip!("skipping lookahead prefetch test: {e}");
            return;
        }
        Err(e) => panic!("CUDA init failed: {e}"),
    };
    let blas = super::Blas::new(&cuda).expect("cuBLAS");
    let hidden = 64usize;
    let width = 64usize;
    let experts = 6usize;
    let top_k = 2usize;
    let pool_cap = 2usize;

    let mut moe = synthetic_stacked_nq4_moe(hidden, width, experts, top_k);
    let mut router_bytes = Vec::with_capacity(experts * hidden * 4);
    for e in 0..experts {
        for c in 0..hidden {
            let v = if c == e { 4.0f32 } else { 0.0f32 };
            router_bytes.extend_from_slice(&v.to_le_bytes());
        }
    }
    let router_mat =
        Mat::from_owned(experts, hidden, ModelDType::F32, router_bytes).expect("router mat");
    moe.router = Weight::Dense {
        name: "router".to_string(),
        mat: router_mat,
    };

    let mut cache = super::WeightCache::default();
    let mut pooled = super::HostRoutedFfn::new(
        &cuda,
        moe.clone(),
        hidden,
        false,
        false,
        pool_cap,
        &mut cache,
    )
    .expect("pooled");
    let mut cpu =
        super::HostRoutedFfn::new(&cuda, moe, hidden, false, false, 0, &mut cache).expect("cpu");

    // 1. Cold-pool lookahead prefetch pre-stages [2, 3] ahead of decode.
    {
        let super::HostRoutedFfn { block, pool, .. } = &mut pooled;
        let pool = pool.as_mut().expect("pool");
        let staged = pool
            .prefetch_experts(&cuda, block, hidden, &[2, 2, 3, 3, 0])
            .expect("prefetch_experts");
        assert!(staged, "cold pool must pre-stage lookahead experts");
        assert!(pool.table.is_hot());
        assert!(pool.table.is_resident(2) && pool.table.is_resident(3));

        // Cooldown blocks immediate replacement by [4, 5].
        let blocked = pool
            .prefetch_experts(&cuda, block, hidden, &[4, 4, 4, 5, 5, 5])
            .expect("cooldown prefetch");
        assert!(!blocked, "cooldown must prevent thrashing");
        assert!(pool.table.is_resident(2) && pool.table.is_resident(3));
    }

    let mut x_23 = vec![0.15f32; hidden];
    x_23[2] = 4.0;
    x_23[3] = 3.5;
    let norm_23 = cuda.alloc_from(&x_23).expect("norm_23");
    let mut pooled_proj = cuda.alloc_f32(hidden).expect("pooled_proj");
    let mut cpu_proj = cuda.alloc_f32(hidden).expect("cpu_proj");
    pooled
        .run_with_shared(
            &cuda,
            &blas,
            super::Int8Decode::Fast,
            &norm_23,
            &mut pooled_proj,
        )
        .expect("pooled decode 23");
    cpu.run_with_shared(
        &cuda,
        &blas,
        super::Int8Decode::Fast,
        &norm_23,
        &mut cpu_proj,
    )
    .expect("cpu decode 23");
    let mut got = vec![0.0f32; hidden];
    let mut want = vec![0.0f32; hidden];
    pooled_proj.download(&cuda, &mut got).expect("dl pooled");
    cpu_proj.download(&cuda, &mut want).expect("dl cpu");
    let diff = mantle_testkit::max_abs_diff_checked(&got, &want, "prefetch decode parity");
    let scale = want.iter().fold(0.0f32, |m, v| m.max(v.abs()));
    assert!(scale > 1e-3);
    assert!(diff < 2e-2 * scale, "diff {diff:.2e} vs scale {scale:.2e}");
    {
        let pool = pooled.pool.as_ref().expect("pool");
        assert_eq!(pool.gpu_slots, top_k, "pre-staged experts must serve GPU");
        assert_eq!(pool.cpu_slots, 0);
    }

    // 2. Streaming prefill batch (`n > SMALL_BATCH_DIRECT_MAX`) routing to
    // [4, 5] streams through the shared arena, updates HotSetTracker, and
    // leaves the warm [2, 3] decode pool resident and untouched.
    let n = crate::moe::SMALL_BATCH_DIRECT_MAX + 1;
    let mut batch_xs = Vec::with_capacity(n * hidden);
    for _ in 0..n {
        let mut row = vec![0.15f32; hidden];
        row[4] = 4.0;
        row[5] = 3.5;
        batch_xs.extend_from_slice(&row);
    }
    let norm_batch = cuda.alloc_from(&batch_xs).expect("norm_batch");
    let mut pooled_out = cuda.alloc_f32(n * hidden).expect("pooled_out");
    let mut cpu_out = cuda.alloc_f32(n * hidden).expect("cpu_out");
    let gemm = super::prefill::Gemm::new(&cuda, &blas, super::MmaTerms::One);
    let mut pooled_scratch = super::MoeBatchScratch::default();
    let mut cpu_scratch = super::MoeBatchScratch::default();
    pooled
        .run_batch_streamed(
            &gemm,
            &mut pooled_scratch,
            &norm_batch,
            &mut pooled_out,
            n,
            true,
        )
        .expect("pooled batch");
    cpu.run_batch_with_shared(&gemm, &mut cpu_scratch, &norm_batch, &mut cpu_out, n)
        .expect("cpu batch");
    let mut got_batch = vec![0.0f32; n * hidden];
    let mut want_batch = vec![0.0f32; n * hidden];
    pooled_out
        .download(&cuda, &mut got_batch)
        .expect("dl pooled batch");
    cpu_out
        .download(&cuda, &mut want_batch)
        .expect("dl cpu batch");
    let diff_b = mantle_testkit::max_abs_diff_checked(&got_batch, &want_batch, "batch parity");
    let scale_b = want_batch.iter().fold(0.0f32, |m, v| m.max(v.abs()));
    assert!(scale_b > 1e-3);
    assert!(
        diff_b < 2e-2 * scale_b,
        "batch diff {diff_b:.2e} vs scale {scale_b:.2e}"
    );
    {
        let pool = pooled.pool.as_ref().expect("pool");
        assert!(
            pool.table.is_hot(),
            "shared-arena prefill must preserve warm decode hot pool"
        );
        assert!(
            pool.table.is_resident(2) && pool.table.is_resident(3),
            "prefill must not evict resident [2, 3] hot experts"
        );
        assert_eq!(pool.counts[4], n as u64);
        assert_eq!(pool.counts[5], n as u64);
    }

    // Subsequent decode on [2, 3] still hits the preserved GPU hot pool
    // immediately without re-uploading.
    pooled
        .run_with_shared(
            &cuda,
            &blas,
            super::Int8Decode::Fast,
            &norm_23,
            &mut pooled_proj,
        )
        .expect("pooled decode 23 post-prefill");
    cpu.run_with_shared(
        &cuda,
        &blas,
        super::Int8Decode::Fast,
        &norm_23,
        &mut cpu_proj,
    )
    .expect("cpu decode 23 post-prefill");
    pooled_proj
        .download(&cuda, &mut got)
        .expect("dl pooled 23 post");
    cpu_proj.download(&cuda, &mut want).expect("dl cpu 23 post");
    let diff_23 = mantle_testkit::max_abs_diff_checked(&got, &want, "post-prefill warm decode");
    let scale_23 = want.iter().fold(0.0f32, |m, v| m.max(v.abs()));
    assert!(scale_23 > 1e-3);
    assert!(diff_23 < 2e-2 * scale_23);
    {
        let pool = pooled.pool.as_ref().expect("pool");
        assert!(pool.table.is_hot());
        assert!(pool.table.is_resident(2) && pool.table.is_resident(3));
        assert_eq!(pool.gpu_slots, 2 * top_k);
        assert_eq!(pool.cpu_slots, 0);
    }

    // Decode on [4, 5] preserves full parity via CPU fallback while cold.
    let norm_45 = cuda.alloc_from(&batch_xs[..hidden]).expect("norm_45");
    pooled
        .run_with_shared(
            &cuda,
            &blas,
            super::Int8Decode::Fast,
            &norm_45,
            &mut pooled_proj,
        )
        .expect("pooled decode 45");
    cpu.run_with_shared(
        &cuda,
        &blas,
        super::Int8Decode::Fast,
        &norm_45,
        &mut cpu_proj,
    )
    .expect("cpu decode 45");
    pooled_proj.download(&cuda, &mut got).expect("dl pooled 45");
    cpu_proj.download(&cuda, &mut want).expect("dl cpu 45");
    let diff_45 = mantle_testkit::max_abs_diff_checked(&got, &want, "post-batch decode parity");
    let scale_45 = want.iter().fold(0.0f32, |m, v| m.max(v.abs()));
    assert!(scale_45 > 1e-3);
    assert!(diff_45 < 2e-2 * scale_45);
}

fn synthetic_vision_fixture(
    text_hidden_size: usize,
) -> (
    mantle_engine::vision::VisionConfig,
    mantle_engine::vision::VisionTower,
) {
    use mantle_engine::vision::{VisionConfig, VisionTowerKind};
    use mantle_ops::vision::PreprocessConfig;

    let hidden = 16usize;
    let intermediate = 32usize;
    let heads = 4usize;
    let kv_heads = 2usize;
    let head_dim = hidden / heads;
    let q_dim = heads * head_dim;
    let kv_dim = kv_heads * head_dim;
    let conv_k = 3usize;
    let patch_size = 2usize;
    let merge = 2usize;
    let temporal = 1usize;
    let in_channels = 3usize;
    let patch_dim = in_channels * temporal * patch_size * patch_size;
    let downsample = 2usize;
    let proj_hidden = 24usize;

    let cfg = VisionConfig {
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
            in_channels,
            patch_size,
            merge_size: merge,
            temporal_patch: temporal,
            image_mean: vec![0.5, 0.5, 0.5],
            image_std: vec![0.5, 0.5, 0.5],
            rescale_factor: 1.0 / 255.0,
            min_pixels: 16,
            max_pixels: 64,
            video_min_pixels: 16,
            video_max_pixels: 64,
        },
        hidden_size: hidden,
        conv_kernel_size: conv_k,
        intermediate_size: intermediate,
        num_layers: 2,
        num_heads: heads,
        num_kv_heads: kv_heads,
        head_dim,
        num_position_embeddings: 0,
        layer_types: vec!["conv".into(), "full_attention".into()],
        norm_eps: 1e-5,
        rope_theta: 10000.0,
        downsample_factor: downsample,
        projector_hidden_size: proj_hidden,
        projector_layer_norm_eps: 1e-6,
        projector_bias: true,
        text_hidden_size,
        image_token_id: 10,
        video_token_id: 11,
        vision_start_token_id: 12,
        vision_end_token_id: 13,
        video_fps: 2.0,
        uses_mrope: false,
        collapse_video_wrapper: false,
    };

    let specs: Vec<(&str, Vec<u64>, f32)> = vec![
        (
            "model.vision_tower.patchifier.weight",
            vec![hidden as u64, patch_dim as u64],
            0.15,
        ),
        (
            "model.vision_tower.embedding_norm.weight",
            vec![hidden as u64],
            0.8,
        ),
        // Layer 0: conv
        (
            "model.vision_tower.layers.0.operator_norm.weight",
            vec![hidden as u64],
            0.9,
        ),
        (
            "model.vision_tower.layers.0.conv.in_proj.weight",
            vec![(3 * hidden) as u64, hidden as u64],
            0.12,
        ),
        (
            "model.vision_tower.layers.0.conv.spatial_conv.weight",
            vec![hidden as u64, 1, conv_k as u64, conv_k as u64],
            0.18,
        ),
        (
            "model.vision_tower.layers.0.conv.out_proj.weight",
            vec![hidden as u64, hidden as u64],
            0.11,
        ),
        (
            "model.vision_tower.layers.0.ffn_norm.weight",
            vec![hidden as u64],
            0.85,
        ),
        (
            "model.vision_tower.layers.0.feed_forward.w1.weight",
            vec![intermediate as u64, hidden as u64],
            0.1,
        ),
        (
            "model.vision_tower.layers.0.feed_forward.w2.weight",
            vec![hidden as u64, intermediate as u64],
            0.1,
        ),
        (
            "model.vision_tower.layers.0.feed_forward.w3.weight",
            vec![intermediate as u64, hidden as u64],
            0.1,
        ),
        // Layer 1: full_attention
        (
            "model.vision_tower.layers.1.operator_norm.weight",
            vec![hidden as u64],
            0.95,
        ),
        (
            "model.vision_tower.layers.1.self_attn.q_proj.weight",
            vec![q_dim as u64, hidden as u64],
            0.14,
        ),
        (
            "model.vision_tower.layers.1.self_attn.k_proj.weight",
            vec![kv_dim as u64, hidden as u64],
            0.13,
        ),
        (
            "model.vision_tower.layers.1.self_attn.v_proj.weight",
            vec![kv_dim as u64, hidden as u64],
            0.12,
        ),
        (
            "model.vision_tower.layers.1.self_attn.out_proj.weight",
            vec![hidden as u64, q_dim as u64],
            0.11,
        ),
        (
            "model.vision_tower.layers.1.self_attn.q_layernorm.weight",
            vec![head_dim as u64],
            0.9,
        ),
        (
            "model.vision_tower.layers.1.self_attn.k_layernorm.weight",
            vec![head_dim as u64],
            0.9,
        ),
        (
            "model.vision_tower.layers.1.ffn_norm.weight",
            vec![hidden as u64],
            0.88,
        ),
        (
            "model.vision_tower.layers.1.feed_forward.w1.weight",
            vec![intermediate as u64, hidden as u64],
            0.1,
        ),
        (
            "model.vision_tower.layers.1.feed_forward.w2.weight",
            vec![hidden as u64, intermediate as u64],
            0.1,
        ),
        (
            "model.vision_tower.layers.1.feed_forward.w3.weight",
            vec![intermediate as u64, hidden as u64],
            0.1,
        ),
        // Projector
        (
            "model.multi_modal_projector.layer_norm.weight",
            vec![hidden as u64],
            0.92,
        ),
        (
            "model.multi_modal_projector.layer_norm.bias",
            vec![hidden as u64],
            0.05,
        ),
        (
            "model.multi_modal_projector.linear_1.weight",
            vec![
                proj_hidden as u64,
                (hidden * downsample * downsample) as u64,
            ],
            0.08,
        ),
        (
            "model.multi_modal_projector.linear_1.bias",
            vec![proj_hidden as u64],
            0.03,
        ),
        (
            "model.multi_modal_projector.linear_2.weight",
            vec![text_hidden_size as u64, proj_hidden as u64],
            0.09,
        ),
        (
            "model.multi_modal_projector.linear_2.bias",
            vec![text_hidden_size as u64],
            -0.02,
        ),
    ];

    let (cfg, tower) = write_temp_vision_mcf("lfm3", text_hidden_size, cfg, specs);
    (cfg, tower)
}

fn write_temp_vision_mcf(
    tag: &str,
    size_tag: usize,
    cfg: mantle_engine::vision::VisionConfig,
    specs: Vec<(&'static str, Vec<u64>, f32)>,
) -> (
    mantle_engine::vision::VisionConfig,
    mantle_engine::vision::VisionTower,
) {
    let owned = specs
        .into_iter()
        .map(|(n, s, sc)| (n.to_string(), s, sc))
        .collect();
    write_temp_vision_mcf_with_dtype(tag, size_tag, cfg, owned, ModelDType::F32)
}

fn write_temp_vision_mcf_with_dtype(
    tag: &str,
    size_tag: usize,
    cfg: mantle_engine::vision::VisionConfig,
    mut specs: Vec<(String, Vec<u64>, f32)>,
    matrix_dtype: ModelDType,
) -> (
    mantle_engine::vision::VisionConfig,
    mantle_engine::vision::VisionTower,
) {
    let temp_path = std::env::temp_dir().join(format!(
        "mantle-cuda-vision-fixture-{tag}-{size_tag}-{}.mcf",
        std::process::id()
    ));
    {
        let file = std::fs::OpenOptions::new()
            .create(true)
            .truncate(true)
            .read(true)
            .write(true)
            .open(&temp_path)
            .expect("create mcf");
        let mut writer = mcf::Writer::new(file).expect("writer");
        writer
            .add_flags(mcf::FLAG_TENSOR_DATA_ALIGNED64)
            .expect("flags");
        let mut sw = writer
            .begin_section(mcf::SectionType::TENSOR_DATA, 1)
            .expect("tensor data");
        let mut records = Vec::with_capacity(specs.len());
        let mut seed = 1usize;
        for (name, shape, scale) in specs.drain(..) {
            sw.align(64).expect("align");
            let data_off = sw.current_abs_offset().expect("offset");
            let count: usize = shape.iter().map(|&d| d as usize).product();
            let use_bf16 = matrix_dtype == ModelDType::BF16
                && shape.len() >= 2
                && name != "model.visual.pos_embed.weight";
            let dtype = if use_bf16 {
                ModelDType::BF16
            } else {
                ModelDType::F32
            };
            let mut bytes = Vec::with_capacity(count * if use_bf16 { 2 } else { 4 });
            for i in 0..count {
                let v = if shape.len() == 1 && name.ends_with(".weight") {
                    scale + 0.1 * ((i + seed) as f32 * 0.37).sin()
                } else {
                    scale * ((i + seed) as f32 * 0.43).cos()
                };
                if use_bf16 {
                    let bits = v.to_bits();
                    let rounded = bits.wrapping_add(0x7FFF + ((bits >> 16) & 1));
                    bytes.extend_from_slice(&((rounded >> 16) as u16).to_le_bytes());
                } else {
                    bytes.extend_from_slice(&v.to_le_bytes());
                }
            }
            seed += count;
            sw.write_all(&bytes).expect("write");
            records.push(mcf::TensorIndexRecord {
                name,
                dtype,
                shape,
                shard_index: 0,
                data_off,
                data_size: bytes.len() as u64,
            });
        }
        sw.end().expect("end tensor data");
        let index_bytes = mcf::encode_tensor_index_section(&records).expect("encode index");
        writer
            .write_section(mcf::SectionType::TENSOR_INDEX, 1, &index_bytes)
            .expect("write index");
        writer.finalise().expect("finalise");
    }
    let model_file = mantle_engine::model::ModelFile::map(&temp_path).expect("map mcf");
    let _ = std::fs::remove_file(&temp_path);
    let tower =
        mantle_engine::vision::load_vision_tower(&model_file, &cfg, &LoadOptions::default())
            .expect("load synthetic vision tower");
    (cfg, tower)
}

#[test]
fn synthetic_vision_tower_encode_matches_cpu() {
    let _guard = mantle_testkit::gpu_lock();
    let Ok(cuda) = Cuda::new() else {
        return;
    };
    let (cfg, cpu_tower) = synthetic_vision_fixture(16);
    let blas = crate::Blas::new(&cuda).expect("blas");
    let mut cache = std::collections::HashMap::new();
    let cuda_tower =
        super::vision::DeviceVisionTower::upload(&cuda, &cpu_tower, &mut cache).expect("upload");
    let gemm = super::prefill::Gemm::new(&cuda, &blas, super::MmaTerms::default());

    let grids = [[1, 4, 4], [2, 4, 4]];
    let patches: usize = grids.iter().map(|g| g[0] * g[1] * g[2]).sum();
    let patch_dim = cfg.patch_dim();
    let pixels: Vec<f32> = (0..patches * patch_dim)
        .map(|i| ((i as f32) * 0.17).sin() * 0.5)
        .collect();
    let negated: Vec<f32> = pixels.iter().map(|&v| -v).collect();

    let want = cpu_tower.encode(&pixels, &grids).expect("cpu encode");
    let got = cuda_tower
        .encode(&gemm, &pixels, &grids)
        .expect("cuda encode");
    let wrong = cuda_tower
        .encode(&gemm, &negated, &grids)
        .expect("cuda encode negated");

    assert_eq!(got.len(), want.len());
    let mut max_diff = 0.0f32;
    let mut wrong_diff = 0.0f32;
    for ((g_img, w_img), bad_img) in got.iter().zip(&want).zip(&wrong) {
        assert_eq!(g_img.len(), w_img.len());
        for ((g_row, w_row), bad_row) in g_img.iter().zip(w_img).zip(bad_img) {
            max_diff = max_diff.max(mantle_testkit::max_abs_diff_checked(
                g_row,
                w_row,
                "cuda vs cpu vision row",
            ));
            wrong_diff = wrong_diff.max(mantle_testkit::max_abs_diff_checked(
                bad_row,
                w_row,
                "negated vs cpu vision row",
            ));
        }
    }
    eprintln!("synthetic vision max_diff={max_diff:.2e}, wrong_diff={wrong_diff:.2e}");
    assert!(
        max_diff < 1e-4 && max_diff * 100.0 < wrong_diff,
        "vision parity failed: max_diff={max_diff:.2e}, wrong_diff={wrong_diff:.2e}"
    );
}

#[test]
fn device_model_expand_media_prompt_matches_cpu_for_image_and_video() {
    let _guard = mantle_testkit::gpu_lock();
    let Ok(cuda) = Cuda::new() else {
        return;
    };
    let mut instance = supported_instance_with_heads(4, 2, 16);
    let (cfg, cpu_tower) = synthetic_vision_fixture(instance.config.embedding_length);
    instance.vision = Some(cpu_tower);
    instance
        .declared_towers
        .push(mantle_engine::runtime::Tower::Vision);

    let dir = std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("../testdata/vision");
    let media = mantle_engine::multimodal::MediaInput {
        images: vec![std::fs::read(dir.join("lfm3vl_test_100x70.png")).expect("read png")],
        videos: vec![vec![
            std::fs::read(dir.join("lfm3vl_video_frame0.png")).expect("read frame0"),
            std::fs::read(dir.join("lfm3vl_video_frame1.png")).expect("read frame1"),
        ]],
        audio: Vec::new(),
    };
    let tokens = [1, cfg.image_token_id, 2, cfg.video_token_id, 3];
    let mut cpu_encode_text = |s: &str| Ok(vec![100 + s.len() as i32]);
    let want =
        mantle_engine::multimodal::expand_prompt(&instance, &media, &tokens, &mut cpu_encode_text)
            .expect("cpu expand_prompt");

    let opts = DeviceOptions {
        max_context: 64,
        graph_replay: false,
        ..DeviceOptions::default()
    };
    let model = DeviceModel::from_instance(cuda, instance, &opts).expect("load DeviceModel");
    let mut cuda_encode_text = |s: &str| Ok(vec![100 + s.len() as i32]);
    let got = model
        .expand_media_prompt(&media, &tokens, &mut cuda_encode_text)
        .expect("cuda expand_media_prompt");

    assert_eq!(got.tokens, want.tokens);
    assert_eq!(got.embeds.len(), want.embeds.len());
    for (idx, (g, w)) in got.embeds.iter().zip(&want.embeds).enumerate() {
        match (g, w) {
            (None, None) => {}
            (Some(gr), Some(wr)) => {
                let diff = mantle_testkit::max_abs_diff_checked(gr, wr, "media embed row");
                assert!(diff < 1e-4, "pos {idx}: embed diff {diff:.2e}");
            }
            _ => panic!("pos {idx}: embed presence mismatch"),
        }
    }
    let audio_err = model
        .expand_audio_prompt(&media, &[1])
        .expect_err("no audio tower");
    assert!(audio_err.contains("no audio tower"), "got {audio_err}");
}

struct EnvScrub {
    saved: Vec<(&'static str, Option<std::ffi::OsString>)>,
}

impl EnvScrub {
    fn clear(keys: &[&'static str]) -> Self {
        let saved = keys
            .iter()
            .map(|&k| {
                let prev = std::env::var_os(k);
                unsafe { std::env::remove_var(k) };
                (k, prev)
            })
            .collect();
        Self { saved }
    }
}

impl Drop for EnvScrub {
    fn drop(&mut self) {
        for (k, prev) in self.saved.drain(..) {
            match prev {
                Some(v) => unsafe { std::env::set_var(k, v) },
                None => unsafe { std::env::remove_var(k) },
            }
        }
    }
}

#[derive(serde::Deserialize)]
struct Qwen35TinyFixture {
    image: Qwen35VisionCase,
    video: Qwen35VisionCase,
    multimodal: Qwen35MultimodalCase,
}

#[derive(serde::Deserialize)]
struct Qwen35VisionCase {
    grid_thw: Vec<[usize; 3]>,
    pixel_values: Vec<Vec<f32>>,
    pooler_output: Vec<Vec<f32>>,
}

#[derive(serde::Deserialize)]
struct Qwen35MultimodalCase {
    prefill_logits: Vec<f32>,
    greedy_ids: Vec<i32>,
    decode_logits: Vec<Vec<f32>>,
}

fn flat_f32(rows: &[Vec<f32>]) -> Vec<f32> {
    rows.iter().flat_map(|r| r.iter().copied()).collect()
}

fn flat_3d(images: &[Vec<Vec<f32>>]) -> Vec<f32> {
    images
        .iter()
        .flat_map(|img| img.iter().flat_map(|r| r.iter().copied()))
        .collect()
}

fn greedy_argmax(logits: &[f32]) -> i32 {
    logits
        .iter()
        .enumerate()
        .max_by(|(_, lhs), (_, rhs)| lhs.total_cmp(rhs))
        .expect("logits non-empty")
        .0 as i32
}

fn permute_blocks_to_raster(
    pixels: &[f32],
    patch_dim: usize,
    frames: usize,
    h: usize,
    w: usize,
    merge: usize,
) -> Vec<f32> {
    let mut dst = vec![0.0f32; pixels.len()];
    let frame_patches = h * w;
    let b_cols = w / merge;
    let block_area = merge * merge;
    for t in 0..frames {
        let base = t * frame_patches;
        for br in 0..(h / merge) {
            for bc in 0..b_cols {
                for ir in 0..merge {
                    for ic in 0..merge {
                        let src_p = base + (br * b_cols + bc) * block_area + ir * merge + ic;
                        let dst_p = base + (br * merge + ir) * w + (bc * merge + ic);
                        dst[dst_p * patch_dim..(dst_p + 1) * patch_dim]
                            .copy_from_slice(&pixels[src_p * patch_dim..(src_p + 1) * patch_dim]);
                    }
                }
            }
        }
    }
    dst
}

#[test]
fn qwen35_tiny_vision_tower_cuda_matches_cpu_and_oracle() {
    let _guard = mantle_testkit::gpu_lock();
    let Ok(cuda) = Cuda::new() else {
        return;
    };
    let dir = PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../oracle/qwen3_5_vision");
    let mcf_path = dir.join("tiny-model/tiny.mcf");
    let fixture: Qwen35TinyFixture =
        serde_json::from_slice(&std::fs::read(dir.join("tiny.json")).expect("read tiny.json"))
            .expect("parse tiny.json");
    let png = std::fs::read(dir.join("test_50x34.png")).expect("read test_50x34.png");

    let instance = loader::load_model(&mcf_path, 0, &LoadOptions::default()).expect("load tiny");
    let cpu_tower = instance.vision.as_ref().expect("vision tower");
    let vcfg = cpu_tower.config();
    let blas = crate::Blas::new(&cuda).expect("blas");
    let mut cache = std::collections::HashMap::new();
    let gpu_tower =
        super::vision::DeviceVisionTower::upload(&cuda, cpu_tower, &mut cache).expect("upload");
    let gemm = super::prefill::Gemm::new(&cuda, &blas, super::MmaTerms::default());

    let (img_pixels, img_grids) =
        mantle_ops::vision::process_images(std::slice::from_ref(&png), &vcfg.preprocess)
            .expect("process test_50x34.png");
    assert_eq!(img_grids, fixture.image.grid_thw);

    for (label, pixels, grids, want_oracle) in [
        (
            "image",
            &img_pixels,
            &fixture.image.grid_thw,
            &fixture.image.pooler_output,
        ),
        (
            "video",
            &flat_f32(&fixture.video.pixel_values),
            &fixture.video.grid_thw,
            &fixture.video.pooler_output,
        ),
    ] {
        let cpu_out = flat_3d(&cpu_tower.encode(pixels, grids).expect("cpu encode"));
        let gpu_out = flat_3d(&gpu_tower.encode(&gemm, pixels, grids).expect("gpu encode"));
        let oracle_out = flat_f32(want_oracle);
        let [t, h, w] = grids[0];
        let merge = vcfg.preprocess.merge_size.max(1);
        let patch_dim = vcfg.patch_dim();
        let wrong_pixels = if w > merge {
            permute_blocks_to_raster(pixels, patch_dim, t, h, w, merge)
        } else {
            // When width equals merge, block-major and raster order coincide, so swap two patches.
            let mut swapped = pixels.to_vec();
            let (first, second) = swapped.split_at_mut(patch_dim);
            first.swap_with_slice(&mut second[..patch_dim]);
            swapped
        };
        let bad_out = flat_3d(
            &gpu_tower
                .encode(&gemm, &wrong_pixels, grids)
                .expect("wrong-order encode"),
        );

        let cpu_diff = mantle_testkit::max_abs_diff_checked(&gpu_out, &cpu_out, "gpu vs cpu");
        let oracle_diff =
            mantle_testkit::max_abs_diff_checked(&gpu_out, &oracle_out, "gpu vs oracle");
        let disc = mantle_testkit::max_abs_diff_checked(&bad_out, &oracle_out, "wrong vs oracle");
        eprintln!(
            "qwen35_tiny_vision {label}: gpu_vs_cpu={cpu_diff:.2e} gpu_vs_oracle={oracle_diff:.2e} wrong_order_disc={disc:.2e}"
        );
        assert!(cpu_diff < 1e-5, "{label} gpu vs cpu {cpu_diff:.2e}");
        assert!(
            oracle_diff < 1e-5,
            "{label} gpu vs oracle {oracle_diff:.2e}"
        );
        assert!(disc > 1e-2, "{label} wrong-order disc {disc:.2e}");
    }
}

#[test]
fn qwen35_synthetic_head_dim_72_cuda_matches_cpu() {
    let _guard = mantle_testkit::gpu_lock();
    let Ok(cuda) = Cuda::new() else {
        return;
    };
    use mantle_engine::vision::{VisionConfig, VisionTowerKind};
    use mantle_ops::vision::PreprocessConfig;

    let hidden = 288usize;
    let intermediate = 384usize;
    let heads = 4usize;
    let head_dim = 72usize;
    let patch_size = 8usize;
    let temporal = 2usize;
    let merge = 2usize;
    let num_pos = 16usize;
    let patch_dim = 3 * temporal * patch_size * patch_size;
    let proj_hidden = hidden * merge * merge;
    let text_hidden = 64usize;

    let cfg = VisionConfig {
        kind: VisionTowerKind::Qwen35,
        insert_layer_id: 0,
        window_kernel_size: [2, 2],
        merge_kernel_size: [2, 2],
        merger_times: 1,
        image_feature_size: 64,
        slice_mode: true,
        use_image_id: true,
        minicpm_preprocess: None,
        hidden_size: hidden,
        intermediate_size: intermediate,
        num_layers: 1,
        num_heads: heads,
        num_kv_heads: heads,
        head_dim,
        norm_eps: 1e-6,
        rope_theta: 10000.0,
        conv_kernel_size: 0,
        num_position_embeddings: num_pos,
        layer_types: vec!["full_attention".to_string()],
        projector_hidden_size: proj_hidden,
        projector_layer_norm_eps: 1e-6,
        projector_bias: true,
        downsample_factor: merge,
        text_hidden_size: text_hidden,
        image_token_id: 60,
        video_token_id: 61,
        vision_start_token_id: 58,
        vision_end_token_id: 59,
        video_fps: 2.0,
        uses_mrope: true,
        collapse_video_wrapper: true,
        preprocess: PreprocessConfig {
            in_channels: 3,
            patch_size,
            merge_size: merge,
            temporal_patch: temporal,
            image_mean: vec![0.5; 3],
            image_std: vec![0.5; 3],
            rescale_factor: 1.0 / 255.0,
            min_pixels: 256,
            max_pixels: 16384,
            video_min_pixels: 256,
            video_max_pixels: 16384,
        },
    };
    let specs = vec![
        (
            "model.visual.patch_embed.proj.weight",
            vec![
                hidden as u64,
                3,
                temporal as u64,
                patch_size as u64,
                patch_size as u64,
            ],
            0.03,
        ),
        (
            "model.visual.patch_embed.proj.bias",
            vec![hidden as u64],
            0.01,
        ),
        (
            "model.visual.pos_embed.weight",
            vec![num_pos as u64, hidden as u64],
            0.05,
        ),
        (
            "model.visual.blocks.0.norm1.weight",
            vec![hidden as u64],
            1.0,
        ),
        (
            "model.visual.blocks.0.norm1.bias",
            vec![hidden as u64],
            0.02,
        ),
        (
            "model.visual.blocks.0.attn.qkv.weight",
            vec![(3 * hidden) as u64, hidden as u64],
            0.04,
        ),
        (
            "model.visual.blocks.0.attn.qkv.bias",
            vec![(3 * hidden) as u64],
            0.01,
        ),
        (
            "model.visual.blocks.0.attn.proj.weight",
            vec![hidden as u64, hidden as u64],
            0.05,
        ),
        (
            "model.visual.blocks.0.attn.proj.bias",
            vec![hidden as u64],
            -0.01,
        ),
        (
            "model.visual.blocks.0.norm2.weight",
            vec![hidden as u64],
            1.0,
        ),
        (
            "model.visual.blocks.0.norm2.bias",
            vec![hidden as u64],
            -0.02,
        ),
        (
            "model.visual.blocks.0.mlp.linear_fc1.weight",
            vec![intermediate as u64, hidden as u64],
            0.04,
        ),
        (
            "model.visual.blocks.0.mlp.linear_fc1.bias",
            vec![intermediate as u64],
            0.02,
        ),
        (
            "model.visual.blocks.0.mlp.linear_fc2.weight",
            vec![hidden as u64, intermediate as u64],
            0.04,
        ),
        (
            "model.visual.blocks.0.mlp.linear_fc2.bias",
            vec![hidden as u64],
            -0.01,
        ),
        ("model.visual.merger.norm.weight", vec![hidden as u64], 1.0),
        ("model.visual.merger.norm.bias", vec![hidden as u64], 0.01),
        (
            "model.visual.merger.linear_fc1.weight",
            vec![proj_hidden as u64, proj_hidden as u64],
            0.03,
        ),
        (
            "model.visual.merger.linear_fc1.bias",
            vec![proj_hidden as u64],
            0.01,
        ),
        (
            "model.visual.merger.linear_fc2.weight",
            vec![text_hidden as u64, proj_hidden as u64],
            0.04,
        ),
        (
            "model.visual.merger.linear_fc2.bias",
            vec![text_hidden as u64],
            -0.02,
        ),
    ];
    let (_cfg, cpu_tower) = write_temp_vision_mcf("qwen35-d72", head_dim, cfg, specs);
    let blas = crate::Blas::new(&cuda).expect("blas");
    let mut cache = std::collections::HashMap::new();
    let gpu_tower =
        super::vision::DeviceVisionTower::upload(&cuda, &cpu_tower, &mut cache).expect("upload");
    let gemm = super::prefill::Gemm::new(&cuda, &blas, super::MmaTerms::default());

    let grids = [[1, 4, 6]];
    let patches = 24usize;
    let pixels: Vec<f32> = (0..patches * patch_dim)
        .map(|i| ((i as f32) * 0.13).sin() * 0.7)
        .collect();
    let raster = permute_blocks_to_raster(&pixels, patch_dim, 1, 4, 6, merge);

    let cpu_out = flat_3d(&cpu_tower.encode(&pixels, &grids).expect("cpu d72"));
    let gpu_out = flat_3d(&gpu_tower.encode(&gemm, &pixels, &grids).expect("gpu d72"));
    let bad_out = flat_3d(&gpu_tower.encode(&gemm, &raster, &grids).expect("bad d72"));
    let diff = mantle_testkit::max_abs_diff_checked(&gpu_out, &cpu_out, "d72 gpu vs cpu");
    let disc = mantle_testkit::max_abs_diff_checked(&bad_out, &cpu_out, "d72 raster vs cpu");
    eprintln!("qwen35_head_dim_72: gpu_vs_cpu={diff:.2e} raster_disc={disc:.2e}");
    assert!(diff < 1e-5, "head_dim=72 residual {diff:.2e}");
    assert!(disc > 1e-2, "head_dim=72 discrimination {disc:.2e}");
}

#[test]
fn qwen35_bf16_vision_tower_cuda_matches_cpu() {
    let _guard = mantle_testkit::gpu_lock();
    let Ok(cuda) = Cuda::new() else {
        return;
    };
    use mantle_engine::vision::{VisionConfig, VisionTowerKind};
    use mantle_ops::vision::PreprocessConfig;

    let hidden = 64usize;
    let intermediate = 128usize;
    let heads = 4usize;
    let head_dim = 16usize;
    let depth = 6usize;
    let patch_size = 4usize;
    let temporal = 2usize;
    let merge = 2usize;
    let num_pos = 16usize;
    let patch_dim = 3 * temporal * patch_size * patch_size;
    let proj_hidden = hidden * merge * merge;
    let text_hidden = 48usize;

    let cfg = VisionConfig {
        kind: VisionTowerKind::Qwen35,
        insert_layer_id: 0,
        window_kernel_size: [2, 2],
        merge_kernel_size: [2, 2],
        merger_times: 1,
        image_feature_size: 64,
        slice_mode: true,
        use_image_id: true,
        minicpm_preprocess: None,
        hidden_size: hidden,
        intermediate_size: intermediate,
        num_layers: depth,
        num_heads: heads,
        num_kv_heads: heads,
        head_dim,
        norm_eps: 1e-6,
        rope_theta: 10000.0,
        conv_kernel_size: 0,
        num_position_embeddings: num_pos,
        layer_types: vec!["full_attention".to_string(); depth],
        projector_hidden_size: proj_hidden,
        projector_layer_norm_eps: 1e-6,
        projector_bias: true,
        downsample_factor: merge,
        text_hidden_size: text_hidden,
        image_token_id: 60,
        video_token_id: 61,
        vision_start_token_id: 58,
        vision_end_token_id: 59,
        video_fps: 2.0,
        uses_mrope: true,
        collapse_video_wrapper: true,
        preprocess: PreprocessConfig {
            in_channels: 3,
            patch_size,
            merge_size: merge,
            temporal_patch: temporal,
            image_mean: vec![0.5; 3],
            image_std: vec![0.5; 3],
            rescale_factor: 1.0 / 255.0,
            min_pixels: 64,
            max_pixels: 16384,
            video_min_pixels: 64,
            video_max_pixels: 16384,
        },
    };
    let mut specs = vec![
        (
            "model.visual.patch_embed.proj.weight".to_string(),
            vec![
                hidden as u64,
                3,
                temporal as u64,
                patch_size as u64,
                patch_size as u64,
            ],
            0.08,
        ),
        (
            "model.visual.patch_embed.proj.bias".to_string(),
            vec![hidden as u64],
            0.02,
        ),
        (
            "model.visual.pos_embed.weight".to_string(),
            vec![num_pos as u64, hidden as u64],
            2.0,
        ),
    ];
    for l in 0..depth {
        let p = format!("model.visual.blocks.{l}");
        specs.extend([
            (format!("{p}.norm1.weight"), vec![hidden as u64], 1.0),
            (format!("{p}.norm1.bias"), vec![hidden as u64], 0.03),
            (
                format!("{p}.attn.qkv.weight"),
                vec![(3 * hidden) as u64, hidden as u64],
                0.08,
            ),
            (
                format!("{p}.attn.qkv.bias"),
                vec![(3 * hidden) as u64],
                0.02,
            ),
            (
                format!("{p}.attn.proj.weight"),
                vec![hidden as u64, hidden as u64],
                0.12,
            ),
            (format!("{p}.attn.proj.bias"), vec![hidden as u64], -0.02),
            (format!("{p}.norm2.weight"), vec![hidden as u64], 1.0),
            (format!("{p}.norm2.bias"), vec![hidden as u64], -0.03),
            (
                format!("{p}.mlp.linear_fc1.weight"),
                vec![intermediate as u64, hidden as u64],
                0.12,
            ),
            (
                format!("{p}.mlp.linear_fc1.bias"),
                vec![intermediate as u64],
                0.04,
            ),
            (
                format!("{p}.mlp.linear_fc2.weight"),
                vec![hidden as u64, intermediate as u64],
                0.12,
            ),
            (
                format!("{p}.mlp.linear_fc2.bias"),
                vec![hidden as u64],
                -0.02,
            ),
        ]);
    }
    specs.extend([
        (
            "model.visual.merger.norm.weight".to_string(),
            vec![hidden as u64],
            1.0,
        ),
        (
            "model.visual.merger.norm.bias".to_string(),
            vec![hidden as u64],
            0.02,
        ),
        (
            "model.visual.merger.linear_fc1.weight".to_string(),
            vec![proj_hidden as u64, proj_hidden as u64],
            0.5,
        ),
        (
            "model.visual.merger.linear_fc1.bias".to_string(),
            vec![proj_hidden as u64],
            0.02,
        ),
        (
            "model.visual.merger.linear_fc2.weight".to_string(),
            vec![text_hidden as u64, proj_hidden as u64],
            0.5,
        ),
        (
            "model.visual.merger.linear_fc2.bias".to_string(),
            vec![text_hidden as u64],
            -0.02,
        ),
    ]);

    let (_cfg, cpu_tower) =
        write_temp_vision_mcf_with_dtype("qwen35-bf16", depth, cfg, specs, ModelDType::BF16);
    let blas = crate::Blas::new(&cuda).expect("blas");
    let mut cache = std::collections::HashMap::new();
    let gpu_tower =
        super::vision::DeviceVisionTower::upload(&cuda, &cpu_tower, &mut cache).expect("upload");
    assert!(
        matches!(
            &gpu_tower.weights,
            super::vision::DeviceVisionBody::Qwen35(q)
                if matches!(q.patch_embed.0.layout, super::ResidentLayout::DenseBf16)
        ),
        "expected DenseBf16 vision weights on device"
    );
    let gemm = super::prefill::Gemm::new(&cuda, &blas, super::MmaTerms::default());

    let grids = [[1, 4, 6]];
    let patches = 24usize;
    let pixels: Vec<f32> = (0..patches * patch_dim)
        .map(|i| ((i as f32) * 0.17).sin() * 1.5)
        .collect();
    let raster = permute_blocks_to_raster(&pixels, patch_dim, 1, 4, 6, merge);

    let cpu_out = flat_3d(&cpu_tower.encode(&pixels, &grids).expect("cpu bf16"));
    let gpu_out = flat_3d(&gpu_tower.encode(&gemm, &pixels, &grids).expect("gpu bf16"));
    let bad_out = flat_3d(&gpu_tower.encode(&gemm, &raster, &grids).expect("bad bf16"));
    let diff = mantle_testkit::max_abs_diff_checked(&gpu_out, &cpu_out, "bf16 gpu vs cpu");
    let disc = mantle_testkit::max_abs_diff_checked(&bad_out, &cpu_out, "bf16 raster vs cpu");
    let (mut dot, mut na, mut nb) = (0.0f64, 0.0f64, 0.0f64);
    for (&a, &b) in gpu_out.iter().zip(&cpu_out) {
        let (af, bf) = (f64::from(a), f64::from(b));
        dot += af * bf;
        na += af * af;
        nb += bf * bf;
    }
    let cos = dot / (na.sqrt() * nb.sqrt());
    eprintln!("qwen35_bf16_vision: gpu_vs_cpu={diff:.2e} cos={cos:.8} raster_disc={disc:.2e}");
    assert!(diff < 1e-4, "BF16 vision residual {diff:.2e}");
    assert!(cos > 0.99999, "BF16 vision cosine {cos:.8}");
    assert!(disc > 1e-2, "BF16 vision discrimination {disc:.2e}");
}

#[test]
fn qwen35_tiny_multimodal_cuda_matches_cpu_graph_and_eager_f16_and_q8() {
    let _guard = mantle_testkit::gpu_lock();
    let _env = EnvScrub::clear(&["MANTLE_CUDA_GRAPHS", "MANTLE_CUDA_HEAD_SCREEN"]);
    let Ok(_) = Cuda::new() else {
        return;
    };
    let dir = PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../oracle/qwen3_5_vision");
    let mcf_path = dir.join("tiny-model/tiny.mcf");
    let fixture: Qwen35TinyFixture =
        serde_json::from_slice(&std::fs::read(dir.join("tiny.json")).expect("read tiny.json"))
            .expect("parse tiny.json");
    let png = std::fs::read(dir.join("test_50x34.png")).expect("read png");
    let media = mantle_engine::multimodal::MediaInput {
        images: vec![png],
        ..Default::default()
    };
    let raw_prompt = [2, 3, 58, 60, 59, 4, 5, 6];

    for kv_type in [DeviceKvType::F16, DeviceKvType::Q8] {
        let mut eager_prefill = Vec::new();
        let mut eager_decode: Vec<Vec<f32>> = Vec::new();
        let tol = match kv_type {
            DeviceKvType::F16 => 1e-4,
            DeviceKvType::Q8 => 2e-3,
            DeviceKvType::Fp4 => unreachable!(),
        };
        for graph_replay in [false, true] {
            let cuda = Cuda::new().expect("cuda");
            let opts = DeviceOptions {
                max_context: 128,
                kv_type,
                graph_replay,
                ..DeviceOptions::default()
            };
            let mut model = DeviceModel::load(cuda, &mcf_path, &opts).expect("load tiny cuda");
            assert_eq!(model.residency().vision_on_device, Some(true));
            let expanded = model
                .expand_media_prompt(&media, &raw_prompt, &mut |_| Ok(vec![]))
                .expect("expand_media_prompt");
            let prefill_logits = model
                .prefill_multimodal(&expanded)
                .expect("prefill_multimodal");
            let prefill_diff = mantle_testkit::max_abs_diff_checked(
                &prefill_logits,
                &fixture.multimodal.prefill_logits,
                "prefill",
            );
            let mut tok = greedy_argmax(&prefill_logits);
            let mut greedy = vec![tok];
            let mut max_decode_diff = 0.0f32;
            let mut decode_steps = Vec::with_capacity(fixture.multimodal.decode_logits.len());
            for step in 0..fixture.multimodal.decode_logits.len() {
                let logits = model.forward_token(tok as u32).expect("decode step");
                let d = mantle_testkit::max_abs_diff_checked(
                    &logits,
                    &fixture.multimodal.decode_logits[step],
                    "decode",
                );
                max_decode_diff = max_decode_diff.max(d);
                tok = greedy_argmax(&logits);
                if step + 1 < fixture.multimodal.greedy_ids.len() {
                    greedy.push(tok);
                }
                decode_steps.push(logits);
            }
            // Extra step ensures token graph replay triggers after warmup/capture.
            let _ = model.forward_token(tok as u32).expect("extra decode step");
            let launches = model.graph_stats().graph_launches;
            if graph_replay {
                assert!(
                    launches > 0,
                    "expected CUDA graph replay with rope_delta != 0 (kv={kv_type:?})"
                );
                let g_vs_e_prefill = mantle_testkit::max_abs_diff_checked(
                    &prefill_logits,
                    &eager_prefill,
                    "graph vs eager prefill",
                );
                let mut g_vs_e_decode = 0.0f32;
                for (g, e) in decode_steps.iter().zip(&eager_decode) {
                    g_vs_e_decode = g_vs_e_decode.max(mantle_testkit::max_abs_diff_checked(
                        g,
                        e,
                        "graph vs eager decode",
                    ));
                }
                assert!(
                    g_vs_e_prefill == 0.0 && g_vs_e_decode == 0.0,
                    "graph vs eager drift (kv={kv_type:?}): prefill={g_vs_e_prefill:.2e} decode={g_vs_e_decode:.2e}"
                );
            } else {
                assert_eq!(launches, 0, "eager mode must not replay graphs");
                eager_prefill = prefill_logits;
                eager_decode = decode_steps;
            }

            // Discriminate against 1D prefill_embeds and 1D decode (rope_delta = 0).
            model.reset().expect("reset");
            assert_eq!(model.rope_delta, 0);
            let u32_toks: Vec<u32> = expanded.tokens.iter().map(|&t| t as u32).collect();
            let plain_prefill = model
                .prefill_rows(&u32_toks, Some(&expanded.embeds))
                .expect("1d prefill");
            let plain_decode0 = model
                .forward_token(fixture.multimodal.greedy_ids[0] as u32)
                .expect("1d decode 0");
            let disc_prefill = mantle_testkit::max_abs_diff_checked(
                &plain_prefill,
                &fixture.multimodal.prefill_logits,
                "1d prefill",
            );
            let disc_decode = mantle_testkit::max_abs_diff_checked(
                &plain_decode0,
                &fixture.multimodal.decode_logits[0],
                "1d decode",
            );
            eprintln!(
                "qwen35_tiny_mm kv={kv_type:?} graph={graph_replay}: prefill_diff={prefill_diff:.2e} decode_diff={max_decode_diff:.2e} disc_prefill={disc_prefill:.2e} disc_decode={disc_decode:.2e} graph_launches={launches} greedy={greedy:?}"
            );
            assert!(
                prefill_diff < tol,
                "kv={kv_type:?} prefill diff {prefill_diff:.2e} >= {tol:.2e}"
            );
            assert!(
                max_decode_diff < tol,
                "kv={kv_type:?} decode diff {max_decode_diff:.2e} >= {tol:.2e}"
            );
            assert_eq!(greedy, fixture.multimodal.greedy_ids);
            assert!(
                disc_prefill > 1e-2 && disc_prefill > prefill_diff * 20.0,
                "1D prefill disc {disc_prefill:.2e}"
            );
            assert!(
                disc_decode > 1e-2 && disc_decode > max_decode_diff * 20.0,
                "1D decode disc {disc_decode:.2e}"
            );
        }
    }

    // Lifecycle checks: rewind refusal inside span, excise_kv refusal, checkpoint replay, reset.
    let cuda = Cuda::new().expect("cuda lifecycle");
    let opts = DeviceOptions {
        max_context: 128,
        graph_replay: true,
        ..DeviceOptions::default()
    };
    let mut model = DeviceModel::load(cuda, &mcf_path, &opts).expect("load lifecycle");
    let expanded = model
        .expand_media_prompt(&media, &raw_prompt, &mut |_| Ok(vec![]))
        .expect("expand");
    model.prefill_multimodal(&expanded).expect("prefill");
    let end = expanded.tokens.len();
    assert!(!model.rewind(3), "rewind inside multimodal span must fail");
    let err = model
        .excise_kv(4, 6)
        .expect_err("excise_kv must reject active rope_delta");
    assert!(err.to_string().contains("rope_delta"), "got {err}");
    model.checkpoint().expect("checkpoint post-prefill");
    let d0 = model
        .forward_token(fixture.multimodal.greedy_ids[0] as u32)
        .expect("d0");
    assert_eq!(model.rewind_to(end), Some(end), "rewind_to post-prefill");
    let d0_replay = model
        .forward_token(fixture.multimodal.greedy_ids[0] as u32)
        .expect("d0 replay");
    assert_eq!(
        mantle_testkit::max_abs_diff_checked(&d0, &d0_replay, "replay"),
        0.0
    );
    model.reset().expect("reset clears rope_delta");
    assert_eq!(model.rope_delta, 0);
    assert_eq!(model.multimodal_prefill_end, 0);
}

#[test]
fn device_vision_falls_back_to_host_under_tight_vram_budget() {
    let _guard = mantle_testkit::gpu_lock();
    let _env = EnvScrub::clear(&["MANTLE_CUDA_GRAPHS", "MANTLE_CUDA_HEAD_SCREEN"]);
    let Ok(cuda) = Cuda::new() else {
        return;
    };
    let dir = PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../oracle/qwen3_5_vision");
    let mcf_path = dir.join("tiny-model/tiny.mcf");
    let png = std::fs::read(dir.join("test_50x34.png")).expect("read png");
    let media = mantle_engine::multimodal::MediaInput {
        images: vec![png],
        ..Default::default()
    };
    let raw_prompt = [2, 3, 58, 60, 59, 4, 5, 6];

    let full_opts = DeviceOptions {
        max_context: 64,
        ..DeviceOptions::default()
    };
    let full = DeviceModel::load(cuda, &mcf_path, &full_opts).expect("load full");
    let full_res = *full.residency();
    assert_eq!(full_res.vision_on_device, Some(true));
    let gpu_expanded = full
        .expand_media_prompt(&media, &raw_prompt, &mut |_| Ok(vec![]))
        .expect("gpu expand");
    drop(full);

    // Pick a budget strictly below the full GPU total so vision must fall back to host.
    let tight_budget = full_res.total_needed.saturating_sub(1);
    let tight_opts = DeviceOptions {
        max_context: 64,
        vram_budget: Some(tight_budget),
        ..DeviceOptions::default()
    };
    let tight = DeviceModel::load(Cuda::new().expect("cuda"), &mcf_path, &tight_opts)
        .expect("load tight budget");
    assert_eq!(
        tight.residency().vision_on_device,
        Some(false),
        "expected DeviceVision::Host under budget {tight_budget} (full needed {})",
        full_res.total_needed
    );
    let host_expanded = tight
        .expand_media_prompt(&media, &raw_prompt, &mut |_| Ok(vec![]))
        .expect("host expand");
    assert_eq!(host_expanded.tokens, gpu_expanded.tokens);
    let mut max_diff = 0.0f32;
    for (h, g) in host_expanded.embeds.iter().zip(&gpu_expanded.embeds) {
        if let (Some(hv), Some(gv)) = (h, g) {
            max_diff = max_diff.max(mantle_testkit::max_abs_diff_checked(hv, gv, "host vs gpu"));
        } else {
            assert_eq!(h.is_some(), g.is_some());
        }
    }
    eprintln!(
        "device_vision_fallback: full_needed={} tight_budget={} max_diff={max_diff:.2e}",
        full_res.total_needed, tight_budget
    );
    assert!(max_diff < 1e-5, "host vs gpu vision diff {max_diff:.2e}");
}

#[cfg(feature = "full-parity")]
#[test]
fn qwen35_4b_multimodal_cuda_matches_oracle() {
    let _guard = mantle_testkit::gpu_lock();
    let _env = EnvScrub::clear(&["MANTLE_CUDA_GRAPHS", "MANTLE_CUDA_HEAD_SCREEN"]);
    let mcf_path = std::env::var("MANTLE_QWEN35_4B_MCF")
        .ok()
        .map(PathBuf::from)
        .filter(|p| p.exists())
        .or_else(|| {
            [
                "/work/models/mcf/Qwen3.5-4B.mcf",
                "/work/agent-scratch/vision-qwen35/Qwen3.5-4B.mcf",
            ]
            .into_iter()
            .map(PathBuf::from)
            .find(|p| p.exists())
        });
    let Some(mcf_path) = mcf_path else {
        eprintln!("skipping qwen35_4b_multimodal_cuda_matches_oracle: Qwen3.5-4B.mcf not found");
        return;
    };
    let Ok(cuda) = Cuda::new() else {
        return;
    };
    let (free_vram, total_vram) = cuda.mem_info().expect("mem_info");
    let inst = loader::load_model(&mcf_path, 256, &LoadOptions::default()).expect("load 4B inst");
    let no_moe = vec![false; inst.layers.len()];
    let no_dense = vec![false; inst.layers.len()];
    let non_ffn_no_vision = planned_weight_bytes_inner(
        &inst,
        false,
        false,
        false,
        &no_moe,
        &no_moe,
        Some(&no_dense),
    )
    .expect("non-ffn bytes");
    let non_ffn_with_vision =
        planned_weight_bytes_inner(&inst, false, false, true, &no_moe, &no_moe, Some(&no_dense))
            .expect("non-ffn + vision bytes");
    let vision_bytes = non_ffn_with_vision.saturating_sub(non_ffn_no_vision);
    let (aux_b, _) = planned_aux_bytes(&inst, &no_moe, &no_moe, 1).expect("aux bytes");
    let scratch_b = scratch_bytes(&dims_of(&inst).expect("dims")).expect("scratch");
    let kv_b = planned_kv_bytes(&inst, DeviceKvType::F16, 256, 1).expect("kv bytes");
    let min_trunk = non_ffn_no_vision + aux_b + scratch_b + kv_b;
    eprintln!(
        "qwen35_4b_cuda budget: free={free_vram} total={total_vram} non_ffn_no_vision={non_ffn_no_vision} vision={vision_bytes} aux={aux_b} scratch={scratch_b} kv256={kv_b} min_trunk={min_trunk}"
    );

    let testdata = PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../testdata/vision");
    let png = std::fs::read(testdata.join("lfm3vl_test_100x70.png")).expect("read png");
    let want_feats: Vec<f32> = std::fs::read(testdata.join("qwen35_4b_100x70_feats.f32"))
        .expect("read feats")
        .as_chunks::<4>()
        .0
        .iter()
        .map(|&c| f32::from_le_bytes(c))
        .collect();

    // Validate the real 24-layer Qwen3.5-4B vision tower on CUDA even when the
    // full BF16 decoder trunk exceeds a 4 GiB card's VRAM.
    {
        let cpu_tower = inst.vision.as_ref().expect("4B vision tower");
        let blas = crate::Blas::new(&cuda).expect("blas");
        let mut cache = std::collections::HashMap::new();
        let gpu_tower = super::vision::DeviceVisionTower::upload(&cuda, cpu_tower, &mut cache)
            .expect("upload 4B vision tower");
        let gemm = super::prefill::Gemm::new(&cuda, &blas, super::MmaTerms::default());
        let (pixels, grids) = mantle_ops::vision::process_images(
            std::slice::from_ref(&png),
            &cpu_tower.config().preprocess,
        )
        .expect("preprocess 4B image");
        let gpu_feats = flat_3d(
            &gpu_tower
                .encode(&gemm, &pixels, &grids)
                .expect("gpu 4B vision"),
        );
        let gpu_vs_ref =
            mantle_testkit::max_abs_diff_checked(&gpu_feats, &want_feats, "4B gpu vs f32 ref");
        let [t, h, w] = grids[0];
        let merge = cpu_tower.config().preprocess.merge_size.max(1);
        let raster =
            permute_blocks_to_raster(&pixels, cpu_tower.config().patch_dim(), t, h, w, merge);
        let bad_feats = flat_3d(
            &gpu_tower
                .encode(&gemm, &raster, &grids)
                .expect("bad 4B vision"),
        );
        let disc = mantle_testkit::max_abs_diff_checked(&bad_feats, &want_feats, "4B raster disc");
        let (mut dot, mut na, mut nb) = (0.0f64, 0.0f64, 0.0f64);
        let mut diffs: Vec<f32> = gpu_feats
            .iter()
            .zip(&want_feats)
            .map(|(&a, &b)| {
                let (af, bf) = (f64::from(a), f64::from(b));
                dot += af * bf;
                na += af * af;
                nb += bf * bf;
                (a - b).abs()
            })
            .collect();
        diffs.sort_by(f32::total_cmp);
        let p50 = diffs[diffs.len() / 2];
        let p99 = diffs[diffs.len() * 99 / 100];
        let mean = diffs.iter().sum::<f32>() / diffs.len() as f32;
        let cos = dot / (na.sqrt() * nb.sqrt());
        eprintln!(
            "qwen35_4b_vision_cuda (BF16 act): gpu_vs_ref={gpu_vs_ref:.4} mean={mean:.5} p50={p50:.5} p99={p99:.4} cos={cos:.8} raster_disc={disc:.4}"
        );
        assert!(p99 < 0.05, "4B vision BF16 p99 {p99:.4}");
        assert!(cos > 0.999, "4B vision BF16 cosine {cos:.8}");
        assert!(disc > 0.5, "4B vision raster disc {disc:.4}");

        // Compare against widened F32 activations on the exact same GPU kernels
        // to separate BF16 activation rounding from kernel/wiring error.
        let mut f32_tower = gpu_tower;
        if let super::vision::DeviceVisionBody::Qwen35(q) = &mut f32_tower.weights {
            let widen = |r: &mut super::Resident| {
                if let super::ResidentLayout::DenseBf16 = r.layout {
                    let n = r.buffers.primary.len;
                    let mut raw = vec![0u16; n];
                    r.buffers
                        .primary
                        .download_u16(&cuda, &mut raw)
                        .expect("dl bf16");
                    let wide: Vec<f32> = raw
                        .into_iter()
                        .map(|b| f32::from_bits((b as u32) << 16))
                        .collect();
                    r.buffers.primary =
                        std::rc::Rc::new(cuda.alloc_from(&wide).expect("alloc f32"));
                    r.layout = super::ResidentLayout::DenseF32;
                }
            };
            widen(&mut q.patch_embed.0);
            for b in &mut q.blocks {
                widen(&mut b.qkv.0);
                widen(&mut b.proj.0);
                widen(&mut b.fc1.0);
                widen(&mut b.fc2.0);
            }
            widen(&mut q.merger.linear1.0);
            widen(&mut q.merger.linear2.0);
        }
        let f32_feats = flat_3d(
            &f32_tower
                .encode(&gemm, &pixels, &grids)
                .expect("gpu 4B vision f32"),
        );
        let f32_vs_ref =
            mantle_testkit::max_abs_diff_checked(&f32_feats, &want_feats, "4B f32 vs ref");
        let (mut dot, mut na, mut nb) = (0.0f64, 0.0f64, 0.0f64);
        for (&a, &b) in f32_feats.iter().zip(&want_feats) {
            let (af, bf) = (f64::from(a), f64::from(b));
            dot += af * bf;
            na += af * af;
            nb += bf * bf;
        }
        let f32_cos = dot / (na.sqrt() * nb.sqrt());
        eprintln!("qwen35_4b_vision_cuda (F32 act): gpu_vs_ref={f32_vs_ref:.5} cos={f32_cos:.8}");
        assert!(f32_vs_ref < 0.05, "4B vision F32 vs ref {f32_vs_ref:.5}");
        assert!(f32_cos > 0.9999, "4B vision F32 cosine {f32_cos:.8}");
    }
    drop(inst);

    if min_trunk > free_vram {
        eprintln!(
            "skipping Qwen3.5-4B full BF16 decoder parity: non-FFN trunk ({min_trunk} bytes) exceeds free VRAM ({free_vram} bytes)"
        );
        return;
    }

    #[derive(serde::Deserialize)]
    struct Real4BRef {
        prompt_tokens: Vec<i32>,
        top_ids: Vec<i32>,
        top_logits: Vec<f32>,
        greedy: Vec<i32>,
    }

    let reference: Real4BRef = serde_json::from_slice(
        &std::fs::read(testdata.join("qwen35_4b_reference.json")).expect("read ref json"),
    )
    .expect("parse ref json");

    let opts = DeviceOptions {
        max_context: 256,
        graph_replay: true,
        ..DeviceOptions::default()
    };
    let mut model = DeviceModel::load(cuda, &mcf_path, &opts).expect("load Qwen3.5-4B cuda");
    let vcfg = model
        .vision
        .as_ref()
        .expect("vision tower")
        .config()
        .clone();
    let mut collapsed = Vec::new();
    let mut in_img = false;
    for &tok in &reference.prompt_tokens {
        if tok == vcfg.image_token_id {
            if !in_img {
                collapsed.push(tok);
                in_img = true;
            }
        } else {
            in_img = false;
            collapsed.push(tok);
        }
    }
    let media = mantle_engine::multimodal::MediaInput {
        images: vec![png],
        ..Default::default()
    };
    let expanded = model
        .expand_media_prompt(&media, &collapsed, &mut |_| Ok(vec![]))
        .expect("expand 4B cuda prompt");
    assert_eq!(expanded.tokens, reference.prompt_tokens);

    let prefill_logits = model
        .prefill_multimodal(&expanded)
        .expect("4B cuda prefill_multimodal");
    let top_diff = reference
        .top_ids
        .iter()
        .zip(&reference.top_logits)
        .map(|(&id, &want)| (prefill_logits[id as usize] - want).abs())
        .fold(0.0f32, f32::max);
    let mut tok = greedy_argmax(&prefill_logits);
    let mut greedy = vec![tok];
    for _ in 1..reference.greedy.len() {
        let logits = model.forward_token(tok as u32).expect("4B cuda decode");
        tok = greedy_argmax(&logits);
        greedy.push(tok);
    }
    let launches = model.graph_stats().graph_launches;
    let res = *model.residency();
    eprintln!(
        "qwen35_4b_cuda: vision_on_device={:?} dev_ffn={} host_ffn={} top_diff={top_diff:.4} graph_launches={launches} greedy={greedy:?}",
        res.vision_on_device, res.device_dense_ffn_layers, res.host_dense_ffn_layers
    );
    assert_eq!(greedy, reference.greedy);
}

#[test]
fn auto_placement_reserves_screen_and_tier1_pools_before_extra_moe() {
    let instance = load_tiny_inkling_nq4(64);
    let hidden = instance.config.embedding_length;
    let loop_passes = 1usize;
    let (base, scratch) = base_moe_plan_bytes(&instance, loop_passes);
    let kv_fp =
        super::planned_kv_footprint_with(&instance, DeviceKvType::F16, 64, loop_passes, None)
            .expect("kv fp");
    let overhead = super::FIT_HEADROOM + super::AUTO_MOE_DRIVER_OVERHEAD;
    let mut base_routers = 0usize;
    let mut moe_fp = 0usize;
    let mut moe_layers = 0usize;
    for layer in &instance.layers {
        let Some(moe) = &layer.moe else { continue };
        moe_layers += 1;
        base_routers += super::DeviceHostRouter::planned_footprint(moe, hidden);
        moe_fp = planned_device_moe_footprint(moe, hidden).expect("moe fp");
    }
    assert!(moe_layers >= 4, "need >= 4 MoE layers, got {moe_layers}");

    // Budget fits base + overhead + screen + host routers (for shared-arena
    // prefill) + 2 full MoE layers, which is strictly less than all MoE layers.
    // Reserving screen + device routers prevents a 3rd full MoE layer from
    // starving host-streamable layers of their device router.
    let screen_bytes = moe_fp;
    let running0 = base + kv_fp + overhead + base_routers;
    let budget = running0 + screen_bytes + moe_fp * 2;
    assert!(
        budget < running0 + moe_fp * moe_layers,
        "budget must force partial offload"
    );
    let (on_dev, _, router_on_device, pools) = super::plan_all_moe_residency_with(
        &instance,
        MoePlacement::Auto,
        DeviceKvType::F16,
        loop_passes,
        None,
        budget,
        scratch,
        screen_bytes,
        true,
        false,
        64,
        64,
    )
    .expect("plan with screen and host-stream reserve");
    let dev_moe = instance
        .layers
        .iter()
        .enumerate()
        .filter(|(i, l)| l.moe.is_some() && on_dev[*i])
        .count();
    let host_moe = moe_layers - dev_moe;
    assert!(host_moe > 0, "expected partial host offload");
    for (i, layer) in instance.layers.iter().enumerate() {
        let Some(moe) = &layer.moe else { continue };
        if !on_dev[i] {
            let floor = super::min_decode_pool_cap(moe.experts.len());
            assert!(
                router_on_device[i] || pools[i] >= floor,
                "host MoE layer {i} lacks both device router and decode pool (router={}, cap={}, floor={floor})",
                router_on_device[i],
                pools[i]
            );
            assert!(
                !(router_on_device[i] && pools[i] > 0),
                "layer {i} must not hold both standalone router and pool"
            );
            assert!(
                pools[i] == 0 || pools[i] >= floor,
                "layer {i} got sub-floor pool cap {} < {floor}",
                pools[i]
            );
        }
    }
}

#[test]
fn sparse_non_looped_partial_offload_spreads_pools_across_all_layers() {
    let mut instance = load_tiny_inkling_nq4(64);
    // Make the synthetic fixture non-looped with 32 experts per MoE layer.
    instance.config.loop_layer_start = 0;
    instance.config.loop_layer_end = 0;
    instance.config.loop_passes_max = 1;
    instance.config.block_residual_layers = 0;
    instance.attention_residual_output_query = None;
    assert!(!super::looped::is_block_residual_model(&instance));
    let hidden = instance.config.embedding_length;
    // Size each synthetic layer at ~10.6 MiB so 12 layers (~127 MiB) genuinely
    // exceed the 64 MiB custom-budget pool headroom and exercise partial offload.
    let width = 3072usize;
    let experts = 32usize;
    let gu_dt = mcf::nq_dtype(32).expect("nq4-32 dtype");
    let gu_len = mcf::nq_payload_layout_for(&[(experts * 2 * width) as u64, hidden as u64], gu_dt)
        .expect("gu layout")
        .total_bytes;
    let dn_len = mcf::nq_payload_layout_for(&[(experts * hidden) as u64, width as u64], gu_dt)
        .expect("dn layout")
        .total_bytes;
    let gu_raw = vec![0u8; gu_len as usize];
    let dn_raw = vec![0u8; dn_len as usize];
    let dn_dt = gu_dt;
    let mut moe_indices = Vec::new();
    for (idx, layer) in instance.layers.iter_mut().enumerate() {
        let Some(moe) = layer.moe.as_mut() else {
            continue;
        };
        if let mantle_engine::runtime::MoEExperts::Stacked(stacked) = &mut moe.experts {
            stacked.experts = experts;
            stacked.intermediate = width;
            stacked.gate_up = mantle_engine::runtime::StackedMat::Quant(
                Mat::from_owned_raw(experts * 2 * width, hidden, gu_dt, gu_raw.clone())
                    .expect("gu"),
            );
            stacked.down = mantle_engine::runtime::StackedMat::Quant(
                Mat::from_owned_raw(experts * hidden, width, dn_dt, dn_raw.clone()).expect("dn"),
            );
        }
        if !moe.expert_bias.is_empty() {
            moe.expert_bias.values.resize(experts, 0.0);
        }
        let router_bytes: Vec<u8> = vec![0.1f32; experts * hidden]
            .into_iter()
            .flat_map(f32::to_le_bytes)
            .collect();
        moe.router = mantle_engine::runtime::Weight::Dense {
            name: format!("blk.{idx}.ffn_gate_inp.weight"),
            mat: mantle_engine::model::Mat::from_owned(
                experts,
                hidden,
                mcf::DType::F32,
                router_bytes,
            )
            .expect("router mat"),
        };
        moe_indices.push(idx);
    }
    assert!(moe_indices.len() >= 4, "need >= 4 MoE layers");

    let (base, scratch) = base_moe_plan_bytes(&instance, 1);
    let kv = planned_kv_bytes(&instance, DeviceKvType::F16, 64, 1).expect("kv");
    let all_host = vec![false; instance.layers.len()];
    let all_shared: Vec<bool> = instance
        .layers
        .iter()
        .map(|l| l.moe.as_ref().is_some_and(|m| m.shared.is_some()))
        .collect();
    let shared_extra = planned_weight_bytes_with(&instance, false, &all_host, &all_shared)
        .expect("shared w")
        .saturating_sub(
            planned_weight_bytes_with(&instance, false, &all_host, &all_host).expect("host w"),
        );
    let moe0 = instance.layers[moe_indices[0]].moe.as_ref().unwrap();
    let moe_fp = planned_device_moe_footprint(moe0, hidden).expect("moe fp");
    let shared_per_layer = shared_extra / moe_indices.len();
    let routed_fp = moe_fp.saturating_sub(shared_per_layer);
    // Budget fits all shared FFNs plus roughly 1/5 of full routed MoE layers
    // (< 1/4 spread threshold) and enough pool growth room for `cap >= 4` on
    // every MoE layer.
    let spread_budget_extra = (routed_fp * moe_indices.len()) / 5;
    let budget = base + shared_extra + kv + (64 << 20) + spread_budget_extra;

    let (on_dev, _, _, pools) = super::plan_all_moe_residency_with(
        &instance,
        MoePlacement::Auto,
        DeviceKvType::F16,
        1,
        None,
        budget,
        scratch,
        0,
        false,
        true,
        64,
        64,
    )
    .expect("plan spread pools");

    for &idx in &moe_indices {
        assert!(
            !on_dev[idx],
            "layer {idx} should use a shared hot-expert pool instead of full pinning"
        );
        assert!(
            pools[idx] >= 4,
            "layer {idx} should receive a grown expert pool, got cap={}",
            pools[idx]
        );
    }
}

#[test]
fn host_routed_cold_stage_gpu_matches_cpu() {
    let Ok(cuda) = Cuda::new() else {
        eprintln!("skip: no CUDA device");
        return;
    };
    let _gpu_guard = mantle_testkit::gpu_lock();
    let blas = super::Blas::new(&cuda).expect("blas");
    let hidden = 64usize;
    let width = 32usize;
    let experts = 8usize;
    let top_k = 2usize;
    let pool_cap = 2usize;
    let mut moe_no_shared = synthetic_stacked_nq4_moe(hidden, width, experts, top_k);
    let shared_ffn = mantle_engine::runtime::MoEShared {
        gate: seeded_f32_weight("shared.gate", width, hidden, 911, 0.2),
        up: seeded_f32_weight("shared.up", width, hidden, 919, 0.2),
        down: seeded_f32_weight("shared.down", hidden, width, 929, 0.2),
        intermediate: width,
        output_gate: None,
    };
    let mut moe_with_shared = moe_no_shared.clone();
    moe_with_shared.shared = Some(shared_ffn);

    for (with_shared, moe) in [(false, &mut moe_no_shared), (true, &mut moe_with_shared)] {
        let mut cache = std::collections::HashMap::new();
        let mut pooled_gpu = super::HostRoutedFfn::new(
            &cuda,
            moe.clone(),
            hidden,
            false,
            with_shared,
            pool_cap,
            &mut cache,
        )
        .expect("pooled gpu cold stage");
        let mut pooled_cpu = super::HostRoutedFfn::new(
            &cuda,
            moe.clone(),
            hidden,
            false,
            with_shared,
            pool_cap,
            &mut cache,
        )
        .expect("pooled cpu cold path");
        let mut gpu_stage = super::ColdExpertStageSlot::new(true);
        let mut cpu_stage = super::ColdExpertStageSlot::new(false);
        let norm_dev = cuda.alloc_f32(hidden).expect("norm_dev");
        let mut gpu_proj = cuda.alloc_f32(hidden).expect("gpu_proj");
        let mut cpu_proj = cuda.alloc_f32(hidden).expect("cpu_proj");

        let mut cold_hits_seen = false;
        for step in 0..4usize {
            let x: Vec<f32> = (0..hidden)
                .map(|i| (((step * hidden + i) as f32) * 0.17 - 0.8).sin() * 0.5)
                .collect();
            norm_dev.upload(&cuda, &x).expect("upload x");
            pooled_gpu
                .run_with_shared_ready(
                    &cuda,
                    &blas,
                    super::Int8Decode::Fast,
                    &norm_dev,
                    &mut gpu_proj,
                    None,
                    Some(&mut gpu_stage),
                )
                .expect("gpu cold step");
            pooled_cpu
                .run_with_shared_ready(
                    &cuda,
                    &blas,
                    super::Int8Decode::Fast,
                    &norm_dev,
                    &mut cpu_proj,
                    None,
                    Some(&mut cpu_stage),
                )
                .expect("cpu cold step");
            let mut got = vec![0.0f32; hidden];
            let mut want = vec![0.0f32; hidden];
            gpu_proj.download(&cuda, &mut got).expect("dl gpu");
            cpu_proj.download(&cuda, &mut want).expect("dl cpu");
            let diff = mantle_testkit::max_abs_diff_checked(&got, &want, "gpu cold stage");
            let scale = want.iter().fold(0.0f32, |m, v| m.max(v.abs()));
            assert!(scale > 1e-3, "scale too small: {scale:.2e}");
            assert!(
                diff < 2e-2 * scale,
                "step {step} (shared={with_shared}): gpu cold stage diff {diff:.2e} vs scale {scale:.2e}"
            );
            if gpu_stage.stage.is_some() {
                cold_hits_seen = true;
            }
        }
        assert!(
            cold_hits_seen && !gpu_stage.failed,
            "expected GPU cold-expert staging to execute at least one cold miss (shared={with_shared})"
        );
    }
}

#[test]
fn resolve_auto_qsa_specache_engages_for_long_context_partial_offload() {
    let mut instance = load_tiny_inkling_nq4(64);
    instance.config.loop_layer_start = 0;
    instance.config.loop_layer_end = 0;
    instance.max_context = 131_072;
    let hidden = instance.config.embedding_length;
    for (idx, layer) in instance.layers.iter_mut().enumerate() {
        layer.attn_window = 0;
        layer.is_recurrent = false;
        layer.shared_kv_source = None;
        layer.head_kv = 4;
        layer.head_dim = 128;
        layer.qsa_indexer = Some(Box::new(mantle_engine::runtime::QsaIndexer {
            qk_proj: seeded_f32_weight(
                &format!("blk.{idx}.qsa.qk"),
                5 * 64,
                hidden,
                7 + idx as u64,
                0.1,
            ),
            q_norm: mantle_engine::runtime::LoadedVec {
                name: format!("blk.{idx}.qsa.q_norm"),
                dtype: mcf::DType::F32,
                values: vec![1.0; 64],
            },
            k_norm: mantle_engine::runtime::LoadedVec {
                name: format!("blk.{idx}.qsa.k_norm"),
                dtype: mcf::DType::F32,
                values: vec![1.0; 64],
            },
            heads: 4,
            head_dim: 64,
            compress_ratio: 16,
            budget: 2048,
            tail: Vec::new(),
            blocks: Vec::new(),
            selected: None,
            selection: Vec::new(),
        }));
    }
    let opts = DeviceOptions {
        max_context: 131_072,
        kv_type: DeviceKvType::Q8,
        moe_placement: Some(MoePlacement::Auto),
        ..DeviceOptions::default()
    };
    let tight_budget = 64 << 20;
    let engaged = super::resolve_auto_qsa_specache_with(
        &instance,
        &opts,
        MoePlacement::Auto,
        1,
        false,
        false,
        tight_budget,
        true,
    )
    .expect("auto qsa specache tight");
    assert!(
        engaged.is_some(),
        "expected exact QSA SpeCache to auto-enable at 131k under tight VRAM"
    );

    let huge_budget = 64usize << 30;
    let fits_all = super::resolve_auto_qsa_specache_with(
        &instance,
        &opts,
        MoePlacement::Auto,
        1,
        false,
        false,
        huge_budget,
        true,
    )
    .expect("auto qsa specache huge");
    assert!(
        fits_all.is_none(),
        "expected dense KV to stay in VRAM when full model + dense KV fit"
    );

    let fp4_opts = DeviceOptions {
        kv_type: DeviceKvType::Fp4,
        ..opts
    };
    assert!(
        super::resolve_auto_qsa_specache_with(
            &instance,
            &fp4_opts,
            MoePlacement::Auto,
            1,
            false,
            false,
            tight_budget,
            true,
        )
        .expect("fp4")
        .is_none()
    );

    instance.max_context = 2048;
    assert!(
        super::resolve_auto_qsa_specache_with(
            &instance,
            &opts,
            MoePlacement::Auto,
            1,
            false,
            false,
            tight_budget,
            true,
        )
        .expect("short ctx")
        .is_none()
    );

    // When all MoE layers fit with headroom above the compact floor, auto QSA
    // SpeCache expands hot_cache_slots so medium contexts stay identity-mapped
    // in VRAM instead of thrashing at the default 2048-slot floor.
    instance.max_context = 131_072;
    let dense_kv_131k =
        super::planned_kv_footprint_with(&instance, DeviceKvType::Q8, 131_072, 1, None)
            .expect("dense 131k kv");
    let headroom_budget = dense_kv_131k / 2;
    let expanded = super::resolve_auto_qsa_specache_with(
        &instance,
        &opts,
        MoePlacement::Auto,
        1,
        false,
        false,
        headroom_budget,
        true,
    )
    .expect("auto qsa specache with headroom")
    .expect("must engage when dense 131k KV does not fit");
    assert!(
        expanded.hot_cache_slots >= 4096,
        "expected expanded hot_cache_slots when all MoE layers fit with headroom, got {}",
        expanded.hot_cache_slots
    );
}

fn synthetic_mamba_hybrid_instance(
    mamba_rms_norm: bool,
    mamba_norm_before_gate: bool,
    with_conv_bias: bool,
    d_state: usize,
) -> Instance {
    use mantle_engine::runtime::MambaLayer;

    let hidden = 64;
    let ffn = 128;
    let vocab = 48;
    let max_context = 64;
    let head_count = 4;
    let head_kv = 2;
    let head_dim = 16;
    let q_dim = head_count * head_dim;
    let kv_stride = head_kv * head_dim;

    let mamba_heads = 4;
    let mamba_head_dim = 16;
    let mamba_inner = mamba_heads * mamba_head_dim;
    let mamba_groups = 2;
    let mamba_group_size = mamba_heads / mamba_groups;
    let conv_channels = mamba_inner + 2 * mamba_groups * d_state;
    let conv_kernel = 4;
    let d_in_proj = mamba_inner + conv_channels + mamba_heads;

    struct Rng(u64);
    impl Rng {
        fn next_f32(&mut self, scale: f32) -> f32 {
            self.0 = self
                .0
                .wrapping_mul(6364136223846793005)
                .wrapping_add(1442695040888963407);
            let u = ((self.0 >> 33) as u32) as f32 / (u32::MAX as f32);
            (u - 0.5) * 2.0 * scale
        }
        fn weight(&mut self, name: &str, rows: usize, cols: usize, scale: f32) -> Weight {
            let mut bytes = Vec::with_capacity(rows * cols * 4);
            for _ in 0..rows * cols {
                bytes.extend_from_slice(&self.next_f32(scale).to_le_bytes());
            }
            Weight::Dense {
                name: name.to_string(),
                mat: Mat::from_owned(rows, cols, ModelDType::F32, bytes).expect("f32 mat"),
            }
        }
        fn vec(&mut self, name: &str, len: usize, base: f32, scale: f32) -> LoadedVec {
            LoadedVec {
                name: name.to_string(),
                dtype: ModelDType::F32,
                values: (0..len).map(|_| base + self.next_f32(scale)).collect(),
            }
        }
    }
    let mut rng = Rng(0x4D41_4D42_4131u64
        ^ ((mamba_rms_norm as u64) << 1)
        ^ ((mamba_norm_before_gate as u64) << 2)
        ^ ((with_conv_bias as u64) << 3)
        ^ ((d_state as u64) << 8));

    let base = supported_instance_with_heads(head_count, head_kv, head_dim);
    let mut config = base.config.clone();
    config.arch = "falcon_h1".to_string();
    config.block_count = 2;
    config.embedding_length = hidden;
    config.ffn_length = ffn;
    config.head_count = head_count;
    config.head_dim = head_dim;
    config.rotary_dim = head_dim;
    config.head_count_kv = vec![head_kv; 2];
    config.rms_epsilon = 1e-5;
    config.context_length = max_context;
    config.vocab_size = vocab;
    config.attention_in_multiplier = 1.15;
    config.attention_out_multiplier = 0.85;
    config.ssm_in_multiplier = 1.25;
    config.ssm_out_multiplier = 0.75;
    config.mamba_rms_norm = mamba_rms_norm;
    config.mamba_norm_before_gate = mamba_norm_before_gate;
    config.time_step_min = 0.001;
    config.time_step_max = 0.1;
    config.time_step_floor = 1e-4;
    config.mamba_inner = mamba_inner;
    config.mamba_head_count = mamba_heads;
    config.mamba_head_dim = mamba_head_dim;
    config.mamba_d_state = d_state;
    config.mamba_groups = mamba_groups;
    config.mamba_conv_channels = conv_channels;
    config.mamba_conv_kernel = conv_kernel;

    let mut layers = Vec::with_capacity(2);
    for l in 0..2 {
        let mut layer = supported_instance_with_heads(head_count, head_kv, head_dim)
            .layers
            .pop()
            .unwrap();
        layer.residual = mantle_engine::runtime::Residual::Single {
            attn_norm: rng.vec(&format!("l{l}.attn_norm"), hidden, 1.0, 0.1),
            ffn_norm: rng.vec(&format!("l{l}.ffn_norm"), hidden, 1.0, 0.1),
        };
        layer.wq = Some(rng.weight(&format!("l{l}.wq"), q_dim, hidden, 0.12));
        layer.wk = Some(rng.weight(&format!("l{l}.wk"), kv_stride, hidden, 0.12));
        layer.wv = Some(rng.weight(&format!("l{l}.wv"), kv_stride, hidden, 0.12));
        layer.wo = Some(rng.weight(&format!("l{l}.wo"), hidden, q_dim, 0.12));
        layer.ffn_up = Some(rng.weight(&format!("l{l}.up"), ffn, hidden, 0.12));
        layer.ffn_gate = Some(rng.weight(&format!("l{l}.gate"), ffn, hidden, 0.12));
        layer.ffn_down = Some(rng.weight(&format!("l{l}.down"), hidden, ffn, 0.12));
        layer.head_count = head_count;
        layer.head_kv = head_kv;
        layer.head_dim = head_dim;
        layer.attn_scale = 1.0 / (head_dim as f32).sqrt();
        layer.attn_cache = AttnCache::new(KvDtype::F16, kv_stride, max_context);
        layer.mamba = Some(MambaLayer {
            controls: mantle_engine::runtime::MixerControls {
                projection: [1.0, 0.85, 0.9, 1.15, 0.75],
                norm_groups: if mamba_rms_norm { mamba_groups } else { 1 },
                key: 0.9,
                mlp_gate: 1.2,
                mlp_down: 0.8,
            },
            in_proj: rng.weight(&format!("l{l}.mamba.in_proj"), d_in_proj, hidden, 0.12),
            out_proj: rng.weight(&format!("l{l}.mamba.out_proj"), hidden, mamba_inner, 0.12),
            conv: ConvKernel {
                name: format!("l{l}.mamba.conv"),
                dtype: ModelDType::F32,
                rows: conv_channels,
                cols: conv_kernel,
                data: (0..conv_channels * conv_kernel)
                    .map(|_| rng.next_f32(0.15))
                    .collect(),
            },
            conv_bias: with_conv_bias
                .then(|| rng.vec(&format!("l{l}.mamba.conv_bias"), conv_channels, 0.0, 0.1)),
            a_log: rng.vec(&format!("l{l}.mamba.a_log"), mamba_heads, -0.5, 0.2),
            d: rng.vec(&format!("l{l}.mamba.d"), mamba_heads, 1.0, 0.1),
            dt_bias: rng.vec(&format!("l{l}.mamba.dt_bias"), mamba_heads, -1.0, 0.3),
            norm: mamba_rms_norm
                .then(|| rng.vec(&format!("l{l}.mamba.norm"), mamba_inner, 1.0, 0.1)),
            inner: mamba_inner,
            head_count: mamba_heads,
            head_dim: mamba_head_dim,
            d_state,
            groups: mamba_groups,
            group_size: mamba_group_size,
            conv_kernel,
            conv_channels,
            conv_state: vec![0.0; (conv_kernel - 1) * conv_channels],
            ssm_state: vec![0.0; mamba_inner * d_state],
        });
        layers.push(layer);
    }

    let mut inst = base;
    inst.config = config;
    inst.embeddings = rng.weight("embed", vocab, hidden, 0.2);
    inst.output = rng.weight("lm_head", vocab, hidden, 0.12);
    inst.head_input =
        mantle_engine::runtime::HeadInput::Norm(rng.vec("out_norm", hidden, 1.0, 0.1));
    inst.layers = layers;
    inst.head_count = head_count;
    inst.rms_epsilon = 1e-5;
    inst.max_context = max_context;
    inst
}

#[test]
fn mamba_hybrid_device_matches_cpu_decode_prefill_cb_park_and_rewind() {
    use mantle_engine::forward::Model as CpuModel;

    let Ok(_) = Cuda::new() else {
        eprintln!("skip: no CUDA device");
        return;
    };
    let _gpu_guard = mantle_testkit::gpu_lock();

    let max_abs = |a: &[f32], b: &[f32]| -> f32 {
        a.iter()
            .zip(b)
            .map(|(x, y)| (x - y).abs())
            .fold(0.0f32, f32::max)
    };

    for (rms_norm, norm_before_gate, with_conv_bias, d_state) in [
        (false, false, true, 12usize),
        (true, true, false, 16usize),
        (true, false, true, 16usize),
    ] {
        let label = format!(
            "rms_norm={rms_norm}, before_gate={norm_before_gate}, bias={with_conv_bias}, d_state={d_state}"
        );
        let cpu_inst =
            synthetic_mamba_hybrid_instance(rms_norm, norm_before_gate, with_conv_bias, d_state);
        let gpu_inst =
            synthetic_mamba_hybrid_instance(rms_norm, norm_before_gate, with_conv_bias, d_state);

        let mut cpu = CpuModel::new(cpu_inst).expect("cpu mamba model");
        let mut gpu = DeviceModel::from_instance(
            Cuda::new().expect("cuda"),
            gpu_inst,
            &DeviceOptions {
                max_context: 64,
                ..DeviceOptions::default()
            },
        )
        .expect("gpu mamba model");
        assert!(
            gpu.supports_continuous_batch(),
            "{label}: Mamba must support CUDA continuous batching"
        );

        // 1. Single-token decode parity (exercises CUDA graph capture & replay).
        let tokens = [3u32, 11, 7, 25, 19, 4, 33, 12, 0, 29];
        for (i, &tok) in tokens.iter().enumerate() {
            let want = cpu.forward_token(tok as i32).expect("cpu decode");
            let got = gpu.forward_token(tok).expect("gpu decode");
            let diff = max_abs(&got, &want);
            assert!(
                diff < 5e-3,
                "{label}: single-token step {i} CPU vs CUDA diff {diff:.3e}"
            );
        }

        // 2. Checkpoint + rewind parity.
        gpu.checkpoint().expect("gpu checkpoint");
        let branch = [5u32, 14, 22, 9];
        let mut orig_branch = Vec::new();
        for &tok in &branch {
            orig_branch.push(gpu.forward_token(tok).expect("gpu branch"));
        }
        assert!(gpu.rewind(tokens.len()), "{label}: rewind to checkpoint");
        for (i, (&tok, want)) in branch.iter().zip(&orig_branch).enumerate() {
            let got = gpu.forward_token(tok).expect("gpu replay");
            let diff = max_abs(&got, want);
            assert!(diff < 1e-5, "{label}: rewind step {i} diff {diff:.3e}");
        }

        // 3. Reset + batched prefill + follow-up decode parity vs CPU.
        cpu.reset();
        gpu.reset().expect("gpu reset");
        let prompt = [2u32, 8, 15, 23, 31, 40, 1, 17, 26];
        let mut cpu_pf = Vec::new();
        for &tok in &prompt {
            cpu_pf = cpu.forward_token(tok as i32).expect("cpu prompt");
        }
        let gpu_pf = gpu.prefill(&prompt).expect("gpu prefill");
        assert!(
            gpu.last_prefill().batched,
            "{label}: expected batched prefill, fallback={:?}",
            gpu.last_prefill().fallback_reason
        );
        let pf_diff = max_abs(&gpu_pf, &cpu_pf);
        assert!(pf_diff < 5e-3, "{label}: prefill diff {pf_diff:.3e}");
        for (i, &tok) in [6u32, 18, 27, 41].iter().enumerate() {
            let want = cpu.forward_token(tok as i32).expect("cpu post-prefill");
            let got = gpu.forward_token(tok).expect("gpu post-prefill");
            let diff = max_abs(&got, &want);
            assert!(
                diff < 5e-3,
                "{label}: post-prefill decode step {i} diff {diff:.3e}"
            );
        }

        // 4. Continuous batching + take_from + park/restore parity.
        gpu.reset().expect("gpu reset for cb");
        let prompt_a = [4u32, 10, 20, 30, 42];
        let prompt_b = [9u32, 13, 21];
        let _ = gpu.prefill(&prompt_a).expect("prefill_a");
        let mut seq_a = super::DeviceSequenceState::take_from(&mut gpu).expect("take_from a");
        let _ = gpu.prefill(&prompt_b).expect("prefill_b");
        let mut seq_b = super::DeviceSequenceState::take_from(&mut gpu).expect("take_from b");

        let mut cpu_a = CpuModel::new(synthetic_mamba_hybrid_instance(
            rms_norm,
            norm_before_gate,
            with_conv_bias,
            d_state,
        ))
        .expect("cpu_a");
        let mut cpu_b = CpuModel::new(synthetic_mamba_hybrid_instance(
            rms_norm,
            norm_before_gate,
            with_conv_bias,
            d_state,
        ))
        .expect("cpu_b");
        for &t in &prompt_a {
            let _ = cpu_a.forward_token(t as i32).expect("cpu_a pf");
        }
        for &t in &prompt_b {
            let _ = cpu_b.forward_token(t as i32).expect("cpu_b pf");
        }

        // Park and restore seq_a before stepping the batch to prove Mamba state survives park/restore.
        let pool = super::PinnedChunkPool::new(4 * 1024 * 1024, 1024 * 1024);
        let parked_a = gpu
            .park_sequence_async(&pool, &mut seq_a, &mut |_| {})
            .expect("park mamba seq_a");
        let fresh_a = super::DeviceSequenceState::new(&gpu).expect("fresh_a");
        let pending_a = gpu
            .restore_parked_sequence_async(&pool, &parked_a, fresh_a)
            .expect("restore mamba seq_a");
        let mut seq_a = pending_a
            .attach_to_primary(&gpu)
            .expect("attach restored seq_a");

        for (step, (&ta, &tb)) in [7u32, 16, 28, 35]
            .iter()
            .zip([2u32, 19, 31, 44].iter())
            .enumerate()
        {
            let want_a = cpu_a.forward_token(ta as i32).expect("cpu_a step");
            let want_b = cpu_b.forward_token(tb as i32).expect("cpu_b step");
            let mut seqs = [&mut seq_a, &mut seq_b];
            let got = gpu
                .step_batch(&mut seqs, &[ta, tb])
                .expect("mamba step_batch");
            let diff_a = max_abs(&got[0], &want_a);
            let diff_b = max_abs(&got[1], &want_b);
            assert!(
                diff_a < 5e-3 && diff_b < 5e-3,
                "{label}: step_batch step {step} diffs a={diff_a:.3e} b={diff_b:.3e}"
            );
        }
    }
}

#[test]
fn mamba_oracles_match_cpu_decode_prefill_and_cb() {
    use mantle_engine::forward::Model as CpuModel;
    use mantle_engine::loader::{LoadOptions, load_model};
    use std::path::PathBuf;

    let max_abs = |a: &[f32], b: &[f32]| -> f32 {
        a.iter()
            .zip(b)
            .map(|(x, y)| (x - y).abs())
            .fold(0.0f32, f32::max)
    };

    for arch in ["falcon_h1", "granitemoehybrid"] {
        let path = PathBuf::from(env!("CARGO_MANIFEST_DIR"))
            .join("../oracle/mamba")
            .join(format!("{arch}.mcf"));
        let mut cpu =
            CpuModel::new(load_model(&path, 64, &LoadOptions::default()).expect("cpu load"))
                .expect("cpu mamba oracle");
        let opts = DeviceOptions {
            kv_type: DeviceKvType::F16,
            max_context: 64,
            moe_placement: Some(MoePlacement::Auto),
            ..DeviceOptions::default()
        };
        let mut gpu = DeviceModel::from_instance(
            Cuda::new().expect("cuda"),
            load_model(&path, 64, &LoadOptions::default()).expect("gpu load"),
            &opts,
        )
        .expect("gpu mamba oracle");

        let prompt = [1u32, 5, 2, 7, 3, 4];
        let mut cpu_last = Vec::new();
        for (step, &tok) in prompt.iter().enumerate() {
            let want = cpu.forward_token(tok as i32).expect("cpu token");
            let got = gpu.forward_token(tok).expect("gpu token");
            let diff = max_abs(&got, &want);
            assert!(diff < 5e-3, "{arch}: decode step {step} max_abs={diff:.3e}");
            cpu_last = want;
        }

        gpu.reset().expect("gpu reset");
        let pf = gpu.prefill(&prompt).expect("gpu prefill");
        let pf_diff = max_abs(&pf, &cpu_last);
        assert!(pf_diff < 5e-3, "{arch}: prefill max_abs={pf_diff:.3e}");

        // Checkpoint + rewind replay parity.
        gpu.reset().expect("gpu reset ckpt");
        for &tok in &prompt[..3] {
            gpu.forward_token(tok).expect("gpu prefix");
        }
        gpu.checkpoint().expect("gpu ckpt");
        let l3 = gpu.forward_token(prompt[3]).expect("gpu t3");
        let l4 = gpu.forward_token(prompt[4]).expect("gpu t4");
        assert!(gpu.rewind(3), "{arch}: rewind to checkpoint");
        let l3_rep = gpu.forward_token(prompt[3]).expect("gpu t3 rep");
        let l4_rep = gpu.forward_token(prompt[4]).expect("gpu t4 rep");
        assert!(
            max_abs(&l3, &l3_rep) < 1e-4 && max_abs(&l4, &l4_rep) < 1e-4,
            "{arch}: rewind replay drift"
        );
    }
}

fn synthetic_mistral5_instance(
    with_moe: bool,
    bias_in_logit_space: bool,
    decay_lower_bound: Option<f32>,
) -> Instance {
    use mantle_engine::runtime::{
        ConvKernel, DsaIndexer, DsaIndexerMode, GdpChannelOrder, GdpLayer, HeadInput,
        LatentMoeExperts, LatentShortcutMoeExpert, LatentShortcutMoeLayer,
        LatentShortcutSharedExpert, Mistral5Config, Mistral5Ffn, Mistral5Globals, Mistral5Layer,
        Residual, WideResidualConn,
    };
    use mcf::DType;

    let hidden = 32usize;
    let intermediate = 48usize;
    let vocab = 64usize;
    let max_ctx = 64usize;
    let streams = 3usize;
    let heads = 4usize;
    let kv_heads = 1usize;
    let head_dim = 32usize;
    let q_dim = heads * head_dim;
    let kv_stride = kv_heads * head_dim;
    let gdp_heads = 2usize;
    let gdp_dk = 16usize;
    let gdp_dv = 16usize;
    let gdp_h = 2usize;
    let conv_k = 3usize;
    let dsa_heads = 2usize;
    let dsa_dim = 16usize;
    let dsa_topk = 3usize;
    let num_experts = 4usize;
    let top_k = 2usize;
    let expert_hidden = 24usize;
    let latent = 16usize;

    struct M5Gen {
        seed: u64,
        streams: usize,
    }
    impl M5Gen {
        fn mat(&mut self, name: &str, rows: usize, cols: usize, scale: f32) -> Weight {
            self.seed += 1;
            let mut s = self.seed.wrapping_mul(0x9E37_79B9_7F4A_7C15);
            let mut bytes = Vec::with_capacity(rows * cols * 4);
            for _ in 0..rows * cols {
                s ^= s << 13;
                s ^= s >> 7;
                s ^= s << 17;
                let u = ((s >> 40) as f32) / ((1u64 << 24) as f32);
                let v = (u * 2.0 - 1.0) * scale;
                bytes.extend_from_slice(&v.to_le_bytes());
            }
            Weight::Dense {
                name: name.to_string(),
                mat: Mat::from_owned_raw(rows, cols, DType::F32, bytes).expect("f32 mat"),
            }
        }
        fn vec(&mut self, name: &str, len: usize, scale: f32, bias: f32) -> LoadedVec {
            self.seed += 1;
            let mut s = self.seed.wrapping_mul(0x9E37_79B9_7F4A_7C15);
            let values = (0..len)
                .map(|_| {
                    s ^= s << 13;
                    s ^= s >> 7;
                    s ^= s << 17;
                    let u = ((s >> 40) as f32) / ((1u64 << 24) as f32);
                    (u * 2.0 - 1.0) * scale + bias
                })
                .collect();
            LoadedVec {
                name: name.to_string(),
                dtype: DType::F32,
                values,
            }
        }
        fn conn(&mut self, label: &str) -> WideResidualConn {
            let s = self.streams;
            WideResidualConn {
                read_logit: self.vec(&format!("{label}.read"), s, 0.25, 0.0),
                write_logit: self.vec(&format!("{label}.write"), s, 0.25, -0.4),
                retention_logit: self.vec(&format!("{label}.ret"), s, 0.25, 2.0),
            }
        }
    }
    let mut g = M5Gen { seed: 100, streams };

    let make_gdp_layer = |g: &mut M5Gen, index: usize, ffn: Mistral5Ffn| -> Layer {
        let q_d = gdp_heads * gdp_dk;
        let k_d = q_d * gdp_h;
        let v_d = gdp_heads * gdp_dv;
        let v_proj_d = v_d * gdp_h;
        let conv_dim = q_d + k_d + v_proj_d;
        let conv_vec = g.vec(&format!("l{index}.conv"), conv_dim * conv_k, 0.15, 0.0);
        let gdp = GdpLayer {
            q_proj: g.mat(&format!("l{index}.wq"), q_d, hidden, 0.18),
            k_proj: g.mat(&format!("l{index}.wk"), k_d, hidden, 0.18),
            v_proj: g.mat(&format!("l{index}.wv"), v_proj_d, hidden, 0.18),
            a_proj: g.mat(&format!("l{index}.wa"), gdp_heads, hidden, 0.18),
            b_proj: g.mat(&format!("l{index}.wb"), gdp_heads * gdp_h, hidden, 0.18),
            z_proj: g.mat(&format!("l{index}.wz"), v_d, hidden, 0.18),
            out_proj: g.mat(&format!("l{index}.wo"), hidden, v_d, 0.18),
            conv: ConvKernel {
                name: format!("l{index}.conv"),
                dtype: DType::F32,
                rows: conv_dim,
                cols: conv_k,
                data: conv_vec.values,
            },
            norm: g.vec(&format!("l{index}.onorm"), v_d, 0.05, 1.0),
            a_log: g.vec(&format!("l{index}.alog"), gdp_heads, 0.2, -0.5),
            dt_bias: g.vec(&format!("l{index}.dt"), gdp_heads, 0.2, 0.0),
            num_key_heads: gdp_heads,
            num_value_heads: gdp_heads,
            head_key_dim: gdp_dk,
            head_value_dim: gdp_dv,
            num_householder: gdp_h,
            channel_order: GdpChannelOrder::Qkv,
            head_major: true,
            norm_before_gate: false,
            l2_eps: 1e-6,
            decay_lower_bound,
            conv_state: vec![0.0; (conv_k - 1) * conv_dim],
            recurrent_state: vec![0.0; gdp_heads * gdp_dk * gdp_dv],
        };
        Layer {
            index,
            is_recurrent: true,
            single_sublayer: false,
            head_count: heads,
            head_kv: 0,
            head_dim,
            kv_head_dim: head_dim,
            attn_type: "linear_attention".to_string(),
            attn_window: 0,
            attn_scale: 0.0,
            no_rope: true,
            fused_q_gate: false,
            value_from_key: false,
            apply_v_norm: false,
            shared_kv_source: None,
            store_full_kv: false,
            rope_inv_freq: None,
            rope_attn_scale: 1.0,
            llama4_query_scale: None,
            layer_scale: 1.0,
            layer_scalar: None,
            ffn_activation: "clamped_relu2".to_string(),
            round_activations_bf16: false,
            per_layer_input: None,
            parallel_moe: None,
            residual: Residual::Single {
                attn_norm: g.vec(&format!("l{index}.anorm"), hidden, 0.05, 1.0),
                ffn_norm: LoadedVec {
                    name: String::new(),
                    dtype: DType::F32,
                    values: Vec::new(),
                },
            },
            post_attn_norm: None,
            post_ffn_norm: None,
            attn_q_norm: None,
            attn_k_norm: None,
            wq: None,
            wk: None,
            wv: None,
            wo: None,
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
            gdp: Some(Box::new(gdp)),
            loop_conditioning: None,
            ngram_embed: None,
            qsa_indexer: None,
            mamba: None,
            cca: None,
            post_attn_residual_scale: None,
            post_mlp_residual_scale: None,
            moe: None,
            zaya_moe: None,
            mistral5: Some(Box::new(Mistral5Layer {
                attn_conn: g.conn(&format!("l{index}.aconn")),
                dsa_indexer: DsaIndexerMode::None,
                ffn,
            })),
            ffn_up: None,
            ffn_gate: None,
            ffn_down: None,
            attn_cache: AttnCache::new(KvDtype::F32, 0, 0),
        }
    };

    let make_dsa_layer =
        |g: &mut M5Gen, index: usize, dsa_mode: DsaIndexerMode, ffn: Mistral5Ffn| -> Layer {
            Layer {
                index,
                is_recurrent: false,
                single_sublayer: false,
                head_count: heads,
                head_kv: kv_heads,
                head_dim,
                kv_head_dim: head_dim,
                attn_type: "full_attention".to_string(),
                attn_window: 0,
                attn_scale: 1.0 / (head_dim as f32).sqrt(),
                no_rope: true,
                fused_q_gate: false,
                value_from_key: false,
                apply_v_norm: false,
                shared_kv_source: None,
                store_full_kv: false,
                rope_inv_freq: None,
                rope_attn_scale: 1.0,
                llama4_query_scale: None,
                layer_scale: 1.0,
                layer_scalar: None,
                ffn_activation: "clamped_relu2".to_string(),
                round_activations_bf16: false,
                per_layer_input: None,
                parallel_moe: None,
                residual: Residual::Single {
                    attn_norm: g.vec(&format!("l{index}.anorm"), hidden, 0.05, 1.0),
                    ffn_norm: LoadedVec {
                        name: String::new(),
                        dtype: DType::F32,
                        values: Vec::new(),
                    },
                },
                post_attn_norm: None,
                post_ffn_norm: None,
                attn_q_norm: None,
                attn_k_norm: None,
                wq: Some(g.mat(&format!("l{index}.wq"), q_dim, hidden, 0.18)),
                wk: Some(g.mat(&format!("l{index}.wk"), kv_stride, hidden, 0.18)),
                wv: Some(g.mat(&format!("l{index}.wv"), kv_stride, hidden, 0.18)),
                wo: Some(g.mat(&format!("l{index}.wo"), hidden, q_dim, 0.18)),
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
                mistral5: Some(Box::new(Mistral5Layer {
                    attn_conn: g.conn(&format!("l{index}.aconn")),
                    dsa_indexer: dsa_mode,
                    ffn,
                })),
                ffn_up: None,
                ffn_gate: None,
                ffn_down: None,
                attn_cache: AttnCache::new(KvDtype::F32, kv_stride, max_ctx),
            }
        };

    let dense_ffn = |g: &mut M5Gen, label: &str| -> Mistral5Ffn {
        Mistral5Ffn::Dense {
            ffn_conn: g.conn(label),
            ffn_norm: g.vec(&format!("{label}.norm"), hidden, 0.05, 1.0),
            w1: g.mat(&format!("{label}.w1"), intermediate, hidden, 0.18),
            w2: g.mat(&format!("{label}.w2"), hidden, intermediate, 0.18),
        }
    };

    let moe_ffn = |g: &mut M5Gen, label: &str| -> Mistral5Ffn {
        let experts = (0..num_experts)
            .map(|e| LatentShortcutMoeExpert {
                w1: g.mat(&format!("{label}.e{e}.w1"), expert_hidden, latent, 0.18),
                w2: g.mat(&format!("{label}.e{e}.w2"), latent, expert_hidden, 0.18),
            })
            .collect();
        Mistral5Ffn::Moe {
            ffn_conn: g.conn(label),
            ffn_norm: Some(g.vec(&format!("{label}.sh_norm"), hidden, 0.05, 1.0)),
            moe: Box::new(LatentShortcutMoeLayer {
                shortcut_read_logit: g.vec(&format!("{label}.sc_read"), streams, 0.25, 0.0),
                shortcut_pre_norm: g.vec(&format!("{label}.sc_norm"), hidden, 0.05, 1.0),
                down_proj: g.mat(&format!("{label}.down"), latent, hidden, 0.18),
                latent_norm: Some(g.vec(&format!("{label}.lnorm"), latent, 0.05, 1.0)),
                up_proj: g.mat(&format!("{label}.up"), hidden, latent, 0.18),
                router: g.mat(&format!("{label}.router"), num_experts, hidden, 0.25),
                router_biases: Some(g.vec(&format!("{label}.rbias"), num_experts, 0.1, 0.0)),
                top_k,
                routed_scale: 2.5,
                router_bias_in_logit_space: bias_in_logit_space,
                experts: LatentMoeExperts::Separate(experts),
                shared: Some(LatentShortcutSharedExpert {
                    w1: g.mat(&format!("{label}.sw1"), expert_hidden, hidden, 0.18),
                    w2: g.mat(&format!("{label}.sw2"), hidden, expert_hidden, 0.18),
                }),
            }),
        }
    };

    let ffn0 = dense_ffn(&mut g, "l0.ffn");
    let ffn2 = if with_moe {
        moe_ffn(&mut g, "l2.ffn")
    } else {
        dense_ffn(&mut g, "l2.ffn")
    };
    let ffn3 = if with_moe {
        moe_ffn(&mut g, "l3.ffn")
    } else {
        Mistral5Ffn::None
    };

    let dsa2 = if with_moe {
        DsaIndexerMode::Full(Box::new(DsaIndexer {
            wq_b: g.mat("l2.dsa.wq_b", dsa_heads * dsa_dim, hidden, 0.18),
            wk: g.mat("l2.dsa.wk", dsa_dim, hidden, 0.18),
            q_norm: g.vec("l2.dsa.qn", hidden, 0.05, 1.0),
            q_norm_bias: g.vec("l2.dsa.qb", hidden, 0.05, 0.0),
            k_norm: g.vec("l2.dsa.kn", dsa_dim, 0.05, 1.0),
            k_norm_bias: g.vec("l2.dsa.kb", dsa_dim, 0.05, 0.0),
            weights_proj: g.mat("l2.dsa.wp", dsa_heads, hidden, 0.2),
            heads: dsa_heads,
            head_dim: dsa_dim,
            topk: dsa_topk,
            norm_eps: 1e-6,
            key_cache: vec![0.0; max_ctx * dsa_dim],
            selected: None,
            selection: Vec::new(),
        }))
    } else {
        DsaIndexerMode::None
    };
    let dsa3 = if with_moe {
        DsaIndexerMode::Shared { source_block: 2 }
    } else {
        DsaIndexerMode::None
    };

    let l0 = make_gdp_layer(&mut g, 0, ffn0);
    let l1 = make_gdp_layer(&mut g, 1, Mistral5Ffn::None);
    let l2 = make_dsa_layer(&mut g, 2, dsa2, ffn2);
    let l3 = make_dsa_layer(&mut g, 3, dsa3, ffn3);

    Instance {
        config: ModelConfig {
            arch: "mistral_large5".to_string(),
            block_count: 4,
            embedding_length: hidden,
            ffn_length: intermediate,
            head_count: heads,
            head_dim,
            rotary_dim: 0,
            head_count_kv: vec![0, 0, kv_heads, kv_heads],
            rms_epsilon: 1e-5,
            post_norm_eps: 0.0,
            rope_freq_base: 10_000.0,
            rope_freq_base_local: 0.0,
            rope_scaling: None,
            context_length: max_ctx,
            vocab_size: vocab,
            sliding_window: 0,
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
            layer_types: vec![
                "linear_attention".into(),
                "linear_attention".into(),
                "full_attention".into(),
                "full_attention".into(),
            ],
            attention_bias: false,
            hidden_act: "clamped_relu2".to_string(),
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
            mistral5: Some(Mistral5Config {
                num_residual_streams: streams,
                wide_residual_max_forget: 0.1,
                activ_tanh_clamp_scale: 16.0,
                moe_latent_size: latent,
                moe_shortcut_pos1: true,
                moe_expert_latent_rms_norm: true,
                moe_router_bias_in_logit_space: bias_in_logit_space,
                dsa_topk,
                dsa_norm_eps: 1e-6,
            }),
        },
        embeddings: g.mat("tok_embeddings", vocab, hidden, 0.4),
        head_input: HeadInput::Norm(g.vec("norm.weight", hidden, 0.05, 1.0)),
        output: g.mat("output.weight", vocab, hidden, 0.25),
        layers: vec![l0, l1, l2, l3],
        max_context: max_ctx,
        embedding_norm: None,
        input_affine: None,
        attention_residual_output_query: None,
        message_queries: None,
        rms_epsilon: 1e-5,
        head_dim,
        head_count: heads,
        max_head_kv: kv_heads,
        max_q_dim: q_dim,
        max_kv_stride: kv_stride,
        rope_inv_freq: Vec::new(),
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
        mistral5: Some(Box::new(Mistral5Globals {
            wide_residual_readout: g.vec("wide_residual_readout", streams, 0.25, 0.0),
        })),
    }
}

#[test]
fn mistral5_device_matches_cpu_decode_prefill_cb_park_and_rewind() {
    use mantle_engine::forward::Model as CpuModel;
    let _gpu_guard = mantle_testkit::gpu_lock();
    let max_abs = |a: &[f32], b: &[f32]| -> f32 {
        a.iter()
            .zip(b)
            .map(|(x, y)| (x - y).abs())
            .fold(0.0f32, f32::max)
    };

    let cases = [
        ("full_score_f16", true, false, None, DeviceKvType::F16, 5e-3),
        (
            "full_logit_lb_q8",
            true,
            true,
            Some(-20.0),
            DeviceKvType::Q8,
            2e-2,
        ),
        ("full_score_fp4", true, false, None, DeviceKvType::Fp4, 4e-1),
        (
            "dense_graphed_f16",
            false,
            false,
            None,
            DeviceKvType::F16,
            5e-3,
        ),
    ];

    for (label, with_moe, bias_logit, decay_lb, kv_type, tol) in cases {
        let mut cpu = CpuModel::new(synthetic_mistral5_instance(with_moe, bias_logit, decay_lb))
            .expect("cpu mistral5");
        let opts = DeviceOptions {
            kv_type,
            max_context: 64,
            ..DeviceOptions::default()
        };
        let mut gpu = DeviceModel::from_instance(
            Cuda::new().expect("cuda"),
            synthetic_mistral5_instance(with_moe, bias_logit, decay_lb),
            &opts,
        )
        .expect("gpu mistral5");

        // 1. Single-token decode across `dsa_topk = 3` (pos 0..2 dense, pos 3..5 sparse full+shared).
        let prompt = [3u32, 11, 7, 19, 2, 29];
        let mut cpu_last = Vec::new();
        let mut gpu_last = Vec::new();
        for (step, &tok) in prompt.iter().enumerate() {
            let want = cpu.forward_token(tok as i32).expect("cpu token");
            let got = gpu.forward_token(tok).expect("gpu token");
            let diff = max_abs(&got, &want);
            assert!(
                diff < tol,
                "{label}: decode step {step} max_abs={diff:.3e} (tol={tol:.1e})"
            );
            cpu_last = want;
            gpu_last = got;
        }
        if !with_moe {
            assert!(
                gpu.graph_stats().graph_launches > 0,
                "{label}: expected CUDA graph replays on dense mistral5"
            );
        }

        // 2. Batched prefill matches both CPU and GPU single-token decode.
        gpu.reset().expect("gpu reset");
        let pf_logits = gpu.prefill(&prompt).expect("gpu prefill");
        assert!(
            gpu.last_prefill().batched,
            "{label}: expected batched prefill"
        );
        let pf_diff = max_abs(&pf_logits, &cpu_last);
        let pf_self = max_abs(&pf_logits, &gpu_last);
        assert!(
            pf_diff < tol && pf_self < 5e-3,
            "{label}: prefill cpu={pf_diff:.3e} (tol={tol:.1e}) self={pf_self:.3e}"
        );

        // 3. Checkpoint + rewind replay parity.
        gpu.reset().expect("gpu reset for ckpt");
        for &tok in &prompt[..4] {
            gpu.forward_token(tok).expect("gpu prefix");
        }
        gpu.checkpoint().expect("gpu checkpoint");
        let l4 = gpu.forward_token(prompt[4]).expect("gpu t4");
        let l5 = gpu.forward_token(prompt[5]).expect("gpu t5");
        assert!(gpu.rewind(4), "{label}: rewind to checkpoint");
        let l4_rep = gpu.forward_token(prompt[4]).expect("gpu t4 replay");
        let l5_rep = gpu.forward_token(prompt[5]).expect("gpu t5 replay");
        assert!(
            max_abs(&l4, &l4_rep) < 1e-4 && max_abs(&l5, &l5_rep) < 1e-4,
            "{label}: rewind replay drift"
        );

        // 4. Continuous batching + take_from + park/restore across staggered lengths crossing dsa_topk.
        gpu.reset().expect("gpu reset for cb");
        let prompt_a = [4u32, 10, 20, 30, 42];
        let prompt_b = [9u32, 13];
        let _ = gpu.prefill(&prompt_a).expect("prefill_a");
        let mut seq_a = super::DeviceSequenceState::take_from(&mut gpu).expect("take_from a");
        let _ = gpu.prefill(&prompt_b).expect("prefill_b");
        let mut seq_b = super::DeviceSequenceState::take_from(&mut gpu).expect("take_from b");

        let mut cpu_a = CpuModel::new(synthetic_mistral5_instance(with_moe, bias_logit, decay_lb))
            .expect("cpu_a");
        let mut cpu_b = CpuModel::new(synthetic_mistral5_instance(with_moe, bias_logit, decay_lb))
            .expect("cpu_b");
        for &t in &prompt_a {
            let _ = cpu_a.forward_token(t as i32).expect("cpu_a pf");
        }
        for &t in &prompt_b {
            let _ = cpu_b.forward_token(t as i32).expect("cpu_b pf");
        }

        let pool = super::PinnedChunkPool::new(4 * 1024 * 1024, 1024 * 1024);
        let parked_a = gpu
            .park_sequence_async(&pool, &mut seq_a, &mut |_| {})
            .expect("park mistral5 seq_a");
        let fresh_a = super::DeviceSequenceState::new(&gpu).expect("fresh_a");
        let pending_a = gpu
            .restore_parked_sequence_async(&pool, &parked_a, fresh_a)
            .expect("restore mistral5 seq_a");
        let mut seq_a = pending_a
            .attach_to_primary(&gpu)
            .expect("attach restored seq_a");

        for (step, (&ta, &tb)) in [7u32, 16, 28, 35]
            .iter()
            .zip([2u32, 19, 31, 44].iter())
            .enumerate()
        {
            let want_a = cpu_a.forward_token(ta as i32).expect("cpu_a step");
            let want_b = cpu_b.forward_token(tb as i32).expect("cpu_b step");
            let mut seqs = [&mut seq_a, &mut seq_b];
            let got = gpu
                .step_batch(&mut seqs, &[ta, tb])
                .expect("mistral5 step_batch");
            let diff_a = max_abs(&got[0], &want_a);
            let diff_b = max_abs(&got[1], &want_b);
            assert!(
                diff_a < tol && diff_b < tol,
                "{label}: step_batch step {step} diffs a={diff_a:.3e} b={diff_b:.3e} (tol={tol:.1e})"
            );
        }
    }
}

fn synthetic_mistral5_stacked_instance(use_tc2: bool) -> Instance {
    use mantle_engine::model::{Mat, NativeExpertMat};
    use mantle_engine::runtime::{
        LatentMoeExperts, LatentShortcutSharedExpert, Mistral5Ffn, StackedLatentExperts, StackedMat,
    };
    use mcf::{DType, ExpertFormat};

    let mut inst = synthetic_mistral5_instance(true, false, None);
    let hidden = inst.config.embedding_length;
    let num_experts = 4usize;
    let expert_hidden = 64usize;
    let latent = 64usize;
    inst.config
        .mistral5
        .as_mut()
        .expect("m5 cfg")
        .moe_latent_size = latent;

    let det_f32_weight = |name: &str, rows: usize, cols: usize, seed: u64, scale: f32| -> Weight {
        let mut s = seed.wrapping_mul(0x9E37_79B9_7F4A_7C15);
        let mut bytes = Vec::with_capacity(rows * cols * 4);
        for _ in 0..rows * cols {
            s ^= s << 13;
            s ^= s >> 7;
            s ^= s << 17;
            let u = ((s >> 40) as f32) / ((1u64 << 24) as f32);
            bytes.extend_from_slice(&((u * 2.0 - 1.0) * scale).to_le_bytes());
        }
        Weight::Dense {
            name: name.to_string(),
            mat: Mat::from_owned_raw(rows, cols, DType::F32, bytes).expect("f32 mat"),
        }
    };

    for (k_idx, layer_idx) in [2usize, 3usize].into_iter().enumerate() {
        let m5 = inst.layers[layer_idx].mistral5.as_deref_mut().expect("m5");
        let Mistral5Ffn::Moe { moe, .. } = &mut m5.ffn else {
            panic!("expected MoE layer");
        };
        let seed_base = (k_idx as u64 + 1) * 100;
        moe.down_proj = det_f32_weight(
            &format!("l{layer_idx}.down"),
            latent,
            hidden,
            seed_base + 1,
            0.12,
        );
        moe.up_proj = det_f32_weight(
            &format!("l{layer_idx}.up"),
            hidden,
            latent,
            seed_base + 2,
            0.12,
        );
        if let Some(ln) = &mut moe.latent_norm {
            ln.values = vec![1.0; latent];
        }
        moe.shared = Some(LatentShortcutSharedExpert {
            w1: det_f32_weight(
                &format!("l{layer_idx}.sw1"),
                expert_hidden,
                hidden,
                seed_base + 3,
                0.12,
            ),
            w2: det_f32_weight(
                &format!("l{layer_idx}.sw2"),
                hidden,
                expert_hidden,
                seed_base + 4,
                0.12,
            ),
        });

        let make_stack = |proj: &str, rows: usize, cols: usize, s_seed: usize| -> StackedMat {
            let codes: Vec<u8> = (0..num_experts * rows * cols / 2)
                .map(|i| {
                    let lo = ((i.wrapping_mul(5) + s_seed) & 0x0F) as u8;
                    let hi = ((i.wrapping_mul(3) + 1) & 0x0F) as u8;
                    lo | (hi << 4)
                })
                .collect();
            let scales: Vec<u8> = (0..num_experts * rows * cols / 32)
                .map(|i| 125 + (i % 5) as u8)
                .collect();
            let shape = [num_experts as u64, rows as u64, cols as u64];
            let mx_payload =
                mcf::encode_native_experts(ExpertFormat::MxFp4, &shape, &codes, &scales, None)
                    .expect("encode mxfp4");
            if !use_tc2 {
                let _ = proj;
                StackedMat::Native(
                    NativeExpertMat::from_owned(
                        DType::MXFP4,
                        [num_experts, rows, cols],
                        mx_payload,
                    )
                    .expect("native expert mat"),
                )
            } else {
                let layout =
                    mcf::native_experts_layout(ExpertFormat::MxFp4, &shape, mx_payload.len())
                        .expect("mx layout");
                let mut f32_vals = vec![0.0f32; num_experts * rows * cols];
                mcf::decode_native_experts_to_f32(&mx_payload, &layout, &mut f32_vals)
                    .expect("decode mxfp4");
                let (dt, tc_payload) = mcf::encode_tc_tensor_stacked(
                    &f32_vals,
                    num_experts,
                    rows,
                    cols,
                    2,
                    64,
                    |_| Ok(mcf::SliceCalibration::default()),
                )
                .expect("encode tc2");
                StackedMat::Quant(
                    Mat::from_owned_raw(num_experts * rows, cols, dt, tc_payload).expect("tc2 mat"),
                )
            }
        };

        moe.experts = LatentMoeExperts::Stacked(Box::new(StackedLatentExperts {
            w1_name: format!("layers.{layer_idx}.experts.w1.weight"),
            w2_name: format!("layers.{layer_idx}.experts.w2.weight"),
            w1: make_stack("w1", expert_hidden, latent, (k_idx + 1) * 17),
            w2: make_stack("w2", latent, expert_hidden, (k_idx + 1) * 29),
            experts: num_experts,
            expert_hidden,
            latent,
        }));
    }
    inst
}

#[test]
fn mistral5_stacked_mxfp4_host_hybrid_and_tc2_match_cpu() {
    use mantle_engine::forward::Model as CpuModel;
    let _gpu_guard = mantle_testkit::gpu_lock();
    let max_abs = |a: &[f32], b: &[f32]| -> f32 {
        a.iter()
            .zip(b)
            .map(|(x, y)| (x - y).abs())
            .fold(0.0f32, f32::max)
    };
    let prompt = [3u32, 11, 7, 19, 2];

    let check_mode = |label: &str,
                      use_tc2: bool,
                      tol: f32,
                      opts: DeviceOptions|
     -> (usize, usize, usize, usize) {
        let mut cpu =
            CpuModel::new(synthetic_mistral5_stacked_instance(use_tc2)).expect("cpu mistral5");
        let mut gpu = DeviceModel::from_instance(
            Cuda::new().expect("cuda"),
            synthetic_mistral5_stacked_instance(use_tc2),
            &opts,
        )
        .expect("gpu mistral5");
        let mut cpu_last = Vec::new();
        let mut gpu_last = Vec::new();
        for (step, &tok) in prompt.iter().enumerate() {
            let want = cpu.forward_token(tok as i32).expect("cpu token");
            let got = gpu.forward_token(tok).expect("gpu token");
            let diff = max_abs(&got, &want);
            assert!(diff < tol, "{label}: decode step {step} diff={diff:.3e}");
            cpu_last = want;
            gpu_last = got;
        }
        gpu.reset().expect("reset");
        let pf = gpu.prefill(&prompt).expect("prefill");
        assert!(
            gpu.last_prefill().batched,
            "{label}: expected batched prefill"
        );
        let pf_diff = max_abs(&pf, &cpu_last);
        let pf_self = max_abs(&pf, &gpu_last);
        assert!(
            pf_diff < tol && pf_self < 1e-4,
            "{label}: prefill cpu_diff={pf_diff:.3e} self_diff={pf_self:.3e}"
        );
        let r = gpu.residency();
        (
            r.device_expert_layers,
            r.host_expert_layers,
            r.host_weight_bytes,
            r.weight_bytes + r.kv_bytes + r.scratch_bytes,
        )
    };

    // 1. Stacked MXFP4 DeviceNative (DeviceOnly)
    let (dev_e, host_e, _, dev_total) = check_mode(
        "mxfp4_device",
        false,
        5e-3,
        DeviceOptions {
            kv_type: DeviceKvType::F16,
            max_context: 64,
            moe_placement: Some(MoePlacement::DeviceOnly),
            ..DeviceOptions::default()
        },
    );
    assert_eq!(dev_e, 2);
    assert_eq!(host_e, 0);

    // 2. Stacked MXFP4 HostOnly
    let (dev_e, host_e, host_wb, host_total) = check_mode(
        "mxfp4_host",
        false,
        5e-3,
        DeviceOptions {
            kv_type: DeviceKvType::F16,
            max_context: 64,
            moe_placement: Some(MoePlacement::HostOnly),
            ..DeviceOptions::default()
        },
    );
    assert_eq!(dev_e, 0);
    assert_eq!(host_e, 2);
    assert!(host_wb > 0);

    // 3. Hybrid split (Auto with budget midway between 0 and 2 device MoE layers -> 1 GPU + 1 Host)
    let mid_budget = (host_total + dev_total) / 2;
    let (dev_e, host_e, host_wb, _) = check_mode(
        "mxfp4_hybrid",
        false,
        5e-3,
        DeviceOptions {
            kv_type: DeviceKvType::F16,
            max_context: 64,
            moe_placement: Some(MoePlacement::Auto),
            vram_budget: Some(mid_budget),
            ..DeviceOptions::default()
        },
    );
    assert_eq!(dev_e, 1);
    assert_eq!(host_e, 1);
    assert!(host_wb > 0);

    // 4. Stacked tc2-64 DeviceTable (DeviceOnly; CPU uses int8 activations, GPU F32 exact -> 2e-2 tol, GPU self < 1e-4)
    let (dev_e, host_e, _, _) = check_mode(
        "tc2_device",
        true,
        2e-2,
        DeviceOptions {
            kv_type: DeviceKvType::F16,
            max_context: 64,
            moe_placement: Some(MoePlacement::DeviceOnly),
            ..DeviceOptions::default()
        },
    );
    assert_eq!(dev_e, 2);
    assert_eq!(host_e, 0);
}

#[test]
fn host_routed_small_nonstream_batch_seeds_hot_pool() {
    let Ok(cuda) = Cuda::new() else {
        eprintln!("skip: no CUDA device");
        return;
    };
    let _gpu_guard = mantle_testkit::gpu_lock();
    let blas = super::Blas::new(&cuda).expect("blas");
    let hidden = 64usize;
    let width = 32usize;
    let experts = 8usize;
    let top_k = 2usize;
    let pool_cap = 2usize;
    let moe = synthetic_stacked_nq4_moe(hidden, width, experts, top_k);
    let mut cache = std::collections::HashMap::new();
    let mut pooled = super::HostRoutedFfn::new(
        &cuda,
        moe.clone(),
        hidden,
        false,
        false,
        pool_cap,
        &mut cache,
    )
    .expect("pooled HostRoutedFfn");
    let mut cpu = super::HostRoutedFfn::new(&cuda, moe, hidden, false, false, 0, &mut cache)
        .expect("cpu HostRoutedFfn");
    let gemm = super::prefill::Gemm::new(&cuda, &blas, super::MmaTerms::One);
    let mut pooled_scratch = super::MoeBatchScratch::default();
    let mut cpu_scratch = super::MoeBatchScratch::default();

    // Prompt prefill (`stream = true`) records routing counts without uploading hot slots.
    let prefill_n = 10usize;
    let pf_xs: Vec<f32> = (0..prefill_n * hidden)
        .map(|i| ((i as f32) * 0.041 - 0.7).sin() * 0.5)
        .collect();
    let pf_dev = cuda.alloc_from(&pf_xs).expect("pf_dev");
    let mut pf_out = cuda.alloc_f32(prefill_n * hidden).expect("pf_out");
    pooled
        .run_batch_streamed(
            &gemm,
            &mut pooled_scratch,
            &pf_dev,
            &mut pf_out,
            prefill_n,
            true,
        )
        .expect("stream prefill");
    assert!(
        !pooled.pool.as_ref().expect("pool").table.is_hot(),
        "stream prefill must leave hot pool unseeded"
    );

    // Small non-stream verify block (`stream = false`) must lazily seed the hot pool.
    let verify_n = 4usize;
    let v_xs: Vec<f32> = (0..verify_n * hidden)
        .map(|i| ((i as f32) * 0.073 + 0.3).cos() * 0.5)
        .collect();
    let v_dev = cuda.alloc_from(&v_xs).expect("v_dev");
    let mut got_dev = cuda.alloc_f32(verify_n * hidden).expect("got_dev");
    let mut want_dev = cuda.alloc_f32(verify_n * hidden).expect("want_dev");
    pooled
        .run_batch_streamed(
            &gemm,
            &mut pooled_scratch,
            &v_dev,
            &mut got_dev,
            verify_n,
            false,
        )
        .expect("verify block");
    assert!(
        pooled.pool.as_ref().expect("pool").table.is_hot(),
        "small non-stream verify batch must seed and activate the VRAM hot pool"
    );
    cpu.run_batch_with_shared(&gemm, &mut cpu_scratch, &v_dev, &mut want_dev, verify_n)
        .expect("cpu ref");
    let mut got = vec![0.0f32; verify_n * hidden];
    let mut want = vec![0.0f32; verify_n * hidden];
    got_dev.download(&cuda, &mut got).expect("dl got");
    want_dev.download(&cuda, &mut want).expect("dl want");
    let diff = mantle_testkit::max_abs_diff_checked(&got, &want, "seeded verify batch");
    assert!(diff < 2e-2, "seeded verify batch diverged: diff={diff:.3e}");
}

#[test]
fn deltanet_conv_silu_batch_snaps_matches_batch_for_k4_and_general_klen() {
    let Ok(cuda) = Cuda::new() else {
        eprintln!("skip: no CUDA device");
        return;
    };
    let _gpu_guard = mantle_testkit::gpu_lock();
    let channels = 48usize;
    let n = 6usize;
    for klen in [3usize, 4, 5] {
        let hist = klen - 1;
        let xs: Vec<f32> = (0..n * channels)
            .map(|i| ((i as f32) * 0.113 - 0.9).sin() * 0.8)
            .collect();
        let ws: Vec<f32> = (0..channels * klen)
            .map(|i| ((i as f32) * 0.067 + 0.4).cos() * 0.6)
            .collect();
        let init_state: Vec<f32> = (0..hist * channels)
            .map(|i| ((i as f32) * 0.091 - 0.3).sin() * 0.5)
            .collect();

        let x_dev = cuda.alloc_from(&xs).expect("x_dev");
        let w_dev = cuda.alloc_from(&ws).expect("w_dev");
        let mut state_ref = cuda.alloc_from(&init_state).expect("state_ref");
        let mut state_snap = cuda.alloc_from(&init_state).expect("state_snap");
        let mut out_ref = cuda.alloc_f32(n * channels).expect("out_ref");
        let mut out_snap = cuda.alloc_f32(n * channels).expect("out_snap");
        let mut snaps_dev = cuda.alloc_f32(n * hist * channels).expect("snaps_dev");

        crate::deltanet_conv_silu_batch(
            &cuda,
            &x_dev,
            &w_dev,
            &mut state_ref,
            &mut out_ref,
            n,
            channels,
            klen,
        )
        .expect("batch ref");
        crate::deltanet_conv_silu_batch_snaps(
            &cuda,
            &x_dev,
            &w_dev,
            &mut state_snap,
            &mut out_snap,
            &mut snaps_dev,
            n,
            channels,
            klen,
        )
        .expect("batch snaps");

        let mut got_out = vec![0.0f32; n * channels];
        let mut want_out = vec![0.0f32; n * channels];
        out_snap.download(&cuda, &mut got_out).expect("dl out_snap");
        out_ref.download(&cuda, &mut want_out).expect("dl out_ref");
        let out_diff =
            mantle_testkit::max_abs_diff_checked(&got_out, &want_out, "conv_silu_snaps out");
        assert_eq!(
            out_diff, 0.0,
            "klen={klen} conv_silu_batch_snaps output must be bit-identical: diff={out_diff:.3e}"
        );

        let mut all_snaps = vec![0.0f32; n * hist * channels];
        snaps_dev.download(&cuda, &mut all_snaps).expect("dl snaps");
        for step in 1..=n {
            let mut prefix_state = cuda.alloc_from(&init_state).expect("prefix_state");
            let mut prefix_out = cuda.alloc_f32(step * channels).expect("prefix_out");
            crate::deltanet_conv_silu_batch(
                &cuda,
                &x_dev,
                &w_dev,
                &mut prefix_state,
                &mut prefix_out,
                step,
                channels,
                klen,
            )
            .expect("prefix ref");
            let mut want_state = vec![0.0f32; hist * channels];
            prefix_state
                .download(&cuda, &mut want_state)
                .expect("dl prefix_state");
            let got_slot = &all_snaps[(step - 1) * hist * channels..step * hist * channels];
            let s_diff =
                mantle_testkit::max_abs_diff_checked(got_slot, &want_state, "conv_silu snap slot");
            assert_eq!(
                s_diff, 0.0,
                "klen={klen} step={step} conv_silu snapshot diverged: diff={s_diff:.3e}"
            );
        }
    }
}

#[test]
fn verify_rollback_reuses_device_buffers_and_evicts_cleanly() {
    let Ok(cuda) = Cuda::new() else {
        eprintln!("skip: no CUDA device");
        return;
    };
    let _gpu_guard = mantle_testkit::gpu_lock();
    let qwen4_path =
        PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../oracle/qwen4_moe/tiny-model/tiny.mcf");
    let opts = DeviceOptions {
        max_context: 64,
        host_routed_experts: true,
        draft_verify_rollback: super::VerifyRollbackPolicy::Replay,
        ..DeviceOptions::default()
    };
    let mut model = DeviceModel::load(cuda, &qwen4_path, &opts).expect("load tiny qwen4");
    let _ = model.prefill(&[5, 12, 3, 27]).expect("prefix");
    let _ = model
        .forward_block(&[19, 4, 15, 22])
        .expect("block 1 supported")
        .expect("block 1 ok");

    let vds_ptr_1 = model
        .verify_device_state
        .as_ref()
        .expect("vds allocated")
        .delta_net[0]
        .2
        .address();
    let rb_ptr_1 = match &model
        .hybrid_rollback
        .as_ref()
        .expect("rb allocated")
        .delta_net[0]
        .bufs
    {
        super::prefill::DeltaNetBufs::Replay { qkv, .. } => qkv.address(),
        super::prefill::DeltaNetBufs::Snapshot { state_snaps, .. } => state_snaps.address(),
    };

    // Partial accept + reset + second verify block must reuse both device allocations
    // rather than freeing and reallocating across rounds.
    model.commit_block(2).expect("partial commit");
    assert!(
        !model
            .verify_device_state
            .as_ref()
            .expect("vds retained")
            .valid,
        "commit_block must disarm verify_device_state"
    );
    assert!(
        model.restore_verify_device_state(None).is_err(),
        "disarmed verify_device_state must reject stale restore"
    );
    model.reset().expect("reset");
    let _ = model.prefill(&[5, 12, 3, 27]).expect("prefix 2");
    let _ = model
        .forward_block(&[19, 4, 15, 22])
        .expect("block 2 supported")
        .expect("block 2 ok");
    let vds_ptr_2 = model
        .verify_device_state
        .as_ref()
        .expect("vds reused")
        .delta_net[0]
        .2
        .address();
    let rb_ptr_2 = match &model.hybrid_rollback.as_ref().expect("rb reused").delta_net[0].bufs {
        super::prefill::DeltaNetBufs::Replay { qkv, .. } => qkv.address(),
        super::prefill::DeltaNetBufs::Snapshot { state_snaps, .. } => state_snaps.address(),
    };
    assert_eq!(
        vds_ptr_1, vds_ptr_2,
        "VerifyDeviceState reallocated across reset"
    );
    assert_eq!(
        rb_ptr_1, rb_ptr_2,
        "HybridRollbackState reallocated across reset"
    );
    model.commit_block(2).expect("commit 2");

    // Tight-VRAM margin rejection must not leave partial or armed rollback state.
    assert!(
        model
            .arm_hybrid_rollback(
                4,
                4,
                super::prefill::HybridRollbackKind::Snapshot,
                usize::MAX
            )
            .is_err(),
        "impossible extra_margin must fail cleanly"
    );
    assert!(
        model.hybrid_rollback.is_none(),
        "failed reallocation must drop stale rollback state"
    );

    // Idle verify buffer eviction reclaims batch_decode, verify_device_state, and hybrid_rollback.
    assert!(model.evict_idle_verify_buffers());
    assert!(model.batch_decode.is_none());
    assert!(model.verify_device_state.is_none());
    assert!(model.hybrid_rollback.is_none());
    assert!(!model.evict_idle_verify_buffers());
}

#[test]
#[ignore = "manual Phase 0 hardware benchmark requiring Qwen4-35B-A3B MCF"]
fn bench_qwen4_phase0_verify_vs_ar() {
    let Ok(cuda) = Cuda::new() else {
        eprintln!("skip: no CUDA device");
        return;
    };
    let _gpu_guard = mantle_testkit::gpu_lock();
    let model_path = std::env::var("MANTLE_PHASE0_MODEL")
        .map(PathBuf::from)
        .unwrap_or_else(|_| mantle_testkit::model_dir().join("Qwen4-35B-A3B.nq4-32-q8-plenq4.mcf"));
    if !model_path.exists() {
        eprintln!("skip: {} not present", model_path.display());
        return;
    }

    let opts = DeviceOptions {
        max_context: 2048,
        kv_type: super::DeviceKvType::Q8,
        moe_placement: Some(super::MoePlacement::Auto),
        draft_verify_rollback: super::VerifyRollbackPolicy::Auto,
        ..DeviceOptions::default()
    };
    let mut model = DeviceModel::load(cuda, &model_path, &opts).expect("load Qwen4-35B-A3B");
    let (used_vram, total_vram) = model.vram_usage().expect("vram_usage");
    eprintln!(
        "Loaded {} (VRAM {:.2} / {:.2} GiB; host MoE {}/{} layers)",
        model_path.display(),
        used_vram as f64 / (1u64 << 30) as f64,
        total_vram as f64 / (1u64 << 30) as f64,
        model.residency().host_expert_layers,
        model.residency().host_expert_layers + model.residency().device_expert_layers,
    );

    let prompt: Vec<u32> = (0..33).map(|i| 100 + (i * 37) % 1000).collect();
    let draft_pool: [u32; 8] = [211, 307, 419, 523, 631, 739, 853, 967];

    // Warm up page cache, hot expert pool, CUDA graphs, and verify rollback buffers.
    let _ = model.prefill(&prompt).expect("warmup prefill");
    let mut tok = 151u32;
    for _ in 0..16 {
        tok = model.forward_token_argmax(tok).expect("warmup ar");
    }
    let _ = model
        .run_verify_block_capturing_streams_argmax(&draft_pool)
        .expect("warmup verify b8");
    let active_mode = model.last_verify_rollback_mode();
    model.commit_block(4).expect("warmup commit b8");
    eprintln!("Active rollback mode under Auto: {active_mode:?}");

    let rounds = 5usize;
    let mut ar_ms = Vec::with_capacity(rounds);
    let mut b2_ms = Vec::with_capacity(rounds);
    let mut b4_ms = Vec::with_capacity(rounds);
    let mut b8_ms = Vec::with_capacity(rounds);
    let mut b8_full_ms = Vec::with_capacity(rounds);

    for r in 0..rounds {
        model.reset().expect("reset round");
        let _ = model.prefill(&prompt).expect("round prefill");
        let mut cur = 151u32;
        for _ in 0..4 {
            cur = model.forward_token_argmax(cur).expect("seed hot pool");
        }
        model.cuda.synchronize().expect("sync before ar");

        let measure_ar = |m: &mut DeviceModel, mut t: u32| -> (u32, f64) {
            let steps = 16usize;
            let t0 = std::time::Instant::now();
            for _ in 0..steps {
                t = m.forward_token_argmax(t).expect("ar step");
            }
            m.cuda.synchronize().expect("sync ar");
            (t, t0.elapsed().as_secs_f64() * 1000.0 / steps as f64)
        };
        let measure_verify = |m: &mut DeviceModel, b: usize, keep: usize, iters: usize| -> f64 {
            let block = &draft_pool[..b];
            m.cuda.synchronize().expect("sync pre-verify");
            let t0 = std::time::Instant::now();
            for _ in 0..iters {
                let _ = m
                    .run_verify_block_capturing_streams_argmax(block)
                    .expect("verify block");
                m.commit_block(keep).expect("commit block");
            }
            m.cuda.synchronize().expect("sync post-verify");
            t0.elapsed().as_secs_f64() * 1000.0 / iters as f64
        };

        // Alternate arm order across odd/even rounds so thermal drift cancels.
        let (ar, v2, v4, v8, v8_full) = if r % 2 == 0 {
            let (_, ar) = measure_ar(&mut model, cur);
            let v2 = measure_verify(&mut model, 2, 1, 8);
            let v4 = measure_verify(&mut model, 4, 2, 6);
            let v8 = measure_verify(&mut model, 8, 4, 4);
            let v8_full = measure_verify(&mut model, 8, 8, 4);
            (ar, v2, v4, v8, v8_full)
        } else {
            let v8_full = measure_verify(&mut model, 8, 8, 4);
            let v8 = measure_verify(&mut model, 8, 4, 4);
            let v4 = measure_verify(&mut model, 4, 2, 6);
            let v2 = measure_verify(&mut model, 2, 1, 8);
            let (_, ar) = measure_ar(&mut model, cur);
            (ar, v2, v4, v8, v8_full)
        };

        eprintln!(
            "Round {}: T_AR={ar:.2} ms | B=2(k=1)={v2:.2} ms ({:.2}x) | B=4(k=2)={v4:.2} ms ({:.2}x) | B=8(k=4)={v8:.2} ms ({:.2}x) | B=8(k=8)={v8_full:.2} ms ({:.2}x)",
            r + 1,
            v2 / ar,
            v4 / ar,
            v8 / ar,
            v8_full / ar,
        );
        ar_ms.push(ar);
        b2_ms.push(v2);
        b4_ms.push(v4);
        b8_ms.push(v8);
        b8_full_ms.push(v8_full);
    }

    // Split forward vs commit_block(keep=4) on B=8 with explicit stream syncs.
    let mut fwd_only_ms = Vec::with_capacity(rounds);
    let mut commit_only_ms = Vec::with_capacity(rounds);
    model.reset().expect("reset split");
    let _ = model.prefill(&prompt).expect("split prefill");
    let mut cur = 151u32;
    for _ in 0..4 {
        cur = model.forward_token_argmax(cur).expect("split seed");
    }
    for _ in 0..rounds {
        model.cuda.synchronize().expect("sync0");
        let t0 = std::time::Instant::now();
        let _ = model
            .run_verify_block_capturing_streams_argmax(&draft_pool)
            .expect("split verify");
        model.cuda.synchronize().expect("sync1");
        let fwd = t0.elapsed().as_secs_f64() * 1000.0;
        let t1 = std::time::Instant::now();
        model.commit_block(4).expect("split commit");
        model.cuda.synchronize().expect("sync2");
        let cmt = t1.elapsed().as_secs_f64() * 1000.0;
        fwd_only_ms.push(fwd);
        commit_only_ms.push(cmt);
    }

    let min_med = |vals: &mut [f64]| -> (f64, f64) {
        vals.sort_by(|a, b| a.total_cmp(b));
        (vals[0], vals[vals.len() / 2])
    };
    let (ar_min, ar_med) = min_med(&mut ar_ms);
    let (b2_min, b2_med) = min_med(&mut b2_ms);
    let (b4_min, b4_med) = min_med(&mut b4_ms);
    let (b8_min, b8_med) = min_med(&mut b8_ms);
    let (b8f_min, b8f_med) = min_med(&mut b8_full_ms);
    let (fwd_min, fwd_med) = min_med(&mut fwd_only_ms);
    let (cmt_min, cmt_med) = min_med(&mut commit_only_ms);

    eprintln!(
        "\n=== Phase 0 Standalone Verify vs AR Summary (5 interleaved rounds, {active_mode:?}) ==="
    );
    eprintln!(
        "  T_AR (B=1 graphed):          min={ar_min:6.2} ms ({:5.1} tok/s) | med={ar_med:6.2} ms ({:5.1} tok/s)",
        1000.0 / ar_min,
        1000.0 / ar_med,
    );
    eprintln!(
        "  T_verify(B=2, keep=1):       min={b2_min:6.2} ms ({:4.2}x T_AR)  | med={b2_med:6.2} ms ({:4.2}x T_AR)",
        b2_min / ar_min,
        b2_med / ar_med,
    );
    eprintln!(
        "  T_verify(B=4, keep=2):       min={b4_min:6.2} ms ({:4.2}x T_AR)  | med={b4_med:6.2} ms ({:4.2}x T_AR)",
        b4_min / ar_min,
        b4_med / ar_med,
    );
    eprintln!(
        "  T_verify(B=8, keep=4):       min={b8_min:6.2} ms ({:4.2}x T_AR)  | med={b8_med:6.2} ms ({:4.2}x T_AR)",
        b8_min / ar_min,
        b8_med / ar_med,
    );
    eprintln!(
        "  T_verify(B=8, keep=8):       min={b8f_min:6.2} ms ({:4.2}x T_AR)  | med={b8f_med:6.2} ms ({:4.2}x T_AR)",
        b8f_min / ar_min,
        b8f_med / ar_med,
    );
    eprintln!(
        "  B=8 split (forward / commit(4)): forward min/med={fwd_min:.2}/{fwd_med:.2} ms | commit min/med={cmt_min:.2}/{cmt_med:.2} ms"
    );
    for mal in [3.5f64, 4.0, 4.5, 5.0] {
        let s_min = (ar_min * mal) / (b8_min + 6.0);
        let s_med = (ar_med * mal) / (b8_med + 6.0);
        eprintln!(
            "  Projected S_b (B=8, T_draft=6ms, MAL={mal:.1}): min-basis={s_min:.2}x | med-basis={s_med:.2}x"
        );
    }
}

#[test]
fn host_routed_router_only_arena_prefill_matches_cpu() {
    let Ok(cuda) = Cuda::new() else {
        eprintln!("skip: no CUDA device");
        return;
    };
    let _gpu_guard = mantle_testkit::gpu_lock();
    let blas = super::Blas::new(&cuda).expect("blas");
    let hidden = 64usize;
    let width = 32usize;
    let experts = 8usize;
    let top_k = 2usize;
    let gemm = super::prefill::Gemm::new(&cuda, &blas, super::MmaTerms::One);

    let shared_ffn = mantle_engine::runtime::MoEShared {
        gate: seeded_f32_weight("shared.gate", width, hidden, 701, 0.2),
        up: seeded_f32_weight("shared.up", width, hidden, 709, 0.2),
        down: seeded_f32_weight("shared.down", hidden, width, 719, 0.2),
        intermediate: width,
        output_gate: None,
    };

    let stacked_plain = synthetic_stacked_nq4_moe(hidden, width, experts, top_k);
    let mut stacked_shared = stacked_plain.clone();
    stacked_shared.shared = Some(shared_ffn.clone());
    let separate_plain = synthetic_separate_table_moe(hidden, width, experts, top_k, false);
    let mut separate_shared = separate_plain.clone();
    separate_shared.shared = Some(shared_ffn);

    let cases = [
        ("stacked-plain", stacked_plain, false),
        ("stacked-shared", stacked_shared, true),
        ("separate-plain", separate_plain, false),
        ("separate-shared", separate_shared, true),
    ];

    for (label, moe, with_shared) in cases {
        let mut cache = std::collections::HashMap::new();
        let mut router_only =
            super::HostRoutedFfn::new(&cuda, moe.clone(), hidden, true, with_shared, 0, &mut cache)
                .expect("router-only HostRoutedFfn");
        let mut cpu = super::HostRoutedFfn::new(&cuda, moe, hidden, false, false, 0, &mut cache)
            .expect("cpu HostRoutedFfn");

        assert!(
            router_only.pool.is_none(),
            "{label}: must have no decode pool"
        );
        assert!(
            router_only.gpu_router.is_some(),
            "{label}: must hold device host router"
        );
        assert!(
            router_only.can_stream_arena(),
            "{label}: router-only host layer must stream via shared arena"
        );
        let (info_e, info_k, info_w, info_h, single_bytes) =
            router_only.arena_stream_info().expect("arena stream info");
        assert_eq!(
            (info_e, info_k, info_w, info_h),
            (experts, top_k, width, hidden)
        );
        assert!(single_bytes > 0);
        assert_eq!(
            router_only.pinned_byte_len() > 0,
            router_only.pinned_experts.is_some()
        );
        assert!(!cpu.can_stream_arena());
        assert_eq!(cpu.pinned_byte_len(), 0);

        let mut arena_scratch = super::MoeBatchScratch::default();
        let mut cpu_scratch = super::MoeBatchScratch::default();

        for &(n, stream) in &[(40usize, true), (4usize, true), (4usize, false)] {
            let xs: Vec<f32> = (0..n * hidden)
                .map(|i| (((i + n * 13) as f32) * 0.047 - 0.9).sin() * 0.65)
                .collect();
            let wrong_xs: Vec<f32> = xs.iter().map(|v| -v).collect();
            let norm = cuda.alloc_from(&xs).expect("norm");
            let wrong_norm = cuda.alloc_from(&wrong_xs).expect("wrong_norm");
            let mut got_dev = cuda.alloc_f32(n * hidden).expect("got_dev");
            let mut want_dev = cuda.alloc_f32(n * hidden).expect("want_dev");
            let mut wrong_dev = cuda.alloc_f32(n * hidden).expect("wrong_dev");

            router_only
                .run_batch_streamed(&gemm, &mut arena_scratch, &norm, &mut got_dev, n, stream)
                .expect("router-only arena batch");
            cpu.run_batch_with_shared(&gemm, &mut cpu_scratch, &norm, &mut want_dev, n)
                .expect("cpu batch");
            cpu.run_batch_with_shared(&gemm, &mut cpu_scratch, &wrong_norm, &mut wrong_dev, n)
                .expect("wrong cpu batch");

            let mut got = vec![0.0f32; n * hidden];
            let mut want = vec![0.0f32; n * hidden];
            let mut wrong = vec![0.0f32; n * hidden];
            got_dev.download(&cuda, &mut got).expect("dl got");
            want_dev.download(&cuda, &mut want).expect("dl want");
            wrong_dev.download(&cuda, &mut wrong).expect("dl wrong");
            let diff = mantle_testkit::max_abs_diff_checked(&got, &want, label);
            let wrong_diff = mantle_testkit::max_abs_diff_checked(&got, &wrong, label);
            let scale = want.iter().fold(0.0f32, |m, v| m.max(v.abs()));
            assert!(
                scale > 1e-3,
                "{label} (n={n}, stream={stream}): near-zero output"
            );
            assert!(
                diff < 2e-2 * scale && diff * 20.0 < wrong_diff,
                "{label} (n={n}, stream={stream}): diff={diff:.2e} wrong={wrong_diff:.2e} scale={scale:.2e}"
            );
        }
    }
}

#[test]
fn host_routed_warm_decode_pool_preserved_across_arena_prefill() {
    let Ok(cuda) = Cuda::new() else {
        eprintln!("skip: no CUDA device");
        return;
    };
    let _gpu_guard = mantle_testkit::gpu_lock();
    let blas = super::Blas::new(&cuda).expect("blas");
    let hidden = 64usize;
    let width = 32usize;
    let experts = 8usize;
    let top_k = 2usize;
    let pool_cap = 2usize;

    let mut moe = synthetic_stacked_nq4_moe(hidden, width, experts, top_k);
    let mut router_bytes = Vec::with_capacity(experts * hidden * 4);
    for e in 0..experts {
        for c in 0..hidden {
            let v = if c == e { 5.0f32 } else { 0.0f32 };
            router_bytes.extend_from_slice(&v.to_le_bytes());
        }
    }
    moe.router = Weight::Dense {
        name: "router".to_string(),
        mat: Mat::from_owned(experts, hidden, ModelDType::F32, router_bytes).expect("router mat"),
    };

    let mut cache = std::collections::HashMap::new();
    let mut pooled = super::HostRoutedFfn::new(
        &cuda,
        moe.clone(),
        hidden,
        false,
        false,
        pool_cap,
        &mut cache,
    )
    .expect("pooled");
    let mut cpu =
        super::HostRoutedFfn::new(&cuda, moe, hidden, false, false, 0, &mut cache).expect("cpu");

    // Warm the decode pool with experts [1, 3].
    {
        let super::HostRoutedFfn { block, pool, .. } = &mut pooled;
        let pool = pool.as_mut().expect("pool");
        assert!(
            pool.prefetch_experts(&cuda, block, hidden, &[1, 1, 3, 3])
                .expect("warm prefetch")
        );
    }
    let resident_before: Vec<usize> = {
        let pool = pooled.pool.as_ref().expect("pool");
        assert!(pool.table.is_hot());
        (0..experts)
            .filter(|&e| pool.table.is_resident(e))
            .collect()
    };
    assert_eq!(resident_before, vec![1, 3]);

    // Prefill a disjoint batch routing strictly to [5, 7].
    let n = 32usize;
    let mut prefill_xs = Vec::with_capacity(n * hidden);
    for r in 0..n {
        let mut row = vec![0.1f32; hidden];
        row[5] = 4.5 + (r % 3) as f32 * 0.1;
        row[7] = 4.0 + (r % 5) as f32 * 0.1;
        prefill_xs.extend_from_slice(&row);
    }
    let gemm = super::prefill::Gemm::new(&cuda, &blas, super::MmaTerms::One);
    let mut arena_scratch = super::MoeBatchScratch::default();
    let mut cpu_scratch = super::MoeBatchScratch::default();
    let norm_pf = cuda.alloc_from(&prefill_xs).expect("norm_pf");
    let mut got_pf = cuda.alloc_f32(n * hidden).expect("got_pf");
    let mut want_pf = cuda.alloc_f32(n * hidden).expect("want_pf");
    pooled
        .run_batch_streamed(&gemm, &mut arena_scratch, &norm_pf, &mut got_pf, n, true)
        .expect("arena prefill");
    cpu.run_batch_with_shared(&gemm, &mut cpu_scratch, &norm_pf, &mut want_pf, n)
        .expect("cpu prefill");

    let mut got = vec![0.0f32; n * hidden];
    let mut want = vec![0.0f32; n * hidden];
    got_pf.download(&cuda, &mut got).expect("dl got_pf");
    want_pf.download(&cuda, &mut want).expect("dl want_pf");
    let diff = mantle_testkit::max_abs_diff_checked(&got, &want, "disjoint prefill");
    let scale = want.iter().fold(0.0f32, |m, v| m.max(v.abs()));
    assert!(scale > 1e-3 && diff < 2e-2 * scale);

    let resident_after: Vec<usize> = {
        let pool = pooled.pool.as_ref().expect("pool");
        assert!(pool.table.is_hot(), "warm decode pool must stay hot");
        (0..experts)
            .filter(|&e| pool.table.is_resident(e))
            .collect()
    };
    assert_eq!(
        resident_after, resident_before,
        "shared-arena prefill must leave decode hot pool resident set untouched"
    );

    // Decoding [1, 3] immediately after prefill serves 100% from the preserved GPU pool.
    let mut x_13 = vec![0.1f32; hidden];
    x_13[1] = 4.5;
    x_13[3] = 4.0;
    let norm_13 = cuda.alloc_from(&x_13).expect("norm_13");
    let mut pooled_proj = cuda.alloc_f32(hidden).expect("pooled_proj");
    let mut cpu_proj = cuda.alloc_f32(hidden).expect("cpu_proj");
    pooled
        .run_with_shared(
            &cuda,
            &blas,
            super::Int8Decode::Fast,
            &norm_13,
            &mut pooled_proj,
        )
        .expect("post-prefill decode");
    cpu.run_with_shared(
        &cuda,
        &blas,
        super::Int8Decode::Fast,
        &norm_13,
        &mut cpu_proj,
    )
    .expect("post-prefill cpu decode");
    let mut got_d = vec![0.0f32; hidden];
    let mut want_d = vec![0.0f32; hidden];
    pooled_proj.download(&cuda, &mut got_d).expect("dl got_d");
    cpu_proj.download(&cuda, &mut want_d).expect("dl want_d");
    let diff_d = mantle_testkit::max_abs_diff_checked(&got_d, &want_d, "post-prefill warm hit");
    let scale_d = want_d.iter().fold(0.0f32, |m, v| m.max(v.abs()));
    assert!(scale_d > 1e-3 && diff_d < 2e-2 * scale_d);
    let pool = pooled.pool.as_ref().expect("pool");
    assert_eq!(pool.gpu_slots, top_k);
    assert_eq!(pool.cpu_slots, 0);
}

#[test]
fn auto_placement_4gb_and_12gb_wide_moe_avoids_cap2_fragmentation() {
    assert_eq!(super::min_decode_pool_cap(1), 0);
    assert_eq!(super::min_decode_pool_cap(8), 2);
    assert_eq!(super::min_decode_pool_cap(32), 2);
    assert_eq!(super::min_decode_pool_cap(64), 4);
    assert_eq!(super::min_decode_pool_cap(128), 8);
    assert_eq!(super::min_decode_pool_cap(256), 16);

    let mut instance = load_tiny_inkling_nq4(64);
    instance.config.loop_layer_start = 0;
    instance.config.loop_layer_end = 0;
    instance.config.loop_passes_max = 1;
    instance.config.block_residual_layers = 0;
    instance.attention_residual_output_query = None;
    let hidden = instance.config.embedding_length;
    let experts = 128usize;
    let width = 4096usize;
    let layer_count = 48usize;

    let gu_dt = mcf::nq_dtype(32).expect("nq4-32 dtype");
    let gu_len = mcf::nq_payload_layout_for(&[(experts * 2 * width) as u64, hidden as u64], gu_dt)
        .expect("gu layout")
        .total_bytes as usize;
    let dn_len = mcf::nq_payload_layout_for(&[(experts * hidden) as u64, width as u64], gu_dt)
        .expect("dn layout")
        .total_bytes as usize;
    // Share one Arc-backed Mat pair across all cloned layers to keep test RAM ~57 MiB.
    let gu_mat =
        Mat::from_owned_raw(experts * 2 * width, hidden, gu_dt, vec![0u8; gu_len]).expect("gu mat");
    let dn_mat =
        Mat::from_owned_raw(experts * hidden, width, gu_dt, vec![0u8; dn_len]).expect("dn mat");
    let router_bytes: Vec<u8> = vec![0.05f32; experts * hidden]
        .into_iter()
        .flat_map(f32::to_le_bytes)
        .collect();
    let router_mat =
        Mat::from_owned(experts, hidden, mcf::DType::F32, router_bytes).expect("router mat");

    let mut layers = Vec::with_capacity(layer_count);
    while layers.len() < layer_count {
        let chunk = load_tiny_inkling_nq4(64);
        for mut l in chunk.layers {
            if l.moe.is_none() {
                continue;
            }
            let idx = layers.len();
            l.shared_kv_source = None;
            l.attn_window = 0;
            let moe = l.moe.as_mut().expect("template moe");
            moe.shared = None;
            if let mantle_engine::runtime::MoEExperts::Stacked(stacked) = &mut moe.experts {
                stacked.experts = experts;
                stacked.intermediate = width;
                stacked.gate_up = mantle_engine::runtime::StackedMat::Quant(gu_mat.clone());
                stacked.down = mantle_engine::runtime::StackedMat::Quant(dn_mat.clone());
            }
            if !moe.expert_bias.is_empty() {
                moe.expert_bias.values.resize(experts, 0.0);
            }
            moe.router = mantle_engine::runtime::Weight::Dense {
                name: format!("blk.{idx}.ffn_gate_inp.weight"),
                mat: router_mat.clone(),
            };
            layers.push(l);
            if layers.len() == layer_count {
                break;
            }
        }
    }
    instance.layers = layers;
    instance.config.block_count = layer_count;
    if !instance.config.head_count_kv.is_empty() {
        let kv_h = instance.config.head_count_kv[0];
        instance.config.head_count_kv = vec![kv_h; layer_count];
    }
    if !instance.config.layer_types.is_empty() {
        let lt = instance.config.layer_types[0].clone();
        instance.config.layer_types = vec![lt; layer_count];
    }

    let all_host = vec![false; layer_count];
    let base_w = super::planned_weight_footprint_with(&instance, false, &all_host, &all_host)
        .expect("base w fp");
    let (base_aux, _) =
        super::planned_aux_bytes(&instance, &all_host, &all_host, 1).expect("base aux");
    let kv_reserve =
        super::moe_kv_reserve(&instance, DeviceKvType::F16, 1, None, true, false, 64, 64)
            .expect("kv reserve");
    let base_no_scratch = base_w + base_aux + kv_reserve;
    let moe0 = instance.layers[0].moe.as_ref().expect("moe0");
    let moe_fp = planned_device_moe_footprint(moe0, hidden).expect("moe fp");
    let router_fp = super::DeviceHostRouter::planned_footprint(moe0, hidden);
    let pool8_fp = super::host_expert_pool_footprint(moe0, hidden, false, 8).expect("pool8");
    let pool2_fp = super::host_expert_pool_footprint(moe0, hidden, false, 2).expect("pool2");
    let floor = super::min_decode_pool_cap(experts);
    assert_eq!(floor, 8);

    // 1. 4 GiB GPU (< 6 GiB threshold): wide 128-expert layers skip decode
    // pools altogether and keep DeviceHostRouter for shared-arena prefill.
    let budget_4g = 4usize << 30;
    let leftover_4g = moe_fp * 8;
    let scratch_4g = budget_4g - base_no_scratch - leftover_4g;
    let (on_dev_4g, _, routers_4g, pools_4g) = super::plan_all_moe_residency_with(
        &instance,
        MoePlacement::Auto,
        DeviceKvType::F16,
        1,
        None,
        budget_4g,
        scratch_4g,
        0,
        true,
        false,
        64,
        64,
    )
    .expect("4 GiB plan");
    assert!(on_dev_4g.iter().all(|&d| !d));
    for i in 0..layer_count {
        assert_eq!(
            pools_4g[i], 0,
            "4 GiB wide MoE layer {i} must not fragment into tiny pool"
        );
        assert!(
            routers_4g[i],
            "4 GiB wide MoE layer {i} must keep DeviceHostRouter for shared-arena prefill"
        );
    }

    // 2. 12 GiB GPU with room above the 768 MiB headroom: admitted layers jump
    // straight to >= 8 slots (dropping standalone router), remaining stay
    // router-only for shared-arena prefill, with zero cap=2/4/6 pools.
    let budget_12g = 12usize << 30;
    let growth_extra_12g =
        super::host_pool_headroom_for_budget(budget_12g).saturating_sub(super::FIT_HEADROOM);
    let leftover_12g = growth_extra_12g + router_fp * layer_count + pool8_fp * 6;
    assert!(
        leftover_12g < moe_fp * (layer_count / 4),
        "test budget must stay in partial-offload spread regime"
    );
    let scratch_12g = budget_12g - base_no_scratch - leftover_12g;
    let (on_dev_12g, _, routers_12g, pools_12g) = super::plan_all_moe_residency_with(
        &instance,
        MoePlacement::Auto,
        DeviceKvType::F16,
        1,
        None,
        budget_12g,
        scratch_12g,
        0,
        true,
        false,
        64,
        64,
    )
    .expect("12 GiB plan");
    assert!(on_dev_12g.iter().all(|&d| !d));
    let mut pooled_count = 0usize;
    let mut router_only_count = 0usize;
    for i in 0..layer_count {
        if pools_12g[i] > 0 {
            pooled_count += 1;
            assert!(
                pools_12g[i] >= floor,
                "12 GiB layer {i} got sub-floor cap {} < {floor}",
                pools_12g[i]
            );
            assert!(!routers_12g[i], "pooled layer {i} drops standalone router");
        } else {
            router_only_count += 1;
            assert!(routers_12g[i], "unpooled layer {i} keeps DeviceHostRouter");
        }
    }
    assert!(
        pooled_count >= 6,
        "expected >= 6 pooled layers on 12 GiB, got {pooled_count}"
    );
    assert!(
        router_only_count > 0,
        "expected remaining layers to stay router-only"
    );

    // 3. 12 GiB GPU with only enough leftover for a legacy cap=2 pool (< cap=8):
    // must refuse sub-floor fragmentation and keep every layer router-only.
    assert!(pool2_fp < pool8_fp.saturating_sub(router_fp));
    let leftover_tight = growth_extra_12g + router_fp * layer_count + pool2_fp;
    let scratch_tight = budget_12g - base_no_scratch - leftover_tight;
    let (on_dev_tight, _, routers_tight, pools_tight) = super::plan_all_moe_residency_with(
        &instance,
        MoePlacement::Auto,
        DeviceKvType::F16,
        1,
        None,
        budget_12g,
        scratch_tight,
        0,
        true,
        false,
        64,
        64,
    )
    .expect("12 GiB tight plan");
    assert!(on_dev_tight.iter().all(|&d| !d));
    for i in 0..layer_count {
        assert_eq!(
            pools_tight[i], 0,
            "tight 12 GiB layer {i} must not allocate sub-floor pool"
        );
        assert!(
            routers_tight[i],
            "tight 12 GiB layer {i} must keep DeviceHostRouter"
        );
    }
}
