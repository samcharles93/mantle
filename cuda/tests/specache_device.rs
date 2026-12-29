//! Integration tests for the three-tier CUDA SpeCache runtime (`DeviceModel`).
//!
//! Exercises:
//! 1. Short context (`pos < sinks + recent`) F16 and Q8 exact parity vs dense CUDA.
//! 2. Beyond-window (`pos >= sinks + recent`) decode parity for 2-bit and 1-bit
//!    proxies across F16 and Q8 (including full-middle exact regime, sparse Top-K
//!    CLOCK eviction, lazy calibration from a short prompt, and live telemetry).
//! 3. Long multi-tile chunked prefill (`prompt > 2048` spanning double-buffered
//!    VRAM tiles) exact parity vs dense CUDA (F16 and Q8) plus post-prefill decode.
//! 4. `reset()` and `rewind()` exact parity across wrapped recent rings.
//! 5. `fit_context` under a tight synthetic `vram_budget`, proving >= 8x context
//!    unlock over dense F16.
//! 6. Runtime guards (`supports_continuous_batch`, `can_excise_kv`,
//!    `DeviceSequenceState::new`, looped model rejection, invalid options,
//!    and shared-KV consumer layers).

use std::path::PathBuf;

use mantle_cuda::{
    Cuda, DeviceError, DeviceKvType, DeviceModel, DeviceOptions, DeviceSequenceState,
    DeviceSpecacheOptions, FIT_HEADROOM, PinnedChunkPool, SpecacheProxyBits, VerifyRollbackMode,
    VerifyRollbackPolicy,
};
use mantle_engine::kv::{AttnCache, KvDtype};
use mantle_engine::model::Mat;
use mantle_engine::runtime::{
    HeadInput, Instance, Layer, LoadedVec, ModelConfig, QsaIndexer, Residual, Weight,
};
use mantle_testkit::max_abs_diff_checked;
use mcf::DType as ModelDType;

fn device_or_skip() -> Option<Cuda> {
    match Cuda::new() {
        Ok(cuda) => Some(cuda),
        Err(error) if error.is_unavailable() => {
            mantle_testkit::skip!("skipping SpeCache device tests: {error}");
            None
        }
        Err(error) => panic!("CUDA device exists but initialization failed: {error}"),
    }
}

fn pseudo_weight(name: &str, rows: usize, cols: usize, seed: u64, scale: f32) -> Weight {
    let mut state = seed ^ 0x9E37_79B9_7F4A_7C15;
    let mut bytes = Vec::with_capacity(rows * cols * 4);
    for _ in 0..(rows * cols) {
        state = state
            .wrapping_mul(6364136223846793005)
            .wrapping_add(1442695040888963407);
        let u = ((state >> 32) as u32) as f32 / (u32::MAX as f32 / 2.0) - 1.0;
        bytes.extend_from_slice(&(u * scale).to_le_bytes());
    }
    let mat = Mat::from_owned(rows, cols, ModelDType::F32, bytes).expect("owned f32 mat");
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

fn rope_inv_freq(head_dim: usize, base: f64) -> Vec<f64> {
    let half = head_dim / 2;
    (0..half)
        .map(|i| 1.0 / base.powf((2 * i) as f64 / head_dim as f64))
        .collect()
}

/// Builds a deterministic synthetic multi-layer GQA transformer `Instance`
/// suitable for fast GPU parity and budgeting tests without external model files.
#[allow(clippy::too_many_arguments)]
fn synthetic_gqa_instance(
    n_layers: usize,
    hidden: usize,
    ffn: usize,
    head_count: usize,
    head_kv: usize,
    head_dim: usize,
    vocab: usize,
    max_context: usize,
    shared_last_layer: bool,
) -> Instance {
    let q_dim = head_count * head_dim;
    let kv_stride = head_kv * head_dim;
    let inv_freq = rope_inv_freq(head_dim, 10_000.0);
    let attn_scale = (1.0 / (head_dim as f64).sqrt()) as f32;

    let config = ModelConfig {
        arch: "qwen3".to_string(),
        block_count: n_layers,
        embedding_length: hidden,
        ffn_length: ffn,
        head_count,
        head_dim,
        rotary_dim: head_dim,
        head_count_kv: vec![head_kv; n_layers],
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
        layer_types: vec!["full_attention".to_string(); n_layers],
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

    let w_scale = 0.35 / (hidden as f32).sqrt();
    let qk_scale = 1.2 / (hidden as f32).sqrt();
    let vo_scale = 1.5 / (hidden as f32).sqrt();
    let mut layers = Vec::with_capacity(n_layers);
    for idx in 0..n_layers {
        let base_seed = 1000 + (idx as u64) * 97;
        let shared_kv_source = if shared_last_layer && idx + 1 == n_layers && n_layers >= 2 {
            Some(idx - 1)
        } else {
            None
        };
        let cache_len = if shared_kv_source.is_some() {
            0
        } else {
            max_context
        };
        layers.push(Layer {
            index: idx,
            is_recurrent: false,
            single_sublayer: false,
            head_count,
            head_kv,
            head_dim,
            kv_head_dim: head_dim,
            attn_type: "full_attention".to_string(),
            attn_window: 0,
            attn_scale,
            no_rope: false,
            fused_q_gate: false,
            value_from_key: false,
            apply_v_norm: false,
            shared_kv_source,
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
            residual: Residual::Single {
                attn_norm: ones_vec(&format!("layers.{idx}.attn_norm"), hidden),
                ffn_norm: ones_vec(&format!("layers.{idx}.ffn_norm"), hidden),
            },
            post_attn_norm: None,
            post_ffn_norm: None,
            attn_q_norm: None,
            attn_k_norm: None,
            wq: Some(pseudo_weight(
                &format!("layers.{idx}.wq"),
                q_dim,
                hidden,
                base_seed + 1,
                qk_scale,
            )),
            wk: Some(pseudo_weight(
                &format!("layers.{idx}.wk"),
                kv_stride,
                hidden,
                base_seed + 2,
                qk_scale,
            )),
            wv: Some(pseudo_weight(
                &format!("layers.{idx}.wv"),
                kv_stride,
                hidden,
                base_seed + 3,
                vo_scale,
            )),
            wo: Some(pseudo_weight(
                &format!("layers.{idx}.wo"),
                hidden,
                q_dim,
                base_seed + 4,
                vo_scale,
            )),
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
            ffn_up: Some(pseudo_weight(
                &format!("layers.{idx}.ffn_up"),
                ffn,
                hidden,
                base_seed + 5,
                w_scale,
            )),
            ffn_gate: Some(pseudo_weight(
                &format!("layers.{idx}.ffn_gate"),
                ffn,
                hidden,
                base_seed + 6,
                w_scale,
            )),
            ffn_down: Some(pseudo_weight(
                &format!("layers.{idx}.ffn_down"),
                hidden,
                ffn,
                base_seed + 7,
                w_scale,
            )),
            attn_cache: AttnCache::new(KvDtype::F16, kv_stride, cache_len),
        });
    }

    Instance {
        config,
        embeddings: pseudo_weight("embed_tokens", vocab, hidden, 17, 0.8),
        head_input: HeadInput::Norm(ones_vec("output_norm", hidden)),
        output: pseudo_weight("lm_head", vocab, hidden, 29, 0.4),
        layers,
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
        rope_inv_freq: inv_freq,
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

fn make_tokens(seed: u32, len: usize, vocab: usize) -> Vec<u32> {
    (0..len)
        .map(|i| (seed.wrapping_add((i as u32).wrapping_mul(13))) % (vocab as u32))
        .collect()
}

fn rel_err(got: &[f32], want: &[f32]) -> (f32, f32) {
    let abs = max_abs_diff_checked(got, want, "logits");
    let scale = want.iter().fold(0.0f32, |m, v| m.max(v.abs())).max(1e-30);
    (abs, abs / scale)
}

#[test]
fn short_context_f16_and_q8_match_dense() {
    let Some(_) = device_or_skip() else { return };
    let _gpu = mantle_testkit::gpu_lock();

    let vocab = 64;
    let max_ctx = 128;
    let prompt = make_tokens(3, 24, vocab);
    let wrong_prompt = make_tokens(19, 24, vocab);
    let decode_toks = make_tokens(7, 12, vocab);

    for (kv_type, max_abs_tol) in [(DeviceKvType::F16, 1e-4f32), (DeviceKvType::Q8, 3e-3f32)] {
        let dense_opts = DeviceOptions {
            max_context: max_ctx,
            kv_type,
            ..DeviceOptions::default()
        };
        let sc_opts = DeviceOptions {
            max_context: max_ctx,
            kv_type,
            specache: Some(DeviceSpecacheOptions {
                top_k: 16,
                sinks: 4,
                recent: 64,
                hot_cache_slots: 32,
                bits: SpecacheProxyBits::TwoBit,
                calibrate_channels: true,
            }),
            ..DeviceOptions::default()
        };

        let mut dense = DeviceModel::from_instance(
            Cuda::new().expect("cuda"),
            synthetic_gqa_instance(2, 64, 128, 4, 2, 32, vocab, max_ctx, false),
            &dense_opts,
        )
        .expect("dense load");
        assert!(dense.specache_stats().is_none());
        assert_eq!(dense.residency().specache_proxy_bytes, 0);
        assert_eq!(dense.residency().specache_exact_cache_bytes, 0);
        assert_eq!(dense.residency().specache_host_kv_bytes, 0);

        let mut sc = DeviceModel::from_instance(
            Cuda::new().expect("cuda"),
            synthetic_gqa_instance(2, 64, 128, 4, 2, 32, vocab, max_ctx, false),
            &sc_opts,
        )
        .expect("specache load");

        let mut wrong = DeviceModel::from_instance(
            Cuda::new().expect("cuda"),
            synthetic_gqa_instance(2, 64, 128, 4, 2, 32, vocab, max_ctx, false),
            &dense_opts,
        )
        .expect("wrong dense load");

        let dense_pf = dense.prefill(&prompt).expect("dense prefill");
        let sc_pf = sc.prefill(&prompt).expect("sc prefill");
        let wrong_pf = wrong.prefill(&wrong_prompt).expect("wrong prefill");
        let (pf_abs, pf_rel) = rel_err(&sc_pf, &dense_pf);
        let (wrong_abs, _) = rel_err(&wrong_pf, &dense_pf);
        eprintln!(
            "short_context {kv_type:?} prefill: abs={pf_abs:.3e} rel={pf_rel:.3e} wrong_prompt={wrong_abs:.3e}"
        );
        assert!(
            pf_abs < max_abs_tol,
            "short_context {kv_type:?} prefill diff {pf_abs:.3e} >= {max_abs_tol:.3e}"
        );
        assert!(wrong_abs > 1e-2, "discrimination too weak: {wrong_abs:.3e}");

        let mut worst_abs = 0.0f32;
        for &tok in &decode_toks {
            let d_out = dense.forward_token(tok).expect("dense decode");
            let s_out = sc.forward_token(tok).expect("sc decode");
            let (abs, _) = rel_err(&s_out, &d_out);
            worst_abs = worst_abs.max(abs);
        }
        eprintln!("short_context {kv_type:?} decode worst_abs={worst_abs:.3e}");
        assert!(
            worst_abs < max_abs_tol,
            "short_context {kv_type:?} decode diff {worst_abs:.3e} >= {max_abs_tol:.3e}"
        );

        let stats = sc.specache_stats().expect("specache stats");
        assert_eq!(
            stats.proxy_steps, 0,
            "short context must stay on exact path"
        );
        assert!(
            stats.host_kv_bytes_allocated > 0,
            "host KV pages must be allocated once tokens are written"
        );
    }
}

#[test]
fn beyond_window_decode_2bit_and_1bit_f16_and_q8() {
    let Some(_) = device_or_skip() else { return };
    let _gpu = mantle_testkit::gpu_lock();

    let vocab = 64;
    let max_ctx = 256;
    // Prompt 36 + 10 decode steps -> middle pool grows 21..30 <= top_k=32 (full-middle exact).
    // Then 20 more decode steps -> middle pool grows 31..50 > top_k=32 (sparse Top-K + CLOCK).
    let prompt = make_tokens(5, 36, vocab);
    let wrong_prompt = make_tokens(31, 36, vocab);
    let exact_decode = make_tokens(11, 10, vocab);
    let sparse_decode = make_tokens(23, 20, vocab);

    for (bits, kv_type, exact_tol) in [
        (SpecacheProxyBits::TwoBit, DeviceKvType::F16, 1e-4f32),
        (SpecacheProxyBits::OneBit, DeviceKvType::F16, 1e-4f32),
        (SpecacheProxyBits::TwoBit, DeviceKvType::Q8, 3e-3f32),
        (SpecacheProxyBits::OneBit, DeviceKvType::Q8, 3e-3f32),
    ] {
        let dense_opts = DeviceOptions {
            max_context: max_ctx,
            kv_type,
            ..DeviceOptions::default()
        };
        let sc_opts = DeviceOptions {
            max_context: max_ctx,
            kv_type,
            specache: Some(DeviceSpecacheOptions {
                top_k: 32,
                sinks: 4,
                recent: 12,
                hot_cache_slots: 40,
                bits,
                calibrate_channels: true,
            }),
            ..DeviceOptions::default()
        };

        let mut dense = DeviceModel::from_instance(
            Cuda::new().expect("cuda"),
            synthetic_gqa_instance(2, 64, 128, 4, 2, 32, vocab, max_ctx, false),
            &dense_opts,
        )
        .expect("dense load");
        let mut sc = DeviceModel::from_instance(
            Cuda::new().expect("cuda"),
            synthetic_gqa_instance(2, 64, 128, 4, 2, 32, vocab, max_ctx, false),
            &sc_opts,
        )
        .expect("specache load");
        let mut wrong = DeviceModel::from_instance(
            Cuda::new().expect("cuda"),
            synthetic_gqa_instance(2, 64, 128, 4, 2, 32, vocab, max_ctx, false),
            &dense_opts,
        )
        .expect("wrong load");

        dense.prefill(&prompt).expect("dense prefill");
        sc.prefill(&prompt).expect("sc prefill");
        wrong.prefill(&wrong_prompt).expect("wrong prefill");

        // Phase 1: beyond window (`pos >= 16`) with `middle_len <= top_k`, so
        // proxy scoring + LRU fetch + scatter + gathered attention must match dense exactly.
        let mut exact_worst = 0.0f32;
        let mut wrong_worst = 0.0f32;
        for &tok in &exact_decode {
            let d = dense.forward_token(tok).expect("dense exact step");
            let s = sc.forward_token(tok).expect("sc exact step");
            let w = wrong.forward_token(tok).expect("wrong step");
            exact_worst = exact_worst.max(rel_err(&s, &d).0);
            wrong_worst = wrong_worst.max(rel_err(&w, &d).0);
        }
        eprintln!(
            "beyond_window {bits:?}/{kv_type:?} full-middle exact_abs={exact_worst:.3e} wrong={wrong_worst:.3e}"
        );
        assert!(
            exact_worst < exact_tol,
            "beyond_window {bits:?}/{kv_type:?} full-middle diff {exact_worst:.3e} >= {exact_tol:.3e}"
        );
        assert!(wrong_worst > 1e-2, "discrimination too weak");

        // Phase 2: middle pool exceeds `top_k` and `hot_cache_slots`, exercising
        // sparse proxy selection and CLOCK eviction.
        let mut sparse_worst_rel = 0.0f32;
        let mut sparse_wrong_rel = 0.0f32;
        for &tok in &sparse_decode {
            let d = dense.forward_token(tok).expect("dense sparse step");
            let s = sc.forward_token(tok).expect("sc sparse step");
            let w = wrong.forward_token(tok).expect("wrong sparse step");
            let (_, r) = rel_err(&s, &d);
            let (_, wr) = rel_err(&w, &d);
            sparse_worst_rel = sparse_worst_rel.max(r);
            sparse_wrong_rel = sparse_wrong_rel.max(wr);
        }
        let stats = sc.specache_stats().expect("stats");
        eprintln!(
            "beyond_window {bits:?}/{kv_type:?} sparse rel={sparse_worst_rel:.3e} wrong_rel={sparse_wrong_rel:.3e} stats={stats:?}"
        );
        assert!(
            sparse_worst_rel < sparse_wrong_rel,
            "sparse decode must beat wrong-prompt discrimination ({sparse_worst_rel:.3e} vs {sparse_wrong_rel:.3e})"
        );
        assert!(
            sparse_worst_rel < 0.30,
            "sparse decode diverged: {sparse_worst_rel:.3e}"
        );
        assert!(stats.proxy_steps >= 60, "expected >= 60 proxy layer steps");
        assert!(stats.lru_hits > 0, "expected non-zero LRU hits");
        assert!(stats.lru_misses > 0, "expected non-zero LRU misses");
        assert!(stats.bytes_fetched_h2d > 0, "expected non-zero H2D bytes");
    }

    // Lazy calibration trigger: tiny 6-token prompt (< 16) decoded past S + W = 12.
    let tiny_prompt = make_tokens(1, 6, vocab);
    let lazy_decode = make_tokens(9, 18, vocab);
    let dense_opts = DeviceOptions {
        max_context: max_ctx,
        kv_type: DeviceKvType::F16,
        ..DeviceOptions::default()
    };
    let sc_opts = DeviceOptions {
        max_context: max_ctx,
        kv_type: DeviceKvType::F16,
        specache: Some(DeviceSpecacheOptions {
            top_k: 24,
            sinks: 4,
            recent: 8,
            hot_cache_slots: 32,
            bits: SpecacheProxyBits::TwoBit,
            calibrate_channels: true,
        }),
        ..DeviceOptions::default()
    };
    let mut dense = DeviceModel::from_instance(
        Cuda::new().expect("cuda"),
        synthetic_gqa_instance(2, 64, 128, 4, 2, 32, vocab, max_ctx, false),
        &dense_opts,
    )
    .expect("dense");
    let mut sc = DeviceModel::from_instance(
        Cuda::new().expect("cuda"),
        synthetic_gqa_instance(2, 64, 128, 4, 2, 32, vocab, max_ctx, false),
        &sc_opts,
    )
    .expect("sc");
    dense.prefill(&tiny_prompt).expect("dense tiny");
    sc.prefill(&tiny_prompt).expect("sc tiny");
    let mut lazy_worst = 0.0f32;
    for &tok in &lazy_decode {
        let d = dense.forward_token(tok).expect("dense");
        let s = sc.forward_token(tok).expect("sc");
        lazy_worst = lazy_worst.max(rel_err(&s, &d).0);
    }
    let lazy_stats = sc.specache_stats().expect("lazy stats");
    eprintln!("lazy_calib worst_abs={lazy_worst:.3e} stats={lazy_stats:?}");
    assert!(
        lazy_worst < 1e-4,
        "lazy calibration full-middle decode diff {lazy_worst:.3e}"
    );
    assert!(lazy_stats.proxy_steps > 0);
}

#[test]
fn long_multi_tile_prefill_matches_dense_exact() {
    let Some(_) = device_or_skip() else { return };
    let _gpu = mantle_testkit::gpu_lock();

    let vocab = 64;
    let max_ctx = 2560;
    // 2304 tokens exceeds SPECACHE_PREFILL_TILE_ROWS (2048), exercising the
    // real double-buffered aux_stream H2D + prefill_tile_merge path.
    let prompt = make_tokens(11, 2304, vocab);
    let wrong_prompt = make_tokens(29, 2304, vocab);

    for (kv_type, tol) in [(DeviceKvType::F16, 2e-3f32), (DeviceKvType::Q8, 5e-3f32)] {
        let dense_opts = DeviceOptions {
            max_context: max_ctx,
            kv_type,
            ..DeviceOptions::default()
        };
        let sc_opts = DeviceOptions {
            max_context: max_ctx,
            kv_type,
            specache: Some(DeviceSpecacheOptions {
                top_k: 64,
                sinks: 4,
                recent: 64,
                hot_cache_slots: 128,
                bits: SpecacheProxyBits::TwoBit,
                calibrate_channels: true,
            }),
            ..DeviceOptions::default()
        };

        let mut dense = DeviceModel::from_instance(
            Cuda::new().expect("cuda"),
            synthetic_gqa_instance(2, 64, 128, 4, 2, 32, vocab, max_ctx, false),
            &dense_opts,
        )
        .expect("dense");
        let mut sc = DeviceModel::from_instance(
            Cuda::new().expect("cuda"),
            synthetic_gqa_instance(2, 64, 128, 4, 2, 32, vocab, max_ctx, false),
            &sc_opts,
        )
        .expect("sc");
        let mut sc_split = DeviceModel::from_instance(
            Cuda::new().expect("cuda"),
            synthetic_gqa_instance(2, 64, 128, 4, 2, 32, vocab, max_ctx, false),
            &sc_opts,
        )
        .expect("sc split");
        let mut wrong = DeviceModel::from_instance(
            Cuda::new().expect("cuda"),
            synthetic_gqa_instance(2, 64, 128, 4, 2, 32, vocab, max_ctx, false),
            &dense_opts,
        )
        .expect("wrong");

        let d_logits = dense.prefill(&prompt).expect("dense prefill");
        let s_logits = sc.prefill(&prompt).expect("sc prefill");
        sc_split.prefill(&prompt[..1100]).expect("split part 1");
        let split_logits = sc_split.prefill(&prompt[1100..]).expect("split part 2");
        let w_logits = wrong.prefill(&wrong_prompt).expect("wrong prefill");

        let (abs, rel) = rel_err(&s_logits, &d_logits);
        let (split_abs, split_rel) = rel_err(&split_logits, &d_logits);
        let (wrong_abs, _) = rel_err(&w_logits, &d_logits);
        eprintln!(
            "long_tiled_prefill {kv_type:?} (2304 tok): whole abs={abs:.3e} rel={rel:.3e}, split abs={split_abs:.3e} rel={split_rel:.3e}, wrong={wrong_abs:.3e}"
        );
        assert!(
            rel < tol,
            "long tiled prefill {kv_type:?} rel diff {rel:.3e} >= {tol:.3e}"
        );
        assert!(
            split_rel < tol,
            "split tiled prefill {kv_type:?} rel diff {split_rel:.3e} >= {tol:.3e}"
        );
        assert!(wrong_abs > 1e-2, "discrimination too weak: {wrong_abs:.3e}");

        // Verify post-prefill decode runs cleanly with seeded sinks + recent window
        // and triggers proxy scoring.
        let s_dec = sc.forward_token(5).expect("post-prefill decode");
        assert!(s_dec.iter().all(|v| v.is_finite()));
        let stats = sc.specache_stats().expect("stats");
        assert!(stats.proxy_steps > 0);
        assert!(stats.bytes_fetched_h2d > 0);
    }
}

#[test]
fn reset_and_rewind_match_fresh_prefill() {
    let Some(_) = device_or_skip() else { return };
    let _gpu = mantle_testkit::gpu_lock();

    let vocab = 64;
    let max_ctx = 128;
    let kept = make_tokens(3, 20, vocab);
    let dropped = make_tokens(27, 16, vocab);
    let tail = make_tokens(41, 10, vocab);
    let decode_toks = make_tokens(15, 6, vocab);

    // S=4, W=8 so kept(20)+dropped(16)=36 wraps the recent ring multiple times.
    let sc_opts = DeviceOptions {
        max_context: max_ctx,
        kv_type: DeviceKvType::F16,
        specache: Some(DeviceSpecacheOptions {
            top_k: 48,
            sinks: 4,
            recent: 8,
            hot_cache_slots: 64,
            bits: SpecacheProxyBits::TwoBit,
            calibrate_channels: true,
        }),
        ..DeviceOptions::default()
    };

    let mut fresh = DeviceModel::from_instance(
        Cuda::new().expect("cuda"),
        synthetic_gqa_instance(2, 64, 128, 4, 2, 32, vocab, max_ctx, false),
        &sc_opts,
    )
    .expect("fresh");
    fresh.prefill(&kept).expect("fresh kept");
    let want_pf = fresh.prefill(&tail).expect("fresh tail");
    let mut want_dec = Vec::new();
    for &t in &decode_toks {
        want_dec.push(fresh.forward_token(t).expect("fresh dec"));
    }

    let mut rewound = DeviceModel::from_instance(
        Cuda::new().expect("cuda"),
        synthetic_gqa_instance(2, 64, 128, 4, 2, 32, vocab, max_ctx, false),
        &sc_opts,
    )
    .expect("rewound");
    rewound.prefill(&kept).expect("kept");
    rewound.prefill(&dropped).expect("dropped");
    // Also decode past dropped to populate LRU hot cache before rewinding.
    rewound.forward_token(1).expect("pre-rewind decode");
    assert!(rewound.rewind(kept.len()), "SpeCache must support rewind");
    assert_eq!(rewound.position(), kept.len());
    let got_pf = rewound.prefill(&tail).expect("rewound tail");
    let mut got_dec = Vec::new();
    for &t in &decode_toks {
        got_dec.push(rewound.forward_token(t).expect("rewound dec"));
    }

    let mut stale = DeviceModel::from_instance(
        Cuda::new().expect("cuda"),
        synthetic_gqa_instance(2, 64, 128, 4, 2, 32, vocab, max_ctx, false),
        &sc_opts,
    )
    .expect("stale");
    stale.prefill(&kept).expect("stale kept");
    stale.prefill(&dropped).expect("stale dropped");
    let wrong_pf = stale.prefill(&tail).expect("stale tail");

    let (pf_abs, pf_rel) = rel_err(&got_pf, &want_pf);
    let (wrong_abs, _) = rel_err(&wrong_pf, &want_pf);
    let dec_worst = got_dec
        .iter()
        .zip(&want_dec)
        .map(|(g, w)| rel_err(g, w).0)
        .fold(0.0f32, f32::max);
    eprintln!(
        "rewind: prefill abs={pf_abs:.3e} rel={pf_rel:.3e}, decode worst_abs={dec_worst:.3e}, stale={wrong_abs:.3e}"
    );
    assert!(pf_abs < 1e-4, "rewound prefill diff {pf_abs:.3e}");
    assert!(dec_worst < 1e-4, "rewound decode diff {dec_worst:.3e}");
    assert!(wrong_abs > 1e-2, "stale discrimination too weak");

    // Reset must restore initial state cleanly so a fresh sequence matches bit-for-bit.
    rewound.reset().expect("reset");
    assert_eq!(rewound.position(), 0);
    let reset_stats = rewound.specache_stats().expect("reset stats");
    assert_eq!(reset_stats.proxy_steps, 0);
    assert_eq!(reset_stats.lru_hits, 0);
    assert_eq!(reset_stats.lru_misses, 0);
    rewound.prefill(&kept).expect("post-reset kept");
    let post_reset_pf = rewound.prefill(&tail).expect("post-reset tail");
    let (reset_abs, _) = rel_err(&post_reset_pf, &want_pf);
    eprintln!("reset: prefill abs={reset_abs:.3e}");
    assert!(reset_abs < 1e-5, "post-reset prefill diff {reset_abs:.3e}");
}

#[test]
fn fit_context_unlocks_at_least_8x_context_over_dense() {
    let Some(_) = device_or_skip() else { return };
    let _gpu = mantle_testkit::gpu_lock();

    let n_layers = 16;
    let hidden = 128;
    let ffn = 256;
    let head_count = 8;
    let head_kv = 4;
    let head_dim = 64;
    let vocab = 128;
    let max_ctx = 65_536;

    // Measure fixed weights + scratch on a small reference load.
    let ref_model = DeviceModel::from_instance(
        Cuda::new().expect("cuda"),
        synthetic_gqa_instance(
            n_layers, hidden, ffn, head_count, head_kv, head_dim, vocab, 256, false,
        ),
        &DeviceOptions {
            max_context: 256,
            kv_type: DeviceKvType::F16,
            ..DeviceOptions::default()
        },
    )
    .expect("reference load");
    let fixed = ref_model.residency().weight_bytes + ref_model.residency().scratch_bytes;
    drop(ref_model);

    // Give 48 MiB of KV headroom on top of fixed + FIT_HEADROOM:
    // Dense F16: 16 layers * 256 kv_stride * 4 B = 16 KiB/tok -> 3072 tokens.
    // SpeCache 2-bit: 16 layers * 96 B/tok = 1.5 KiB/tok (+ ~12 MiB exact cache & tiles) -> >24,000 tokens (>= 8x).
    let kv_allowance = 48 << 20;
    let budget = fixed + FIT_HEADROOM + kv_allowance;

    let dense = DeviceModel::from_instance(
        Cuda::new().expect("cuda"),
        synthetic_gqa_instance(
            n_layers, hidden, ffn, head_count, head_kv, head_dim, vocab, max_ctx, false,
        ),
        &DeviceOptions {
            max_context: max_ctx,
            vram_budget: Some(budget),
            fit_context: Some(256),
            kv_type: DeviceKvType::F16,
            ..DeviceOptions::default()
        },
    )
    .expect("dense fitted");
    let dense_ctx = dense.max_context();
    drop(dense);

    let mut sc = DeviceModel::from_instance(
        Cuda::new().expect("cuda"),
        synthetic_gqa_instance(
            n_layers, hidden, ffn, head_count, head_kv, head_dim, vocab, max_ctx, false,
        ),
        &DeviceOptions {
            max_context: max_ctx,
            vram_budget: Some(budget),
            fit_context: Some(256),
            kv_type: DeviceKvType::F16,
            specache: Some(DeviceSpecacheOptions {
                top_k: 64,
                sinks: 4,
                recent: 64,
                hot_cache_slots: 256,
                bits: SpecacheProxyBits::TwoBit,
                calibrate_channels: true,
            }),
            ..DeviceOptions::default()
        },
    )
    .expect("specache fitted");
    let sc_ctx = sc.max_context();
    let rep = *sc.residency();
    let ratio = sc_ctx as f64 / dense_ctx as f64;
    eprintln!(
        "fit_context: dense={dense_ctx}, specache={sc_ctx} ({ratio:.2}x), proxy={} B, exact={} B, host_max={} B",
        rep.specache_proxy_bytes, rep.specache_exact_cache_bytes, rep.specache_host_kv_bytes
    );
    assert!(
        sc_ctx >= dense_ctx * 8,
        "expected >= 8x context unlock, got dense={dense_ctx} vs specache={sc_ctx} ({ratio:.2}x)"
    );
    assert!(rep.specache_proxy_bytes > 0);
    assert!(rep.specache_exact_cache_bytes > 0);
    assert!(rep.specache_host_kv_bytes > 0);
    sc.forward_token(1).expect("fitted specache decode");
}

#[test]
fn guards_shared_kv_and_unsupported_configs() {
    let Some(_) = device_or_skip() else { return };
    let _gpu = mantle_testkit::gpu_lock();

    let vocab = 64;
    let max_ctx = 128;

    // 1. Guards & shared-KV consumer layer.
    let sc_opts = DeviceOptions {
        max_context: max_ctx,
        specache: Some(DeviceSpecacheOptions {
            top_k: 16,
            sinks: 4,
            recent: 8,
            hot_cache_slots: 32,
            bits: SpecacheProxyBits::TwoBit,
            calibrate_channels: true,
        }),
        ..DeviceOptions::default()
    };
    let mut sc_shared = DeviceModel::from_instance(
        Cuda::new().expect("cuda"),
        synthetic_gqa_instance(2, 64, 128, 4, 2, 32, vocab, max_ctx, true),
        &sc_opts,
    )
    .expect("shared-kv specache load");
    assert!(!sc_shared.supports_continuous_batch());
    assert!(!sc_shared.can_excise_kv());
    assert!(matches!(
        DeviceSequenceState::new(&sc_shared),
        Err(DeviceError::Unsupported(_))
    ));
    assert!(matches!(
        sc_shared.excise_kv(4, 8),
        Err(DeviceError::Unsupported(_))
    ));

    let mut dense_shared = DeviceModel::from_instance(
        Cuda::new().expect("cuda"),
        synthetic_gqa_instance(2, 64, 128, 4, 2, 32, vocab, max_ctx, true),
        &DeviceOptions {
            max_context: max_ctx,
            ..DeviceOptions::default()
        },
    )
    .expect("shared-kv dense load");
    let prompt = make_tokens(9, 20, vocab);
    let d_pf = dense_shared.prefill(&prompt).expect("dense shared prefill");
    let s_pf = sc_shared.prefill(&prompt).expect("sc shared prefill");
    let (shared_pf_abs, _) = rel_err(&s_pf, &d_pf);
    let d_dec = dense_shared.forward_token(3).expect("dense shared dec");
    let s_dec = sc_shared.forward_token(3).expect("sc shared dec");
    let (shared_dec_abs, _) = rel_err(&s_dec, &d_dec);
    eprintln!("shared_kv: prefill abs={shared_pf_abs:.3e}, decode abs={shared_dec_abs:.3e}");
    assert!(
        shared_pf_abs < 1e-4,
        "shared-kv prefill diff {shared_pf_abs:.3e}"
    );
    assert!(
        shared_dec_abs < 1e-4,
        "shared-kv decode diff {shared_dec_abs:.3e}"
    );

    // 2. Invalid options rejected cleanly.
    for bad in [
        DeviceSpecacheOptions {
            top_k: 0,
            ..DeviceSpecacheOptions::default()
        },
        DeviceSpecacheOptions {
            recent: 0,
            ..DeviceSpecacheOptions::default()
        },
        DeviceSpecacheOptions {
            top_k: 64,
            hot_cache_slots: 32,
            ..DeviceSpecacheOptions::default()
        },
    ] {
        let res = DeviceModel::from_instance(
            Cuda::new().expect("cuda"),
            synthetic_gqa_instance(1, 64, 128, 4, 2, 32, vocab, max_ctx, false),
            &DeviceOptions {
                max_context: max_ctx,
                specache: Some(bad),
                ..DeviceOptions::default()
            },
        );
        assert!(
            matches!(res, Err(DeviceError::Unsupported(_))),
            "expected Unsupported for {bad:?}"
        );
    }

    // 3. Looped / block-residual model rejected cleanly.
    let looped_path =
        PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../oracle/inkling/tiny-model/tiny.mcf");
    if looped_path.exists() {
        let res = DeviceModel::load(
            Cuda::new().expect("cuda"),
            &looped_path,
            &DeviceOptions {
                max_context: 64,
                host_routed_experts: true,
                specache: Some(DeviceSpecacheOptions::default()),
                ..DeviceOptions::default()
            },
        );
        assert!(
            matches!(res, Err(DeviceError::Unsupported(_))),
            "looped model must be rejected when SpeCache is enabled"
        );
    }
}

#[allow(clippy::too_many_arguments)]
fn synthetic_qsa_instance(
    n_layers: usize,
    hidden: usize,
    ffn: usize,
    head_count: usize,
    head_kv: usize,
    head_dim: usize,
    vocab: usize,
    max_context: usize,
    qsa_heads: usize,
    qsa_head_dim: usize,
    budget: usize,
    compress_ratio: usize,
) -> Instance {
    let mut inst = synthetic_gqa_instance(
        n_layers,
        hidden,
        ffn,
        head_count,
        head_kv,
        head_dim,
        vocab,
        max_context,
        false,
    );
    let qk_rows = (qsa_heads + 1) * qsa_head_dim;
    let qk_scale = 0.8 / (hidden as f32).sqrt();
    for (idx, layer) in inst.layers.iter_mut().enumerate() {
        let seed = 7000 + (idx as u64) * 53;
        layer.qsa_indexer = Some(Box::new(QsaIndexer {
            qk_proj: pseudo_weight(
                &format!("layers.{idx}.qsa.qk_proj"),
                qk_rows,
                hidden,
                seed,
                qk_scale,
            ),
            q_norm: ones_vec(&format!("layers.{idx}.qsa.q_norm"), qsa_head_dim),
            k_norm: ones_vec(&format!("layers.{idx}.qsa.k_norm"), qsa_head_dim),
            heads: qsa_heads,
            head_dim: qsa_head_dim,
            budget,
            compress_ratio,
            tail: vec![0.0; compress_ratio * qsa_head_dim],
            blocks: Vec::new(),
            selected: None,
            selection: Vec::new(),
        }));
    }
    inst
}

#[test]
fn qsa_specache_zero_proxy_and_less_vram_than_dense() {
    let Some(_) = device_or_skip() else { return };
    let _gpu = mantle_testkit::gpu_lock();

    let vocab = 64;
    let max_ctx = 512;
    let budget = 32;
    let compress_ratio = 8;
    let sc_opts = DeviceOptions {
        max_context: max_ctx,
        kv_type: DeviceKvType::F16,
        specache: Some(DeviceSpecacheOptions {
            top_k: 16,
            sinks: 4,
            recent: 16,
            hot_cache_slots: 32,
            bits: SpecacheProxyBits::TwoBit,
            calibrate_channels: true,
        }),
        ..DeviceOptions::default()
    };
    let dense_opts = DeviceOptions {
        max_context: max_ctx,
        kv_type: DeviceKvType::F16,
        ..DeviceOptions::default()
    };

    let sc = DeviceModel::from_instance(
        Cuda::new().expect("cuda"),
        synthetic_qsa_instance(
            2,
            64,
            128,
            4,
            2,
            32,
            vocab,
            max_ctx,
            2,
            32,
            budget,
            compress_ratio,
        ),
        &sc_opts,
    )
    .expect("QSA SpeCache load");
    let dense = DeviceModel::from_instance(
        Cuda::new().expect("cuda"),
        synthetic_qsa_instance(
            2,
            64,
            128,
            4,
            2,
            32,
            vocab,
            max_ctx,
            2,
            32,
            budget,
            compress_ratio,
        ),
        &dense_opts,
    )
    .expect("QSA dense load");

    let sc_rep = sc.residency();
    let dense_rep = dense.residency();
    assert_eq!(
        sc_rep.specache_proxy_bytes, 0,
        "QSA SpeCache layers must allocate zero k_proxy/calib VRAM"
    );
    assert!(
        sc_rep.specache_exact_cache_bytes < dense_rep.kv_bytes,
        "QSA SpeCache exact cache ({}) must be strictly smaller than dense KV ({})",
        sc_rep.specache_exact_cache_bytes,
        dense_rep.kv_bytes
    );
    assert!(sc_rep.specache_host_kv_bytes > 0);
}

#[test]
fn qsa_specache_prefill_decode_reset_rewind_parity() {
    let Some(_) = device_or_skip() else { return };
    let _gpu = mantle_testkit::gpu_lock();

    let vocab = 64;
    let max_ctx = 128;
    let budget = 32;
    let compress_ratio = 8;

    for kv_type in [DeviceKvType::F16, DeviceKvType::Q8, DeviceKvType::Fp4] {
        let sc_opts = DeviceOptions {
            max_context: max_ctx,
            kv_type,
            specache: Some(DeviceSpecacheOptions {
                top_k: 16,
                sinks: 4,
                recent: 8,
                hot_cache_slots: 32,
                bits: SpecacheProxyBits::TwoBit,
                calibrate_channels: true,
            }),
            ..DeviceOptions::default()
        };
        let dense_opts = DeviceOptions {
            max_context: max_ctx,
            kv_type,
            ..DeviceOptions::default()
        };

        let mut sc = DeviceModel::from_instance(
            Cuda::new().expect("cuda"),
            synthetic_qsa_instance(
                2,
                64,
                128,
                4,
                2,
                32,
                vocab,
                max_ctx,
                2,
                32,
                budget,
                compress_ratio,
            ),
            &sc_opts,
        )
        .expect("QSA SpeCache load");
        let mut dense = DeviceModel::from_instance(
            Cuda::new().expect("cuda"),
            synthetic_qsa_instance(
                2,
                64,
                128,
                4,
                2,
                32,
                vocab,
                max_ctx,
                2,
                32,
                budget,
                compress_ratio,
            ),
            &dense_opts,
        )
        .expect("QSA dense load");

        let tol = match kv_type {
            DeviceKvType::F16 => 1e-4,
            DeviceKvType::Q8 => 5e-3,
            DeviceKvType::Fp4 => 5e-3,
        };

        // 1. Sparse prefill (45 > (32/8 + 1)*8 - 1 = 39) + 20 decode steps.
        let prompt = make_tokens(11, 45, vocab);
        let d_pf = dense.prefill(&prompt).expect("dense qsa prefill");
        let s_pf = sc.prefill(&prompt).expect("sc qsa prefill");
        let (pf_abs, pf_rel) = rel_err(&s_pf, &d_pf);
        assert!(
            pf_abs < tol,
            "QSA {kv_type:?} prefill parity failed: abs={pf_abs:.3e}, rel={pf_rel:.3e}"
        );

        dense.checkpoint().expect("dense checkpoint");
        sc.checkpoint().expect("sc checkpoint");

        let dec_tokens = make_tokens(501, 20, vocab);
        for (i, &tok) in dec_tokens.iter().enumerate() {
            let d = dense.forward_token(tok).expect("dense qsa decode");
            let s = sc.forward_token(tok).expect("sc qsa decode");
            let (abs, rel) = rel_err(&s, &d);
            assert!(
                abs < tol,
                "QSA {kv_type:?} decode step {i} parity failed: abs={abs:.3e}, rel={rel:.3e}"
            );
        }

        let stats = sc.specache_stats().expect("specache stats");
        assert!(stats.lru_hits > 0, "expected LRU hits in QSA SpeCache");
        assert!(stats.lru_misses > 0, "expected LRU misses in QSA SpeCache");
        assert!(stats.host_kv_bytes_allocated > 0);

        // 2. Rewind to checkpoint and decode across compression boundaries.
        assert!(dense.rewind(prompt.len()), "dense rewind");
        assert!(sc.rewind(prompt.len()), "sc rewind");
        let rw_tokens = make_tokens(901, 16, vocab);
        for (i, &tok) in rw_tokens.iter().enumerate() {
            let d = dense.forward_token(tok).expect("dense post-rewind decode");
            let s = sc.forward_token(tok).expect("sc post-rewind decode");
            let (abs, rel) = rel_err(&s, &d);
            assert!(
                abs < tol,
                "QSA {kv_type:?} post-rewind step {i} parity failed: abs={abs:.3e}, rel={rel:.3e}"
            );
        }

        // 3. Reset, short non-sparse prefill, and decode across sparse boundary.
        dense.reset().expect("dense reset");
        sc.reset().expect("sc reset");
        let short_prompt = make_tokens(37, 12, vocab);
        let d_sp = dense.prefill(&short_prompt).expect("dense short prefill");
        let s_sp = sc.prefill(&short_prompt).expect("sc short prefill");
        let (sp_abs, sp_rel) = rel_err(&s_sp, &d_sp);
        assert!(
            sp_abs < tol,
            "QSA {kv_type:?} short prefill parity failed: abs={sp_abs:.3e}, rel={sp_rel:.3e}"
        );
        let post_reset = make_tokens(1201, 35, vocab);
        for (i, &tok) in post_reset.iter().enumerate() {
            let d = dense.forward_token(tok).expect("dense post-reset decode");
            let s = sc.forward_token(tok).expect("sc post-reset decode");
            let (abs, rel) = rel_err(&s, &d);
            assert!(
                abs < tol,
                "QSA {kv_type:?} post-reset step {i} parity failed: abs={abs:.3e}, rel={rel:.3e}"
            );
        }
    }
}

#[test]
fn qsa_specache_live_park_and_restore_parity() {
    let Some(_) = device_or_skip() else { return };
    let _gpu = mantle_testkit::gpu_lock();

    let vocab = 64;
    let max_ctx = 128;
    let budget = 32;
    let compress_ratio = 8;

    // Exercise both identity-mapped (len=20 <= total_slots=39) and overflow
    // (len=50 > total_slots=39) live park/restore across F16 and Q8 KV.
    for kv_type in [DeviceKvType::F16, DeviceKvType::Q8] {
        let sc_opts = DeviceOptions {
            max_context: max_ctx,
            kv_type,
            specache: Some(DeviceSpecacheOptions {
                top_k: 16,
                sinks: 4,
                recent: 8,
                hot_cache_slots: 32,
                bits: SpecacheProxyBits::TwoBit,
                calibrate_channels: true,
            }),
            ..DeviceOptions::default()
        };
        let dense_opts = DeviceOptions {
            max_context: max_ctx,
            kv_type,
            ..DeviceOptions::default()
        };

        // Use head_dim=64 so this test exercises the Split-K GQA head-major
        // `attention_decode_split_kernel` path (while the sibling test covers
        // head_dim=32 `attention_decode_partial_kernel`).
        let mut sc = DeviceModel::from_instance(
            Cuda::new().expect("cuda"),
            synthetic_qsa_instance(
                2,
                128,
                256,
                4,
                2,
                64,
                vocab,
                max_ctx,
                2,
                64,
                budget,
                compress_ratio,
            ),
            &sc_opts,
        )
        .expect("QSA SpeCache load");
        let mut dense = DeviceModel::from_instance(
            Cuda::new().expect("cuda"),
            synthetic_qsa_instance(
                2,
                128,
                256,
                4,
                2,
                64,
                vocab,
                max_ctx,
                2,
                64,
                budget,
                compress_ratio,
            ),
            &dense_opts,
        )
        .expect("QSA dense load");

        // Dense prefill on head_dim=64 uses F16 Tensor Core MMA while SpeCache
        // dense prefix prefill accumulates in F32 (~5e-4 abs, ~7e-5 rel).
        let tol = match kv_type {
            DeviceKvType::F16 => 1e-3,
            DeviceKvType::Q8 => 5e-3,
            DeviceKvType::Fp4 => unreachable!(),
        };
        let pool = PinnedChunkPool::new(8 * 1024 * 1024, 1024 * 1024);

        for (case, prompt_len) in [("identity", 20usize), ("overflow", 50usize)] {
            dense.reset().expect("dense reset");
            sc.reset().expect("sc reset");

            let prompt = make_tokens(21 + prompt_len as u32, prompt_len, vocab);
            let _ = dense.prefill(&prompt).expect("dense prefill");
            let _ = sc.prefill(&prompt).expect("sc prefill");

            // Take a pre-thinking checkpoint, generate a few tokens, then park both
            // the end-of-turn state and the checkpoint before an unrelated side call
            // overwrites live VRAM.
            dense.checkpoint().expect("dense ckpt");
            sc.checkpoint().expect("sc ckpt");
            assert_eq!(sc.latest_checkpoint_pos(), None);

            let think_toks = make_tokens(300 + prompt_len as u32, 6, vocab);
            for &tok in &think_toks {
                let _ = dense.forward_token(tok).expect("dense think");
                let _ = sc.forward_token(tok).expect("sc think");
            }
            assert_eq!(sc.latest_checkpoint_pos(), Some(prompt_len));

            let parked_full = sc
                .park_live_sequence_async(&pool, &mut |_| {})
                .expect("park live full");
            assert_eq!(sc.rewind_to(prompt_len), Some(prompt_len));
            let parked_ckpt = sc
                .park_live_sequence_async(&pool, &mut |_| {})
                .expect("park live ckpt");

            // Side call completely wipes and overwrites live VRAM.
            sc.reset().expect("side reset");
            let side_prompt = make_tokens(777, 15, vocab);
            let _ = sc.prefill(&side_prompt).expect("side prefill");

            // 1. Restore full end-of-turn snapshot and verify append-only continuation.
            sc.restore_live_sequence(&pool, &parked_full)
                .expect("restore live full");
            let cont_toks = make_tokens(900 + prompt_len as u32, 12, vocab);
            for (i, &tok) in cont_toks.iter().enumerate() {
                let want = dense.forward_token(tok).expect("dense full cont");
                let got = sc.forward_token(tok).expect("sc full cont");
                let (abs, rel) = rel_err(&got, &want);
                assert!(
                    abs < tol,
                    "QSA {kv_type:?} {case} full live restore step {i} failed: abs={abs:.3e}, rel={rel:.3e}"
                );
            }

            // 2. Restore pre-thinking checkpoint snapshot and verify thinking-stripped
            // continuation matches dense after rewind.
            assert_eq!(dense.rewind_to(prompt_len), Some(prompt_len));
            sc.restore_live_sequence(&pool, &parked_ckpt)
                .expect("restore live ckpt");
            let stripped_toks = make_tokens(1400 + prompt_len as u32, 12, vocab);
            for (i, &tok) in stripped_toks.iter().enumerate() {
                let want = dense.forward_token(tok).expect("dense stripped cont");
                let got = sc.forward_token(tok).expect("sc stripped cont");
                let (abs, rel) = rel_err(&got, &want);
                assert!(
                    abs < tol,
                    "QSA {kv_type:?} {case} ckpt live restore step {i} failed: abs={abs:.3e}, rel={rel:.3e}"
                );
            }
        }
    }
}

#[test]
fn fp4_specache_prefill_decode_beyond_window_and_rewind() {
    let Ok(_) = Cuda::new() else {
        eprintln!("skip: no CUDA device");
        return;
    };
    let _gpu_guard = mantle_testkit::gpu_lock();

    let vocab = 128;
    let max_ctx = 192;

    // 1. Short prompt -> lazy calibration crossing sinks+recent -> beyond-window decode -> rewind.
    for (head_dim, bits) in [
        (32, SpecacheProxyBits::OneBit),
        (128, SpecacheProxyBits::TwoBit),
    ] {
        let hidden = head_dim * 2;
        let ffn = hidden * 2;
        let n_head = 4;
        let kv_heads = 2;

        let sc_opts = DeviceOptions {
            max_context: max_ctx,
            kv_type: DeviceKvType::Fp4,
            specache: Some(DeviceSpecacheOptions {
                top_k: 24,
                sinks: 4,
                recent: 12,
                hot_cache_slots: 32,
                bits,
                calibrate_channels: true,
            }),
            ..DeviceOptions::default()
        };
        let dense_opts = DeviceOptions {
            max_context: max_ctx,
            kv_type: DeviceKvType::Fp4,
            ..DeviceOptions::default()
        };

        let mut sc = DeviceModel::from_instance(
            Cuda::new().expect("cuda"),
            synthetic_gqa_instance(
                2, hidden, ffn, n_head, kv_heads, head_dim, vocab, max_ctx, false,
            ),
            &sc_opts,
        )
        .expect("FP4 SpeCache load");
        let mut dense = DeviceModel::from_instance(
            Cuda::new().expect("cuda"),
            synthetic_gqa_instance(
                2, hidden, ffn, n_head, kv_heads, head_dim, vocab, max_ctx, false,
            ),
            &dense_opts,
        )
        .expect("FP4 dense load");

        // Short prompt (< sinks + recent = 16) so initial prefill and early decode
        // are exact and crossing 16 triggers lazy calibration via HostKvPage::Fp4::dequantize_keys_f32.
        // Dense FP4 tiled prefill uses Tensor Core F16 MMA for head_dim >= 64,
        // which can flip a 4-bit FP4 quantization boundary on layer 1 (~2e-2).
        // Compare against serial dense FP4 decode (exact F32 attention) to verify
        // tight parity on both short and multi-chunk prefill.
        let serial_prefill = |m: &mut DeviceModel, toks: &[u32]| {
            let mut last = Vec::new();
            for &tok in toks {
                last = m.forward_token(tok).expect("dense serial token");
            }
            last
        };
        let short_prompt = make_tokens(17, 10, vocab);
        let d_pf = serial_prefill(&mut dense, &short_prompt);
        let s_pf = sc.prefill(&short_prompt).expect("sc fp4 prefill");
        let (pf_abs, _) = rel_err(&s_pf, &d_pf);
        assert!(
            pf_abs < 1e-4,
            "FP4 head_dim={head_dim} short prefill parity failed: abs={pf_abs:.3e}"
        );

        // Decode 6 tokens within sinks+recent window (exact match vs dense FP4).
        let in_win = make_tokens(101, 6, vocab);
        for (i, &tok) in in_win.iter().enumerate() {
            let d = dense.forward_token(tok).expect("dense in-window");
            let s = sc.forward_token(tok).expect("sc in-window");
            let (abs, _) = rel_err(&s, &d);
            assert!(
                abs < 1e-4,
                "FP4 head_dim={head_dim} in-window step {i} parity failed: abs={abs:.3e}"
            );
        }

        // Phase 1: decode 20 tokens past sinks+recent (pos 16..36, middle_len <= top_k=24)
        // so lazy calibration via HostKvPage::Fp4::dequantize_keys_f32, proxy scoring,
        // and host miss scatter all run while still attending every token -> exact match!
        let full_middle = make_tokens(201, 20, vocab);
        for (i, &tok) in full_middle.iter().enumerate() {
            let d = dense.forward_token(tok).expect("dense full-middle");
            let s = sc.forward_token(tok).expect("sc full-middle");
            let (abs, _) = rel_err(&s, &d);
            assert!(
                abs < 1e-4,
                "FP4 head_dim={head_dim} full-middle step {i} parity failed: abs={abs:.3e}"
            );
        }

        // Phase 2: decode 20 more tokens so middle_len > top_k=24 and hot_cache_slots=32,
        // exercising sparse proxy selection and CLOCK eviction.
        let sparse_beyond = make_tokens(251, 20, vocab);
        let mut max_rel_beyond = 0.0f32;
        for &tok in &sparse_beyond {
            let d = dense.forward_token(tok).expect("dense beyond");
            let s = sc.forward_token(tok).expect("sc beyond");
            let (_, rel) = rel_err(&s, &d);
            max_rel_beyond = max_rel_beyond.max(rel);
        }
        let stats = sc.specache_stats().expect("fp4 specache stats");
        assert!(
            stats.proxy_steps > 0,
            "FP4 head_dim={head_dim}: expected proxy_steps > 0"
        );
        assert!(
            stats.lru_hits > 0 && stats.lru_misses > 0,
            "FP4 head_dim={head_dim}: expected both LRU hits and misses, got {stats:?}"
        );
        assert!(
            stats.host_kv_bytes_allocated > 0,
            "FP4 head_dim={head_dim}: expected host KV allocation"
        );
        assert!(
            max_rel_beyond < 0.30,
            "FP4 head_dim={head_dim} {bits:?} beyond-window rel err too high: {max_rel_beyond:.3e}"
        );

        // Multi-chunk prefill (2 chunks -> exercises mirror_prefill_kv_to_host +
        // double-buffered run_specache_prefill_dense_tiles) + rewind parity.
        dense.reset().expect("dense reset");
        sc.reset().expect("sc reset");
        let chunk1 = make_tokens(301, 24, vocab);
        let chunk2 = make_tokens(401, 24, vocab);
        let d_c1 = serial_prefill(&mut dense, &chunk1);
        let s_c1 = sc.prefill(&chunk1).expect("sc c1");
        let (c1_abs, _) = rel_err(&s_c1, &d_c1);
        assert!(
            c1_abs < 1e-4,
            "FP4 head_dim={head_dim} chunk1 parity failed: abs={c1_abs:.3e}"
        );

        let d_c2 = serial_prefill(&mut dense, &chunk2);
        let s_c2 = sc.prefill(&chunk2).expect("sc c2");
        let (c2_abs, _) = rel_err(&s_c2, &d_c2);
        assert!(
            c2_abs < 1e-4,
            "FP4 head_dim={head_dim} multi-tile chunk2 parity failed: abs={c2_abs:.3e}"
        );

        sc.checkpoint().expect("sc ckpt");
        let branch_a = make_tokens(501, 10, vocab);
        let mut orig_logits = Vec::with_capacity(branch_a.len());
        for &tok in &branch_a {
            orig_logits.push(sc.forward_token(tok).expect("sc branch_a"));
        }
        assert!(sc.rewind(chunk1.len() + chunk2.len()), "sc rewind");

        // Replaying the same tokens from the checkpoint must reproduce exact logits.
        for (i, (&tok, want)) in branch_a.iter().zip(&orig_logits).enumerate() {
            let got = sc.forward_token(tok).expect("sc replay");
            let (abs, _) = rel_err(&got, want);
            assert!(
                abs < 1e-5,
                "FP4 head_dim={head_dim} post-rewind replay step {i} diff too high: {abs:.3e}"
            );
        }
    }
}

#[test]
fn qsa_specache_recent_window_verify_block_partial_accept_parity() {
    let Some(_) = device_or_skip() else { return };
    let _gpu = mantle_testkit::gpu_lock();

    let vocab = 64;
    let max_ctx = 128;
    let sinks = 4;
    let recent = 8;
    let sc_opts = DeviceOptions {
        max_context: max_ctx,
        kv_type: DeviceKvType::F16,
        specache: Some(DeviceSpecacheOptions {
            top_k: 32,
            sinks,
            recent,
            hot_cache_slots: 32,
            bits: SpecacheProxyBits::TwoBit,
            calibrate_channels: false,
        }),
        ..DeviceOptions::default()
    };
    let mut sc = DeviceModel::from_instance(
        Cuda::new().expect("cuda"),
        synthetic_qsa_instance(2, 64, 128, 4, 2, 32, vocab, max_ctx, 2, 32, 32, 4),
        &sc_opts,
    )
    .expect("QSA SpeCache load");

    // Start past sinks + recent (4 + 8 = 12) so rewinding SpeCache to block.start
    // instead of block.start + keep overwrites accepted recent-ring slots.
    let prefix = make_tokens(17, 16, vocab);
    let block = make_tokens(41, 6, vocab);
    let follow = make_tokens(73, 6, vocab);
    for (policy, expected_mode) in [
        (
            VerifyRollbackPolicy::Replay,
            VerifyRollbackMode::HybridReplay,
        ),
        (
            VerifyRollbackPolicy::Snapshot,
            VerifyRollbackMode::HybridSnapshot,
        ),
    ] {
        sc.set_verify_rollback_policy(policy);
        for keep in [0usize, 1, 3, 5, 6] {
            sc.reset().expect("reset ref");
            let mut ref_tokens = prefix.clone();
            ref_tokens.extend_from_slice(&block[..keep]);
            let _ = sc.prefill(&ref_tokens).expect("ref prefill");
            let mut want = Vec::new();
            for &tok in &follow {
                want = sc.forward_token(tok).expect("ref follow");
            }

            sc.reset().expect("reset test");
            let _ = sc.prefill(&prefix).expect("test prefix");
            let _ = sc
                .forward_block(&block)
                .expect("forward_block supported")
                .expect("forward_block ok");
            assert_eq!(sc.last_verify_rollback_mode(), expected_mode);
            sc.commit_block(keep).expect("commit_block ok");
            let mut got = Vec::new();
            for &tok in &follow {
                got = sc.forward_token(tok).expect("test follow");
            }
            let (abs, _) = rel_err(&got, &want);
            assert!(
                abs < 1e-4,
                "SpeCache recent-window {policy:?} keep={keep} diverged: abs={abs:.3e}"
            );
        }
    }
}

#[test]
fn qsa_take_from_after_uncommitted_verify_block_keeps_rollback_off_seq() {
    let Some(_) = device_or_skip() else { return };
    let _gpu = mantle_testkit::gpu_lock();

    let vocab = 64;
    let max_ctx = 64;
    let opts = DeviceOptions {
        max_context: max_ctx,
        kv_type: DeviceKvType::F16,
        draft_verify_rollback: VerifyRollbackPolicy::Replay,
        ..DeviceOptions::default()
    };
    let mut model = DeviceModel::from_instance(
        Cuda::new().expect("cuda"),
        synthetic_qsa_instance(2, 64, 128, 4, 2, 32, vocab, max_ctx, 2, 32, 8, 4),
        &opts,
    )
    .expect("QSA load");
    let prefix = make_tokens(5, 6, vocab);
    let block = make_tokens(19, 4, vocab);
    let _ = model.prefill(&prefix).expect("prefix");
    let _ = model
        .forward_block(&block)
        .expect("forward_block supported")
        .expect("forward_block ok");
    assert_eq!(
        model.last_verify_rollback_mode(),
        VerifyRollbackMode::HybridReplay
    );
    let mut seq = DeviceSequenceState::take_from(&mut model).expect("take_from");
    assert!(
        model.commit_block(2).is_err(),
        "take_from must clear pending verify block"
    );
    let _ = model
        .prefill(&make_tokens(29, 16, vocab))
        .expect("post-take_from prefill must not see armed rollback");
    let mut seqs = [&mut seq];
    let _ = model
        .step_batch(&mut seqs, &[3u32])
        .expect("step_batch on moved sequence");
}
