//! End-to-end CUDA parity, discrimination, prefill, graph-replay, reset,
//! checkpoint/rewind, host-MLP offload, and edge-case tests for Dory 2.0 (`dory2`).

use std::path::Path;

use mantle_cuda::{Cuda, DeviceError, DeviceKvType, DeviceModel, DeviceOptions};
use mantle_engine::forward::{ForwardConfig, Model};
use mantle_engine::loader::{LoadOptions, load_model};
use mantle_engine::runtime::{GdpChannelOrder, LoopKvMode};
use serde::Deserialize;

#[derive(Deserialize)]
struct OracleFile {
    input_ids: Vec<u32>,
    runs: Vec<OracleRun>,
}

#[derive(Deserialize)]
struct OracleRun {
    num_loops: usize,
    #[serde(rename = "recurrent_kv_cache_mode")]
    kv_mode: String,
    logits: Vec<Vec<f32>>,
}

fn oracle_paths() -> (std::path::PathBuf, std::path::PathBuf) {
    let manifest = Path::new(env!("CARGO_MANIFEST_DIR"));
    (
        manifest.join("../oracle/dory2/tiny-model/tiny.mcf"),
        manifest.join("../oracle/dory2/tiny.json"),
    )
}

fn load_oracle() -> OracleFile {
    let (_, json_path) = oracle_paths();
    let raw = std::fs::read_to_string(&json_path).expect("read oracle/dory2/tiny.json");
    serde_json::from_str(&raw).expect("parse oracle/dory2/tiny.json")
}

fn max_abs_diff(a: &[f32], b: &[f32]) -> f32 {
    assert_eq!(a.len(), b.len());
    a.iter()
        .zip(b.iter())
        .map(|(x, y)| (x - y).abs())
        .fold(0.0f32, f32::max)
}

fn kv_mode_of(name: &str) -> LoopKvMode {
    match name {
        "per_loop" => LoopKvMode::PerLoop,
        "last_loop" => LoopKvMode::LastLoop,
        other => panic!("unexpected oracle kv_mode {other:?}"),
    }
}

fn load_cpu_dory2(
    instance: mantle_engine::runtime::Instance,
    passes: usize,
    kv_mode: LoopKvMode,
) -> Model {
    let mut cfg = ForwardConfig::from_instance(&instance);
    cfg.loop_passes = Some(passes);
    cfg.loop_kv_mode = Some(kv_mode);
    Model::with_config(instance, cfg).expect("cpu dory2")
}

fn load_cuda_dory2(
    passes: usize,
    kv_mode: LoopKvMode,
    graph_replay: bool,
    vram_budget: Option<usize>,
) -> DeviceModel {
    let (mcf_path, _) = oracle_paths();
    let load_opts = LoadOptions {
        build_quant_cache: false,
        cache_q8: false,
        ..LoadOptions::default()
    };
    let mut instance = load_model(&mcf_path, 64, &load_opts).expect("load tiny.mcf");
    instance
        .config
        .latent_loop
        .as_mut()
        .expect("latent_loop cfg")
        .kv_mode = kv_mode;
    let cuda = Cuda::new().expect("cuda");
    let dev_opts = DeviceOptions {
        max_context: 64,
        loop_passes: Some(passes),
        graph_replay,
        vram_budget,
        ..DeviceOptions::default()
    };
    DeviceModel::from_instance(cuda, instance, &dev_opts).expect("DeviceModel::from_instance")
}

#[test]
fn dory2_cuda_matches_oracle_and_cpu_across_all_loop_counts_and_kv_modes() {
    let Ok(_) = Cuda::new() else {
        eprintln!("skip: no CUDA device");
        return;
    };
    let _guard = mantle_testkit::gpu_lock();

    let oracle = load_oracle();
    let (mcf_path, _) = oracle_paths();
    let mut run_logits: Vec<(usize, String, Vec<Vec<f32>>)> = Vec::new();

    for run in &oracle.runs {
        let kv_mode = kv_mode_of(&run.kv_mode);
        let cpu_inst = load_model(&mcf_path, 64, &LoadOptions::default()).expect("load cpu");
        let mut cpu = load_cpu_dory2(cpu_inst, run.num_loops, kv_mode);

        // Verify both graph-replayed and direct decode match oracle and CPU.
        for &graph_replay in &[true, false] {
            let mut gpu = load_cuda_dory2(run.num_loops, kv_mode, graph_replay, None);
            assert_eq!(gpu.layer_count(), 9);
            assert!(!gpu.supports_continuous_batch());

            let mut max_oracle_err = 0.0f32;
            let mut max_cpu_err = 0.0f32;
            let mut seq_logits = Vec::with_capacity(oracle.input_ids.len());
            if graph_replay {
                cpu.reset();
            }
            for (pos, &tok) in oracle.input_ids.iter().enumerate() {
                let got = gpu.forward_token(tok).expect("gpu forward_token");
                max_oracle_err = max_oracle_err.max(max_abs_diff(&got, &run.logits[pos]));
                if graph_replay {
                    let cpu_got = cpu.forward_token(tok as i32).expect("cpu forward_token");
                    max_cpu_err = max_cpu_err.max(max_abs_diff(&got, &cpu_got));
                    seq_logits.push(got);
                }
            }
            if graph_replay {
                assert!(
                    gpu.graph_stats().graph_launches > 0,
                    "k={} {}: expected CUDA graph launches > 0",
                    run.num_loops,
                    run.kv_mode
                );
                run_logits.push((run.num_loops, run.kv_mode.clone(), seq_logits));
            }
            println!(
                "oracle k={} {} (graph={graph_replay}): oracle_err={max_oracle_err:.2e} cpu_err={max_cpu_err:.2e} graphs={}",
                run.num_loops,
                run.kv_mode,
                gpu.graph_stats().graph_launches,
            );
            assert!(
                max_oracle_err < 1e-4 && max_cpu_err < 1e-4,
                "k={} {} (graph={graph_replay}): oracle_err={max_oracle_err:.2e} cpu_err={max_cpu_err:.2e}",
                run.num_loops,
                run.kv_mode
            );
        }

        // Verify `forward_token_argmax` agrees with full logits.
        let mut gpu_argmax = load_cuda_dory2(run.num_loops, kv_mode, true, None);
        for (pos, &tok) in oracle.input_ids.iter().enumerate() {
            let argmax_id = gpu_argmax.forward_token_argmax(tok).expect("argmax");
            let want_id = run.logits[pos]
                .iter()
                .enumerate()
                .max_by(|a, b| a.1.total_cmp(b.1))
                .map(|(i, _)| i as u32)
                .unwrap();
            assert_eq!(
                argmax_id, want_id,
                "argmax mismatch at k={} {} pos={pos}",
                run.num_loops, run.kv_mode
            );
        }
    }

    // Discrimination checks on CUDA outputs.
    let find = |k: usize, mode: &str| -> &[Vec<f32>] {
        &run_logits
            .iter()
            .find(|(rk, rm, _)| *rk == k && rm == mode)
            .expect("run present")
            .2
    };
    let seq_diff = |a: &[Vec<f32>], b: &[Vec<f32>]| -> f32 {
        a.iter()
            .zip(b.iter())
            .map(|(x, y)| max_abs_diff(x, y))
            .fold(0.0f32, f32::max)
    };
    let d_k1_k2 = seq_diff(find(1, "per_loop"), find(2, "per_loop"));
    let d_k2_k3 = seq_diff(find(2, "per_loop"), find(3, "per_loop"));
    let d_k2_mode = seq_diff(find(2, "per_loop"), find(2, "last_loop"));
    let d_k3_mode = seq_diff(find(3, "per_loop"), find(3, "last_loop"));
    let d_pos3_7 = max_abs_diff(&find(2, "per_loop")[3], &find(2, "per_loop")[7]);
    println!(
        "discrimination: k1_vs_k2={d_k1_k2:.4} k2_vs_k3={d_k2_k3:.4} k2_mode={d_k2_mode:.4} k3_mode={d_k3_mode:.4} pos3_vs_7={d_pos3_7:.4}"
    );
    assert!(
        d_k1_k2 > 0.05 && d_k2_k3 > 0.04 && d_k2_mode > 0.01 && d_k3_mode > 0.01 && d_pos3_7 > 0.5,
        "discrimination too weak: k1_k2={d_k1_k2:.4} k2_k3={d_k2_k3:.4} k2_mode={d_k2_mode:.4} k3_mode={d_k3_mode:.4} pos3_7={d_pos3_7:.4}"
    );
}

#[test]
fn dory2_cuda_batched_prefill_matches_token_by_token_and_continues_decode() {
    let Ok(_) = Cuda::new() else {
        eprintln!("skip: no CUDA device");
        return;
    };
    let _guard = mantle_testkit::gpu_lock();

    let oracle = load_oracle();
    let prompt = &oracle.input_ids[..6];
    let tail = &oracle.input_ids[6..];

    for run in &oracle.runs {
        let kv_mode = kv_mode_of(&run.kv_mode);
        let mut gpu = load_cuda_dory2(run.num_loops, kv_mode, true, None);
        let prefill_logits = gpu.prefill(prompt).expect("gpu prefill");
        let expect_batched = run.num_loops == 1 || kv_mode == LoopKvMode::PerLoop;
        assert_eq!(
            gpu.last_prefill().batched,
            expect_batched,
            "k={} {}: unexpected batched prefill flag",
            run.num_loops,
            run.kv_mode
        );
        let prefill_err = max_abs_diff(&prefill_logits, &run.logits[prompt.len() - 1]);
        assert!(
            prefill_err < 1e-4,
            "k={} {}: prefill err={prefill_err:.2e}",
            run.num_loops,
            run.kv_mode
        );
        for (offset, &tok) in tail.iter().enumerate() {
            let step_logits = gpu.forward_token(tok).expect("post-prefill decode");
            let err = max_abs_diff(&step_logits, &run.logits[prompt.len() + offset]);
            assert!(
                err < 1e-4,
                "k={} {} post-prefill pos={}: err={err:.2e}",
                run.num_loops,
                run.kv_mode,
                prompt.len() + offset
            );
        }
    }
}

#[test]
fn dory2_cuda_reset_and_checkpoint_rewind_are_exact() {
    let Ok(_) = Cuda::new() else {
        eprintln!("skip: no CUDA device");
        return;
    };
    let _guard = mantle_testkit::gpu_lock();

    let oracle = load_oracle();
    for &kv_mode in &[LoopKvMode::PerLoop, LoopKvMode::LastLoop] {
        let mut gpu = load_cuda_dory2(2, kv_mode, true, None);
        assert!(gpu.needs_checkpoint());

        for &tok in &oracle.input_ids[..4] {
            let _ = gpu.forward_token(tok).expect("prefix");
        }
        assert_eq!(gpu.position(), 4);
        gpu.checkpoint().expect("checkpoint at pos 4");

        let mut first_tail = Vec::new();
        for &tok in &oracle.input_ids[4..] {
            first_tail.push(gpu.forward_token(tok).expect("first tail"));
        }
        assert_eq!(gpu.position(), oracle.input_ids.len());

        // Rewind to uncheckpointed position fails cleanly; rewind to 4 succeeds.
        assert!(!gpu.rewind(5));
        assert!(gpu.rewind(4));
        assert_eq!(gpu.position(), 4);

        for (i, &tok) in oracle.input_ids[4..].iter().enumerate() {
            let got = gpu.forward_token(tok).expect("second tail");
            let err = max_abs_diff(&got, &first_tail[i]);
            assert!(err < 1e-6, "{kv_mode:?} rewind step {i}: err={err:.2e}");
        }

        // Full reset reproduces token 0..end identically.
        gpu.reset().expect("reset");
        assert_eq!(gpu.position(), 0);
        let run = oracle
            .runs
            .iter()
            .find(|r| r.num_loops == 2 && kv_mode_of(&r.kv_mode) == kv_mode)
            .unwrap();
        for (pos, &tok) in oracle.input_ids.iter().enumerate() {
            let got = gpu.forward_token(tok).expect("post-reset");
            let err = max_abs_diff(&got, &run.logits[pos]);
            assert!(
                err < 1e-4,
                "{kv_mode:?} post-reset pos {pos}: err={err:.2e}"
            );
        }
    }
}

#[test]
fn dory2_cuda_covers_no_input_mix_zero_adapter_tied_embed_and_host_mlp() {
    let Ok(_) = Cuda::new() else {
        eprintln!("skip: no CUDA device");
        return;
    };
    let _guard = mantle_testkit::gpu_lock();

    let oracle = load_oracle();
    let (mcf_path, _) = oracle_paths();
    let base_run = oracle
        .runs
        .iter()
        .find(|r| r.num_loops == 2 && r.kv_mode == "per_loop")
        .unwrap();

    // 1. input_mixing = false (discriminates vs baseline)
    {
        let mut cpu_inst = load_model(&mcf_path, 64, &LoadOptions::default()).unwrap();
        cpu_inst.config.latent_loop.as_mut().unwrap().input_mixing = false;
        cpu_inst.latent_loop.as_mut().unwrap().seam.input_mix = None;
        let mut gpu_inst = load_model(&mcf_path, 64, &LoadOptions::default()).unwrap();
        gpu_inst.config.latent_loop.as_mut().unwrap().input_mixing = false;
        gpu_inst.latent_loop.as_mut().unwrap().seam.input_mix = None;

        let mut cpu = load_cpu_dory2(cpu_inst, 2, LoopKvMode::PerLoop);
        let mut gpu = DeviceModel::from_instance(
            Cuda::new().unwrap(),
            gpu_inst,
            &DeviceOptions {
                max_context: 64,
                loop_passes: Some(2),
                ..DeviceOptions::default()
            },
        )
        .unwrap();
        let mut max_err = 0.0f32;
        let mut max_disc = 0.0f32;
        for (pos, &tok) in oracle.input_ids.iter().enumerate() {
            let c = cpu.forward_token(tok as i32).unwrap();
            let g = gpu.forward_token(tok).unwrap();
            max_err = max_err.max(max_abs_diff(&c, &g));
            max_disc = max_disc.max(max_abs_diff(&g, &base_run.logits[pos]));
        }
        assert!(
            max_err < 1e-4 && max_disc > 5e-3,
            "no_input_mix: err={max_err:.2e} disc={max_disc:.4}"
        );
    }

    // 2. adapter_rank = 0 (discriminates vs baseline)
    {
        let zero_rank = |inst: &mut mantle_engine::runtime::Instance| {
            inst.config.latent_loop.as_mut().unwrap().adapter_rank = 0;
            for layer in &mut inst.layers {
                if let Some(lc) = layer.loop_conditioning.as_deref_mut() {
                    lc.rank = 0;
                }
            }
        };
        let mut cpu_inst = load_model(&mcf_path, 64, &LoadOptions::default()).unwrap();
        zero_rank(&mut cpu_inst);
        let mut gpu_inst = load_model(&mcf_path, 64, &LoadOptions::default()).unwrap();
        zero_rank(&mut gpu_inst);

        let mut cpu = load_cpu_dory2(cpu_inst, 2, LoopKvMode::PerLoop);
        let mut gpu = DeviceModel::from_instance(
            Cuda::new().unwrap(),
            gpu_inst,
            &DeviceOptions {
                max_context: 64,
                loop_passes: Some(2),
                ..DeviceOptions::default()
            },
        )
        .unwrap();
        let mut max_err = 0.0f32;
        let mut max_disc = 0.0f32;
        for (pos, &tok) in oracle.input_ids.iter().enumerate() {
            let c = cpu.forward_token(tok as i32).unwrap();
            let g = gpu.forward_token(tok).unwrap();
            max_err = max_err.max(max_abs_diff(&c, &g));
            max_disc = max_disc.max(max_abs_diff(&g, &base_run.logits[pos]));
        }
        assert!(
            max_err < 1e-4 && max_disc > 5e-3,
            "zero_adapter_rank: err={max_err:.2e} disc={max_disc:.4}"
        );
    }

    // 3. tie_word_embeddings = true (shared embeddings/output buffer dedup)
    {
        let mut cpu_inst = load_model(&mcf_path, 64, &LoadOptions::default()).unwrap();
        cpu_inst.output = cpu_inst.embeddings.clone();
        let mut gpu_inst = load_model(&mcf_path, 64, &LoadOptions::default()).unwrap();
        gpu_inst.output = gpu_inst.embeddings.clone();

        let mut cpu = load_cpu_dory2(cpu_inst, 2, LoopKvMode::PerLoop);
        let mut gpu = DeviceModel::from_instance(
            Cuda::new().unwrap(),
            gpu_inst,
            &DeviceOptions {
                max_context: 64,
                loop_passes: Some(2),
                ..DeviceOptions::default()
            },
        )
        .unwrap();
        let mut max_err = 0.0f32;
        let mut max_mag = 0.0f32;
        let mut max_disc = 0.0f32;
        for (pos, &tok) in oracle.input_ids.iter().enumerate() {
            let c = cpu.forward_token(tok as i32).unwrap();
            let g = gpu.forward_token(tok).unwrap();
            max_err = max_err.max(max_abs_diff(&c, &g));
            max_mag = max_mag.max(c.iter().map(|v| v.abs()).fold(0.0f32, f32::max));
            max_disc = max_disc.max(max_abs_diff(&g, &base_run.logits[pos]));
        }
        let rel_err = max_err / max_mag.max(1.0);
        println!(
            "tied_embed: abs_err={max_err:.2e} max_mag={max_mag:.2} rel_err={rel_err:.2e} disc={max_disc:.4}"
        );
        assert!(
            rel_err < 1e-4 && max_disc > 1e-1,
            "tied_embed: abs_err={max_err:.2e} rel_err={rel_err:.2e} disc={max_disc:.4}"
        );
    }

    // 4. Host MLP offload under tight VRAM budget (verifies both decode and prefill)
    {
        let full = load_cuda_dory2(2, LoopKvMode::PerLoop, false, None);
        let full_needed = full.residency().total_needed;
        assert_eq!(full.residency().device_dense_ffn_layers, 3);
        assert_eq!(full.residency().host_dense_ffn_layers, 0);
        // Drop one MLP layer's worth (~49 KiB on tiny) below `full_needed`.
        let tight_budget = full_needed - 40_000;
        drop(full);
        let mut offloaded = load_cuda_dory2(2, LoopKvMode::PerLoop, false, Some(tight_budget));
        assert!(
            offloaded.residency().host_dense_ffn_layers > 0
                && offloaded.residency().host_weight_bytes > 0,
            "expected host MLP offload under tight budget: {:?}",
            offloaded.residency()
        );
        let prefill_logits = offloaded
            .prefill(&oracle.input_ids[..6])
            .expect("offloaded prefill");
        let err_pre = max_abs_diff(&prefill_logits, &base_run.logits[5]);
        let tok6 = offloaded
            .forward_token(oracle.input_ids[6])
            .expect("offloaded decode");
        let err_dec = max_abs_diff(&tok6, &base_run.logits[6]);
        assert!(
            err_pre < 1e-4 && err_dec < 1e-4,
            "host_mlp offload: prefill_err={err_pre:.2e} decode_err={err_dec:.2e}"
        );
    }

    // 5. Q8/FP4 KV cleanly rejects tiny's head_dim=16.
    {
        for kv_type in [DeviceKvType::Q8, DeviceKvType::Fp4] {
            let inst = load_model(&mcf_path, 64, &LoadOptions::default()).unwrap();
            let err = DeviceModel::from_instance(
                Cuda::new().unwrap(),
                inst,
                &DeviceOptions {
                    max_context: 64,
                    kv_type,
                    ..DeviceOptions::default()
                },
            );
            assert!(
                matches!(err, Err(DeviceError::Unsupported(_))),
                "expected Unsupported for {kv_type:?} on head_dim=16, got {:?}",
                err.err()
            );
        }
    }
}

#[test]
fn dory2_cuda_honors_gdp_parameters_and_optional_rope() {
    let Ok(_) = Cuda::new() else {
        eprintln!("skip: no CUDA device");
        return;
    };
    let _guard = mantle_testkit::gpu_lock();

    let oracle = load_oracle();
    let (mcf_path, _) = oracle_paths();
    let base_run = oracle
        .runs
        .iter()
        .find(|r| r.num_loops == 2 && r.kv_mode == "per_loop")
        .unwrap();

    // 1. GDP with Qkv channel order, norm_before_gate = true, and custom l2_eps.
    {
        let mutate = |inst: &mut mantle_engine::runtime::Instance| {
            for layer in &mut inst.layers {
                if let Some(gdp) = layer.gdp.as_deref_mut() {
                    gdp.channel_order = GdpChannelOrder::Qkv;
                    gdp.norm_before_gate = true;
                    gdp.l2_eps = 1e-4;
                }
            }
        };
        let mut cpu_inst = load_model(&mcf_path, 64, &LoadOptions::default()).unwrap();
        mutate(&mut cpu_inst);
        let mut gpu_inst = load_model(&mcf_path, 64, &LoadOptions::default()).unwrap();
        mutate(&mut gpu_inst);
        let mut gpu_pre_inst = load_model(&mcf_path, 64, &LoadOptions::default()).unwrap();
        mutate(&mut gpu_pre_inst);

        let mut cpu = load_cpu_dory2(cpu_inst, 2, LoopKvMode::PerLoop);
        let dev_opts = DeviceOptions {
            max_context: 64,
            loop_passes: Some(2),
            graph_replay: true,
            ..DeviceOptions::default()
        };
        let mut gpu =
            DeviceModel::from_instance(Cuda::new().unwrap(), gpu_inst, &dev_opts).unwrap();
        let mut gpu_pre =
            DeviceModel::from_instance(Cuda::new().unwrap(), gpu_pre_inst, &dev_opts).unwrap();

        let mut max_err = 0.0f32;
        let mut max_disc = 0.0f32;
        let mut cpu_logits = Vec::with_capacity(oracle.input_ids.len());
        for (pos, &tok) in oracle.input_ids.iter().enumerate() {
            let c = cpu.forward_token(tok as i32).unwrap();
            let g = gpu.forward_token(tok).unwrap();
            max_err = max_err.max(max_abs_diff(&c, &g));
            max_disc = max_disc.max(max_abs_diff(&g, &base_run.logits[pos]));
            cpu_logits.push(c);
        }
        let pre = gpu_pre.prefill(&oracle.input_ids[..6]).unwrap();
        let pre_err = max_abs_diff(&pre, &cpu_logits[5]);
        let post = gpu_pre.forward_token(oracle.input_ids[6]).unwrap();
        let post_err = max_abs_diff(&post, &cpu_logits[6]);
        println!(
            "gdp_params (Qkv, norm_before_gate=true, l2_eps=1e-4): decode_err={max_err:.2e} prefill_err={pre_err:.2e} post_err={post_err:.2e} disc={max_disc:.4}"
        );
        assert!(
            max_err < 1e-4 && pre_err < 1e-4 && post_err < 1e-4 && max_disc > 1e-2,
            "gdp_params: decode_err={max_err:.2e} prefill_err={pre_err:.2e} post_err={post_err:.2e} disc={max_disc:.4}"
        );
    }

    // 2. full_attention with RoPE enabled (`no_rope = false`).
    {
        let mutate = |inst: &mut mantle_engine::runtime::Instance| {
            let half = inst.head_dim / 2;
            inst.rope_inv_freq = (0..half)
                .map(|i| 10_000.0f64.powf(-(2.0 * i as f64) / inst.head_dim as f64))
                .collect();
            for layer in &mut inst.layers {
                if layer.attn_type == "full_attention" {
                    layer.no_rope = false;
                }
            }
        };
        let mut cpu_inst = load_model(&mcf_path, 64, &LoadOptions::default()).unwrap();
        mutate(&mut cpu_inst);
        let mut gpu_inst = load_model(&mcf_path, 64, &LoadOptions::default()).unwrap();
        mutate(&mut gpu_inst);
        let mut gpu_pre_inst = load_model(&mcf_path, 64, &LoadOptions::default()).unwrap();
        mutate(&mut gpu_pre_inst);

        let mut cpu = load_cpu_dory2(cpu_inst, 2, LoopKvMode::PerLoop);
        let dev_opts = DeviceOptions {
            max_context: 64,
            loop_passes: Some(2),
            graph_replay: true,
            ..DeviceOptions::default()
        };
        let mut gpu =
            DeviceModel::from_instance(Cuda::new().unwrap(), gpu_inst, &dev_opts).unwrap();
        let mut gpu_pre =
            DeviceModel::from_instance(Cuda::new().unwrap(), gpu_pre_inst, &dev_opts).unwrap();

        let mut max_err = 0.0f32;
        let mut max_disc = 0.0f32;
        let mut cpu_logits = Vec::with_capacity(oracle.input_ids.len());
        for (pos, &tok) in oracle.input_ids.iter().enumerate() {
            let c = cpu.forward_token(tok as i32).unwrap();
            let g = gpu.forward_token(tok).unwrap();
            max_err = max_err.max(max_abs_diff(&c, &g));
            max_disc = max_disc.max(max_abs_diff(&g, &base_run.logits[pos]));
            cpu_logits.push(c);
        }
        let pre = gpu_pre.prefill(&oracle.input_ids[..6]).unwrap();
        let pre_err = max_abs_diff(&pre, &cpu_logits[5]);
        let post = gpu_pre.forward_token(oracle.input_ids[6]).unwrap();
        let post_err = max_abs_diff(&post, &cpu_logits[6]);
        println!(
            "optional_rope (no_rope=false): decode_err={max_err:.2e} prefill_err={pre_err:.2e} post_err={post_err:.2e} disc={max_disc:.4}"
        );
        assert!(
            max_err < 1e-4 && pre_err < 1e-4 && post_err < 1e-4 && max_disc > 5e-3,
            "optional_rope: decode_err={max_err:.2e} prefill_err={pre_err:.2e} post_err={post_err:.2e} disc={max_disc:.4}"
        );
    }
}
