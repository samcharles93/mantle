//! End-to-end device parity tests for level-table (`nq4` / `tq`) MoE layers
//! (`Separate` and `Stacked`, with and without shared experts / `output_gate` /
//! `Softmax` / looped passes) and per-layer `MoePlacement::Auto` GPU+host splits.
//!
//! Without a CUDA device each test prints why it skipped.

use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicUsize, Ordering};

use mantle_cuda::{Cuda, DeviceModel, DeviceOptions, MoePlacement};
use mantle_engine::forward::Model;
use mantle_engine::generate::Model as _;
use mantle_engine::inkling::InklingModel;
use mantle_engine::loader::{LoadOptions, load_model};
use mcf::{
    DType, FLAG_TENSOR_DATA_ALIGNED64, File, QuantDomain, QuantRecord, SectionType, TensorIndex,
    TensorIndexRecord, Writer, encode_nq_tensor, encode_quant_info_section,
    encode_tensor_index_section, encode_tq_tensor,
};

const PROMPT: [u32; 8] = [1, 2, 3, 4, 5, 6, 7, 8];
const PROMPT_28: [u32; 28] = [
    1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 2, 4, 6, 8, 10, 12, 14, 3, 5, 7, 11, 13, 1,
];

struct TempDir(PathBuf);

impl TempDir {
    fn new(prefix: &str) -> Self {
        static NEXT: AtomicUsize = AtomicUsize::new(0);
        let id = NEXT.fetch_add(1, Ordering::Relaxed);
        let path = std::env::temp_dir().join(format!("{prefix}-{}-{id}", std::process::id()));
        std::fs::create_dir_all(&path).expect("create temp dir");
        Self(path)
    }

    fn path(&self) -> &Path {
        &self.0
    }
}

impl Drop for TempDir {
    fn drop(&mut self) {
        let _ = std::fs::remove_dir_all(&self.0);
    }
}

fn oracle_path(rel: &str) -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("../oracle")
        .join(rel)
}

fn decode_to_f32(dtype: DType, raw: &[u8]) -> Vec<f32> {
    match dtype {
        DType::F32 => raw
            .as_chunks::<4>()
            .0
            .iter()
            .map(|b| f32::from_le_bytes(*b))
            .collect(),
        DType::BF16 => raw
            .as_chunks::<2>()
            .0
            .iter()
            .map(|b| mcf::bf16_to_f32(u16::from_le_bytes(*b)))
            .collect(),
        DType::F16 => raw
            .as_chunks::<2>()
            .0
            .iter()
            .map(|b| mcf::fp16_to_f32(u16::from_le_bytes(*b)))
            .collect(),
        other => panic!("unexpected float dtype {other}"),
    }
}

fn widen_expert_weights(
    shape: &[u64],
    floats: &[f32],
    name: &str,
) -> (Vec<u64>, usize, usize, Vec<f32>) {
    match shape {
        // Separate gate/up `[16, 64]` -> `[32, 64]`
        [16, 64] => {
            assert_eq!(floats.len(), 16 * 64, "shape mismatch for {name}");
            let mut out = Vec::with_capacity(32 * 64);
            out.extend_from_slice(floats);
            out.extend(floats.iter().map(|&v| v * -0.125));
            (vec![32, 64], 32, 64, out)
        }
        // Separate down `[64, 16]` -> `[64, 32]`
        [64, 16] => {
            assert_eq!(floats.len(), 64 * 16, "shape mismatch for {name}");
            let mut out = Vec::with_capacity(64 * 32);
            for row in floats.as_chunks::<16>().0 {
                out.extend_from_slice(row);
                out.extend(row.iter().map(|&v| v * 0.125));
            }
            (vec![64, 32], 64, 32, out)
        }
        // Stacked gate_up `[e, 32, 64]` -> `[e, 64, 64]`
        [e, 32, 64] => {
            let experts = *e as usize;
            assert_eq!(floats.len(), experts * 32 * 64, "shape mismatch for {name}");
            let mut out = Vec::with_capacity(experts * 64 * 64);
            for chunk in floats.as_chunks::<{ 32 * 64 }>().0 {
                out.extend_from_slice(chunk);
                out.extend(chunk.iter().map(|&v| v * -0.125));
            }
            (vec![*e, 64, 64], experts * 64, 64, out)
        }
        // Stacked down `[e, 64, 16]` -> `[e, 64, 32]`
        [e, 64, 16] => {
            let experts = *e as usize;
            assert_eq!(floats.len(), experts * 64 * 16, "shape mismatch for {name}");
            let mut out = Vec::with_capacity(experts * 64 * 32);
            for row in floats.as_chunks::<16>().0 {
                out.extend_from_slice(row);
                out.extend(row.iter().map(|&v| v * 0.125));
            }
            (vec![*e, 64, 32], experts * 64, 32, out)
        }
        other => panic!("unexpected expert shape {other:?} for {name}"),
    }
}

fn quantize_routed_experts(src_path: &Path, dst_path: &Path, use_tq: bool) {
    let src = File::map(src_path).expect("map source mcf");
    let index_sec = src
        .section(SectionType::TENSOR_INDEX)
        .expect("tensor index");
    let index_bytes = src.read_section(index_sec).expect("read index");
    let index = TensorIndex::parse(&index_bytes).expect("parse index");

    let mut writer =
        Writer::new(std::fs::File::create(dst_path).expect("create dst")).expect("writer");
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
        let payload = src.read_section(sec).expect("read metadata section");
        if sec.ty == SectionType::HF_CONFIG_JSON {
            let text = String::from_utf8(payload).expect("hf config utf8");
            assert!(
                text.contains("\"moe_intermediate_size\": 16"),
                "expected moe_intermediate_size=16 in hf config"
            );
            let replacement = if text.contains("\"n_shared_experts\"")
                && !text.contains("\"shared_expert_intermediate_size\"")
            {
                "\"moe_intermediate_size\": 32, \"shared_expert_intermediate_size\": 32"
            } else {
                "\"moe_intermediate_size\": 32"
            };
            let updated = text.replacen("\"moe_intermediate_size\": 16", replacement, 1);
            writer
                .write_section(sec.ty, sec.version, updated.as_bytes())
                .expect("write updated hf config");
        } else {
            writer
                .write_section(sec.ty, sec.version, &payload)
                .expect("write metadata section");
        }
    }

    let mut new_records = Vec::with_capacity(index.count());
    let mut quant_records = Vec::new();
    {
        let mut td = writer
            .begin_section(SectionType::TENSOR_DATA, 1)
            .expect("begin tensor data");
        for i in 0..index.count() {
            let entry = index.entry(i).expect("entry");
            let name = index.name(i).expect("name");
            let shape = index.shape(i).expect("shape");
            let raw = src
                .read_range(entry.data_off, entry.data_size)
                .expect("read tensor");
            td.align(64).expect("align64");
            let data_off = td.current_abs_offset().expect("abs offset");
            if name.contains(".experts.") {
                let floats = decode_to_f32(entry.dtype, &raw);
                let (new_shape, rows, cols, widened) = widen_expert_weights(&shape, &floats, name);
                let (q_dtype, block_size, super_size, payload) = if use_tq {
                    let (dt, payload) = encode_tq_tensor(&widened, rows, cols, 64).expect("tq");
                    (dt, 64u16, mcf::TQ_SUPER_SIZE as u16, payload)
                } else {
                    let (dt, payload) = encode_nq_tensor(&widened, rows, cols, 32).expect("nq4");
                    (dt, 32u16, 0u16, payload)
                };
                td.write_all(&payload).expect("write table quant");
                new_records.push(TensorIndexRecord {
                    name: name.to_string(),
                    dtype: q_dtype,
                    shape: new_shape,
                    shard_index: 0,
                    data_off,
                    data_size: payload.len() as u64,
                });
                quant_records.push(QuantRecord {
                    tensor_index: i as u32,
                    method: q_dtype.0 as u8,
                    domain: QuantDomain::Weights as u8,
                    block_size,
                    super_size,
                    min_clip: 0.0,
                    max_clip: 0.0,
                });
            } else {
                td.write_all(&raw).expect("write raw");
                new_records.push(TensorIndexRecord {
                    name: name.to_string(),
                    dtype: entry.dtype,
                    shape,
                    shard_index: 0,
                    data_off,
                    data_size: raw.len() as u64,
                });
            }
        }
        td.end().expect("end tensor data");
    }

    if !quant_records.is_empty() {
        let qi = encode_quant_info_section(&quant_records).expect("encode quant info");
        writer
            .write_section(SectionType::QUANT_INFO, 1, &qi)
            .expect("write quant info");
    }
    let idx_bytes = encode_tensor_index_section(&new_records).expect("encode index");
    writer
        .write_section(
            SectionType::TENSOR_INDEX,
            mcf::TENSOR_INDEX_VERSION,
            &idx_bytes,
        )
        .expect("write index");
    writer.finalise().expect("finalise");
}

fn quantize_routed_experts_nq4(src_path: &Path, dst_path: &Path) {
    quantize_routed_experts(src_path, dst_path, false);
}

fn relative(got: &[f32], want: &[f32]) -> f32 {
    let scale = want.iter().fold(0.0f32, |m, v| m.max(v.abs())).max(1e-30);
    mantle_testkit::max_abs_diff_checked(got, want, "logits") / scale
}

fn run_cpu_dense(path: &Path) -> (Vec<Vec<f32>>, Vec<f32>) {
    let instance = load_model(path, 64, &LoadOptions::default()).expect("cpu load");
    let mut cpu = Model::new(instance).expect("cpu model");
    let want: Vec<Vec<f32>> = PROMPT
        .iter()
        .map(|&t| cpu.forward_token(t as i32).expect("cpu token"))
        .collect();
    let next = cpu.forward_token(9).expect("cpu follow-up");
    (want, next)
}

fn verify_device_against_cpu(
    label: &str,
    path: &Path,
    opts: &DeviceOptions,
    want: &[Vec<f32>],
    cpu_next: &[f32],
) -> DeviceModel {
    let cuda = Cuda::new().expect("cuda");
    let mut device = DeviceModel::load(cuda, path, opts).expect("device load");
    let mut worst = 0.0f32;
    let mut wrong_pos = f32::INFINITY;
    for (i, &tok) in PROMPT.iter().enumerate() {
        let got = device.forward_token(tok).expect("device token");
        worst = worst.max(relative(&got, &want[i]));
        if let Some(next) = want.get(i + 1) {
            wrong_pos = wrong_pos.min(relative(&got, next));
        }
    }
    eprintln!("{label} decode: residual {worst:.2e}, wrong position {wrong_pos:.2e}");
    assert!(worst < 5e-3, "{label} decode residual {worst:.2e}");
    assert!(
        wrong_pos > 50.0 * worst.max(1e-5),
        "{label} insufficient discrimination: {worst:.2e} vs {wrong_pos:.2e}"
    );

    device.reset().expect("reset");
    let last = device.prefill(&PROMPT).expect("prefill");
    let stats = device.last_prefill();
    assert!(stats.batched, "{label} expected batched prefill: {stats:?}");
    let prefill_rel = relative(&last, want.last().expect("last"));
    eprintln!("{label} prefill: residual {prefill_rel:.2e}");
    assert!(
        prefill_rel < 5e-3,
        "{label} prefill residual {prefill_rel:.2e}"
    );

    let gpu_next = device.forward_token(9).expect("device follow-up");
    let next_rel = relative(&gpu_next, cpu_next);
    assert!(
        next_rel < 5e-3,
        "{label} decode after prefill residual {next_rel:.2e}"
    );
    device
}

#[test]
fn separate_nq4_experts_device_only_and_auto_split() {
    if Cuda::new().is_err() {
        eprintln!("skip: no CUDA device");
        return;
    }
    let _gpu_guard = mantle_testkit::gpu_lock();
    let dir = TempDir::new("mantle-table-moe-sep");
    let nq_path = dir.path().join("lfm2_moe_nq4.mcf");
    quantize_routed_experts_nq4(&oracle_path("lfm2_moe/tiny-model/tiny.mcf"), &nq_path);

    let (want, cpu_next) = run_cpu_dense(&nq_path);

    let dev_only_opts = DeviceOptions {
        max_context: 64,
        moe_placement: Some(MoePlacement::DeviceOnly),
        ..DeviceOptions::default()
    };
    let dev_only = verify_device_against_cpu(
        "lfm2_moe DeviceOnly",
        &nq_path,
        &dev_only_opts,
        &want,
        &cpu_next,
    );
    let full_report = *dev_only.residency();
    assert_eq!(full_report.host_weight_bytes, 0);
    drop(dev_only);

    let host_only_opts = DeviceOptions {
        max_context: 64,
        moe_placement: Some(MoePlacement::HostOnly),
        ..DeviceOptions::default()
    };
    let cuda = Cuda::new().expect("cuda");
    let host_only = DeviceModel::load(cuda, &nq_path, &host_only_opts).expect("host only load");
    let host_report = *host_only.residency();
    let total_moe_bytes = host_report.host_weight_bytes;
    assert!(total_moe_bytes > 0);
    drop(host_only);

    // Budget halfway between HostOnly and DeviceOnly forces a partial GPU+host split.
    let mid_budget = host_report.total_needed
        + (full_report
            .total_needed
            .saturating_sub(host_report.total_needed))
            / 2;
    let auto_opts = DeviceOptions {
        max_context: 64,
        vram_budget: Some(mid_budget),
        moe_placement: Some(MoePlacement::Auto),
        ..DeviceOptions::default()
    };
    let split = verify_device_against_cpu(
        "lfm2_moe Auto split",
        &nq_path,
        &auto_opts,
        &want,
        &cpu_next,
    );
    let split_report = split.residency();
    eprintln!(
        "lfm2_moe Auto split: host_weight_bytes={} of total_moe={total_moe_bytes}",
        split_report.host_weight_bytes
    );
    assert!(
        split_report.host_weight_bytes > 0 && split_report.host_weight_bytes < total_moe_bytes,
        "expected partial split, got host {} of total {}",
        split_report.host_weight_bytes,
        total_moe_bytes
    );
}

#[test]
fn stacked_interleaved_nq4_looped_device_only_and_auto_split() {
    if Cuda::new().is_err() {
        eprintln!("skip: no CUDA device");
        return;
    }
    let _gpu_guard = mantle_testkit::gpu_lock();
    let dir = TempDir::new("mantle-table-moe-inkling");
    let nq_path = dir.path().join("inkling_nq4.mcf");
    quantize_routed_experts_nq4(&oracle_path("inkling/tiny-model/tiny.mcf"), &nq_path);

    let instance = load_model(&nq_path, 64, &LoadOptions::default()).expect("cpu load");
    let mut cpu = InklingModel::new(instance, 3).expect("cpu inkling");
    let want: Vec<Vec<f32>> = PROMPT
        .iter()
        .map(|&t| cpu.forward_token(t as i32).expect("cpu token"))
        .collect();
    let cpu_next = cpu.forward_token(9).expect("cpu follow-up");

    let dev_only_opts = DeviceOptions {
        max_context: 64,
        loop_passes: Some(3),
        moe_placement: Some(MoePlacement::DeviceOnly),
        ..DeviceOptions::default()
    };
    let dev_only = verify_device_against_cpu(
        "inkling DeviceOnly",
        &nq_path,
        &dev_only_opts,
        &want,
        &cpu_next,
    );
    let full_report = *dev_only.residency();
    assert_eq!(full_report.host_weight_bytes, 0);
    drop(dev_only);

    let host_only_opts = DeviceOptions {
        max_context: 64,
        loop_passes: Some(3),
        moe_placement: Some(MoePlacement::HostOnly),
        ..DeviceOptions::default()
    };
    let cuda = Cuda::new().expect("cuda");
    let host_only = DeviceModel::load(cuda, &nq_path, &host_only_opts).expect("host only");
    let host_report = *host_only.residency();
    let total_moe_bytes = host_report.host_weight_bytes;
    assert!(total_moe_bytes > 0);
    drop(host_only);

    let mid_budget = host_report.total_needed
        + (full_report
            .total_needed
            .saturating_sub(host_report.total_needed))
            / 2;
    let auto_opts = DeviceOptions {
        max_context: 64,
        loop_passes: Some(3),
        vram_budget: Some(mid_budget),
        moe_placement: Some(MoePlacement::Auto),
        ..DeviceOptions::default()
    };
    let split =
        verify_device_against_cpu("inkling Auto split", &nq_path, &auto_opts, &want, &cpu_next);
    let split_report = split.residency();
    eprintln!(
        "inkling Auto split: host_weight_bytes={} of total_moe={total_moe_bytes}",
        split_report.host_weight_bytes
    );
    assert!(
        split_report.host_weight_bytes > 0 && split_report.host_weight_bytes < total_moe_bytes,
        "expected partial split, got host {} of total {}",
        split_report.host_weight_bytes,
        total_moe_bytes
    );
}

#[test]
fn separate_nq4_with_shared_expert_matches_cpu() {
    if Cuda::new().is_err() {
        eprintln!("skip: no CUDA device");
        return;
    }
    let _gpu_guard = mantle_testkit::gpu_lock();
    let dir = TempDir::new("mantle-table-moe-minicpm5");
    let nq_path = dir.path().join("minicpm5_nq4.mcf");
    quantize_routed_experts_nq4(&oracle_path("minicpm5_moe/tiny-model/tiny.mcf"), &nq_path);

    let (want, cpu_next) = run_cpu_dense(&nq_path);
    let opts = DeviceOptions {
        max_context: 64,
        moe_placement: Some(MoePlacement::DeviceOnly),
        ..DeviceOptions::default()
    };
    let device =
        verify_device_against_cpu("minicpm5 DeviceOnly", &nq_path, &opts, &want, &cpu_next);
    assert_eq!(device.residency().host_weight_bytes, 0);
}

#[test]
fn stacked_halves_nq4_with_gated_shared_and_softmax_matches_cpu() {
    if Cuda::new().is_err() {
        eprintln!("skip: no CUDA device");
        return;
    }
    let _gpu_guard = mantle_testkit::gpu_lock();
    let dir = TempDir::new("mantle-table-moe-qwen4");
    let nq_path = dir.path().join("qwen4_nq4.mcf");
    quantize_routed_experts_nq4(&oracle_path("qwen4_moe/tiny-model/tiny.mcf"), &nq_path);

    let (want, cpu_next) = run_cpu_dense(&nq_path);
    let opts = DeviceOptions {
        max_context: 64,
        moe_placement: Some(MoePlacement::DeviceOnly),
        ..DeviceOptions::default()
    };
    let device = verify_device_against_cpu("qwen4 DeviceOnly", &nq_path, &opts, &want, &cpu_next);
    assert_eq!(device.residency().host_weight_bytes, 0);
}

#[test]
fn batched_table_moe_prefill_matches_per_token_decode_across_variants() {
    if Cuda::new().is_err() {
        eprintln!("skip: no CUDA device");
        return;
    }
    let _gpu_guard = mantle_testkit::gpu_lock();
    let dir = TempDir::new("mantle-table-moe-batch-28");

    let cases = [
        (
            "lfm2_moe nq4-32 separate",
            "lfm2_moe/tiny-model/tiny.mcf",
            false,
            None,
        ),
        (
            "inkling nq4-32 stacked",
            "inkling/tiny-model/tiny.mcf",
            false,
            Some(2),
        ),
        (
            "inkling tq-64 stacked",
            "inkling/tiny-model/tiny.mcf",
            true,
            Some(2),
        ),
        (
            "minicpm5 nq4-32 separate+shared",
            "minicpm5_moe/tiny-model/tiny.mcf",
            false,
            None,
        ),
        (
            "qwen4 nq4-32 stacked+gated-shared",
            "qwen4_moe/tiny-model/tiny.mcf",
            false,
            None,
        ),
    ];

    for (idx, (label, rel_oracle, use_tq, loop_passes)) in cases.iter().enumerate() {
        let dst = dir.path().join(format!("case_{idx}.mcf"));
        quantize_routed_experts(&oracle_path(rel_oracle), &dst, *use_tq);

        let opts = DeviceOptions {
            max_context: 64,
            loop_passes: *loop_passes,
            moe_placement: Some(MoePlacement::DeviceOnly),
            ..DeviceOptions::default()
        };
        let cuda = Cuda::new().expect("cuda");
        let mut device = DeviceModel::load(cuda, &dst, &opts).expect("device load");
        assert_eq!(device.residency().host_weight_bytes, 0, "{label}");

        // Reference: per-token decode over 28 tokens (exercises single-token `run`).
        let mut per_token = Vec::with_capacity(PROMPT_28.len());
        for &tok in &PROMPT_28 {
            per_token.push(device.forward_token(tok).expect("per-token forward"));
        }
        let per_token_next = device.forward_token(9).expect("per-token next");

        // Batched prefill over all 28 tokens (exercises expert-grouped `run_batch`
        // with multi-token expert collisions and multi-tile splits).
        device.reset().expect("reset");
        let batched_last = device.prefill(&PROMPT_28).expect("batched prefill");
        let stats = device.last_prefill();
        assert!(
            stats.batched,
            "{label}: expected batched prefill, got {stats:?}"
        );
        let batched_next = device.forward_token(9).expect("batched next");

        let last_ref = per_token.last().expect("last");
        let prev_ref = &per_token[per_token.len() - 2];
        let residual = relative(&batched_last, last_ref);
        let wrong_row = relative(&batched_last, prev_ref);
        let next_residual = relative(&batched_next, &per_token_next);
        eprintln!(
            "{label} (n={}): prefill vs per-token residual {residual:.2e}, wrong row {wrong_row:.2e}, next {next_residual:.2e}",
            PROMPT_28.len()
        );
        assert!(
            residual < 5e-3,
            "{label}: batched prefill vs per-token decode residual {residual:.2e}"
        );
        assert!(
            next_residual < 5e-3,
            "{label}: follow-up decode residual {next_residual:.2e}"
        );
        assert!(
            wrong_row > 50.0 * residual.max(1e-5),
            "{label}: insufficient discrimination ({residual:.2e} vs {wrong_row:.2e})"
        );
    }
}

#[test]
fn table_moe_graph_replay_matches_direct_across_decoders() {
    if Cuda::new().is_err() {
        eprintln!("skip: no CUDA device");
        return;
    }
    let _gpu_guard = mantle_testkit::gpu_lock();
    let dir = TempDir::new("mantle-table-moe-graphs");

    let cases = [
        (
            "minicpm5 standard+shared",
            "minicpm5_moe/tiny-model/tiny.mcf",
            None,
        ),
        (
            "qwen4 streams+gated-shared",
            "qwen4_moe/tiny-model/tiny.mcf",
            None,
        ),
        (
            "inkling looped-3",
            "inkling/tiny-model/tiny.mcf",
            Some(3usize),
        ),
    ];

    for (idx, (label, rel_oracle, loop_passes)) in cases.iter().enumerate() {
        let nq_path = dir.path().join(format!("graph_case_{idx}.mcf"));
        quantize_routed_experts_nq4(&oracle_path(rel_oracle), &nq_path);

        let run_seq = |graph_replay: bool| {
            let opts = DeviceOptions {
                max_context: 64,
                loop_passes: *loop_passes,
                moe_placement: Some(MoePlacement::DeviceOnly),
                graph_replay,
                ..DeviceOptions::default()
            };
            let cuda = Cuda::new().expect("cuda");
            let mut device = DeviceModel::load(cuda, &nq_path, &opts).expect("device load");
            assert_eq!(device.residency().host_weight_bytes, 0, "{label}");

            let mut all_logits = Vec::with_capacity(PROMPT.len() + 8);
            let mut greedy_tokens = Vec::with_capacity(6);
            let mut last = Vec::new();
            for &tok in &PROMPT {
                last = device.forward_token(tok).expect("prompt token");
                all_logits.push(last.clone());
            }
            for _ in 0..6 {
                let next = mantle_testkit::argmax(&last) as u32;
                greedy_tokens.push(next);
                last = device.forward_token(next).expect("greedy token");
                all_logits.push(last.clone());
            }
            // Reset and decode again to verify cached graphs replay cleanly after reset.
            device.reset().expect("reset");
            for &tok in &PROMPT[..2] {
                all_logits.push(device.forward_token(tok).expect("post-reset token"));
            }
            let stats = device.graph_stats().clone();
            (all_logits, greedy_tokens, stats)
        };

        let (on_logits, on_tokens, on_stats) = run_seq(true);
        let (off_logits, off_tokens, off_stats) = run_seq(false);

        assert!(
            on_stats.fallback_reasons.is_empty(),
            "{label}: unexpected graph fallback: {:?}",
            on_stats.fallback_reasons
        );
        assert!(
            on_stats.graph_launches > 0,
            "{label}: expected graph launches > 0, got {on_stats:?}"
        );
        assert!(
            on_stats.graph_launches > on_stats.direct_launches,
            "{label}: expected graph replay to dominate direct warm-ups: {on_stats:?}"
        );
        assert_eq!(
            off_stats.graph_launches, 0,
            "{label}: graph_replay=false launched graphs: {off_stats:?}"
        );
        assert!(
            off_stats.direct_launches > 0,
            "{label}: graph_replay=false recorded no direct launches: {off_stats:?}"
        );
        assert!(
            off_stats.fallback_reasons.is_empty(),
            "{label}: graph_replay=false recorded fallback reasons: {:?}",
            off_stats.fallback_reasons
        );
        assert_eq!(on_tokens, off_tokens, "{label}: greedy token mismatch");

        let mut max_abs = 0.0f32;
        let mut wrong_tok = f32::INFINITY;
        for i in 0..on_logits.len() {
            max_abs = max_abs.max(mantle_testkit::max_abs_diff_checked(
                &on_logits[i],
                &off_logits[i],
                label,
            ));
            if let Some(other) = off_logits.get(i + 1) {
                wrong_tok = wrong_tok.min(mantle_testkit::max_abs_diff_checked(
                    &on_logits[i],
                    other,
                    "wrong token",
                ));
            }
        }
        eprintln!(
            "{label} graph replay: graph_launches={}, direct_launches={}, max_abs_diff={max_abs:.2e}, wrong_token_diff={wrong_tok:.2e}",
            on_stats.graph_launches, on_stats.direct_launches
        );
        assert!(
            max_abs < 1e-5,
            "{label}: graph_replay vs direct max_abs_diff {max_abs:.2e}"
        );
        assert!(
            wrong_tok > 100.0 * max_abs.max(1e-6),
            "{label}: insufficient discrimination ({max_abs:.2e} vs {wrong_tok:.2e})"
        );
    }

    // HostRouted FFN execution stays outside GraphCache (zero capture fallbacks),
    // while each host-routed layer's GPU pre-FFN half replays as a segment graph
    // and matches direct execution bit-for-bit.
    let host_nq = dir.path().join("host_check.mcf");
    quantize_routed_experts_nq4(&oracle_path("minicpm5_moe/tiny-model/tiny.mcf"), &host_nq);
    let host_opts_on = DeviceOptions {
        max_context: 64,
        moe_placement: Some(MoePlacement::HostOnly),
        graph_replay: true,
        ..DeviceOptions::default()
    };
    let host_opts_off = DeviceOptions {
        graph_replay: false,
        ..host_opts_on
    };
    let mut host_on =
        DeviceModel::load(Cuda::new().expect("cuda"), &host_nq, &host_opts_on).expect("host load");
    let mut host_off =
        DeviceModel::load(Cuda::new().expect("cuda"), &host_nq, &host_opts_off).expect("host off");
    let mut host_max_abs = 0.0f32;
    for &tok in &PROMPT[..4] {
        let lo = host_on.forward_token(tok).expect("host forward on");
        let lf = host_off.forward_token(tok).expect("host forward off");
        host_max_abs = host_max_abs.max(
            lo.iter()
                .zip(&lf)
                .map(|(a, b)| (a - b).abs())
                .fold(0.0f32, f32::max),
        );
    }
    let host_stats = host_on.graph_stats();
    assert!(
        host_stats.graph_launches > 0,
        "HostRouted layers should capture GPU pre-FFN segment graphs: {host_stats:?}"
    );
    assert!(
        host_stats.fallback_reasons.is_empty(),
        "HostRouted must not trigger graph capture fallbacks: {host_stats:?}"
    );
    assert!(
        host_max_abs < 1e-5,
        "HostRouted pre-FFN graph replay mismatch vs direct: {host_max_abs:.2e}"
    );
}

#[test]
fn whole_token_and_piecewise_graphs_cross_chunk_and_qsa_thresholds() {
    if Cuda::new().is_err() {
        eprintln!("skip: no CUDA device");
        return;
    }
    let _gpu_guard = mantle_testkit::gpu_lock();
    let dir = TempDir::new("mantle-whole-graph-transitions");

    // 1. Whole-token graph crossing attention chunk bucket transition (`pos = 31 -> 32`)
    //    plus `forward_token_argmax` and `reset()`.
    let mini_nq = dir.path().join("minicpm5_chunks.mcf");
    quantize_routed_experts_nq4(&oracle_path("minicpm5_moe/tiny-model/tiny.mcf"), &mini_nq);
    let run_mini = |graph_replay: bool| {
        let opts = DeviceOptions {
            max_context: 96,
            moe_placement: Some(MoePlacement::DeviceOnly),
            graph_replay,
            ..DeviceOptions::default()
        };
        let mut device =
            DeviceModel::load(Cuda::new().expect("cuda"), &mini_nq, &opts).expect("load minicpm5");
        let mut logits_seq = Vec::with_capacity(42);
        let mut argmax_seq = Vec::with_capacity(6);
        for step in 0..40u32 {
            let tok = (step * 7 + 1) % 32;
            logits_seq.push(device.forward_token(tok).expect("forward"));
        }
        for step in 0..6u32 {
            argmax_seq.push(
                device
                    .forward_token_argmax((step * 5 + 3) % 32)
                    .expect("argmax"),
            );
        }
        device.reset().expect("reset");
        for &tok in &[1u32, 2, 3] {
            logits_seq.push(device.forward_token(tok).expect("post-reset"));
        }
        let stats = device.graph_stats().clone();
        (logits_seq, argmax_seq, stats)
    };
    let (on_logits, on_argmax, on_stats) = run_mini(true);
    let (off_logits, off_argmax, off_stats) = run_mini(false);
    assert!(
        on_stats.fallback_reasons.is_empty(),
        "unexpected chunk transition fallback: {:?}",
        on_stats.fallback_reasons
    );
    assert!(
        on_stats.graph_launches > 30,
        "expected > 30 whole-token graph launches, got {on_stats:?}"
    );
    assert_eq!(off_stats.graph_launches, 0);
    assert_eq!(on_argmax, off_argmax, "argmax mismatch across transitions");
    let mini_max_diff = on_logits
        .iter()
        .zip(&off_logits)
        .map(|(a, b)| mantle_testkit::max_abs_diff_checked(a, b, "minicpm5 chunks"))
        .fold(0.0f32, f32::max);
    assert!(
        mini_max_diff < 1e-5,
        "minicpm5 chunk-transition graph max_abs_diff {mini_max_diff:.2e}"
    );

    // 2. Stream + QSA + DeltaNet + n-gram PLE crossing dense->sparse QSA threshold
    //    and bucketed `cap_blocks` doubling (`max_context = 128` -> `max_blocks = 32`,
    //    sweeping past `complete = 8 -> 9` so the bucket grows `8 -> 16 < 32`),
    //    covering whole-token DeviceOnly (F16 + Q8 KV) and piecewise HostRouted.
    let qwen_nq = dir.path().join("qwen4_qsa_segments.mcf");
    quantize_routed_experts_nq4(&oracle_path("qwen4_moe/tiny-model/tiny.mcf"), &qwen_nq);
    let qwen_mid_budget = {
        let full = DeviceModel::load(
            Cuda::new().expect("cuda"),
            &qwen_nq,
            &DeviceOptions {
                max_context: 128,
                moe_placement: Some(MoePlacement::DeviceOnly),
                ..DeviceOptions::default()
            },
        )
        .expect("qwen4 full")
        .residency()
        .total_needed;
        let host = DeviceModel::load(
            Cuda::new().expect("cuda"),
            &qwen_nq,
            &DeviceOptions {
                max_context: 128,
                moe_placement: Some(MoePlacement::HostOnly),
                ..DeviceOptions::default()
            },
        )
        .expect("qwen4 host")
        .residency()
        .total_needed;
        host + full.saturating_sub(host) / 2
    };
    let run_qwen = |graph_replay: bool,
                    kv_type: mantle_cuda::DeviceKvType,
                    moe_placement: MoePlacement,
                    vram_budget: Option<usize>,
                    steps: u32| {
        let opts = DeviceOptions {
            max_context: 128,
            kv_type,
            moe_placement: Some(moe_placement),
            vram_budget,
            graph_replay,
            ..DeviceOptions::default()
        };
        let mut device =
            DeviceModel::load(Cuda::new().expect("cuda"), &qwen_nq, &opts).expect("load qwen4");
        let mut logits_seq = Vec::with_capacity(steps as usize + 3);
        for step in 0..steps {
            let tok = (step * 11 + 2) % 64;
            logits_seq.push(device.forward_token(tok).expect("qwen4 forward"));
        }
        device.reset().expect("reset qwen4");
        for &tok in &[4u32, 5, 6] {
            logits_seq.push(device.forward_token(tok).expect("qwen4 post-reset"));
        }
        let stats = device.graph_stats().clone();
        (logits_seq, stats)
    };
    for (label, kv_type, placement, vram_budget, steps) in [
        (
            "qwen4 DeviceOnly F16 bucket transition",
            mantle_cuda::DeviceKvType::F16,
            MoePlacement::DeviceOnly,
            None,
            40u32,
        ),
        (
            "qwen4 Auto piecewise segments",
            mantle_cuda::DeviceKvType::F16,
            MoePlacement::Auto,
            Some(qwen_mid_budget),
            24u32,
        ),
    ] {
        let (q_on, q_on_stats) = run_qwen(true, kv_type, placement, vram_budget, steps);
        let (q_off, q_off_stats) = run_qwen(false, kv_type, placement, vram_budget, steps);
        assert!(
            q_on_stats.fallback_reasons.is_empty(),
            "{label}: unexpected graph fallback: {:?}",
            q_on_stats.fallback_reasons
        );
        assert!(
            q_on_stats.graph_launches > 15,
            "{label}: expected graph launches > 15, got {q_on_stats:?}"
        );
        assert_eq!(q_off_stats.graph_launches, 0);
        let qwen_max_diff = q_on
            .iter()
            .zip(&q_off)
            .map(|(a, b)| mantle_testkit::max_abs_diff_checked(a, b, label))
            .fold(0.0f32, f32::max);
        assert!(
            qwen_max_diff < 1e-5,
            "{label}: graph max_abs_diff {qwen_max_diff:.2e}"
        );
    }
}
