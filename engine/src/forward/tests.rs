use super::*;
use mantle_kernels::cpu;
use mantle_ops::activations::silu;
use mantle_ops::norm::rms_norm;
use mcf::{DType, ExpertFormat};

use crate::model::{Mat, NativeExpertMat};
use crate::runtime::{
    GateActivation, LoadedVec, MoEActivation, MoEExperts, MoELayer, StackedMat, TraceSink, Weight,
};

/// Each slot's routed activation is a pure per-unit map over the gate and up
/// halves regardless of row layout.
#[test]
fn activate_single_slot_matches_the_per_unit_formula() {
    let activation = MoEActivation::SoftcappedSwiglu {
        gate_cap: 4.0,
        up_cap: 25.0,
    };
    for width in [1usize, 7, 128, 1024] {
        for rows in [
            crate::runtime::StackedRows::Interleaved,
            crate::runtime::StackedRows::Halves,
        ] {
            let gate_up: Vec<f32> = (0..2 * width)
                .map(|index| ((index % 37) as f32 * 0.21 - 3.1).sin() * 6.0)
                .collect();
            let want: Vec<f32> = (0..width)
                .map(|unit| {
                    let (gate, up) = rows.gate_up_index(unit, width);
                    activated(gate_up[gate], gate_up[up], activation)
                })
                .collect();
            let mut act = vec![0.0f32; width];
            activate_single_slot(&mut act, &gate_up, width, rows, activation);
            assert_eq!(
                act.iter().map(|v| v.to_bits()).collect::<Vec<_>>(),
                want.iter().map(|v| v.to_bits()).collect::<Vec<_>>(),
                "{width} units, {rows:?} rows"
            );
        }
    }
}

#[test]
fn fused_q_gate_split_interleaves_per_head() {
    // Two heads of width 2: q0, g0, q1, g1.
    let mut fused = vec![1.0, 2.0, 10.0, 20.0, 3.0, 4.0, 30.0, 40.0];
    let mut q = vec![0.0; 4];
    split_fused_q_gate(&mut fused, 8, &mut q, 2).unwrap();
    assert_eq!(q, vec![1.0, 2.0, 3.0, 4.0]);
    assert_eq!(fused[4..], [10.0, 20.0, 30.0, 40.0]);
}

#[test]
fn fused_q_gate_split_rejects_partial_heads() {
    let mut fused = vec![0.0; 7];
    let mut q = vec![0.0; 4];
    assert!(split_fused_q_gate(&mut fused, 7, &mut q, 2).is_err());
}

#[test]
fn round_bf16_rounds_to_nearest_even() {
    assert_eq!(round_bf16(1.0).to_bits(), 0x3f80_0000);
    assert_eq!(round_bf16(-1.0).to_bits(), 0xbf80_0000);
    // 0.1 (0x3dcc_cccd) rounds up to 0x3dcd_0000.
    assert_eq!(round_bf16(0.1).to_bits(), 0x3dcd_0000);
    // Midpoint with an even low mantissa bit rounds down, odd rounds up.
    assert_eq!(
        round_bf16(f32::from_bits(0x3f80_8000)).to_bits(),
        0x3f80_0000
    );
    assert_eq!(
        round_bf16(f32::from_bits(0x3f81_8000)).to_bits(),
        0x3f82_0000
    );
    assert_eq!(
        round_bf16(f32::from_bits(0xbf80_8000)).to_bits(),
        0xbf80_0000
    );
    assert_eq!(round_bf16(f32::INFINITY).to_bits(), 0x7f80_0000);
    assert_eq!(round_bf16(0.0).to_bits(), 0.0f32.to_bits());
}

#[test]
fn gemma4_exact_activations_match_the_f64_formula() {
    for x in [-3.0f32, -0.5, 0.0, 0.5, 1.0, 7.5] {
        let silu = x / (1.0 + (-(x as f64)).exp()) as f32;
        assert_eq!(exact_silu_f64(x).to_bits(), silu.to_bits());
        let inner = 0.797_884_6f32 * (x + 0.044_715f32 * x * x * x);
        let gelu = 0.5 * x * (1.0 + (inner as f64).tanh() as f32);
        assert_eq!(exact_gelu_tanh_f64(x).to_bits(), gelu.to_bits());
    }
}

#[test]
fn f16_matvec_matches_grouped_scalar_order() {
    // Three columns exercise both the 8-wide group and the tail.
    let words: Vec<[u8; 2]> = [
        mcf::float32_to_fp16(1.0),
        mcf::float32_to_fp16(-2.0),
        mcf::float32_to_fp16(0.5),
    ]
    .into_iter()
    .map(u16::to_le_bytes)
    .collect();
    let x = [2.0f32, 3.0, -4.0];
    let mut dst = [0.0f32; 1];
    f16_matvec(&mut dst, &words, 3, 3, &x, "test").unwrap();
    assert_eq!(dst[0].to_bits(), (2.0f32 + -6.0 + -2.0).to_bits());
}

#[test]
fn f32_matvec_matches_scalar_order_for_small_rows() {
    let words: Vec<[u8; 4]> = [0.25f32, -0.5, 1.5]
        .into_iter()
        .map(f32::to_le_bytes)
        .collect();
    let x = [2.0f32, 4.0, -1.0];
    let mut dst = [0.0f32; 1];
    f32_matvec(&mut dst, &words, 3, 3, &x, "test").unwrap();
    let want = 0.25f32 * 2.0 + -0.5 * 4.0 - 1.5;
    assert_eq!(dst[0].to_bits(), want.to_bits());
}

#[test]
fn bytes_as_u16_requires_even_length() {
    let odd = [0u8; 3];
    assert!(bytes_as_u16(&odd).is_none());
    let even = [0u8; 4];
    assert_eq!(bytes_as_u16(&even).map(|s| s.len()), Some(2));
}

fn oracle_path(arch: &str, name: &str) -> std::path::PathBuf {
    std::path::Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("../oracle")
        .join(arch)
        .join(name)
}

fn oracle_values(value: &serde_json::Value) -> Vec<f32> {
    fn walk(value: &serde_json::Value, out: &mut Vec<f32>) {
        match value {
            serde_json::Value::Array(items) => {
                items.iter().for_each(|item| walk(item, out));
            }
            serde_json::Value::Number(number) => {
                out.push(number.as_f64().unwrap_or_else(|| panic!("{number}")) as f32);
            }
            other => panic!("unexpected JSON leaf {other}"),
        }
    }
    let mut out = Vec::new();
    walk(value, &mut out);
    out
}

fn mechanism_output(pass: &serde_json::Value, name: &str) -> Vec<f32> {
    let entry = pass["mechanisms"]
        .as_array()
        .expect("mechanisms")
        .iter()
        .find(|entry| entry["name"] == name)
        .unwrap_or_else(|| panic!("missing mechanism {name}"));
    oracle_values(&entry["output"])
}

fn sorted_selection(indices: &[usize], weights: &[f32], top_k: usize) -> Vec<Vec<(u32, f32)>> {
    indices
        .chunks_exact(top_k)
        .zip(weights.chunks_exact(top_k))
        .map(|(row, row_weights)| {
            let mut pairs: Vec<(u32, f32)> = row
                .iter()
                .zip(row_weights)
                .map(|(&index, &weight)| (index as u32, weight))
                .collect();
            pairs.sort_by_key(|pair| pair.0);
            pairs
        })
        .collect()
}

fn captured_selection(
    capture: &serde_json::Value,
    seq: usize,
    top_k: usize,
) -> Vec<Vec<(u32, f32)>> {
    let indices = capture["indices"].as_array().expect("indices");
    let weights = capture["weights"].as_array().expect("weights");
    assert_eq!(indices.len(), seq);
    assert_eq!(weights.len(), seq);
    (0..seq)
        .map(|token| {
            let row = indices[token].as_array().expect("index row");
            let row_weights = weights[token].as_array().expect("weight row");
            assert_eq!(row.len(), top_k);
            assert_eq!(row_weights.len(), top_k);
            let mut pairs: Vec<(u32, f32)> = row
                .iter()
                .zip(row_weights)
                .map(|(index, weight)| {
                    (
                        index.as_u64().expect("expert index") as u32,
                        weight.as_f64().expect("weight") as f32,
                    )
                })
                .collect();
            pairs.sort_by_key(|pair| pair.0);
            pairs
        })
        .collect()
}

/// Runs the production block over a whole sequence, returning the block
/// outputs, the router logits and the selection.
fn run_moe_seq(
    block: &MoELayer,
    input: &[f32],
    seq: usize,
    experts: usize,
    top_k: usize,
    hidden: usize,
) -> (Vec<f32>, Vec<f32>, Vec<usize>, Vec<f32>) {
    let (q16_len, scales_len) = moe_quant_scratch(block).expect("quant scratch");
    let mut quant_q16 = vec![0i16; q16_len];
    let mut quant_scales = vec![0.0f32; scales_len];
    let (intermediate, gate_up_len) = moe_scratch_widths(block);
    let mut logits = vec![0.0f32; experts];
    let mut indices = vec![0usize; top_k];
    let mut weights = vec![0.0f32; top_k];
    let mut out = vec![0.0f32; hidden];
    let mut gate_up = vec![0.0f32; gate_up_len.max(1)];
    let mut act = vec![0.0f32; intermediate.max(1)];
    let mut expert_out = vec![0.0f32; hidden];
    let mut up = vec![0.0f32; intermediate.max(1)];
    let mut gate = vec![0.0f32; intermediate.max(1)];
    let mut scratch = MoeScratch {
        logits: &mut logits,
        indices: &mut indices,
        weights: &mut weights,
        out: &mut out,
        gate_up: &mut gate_up,
        act: &mut act,
        expert_out: &mut expert_out,
        up: &mut up,
        gate: &mut gate,
    };
    let mut seq_logits = vec![0.0f32; seq * experts];
    let mut seq_weights = vec![0.0f32; seq * top_k];
    let mut seq_indices = vec![0usize; seq * top_k];
    let mut seq_out = vec![0.0f32; seq * hidden];
    for position in 0..seq {
        let x = &input[position * hidden..(position + 1) * hidden];
        moe_block(
            block,
            hidden,
            x,
            &mut quant_q16,
            &mut quant_scales,
            &mut scratch,
        )
        .expect("moe block");
        seq_logits[position * experts..(position + 1) * experts].copy_from_slice(scratch.logits);
        seq_weights[position * top_k..(position + 1) * top_k].copy_from_slice(scratch.weights);
        seq_indices[position * top_k..(position + 1) * top_k].copy_from_slice(scratch.indices);
        seq_out[position * hidden..(position + 1) * hidden].copy_from_slice(scratch.out);
    }
    (seq_out, seq_logits, seq_indices, seq_weights)
}

/// The routed block against the tiny oracle through the production loader
/// and forward: router matvec, shared selection, interleaved experts, then
/// the post-MLP convolution.
#[test]
fn moe_block_matches_the_tiny_oracle() {
    let container = oracle_path("inkling", "tiny-model/tiny.mcf");
    assert!(
        container.exists(),
        "fixture missing: {}",
        container.display()
    );
    let reference = oracle_path("inkling", "tiny.json");
    let raw = std::fs::read(&reference)
        .unwrap_or_else(|error| panic!("{}: {error}", reference.display()));
    let doc: serde_json::Value = serde_json::from_slice(&raw).expect("tiny.json");
    let pass = &doc["passes"][0];
    let opened = crate::loader::open_container(&container).expect("open container");
    let cfg = &opened.config;
    let model = &opened.model;
    let hidden = cfg.hidden_size as usize;
    let seq = doc["input_ids"][0].as_array().expect("input_ids").len();
    let experts = cfg.num_experts as usize;
    let top_k = cfg.num_experts_per_tok as usize;
    let moe = cfg.moe_intermediate_size as usize;
    let kernel = cfg.conv_kernel_size as usize;
    let opts = crate::loader::LoadOptions::default();
    const TOL: f32 = 1e-5;

    for layer in [0usize, 3, 5, 11] {
        let block = crate::loader::load_moe_layer(model, cfg, &opened.spec, layer, &opts)
            .expect("moe block");
        let raw_input = mechanism_output(pass, &format!("model.layers.{layer}.mlp_input"));
        let norm_weight = model
            .read_f32(&format!("model.llm.layers.{layer}.mlp_norm.weight"))
            .expect("mlp norm");
        let mut normed = vec![0.0f32; raw_input.len()];
        for position in 0..seq {
            let range = position * hidden..(position + 1) * hidden;
            rms_norm(
                &mut normed[range.clone()],
                &raw_input[range],
                &norm_weight,
                cfg.rms_norm_eps as f32,
            );
        }

        let (out, logits, indices, weights) =
            run_moe_seq(&block, &normed, seq, experts, top_k, hidden);
        let capture = &pass["routers"][layer];
        let want_logits = oracle_values(&capture["logits"]);
        let logits_diff =
            mantle_testkit::max_abs_diff_checked(&logits, &want_logits, "router logits");
        let want_selection = captured_selection(capture, seq, top_k);
        let got_selection = sorted_selection(&indices, &weights, top_k);
        let mut selection_diff = 0.0f32;
        for (want, got) in want_selection.iter().zip(&got_selection) {
            let want_ids: Vec<u32> = want.iter().map(|pair| pair.0).collect();
            let got_ids: Vec<u32> = got.iter().map(|pair| pair.0).collect();
            assert_eq!(want_ids, got_ids, "layer {layer} selected experts");
            for ((_, want_weight), (_, got_weight)) in want.iter().zip(got) {
                selection_diff = selection_diff.max((want_weight - got_weight).abs());
            }
        }

        let conv_weight = model
            .read_f32(&format!("model.llm.layers.{layer}.mlp_sconv.weight"))
            .expect("post-MLP convolution");
        let mut conv = vec![0.0f32; seq * hidden];
        mantle_ops::conv::short_conv_static(&mut conv, &out, &conv_weight, seq, hidden, kernel)
            .expect("post-MLP convolution");
        let expected =
            mechanism_output(pass, &format!("model.layers.{layer}.post_mlp_convolution"));
        let conv_diff =
            mantle_testkit::max_abs_diff_checked(&conv, &expected, "post-MLP convolution");

        let (raw_out, ..) = run_moe_seq(&block, &raw_input, seq, experts, top_k, hidden);
        let mut raw_conv = vec![0.0f32; seq * hidden];
        mantle_ops::conv::short_conv_static(
            &mut raw_conv,
            &raw_out,
            &conv_weight,
            seq,
            hidden,
            kernel,
        )
        .expect("post-MLP convolution");
        let raw_error = mantle_testkit::max_abs_diff_checked(&raw_conv, &expected, "raw MLP input");

        let w13 = model
            .read_f32(&format!("model.llm.layers.{layer}.mlp.experts.w13_weight"))
            .expect("expert gate/up");
        let mut halves = vec![0.0f32; w13.len()];
        for expert in 0..experts {
            for unit in 0..moe {
                let gate_src = (expert * 2 * moe + 2 * unit) * hidden;
                let up_src = gate_src + hidden;
                let gate_dst = (expert * 2 * moe + unit) * hidden;
                let up_dst = gate_dst + moe * hidden;
                halves[gate_dst..gate_dst + hidden]
                    .copy_from_slice(&w13[gate_src..gate_src + hidden]);
                halves[up_dst..up_dst + hidden].copy_from_slice(&w13[up_src..up_src + hidden]);
            }
        }
        let bytes: Vec<u8> = halves
            .iter()
            .flat_map(|value| value.to_le_bytes())
            .collect();
        let mat = crate::model::Mat::from_owned(experts * 2 * moe, hidden, DType::F32, bytes)
            .expect("halves matrix");
        let MoEExperts::Stacked(stacked) = &block.experts else {
            panic!("the tiny experts are interleaved");
        };
        let halves_block = MoELayer {
            router: block.router.clone(),
            expert_bias: block.expert_bias.clone(),
            shared: None,
            experts: MoEExperts::Stacked(Box::new(crate::runtime::StackedExperts {
                gate_up: StackedMat::Dense(mat),
                down: stacked.down.clone(),
                experts,
                intermediate: moe,
                rows: crate::runtime::StackedRows::Interleaved,
                gate_up_name: String::new(),
                down_name: String::new(),
            })),
            activation: block.activation,
            router_score: block.router_score,
            top_k: block.top_k,
            route_scale: block.route_scale,
            norm_eps: block.norm_eps,
        };
        let (halves_out, ..) = run_moe_seq(&halves_block, &normed, seq, experts, top_k, hidden);
        let mut halves_conv = vec![0.0f32; seq * hidden];
        mantle_ops::conv::short_conv_static(
            &mut halves_conv,
            &halves_out,
            &conv_weight,
            seq,
            hidden,
            kernel,
        )
        .expect("post-MLP convolution");
        let layout_error =
            mantle_testkit::max_abs_diff_checked(&halves_conv, &expected, "halves layout");

        // Fast sigmoid against the exact sigmoid: the oracle is torch, whose
        // sigmoid is exact. This measures what the choice costs on the
        // fixture's logits.
        let mut fast_block = block.clone();
        fast_block.router_score = mantle_ops::routing::RouterScore::FastSigmoid;
        let (_, _, fast_indices, fast_weights) =
            run_moe_seq(&fast_block, &normed, seq, experts, top_k, hidden);
        let fast_selection = sorted_selection(&fast_indices, &fast_weights, top_k);
        let mut fast_diff = 0.0f32;
        for (exact, fast) in got_selection.iter().zip(&fast_selection) {
            for ((exact_id, exact_weight), (fast_id, fast_weight)) in exact.iter().zip(fast) {
                if exact_id == fast_id {
                    fast_diff = fast_diff.max((exact_weight - fast_weight).abs());
                }
            }
        }

        println!(
            "moe block layer {layer}: router logits {logits_diff:.3e}, selection \
                 {selection_diff:.3e}, post-MLP conv {conv_diff:.3e}, raw input \
                 {raw_error:.3e}, halves layout {layout_error:.3e}, fast sigmoid {fast_diff:.3e}"
        );
        assert!(
            logits_diff < TOL,
            "layer {layer} router logits {logits_diff:.3e}"
        );
        assert!(
            selection_diff < TOL,
            "layer {layer} routing weights {selection_diff:.3e}"
        );
        assert!(conv_diff < TOL, "layer {layer} MoE {conv_diff:.3e}");
        assert!(
            TOL < raw_error,
            "layer {layer} raw-input error {raw_error:.3e} is not above the tolerance"
        );
        assert!(
            TOL < layout_error,
            "layer {layer} halves-layout error {layout_error:.3e} is not above the tolerance"
        );
    }
}

/// Collects the residual stream after every decoder layer for one token.
#[derive(Default)]
struct ResidualSink {
    rows: Vec<Vec<f32>>,
}

impl TraceSink for ResidualSink {
    fn hidden_state(&mut self, layer: i32, values: &[f32]) {
        if layer >= 0 {
            self.rows.push(values.to_vec());
        }
    }
}

/// LFM2-MoE against the tiny reference: the per-expert gate/up/down layout,
/// the exact-sigmoid router with its selection bias and scale, the dense
/// FFN below `num_dense_layers` and the routed block above it, end to end
/// through the production loader and token loop.
#[test]
fn lfm2_moe_matches_the_tiny_oracle() {
    let container = oracle_path("lfm2_moe", "tiny-model/tiny.mcf");
    assert!(
        container.exists(),
        "fixture missing: {}",
        container.display()
    );
    let reference = oracle_path("lfm2_moe", "tiny.json");
    let raw = std::fs::read(&reference)
        .unwrap_or_else(|error| panic!("{}: {error}", reference.display()));
    let doc: serde_json::Value = serde_json::from_slice(&raw).expect("tiny.json");
    let cfg = &doc["config"];
    let hidden = cfg["hidden_size"].as_u64().expect("hidden") as usize;
    let experts = cfg["num_experts"].as_u64().expect("experts") as usize;
    let top_k = cfg["num_experts_per_tok"].as_u64().expect("top_k") as usize;
    let layers = cfg["num_hidden_layers"].as_u64().expect("layers") as usize;
    let dense_layers = cfg["num_dense_layers"].as_u64().expect("dense") as usize;
    let route_scale = cfg["routed_scaling_factor"].as_f64().expect("scale") as f32;
    let input_ids: Vec<i32> = doc["input_ids"][0]
        .as_array()
        .expect("input_ids")
        .iter()
        .map(|id| id.as_i64().expect("token") as i32)
        .collect();
    let seq = input_ids.len();
    const TOL: f32 = 1e-5;

    let opened = crate::loader::open_container(&container).expect("open container");
    let spec = &opened.spec;
    let model = &opened.model;
    assert_eq!(spec.name, "lfm2_moe", "arch dispatch");
    assert_eq!(
        spec.moe_router_score,
        mantle_model::RouterScoreKind::ExactSigmoid,
        "the reference router sigmoid is exact"
    );
    assert_eq!(
        spec.moe_expert_layout,
        mantle_model::MoEExpertLayout::Separate,
        "one gate/up/down tensor per expert"
    );
    assert_eq!(opened.config.num_dense_layers as usize, dense_layers);
    assert_eq!(opened.config.num_experts_per_tok as usize, top_k);
    assert!(
        (opened.config.route_scale as f32 - route_scale).abs() < 1e-6,
        "routed_scaling_factor must reach route_scale, got {}",
        opened.config.route_scale
    );

    // The routed layers carry no dense FFN and the dense ones carry no
    // routed block: the two are chosen by index, not by what is present.
    let opts = crate::loader::LoadOptions::default();
    let instance = crate::loader::load_model(&container, 0, &opts).expect("load model");
    for (layer, loaded) in instance.layers.iter().enumerate().take(layers) {
        assert_eq!(
            loaded.moe.is_some(),
            layer >= dense_layers,
            "layer {layer}: routed block presence"
        );
        assert_eq!(
            loaded.ffn_up.is_some(),
            layer < dense_layers,
            "layer {layer}: dense FFN presence"
        );
    }

    // The routed block on its own, fed the reference's normed block input.
    for (slot, layer) in (dense_layers..layers).enumerate() {
        let block = crate::loader::load_moe_layer(model, &opened.config, spec, layer, &opts)
            .expect("moe block");
        let normed = oracle_values(&doc["ffn"][layer]["input"]);
        let want_out = oracle_values(&doc["ffn"][layer]["output"]);
        let (out, logits, indices, weights) =
            run_moe_seq(&block, &normed, seq, experts, top_k, hidden);
        let block_diff = mantle_testkit::max_abs_diff_checked(&out, &want_out, "block output");

        let router = &doc["routers"][slot];
        let logits_diff = mantle_testkit::max_abs_diff_checked(
            &logits,
            &oracle_values(&router["logits"]),
            "router logits",
        );
        let want_selection = captured_selection(router, seq, top_k);
        let got_selection = sorted_selection(&indices, &weights, top_k);
        let mut weight_diff = 0.0f32;
        for (want, got) in want_selection.iter().zip(&got_selection) {
            let want_ids: Vec<u32> = want.iter().map(|pair| pair.0).collect();
            let got_ids: Vec<u32> = got.iter().map(|pair| pair.0).collect();
            assert_eq!(want_ids, got_ids, "layer {layer} selected experts");
            for ((_, want_weight), (_, got_weight)) in want.iter().zip(got) {
                weight_diff = weight_diff.max((want_weight - got_weight).abs());
            }
        }
        println!(
            "lfm2_moe layer {layer}: logits {logits_diff:.3e}, weights {weight_diff:.3e}, \
                 block {block_diff:.3e}"
        );
        assert!(
            logits_diff < TOL,
            "layer {layer} router logits {logits_diff:.3e}"
        );
        assert!(
            weight_diff < TOL,
            "layer {layer} routing weights {weight_diff:.3e}"
        );
        assert!(
            block_diff < TOL,
            "layer {layer} block output {block_diff:.3e}"
        );

        // The fixture has to be able to see the choices it gates. Drop the
        // selection bias: the routed experts move by orders of magnitude
        // more than the tolerance if the bias is ignored. The exact sigmoid
        // is not in that class: the fast approximation is within ~2e-6
        // relative, which normalisation shrinks below f32 noise on a 6-expert
        // router, so it is printed rather than asserted here.
        let mut dropped = block.clone();
        dropped.expert_bias.values = vec![0.0; experts];
        let (no_bias, ..) = run_moe_seq(&dropped, &normed, seq, experts, top_k, hidden);
        let bias_error =
            mantle_testkit::max_abs_diff_checked(&no_bias, &want_out, "no selection bias");
        dropped = block.clone();
        dropped.router_score = mantle_ops::routing::RouterScore::FastSigmoid;
        let (fast, ..) = run_moe_seq(&dropped, &normed, seq, experts, top_k, hidden);
        let fast_error = mantle_testkit::max_abs_diff_checked(&fast, &want_out, "fast sigmoid");
        println!("lfm2_moe layer {layer}: no bias {bias_error:.3e}, fast sigmoid {fast_error:.3e}");
        assert!(
            TOL < bias_error,
            "layer {layer}: zeroing the bias moved the block by {bias_error:.3e}, so the \
                 fixture cannot gate the bias"
        );
    }

    // The whole decode loop: every layer's residual at every position.
    let mut model = Model::new(instance).expect("model");
    let mut worst = 0.0f32;
    let mut logits = Vec::new();
    for (position, &token) in input_ids.iter().enumerate() {
        let mut sink = ResidualSink::default();
        logits = model
            .forward_token_with_trace(token, &mut sink)
            .expect("forward token");
        assert_eq!(sink.rows.len(), layers, "position {position}: taps");
        for (layer, row) in sink.rows.iter().enumerate() {
            let want = oracle_values(&doc["layers"][layer]["output"][0][position]);
            let diff = mantle_testkit::max_abs_diff_checked(
                row,
                &want,
                &format!("layer {layer} position {position}"),
            );
            worst = worst.max(diff);
            assert!(
                diff < TOL,
                "layer {layer} position {position}: residual {diff:.3e}"
            );
        }
    }
    let want_logits = oracle_values(&doc["logits"][0][seq - 1]);
    let logits_diff = mantle_testkit::max_abs_diff_checked(&logits, &want_logits, "logits");
    println!("lfm2_moe residual {worst:.3e}, final logits {logits_diff:.3e}");
    assert!(logits_diff < TOL, "final logits {logits_diff:.3e}");
}

/// Every layer's residual and token-mixer output, one position at a time.
#[derive(Default)]
struct MixerSink {
    rows: Vec<Vec<f32>>,
    mixers: Vec<Vec<f32>>,
}

impl TraceSink for MixerSink {
    fn hidden_state(&mut self, layer: i32, values: &[f32]) {
        if layer >= 0 {
            self.rows.push(values.to_vec());
        }
    }

    fn attention_output(&mut self, _layer: usize, values: &[f32]) {
        self.mixers.push(values.to_vec());
    }
}

/// Runs the tiny Qwen3.5 prompt through the token loop and returns the worst
/// residual, mixer and final-logit gaps to the reference.
fn qwen3_5_tiny_gaps(
    instance: crate::runtime::Instance,
    doc: &serde_json::Value,
    input_ids: &[i32],
) -> (f32, f32, f32) {
    let layers = doc["layers"].as_array().expect("layers").len();
    let mut model = Model::new(instance).expect("model");
    let (mut residual, mut mixer) = (0.0f32, 0.0f32);
    let mut logits = Vec::new();
    for (position, &token) in input_ids.iter().enumerate() {
        let mut sink = MixerSink::default();
        logits = model
            .forward_token_with_trace(token, &mut sink)
            .expect("forward token");
        assert_eq!(sink.rows.len(), layers, "position {position}: taps");
        assert_eq!(sink.mixers.len(), layers, "position {position}: mixers");
        for layer in 0..layers {
            let what = format!("layer {layer} position {position}");
            let want = oracle_values(&doc["layers"][layer]["output"][0][position]);
            residual = residual.max(mantle_testkit::max_abs_diff_checked(
                &sink.rows[layer],
                &want,
                &what,
            ));
            let want = oracle_values(&doc["mixers"][layer][0][position]);
            mixer = mixer.max(mantle_testkit::max_abs_diff_checked(
                &sink.mixers[layer],
                &want,
                &what,
            ));
        }
    }
    let want = oracle_values(&doc["logits"][0][input_ids.len() - 1]);
    let logits = mantle_testkit::max_abs_diff_checked(&logits, &want, "logits");
    (residual, mixer, logits)
}

/// Qwen3.5 against the tiny reference: three Gated DeltaNet layers (conv,
/// decayed delta rule, value heads grouped over key heads, gated norm) and
/// one gated full-attention layer with partial rotary, the one-centred norms
/// and the tied head, end to end through the production loader and token
/// loop. Two mechanisms are then broken to show the gate sees them.
#[test]
fn qwen3_5_matches_the_tiny_oracle() {
    let container = oracle_path("qwen3_5", "tiny-model/tiny.mcf");
    assert!(
        container.exists(),
        "fixture missing: {}",
        container.display()
    );
    let reference = oracle_path("qwen3_5", "tiny.json");
    let raw = std::fs::read(&reference)
        .unwrap_or_else(|error| panic!("{}: {error}", reference.display()));
    let doc: serde_json::Value = serde_json::from_slice(&raw).expect("tiny.json");
    let input_ids: Vec<i32> = doc["input_ids"][0]
        .as_array()
        .expect("input_ids")
        .iter()
        .map(|id| id.as_i64().expect("token") as i32)
        .collect();
    const TOL: f32 = 1e-5;
    // The residual and the mixer output are gated tighter than the logits:
    // measured at 2.8e-8, while one layer's `dt_bias` read for another's moves
    // the residual by 1.7e-5, which a 1e-5 bound would barely see.
    const RESIDUAL_TOL: f32 = 1e-6;

    let opened = crate::loader::open_container(&container).expect("open container");
    assert_eq!(opened.spec.name, "qwen3_5", "arch dispatch");
    let opts = crate::loader::LoadOptions::default();
    let load = || crate::loader::load_model(&container, 0, &opts).expect("load model");
    let instance = load();
    let deltas = instance
        .layers
        .iter()
        .filter(|layer| layer.delta_net.is_some())
        .count();
    assert_eq!(deltas, 3, "three DeltaNet layers and one attention layer");

    let (residual, mixer, logits) = qwen3_5_tiny_gaps(instance, &doc, &input_ids);
    println!("qwen3_5 tiny: residual {residual:.3e}, mixer {mixer:.3e}, logits {logits:.3e}");
    assert!(residual < RESIDUAL_TOL, "residual {residual:.3e}");
    assert!(mixer < RESIDUAL_TOL, "mixer output {mixer:.3e}");
    assert!(logits < TOL, "final logits {logits:.3e}");

    // The wrong gate on the DeltaNet output, and one layer's dt_bias read
    // for another's, both have to move the model past the tolerance.
    let mut wrong_gate = load();
    let delta = wrong_gate.layers[0]
        .delta_net
        .as_mut()
        .expect("layer 0 delta");
    delta.output_gate = crate::runtime::GateActivation::Sigmoid;
    let (gate_error, ..) = qwen3_5_tiny_gaps(wrong_gate, &doc, &input_ids);
    let mut wrong_bias = load();
    let other = wrong_bias.layers[1]
        .delta_net
        .as_ref()
        .expect("layer 1 delta")
        .dt_bias
        .values
        .clone();
    wrong_bias.layers[0]
        .delta_net
        .as_mut()
        .expect("layer 0 delta")
        .dt_bias
        .values = other;
    let (bias_error, ..) = qwen3_5_tiny_gaps(wrong_bias, &doc, &input_ids);
    println!(
        "qwen3_5 tiny: sigmoid output gate {gate_error:.3e}, layer 1 dt_bias {bias_error:.3e}"
    );
    assert!(
        RESIDUAL_TOL < gate_error,
        "the fixture cannot see the output gate"
    );
    assert!(RESIDUAL_TOL < bias_error, "the fixture cannot see dt_bias");
}

/// Qwen3.5-MoE against the tiny reference: DeltaNet + gated-Q attention with
/// 0.25 partial RoPE, plus softmax-routed stacked-halves MoE with a gated
/// shared expert on every layer, end to end through the production loader
/// and token loop.
#[test]
fn qwen3_5_moe_matches_the_tiny_oracle() {
    use crate::runtime::{MoEExperts, StackedRows};

    let container = oracle_path("qwen3_5_moe", "tiny-model/tiny.mcf");
    assert!(
        container.exists(),
        "fixture missing: {}",
        container.display()
    );
    let reference = oracle_path("qwen3_5_moe", "tiny.json");
    let raw = std::fs::read(&reference)
        .unwrap_or_else(|error| panic!("{}: {error}", reference.display()));
    let doc: serde_json::Value = serde_json::from_slice(&raw).expect("tiny.json");
    let cfg = &doc["config"];
    let hidden = cfg["hidden_size"].as_u64().expect("hidden") as usize;
    let experts = cfg["num_experts"].as_u64().expect("experts") as usize;
    let top_k = cfg["num_experts_per_tok"].as_u64().expect("top_k") as usize;
    let layers = cfg["num_hidden_layers"].as_u64().expect("layers") as usize;
    let shared_width = cfg["shared_expert_intermediate_size"]
        .as_u64()
        .expect("shared width") as usize;
    let input_ids: Vec<i32> = doc["input_ids"][0]
        .as_array()
        .expect("input_ids")
        .iter()
        .map(|id| id.as_i64().expect("token") as i32)
        .collect();
    let seq = input_ids.len();
    const TOL: f32 = 1e-5;

    let opened = crate::loader::open_container(&container).expect("open container");
    let spec = &opened.spec;
    let model = &opened.model;
    assert_eq!(spec.name, "qwen3_5_moe", "arch dispatch");
    assert_eq!(
        spec.moe_expert_layout,
        mantle_model::MoEExpertLayout::StackedHalves
    );
    assert_eq!(
        spec.moe_router_score,
        mantle_model::RouterScoreKind::Softmax
    );
    assert_eq!(spec.moe_router_norm_eps, 0.0);

    let opts = crate::loader::LoadOptions::default();
    let load = || crate::loader::load_model(&container, 0, &opts).expect("load model");
    let instance = load();
    assert_eq!(instance.config.rotary_dim, 8, "0.25 partial rotary on 32");
    assert_eq!(
        instance
            .layers
            .iter()
            .filter(|layer| layer.delta_net.is_some())
            .count(),
        3
    );
    for (layer, loaded) in instance.layers.iter().enumerate().take(layers) {
        let moe = loaded.moe.as_ref().expect("every layer has MoE");
        assert!(loaded.ffn_up.is_none(), "layer {layer}: no dense FFN");
        assert_eq!(
            moe.shared.as_ref().map(|s| s.intermediate),
            Some(shared_width)
        );
        assert!(
            moe.shared
                .as_ref()
                .and_then(|s| s.output_gate.as_ref())
                .is_some(),
            "layer {layer}: gated shared expert"
        );
    }

    // Isolated MoE block + discrimination across every layer.
    for layer in 0..layers {
        let block = crate::loader::load_moe_layer(model, &opened.config, spec, layer, &opts)
            .expect("moe block");
        let normed = oracle_values(&doc["ffn"][layer]["input"]);
        let want_out = oracle_values(&doc["ffn"][layer]["output"]);
        let (out, logits, indices, weights) =
            run_moe_seq(&block, &normed, seq, experts, top_k, hidden);
        let block_diff = mantle_testkit::max_abs_diff_checked(&out, &want_out, "block output");

        let router = &doc["routers"][layer];
        let logits_diff = mantle_testkit::max_abs_diff_checked(
            &logits,
            &oracle_values(&router["logits"]),
            "router logits",
        );
        let want_selection = captured_selection(router, seq, top_k);
        let got_selection = sorted_selection(&indices, &weights, top_k);
        let mut weight_diff = 0.0f32;
        for (want, got) in want_selection.iter().zip(&got_selection) {
            let want_ids: Vec<u32> = want.iter().map(|pair| pair.0).collect();
            let got_ids: Vec<u32> = got.iter().map(|pair| pair.0).collect();
            assert_eq!(want_ids, got_ids, "layer {layer} selected experts");
            for ((_, want_w), (_, got_w)) in want.iter().zip(got) {
                weight_diff = weight_diff.max((want_w - got_w).abs());
            }
        }
        println!(
            "qwen3_5_moe layer {layer}: logits {logits_diff:.3e}, weights {weight_diff:.3e}, block {block_diff:.3e}"
        );
        assert!(logits_diff < TOL, "layer {layer} logits {logits_diff:.3e}");
        assert!(weight_diff < TOL, "layer {layer} weights {weight_diff:.3e}");
        assert!(block_diff < TOL, "layer {layer} block {block_diff:.3e}");

        let mut no_shared_gate = block.clone();
        if let Some(shared) = &mut no_shared_gate.shared {
            shared.output_gate = None;
        }
        let (no_gate_out, ..) = run_moe_seq(&no_shared_gate, &normed, seq, experts, top_k, hidden);
        let shared_gate_err =
            mantle_testkit::max_abs_diff_checked(&no_gate_out, &want_out, "no shared gate");

        let mut wrong_layout = block.clone();
        if let MoEExperts::Stacked(stacked) = &mut wrong_layout.experts {
            stacked.rows = StackedRows::Interleaved;
        }
        let (interleaved_out, ..) =
            run_moe_seq(&wrong_layout, &normed, seq, experts, top_k, hidden);
        let layout_err =
            mantle_testkit::max_abs_diff_checked(&interleaved_out, &want_out, "interleaved layout");

        let mut wrong_router = block.clone();
        wrong_router.router_score = mantle_ops::routing::RouterScore::ExactSigmoid;
        let (sigmoid_out, ..) = run_moe_seq(&wrong_router, &normed, seq, experts, top_k, hidden);
        let router_err =
            mantle_testkit::max_abs_diff_checked(&sigmoid_out, &want_out, "sigmoid router");

        println!(
            "qwen3_5_moe layer {layer} discrimination: shared_gate {shared_gate_err:.3e}, layout {layout_err:.3e}, router {router_err:.3e}"
        );
        assert!(
            TOL < shared_gate_err,
            "shared output gate did not discriminate"
        );
        assert!(
            TOL < layout_err,
            "StackedHalves layout did not discriminate"
        );
        assert!(TOL < router_err, "Softmax router did not discriminate");
    }

    let (residual, mixer, logits) = qwen3_5_tiny_gaps(instance, &doc, &input_ids);
    println!("qwen3_5_moe tiny: residual {residual:.3e}, mixer {mixer:.3e}, logits {logits:.3e}");
    assert!(residual < TOL, "residual {residual:.3e}");
    assert!(mixer < TOL, "mixer {mixer:.3e}");
    assert!(logits < TOL, "final logits {logits:.3e}");

    let mut wrong_bias = load();
    let other = wrong_bias.layers[1]
        .delta_net
        .as_ref()
        .expect("layer 1 delta")
        .dt_bias
        .values
        .clone();
    wrong_bias.layers[0]
        .delta_net
        .as_mut()
        .expect("layer 0 delta")
        .dt_bias
        .values = other;
    let (bias_error, ..) = qwen3_5_tiny_gaps(wrong_bias, &doc, &input_ids);
    println!("qwen3_5_moe tiny: layer 1 dt_bias discrimination {bias_error:.3e}");
    assert!(TOL < bias_error, "fixture cannot see dt_bias");
}

/// MiniCPM-o 5.5 against the tiny reference: the wrapped Qwen3.5-MoE decoder
/// under `llm.`, with one gate/up/down weight per expert and a gated shared
/// expert, through the production loader and token loop.
#[test]
fn minicpmo_matches_the_tiny_oracle() {
    use crate::runtime::MoEExperts;

    let container = oracle_path("minicpmo", "tiny-model/tiny.mcf");
    assert!(
        container.exists(),
        "fixture missing: {}",
        container.display()
    );
    let reference = oracle_path("minicpmo", "tiny.json");
    let raw = std::fs::read(&reference)
        .unwrap_or_else(|error| panic!("{}: {error}", reference.display()));
    let doc: serde_json::Value = serde_json::from_slice(&raw).expect("tiny.json");
    let input_ids: Vec<i32> = doc["input_ids"][0]
        .as_array()
        .expect("input_ids")
        .iter()
        .map(|id| id.as_i64().expect("token") as i32)
        .collect();
    const TOL: f32 = 1e-5;

    let opened = crate::loader::open_container(&container).expect("open container");
    assert_eq!(opened.spec.name, "minicpmo", "arch dispatch");
    assert_eq!(
        opened.spec.moe_expert_layout,
        mantle_model::MoEExpertLayout::Separate
    );
    assert_eq!(
        opened.spec.moe_router_score,
        mantle_model::RouterScoreKind::Softmax
    );
    assert_eq!(opened.spec.moe_router_norm_eps, 0.0);
    let opts = crate::loader::LoadOptions::default();
    let load = || crate::loader::load_model(&container, 0, &opts).expect("load model");
    let instance = load();
    assert_eq!(
        instance
            .layers
            .iter()
            .filter(|layer| layer.delta_net.is_some())
            .count(),
        3
    );
    for (layer, loaded) in instance.layers.iter().enumerate() {
        let moe = loaded.moe.as_ref().expect("every layer has MoE");
        assert!(loaded.ffn_up.is_none(), "layer {layer}: no dense FFN");
        assert!(
            matches!(moe.experts, MoEExperts::Separate(_)),
            "layer {layer}: per-expert layout"
        );
        assert!(
            moe.shared
                .as_ref()
                .and_then(|shared| shared.output_gate.as_ref())
                .is_some(),
            "layer {layer}: gated shared expert"
        );
    }

    let (residual, mixer, logits) = qwen3_5_tiny_gaps(instance, &doc, &input_ids);
    println!("minicpmo tiny: residual {residual:.3e}, mixer {mixer:.3e}, logits {logits:.3e}");
    assert!(residual < TOL, "residual {residual:.3e}");
    assert!(mixer < TOL, "mixer {mixer:.3e}");
    assert!(logits < TOL, "final logits {logits:.3e}");

    let mut swapped = load();
    let MoEExperts::Separate(experts) =
        &mut swapped.layers[0].moe.as_mut().expect("layer 0 moe").experts
    else {
        panic!("layer 0 is separate layout")
    };
    let crate::runtime::MoEExpert { gate, up, .. } = &mut experts[0];
    std::mem::swap(gate, up);
    let (layout_error, ..) = qwen3_5_tiny_gaps(swapped, &doc, &input_ids);
    let mut ungated = load();
    ungated.layers[0]
        .moe
        .as_mut()
        .expect("layer 0 moe")
        .shared
        .as_mut()
        .expect("shared expert")
        .output_gate = None;
    let (gate_error, ..) = qwen3_5_tiny_gaps(ungated, &doc, &input_ids);
    println!(
        "minicpmo tiny discrimination: swapped gate/up {layout_error:.3e}, dropped shared gate {gate_error:.3e}"
    );
    assert!(TOL < layout_error, "fixture cannot see the separate layout");
    assert!(
        TOL < gate_error,
        "fixture cannot see the shared output gate"
    );
}

/// MiniCPM5-MoE against the tiny reference: the gated grouped-query
/// attention, the dense first layer, the DeepSeek-style router with its
/// selection bias and scale, the shared expert beside the routed experts,
/// end to end through the production loader and token loop.
#[test]
fn minicpm5_moe_matches_the_tiny_oracle() {
    let container = oracle_path("minicpm5_moe", "tiny-model/tiny.mcf");
    assert!(
        container.exists(),
        "fixture missing: {}",
        container.display()
    );
    let reference = oracle_path("minicpm5_moe", "tiny.json");
    let raw = std::fs::read(&reference)
        .unwrap_or_else(|error| panic!("{}: {error}", reference.display()));
    let doc: serde_json::Value = serde_json::from_slice(&raw).expect("tiny.json");
    let cfg = &doc["config"];
    let hidden = cfg["hidden_size"].as_u64().expect("hidden") as usize;
    let experts = cfg["num_experts"].as_u64().expect("experts") as usize;
    let top_k = cfg["num_experts_per_tok"].as_u64().expect("top_k") as usize;
    let layers = cfg["num_hidden_layers"].as_u64().expect("layers") as usize;
    let dense_layers = cfg["num_dense_layers"].as_u64().expect("dense") as usize;
    let route_scale = cfg["routed_scaling_factor"].as_f64().expect("scale") as f32;
    let input_ids: Vec<i32> = doc["input_ids"][0]
        .as_array()
        .expect("input_ids")
        .iter()
        .map(|id| id.as_i64().expect("token") as i32)
        .collect();
    let seq = input_ids.len();
    const TOL: f32 = 1e-5;

    let opened = crate::loader::open_container(&container).expect("open container");
    let spec = &opened.spec;
    let model = &opened.model;
    assert_eq!(spec.name, "minicpm5_moe", "arch dispatch");
    assert_eq!(
        spec.moe_router_score,
        mantle_model::RouterScoreKind::ExactSigmoid,
        "the reference router sigmoid is exact"
    );
    assert_eq!(
        spec.moe_expert_layout,
        mantle_model::MoEExpertLayout::Separate,
        "one gate/up/down tensor per expert"
    );
    assert_eq!(opened.config.num_dense_layers as usize, dense_layers);
    assert_eq!(opened.config.num_experts as usize, experts);
    assert_eq!(opened.config.num_experts_per_tok as usize, top_k);
    assert!(
        (opened.config.route_scale as f32 - route_scale).abs() < 1e-6,
        "routed_scaling_factor must reach route_scale, got {}",
        opened.config.route_scale
    );
    assert!(
        opened.config.attn_output_gate,
        "use_gated_attention must reach attn_output_gate"
    );

    // A router wider than the shared selector holds has to be refused at
    // load: the block would otherwise run with its shared expert alone.
    let mut too_wide = opened.config.clone();
    too_wide.num_experts_per_tok = mantle_ops::MAX_TOP_K as i64 + 1;
    match crate::loader::load_moe_layer(
        model,
        &too_wide,
        spec,
        dense_layers,
        &crate::loader::LoadOptions::default(),
    ) {
        Err(error) => assert!(
            format!("{error}").contains("num_experts_per_tok"),
            "the refusal has to name the field: {error}"
        ),
        Ok(_) => panic!("a 17-way router has nowhere to go and must not load"),
    }

    let opts = crate::loader::LoadOptions::default();
    let instance = crate::loader::load_model(&container, 0, &opts).expect("load model");
    let q_dim = instance.head_count * instance.head_dim;
    for (layer, loaded) in instance.layers.iter().enumerate().take(layers) {
        assert_eq!(
            loaded.moe.is_some(),
            layer >= dense_layers,
            "layer {layer}: routed block presence"
        );
        assert_eq!(
            loaded.ffn_up.is_some(),
            layer < dense_layers,
            "layer {layer}: dense FFN presence"
        );
        // The fused `q_proj` splits into a query and a per-head gate, so a
        // loader that kept the fused width or dropped the gate fails here
        // before any number is compared.
        let gate = loaded.attn_gate.as_ref().expect("per-head output gate");
        assert_eq!(gate.rows(), q_dim, "layer {layer}: gate rows");
        assert!(
            loaded.wq.as_ref().is_some_and(|wq| wq.rows() == q_dim),
            "layer {layer}: query rows"
        );
        assert!(!loaded.fused_q_gate, "layer {layer}: dense payload splits");
    }
    // The shared width is `moe_intermediate_size * n_shared_experts`, and
    // the fixture sets that count to two so the multiply is not an identity.
    let shared_width = (cfg["moe_intermediate_size"].as_u64().expect("moe width")
        * cfg["num_shared_experts"].as_u64().expect("shared count"))
        as usize;
    assert_eq!(
        instance.layers[1]
            .moe
            .as_ref()
            .and_then(|block| block.shared.as_ref())
            .map(|shared| shared.intermediate),
        Some(shared_width),
        "layer 1: shared expert width"
    );

    // The routed block on its own, fed the reference's normed block input.
    for (slot, layer) in (dense_layers..layers).enumerate() {
        let block = crate::loader::load_moe_layer(model, &opened.config, spec, layer, &opts)
            .expect("moe block");
        let normed = oracle_values(&doc["ffn"][layer]["input"]);
        let want_out = oracle_values(&doc["ffn"][layer]["output"]);
        let (out, logits, indices, weights) =
            run_moe_seq(&block, &normed, seq, experts, top_k, hidden);
        let block_diff = mantle_testkit::max_abs_diff_checked(&out, &want_out, "block output");

        let router = &doc["routers"][slot];
        let logits_diff = mantle_testkit::max_abs_diff_checked(
            &logits,
            &oracle_values(&router["logits"]),
            "router logits",
        );
        let want_selection = captured_selection(router, seq, top_k);
        let got_selection = sorted_selection(&indices, &weights, top_k);
        let mut weight_diff = 0.0f32;
        for (want, got) in want_selection.iter().zip(&got_selection) {
            let want_ids: Vec<u32> = want.iter().map(|pair| pair.0).collect();
            let got_ids: Vec<u32> = got.iter().map(|pair| pair.0).collect();
            assert_eq!(want_ids, got_ids, "layer {layer} selected experts");
            for ((_, want_weight), (_, got_weight)) in want.iter().zip(got) {
                weight_diff = weight_diff.max((want_weight - got_weight).abs());
            }
        }
        println!(
            "minicpm5_moe layer {layer}: logits {logits_diff:.3e}, weights {weight_diff:.3e}, \
                 block {block_diff:.3e}"
        );
        assert!(
            logits_diff < TOL,
            "layer {layer} router logits {logits_diff:.3e}"
        );
        assert!(
            weight_diff < TOL,
            "layer {layer} routing weights {weight_diff:.3e}"
        );
        assert!(
            block_diff < TOL,
            "layer {layer} block output {block_diff:.3e}"
        );

        // The fixture has to see the mechanisms it gates. Dropping the
        // shared expert removes a whole additive term; dropping the bias
        // changes which experts the router selects.
        let mut dropped = block.clone();
        dropped.shared = None;
        let (no_shared, ..) = run_moe_seq(&dropped, &normed, seq, experts, top_k, hidden);
        let shared_error =
            mantle_testkit::max_abs_diff_checked(&no_shared, &want_out, "no shared expert");
        dropped = block.clone();
        dropped.expert_bias.values = vec![0.0; experts];
        let (no_bias, ..) = run_moe_seq(&dropped, &normed, seq, experts, top_k, hidden);
        let bias_error =
            mantle_testkit::max_abs_diff_checked(&no_bias, &want_out, "no selection bias");
        println!(
            "minicpm5_moe layer {layer}: no shared {shared_error:.3e}, \
                 no bias {bias_error:.3e}"
        );
        assert!(
            TOL < shared_error,
            "layer {layer}: dropping the shared expert moved the block by {shared_error:.3e}, \
                 so the fixture cannot gate it"
        );
        assert!(
            TOL < bias_error,
            "layer {layer}: zeroing the bias moved the block by {bias_error:.3e}, so the \
                 fixture cannot gate the bias"
        );
    }

    // The whole decode loop: every layer's residual at every position.
    let mut model = Model::new(instance).expect("model");
    let mut worst = 0.0f32;
    let mut logits = Vec::new();
    for (position, &token) in input_ids.iter().enumerate() {
        let mut sink = ResidualSink::default();
        logits = model
            .forward_token_with_trace(token, &mut sink)
            .expect("forward token");
        assert_eq!(sink.rows.len(), layers, "position {position}: taps");
        for (layer, row) in sink.rows.iter().enumerate() {
            let want = oracle_values(&doc["layers"][layer]["output"][0][position]);
            let diff = mantle_testkit::max_abs_diff_checked(
                row,
                &want,
                &format!("layer {layer} position {position}"),
            );
            worst = worst.max(diff);
            assert!(
                diff < TOL,
                "layer {layer} position {position}: residual {diff:.3e}"
            );
        }
    }
    let want_logits = oracle_values(&doc["logits"][0][seq - 1]);
    let logits_diff = mantle_testkit::max_abs_diff_checked(&logits, &want_logits, "logits");
    println!("minicpm5_moe residual {worst:.3e}, final logits {logits_diff:.3e}");
    assert!(logits_diff < TOL, "final logits {logits_diff:.3e}");
}

fn synthetic_f32(rows: usize, cols: usize) -> Vec<u8> {
    let mut out = Vec::with_capacity(rows * cols * 4);
    for index in 0..rows * cols {
        let value = ((index as f32) * 0.001).sin() * 0.05;
        out.extend_from_slice(&value.to_le_bytes());
    }
    out
}

/// Times the routed block at a published-model scale: 32 experts, top 8,
/// hidden 512, expert width 256. Run with
/// `cargo test -p mantle-engine --lib bench_moe_block -- --ignored --nocapture`.
#[test]
#[ignore = "timing benchmark"]
fn bench_moe_block() {
    let hidden = 512usize;
    let moe = 256usize;
    let experts = 32usize;
    let top_k = 8usize;
    let router = Weight::Dense {
        name: "router".to_string(),
        mat: crate::model::Mat::from_owned(
            experts,
            hidden,
            DType::F32,
            synthetic_f32(experts, hidden),
        )
        .expect("router"),
    };
    let gate_up = crate::model::Mat::from_owned(
        experts * 2 * moe,
        hidden,
        DType::F32,
        synthetic_f32(experts * 2 * moe, hidden),
    )
    .expect("gate_up");
    let down = crate::model::Mat::from_owned(
        experts * hidden,
        moe,
        DType::F32,
        synthetic_f32(experts * hidden, moe),
    )
    .expect("down");
    let block = MoELayer {
        router,
        expert_bias: LoadedVec {
            name: "bias".to_string(),
            dtype: DType::F32,
            values: vec![0.0f32; experts],
        },
        shared: None,
        experts: MoEExperts::Stacked(Box::new(crate::runtime::StackedExperts {
            gate_up: StackedMat::Dense(gate_up),
            down: StackedMat::Dense(down),
            experts,
            intermediate: moe,
            rows: crate::runtime::StackedRows::Interleaved,
            gate_up_name: String::new(),
            down_name: String::new(),
        })),
        activation: MoEActivation::Silu,
        router_score: mantle_ops::routing::RouterScore::FastSigmoid,
        top_k,
        route_scale: 8.0,
        norm_eps: 0.0,
    };
    let x = vec![0.01f32; hidden];
    let mut quant_q16: Vec<i16> = Vec::new();
    let mut quant_scales: Vec<f32> = Vec::new();
    let mut logits = vec![0.0f32; experts];
    let mut indices = vec![0usize; top_k];
    let mut weights = vec![0.0f32; top_k];
    let mut out = vec![0.0f32; hidden];
    let mut gate_up_scratch = vec![0.0f32; 2 * moe];
    let mut act = vec![0.0f32; moe];
    let mut expert_out = vec![0.0f32; hidden];
    let mut up = vec![0.0f32; moe];
    let mut gate = vec![0.0f32; moe];
    let mut scratch = MoeScratch {
        logits: &mut logits,
        indices: &mut indices,
        weights: &mut weights,
        out: &mut out,
        gate_up: &mut gate_up_scratch,
        act: &mut act,
        expert_out: &mut expert_out,
        up: &mut up,
        gate: &mut gate,
    };
    for _ in 0..20 {
        moe_block(
            &block,
            hidden,
            &x,
            &mut quant_q16,
            &mut quant_scales,
            &mut scratch,
        )
        .expect("moe block");
    }
    let iters = 200usize;
    let start = std::time::Instant::now();
    for _ in 0..iters {
        moe_block(
            &block,
            hidden,
            std::hint::black_box(&x),
            &mut quant_q16,
            &mut quant_scales,
            &mut scratch,
        )
        .expect("moe block");
        std::hint::black_box(&scratch.out);
    }
    let elapsed = start.elapsed();
    println!(
        "moe block: {:.1} us/token ({experts} experts, top {top_k}, hidden {hidden}, \
             width {moe})",
        elapsed.as_secs_f64() * 1e6 / iters as f64
    );
}

/// One expert of a stacked payload as f32, through the crate's own decoder.
fn dequant_native_expert_f32(
    format: ExpertFormat,
    codes: &[u8],
    scales: &[u8],
    factor: f32,
    shape: [usize; 2],
    expert: usize,
) -> Vec<f32> {
    let [rows, cols] = shape;
    let packed_cols = match format {
        ExpertFormat::NvFp4 | ExpertFormat::MxFp4 => cols / 2,
        ExpertFormat::MxFp8 => cols,
    };
    let codes_per_expert = rows * packed_cols;
    let scales_per_expert = rows * (cols / format.block());
    let factor = [factor];
    let tensor = mcf::ExpertTensor {
        format,
        packed: &codes[expert * codes_per_expert..(expert + 1) * codes_per_expert],
        scale: &scales[expert * scales_per_expert..(expert + 1) * scales_per_expert],
        amax: match format {
            ExpertFormat::NvFp4 => Some(&factor[..]),
            ExpertFormat::MxFp8 | ExpertFormat::MxFp4 => None,
        },
        denominator: 1.0,
        experts: 1,
        rows,
        packed_cols,
    };
    let mut out = vec![0.0f32; rows * cols];
    mcf::dequantize_experts_to_f32(&tensor, &mut out).expect("dequantise one expert");
    out
}

#[test]
fn native_expert_matvec_matches_f32_dequant_for_nvfp4_and_mxfp8() {
    for &(rows, cols) in &[(3usize, 32usize), (512usize, 64usize)] {
        let experts = 2usize;
        let shape = [experts as u64, rows as u64, cols as u64];
        let x: Vec<f32> = (0..cols).map(|i| ((i % 13) as f32 - 6.0) * 0.125).collect();

        for (format, dtype) in [
            (ExpertFormat::NvFp4, DType::NVFP4),
            (ExpertFormat::MxFp8, DType::MXFP8),
            (ExpertFormat::MxFp4, DType::MXFP4),
        ] {
            let (codes, scales, factors) = match format {
                ExpertFormat::NvFp4 => (
                    (0..experts * rows * cols / 2)
                        .map(|i| (((i * 7 + 3) & 0x0F) << 4) as u8 | ((i * 5 + 1) & 0x0F) as u8)
                        .collect::<Vec<u8>>(),
                    (0..experts * rows * cols / 16)
                        .map(|i| if i % 3 == 0 { 0x38 } else { 0x30 })
                        .collect::<Vec<u8>>(),
                    Some(vec![1.25f32, 0.375f32]),
                ),
                ExpertFormat::MxFp8 => (
                    (0..experts * rows * cols)
                        .map(|i| match i % 4 {
                            0 => 0x38,
                            1 => 0x40,
                            2 => 0xb8,
                            _ => 0x30,
                        })
                        .collect::<Vec<u8>>(),
                    (0..experts * rows * cols / 32)
                        .map(|i| 125 + (i % 5) as u8)
                        .collect::<Vec<u8>>(),
                    None,
                ),
                ExpertFormat::MxFp4 => (
                    (0..experts * rows * cols / 2)
                        .map(|i| (((i * 3 + 2) & 0x0F) << 4) as u8 | ((i * 7 + 1) & 0x0F) as u8)
                        .collect::<Vec<u8>>(),
                    (0..experts * rows * cols / 32)
                        .map(|i| {
                            if i % 7 == 0 {
                                0x00
                            } else {
                                125 + (i % 5) as u8
                            }
                        })
                        .collect::<Vec<u8>>(),
                    None,
                ),
            };

            let payload =
                mcf::encode_native_experts(format, &shape, &codes, &scales, factors.as_deref())
                    .expect("encode native experts");
            let native = NativeExpertMat::from_owned(dtype, [experts, rows, cols], payload)
                .expect("native mat");

            for expert in 0..experts {
                let mut got = vec![0.0f32; rows];
                native_expert_matvec(&mut got, &native, expert, &x, "test")
                    .expect("native_expert_matvec");

                let factor = factors.as_ref().map_or(1.0, |f| f[expert]);
                let weights = dequant_native_expert_f32(
                    format,
                    &codes,
                    &scales,
                    factor,
                    [rows, cols],
                    expert,
                );
                for r in 0..rows {
                    let want: f32 = weights[r * cols..(r + 1) * cols]
                        .iter()
                        .zip(x.iter())
                        .map(|(&w, &xv)| w * xv)
                        .sum();
                    assert!(
                        (got[r] - want).abs() <= 1e-5,
                        "{format:?} ({rows}x{cols}) expert {expert} row {r}: got {}, want {want}",
                        got[r]
                    );
                }
            }
        }
    }
}

#[test]
fn native_expert_moe_block_matches_f32_dense() {
    let experts = 2usize;
    let top_k = 2usize;
    let hidden = 32usize;
    let moe = 32usize;

    let gu_codes: Vec<u8> = (0..experts * 2 * moe * hidden / 2)
        .map(|i| (((i * 3 + 1) & 0x0F) << 4) as u8 | ((i * 5 + 2) & 0x0F) as u8)
        .collect();
    let gu_scales = vec![0x38u8; experts * 2 * moe * hidden / 16];
    let gu_factors = [1.0f32, 0.5f32];
    let gu_payload = mcf::encode_native_experts(
        ExpertFormat::NvFp4,
        &[experts as u64, (2 * moe) as u64, hidden as u64],
        &gu_codes,
        &gu_scales,
        Some(&gu_factors),
    )
    .expect("encode gate_up");
    let gu_native =
        NativeExpertMat::from_owned(DType::NVFP4, [experts, 2 * moe, hidden], gu_payload)
            .expect("native gate_up");

    let dn_codes: Vec<u8> = (0..experts * hidden * moe)
        .map(|i| if i % 2 == 0 { 0x38 } else { 0xb0 })
        .collect();
    let dn_scales = vec![127u8; experts * hidden * moe / 32];
    let dn_payload = mcf::encode_native_experts(
        ExpertFormat::MxFp8,
        &[experts as u64, hidden as u64, moe as u64],
        &dn_codes,
        &dn_scales,
        None,
    )
    .expect("encode down");
    let dn_native = NativeExpertMat::from_owned(DType::MXFP8, [experts, hidden, moe], dn_payload)
        .expect("native down");

    let mut gu_f32 = Vec::new();
    let mut dn_f32 = Vec::new();
    for (e, &factor) in gu_factors.iter().enumerate() {
        gu_f32.extend(dequant_native_expert_f32(
            ExpertFormat::NvFp4,
            &gu_codes,
            &gu_scales,
            factor,
            [2 * moe, hidden],
            e,
        ));
        dn_f32.extend(dequant_native_expert_f32(
            ExpertFormat::MxFp8,
            &dn_codes,
            &dn_scales,
            1.0,
            [hidden, moe],
            e,
        ));
    }
    let gu_dense = Mat::from_owned(
        experts * 2 * moe,
        hidden,
        DType::F32,
        gu_f32.iter().flat_map(|v| v.to_le_bytes()).collect(),
    )
    .expect("dense gate_up");
    let dn_dense = Mat::from_owned(
        experts * hidden,
        moe,
        DType::F32,
        dn_f32.iter().flat_map(|v| v.to_le_bytes()).collect(),
    )
    .expect("dense down");

    let router = Weight::Dense {
        name: "router".to_string(),
        mat: Mat::from_owned(experts, hidden, DType::F32, synthetic_f32(experts, hidden))
            .expect("router"),
    };
    let make_block = |gate_up: StackedMat, down: StackedMat| MoELayer {
        router: router.clone(),
        expert_bias: LoadedVec {
            name: "bias".to_string(),
            dtype: DType::F32,
            values: vec![0.0f32; experts],
        },
        shared: None,
        experts: MoEExperts::Stacked(Box::new(crate::runtime::StackedExperts {
            gate_up,
            down,
            experts,
            intermediate: moe,
            rows: crate::runtime::StackedRows::Interleaved,
            gate_up_name: String::new(),
            down_name: String::new(),
        })),
        activation: MoEActivation::Silu,
        router_score: mantle_ops::routing::RouterScore::FastSigmoid,
        top_k,
        route_scale: 1.0,
        norm_eps: 0.0,
    };

    let native_block = make_block(StackedMat::Native(gu_native), StackedMat::Native(dn_native));
    let dense_block = make_block(StackedMat::Dense(gu_dense), StackedMat::Dense(dn_dense));

    let x: Vec<f32> = (0..hidden).map(|i| (i as f32 + 1.0) * 0.05).collect();
    let run = |block: &MoELayer| {
        let mut quant_q16 = Vec::new();
        let mut quant_scales = Vec::new();
        let mut logits = vec![0.0f32; experts];
        let mut indices = vec![0usize; top_k];
        let mut weights = vec![0.0f32; top_k];
        let mut out = vec![0.0f32; hidden];
        let mut gate_up = vec![0.0f32; 2 * moe];
        let mut act = vec![0.0f32; moe];
        let mut expert_out = vec![0.0f32; hidden];
        let mut up = vec![0.0f32; moe];
        let mut gate = vec![0.0f32; moe];
        let mut scratch = MoeScratch {
            logits: &mut logits,
            indices: &mut indices,
            weights: &mut weights,
            out: &mut out,
            gate_up: &mut gate_up,
            act: &mut act,
            expert_out: &mut expert_out,
            up: &mut up,
            gate: &mut gate,
        };
        moe_block(
            block,
            hidden,
            &x,
            &mut quant_q16,
            &mut quant_scales,
            &mut scratch,
        )
        .expect("moe_block");
        out
    };

    let got = run(&native_block);
    let want = run(&dense_block);
    for (i, (&g, &w)) in got.iter().zip(want.iter()).enumerate() {
        assert!((g - w).abs() <= 1e-5, "dim {i}: got {g}, want {w}");
    }
}

/// Times a routed block over a prefill chunk both ways: one token at a
/// time, and grouped by expert. Run with
/// `cargo test --release -p mantle-engine --lib bench_moe_block_seq -- --ignored --nocapture`.
#[test]
#[ignore = "timing benchmark"]
fn bench_moe_block_seq() {
    let experts = 32usize;
    let top_k = 8usize;
    let hidden = 512usize;
    let moe = 512usize;
    let seq = 64usize;

    let gu_codes = vec![0x31u8; experts * 2 * moe * hidden / 2];
    let gu_scales = vec![0x38u8; experts * 2 * moe * hidden / 16];
    let gu_factors = vec![0.5f32; experts];
    let gu_payload = mcf::encode_native_experts(
        ExpertFormat::NvFp4,
        &[experts as u64, (2 * moe) as u64, hidden as u64],
        &gu_codes,
        &gu_scales,
        Some(&gu_factors),
    )
    .expect("encode gate_up");
    let dn_codes = vec![0x38u8; experts * hidden * moe];
    let dn_scales = vec![127u8; experts * hidden * moe / 32];
    let dn_payload = mcf::encode_native_experts(
        ExpertFormat::MxFp8,
        &[experts as u64, hidden as u64, moe as u64],
        &dn_codes,
        &dn_scales,
        None,
    )
    .expect("encode down");
    let block = MoELayer {
        router: Weight::Dense {
            name: "router".to_string(),
            mat: Mat::from_owned(experts, hidden, DType::F32, synthetic_f32(experts, hidden))
                .expect("router"),
        },
        expert_bias: LoadedVec {
            name: "bias".to_string(),
            dtype: DType::F32,
            values: vec![0.0f32; experts],
        },
        shared: None,
        experts: MoEExperts::Stacked(Box::new(crate::runtime::StackedExperts {
            gate_up: StackedMat::Native(
                NativeExpertMat::from_owned(DType::NVFP4, [experts, 2 * moe, hidden], gu_payload)
                    .expect("native gate_up"),
            ),
            down: StackedMat::Native(
                NativeExpertMat::from_owned(DType::MXFP8, [experts, hidden, moe], dn_payload)
                    .expect("native down"),
            ),
            experts,
            intermediate: moe,
            rows: crate::runtime::StackedRows::Interleaved,
            gate_up_name: String::new(),
            down_name: String::new(),
        })),
        activation: MoEActivation::Silu,
        router_score: mantle_ops::routing::RouterScore::FastSigmoid,
        top_k,
        route_scale: 1.0,
        norm_eps: 0.0,
    };

    let mut x_seq = vec![0.0f32; seq * hidden];
    for (index, value) in x_seq.iter_mut().enumerate() {
        *value = ((index % 29) as f32 * 0.05 - 0.7).sin();
    }
    let mut grouped = vec![0.0f32; seq * hidden];

    let mut best_token = f64::MAX;
    let mut best_grouped = f64::MAX;
    for _ in 0..3 {
        let start = std::time::Instant::now();
        run_moe_seq(&block, &x_seq, seq, experts, top_k, hidden);
        best_token = best_token.min(start.elapsed().as_secs_f64() * 1e3);

        let start = std::time::Instant::now();
        moe_block_seq(&block, hidden, &x_seq, &mut grouped).expect("grouped block");
        best_grouped = best_grouped.min(start.elapsed().as_secs_f64() * 1e3);
    }
    println!(
        "{seq} tokens, {top_k}/{experts} experts, hidden {hidden}, moe {moe}: \
             per token {best_token:.2} ms, grouped {best_grouped:.2} ms, \
             {:.2}x",
        best_token / best_grouped
    );
}

/// Grouped prefill against the per-token block on native experts: the same
/// selection, and each row's dot only reassociated.
#[test]
fn moe_block_seq_matches_the_token_path_for_native_experts() {
    let experts = 4usize;
    let top_k = 2usize;
    let hidden = 32usize;
    let moe = 32usize;
    let seq = 6usize;

    let gu_codes: Vec<u8> = (0..experts * 2 * moe * hidden / 2)
        .map(|i| (((i * 3 + 1) & 0x0F) << 4) as u8 | ((i * 5 + 2) & 0x0F) as u8)
        .collect();
    let gu_scales = vec![0x38u8; experts * 2 * moe * hidden / 16];
    let gu_factors: Vec<f32> = (0..experts).map(|e| 1.0 - 0.1 * e as f32).collect();
    let gu_payload = mcf::encode_native_experts(
        ExpertFormat::NvFp4,
        &[experts as u64, (2 * moe) as u64, hidden as u64],
        &gu_codes,
        &gu_scales,
        Some(&gu_factors),
    )
    .expect("encode gate_up");

    // Positions 3 and 5 repeat earlier rows, so at least one expert is
    // visited for a group of three or more tokens.
    let mut x_seq = vec![0.0f32; seq * hidden];
    for position in 0..seq {
        let seed = position % 3;
        for col in 0..hidden {
            x_seq[position * hidden + col] =
                (((seed * 7 + col * 5) % 23) as f32 * 0.037 - 0.4).sin();
        }
    }

    // The published container mixes formats across layers, so the down
    // projection is gated in both, and the shared expert (an always-on dense
    // expert the routed output accumulates onto) is gated as well.
    for (down_format, with_shared) in [
        (ExpertFormat::NvFp4, false),
        (ExpertFormat::MxFp8, false),
        (ExpertFormat::NvFp4, true),
    ] {
        let (dn_payload, dn_dtype) = match down_format {
            ExpertFormat::NvFp4 => (
                {
                    let codes: Vec<u8> = (0..experts * hidden * moe / 2)
                        .map(|i| (((i * 7 + 3) & 0x0F) << 4) as u8 | ((i * 11 + 1) & 0x0F) as u8)
                        .collect();
                    let scales = vec![0x30u8; experts * hidden * moe / 16];
                    let factors: Vec<f32> = (0..experts).map(|e| 0.75 + 0.05 * e as f32).collect();
                    mcf::encode_native_experts(
                        ExpertFormat::NvFp4,
                        &[experts as u64, hidden as u64, moe as u64],
                        &codes,
                        &scales,
                        Some(&factors),
                    )
                    .expect("encode down")
                },
                DType::NVFP4,
            ),
            ExpertFormat::MxFp8 => (
                {
                    let codes: Vec<u8> = (0..experts * hidden * moe)
                        .map(|i| match i % 4 {
                            0 => 0x38,
                            1 => 0x40,
                            2 => 0xb8,
                            _ => 0x30,
                        })
                        .collect();
                    let scales: Vec<u8> = (0..experts * hidden * moe / 32)
                        .map(|i| 125 + (i % 5) as u8)
                        .collect();
                    mcf::encode_native_experts(
                        ExpertFormat::MxFp8,
                        &[experts as u64, hidden as u64, moe as u64],
                        &codes,
                        &scales,
                        None,
                    )
                    .expect("encode down")
                },
                DType::MXFP8,
            ),
            ExpertFormat::MxFp4 => (
                {
                    let codes: Vec<u8> = (0..experts * hidden * moe / 2)
                        .map(|i| (((i * 7 + 3) & 0x0F) << 4) as u8 | ((i * 11 + 1) & 0x0F) as u8)
                        .collect();
                    let scales: Vec<u8> = (0..experts * hidden * moe / 32)
                        .map(|i| 125 + (i % 5) as u8)
                        .collect();
                    mcf::encode_native_experts(
                        ExpertFormat::MxFp4,
                        &[experts as u64, hidden as u64, moe as u64],
                        &codes,
                        &scales,
                        None,
                    )
                    .expect("encode down")
                },
                DType::MXFP4,
            ),
        };

        let shared = with_shared.then(|| {
            let dense = |name: &str, rows: usize, cols: usize| Weight::Dense {
                name: name.to_string(),
                mat: Mat::from_owned(rows, cols, DType::F32, synthetic_f32(rows, cols))
                    .expect("shared expert weight"),
            };
            crate::runtime::MoEShared {
                up: dense("shared_up", moe, hidden),
                gate: dense("shared_gate", moe, hidden),
                down: dense("shared_down", hidden, moe),
                intermediate: moe,
                output_gate: None,
            }
        });

        let block = MoELayer {
            router: Weight::Dense {
                name: "router".to_string(),
                mat: Mat::from_owned(experts, hidden, DType::F32, synthetic_f32(experts, hidden))
                    .expect("router"),
            },
            expert_bias: LoadedVec {
                name: "bias".to_string(),
                dtype: DType::F32,
                values: vec![0.0f32; experts],
            },
            shared,
            experts: MoEExperts::Stacked(Box::new(crate::runtime::StackedExperts {
                gate_up: StackedMat::Native(
                    NativeExpertMat::from_owned(
                        DType::NVFP4,
                        [experts, 2 * moe, hidden],
                        gu_payload.clone(),
                    )
                    .expect("native gate_up"),
                ),
                down: StackedMat::Native(
                    NativeExpertMat::from_owned(
                        dn_dtype,
                        [experts, hidden, moe],
                        dn_payload.clone(),
                    )
                    .expect("native down"),
                ),
                experts,
                intermediate: moe,
                rows: crate::runtime::StackedRows::Interleaved,
                gate_up_name: String::new(),
                down_name: String::new(),
            })),
            activation: MoEActivation::Silu,
            router_score: mantle_ops::routing::RouterScore::FastSigmoid,
            top_k,
            route_scale: 1.0,
            norm_eps: 0.0,
        };

        let (want, ..) = run_moe_seq(&block, &x_seq, seq, experts, top_k, hidden);
        let mut got = vec![0.0f32; seq * hidden];
        moe_block_seq(&block, hidden, &x_seq, &mut got).expect("grouped block");

        // Relative to the block's own magnitude: MXFP8 carries values up to
        // 448 * 2^scale, where f32 reassociation is larger in absolute terms
        // than it is for the NVFP4 fixture.
        let magnitude = want.iter().fold(1.0f32, |acc, value| acc.max(value.abs()));
        let mut worst = 0.0f32;
        for (a, b) in got.iter().zip(&want) {
            worst = worst.max((a - b).abs());
        }
        println!(
            "grouped vs token path ({down_format:?}, shared {with_shared}): \
                 {worst:e} over magnitude {magnitude:e}"
        );
        assert!(
            worst <= 1e-6 * magnitude,
            "grouped block diverges by {worst:e} over magnitude {magnitude:e} \
                 with {down_format:?} down, shared {with_shared}"
        );
    }
}

fn assert_moe_block_seq_matches_token_path_for_stacked_quant(
    label: &str,
    hidden: usize,
    moe: usize,
    rows_order: crate::runtime::StackedRows,
    encode: impl Fn(&[f32], usize, usize) -> (DType, Vec<u8>),
) {
    let experts = 6usize;
    let top_k = 2usize;
    let seq = 12usize;

    let gu_vals: Vec<f32> = scrambled_f32(experts * 2 * moe, hidden)
        .as_chunks::<4>()
        .0
        .iter()
        .map(|b| f32::from_le_bytes(*b))
        .collect();
    let dn_vals: Vec<f32> = scrambled_f32(experts * hidden, moe)
        .as_chunks::<4>()
        .0
        .iter()
        .map(|b| f32::from_le_bytes(*b))
        .collect();
    let (gu_dtype, gu_raw) = encode(&gu_vals, experts * 2 * moe, hidden);
    let (dn_dtype, dn_raw) = encode(&dn_vals, experts * hidden, moe);

    let q8_weight = |name: &str, rows: usize, cols: usize, seed: usize| {
        let vals: Vec<f32> = (0..rows * cols)
            .map(|i| (((i * (seed + 3) + 5) % 97) as f32 / 48.0 - 1.0) * 0.3)
            .collect();
        let dt = mcf::q_dtype_for_bits(8).expect("q8 dtype");
        let payload = mcf::encode_q_tensor(&vals, rows, cols, 8).expect("encode q8");
        Weight::QuantRaw {
            name: name.to_string(),
            mat: Mat::from_owned_raw(rows, cols, dt, payload).expect("q8 mat"),
        }
    };
    let dense = |name: &str, rows: usize, cols: usize| Weight::Dense {
        name: name.to_string(),
        mat: Mat::from_owned(rows, cols, DType::F32, synthetic_f32(rows, cols))
            .expect("dense weight"),
    };

    let block = MoELayer {
        router: dense("router", experts, hidden),
        expert_bias: LoadedVec {
            name: "bias".to_string(),
            dtype: DType::F32,
            values: vec![0.0f32; experts],
        },
        shared: Some(crate::runtime::MoEShared {
            up: q8_weight("shared_up", moe, hidden, 1),
            gate: q8_weight("shared_gate", moe, hidden, 2),
            down: q8_weight("shared_down", hidden, moe, 3),
            intermediate: moe,
            output_gate: Some(dense("shared_gate_out", 1, hidden)),
        }),
        experts: MoEExperts::Stacked(Box::new(crate::runtime::StackedExperts {
            gate_up: StackedMat::Quant(
                Mat::from_owned_raw(experts * 2 * moe, hidden, gu_dtype, gu_raw)
                    .expect("stacked gu"),
            ),
            down: StackedMat::Quant(
                Mat::from_owned_raw(experts * hidden, moe, dn_dtype, dn_raw).expect("stacked dn"),
            ),
            experts,
            intermediate: moe,
            rows: rows_order,
            gate_up_name: String::new(),
            down_name: String::new(),
        })),
        activation: MoEActivation::Silu,
        router_score: mantle_ops::routing::RouterScore::Softmax,
        top_k,
        route_scale: 1.0,
        norm_eps: 0.0,
    };

    let mut x_seq = vec![0.0f32; seq * hidden];
    for pos in 0..seq {
        let seed = pos % 4;
        for col in 0..hidden {
            x_seq[pos * hidden + col] = (((seed * 11 + col * 7) % 41) as f32 * 0.04 - 0.8).sin();
        }
    }

    let (want, ..) = run_moe_seq(&block, &x_seq, seq, experts, top_k, hidden);
    let mut got = vec![0.0f32; seq * hidden];
    moe_block_seq(&block, hidden, &x_seq, &mut got).expect("grouped quant block");

    let magnitude = want.iter().fold(1e-30f32, |acc, v| acc.max(v.abs()));
    let worst = max_abs_diff(&got, &want) / magnitude;
    let wrong_row = max_abs_diff(&got[..hidden], &want[hidden..2 * hidden]) / magnitude;
    println!("grouped {label} vs token path: rel {worst:e}, wrong row {wrong_row:e}");
    assert!(worst < 5e-3, "grouped {label} rel diff {worst:e} >= 5e-3");
    assert!(
        wrong_row > 10.0 * worst.max(1e-6),
        "grouped {label} cannot discriminate rows: {worst:e} vs {wrong_row:e}"
    );
}

#[test]
fn moe_block_seq_matches_the_token_path_for_stacked_nq4_experts() {
    // The quantized matvec these paths call has no aarch64 kernel.
    if !cpu::features().avx2 {
        return;
    }
    assert_moe_block_seq_matches_token_path_for_stacked_quant(
        "nq4-32",
        64,
        32,
        crate::runtime::StackedRows::Halves,
        |vals, rows, cols| mcf::encode_nq_tensor(vals, rows, cols, 32).expect("encode nq4"),
    );
}

/// Stacked `tq-128` and `tq-64` experts agree between `moe_block_seq` and the
/// per-token `stacked_matvec` path on non-256-multiple column widths (384 and
/// 192), exercising partial 256-element super-blocks.
#[test]
fn moe_block_seq_matches_the_token_path_for_stacked_tq_experts() {
    // The quantized matvec these paths call has no aarch64 kernel.
    if !cpu::features().avx2 {
        return;
    }
    for (label, group, rows_order) in [
        ("tq-128", 128u32, crate::runtime::StackedRows::Interleaved),
        ("tq-64", 64u32, crate::runtime::StackedRows::Halves),
    ] {
        assert_moe_block_seq_matches_token_path_for_stacked_quant(
            label,
            384,
            192,
            rows_order,
            |vals, rows, cols| mcf::encode_tq_tensor(vals, rows, cols, group).expect("encode tq"),
        );
    }
}

/// `cargo test --release -p mantle-engine --lib bench_native_expert_matvec -- --ignored --nocapture`
#[test]
#[ignore = "timing benchmark"]
fn bench_native_expert_matvec() {
    let experts = 1usize;
    let rows = 2304usize;
    let cols = 1152usize;
    let x: Vec<f32> = (0..cols).map(|i| (i % 17) as f32 * 0.05).collect();

    for (format, dtype) in [
        (ExpertFormat::NvFp4, DType::NVFP4),
        (ExpertFormat::MxFp8, DType::MXFP8),
        (ExpertFormat::MxFp4, DType::MXFP4),
    ] {
        let (codes, scales, factors) = match format {
            ExpertFormat::NvFp4 => (
                vec![0x31u8; experts * rows * cols / 2],
                vec![0x38u8; experts * rows * cols / 16],
                Some(vec![1.0f32]),
            ),
            ExpertFormat::MxFp8 => (
                vec![0x38u8; experts * rows * cols],
                vec![127u8; experts * rows * cols / 32],
                None,
            ),
            ExpertFormat::MxFp4 => (
                vec![0x31u8; experts * rows * cols / 2],
                vec![127u8; experts * rows * cols / 32],
                None,
            ),
        };
        let payload = mcf::encode_native_experts(
            format,
            &[experts as u64, rows as u64, cols as u64],
            &codes,
            &scales,
            factors.as_deref(),
        )
        .expect("encode");
        let mat = NativeExpertMat::from_owned(dtype, [experts, rows, cols], payload).expect("mat");
        let mut dst = vec![0.0f32; rows];
        for _ in 0..10 {
            native_expert_matvec(&mut dst, &mat, 0, &x, "bench").expect("warmup");
        }
        let iters = 100usize;
        let start = std::time::Instant::now();
        for _ in 0..iters {
            native_expert_matvec(
                std::hint::black_box(&mut dst),
                &mat,
                0,
                std::hint::black_box(&x),
                "bench",
            )
            .expect("bench");
        }
        let us = start.elapsed().as_secs_f64() * 1e6 / iters as f64;
        println!("{format:?} ({rows}x{cols}): {us:.1} us/call");
    }
}

/// Weights that vary from row to row, so pairing the wrong rows shows.
fn scrambled_f32(rows: usize, cols: usize) -> Vec<u8> {
    (0..rows * cols)
        .flat_map(|i| {
            let value = ((i * 2_654_435_761) % 1009) as f32 / 1009.0 - 0.5;
            (value * 0.4).to_le_bytes()
        })
        .collect()
}

/// A dense stacked block whose gate/up rows are ordered by `rows`, built from
/// one interleaved weight set so both orders describe the same experts.
fn dense_stacked_block(
    rows: crate::runtime::StackedRows,
    shared: Option<crate::runtime::MoEShared>,
) -> MoELayer {
    let (experts, hidden, moe, top_k) = (6usize, 32usize, 8usize, 2usize);
    let interleaved = scrambled_f32(experts * 2 * moe, hidden);
    let gate_up_values = match rows {
        crate::runtime::StackedRows::Interleaved => interleaved,
        crate::runtime::StackedRows::Halves => {
            let mut halves = vec![0u8; interleaved.len()];
            let row_bytes = hidden * 4;
            for expert in 0..experts {
                for unit in 0..moe {
                    for (dst_row, src_row) in [(unit, 2 * unit), (moe + unit, 2 * unit + 1)] {
                        let dst = (expert * 2 * moe + dst_row) * row_bytes;
                        let src = (expert * 2 * moe + src_row) * row_bytes;
                        halves[dst..dst + row_bytes]
                            .copy_from_slice(&interleaved[src..src + row_bytes]);
                    }
                }
            }
            halves
        }
    };
    let mat = |rows: usize, cols: usize, values: Vec<u8>| {
        crate::model::Mat::from_owned(rows, cols, DType::F32, values).expect("matrix")
    };
    MoELayer {
        router: Weight::Dense {
            name: "router".to_string(),
            mat: mat(experts, hidden, scrambled_f32(experts, hidden)),
        },
        expert_bias: LoadedVec {
            name: "bias".to_string(),
            dtype: DType::F32,
            values: vec![0.0f32; experts],
        },
        shared,
        experts: MoEExperts::Stacked(Box::new(crate::runtime::StackedExperts {
            gate_up: StackedMat::Dense(mat(experts * 2 * moe, hidden, gate_up_values)),
            down: StackedMat::Dense(mat(
                experts * hidden,
                moe,
                scrambled_f32(experts * hidden, moe),
            )),
            experts,
            intermediate: moe,
            rows,
            gate_up_name: String::new(),
            down_name: String::new(),
        })),
        activation: MoEActivation::Silu,
        router_score: mantle_ops::routing::RouterScore::Softmax,
        top_k,
        route_scale: 1.0,
        norm_eps: 0.0,
    }
}

fn stacked_input(seq: usize, hidden: usize) -> Vec<f32> {
    (0..seq * hidden)
        .map(|i| ((i * 13 % 29) as f32 - 14.0) * 0.07)
        .collect()
}

#[test]
fn halves_rows_route_the_same_experts_as_interleaved_rows() {
    use crate::runtime::StackedRows;
    let (seq, hidden) = (3, 32);
    let x = stacked_input(seq, hidden);
    let (want, ..) = run_moe_seq(
        &dense_stacked_block(StackedRows::Interleaved, None),
        &x,
        seq,
        6,
        2,
        hidden,
    );
    let halves = dense_stacked_block(StackedRows::Halves, None);
    let (got, ..) = run_moe_seq(&halves, &x, seq, 6, 2, hidden);
    assert_eq!(got, want, "the two row orders must compute the same block");

    // The same halves weights read as interleaved pair the wrong rows.
    let mut misread = halves.clone();
    if let MoEExperts::Stacked(stacked) = &mut misread.experts {
        stacked.rows = StackedRows::Interleaved;
    }
    let (wrong, ..) = run_moe_seq(&misread, &x, seq, 6, 2, hidden);
    let gap = wrong
        .iter()
        .zip(&want)
        .map(|(a, b)| (a - b).abs())
        .fold(0.0f32, f32::max);
    assert!(gap > 1e-3, "misread row order only {gap} off");
}

#[test]
fn shared_output_gate_scales_the_shared_expert_by_its_sigmoid() {
    use crate::runtime::{MoEShared, StackedRows};
    let (seq, hidden, width) = (3, 32, 12);
    let x = stacked_input(seq, hidden);
    let dense = |name: &str, rows: usize, cols: usize, values: Vec<u8>| Weight::Dense {
        name: name.to_string(),
        mat: crate::model::Mat::from_owned(rows, cols, DType::F32, values).expect("weight"),
    };
    let gate_values: Vec<f32> = (0..hidden).map(|i| (i as f32 - 15.5) * 0.11).collect();
    let shared = |output_gate: Option<Weight>| MoEShared {
        up: dense("up", width, hidden, scrambled_f32(width, hidden)),
        gate: dense("gate", width, hidden, scrambled_f32(width, hidden)),
        down: dense("down", hidden, width, scrambled_f32(hidden, width)),
        intermediate: width,
        output_gate,
    };
    let run = |shared: Option<MoEShared>| {
        run_moe_seq(
            &dense_stacked_block(StackedRows::Halves, shared),
            &x,
            seq,
            6,
            2,
            hidden,
        )
        .0
    };
    let routed = run(None);
    let ungated = run(Some(shared(None)));
    let gated = run(Some(shared(Some(dense(
        "shared_expert_gate",
        1,
        hidden,
        gate_values.iter().flat_map(|v| v.to_le_bytes()).collect(),
    )))));

    let mut spread = (f32::MAX, f32::MIN);
    for position in 0..seq {
        let row = &x[position * hidden..(position + 1) * hidden];
        let logit: f32 = row.iter().zip(&gate_values).map(|(a, b)| a * b).sum();
        let scale = mantle_ops::exact_sigmoid(logit);
        spread = (spread.0.min(scale), spread.1.max(scale));
        for i in position * hidden..(position + 1) * hidden {
            let want = routed[i] + scale * (ungated[i] - routed[i]);
            assert!(
                (gated[i] - want).abs() <= 1e-5 * want.abs().max(1.0),
                "position {position} lane {i}: {} vs {want}",
                gated[i]
            );
        }
    }
    // The fixture has to exercise the gate: scales away from 1 and unequal.
    assert!(
        spread.1 < 0.95 && spread.1 - spread.0 > 0.05,
        "gate spread {spread:?}"
    );
}

#[test]
fn deltanet_head_gate_follows_the_layer_activation() {
    let n = 16;
    let head: Vec<f32> = (0..n).map(|i| (i as f32 - 7.5) * 0.3).collect();
    let z: Vec<f32> = (0..n).map(|i| (i as f32) * 0.4 - 3.0).collect();
    let norm: Vec<f32> = (0..n).map(|i| 0.5 + 0.05 * i as f32).collect();
    let mut normed = vec![0.0f32; n];
    rms_norm(&mut normed, &head, &norm, 1e-6);

    let gated = |gate| {
        let mut out = head.clone();
        let mut tmp = vec![0.0f32; n];
        norm_and_gate_head(&mut out, &mut tmp, &z, &norm, 1e-6, gate);
        out
    };
    let silu_out = gated(GateActivation::Silu);
    let sigmoid_out = gated(GateActivation::Sigmoid);
    for i in 0..n {
        assert_eq!(silu_out[i], normed[i] * silu(z[i]), "silu {i}");
        assert_eq!(
            sigmoid_out[i],
            normed[i] * mantle_ops::exact_sigmoid(z[i]),
            "sigmoid {i}"
        );
    }
    let gap = silu_out
        .iter()
        .zip(&sigmoid_out)
        .map(|(a, b)| (a - b).abs())
        .fold(0.0f32, f32::max);
    assert!(gap > 1e-2, "the two gates only {gap} apart");
}

fn assert_stacked_quant_expert_matches_own_matrix(
    shapes: &[(usize, usize)],
    encode: impl Fn(&[f32], usize, usize) -> (DType, Vec<u8>),
) {
    let experts = 4;
    for &(rows, cols) in shapes {
        let values: Vec<f32> = scrambled_f32(experts * rows, cols)
            .as_chunks::<4>()
            .0
            .iter()
            .map(|b| f32::from_le_bytes(*b))
            .collect();
        let (dtype, stack) = encode(&values, experts * rows, cols);
        let stacked = StackedMat::Quant(
            Mat::from_owned_raw(experts * rows, cols, dtype, stack).expect("stack"),
        );
        let x: Vec<f32> = (0..cols)
            .map(|i| ((i * 7 % 13) as f32 - 6.0) * 0.1)
            .collect();
        let blocks = cols / 32;
        let mut q16 = vec![0i16; blocks * 32];
        let mut scales = vec![0.0f32; blocks];
        let mut outputs = Vec::new();
        for expert in 0..experts {
            let own = &values[expert * rows * cols..(expert + 1) * rows * cols];
            let (own_dtype, payload) = encode(own, rows, cols);
            let alone = Weight::QuantRaw {
                name: "expert".to_string(),
                mat: Mat::from_owned_raw(rows, cols, own_dtype, payload).expect("expert"),
            };
            let mut want = vec![0.0f32; rows];
            matvec(&mut want, &alone, &x, &mut q16, &mut scales).expect("alone");
            let mut got = vec![0.0f32; rows];
            stacked_matvec(
                &mut got,
                &stacked,
                expert,
                &x,
                "stack",
                &mut q16,
                &mut scales,
            )
            .expect("stacked");
            assert_eq!(got, want, "expert {expert} of [{experts},{rows},{cols}]");
            outputs.push(got);
        }
        // A slice off by one expert reads different rows.
        assert!(
            outputs
                .windows(2)
                .all(|pair| max_abs_diff(&pair[0], &pair[1]) > 1e-2)
        );
        let mut past = vec![0.0f32; rows];
        assert!(
            stacked_matvec(
                &mut past,
                &stacked,
                experts,
                &x,
                "stack",
                &mut q16,
                &mut scales
            )
            .is_err()
        );
    }
}

/// One expert of a stacked nq4 payload decodes to exactly what a rank-2 nq4
/// matrix of that expert alone gives, for both stack shapes the routed
/// block reads: gate/up `[E, 2I, H]` and down `[E, H, I]`.
#[test]
fn stacked_nq4_expert_matches_its_own_matrix() {
    assert_stacked_quant_expert_matches_own_matrix(&[(48, 64), (64, 96)], |vals, rows, cols| {
        mcf::encode_nq_tensor(vals, rows, cols, 32).expect("encode nq4")
    });
}

/// One expert of a stacked `tq-64` or `tq-128` payload decodes bit-for-bit to
/// its rank-2 matrix, including partial 256-element super-blocks (`cols` 384
/// and 192).
#[test]
fn stacked_tq_expert_matches_its_own_matrix() {
    for group in [64u32, 128] {
        assert_stacked_quant_expert_matches_own_matrix(
            &[(48, 384), (64, 192)],
            |vals, rows, cols| mcf::encode_tq_tensor(vals, rows, cols, group).expect("encode tq"),
        );
    }
}

#[test]
fn moe_block_seq_matches_the_token_path_for_separate_experts() {
    use crate::runtime::{MoEExpert, MoEExperts, MoEShared};

    let hidden = 64usize;
    let moe = 32usize;
    let seq = 20usize;

    let bf16_weight = |name: &str, rows: usize, cols: usize, seed: usize| {
        let mut raw = Vec::with_capacity(rows * cols * 2);
        for i in 0..rows * cols {
            let v = (((i * (seed + 5) + seed * 11) % 97) as f32 - 48.0) * 0.025;
            let bits = ((v.to_bits().wrapping_add(0x7FFF)) >> 16) as u16;
            raw.extend_from_slice(&bits.to_le_bytes());
        }
        Weight::Dense {
            name: name.to_string(),
            mat: Mat::from_owned_raw(rows, cols, DType::BF16, raw).expect("bf16"),
        }
    };
    let nq4_weight = |name: &str, rows: usize, cols: usize, seed: usize| {
        let vals: Vec<f32> = (0..rows * cols)
            .map(|i| (((i * (seed + 3) + seed * 7) % 97) as f32 / 48.0 - 1.0) * 0.35)
            .collect();
        let (dt, payload) = mcf::encode_nq_tensor(&vals, rows, cols, 32).expect("encode nq4");
        Weight::QuantRaw {
            name: name.to_string(),
            mat: Mat::from_owned_raw(rows, cols, dt, payload).expect("nq4 mat"),
        }
    };

    let mut x_seq = vec![0.0f32; seq * hidden];
    for pos in 0..seq {
        let seed = pos % 3;
        for col in 0..hidden {
            x_seq[pos * hidden + col] = (((seed * 13 + col * 5) % 41) as f32 * 0.04 - 0.8).sin();
        }
    }

    // Exercise both n<=16 (experts=4) and n>16 (experts=2, top_k=2 so every
    // expert sees all 20 tokens and takes `gemm_wt_serial`), for BF16 and NQ4.
    for (quant, experts, top_k, tol) in [
        (false, 4, 2, 1e-4f32),
        (false, 2, 2, 1e-4),
        (true, 4, 2, 5e-3),
    ] {
        let make_w = |name: &str, rows: usize, cols: usize, seed: usize| {
            if quant {
                nq4_weight(name, rows, cols, seed)
            } else {
                bf16_weight(name, rows, cols, seed)
            }
        };
        let expert_list = (0..experts)
            .map(|e| MoEExpert {
                up: make_w(&format!("up_{e}"), moe, hidden, 10 + e * 3),
                gate: make_w(&format!("gate_{e}"), moe, hidden, 11 + e * 3),
                down: make_w(&format!("down_{e}"), hidden, moe, 12 + e * 3),
            })
            .collect();
        let block = MoELayer {
            router: bf16_weight("router", experts, hidden, 3),
            expert_bias: LoadedVec {
                name: "bias".to_string(),
                dtype: DType::F32,
                values: vec![0.0f32; experts],
            },
            shared: Some(MoEShared {
                up: make_w("shared_up", moe, hidden, 51),
                gate: make_w("shared_gate", moe, hidden, 52),
                down: make_w("shared_down", hidden, moe, 53),
                intermediate: moe,
                output_gate: Some(bf16_weight("shared_out_gate", 1, hidden, 54)),
            }),
            experts: MoEExperts::Separate(expert_list),
            activation: MoEActivation::Silu,
            router_score: mantle_ops::routing::RouterScore::Softmax,
            top_k,
            route_scale: 1.0,
            norm_eps: 0.0,
        };
        let (want, ..) = run_moe_seq(&block, &x_seq, seq, experts, top_k, hidden);
        let mut got = vec![0.0f32; seq * hidden];
        moe_block_seq(&block, hidden, &x_seq, &mut got).expect("grouped separate moe");
        let magnitude = want.iter().fold(1e-30f32, |acc, v| acc.max(v.abs()));
        let rel = max_abs_diff(&got, &want) / magnitude;
        let wrong_row = max_abs_diff(&got[..hidden], &want[hidden..2 * hidden]) / magnitude;
        println!("grouped separate (quant={quant} E={experts}): rel {rel:e}, wrong {wrong_row:e}");
        assert!(rel < tol, "separate MoE rel {rel:e} >= {tol:e}");
        assert!(wrong_row > 10.0 * rel.max(1e-6));
    }
}

#[test]
fn stacked_capture_hooks_record_routed_and_off_route_without_moving_logits() {
    use crate::runtime::{MoEExperts, StackedRows};
    use crate::taps::{StackedMomentMode, StackedTapSpec};

    let hidden = 32usize;
    let moe = 8usize;
    let experts = 6usize;
    let top_k = 2usize;
    let seq = 3usize;
    let x = stacked_input(seq, hidden);
    let build = || {
        let mut block = dense_stacked_block(StackedRows::Interleaved, None);
        if let MoEExperts::Stacked(stacked) = &mut block.experts {
            stacked.gate_up_name = "gate_up".to_string();
            stacked.down_name = "down".to_string();
        }
        block
    };
    let block = build();
    let (want, ..) = run_moe_seq(&block, &x, seq, experts, top_k, hidden);

    let gate_spec = StackedTapSpec {
        name: "gate_up".to_string(),
        experts,
        cols: hidden,
        rows_per_expert: 1,
        moment_mode: StackedMomentMode::PooledHessian,
    };
    let down_spec = StackedTapSpec {
        name: "down".to_string(),
        experts,
        cols: moe,
        rows_per_expert: 1,
        moment_mode: StackedMomentMode::PerExpertHessian,
    };
    let session = crate::taps::begin_with_stacked(&[], &[gate_spec.clone(), down_spec], 2, false);
    let (got, ..) = run_moe_seq(&block, &x, seq, experts, top_k, hidden);
    let captured = session.finish();
    assert_eq!(got, want, "stacked capture changed the block output");
    let gate = captured.stacked("gate_up").expect("gate capture");
    let down = captured.stacked("down").expect("down capture");
    assert_eq!((gate.experts, gate.cols), (experts, hidden));
    assert_eq!((down.experts, down.cols), (experts, moe));
    let routed_calls: u64 = (0..experts).map(|expert| gate.routed_calls(expert)).sum();
    assert_eq!(routed_calls, (seq * top_k) as u64);
    let passed_over = (0..experts)
        .filter(|&expert| gate.routed_calls(expert) == 0)
        .collect::<Vec<_>>();
    assert!(
        !passed_over.is_empty(),
        "the fixture routes only 2 of 6 experts"
    );
    for expert in &passed_over {
        assert!(
            !gate.off_route_rows(*expert).is_empty(),
            "expert {expert} was neither routed nor captured off-route"
        );
    }
    assert!(gate.pooled_h.is_some(), "pooled Hessian was not captured");
    let routed_expert = (0..experts)
        .find(|&expert| down.routed_calls(expert) > 0)
        .expect("a routed expert");
    assert!(
        down.per_expert_moment(routed_expert).is_some(),
        "routed expert Hessian was not captured"
    );

    let gate_only = crate::taps::begin_with_stacked(&[], &[gate_spec], 2, false);
    let (again, ..) = run_moe_seq(&block, &x, seq, experts, top_k, hidden);
    let captured_gate_only = gate_only.finish();
    assert_eq!(again, want);
    assert!(captured_gate_only.stacked("gate_up").is_some());
    assert!(
        captured_gate_only.stacked("down").is_none(),
        "untracked down capture should skip the down matvec"
    );
}

#[test]
fn moe_block_seq_matches_the_token_path_for_dense_stacked_experts() {
    use crate::runtime::{MoEExperts, StackedRows};

    let hidden = 32usize;
    let moe = 16usize;
    let seq = 20usize;
    let bf16_mat = |rows: usize, cols: usize, seed: usize| {
        let mut raw = Vec::with_capacity(rows * cols * 2);
        for i in 0..rows * cols {
            let v = (((i * (seed + 7) + seed * 5) % 89) as f32 - 44.0) * 0.025;
            let bits = ((v.to_bits().wrapping_add(0x7FFF)) >> 16) as u16;
            raw.extend_from_slice(&bits.to_le_bytes());
        }
        Mat::from_owned_raw(rows, cols, DType::BF16, raw).expect("bf16 mat")
    };
    let x_seq = stacked_input(seq, hidden);

    for (rows_order, experts, top_k) in [
        (StackedRows::Interleaved, 4, 2),
        (StackedRows::Halves, 2, 2),
    ] {
        let block = MoELayer {
            router: Weight::Dense {
                name: "router".to_string(),
                mat: bf16_mat(experts, hidden, 3),
            },
            expert_bias: LoadedVec {
                name: "bias".to_string(),
                dtype: DType::F32,
                values: vec![0.0f32; experts],
            },
            shared: None,
            experts: MoEExperts::Stacked(Box::new(crate::runtime::StackedExperts {
                gate_up: StackedMat::Dense(bf16_mat(experts * 2 * moe, hidden, 17)),
                down: StackedMat::Dense(bf16_mat(experts * hidden, moe, 29)),
                experts,
                intermediate: moe,
                rows: rows_order,
                gate_up_name: String::new(),
                down_name: String::new(),
            })),
            activation: MoEActivation::Silu,
            router_score: mantle_ops::routing::RouterScore::Softmax,
            top_k,
            route_scale: 1.0,
            norm_eps: 0.0,
        };
        let (want, ..) = run_moe_seq(&block, &x_seq, seq, experts, top_k, hidden);
        let mut got = vec![0.0f32; seq * hidden];
        moe_block_seq(&block, hidden, &x_seq, &mut got).expect("grouped dense stacked");
        let magnitude = want.iter().fold(1e-30f32, |acc, v| acc.max(v.abs()));
        let rel = max_abs_diff(&got, &want) / magnitude;
        let wrong_row = max_abs_diff(&got[..hidden], &want[hidden..2 * hidden]) / magnitude;
        println!(
            "grouped dense stacked ({rows_order:?} E={experts}): rel {rel:e}, wrong {wrong_row:e}"
        );
        assert!(rel < 1e-4, "dense stacked rel {rel:e} >= 1e-4");
        assert!(wrong_row > 10.0 * rel.max(1e-6));
    }
}

#[test]
fn moe_block_seq_matches_the_token_path_for_native_experts_large_groups() {
    // 20 tokens across 2 experts with top_k=2 ensures every active expert
    // sees n_tok=20 (covering T=4, 2, and remainder=1 tiles for NVFP4 & MXFP8).
    let experts = 2usize;
    let top_k = 2usize;
    let hidden = 64usize;
    let moe = 32usize;
    let seq = 20usize;

    // Mix prime strides with row quotient so rows vary rather than repeating a
    // 16-byte period that cancels outputs to ~1e-5.
    let gu_codes: Vec<u8> = (0..experts * 2 * moe * hidden / 2)
        .map(|i| {
            let hi = ((i * 7 + (i / 17) * 5 + 1) & 0x0F) as u8;
            let lo = ((i * 11 + (i / 13) * 3 + 2) & 0x0F) as u8;
            (hi << 4) | lo
        })
        .collect();
    let gu_scales: Vec<u8> = (0..experts * 2 * moe * hidden / 16)
        .map(|i| if i % 3 == 0 { 0x38 } else { 0x34 })
        .collect();
    let gu_factors = vec![1.0f32, 0.85];
    let gu_nvfp4 = mcf::encode_native_experts(
        ExpertFormat::NvFp4,
        &[experts as u64, (2 * moe) as u64, hidden as u64],
        &gu_codes,
        &gu_scales,
        Some(&gu_factors),
    )
    .expect("nvfp4 gu");

    let gu_mxfp8_codes: Vec<u8> = (0..experts * 2 * moe * hidden)
        .map(|i| [0x38, 0x40, 0xb8, 0x30, 0x3c][(i + i / 31) % 5])
        .collect();
    let gu_mxfp8_scales: Vec<u8> = (0..experts * 2 * moe * hidden / 32)
        .map(|i| 125 + (i % 5) as u8)
        .collect();
    let gu_mxfp8 = mcf::encode_native_experts(
        ExpertFormat::MxFp8,
        &[experts as u64, (2 * moe) as u64, hidden as u64],
        &gu_mxfp8_codes,
        &gu_mxfp8_scales,
        None,
    )
    .expect("mxfp8 gu");

    let dn_codes: Vec<u8> = (0..experts * hidden * moe / 2)
        .map(|i| {
            let hi = ((i * 13 + (i / 19) * 7 + 3) & 0x0F) as u8;
            let lo = ((i * 5 + (i / 11) * 9 + 1) & 0x0F) as u8;
            (hi << 4) | lo
        })
        .collect();
    let dn_scales: Vec<u8> = (0..experts * hidden * moe / 16)
        .map(|i| if i % 2 == 0 { 0x38 } else { 0x30 })
        .collect();
    let dn_nvfp4 = mcf::encode_native_experts(
        ExpertFormat::NvFp4,
        &[experts as u64, hidden as u64, moe as u64],
        &dn_codes,
        &dn_scales,
        Some(&[0.75, 0.9]),
    )
    .expect("nvfp4 dn");

    let dn_mxfp8_codes: Vec<u8> = (0..experts * hidden * moe)
        .map(|i| [0x38, 0xb0, 0x42, 0x34, 0xbc][(i + i / 29) % 5])
        .collect();
    let dn_mxfp8_scales: Vec<u8> = (0..experts * hidden * moe / 32)
        .map(|i| 124 + (i % 6) as u8)
        .collect();
    let dn_mxfp8 = mcf::encode_native_experts(
        ExpertFormat::MxFp8,
        &[experts as u64, hidden as u64, moe as u64],
        &dn_mxfp8_codes,
        &dn_mxfp8_scales,
        None,
    )
    .expect("mxfp8 dn");

    let mut x_seq = vec![0.0f32; seq * hidden];
    for pos in 0..seq {
        for col in 0..hidden {
            x_seq[pos * hidden + col] = (((pos * 7 + col * 5) % 29) as f32 * 0.04 - 0.5).sin();
        }
    }

    // Exercise seq=20 (4*4+4) and seq=19 (4*4+2+1) so every tile remainder runs.
    for &(label, gu_dt, gu_pl, dn_dt, dn_pl, sub_seq) in &[
        (
            "nvfp4-seq20",
            DType::NVFP4,
            &gu_nvfp4,
            DType::NVFP4,
            &dn_nvfp4,
            20usize,
        ),
        (
            "nvfp4-seq19",
            DType::NVFP4,
            &gu_nvfp4,
            DType::NVFP4,
            &dn_nvfp4,
            19usize,
        ),
        (
            "mxfp8-seq20",
            DType::MXFP8,
            &gu_mxfp8,
            DType::MXFP8,
            &dn_mxfp8,
            20usize,
        ),
        (
            "mxfp8-seq19",
            DType::MXFP8,
            &gu_mxfp8,
            DType::MXFP8,
            &dn_mxfp8,
            19usize,
        ),
    ] {
        let block = MoELayer {
            router: Weight::Dense {
                name: "router".to_string(),
                mat: Mat::from_owned(experts, hidden, DType::F32, synthetic_f32(experts, hidden))
                    .expect("router"),
            },
            expert_bias: LoadedVec {
                name: "bias".to_string(),
                dtype: DType::F32,
                values: vec![0.0; experts],
            },
            shared: None,
            experts: MoEExperts::Stacked(Box::new(crate::runtime::StackedExperts {
                gate_up: StackedMat::Native(
                    NativeExpertMat::from_owned(gu_dt, [experts, 2 * moe, hidden], gu_pl.clone())
                        .expect("gu"),
                ),
                down: StackedMat::Native(
                    NativeExpertMat::from_owned(dn_dt, [experts, hidden, moe], dn_pl.clone())
                        .expect("dn"),
                ),
                experts,
                intermediate: moe,
                rows: crate::runtime::StackedRows::Interleaved,
                gate_up_name: String::new(),
                down_name: String::new(),
            })),
            activation: MoEActivation::Silu,
            router_score: mantle_ops::routing::RouterScore::FastSigmoid,
            top_k,
            route_scale: 1.0,
            norm_eps: 0.0,
        };
        let x_sub = &x_seq[..sub_seq * hidden];
        let (want, ..) = run_moe_seq(&block, x_sub, sub_seq, experts, top_k, hidden);
        let mut got = vec![0.0f32; sub_seq * hidden];
        moe_block_seq(&block, hidden, x_sub, &mut got).expect("native grouped");
        let magnitude = want.iter().fold(1e-30f32, |acc, v| acc.max(v.abs()));
        let rel = max_abs_diff(&got, &want) / magnitude;
        let wrong_row = max_abs_diff(&got[..hidden], &want[hidden..2 * hidden]) / magnitude;
        println!("grouped native {label}: rel {rel:e}, wrong {wrong_row:e}");
        assert!(rel <= 1e-5, "{label} rel {rel:e} > 1e-5");
        assert!(wrong_row > 100.0 * rel.max(1e-7));
    }
}

fn max_abs_diff(a: &[f32], b: &[f32]) -> f32 {
    a.iter()
        .zip(b)
        .map(|(x, y)| (x - y).abs())
        .fold(0.0, f32::max)
}

#[allow(clippy::too_many_arguments)]
fn run_stacked_quant_serial(
    out: &mut [f32],
    gate_up: &StackedMat,
    down: &StackedMat,
    active: &[(usize, f32)],
    x: &[f32],
    width: usize,
    hidden: usize,
    rows: crate::runtime::StackedRows,
    activation: MoEActivation,
    quant_q16: &mut [i16],
    quant_scales: &mut [f32],
) {
    let mut gu_buf = vec![0.0f32; 2 * width];
    let mut act_buf = vec![0.0f32; width];
    let mut expert_out = vec![0.0f32; hidden];
    for &(expert_id, weight) in active {
        if weight == 0.0 {
            continue;
        }
        stacked_matvec(
            &mut gu_buf,
            gate_up,
            expert_id,
            x,
            "moe gate/up",
            quant_q16,
            quant_scales,
        )
        .expect("serial gate_up");
        for (unit, dst) in act_buf.iter_mut().enumerate() {
            let (g, u) = rows.gate_up_index(unit, width);
            *dst = activated(gu_buf[g], gu_buf[u], activation);
        }
        stacked_matvec(
            &mut expert_out,
            down,
            expert_id,
            &act_buf,
            "moe down",
            quant_q16,
            quant_scales,
        )
        .expect("serial down");
        for (value, &ev) in out.iter_mut().zip(&expert_out) {
            *value += weight * ev;
        }
    }
}

fn make_stacked_quant_mats(
    experts: usize,
    hidden: usize,
    width: usize,
    encode: impl Fn(&[f32], usize, usize) -> (DType, Vec<u8>),
) -> (Mat, Mat) {
    let gu_vals: Vec<f32> = (0..experts * 2 * width * hidden)
        .map(|i| (((i * 29 + 11) % 199) as f32 / 99.0 - 1.0) * 0.35)
        .collect();
    let dn_vals: Vec<f32> = (0..experts * hidden * width)
        .map(|i| (((i * 31 + 17) % 193) as f32 / 96.0 - 1.0) * 0.35)
        .collect();
    let (gu_dtype, gu_raw) = encode(&gu_vals, experts * 2 * width, hidden);
    let (dn_dtype, dn_raw) = encode(&dn_vals, experts * hidden, width);
    let gu = Mat::from_owned_raw(experts * 2 * width, hidden, gu_dtype, gu_raw)
        .expect("stacked quant gu");
    let dn =
        Mat::from_owned_raw(experts * hidden, width, dn_dtype, dn_raw).expect("stacked quant dn");
    (gu, dn)
}

#[test]
fn moe_stacked_quant_batch_matches_serial_per_expert_loop() {
    type QuantEncoder = fn(&[f32], usize, usize) -> (DType, Vec<u8>);
    struct Case {
        label: &'static str,
        experts: usize,
        hidden: usize,
        width: usize,
        rows_order: crate::runtime::StackedRows,
        activation: MoEActivation,
        active: &'static [(usize, f32)],
        encode: QuantEncoder,
    }
    let cases = [
        Case {
            label: "nq4-32-k2-halves-silu",
            experts: 4,
            hidden: 128,
            width: 64,
            rows_order: crate::runtime::StackedRows::Halves,
            activation: MoEActivation::Silu,
            active: &[(2, 0.73), (0, 0.27)],
            encode: |v, r, c| mcf::encode_nq_tensor(v, r, c, 32).expect("encode nq4-32"),
        },
        Case {
            label: "nq4-64-k8-interleaved-silu-parallel",
            experts: 10,
            hidden: 512,
            width: 256,
            rows_order: crate::runtime::StackedRows::Interleaved,
            activation: MoEActivation::Silu,
            active: &[
                (7, 0.31),
                (2, 0.19),
                (9, 0.14),
                (0, 0.11),
                (4, 0.09),
                (6, 0.07),
                (1, 0.05),
                (3, 0.04),
            ],
            encode: |v, r, c| mcf::encode_nq_tensor(v, r, c, 64).expect("encode nq4-64"),
        },
        Case {
            label: "nq4-128-k2-interleaved-softcapped",
            experts: 4,
            hidden: 256,
            width: 128,
            rows_order: crate::runtime::StackedRows::Interleaved,
            activation: MoEActivation::SoftcappedSwiglu {
                gate_cap: 7.0,
                up_cap: 7.0,
            },
            active: &[(3, 0.61), (1, 0.39)],
            encode: |v, r, c| mcf::encode_nq_tensor(v, r, c, 128).expect("encode nq4-128"),
        },
        Case {
            label: "tq-64-k8-halves-silu-parallel",
            experts: 10,
            hidden: 384,
            width: 192,
            rows_order: crate::runtime::StackedRows::Halves,
            activation: MoEActivation::Silu,
            active: &[
                (5, 0.28),
                (8, 0.21),
                (1, 0.15),
                (9, 0.12),
                (3, 0.09),
                (0, 0.07),
                (6, 0.05),
                (2, 0.03),
            ],
            encode: |v, r, c| mcf::encode_tq_tensor(v, r, c, 64).expect("encode tq-64"),
        },
        Case {
            label: "tq-64-k2-interleaved-silu",
            experts: 4,
            hidden: 192,
            width: 128,
            rows_order: crate::runtime::StackedRows::Interleaved,
            activation: MoEActivation::Silu,
            active: &[(1, 0.82), (3, 0.18)],
            encode: |v, r, c| mcf::encode_tq_tensor(v, r, c, 64).expect("encode tq-64"),
        },
    ];

    for Case {
        label,
        experts,
        hidden,
        width,
        rows_order,
        activation,
        active,
        encode,
    } in cases
    {
        let (gu_mat, dn_mat) = make_stacked_quant_mats(experts, hidden, width, encode);
        let x: Vec<f32> = (0..hidden)
            .map(|i| ((i * 13 + 5) as f32 * 0.03 - 1.1).sin())
            .collect();
        // Seed both outputs with a non-zero shared-expert baseline to verify
        // accumulation order and bit preservation.
        let base_out: Vec<f32> = (0..hidden)
            .map(|i| ((i * 7 + 3) as f32 * 0.02).cos() * 0.1)
            .collect();

        let scratch_blocks = hidden.max(width).div_ceil(32);
        let mut q16 = vec![0i16; scratch_blocks * 32];
        let mut scales = vec![0.0f32; scratch_blocks];

        let mut got = base_out.clone();
        moe_stacked_quant_batch(
            &mut got,
            &gu_mat,
            &dn_mat,
            active,
            &x,
            width,
            hidden,
            rows_order,
            activation,
            &mut q16,
            &mut scales,
        )
        .expect("moe_stacked_quant_batch");

        let mut want = base_out.clone();
        let gu_stacked = StackedMat::Quant(gu_mat);
        let dn_stacked = StackedMat::Quant(dn_mat);
        run_stacked_quant_serial(
            &mut want,
            &gu_stacked,
            &dn_stacked,
            active,
            &x,
            width,
            hidden,
            rows_order,
            activation,
            &mut q16,
            &mut scales,
        );

        let mut wrong = base_out;
        let wrong_active = [(active[0].0, active[0].1 * 2.0)];
        run_stacked_quant_serial(
            &mut wrong,
            &gu_stacked,
            &dn_stacked,
            &wrong_active,
            &x,
            width,
            hidden,
            rows_order,
            activation,
            &mut q16,
            &mut scales,
        );

        let residual = max_abs_diff(&got, &want);
        let wrong_err = max_abs_diff(&got, &wrong);
        println!("moe_stacked_quant_batch {label}: max_abs_diff={residual:e}, wrong={wrong_err:e}");
        assert!(
            wrong_err > 1e-3,
            "{label}: discrimination error too small ({wrong_err:e})"
        );
        for (i, (a, b)) in got.iter().zip(&want).enumerate() {
            assert_eq!(
                a.to_bits(),
                b.to_bits(),
                "{label} col {i}: batched {a} != serial {b}"
            );
        }
    }
}

#[test]
fn moe_stacked_quant_batch_handles_zero_weights_and_full_moe_block() {
    let experts = 8usize;
    let hidden = 256usize;
    let width = 128usize;
    let (gu_mat, dn_mat) = make_stacked_quant_mats(experts, hidden, width, |v, r, c| {
        mcf::encode_nq_tensor(v, r, c, 32).expect("encode nq4-32")
    });
    let x: Vec<f32> = (0..hidden)
        .map(|i| ((i * 19 + 1) as f32 * 0.05 - 0.7).sin())
        .collect();
    let scratch_blocks = hidden.max(width).div_ceil(32);
    let mut q16 = vec![0i16; scratch_blocks * 32];
    let mut scales = vec![0.0f32; scratch_blocks];

    // Direct call including a zero-weight entry matches serial loop bit-for-bit.
    let active_with_zero = [(1, 0.45f32), (4, 0.0f32), (6, 0.55f32)];
    let mut got = vec![0.0f32; hidden];
    moe_stacked_quant_batch(
        &mut got,
        &gu_mat,
        &dn_mat,
        &active_with_zero,
        &x,
        width,
        hidden,
        crate::runtime::StackedRows::Halves,
        MoEActivation::Silu,
        &mut q16,
        &mut scales,
    )
    .expect("batch with zero weight");

    let gu_stacked = StackedMat::Quant(gu_mat);
    let dn_stacked = StackedMat::Quant(dn_mat);
    let mut want = vec![0.0f32; hidden];
    run_stacked_quant_serial(
        &mut want,
        &gu_stacked,
        &dn_stacked,
        &active_with_zero,
        &x,
        width,
        hidden,
        crate::runtime::StackedRows::Halves,
        MoEActivation::Silu,
        &mut q16,
        &mut scales,
    );
    for (i, (a, b)) in got.iter().zip(&want).enumerate() {
        assert_eq!(a.to_bits(), b.to_bits(), "zero-weight col {i}: {a} != {b}");
    }

    // End-to-end `moe_block` with `top_k = 4` (including `route_scale = 0.0`
    // zero-weight fallback and normal `route_scale = 1.0` batched path).
    for (label, top_k, route_scale) in [
        ("top_k=4-normal", 4usize, 1.0f32),
        ("top_k=4-zero-weights", 4usize, 0.0f32),
        ("top_k=1-single-expert", 1usize, 1.0f32),
    ] {
        let (gu_m, dn_m) = make_stacked_quant_mats(experts, hidden, width, |v, r, c| {
            mcf::encode_nq_tensor(v, r, c, 64).expect("encode nq4-64")
        });
        let block = MoELayer {
            router: Weight::Dense {
                name: "router".to_string(),
                mat: Mat::from_owned(experts, hidden, DType::F32, synthetic_f32(experts, hidden))
                    .expect("router"),
            },
            expert_bias: LoadedVec {
                name: "bias".to_string(),
                dtype: DType::F32,
                values: vec![0.0; experts],
            },
            shared: None,
            experts: MoEExperts::Stacked(Box::new(crate::runtime::StackedExperts {
                gate_up: StackedMat::Quant(gu_m),
                down: StackedMat::Quant(dn_m),
                experts,
                intermediate: width,
                rows: crate::runtime::StackedRows::Halves,
                gate_up_name: String::new(),
                down_name: String::new(),
            })),
            activation: MoEActivation::Silu,
            router_score: mantle_ops::routing::RouterScore::Softmax,
            top_k,
            route_scale,
            norm_eps: 0.0,
        };

        let mut logits = vec![0.0f32; experts];
        let mut indices = vec![0usize; top_k];
        let mut weights = vec![0.0f32; top_k];
        let mut out = vec![0.0f32; hidden];
        let mut gate_up_buf = vec![0.0f32; 2 * width];
        let mut act = vec![0.0f32; width];
        let mut expert_out = vec![0.0f32; hidden];
        let mut up = vec![0.0f32; width];
        let mut gate = vec![0.0f32; width];
        let mut scratch = MoeScratch {
            logits: &mut logits,
            indices: &mut indices,
            weights: &mut weights,
            out: &mut out,
            gate_up: &mut gate_up_buf,
            act: &mut act,
            expert_out: &mut expert_out,
            up: &mut up,
            gate: &mut gate,
        };
        moe_block(&block, hidden, &x, &mut q16, &mut scales, &mut scratch).expect("moe_block");

        let active: Vec<(usize, f32)> = scratch
            .indices
            .iter()
            .copied()
            .zip(scratch.weights.iter().copied())
            .collect();
        let MoEExperts::Stacked(stacked) = &block.experts else {
            unreachable!()
        };
        let mut serial_out = vec![0.0f32; hidden];
        run_stacked_quant_serial(
            &mut serial_out,
            &stacked.gate_up,
            &stacked.down,
            &active,
            &x,
            width,
            hidden,
            stacked.rows,
            block.activation,
            &mut q16,
            &mut scales,
        );
        for (i, (a, b)) in scratch.out.iter().zip(&serial_out).enumerate() {
            assert_eq!(
                a.to_bits(),
                b.to_bits(),
                "{label} col {i}: moe_block {a} != serial {b}"
            );
        }
    }
}

fn make_bf16_weight(name: &str, rows: usize, cols: usize, seed: usize) -> Weight {
    let mut raw = Vec::with_capacity(rows * cols * 2);
    for i in 0..rows * cols {
        let v = (((i * (seed + 5) + 11) % 197) as f32 / 98.0 - 1.0) * 0.4;
        let bits = ((v.to_bits().wrapping_add(0x7FFF)) >> 16) as u16;
        raw.extend_from_slice(&bits.to_le_bytes());
    }
    Weight::Dense {
        name: name.to_string(),
        mat: Mat::from_owned_raw(rows, cols, DType::BF16, raw).expect("bf16 mat"),
    }
}

fn make_q8_weight(name: &str, rows: usize, cols: usize, seed: usize) -> Weight {
    let vals: Vec<f32> = (0..rows * cols)
        .map(|i| (((i * (seed + 7) + 13) % 193) as f32 / 96.0 - 1.0) * 0.4)
        .collect();
    let payload = mcf::encode_q_tensor(&vals, rows, cols, 8).expect("encode q8");
    Weight::QuantRaw {
        name: name.to_string(),
        mat: Mat::from_owned_raw(rows, cols, DType::Q8, payload).expect("q8 mat"),
    }
}

#[test]
fn deltanet_grouped_projections_match_serial_mixed_and_uniform() {
    // The grouped quantized projections this compares are AVX2-only.
    if !cpu::features().avx2 {
        return;
    }
    let hidden = 512usize;
    let conv_dim = 512usize;
    let value_dim = 256usize;
    let value_heads = 32usize;
    let x: Vec<f32> = (0..hidden)
        .map(|i| ((i * 11 + 3) as f32 * 0.04 - 0.9).sin())
        .collect();
    let x_wrong: Vec<f32> = x.iter().map(|&v| -v).collect();
    let blocks = hidden / 32;
    let mut q16 = vec![0i16; hidden];
    let mut scales = vec![0.0f32; blocks];

    let mixed = (
        "mixed-q8-bf16",
        make_q8_weight("qkv", conv_dim, hidden, 1),
        make_bf16_weight("a", value_heads, hidden, 2),
        make_bf16_weight("b", value_heads, hidden, 3),
        make_q8_weight("z", value_dim, hidden, 4),
        false,
    );
    let uniform = (
        "uniform-bf16",
        make_bf16_weight("qkv", conv_dim, hidden, 5),
        make_bf16_weight("a", value_heads, hidden, 6),
        make_bf16_weight("b", value_heads, hidden, 7),
        make_bf16_weight("z", value_dim, hidden, 8),
        true,
    );

    for (label, qkv_w, a_w, b_w, z_w, expect_all_shared) in [mixed, uniform] {
        assert_eq!(
            weights_share_group_backend(&[&qkv_w, &a_w, &b_w, &z_w]).is_some(),
            expect_all_shared,
            "{label} 4-way backend check"
        );
        assert!(
            weights_share_group_backend(&[&qkv_w, &z_w]).is_some(),
            "{label} qkv+z backend check"
        );
        assert!(
            weights_share_group_backend(&[&a_w, &b_w]).is_some(),
            "{label} a+b backend check"
        );

        let mut g_qkv = vec![0.0f32; conv_dim];
        let mut g_a = vec![0.0f32; value_heads];
        let mut g_b = vec![0.0f32; value_heads];
        let mut g_z = vec![0.0f32; value_dim];
        project_deltanet_inputs(
            &mut g_qkv,
            &mut g_a,
            &mut g_b,
            &mut g_z,
            &qkv_w,
            &a_w,
            &b_w,
            &z_w,
            &x,
            &mut q16,
            &mut scales,
        )
        .expect("grouped deltanet projections");

        let mut s_qkv = vec![0.0f32; conv_dim];
        let mut s_a = vec![0.0f32; value_heads];
        let mut s_b = vec![0.0f32; value_heads];
        let mut s_z = vec![0.0f32; value_dim];
        matvec(&mut s_qkv, &qkv_w, &x, &mut q16, &mut scales).expect("serial qkv");
        matvec(&mut s_a, &a_w, &x, &mut q16, &mut scales).expect("serial a");
        matvec(&mut s_b, &b_w, &x, &mut q16, &mut scales).expect("serial b");
        matvec(&mut s_z, &z_w, &x, &mut q16, &mut scales).expect("serial z");

        let mut w_qkv = vec![0.0f32; conv_dim];
        matvec(&mut w_qkv, &qkv_w, &x_wrong, &mut q16, &mut scales).expect("wrong qkv");
        let wrong_err = max_abs_diff(&g_qkv, &w_qkv);
        let residual = max_abs_diff(&g_qkv, &s_qkv)
            .max(max_abs_diff(&g_a, &s_a))
            .max(max_abs_diff(&g_b, &s_b))
            .max(max_abs_diff(&g_z, &s_z));
        println!("deltanet {label}: residual={residual:e}, wrong={wrong_err:e}");
        assert!(
            wrong_err > 1e-2,
            "{label} discrimination failed: {wrong_err:e}"
        );

        for (tag, got, want) in [
            ("qkv", g_qkv.as_slice(), s_qkv.as_slice()),
            ("a", g_a.as_slice(), s_a.as_slice()),
            ("b", g_b.as_slice(), s_b.as_slice()),
            ("z", g_z.as_slice(), s_z.as_slice()),
        ] {
            for (i, (a, b)) in got.iter().zip(want).enumerate() {
                assert_eq!(a.to_bits(), b.to_bits(), "{label} {tag}[{i}]: {a} != {b}");
            }
        }
    }
}

#[test]
fn fused_q_gate_grouped_qkv_matches_separate_matvecs() {
    // The grouped quantized projections this compares are AVX2-only.
    if !cpu::features().avx2 {
        return;
    }
    let hidden = 512usize;
    let head_dim = 64usize;
    let q_dim = 256usize;
    let kv_stride = 128usize;
    let x: Vec<f32> = (0..hidden)
        .map(|i| ((i * 17 + 9) as f32 * 0.03 - 0.5).cos())
        .collect();
    let blocks = hidden / 32;
    let mut q16 = vec![0i16; hidden];
    let mut scales = vec![0.0f32; blocks];

    let cases = [
        (
            "bf16",
            make_bf16_weight("wq", 2 * q_dim, hidden, 1),
            make_bf16_weight("wk", kv_stride, hidden, 2),
            make_bf16_weight("wv", kv_stride, hidden, 3),
        ),
        (
            "q8",
            make_q8_weight("wq", 2 * q_dim, hidden, 4),
            make_q8_weight("wk", kv_stride, hidden, 5),
            make_q8_weight("wv", kv_stride, hidden, 6),
        ),
    ];

    for (label, wq, wk, wv) in cases {
        let mut g_gate = vec![0.0f32; 2 * q_dim];
        let mut g_q = vec![0.0f32; q_dim];
        let mut g_k = vec![0.0f32; kv_stride];
        let mut g_v = vec![0.0f32; kv_stride];
        matvec_group(
            [&mut g_gate[..], &mut g_k[..], &mut g_v[..]],
            [&wq, &wk, &wv],
            &x,
            &mut q16,
            &mut scales,
        )
        .expect("grouped fused qkv");
        split_fused_q_gate(&mut g_gate, 2 * q_dim, &mut g_q, head_dim).expect("split grouped");

        let mut s_gate = vec![0.0f32; 2 * q_dim];
        let mut s_q = vec![0.0f32; q_dim];
        let mut s_k = vec![0.0f32; kv_stride];
        let mut s_v = vec![0.0f32; kv_stride];
        matvec(&mut s_gate, &wq, &x, &mut q16, &mut scales).expect("serial wq");
        split_fused_q_gate(&mut s_gate, 2 * q_dim, &mut s_q, head_dim).expect("split serial");
        matvec(&mut s_k, &wk, &x, &mut q16, &mut scales).expect("serial wk");
        matvec(&mut s_v, &wv, &x, &mut q16, &mut scales).expect("serial wv");

        for (tag, got, want) in [
            ("q", g_q.as_slice(), s_q.as_slice()),
            ("gate", &g_gate[..q_dim], &s_gate[..q_dim]),
            ("k", g_k.as_slice(), s_k.as_slice()),
            ("v", g_v.as_slice(), s_v.as_slice()),
        ] {
            for (i, (a, b)) in got.iter().zip(want).enumerate() {
                assert_eq!(a.to_bits(), b.to_bits(), "{label} {tag}[{i}]: {a} != {b}");
            }
        }
    }
}

#[test]
fn gemma4_bf16_ffn_grouped_up_gate_matches_separate_matvecs() {
    let hidden = 512usize;
    let ffn_len = 512usize;
    let up_weight = make_bf16_weight("ffn_up", ffn_len, hidden, 11);
    let gate_weight = make_bf16_weight("ffn_gate", ffn_len, hidden, 12);
    let x: Vec<f32> = (0..hidden)
        .map(|i| ((i * 23 + 7) as f32 * 0.02 - 0.6).sin())
        .collect();
    let mut q16 = vec![0i16; hidden];
    let mut scales = vec![0.0f32; hidden / 32];

    let mut g_up = vec![0.0f32; ffn_len];
    let mut g_gate = vec![0.0f32; ffn_len];
    matvec_group(
        [&mut g_up[..], &mut g_gate[..]],
        [&up_weight, &gate_weight],
        &x,
        &mut q16,
        &mut scales,
    )
    .expect("grouped bf16 ffn");
    round_bf16_in_place(&mut g_up);
    round_bf16_in_place(&mut g_gate);

    let mut s_up = vec![0.0f32; ffn_len];
    let mut s_gate = vec![0.0f32; ffn_len];
    matvec(&mut s_up, &up_weight, &x, &mut q16, &mut scales).expect("serial up");
    matvec(&mut s_gate, &gate_weight, &x, &mut q16, &mut scales).expect("serial gate");
    round_bf16_in_place(&mut s_up);
    round_bf16_in_place(&mut s_gate);

    for i in 0..ffn_len {
        assert_eq!(g_up[i].to_bits(), s_up[i].to_bits(), "up[{i}]");
        assert_eq!(g_gate[i].to_bits(), s_gate[i].to_bits(), "gate[{i}]");
        let g_act = round_bf16(round_bf16(exact_gelu_tanh_f64(g_gate[i])) * g_up[i]);
        let s_act = round_bf16(round_bf16(exact_gelu_tanh_f64(s_gate[i])) * s_up[i]);
        assert_eq!(g_act.to_bits(), s_act.to_bits(), "act[{i}]");
    }
}

/// A token routed to several `Separate` experts whose matrices decode in place
/// matches running each expert's three matvecs on their own, on both the pooled
/// and the serial side of the work threshold.
#[test]
fn fused_separate_experts_match_the_per_expert_matvecs() {
    use crate::runtime::{MoEExpert, MoEExperts};

    for (hidden, width, experts, top_k) in [(512usize, 256usize, 12usize, 8usize), (64, 32, 4, 3)] {
        let weight = |name: &str, rows: usize, cols: usize, seed: usize| {
            let vals: Vec<f32> = (0..rows * cols)
                .map(|i| (((i * (seed + 3) + seed * 7) % 97) as f32 / 48.0 - 1.0) * 0.35)
                .collect();
            let (dt, payload) = mcf::encode_nq_tensor(&vals, rows, cols, 32).expect("nq4");
            Weight::QuantRaw {
                name: name.to_string(),
                mat: Mat::from_owned_raw(rows, cols, dt, payload).expect("nq4 mat"),
            }
        };
        let expert_list: Vec<MoEExpert> = (0..experts)
            .map(|e| MoEExpert {
                up: weight(&format!("up_{e}"), width, hidden, 10 + e * 3),
                gate: weight(&format!("gate_{e}"), width, hidden, 11 + e * 3),
                down: weight(&format!("down_{e}"), hidden, width, 12 + e * 3),
            })
            .collect();
        let x: Vec<f32> = (0..hidden)
            .map(|c| ((c * 5 % 41) as f32 * 0.04 - 0.8).sin())
            .collect();
        // Distinct experts out of order (5 is coprime to both expert counts),
        // with one zero weight the block skips.
        let indices: Vec<usize> = (0..top_k).map(|s| (s * 5 + 3) % experts).collect();
        let mut weights: Vec<f32> = (0..top_k).map(|s| 0.9 - 0.1 * s as f32).collect();
        weights[1] = 0.0;

        let reference = |weights: &[f32]| {
            let (mut up, mut gate, mut act) =
                (vec![0.0; width], vec![0.0; width], vec![0.0; width]);
            let mut expert_out = vec![0.0f32; hidden];
            let mut want = vec![0.0f32; hidden];
            let (mut q16, mut scales) = (vec![0i16; hidden], vec![0.0f32; hidden / 32]);
            for (&e, &w) in indices.iter().zip(weights) {
                if w == 0.0 {
                    continue;
                }
                let expert = &expert_list[e];
                matvec(&mut up, &expert.up, &x, &mut q16, &mut scales).expect("up");
                matvec(&mut gate, &expert.gate, &x, &mut q16, &mut scales).expect("gate");
                for i in 0..width {
                    act[i] = activated(gate[i], up[i], MoEActivation::Silu);
                }
                matvec(&mut expert_out, &expert.down, &act, &mut q16, &mut scales).expect("down");
                for (v, &o) in want.iter_mut().zip(&expert_out) {
                    *v += w * o;
                }
            }
            want
        };

        let block = MoELayer {
            router: weight("router", experts, hidden, 3),
            expert_bias: LoadedVec {
                name: "bias".to_string(),
                dtype: DType::F32,
                values: vec![0.0f32; experts],
            },
            shared: None,
            experts: MoEExperts::Separate(expert_list.clone()),
            activation: MoEActivation::Silu,
            router_score: mantle_ops::routing::RouterScore::Softmax,
            top_k,
            route_scale: 1.0,
            norm_eps: 0.0,
        };
        let (q16_len, scales_len) = moe_quant_scratch(&block).expect("quant scratch");
        let (mut q16, mut scales) = (vec![0i16; q16_len], vec![0.0f32; scales_len]);
        let (mut idx, mut wts) = (indices.clone(), weights.clone());
        let mut out = vec![0.0f32; hidden];
        let (mut gate_up, mut act) = (vec![0.0f32; 2 * width], vec![0.0f32; width]);
        let mut expert_out = vec![0.0f32; hidden];
        let (mut up, mut gate) = (vec![0.0f32; width], vec![0.0f32; width]);
        let mut scratch = MoeScratch {
            logits: &mut [],
            indices: &mut idx,
            weights: &mut wts,
            out: &mut out,
            gate_up: &mut gate_up,
            act: &mut act,
            expert_out: &mut expert_out,
            up: &mut up,
            gate: &mut gate,
        };
        moe_block_prerouted(&block, hidden, &x, &mut q16, &mut scales, &mut scratch)
            .expect("moe block");

        let want = reference(&weights);
        let magnitude = want.iter().fold(1e-30f32, |acc, v| acc.max(v.abs()));
        let rel = max_abs_diff(&out, &want) / magnitude;
        let mut swapped = weights.clone();
        swapped.swap(0, 2);
        let wrong = max_abs_diff(&out, &reference(&swapped)) / magnitude;
        println!("fused separate (hidden {hidden}): rel {rel:e}, other weighting {wrong:e}");
        assert!(rel < 1e-6, "rel {rel:e}");
        assert!(
            wrong > 1e-2,
            "the check can tell a wrong weighting: {wrong:e}"
        );
    }
}

/// Grouped routed experts against the per-token block at a 15B-class shape
/// (hidden 2048, width 512, 160 separate `nq4-32` experts, 16 per token),
/// over verify-block and prefill row counts. Prints effective weight bandwidth
/// and integer throughput so the grouped path can be held to the decode path.
/// `cargo test --release -p mantle-engine --lib bench_separate_moe_rows -- --ignored --nocapture`.
#[test]
#[ignore = "timing benchmark"]
fn bench_separate_moe_rows() {
    use crate::runtime::{MoEExpert, MoEExperts};

    let (hidden, width, experts, top_k) = (2048usize, 512usize, 160usize, 16usize);
    let encode = |rows: usize, cols: usize, seed: usize| {
        let vals: Vec<f32> = (0..rows * cols)
            .map(|i| (((i * (seed + 3) + seed * 7) % 97) as f32 / 48.0 - 1.0) * 0.05)
            .collect();
        mcf::encode_nq_tensor(&vals, rows, cols, 32).expect("nq4")
    };
    let (dt, up) = encode(width, hidden, 1);
    let (_, gate) = encode(width, hidden, 2);
    let (_, down) = encode(hidden, width, 3);
    let weight = |name: String, rows: usize, cols: usize, payload: &[u8]| Weight::QuantRaw {
        name,
        mat: Mat::from_owned_raw(rows, cols, dt, payload.to_vec()).expect("mat"),
    };
    let expert_list: Vec<MoEExpert> = (0..experts)
        .map(|e| MoEExpert {
            up: weight(format!("up_{e}"), width, hidden, &up),
            gate: weight(format!("gate_{e}"), width, hidden, &gate),
            down: weight(format!("down_{e}"), hidden, width, &down),
        })
        .collect();
    let expert_bytes = up.len() + gate.len() + down.len();
    let block = MoELayer {
        router: Weight::Dense {
            name: "router".to_string(),
            mat: Mat::from_owned(experts, hidden, DType::F32, synthetic_f32(experts, hidden))
                .expect("router"),
        },
        expert_bias: LoadedVec {
            name: "bias".to_string(),
            dtype: DType::F32,
            values: vec![0.0f32; experts],
        },
        shared: None,
        experts: MoEExperts::Separate(expert_list),
        activation: MoEActivation::Silu,
        router_score: mantle_ops::routing::RouterScore::Softmax,
        top_k,
        route_scale: 1.0,
        norm_eps: 0.0,
    };
    for seq in [1usize, 4, 9, 64, 512] {
        let x_seq: Vec<f32> = (0..seq * hidden)
            .map(|i| ((i * 7919 % 4093) as f32 * 0.0013 - 2.6).sin())
            .collect();
        let mut grouped = vec![0.0f32; seq * hidden];
        let (_, _, indices, _) = run_moe_seq(&block, &x_seq, seq, experts, top_k, hidden);
        let mut distinct = indices.clone();
        distinct.sort_unstable();
        distinct.dedup();
        let (mut best_token, mut best_grouped) = (f64::MAX, f64::MAX);
        for _ in 0..3 {
            let start = std::time::Instant::now();
            run_moe_seq(&block, &x_seq, seq, experts, top_k, hidden);
            best_token = best_token.min(start.elapsed().as_secs_f64());
            let start = std::time::Instant::now();
            moe_block_seq(&block, hidden, &x_seq, &mut grouped).expect("grouped block");
            best_grouped = best_grouped.min(start.elapsed().as_secs_f64());
        }
        let bytes = (distinct.len() * expert_bytes) as f64;
        let macs = (seq * top_k * 3 * width * hidden) as f64;
        println!(
            "rows {seq:>3}: {} experts, per token {:7.2} ms, grouped {:7.2} ms \
             ({:5.1} GB/s, {:6.1} GMAC/s), per row {:5.2} ms",
            distinct.len(),
            best_token * 1e3,
            best_grouped * 1e3,
            bytes / best_grouped / 1e9,
            macs / best_grouped / 1e9,
            best_grouped * 1e3 / seq as f64,
        );
    }
}

#[test]
fn moe_routed_rows_splits_experts_and_validates_inputs() {
    use crate::runtime::{MoEExpert, MoEExperts};

    let hidden = 32usize;
    let moe = 16usize;
    let experts = 4usize;
    let top_k = 2usize;
    let seq = 8usize;

    let f32_weight = |name: &str, rows: usize, cols: usize, seed: usize| {
        let mut raw = Vec::with_capacity(rows * cols * 4);
        for i in 0..rows * cols {
            let v = (((i * (seed + 5) + seed * 11) % 97) as f32 - 48.0) * 0.03;
            raw.extend_from_slice(&v.to_le_bytes());
        }
        Weight::Dense {
            name: name.to_string(),
            mat: Mat::from_owned_raw(rows, cols, DType::F32, raw).expect("f32"),
        }
    };

    let block = MoELayer {
        router: f32_weight("router", experts, hidden, 1),
        expert_bias: LoadedVec {
            name: String::new(),
            dtype: DType::F32,
            values: vec![0.0; experts],
        },
        shared: None,
        experts: MoEExperts::Separate(
            (0..experts)
                .map(|e| MoEExpert {
                    up: f32_weight(&format!("up_{e}"), moe, hidden, 10 + e * 3),
                    gate: f32_weight(&format!("gate_{e}"), moe, hidden, 11 + e * 3),
                    down: f32_weight(&format!("down_{e}"), hidden, moe, 12 + e * 3),
                })
                .collect(),
        ),
        activation: MoEActivation::Silu,
        router_score: mantle_ops::routing::RouterScore::Softmax,
        top_k,
        route_scale: 1.0,
        norm_eps: 0.0,
    };

    assert!(moe_routed_rows_supported(&block));

    let xs: Vec<f32> = (0..seq * hidden)
        .map(|i| ((i as f32) * 0.13 - 0.7).sin())
        .collect();
    let mut want = vec![0.0f32; seq * hidden];
    moe_block_seq(&block, hidden, &xs, &mut want).expect("full moe_block_seq");

    let (q16_len, sc_len) = moe_quant_scratch(&block).expect("scratch");
    let mut q16 = vec![0i16; q16_len];
    let mut sc = vec![0.0f32; sc_len];
    let all = route_moe_seq(&block, hidden, &xs, top_k, &mut q16, &mut sc).expect("route");
    let left: Vec<_> = all.iter().copied().filter(|&(e, _, _)| e < 2).collect();
    let right: Vec<_> = all.iter().copied().filter(|&(e, _, _)| e >= 2).collect();

    let mut split = vec![0.0f32; seq * hidden];
    assert!(moe_routed_rows(&block, hidden, &xs, &mut split, &left).expect("left half"));
    assert!(moe_routed_rows(&block, hidden, &xs, &mut split, &right).expect("right half"));

    let diff = split
        .iter()
        .zip(&want)
        .map(|(a, b)| (a - b).abs())
        .fold(0.0f32, f32::max);
    let scale = want.iter().fold(0.0f32, |m, v| m.max(v.abs()));
    assert!(scale > 1e-3, "non-trivial output: {scale:.2e}");
    assert!(
        diff < 1e-5 * scale,
        "split sum differs from full moe_block_seq: diff={diff:.2e}, scale={scale:.2e}"
    );

    // Validation errors: unsorted selections, out-of-range expert/row, bad shapes.
    let mut scratch_out = vec![0.0f32; seq * hidden];
    assert!(
        moe_routed_rows(
            &block,
            hidden,
            &xs,
            &mut scratch_out,
            &[(2, 0, 1.0), (1, 0, 1.0)]
        )
        .is_err()
    );
    assert!(moe_routed_rows(&block, hidden, &xs, &mut scratch_out, &[(experts, 0, 1.0)]).is_err());
    assert!(moe_routed_rows(&block, hidden, &xs, &mut scratch_out, &[(0, seq, 1.0)]).is_err());
    assert!(moe_routed_rows(&block, 0, &xs, &mut scratch_out, &[]).is_err());
    assert!(moe_routed_rows(&block, hidden, &xs, &mut scratch_out[..hidden], &[]).is_err());
}
