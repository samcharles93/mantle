//! NemoChonk / Mistral 5 config resolution, inventory validation, and CPU
//! loader + forward integration tests.

use mantle_engine::forward::Model;
use mantle_engine::loader::{LoadOptions, load_model, resolve_layer_configs};
use mantle_model::{detect_arch, load_hf_config_bytes};
use mcf::{
    DType, FLAG_TENSOR_DATA_ALIGNED64, SectionType, TENSOR_INDEX_VERSION, TensorIndexRecord,
    Writer, encode_tensor_index_section,
};

const NANO: &str = include_str!("../../testdata/mistral5/params-nano.json");
const FLASH: &str = include_str!("../../testdata/mistral5/params-flash.json");

fn resolved(
    raw: &str,
) -> (
    Vec<mantle_engine::loader::LayerLoadConfig>,
    mantle_model::HFConfig,
    mantle_model::ArchSpec,
) {
    let mut cfg = load_hf_config_bytes(raw.as_bytes()).expect("params");
    let spec = detect_arch(&mut cfg).expect("arch");
    assert_eq!(spec.name, "mistral_large5");
    assert!(spec.use_layer_types);
    let configs = resolve_layer_configs(&cfg, &spec).expect("layer configs");
    (configs, cfg, spec)
}

#[test]
fn nano_layers_resolve_to_mixers() {
    let (configs, cfg, spec) = resolved(NANO);
    assert_eq!(configs.len(), 40);
    let full: Vec<usize> = configs
        .iter()
        .enumerate()
        .filter(|(_, lc)| lc.attn_type == "full_attention")
        .map(|(index, _)| index)
        .collect();
    assert_eq!(full, vec![3, 7, 12, 17, 22, 27, 32, 36]);
    for (index, lc) in configs.iter().enumerate() {
        if lc.attn_type == "full_attention" {
            assert_eq!(lc.head_count, 16, "block {index}");
            assert_eq!(lc.head_kv, 1, "block {index} sparse MQA");
            assert_eq!(lc.head_dim, 256, "block {index}");
        } else {
            assert_eq!(lc.attn_type, "linear_attention", "block {index}");
            assert_eq!(lc.head_kv, 0, "block {index} linear attention");
        }
    }
    spec.inventory
        .as_ref()
        .expect("inventory")
        .validate_config(&cfg)
        .expect("config accepted");
    assert_eq!(spec.names.embedding, "tok_embeddings.weight");
    assert_eq!(spec.names.output_norm, "norm.weight");
}

#[test]
fn flash_layers_resolve_to_mixers() {
    let (configs, cfg, spec) = resolved(FLASH);
    assert_eq!(configs.len(), 52);
    assert_eq!(
        configs
            .iter()
            .filter(|lc| lc.attn_type == "full_attention")
            .count(),
        12
    );
    assert_eq!(
        configs
            .iter()
            .filter(|lc| lc.attn_type == "linear_attention")
            .count(),
        40
    );
    spec.inventory
        .as_ref()
        .expect("inventory")
        .validate_config(&cfg)
        .expect("config accepted");
}

/// Deterministic pseudo-random f32 generator in `[-scale, scale]`.
fn det_f32(len: usize, seed: u64, scale: f32) -> Vec<f32> {
    let mut s = seed.wrapping_add(0x9E37_79B9_7F4A_7C15);
    (0..len)
        .map(|_| {
            s ^= s << 13;
            s ^= s >> 7;
            s ^= s << 17;
            let u = ((s >> 40) as f32) / ((1u64 << 24) as f32);
            (u * 2.0 - 1.0) * scale
        })
        .collect()
}

fn write_synthetic_mistral5_mcf(
    path: &std::path::Path,
    router_bias_space: &str,
    decay_lower_bound: Option<f64>,
) {
    // Pattern `M-M*E*E` = 7 sublayers, 4 blocks:
    //   block 0: M (sublayer 0) + - dense FFN (sublayer 1)
    //   block 1: M (sublayer 2) + None (mixer-only block!)
    //   block 2: * full DSA "full" (sublayer 3) + E latent shortcut MoE (sublayer 4)
    //   block 3: * full DSA "shared" (sublayer 5) + E latent shortcut MoE (sublayer 6)
    let dim = 16usize;
    let hidden_dim = 24usize;
    let vocab = 32usize;
    let n_heads = 2usize;
    let n_kv_heads = 1usize;
    let head_dim = 8usize;
    let streams = 3usize;
    let gdp_heads = 2usize;
    let gdp_dk = 8usize;
    let gdp_dv = 8usize;
    let gdp_h = 2usize;
    let conv_k = 3usize;
    let dsa_heads = 2usize;
    let dsa_dim = 8usize;
    let dsa_topk = 3usize;
    let num_experts = 4usize;
    let top_k = 2usize;
    let expert_hidden = 12usize;
    let latent = 8usize;

    let decay_lb_json = match decay_lower_bound {
        Some(v) => format!("{v}"),
        None => "null".to_string(),
    };
    let params_json = format!(
        r#"{{
  "dim": {dim},
  "n_layers": 7,
  "head_dim": {head_dim},
  "hidden_dim": {hidden_dim},
  "n_heads": {n_heads},
  "n_kv_heads": {n_kv_heads},
  "rope_theta": 10000.0,
  "norm_eps": 1e-05,
  "vocab_size": {vocab},
  "tied_embeddings": false,
  "max_position_embeddings": 64,
  "nope": "nope",
  "dsa": {{
    "topk": {dsa_topk},
    "n_heads": {dsa_heads},
    "head_dim": {dsa_dim},
    "rope_head_dim": 0,
    "match_nope": true,
    "ssmax_scaling": false,
    "norm_eps": 1e-06,
    "sharing": "off,off,off,full,off,shared,off",
    "fp8_indexer": false,
    "fp8_kv_cache": false
  }},
  "moe": {{
    "num_experts": {num_experts},
    "num_experts_per_tok": {top_k},
    "num_expert_groups": 1,
    "num_expert_groups_per_tok": 1,
    "routed_scale": 2.5,
    "expert_hidden_dim": {expert_hidden},
    "num_shared_experts": 1,
    "expert_latent_dim": {latent},
    "expert_latent_rms_norm": true,
    "shortcut_moe_pos1": true,
    "renorm_strategy": "NORMALIZED_SIGMOID",
    "use_load_balancing_bias": true,
    "router_bias_space": "{router_bias_space}"
  }},
  "hybrid_layer_pattern": "M-M*E*E",
  "ffn_type": "squared_relu",
  "squared_relu_tanh_clamp_scale": 16.0,
  "unemb_logits_in_fp32": true,
  "gdp": {{
    "n_qk_heads": {gdp_heads},
    "n_v_heads": {gdp_heads},
    "qk_head_dim": {gdp_dk},
    "v_head_dim": {gdp_dv},
    "conv_kernel_size": {conv_k},
    "output_gate": "mamba2",
    "decay": {{ "activation": "softplus", "lower_bound": {decay_lb_json} }},
    "num_householder": {gdp_h}
  }},
  "residual": {{
    "wide_residual": {{
      "num_residuals": {streams},
      "wide_embedding": false,
      "write_init_scale": 0.01,
      "retention": {{ "init": 0.999, "max_forget": 0.1 }}
    }}
  }}
}}"#
    );

    let out = std::fs::File::create(path).expect("create mcf");
    let mut writer = Writer::new(out).expect("writer");
    writer
        .write_section(SectionType::HF_CONFIG_JSON, 1, params_json.as_bytes())
        .expect("config");
    writer.add_flags(FLAG_TENSOR_DATA_ALIGNED64).expect("flags");

    let td = writer
        .begin_section(SectionType::TENSOR_DATA, 1)
        .expect("tensor data");
    struct McfBuilder<'a> {
        td: mcf::SectionWriter<'a, std::fs::File>,
        records: Vec<TensorIndexRecord>,
        seed: u64,
    }
    impl<'a> McfBuilder<'a> {
        fn add_f32(&mut self, name: String, shape: Vec<u64>, values: Vec<f32>) {
            let mut bytes = Vec::with_capacity(values.len() * 4);
            for v in values {
                bytes.extend_from_slice(&v.to_le_bytes());
            }
            let offset = self.td.current_abs_offset().expect("offset");
            let pad = (64 - (offset % 64)) % 64;
            if pad > 0 {
                self.td.write_all(&vec![0u8; pad as usize]).expect("pad");
            }
            let aligned = self.td.current_abs_offset().expect("aligned offset");
            self.td.write_all(&bytes).expect("payload");
            self.records.push(TensorIndexRecord {
                name,
                dtype: DType::F32,
                shape,
                shard_index: 0,
                data_off: aligned,
                data_size: bytes.len() as u64,
            });
        }
        fn mat(&mut self, name: String, rows: usize, cols: usize, scale: f32) {
            self.seed += 1;
            let vals = det_f32(rows * cols, self.seed, scale);
            self.add_f32(name, vec![rows as u64, cols as u64], vals);
        }
        fn vec(&mut self, name: String, len: usize, scale: f32, bias: f32) {
            self.seed += 1;
            let vals = det_f32(len, self.seed, scale)
                .into_iter()
                .map(|v| v + bias)
                .collect();
            self.add_f32(name, vec![len as u64], vals);
        }
        fn conv(&mut self, name: String, channels: usize, k: usize) {
            self.seed += 1;
            let vals = det_f32(channels * k, self.seed, 0.2);
            self.add_f32(name, vec![channels as u64, k as u64], vals);
        }
    }
    let mut b = McfBuilder {
        td,
        records: Vec::new(),
        seed: 1,
    };

    b.mat("tok_embeddings.weight".into(), vocab, dim, 0.4);
    b.vec("norm.weight".into(), dim, 0.05, 1.0);
    b.mat("output.weight".into(), vocab, dim, 0.3);
    b.vec("wide_residual_readout.read_logit".into(), streams, 0.2, 0.0);

    // Sublayer 0 (M) and 2 (M)
    for sub in [0usize, 2usize] {
        let p = format!("layers.{sub}");
        b.vec(format!("{p}.attention_norm.weight"), dim, 0.05, 1.0);
        b.vec(
            format!("{p}.attention_connection.reader.read_logit"),
            streams,
            0.2,
            0.0,
        );
        b.vec(
            format!("{p}.attention_connection.writer.write_logit"),
            streams,
            0.2,
            -0.5,
        );
        b.vec(
            format!("{p}.attention_connection.writer.discount.retention_logit"),
            streams,
            0.2,
            2.0,
        );
        let q_dim = gdp_heads * gdp_dk;
        let k_dim = q_dim * gdp_h;
        let v_dim = gdp_heads * gdp_dv;
        let v_proj_dim = v_dim * gdp_h;
        b.mat(format!("{p}.attention.wq.weight"), q_dim, dim, 0.2);
        b.mat(format!("{p}.attention.wk.weight"), k_dim, dim, 0.2);
        b.mat(format!("{p}.attention.wv.weight"), v_proj_dim, dim, 0.2);
        b.mat(format!("{p}.attention.wo.weight"), dim, v_dim, 0.2);
        b.mat(format!("{p}.attention.wo_gate.weight"), v_dim, dim, 0.2);
        b.mat(
            format!("{p}.attention.w_beta.weight"),
            gdp_heads * gdp_h,
            dim,
            0.2,
        );
        b.mat(format!("{p}.attention.w_decay.weight"), gdp_heads, dim, 0.2);
        b.vec(format!("{p}.attention.decay.A_log"), gdp_heads, 0.2, -0.5);
        b.vec(format!("{p}.attention.decay.dt_bias"), gdp_heads, 0.2, 0.0);
        b.conv(format!("{p}.attention.q_conv1d.weight"), q_dim, conv_k);
        b.conv(format!("{p}.attention.k_conv1d.weight"), k_dim, conv_k);
        b.conv(format!("{p}.attention.v_conv1d.weight"), v_proj_dim, conv_k);
        b.vec(format!("{p}.attention.o_norm.weight"), v_dim, 0.05, 1.0);
    }

    // Sublayer 1 (- dense FFN)
    {
        let p = "layers.1";
        b.vec(format!("{p}.ffn_norm.weight"), dim, 0.05, 1.0);
        b.vec(
            format!("{p}.ffn_connection.reader.read_logit"),
            streams,
            0.2,
            0.0,
        );
        b.vec(
            format!("{p}.ffn_connection.writer.write_logit"),
            streams,
            0.2,
            -0.5,
        );
        b.vec(
            format!("{p}.ffn_connection.writer.discount.retention_logit"),
            streams,
            0.2,
            2.0,
        );
        b.mat(format!("{p}.ffn.ffn.w1.weight"), hidden_dim, dim, 0.2);
        b.mat(format!("{p}.ffn.ffn.w2.weight"), dim, hidden_dim, 0.2);
    }

    // Sublayers 3 (* full DSA) and 5 (* shared DSA — inventory lists indexer on both F and S).
    for (sub, has_indexer) in [(3usize, true), (5usize, true)] {
        let p = format!("layers.{sub}");
        b.vec(format!("{p}.attention_norm.weight"), dim, 0.05, 1.0);
        b.vec(
            format!("{p}.attention_connection.reader.read_logit"),
            streams,
            0.2,
            0.0,
        );
        b.vec(
            format!("{p}.attention_connection.writer.write_logit"),
            streams,
            0.2,
            -0.5,
        );
        b.vec(
            format!("{p}.attention_connection.writer.discount.retention_logit"),
            streams,
            0.2,
            2.0,
        );
        b.mat(
            format!("{p}.attention.wq.weight"),
            n_heads * head_dim,
            dim,
            0.2,
        );
        b.mat(
            format!("{p}.attention.wk.weight"),
            n_kv_heads * head_dim,
            dim,
            0.2,
        );
        b.mat(
            format!("{p}.attention.wv.weight"),
            n_kv_heads * head_dim,
            dim,
            0.2,
        );
        b.mat(
            format!("{p}.attention.wo.weight"),
            dim,
            n_heads * head_dim,
            0.2,
        );
        if has_indexer {
            b.mat(
                format!("{p}.attention.indexer.wq_b.weight"),
                dsa_heads * dsa_dim,
                dim,
                0.2,
            );
            b.mat(
                format!("{p}.attention.indexer.wk.weight"),
                dsa_dim,
                dim,
                0.2,
            );
            b.vec(
                format!("{p}.attention.indexer.q_input_norm.weight"),
                dim,
                0.05,
                1.0,
            );
            b.vec(
                format!("{p}.attention.indexer.q_input_norm.bias"),
                dim,
                0.05,
                0.0,
            );
            b.vec(
                format!("{p}.attention.indexer.k_norm.weight"),
                dsa_dim,
                0.05,
                1.0,
            );
            b.vec(
                format!("{p}.attention.indexer.k_norm.bias"),
                dsa_dim,
                0.05,
                0.0,
            );
            b.mat(
                format!("{p}.attention.indexer.weights_proj.weight"),
                dsa_heads,
                dim,
                0.2,
            );
        }
    }

    // MoE sublayers share their mixer's sublayer namespace (3 and 5).
    for sub in [3usize, 5usize] {
        let p = format!("layers.{sub}");
        b.vec(format!("{p}.ffn_norm.weight"), dim, 0.05, 1.0);
        b.vec(
            format!("{p}.ffn_connection.reader.read_logit"),
            streams,
            0.2,
            0.0,
        );
        b.vec(
            format!("{p}.ffn_connection.writer.write_logit"),
            streams,
            0.2,
            -0.5,
        );
        b.vec(
            format!("{p}.ffn_connection.writer.discount.retention_logit"),
            streams,
            0.2,
            2.0,
        );
        b.vec(
            format!("{p}.shortcut_moe_reader.read_logit"),
            streams,
            0.2,
            0.0,
        );
        b.vec(format!("{p}.shortcut_moe_pre_norm.weight"), dim, 0.05, 1.0);
        b.mat(
            format!("{p}.routed_expert_down_proj.weight"),
            latent,
            dim,
            0.2,
        );
        b.vec(format!("{p}.routed_expert_norm.weight"), latent, 0.05, 1.0);
        b.mat(
            format!("{p}.routed_expert_up_proj.weight"),
            dim,
            latent,
            0.2,
        );
        b.mat(format!("{p}.gate.weight"), num_experts, dim, 0.3);
        b.vec(format!("{p}.router_biases"), num_experts, 0.1, 0.0);
        b.mat(
            format!("{p}.shared_experts.w1.weight"),
            expert_hidden,
            dim,
            0.2,
        );
        b.mat(
            format!("{p}.shared_experts.w2.weight"),
            dim,
            expert_hidden,
            0.2,
        );
        for e in 0..num_experts {
            b.mat(
                format!("{p}.experts.{e}.w1.weight"),
                expert_hidden,
                latent,
                0.2,
            );
            b.add_f32(
                format!("{p}.experts.{e}.w1.weight_scale"),
                vec![expert_hidden as u64, latent.div_ceil(32) as u64],
                vec![1.0; expert_hidden * latent.div_ceil(32)],
            );
            b.mat(
                format!("{p}.experts.{e}.w2.weight"),
                latent,
                expert_hidden,
                0.2,
            );
            b.add_f32(
                format!("{p}.experts.{e}.w2.weight_scale"),
                vec![latent as u64, expert_hidden.div_ceil(32) as u64],
                vec![1.0; latent * expert_hidden.div_ceil(32)],
            );
        }
    }

    let McfBuilder { td, records, .. } = b;
    td.end().expect("end");
    let index = encode_tensor_index_section(&records).expect("index");
    writer
        .write_section(SectionType::TENSOR_INDEX, TENSOR_INDEX_VERSION, &index)
        .expect("index section");
    writer.finalise().expect("finalise");
}

#[test]
fn synthetic_mistral5_loads_runs_prefills_resets_and_rewinds() {
    for (tag, bias_space, decay_lb) in [("score", "score", None), ("logit", "logit", Some(-20.0))] {
        let dir =
            std::env::temp_dir().join(format!("mantle-mistral5-cpu-{tag}-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).expect("mkdir");
        let path = dir.join("tiny_mistral5.mcf");
        write_synthetic_mistral5_mcf(&path, bias_space, decay_lb);

        let instance = load_model(&path, 32, &LoadOptions::default()).expect("load mistral5");
        let mut model = Model::new(instance).expect("model");

        // 6 tokens crosses `dsa_topk = 3`, exercising both dense (pos 0..2) and
        // sparse DSA full+shared selection (pos 3..5).
        let prompt = [1i32, 5, 3, 9, 2, 7];
        let mut step_logits = Vec::new();
        for &tok in &prompt {
            let logits = model.forward_token(tok).expect("forward_token");
            assert_eq!(logits.len(), 32);
            assert!(logits.iter().all(|v| v.is_finite()), "non-finite logits");
            step_logits.push(logits);
        }

        // Prefill after reset matches token-by-token final logits exactly.
        model.reset();
        let prefill_logits = model.prefill(&prompt).expect("prefill");
        let max_diff = prefill_logits
            .iter()
            .zip(step_logits.last().unwrap())
            .map(|(a, b)| (a - b).abs())
            .fold(0.0f32, f32::max);
        assert!(
            max_diff < 1e-6,
            "{tag}: prefill vs token max_diff={max_diff}"
        );

        // Checkpoint at pos 4, advance to 6, rewind back to 4, and replay tokens 4..6.
        model.reset();
        for &tok in &prompt[..4] {
            model.forward_token(tok).expect("prefix");
        }
        model.checkpoint();
        let l4_orig = model.forward_token(prompt[4]).expect("t4");
        let l5_orig = model.forward_token(prompt[5]).expect("t5");
        assert_eq!(model.rewind_to(4), Some(4));
        let l4_replay = model.forward_token(prompt[4]).expect("t4 replay");
        let l5_replay = model.forward_token(prompt[5]).expect("t5 replay");
        for (a, b) in l4_orig.iter().zip(&l4_replay) {
            assert_eq!(a.to_bits(), b.to_bits(), "{tag}: t4 replay drift");
        }
        for (a, b) in l5_orig.iter().zip(&l5_replay) {
            assert_eq!(a.to_bits(), b.to_bits(), "{tag}: t5 replay drift");
        }

        let _ = std::fs::remove_dir_all(&dir);
    }
}
