//! Architecture specs: tensor naming tables and per-architecture flags.
//!
//! The name functions are called by the loader to locate tensors; a wrong
//! template is a load failure, so nothing here is inferred.

use std::sync::Arc;

use crate::arch::HFConfig;
use crate::inventory::TensorInventory;

/// A zero-argument candidate list, e.g. output projection names.
pub type OutputFn = Arc<dyn Fn() -> Vec<String> + Send + Sync>;
/// A per-layer tensor name.
pub type NameFn = Arc<dyn Fn(i64) -> String + Send + Sync>;
/// A per-layer candidate list.
pub type NameListFn = Arc<dyn Fn(i64) -> Vec<String> + Send + Sync>;
/// A per-layer, per-expert tensor name.
pub type ExpertFn = Arc<dyn Fn(i64, i64) -> String + Send + Sync>;
/// A per-layer, per-gate tensor name.
pub type GateNameFn = Arc<dyn Fn(i64, &str) -> String + Send + Sync>;

/// Every tensor name template of an architecture.
#[derive(Clone, Default)]
pub struct ArchNames {
    pub embedding: String,
    /// The embedding norm, empty when the architecture has none.
    pub embedding_norm: String,
    pub output_norm: String,
    pub output_candidates: Option<OutputFn>,

    pub attn_norm: Option<NameFn>,
    pub ffn_norm: Option<NameFn>,
    pub attn_norm_candidates: Option<NameListFn>,
    pub ffn_norm_candidates: Option<NameListFn>,
    pub post_attn_norm_candidates: Option<NameListFn>,
    pub post_ffn_norm_candidates: Option<NameListFn>,

    pub q_norm_candidates: Option<NameListFn>,
    pub k_norm_candidates: Option<NameListFn>,

    pub wq: Option<NameFn>,
    pub wk: Option<NameFn>,
    pub wv: Option<NameFn>,
    pub wo: Option<NameFn>,
    pub attn_gate: Option<NameFn>,

    /// Inkling-2-Mini block-attention, relative-bias, depthwise-conv and loop
    /// controller names (`None` for every other architecture).
    pub inkling: Option<InklingNames>,

    pub wq_bias: Option<NameFn>,
    pub wk_bias: Option<NameFn>,
    pub wv_bias: Option<NameFn>,

    pub ffn_up: Option<NameFn>,
    pub ffn_gate: Option<NameFn>,
    pub ffn_down: Option<NameFn>,
    pub ffn_gate_up: Option<NameFn>,

    pub per_layer_embedding: String,
    pub per_layer_model_projection: String,
    pub per_layer_projection_norm: String,
    pub per_layer_input_gate: Option<NameFn>,
    pub per_layer_input_proj: Option<NameFn>,
    pub post_per_layer_input_norm: Option<NameFn>,
    pub layer_scalar: Option<NameFn>,
    pub altup_projection: Option<NameFn>,
    pub altup_unembed_projection: Option<NameFn>,
    pub altup_correct_output_scale: Option<NameFn>,
    pub altup_correction_coefs: Option<NameFn>,
    pub altup_prediction_coefs: Option<NameFn>,
    pub altup_modality_router: Option<NameFn>,
    pub altup_router_norm: Option<NameFn>,
    pub laurel_left: Option<NameFn>,
    pub laurel_right: Option<NameFn>,
    pub laurel_post_norm: Option<NameFn>,

    pub gemma4_router_proj: Option<NameFn>,
    pub gemma4_router_scale: Option<NameFn>,
    pub gemma4_router_per_expert_scale: Option<NameFn>,
    pub gemma4_experts_gate_up: Option<NameFn>,
    pub gemma4_experts_down: Option<NameFn>,
    pub gemma4_pre_ffn_norm2: Option<NameFn>,
    pub gemma4_post_ffn_norm1: Option<NameFn>,
    pub gemma4_post_ffn_norm2: Option<NameFn>,

    pub moe_router: Option<NameFn>,
    pub moe_expert_bias: Option<NameFn>,
    pub moe_shared_up: Option<NameFn>,
    pub moe_shared_gate: Option<NameFn>,
    pub moe_shared_down: Option<NameFn>,
    /// `[1, hidden]`: a sigmoid gate on the shared expert's output.
    pub moe_shared_output_gate: Option<NameFn>,
    pub moe_expert_up: Option<ExpertFn>,
    pub moe_expert_gate: Option<ExpertFn>,
    pub moe_expert_down: Option<ExpertFn>,
    /// One stacked `[experts, 2*intermediate, hidden]` gate/up tensor.
    pub moe_experts_gate_up: Option<NameFn>,
    /// One stacked `[experts, hidden, intermediate]` down tensor.
    pub moe_experts_down: Option<NameFn>,

    pub short_conv_kernel: Option<NameFn>,
    pub short_conv_in_proj: Option<NameFn>,
    pub short_conv_out_proj: Option<NameFn>,

    pub delta_qkv_proj: Option<NameFn>,
    pub delta_a_proj: Option<NameFn>,
    pub delta_b_proj: Option<NameFn>,
    pub delta_z_proj: Option<NameFn>,
    pub delta_out_proj: Option<NameFn>,
    pub delta_conv: Option<NameFn>,
    pub delta_norm: Option<NameFn>,
    pub delta_a_log: Option<NameFn>,
    pub delta_dt_bias: Option<NameFn>,

    pub mamba_in_proj: Option<NameFn>,
    pub mamba_out_proj: Option<NameFn>,
    pub mamba_conv: Option<NameFn>,
    pub mamba_conv_bias: Option<NameFn>,
    pub mamba_a_log: Option<NameFn>,
    pub mamba_d: Option<NameFn>,
    pub mamba_dt_bias: Option<NameFn>,
    pub mamba_norm: Option<NameFn>,

    /// Parallel residual streams and their mixers.
    pub streams: Option<StreamNames>,
    /// A hashed n-gram embedding injected into the streams.
    pub ngram_embed: Option<NgramEmbedNames>,
    /// A query-selected attention indexer on the full-attention layers.
    pub qsa_indexer: Option<QsaIndexerNames>,
    /// Qwen4's prediction-block input: the embedding and hidden-state norms
    /// and the two projections whose sum mixes them into the block's residual
    /// streams.
    pub mtp_input: Option<MtpInputNames>,
    /// ZAYA compressed convolutional attention, residual scaling, EDA router
    /// and optional self-speculative diffusion head names.
    pub zaya: Option<ZayaNames>,
    /// NemoChonk / Mistral 5 wide-residual, GDP, DSA and latent-MoE names.
    pub mistral5: Option<Mistral5Names>,
    /// Dory 2.0 (`dory2`) loop-conditioning, loop-seam and state-update names.
    pub dory2: Option<Dory2Names>,
}

/// Dory 2.0 (`dory2`) loop-conditioning, loop-seam and recurrent state-update
/// tensor name templates. Standard embedding, norm, attention, MLP and
/// DeltaNet/GDP mixer tensors live on [`ArchNames`].
#[derive(Clone, Default)]
pub struct Dory2Names {
    pub loop_cond_mlp_0_weight: String,
    pub loop_cond_mlp_0_bias: String,
    pub loop_cond_mlp_2_weight: String,
    pub loop_cond_mlp_2_bias: String,

    pub loop_seam_entry_norm: String,
    pub loop_seam_entry_gamma_weight: String,
    pub loop_seam_entry_gamma_bias: String,
    pub loop_seam_entry_beta_weight: String,
    pub loop_seam_entry_beta_bias: String,
    pub loop_seam_exit_gate_weight: String,
    pub loop_seam_exit_gate_bias: String,
    pub loop_seam_input_mix_weight: String,
    pub loop_seam_input_mix_bias: String,

    pub state_update_base_alpha_raw: String,
    pub state_update_proj_weight: String,
    pub state_update_proj_bias: String,

    pub layer_loop_adapter_gate_weight: Option<NameFn>,
    pub layer_loop_adapter_gate_bias: Option<NameFn>,
    pub layer_loop_down_proj: Option<NameFn>,
    pub layer_loop_up_proj: Option<NameFn>,
    pub layer_loop_gamma_weight: Option<NameFn>,
    pub layer_loop_gamma_bias: Option<NameFn>,
    pub layer_loop_beta_weight: Option<NameFn>,
    pub layer_loop_beta_bias: Option<NameFn>,
    pub layer_loop_gate_weight: Option<NameFn>,
    pub layer_loop_gate_bias: Option<NameFn>,
}

/// NemoChonk / Mistral 5-specific tensor name templates. Every name is keyed
/// by decoder block index; the closures translate it to the checkpoint's
/// sublayer namespace.
#[derive(Clone, Default)]
pub struct Mistral5Names {
    pub wide_residual_readout: String,
    pub attn_conn_read: Option<NameFn>,
    pub attn_conn_write: Option<NameFn>,
    pub attn_conn_retention: Option<NameFn>,
    pub ffn_conn_read: Option<NameFn>,
    pub ffn_conn_write: Option<NameFn>,
    pub ffn_conn_retention: Option<NameFn>,
    pub gdp_w_beta: Option<NameFn>,
    pub gdp_w_decay: Option<NameFn>,
    pub gdp_a_log: Option<NameFn>,
    pub gdp_dt_bias: Option<NameFn>,
    pub gdp_q_conv: Option<NameFn>,
    pub gdp_k_conv: Option<NameFn>,
    pub gdp_v_conv: Option<NameFn>,
    pub gdp_o_norm: Option<NameFn>,
    pub dsa_indexer_wq_b: Option<NameFn>,
    pub dsa_indexer_wk: Option<NameFn>,
    pub dsa_indexer_k_norm: Option<NameFn>,
    pub dsa_indexer_k_norm_bias: Option<NameFn>,
    pub dsa_indexer_q_norm: Option<NameFn>,
    pub dsa_indexer_q_norm_bias: Option<NameFn>,
    pub dsa_indexer_weights_proj: Option<NameFn>,
    pub moe_latent_down: Option<NameFn>,
    pub moe_latent_up: Option<NameFn>,
    pub moe_latent_norm: Option<NameFn>,
    pub moe_shortcut_norm: Option<NameFn>,
    pub moe_shortcut_read: Option<NameFn>,
}

/// ZAYA-specific tensor name templates (`model_type: "zaya"`).
#[derive(Clone, Default)]
pub struct ZayaNames {
    pub input_hidden_states_scale: String,
    pub input_hidden_states_bias: String,

    pub v_proj_current: Option<NameFn>,
    pub v_proj_delayed: Option<NameFn>,
    pub conv_qk_depthwise_weight: Option<NameFn>,
    pub conv_qk_depthwise_bias: Option<NameFn>,
    pub conv_qk_grouped_weight: Option<NameFn>,
    pub conv_qk_grouped_bias: Option<NameFn>,
    pub qk_norm_temp: Option<NameFn>,

    pub post_attn_hidden_scale: Option<NameFn>,
    pub post_attn_hidden_bias: Option<NameFn>,
    pub post_attn_residual_scale: Option<NameFn>,
    pub post_attn_residual_bias: Option<NameFn>,
    pub post_mlp_hidden_scale: Option<NameFn>,
    pub post_mlp_hidden_bias: Option<NameFn>,
    pub post_mlp_residual_scale: Option<NameFn>,
    pub post_mlp_residual_bias: Option<NameFn>,

    pub router_down_weight: Option<NameFn>,
    pub router_down_bias: Option<NameFn>,
    pub router_states_scale: Option<NameFn>,
    pub router_mlp_norm: Option<NameFn>,
    pub router_mlp_fc1_weight: Option<NameFn>,
    pub router_mlp_fc1_bias: Option<NameFn>,
    pub router_mlp_fc2_weight: Option<NameFn>,
    pub router_mlp_fc2_bias: Option<NameFn>,
    pub router_mlp_out_proj: Option<NameFn>,
    pub router_balancing_biases: Option<NameFn>,

    pub diffusion_output_layer: String,
    pub diffusion_markov_w1: String,
    pub diffusion_markov_w2: String,
}

/// The prediction block's input tap: `fc_embedding(enorm(e)) +
/// fc_hidden(hnorm(h))`, one hidden state per residual stream.
#[derive(Clone)]
pub struct MtpInputNames {
    pub embedding_norm: String,
    pub hidden_norm: String,
    pub embedding_proj: String,
    pub hidden_proj: String,
}

/// One hyper-connection mixer: the grouped norm over the streams, the
/// low-rank `down`/`up` mix and, before a sublayer, the per-stream `inject`
/// weights for the write-back.
#[derive(Clone)]
pub struct MixerNames {
    pub norm: NameFn,
    pub down: NameFn,
    pub up: NameFn,
    pub inject: Option<NameFn>,
}

/// The mixers of a parallel-stream residual: one before each sublayer and one
/// that reduces the streams before the head (its names ignore the layer).
#[derive(Clone)]
pub struct StreamNames {
    pub attn: MixerNames,
    pub ffn: MixerNames,
    pub head: MixerNames,
}

/// A hashed n-gram embedding block. `table_shard` takes `(layer, shard)`.
#[derive(Clone)]
pub struct NgramEmbedNames {
    pub table_shard: ExpertFn,
    pub multipliers: NameFn,
    pub head_offsets: NameFn,
    pub head_sizes: NameFn,
    pub key_proj: NameFn,
    pub value_proj: NameFn,
    pub norm_key: NameFn,
    pub norm_query: NameFn,
    pub norm_conv: NameFn,
    pub conv: NameFn,
}

/// A query-selected attention indexer: one fused query/key projection and
/// the per-head norms.
#[derive(Clone)]
pub struct QsaIndexerNames {
    pub qk_proj: NameFn,
    pub q_norm: NameFn,
    pub k_norm: NameFn,
}

/// Inkling-2-Mini-specific tensor name templates bolted onto [`ArchNames`].
#[derive(Clone, Default)]
pub struct InklingNames {
    pub block_residual_attn: Option<NameFn>,
    pub block_residual_ffn: Option<NameFn>,
    pub attention_residual_output: String,
    pub q_input_norm: Option<NameFn>,
    pub key_input_norm: Option<NameFn>,
    pub value_input_norm: Option<NameFn>,
    pub rel_bias_w: Option<NameFn>,
    pub rel_bias_clip: Option<NameFn>,
    pub rel_bias_proj: Option<NameFn>,
    pub attn_sink: Option<NameFn>,
    pub q_l2_clip: Option<NameFn>,
    pub key_conv: Option<NameFn>,
    pub key_conv_static: Option<NameFn>,
    pub key_conv_proj: Option<NameFn>,
    pub value_conv: Option<NameFn>,
    pub value_conv_static: Option<NameFn>,
    pub value_conv_proj: Option<NameFn>,
    pub post_attn_conv: Option<NameFn>,
    pub post_ffn_conv: Option<NameFn>,
    pub controller_down: Option<GateNameFn>,
    pub controller_forget: Option<GateNameFn>,
    pub controller_gain: Option<GateNameFn>,
    pub middle_cycle_queries: String,
    pub middle_cycle_kv_queries: String,
}

/// Where a routed block's gate and up projections live.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum MoEExpertLayout {
    /// One gate and one up weight per expert.
    #[default]
    Separate,
    /// One stacked tensor, even rows gate and odd rows up.
    Interleaved,
    /// One stacked tensor, each expert's gate rows first and its up rows after.
    StackedHalves,
}

/// The routed-expert activation. The caps live on the loaded block.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum MoEActivationKind {
    /// `silu(gate) * up`.
    #[default]
    Silu,
    /// `softcap(gate) * sigmoid(gate) * softcap(up)`.
    SoftcappedSwiglu,
}

/// How the router scores its logits.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum RouterScoreKind {
    /// Fast rational approximation of sigmoid.
    #[default]
    FastSigmoid,
    /// The exact exponential the reference comparisons use.
    ExactSigmoid,
    /// A softmax over every expert's logit (Qwen-MoE routers).
    Softmax,
}

/// One architecture specification.
#[derive(Clone, Default)]
pub struct ArchSpec {
    pub name: String,
    pub has_qk_norm: bool,
    /// Post-embedding weightless RMSNorm (applied before `embedding_multiplier`).
    pub scaleless_embed_norm: bool,
    /// Weightless per-head RMSNorm on Q and K, with Q scaled by `qk_scale_factor`.
    pub scaleless_qk_norm: bool,
    pub use_layer_types: bool,
    pub rope_local_only: bool,
    /// The architecture applies no rotary embedding at all.
    pub no_rope: bool,
    /// Zero-tail partial RoPE: the leading frequencies follow the full
    /// `head_dim` progression and the tail is zero, so those dimensions pass
    /// through unrotated (LFM3).
    pub zero_tail_partial_rope: bool,
    pub names: ArchNames,
    /// Where the routed experts live, and how their gate/up rows are laid out.
    pub moe_expert_layout: MoEExpertLayout,
    /// The routed-expert activation.
    pub moe_activation: MoEActivationKind,
    /// The router's sigmoid.
    pub moe_router_score: RouterScoreKind,
    /// The epsilon the router adds to its weight denominator. The HF references
    /// for some architectures divide by `sum + 1e-6`, the rest by the sum alone.
    pub moe_router_norm_eps: f32,
    /// The complete tensor set, when the architecture declares one. The loader
    /// refuses a container that misses a name, mis-shapes one, or carries an
    /// unlisted tensor in the architecture's own namespace.
    pub inventory: Option<Arc<dyn TensorInventory>>,
    /// Which blocks this spec describes. A prediction block takes its count
    /// and attention types from the config's `mtp` section, not the decoder's.
    pub blocks: BlockSource,
    /// The prediction block this architecture stores beside its decoder, when
    /// it declares one. A function pointer rather than a value, because the
    /// block's own spec is derived from the decoder's and would otherwise have
    /// to exist before it.
    pub prediction: Option<fn() -> ArchSpec>,
}

/// The block sequence an [`ArchSpec`] describes.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum BlockSource {
    /// The text decoder: `layer_types` and `num_hidden_layers`.
    #[default]
    Decoder,
    /// The prediction block stored beside the decoder: `num_mtp_layers` and
    /// the nested `mtp.layer_types`.
    Prediction,
}

/// Formats a template with `%d` placeholders consumed in order.
pub(crate) fn fmt_d(template: &str, args: &[i64]) -> String {
    let mut out = String::with_capacity(template.len() + 8);
    let mut rest = template;
    let mut args = args.iter();
    while let Some(index) = rest.find("%d") {
        out.push_str(&rest[..index]);
        if let Some(value) = args.next() {
            out.push_str(&value.to_string());
        }
        rest = &rest[index + 2..];
    }
    out.push_str(rest);
    out
}

fn n(template: &'static str) -> Option<NameFn> {
    ns(template)
}

fn ns(template: impl Into<String>) -> Option<NameFn> {
    let template = template.into();
    Some(Arc::new(move |layer: i64| fmt_d(&template, &[layer])))
}

fn nl(template: impl Into<String>) -> Option<NameListFn> {
    let template = template.into();
    Some(Arc::new(move |layer: i64| vec![fmt_d(&template, &[layer])]))
}

fn nl2(first: impl Into<String>, second: impl Into<String>) -> Option<NameListFn> {
    let first = first.into();
    let second = second.into();
    Some(Arc::new(move |layer: i64| {
        vec![fmt_d(&first, &[layer]), fmt_d(&second, &[layer])]
    }))
}

fn ng(template: &'static str) -> Option<GateNameFn> {
    Some(Arc::new(move |layer: i64, gate: &str| {
        template
            .replace("%d", &layer.to_string())
            .replace("%s", gate)
    }))
}

fn n2(template: impl Into<String>) -> Option<ExpertFn> {
    let template = template.into();
    Some(Arc::new(move |layer: i64, expert: i64| {
        fmt_d(&template, &[layer, expert])
    }))
}

/// Returns a candidate function that exists but returns no candidates.
fn empty_list() -> Option<NameListFn> {
    Some(Arc::new(|_layer: i64| Vec::new()))
}

fn outputs(items: &'static [&'static str]) -> Option<OutputFn> {
    Some(Arc::new(move || {
        items.iter().map(|item| (*item).to_string()).collect()
    }))
}

fn standard_outputs() -> Option<OutputFn> {
    outputs(&[
        "lm_head.weight",
        "model.lm_head.weight",
        "output.weight",
        "model.output.weight",
        "model.embed_tokens.weight",
    ])
}

// ---- Mistral ----

/// Mistral decoder naming.
pub fn mistral_spec() -> ArchSpec {
    ArchSpec {
        name: "mistral".to_string(),
        names: ArchNames {
            embedding: "model.embed_tokens.weight".to_string(),
            output_norm: "model.norm.weight".to_string(),
            output_candidates: standard_outputs(),
            attn_norm: n("model.layers.%d.input_layernorm.weight"),
            ffn_norm: n("model.layers.%d.post_attention_layernorm.weight"),
            attn_norm_candidates: nl("model.layers.%d.input_layernorm.weight"),
            ffn_norm_candidates: nl("model.layers.%d.post_attention_layernorm.weight"),
            q_norm_candidates: empty_list(),
            k_norm_candidates: empty_list(),
            wq: n("model.layers.%d.self_attn.q_proj.weight"),
            wk: n("model.layers.%d.self_attn.k_proj.weight"),
            wv: n("model.layers.%d.self_attn.v_proj.weight"),
            wo: n("model.layers.%d.self_attn.o_proj.weight"),
            ffn_up: n("model.layers.%d.mlp.up_proj.weight"),
            ffn_gate: n("model.layers.%d.mlp.gate_proj.weight"),
            ffn_down: n("model.layers.%d.mlp.down_proj.weight"),
            ..ArchNames::default()
        },
        ..ArchSpec::default()
    }
}

/// SmolLM3 naming (same tensors as Mistral).
pub fn smol_lm3_spec() -> ArchSpec {
    ArchSpec {
        name: "smollm3".to_string(),
        names: ArchNames {
            embedding: "model.embed_tokens.weight".to_string(),
            output_norm: "model.norm.weight".to_string(),
            output_candidates: standard_outputs(),
            attn_norm: n("model.layers.%d.input_layernorm.weight"),
            ffn_norm: n("model.layers.%d.post_attention_layernorm.weight"),
            attn_norm_candidates: nl("model.layers.%d.input_layernorm.weight"),
            ffn_norm_candidates: nl("model.layers.%d.post_attention_layernorm.weight"),
            q_norm_candidates: empty_list(),
            k_norm_candidates: empty_list(),
            wq: n("model.layers.%d.self_attn.q_proj.weight"),
            wk: n("model.layers.%d.self_attn.k_proj.weight"),
            wv: n("model.layers.%d.self_attn.v_proj.weight"),
            wo: n("model.layers.%d.self_attn.o_proj.weight"),
            ffn_up: n("model.layers.%d.mlp.up_proj.weight"),
            ffn_gate: n("model.layers.%d.mlp.gate_proj.weight"),
            ffn_down: n("model.layers.%d.mlp.down_proj.weight"),
            ..ArchNames::default()
        },
        ..ArchSpec::default()
    }
}

/// Mistral3 multimodal text-decoder naming (`language_model.*`).
pub fn mistral3_spec() -> ArchSpec {
    const P: &str = "language_model.model.";
    ArchSpec {
        name: "mistral3".to_string(),
        names: ArchNames {
            embedding: format!("{P}embed_tokens.weight"),
            output_norm: format!("{P}norm.weight"),
            output_candidates: outputs(&[
                "language_model.lm_head.weight",
                "language_model.model.lm_head.weight",
                "language_model.output.weight",
                "language_model.model.output.weight",
                "language_model.model.embed_tokens.weight",
            ]),
            attn_norm: ns(format!("{P}layers.%d.input_layernorm.weight")),
            ffn_norm: ns(format!("{P}layers.%d.post_attention_layernorm.weight")),
            attn_norm_candidates: nl(format!("{P}layers.%d.input_layernorm.weight")),
            ffn_norm_candidates: nl(format!("{P}layers.%d.post_attention_layernorm.weight")),
            q_norm_candidates: empty_list(),
            k_norm_candidates: empty_list(),
            wq: ns(format!("{P}layers.%d.self_attn.q_proj.weight")),
            wk: ns(format!("{P}layers.%d.self_attn.k_proj.weight")),
            wv: ns(format!("{P}layers.%d.self_attn.v_proj.weight")),
            wo: ns(format!("{P}layers.%d.self_attn.o_proj.weight")),
            ffn_up: ns(format!("{P}layers.%d.mlp.up_proj.weight")),
            ffn_gate: ns(format!("{P}layers.%d.mlp.gate_proj.weight")),
            ffn_down: ns(format!("{P}layers.%d.mlp.down_proj.weight")),
            ..ArchNames::default()
        },
        ..ArchSpec::default()
    }
}

// ---- Qwen ----

/// Qwen3 naming with q/k norms and attention biases.
pub fn qwen3_spec() -> ArchSpec {
    ArchSpec {
        name: "qwen3".to_string(),
        has_qk_norm: true,
        names: ArchNames {
            embedding: "model.embed_tokens.weight".to_string(),
            output_norm: "model.norm.weight".to_string(),
            output_candidates: standard_outputs(),
            attn_norm: n("model.layers.%d.input_layernorm.weight"),
            ffn_norm: n("model.layers.%d.post_attention_layernorm.weight"),
            q_norm_candidates: nl2(
                "model.layers.%d.self_attn.q_norm.weight",
                "model.layers.%d.self_attn.q_layernorm.weight",
            ),
            k_norm_candidates: nl2(
                "model.layers.%d.self_attn.k_norm.weight",
                "model.layers.%d.self_attn.k_layernorm.weight",
            ),
            wq: n("model.layers.%d.self_attn.q_proj.weight"),
            wk: n("model.layers.%d.self_attn.k_proj.weight"),
            wv: n("model.layers.%d.self_attn.v_proj.weight"),
            wo: n("model.layers.%d.self_attn.o_proj.weight"),
            wq_bias: n("model.layers.%d.self_attn.q_proj.bias"),
            wk_bias: n("model.layers.%d.self_attn.k_proj.bias"),
            wv_bias: n("model.layers.%d.self_attn.v_proj.bias"),
            ffn_up: n("model.layers.%d.mlp.up_proj.weight"),
            ffn_gate: n("model.layers.%d.mlp.gate_proj.weight"),
            ffn_down: n("model.layers.%d.mlp.down_proj.weight"),
            ..ArchNames::default()
        },
        ..ArchSpec::default()
    }
}

/// Qwen3.5 naming: linear-attention layers plus the language-model prefix.
pub fn qwen35_spec() -> ArchSpec {
    qwen35_spec_prefixed("model.language_model.")
}

/// Qwen3.5 naming under an arbitrary model prefix, for architectures whose
/// blocks are not all under `model.language_model.` (Qwen4's `mtp.` head).
#[allow(non_snake_case)]
fn qwen35_spec_prefixed(P: &str) -> ArchSpec {
    ArchSpec {
        name: "qwen3_5".to_string(),
        has_qk_norm: true,
        use_layer_types: true,
        names: ArchNames {
            embedding: format!("{P}embed_tokens.weight"),
            output_norm: format!("{P}norm.weight"),
            // The untied checkpoints (9B and up) keep the head at the top
            // level, outside the language-model prefix.
            output_candidates: outputs(&[
                "lm_head.weight",
                "model.language_model.lm_head.weight",
                "model.language_model.embed_tokens.weight",
            ]),
            attn_norm: ns(format!("{P}layers.%d.input_layernorm.weight")),
            ffn_norm: ns(format!("{P}layers.%d.post_attention_layernorm.weight")),
            q_norm_candidates: nl(format!("{P}layers.%d.self_attn.q_norm.weight")),
            k_norm_candidates: nl(format!("{P}layers.%d.self_attn.k_norm.weight")),
            wq: ns(format!("{P}layers.%d.self_attn.q_proj.weight")),
            wk: ns(format!("{P}layers.%d.self_attn.k_proj.weight")),
            wv: ns(format!("{P}layers.%d.self_attn.v_proj.weight")),
            wo: ns(format!("{P}layers.%d.self_attn.o_proj.weight")),
            ffn_up: ns(format!("{P}layers.%d.mlp.up_proj.weight")),
            ffn_gate: ns(format!("{P}layers.%d.mlp.gate_proj.weight")),
            ffn_down: ns(format!("{P}layers.%d.mlp.down_proj.weight")),
            delta_qkv_proj: ns(format!("{P}layers.%d.linear_attn.in_proj_qkv.weight")),
            delta_a_proj: ns(format!("{P}layers.%d.linear_attn.in_proj_a.weight")),
            delta_b_proj: ns(format!("{P}layers.%d.linear_attn.in_proj_b.weight")),
            delta_z_proj: ns(format!("{P}layers.%d.linear_attn.in_proj_z.weight")),
            delta_out_proj: ns(format!("{P}layers.%d.linear_attn.out_proj.weight")),
            delta_conv: ns(format!("{P}layers.%d.linear_attn.conv1d.weight")),
            delta_norm: ns(format!("{P}layers.%d.linear_attn.norm.weight")),
            delta_a_log: ns(format!("{P}layers.%d.linear_attn.A_log")),
            delta_dt_bias: ns(format!("{P}layers.%d.linear_attn.dt_bias")),
            ..ArchNames::default()
        },
        ..ArchSpec::default()
    }
}

/// Qwen3.5 MoE (`qwen3_5_moe`): Qwen3.5's DeltaNet and gated attention paired
/// with a softmax-routed MoE (stacked halves-ordered experts) and a gated
/// shared expert on every layer under `model.language_model.`.
pub fn qwen35_moe_spec() -> ArchSpec {
    qwen35_moe_spec_prefixed("model.language_model.")
}

/// Qwen3.5 MoE naming under an arbitrary prefix (`"model.language_model."` for
/// `Qwen3_5MoeForConditionalGeneration`, `"model."` for `Qwen3_5MoeForCausalLM`).
#[allow(non_snake_case)]
pub(crate) fn qwen35_moe_spec_prefixed(P: &str) -> ArchSpec {
    let mut spec = qwen35_spec_prefixed(P);
    spec.name = "qwen3_5_moe".to_string();
    if P == "model." {
        spec.names.output_candidates = standard_outputs();
    }
    spec.names.ffn_up = None;
    spec.names.ffn_gate = None;
    spec.names.ffn_down = None;
    spec.names.moe_router = ns(format!("{P}layers.%d.mlp.gate.weight"));
    spec.names.moe_experts_gate_up = ns(format!("{P}layers.%d.mlp.experts.gate_up_proj"));
    spec.names.moe_experts_down = ns(format!("{P}layers.%d.mlp.experts.down_proj"));
    spec.names.moe_shared_up = ns(format!("{P}layers.%d.mlp.shared_expert.up_proj.weight"));
    spec.names.moe_shared_gate = ns(format!("{P}layers.%d.mlp.shared_expert.gate_proj.weight"));
    spec.names.moe_shared_down = ns(format!("{P}layers.%d.mlp.shared_expert.down_proj.weight"));
    spec.names.moe_shared_output_gate = ns(format!("{P}layers.%d.mlp.shared_expert_gate.weight"));
    spec.moe_expert_layout = MoEExpertLayout::StackedHalves;
    spec.moe_activation = MoEActivationKind::Silu;
    spec.moe_router_score = RouterScoreKind::Softmax;
    spec.moe_router_norm_eps = 0.0;
    spec
}

/// Qwen4 hybrid (`qwen4_moe`): Qwen3.5's DeltaNet and gated attention with
/// parallel residual streams in place of the layer norms, a softmax-routed MoE
/// with stacked halves-ordered experts and a gated shared expert on every
/// layer, a QSA indexer on the attention layers, and a hashed n-gram
/// embedding on the layers `ple_layer_ids` names.
pub fn qwen4_moe_spec() -> ArchSpec {
    qwen4_spec("model.language_model.", true)
}

/// Qwen4's prediction block (`mtp.`): one full-attention QSA block sharing the
/// target's token tables, with no n-gram embedding of its own.
///
/// The block's own residual starts at the combined input, not at the trunk's
/// hidden state: the reference computes `fc_embedding(enorm(e)) +
/// fc_hidden(hnorm(h))` per stream and runs the block from there.
pub fn qwen4_mtp_spec() -> ArchSpec {
    qwen4_spec("mtp.", false)
}

#[allow(non_snake_case)]
fn qwen4_spec(P: &str, with_ple: bool) -> ArchSpec {
    let base = qwen35_spec_prefixed(P).names;
    let mixer = |prefix: String, inject: bool| MixerNames {
        norm: ns(format!("{prefix}.hc_norm.weight")).expect("name"),
        down: ns(format!("{prefix}.input_mix_weight_down.weight")).expect("name"),
        up: ns(format!("{prefix}.input_mix_weight_up.weight")).expect("name"),
        inject: inject
            .then(|| ns(format!("{prefix}.block_inject_weight.weight")))
            .flatten(),
    };
    let ple = |leaf: &str| ns(format!("{P}layers.%d.ple.{leaf}")).expect("name");
    let names = ArchNames {
        embedding: format!("{P}embed_tokens.weight"),
        output_candidates: outputs(&["lm_head.weight"]),
        q_norm_candidates: base.q_norm_candidates,
        k_norm_candidates: base.k_norm_candidates,
        wq: base.wq,
        wk: base.wk,
        wv: base.wv,
        wo: base.wo,
        delta_qkv_proj: base.delta_qkv_proj,
        delta_a_proj: base.delta_a_proj,
        delta_b_proj: base.delta_b_proj,
        delta_z_proj: base.delta_z_proj,
        delta_out_proj: base.delta_out_proj,
        delta_conv: base.delta_conv,
        delta_norm: base.delta_norm,
        delta_a_log: base.delta_a_log,
        delta_dt_bias: base.delta_dt_bias,
        moe_router: ns(format!("{P}layers.%d.mlp.gate.weight")),
        moe_experts_gate_up: ns(format!("{P}layers.%d.mlp.experts.gate_up_proj")),
        moe_experts_down: ns(format!("{P}layers.%d.mlp.experts.down_proj")),
        moe_shared_up: ns(format!("{P}layers.%d.mlp.shared_expert.up_proj.weight")),
        moe_shared_gate: ns(format!("{P}layers.%d.mlp.shared_expert.gate_proj.weight")),
        moe_shared_down: ns(format!("{P}layers.%d.mlp.shared_expert.down_proj.weight")),
        moe_shared_output_gate: ns(format!("{P}layers.%d.mlp.shared_expert_gate.weight")),
        streams: Some(StreamNames {
            attn: mixer(format!("{P}layers.%d.attn_hyper_connection"), true),
            ffn: mixer(format!("{P}layers.%d.mlp_hyper_connection"), true),
            head: mixer(format!("{P}hyper_connection_mixer"), false),
        }),
        ngram_embed: with_ple.then(|| NgramEmbedNames {
            table_shard: Arc::new(|layer: i64, shard: i64| {
                fmt_d(
                    "model.language_model.layers.%d.ple.ple_embedding.ngram_embedding.shard_%d.weight",
                    &[layer, shard],
                )
            }),
            multipliers: ple("ple_embedding.layer_multipliers"),
            head_offsets: ple("ple_embedding.ngram_heads_offsets"),
            head_sizes: ple("ple_embedding.ngram_heads_vocab_sizes"),
            key_proj: ple("key_proj.weight"),
            value_proj: ple("value_proj.weight"),
            norm_key: ple("norm_key.weight"),
            norm_query: ple("norm_query.weight"),
            norm_conv: ple("norm_conv.weight"),
            conv: ple("conv1d.weight"),
        }),
        qsa_indexer: Some(QsaIndexerNames {
            qk_proj: ns(format!(
                "{P}layers.%d.self_attn.indexer.index_qk_proj.weight"
            ))
            .expect("name"),
            q_norm: ns(format!("{P}layers.%d.self_attn.indexer.q_layernorm.weight")).expect("name"),
            k_norm: ns(format!("{P}layers.%d.self_attn.indexer.k_layernorm.weight")).expect("name"),
        }),
        mtp_input: (!with_ple).then(|| MtpInputNames {
            embedding_norm: format!("{P}pre_fc_norm_embedding.weight"),
            hidden_norm: format!("{P}pre_fc_norm_hidden.weight"),
            embedding_proj: format!("{P}fc_embedding.weight"),
            hidden_proj: format!("{P}fc_hidden.weight"),
        }),
        ..ArchNames::default()
    };
    ArchSpec {
        name: if with_ple { "qwen4_moe" } else { "qwen4_mtp" }.to_string(),
        has_qk_norm: true,
        use_layer_types: true,
        moe_expert_layout: MoEExpertLayout::StackedHalves,
        moe_activation: MoEActivationKind::Silu,
        moe_router_score: RouterScoreKind::Softmax,
        moe_router_norm_eps: 0.0,
        inventory: Some(match with_ple {
            true => Arc::new(crate::qwen4::Qwen4Inventory::new(names.clone())),
            false => Arc::new(crate::qwen4::Qwen4Inventory::prediction(names.clone())),
        }),
        blocks: if with_ple {
            BlockSource::Decoder
        } else {
            BlockSource::Prediction
        },
        prediction: with_ple.then_some(qwen4_mtp_spec as fn() -> ArchSpec),
        names,
        ..ArchSpec::default()
    }
}

// ---- Mistral 5 / NemoChonk ----

/// NemoChonk / Mistral 5 (`mistral_large5`): a wide-residual hybrid of GDP
/// linear-attention blocks (`M`) and DSA sparse-MQA blocks (`*`), with a dense
/// clamped-ReLU2 FFN (`-`) or latent shortcut MoE (`E`) attached to each
/// block. The published checkpoint names tensors by sublayer index; the
/// closures below map a decoder block back to its sublayer.
pub fn mistral5_spec(cfg: &HFConfig) -> ArchSpec {
    let (mixers, ffns) = crate::mistral5::sublayer_map(cfg);
    let mixer_at = Arc::new(mixers);
    let ffn_at = Arc::new(ffns);
    let mixer_name = |leaf: &'static str| -> Option<NameFn> {
        let map = Arc::clone(&mixer_at);
        Some(Arc::new(move |layer: i64| {
            usize::try_from(layer)
                .ok()
                .and_then(|block| map.get(block).copied())
                .map(|sublayer| format!("layers.{sublayer}.{leaf}"))
                .unwrap_or_default()
        }))
    };
    let ffn_name = |leaf: &'static str| -> Option<NameFn> {
        let map = Arc::clone(&ffn_at);
        Some(Arc::new(move |layer: i64| {
            usize::try_from(layer)
                .ok()
                .and_then(|block| map.get(block).copied().flatten())
                .map(|sublayer| format!("layers.{sublayer}.{leaf}"))
                .unwrap_or_default()
        }))
    };
    let ffn_expert = |leaf: &'static str| -> Option<ExpertFn> {
        let map = Arc::clone(&ffn_at);
        Some(Arc::new(move |layer: i64, expert: i64| {
            usize::try_from(layer)
                .ok()
                .and_then(|block| map.get(block).copied().flatten())
                .map(|sublayer| format!("layers.{sublayer}.experts.{expert}.{leaf}"))
                .unwrap_or_default()
        }))
    };
    let names = ArchNames {
        embedding: "tok_embeddings.weight".to_string(),
        output_norm: "norm.weight".to_string(),
        output_candidates: outputs(&["output.weight"]),
        attn_norm: mixer_name("attention_norm.weight"),
        ffn_norm: ffn_name("ffn_norm.weight"),
        attn_norm_candidates: None,
        ffn_norm_candidates: None,
        q_norm_candidates: empty_list(),
        k_norm_candidates: empty_list(),
        wq: mixer_name("attention.wq.weight"),
        wk: mixer_name("attention.wk.weight"),
        wv: mixer_name("attention.wv.weight"),
        wo: mixer_name("attention.wo.weight"),
        attn_gate: mixer_name("attention.wo_gate.weight"),
        moe_router: ffn_name("gate.weight"),
        moe_expert_bias: ffn_name("router_biases"),
        moe_shared_up: ffn_name("shared_experts.w1.weight"),
        moe_shared_gate: None,
        moe_shared_down: ffn_name("shared_experts.w2.weight"),
        moe_shared_output_gate: None,
        moe_expert_up: ffn_expert("w1.weight"),
        moe_expert_gate: None,
        moe_expert_down: ffn_expert("w2.weight"),
        ffn_up: ffn_name("ffn.ffn.w1.weight"),
        ffn_gate: None,
        ffn_down: ffn_name("ffn.ffn.w2.weight"),
        ffn_gate_up: None,
        mistral5: Some(Mistral5Names {
            wide_residual_readout: "wide_residual_readout.read_logit".to_string(),
            attn_conn_read: mixer_name("attention_connection.reader.read_logit"),
            attn_conn_write: mixer_name("attention_connection.writer.write_logit"),
            attn_conn_retention: mixer_name("attention_connection.writer.discount.retention_logit"),
            ffn_conn_read: ffn_name("ffn_connection.reader.read_logit"),
            ffn_conn_write: ffn_name("ffn_connection.writer.write_logit"),
            ffn_conn_retention: ffn_name("ffn_connection.writer.discount.retention_logit"),
            gdp_w_beta: mixer_name("attention.w_beta.weight"),
            gdp_w_decay: mixer_name("attention.w_decay.weight"),
            gdp_a_log: mixer_name("attention.decay.A_log"),
            gdp_dt_bias: mixer_name("attention.decay.dt_bias"),
            gdp_q_conv: mixer_name("attention.q_conv1d.weight"),
            gdp_k_conv: mixer_name("attention.k_conv1d.weight"),
            gdp_v_conv: mixer_name("attention.v_conv1d.weight"),
            gdp_o_norm: mixer_name("attention.o_norm.weight"),
            dsa_indexer_wq_b: mixer_name("attention.indexer.wq_b.weight"),
            dsa_indexer_wk: mixer_name("attention.indexer.wk.weight"),
            dsa_indexer_k_norm: mixer_name("attention.indexer.k_norm.weight"),
            dsa_indexer_k_norm_bias: mixer_name("attention.indexer.k_norm.bias"),
            dsa_indexer_q_norm: mixer_name("attention.indexer.q_input_norm.weight"),
            dsa_indexer_q_norm_bias: mixer_name("attention.indexer.q_input_norm.bias"),
            dsa_indexer_weights_proj: mixer_name("attention.indexer.weights_proj.weight"),
            moe_latent_down: ffn_name("routed_expert_down_proj.weight"),
            moe_latent_up: ffn_name("routed_expert_up_proj.weight"),
            moe_latent_norm: ffn_name("routed_expert_norm.weight"),
            moe_shortcut_norm: ffn_name("shortcut_moe_pre_norm.weight"),
            moe_shortcut_read: ffn_name("shortcut_moe_reader.read_logit"),
        }),
        ..ArchNames::default()
    };
    ArchSpec {
        name: "mistral_large5".to_string(),
        use_layer_types: true,
        moe_expert_layout: MoEExpertLayout::Separate,
        moe_activation: MoEActivationKind::Silu,
        moe_router_score: RouterScoreKind::ExactSigmoid,
        moe_router_norm_eps: 0.0,
        inventory: Some(Arc::new(crate::mistral5::Mistral5Inventory::from_config(
            cfg,
        ))),
        blocks: BlockSource::Decoder,
        names,
        ..ArchSpec::default()
    }
}

/// NVIDIA Nemotron Labs Dory 2.0 (`dory2`): a looped hybrid of Gated
/// DeltaProduct (GDP) linear-attention, full GQA attention, and ReLU^2 MLP
/// sublayers, partitioned into input, shared recurrent, and output stages with
/// loop conditioning on recurrent and output layers.
pub fn dory2_spec() -> ArchSpec {
    ArchSpec {
        name: crate::dory2::MODEL_TYPE.to_string(),
        use_layer_types: true,
        inventory: Some(Arc::new(crate::dory2::Dory2Inventory)),
        blocks: BlockSource::Decoder,
        names: ArchNames {
            embedding: "model.embed_tokens.weight".to_string(),
            output_norm: "model.norm_f.weight".to_string(),
            output_candidates: standard_outputs(),
            attn_norm: n("model.layers.%d.norm.weight"),
            q_norm_candidates: empty_list(),
            k_norm_candidates: empty_list(),
            wq: n("model.layers.%d.mixer.q_proj.weight"),
            wk: n("model.layers.%d.mixer.k_proj.weight"),
            wv: n("model.layers.%d.mixer.v_proj.weight"),
            wo: n("model.layers.%d.mixer.o_proj.weight"),
            ffn_up: n("model.layers.%d.mixer.up_proj.weight"),
            ffn_down: n("model.layers.%d.mixer.down_proj.weight"),
            delta_a_proj: n("model.layers.%d.mixer.a_proj.weight"),
            delta_b_proj: n("model.layers.%d.mixer.b_proj.weight"),
            delta_z_proj: n("model.layers.%d.mixer.z_proj.weight"),
            delta_out_proj: n("model.layers.%d.mixer.out_proj.weight"),
            delta_conv: n("model.layers.%d.mixer.conv1d.weight"),
            delta_norm: n("model.layers.%d.mixer.norm.weight"),
            delta_a_log: n("model.layers.%d.mixer.A_log"),
            delta_dt_bias: n("model.layers.%d.mixer.dt_bias"),
            dory2: Some(Dory2Names {
                loop_cond_mlp_0_weight: "model.loop_conditioner.mlp.0.weight".to_string(),
                loop_cond_mlp_0_bias: "model.loop_conditioner.mlp.0.bias".to_string(),
                loop_cond_mlp_2_weight: "model.loop_conditioner.mlp.2.weight".to_string(),
                loop_cond_mlp_2_bias: "model.loop_conditioner.mlp.2.bias".to_string(),
                loop_seam_entry_norm: "model.loop_seam.entry_norm.weight".to_string(),
                loop_seam_entry_gamma_weight: "model.loop_seam.entry_gamma.weight".to_string(),
                loop_seam_entry_gamma_bias: "model.loop_seam.entry_gamma.bias".to_string(),
                loop_seam_entry_beta_weight: "model.loop_seam.entry_beta.weight".to_string(),
                loop_seam_entry_beta_bias: "model.loop_seam.entry_beta.bias".to_string(),
                loop_seam_exit_gate_weight: "model.loop_seam.exit_gate.weight".to_string(),
                loop_seam_exit_gate_bias: "model.loop_seam.exit_gate.bias".to_string(),
                loop_seam_input_mix_weight: "model.loop_seam.input_mix.weight".to_string(),
                loop_seam_input_mix_bias: "model.loop_seam.input_mix.bias".to_string(),
                state_update_base_alpha_raw: "model.state_update.base_alpha_raw".to_string(),
                state_update_proj_weight: "model.state_update.proj.weight".to_string(),
                state_update_proj_bias: "model.state_update.proj.bias".to_string(),
                layer_loop_adapter_gate_weight: n(
                    "model.layers.%d.loop_conditioning.adapter_gate.weight",
                ),
                layer_loop_adapter_gate_bias: n(
                    "model.layers.%d.loop_conditioning.adapter_gate.bias",
                ),
                layer_loop_down_proj: n("model.layers.%d.loop_conditioning.down_proj.weight"),
                layer_loop_up_proj: n("model.layers.%d.loop_conditioning.up_proj.weight"),
                layer_loop_gamma_weight: n("model.layers.%d.loop_conditioning.gamma_head.weight"),
                layer_loop_gamma_bias: n("model.layers.%d.loop_conditioning.gamma_head.bias"),
                layer_loop_beta_weight: n("model.layers.%d.loop_conditioning.beta_head.weight"),
                layer_loop_beta_bias: n("model.layers.%d.loop_conditioning.beta_head.bias"),
                layer_loop_gate_weight: n("model.layers.%d.loop_conditioning.gate_head.weight"),
                layer_loop_gate_bias: n("model.layers.%d.loop_conditioning.gate_head.bias"),
            }),
            ..ArchNames::default()
        },
        ..ArchSpec::default()
    }
}

// ---- Falcon ----
/// Falcon-H1 naming: attention and Mamba tensors per layer.
pub fn falcon_h1_spec() -> ArchSpec {
    ArchSpec {
        name: "falcon_h1".to_string(),
        names: ArchNames {
            embedding: "model.embed_tokens.weight".to_string(),
            output_norm: "model.final_layernorm.weight".to_string(),
            output_candidates: outputs(&["model.embed_tokens.weight"]),
            attn_norm_candidates: nl("model.layers.%d.input_layernorm.weight"),
            ffn_norm_candidates: nl("model.layers.%d.pre_ff_layernorm.weight"),
            wq: n("model.layers.%d.self_attn.q_proj.weight"),
            wk: n("model.layers.%d.self_attn.k_proj.weight"),
            wv: n("model.layers.%d.self_attn.v_proj.weight"),
            wo: n("model.layers.%d.self_attn.o_proj.weight"),
            ffn_up: n("model.layers.%d.feed_forward.up_proj.weight"),
            ffn_gate: n("model.layers.%d.feed_forward.gate_proj.weight"),
            ffn_down: n("model.layers.%d.feed_forward.down_proj.weight"),
            mamba_in_proj: n("model.layers.%d.mamba.in_proj.weight"),
            mamba_out_proj: n("model.layers.%d.mamba.out_proj.weight"),
            mamba_conv: n("model.layers.%d.mamba.conv1d.weight"),
            mamba_conv_bias: n("model.layers.%d.mamba.conv1d.bias"),
            mamba_a_log: n("model.layers.%d.mamba.A_log"),
            mamba_d: n("model.layers.%d.mamba.D"),
            mamba_dt_bias: n("model.layers.%d.mamba.dt_bias"),
            ..ArchNames::default()
        },
        ..ArchSpec::default()
    }
}

// ---- Llama ----

/// Llama naming.
pub fn llama_spec() -> ArchSpec {
    ArchSpec {
        name: "llama".to_string(),
        names: ArchNames {
            embedding: "model.embed_tokens.weight".to_string(),
            output_norm: "model.norm.weight".to_string(),
            output_candidates: standard_outputs(),
            attn_norm: n("model.layers.%d.input_layernorm.weight"),
            ffn_norm: n("model.layers.%d.post_attention_layernorm.weight"),
            q_norm_candidates: empty_list(),
            k_norm_candidates: empty_list(),
            wq: n("model.layers.%d.self_attn.q_proj.weight"),
            wk: n("model.layers.%d.self_attn.k_proj.weight"),
            wv: n("model.layers.%d.self_attn.v_proj.weight"),
            wo: n("model.layers.%d.self_attn.o_proj.weight"),
            ffn_up: n("model.layers.%d.mlp.up_proj.weight"),
            ffn_gate: n("model.layers.%d.mlp.gate_proj.weight"),
            ffn_down: n("model.layers.%d.mlp.down_proj.weight"),
            ..ArchNames::default()
        },
        ..ArchSpec::default()
    }
}

// ---- MiniCPM5 ----

/// MiniCPM5-MoE naming: a Llama attention stack, a dense first layer and a
/// DeepSeek-style routed block with one shared expert after it.
///
/// The query projection is the fused gated-attention width: `[2 * heads *
/// head_dim, hidden]`, rows interleaved per head as `q_h | gate_h`. The loader
/// splits it into two contiguous matrices when the payload is dense.
pub fn minicpm5_moe_spec() -> ArchSpec {
    let mut spec = llama_spec();
    spec.name = "minicpm5_moe".to_string();
    // The reference computes `torch.sigmoid` on float32 router logits.
    spec.moe_router_score = RouterScoreKind::ExactSigmoid;
    // The reference divides by `sum + 1e-20`, which is the bare sum in f32.
    spec.moe_router_norm_eps = 0.0;
    spec.names.moe_router = n("model.layers.%d.mlp.gate.weight");
    spec.names.moe_expert_bias = n("model.layers.%d.mlp.gate.e_score_correction_bias");
    spec.names.moe_shared_up = n("model.layers.%d.mlp.shared_experts.up_proj.weight");
    spec.names.moe_shared_gate = n("model.layers.%d.mlp.shared_experts.gate_proj.weight");
    spec.names.moe_shared_down = n("model.layers.%d.mlp.shared_experts.down_proj.weight");
    spec.names.moe_expert_up = n2("model.layers.%d.mlp.experts.%d.up_proj.weight");
    spec.names.moe_expert_gate = n2("model.layers.%d.mlp.experts.%d.gate_proj.weight");
    spec.names.moe_expert_down = n2("model.layers.%d.mlp.experts.%d.down_proj.weight");
    spec
}

// ---- LFM2 / LFM3 ----

/// LFM2 naming: short-conv and attention hybrid.
pub fn lfm2_spec() -> ArchSpec {
    ArchSpec {
        name: "lfm2".to_string(),
        has_qk_norm: true,
        use_layer_types: true,
        names: ArchNames {
            embedding: "model.embed_tokens.weight".to_string(),
            output_norm: "model.embedding_norm.weight".to_string(),
            output_candidates: outputs(&[
                "model.output.weight",
                "lm_head.weight",
                "model.lm_head.weight",
                "output.weight",
                "model.embed_tokens.weight",
            ]),
            attn_norm: n("model.layers.%d.operator_norm.weight"),
            ffn_norm: n("model.layers.%d.ffn_norm.weight"),
            q_norm_candidates: nl("model.layers.%d.self_attn.q_layernorm.weight"),
            k_norm_candidates: nl("model.layers.%d.self_attn.k_layernorm.weight"),
            wq: n("model.layers.%d.self_attn.q_proj.weight"),
            wk: n("model.layers.%d.self_attn.k_proj.weight"),
            wv: n("model.layers.%d.self_attn.v_proj.weight"),
            wo: n("model.layers.%d.self_attn.out_proj.weight"),
            ffn_up: n("model.layers.%d.feed_forward.w3.weight"),
            ffn_gate: n("model.layers.%d.feed_forward.w1.weight"),
            ffn_down: n("model.layers.%d.feed_forward.w2.weight"),
            short_conv_kernel: n("model.layers.%d.conv.conv.weight"),
            short_conv_in_proj: n("model.layers.%d.conv.in_proj.weight"),
            short_conv_out_proj: n("model.layers.%d.conv.out_proj.weight"),
            ..ArchNames::default()
        },
        ..ArchSpec::default()
    }
}

/// LFM2-MoE: LFM2 naming, with a sparse MoE block replacing the dense FFN from
/// `num_dense_layers` onward. The router is an exact sigmoid (the reference
/// computes `torch.sigmoid`), and the per-expert gate/up/down weights are stored
/// one tensor per expert.
pub fn lfm2_moe_spec() -> ArchSpec {
    let mut spec = lfm2_spec();
    spec.name = "lfm2_moe".to_string();
    spec.moe_router_score = RouterScoreKind::ExactSigmoid;
    // The reference divides the routed weights by `sum + 1e-6`.
    spec.moe_router_norm_eps = 1e-6;
    spec.names.moe_router = n("model.layers.%d.feed_forward.gate.weight");
    spec.names.moe_expert_bias = n("model.layers.%d.feed_forward.expert_bias");
    spec.names.moe_expert_gate = n2("model.layers.%d.feed_forward.experts.%d.w1.weight");
    spec.names.moe_expert_up = n2("model.layers.%d.feed_forward.experts.%d.w3.weight");
    spec.names.moe_expert_down = n2("model.layers.%d.feed_forward.experts.%d.w2.weight");
    spec
}

/// LFM3 naming: LFM2 plus q/k norms, sandwich norms, output gate and zero-tail
/// partial RoPE.
pub fn lfm3_spec() -> ArchSpec {
    let mut spec = lfm2_spec();
    spec.name = "lfm3".to_string();
    spec.zero_tail_partial_rope = true;
    spec.names.q_norm_candidates = nl("model.layers.%d.self_attn.q_norm.weight");
    spec.names.k_norm_candidates = nl("model.layers.%d.self_attn.k_norm.weight");
    spec.names.wo = n("model.layers.%d.self_attn.o_proj.weight");
    spec.names.attn_gate = n("model.layers.%d.self_attn.gate_proj.weight");
    spec.names.post_attn_norm_candidates = nl("model.layers.%d.post_operator_norm.weight");
    spec.names.post_ffn_norm_candidates = nl("model.layers.%d.post_ffn_norm.weight");
    spec
}

/// LFM3-VL: the LFM3 text decoder under `model.language_model.`.
pub fn lfm3_vl_spec() -> ArchSpec {
    let mut spec = lfm3_spec();
    spec.name = "lfm3_vl".to_string();
    prefix_arch_names(&mut spec.names, "model.language_model.");
    spec
}

/// LFM3-Omni: LFM3-VL naming plus the tokenizer-pinned vision markers.
pub fn lfm3_omni_spec(cfg: &mut HFConfig) -> ArchSpec {
    let mut spec = lfm3_vl_spec();
    spec.name = "lfm3_omni".to_string();
    if cfg.vision_start_token_id == 0 {
        cfg.vision_start_token_id = 125_009;
    }
    if cfg.vision_end_token_id == 0 {
        cfg.vision_end_token_id = 125_010;
    }
    spec
}

fn rewrite_name(name: &str, prefix: &str) -> String {
    match name.find("model.") {
        Some(index) => {
            let mut out = String::with_capacity(name.len() + prefix.len());
            out.push_str(&name[..index]);
            out.push_str(prefix);
            out.push_str(&name[index + "model.".len()..]);
            out
        }
        None => name.to_string(),
    }
}

fn prefixed_name(name: &Option<NameFn>, prefix: &str) -> Option<NameFn> {
    name.as_ref().map(|name| {
        let name = name.clone();
        let prefix = prefix.to_string();
        Arc::new(move |layer: i64| rewrite_name(&name(layer), &prefix)) as NameFn
    })
}

fn prefixed_list(list: &Option<NameListFn>, prefix: &str) -> Option<NameListFn> {
    list.as_ref().map(|list| {
        let list = list.clone();
        let prefix = prefix.to_string();
        Arc::new(move |layer: i64| {
            list(layer)
                .iter()
                .map(|name| rewrite_name(name, &prefix))
                .collect()
        }) as NameListFn
    })
}

fn prefixed_output(output: &Option<OutputFn>, prefix: &str) -> Option<OutputFn> {
    output.as_ref().map(|output| {
        let output = output.clone();
        let prefix = prefix.to_string();
        Arc::new(move || {
            output()
                .iter()
                .map(|name| rewrite_name(name, &prefix))
                .collect()
        }) as OutputFn
    })
}

/// Rewrites every tensor name to live under `prefix` instead of `model.`.
/// Only the standard base fields are rewritten; the rest keep their templates.
pub fn prefix_arch_names(names: &mut ArchNames, prefix: &str) {
    names.embedding = rewrite_name(&names.embedding, prefix);
    names.output_norm = rewrite_name(&names.output_norm, prefix);
    names.output_candidates = prefixed_output(&names.output_candidates, prefix);
    names.attn_norm = prefixed_name(&names.attn_norm, prefix);
    names.ffn_norm = prefixed_name(&names.ffn_norm, prefix);
    names.attn_norm_candidates = prefixed_list(&names.attn_norm_candidates, prefix);
    names.ffn_norm_candidates = prefixed_list(&names.ffn_norm_candidates, prefix);
    names.post_attn_norm_candidates = prefixed_list(&names.post_attn_norm_candidates, prefix);
    names.post_ffn_norm_candidates = prefixed_list(&names.post_ffn_norm_candidates, prefix);
    names.q_norm_candidates = prefixed_list(&names.q_norm_candidates, prefix);
    names.k_norm_candidates = prefixed_list(&names.k_norm_candidates, prefix);
    names.wq = prefixed_name(&names.wq, prefix);
    names.wk = prefixed_name(&names.wk, prefix);
    names.wv = prefixed_name(&names.wv, prefix);
    names.wo = prefixed_name(&names.wo, prefix);
    names.attn_gate = prefixed_name(&names.attn_gate, prefix);
    names.wq_bias = prefixed_name(&names.wq_bias, prefix);
    names.wk_bias = prefixed_name(&names.wk_bias, prefix);
    names.wv_bias = prefixed_name(&names.wv_bias, prefix);
    names.ffn_up = prefixed_name(&names.ffn_up, prefix);
    names.ffn_gate = prefixed_name(&names.ffn_gate, prefix);
    names.ffn_down = prefixed_name(&names.ffn_down, prefix);
    names.ffn_gate_up = prefixed_name(&names.ffn_gate_up, prefix);
    names.short_conv_kernel = prefixed_name(&names.short_conv_kernel, prefix);
    names.short_conv_in_proj = prefixed_name(&names.short_conv_in_proj, prefix);
    names.short_conv_out_proj = prefixed_name(&names.short_conv_out_proj, prefix);
    names.per_layer_input_gate = prefixed_name(&names.per_layer_input_gate, prefix);
    names.per_layer_input_proj = prefixed_name(&names.per_layer_input_proj, prefix);
    names.post_per_layer_input_norm = prefixed_name(&names.post_per_layer_input_norm, prefix);
    names.layer_scalar = prefixed_name(&names.layer_scalar, prefix);
    names.altup_projection = prefixed_name(&names.altup_projection, prefix);
    names.altup_unembed_projection = prefixed_name(&names.altup_unembed_projection, prefix);
    names.altup_correct_output_scale = prefixed_name(&names.altup_correct_output_scale, prefix);
    names.altup_correction_coefs = prefixed_name(&names.altup_correction_coefs, prefix);
    names.altup_prediction_coefs = prefixed_name(&names.altup_prediction_coefs, prefix);
    names.altup_modality_router = prefixed_name(&names.altup_modality_router, prefix);
    names.altup_router_norm = prefixed_name(&names.altup_router_norm, prefix);
    names.laurel_left = prefixed_name(&names.laurel_left, prefix);
    names.laurel_right = prefixed_name(&names.laurel_right, prefix);
    names.laurel_post_norm = prefixed_name(&names.laurel_post_norm, prefix);
    names.moe_router = prefixed_name(&names.moe_router, prefix);
    names.moe_expert_bias = prefixed_name(&names.moe_expert_bias, prefix);
    names.moe_shared_up = prefixed_name(&names.moe_shared_up, prefix);
    names.moe_shared_gate = prefixed_name(&names.moe_shared_gate, prefix);
    names.moe_shared_down = prefixed_name(&names.moe_shared_down, prefix);
    names.moe_shared_output_gate = prefixed_name(&names.moe_shared_output_gate, prefix);
    names.moe_experts_gate_up = prefixed_name(&names.moe_experts_gate_up, prefix);
    names.moe_experts_down = prefixed_name(&names.moe_experts_down, prefix);
    names.delta_qkv_proj = prefixed_name(&names.delta_qkv_proj, prefix);
    names.delta_a_proj = prefixed_name(&names.delta_a_proj, prefix);
    names.delta_b_proj = prefixed_name(&names.delta_b_proj, prefix);
    names.delta_z_proj = prefixed_name(&names.delta_z_proj, prefix);
    names.delta_out_proj = prefixed_name(&names.delta_out_proj, prefix);
    names.delta_conv = prefixed_name(&names.delta_conv, prefix);
    names.delta_norm = prefixed_name(&names.delta_norm, prefix);
    names.delta_a_log = prefixed_name(&names.delta_a_log, prefix);
    names.delta_dt_bias = prefixed_name(&names.delta_dt_bias, prefix);
    names.mamba_in_proj = prefixed_name(&names.mamba_in_proj, prefix);
    names.mamba_out_proj = prefixed_name(&names.mamba_out_proj, prefix);
    names.mamba_conv = prefixed_name(&names.mamba_conv, prefix);
    names.mamba_norm = prefixed_name(&names.mamba_norm, prefix);
    names.mamba_conv_bias = prefixed_name(&names.mamba_conv_bias, prefix);
    names.mamba_a_log = prefixed_name(&names.mamba_a_log, prefix);
    names.mamba_d = prefixed_name(&names.mamba_d, prefix);
    names.mamba_dt_bias = prefixed_name(&names.mamba_dt_bias, prefix);
    names.per_layer_embedding = rewrite_name(&names.per_layer_embedding, prefix);
    names.per_layer_model_projection = rewrite_name(&names.per_layer_model_projection, prefix);
    names.per_layer_projection_norm = rewrite_name(&names.per_layer_projection_norm, prefix);
    if let Some(zaya) = names.zaya.as_mut() {
        zaya.input_hidden_states_scale = rewrite_name(&zaya.input_hidden_states_scale, prefix);
        zaya.input_hidden_states_bias = rewrite_name(&zaya.input_hidden_states_bias, prefix);
        zaya.v_proj_current = prefixed_name(&zaya.v_proj_current, prefix);
        zaya.v_proj_delayed = prefixed_name(&zaya.v_proj_delayed, prefix);
        zaya.conv_qk_depthwise_weight = prefixed_name(&zaya.conv_qk_depthwise_weight, prefix);
        zaya.conv_qk_depthwise_bias = prefixed_name(&zaya.conv_qk_depthwise_bias, prefix);
        zaya.conv_qk_grouped_weight = prefixed_name(&zaya.conv_qk_grouped_weight, prefix);
        zaya.conv_qk_grouped_bias = prefixed_name(&zaya.conv_qk_grouped_bias, prefix);
        zaya.qk_norm_temp = prefixed_name(&zaya.qk_norm_temp, prefix);
        zaya.post_attn_hidden_scale = prefixed_name(&zaya.post_attn_hidden_scale, prefix);
        zaya.post_attn_hidden_bias = prefixed_name(&zaya.post_attn_hidden_bias, prefix);
        zaya.post_attn_residual_scale = prefixed_name(&zaya.post_attn_residual_scale, prefix);
        zaya.post_attn_residual_bias = prefixed_name(&zaya.post_attn_residual_bias, prefix);
        zaya.post_mlp_hidden_scale = prefixed_name(&zaya.post_mlp_hidden_scale, prefix);
        zaya.post_mlp_hidden_bias = prefixed_name(&zaya.post_mlp_hidden_bias, prefix);
        zaya.post_mlp_residual_scale = prefixed_name(&zaya.post_mlp_residual_scale, prefix);
        zaya.post_mlp_residual_bias = prefixed_name(&zaya.post_mlp_residual_bias, prefix);
        zaya.router_down_weight = prefixed_name(&zaya.router_down_weight, prefix);
        zaya.router_down_bias = prefixed_name(&zaya.router_down_bias, prefix);
        zaya.router_states_scale = prefixed_name(&zaya.router_states_scale, prefix);
        zaya.router_mlp_norm = prefixed_name(&zaya.router_mlp_norm, prefix);
        zaya.router_mlp_fc1_weight = prefixed_name(&zaya.router_mlp_fc1_weight, prefix);
        zaya.router_mlp_fc1_bias = prefixed_name(&zaya.router_mlp_fc1_bias, prefix);
        zaya.router_mlp_fc2_weight = prefixed_name(&zaya.router_mlp_fc2_weight, prefix);
        zaya.router_mlp_fc2_bias = prefixed_name(&zaya.router_mlp_fc2_bias, prefix);
        zaya.router_mlp_out_proj = prefixed_name(&zaya.router_mlp_out_proj, prefix);
        zaya.router_balancing_biases = prefixed_name(&zaya.router_balancing_biases, prefix);
    }
}

// ---- Inkling-2-Mini ----

/// Inkling-2-Mini (`inkling2_loop`): a looped MoE decoder with block attention
/// residuals, no RoPE, and per-pass caches.
///
/// [`ArchNames`] maps the tensors the common layer shape can name; the full
/// set lives in the inventory ([`crate::inkling::InklingInventory`]), which
/// the loader validates before any weight is read. Names come from the
/// published checkpoint:
///
/// - `attn_res.{attn,mlp}_queries.N`, `attn_res.output_query`
/// - `layers.N.attn.{wr_du,rel_logits_proj.proj,attn_sink_proj.weight}`
/// - `layers.N.attn.{q,rel}_l2_clip.scale`, `attn.{k,v}_sconv.*`, `attn_sconv`, `mlp_sconv`
/// - `layers.N.{q,k,v}_input_norm.weight` (full layers)
/// - `layers.6..17.controllers.{attn,k,v,mlp}.{down,forget,gain}_weight`
pub fn inkling2_spec() -> ArchSpec {
    ArchSpec {
        name: "inkling2_loop".to_string(),
        has_qk_norm: false,
        scaleless_embed_norm: false,
        scaleless_qk_norm: false,
        use_layer_types: true,
        rope_local_only: false,
        no_rope: true,
        zero_tail_partial_rope: false,
        inventory: Some(Arc::new(crate::inkling::InklingInventory)),
        blocks: BlockSource::Decoder,
        prediction: None,
        moe_expert_layout: MoEExpertLayout::Interleaved,
        moe_activation: MoEActivationKind::SoftcappedSwiglu,
        moe_router_score: RouterScoreKind::ExactSigmoid,
        moe_router_norm_eps: 0.0,
        names: ArchNames {
            embedding: "model.llm.embed.weight".to_string(),
            embedding_norm: "model.llm.embed_norm.weight".to_string(),
            output_norm: "model.llm.norm.weight".to_string(),
            output_candidates: outputs(&["model.llm.unembed.weight"]),
            attn_norm: n("model.llm.layers.%d.attn_norm.weight"),
            ffn_norm: n("model.llm.layers.%d.mlp_norm.weight"),
            attn_norm_candidates: empty_list(),
            ffn_norm_candidates: nl("model.llm.layers.%d.mlp_norm.weight"),
            q_norm_candidates: empty_list(),
            k_norm_candidates: empty_list(),
            wq: n("model.llm.layers.%d.attn.wq_du.weight"),
            wk: n("model.llm.layers.%d.attn.wk_dv.weight"),
            wv: n("model.llm.layers.%d.attn.wv_dv.weight"),
            wo: n("model.llm.layers.%d.attn.wo_ud.weight"),
            attn_gate: n("model.llm.layers.%d.attn.gate_attn.weight"),
            moe_router: n("model.llm.layers.%d.mlp.gate.weight"),
            moe_expert_bias: n("model.llm.layers.%d.mlp.gate.bias"),
            moe_experts_gate_up: n("model.llm.layers.%d.mlp.experts.w13_weight"),
            moe_experts_down: n("model.llm.layers.%d.mlp.experts.w2_weight"),
            inkling: Some(InklingNames {
                block_residual_attn: n("model.llm.attn_res.attn_queries.%d"),
                block_residual_ffn: n("model.llm.attn_res.mlp_queries.%d"),
                attention_residual_output: "model.llm.attn_res.output_query".to_string(),
                q_input_norm: n("model.llm.layers.%d.q_input_norm.weight"),
                key_input_norm: n("model.llm.layers.%d.k_input_norm.weight"),
                value_input_norm: n("model.llm.layers.%d.v_input_norm.weight"),
                rel_bias_w: n("model.llm.layers.%d.attn.wr_du.weight"),
                rel_bias_clip: n("model.llm.layers.%d.attn.rel_l2_clip.scale"),
                rel_bias_proj: n("model.llm.layers.%d.attn.rel_logits_proj.proj"),
                attn_sink: n("model.llm.layers.%d.attn.attn_sink_proj.weight"),
                q_l2_clip: n("model.llm.layers.%d.attn.q_l2_clip.scale"),
                key_conv: n("model.llm.layers.%d.attn.k_sconv.weight"),
                key_conv_static: n("model.llm.layers.%d.attn.k_sconv.static_w"),
                key_conv_proj: n("model.llm.layers.%d.attn.k_sconv.weight_proj"),
                value_conv: n("model.llm.layers.%d.attn.v_sconv.weight"),
                value_conv_static: n("model.llm.layers.%d.attn.v_sconv.static_w"),
                value_conv_proj: n("model.llm.layers.%d.attn.v_sconv.weight_proj"),
                post_attn_conv: n("model.llm.layers.%d.attn_sconv.weight"),
                post_ffn_conv: n("model.llm.layers.%d.mlp_sconv.weight"),
                controller_down: ng("model.llm.layers.%d.controllers.%s.down_weight"),
                controller_forget: ng("model.llm.layers.%d.controllers.%s.forget_weight"),
                controller_gain: ng("model.llm.layers.%d.controllers.%s.gain_weight"),
                middle_cycle_queries: "model.llm.middle_cycle_cross_pass_queries".to_string(),
                middle_cycle_kv_queries: "model.llm.middle_cycle_cross_pass_kv_queries".to_string(),
            }),
            ..ArchNames::default()
        },
    }
}

// ---- Nemotron-Labs-Sigma ----

/// Nemotron-Labs-Sigma: a pre-norm decoder named `encoder.*`, plus a diffusion
/// head. `ar_head.weight` (distill-spec only) is the autoregressive output
/// projection; `diffusion_head.weight` is the fallback so the base and instruct
/// containers load, and the diffusion path reads the head by name regardless.
pub fn nemotron_labs_sigma_spec() -> ArchSpec {
    ArchSpec {
        name: "nemotron_labs_sigma".to_string(),
        names: ArchNames {
            embedding: "encoder.embed_tokens.weight".to_string(),
            output_norm: "encoder.norm.weight".to_string(),
            output_candidates: outputs(&["ar_head.weight", "diffusion_head.weight"]),
            attn_norm: n("encoder.layers.%d.input_layernorm.weight"),
            ffn_norm: n("encoder.layers.%d.post_attention_layernorm.weight"),
            attn_norm_candidates: nl("encoder.layers.%d.input_layernorm.weight"),
            ffn_norm_candidates: nl("encoder.layers.%d.post_attention_layernorm.weight"),
            q_norm_candidates: empty_list(),
            k_norm_candidates: empty_list(),
            wq: n("encoder.layers.%d.self_attn.q_proj.weight"),
            wk: n("encoder.layers.%d.self_attn.k_proj.weight"),
            wv: n("encoder.layers.%d.self_attn.v_proj.weight"),
            wo: n("encoder.layers.%d.self_attn.o_proj.weight"),
            ffn_up: n("encoder.layers.%d.mlp.up_proj.weight"),
            ffn_gate: n("encoder.layers.%d.mlp.gate_proj.weight"),
            ffn_down: n("encoder.layers.%d.mlp.down_proj.weight"),
            ..ArchNames::default()
        },
        ..ArchSpec::default()
    }
}

// ---- Granite ----

/// GraniteMoeHybrid: attention layers with a shared fused gate+up MLP.
pub fn granite_moe_hybrid_spec() -> ArchSpec {
    ArchSpec {
        name: "granitemoehybrid".to_string(),
        names: ArchNames {
            embedding: "model.embed_tokens.weight".to_string(),
            output_norm: "model.norm.weight".to_string(),
            output_candidates: standard_outputs(),
            attn_norm: n("model.layers.%d.input_layernorm.weight"),
            ffn_norm: n("model.layers.%d.post_attention_layernorm.weight"),
            wq: n("model.layers.%d.self_attn.q_proj.weight"),
            wk: n("model.layers.%d.self_attn.k_proj.weight"),
            wv: n("model.layers.%d.self_attn.v_proj.weight"),
            wo: n("model.layers.%d.self_attn.o_proj.weight"),
            ffn_gate_up: n("model.layers.%d.shared_mlp.input_linear.weight"),
            ffn_down: n("model.layers.%d.shared_mlp.output_linear.weight"),
            ..ArchNames::default()
        },
        ..ArchSpec::default()
    }
}

/// IBM Granite naming with fallback norm names.
pub fn granite_spec() -> ArchSpec {
    ArchSpec {
        name: "granite".to_string(),
        names: ArchNames {
            embedding: "model.embed_tokens.weight".to_string(),
            output_norm: "model.norm.weight".to_string(),
            output_candidates: standard_outputs(),
            attn_norm: n("model.layers.%d.input_layernorm.weight"),
            ffn_norm: n("model.layers.%d.post_attention_layernorm.weight"),
            attn_norm_candidates: nl2(
                "model.layers.%d.input_layernorm.weight",
                "model.layers.%d.attn_norm.weight",
            ),
            ffn_norm_candidates: nl2(
                "model.layers.%d.post_attention_layernorm.weight",
                "model.layers.%d.ffn_norm.weight",
            ),
            q_norm_candidates: empty_list(),
            k_norm_candidates: empty_list(),
            wq: n("model.layers.%d.self_attn.q_proj.weight"),
            wk: n("model.layers.%d.self_attn.k_proj.weight"),
            wv: n("model.layers.%d.self_attn.v_proj.weight"),
            wo: n("model.layers.%d.self_attn.o_proj.weight"),
            ffn_up: n("model.layers.%d.mlp.up_proj.weight"),
            ffn_gate: n("model.layers.%d.mlp.gate_proj.weight"),
            ffn_down: n("model.layers.%d.mlp.down_proj.weight"),
            ..ArchNames::default()
        },
        ..ArchSpec::default()
    }
}

// ---- Gemma ----

/// Gemma (v1) naming.
pub fn gemma_spec() -> ArchSpec {
    ArchSpec {
        name: "gemma".to_string(),
        has_qk_norm: true,
        names: ArchNames {
            embedding: "model.embed_tokens.weight".to_string(),
            output_norm: "model.norm.weight".to_string(),
            output_candidates: standard_outputs(),
            attn_norm: n("model.layers.%d.input_layernorm.weight"),
            ffn_norm: n("model.layers.%d.post_attention_layernorm.weight"),
            attn_norm_candidates: nl("model.layers.%d.input_layernorm.weight"),
            ffn_norm_candidates: nl("model.layers.%d.post_attention_layernorm.weight"),
            q_norm_candidates: nl2(
                "model.layers.%d.self_attn.q_norm.weight",
                "model.layers.%d.self_attn.q_layernorm.weight",
            ),
            k_norm_candidates: nl2(
                "model.layers.%d.self_attn.k_norm.weight",
                "model.layers.%d.self_attn.k_layernorm.weight",
            ),
            wq: n("model.layers.%d.self_attn.q_proj.weight"),
            wk: n("model.layers.%d.self_attn.k_proj.weight"),
            wv: n("model.layers.%d.self_attn.v_proj.weight"),
            wo: n("model.layers.%d.self_attn.o_proj.weight"),
            ffn_up: n("model.layers.%d.mlp.up_proj.weight"),
            ffn_gate: n("model.layers.%d.mlp.gate_proj.weight"),
            ffn_down: n("model.layers.%d.mlp.down_proj.weight"),
            ..ArchNames::default()
        },
        ..ArchSpec::default()
    }
}

/// Gemma3 text decoder naming.
pub fn gemma3_spec() -> ArchSpec {
    ArchSpec {
        name: "gemma3_text".to_string(),
        has_qk_norm: true,
        names: ArchNames {
            embedding: "model.embed_tokens.weight".to_string(),
            output_norm: "model.norm.weight".to_string(),
            output_candidates: standard_outputs(),
            attn_norm: n("model.layers.%d.input_layernorm.weight"),
            ffn_norm: n("model.layers.%d.pre_feedforward_layernorm.weight"),
            attn_norm_candidates: nl("model.layers.%d.input_layernorm.weight"),
            ffn_norm_candidates: nl("model.layers.%d.pre_feedforward_layernorm.weight"),
            post_attn_norm_candidates: nl("model.layers.%d.post_attention_layernorm.weight"),
            post_ffn_norm_candidates: nl("model.layers.%d.post_feedforward_layernorm.weight"),
            q_norm_candidates: nl2(
                "model.layers.%d.self_attn.q_norm.weight",
                "model.layers.%d.self_attn.q_layernorm.weight",
            ),
            k_norm_candidates: nl2(
                "model.layers.%d.self_attn.k_norm.weight",
                "model.layers.%d.self_attn.k_layernorm.weight",
            ),
            wq: n("model.layers.%d.self_attn.q_proj.weight"),
            wk: n("model.layers.%d.self_attn.k_proj.weight"),
            wv: n("model.layers.%d.self_attn.v_proj.weight"),
            wo: n("model.layers.%d.self_attn.o_proj.weight"),
            ffn_up: n("model.layers.%d.mlp.up_proj.weight"),
            ffn_gate: n("model.layers.%d.mlp.gate_proj.weight"),
            ffn_down: n("model.layers.%d.mlp.down_proj.weight"),
            ..ArchNames::default()
        },
        ..ArchSpec::default()
    }
}

/// Gemma3 multimodal (`Gemma3ForConditionalGeneration`) naming.
pub fn gemma3_conditional_spec() -> ArchSpec {
    const P: &str = "language_model.model.";
    ArchSpec {
        name: "gemma3_text".to_string(),
        has_qk_norm: true,
        names: ArchNames {
            embedding: format!("{P}embed_tokens.weight"),
            output_norm: format!("{P}norm.weight"),
            output_candidates: outputs(&[
                "language_model.lm_head.weight",
                "language_model.model.embed_tokens.weight",
            ]),
            attn_norm: ns(format!("{P}layers.%d.input_layernorm.weight")),
            ffn_norm: ns(format!("{P}layers.%d.pre_feedforward_layernorm.weight")),
            attn_norm_candidates: nl(format!("{P}layers.%d.input_layernorm.weight")),
            ffn_norm_candidates: nl(format!("{P}layers.%d.pre_feedforward_layernorm.weight")),
            post_attn_norm_candidates: nl(format!("{P}layers.%d.post_attention_layernorm.weight")),
            post_ffn_norm_candidates: nl(format!("{P}layers.%d.post_feedforward_layernorm.weight")),
            q_norm_candidates: nl2(
                format!("{P}layers.%d.self_attn.q_norm.weight"),
                format!("{P}layers.%d.self_attn.q_layernorm.weight"),
            ),
            k_norm_candidates: nl2(
                format!("{P}layers.%d.self_attn.k_norm.weight"),
                format!("{P}layers.%d.self_attn.k_layernorm.weight"),
            ),
            wq: ns(format!("{P}layers.%d.self_attn.q_proj.weight")),
            wk: ns(format!("{P}layers.%d.self_attn.k_proj.weight")),
            wv: ns(format!("{P}layers.%d.self_attn.v_proj.weight")),
            wo: ns(format!("{P}layers.%d.self_attn.o_proj.weight")),
            ffn_up: ns(format!("{P}layers.%d.mlp.up_proj.weight")),
            ffn_gate: ns(format!("{P}layers.%d.mlp.gate_proj.weight")),
            ffn_down: ns(format!("{P}layers.%d.mlp.down_proj.weight")),
            ..ArchNames::default()
        },
        ..ArchSpec::default()
    }
}

/// Gemma4 naming under `model.language_model.`, with per-layer inputs,
/// AltUp-style scalars and the fused expert tensors.
pub fn gemma4_spec() -> ArchSpec {
    const P: &str = "model.language_model.";
    ArchSpec {
        name: "gemma4".to_string(),
        has_qk_norm: true,
        use_layer_types: true,
        names: ArchNames {
            embedding: format!("{P}embed_tokens.weight"),
            output_norm: format!("{P}norm.weight"),
            output_candidates: outputs(&[
                "model.language_model.lm_head.weight",
                "model.language_model.embed_tokens.weight",
            ]),
            attn_norm: ns(format!("{P}layers.%d.input_layernorm.weight")),
            ffn_norm: ns(format!("{P}layers.%d.pre_feedforward_layernorm.weight")),
            attn_norm_candidates: nl(format!("{P}layers.%d.input_layernorm.weight")),
            ffn_norm_candidates: nl(format!("{P}layers.%d.pre_feedforward_layernorm.weight")),
            post_attn_norm_candidates: nl(format!("{P}layers.%d.post_attention_layernorm.weight")),
            post_ffn_norm_candidates: nl(format!("{P}layers.%d.post_feedforward_layernorm.weight")),
            q_norm_candidates: nl2(
                format!("{P}layers.%d.self_attn.q_norm.weight"),
                format!("{P}layers.%d.self_attn.q_layernorm.weight"),
            ),
            k_norm_candidates: nl2(
                format!("{P}layers.%d.self_attn.k_norm.weight"),
                format!("{P}layers.%d.self_attn.k_layernorm.weight"),
            ),
            wq: ns(format!("{P}layers.%d.self_attn.q_proj.weight")),
            wk: ns(format!("{P}layers.%d.self_attn.k_proj.weight")),
            wv: ns(format!("{P}layers.%d.self_attn.v_proj.weight")),
            wo: ns(format!("{P}layers.%d.self_attn.o_proj.weight")),
            ffn_up: ns(format!("{P}layers.%d.mlp.up_proj.weight")),
            ffn_gate: ns(format!("{P}layers.%d.mlp.gate_proj.weight")),
            ffn_down: ns(format!("{P}layers.%d.mlp.down_proj.weight")),
            per_layer_embedding: format!("{P}embed_tokens_per_layer.weight"),
            per_layer_model_projection: format!("{P}per_layer_model_projection.weight"),
            per_layer_projection_norm: format!("{P}per_layer_projection_norm.weight"),
            per_layer_input_gate: ns(format!("{P}layers.%d.per_layer_input_gate.weight")),
            per_layer_input_proj: ns(format!("{P}layers.%d.per_layer_projection.weight")),
            post_per_layer_input_norm: ns(format!("{P}layers.%d.post_per_layer_input_norm.weight")),
            layer_scalar: ns(format!("{P}layers.%d.layer_scalar")),
            gemma4_router_proj: ns(format!("{P}layers.%d.router.proj.weight")),
            gemma4_router_scale: ns(format!("{P}layers.%d.router.scale")),
            gemma4_router_per_expert_scale: ns(format!("{P}layers.%d.router.per_expert_scale")),
            gemma4_experts_gate_up: ns(format!("{P}layers.%d.experts.gate_up_proj")),
            gemma4_experts_down: ns(format!("{P}layers.%d.experts.down_proj")),
            gemma4_pre_ffn_norm2: ns(format!("{P}layers.%d.pre_feedforward_layernorm_2.weight")),
            gemma4_post_ffn_norm1: ns(format!("{P}layers.%d.post_feedforward_layernorm_1.weight")),
            gemma4_post_ffn_norm2: ns(format!("{P}layers.%d.post_feedforward_layernorm_2.weight")),
            ..ArchNames::default()
        },
        ..ArchSpec::default()
    }
}

/// Gemma 3n naming: per-layer inputs, AltUp and Laurel tensors.
pub fn gemma3n_spec() -> ArchSpec {
    const P: &str = "model.language_model.";
    ArchSpec {
        name: "gemma3n_text".to_string(),
        has_qk_norm: true,
        use_layer_types: true,
        names: ArchNames {
            embedding: format!("{P}embed_tokens.weight"),
            output_norm: format!("{P}norm.weight"),
            output_candidates: outputs(&[
                "model.language_model.lm_head.weight",
                "lm_head.weight",
                "model.language_model.embed_tokens.weight",
            ]),
            attn_norm: ns(format!("{P}layers.%d.input_layernorm.weight")),
            ffn_norm: ns(format!("{P}layers.%d.pre_feedforward_layernorm.weight")),
            attn_norm_candidates: nl(format!("{P}layers.%d.input_layernorm.weight")),
            ffn_norm_candidates: nl(format!("{P}layers.%d.pre_feedforward_layernorm.weight")),
            post_attn_norm_candidates: nl(format!("{P}layers.%d.post_attention_layernorm.weight")),
            post_ffn_norm_candidates: nl(format!("{P}layers.%d.post_feedforward_layernorm.weight")),
            q_norm_candidates: nl(format!("{P}layers.%d.self_attn.q_norm.weight")),
            k_norm_candidates: nl(format!("{P}layers.%d.self_attn.k_norm.weight")),
            wq: ns(format!("{P}layers.%d.self_attn.q_proj.weight")),
            wk: ns(format!("{P}layers.%d.self_attn.k_proj.weight")),
            wv: ns(format!("{P}layers.%d.self_attn.v_proj.weight")),
            wo: ns(format!("{P}layers.%d.self_attn.o_proj.weight")),
            ffn_up: ns(format!("{P}layers.%d.mlp.up_proj.weight")),
            ffn_gate: ns(format!("{P}layers.%d.mlp.gate_proj.weight")),
            ffn_down: ns(format!("{P}layers.%d.mlp.down_proj.weight")),
            per_layer_embedding: format!("{P}embed_tokens_per_layer.weight"),
            per_layer_model_projection: format!("{P}per_layer_model_projection.weight"),
            per_layer_projection_norm: format!("{P}per_layer_projection_norm.weight"),
            per_layer_input_gate: ns(format!("{P}layers.%d.per_layer_input_gate.weight")),
            per_layer_input_proj: ns(format!("{P}layers.%d.per_layer_projection.weight")),
            post_per_layer_input_norm: ns(format!("{P}layers.%d.post_per_layer_input_norm.weight")),
            altup_projection: ns(format!("{P}altup_projections.%d.weight")),
            altup_unembed_projection: ns(format!("{P}altup_unembed_projections.%d.weight")),
            altup_correct_output_scale: ns(format!("{P}layers.%d.altup.correct_output_scale")),
            altup_correction_coefs: ns(format!("{P}layers.%d.altup.correction_coefs.weight")),
            altup_prediction_coefs: ns(format!("{P}layers.%d.altup.prediction_coefs.weight")),
            altup_modality_router: ns(format!("{P}layers.%d.altup.modality_router.weight")),
            altup_router_norm: ns(format!("{P}layers.%d.altup.router_norm.weight")),
            laurel_left: ns(format!("{P}layers.%d.laurel.linear_left.weight")),
            laurel_right: ns(format!("{P}layers.%d.laurel.linear_right.weight")),
            laurel_post_norm: ns(format!("{P}layers.%d.laurel.post_laurel_norm.weight")),
            ..ArchNames::default()
        },
        ..ArchSpec::default()
    }
}

// ---- AFMoE ----

/// AFMoE naming: attention, MoE experts and the shared-expert branch.
pub fn afmoe_spec() -> ArchSpec {
    ArchSpec {
        name: "afmoe".to_string(),
        has_qk_norm: true,
        rope_local_only: true,
        names: ArchNames {
            embedding: "model.embed_tokens.weight".to_string(),
            output_norm: "model.norm.weight".to_string(),
            output_candidates: standard_outputs(),
            attn_norm_candidates: nl("model.layers.%d.input_layernorm.weight"),
            post_attn_norm_candidates: nl("model.layers.%d.post_attention_layernorm.weight"),
            ffn_norm_candidates: nl("model.layers.%d.pre_mlp_layernorm.weight"),
            post_ffn_norm_candidates: nl("model.layers.%d.post_mlp_layernorm.weight"),
            q_norm_candidates: nl("model.layers.%d.self_attn.q_norm.weight"),
            k_norm_candidates: nl("model.layers.%d.self_attn.k_norm.weight"),
            wq: n("model.layers.%d.self_attn.q_proj.weight"),
            wk: n("model.layers.%d.self_attn.k_proj.weight"),
            wv: n("model.layers.%d.self_attn.v_proj.weight"),
            wo: n("model.layers.%d.self_attn.o_proj.weight"),
            attn_gate: n("model.layers.%d.self_attn.gate_proj.weight"),
            ffn_up: n("model.layers.%d.mlp.up_proj.weight"),
            ffn_gate: n("model.layers.%d.mlp.gate_proj.weight"),
            ffn_down: n("model.layers.%d.mlp.down_proj.weight"),
            moe_router: n("model.layers.%d.mlp.router.gate.weight"),
            moe_expert_bias: n("model.layers.%d.mlp.expert_bias"),
            moe_shared_up: n("model.layers.%d.mlp.shared_experts.up_proj.weight"),
            moe_shared_gate: n("model.layers.%d.mlp.shared_experts.gate_proj.weight"),
            moe_shared_down: n("model.layers.%d.mlp.shared_experts.down_proj.weight"),
            moe_expert_up: n2("model.layers.%d.mlp.experts.%d.up_proj.weight"),
            moe_expert_gate: n2("model.layers.%d.mlp.experts.%d.gate_proj.weight"),
            moe_expert_down: n2("model.layers.%d.mlp.experts.%d.down_proj.weight"),
            ..ArchNames::default()
        },
        ..ArchSpec::default()
    }
}

// ---- ZAYA ----

/// ZAYA1 / ZAYA1.5-8B-Diffusion (`model_type: "zaya"`): Compressed
/// Convolutional Attention (CCA), per-sublayer affine residual scaling,
/// cross-layer EDA MLP router with top-1 skip expert, stacked-halves SiLU MoE
/// experts, and optional self-speculative diffusion draft heads.
pub fn zaya_spec() -> ArchSpec {
    ArchSpec {
        name: "zaya".to_string(),
        has_qk_norm: false,
        scaleless_embed_norm: false,
        scaleless_qk_norm: false,
        use_layer_types: true,
        moe_expert_layout: MoEExpertLayout::StackedHalves,
        moe_activation: MoEActivationKind::Silu,
        moe_router_score: RouterScoreKind::Softmax,
        moe_router_norm_eps: 0.0,
        names: ArchNames {
            embedding: "model.embed_tokens.weight".to_string(),
            output_norm: "model.norm.weight".to_string(),
            output_candidates: standard_outputs(),
            attn_norm: n("model.layers.%d.input_layernorm.weight"),
            ffn_norm: n("model.layers.%d.post_attention_layernorm.weight"),
            attn_norm_candidates: nl("model.layers.%d.input_layernorm.weight"),
            ffn_norm_candidates: nl("model.layers.%d.post_attention_layernorm.weight"),
            q_norm_candidates: empty_list(),
            k_norm_candidates: empty_list(),
            wq: n("model.layers.%d.self_attn.qkv_proj.q_proj.weight"),
            wk: n("model.layers.%d.self_attn.qkv_proj.k_proj.weight"),
            wo: n("model.layers.%d.self_attn.o_proj.weight"),
            moe_experts_gate_up: n("model.layers.%d.mlp.experts.gate_up_proj"),
            moe_experts_down: n("model.layers.%d.mlp.experts.down_proj"),
            zaya: Some(ZayaNames {
                input_hidden_states_scale: "model.input_hidden_states_scale".to_string(),
                input_hidden_states_bias: "model.input_hidden_states_bias".to_string(),
                v_proj_current: n("model.layers.%d.self_attn.qkv_proj.v_proj_current.weight"),
                v_proj_delayed: n("model.layers.%d.self_attn.qkv_proj.v_proj_delayed.weight"),
                conv_qk_depthwise_weight: n(
                    "model.layers.%d.self_attn.qkv_proj.conv_qk_depthwise.weight",
                ),
                conv_qk_depthwise_bias: n(
                    "model.layers.%d.self_attn.qkv_proj.conv_qk_depthwise.bias",
                ),
                conv_qk_grouped_weight: n(
                    "model.layers.%d.self_attn.qkv_proj.conv_qk_grouped.weight",
                ),
                conv_qk_grouped_bias: n("model.layers.%d.self_attn.qkv_proj.conv_qk_grouped.bias"),
                qk_norm_temp: n("model.layers.%d.self_attn.qk_norm.temp"),
                post_attn_hidden_scale: n(
                    "model.layers.%d.post_attention_residual_scale.hidden_states_scale",
                ),
                post_attn_hidden_bias: n(
                    "model.layers.%d.post_attention_residual_scale.hidden_states_bias",
                ),
                post_attn_residual_scale: n(
                    "model.layers.%d.post_attention_residual_scale.residual_scale",
                ),
                post_attn_residual_bias: n(
                    "model.layers.%d.post_attention_residual_scale.residual_bias",
                ),
                post_mlp_hidden_scale: n(
                    "model.layers.%d.post_mlp_residual_scale.hidden_states_scale",
                ),
                post_mlp_hidden_bias: n(
                    "model.layers.%d.post_mlp_residual_scale.hidden_states_bias",
                ),
                post_mlp_residual_scale: n(
                    "model.layers.%d.post_mlp_residual_scale.residual_scale",
                ),
                post_mlp_residual_bias: n("model.layers.%d.post_mlp_residual_scale.residual_bias"),
                router_down_weight: n("model.layers.%d.mlp.gate.down_proj.weight"),
                router_down_bias: n("model.layers.%d.mlp.gate.down_proj.bias"),
                router_states_scale: n("model.layers.%d.mlp.gate.router_states_scale"),
                router_mlp_norm: n("model.layers.%d.mlp.gate.router_mlp.norm.weight"),
                router_mlp_fc1_weight: n("model.layers.%d.mlp.gate.router_mlp.fc1.weight"),
                router_mlp_fc1_bias: n("model.layers.%d.mlp.gate.router_mlp.fc1.bias"),
                router_mlp_fc2_weight: n("model.layers.%d.mlp.gate.router_mlp.fc2.weight"),
                router_mlp_fc2_bias: n("model.layers.%d.mlp.gate.router_mlp.fc2.bias"),
                router_mlp_out_proj: n("model.layers.%d.mlp.gate.router_mlp.out_proj.weight"),
                router_balancing_biases: n("model.layers.%d.mlp.gate.balancing_biases"),
                diffusion_output_layer: "diffusion_output_layer.weight".to_string(),
                diffusion_markov_w1: "diffusion_markov_head.w1".to_string(),
                diffusion_markov_w2: "diffusion_markov_head.w2".to_string(),
            }),
            ..ArchNames::default()
        },
        ..ArchSpec::default()
    }
}

/// Muse Glimmer 1.5 text backbone under `model.language_model.*`.
pub fn muse_glimmer_spec() -> ArchSpec {
    const P: &str = "model.language_model.";
    ArchSpec {
        name: "muse_glimmer".to_string(),
        has_qk_norm: false,
        scaleless_embed_norm: true,
        scaleless_qk_norm: true,
        use_layer_types: true,
        names: ArchNames {
            embedding: format!("{P}embed_tokens.weight"),
            output_norm: format!("{P}norm.weight"),
            output_candidates: outputs(&[
                "lm_head.weight",
                "model.language_model.embed_tokens.weight",
            ]),
            attn_norm: ns(format!("{P}layers.%d.input_layernorm.weight")),
            ffn_norm: ns(format!("{P}layers.%d.pre_feedforward_layernorm.weight")),
            attn_norm_candidates: nl(format!("{P}layers.%d.input_layernorm.weight")),
            ffn_norm_candidates: nl(format!("{P}layers.%d.pre_feedforward_layernorm.weight")),
            post_attn_norm_candidates: nl(format!("{P}layers.%d.post_attention_layernorm.weight")),
            post_ffn_norm_candidates: nl(format!("{P}layers.%d.post_feedforward_layernorm.weight")),
            wq: ns(format!("{P}layers.%d.self_attn.q_proj.weight")),
            wk: ns(format!("{P}layers.%d.self_attn.k_proj.weight")),
            wv: ns(format!("{P}layers.%d.self_attn.v_proj.weight")),
            wo: ns(format!("{P}layers.%d.self_attn.o_proj.weight")),
            attn_gate: ns(format!("{P}layers.%d.self_attn.gate_proj.weight")),
            ffn_gate: ns(format!("{P}layers.%d.mlp.gate_proj.weight")),
            ffn_up: ns(format!("{P}layers.%d.mlp.up_proj.weight")),
            ffn_down: ns(format!("{P}layers.%d.mlp.down_proj.weight")),
            ..ArchNames::default()
        },
        ..ArchSpec::default()
    }
}
