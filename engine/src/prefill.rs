//! Batched prompt prefill for the dense and LFM2/LFM3-hybrid decoders.
//!
//! Two invariants are preserved:
//!
//! - The support gate is evaluated against the whole prompt before the first
//!   KV store, so a refusal is always reversible and the caller can fall back
//!   to the per-token path. Everything the gate refuses takes that path; the
//!   decision is recorded in [`crate::forward::Model::prefill_stats`] and
//!   counted by [`crate::forward::Model::prefill_fallback_count`].
//! - Each chunk runs the same projection dispatcher: small-batch BF16,
//!   cached/packed 4-bit quantized GEMM, the tiled `gemm_par_wt`, or one
//!   matvec per row. The BF16 output changes in the last bits above the
//!   16-row small-batch threshold because the two kernels order one output's
//!   sum differently; that threshold behaviour is preserved.
//!
//! `Scratch` is sized once from the chunk capacity when the model is built;
//! one chunk reuses it for every position.
//!
//! Attention inside a chunk runs tiled ([`attend_rows`]): rows of consecutive
//! positions share one K-row conversion and one V-row read, and tiles run in
//! parallel over the same physical-core-capped rayon pool the kernels use. A
//! chunk that wraps the attention ring keeps the per-row store-and-attend order
//! the sequential path uses, because a later row's store can overwrite a slot an
//! earlier row still reads.

use std::cell::RefCell;

use mantle_kernels::cpu;
use mantle_kernels::gemm::bf16::{Bf16Mat, SMALL_BATCH_MAX_ROWS, matmat_bf16, matmat_bf16_serial};
use mantle_kernels::gemm::gemm::{
    MatMut, MatRef, WeightRef, gemm_par_wt, gemm_wt_serial, select_gemm_config,
};
use mantle_kernels::gemm::quant::{
    can_batch_quant, matmat_quant, matmat_quant_pair, matmat_quant_serial,
};
use mantle_ops::attn::prefill::{MAX_TILE_ROWS, run_attn_prefill, run_attn_prefill_slice};
use mantle_ops::attn::{AttnContext, run_attn_heads};
use mantle_ops::elementwise::add;
use mantle_ops::fastmath::{gelu_vec, silu_vec};
use mantle_ops::norm::rms_norm;
use mantle_ops::softmax::softmax;
use mantle_ops::streams::stream_write_back;
use mcf::DType;
use rayon::prelude::*;

use crate::batch_decode::SequenceState;
use crate::d1::{DecisionMask, SlotReadout, visible_key_ranges};
use crate::forward::streams::{MixRows, Sublayer, mix_read_rows};
use crate::forward::{
    ForwardConfig, ForwardError, Model, RopeDecode, STREAMS_REFUSED, Scratch, add_residual,
    apply_attn_output_gate, apply_mrope_checked, apply_rope_checked, build_attn_ctx, bytes_as_f32,
    effective_rope_pos, embed_row, finish_logits, head_norm, matvec, quant_mat_for_batch,
    residual_scale, scale_embeddings, shape_error, split_fused_q_gate,
};
use crate::kv::AttnCache;
use crate::model::Mat;
use crate::runtime::{HeadInput, HiddenTaps, Instance, Layer, LoadedVec, Residual, Weight};

/// Prompt positions one chunk processes.
///
/// A larger chunk streams each weight fewer times, which is what the wide
/// projections in a prefill are bound by. Measured on LFM3-1.7B at a 264-token
/// prompt: 256 rows gives 69.83 BF16 and 86.70 Q8 prefill tokens/s against
/// 55.61 and 78.18 at 64 rows. Memory is the trade: the row-major `Scratch`
/// costs `4 * rows * (3 * ffn + 11 * hidden)` bytes, about 55 MiB at 256 rows
/// on a 10240-wide FFN.
const DEFAULT_MAX_BATCH: usize = 256;
const MAX_BATCH_LIMIT: usize = 4096;
const MAX_BATCH_ENV: &str = "MANTLE_CPU_MAX_BATCH";
const ENABLED_ENV: &str = "MANTLE_CPU_BATCHED_PREFILL";
/// Disables KV-head parallel splitting inside [`attend_rows`] when set to `"0"`/`"false"`.
const PREFILL_KV_SPLIT_ENV: &str = "MANTLE_PREFILL_KV_SPLIT";
/// Rows one prefill attention tile covers; overriding shrinks it, never grows it.
const PREFILL_TILE_ENV: &str = "MANTLE_PREFILL_TILE";
const DEFAULT_PREFILL_TILE: usize = MAX_TILE_ROWS;
/// Score floats one worker may spend on a tile. A tile needs
/// `rows * group * window`, so a long window lowers the row count instead of
/// growing the buffer.
const TILE_SCORE_BUDGET: usize = 1 << 16;

/// What the last [`crate::forward::Model::prefill`] call did.
#[derive(Clone, Debug, Default)]
pub struct PrefillStats {
    /// True when the prompt ran through the batched chunks.
    pub batched: bool,
    /// Number of prompt positions processed.
    pub prompt_tokens: usize,
    /// Number of chunks the prompt was split into (0 when it fell back).
    pub chunks: usize,
    /// Why the batched path was refused; `None` when it ran.
    pub fallback_reason: Option<String>,
}

/// `MANTLE_CPU_MAX_BATCH` clamped to `[1, 4096]`, else [`DEFAULT_MAX_BATCH`].
/// Split from the environment so the parse, the clamp and the fallback can be
/// checked without a process-wide variable.
fn max_batch_from(raw: Option<&str>) -> usize {
    match raw {
        Some(value) => value
            .trim()
            .parse::<i64>()
            .map(|n| n.clamp(1, MAX_BATCH_LIMIT as i64) as usize)
            .unwrap_or(DEFAULT_MAX_BATCH),
        None => DEFAULT_MAX_BATCH,
    }
}

/// `cpuMaxBatch`: the chunk size the run was asked for.
pub(crate) fn env_max_batch() -> usize {
    max_batch_from(std::env::var(MAX_BATCH_ENV).ok().as_deref())
}

/// Enabled by default; `"0"`, `"f"`, `"false"`, `"off"`, `"no"`, or `"n"`
/// disables it.
pub(crate) fn env_flag_enabled(name: &str) -> bool {
    match std::env::var(name) {
        Ok(value) => !matches!(
            value.trim().to_ascii_lowercase().as_str(),
            "0" | "f" | "false" | "off" | "no" | "n"
        ),
        Err(_) => true,
    }
}

/// Enabled by default; `"0"`, `"f"`, `"false"`, `"off"`, `"no"`, or `"n"`
/// disables it.
pub(crate) fn env_enabled() -> bool {
    env_flag_enabled(ENABLED_ENV)
}

/// Process-wide override for KV-head splitting in [`attend_rows`].
pub(crate) fn env_prefill_kv_split() -> bool {
    env_flag_enabled(PREFILL_KV_SPLIT_ENV)
}

/// `MANTLE_PREFILL_TILE`: rows per prefill attention tile, clamped to
/// `[1, MAX_TILE_ROWS]`. Unset or unparsable gives the maximum.
fn env_prefill_tile() -> usize {
    match std::env::var(PREFILL_TILE_ENV) {
        Ok(value) => value
            .trim()
            .parse::<i64>()
            .map(|n| n.clamp(1, DEFAULT_PREFILL_TILE as i64) as usize)
            .unwrap_or(DEFAULT_PREFILL_TILE),
        Err(_) => DEFAULT_PREFILL_TILE,
    }
}

/// The `[chunk,width]` buffers one chunk reuses. Widths mirror
/// `sizeBatchScratch`, including the model-wide FFN width and the widest
/// recurrent kernel state.
pub(crate) struct BatchScratch {
    pub(crate) max_batch: usize,
    pub(crate) hidden: usize,
    pub(crate) q_dim: usize,
    pub(crate) kv_stride: usize,
    pub(crate) ffn: usize,
    pub(crate) x: Vec<f32>,
    pub(crate) norm: Vec<f32>,
    pub(crate) proj: Vec<f32>,
    pub(crate) q: Vec<f32>,
    pub(crate) k: Vec<f32>,
    pub(crate) v: Vec<f32>,
    pub(crate) attn: Vec<f32>,
    pub(crate) up: Vec<f32>,
    pub(crate) gate: Vec<f32>,
    pub(crate) act: Vec<f32>,
    pub(crate) sc_proj: Vec<f32>,
    pub(crate) sc_bx: Vec<f32>,
    pub(crate) sc_conv: Vec<f32>,
    /// Attention output gate rows. A fused q/gate projection lands here first
    /// at `2 * q_dim` per row, so it is sized for that when a layer has one.
    pub(crate) attn_gate: Vec<f32>,
    pub(crate) sc_state: Vec<f32>,
    /// Gated DeltaNet input projections and mixed values per row, sized from
    /// the widest delta layer and empty without one.
    pub(crate) dn_qkv: Vec<f32>,
    pub(crate) dn_a: Vec<f32>,
    pub(crate) dn_b: Vec<f32>,
    pub(crate) dn_z: Vec<f32>,
    pub(crate) dn_out: Vec<f32>,
    /// Residual streams per row (`streams * hidden` each) and the mixer
    /// buffers that read them, empty for a single-stream model.
    pub(crate) st_state: Vec<f32>,
    pub(crate) st_normed: Vec<f32>,
    pub(crate) st_low: Vec<f32>,
    pub(crate) st_up: Vec<f32>,
    pub(crate) st_inject: Vec<f32>,
}

impl BatchScratch {
    /// Allocate scratch buffers. Returns `None` when the hidden width is
    /// missing (in which case `max_batch` is left at zero).
    pub(crate) fn new(instance: &Instance, max_batch: usize) -> Option<Self> {
        let hidden = instance.config.embedding_length;
        if hidden == 0 {
            return None;
        }
        let q_dim = if instance.max_q_dim > 0 {
            instance.max_q_dim
        } else {
            hidden
        };
        let kv_stride = if instance.max_kv_stride > 0 {
            instance.max_kv_stride
        } else {
            hidden
        };
        let mut ffn = instance.config.ffn_length;
        let mut conv_state = 0usize;
        let (mut dn_conv, mut dn_heads, mut dn_value) = (0usize, 0usize, 0usize);
        for layer in &instance.layers {
            if let Some(dl) = &layer.delta_net {
                dn_conv = dn_conv.max(2 * dl.key_dim + dl.value_dim);
                dn_heads = dn_heads.max(dl.num_value_heads);
                dn_value = dn_value.max(dl.value_dim);
            }
            if let Some(up) = &layer.ffn_up {
                ffn = ffn.max(up.rows());
            }
            if let Some(gate) = &layer.ffn_gate {
                ffn = ffn.max(gate.rows());
            }
            if let Some(down) = &layer.ffn_down {
                ffn = ffn.max(down.cols());
            }
            if layer.is_recurrent
                && let Some(conv) = &layer.short_conv
                && conv.kernel.cols > 0
            {
                conv_state = conv_state.max(conv.kernel.cols - 1);
            }
        }
        if ffn == 0 {
            ffn = hidden;
        }
        let (streams, rank) = match &instance.head_input {
            crate::runtime::HeadInput::Streams(head) => {
                let mut rank = head.down.rows();
                for layer in &instance.layers {
                    if let crate::runtime::Residual::Streams { attn, ffn } = &layer.residual {
                        rank = rank.max(attn.down.rows()).max(ffn.down.rows());
                    }
                }
                (head.streams, rank)
            }
            _ => (0, 0),
        };
        let n = max_batch;
        Some(Self {
            max_batch: n,
            hidden,
            q_dim,
            kv_stride,
            ffn,
            x: vec![0.0; n * hidden],
            norm: vec![0.0; n * hidden],
            proj: vec![0.0; n * hidden],
            q: vec![0.0; n * q_dim],
            k: vec![0.0; n * kv_stride],
            v: vec![0.0; n * kv_stride],
            attn: vec![0.0; n * q_dim],
            up: vec![0.0; n * ffn],
            gate: vec![0.0; n * ffn],
            act: vec![0.0; n * ffn],
            sc_proj: vec![0.0; n * 3 * hidden],
            sc_bx: vec![0.0; n * hidden],
            sc_conv: vec![0.0; n * hidden],
            attn_gate: vec![
                0.0;
                if instance.layers.iter().any(|l| l.fused_q_gate) {
                    2 * n * q_dim
                } else {
                    n * q_dim
                }
            ],
            sc_state: vec![0.0; conv_state * hidden],
            dn_qkv: vec![0.0; n * dn_conv],
            dn_a: vec![0.0; n * dn_heads],
            dn_b: vec![0.0; n * dn_heads],
            dn_z: vec![0.0; n * dn_value],
            dn_out: vec![0.0; n * dn_value],
            st_state: vec![0.0; n * streams * hidden],
            st_normed: vec![0.0; n * streams * hidden],
            st_low: vec![0.0; n * rank],
            st_up: vec![0.0; n * streams * hidden],
            st_inject: vec![0.0; n * streams],
        })
    }
}

// ---------------------------------------------------------------------------
// Support gate
// ---------------------------------------------------------------------------

/// `supportedGemmWeight`: f32 data, or f16/bf16 raw storage (or persistent
/// packed f32 panels).
fn supported_gemm_weight(weight: &Weight) -> bool {
    matches!(
        weight,
        Weight::DensePacked { .. } | Weight::Dense { .. }
            if matches!(weight.mat().dtype, DType::F32 | DType::F16 | DType::BF16)
    )
}

/// `batchProjectable`: anything the GEMM reads, plus any quantized payload the
/// batched or per-row decode kernels can consume.
fn batch_projectable(weight: &Weight) -> bool {
    supported_gemm_weight(weight)
        || (!weight.raw().is_empty() && weight.mat().dtype.requires_aligned64())
}

/// Layer eligibility check. `ffn_width` is layer 0's FFN width.
///
/// A layer with no rotation, and a layer whose Q/K/V projections carry a bias,
/// are batched rather than refused: [`attention_block`] skips the rotation and
/// adds the bias where the per-token path does.
fn batch_layer_ineligible(instance: &Instance, index: usize, ffn_width: usize) -> Option<String> {
    let layer = &instance.layers[index];
    let hidden = instance.config.embedding_length;
    let head_dim = instance.head_dim;
    let q_dim = instance.head_count * head_dim;
    let kv_stride = instance.max_kv_stride;
    let why = |message: &str| format!("layer {index}: {message}");

    if layer.mamba.is_some() {
        // The batched path has no Mamba block, so the gate refuses the layer.
        return Some(why("mamba block"));
    }
    if layer.cca.is_some()
        || layer.post_attn_residual_scale.is_some()
        || layer.post_mlp_residual_scale.is_some()
        || layer.zaya_moe.is_some()
    {
        return Some(why(
            "zaya cca/eda-moe block runs the token-by-token or zaya diffusion path",
        ));
    }
    if layer.round_activations_bf16 {
        return Some(why(
            "bf16 activation rounding runs the exact token-by-token path",
        ));
    }
    if layer.per_layer_input.is_some() || layer.parallel_moe.is_some() {
        return Some(why("per-layer or gemma4 MoE block"));
    }
    if layer.layer_scale != 1.0 {
        return Some(why("non-unit layer scale"));
    }
    if layer.fused_q_gate && (layer.wq_bias.is_some() || layer.attn_gate.is_some()) {
        return Some(why("fused q gate with a query bias or a second gate"));
    }
    for norm in [&layer.attn_q_norm, &layer.attn_k_norm]
        .into_iter()
        .flatten()
    {
        if norm.len() != head_dim {
            return Some(why("per-head q/k norm is not [headDim]"));
        }
    }
    // Stream mixers and n-gram blocks are validated when the model is built.
    if let Some((attn_norm, ffn_norm)) = layer.single_norms() {
        if attn_norm.len() != hidden {
            return Some(why("attention norm is not [hidden]"));
        }
        if ffn_norm.len() != hidden {
            return Some(why("ffn norm is not [hidden]"));
        }
    } else if !matches!(instance.head_input, crate::runtime::HeadInput::Streams(_)) {
        return Some(why("a stream layer in a model whose head reads one stream"));
    }
    for norm in [&layer.post_attn_norm, &layer.post_ffn_norm]
        .into_iter()
        .flatten()
    {
        if norm.len() != hidden {
            return Some(why("post-block norm is not [hidden]"));
        }
    }
    if let Some(moe) = &layer.moe {
        if moe.router.cols() != hidden || moe.router.rows() != moe.experts.len() {
            return Some(why("moe router shape differs"));
        }
        if !batch_projectable(&moe.router) {
            return Some(why("unsupported moe router weight dtype"));
        }
        if let Some(shared) = &moe.shared {
            for weight in [&shared.up, &shared.gate, &shared.down]
                .into_iter()
                .chain(shared.output_gate.as_ref())
            {
                if !batch_projectable(weight) {
                    return Some(why("unsupported moe shared expert weight dtype"));
                }
            }
            let sw = shared.intermediate;
            if shared.up.rows() != sw
                || shared.up.cols() != hidden
                || shared.gate.rows() != sw
                || shared.gate.cols() != hidden
                || shared.down.rows() != hidden
                || shared.down.cols() != sw
            {
                return Some(why("moe shared expert shape differs"));
            }
        }
    } else {
        let (Some(up), Some(gate), Some(down)) = (&layer.ffn_up, &layer.ffn_gate, &layer.ffn_down)
        else {
            return Some(why("missing dense FFN weights"));
        };
        if up.rows() == 0 || up.rows() > ffn_width || up.cols() != hidden {
            return Some(why("ffn up projection shape differs"));
        }
        if gate.rows() != up.rows() || gate.cols() != hidden {
            return Some(why("ffn gate projection shape differs"));
        }
        if down.rows() != hidden || down.cols() != up.rows() {
            return Some(why("ffn down projection shape differs"));
        }
        for weight in [up, gate, down] {
            if !batch_projectable(weight) {
                return Some(why("unsupported FFN weight dtype"));
            }
        }
    }

    if let Some(dl) = &layer.delta_net {
        return batch_deltanet_ineligible(instance, dl, &why);
    }

    if layer.is_recurrent {
        return batch_shortconv_ineligible(instance, layer, &why);
    }

    if layer.shared_kv_source.is_some() {
        return Some(why("shared KV source"));
    }
    if layer.value_from_key {
        return Some(why("value-from-key projection"));
    }
    if layer.apply_v_norm {
        return Some(why("value norm"));
    }
    if !layer.attn_type.is_empty()
        && layer.attn_type != "full_attention"
        && layer.attn_type != "sliding_attention"
    {
        return Some(why("non-full attention type"));
    }
    if let Some(gate) = &layer.attn_gate
        && ((gate.rows() != q_dim && gate.rows() != instance.head_count) || gate.cols() != hidden)
    {
        return Some(why("attention gate is not [qDim|heads,hidden]"));
    }
    if layer.head_dim != head_dim || layer.head_kv == 0 {
        return Some(why("head dim or kv head count differs from the instance"));
    }
    if layer.head_kv * head_dim != kv_stride {
        return Some(why("kv stride differs from the instance maximum"));
    }
    if layer.attn_cache.cache_len() == 0 || layer.attn_cache.kv_stride() != kv_stride {
        return Some(why(
            "attention cache is not a full-size ring of the instance kv stride",
        ));
    }
    let (Some(wq), Some(wk), Some(wv), Some(wo)) = (&layer.wq, &layer.wk, &layer.wv, &layer.wo)
    else {
        return Some(why("attention projections are missing"));
    };
    let q_rows = if layer.fused_q_gate { 2 * q_dim } else { q_dim };
    if wq.rows() != q_rows || wq.cols() != hidden {
        return Some(why(
            "query projection is not [qDim,hidden], or twice that fused",
        ));
    }
    if wk.rows() != kv_stride || wk.cols() != hidden {
        return Some(why("key projection is not [kvDim,hidden]"));
    }
    if wv.rows() != kv_stride || wv.cols() != hidden {
        return Some(why("value projection is not [kvDim,hidden]"));
    }
    if wo.rows() != hidden || wo.cols() != q_dim {
        return Some(why("output projection is not [hidden,qDim]"));
    }
    for weight in [
        Some(wq),
        Some(wk),
        Some(wv),
        Some(wo),
        layer.attn_gate.as_ref(),
    ]
    .into_iter()
    .flatten()
    {
        if !batch_projectable(weight) {
            return Some(why("unsupported projection weight dtype"));
        }
    }
    None
}

/// `batchShortConvIneligible`: the batched conv reads the decoded f32 kernel
/// rows directly, so the shapes and state size must match the per-token block.
fn batch_shortconv_ineligible(
    instance: &Instance,
    layer: &Layer,
    why: &dyn Fn(&str) -> String,
) -> Option<String> {
    let hidden = instance.config.embedding_length;
    let Some(conv) = &layer.short_conv else {
        return Some(why("recurrent layer has no short-conv weights"));
    };
    if conv.kernel.cols < 1 {
        return Some(why("short-conv kernel length is zero"));
    }
    if conv.kernel.rows != hidden {
        return Some(why("short-conv kernel is not f32 [hidden,kernelLen]"));
    }
    if conv.in_proj.rows() != 3 * hidden || conv.in_proj.cols() != hidden {
        return Some(why("short-conv in projection is not [3*hidden,hidden]"));
    }
    if conv.out_proj.rows() != hidden || conv.out_proj.cols() != hidden {
        return Some(why("short-conv out projection is not [hidden,hidden]"));
    }
    if conv.state.len() != (conv.kernel.cols - 1) * hidden {
        return Some(why("short-conv state size does not match the kernel"));
    }
    for weight in [&conv.in_proj, &conv.out_proj] {
        if !batch_projectable(weight) {
            return Some(why("unsupported short-conv projection weight dtype"));
        }
    }
    None
}

fn batch_deltanet_ineligible(
    instance: &Instance,
    dl: &crate::runtime::DeltaNetLayer,
    why: &dyn Fn(&str) -> String,
) -> Option<String> {
    let hidden = instance.config.embedding_length;
    let conv_dim = 2 * dl.key_dim + dl.value_dim;
    let value_heads = dl.num_value_heads;
    for (weight, rows, cols, name) in [
        (&dl.qkv_proj, conv_dim, hidden, "qkv"),
        (&dl.a_proj, value_heads, hidden, "a"),
        (&dl.b_proj, value_heads, hidden, "b"),
        (&dl.z_proj, dl.value_dim, hidden, "z"),
        (&dl.out_proj, hidden, dl.value_dim, "out"),
    ] {
        if weight.rows() != rows || weight.cols() != cols {
            return Some(why(&format!(
                "deltanet {name} projection is not [{rows},{cols}]"
            )));
        }
        if !batch_projectable(weight) {
            return Some(why(&format!(
                "unsupported deltanet {name} projection dtype"
            )));
        }
    }
    None
}

/// `batchIneligibleReason`: the first failed gate condition, or `None` when the
/// whole prompt can run batched. Pure: it never touches state.
/// `min_rows` is the smallest batch worth running: a prompt wants 2 (one row is
/// the per-token path), while [`encode_clean`] legitimately encodes a single row
/// such as a speculative bonus token.
pub(crate) fn ineligible_reason(
    instance: &Instance,
    tokens: &[i32],
    pos: usize,
    max_context: usize,
    scores_len: usize,
    max_batch: usize,
    min_rows: usize,
) -> Option<String> {
    let cfg = &instance.config;
    let hidden = cfg.embedding_length;
    let n = tokens.len();
    let has_moe = instance.layers.iter().any(|layer| {
        layer.moe.is_some() || layer.zaya_moe.is_some() || layer.parallel_moe.is_some()
    });
    if crate::taps::is_active() && has_moe {
        return Some("activation capture on MoE runs the exact token-by-token path".into());
    }
    if instance.per_layer_inputs.is_some() {
        return Some("per-layer input model runs the exact token-by-token path".into());
    }
    if instance.input_affine.is_some() {
        return Some("zaya input affine scaling runs the exact token-by-token path".into());
    }
    if instance.latent_loop.is_some()
        || instance.mistral5.is_some()
        || instance
            .layers
            .iter()
            .any(|layer| layer.single_sublayer || layer.gdp.is_some())
    {
        return Some(
            "latent-looped or single-sublayer GDP decoder runs the exact token-by-token path"
                .into(),
        );
    }
    if n < min_rows {
        return Some(format!(
            "a batch of {n} row(s) is below the {min_rows}-row minimum"
        ));
    }
    if hidden == 0 || cfg.vocab_size == 0 {
        return Some("config is missing embedding length or vocab size".into());
    }
    if instance.head_count == 0 || instance.head_dim == 0 {
        return Some("config is missing head count or head dim".into());
    }
    if max_batch == 0 {
        return Some("batch scratch is not allocated".into());
    }
    if pos + n > max_context {
        return Some(format!(
            "batch of {n} at position {pos} exceeds context {max_context}"
        ));
    }
    if scores_len < pos + n {
        return Some("attention scores scratch is smaller than the prompt window".into());
    }
    if instance.embeddings.rows() != cfg.vocab_size || instance.embeddings.cols() != hidden {
        return Some("embeddings are not [vocab,hidden]".into());
    }
    if instance.output.rows() != cfg.vocab_size || instance.output.cols() != hidden {
        return Some("output projection is not [vocab,hidden]".into());
    }
    if !batch_projectable(&instance.output) {
        return Some("output projection dtype is not supported".into());
    }
    for &tok in tokens {
        if tok < 0 || tok as usize >= cfg.vocab_size {
            return Some(format!("token id {tok} is out of range"));
        }
    }
    if instance.layers.is_empty() {
        return Some("model has no layers".into());
    }
    let ffn_width = instance
        .layers
        .iter()
        .filter_map(|layer| layer.ffn_up.as_ref().map(Weight::rows))
        .max()
        .unwrap_or(0);
    let has_moe = instance.layers.iter().any(|layer| {
        layer.moe.is_some() || layer.zaya_moe.is_some() || layer.parallel_moe.is_some()
    });
    if ffn_width == 0 && !has_moe {
        return Some("model has no FFN weights".into());
    }
    for index in 0..instance.layers.len() {
        if let Some(reason) = batch_layer_ineligible(instance, index, ffn_width) {
            return Some(reason);
        }
    }
    let chunk = n.min(max_batch);
    let q_dim = instance.head_count * instance.head_dim;
    let kv_stride = instance.max_kv_stride;
    // The buffers are allocated at this capacity, so the check below
    // documents the invariant rather than guarding a runtime allocation.
    let need = chunk
        .checked_mul(hidden)
        .zip(chunk.checked_mul(q_dim))
        .zip(chunk.checked_mul(kv_stride))
        .zip(chunk.checked_mul(ffn_width));
    if need.is_none() {
        return Some("batch scratch size overflows".into());
    }
    None
}

// ---------------------------------------------------------------------------
// Entry point
// ---------------------------------------------------------------------------

/// Which rows of a chunk produce logits.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Emit {
    None,
    Last,
    All,
}

/// The input rows of one batched pass: token ids to embed, or continuous
/// `[rows, hidden]` activations. A diffusion block is the second form: the
/// denoiser builds its rows from a projection of the noise state, not from the
/// embedding table.
#[derive(Clone, Copy)]
pub(crate) enum Input<'a> {
    Tokens {
        tokens: &'a [i32],
        embeds: Option<&'a [Option<Vec<f32>>]>,
    },
    /// Continuous rows, `[rows, hidden]`, `hidden` being the model width.
    Rows { data: &'a [f32], hidden: usize },
    /// Clean commit tokens followed by continuous noisy rows in one pass.
    TokensAndRows {
        tokens: &'a [i32],
        rows: &'a [f32],
        hidden: usize,
    },
}

impl Input<'_> {
    fn len(&self) -> usize {
        match self {
            Self::Tokens { tokens, .. } => tokens.len(),
            Self::Rows { data, hidden } => data.len() / (*hidden).max(1),
            Self::TokensAndRows {
                tokens,
                rows,
                hidden,
            } => tokens.len() + rows.len() / (*hidden).max(1),
        }
    }

    /// The `[offset, offset+count)` rows of this input.
    fn slice(&self, offset: usize, count: usize) -> Self {
        match self {
            Self::Tokens { tokens, embeds } => Self::Tokens {
                tokens: &tokens[offset..offset + count],
                embeds: embeds.map(|embeds| &embeds[offset..offset + count]),
            },
            Self::Rows { data, hidden } => Self::Rows {
                data: &data[offset * hidden..(offset + count) * hidden],
                hidden: *hidden,
            },
            Self::TokensAndRows { .. } => {
                unreachable!("TokensAndRows runs as a single chunk")
            }
        }
    }

    /// Token ids for the rows, or an empty slice for continuous rows. Only a
    /// token input can reach a token-dependent block (`block_rows` refuses
    /// n-gram streams before it runs).
    fn tokens(&self) -> &[i32] {
        match self {
            Self::Tokens { tokens, .. } => tokens,
            Self::Rows { .. } | Self::TokensAndRows { .. } => &[],
        }
    }
}

/// What one chunk produced.
struct ChunkResult {
    /// Selected rows' logits, in row order.
    rows: Vec<Vec<f32>>,
    /// Every row's final residual before the output norm, when requested.
    hidden: Option<Vec<f32>>,
    /// Every row's final pre-head-mixer residual streams, when requested.
    streams: Option<Vec<f32>>,
}

/// `prefillTokens`: batched chunks when eligible, otherwise the exact
/// per-token loop. `embeds` is parallel to `tokens` and overrides the input row
/// at the positions it holds.
///
/// The per-token loop runs the output head only for the final position, because
/// the caller keeps only that position's logits.
pub(crate) fn prefill(
    model: &mut Model,
    tokens: &[i32],
    embeds: Option<&[Option<Vec<f32>>]>,
) -> Result<Vec<f32>, ForwardError> {
    let rope = model.rope_decode();
    let (logits, _) = prefill_inner(model, tokens, embeds, rope, None, false)?;
    Ok(logits)
}

pub(crate) fn prefill_capturing_streams(
    model: &mut Model,
    tokens: &[i32],
) -> Result<(Vec<f32>, Vec<f32>), ForwardError> {
    let rope = model.rope_decode();
    let (logits, streams) = prefill_inner(model, tokens, None, rope, None, true)?;
    Ok((logits, streams.unwrap_or_default()))
}

pub(crate) fn prefill_multimodal(
    model: &mut Model,
    prompt: &crate::multimodal::ExpandedPrompt,
) -> Result<Vec<f32>, ForwardError> {
    let (logits, _) = prefill_inner(
        model,
        &prompt.tokens,
        Some(&prompt.embeds),
        RopeDecode::scalar(prompt.rope_delta),
        prompt.positions_3d.as_deref(),
        false,
    )?;
    Ok(logits)
}

fn check_context(model: &Model, count: usize) -> Result<(), ForwardError> {
    let max = model.max_context();
    if count > max.saturating_sub(model.pos) {
        return Err(ForwardError::ContextExceeded {
            pos: model.pos.saturating_add(count - 1),
            max,
        });
    }
    Ok(())
}

fn prefill_inner(
    model: &mut Model,
    tokens: &[i32],
    embeds: Option<&[Option<Vec<f32>>]>,
    rope: RopeDecode,
    positions_3d: Option<&[[usize; 3]]>,
    capture_streams: bool,
) -> Result<(Vec<f32>, Option<Vec<f32>>), ForwardError> {
    if tokens.is_empty() {
        return Err(shape_error("prompt", "no tokens to prefill"));
    }
    check_context(model, tokens.len())?;

    let disabled = model.batch.is_none();
    let reason = if disabled {
        Some("batched prefill is disabled".to_string())
    } else {
        ineligible_reason(
            &model.instance,
            tokens,
            model.pos,
            model.max_context(),
            model.scratch.scores.len(),
            model.max_batch,
            2,
        )
    };

    if let Some(reason) = reason {
        model.prefill_fallbacks += 1;
        model.prefill_stats = PrefillStats {
            batched: false,
            prompt_tokens: tokens.len(),
            chunks: 0,
            fallback_reason: Some(reason),
        };
        let mut last = Vec::new();
        let mut captured_streams =
            capture_streams.then(|| Vec::with_capacity(tokens.len() * model.stream_state().len()));
        let lookahead_window = 64usize;
        let window_prefetch =
            model.config.engram_prefetch && model.dims.streams.ngram_embed > 0 && tokens.len() > 1;
        for (index, &tok) in tokens.iter().enumerate() {
            if window_prefetch && index.is_multiple_of(lookahead_window) {
                let end = (index + lookahead_window).min(tokens.len());
                crate::forward::streams::prefetch_engram_rows_with_buf(
                    &model.instance,
                    &tokens[index..end],
                    &mut model.scratch.streams,
                );
            }
            let row = embeds.and_then(|embeds| embeds[index].as_deref());
            let pos_3d = positions_3d.map(|p| p[index]);
            if index + 1 < tokens.len() {
                // The caller keeps only the final position's logits, so every
                // earlier position skips the output norm and the vocabulary
                // projection instead of computing and discarding them — unless
                // activation capture is tracking the output head's input.
                model.forward_token_no_logits_with_rope(
                    tok,
                    row,
                    !window_prefetch,
                    rope,
                    pos_3d,
                )?;
                if crate::taps::is_wanted(model.instance.output.name()) {
                    model.record_output_head_tap()?;
                }
                if let Some(buf) = &mut captured_streams {
                    buf.extend_from_slice(model.stream_state());
                }
                continue;
            }
            last = model.forward_token_for_prefill(tok, row, !window_prefetch, rope, pos_3d)?;
            if let Some(buf) = &mut captured_streams {
                buf.extend_from_slice(model.stream_state());
            }
        }
        return Ok((last, captured_streams));
    }

    // Pre-flight every KV slot the prompt will touch. This only allocates
    // backing storage; no cache contents change, so a later error could still
    // be surfaced without pretending the prompt ran.
    let start_pos = model.pos;
    preflight_caches(&mut model.instance, start_pos, tokens.len());

    let result = {
        let Model {
            instance,
            scratch,
            batch,
            config,
            hidden_taps,
            ..
        } = model;
        let batch = batch.as_mut().expect("gate accepted without scratch");
        run_chunks(
            instance,
            scratch,
            batch,
            config,
            hidden_taps,
            Input::Tokens { tokens, embeds },
            start_pos,
            0,
            rope,
            positions_3d,
            Emit::Last,
            false,
            false,
            capture_streams,
        )
    };

    match result {
        Ok(result) => {
            model.pos += tokens.len();
            model.prefill_stats = PrefillStats {
                batched: true,
                prompt_tokens: tokens.len(),
                chunks: tokens.len().div_ceil(model.max_batch),
                fallback_reason: None,
            };
            Ok((
                result.rows.into_iter().next_back().unwrap_or_default(),
                result.streams,
            ))
        }
        Err(err) => Err(err),
    }
}

/// Whether a causal batch of `n` tokens would run the batched path right now;
/// `n == 0` is refused.
pub fn can_batch(model: &Model, n: usize) -> bool {
    if n == 0 || model.batch.is_none() {
        return false;
    }
    let probe = vec![0i32; n];
    ineligible_reason(
        &model.instance,
        &probe,
        model.pos,
        model.max_context(),
        model.scratch.scores.len(),
        model.max_batch,
        2,
    )
    .is_none()
}

/// Every position's logits, in order, through the batched path when eligible
/// and the exact per-token path otherwise.
pub(crate) fn forward_tokens(
    model: &mut Model,
    tokens: &[i32],
) -> Result<Vec<Vec<f32>>, ForwardError> {
    let (rows, _) = forward_tokens_inner(model, tokens, false)?;
    Ok(rows)
}

pub(crate) fn forward_tokens_capturing_streams(
    model: &mut Model,
    tokens: &[i32],
) -> Result<(Vec<Vec<f32>>, Vec<f32>), ForwardError> {
    let (rows, streams) = forward_tokens_inner(model, tokens, true)?;
    Ok((rows, streams.unwrap_or_default()))
}

type ForwardTokensOut = (Vec<Vec<f32>>, Option<Vec<f32>>);

fn forward_tokens_inner(
    model: &mut Model,
    tokens: &[i32],
    capture_streams: bool,
) -> Result<ForwardTokensOut, ForwardError> {
    if tokens.is_empty() {
        return Err(shape_error("prompt", "no tokens to process"));
    }
    check_context(model, tokens.len())?;
    if can_batch(model, tokens.len()) {
        let start_pos = model.pos;
        let rope = model.rope_decode();
        preflight_caches(&mut model.instance, start_pos, tokens.len());
        let result = {
            let Model {
                instance,
                scratch,
                batch,
                config,
                hidden_taps,
                ..
            } = model;
            let batch = batch.as_mut().expect("gate accepted without scratch");
            run_chunks(
                instance,
                scratch,
                batch,
                config,
                hidden_taps,
                Input::Tokens {
                    tokens,
                    embeds: None,
                },
                start_pos,
                0,
                rope,
                None,
                Emit::All,
                false,
                false,
                capture_streams,
            )
        }?;
        model.pos += tokens.len();
        return Ok((result.rows, result.streams));
    }
    let mut rows = Vec::with_capacity(tokens.len());
    let mut captured_streams =
        capture_streams.then(|| Vec::with_capacity(tokens.len() * model.stream_state().len()));
    for &tok in tokens {
        rows.push(model.forward_token(tok)?);
        if let Some(buf) = &mut captured_streams {
            buf.extend_from_slice(model.stream_state());
        }
    }
    Ok((rows, captured_streams))
}

/// Advance `seqs` by one token each (`tokens[r]` at `seqs[r].pos`) in a single
/// batched forward pass, returning one logits vector per sequence.
pub(crate) fn decode_batch(
    model: &mut Model,
    seqs: &mut [&mut SequenceState],
    tokens: &[i32],
) -> Result<Vec<Vec<f32>>, ForwardError> {
    if tokens.is_empty() || seqs.len() != tokens.len() {
        return Err(shape_error(
            "decode_batch",
            format!(
                "sequence count ({}) must match non-empty token count ({})",
                seqs.len(),
                tokens.len()
            ),
        ));
    }
    let n = tokens.len();
    if n == 1 {
        let layer_count = model.instance.layers.len();
        if seqs[0].caches.len() != layer_count {
            return Err(shape_error(
                "decode_batch",
                format!(
                    "expected {layer_count} layer caches, got {}",
                    seqs[0].caches.len()
                ),
            ));
        }
        return seqs[0]
            .run_alone(model, |model| model.forward_token(tokens[0]))
            .map(|logits| vec![logits]);
    }

    if n > model.max_batch {
        return Err(shape_error(
            "decode_batch",
            format!("batch of {n} exceeds max_batch {}", model.max_batch),
        ));
    }
    if model.batch.is_none() {
        return Err(shape_error(
            "decode_batch",
            "batch scratch is disabled or unavailable",
        ));
    }
    let layer_count = model.instance.layers.len();
    let max_ctx = model.max_context();
    let mut max_pos = 0usize;
    for seq in seqs.iter() {
        if seq.caches.len() != layer_count {
            return Err(shape_error(
                "decode_batch",
                format!(
                    "expected {layer_count} layer caches, got {}",
                    seq.caches.len()
                ),
            ));
        }
        if seq.pos >= max_ctx {
            return Err(ForwardError::ContextExceeded {
                pos: seq.pos,
                max: max_ctx,
            });
        }
        max_pos = max_pos.max(seq.pos);
    }
    if let Some(reason) = ineligible_reason(
        &model.instance,
        tokens,
        max_pos,
        max_ctx,
        model.scratch.scores.len(),
        model.max_batch,
        2,
    ) {
        return Err(ForwardError::Unsupported {
            tensor: "decode_batch".to_string(),
            message: reason,
        });
    }

    let rope = RopeDecode {
        delta: model.rope_delta,
        axis: model.decode_axis_delta,
    };
    let rows = {
        let Model {
            instance,
            scratch,
            batch,
            config,
            hidden_taps,
            ..
        } = model;
        let batch = batch.as_mut().expect("checked above");
        let mut target = BatchTarget::Decode { seqs, rope };
        chunk_forward(
            instance,
            scratch,
            batch,
            config,
            hidden_taps,
            Input::Tokens {
                tokens,
                embeds: None,
            },
            target.reborrow(),
            Emit::All,
            None,
            None,
        )?
    };
    for seq in seqs.iter_mut() {
        seq.pos += 1;
    }
    Ok(rows)
}

/// Non-causal block at `Pos..Pos+n-1` where every row attends to the cached
/// context and to all block rows. The block's K/V rows are written to the cache
/// but `Pos` is left unchanged, so the next store at those positions replaces
/// them. Returns every row's logits and final residual.
#[allow(clippy::type_complexity)]
pub(crate) fn block_non_causal(
    model: &mut Model,
    tokens: &[i32],
) -> Result<Vec<(Vec<f32>, Vec<f32>)>, ForwardError> {
    let n = tokens.len();
    if !(2..=model.max_batch).contains(&n) {
        return Err(shape_error(
            "non-causal block",
            format!("{n} tokens outside [2,{}]", model.max_batch),
        ));
    }
    check_context(model, tokens.len())?;
    if let Some(reason) = ineligible_reason(
        &model.instance,
        tokens,
        model.pos,
        model.max_context(),
        model.scratch.scores.len(),
        model.max_batch,
        2,
    ) {
        return Err(ForwardError::Unsupported {
            tensor: "non-causal block".to_string(),
            message: reason,
        });
    }
    if let Some(reason) = non_causal_ineligible(&model.instance) {
        return Err(ForwardError::Unsupported {
            tensor: "non-causal block".to_string(),
            message: reason,
        });
    }
    // A non-causal block stores every row before any row attends, which is only
    // valid while the block does not wrap the ring.
    for (index, layer) in model.instance.layers.iter().enumerate() {
        let cache_len = layer.attn_cache.cache_len();
        if cache_len > 0 && model.pos + n > cache_len {
            return Err(shape_error(
                "non-causal block",
                format!(
                    "layer {index} cache of {cache_len} cannot hold positions up to {}",
                    model.pos + n
                ),
            ));
        }
    }
    let start_pos = model.pos;
    preflight_caches(&mut model.instance, start_pos, n);
    // The draft path runs even when batched prefill is disabled; allocate a
    // local chunk buffer then.
    let mut local;
    let result = {
        let Model {
            instance,
            scratch,
            batch,
            config,
            hidden_taps,
            ..
        } = model;
        let batch = match batch.as_mut() {
            Some(batch) => batch,
            None => {
                local = BatchScratch::new(instance, n).ok_or_else(|| {
                    shape_error("non-causal block", "cannot allocate a batch scratch")
                })?;
                &mut local
            }
        };
        run_chunks(
            instance,
            scratch,
            batch,
            config,
            hidden_taps,
            Input::Tokens {
                tokens,
                embeds: None,
            },
            start_pos,
            0,
            RopeDecode::default(),
            None,
            Emit::All,
            true,
            true,
            false,
        )?
    };
    let hidden = result
        .hidden
        .ok_or_else(|| shape_error("non-causal block", "hidden rows were not captured"))?;
    let hidden_width = model.dims.hidden;
    let rows = result
        .rows
        .into_iter()
        .enumerate()
        .map(|(r, logits)| {
            let start = r * hidden_width;
            (logits, hidden[start..start + hidden_width].to_vec())
        })
        .collect();
    Ok(rows)
}

/// A bidirectional span of continuous rows that also reads the committed prefix.
///
/// The whole span is stored before any row attends, so every row attends to the
/// cached prefix and to every row of the span. `Pos` is left unchanged, so the
/// next commit pass writes over the span's slots: the cache behaves as
/// read-only for the caller even though the K/V rows land in it. Returns each
/// row's final residual, `[rows, hidden]`, before the output norm.
///
/// Architecture-neutral by construction: the caller supplies rows and gets rows,
/// so a diffusion block, a bidirectional text encoder over token embeddings and
/// a prefix-free encoder pass are the same op with different inputs. Two things
/// a full encoder would still need, neither of them part of this op:
///
/// - spans longer than one batched chunk. Mutual visibility needs every K/V row
///   written before any row attends, so `rows` is capped at [`Model::max_batch`]
///   here. A longer span wants a two-pass variant: one projection-only pass that
///   stores every K/V, then the existing tiled attention over the full span;
/// - a non-causal short convolution. [`non_causal_ineligible`] refuses recurrent
///   layers rather than running a causal filter over a bidirectional span.
pub fn block_bidirectional(model: &mut Model, rows: &[f32]) -> Result<Vec<f32>, ForwardError> {
    let mut out = Vec::new();
    block_rows_into(model, rows, BlockPrefix::Cached, &mut out)?;
    Ok(out)
}

/// Same as [`block_bidirectional`], writing the `[rows, hidden]` residuals
/// into a caller-owned buffer to avoid per-step allocation.
pub(crate) fn block_bidirectional_into(
    model: &mut Model,
    rows: &[f32],
    out: &mut Vec<f32>,
) -> Result<(), ForwardError> {
    block_rows_into(model, rows, BlockPrefix::Cached, out)
}

/// The same bidirectional span with no prefix: the row group sees only itself.
///
/// A reference that has no cache at all (the unconditional guidance branch, an
/// encoder over a fresh sequence) wants exactly this. Mantle has one cache per
/// layer and it holds the committed prefix, so this swaps in empty caches for the
/// call and restores them afterwards. The rows keep their absolute positions for
/// RoPE and the llama 4 query scale, because that scale is position-dependent and
/// does not cancel the way relative RoPE angles do; the fresh caches simply
/// address the span from slot 0.
pub fn block_without_prefix(model: &mut Model, rows: &[f32]) -> Result<Vec<f32>, ForwardError> {
    let mut out = Vec::new();
    block_rows_into(model, rows, BlockPrefix::Without, &mut out)?;
    Ok(out)
}

/// Both guidance branches of a block in one pass. `rows` is the conditional
/// block followed by the unconditional one, the same number of rows each and
/// at the same positions: the first half is [`block_bidirectional`] and the
/// second [`block_without_prefix`], with every projection run once over both.
/// Returns the hidden rows in the same order.
pub fn block_guided(model: &mut Model, rows: &[f32]) -> Result<Vec<f32>, ForwardError> {
    let mut out = Vec::new();
    block_rows_into(model, rows, BlockPrefix::Guided, &mut out)?;
    Ok(out)
}

/// Same as [`block_guided`], writing the `[2 * rows, hidden]` residuals into a
/// caller-owned buffer to avoid per-step allocation.
pub(crate) fn block_guided_into(
    model: &mut Model,
    rows: &[f32],
    out: &mut Vec<f32>,
) -> Result<(), ForwardError> {
    block_rows_into(model, rows, BlockPrefix::Guided, out)
}

/// Fused causal commit of `commit_tokens` plus bidirectional denoise of `rows`
/// in one forward pass: commit rows attend causally over `0..=start_pos+r`
/// (advancing `model.pos` by `commit_tokens.len()`), and noisy rows attend
/// bidirectionally over the prefix, the commit rows, and each other. Writes
/// only the noisy rows' `[rows, hidden]` residuals into `out`.
pub(crate) fn block_commit_and_bidirectional_into(
    model: &mut Model,
    commit_tokens: &[i32],
    rows: &[f32],
    out: &mut Vec<f32>,
) -> Result<(), ForwardError> {
    block_commit_rows_into(model, commit_tokens, rows, BlockPrefix::Cached, out)
}

/// Fused causal commit of `commit_tokens` plus guided denoise of `rows`
/// (`[cond; uncond]`) in one pass. Writes only the `[2 * rows, hidden]`
/// denoiser residuals into `out`.
pub(crate) fn block_commit_and_guided_into(
    model: &mut Model,
    commit_tokens: &[i32],
    rows: &[f32],
    out: &mut Vec<f32>,
) -> Result<(), ForwardError> {
    block_commit_rows_into(model, commit_tokens, rows, BlockPrefix::Guided, out)
}

/// Causal encode of `tokens` at their own positions: K/V written, `Pos`
/// advanced, hidden rows returned, no logits. The diffusion commit pass and the
/// speculative verify pass both need this shape, and so does any caller that
/// wants hidden states without a vocabulary projection.
pub(crate) fn encode_clean(model: &mut Model, tokens: &[i32]) -> Result<Vec<f32>, ForwardError> {
    if tokens.is_empty() {
        return Err(shape_error("encode", "no tokens to encode"));
    }
    check_context(model, tokens.len())?;
    if let Some(reason) = ineligible_reason(
        &model.instance,
        tokens,
        model.pos,
        model.max_context(),
        model.scratch.scores.len(),
        model.max_batch,
        1,
    ) {
        return Err(ForwardError::Unsupported {
            tensor: "clean encode".to_string(),
            message: reason,
        });
    }
    let start_pos = model.pos;
    preflight_caches(&mut model.instance, start_pos, tokens.len());
    let mut local;
    let result = {
        let Model {
            instance,
            scratch,
            batch,
            config,
            hidden_taps,
            ..
        } = model;
        let batch = match batch.as_mut() {
            Some(batch) => batch,
            None => {
                local = BatchScratch::new(instance, tokens.len()).ok_or_else(|| {
                    shape_error("clean encode", "cannot allocate a batch scratch")
                })?;
                &mut local
            }
        };
        run_chunks(
            instance,
            scratch,
            batch,
            config,
            hidden_taps,
            Input::Tokens {
                tokens,
                embeds: None,
            },
            start_pos,
            0,
            RopeDecode::default(),
            None,
            Emit::None,
            false,
            true,
            false,
        )
    }?;
    model.pos += tokens.len();
    result
        .hidden
        .ok_or_else(|| shape_error("clean encode", "hidden rows were not captured"))
}

/// What a continuous block attends besides itself.
#[derive(Clone, Copy, PartialEq, Eq)]
enum BlockPrefix {
    /// The committed prefix in the layer caches.
    Cached,
    /// Nothing: the rows see only each other.
    Without,
    /// Two halves at the same positions, the first `Cached` and the second
    /// `Without`, sharing every projection in one pass.
    Guided,
}

/// Ensure `caches` holds one side cache per layer with matching dtype/stride
/// and capacity for at least `n` positions, reusing existing allocations when
/// already large enough.
fn ensure_isolated_caches(instance: &Instance, caches: &mut Vec<AttnCache>, n: usize) {
    let reusable = caches.len() == instance.layers.len()
        && caches
            .iter()
            .zip(instance.layers.iter())
            .all(|(side, layer)| {
                let main = &layer.attn_cache;
                side.dtype() == main.dtype()
                    && side.kv_stride() == main.kv_stride()
                    && side.cache_len() >= n
            });
    if !reusable {
        *caches = instance
            .layers
            .iter()
            .map(|layer| {
                let cache = &layer.attn_cache;
                AttnCache::new(cache.dtype(), cache.kv_stride(), n)
            })
            .collect();
    }
}

fn block_rows_into(
    model: &mut Model,
    rows: &[f32],
    prefix: BlockPrefix,
    out: &mut Vec<f32>,
) -> Result<(), ForwardError> {
    let hidden = model.dims.hidden;
    if hidden == 0 || !rows.len().is_multiple_of(hidden) {
        return Err(shape_error(
            "continuous block",
            format!("{} values are not whole rows of {hidden}", rows.len()),
        ));
    }
    let total = rows.len() / hidden;
    let (n, min_rows) = match prefix {
        BlockPrefix::Guided => (total / 2, 4),
        _ => (total, 2),
    };
    if !(min_rows..=model.max_batch).contains(&total)
        || (prefix == BlockPrefix::Guided && !total.is_multiple_of(2))
    {
        return Err(shape_error(
            "continuous block",
            format!("{total} rows outside [{min_rows},{}]", model.max_batch),
        ));
    }
    if let Some(reason) = ineligible_reason(
        &model.instance,
        &vec![0i32; total],
        model.pos,
        model.max_context(),
        model.scratch.scores.len(),
        model.max_batch,
        2,
    ) {
        return Err(ForwardError::Unsupported {
            tensor: "continuous block".to_string(),
            message: reason,
        });
    }
    if let Some(reason) = non_causal_ineligible(&model.instance) {
        return Err(ForwardError::Unsupported {
            tensor: "continuous block".to_string(),
            message: reason,
        });
    }

    if prefix != BlockPrefix::Cached {
        ensure_isolated_caches(&model.instance, &mut model.isolated_caches, n);
    }

    // Cache slots written by this pass, and the model position of the first
    // row. A prefix-free span swaps the reusable side caches into the layers
    // for the duration of the call and swaps them back afterwards.
    let (start_pos, position_offset, swapped) = if prefix == BlockPrefix::Without {
        for (layer, cache) in model
            .instance
            .layers
            .iter_mut()
            .zip(model.isolated_caches.iter_mut())
        {
            std::mem::swap(&mut layer.attn_cache, cache);
        }
        (0, model.pos, true)
    } else {
        // A block stores every row before any row attends, which is only valid
        // while it does not wrap the ring cache.
        for (index, layer) in model.instance.layers.iter().enumerate() {
            let cache_len = layer.attn_cache.cache_len();
            if cache_len > 0 && model.pos + n > cache_len {
                return Err(shape_error(
                    "continuous block",
                    format!(
                        "layer {index} cache of {cache_len} cannot hold positions up to {}",
                        model.pos + n
                    ),
                ));
            }
        }
        (model.pos, 0, false)
    };

    preflight_caches(&mut model.instance, start_pos, n);
    let mut local;
    let result = {
        let Model {
            instance,
            scratch,
            batch,
            config,
            hidden_taps,
            isolated_caches,
            ..
        } = model;
        let batch = match batch.as_mut() {
            Some(batch) => batch,
            None => {
                local = BatchScratch::new(instance, total).ok_or_else(|| {
                    shape_error("continuous block", "cannot allocate a batch scratch")
                })?;
                &mut local
            }
        };
        let isolated = if prefix == BlockPrefix::Guided {
            Some(isolated_caches.as_mut_slice())
        } else {
            None
        };
        // One chunk: `total` is within `max_batch`, checked above.
        chunk_forward(
            instance,
            scratch,
            batch,
            config,
            hidden_taps,
            Input::Rows { data: rows, hidden },
            BatchTarget::Prefill {
                start_pos,
                position_offset,
                rope: RopeDecode::default(),
                positions_3d: None,
                non_causal: true,
                causal_prefix: 0,
                isolated,
            },
            Emit::None,
            Some(out),
            None,
        )
    };
    if swapped {
        for (layer, cache) in model
            .instance
            .layers
            .iter_mut()
            .zip(model.isolated_caches.iter_mut())
        {
            std::mem::swap(&mut layer.attn_cache, cache);
        }
    }
    result?;
    Ok(())
}

fn block_commit_rows_into(
    model: &mut Model,
    commit_tokens: &[i32],
    rows: &[f32],
    prefix: BlockPrefix,
    out: &mut Vec<f32>,
) -> Result<(), ForwardError> {
    if commit_tokens.is_empty() {
        return block_rows_into(model, rows, prefix, out);
    }
    let hidden = model.dims.hidden;
    if hidden == 0 || !rows.len().is_multiple_of(hidden) {
        return Err(shape_error(
            "continuous block",
            format!("{} values are not whole rows of {hidden}", rows.len()),
        ));
    }
    let c = commit_tokens.len();
    let noisy_total = rows.len() / hidden;
    let (n_noisy, min_rows) = match prefix {
        BlockPrefix::Guided => (noisy_total / 2, 4),
        BlockPrefix::Cached => (noisy_total, 2),
        BlockPrefix::Without => {
            return Err(shape_error(
                "continuous block",
                "commit+denoise cannot run without prefix",
            ));
        }
    };
    let total = c + noisy_total;
    if !(min_rows..=model.max_batch).contains(&noisy_total)
        || total > model.max_batch
        || (prefix == BlockPrefix::Guided && !noisy_total.is_multiple_of(2))
    {
        return Err(shape_error(
            "continuous block",
            format!(
                "{c}+{noisy_total} rows outside [{min_rows},{}]",
                model.max_batch
            ),
        ));
    }
    let mut check_tokens = Vec::with_capacity(total);
    check_tokens.extend_from_slice(commit_tokens);
    check_tokens.resize(total, 0);
    if let Some(reason) = ineligible_reason(
        &model.instance,
        &check_tokens,
        model.pos,
        model.max_context(),
        model.scratch.scores.len(),
        model.max_batch,
        2,
    ) {
        return Err(ForwardError::Unsupported {
            tensor: "continuous block".to_string(),
            message: reason,
        });
    }
    if let Some(reason) = non_causal_ineligible(&model.instance) {
        return Err(ForwardError::Unsupported {
            tensor: "continuous block".to_string(),
            message: reason,
        });
    }

    if prefix == BlockPrefix::Guided {
        ensure_isolated_caches(&model.instance, &mut model.isolated_caches, n_noisy);
    }

    let main_span = c + n_noisy;
    for (index, layer) in model.instance.layers.iter().enumerate() {
        let cache_len = layer.attn_cache.cache_len();
        if cache_len > 0 && model.pos + main_span > cache_len {
            return Err(shape_error(
                "continuous block",
                format!(
                    "layer {index} cache of {cache_len} cannot hold positions up to {}",
                    model.pos + main_span
                ),
            ));
        }
    }

    let start_pos = model.pos;
    preflight_caches(&mut model.instance, start_pos, main_span);
    let mut local;
    let result = {
        let Model {
            instance,
            scratch,
            batch,
            config,
            hidden_taps,
            isolated_caches,
            ..
        } = model;
        let batch = match batch.as_mut() {
            Some(batch) => batch,
            None => {
                local = BatchScratch::new(instance, total).ok_or_else(|| {
                    shape_error("continuous block", "cannot allocate a batch scratch")
                })?;
                &mut local
            }
        };
        let isolated = if prefix == BlockPrefix::Guided {
            Some(isolated_caches.as_mut_slice())
        } else {
            None
        };
        chunk_forward(
            instance,
            scratch,
            batch,
            config,
            hidden_taps,
            Input::TokensAndRows {
                tokens: commit_tokens,
                rows,
                hidden,
            },
            BatchTarget::Prefill {
                start_pos,
                position_offset: 0,
                rope: RopeDecode::default(),
                positions_3d: None,
                non_causal: true,
                causal_prefix: c,
                isolated,
            },
            Emit::None,
            Some(out),
            None,
        )
    };
    result?;
    model.pos = start_pos + c;
    // Strip the commit rows from `out`, leaving only the noisy residuals.
    let drop_elems = c * hidden;
    let keep_elems = noisy_total * hidden;
    out.copy_within(drop_elems..drop_elems + keep_elems, 0);
    out.truncate(keep_elems);
    Ok(())
}

/// Why a non-causal block of `n` tokens cannot run. Used at draft load time.
pub(crate) fn block_non_causal_ineligible(model: &Model, n: usize) -> Option<String> {
    if n < 2 || n > model.max_batch {
        return Some(format!(
            "block of {n} tokens outside [2,{}]",
            model.max_batch
        ));
    }
    let probe = vec![0i32; n];
    if let Some(reason) = ineligible_reason(
        &model.instance,
        &probe,
        model.pos,
        model.max_context(),
        model.scratch.scores.len(),
        model.max_batch,
        2,
    ) {
        return Some(reason);
    }
    non_causal_ineligible(&model.instance)
}

/// Layer features a non-causal block does not support.
fn non_causal_ineligible(instance: &Instance) -> Option<String> {
    for (index, layer) in instance.layers.iter().enumerate() {
        let why = |what: &str| format!("layer {index}: {what}");
        if layer.is_recurrent {
            return Some(why("recurrent block in a non-causal block"));
        }
        if layer.delta_net.is_some() {
            return Some(why("deltanet block in a non-causal block"));
        }
        if layer.single_norms().is_none() || layer.ngram_embed.is_some() {
            return Some(why("residual streams in a non-causal block"));
        }
        if layer.qsa_indexer.is_some() {
            return Some(why("indexed attention in a non-causal block"));
        }
        if layer.mamba.is_some() {
            return Some(why("mamba block in a non-causal block"));
        }
        if layer.moe.is_some() {
            return Some(why("mixture-of-experts FFN in a non-causal block"));
        }
        if layer.per_layer_input.is_some() || layer.parallel_moe.is_some() {
            return Some(why("gemma4 block in a non-causal block"));
        }
        if layer.attn_gate.is_some() || layer.fused_q_gate {
            return Some(why("gated attention in a non-causal block"));
        }
        if layer.attn_window > 0 || layer.attn_type == "sliding_attention" {
            return Some(why("sliding window in a non-causal block"));
        }
        if layer.post_attn_norm.is_some() || layer.post_ffn_norm.is_some() {
            return Some(why("sandwich norm in a non-causal block"));
        }
    }
    None
}

/// `EnsurePos` for every attention cache and every position the prompt writes.
fn preflight_caches(instance: &mut Instance, start_pos: usize, n: usize) {
    for layer in &mut instance.layers {
        let cache = &mut layer.attn_cache;
        let cache_len = cache.cache_len();
        if cache_len == 0 {
            continue;
        }
        for r in 0..n {
            cache.ensure_pos((start_pos + r) % cache_len);
        }
    }
}

/// Record one layer's residual rows into the tap buffer. Disabled capture is a
/// slot lookup check.
fn capture_tap_batch(taps: &mut HiddenTaps, layer: i32, rows: usize, x: &[f32], hidden: usize) {
    let slot = taps.slot_for(layer);
    if slot < 0 {
        return;
    }
    for r in 0..rows {
        let start = r * hidden;
        taps.store_row(slot, r, &x[start..start + hidden]);
    }
}

#[allow(clippy::too_many_arguments)]
fn run_chunks(
    instance: &mut Instance,
    scratch: &mut Scratch,
    batch: &mut BatchScratch,
    config: &ForwardConfig,
    taps: &mut HiddenTaps,
    input: Input<'_>,
    start_pos: usize,
    position_offset: usize,
    rope: RopeDecode,
    positions_3d: Option<&[[usize; 3]]>,
    emit: Emit,
    non_causal: bool,
    capture_hidden: bool,
    capture_streams: bool,
) -> Result<ChunkResult, ForwardError> {
    let max_batch = batch.max_batch;
    let total = input.len();
    let mut rows = Vec::new();
    let mut all_hidden = Vec::new();
    let mut all_streams = Vec::new();
    let mut captured = false;
    let mut captured_streams = false;
    let mut start = 0usize;
    while start < total {
        let end = (start + max_batch).min(total);
        let count = end - start;
        let chunk_emit = match emit {
            Emit::All => Emit::All,
            Emit::Last if end == total => Emit::Last,
            _ => Emit::None,
        };
        let mut hidden_rows = Vec::new();
        let mut stream_rows = Vec::new();
        let result = chunk_forward(
            instance,
            scratch,
            batch,
            config,
            taps,
            input.slice(start, count),
            BatchTarget::Prefill {
                start_pos: start_pos + start,
                position_offset,
                rope,
                positions_3d: positions_3d.map(|p| &p[start..end]),
                non_causal,
                causal_prefix: 0,
                isolated: None,
            },
            chunk_emit,
            if capture_hidden {
                Some(&mut hidden_rows)
            } else {
                None
            },
            if capture_streams {
                Some(&mut stream_rows)
            } else {
                None
            },
        )?;
        rows.extend(result);
        if capture_hidden {
            all_hidden.extend_from_slice(&hidden_rows);
            captured = true;
        }
        if capture_streams {
            all_streams.extend_from_slice(&stream_rows);
            captured_streams = true;
        }
        start = end;
    }
    Ok(ChunkResult {
        rows,
        hidden: if captured { Some(all_hidden) } else { None },
        streams: if captured_streams {
            Some(all_streams)
        } else {
            None
        },
    })
}

/// Whether the LM head can run inside the chunk (`batchHeadRows`): a small
/// BF16 batch or a batched quantized projection.
fn batch_head_rows(weight: &Weight, n: usize) -> bool {
    matches!(
        projection_for(weight, n),
        Projection::SmallBatchBf16 | Projection::QuantGemm
    )
}

enum BatchTarget<'a, 'b> {
    Prefill {
        /// Cache position of the first row.
        start_pos: usize,
        /// Added to `start_pos` for the model position (RoPE and the llama 4
        /// query scale): a prefix-free block stores at cache position 0 while
        /// keeping the absolute positions it stands in for.
        position_offset: usize,
        /// Signed offset applied to 1D RoPE positions (after a 3D MRoPE prefill),
        /// plus optional per-axis decode MRoPE deltas.
        rope: RopeDecode,
        /// Per-row `[t, h, w]` position IDs for this chunk during 3D MRoPE prefill.
        positions_3d: Option<&'a [[usize; 3]]>,
        non_causal: bool,
        /// Number of leading rows in this chunk that attend causally before
        /// the trailing `non_causal` (and optional `isolated`) rows. Zero for
        /// plain causal or plain bidirectional passes.
        causal_prefix: usize,
        /// One empty cache per layer when the batch is two halves at the same
        /// positions: the first attends the prefix and stores into the layer
        /// caches, the second sees only itself through these. Guidance runs
        /// its conditional and unconditional branches this way, so both share
        /// every projection. Only valid with `non_causal`.
        isolated: Option<&'a mut [AttnCache]>,
    },
    Decode {
        seqs: &'a mut [&'b mut SequenceState],
        rope: RopeDecode,
    },
}

impl<'b> BatchTarget<'_, 'b> {
    fn reborrow(&mut self) -> BatchTarget<'_, 'b> {
        match self {
            Self::Prefill {
                start_pos,
                position_offset,
                rope,
                positions_3d,
                non_causal,
                causal_prefix,
                isolated,
            } => BatchTarget::Prefill {
                start_pos: *start_pos,
                position_offset: *position_offset,
                rope: *rope,
                positions_3d: *positions_3d,
                non_causal: *non_causal,
                causal_prefix: *causal_prefix,
                isolated: isolated.as_deref_mut(),
            },
            Self::Decode { seqs, rope } => BatchTarget::Decode { seqs, rope: *rope },
        }
    }

    /// Model position of row `r`, for RoPE and the llama 4 query scale. The
    /// isolated half repeats the conditional half's positions.
    fn row_pos(&self, r: usize, n: usize) -> usize {
        match self {
            Self::Prefill {
                start_pos,
                position_offset,
                causal_prefix,
                isolated,
                ..
            } => {
                let c = *causal_prefix;
                let r = match isolated {
                    Some(_) if r >= c + (n - c) / 2 => r - (n - c) / 2,
                    _ => r,
                };
                start_pos + position_offset + r
            }
            Self::Decode { seqs, .. } => seqs[r].pos,
        }
    }

    fn is_non_causal(&self) -> bool {
        matches!(
            self,
            Self::Prefill {
                non_causal: true,
                ..
            }
        )
    }
}

/// `batchPrefillChunk.forEachRow`.
#[allow(clippy::too_many_arguments)]
fn chunk_forward(
    instance: &mut Instance,
    scratch: &mut Scratch,
    batch: &mut BatchScratch,
    config: &ForwardConfig,
    taps: &mut HiddenTaps,
    input: Input<'_>,
    mut target: BatchTarget<'_, '_>,
    emit: Emit,
    hidden_out: Option<&mut Vec<f32>>,
    streams_out: Option<&mut Vec<f32>>,
) -> Result<Vec<Vec<f32>>, ForwardError> {
    let _non_causal = target.is_non_causal();
    let n = input.len();
    let hidden = batch.hidden;
    let eps = instance.rms_epsilon;
    let use_gelu = instance.config.hidden_act.contains("gelu");

    // Taps describe the forward just performed, so the row counter restarts
    // per chunk.
    taps.reset_rows();

    if config.engram_prefetch
        && let Input::Tokens { tokens, .. } = input
    {
        match &target {
            BatchTarget::Prefill { .. } => {
                crate::forward::streams::prefetch_engram_rows_with_buf(
                    instance,
                    tokens,
                    &mut scratch.streams,
                );
            }
            BatchTarget::Decode { seqs, .. } => {
                crate::forward::streams::prefetch_engram_rows_for_sequences(
                    instance,
                    seqs,
                    tokens,
                    &mut scratch.streams,
                );
            }
        }
    }

    match input {
        Input::Tokens { tokens, embeds } => {
            for (r, &tok) in tokens.iter().enumerate() {
                let row = &mut batch.x[r * hidden..(r + 1) * hidden];
                match embeds.and_then(|embeds| embeds[r].as_deref()) {
                    Some(override_row) => {
                        if override_row.len() != hidden {
                            return Err(shape_error(
                                "input embed",
                                format!("row {r} is {} wide, want {hidden}", override_row.len()),
                            ));
                        }
                        row.copy_from_slice(override_row);
                    }
                    None => {
                        embed_row(&instance.embeddings, tok as usize, row)?;
                        if let Some(norm) = &instance.embedding_norm {
                            rms_norm(&mut batch.norm[..hidden], row, &norm.values, eps);
                            row.copy_from_slice(&batch.norm[..hidden]);
                        }
                    }
                }
            }
            scale_embeddings(&mut batch.x[..n * hidden], config, instance.mu_p_scale);
        }
        // Continuous rows are already model-space activations: the embedding
        // multiplier and muP scale apply to embedded tokens only.
        Input::Rows { data, .. } => {
            if data.len() < n * hidden {
                return Err(shape_error(
                    "continuous rows",
                    format!("{} values for {n} rows of {hidden}", data.len()),
                ));
            }
            batch.x[..n * hidden].copy_from_slice(&data[..n * hidden]);
        }
        Input::TokensAndRows { tokens, rows, .. } => {
            let c = tokens.len();
            let noisy_elems = (n - c) * hidden;
            if rows.len() < noisy_elems {
                return Err(shape_error(
                    "continuous rows",
                    format!("{} values for {} rows of {hidden}", rows.len(), n - c),
                ));
            }
            for (r, &tok) in tokens.iter().enumerate() {
                let row = &mut batch.x[r * hidden..(r + 1) * hidden];
                embed_row(&instance.embeddings, tok as usize, row)?;
                if let Some(norm) = &instance.embedding_norm {
                    rms_norm(&mut batch.norm[..hidden], row, &norm.values, eps);
                    row.copy_from_slice(&batch.norm[..hidden]);
                }
            }
            scale_embeddings(&mut batch.x[..c * hidden], config, instance.mu_p_scale);
            batch.x[c * hidden..n * hidden].copy_from_slice(&rows[..noisy_elems]);
        }
    }
    let streams = match &instance.head_input {
        crate::runtime::HeadInput::Streams(head) => head.streams,
        _ => 0,
    };
    let width = streams * hidden;
    if streams > 0 {
        // Every stream starts as the embedded token.
        for r in 0..n {
            let x = &batch.x[r * hidden..(r + 1) * hidden];
            for stream in batch.st_state[r * width..(r + 1) * width].chunks_exact_mut(hidden) {
                stream.copy_from_slice(x);
            }
        }
    }

    // Hidden taps: the embedding output (layer -1) then each layer's post-FFN
    // residual. Read-only.
    capture_tap_batch(taps, -1, n, &batch.x, hidden);

    for index in 0..instance.layers.len() {
        if streams > 0 {
            if let Some(block) = instance.layers[index].ngram_embed.as_deref_mut() {
                for (r, &token) in input.tokens().iter().enumerate() {
                    // A decode row reads and advances its own sequence's
                    // history and conv state.
                    let mut seq_state = match &mut target {
                        BatchTarget::Decode { seqs, .. } => {
                            Some(seqs[r].recurrent.ngram_state_mut(index).ok_or_else(|| {
                                shape_error(
                                    &format!("layer {index}"),
                                    "missing sequence n-gram state",
                                )
                            })?)
                        }
                        BatchTarget::Prefill { .. } => None,
                    };
                    if let Some((history, conv)) = &mut seq_state {
                        std::mem::swap(&mut block.history, *history);
                        std::mem::swap(&mut block.conv_state, *conv);
                    }
                    let result = crate::forward::streams::ngram_add(
                        block,
                        crate::forward::streams::NgramInput {
                            index,
                            token: i64::from(token),
                            hidden,
                            eps,
                        },
                        &mut batch.st_state[r * width..(r + 1) * width],
                        &mut scratch.streams,
                        &mut scratch.quant_q16,
                        &mut scratch.quant_scales,
                    );
                    if let Some((history, conv)) = &mut seq_state {
                        std::mem::swap(&mut block.history, *history);
                        std::mem::swap(&mut block.conv_state, *conv);
                    }
                    result?;
                }
            }
            stream_read_rows(instance, scratch, batch, index, Sublayer::Attn, n)?;
        } else {
            let (attn_norm, _) = instance.layers[index]
                .single_norms()
                .ok_or_else(|| shape_error(&format!("layer {index}"), STREAMS_REFUSED))?;
            for r in 0..n {
                let row = r * hidden;
                rms_norm(
                    &mut batch.norm[row..row + hidden],
                    &batch.x[row..row + hidden],
                    &attn_norm.values,
                    eps,
                );
            }
        }
        if instance.layers[index].delta_net.is_some() {
            deltanet_block(instance, scratch, batch, index, target.reborrow(), n)?;
        } else if instance.layers[index].is_recurrent {
            shortconv_block(instance, scratch, batch, index, target.reborrow(), n)?;
        } else {
            attention_block(
                instance,
                scratch,
                batch,
                config,
                index,
                target.reborrow(),
                n,
            )?;
        }
        if streams > 0 {
            stream_write_rows(batch, streams, n)?;
            stream_read_rows(instance, scratch, batch, index, Sublayer::Ffn, n)?;
        } else {
            let post_eps = if config.post_norm_eps > 0.0 {
                config.post_norm_eps
            } else {
                eps
            };
            add_block_residual(
                batch,
                instance.layers[index].post_attn_norm.as_ref(),
                n,
                post_eps,
                residual_scale(config),
            );
            let (_, ffn_norm) = instance.layers[index]
                .single_norms()
                .ok_or_else(|| shape_error(&format!("layer {index}"), STREAMS_REFUSED))?;
            for r in 0..n {
                let row = r * hidden;
                rms_norm(
                    &mut batch.norm[row..row + hidden],
                    &batch.x[row..row + hidden],
                    &ffn_norm.values,
                    eps,
                );
            }
        }
        ffn_block(instance, scratch, batch, index, n, use_gelu)?;
        if streams > 0 {
            stream_write_rows(batch, streams, n)?;
        } else {
            let post_eps = if config.post_norm_eps > 0.0 {
                config.post_norm_eps
            } else {
                eps
            };
            add_block_residual(
                batch,
                instance.layers[index].post_ffn_norm.as_ref(),
                n,
                post_eps,
                residual_scale(config),
            );
        }
        capture_tap_batch(taps, index as i32, n, &batch.x, hidden);
    }

    if let Some(out) = hidden_out {
        out.clear();
        out.extend_from_slice(&batch.x[..n * hidden]);
    }
    if let Some(out) = streams_out {
        out.clear();
        if streams > 0 {
            out.extend_from_slice(&batch.st_state[..n * streams * hidden]);
        }
    }

    let vocab = instance.config.vocab_size;
    let first = match emit {
        Emit::None => {
            if crate::taps::is_wanted(instance.output.name()) {
                head_inputs(instance, scratch, batch, 0, n)?;
                crate::taps::record_batch(
                    instance.output.name(),
                    &batch.norm[..n * hidden],
                    n,
                    hidden,
                );
            }
            return Ok(Vec::new());
        }
        Emit::Last => n - 1,
        Emit::All => 0,
    };
    let rows = n - first;
    if first > 0 && crate::taps::is_wanted(instance.output.name()) {
        head_inputs(instance, scratch, batch, 0, n)?;
        crate::taps::record_batch(
            instance.output.name(),
            &batch.norm[..first * hidden],
            first,
            hidden,
        );
    } else {
        head_inputs(instance, scratch, batch, first, n)?;
    }
    let normed = &batch.norm[first * hidden..n * hidden];
    if rows > 1 && batch_head_rows(&instance.output, rows) {
        let mut block = vec![0.0f32; rows * vocab];
        project_rows(
            &mut block,
            &instance.output,
            normed,
            rows,
            &mut scratch.quant_q16,
            &mut scratch.quant_scales,
        )?;
        let mut out = Vec::with_capacity(rows);
        for row in block.chunks_exact(vocab) {
            let mut row = row.to_vec();
            finish_logits(config, &mut row);
            out.push(row);
        }
        return Ok(out);
    }
    let mut out = Vec::with_capacity(rows);
    for row in normed.chunks_exact(hidden) {
        matvec(
            &mut scratch.logits[..vocab],
            &instance.output,
            row,
            &mut scratch.quant_q16,
            &mut scratch.quant_scales,
        )?;
        finish_logits(config, &mut scratch.logits[..vocab]);
        out.push(scratch.logits[..vocab].to_vec());
    }
    Ok(out)
}

/// The output head's input for rows `first..n` into `batch.norm`: the final
/// norm of the residual, or the head mixer's reduction of the streams.
fn head_inputs(
    instance: &Instance,
    scratch: &mut Scratch,
    batch: &mut BatchScratch,
    first: usize,
    n: usize,
) -> Result<(), ForwardError> {
    let hidden = batch.hidden;
    let eps = instance.rms_epsilon;
    match &instance.head_input {
        HeadInput::Streams(mixer) => {
            let width = mixer.streams * hidden;
            let BatchScratch {
                norm,
                st_state,
                st_normed,
                st_low,
                st_up,
                st_inject,
                ..
            } = batch;
            mix_read_rows(
                mixer,
                &st_state[first * width..n * width],
                &mut norm[first * hidden..n * hidden],
                MixRows {
                    normed: st_normed,
                    low: st_low,
                    up: st_up,
                    inject: st_inject,
                },
                n - first,
                hidden,
                eps,
                &mut scratch.quant_q16,
                &mut scratch.quant_scales,
            )
        }
        HeadInput::Norm(output_norm) => {
            for r in first..n {
                let row = r * hidden;
                rms_norm(
                    &mut batch.norm[row..row + hidden],
                    &batch.x[row..row + hidden],
                    &output_norm.values,
                    eps,
                );
            }
            Ok(())
        }
    }
}

/// Reads every row's sublayer input from its streams into `batch.norm`,
/// leaving the write-back weights in `batch.st_inject`.
fn stream_read_rows(
    instance: &Instance,
    scratch: &mut Scratch,
    batch: &mut BatchScratch,
    index: usize,
    sublayer: Sublayer,
    n: usize,
) -> Result<(), ForwardError> {
    let hidden = batch.hidden;
    let Residual::Streams { attn, ffn } = &instance.layers[index].residual else {
        return Err(shape_error(&format!("layer {index}"), "no streams to read"));
    };
    let mixer = match sublayer {
        Sublayer::Attn => attn,
        Sublayer::Ffn => ffn,
    };
    let BatchScratch {
        norm,
        st_state,
        st_normed,
        st_low,
        st_up,
        st_inject,
        ..
    } = batch;
    mix_read_rows(
        mixer,
        &st_state[..n * mixer.streams * hidden],
        &mut norm[..n * hidden],
        MixRows {
            normed: st_normed,
            low: st_low,
            up: st_up,
            inject: st_inject,
        },
        n,
        hidden,
        instance.rms_epsilon,
        &mut scratch.quant_q16,
        &mut scratch.quant_scales,
    )
}

/// Writes every row's sublayer output (`batch.proj`) back into its streams
/// with the weights the last read left.
fn stream_write_rows(
    batch: &mut BatchScratch,
    streams: usize,
    n: usize,
) -> Result<(), ForwardError> {
    let hidden = batch.hidden;
    let width = streams * hidden;
    for r in 0..n {
        stream_write_back(
            &mut batch.st_state[r * width..(r + 1) * width],
            &batch.proj[r * hidden..(r + 1) * hidden],
            &batch.st_inject[r * streams..(r + 1) * streams],
        )
        .map_err(|message| shape_error("stream write-back", message))?;
    }
    Ok(())
}

// ---------------------------------------------------------------------------
// Projection dispatcher
// ---------------------------------------------------------------------------

/// `useSmallBatchBF16`.
fn use_small_batch_bf16(weight: &Weight, n: usize) -> bool {
    (1..=SMALL_BATCH_MAX_ROWS).contains(&n)
        && cpu::features().avx2
        && matches!(
            weight,
            Weight::Dense { mat, .. } | Weight::DensePacked { mat, .. } if mat.dtype == DType::BF16
        )
        && !weight.raw().is_empty()
}

/// Below this many multiply-adds a batched projection is slower than one
/// matvec per row.
const PREFILL_GEMM_MIN_WORK: usize = 1 << 18;

/// The kernel [`project_rows`] runs for a projection of `n` rows.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Projection {
    /// The 16-row-capped BF16 batch.
    SmallBatchBf16,
    /// The batched quantized GEMM, over the int8 cache or a packed 4-bit
    /// payload read in place.
    QuantGemm,
    /// The tiled dense GEMM.
    TiledGemm,
    /// One matvec per activation row.
    PerRow,
}

/// The dispatch decision, in the order the kernels are tried.
///
/// A quantized weight reaches [`Projection::QuantGemm`] only when
/// [`can_batch_quant`] accepts its layout, which is what decides the block
/// count and therefore whether a wide projection is batched at all.
fn projection_for(weight: &Weight, n: usize) -> Projection {
    if use_small_batch_bf16(weight, n) {
        return Projection::SmallBatchBf16;
    }
    if n >= 2 && can_batch_quant(&quant_mat_for_batch(weight)) {
        return Projection::QuantGemm;
    }
    if n > 1 && supported_gemm_weight(weight) {
        return Projection::TiledGemm;
    }
    Projection::PerRow
}

/// Projects `n` rows through `weight`, choosing batched GEMM or per-row matvec
/// based on total work.
pub(crate) fn project_batch(
    dst: &mut [f32],
    weight: &Weight,
    src: &[f32],
    n: usize,
    quant_q16: &mut [i16],
    quant_scales: &mut [f32],
) -> Result<(), ForwardError> {
    let work = n
        .saturating_mul(weight.rows())
        .saturating_mul(weight.cols());
    if n >= 2 && work >= PREFILL_GEMM_MIN_WORK {
        project_rows(dst, weight, src, n, quant_q16, quant_scales)
    } else {
        let rows = weight.rows();
        let cols = weight.cols();
        for row in 0..n {
            matvec(
                &mut dst[row * rows..(row + 1) * rows],
                weight,
                &src[row * cols..(row + 1) * cols],
                quant_q16,
                quant_scales,
            )?;
        }
        Ok(())
    }
}

/// Projects `n` rows through two weights that share the same input `src`,
/// reusing one activation quantization pass when both weights take direct
/// 4-bit pre-quantized dispatch.
#[allow(clippy::too_many_arguments)]
fn project_rows_pair(
    dst_a: &mut [f32],
    weight_a: &Weight,
    dst_b: &mut [f32],
    weight_b: &Weight,
    src: &[f32],
    n: usize,
    quant_q16: &mut [i16],
    quant_scales: &mut [f32],
) -> Result<(), ForwardError> {
    let rows_a = weight_a.rows();
    let rows_b = weight_b.rows();
    let cols = weight_a.cols();
    if rows_a > 0
        && rows_b > 0
        && cols > 0
        && weight_b.cols() == cols
        && n >= 2
        && dst_a.len() >= n * rows_a
        && dst_b.len() >= n * rows_b
        && src.len() >= n * cols
        && projection_for(weight_a, n) == Projection::QuantGemm
        && projection_for(weight_b, n) == Projection::QuantGemm
    {
        let qa = quant_mat_for_batch(weight_a);
        let qb = quant_mat_for_batch(weight_b);
        let src_s = &src[..n * cols];
        if matmat_quant_pair(
            &mut dst_a[..n * rows_a],
            &qa,
            &mut dst_b[..n * rows_b],
            &qb,
            src_s,
            n,
        ) {
            if crate::taps::is_active() {
                crate::taps::record_batch(weight_a.name(), src_s, n, cols);
                crate::taps::record_batch(weight_b.name(), src_s, n, cols);
            }
            return Ok(());
        }
    }
    project_rows(dst_a, weight_a, src, n, quant_q16, quant_scales)?;
    project_rows(dst_b, weight_b, src, n, quant_q16, quant_scales)
}

/// Project rows: small-batch BF16, batched quantized, tiled GEMM, or one
/// matvec per row, in dispatch priority order.
pub(crate) fn project_rows(
    dst: &mut [f32],
    weight: &Weight,
    src: &[f32],
    n: usize,
    quant_q16: &mut [i16],
    quant_scales: &mut [f32],
) -> Result<(), ForwardError> {
    let rows = weight.rows();
    let cols = weight.cols();
    if rows == 0 || cols == 0 || n == 0 {
        return Ok(());
    }
    if dst.len() < n * rows || src.len() < n * cols {
        return Err(shape_error(
            weight.name(),
            format!(
                "batched projection needs {n} rows but buffers hold {} x {}",
                dst.len(),
                src.len()
            ),
        ));
    }
    let dst = &mut dst[..n * rows];
    let src = &src[..n * cols];

    let proj = projection_for(weight, n);
    if !matches!(proj, Projection::PerRow) && crate::taps::is_active() {
        crate::taps::record_batch(weight.name(), src, n, cols);
    }
    match proj {
        Projection::SmallBatchBf16 => {
            let mat = weight.mat();
            let w = Bf16Mat {
                rows: mat.rows,
                cols: mat.cols,
                stride: mat.stride,
                raw: mat.raw(),
            };
            matmat_bf16(dst, &w, src, n);
            return Ok(());
        }
        Projection::QuantGemm => {
            let quant = quant_mat_for_batch(weight);
            matmat_quant(dst, &quant, src, n);
            return Ok(());
        }
        Projection::TiledGemm => {
            let config = select_gemm_config(n, cols, rows);
            let weight_ref = weight_ref(weight)?;
            let mut c = MatMut {
                rows: n,
                cols: rows,
                stride: rows,
                data: dst,
            };
            let a = MatRef {
                rows: n,
                cols,
                stride: cols,
                data: src,
            };
            gemm_par_wt(config, &mut c, &a, &weight_ref, 1.0, 0.0, 0);
            return Ok(());
        }
        Projection::PerRow => {}
    }
    for r in 0..n {
        matvec(
            &mut dst[r * rows..(r + 1) * rows],
            weight,
            &src[r * cols..(r + 1) * cols],
            quant_q16,
            quant_scales,
        )?;
    }
    Ok(())
}

/// The `GemmWT` weight view for a contiguous slice of dense rows.
fn dense_weight_ref<'a>(
    label: &str,
    rows: usize,
    cols: usize,
    stride: usize,
    dtype: DType,
    raw: &'a [u8],
) -> Result<WeightRef<'a>, ForwardError> {
    match dtype {
        DType::F32 => {
            let data = bytes_as_f32(raw)
                .ok_or_else(|| shape_error(label, "f32 payload cannot be viewed as f32"))?;
            Ok(WeightRef::F32(MatRef {
                rows,
                cols,
                stride,
                data,
            }))
        }
        DType::F16 | DType::BF16 => Ok(WeightRef::Raw {
            rows,
            cols,
            stride,
            dtype,
            raw,
        }),
        other => Err(shape_error(label, format!("tiled GEMM dtype {other}"))),
    }
}

/// The `GemmParWT` weight view for a dense f32/f16/bf16 projection.
fn weight_ref(weight: &Weight) -> Result<WeightRef<'_>, ForwardError> {
    match weight {
        Weight::DensePacked { packed, .. } => Ok(WeightRef::PackedF32(packed)),
        Weight::Dense { mat, .. } => dense_weight_ref(
            weight.name(),
            mat.rows,
            mat.cols,
            mat.stride,
            mat.dtype,
            mat.raw(),
        ),
        _ => Err(shape_error(
            weight.name(),
            "tiled GEMM needs a dense weight",
        )),
    }
}

/// Serial row-batched projection over contiguous rows `row0..row0 + row_count`
/// of a dense [`Mat`], writing `[n, row_count]` row-major into `dst`.
///
/// Used inside expert-parallel workers so each worker projects its active
/// expert's token group on-stack without spawning nested Rayon tasks.
pub(crate) fn project_dense_mat_rows_serial(
    label: &str,
    dst: &mut [f32],
    mat: &Mat,
    row0: usize,
    row_count: usize,
    src: &[f32],
    n: usize,
) -> Result<(), ForwardError> {
    if row_count == 0 || mat.cols == 0 || n == 0 {
        return Ok(());
    }
    let Some(row1) = row0.checked_add(row_count) else {
        return Err(shape_error(label, "row range overflows usize"));
    };
    if row1 > mat.rows || mat.stride < mat.cols {
        return Err(shape_error(label, "dense row range out of matrix bounds"));
    }
    if dst.len() < n * row_count || src.len() < n * mat.cols {
        return Err(shape_error(
            label,
            format!(
                "serial batched projection needs {n} rows but buffers hold {} x {}",
                dst.len(),
                src.len()
            ),
        ));
    }
    let elem_bytes = match mat.dtype {
        DType::F32 => 4usize,
        DType::F16 | DType::BF16 => 2usize,
        other => {
            return Err(shape_error(
                label,
                format!("unsupported dense dtype {other}"),
            ));
        }
    };
    let row_bytes = mat
        .stride
        .checked_mul(elem_bytes)
        .ok_or_else(|| shape_error(label, "row stride byte overflow"))?;
    let byte_start = row0
        .checked_mul(row_bytes)
        .ok_or_else(|| shape_error(label, "row start byte overflow"))?;
    let byte_len = (row_count - 1)
        .checked_mul(row_bytes)
        .and_then(|b| b.checked_add(mat.cols * elem_bytes))
        .ok_or_else(|| shape_error(label, "row slice length overflow"))?;
    let sliced = mat
        .raw()
        .get(byte_start..byte_start + byte_len)
        .ok_or_else(|| shape_error(label, "dense row slice past buffer end"))?;
    let dst = &mut dst[..n * row_count];
    let src = &src[..n * mat.cols];

    if mat.dtype == DType::BF16
        && (1..=SMALL_BATCH_MAX_ROWS).contains(&n)
        && cpu::features().avx2
        && cpu::features().fma
    {
        let w = Bf16Mat {
            rows: row_count,
            cols: mat.cols,
            stride: mat.stride,
            raw: sliced,
        };
        matmat_bf16_serial(dst, &w, src, n);
        return Ok(());
    }

    let wref = dense_weight_ref(label, row_count, mat.cols, mat.stride, mat.dtype, sliced)?;
    let cfg = select_gemm_config(n, mat.cols, row_count);
    let mut c = MatMut {
        rows: n,
        cols: row_count,
        stride: row_count,
        data: dst,
    };
    let a = MatRef {
        rows: n,
        cols: mat.cols,
        stride: mat.cols,
        data: src,
    };
    gemm_wt_serial(cfg, &mut c, &a, &wref, 1.0, 0.0);
    Ok(())
}

/// Serial row-batched projection through a whole [`Weight`], for use inside
/// expert-parallel MoE prefill workers.
pub(crate) fn project_weight_rows_serial(
    dst: &mut [f32],
    weight: &Weight,
    src: &[f32],
    n: usize,
    quant_q16: &mut [i16],
    quant_scales: &mut [f32],
) -> Result<(), ForwardError> {
    let rows = weight.rows();
    let cols = weight.cols();
    if rows == 0 || cols == 0 || n == 0 {
        return Ok(());
    }
    match weight {
        Weight::DensePacked { mat, packed, .. } => {
            if n <= SMALL_BATCH_MAX_ROWS && cpu::features().avx2 && cpu::features().fma {
                project_dense_mat_rows_serial(weight.name(), dst, mat, 0, mat.rows, src, n)
            } else {
                if dst.len() < n * rows || src.len() < n * cols {
                    return Err(shape_error(
                        weight.name(),
                        format!(
                            "serial batched projection needs {n} rows but buffers hold {} x {}",
                            dst.len(),
                            src.len()
                        ),
                    ));
                }
                let cfg = select_gemm_config(n, cols, rows);
                let mut c = MatMut {
                    rows: n,
                    cols: rows,
                    stride: rows,
                    data: &mut dst[..n * rows],
                };
                let a = MatRef {
                    rows: n,
                    cols,
                    stride: cols,
                    data: &src[..n * cols],
                };
                gemm_wt_serial(cfg, &mut c, &a, &WeightRef::PackedF32(packed), 1.0, 0.0);
                Ok(())
            }
        }
        Weight::Dense { mat, .. } => {
            project_dense_mat_rows_serial(weight.name(), dst, mat, 0, mat.rows, src, n)
        }
        Weight::Quant { .. } | Weight::Packed4 { .. } | Weight::QuantRaw { .. } => {
            if dst.len() < n * rows || src.len() < n * cols {
                return Err(shape_error(
                    weight.name(),
                    format!(
                        "serial batched projection needs {n} rows but buffers hold {} x {}",
                        dst.len(),
                        src.len()
                    ),
                ));
            }
            let qm = quant_mat_for_batch(weight);
            if can_batch_quant(&qm) {
                matmat_quant_serial(&mut dst[..n * rows], &qm, &src[..n * cols], n);
                return Ok(());
            }
            for r in 0..n {
                matvec(
                    &mut dst[r * rows..(r + 1) * rows],
                    weight,
                    &src[r * cols..(r + 1) * cols],
                    quant_q16,
                    quant_scales,
                )?;
            }
            Ok(())
        }
    }
}

fn project(
    scratch: &mut Scratch,
    dst: &mut [f32],
    weight: &Weight,
    src: &[f32],
    n: usize,
) -> Result<(), ForwardError> {
    project_rows(
        dst,
        weight,
        src,
        n,
        &mut scratch.quant_q16,
        &mut scratch.quant_scales,
    )
}

/// Single-pass decision forward (`d1_attention`) returning logits at
/// `code_slots` and post-`output_norm` hidden states at `pointer_slots` and
/// `0..state_width`.
///
/// Full-attention layers use `mask` (`Causal`, `State`, `Prompt`, or `Set`),
/// while `short_conv`, `delta_net`, and `sliding_attention` layers remain
/// causal over the packed sequence. Always starts from and leaves the model in
/// a clean reset state.
pub fn forward_slots(
    model: &mut Model,
    tokens: &[i32],
    mask: &DecisionMask<'_>,
    code_slots: &[usize],
    pointer_slots: &[usize],
    state_width: usize,
) -> Result<SlotReadout, ForwardError> {
    let n = tokens.len();
    if n == 0 {
        return Err(shape_error("forward_slots", "no tokens to run"));
    }
    if n > model.max_context() {
        return Err(ForwardError::ContextExceeded {
            pos: n - 1,
            max: model.max_context(),
        });
    }
    if state_width > n {
        return Err(shape_error(
            "forward_slots",
            format!("state_width {state_width} exceeds sequence length {n}"),
        ));
    }
    for &slot in code_slots.iter().chain(pointer_slots.iter()) {
        if slot >= n {
            return Err(shape_error(
                "forward_slots",
                format!("slot index {slot} out of bounds for sequence length {n}"),
            ));
        }
    }
    let ranges = visible_key_ranges(mask, n).map_err(|msg| shape_error("forward_slots", msg))?;

    model.reset();
    let vocab = model.instance.config.vocab_size;
    if vocab == 0 {
        return Err(shape_error("forward_slots", "missing vocab size"));
    }
    for &tok in tokens {
        if tok < 0 || (tok as usize) >= vocab {
            return Err(ForwardError::TokenOutOfRange { token: tok, vocab });
        }
    }
    if matches!(model.instance.head_input, HeadInput::Streams(_)) {
        return Err(ForwardError::Unsupported {
            tensor: "forward_slots".to_string(),
            message: "multi-stream residual models are not supported on forward_slots".to_string(),
        });
    }
    for (idx, layer) in model.instance.layers.iter().enumerate() {
        if layer.mamba.is_some()
            || layer.qsa_indexer.is_some()
            || layer.moe.is_some()
            || layer.round_activations_bf16
            || layer.per_layer_input.is_some()
            || layer.shared_kv_source.is_some()
        {
            return Err(ForwardError::Unsupported {
                tensor: format!("layer {idx}"),
                message: "layer mechanism is not supported on forward_slots".to_string(),
            });
        }
    }

    preflight_caches(&mut model.instance, 0, n);
    let chunk_cap = n.min(model.max_batch.max(64));
    let mut local_batch;
    let result = {
        let Model {
            instance,
            scratch,
            batch,
            config,
            ..
        } = model;
        let batch = match batch.as_mut() {
            Some(b) if b.max_batch >= chunk_cap => b,
            _ => {
                local_batch = BatchScratch::new(instance, chunk_cap).ok_or_else(|| {
                    shape_error("forward_slots", "cannot allocate a batch scratch")
                })?;
                &mut local_batch
            }
        };
        run_slots_layers(
            instance,
            scratch,
            batch,
            config,
            tokens,
            mask,
            &ranges,
            code_slots,
            pointer_slots,
            state_width,
        )
    };
    model.reset();
    result
}

#[allow(clippy::too_many_arguments)]
fn run_slots_layers(
    instance: &mut Instance,
    scratch: &mut Scratch,
    batch: &mut BatchScratch,
    config: &ForwardConfig,
    tokens: &[i32],
    mask: &DecisionMask<'_>,
    ranges: &[[(usize, usize); 2]],
    code_slots: &[usize],
    pointer_slots: &[usize],
    state_width: usize,
) -> Result<SlotReadout, ForwardError> {
    let n = tokens.len();
    let hidden = batch.hidden;
    let q_dim = batch.q_dim;
    let kv_stride = batch.kv_stride;
    let eps = instance.rms_epsilon;
    let use_gelu = instance.config.hidden_act.contains("gelu");
    let chunk_cap = batch.max_batch.min(n).max(1);

    let mut x_all = vec![0.0f32; n * hidden];
    for (r, &tok) in tokens.iter().enumerate() {
        let row = &mut x_all[r * hidden..(r + 1) * hidden];
        embed_row(&instance.embeddings, tok as usize, row)?;
        if let Some(norm) = &instance.embedding_norm {
            rms_norm(&mut batch.norm[..hidden], row, &norm.values, eps);
            row.copy_from_slice(&batch.norm[..hidden]);
        }
    }
    scale_embeddings(&mut x_all, config, instance.mu_p_scale);

    for index in 0..instance.layers.len() {
        let is_full_masked = !instance.layers[index].is_recurrent
            && instance.layers[index].delta_net.is_none()
            && instance.layers[index].attn_window == 0
            && !matches!(mask, DecisionMask::Causal);

        if !is_full_masked {
            let mut start = 0;
            while start < n {
                let c = (n - start).min(chunk_cap);
                batch.x[..c * hidden].copy_from_slice(&x_all[start * hidden..(start + c) * hidden]);
                let (attn_norm, _) = instance.layers[index]
                    .single_norms()
                    .ok_or_else(|| shape_error(&format!("layer {index}"), STREAMS_REFUSED))?;
                for r in 0..c {
                    let row = r * hidden;
                    rms_norm(
                        &mut batch.norm[row..row + hidden],
                        &batch.x[row..row + hidden],
                        &attn_norm.values,
                        eps,
                    );
                }
                let target = BatchTarget::Prefill {
                    start_pos: start,
                    position_offset: 0,
                    rope: RopeDecode::default(),
                    positions_3d: None,
                    non_causal: false,
                    causal_prefix: 0,
                    isolated: None,
                };
                if instance.layers[index].delta_net.is_some() {
                    deltanet_block(instance, scratch, batch, index, target, c)?;
                } else if instance.layers[index].is_recurrent {
                    shortconv_block(instance, scratch, batch, index, target, c)?;
                } else {
                    attention_block(instance, scratch, batch, config, index, target, c)?;
                }
                finish_layer_post_attn_and_ffn(
                    instance, scratch, batch, config, index, c, use_gelu,
                )?;
                x_all[start * hidden..(start + c) * hidden].copy_from_slice(&batch.x[..c * hidden]);
                start += c;
            }
        } else {
            // Bidirectional/set full-attention layer:
            // Pass 1: chunked Q/K/V projection + bias + QK-norm + RoPE across [0..n).
            let n_head = instance.head_count;
            let head_dim = instance.head_dim;
            let head_kv = instance.layers[index].head_kv;
            let fused_q_gate = instance.layers[index].fused_q_gate;
            let mut q_all = vec![0.0f32; n * q_dim];
            let mut k_all = vec![0.0f32; n * kv_stride];
            let mut v_all = vec![0.0f32; n * kv_stride];
            let mut gate_all = if fused_q_gate {
                vec![0.0f32; n * q_dim]
            } else {
                Vec::new()
            };
            let mut scale = 0.0f32;
            let mut start = 0;
            while start < n {
                let c = (n - start).min(chunk_cap);
                let (attn_norm, _) = instance.layers[index]
                    .single_norms()
                    .ok_or_else(|| shape_error(&format!("layer {index}"), STREAMS_REFUSED))?;
                for r in 0..c {
                    let src = (start + r) * hidden;
                    let dst = r * hidden;
                    rms_norm(
                        &mut batch.norm[dst..dst + hidden],
                        &x_all[src..src + hidden],
                        &attn_norm.values,
                        eps,
                    );
                }
                let target = BatchTarget::Prefill {
                    start_pos: start,
                    position_offset: 0,
                    rope: RopeDecode::default(),
                    positions_3d: None,
                    non_causal: true,
                    causal_prefix: 0,
                    isolated: None,
                };
                let (_, layer_scale, _) =
                    prepare_attention_qkv(instance, scratch, batch, index, &target, c)?;
                scale = layer_scale;
                q_all[start * q_dim..(start + c) * q_dim].copy_from_slice(&batch.q[..c * q_dim]);
                k_all[start * kv_stride..(start + c) * kv_stride]
                    .copy_from_slice(&batch.k[..c * kv_stride]);
                v_all[start * kv_stride..(start + c) * kv_stride]
                    .copy_from_slice(&batch.v[..c * kv_stride]);
                if fused_q_gate {
                    gate_all[start * q_dim..(start + c) * q_dim]
                        .copy_from_slice(&batch.attn_gate[..c * q_dim]);
                }
                start += c;
            }

            // Pass 2: masked exact F32 attention across all n query rows in parallel.
            let mut attn_all = vec![0.0f32; n * q_dim];
            attend_masked_f32(
                &q_all,
                &k_all,
                &v_all,
                &mut attn_all,
                ranges,
                n_head,
                head_kv,
                head_dim,
                scale,
                config.attn_logit_softcap,
            );

            // Pass 3: chunked output gate, o_proj, post-attn norm, residual, FFN.
            let mut start = 0;
            while start < n {
                let c = (n - start).min(chunk_cap);
                batch.x[..c * hidden].copy_from_slice(&x_all[start * hidden..(start + c) * hidden]);
                batch.attn[..c * q_dim]
                    .copy_from_slice(&attn_all[start * q_dim..(start + c) * q_dim]);
                if fused_q_gate {
                    batch.attn_gate[..c * q_dim]
                        .copy_from_slice(&gate_all[start * q_dim..(start + c) * q_dim]);
                } else if instance.layers[index].attn_gate.is_some() {
                    let (attn_norm, _) = instance.layers[index]
                        .single_norms()
                        .ok_or_else(|| shape_error(&format!("layer {index}"), STREAMS_REFUSED))?;
                    for r in 0..c {
                        let row = r * hidden;
                        rms_norm(
                            &mut batch.norm[row..row + hidden],
                            &batch.x[row..row + hidden],
                            &attn_norm.values,
                            eps,
                        );
                    }
                }
                finish_attention_output(instance, scratch, batch, index, c)?;
                finish_layer_post_attn_and_ffn(
                    instance, scratch, batch, config, index, c, use_gelu,
                )?;
                x_all[start * hidden..(start + c) * hidden].copy_from_slice(&batch.x[..c * hidden]);
                start += c;
            }
        }
    }

    // Apply final output norm only to the positions needed for readout.
    let HeadInput::Norm(output_norm) = &instance.head_input else {
        return Err(shape_error(
            "forward_slots",
            "expected single-stream output norm",
        ));
    };
    let norm_row = |pos: usize, dst: &mut [f32]| {
        rms_norm(
            dst,
            &x_all[pos * hidden..(pos + 1) * hidden],
            &output_norm.values,
            eps,
        );
    };

    let vocab = instance.config.vocab_size;
    let mut code_logits = Vec::with_capacity(code_slots.len());
    if !code_slots.is_empty() {
        let mut normed_codes = vec![0.0f32; code_slots.len() * hidden];
        for (i, &pos) in code_slots.iter().enumerate() {
            norm_row(pos, &mut normed_codes[i * hidden..(i + 1) * hidden]);
        }
        if code_slots.len() > 1 && batch_head_rows(&instance.output, code_slots.len()) {
            let mut block = vec![0.0f32; code_slots.len() * vocab];
            project_rows(
                &mut block,
                &instance.output,
                &normed_codes,
                code_slots.len(),
                &mut scratch.quant_q16,
                &mut scratch.quant_scales,
            )?;
            for row in block.chunks_exact(vocab) {
                let mut row = row.to_vec();
                finish_logits(config, &mut row);
                code_logits.push(row);
            }
        } else {
            for row in normed_codes.chunks_exact(hidden) {
                matvec(
                    &mut scratch.logits[..vocab],
                    &instance.output,
                    row,
                    &mut scratch.quant_q16,
                    &mut scratch.quant_scales,
                )?;
                finish_logits(config, &mut scratch.logits[..vocab]);
                code_logits.push(scratch.logits[..vocab].to_vec());
            }
        }
    }

    let mut pointer_hidden = vec![0.0f32; pointer_slots.len() * hidden];
    for (i, &pos) in pointer_slots.iter().enumerate() {
        norm_row(pos, &mut pointer_hidden[i * hidden..(i + 1) * hidden]);
    }

    let mut state_hidden = vec![0.0f32; state_width * hidden];
    for pos in 0..state_width {
        norm_row(pos, &mut state_hidden[pos * hidden..(pos + 1) * hidden]);
    }

    Ok(SlotReadout {
        code_logits,
        pointer_hidden,
        state_hidden,
        hidden_size: hidden,
    })
}

fn finish_layer_post_attn_and_ffn(
    instance: &Instance,
    scratch: &mut Scratch,
    batch: &mut BatchScratch,
    config: &ForwardConfig,
    index: usize,
    n: usize,
    use_gelu: bool,
) -> Result<(), ForwardError> {
    let hidden = batch.hidden;
    let eps = instance.rms_epsilon;
    let post_eps = if config.post_norm_eps > 0.0 {
        config.post_norm_eps
    } else {
        eps
    };
    add_block_residual(
        batch,
        instance.layers[index].post_attn_norm.as_ref(),
        n,
        post_eps,
        residual_scale(config),
    );
    let (_, ffn_norm) = instance.layers[index]
        .single_norms()
        .ok_or_else(|| shape_error(&format!("layer {index}"), STREAMS_REFUSED))?;
    for r in 0..n {
        let row = r * hidden;
        rms_norm(
            &mut batch.norm[row..row + hidden],
            &batch.x[row..row + hidden],
            &ffn_norm.values,
            eps,
        );
    }
    ffn_block(instance, scratch, batch, index, n, use_gelu)?;
    add_block_residual(
        batch,
        instance.layers[index].post_ffn_norm.as_ref(),
        n,
        post_eps,
        residual_scale(config),
    );
    Ok(())
}

#[allow(clippy::too_many_arguments)]
fn attend_masked_f32(
    q_all: &[f32],
    k_all: &[f32],
    v_all: &[f32],
    attn_all: &mut [f32],
    ranges: &[[(usize, usize); 2]],
    n_head: usize,
    head_kv: usize,
    head_dim: usize,
    scale: f32,
    softcap: f32,
) {
    let q_dim = n_head * head_dim;
    let kv_stride = head_kv * head_dim;
    let group = (n_head / head_kv).max(1);
    let seq_len = ranges.len();
    attn_all
        .par_chunks_exact_mut(q_dim)
        .enumerate()
        .for_each_init(
            || vec![0.0f32; seq_len],
            |scores, (q_idx, out_row)| {
                let q_row = &q_all[q_idx * q_dim..(q_idx + 1) * q_dim];
                let [r0, r1] = ranges[q_idx];
                let len0 = r0.1.saturating_sub(r0.0);
                let len1 = r1.1.saturating_sub(r1.0);
                let total_k = len0 + len1;
                if total_k == 0 {
                    out_row.fill(0.0);
                    return;
                }
                for h in 0..n_head {
                    let kv_h = h / group;
                    let q_vec = &q_row[h * head_dim..(h + 1) * head_dim];
                    let k_head_off = kv_h * head_dim;
                    let mut s_i = 0usize;
                    for &(lo, hi) in &[r0, r1] {
                        for kv in lo..hi {
                            let k_vec = &k_all[kv * kv_stride + k_head_off..][..head_dim];
                            let mut dot = 0.0f32;
                            for d in 0..head_dim {
                                dot += q_vec[d] * k_vec[d];
                            }
                            let mut score = dot * scale;
                            if softcap > 0.0 {
                                score = (score / softcap).tanh() * softcap;
                            }
                            scores[s_i] = score;
                            s_i += 1;
                        }
                    }
                    softmax(&mut scores[..total_k]);
                    let out_head = &mut out_row[h * head_dim..(h + 1) * head_dim];
                    out_head.fill(0.0);
                    let mut p_i = 0usize;
                    for &(lo, hi) in &[r0, r1] {
                        for kv in lo..hi {
                            let w = scores[p_i];
                            p_i += 1;
                            let v_vec = &v_all[kv * kv_stride + k_head_off..][..head_dim];
                            for d in 0..head_dim {
                                out_head[d] += w * v_vec[d];
                            }
                        }
                    }
                }
            },
        );
}

// ---------------------------------------------------------------------------
// Attention block
// ---------------------------------------------------------------------------

#[allow(clippy::too_many_arguments)]
fn prepare_attention_qkv(
    instance: &Instance,
    scratch: &mut Scratch,
    batch: &mut BatchScratch,
    index: usize,
    target: &BatchTarget<'_, '_>,
    n: usize,
) -> Result<(usize, f32, usize), ForwardError> {
    let n_head = instance.head_count;
    let head_dim = instance.head_dim;
    let hidden = batch.hidden;
    let q_dim = batch.q_dim;
    let kv_stride = batch.kv_stride;
    let eps = instance.rms_epsilon;
    let BatchScratch {
        norm,
        q,
        k,
        v,
        attn_gate,
        ..
    } = batch;
    let norm_s = &norm[..n * hidden];
    let layer = &instance.layers[index];
    let kv_heads = layer.head_kv;
    let (wq, wk, wv) = match (&layer.wq, &layer.wk, &layer.wv) {
        (Some(wq), Some(wk), Some(wv)) => (wq, wk, wv),
        _ => {
            return Err(shape_error(
                &format!("layer {index} attention"),
                "missing attention projections",
            ));
        }
    };
    if layer.fused_q_gate {
        let fused = &mut attn_gate[..2 * n * q_dim];
        project(scratch, fused, wq, norm_s, n)?;
        for r in 0..n {
            let row = r * 2 * q_dim;
            split_fused_q_gate(
                &mut fused[row..row + 2 * q_dim],
                2 * q_dim,
                &mut q[r * q_dim..(r + 1) * q_dim],
                head_dim,
            )?;
            fused.copy_within(row + q_dim..row + 2 * q_dim, r * q_dim);
        }
    } else {
        project(scratch, &mut q[..n * q_dim], wq, norm_s, n)?;
    }
    project(scratch, &mut k[..n * kv_stride], wk, norm_s, n)?;
    project(scratch, &mut v[..n * kv_stride], wv, norm_s, n)?;
    for (bias, rows, width) in [
        (layer.wq_bias.as_ref(), &mut q[..n * q_dim], q_dim),
        (layer.wk_bias.as_ref(), &mut k[..n * kv_stride], kv_stride),
        (layer.wv_bias.as_ref(), &mut v[..n * kv_stride], kv_stride),
    ] {
        let Some(bias) = bias else { continue };
        for r in 0..n {
            add(&mut rows[r * width..(r + 1) * width], &bias.values);
        }
    }
    for r in 0..n {
        if let Some(weight) = &layer.attn_q_norm {
            head_norm(
                &mut q[r * q_dim..(r + 1) * q_dim],
                weight,
                head_dim,
                n_head,
                eps,
                &mut scratch.head_tmp,
            )?;
        }
        if let Some(weight) = &layer.attn_k_norm {
            head_norm(
                &mut k[r * kv_stride..(r + 1) * kv_stride],
                weight,
                head_dim,
                kv_heads,
                eps,
                &mut scratch.head_tmp,
            )?;
        }
    }
    let apply =
        !layer.no_rope && (!instance.rope_local_only || layer.attn_type != "full_attention");
    if apply {
        let (inv_freq, rope_scale) = layer.rope(instance);
        if !inv_freq.is_empty() {
            let (positions_3d, rope) = match target {
                BatchTarget::Prefill {
                    positions_3d, rope, ..
                } => (*positions_3d, *rope),
                BatchTarget::Decode { rope, .. } => (None, *rope),
            };
            let mrope = instance
                .mrope
                .as_ref()
                .filter(|spec| inv_freq.len() == spec.axis_map.len());
            for r in 0..n {
                let row_pos = target.row_pos(r, n);
                let pos_thw = match (positions_3d, mrope) {
                    (Some(pos3d), Some(_)) => Some(pos3d[r]),
                    (None, Some(_)) => rope.axis_positions(row_pos)?,
                    _ => None,
                };
                if let (Some(pos_thw), Some(spec)) = (pos_thw, mrope) {
                    apply_mrope_checked(
                        &mut q[r * q_dim..(r + 1) * q_dim],
                        n_head,
                        head_dim,
                        pos_thw,
                        inv_freq,
                        &spec.axis_map,
                        rope_scale,
                    )?;
                    apply_mrope_checked(
                        &mut k[r * kv_stride..(r + 1) * kv_stride],
                        kv_heads,
                        head_dim,
                        pos_thw,
                        inv_freq,
                        &spec.axis_map,
                        rope_scale,
                    )?;
                } else {
                    let pos = effective_rope_pos(row_pos, rope.delta)?;
                    apply_rope_checked(
                        &mut q[r * q_dim..(r + 1) * q_dim],
                        n_head,
                        head_dim,
                        pos,
                        inv_freq,
                        rope_scale,
                    )?;
                    apply_rope_checked(
                        &mut k[r * kv_stride..(r + 1) * kv_stride],
                        kv_heads,
                        head_dim,
                        pos,
                        inv_freq,
                        rope_scale,
                    )?;
                }
            }
        }
    }
    if let Some(query_scale) = layer.llama4_query_scale {
        for r in 0..n {
            let factor = query_scale.at(target.row_pos(r, n));
            for value in &mut q[r * q_dim..(r + 1) * q_dim] {
                *value *= factor;
            }
        }
    }
    let mut scale = layer.attn_scale;
    if scale == 0.0 {
        scale = (1.0 / (head_dim as f64).sqrt()) as f32;
    }
    Ok((layer.attn_window, scale, layer.attn_cache.cache_len()))
}

fn finish_attention_output(
    instance: &Instance,
    scratch: &mut Scratch,
    batch: &mut BatchScratch,
    index: usize,
    n: usize,
) -> Result<(), ForwardError> {
    let n_head = instance.head_count;
    let head_dim = instance.head_dim;
    let hidden = batch.hidden;
    let q_dim = batch.q_dim;
    let BatchScratch {
        norm,
        proj,
        attn,
        attn_gate,
        ..
    } = batch;
    let norm_s = &norm[..n * hidden];
    let layer = &instance.layers[index];
    let gate_rows = if layer.fused_q_gate {
        q_dim
    } else if let Some(gate_weight) = &layer.attn_gate {
        let gate_rows = gate_weight.rows();
        project(
            scratch,
            &mut attn_gate[..n * gate_rows],
            gate_weight,
            norm_s,
            n,
        )?;
        gate_rows
    } else {
        0
    };
    if gate_rows > 0 {
        for r in 0..n {
            apply_attn_output_gate(
                &attn_gate[r * gate_rows..(r + 1) * gate_rows],
                &mut scratch.gate_sig,
                &mut attn[r * q_dim..(r + 1) * q_dim],
                n_head,
                head_dim,
            );
        }
    }
    let wo = layer
        .wo
        .as_ref()
        .ok_or_else(|| shape_error(&format!("layer {index} o_proj"), "missing weight"))?;
    project(scratch, &mut proj[..n * hidden], wo, &attn[..n * q_dim], n)?;
    Ok(())
}

#[allow(clippy::too_many_arguments)]
fn attention_block(
    instance: &mut Instance,
    scratch: &mut Scratch,
    batch: &mut BatchScratch,
    config: &ForwardConfig,
    index: usize,
    target: BatchTarget<'_, '_>,
    n: usize,
) -> Result<(), ForwardError> {
    let n_head = instance.head_count;
    let head_dim = instance.head_dim;
    let hidden = batch.hidden;
    let q_dim = batch.q_dim;
    let kv_stride = batch.kv_stride;
    let eps = instance.rms_epsilon;

    let (window, scale, cache_len) =
        prepare_attention_qkv(instance, scratch, batch, index, &target, n)?;
    let BatchScratch {
        norm,
        q,
        k,
        v,
        attn,
        ..
    } = batch;
    let norm_s = &norm[..n * hidden];
    let softcap = config.attn_logit_softcap;
    let kv_split = config.prefill_kv_split;

    let head_kv = instance.layers[index].head_kv;
    let heads = HeadShape {
        n_head,
        head_kv,
        head_dim,
        window,
        scale,
        softcap,
    };
    match target {
        BatchTarget::Decode { seqs, .. } if instance.layers[index].qsa_indexer.is_some() => {
            // Each sequence's indexer state goes into the layer for its row:
            // its tail through the checkpoint, its compressed blocks by swap.
            for (r, seq) in seqs.iter_mut().enumerate() {
                let SequenceState {
                    pos,
                    caches,
                    recurrent,
                    qsa_blocks,
                } = &mut **seq;
                let pos = *pos;
                let cache = &mut caches[index];
                store_cache_row(
                    cache,
                    pos,
                    &k[r * kv_stride..(r + 1) * kv_stride],
                    &v[r * kv_stride..(r + 1) * kv_stride],
                );
                let (tail, blocks) = seq_qsa_state(recurrent, qsa_blocks, index)?;
                let mut indexer = instance.layers[index]
                    .qsa_indexer
                    .take()
                    .expect("matched above");
                std::mem::swap(&mut indexer.tail, tail);
                std::mem::swap(&mut indexer.blocks, blocks);
                let result = qsa_attend_row(
                    &mut indexer,
                    cache,
                    instance.layers[index].rope(instance),
                    eps,
                    QsaRow {
                        norm: &norm_s[r * hidden..(r + 1) * hidden],
                        q: &q[r * q_dim..(r + 1) * q_dim],
                        attn: &mut attn[r * q_dim..(r + 1) * q_dim],
                        pos,
                    },
                    heads,
                    scratch,
                );
                std::mem::swap(&mut indexer.tail, tail);
                std::mem::swap(&mut indexer.blocks, blocks);
                instance.layers[index].qsa_indexer = Some(indexer);
                result?;
            }
        }
        BatchTarget::Decode { seqs, .. } => {
            let score_cap = scratch.scores.len();
            if n >= 2 {
                let q_chunks = q[..n * q_dim].par_chunks_exact(q_dim);
                let attn_chunks = attn[..n * q_dim].par_chunks_exact_mut(q_dim);
                let k_chunks = k[..n * kv_stride].par_chunks_exact(kv_stride);
                let v_chunks = v[..n * kv_stride].par_chunks_exact(kv_stride);
                seqs.par_iter_mut()
                    .zip(q_chunks)
                    .zip(attn_chunks)
                    .zip(k_chunks)
                    .zip(v_chunks)
                    .for_each_init(
                        || vec![0.0f32; score_cap],
                        |scores, ((((seq, q_row), attn_row), k_row), v_row)| {
                            let pos = seq.pos;
                            let cache = &mut seq.caches[index];
                            store_cache_row(cache, pos, k_row, v_row);
                            attend_cache_row(
                                cache, scores, q_row, attn_row, pos, n_head, head_kv, head_dim,
                                window, scale, softcap,
                            );
                        },
                    );
            } else {
                let pos = seqs[0].pos;
                let cache = &mut seqs[0].caches[index];
                store_cache_row(cache, pos, &k[..kv_stride], &v[..kv_stride]);
                attend_cache_row(
                    cache,
                    &mut scratch.scores,
                    &q[..q_dim],
                    &mut attn[..q_dim],
                    pos,
                    n_head,
                    head_kv,
                    head_dim,
                    window,
                    scale,
                    softcap,
                );
            }
        }
        BatchTarget::Prefill {
            start_pos,
            position_offset,
            rope: _,
            positions_3d: _,
            non_causal,
            causal_prefix,
            isolated,
        } => {
            let _ = position_offset;
            if causal_prefix > 0 {
                let c = causal_prefix;
                if !non_causal
                    || c >= n
                    || instance.layers[index].qsa_indexer.is_some()
                    || (isolated.is_some() && !(n - c).is_multiple_of(2))
                {
                    return Err(shape_error(
                        &format!("layer {index}"),
                        "causal_prefix requires non_causal noisy tail without indexed attention",
                    ));
                }
                // Leading commit rows store their K/V and attend causally,
                // never seeing the trailing noisy rows.
                for r in 0..c {
                    store_row(instance, index, start_pos, r, kv_stride, &k[..], &v[..]);
                }
                let last_c = (start_pos + c - 1) % cache_len;
                instance.layers[index].attn_cache.ensure_pos(last_c);
                attend_rows(
                    instance,
                    softcap,
                    kv_split,
                    index,
                    start_pos,
                    c,
                    &q[..c * q_dim],
                    &mut attn[..c * q_dim],
                    false,
                );
                // Trailing noisy rows attend bidirectionally over prefix +
                // commit rows + noisy rows (and isolated side cache for CFG).
                if let Some(caches) = isolated {
                    let half = (n - c) / 2;
                    for r in c..c + half {
                        store_row(instance, index, start_pos, r, kv_stride, &k[..], &v[..]);
                    }
                    let last_m = (start_pos + c + half - 1) % cache_len;
                    instance.layers[index].attn_cache.ensure_pos(last_m);
                    attend_rows(
                        instance,
                        softcap,
                        kv_split,
                        index,
                        start_pos + c,
                        half,
                        &q[c * q_dim..(c + half) * q_dim],
                        &mut attn[c * q_dim..(c + half) * q_dim],
                        true,
                    );
                    std::mem::swap(&mut instance.layers[index].attn_cache, &mut caches[index]);
                    for r in 0..half {
                        store_row(
                            instance,
                            index,
                            0,
                            r,
                            kv_stride,
                            &k[(c + half) * kv_stride..],
                            &v[(c + half) * kv_stride..],
                        );
                    }
                    instance.layers[index].attn_cache.ensure_pos(half - 1);
                    attend_rows(
                        instance,
                        softcap,
                        kv_split,
                        index,
                        0,
                        half,
                        &q[(c + half) * q_dim..],
                        &mut attn[(c + half) * q_dim..],
                        true,
                    );
                    std::mem::swap(&mut instance.layers[index].attn_cache, &mut caches[index]);
                } else {
                    let noisy = n - c;
                    for r in c..n {
                        store_row(instance, index, start_pos, r, kv_stride, &k[..], &v[..]);
                    }
                    let last_m = (start_pos + n - 1) % cache_len;
                    instance.layers[index].attn_cache.ensure_pos(last_m);
                    attend_rows(
                        instance,
                        softcap,
                        kv_split,
                        index,
                        start_pos + c,
                        noisy,
                        &q[c * q_dim..],
                        &mut attn[c * q_dim..],
                        true,
                    );
                }
            } else if let Some(caches) = isolated {
                if !non_causal
                    || instance.layers[index].qsa_indexer.is_some()
                    || !n.is_multiple_of(2)
                {
                    return Err(shape_error(
                        &format!("layer {index}"),
                        "an isolated half needs an even, non-causal batch without indexed attention",
                    ));
                }
                let half = n / 2;
                for r in 0..half {
                    store_row(instance, index, start_pos, r, kv_stride, &k[..], &v[..]);
                }
                let last = (start_pos + half - 1) % cache_len;
                instance.layers[index].attn_cache.ensure_pos(last);
                attend_rows(
                    instance,
                    softcap,
                    kv_split,
                    index,
                    start_pos,
                    half,
                    &q[..],
                    &mut attn[..],
                    true,
                );
                // The second half addresses its own cache from slot 0, exactly
                // as a prefix-free block does with its caches swapped in.
                std::mem::swap(&mut instance.layers[index].attn_cache, &mut caches[index]);
                for r in 0..half {
                    store_row(
                        instance,
                        index,
                        0,
                        r,
                        kv_stride,
                        &k[half * kv_stride..],
                        &v[half * kv_stride..],
                    );
                }
                instance.layers[index].attn_cache.ensure_pos(half - 1);
                attend_rows(
                    instance,
                    softcap,
                    kv_split,
                    index,
                    0,
                    half,
                    &q[half * q_dim..],
                    &mut attn[half * q_dim..],
                    true,
                );
                std::mem::swap(&mut instance.layers[index].attn_cache, &mut caches[index]);
            } else if instance.layers[index].qsa_indexer.is_some() {
                // Indexed attention advances its indexer one position at a
                // time, so each row stores its key, selects, and attends in
                // the token path's order.
                for r in 0..n {
                    let pos = start_pos + r;
                    store_row(instance, index, start_pos, r, kv_stride, &k[..], &v[..]);
                    let mut indexer = instance.layers[index]
                        .qsa_indexer
                        .take()
                        .expect("checked above");
                    let layer = &instance.layers[index];
                    let result = qsa_attend_row(
                        &mut indexer,
                        &layer.attn_cache,
                        layer.rope(instance),
                        eps,
                        QsaRow {
                            norm: &norm_s[r * hidden..(r + 1) * hidden],
                            q: &q[r * q_dim..(r + 1) * q_dim],
                            attn: &mut attn[r * q_dim..(r + 1) * q_dim],
                            pos,
                        },
                        heads,
                        scratch,
                    );
                    instance.layers[index].qsa_indexer = Some(indexer);
                    result?;
                }
            } else if non_causal {
                for r in 0..n {
                    store_row(instance, index, start_pos, r, kv_stride, &k[..], &v[..]);
                }
                if n > 0 {
                    let last = (start_pos + n - 1) % cache_len;
                    instance.layers[index].attn_cache.ensure_pos(last);
                }
                attend_rows(
                    instance,
                    softcap,
                    kv_split,
                    index,
                    start_pos,
                    n,
                    &q[..],
                    &mut attn[..],
                    true,
                );
            } else if start_pos + n > cache_len {
                for r in 0..n {
                    store_row(instance, index, start_pos, r, kv_stride, &k[..], &v[..]);
                    let pos = start_pos + r;
                    let cache = &instance.layers[index].attn_cache;
                    attend_cache_row(
                        cache,
                        &mut scratch.scores,
                        &q[r * n_head * head_dim..],
                        &mut attn[r * n_head * head_dim..],
                        pos,
                        n_head,
                        head_kv,
                        head_dim,
                        window,
                        scale,
                        softcap,
                    );
                }
            } else {
                for r in 0..n {
                    store_row(instance, index, start_pos, r, kv_stride, &k[..], &v[..]);
                }
                if n > 0 {
                    let last = (start_pos + n - 1) % cache_len;
                    instance.layers[index].attn_cache.ensure_pos(last);
                }
                attend_rows(
                    instance,
                    softcap,
                    kv_split,
                    index,
                    start_pos,
                    n,
                    &q[..],
                    &mut attn[..],
                    false,
                );
            }
        }
    }

    finish_attention_output(instance, scratch, batch, index, n)
}

fn store_cache_row(cache: &mut AttnCache, pos: usize, k_row: &[f32], v_row: &[f32]) {
    let cache_pos = pos % cache.cache_len();
    cache.ensure_pos(cache_pos);
    cache.store(cache_pos, k_row, v_row);
}

#[allow(clippy::too_many_arguments)]
fn store_row(
    instance: &mut Instance,
    index: usize,
    start_pos: usize,
    r: usize,
    kv_stride: usize,
    k: &[f32],
    v: &[f32],
) {
    store_cache_row(
        &mut instance.layers[index].attn_cache,
        start_pos + r,
        &k[r * kv_stride..(r + 1) * kv_stride],
        &v[r * kv_stride..(r + 1) * kv_stride],
    );
}

/// Attention head layout and scaling for one layer.
#[derive(Clone, Copy)]
struct HeadShape {
    n_head: usize,
    head_kv: usize,
    head_dim: usize,
    window: usize,
    scale: f32,
    softcap: f32,
}

/// One row of indexed attention: its attention input, query, output and
/// position.
struct QsaRow<'a> {
    norm: &'a [f32],
    q: &'a [f32],
    attn: &'a mut [f32],
    pos: usize,
}

/// Advance `indexer` by one row whose key is already in `cache`, then attend
/// the rows it selects, or the window while it keeps them all. The token
/// path's selection, run one position at a time.
fn qsa_attend_row(
    indexer: &mut crate::runtime::QsaIndexer,
    cache: &AttnCache,
    rope: (&[f64], f32),
    eps: f32,
    row: QsaRow<'_>,
    heads: HeadShape,
    scratch: &mut Scratch,
) -> Result<(), ForwardError> {
    let selecting = crate::forward::qsa::select(
        indexer,
        cache,
        row.norm,
        row.pos,
        eps,
        rope,
        &mut scratch.quant_q16,
        &mut scratch.quant_scales,
    )?;
    let chosen = indexer
        .selected
        .as_ref()
        .filter(|_| selecting)
        .map(|selected| (selected, indexer.selection.len()));
    let (cache, last, window) = match chosen {
        Some((selected, rows)) => (selected, rows - 1, 0),
        None => (cache, row.pos, heads.window),
    };
    attend_cache_row(
        cache,
        &mut scratch.scores,
        row.q,
        row.attn,
        last,
        heads.n_head,
        heads.head_kv,
        heads.head_dim,
        window,
        heads.scale,
        heads.softcap,
    );
    Ok(())
}

/// A sequence's QSA tail and compressed blocks for layer `index`.
fn seq_qsa_state<'a>(
    recurrent: &'a mut crate::forward::CpuCheckpoint,
    qsa_blocks: &'a mut [(usize, Vec<f32>)],
    index: usize,
) -> Result<(&'a mut Vec<f32>, &'a mut Vec<f32>), ForwardError> {
    let missing = || shape_error(&format!("layer {index}"), "missing sequence QSA state");
    let tail = recurrent.qsa_tail_mut(index).ok_or_else(missing)?;
    let blocks = qsa_blocks
        .iter_mut()
        .find(|(i, _)| *i == index)
        .map(|(_, blocks)| blocks)
        .ok_or_else(missing)?;
    Ok((tail, blocks))
}

/// Inclusive `(pos, start)` window for row `r` inside an `n`-row block at `start_pos`.
#[inline]
fn row_window(
    start_pos: usize,
    n: usize,
    r: usize,
    window: usize,
    non_causal: bool,
) -> (usize, usize) {
    // A non-causal block's rows all read the whole block from position zero
    // through its last row.
    if non_causal {
        (start_pos + n - 1, 0)
    } else {
        let pos = start_pos + r;
        let start = if window > 0 {
            pos.saturating_sub(window - 1)
        } else {
            0
        };
        (pos, start)
    }
}

/// Reuse per-thread prefill tile scratch (`scores`, `tile_out`) so tiled
/// attention does not allocate and zero up to 256 KiB per worker on every layer.
fn with_tile_scratch<R>(
    scores_len: usize,
    out_len: usize,
    f: impl FnOnce(&mut [f32], &mut [f32]) -> R,
) -> R {
    thread_local! {
        static TILE_SCRATCH: RefCell<(Vec<f32>, Vec<f32>)> =
            const { RefCell::new((Vec::new(), Vec::new())) };
    }
    TILE_SCRATCH.with(|cell| {
        let mut guard = cell.borrow_mut();
        let (scores, tile_out) = &mut *guard;
        if scores.len() < scores_len {
            scores.resize(scores_len, 0.0);
        }
        if tile_out.len() < out_len {
            tile_out.resize(out_len, 0.0);
        }
        f(&mut scores[..scores_len], &mut tile_out[..out_len])
    })
}

/// One `(head_chunk, row_tile)` unit of work for KV-head-split tiled attention.
struct HeadTile<'a> {
    first_row: usize,
    row_count: usize,
    head_base: usize,
    heads: usize,
    out_rows: [&'a mut [f32]; MAX_TILE_ROWS],
}

/// Attend every row of the chunk in tiles of consecutive positions.
///
/// Caller contract: the chunk does not wrap the attention ring, so every store
/// is already in the cache and rows write disjoint output rows while reading
/// only the cache. A tile shares one K-row conversion and one V-row read across
/// its rows ([`run_attn_prefill`]); tiles are independent, so they run in
/// parallel. When a small chunk (such as a speculative verification block) has
/// fewer row tiles than worker threads, tiles are also split along whole KV
/// heads ([`run_attn_prefill_slice`]) in head-major order so every worker
/// stays busy while reusing the same KV heads across row tiles and preserving
/// bit-identical floating-point reduction order.
#[allow(clippy::too_many_arguments)]
fn attend_rows(
    instance: &Instance,
    softcap: f32,
    kv_split: bool,
    index: usize,
    start_pos: usize,
    n: usize,
    q: &[f32],
    attn: &mut [f32],
    non_causal: bool,
) {
    let layer = &instance.layers[index];
    let mut scale = layer.attn_scale;
    if scale == 0.0 {
        scale = (1.0 / (instance.head_dim as f64).sqrt()) as f32;
    }
    attend_cache_rows(
        &layer.attn_cache,
        instance.head_count,
        layer.head_kv,
        instance.head_dim,
        layer.attn_window,
        scale,
        softcap,
        kv_split,
        start_pos,
        n,
        q,
        attn,
        non_causal,
    );
}

#[allow(clippy::too_many_arguments)]
fn attend_cache_rows(
    cache: &AttnCache,
    n_head: usize,
    kv_heads: usize,
    head_dim: usize,
    window: usize,
    scale: f32,
    softcap: f32,
    kv_split: bool,
    start_pos: usize,
    n: usize,
    q: &[f32],
    attn: &mut [f32],
    non_causal: bool,
) {
    let cache_len = cache.cache_len();
    if n == 0 || cache_len == 0 {
        return;
    }
    let q_dim = n_head * head_dim;
    // Widest grouping one pass can hold: heads that share a KV head are grouped
    // up to MAX_GROUP, so this bounds the score buffer from above.
    let group = n_head
        .div_ceil(kv_heads.max(1))
        .min(mantle_ops::attn::simd::MAX_GROUP);
    // Widest window any row of the chunk reads.
    let widest = if window > 0 {
        window.min(start_pos + n)
    } else {
        start_pos + n
    };
    let want = env_prefill_tile();
    let rows = (TILE_SCORE_BUDGET / (group * widest.max(1)))
        .clamp(1, want)
        .min(n);
    let scores_len = mantle_ops::attn::prefill::tile_scores_len(rows, group, widest);
    let out_len = mantle_ops::attn::prefill::tile_out_len(head_dim);

    mantle_kernels::parallel::init();
    let threads = rayon::current_num_threads().max(1);
    let row_tiles = n.div_ceil(rows);
    let per_unit = if kv_heads > 1 && n_head.is_multiple_of(kv_heads) {
        n_head / kv_heads
    } else {
        0
    };
    let use_kv_split = kv_split
        && per_unit > 0
        && threads > 1
        && widest >= crate::forward::attention_min_window()
        && (row_tiles < threads || (row_tiles < 2 * threads && !n.is_multiple_of(rows)));

    if use_kv_split {
        // Group whole KV heads into enough chunks to saturate all workers with
        // headroom for dynamic stealing across heterogeneous P/E cores.
        let kv_per_chunk = (kv_heads / (threads * 2)).max(1);
        let head_chunks = kv_heads.div_ceil(kv_per_chunk);
        let chunk_heads = kv_per_chunk * per_unit;
        let chunk_elems = chunk_heads * head_dim;

        // Lay out `(head_chunk, row_tile)` work items in head-major order so
        // each worker processes consecutive row tiles for the same KV heads.
        let mut work: Vec<HeadTile<'_>> = Vec::with_capacity(head_chunks * row_tiles);
        for c in 0..head_chunks {
            let head_base = c * chunk_heads;
            let heads = chunk_heads.min(n_head - head_base);
            for tile in 0..row_tiles {
                let first_row = tile * rows;
                let row_count = (n - first_row).min(rows);
                work.push(HeadTile {
                    first_row,
                    row_count,
                    head_base,
                    heads,
                    out_rows: Default::default(),
                });
            }
        }
        for (tile, tile_rows) in attn[..n * q_dim].chunks_mut(rows * q_dim).enumerate() {
            for (local, out_row) in tile_rows.chunks_exact_mut(q_dim).enumerate() {
                for (c, head_slice) in out_row.chunks_mut(chunk_elems).enumerate() {
                    work[c * row_tiles + tile].out_rows[local] = head_slice;
                }
            }
        }

        work.into_par_iter().for_each(|item| {
            with_tile_scratch(scores_len, out_len, |scores, tile_out| {
                let head_base = item.head_base;
                let heads = item.heads;
                let q_off = head_base * head_dim;
                let q_span = heads * head_dim;
                let mut ctxs: Vec<AttnContext<'_, '_>> = Vec::with_capacity(item.row_count);
                for (local, out_slice) in item.out_rows.into_iter().take(item.row_count).enumerate()
                {
                    let r = item.first_row + local;
                    let (pos, start) = row_window(start_pos, n, r, window, non_causal);
                    ctxs.push(build_attn_ctx(
                        cache,
                        &q[r * q_dim + q_off..r * q_dim + q_off + q_span],
                        out_slice,
                        pos,
                        start,
                        head_dim,
                        n_head,
                        kv_heads,
                        scale,
                        softcap,
                    ));
                }
                run_attn_prefill_slice(&mut ctxs, scores, tile_out, head_base, heads);
            });
        });
        return;
    }

    attn[..n * q_dim]
        .par_chunks_mut(rows * q_dim)
        .enumerate()
        .for_each(|(tile, rows_out)| {
            with_tile_scratch(scores_len, out_len, |scores, tile_out| {
                let first = tile * rows;
                let mut ctxs: Vec<AttnContext<'_, '_>> = Vec::with_capacity(rows);
                for (local, out_row) in rows_out.chunks_mut(q_dim).enumerate() {
                    let r = first + local;
                    let (pos, start) = row_window(start_pos, n, r, window, non_causal);
                    ctxs.push(build_attn_ctx(
                        cache,
                        &q[r * q_dim..(r + 1) * q_dim],
                        out_row,
                        pos,
                        start,
                        head_dim,
                        n_head,
                        kv_heads,
                        scale,
                        softcap,
                    ));
                }
                run_attn_prefill(&mut ctxs, scores, tile_out);
            });
        });
}

#[allow(clippy::too_many_arguments)]
fn attend_cache_row(
    cache: &AttnCache,
    scores: &mut [f32],
    q_row: &[f32],
    attn_row: &mut [f32],
    pos: usize,
    n_head: usize,
    head_kv: usize,
    head_dim: usize,
    window: usize,
    scale: f32,
    softcap: f32,
) {
    let start = if window > 0 {
        pos.saturating_sub(window - 1)
    } else {
        0
    };
    let mut ctx = build_attn_ctx(
        cache, q_row, attn_row, pos, start, head_dim, n_head, head_kv, scale, softcap,
    );
    run_attn_heads(&mut ctx, scores, 0, n_head);
}

// ---------------------------------------------------------------------------
// Recurrent short-conv block
// ---------------------------------------------------------------------------

fn shortconv_block(
    instance: &mut Instance,
    scratch: &mut Scratch,
    batch: &mut BatchScratch,
    index: usize,
    mut target: BatchTarget<'_, '_>,
    n: usize,
) -> Result<(), ForwardError> {
    let hidden = batch.hidden;
    let in_rows = 3 * hidden;
    let BatchScratch {
        norm,
        proj,
        sc_proj,
        sc_bx,
        sc_conv,
        sc_state,
        ..
    } = batch;
    let norm_s = &norm[..n * hidden];

    {
        let conv = instance.layers[index]
            .short_conv
            .as_ref()
            .ok_or_else(|| shape_error(&format!("layer {index}"), "missing short-conv"))?;
        project(
            scratch,
            &mut sc_proj[..n * in_rows],
            &conv.in_proj,
            norm_s,
            n,
        )?;
    }

    for r in 0..n {
        let row = &sc_proj[r * in_rows..(r + 1) * in_rows];
        let bx = &mut sc_bx[r * hidden..(r + 1) * hidden];
        for i in 0..hidden {
            bx[i] = row[i] * row[2 * hidden + i];
        }
    }

    {
        let conv = instance.layers[index]
            .short_conv
            .as_ref()
            .ok_or_else(|| shape_error(&format!("layer {index}"), "missing short-conv"))?;
        let kernel = &conv.kernel;
        let kernel_len = kernel.cols;
        match &mut target {
            BatchTarget::Prefill { .. } => {
                let state = &conv.state;
                for r in 0..n {
                    let conv_row = &mut sc_conv[r * hidden..(r + 1) * hidden];
                    for i in 0..hidden {
                        let row = kernel.row(i);
                        let mut sum = 0.0f32;
                        for k in 0..kernel_len - 1 {
                            let j = r as isize - kernel_len as isize + 1 + k as isize;
                            let value = if j >= 0 {
                                sc_bx[j as usize * hidden + i]
                            } else {
                                state[(r + k) * hidden + i]
                            };
                            sum += row[k] * value;
                        }
                        sum += row[kernel_len - 1] * sc_bx[r * hidden + i];
                        conv_row[i] = sum;
                    }
                    let c = &sc_proj[r * in_rows + hidden..r * in_rows + 2 * hidden];
                    for i in 0..hidden {
                        conv_row[i] *= c[i];
                    }
                }
            }
            BatchTarget::Decode { seqs, .. } => {
                for (r, seq) in seqs.iter_mut().enumerate() {
                    let state = seq.recurrent.short_conv_state_mut(index).ok_or_else(|| {
                        shape_error(
                            &format!("layer {index}"),
                            "missing sequence short-conv state",
                        )
                    })?;
                    let conv_row = &mut sc_conv[r * hidden..(r + 1) * hidden];
                    for i in 0..hidden {
                        let row = kernel.row(i);
                        let mut sum = 0.0f32;
                        for k in 0..kernel_len - 1 {
                            sum += row[k] * state[k * hidden + i];
                        }
                        sum += row[kernel_len - 1] * sc_bx[r * hidden + i];
                        conv_row[i] = sum;
                    }
                    let c = &sc_proj[r * in_rows + hidden..r * in_rows + 2 * hidden];
                    for i in 0..hidden {
                        conv_row[i] *= c[i];
                    }
                    if kernel_len > 1 {
                        for k in 0..kernel_len - 2 {
                            state.copy_within((k + 1) * hidden..(k + 2) * hidden, k * hidden);
                        }
                        state[(kernel_len - 2) * hidden..(kernel_len - 1) * hidden]
                            .copy_from_slice(&sc_bx[r * hidden..(r + 1) * hidden]);
                    }
                }
            }
        }
    }

    {
        let conv = instance.layers[index]
            .short_conv
            .as_ref()
            .ok_or_else(|| shape_error(&format!("layer {index}"), "missing short-conv"))?;
        project(
            scratch,
            &mut proj[..n * hidden],
            &conv.out_proj,
            &sc_conv[..n * hidden],
            n,
        )?;
    }

    if matches!(target, BatchTarget::Prefill { .. }) {
        let conv = instance.layers[index]
            .short_conv
            .as_mut()
            .ok_or_else(|| shape_error(&format!("layer {index}"), "missing short-conv"))?;
        let kernel_len = conv.kernel.cols;
        if kernel_len > 1 {
            let state = &mut conv.state;
            let old = &mut sc_state[..(kernel_len - 1) * hidden];
            old.copy_from_slice(&state[..(kernel_len - 1) * hidden]);
            for k in 0..kernel_len - 1 {
                let dst = &mut state[k * hidden..(k + 1) * hidden];
                let row = n as isize - kernel_len as isize + 1 + k as isize;
                if row >= 0 {
                    let r = row as usize;
                    dst.copy_from_slice(&sc_bx[r * hidden..(r + 1) * hidden]);
                } else {
                    let r = n + k;
                    dst.copy_from_slice(&old[r * hidden..(r + 1) * hidden]);
                }
            }
        }
    }
    Ok(())
}

/// Gated DeltaNet over a prompt chunk. The input and output projections run
/// over every row at once, which is where the weight traffic is; the conv and
/// the recurrence are sequential in the token, so each row then goes through
/// the token path's own mix.
fn deltanet_block(
    instance: &mut Instance,
    scratch: &mut Scratch,
    batch: &mut BatchScratch,
    index: usize,
    mut target: BatchTarget<'_, '_>,
    n: usize,
) -> Result<(), ForwardError> {
    let label = format!("layer {index} delta");
    if target.is_non_causal() {
        // A non-causal block has no causal recurrence to run.
        return Err(ForwardError::Unsupported {
            tensor: label,
            message: "gated deltanet batches only causal rows".into(),
        });
    }
    let hidden = batch.hidden;
    let eps = instance.rms_epsilon;
    let dl = instance.layers[index]
        .delta_net
        .as_mut()
        .ok_or_else(|| shape_error(&label, "missing delta weights"))?;
    let conv_dim = 2 * dl.key_dim + dl.value_dim;
    let heads = dl.num_value_heads;
    let value_dim = dl.value_dim;

    let BatchScratch {
        norm,
        proj,
        dn_qkv,
        dn_a,
        dn_b,
        dn_z,
        dn_out,
        ..
    } = batch;
    if n * conv_dim > dn_qkv.len() || n * heads > dn_a.len() || n * value_dim > dn_out.len() {
        return Err(shape_error(&label, "delta batch scratch is too small"));
    }
    let norm_s = &norm[..n * hidden];
    project(
        scratch,
        &mut dn_qkv[..n * conv_dim],
        &dl.qkv_proj,
        norm_s,
        n,
    )?;
    project(scratch, &mut dn_a[..n * heads], &dl.a_proj, norm_s, n)?;
    project(scratch, &mut dn_b[..n * heads], &dl.b_proj, norm_s, n)?;
    project(scratch, &mut dn_z[..n * value_dim], &dl.z_proj, norm_s, n)?;

    if matches!(target, BatchTarget::Prefill { .. }) && n > 1 {
        crate::forward::delta_net_mix_prefill_batch(
            dl,
            eps,
            &mut dn_qkv[..n * conv_dim],
            &dn_a[..n * heads],
            &dn_b[..n * heads],
            &dn_z[..n * value_dim],
            &mut scratch.delta_conv,
            &mut dn_out[..n * value_dim],
            n,
        )
        .map_err(|message| shape_error(&label, message))?;
    } else {
        for r in 0..n {
            // A decode row runs against its own sequence's state, swapped into
            // the layer for the row and back out after it.
            let mut seq_state = match &mut target {
                BatchTarget::Decode { seqs, .. } => Some(
                    seqs[r]
                        .recurrent
                        .delta_net_state_mut(index)
                        .ok_or_else(|| shape_error(&label, "missing sequence deltanet state"))?,
                ),
                BatchTarget::Prefill { .. } => None,
            };
            if let Some((conv, recurrent)) = &mut seq_state {
                std::mem::swap(&mut dl.conv_state, *conv);
                std::mem::swap(&mut dl.recurrent_state, *recurrent);
            }
            let result = crate::forward::delta_net_mix(
                dl,
                eps,
                crate::forward::DeltaRow {
                    qkv: &dn_qkv[r * conv_dim..(r + 1) * conv_dim],
                    a: &dn_a[r * heads..(r + 1) * heads],
                    b: &dn_b[r * heads..(r + 1) * heads],
                    z: &dn_z[r * value_dim..(r + 1) * value_dim],
                },
                &mut scratch.delta_conv,
                &mut scratch.delta_head,
                &mut dn_out[r * value_dim..(r + 1) * value_dim],
            );
            if let Some((conv, recurrent)) = &mut seq_state {
                std::mem::swap(&mut dl.conv_state, *conv);
                std::mem::swap(&mut dl.recurrent_state, *recurrent);
            }
            result.map_err(|message| shape_error(&label, message))?;
        }
    }
    project(
        scratch,
        &mut proj[..n * hidden],
        &dl.out_proj,
        &dn_out[..n * value_dim],
        n,
    )?;
    Ok(())
}

// ---------------------------------------------------------------------------
// FFN block
// ---------------------------------------------------------------------------

fn ffn_block(
    instance: &Instance,
    scratch: &mut Scratch,
    batch: &mut BatchScratch,
    index: usize,
    n: usize,
    use_gelu: bool,
) -> Result<(), ForwardError> {
    let hidden = batch.hidden;
    let layer = &instance.layers[index];
    let BatchScratch {
        norm,
        proj,
        up,
        gate,
        act,
        ..
    } = batch;
    let norm_s = &norm[..n * hidden];

    if let Some(moe) = &layer.moe {
        return crate::forward::moe_block_seq(moe, hidden, norm_s, &mut proj[..n * hidden]);
    }

    let (Some(up_weight), Some(gate_weight), Some(down_weight)) =
        (&layer.ffn_up, &layer.ffn_gate, &layer.ffn_down)
    else {
        return Err(shape_error("batch ffn", "missing dense FFN weights"));
    };
    let ffn = up_weight.rows();
    if ffn > batch.ffn {
        return Err(shape_error(
            "batch ffn",
            format!(
                "layer {index} ffn width {ffn} exceeds batch scratch {}",
                batch.ffn
            ),
        ));
    }
    project_rows_pair(
        &mut up[..n * ffn],
        up_weight,
        &mut gate[..n * ffn],
        gate_weight,
        norm_s,
        n,
        &mut scratch.quant_q16,
        &mut scratch.quant_scales,
    )?;
    if ffn.is_multiple_of(8) {
        crate::forward::apply_gated_activation(
            &mut act[..n * ffn],
            &mut gate[..n * ffn],
            &mut up[..n * ffn],
            use_gelu,
            false,
        );
    } else {
        for r in 0..n {
            let act_row = &mut act[r * ffn..(r + 1) * ffn];
            let gate_row = &gate[r * ffn..(r + 1) * ffn];
            let up_row = &up[r * ffn..(r + 1) * ffn];
            if use_gelu {
                gelu_vec(act_row, gate_row);
            } else {
                silu_vec(act_row, gate_row);
            }
            for i in 0..ffn {
                act_row[i] *= up_row[i];
            }
        }
    }
    project(
        scratch,
        &mut proj[..n * hidden],
        down_weight,
        &act[..n * ffn],
        n,
    )
}

/// Evaluates one host-resident dense gated FFN over `n` rows (`[n, hidden]`)
/// using the CPU batched projection path.
#[allow(clippy::too_many_arguments)]
pub fn dense_ffn_host_batch(
    out: &mut [f32],
    up_w: &Weight,
    gate_w: &Weight,
    down_w: &Weight,
    x: &[f32],
    n: usize,
    use_gelu: bool,
    round_bf16_act: bool,
    scratch: &mut crate::forward::DenseFfnHostScratch,
) -> Result<(), ForwardError> {
    let hidden = down_w.rows();
    if n == 0 {
        return Ok(());
    }
    if n == 1 {
        return crate::forward::dense_ffn_host(
            &mut out[..hidden],
            up_w,
            gate_w,
            down_w,
            &x[..hidden],
            use_gelu,
            round_bf16_act,
            scratch,
        );
    }
    let ffn = up_w.rows();
    scratch.ensure_rows(n, hidden, ffn);
    let total = n * ffn;
    project_rows_pair(
        &mut scratch.up[..total],
        up_w,
        &mut scratch.gate[..total],
        gate_w,
        &x[..n * hidden],
        n,
        &mut scratch.quant_q16,
        &mut scratch.quant_scales,
    )?;
    crate::forward::apply_gated_activation(
        &mut scratch.act[..total],
        &mut scratch.gate[..total],
        &mut scratch.up[..total],
        use_gelu,
        round_bf16_act,
    );
    project_rows(
        &mut out[..n * hidden],
        down_w,
        &scratch.act[..total],
        n,
        &mut scratch.quant_q16,
        &mut scratch.quant_scales,
    )?;
    if round_bf16_act {
        crate::forward::round_bf16_in_place(&mut out[..n * hidden]);
    }
    Ok(())
}

// ---------------------------------------------------------------------------
// Mistral 5 host FFN batching
// ---------------------------------------------------------------------------

/// Blocks of 32 columns the per-row quantisation scratch must hold; a batched
/// projection quantises one activation row at a time.
fn mistral5_ffn_quant_blocks(hidden: usize, inter: usize) -> usize {
    hidden.max(inter).div_ceil(32).max(1)
}

/// Shared shape gate for the batched Mistral 5 host FFNs.
fn check_mistral5_ffn_shapes(
    w1: &Weight,
    w2: &Weight,
    inputs: &[f32],
    rows: usize,
    hidden: usize,
    out: &[f32],
) -> Result<(), ForwardError> {
    let inter = w1.rows();
    if w1.cols() != hidden {
        return Err(shape_error(
            w1.name(),
            format!(
                "mistral5 ffn expects {hidden} input columns, weight has {}",
                w1.cols()
            ),
        ));
    }
    if w2.rows() != hidden {
        return Err(shape_error(
            w2.name(),
            format!(
                "mistral5 ffn down weight expects {hidden} output rows, weight has {}",
                w2.rows()
            ),
        ));
    }
    if w2.cols() != inter {
        return Err(shape_error(
            w2.name(),
            format!(
                "mistral5 ffn down weight expects {inter} input columns, weight has {}",
                w2.cols()
            ),
        ));
    }
    let need = rows.checked_mul(hidden).ok_or_else(|| {
        shape_error(
            w1.name(),
            format!("mistral5 ffn row count {rows} overflows"),
        )
    })?;
    if inputs.len() < need {
        return Err(shape_error(
            w1.name(),
            format!(
                "mistral5 ffn needs {need} input elements, buffer holds {}",
                inputs.len()
            ),
        ));
    }
    if out.len() < need {
        return Err(shape_error(
            w2.name(),
            format!(
                "mistral5 ffn needs {need} output elements, buffer holds {}",
                out.len()
            ),
        ));
    }
    Ok(())
}

/// Evaluates a host-resident Mistral 5 dense clamped-ReLU2 FFN
/// (`w1 -> relu2 -> w2`) over `rows` tokens through the batched CPU
/// projection path. One row delegates to the per-token kernel so decode stays
/// bit-identical.
pub fn mistral5_host_dense_ffn_batch(
    w1: &Weight,
    w2: &Weight,
    inputs: &[f32],
    rows: usize,
    hidden: usize,
    out: &mut [f32],
    clamp_scale: f32,
) -> Result<(), ForwardError> {
    check_mistral5_ffn_shapes(w1, w2, inputs, rows, hidden, out)?;
    if rows == 0 || hidden == 0 {
        return Ok(());
    }
    let inter = w1.rows();
    let blocks = mistral5_ffn_quant_blocks(hidden, inter);
    let mut quant_q16 = vec![0i16; blocks * 32];
    let mut quant_scales = vec![0.0f32; blocks];
    let mut act = vec![0.0f32; rows * inter];
    if rows == 1 {
        return crate::forward::run_mistral5_host_dense_ffn(
            w1,
            w2,
            &inputs[..hidden],
            &mut out[..hidden],
            &mut act[..inter],
            clamp_scale,
            &mut quant_q16,
            &mut quant_scales,
        );
    }
    let total = rows * inter;
    project_rows(
        &mut act[..total],
        w1,
        &inputs[..rows * hidden],
        rows,
        &mut quant_q16,
        &mut quant_scales,
    )?;
    crate::forward::mistral5::clamped_relu2_in_place(&mut act[..total], clamp_scale);
    project_rows(
        &mut out[..rows * hidden],
        w2,
        &act[..total],
        rows,
        &mut quant_q16,
        &mut quant_scales,
    )
}

/// Evaluates a host-resident Mistral 5 MoE shared expert (RMSNorm +
/// `w1 -> relu2 -> w2`) over `rows` tokens and accumulates into `out`.
#[allow(clippy::too_many_arguments)]
pub fn mistral5_host_shared_ffn_batch(
    ffn_norm: &[f32],
    w1: &Weight,
    w2: &Weight,
    inputs: &[f32],
    rows: usize,
    hidden: usize,
    out: &mut [f32],
    rms_eps: f32,
    clamp_scale: f32,
) -> Result<(), ForwardError> {
    check_mistral5_ffn_shapes(w1, w2, inputs, rows, hidden, out)?;
    if ffn_norm.len() != hidden {
        return Err(shape_error(
            w1.name(),
            format!(
                "mistral5 shared ffn norm expects {hidden} weights, slice holds {}",
                ffn_norm.len()
            ),
        ));
    }
    if rows == 0 || hidden == 0 {
        return Ok(());
    }
    let width = w1.rows();
    let blocks = mistral5_ffn_quant_blocks(hidden, width);
    let mut quant_q16 = vec![0i16; blocks * 32];
    let mut quant_scales = vec![0.0f32; blocks];
    let mut act = vec![0.0f32; rows * width];
    if rows == 1 {
        let mut norm_tmp = vec![0.0f32; hidden];
        return crate::forward::run_mistral5_host_shared_ffn(
            ffn_norm,
            w1,
            w2,
            &inputs[..hidden],
            &mut out[..hidden],
            &mut act[..width],
            &mut norm_tmp[..hidden],
            rms_eps,
            clamp_scale,
            &mut quant_q16,
            &mut quant_scales,
        );
    }
    let mut normed = vec![0.0f32; rows * hidden];
    for (src_row, dst_row) in inputs[..rows * hidden]
        .chunks_exact(hidden)
        .zip(normed.chunks_exact_mut(hidden))
    {
        rms_norm(dst_row, src_row, ffn_norm, rms_eps);
    }
    let total = rows * width;
    project_rows(
        &mut act[..total],
        w1,
        &normed,
        rows,
        &mut quant_q16,
        &mut quant_scales,
    )?;
    crate::forward::mistral5::clamped_relu2_in_place(&mut act[..total], clamp_scale);
    let mut tmp_out = vec![0.0f32; rows * hidden];
    project_rows(
        &mut tmp_out,
        w2,
        &act[..total],
        rows,
        &mut quant_q16,
        &mut quant_scales,
    )?;
    for (dst, &v) in out[..rows * hidden].iter_mut().zip(&tmp_out) {
        *dst += v;
    }
    Ok(())
}

/// A zero-copy dense weight view over one expert's row range in a stacked
/// matrix, when the stack is dense and at least two tokens share the expert.
///
/// Quantised stacks have no contiguous per-expert byte range: the grouped
/// layouts store every row's scales before every row's codes. Those, and
/// native stacks, stay on the per-row stacked matvec while the expert's rows
/// are hot in cache.
fn stacked_dense_expert_weight(
    mat: &crate::runtime::StackedMat,
    name: &str,
    row0: usize,
    rows: usize,
    m: usize,
) -> Option<Weight> {
    if m < 2 {
        return None;
    }
    let crate::runtime::StackedMat::Dense(dense) = mat else {
        return None;
    };
    let end = row0.checked_add(rows)?;
    let view = dense.slice_rows(row0, end).ok()?;
    Some(Weight::Dense {
        name: name.to_string(),
        mat: view,
    })
}

/// Evaluates routed Mistral 5 latent-space experts for a batch of tokens.
///
/// Routing slots are bucketed by expert id so each active expert's weights
/// stream once per batch chunk rather than once per token, and every active
/// expert runs its projection over all its tokens together where the weight
/// layout supports it. Outputs scatter-accumulate into `latent_acc` in
/// expert-id order with the same clamp and weighting as
/// [`crate::forward::run_mistral5_host_experts`].
#[allow(clippy::too_many_arguments)]
pub fn mistral5_host_experts_batch(
    experts: &crate::runtime::LatentMoeExperts,
    indices: &[usize],
    weights: &[f32],
    rows: usize,
    top_k: usize,
    latent_in: &[f32],
    latent_acc: &mut [f32],
    latent_dim: usize,
    clamp_scale: f32,
) -> Result<(), ForwardError> {
    if rows == 0 {
        return Ok(());
    }
    let label = "mistral5 host experts";
    let slots = rows
        .checked_mul(top_k)
        .ok_or_else(|| shape_error(label, "routing slot count overflows"))?;
    let elems = rows
        .checked_mul(latent_dim)
        .ok_or_else(|| shape_error(label, "batch element count overflows"))?;
    if indices.len() < slots {
        return Err(shape_error(
            label,
            format!(
                "needs {slots} routing indices, slice holds {}",
                indices.len()
            ),
        ));
    }
    if weights.len() < slots {
        return Err(shape_error(
            label,
            format!(
                "needs {slots} routing weights, slice holds {}",
                weights.len()
            ),
        ));
    }
    if latent_in.len() < elems {
        return Err(shape_error(
            label,
            format!(
                "needs {elems} latent inputs, slice holds {}",
                latent_in.len()
            ),
        ));
    }
    if latent_acc.len() < elems {
        return Err(shape_error(
            label,
            format!(
                "needs {elems} latent outputs, slice holds {}",
                latent_acc.len()
            ),
        ));
    }
    latent_acc[..elems].fill(0.0);
    let num_experts = experts.len();
    let mut buckets: Vec<Vec<(usize, f32)>> = vec![Vec::new(); num_experts];
    for row in 0..rows {
        for slot in 0..top_k {
            let i = row * top_k + slot;
            let eid = indices[i];
            let w = weights[i];
            if w != 0.0 && eid < num_experts {
                buckets[eid].push((row, w));
            }
        }
    }
    let inter_max = match experts {
        crate::runtime::LatentMoeExperts::Separate(list) => {
            list.iter().map(|e| e.w1.rows()).max().unwrap_or(0)
        }
        crate::runtime::LatentMoeExperts::Stacked(stacked) => stacked.expert_hidden,
    };
    let blocks = mistral5_ffn_quant_blocks(latent_dim, inter_max);
    let mut quant_q16 = vec![0i16; blocks * 32];
    let mut quant_scales = vec![0.0f32; blocks];
    let mut in_buf: Vec<f32> = Vec::new();
    let mut act: Vec<f32> = Vec::new();
    let mut out_buf: Vec<f32> = Vec::new();
    for (eid, bucket) in buckets.iter().enumerate() {
        if bucket.is_empty() {
            continue;
        }
        let m = bucket.len();
        in_buf.resize(m * latent_dim, 0.0);
        for (r, &(tok, _)) in bucket.iter().enumerate() {
            let src = &latent_in[tok * latent_dim..(tok + 1) * latent_dim];
            in_buf[r * latent_dim..(r + 1) * latent_dim].copy_from_slice(src);
        }
        match experts {
            crate::runtime::LatentMoeExperts::Separate(list) => {
                let expert = &list[eid];
                let eh = expert.w1.rows();
                if expert.w1.cols() != latent_dim
                    || expert.w2.rows() != latent_dim
                    || expert.w2.cols() != eh
                {
                    return Err(shape_error(
                        expert.w1.name(),
                        format!(
                            "expert {eid} needs w1 [*, {latent_dim}] and w2 [{latent_dim}, *],                              got w1 [{}, {}] and w2 [{}, {}]",
                            expert.w1.rows(),
                            expert.w1.cols(),
                            expert.w2.rows(),
                            expert.w2.cols()
                        ),
                    ));
                }
                act.resize(m * eh, 0.0);
                out_buf.resize(m * latent_dim, 0.0);
                project_rows(
                    &mut act[..m * eh],
                    &expert.w1,
                    &in_buf[..m * latent_dim],
                    m,
                    &mut quant_q16,
                    &mut quant_scales,
                )?;
                crate::forward::mistral5::clamped_relu2_in_place(&mut act[..m * eh], clamp_scale);
                project_rows(
                    &mut out_buf[..m * latent_dim],
                    &expert.w2,
                    &act[..m * eh],
                    m,
                    &mut quant_q16,
                    &mut quant_scales,
                )?;
            }
            crate::runtime::LatentMoeExperts::Stacked(stacked) => {
                let eh = stacked.expert_hidden;
                if stacked.latent != latent_dim
                    || stacked.w1.cols() != latent_dim
                    || stacked.w2.cols() != eh
                    || stacked.w1.rows() < num_experts.saturating_mul(eh)
                    || stacked.w2.rows() < num_experts.saturating_mul(latent_dim)
                {
                    return Err(shape_error(
                        &stacked.w1_name,
                        format!(
                            "stacked experts need [latent = {latent_dim}, hidden = {eh}] for                              {num_experts} experts, got w1 [{}, {}] and w2 [{}, {}]",
                            stacked.w1.rows(),
                            stacked.w1.cols(),
                            stacked.w2.rows(),
                            stacked.w2.cols()
                        ),
                    ));
                }
                act.resize(m * eh, 0.0);
                out_buf.resize(m * latent_dim, 0.0);
                let w1_weight =
                    stacked_dense_expert_weight(&stacked.w1, &stacked.w1_name, eid * eh, eh, m);
                if let Some(weight) = &w1_weight {
                    project_rows(
                        &mut act[..m * eh],
                        weight,
                        &in_buf[..m * latent_dim],
                        m,
                        &mut quant_q16,
                        &mut quant_scales,
                    )?;
                } else {
                    for r in 0..m {
                        crate::forward::stacked_matvec(
                            &mut act[r * eh..(r + 1) * eh],
                            &stacked.w1,
                            eid,
                            &in_buf[r * latent_dim..(r + 1) * latent_dim],
                            &stacked.w1_name,
                            &mut quant_q16,
                            &mut quant_scales,
                        )?;
                    }
                }
                crate::forward::mistral5::clamped_relu2_in_place(&mut act[..m * eh], clamp_scale);
                let w2_weight = stacked_dense_expert_weight(
                    &stacked.w2,
                    &stacked.w2_name,
                    eid * latent_dim,
                    latent_dim,
                    m,
                );
                if let Some(weight) = &w2_weight {
                    project_rows(
                        &mut out_buf[..m * latent_dim],
                        weight,
                        &act[..m * eh],
                        m,
                        &mut quant_q16,
                        &mut quant_scales,
                    )?;
                } else {
                    for r in 0..m {
                        crate::forward::stacked_matvec(
                            &mut out_buf[r * latent_dim..(r + 1) * latent_dim],
                            &stacked.w2,
                            eid,
                            &act[r * eh..(r + 1) * eh],
                            &stacked.w2_name,
                            &mut quant_q16,
                            &mut quant_scales,
                        )?;
                    }
                }
            }
        }
        for (r, &(tok, w)) in bucket.iter().enumerate() {
            let acc = &mut latent_acc[tok * latent_dim..(tok + 1) * latent_dim];
            let out = &out_buf[r * latent_dim..(r + 1) * latent_dim];
            for (dst, &v) in acc.iter_mut().zip(out) {
                *dst += w * v;
            }
        }
    }
    Ok(())
}

// ---------------------------------------------------------------------------
// Residual add
// ---------------------------------------------------------------------------

fn add_block_residual(
    batch: &mut BatchScratch,
    post_norm: Option<&LoadedVec>,
    n: usize,
    eps: f32,
    scale: f32,
) {
    let hidden = batch.hidden;
    let BatchScratch { x, norm, proj, .. } = batch;
    if let Some(weight) = post_norm {
        for r in 0..n {
            let row = r * hidden;
            rms_norm(
                &mut norm[row..row + hidden],
                &proj[row..row + hidden],
                &weight.values,
                eps,
            );
            add_residual(
                &mut x[row..row + hidden],
                &norm[row..row + hidden],
                hidden,
                scale,
            );
        }
        return;
    }
    for r in 0..n {
        let row = r * hidden;
        add_residual(
            &mut x[row..row + hidden],
            &proj[row..row + hidden],
            hidden,
            scale,
        );
    }
}

#[cfg(test)]
mod tests {
    #[cfg(feature = "full-parity")]
    use crate::forward::Model;
    #[cfg(feature = "full-parity")]
    use crate::kv::AttnCache;

    use super::{DEFAULT_MAX_BATCH, MAX_BATCH_LIMIT, max_batch_from};
    #[cfg(feature = "full-parity")]
    use super::{Projection, projection_for};

    /// The chunk default and `MANTLE_CPU_MAX_BATCH`: unset gives the default,
    /// a value is clamped, an unparsable value falls back rather than refusing
    /// to run. Pure over the string so no test touches the environment.
    #[test]
    fn max_batch_defaults_to_the_measured_chunk() {
        assert_eq!(max_batch_from(None), DEFAULT_MAX_BATCH);
        assert_eq!(DEFAULT_MAX_BATCH, 256, "the measured chunk");
        assert_eq!(max_batch_from(Some(" 512 ")), 512);
        assert_eq!(max_batch_from(Some("0")), 1);
        assert_eq!(max_batch_from(Some("-7")), 1);
        assert_eq!(max_batch_from(Some("99999")), MAX_BATCH_LIMIT);
        assert_eq!(max_batch_from(Some("lots")), DEFAULT_MAX_BATCH);
        assert_eq!(max_batch_from(Some("")), DEFAULT_MAX_BATCH);
    }

    #[test]
    fn activation_capture_disables_batched_prefill_for_moe() {
        use std::path::Path;

        use crate::loader::{LoadOptions, load_model};

        let path =
            Path::new(env!("CARGO_MANIFEST_DIR")).join("../oracle/lfm2_moe/tiny-model/tiny.mcf");
        let instance = load_model(&path, 16, &LoadOptions::default()).expect("load");
        assert!(
            !matches!(
                super::ineligible_reason(&instance, &[5, 9], 0, 16, 0, 16, 2).as_deref(),
                Some(reason) if reason.contains("activation capture")
            ),
            "no capture is active yet"
        );
        let _session = crate::taps::begin(&[], 4);
        let reason = super::ineligible_reason(&instance, &[5, 9], 0, 16, 0, 16, 2)
            .expect("capture disables batched prefill");
        assert!(
            reason.contains("activation capture"),
            "unexpected reason: {reason}"
        );
    }

    /// A projection wider than the old 8192-column cap must run the batched
    /// quantized GEMM, not one matvec per row. `gemma-4-E4B-it.k4` is the
    /// narrowest model on the corpus whose `ffn_down` crosses the cap: 10240
    /// columns, 320 blocks.
    #[cfg(feature = "full-parity")]
    #[test]
    fn a_wide_projection_takes_the_batched_gemm() {
        use std::path::Path;

        use mantle_kernels::cpu;
        use mantle_kernels::gemm::quant::can_batch_quant;

        use crate::forward::quant_mat_for_batch;
        use crate::loader::{LoadOptions, load_model};

        if !cpu::features().avx2 {
            mantle_testkit::skip!("skip: the packed 4-bit kernels need AVX2");
            return;
        }
        let dir = std::env::var("MANTLE_MCF_DIR").unwrap_or_else(|_| "/work/models/mcf".into());
        let path = Path::new(&dir).join("gemma-4-E4B-it.k4.mcf");
        if !path.exists() {
            mantle_testkit::skip!("skip: {} not present", path.display());
            return;
        }
        // The packed 4-bit payload is read in place, so neither the int8 cache
        // nor the 8-row repack has to be built for the gate to be decided.
        let opts = LoadOptions {
            build_quant_cache: false,
            ..LoadOptions::default()
        };
        let instance = load_model(&path, 0, &opts).expect("load model");
        let wide = instance
            .layers
            .iter()
            .find_map(|layer| layer.ffn_down.as_ref())
            .expect("a layer with ffn_down");

        let blocks = wide.cols() / 32;
        assert!(
            blocks > 256,
            "{}: {blocks} blocks per row is not past the old 8192-column cap",
            wide.name()
        );
        assert!(
            can_batch_quant(&quant_mat_for_batch(wide)),
            "{}: the kernels refuse a {}-block row",
            wide.name(),
            blocks
        );
        assert_eq!(
            projection_for(wide, 64),
            Projection::QuantGemm,
            "{}: a batch of 64 must run the batched GEMM",
            wide.name()
        );
        // The negative control: the same weight, one row, is a matvec.
        assert_eq!(projection_for(wide, 1), Projection::PerRow);
    }

    /// Force the ring cache shorter than the prompt so the store/attend
    /// interleave branch runs. Quantized weights keep the batched kernels
    /// bit-identical to the per-token path, so any difference is this branch.
    #[test]
    #[cfg(feature = "full-parity")]
    fn ring_wrap_matches_token_by_token() {
        use std::path::Path;

        use crate::loader::{LoadOptions, load_model};

        let dir = std::env::var("MANTLE_MCF_DIR").unwrap_or_else(|_| "/work/models/mcf".into());
        let path = Path::new(&dir).join("Qwen3-0.6B.k4.mcf");
        if !path.exists() {
            mantle_testkit::skip!("skip: {} not present", path.display());
            return;
        }
        let instance = load_model(&path, 0, &LoadOptions::default()).expect("load model");
        let vocab = instance.config.vocab_size;
        let ids: Vec<i32> = (0..24).map(|i| ((i * 7 + 3) % vocab) as i32).collect();

        let mut batched = Model::new(instance).expect("model");
        let instance = load_model(&path, 0, &LoadOptions::default()).expect("load model");
        let mut reference = Model::new(instance).expect("model");
        shrink_caches(&mut batched, 12);
        shrink_caches(&mut reference, 12);

        batched.prefill(&ids[..7]).expect("first prefill");
        for &tok in &ids[..7] {
            reference.forward_token(tok).expect("forward");
        }
        // Positions 7..17 wrap a 12-slot ring.
        let a = batched.prefill(&ids[7..17]).expect("wrapped prefill");
        let mut b = Vec::new();
        for &tok in &ids[7..17] {
            b = reference.forward_token(tok).expect("forward");
        }
        assert_eq!(batched.position(), reference.position());
        assert_eq!(a.len(), b.len());
        for (i, (x, y)) in a.iter().zip(&b).enumerate() {
            assert_eq!(x.to_bits(), y.to_bits(), "logits[{i}]: {x} != {y}");
        }
        for (index, (la, lb)) in batched
            .instance
            .layers
            .iter()
            .zip(&reference.instance.layers)
            .enumerate()
        {
            assert_eq!(
                la.attn_cache.k_f32().map(<[f32]>::len),
                lb.attn_cache.k_f32().map(<[f32]>::len),
                "layer {index} cache length"
            );
            let ka = la.attn_cache.k_f32().unwrap_or(&[]);
            let kb = lb.attn_cache.k_f32().unwrap_or(&[]);
            assert_eq!(ka, kb, "layer {index} K");
            let va = la.attn_cache.v_f32().unwrap_or(&[]);
            let vb = lb.attn_cache.v_f32().unwrap_or(&[]);
            assert_eq!(va, vb, "layer {index} V");
        }
    }

    #[cfg(feature = "full-parity")]
    fn shrink_caches(model: &mut Model, cache_len: usize) {
        for layer in &mut model.instance.layers {
            if layer.attn_cache.kv_stride() == 0 {
                continue;
            }
            let dtype = layer.attn_cache.dtype();
            let stride = layer.attn_cache.kv_stride();
            layer.attn_cache = AttnCache::new(dtype, stride, cache_len);
        }
    }

    /// An input-row override is a splice, on both prefill paths: a supplied row
    /// must give exactly the logits the token that row came from gives at that
    /// position.
    ///
    /// Neither path has a reference logit vector of its own here, so the
    /// equivalence is the gate: the row is read through the same embedding a
    /// token uses, and substituting it for another position's token has to be
    /// indistinguishable from writing that token in the prompt. The token that
    /// was overridden stays in the prompt to make the two differ when the
    /// override is ignored.
    #[cfg(feature = "full-parity")]
    #[test]
    fn input_rows_override_the_token_embedding_in_both_paths() {
        use std::path::Path;

        use crate::forward::{Model as ForwardModel, embed_row};
        use crate::loader::{LoadOptions, load_model};

        let dir = std::env::var("MANTLE_MCF_DIR").unwrap_or_else(|_| "/work/models/mcf".into());
        let path = Path::new(&dir).join("Qwen3-0.6B.k4.mcf");
        if !path.exists() {
            mantle_testkit::skip!("skip: {} not present", path.display());
            return;
        }
        let load = || {
            let instance = load_model(&path, 0, &LoadOptions::default()).expect("load model");
            ForwardModel::new(instance).expect("build the forward runtime")
        };
        let mut spliced = load();
        let mut reference = load();

        let prompt = [1000, 2000, 3000];
        let substitute: i32 = 7000;
        let mut row = vec![0.0f32; spliced.instance().config.embedding_length];
        embed_row(
            &spliced.instance().embeddings,
            substitute as usize,
            &mut row,
        )
        .expect("read the substitute's embedding row");

        // Wrong input: a row count that does not cover the prompt, and a row
        // that is not the hidden width. Both are refused before anything runs.
        let short = spliced
            .prefill_embeds(&prompt, &[None, Some(row.clone())])
            .expect_err("two rows for three tokens")
            .to_string();
        let mut narrow_row = row.clone();
        narrow_row.truncate(row.len() / 2);
        let narrow = spliced
            .prefill_embeds(&prompt, &[None, Some(narrow_row), None])
            .expect_err("a half-width row")
            .to_string();
        assert_eq!(spliced.position(), 0, "a refused splice runs nothing");

        // The batched path: three positions with the substitute at position 1.
        let with_override = spliced
            .prefill_embeds(&prompt, &[None, Some(row.clone()), None])
            .expect("prefill the spliced prompt");
        let batched = spliced.prefill_stats().batched;
        let wanted = reference
            .prefill(&[prompt[0], substitute, prompt[2]])
            .expect("prefill the substituted prompt");
        let batched_diff = max_diff(&with_override, &wanted);

        // Without the override the prompt is the original, which differs.
        spliced.reset();
        let plain = spliced.prefill(&prompt).expect("prefill the plain prompt");
        let ignored = max_diff(&plain, &wanted);

        // The per-token path: one position, which the batch gate refuses.
        reference.reset();
        let single_wanted = reference.forward_token(substitute).expect("forward");
        spliced.reset();
        let single = spliced
            .prefill_embeds(&[prompt[1]], &[Some(row)])
            .expect("prefill one spliced position");
        let single_batched = spliced.prefill_stats().batched;
        let single_diff = max_diff(&single, &single_wanted);

        println!(
            "override vs the same token: batched {batched_diff:e} (batched path: {batched}), \
             per token {single_diff:e} (batched path: {single_batched}); \
             override ignored {ignored:e}"
        );
        println!("  short embeds: {short}");
        println!("  narrow row:   {narrow}");

        assert!(batched, "three positions run the batched path");
        assert!(!single_batched, "one position runs the per-token path");
        assert_eq!(batched_diff, 0.0, "a spliced row must equal its token");
        assert_eq!(single_diff, 0.0, "the per-token path must splice too");
        assert!(
            ignored > 1.0,
            "the gate must separate an ignored override: {ignored:e}"
        );
        assert!(
            short.contains("2 row(s) for 3 token(s)"),
            "unexpected refusal: {short}"
        );
        assert!(narrow.contains("wide"), "unexpected refusal: {narrow}");
    }

    /// The per-token fallback keeps only the final position's logits, so only
    /// that position may run the output head. This counts projections rather
    /// than timing them: `Model::lm_head_runs` goes up once per vocabulary
    /// projection, and a prompt of `n` refused positions must add one.
    ///
    /// Falcon-H1-Tiny is a hybrid whose Mamba block the gate refuses, so the
    /// fallback is the path under test whatever the environment says about
    /// batching. The logits must still match the token-by-token reference, on
    /// the plain prompt and on the same prompt spliced row by row.
    #[cfg(feature = "full-parity")]
    #[test]
    fn the_prefill_fallback_runs_the_output_head_once() {
        use std::path::Path;

        use crate::forward::{Model as ForwardModel, embed_row};
        use crate::loader::{LoadOptions, load_model};

        let dir = std::env::var("MANTLE_MCF_DIR").unwrap_or_else(|_| "/work/models/mcf".into());
        let path = Path::new(&dir).join("Falcon-H1-Tiny-90M-Instruct.mcf");
        if !path.exists() {
            mantle_testkit::skip!("skip: {} not present", path.display());
            return;
        }
        let load = || {
            let instance = load_model(&path, 0, &LoadOptions::default()).expect("load model");
            ForwardModel::new(instance).expect("build the forward runtime")
        };
        let mut fallback = load();
        let mut reference = load();
        let vocab = fallback.vocab_size();
        let prompt: Vec<i32> = (0..5).map(|i| ((i * 7 + 3) % vocab) as i32).collect();

        let logits = fallback.prefill(&prompt).expect("prefill the prompt");
        let stats = fallback.prefill_stats().clone();
        assert!(!stats.batched, "this model must be refused: {stats:?}");
        assert_eq!(fallback.position(), prompt.len());
        assert_eq!(fallback.prefill_fallback_count(), 1);
        assert_eq!(
            fallback.lm_head_runs(),
            1,
            "the {} non-final positions must not run the vocabulary projection",
            prompt.len() - 1
        );

        // The token-by-token reference runs the head at every position.
        let mut wanted = Vec::new();
        for &tok in &prompt {
            wanted = reference.forward_token(tok).expect("forward");
        }
        assert_eq!(reference.lm_head_runs(), prompt.len() as u64);
        assert_eq!(fallback.position(), reference.position());
        assert_eq!(logits.len(), wanted.len());
        for (i, (a, b)) in logits.iter().zip(&wanted).enumerate() {
            assert_eq!(a.to_bits(), b.to_bits(), "logits[{i}]: {a} != {b}");
        }

        // A spliced prompt takes the same path with an explicit input row.
        fallback.reset();
        let hidden = fallback.instance().config.embedding_length;
        let mut rows = Vec::with_capacity(prompt.len());
        for &tok in &prompt {
            let mut row = vec![0.0f32; hidden];
            embed_row(&fallback.instance().embeddings, tok as usize, &mut row)
                .expect("read the embedding row");
            rows.push(Some(row));
        }
        let spliced = fallback
            .prefill_embeds(&prompt, &rows)
            .expect("spliced prefill");
        assert_eq!(fallback.lm_head_runs(), 2, "one head per prompt");
        for (i, (a, b)) in spliced.iter().zip(&wanted).enumerate() {
            assert_eq!(a.to_bits(), b.to_bits(), "spliced logits[{i}]: {a} != {b}");
        }
    }

    /// A layer whose Q/K/V projections carry a bias is batched, and the block
    /// adds that bias before q/k norm and the rotation, so the prompt must give
    /// the token-by-token path's logits bit for bit.
    #[cfg(feature = "full-parity")]
    #[test]
    fn qkv_bias_batches_exactly() {
        assert_batched_matches_token_by_token(
            |instance| {
                for layer in &mut instance.layers {
                    let q_dim = layer.head_count * layer.head_dim;
                    let kv_stride = layer.kv_stride();
                    layer.wq_bias = Some(bias("wq_bias", q_dim, 1.0));
                    layer.wk_bias = Some(bias("wk_bias", kv_stride, 2.0));
                    layer.wv_bias = Some(bias("wv_bias", kv_stride, 3.0));
                }
            },
            "qkv bias",
        );
    }

    /// A layer with no rotation is batched, and the block must skip the
    /// rotation for it exactly as the per-token path does.
    #[cfg(feature = "full-parity")]
    #[test]
    fn no_rope_layers_batch_exactly() {
        assert_batched_matches_token_by_token(
            |instance| {
                for (index, layer) in instance.layers.iter_mut().enumerate() {
                    // Half rotate and half do not, so a block that ignored the
                    // flag on either side cannot agree by accident.
                    layer.no_rope = index % 2 == 1;
                }
            },
            "no rope",
        );
    }

    /// Hold a batched prompt to the token-by-token path, bit for bit, with
    /// `patch` applied to the loaded instance. Patching is how a
    /// Qwen2/Qwen2.5-style bias or a SmolLM3-style `no_rope_layer_interval`
    /// reaches the batched block without a checkpoint that has one, and k4
    /// weights keep the two projection kernels bit-identical, so a difference
    /// is the patched field.
    #[cfg(feature = "full-parity")]
    fn assert_batched_matches_token_by_token(
        patch: impl Fn(&mut crate::runtime::Instance),
        what: &str,
    ) {
        use std::path::Path;

        use crate::forward::Model as ForwardModel;
        use crate::loader::{LoadOptions, load_model};

        let dir = std::env::var("MANTLE_MCF_DIR").unwrap_or_else(|_| "/work/models/mcf".into());
        let path = Path::new(&dir).join("Qwen3-0.6B.k4.mcf");
        if !path.exists() {
            mantle_testkit::skip!("skip: {} not present", path.display());
            return;
        }
        let load = || {
            let mut instance = load_model(&path, 0, &LoadOptions::default()).expect("load model");
            patch(&mut instance);
            ForwardModel::new(instance).expect("build the forward runtime")
        };
        let mut batched = load();
        let mut reference = load();
        let vocab = batched.vocab_size();
        let prompt: Vec<i32> = (0..6).map(|i| ((i * 11 + 5) % vocab) as i32).collect();

        let got = batched.prefill(&prompt).expect("prefill the prompt");
        assert!(
            batched.prefill_stats().batched,
            "{what}: the gate must accept it: {:?}",
            batched.prefill_stats()
        );
        let mut wanted = Vec::new();
        for &tok in &prompt {
            wanted = reference.forward_token(tok).expect("forward");
        }
        assert_eq!(got.len(), wanted.len());
        for (i, (a, b)) in got.iter().zip(&wanted).enumerate() {
            assert_eq!(a.to_bits(), b.to_bits(), "{what}: logits[{i}]: {a} != {b}");
        }
    }

    /// Fuse each layer's dense query and gate rows per head into one
    /// `[q_h, gate_h]` projection, the layout a quantised checkpoint keeps.
    /// The tiny fixtures store them split, so this is how a test reaches the
    /// fused path.
    fn fuse_q_gate_rows(instance: &mut crate::runtime::Instance) {
        use crate::model::{Mat, element_size};

        for layer in &mut instance.layers {
            let (Some(wq), Some(gate)) = (&layer.wq, &layer.attn_gate) else {
                continue;
            };
            let (wq, gate) = (wq.mat(), gate.mat());
            let head = layer.head_dim * wq.cols * element_size(wq.dtype).expect("dense");
            let mut raw = Vec::with_capacity(2 * wq.raw().len());
            for h in 0..wq.rows / layer.head_dim {
                raw.extend_from_slice(&wq.raw()[h * head..(h + 1) * head]);
                raw.extend_from_slice(&gate.raw()[h * head..(h + 1) * head]);
            }
            let fused =
                Mat::from_owned_raw(2 * wq.rows, wq.cols, wq.dtype, raw).expect("fused q_proj");
            layer.wq = Some(crate::runtime::Weight::Dense {
                name: "fused_q_proj".into(),
                mat: fused,
            });
            layer.attn_gate = None;
            layer.fused_q_gate = true;
        }
        assert!(instance.layers.iter().any(|l| l.fused_q_gate));
    }

    /// A fused q/gate projection is batched: each row's head pairs split into
    /// the query and the attention output gate exactly as the per-token path
    /// splits them. The fixture's dense payload loads split, so its query and
    /// gate rows are fused back per head here, which is the layout a quantised
    /// checkpoint keeps. The batch is held to the token path of the split
    /// model; routed experts take the grouped kernels in the batch, so logits
    /// are held to a bound, printed beside the gap to a prompt that differs
    /// only in its last token.
    #[test]
    fn fused_q_gate_batches_against_the_token_path() {
        use std::path::Path;

        use crate::forward::Model as ForwardModel;
        use crate::loader::{LoadOptions, load_model};

        let path = Path::new(env!("CARGO_MANIFEST_DIR"))
            .join("../oracle/minicpm5_moe/tiny-model/tiny.mcf");
        let load = |fuse: bool| {
            let mut instance = load_model(&path, 0, &LoadOptions::default()).expect("load fixture");
            if fuse {
                fuse_q_gate_rows(&mut instance);
            }
            ForwardModel::new(instance).expect("forward runtime")
        };
        let token_path = |prompt: &[i32]| {
            let mut model = load(false);
            let mut logits = Vec::new();
            for &tok in prompt {
                logits = model.forward_token(tok).expect("forward");
            }
            logits
        };
        let mut batched = load(true);
        let vocab = batched.vocab_size();
        let prompt: Vec<i32> = (0..9).map(|i| ((i * 37 + 11) % vocab) as i32).collect();
        let got = batched.prefill(&prompt).expect("prefill");
        assert!(
            batched.prefill_stats().batched,
            "the gate must accept a fused q gate: {:?}",
            batched.prefill_stats()
        );
        let want = token_path(&prompt);
        let mut other = prompt.clone();
        other[8] = (other[8] + 1) % vocab as i32;
        let near = token_path(&other);

        let diff = |a: &[f32], b: &[f32]| {
            a.iter()
                .zip(b)
                .fold(0.0f32, |m, (x, y)| m.max((x - y).abs()))
        };
        let scale = want.iter().fold(1e-30f32, |m, v| m.max(v.abs()));
        let rel = diff(&got, &want) / scale;
        let wrong = diff(&near, &want) / scale;
        println!("fused q gate batch: rel {rel:e}, last token changed {wrong:e}");
        assert!(rel < 1e-4, "batched fused q gate rel {rel:e}");
        assert!(
            wrong > 100.0 * rel.max(1e-7),
            "the bound can tell: {wrong:e}"
        );
    }

    /// Continuous batching steps sequences at staggered positions through a
    /// fused q/gate projection. Each step's logits are held to a separate split
    /// model fed the same tokens one at a time, beside the gap a different
    /// step token makes.
    #[test]
    fn fused_q_gate_continuous_batching_matches_single_sequences() {
        use std::path::Path;

        use crate::batch_decode::{ContinuousBatcher, SequenceState};
        use crate::forward::Model as ForwardModel;
        use crate::loader::{LoadOptions, load_model};

        let path = Path::new(env!("CARGO_MANIFEST_DIR"))
            .join("../oracle/minicpm5_moe/tiny-model/tiny.mcf");
        let load = |fuse: bool| {
            let mut instance =
                load_model(&path, 128, &LoadOptions::default()).expect("load fixture");
            if fuse {
                fuse_q_gate_rows(&mut instance);
            }
            ForwardModel::new(instance).expect("forward runtime")
        };
        let prompts: [&[i32]; 3] = [
            &[2, 3, 4, 5, 6],
            &[10, 11, 12, 13, 14, 15, 16, 17, 18],
            &[20, 21, 22],
        ];
        let steps: [[i32; 3]; 4] = [[7, 19, 23], [8, 29, 31], [9, 37, 41], [40, 43, 47]];

        let mut batcher = ContinuousBatcher::new(load(true)).expect("the batcher must accept it");
        let mut seqs: Vec<SequenceState> = prompts
            .iter()
            .map(|_| SequenceState::new(batcher.model()))
            .collect();
        for (seq, prompt) in seqs.iter_mut().zip(prompts) {
            batcher.prefill_sequence(seq, prompt).expect("prefill");
        }
        let mut refs: Vec<ForwardModel> = prompts
            .iter()
            .map(|prompt| {
                let mut model = load(false);
                for &tok in *prompt {
                    model.forward_token(tok).expect("forward");
                }
                model
            })
            .collect();

        let diff = |a: &[f32], b: &[f32]| {
            a.iter()
                .zip(b)
                .fold(0.0f32, |m, (x, y)| m.max((x - y).abs()))
        };
        let (mut worst, mut wrong) = (0.0f32, f32::INFINITY);
        for step in steps {
            let mut seq_refs: Vec<&mut SequenceState> = seqs.iter_mut().collect();
            let got = batcher.step_batch(&mut seq_refs, &step).expect("step");
            for (i, model) in refs.iter_mut().enumerate() {
                let want = model.forward_token(step[i]).expect("forward");
                let scale = want.iter().fold(1e-30f32, |m, v| m.max(v.abs()));
                worst = worst.max(diff(&got[i], &want) / scale);
                if step == steps[0] {
                    let mut probe = load(false);
                    for &tok in prompts[i] {
                        probe.forward_token(tok).expect("forward");
                    }
                    let other = probe.forward_token(step[i] + 1).expect("forward");
                    wrong = wrong.min(diff(&other, &want) / scale);
                }
            }
        }
        println!("fused q gate continuous batch: rel {worst:e}, other token {wrong:e}");
        assert!(worst < 1e-4, "continuous batch rel {worst:e}");
        assert!(
            wrong > 100.0 * worst.max(1e-7),
            "the bound can tell: {wrong:e}"
        );
    }

    /// Prompt rows in [`assert_batch_matches_token_path`].
    const PROMPT: usize = 14;

    /// Holds a model's batched prompt to its token path: the prompt's logits,
    /// the decode step after it (the state the batch left), and the step after
    /// a verify block that keeps three of its six rows. Routed experts take
    /// the grouped kernels in a batch, so each is held to a bound, printed
    /// beside the gap a different last prompt token makes.
    fn assert_batch_matches_token_path(load: impl Fn() -> crate::forward::Model, what: &str) {
        let token_path = |prompt: &[i32]| {
            let mut model = load();
            let mut logits = Vec::new();
            for &tok in prompt {
                logits = model.forward_token(tok).expect("forward");
            }
            (model, logits)
        };
        let mut batched = load();
        let vocab = batched.vocab_size();
        let prompt: Vec<i32> = (0..PROMPT)
            .map(|i| ((i * 37 + 11) % vocab) as i32)
            .collect();
        let got = batched.prefill(&prompt).expect("prefill");
        assert!(
            batched.prefill_stats().batched,
            "{what}: the gate must accept it: {:?}",
            batched.prefill_stats()
        );
        let next = batched.forward_token(5).expect("decode after the batch");
        let (mut reference, want) = token_path(&prompt);
        let want_next = reference.forward_token(5).expect("decode after the tokens");
        let block = [7, 8, 9, 10, 11, 12];
        batched
            .forward_block(&block)
            .expect("block fits")
            .expect("verify block");
        batched.commit_block(3).expect("keep three");
        let after_keep = batched.forward_token(13).expect("decode after the commit");
        for &tok in &block[..3] {
            reference.forward_token(tok).expect("forward");
        }
        let want_keep = reference.forward_token(13).expect("forward");
        let mut other = prompt.clone();
        other[PROMPT - 1] = (other[PROMPT - 1] + 1) % vocab as i32;
        let (_, near) = token_path(&other);

        let rel = |a: &[f32], b: &[f32]| {
            let scale = b.iter().fold(1e-30f32, |m, v| m.max(v.abs()));
            a.iter()
                .zip(b)
                .fold(0.0f32, |m, (x, y)| m.max((x - y).abs()))
                / scale
        };
        let (prompt_rel, next_rel, keep_rel, wrong) = (
            rel(&got, &want),
            rel(&next, &want_next),
            rel(&after_keep, &want_keep),
            rel(&near, &want),
        );
        println!(
            "{what}: prompt rel {prompt_rel:e}, next step rel {next_rel:e}, \
             after a partial commit rel {keep_rel:e}, last token changed {wrong:e}"
        );
        assert!(prompt_rel < 1e-4, "{what}: prompt rel {prompt_rel:e}");
        assert!(
            next_rel < 1e-4,
            "{what}: state after the batch rel {next_rel:e}"
        );
        assert!(
            keep_rel < 1e-4,
            "{what}: state after a partial commit rel {keep_rel:e}"
        );
        assert!(
            wrong > 100.0 * prompt_rel.max(next_rel).max(keep_rel).max(1e-7),
            "{what}: the bound can tell: {wrong:e}"
        );
    }

    /// Gated DeltaNet layers batch: their projections run over the chunk and
    /// the recurrence row by row. The tiny Qwen3.5 fixture is three DeltaNet
    /// layers and one gated attention layer.
    #[test]
    fn deltanet_hybrid_batches_against_the_token_path() {
        use std::path::Path;

        use crate::loader::{LoadOptions, load_model};

        let path =
            Path::new(env!("CARGO_MANIFEST_DIR")).join("../oracle/qwen3_5/tiny-model/tiny.mcf");
        assert_batch_matches_token_path(
            || {
                let instance = load_model(&path, 0, &LoadOptions::default()).expect("load fixture");
                assert!(instance.layers.iter().any(|l| l.delta_net.is_some()));
                crate::forward::Model::new(instance).expect("forward runtime")
            },
            "qwen3.5 tiny",
        );
    }

    #[test]
    fn qwen3_5_moe_batches_against_the_token_path() {
        use std::path::Path;

        use crate::loader::{LoadOptions, load_model};

        let path =
            Path::new(env!("CARGO_MANIFEST_DIR")).join("../oracle/qwen3_5_moe/tiny-model/tiny.mcf");
        assert_batch_matches_token_path(
            || {
                let instance = load_model(&path, 0, &LoadOptions::default()).expect("load fixture");
                assert!(instance.layers.iter().any(|l| l.delta_net.is_some()));
                assert!(instance.layers.iter().all(|l| l.moe.is_some()));
                crate::forward::Model::new(instance).expect("forward runtime")
            },
            "qwen3.5-moe tiny",
        );
    }

    #[test]
    fn minicpmo_batches_against_the_token_path() {
        use std::path::Path;

        use crate::loader::{LoadOptions, load_model};

        let path =
            Path::new(env!("CARGO_MANIFEST_DIR")).join("../oracle/minicpmo/tiny-model/tiny.mcf");
        assert_batch_matches_token_path(
            || {
                let instance = load_model(&path, 0, &LoadOptions::default()).expect("load fixture");
                assert!(instance.layers.iter().any(|l| l.delta_net.is_some()));
                assert!(instance.layers.iter().all(|l| l.moe.is_some()));
                crate::forward::Model::new(instance).expect("forward runtime")
            },
            "minicpmo tiny",
        );
    }

    /// A real Qwen3.5 checkpoint batches against its token path, at the shapes
    /// that ship. The tiny fixture above always runs; this one needs the model
    /// directory.
    #[cfg(feature = "full-parity")]
    #[test]
    fn qwen3_5_checkpoint_batches_against_the_token_path() {
        use std::path::Path;

        use crate::loader::{LoadOptions, load_model};

        let dir = std::env::var("MANTLE_MCF_DIR").unwrap_or_else(|_| "/work/models/mcf".into());
        let path = Path::new(&dir).join("Qwen3.5-0.8B.mcf");
        if !path.exists() {
            mantle_testkit::skip!("skip: {} not present", path.display());
            return;
        }
        assert_batch_matches_token_path(
            || {
                let instance = load_model(&path, 256, &LoadOptions::default()).expect("load model");
                assert!(instance.layers.iter().any(|l| l.delta_net.is_some()));
                crate::forward::Model::new(instance).expect("forward runtime")
            },
            "qwen3.5 0.8b",
        );
    }

    /// Qwen4 batches: residual streams with their mixers, an n-gram block,
    /// indexed attention whose budget is smaller than the prompt (so it
    /// selects), and Gated DeltaNet layers, all in one fixture.
    #[test]
    fn stream_model_batches_against_the_token_path() {
        use std::path::Path;

        use crate::loader::{LoadOptions, load_model};

        let path =
            Path::new(env!("CARGO_MANIFEST_DIR")).join("../oracle/qwen4_moe/tiny-model/tiny.mcf");
        let probe = load_model(&path, 0, &LoadOptions::default()).expect("load fixture");
        assert!(matches!(
            probe.head_input,
            crate::runtime::HeadInput::Streams(_)
        ));
        assert!(probe.layers.iter().any(|l| l.ngram_embed.is_some()));
        assert!(probe.layers.iter().any(|l| l.delta_net.is_some()));
        let indexer = probe
            .layers
            .iter()
            .find_map(|l| l.qsa_indexer.as_ref())
            .expect("an indexed layer");
        // The prompt passes the budget, so its later rows read a selection
        // rather than the whole window.
        assert!(indexer.budget / indexer.compress_ratio < PROMPT / indexer.compress_ratio);
        assert_batch_matches_token_path(
            || {
                let instance = load_model(&path, 0, &LoadOptions::default()).expect("load fixture");
                crate::forward::Model::new(instance).expect("forward runtime")
            },
            "qwen4 streams",
        );
    }

    /// A deterministic bias vector of the shape the loader validates.
    #[cfg(feature = "full-parity")]
    fn bias(name: &str, len: usize, scale: f32) -> crate::runtime::LoadedVec {
        crate::runtime::LoadedVec {
            name: name.to_string(),
            dtype: mcf::DType::F32,
            values: (0..len)
                .map(|i| scale * ((i % 7) as f32 - 3.0) * 0.01)
                .collect(),
        }
    }

    #[test]
    fn separate_moe_batched_prefill_matches_token_by_token() {
        use crate::forward::Model as ForwardModel;
        use crate::kv::{AttnCache, KvDtype};
        use crate::model::Mat;
        use crate::runtime::{
            HeadInput, Instance, Layer, LoadedVec, MoEActivation, MoEExpert, MoEExperts, MoELayer,
            MoEShared, ModelConfig, Residual, Weight,
        };
        use mcf::DType;

        let hidden = 32usize;
        let vocab = 16usize;
        let heads = 4usize;
        let head_dim = 8usize;
        let kv_heads = 2usize;
        let kv_stride = kv_heads * head_dim;
        let q_dim = heads * head_dim;
        let moe_width = 16usize;
        let dense_width = 24usize;
        let experts = 4usize;
        let max_ctx = 16usize;

        let bf16_weight = |name: &str, rows: usize, cols: usize, seed: usize| {
            let mut raw = Vec::with_capacity(rows * cols * 2);
            for i in 0..rows * cols {
                let v = (((i * (seed + 7) + seed * 3) % 97) as f32 - 48.0) * 0.015;
                let bits = ((v.to_bits().wrapping_add(0x7FFF)) >> 16) as u16;
                raw.extend_from_slice(&bits.to_le_bytes());
            }
            Weight::Dense {
                name: name.to_string(),
                mat: Mat::from_owned_raw(rows, cols, DType::BF16, raw).expect("bf16 mat"),
            }
        };
        let norm_vec = |name: &str| LoadedVec {
            name: name.to_string(),
            dtype: DType::F32,
            values: vec![1.0f32; hidden],
        };
        let base_layer = |index: usize| Layer {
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
            ffn_activation: String::new(),
            round_activations_bf16: false,
            per_layer_input: None,
            parallel_moe: None,
            residual: Residual::Single {
                attn_norm: norm_vec("attn_norm"),
                ffn_norm: norm_vec("ffn_norm"),
            },
            post_attn_norm: None,
            post_ffn_norm: None,
            attn_q_norm: None,
            attn_k_norm: None,
            wq: Some(bf16_weight("wq", q_dim, hidden, index * 10 + 1)),
            wk: Some(bf16_weight("wk", kv_stride, hidden, index * 10 + 2)),
            wv: Some(bf16_weight("wv", kv_stride, hidden, index * 10 + 3)),
            wo: Some(bf16_weight("wo", hidden, q_dim, index * 10 + 4)),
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
            ffn_up: None,
            ffn_gate: None,
            ffn_down: None,
            attn_cache: AttnCache::new(KvDtype::F32, kv_stride, max_ctx),
        };

        let build_instance = || {
            let mut l0 = base_layer(0);
            l0.ffn_up = Some(bf16_weight("l0_up", dense_width, hidden, 31));
            l0.ffn_gate = Some(bf16_weight("l0_gate", dense_width, hidden, 32));
            l0.ffn_down = Some(bf16_weight("l0_down", hidden, dense_width, 33));

            let mut l1 = base_layer(1);
            let expert_list = (0..experts)
                .map(|e| MoEExpert {
                    up: bf16_weight(&format!("e{e}_up"), moe_width, hidden, 50 + e * 3),
                    gate: bf16_weight(&format!("e{e}_gate"), moe_width, hidden, 51 + e * 3),
                    down: bf16_weight(&format!("e{e}_down"), hidden, moe_width, 52 + e * 3),
                })
                .collect();
            l1.moe = Some(MoELayer {
                router: bf16_weight("router", experts, hidden, 91),
                expert_bias: LoadedVec {
                    name: "bias".into(),
                    dtype: DType::F32,
                    values: vec![0.0; experts],
                },
                shared: Some(MoEShared {
                    up: bf16_weight("s_up", moe_width, hidden, 81),
                    gate: bf16_weight("s_gate", moe_width, hidden, 82),
                    down: bf16_weight("s_down", hidden, moe_width, 83),
                    intermediate: moe_width,
                    output_gate: None,
                }),
                experts: MoEExperts::Separate(expert_list),
                activation: MoEActivation::Silu,
                router_score: mantle_ops::routing::RouterScore::Softmax,
                top_k: 2,
                route_scale: 1.0,
                norm_eps: 0.0,
            });

            Instance {
                config: ModelConfig {
                    arch: "minicpm5_moe".into(),
                    block_count: 2,
                    embedding_length: hidden,
                    ffn_length: moe_width,
                    head_count: heads,
                    head_dim,
                    rotary_dim: head_dim,
                    head_count_kv: vec![kv_heads, kv_heads],
                    rms_epsilon: 1e-6,
                    post_norm_eps: 0.0,
                    rope_freq_base: 10000.0,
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
                    layer_types: vec!["full_attention".into(); 2],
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
                embeddings: bf16_weight("embed", vocab, hidden, 1),
                head_input: HeadInput::Norm(norm_vec("output_norm")),
                output: bf16_weight("output", vocab, hidden, 2),
                layers: vec![l0, l1],
                max_context: max_ctx,
                embedding_norm: None,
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
        };

        let prompt = [1i32, 3, 5, 2, 7, 11];
        let mut batched = ForwardModel::new(build_instance()).expect("batched model");
        let mut reference = ForwardModel::new(build_instance()).expect("ref model");

        let got = batched.prefill(&prompt).expect("batched moe prefill");
        assert!(
            batched.prefill_stats().batched,
            "separate-expert MoE must batch on CPU: {:?}",
            batched.prefill_stats()
        );
        let mut per_tok = Vec::with_capacity(prompt.len());
        for &tok in &prompt {
            per_tok.push(reference.forward_token(tok).expect("forward"));
        }
        let want = per_tok.last().expect("last");
        let prev = &per_tok[prompt.len() - 2];
        let scale = want.iter().fold(1e-30f32, |m, v| m.max(v.abs()));
        let rel = max_diff(&got, want) / scale;
        let wrong_pos = max_diff(&got, prev) / scale;
        assert!(rel < 1e-4, "separate MoE prefill rel {rel:e} >= 1e-4");
        assert!(
            wrong_pos > 100.0 * rel.max(1e-6),
            "insufficient position discrimination: {rel:e} vs {wrong_pos:e}"
        );

        // Activation capture session forces token-by-token fallback so off-route
        // capture stays intact.
        batched.reset();
        let names = vec!["e0_up".to_string()];
        let session = crate::taps::begin(&names, 4);
        let _captured_logits = batched.prefill(&prompt).expect("captured prefill");
        assert!(
            !batched.prefill_stats().batched,
            "taps session must disable batched prefill"
        );
        let captured = session.finish();
        assert!(captured.get("e0_up").is_some());
    }

    fn max_diff(a: &[f32], b: &[f32]) -> f32 {
        a.iter()
            .zip(b)
            .map(|(x, y)| (x - y).abs())
            .fold(0.0f32, f32::max)
    }

    #[test]
    fn attend_rows_kv_split_bit_identical_to_serial() {
        use super::{attend_cache_row, attend_cache_rows};
        use crate::kv::{AttnCache, KvDtype};

        let ns = [1usize, 4, 5, 8, 9, 16];
        let positions = [128usize, 1400, 4096];
        let shapes = [(40usize, 8usize), (16usize, 8usize)];
        let dtypes = [KvDtype::F32, KvDtype::F16, KvDtype::Q8];

        let mut seed = 0x9e37_79b9_7f4a_7c15_u64;
        let mut next_f32 = || {
            seed = seed
                .wrapping_mul(6364136223846793005)
                .wrapping_add(1442695040888963407);
            ((seed >> 33) as f32 / (1u64 << 31) as f32) - 1.0
        };

        let mut check_matrix = |head_dim: usize, pos_list: &[usize], n_list: &[usize]| {
            let max_n = *n_list.iter().max().unwrap();
            let max_pos = *pos_list.iter().max().unwrap();
            let cache_len = max_pos + max_n;
            let scale = (1.0 / (head_dim as f64).sqrt()) as f32;

            for &(n_head, kv_heads) in &shapes {
                let kv_stride = kv_heads * head_dim;
                let q_dim = n_head * head_dim;
                let q_all: Vec<f32> = (0..max_n * q_dim).map(|_| next_f32()).collect();
                let k_rows: Vec<f32> = (0..cache_len * kv_stride).map(|_| next_f32()).collect();
                let v_rows: Vec<f32> = (0..cache_len * kv_stride).map(|_| next_f32()).collect();

                for &dtype in &dtypes {
                    let mut cache = AttnCache::new(dtype, kv_stride, cache_len);
                    for pos in 0..cache_len {
                        cache.ensure_pos(pos);
                        cache.store(
                            pos,
                            &k_rows[pos * kv_stride..(pos + 1) * kv_stride],
                            &v_rows[pos * kv_stride..(pos + 1) * kv_stride],
                        );
                    }

                    let mut serial_scores = vec![0.0f32; n_head * cache_len];
                    for &start_pos in pos_list {
                        let mut serial = vec![0.0f32; max_n * q_dim];
                        for r in 0..max_n {
                            attend_cache_row(
                                &cache,
                                &mut serial_scores,
                                &q_all[r * q_dim..(r + 1) * q_dim],
                                &mut serial[r * q_dim..(r + 1) * q_dim],
                                start_pos + r,
                                n_head,
                                kv_heads,
                                head_dim,
                                0,
                                scale,
                                0.0,
                            );
                        }
                        for &n in n_list {
                            let q = &q_all[..n * q_dim];
                            let mut split = vec![0.0f32; n * q_dim];
                            attend_cache_rows(
                                &cache, n_head, kv_heads, head_dim, 0, scale, 0.0, true, start_pos,
                                n, q, &mut split, false,
                            );

                            for (i, (&s, &p)) in
                                serial[..n * q_dim].iter().zip(split.iter()).enumerate()
                            {
                                assert_eq!(
                                    p.to_bits(),
                                    s.to_bits(),
                                    "kv_split vs serial mismatch at gqa={n_head}/{kv_heads} head_dim={head_dim} dtype={dtype:?} pos={start_pos} n={n} row={} head={} lane={}: split={p:?} serial={s:?}",
                                    i / q_dim,
                                    (i % q_dim) / head_dim,
                                    i % head_dim,
                                );
                            }
                        }
                    }

                    // Non-causal + softcap + unsplit parity at a verify block (`n=5`).
                    let n = 5usize.min(max_n);
                    let start_pos = pos_list[0];
                    let q = &q_all[..n * q_dim];
                    let mut unsplit = vec![0.0f32; n * q_dim];
                    let mut split = vec![0.0f32; n * q_dim];
                    attend_cache_rows(
                        &cache,
                        n_head,
                        kv_heads,
                        head_dim,
                        0,
                        scale,
                        30.0,
                        false,
                        start_pos,
                        n,
                        q,
                        &mut unsplit,
                        true,
                    );
                    attend_cache_rows(
                        &cache, n_head, kv_heads, head_dim, 0, scale, 30.0, true, start_pos, n, q,
                        &mut split, true,
                    );
                    for (i, (&u, &p)) in unsplit.iter().zip(split.iter()).enumerate() {
                        assert_eq!(
                            p.to_bits(),
                            u.to_bits(),
                            "non-causal softcap mismatch at gqa={n_head}/{kv_heads} head_dim={head_dim} dtype={dtype:?} idx={i}",
                        );
                    }
                    // Discrimination check: distinct KV groups must produce distinct outputs.
                    let head0 = &split[..head_dim];
                    let head_last = &split[(n_head - 1) * head_dim..n_head * head_dim];
                    assert!(
                        max_diff(head0, head_last) > 1e-2,
                        "distinct KV groups produced nearly identical outputs"
                    );
                }
            }
        };

        // Full `(pos, n, gqa, dtype)` matrix at one AVX2 vector width so `cargo test`
        // stays fast in debug builds while exercising every `TILE_SCORE_BUDGET` regime.
        check_matrix(8, &positions, &ns);
        // Multi-block Q8 (`head_dim = 64` spans two 32-element scale blocks per KV head).
        check_matrix(64, &[128], &[1, 5, 9]);
    }
}
