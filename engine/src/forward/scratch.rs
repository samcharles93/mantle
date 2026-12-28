//! Scratch buffer layouts and attention parameter snapshots.

use super::{GdpDims, GdpScratch, Mistral5Dims, Mistral5Scratch, StreamDims, StreamScratch};

pub(crate) type BlockWithStreams = (Vec<Vec<f32>>, Vec<f32>);

/// Widest Mamba block dimensions across the decoder layers. All zero when the
/// model has no Mamba layers.
#[derive(Clone, Copy, Debug, Default)]
pub(crate) struct MambaDims {
    /// `2 * inner + 2 * groups * d_state + heads`, the in-projection width.
    pub(crate) proj: usize,
    pub(crate) inner: usize,
    pub(crate) conv_channels: usize,
    pub(crate) groups_dstate: usize,
    pub(crate) heads: usize,
}

/// Widest ZAYA CCA and EDA-MoE dimensions across the decoder layers. All zero
/// when the model has no ZAYA blocks.
#[derive(Clone, Copy, Debug, Default)]
pub(crate) struct ZayaDims {
    pub(crate) qk_dim: usize,
    pub(crate) conv_mid: usize,
    pub(crate) delayed_v_dim: usize,
    pub(crate) router_hidden: usize,
    pub(crate) router_classes: usize,
    pub(crate) expert_gate_up: usize,
}

pub(crate) struct ZayaScratch {
    pub(crate) qk_raw: Vec<f32>,
    pub(crate) qk_conv: Vec<f32>,
    pub(crate) q_res: Vec<f32>,
    pub(crate) k_res: Vec<f32>,
    pub(crate) conv_mid: Vec<f32>,
    pub(crate) v_delayed: Vec<f32>,
    pub(crate) router_state: Vec<f32>,
    pub(crate) router_tmp1: Vec<f32>,
    pub(crate) router_tmp2: Vec<f32>,
    pub(crate) router_logits: Vec<f32>,
    pub(crate) expert_gate_up: Vec<f32>,
}

impl ZayaScratch {
    fn new(d: &ZayaDims, max_q_dim: usize, max_kv_stride: usize) -> Self {
        let has_cca = d.qk_dim > 0;
        Self {
            qk_raw: vec![0.0; d.qk_dim],
            qk_conv: vec![0.0; d.qk_dim],
            q_res: vec![0.0; if has_cca { max_q_dim } else { 0 }],
            k_res: vec![0.0; if has_cca { max_kv_stride } else { 0 }],
            conv_mid: vec![0.0; d.conv_mid],
            v_delayed: vec![0.0; d.delayed_v_dim],
            router_state: vec![0.0; d.router_hidden],
            router_tmp1: vec![0.0; d.router_hidden],
            router_tmp2: vec![0.0; d.router_hidden],
            router_logits: vec![0.0; d.router_classes],
            expert_gate_up: vec![0.0; d.expert_gate_up],
        }
    }
}

/// Dimensions the scratch buffers are sized from.
#[derive(Clone, Copy, Debug)]
pub(crate) struct Dims {
    pub(crate) hidden: usize,
    pub(crate) vocab: usize,
    pub(crate) max_q_dim: usize,
    pub(crate) max_kv_stride: usize,
    pub(crate) ffn: usize,
    pub(crate) gate: usize,
    pub(crate) head_dim: usize,
    pub(crate) scores: usize,
    pub(crate) quant_blocks: usize,
    /// Gemma 4 per-layer input total width; zero when the model has no
    /// per-layer input model.
    pub(crate) per_layer_total: usize,
    /// Widest Gated DeltaNet `[Q|K|V]` projection, zero without delta layers.
    pub(crate) delta_conv: usize,
    /// Widest delta value width.
    pub(crate) delta_value: usize,
    /// Widest delta per-value-head width, also covering the per-head gate
    /// vectors `A_log`/`dt_bias`/`in_proj_a`/`in_proj_b`.
    pub(crate) delta_head: usize,
    pub(crate) mamba: MambaDims,
    /// Residual-stream widths; zero for a single-stream model.
    pub(crate) streams: StreamDims,
    /// ZAYA CCA and EDA-MoE widths; zero for non-ZAYA models.
    pub(crate) zaya: ZayaDims,
    /// Gated DeltaProduct (GDP) linear-attention widths; zero without GDP layers.
    pub(crate) gdp: GdpDims,
    /// NemoChonk / Mistral 5 wide-residual, DSA, and latent-shortcut MoE widths.
    pub(crate) mistral5: Mistral5Dims,
}

pub(crate) struct Scratch {
    pub(crate) x: Vec<f32>,
    /// The residual streams and mixer buffers of a stream model.
    pub(crate) streams: StreamScratch,
    pub(crate) norm: Vec<f32>,
    pub(crate) norm2: Vec<f32>,
    pub(crate) q: Vec<f32>,
    pub(crate) k: Vec<f32>,
    pub(crate) v: Vec<f32>,
    pub(crate) attn_out: Vec<f32>,
    pub(crate) attn_proj: Vec<f32>,
    pub(crate) ffn_up: Vec<f32>,
    pub(crate) ffn_gate: Vec<f32>,
    pub(crate) ffn_act: Vec<f32>,
    /// Fused Q+gate rows; a standalone gate uses the prefix instead.
    pub(crate) gate: Vec<f32>,
    pub(crate) gate_sig: Vec<f32>,
    /// Short-conv scratch: in-projection output `[3*hidden]`, gated input
    /// `[hidden]`, convolution output (then the out-projection input) `[hidden]`.
    pub(crate) sc_proj: Vec<f32>,
    pub(crate) sc_bx: Vec<f32>,
    pub(crate) sc_conv: Vec<f32>,
    pub(crate) head_tmp: Vec<f32>,
    pub(crate) logits: Vec<f32>,
    /// Sized for the largest GQA group so grouped attention stays engaged.
    pub(crate) scores: Vec<f32>,
    pub(crate) quant_q16: Vec<i16>,
    pub(crate) quant_scales: Vec<f32>,
    /// Gemma 4 per-layer input scratch: the projected residual, the scaled
    /// token embedding, and the combined per-layer inputs (all `[layer_count *
    /// hidden_per_layer]`). Empty when the model has no per-layer input model.
    pub(crate) per_layer_proj: Vec<f32>,
    pub(crate) per_layer_tok: Vec<f32>,
    pub(crate) per_layer_input: Vec<f32>,
    /// Gated DeltaNet scratch, sized from the widest delta layer.
    pub(crate) delta_qkv: Vec<f32>,
    pub(crate) delta_conv: Vec<f32>,
    pub(crate) delta_a: Vec<f32>,
    pub(crate) delta_b: Vec<f32>,
    pub(crate) delta_z: Vec<f32>,
    pub(crate) delta_out: Vec<f32>,
    pub(crate) delta_head: Vec<f32>,
    /// Falcon-H1 Mamba block scratch, sized from the widest Mamba layer.
    pub(crate) mamba_in: Vec<f32>,
    pub(crate) mamba_proj: Vec<f32>,
    pub(crate) mamba_conv: Vec<f32>,
    pub(crate) mamba_z: Vec<f32>,
    /// The conv input, then reused as the SiLU/gated-norm temporary.
    pub(crate) mamba_x: Vec<f32>,
    pub(crate) mamba_b: Vec<f32>,
    pub(crate) mamba_c: Vec<f32>,
    pub(crate) mamba_dt: Vec<f32>,
    pub(crate) mamba_y: Vec<f32>,
    pub(crate) mamba_out: Vec<f32>,
    /// ZAYA CCA and cross-layer EDA router scratch.
    pub(crate) zaya: ZayaScratch,
    /// Gated DeltaProduct (GDP) linear-attention scratch.
    pub(crate) gdp: GdpScratch,
    /// NemoChonk / Mistral 5 wide-residual, DSA, and latent-shortcut MoE scratch.
    pub(crate) mistral5: Mistral5Scratch,
}

impl Scratch {
    pub(crate) fn new(d: Dims) -> Self {
        Self {
            x: vec![0.0; d.hidden],
            streams: StreamScratch::new(&d.streams, d.hidden),
            norm: vec![0.0; d.hidden],
            norm2: vec![0.0; d.hidden],
            q: vec![0.0; d.max_q_dim],
            k: vec![0.0; d.max_kv_stride],
            v: vec![0.0; d.max_kv_stride],
            attn_out: vec![0.0; d.max_q_dim],
            attn_proj: vec![0.0; d.hidden],
            ffn_up: vec![0.0; d.ffn],
            ffn_gate: vec![0.0; d.ffn],
            ffn_act: vec![0.0; d.ffn],
            gate: vec![0.0; d.gate],
            gate_sig: vec![0.0; d.gate],
            sc_proj: vec![0.0; 3 * d.hidden],
            sc_bx: vec![0.0; d.hidden],
            sc_conv: vec![0.0; d.hidden],
            head_tmp: vec![0.0; d.head_dim],
            logits: vec![0.0; d.vocab],
            scores: vec![0.0; d.scores.max(1)],
            quant_q16: vec![0; d.quant_blocks * 32],
            quant_scales: vec![0.0; d.quant_blocks.max(1)],
            per_layer_proj: vec![0.0; d.per_layer_total],
            per_layer_tok: vec![0.0; d.per_layer_total],
            per_layer_input: vec![0.0; d.per_layer_total],
            delta_qkv: vec![0.0; d.delta_conv],
            delta_conv: vec![0.0; d.delta_conv],
            delta_a: vec![0.0; d.delta_head],
            delta_b: vec![0.0; d.delta_head],
            delta_z: vec![0.0; d.delta_value],
            delta_out: vec![0.0; d.delta_value],
            delta_head: vec![0.0; d.delta_head],
            mamba_in: vec![0.0; d.hidden],
            mamba_proj: vec![0.0; d.mamba.proj],
            mamba_conv: vec![0.0; d.mamba.conv_channels],
            mamba_z: vec![0.0; d.mamba.inner],
            mamba_x: vec![0.0; d.mamba.conv_channels.max(d.mamba.inner)],
            mamba_b: vec![0.0; d.mamba.groups_dstate],
            mamba_c: vec![0.0; d.mamba.groups_dstate],
            mamba_dt: vec![0.0; d.mamba.heads],
            mamba_y: vec![0.0; d.mamba.inner],
            mamba_out: vec![0.0; d.hidden],
            zaya: ZayaScratch::new(&d.zaya, d.max_q_dim, d.max_kv_stride),
            gdp: GdpScratch::new(&d.gdp),
            mistral5: Mistral5Scratch::new(&d.mistral5, d.hidden),
        }
    }
}

/// Scalar parameters of one attention layer, read before any mutable borrow.
#[derive(Clone, Copy, Debug)]
pub(super) struct AttnParams {
    pub(super) head_dim: usize,
    pub(super) kv_idx: usize,
    pub(super) kv_heads: usize,
    pub(super) window: usize,
    pub(super) scale: f32,
    pub(super) fused: bool,
    pub(super) value_from_key: bool,
    pub(super) apply_v_norm: bool,
    pub(super) apply_rope: bool,
    pub(super) gate_rows: usize,
}
