//! Elementwise, reduction, attention and sequence ops for model forwards.
//!
//! The SIMD ops preserve the exact arithmetic order of the scalar/SIMD kernels:
//! the SIMD paths keep FMA where fused multiply-add is specified, and the
//! scalar paths never contract a multiply and an add.
//!
//! The attention and sequence ops (`clip`, `conv`, `position`, `attention`)
//! reproduce the Hugging Face Inkling-2 reference in `modeling_inkling2.py` and
//! carry their own unit tests; they are architecture-agnostic building blocks
//! shared by model forwards, not Inkling-specific code.
//!
//! `vision` provides image and video preprocessing.

pub mod activations;
pub mod attention;
pub mod attn;
pub mod cca;
pub mod clip;
pub mod conv;
pub mod cpu;
pub mod dsa;
pub mod elementwise;
pub mod fastmath;
pub mod norm;
pub mod position;
pub mod reduce;
pub mod rope;
pub mod routing;
pub mod softmax;
mod special;
pub mod streams;
pub mod vision;
pub mod wide_residual;

pub use activations::{
    GateActivation, exact_sigmoid, exact_silu, exact_softplus, fast_softcap, gelu, gelu_exact,
    relu2_in_place, sigmoid, silu, softcap, softcapped_swiglu, softplus,
};
pub use attention::{
    AttentionMask, CachedAttentionBatch, CachedAttentionGeometry, CachedAttentionInputs,
    EncoderAttentionGeometry, EncoderAttentionInputs, block_attention_residual,
    block_attention_residual_multi, cached_attention, cached_attention_heads,
    cached_attention_heads_masked, cached_attention_masked, cached_attention_multi,
    encoder_attention,
};
pub use cca::{
    CcaConvParams, affine_residual_mix, affine_scale_bias, cca_qk_conv_step, cca_qk_residual,
    l2_qk_norm, pack_cca_grouped_weight,
};
pub use clip::{l2_clip_headwise, scaled_l2_clip_headwise};
pub use conv::{
    Conv2dGeometry, DynamicConvGeometry, DynamicConvStepGeometry, causal_conv_state_len,
    causal_conv_step, conv2d_3x3, short_conv_dynamic, short_conv_dynamic_step, short_conv_static,
    short_conv_static_step,
};
pub use elementwise::{add, add_scalar, add_scaled};
pub use fastmath::{fast_exp, fast_exp_vec, fast_exp_vec8, gelu_vec, sigmoid_vec, silu_vec};
pub use norm::{
    bf16_to_f32, l2_norm_in_place, layer_norm, rms_norm, rms_norm_gated, rms_norm_grouped,
    rms_norm_grouped_in_place, rms_norm_scalar, rms0,
};
pub use position::{
    RelativeBiasGeometry, log_scale_positions, loop_budget, relative_position_bias,
    sinusoidal_scalar_embedding,
};
#[cfg(target_arch = "x86_64")]
pub use reduce::hsum_avx2;
pub use reduce::{dot, dot_scalar};
pub use rope::{apply_rope, apply_rope_scalar};
pub use routing::{
    MAX_TOP_K, RouterScore, select_routed_experts, select_top1_biased_softmax_with_skip,
};
pub use softmax::softmax;
pub use streams::{
    stream_inject_weights, stream_mix_activation, stream_mix_reduce, stream_write_back,
};
pub use vision::{PreprocessConfig, process_images, process_video_frames};
