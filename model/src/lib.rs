//! Mantle model config layer.
//!
//! Scope: HF `config.json` parsing with its `text_config` merge and rope
//! profile synthesis, `processor_config.json` parsing for multimodal
//! preprocessing, architecture detection, the architecture naming tables,
//! and the load-time RoPE inverse-frequency and cos/sin tables. Weight
//! loading, tokenizers, sampling and the runtime are not part of this crate.

pub mod arch;
pub mod dory2;
pub mod error;
pub mod inkling;
pub mod inventory;
pub mod mamba;
pub mod mistral5;
pub mod modelspec;
pub mod processor;
pub mod qwen4;
pub mod roles;
pub mod rope;
pub mod sidecar;

pub use arch::{
    AudioEncoderHFConfig, AudioTowerHFConfig, Dory2HFConfig, Dory2PerTensorQuantConfig, FlexInt,
    HFConfig, LatentLoopParams, Mistral5DsaConfig, Mistral5HFConfig, Mistral5MtpConfig,
    Mistral5VisionConfig, MtpHFConfig, RopeParams, RopeScalingConfig, SingleForwardHFConfig,
    SliceHFConfig, SlidingWindowPatternConfig, VisionHFConfig, WhisperAudioHFConfig, detect_arch,
    has_moe, is_agnes_moe_config, is_inkling2_loop_config, is_qwen4_config, is_zaya_config,
    load_hf_config_bytes,
    round_float32_to_bf16,
};
pub use dory2::is_dory2_config;
pub use error::ModelError;
pub use inventory::{LayerGeometry, TensorInventory, TensorWidth, is_expert_companion};
pub use mistral5::is_mistral5_config;
pub use modelspec::{
    ArchNames, ArchSpec, BlockSource, ExpertFn, GdpChannelOrder, GdpSpec, InklingNames,
    LatentLoopNames, MiniCpmoTokenNames, Mistral5Names, MixerNames, MoEActivationKind,
    MoEExpertLayout, MtpInputNames, NameFn, NameListFn, NgramEmbedNames, OutputFn, QsaIndexerNames,
    RouterScoreKind, StreamNames, ZayaNames, dory2_spec, minicpmo_token_names, mistral5_spec,
    muse_glimmer_spec, zaya_spec,
};
pub use processor::{
    ImageProcessorConfig, ProcessorConfig, ProcessorFeatureExtractor, ProcessorSize,
    VideoProcessorConfig, load_processor_config_bytes,
};
pub use roles::{
    RoleAction, TensorClassification, TensorRole, classify_tensor_role_shape, parse_role,
};
pub use rope::{
    Llama4QueryScale, RopeScaling, RopeTables, apply_rope_scaling, layer_rope_for_config,
    layer_zero_tail_rope_for_config, llama4_query_scale_for_config, precompute_rope_tables,
    rope_scaling_for_config, rope_table_row, rotary_dim_for_config,
};
