//! Mantle execution engine.
//!
//! The direct per-token runtime that LFM3, Gemma, Qwen3.5, Granite and
//! Falcon-H1 execute on. The graph executor is a separate fast path for
//! llama and qwen3; this crate is the general one.

/// The shared routing contract for backends that compute logits on device.
pub use mantle_ops::{MAX_TOP_K, RouterScore, select_routed_experts};

/// Architecture config and derived tensor roles, re-exported so the app crate
/// can classify tensors without depending on `mantle-model`.
pub use mantle_model::mistral5::params_to_config;
pub use mantle_model::sidecar::{
    DFlash2Config, DSpine2Config, GdnReaderMode, SidecarArch, SidecarConfig, parse_sidecar_config,
};
pub use mantle_model::{
    ArchSpec, HFConfig, MiniCpmoTokenNames, RoleAction, TensorClassification, TensorRole,
    classify_tensor_role_shape, detect_arch, load_hf_config_bytes, minicpmo_token_names,
    parse_role,
};

pub mod audio;
pub mod batch_decode;
pub mod canvas;
pub mod d1;
pub mod dflash2;
pub mod diffusion;
pub mod dspark;
pub mod dspine2;
pub mod forward;
pub mod generate;
pub mod inkling;
pub mod kv;
pub mod loader;
pub mod lookup;
pub mod model;
pub mod multimodal;
pub mod nextn_mtp;
pub mod prefill;
pub mod profile;
pub mod remote;
pub mod runner;
pub mod runtime;
pub mod session;
pub mod specache;
pub mod tap_drafter;
pub mod taps;
pub mod vision;
pub mod zaya_diffusion;
