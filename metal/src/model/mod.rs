//! Device-resident Metal model runtime (`MetalModel`).
//!
//! Uses Apple Silicon unified memory (`MTLResourceOptions::StorageModeShared`)
//! so weights, KV caches, and activations reside in zero-copy shared DRAM.

mod forward;
mod generate;
mod kv_cache;
mod load;
pub mod options;
pub(crate) mod resident;
mod validate;

pub use options::{MetalDeviceOptions, MetalKvType, MetalResidencyReport};

use std::sync::{Arc, Mutex};

use crate::cmd::CommandRecorder;
use crate::context::MetalDevice;
use crate::memory::{BufferSlice, MetalArena, MetalBuffer};
use crate::moe::{DeviceMoe, MoeScratch};
use crate::ops::GateAct;
use crate::pipeline::PipelineRegistry;
use kv_cache::KvCacheLayer;
use resident::DeviceWeight;

/// Maximum Flash-Decoding split-KV partitions.
pub(crate) const DECODE_MAX_SPLITS: usize = 32;
/// Maximum verification block length for speculative decoding.
pub(crate) const MAX_VERIFY_BLOCK: usize = 16;

pub(crate) struct ScratchBuffers {
    pub tokens: MetalBuffer,
    pub hidden: MetalBuffer,
    pub norm_buf: MetalBuffer,
    pub q_buf: MetalBuffer,
    pub k_buf: MetalBuffer,
    pub v_buf: MetalBuffer,
    pub attn_out: MetalBuffer,
    pub attn_gate: MetalBuffer,
    pub ffn_gate: MetalBuffer,
    pub ffn_up: MetalBuffer,
    pub ffn_down: MetalBuffer,
    pub act_q: MetalBuffer,
    pub act_s: MetalBuffer,
    pub attn_partial_ml: MetalBuffer,
    pub attn_partial_acc: MetalBuffer,
    pub rec_proj: MetalBuffer,
    pub rec_out: MetalBuffer,
    pub logits: MetalBuffer,
    pub argmax_vals: MetalBuffer,
    pub argmax_idx: MetalBuffer,
    pub argmax_out: MetalBuffer,
}

pub(crate) struct DeviceAttention {
    pub attn_q_norm: Option<BufferSlice>,
    pub attn_k_norm: Option<BufferSlice>,
    pub wq: DeviceWeight,
    pub wk: DeviceWeight,
    pub wv: Option<DeviceWeight>,
    pub wo: DeviceWeight,
    pub attn_gate: Option<DeviceWeight>,
    pub head_count: usize,
    pub head_kv: usize,
    pub head_dim: usize,
    pub attn_window: usize,
    pub attn_scale: f32,
    pub no_rope: bool,
    pub shared_kv_source: Option<usize>,
    pub rope_inv_freq: BufferSlice,
    pub rope_half: usize,
    pub rope_attn_scale: f32,
}

pub(crate) struct DeviceShortConv {
    pub in_proj: DeviceWeight,
    pub out_proj: DeviceWeight,
    pub conv_w: BufferSlice,
    pub state: MetalBuffer,
    pub embd: usize,
    pub klen: usize,
}

pub(crate) struct DeviceDeltaNet {
    pub qkv_proj: DeviceWeight,
    pub a_proj: DeviceWeight,
    pub b_proj: DeviceWeight,
    pub z_proj: DeviceWeight,
    pub out_proj: DeviceWeight,
    pub conv_w: BufferSlice,
    pub norm: BufferSlice,
    pub a_log: BufferSlice,
    pub dt_bias: BufferSlice,
    pub conv_state: MetalBuffer,
    pub rec_state: MetalBuffer,
    pub conv_dim: usize,
    pub conv_klen: usize,
    pub num_key_heads: usize,
    pub num_value_heads: usize,
    pub head_key_dim: usize,
    pub head_value_dim: usize,
    pub is_sigmoid: bool,
}

pub(crate) enum LayerMixer {
    Attention(DeviceAttention),
    MambaOnly,
    ShortConv(DeviceShortConv),
    DeltaNet(DeviceDeltaNet),
}

pub(crate) struct DeviceLayer {
    pub attn_norm: BufferSlice,
    pub ffn_norm: BufferSlice,
    pub post_attn_norm: Option<BufferSlice>,
    pub post_ffn_norm: Option<BufferSlice>,
    pub mixer: LayerMixer,
    pub ffn_up: Option<DeviceWeight>,
    pub ffn_gate: Option<DeviceWeight>,
    pub ffn_down: Option<DeviceWeight>,
    pub moe: Option<DeviceMoe>,
    pub layer_scale: f32,
    pub ffn_activation: GateAct,
}

/// A device-resident model running on Metal compute.
pub struct MetalModel {
    pub(crate) dev: MetalDevice,
    pub(crate) reg: PipelineRegistry,
    #[allow(dead_code)]
    pub(crate) arena: MetalArena,
    pub(crate) cmd: CommandRecorder,

    pub(crate) arch: String,
    pub(crate) hidden: usize,
    pub(crate) vocab_size: usize,
    pub(crate) unpadded_vocab_size: usize,
    pub(crate) max_context: usize,
    pub(crate) rms_epsilon: f32,
    pub(crate) post_norm_eps: f32,
    pub(crate) residual_scale: f32,
    pub(crate) embedding_scale: f32,
    pub(crate) lm_head_multiplier: f32,
    pub(crate) attn_logit_softcap: f32,
    pub(crate) final_logit_softcap: f32,

    pub(crate) embedding: DeviceWeight,
    pub(crate) embedding_norm: Option<BufferSlice>,
    pub(crate) output_norm: BufferSlice,
    pub(crate) output_head: DeviceWeight,
    pub(crate) layers: Vec<DeviceLayer>,
    pub(crate) kv_caches: Vec<Option<KvCacheLayer>>,
    pub(crate) scratch: ScratchBuffers,
    pub(crate) moe_scratch: Option<MoeScratch>,
    pub(crate) has_recurrent: bool,

    pub(crate) pos: usize,
    pub(crate) kv_high_water: usize,
    pub(crate) block_start: Option<usize>,
    pub(crate) residency: MetalResidencyReport,
    pub(crate) profiler_handle: Option<Arc<Mutex<String>>>,
}

impl MetalModel {
    pub fn arch(&self) -> &str {
        &self.arch
    }

    pub fn max_context(&self) -> usize {
        self.max_context
    }

    pub fn position(&self) -> usize {
        self.pos
    }

    pub fn residency(&self) -> &MetalResidencyReport {
        &self.residency
    }

    pub fn output_vocab_len(&self) -> usize {
        if self.unpadded_vocab_size > 0 && self.unpadded_vocab_size <= self.vocab_size {
            self.unpadded_vocab_size
        } else {
            self.vocab_size
        }
    }

    pub fn profile_report(&self) -> Option<String> {
        self.cmd
            .profiler()
            .is_enabled()
            .then(|| self.cmd.profiler().report())
    }

    pub fn profiler_handle(&self) -> Option<Arc<Mutex<String>>> {
        self.profiler_handle.clone()
    }
}
