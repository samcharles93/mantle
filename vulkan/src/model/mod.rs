//! Device-resident Vulkan model runtime (`VulkanModel`).
//!
//! Parallel residual streams and sparse QSA use sequential device prefill
//! and cannot rewind by moving the cursor alone. For Engram the engine's
//! token hash addresses mapped F32/BF16/F16 table shards on the host; only
//! the selected raw rows cross to Vulkan. The table is not part of the VRAM
//! weight budget. Projections, gates, convolution, stream mixing and QSA
//! selection run on device. The FFN backend is validated independently.

mod forward;
mod generate;
mod kv_cache;
mod kv_window;
mod load;
mod mamba;
mod media;
pub mod options;
mod ple;
mod qwen4;
pub(crate) mod resident;
mod validate;

pub use options::{VulkanDeviceOptions, VulkanKvType, VulkanResidencyReport};

use std::sync::Arc;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum FfnAct {
    Silu,
    Gelu,
}

use crate::cmd::CommandRecorder;
use crate::context::VulkanDevice;
use crate::memory::{BufferSlice, DeviceArena, DeviceBuffer, ModelTransfers};
use crate::pipeline::PipelineRegistry;
use kv_cache::KvCacheLayer;
use kv_window::MAX_VERIFY_BLOCK;
pub(crate) use kv_window::PREFILL_CHUNK;
use resident::DeviceWeight;

/// Maximum Flash-Decoding split-KV partitions.
pub(crate) const DECODE_MAX_SPLITS: usize = 32;

pub(crate) struct ScratchBuffers {
    pub tokens: DeviceBuffer,
    pub hidden: DeviceBuffer,
    pub norm_buf: DeviceBuffer,
    pub q_buf: DeviceBuffer,
    pub k_buf: DeviceBuffer,
    pub v_buf: DeviceBuffer,
    pub attn_out: DeviceBuffer,
    pub attn_gate: DeviceBuffer,
    pub q_gate_tmp: DeviceBuffer,
    pub ffn_gate: DeviceBuffer,
    pub ffn_up: DeviceBuffer,
    pub ffn_down: DeviceBuffer,
    pub act_q: DeviceBuffer,
    pub act_s: DeviceBuffer,
    pub attn_partial_ml: DeviceBuffer,
    pub attn_partial_acc: DeviceBuffer,
    pub rec_proj: DeviceBuffer,
    pub rec_out: DeviceBuffer,
    pub rec_a: DeviceBuffer,
    pub rec_b: DeviceBuffer,
    pub rec_z: DeviceBuffer,
    pub rec_y: DeviceBuffer,
    pub logits: DeviceBuffer,
    pub argmax_vals: DeviceBuffer,
    pub argmax_idx: DeviceBuffer,
    pub argmax_out: DeviceBuffer,
}

impl ScratchBuffers {
    pub fn destroy(&mut self, dev: &VulkanDevice) {
        self.tokens.destroy(dev);
        self.hidden.destroy(dev);
        self.norm_buf.destroy(dev);
        self.q_buf.destroy(dev);
        self.k_buf.destroy(dev);
        self.v_buf.destroy(dev);
        self.attn_out.destroy(dev);
        self.attn_gate.destroy(dev);
        self.q_gate_tmp.destroy(dev);
        self.ffn_gate.destroy(dev);
        self.ffn_up.destroy(dev);
        self.ffn_down.destroy(dev);
        self.act_q.destroy(dev);
        self.act_s.destroy(dev);
        self.attn_partial_ml.destroy(dev);
        self.attn_partial_acc.destroy(dev);
        self.rec_proj.destroy(dev);
        self.rec_out.destroy(dev);
        self.rec_a.destroy(dev);
        self.rec_b.destroy(dev);
        self.rec_z.destroy(dev);
        self.rec_y.destroy(dev);
        self.logits.destroy(dev);
        self.argmax_vals.destroy(dev);
        self.argmax_idx.destroy(dev);
        self.argmax_out.destroy(dev);
    }
}

pub(crate) struct DeviceAttention {
    pub attn_q_norm: Option<BufferSlice>,
    pub attn_k_norm: Option<BufferSlice>,
    pub wq: DeviceWeight,
    pub wk: DeviceWeight,
    pub wv: Option<DeviceWeight>,
    pub wo: DeviceWeight,
    pub wq_bias: Option<BufferSlice>,
    pub wk_bias: Option<BufferSlice>,
    pub wv_bias: Option<BufferSlice>,
    pub attn_gate: Option<DeviceWeight>,
    pub head_count: usize,
    pub head_kv: usize,
    pub head_dim: usize,
    pub attn_window: usize,
    pub attn_scale: f32,
    pub no_rope: bool,
    pub fused_q_gate: bool,
    pub value_from_key: bool,
    pub apply_v_norm: bool,
    pub shared_kv_source: Option<usize>,
    pub rope_inv_freq: BufferSlice,
    pub rope_half: usize,
    pub rope_attn_scale: f32,
}

pub(crate) struct DeviceShortConv {
    pub in_proj: DeviceWeight,
    pub out_proj: DeviceWeight,
    pub conv_w: BufferSlice,
    pub state: DeviceBuffer,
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
    pub conv_state: DeviceBuffer,
    pub rec_state: DeviceBuffer,
    pub conv_dim: usize,
    pub conv_klen: usize,
    pub num_key_heads: usize,
    pub num_value_heads: usize,
    pub head_key_dim: usize,
    pub head_value_dim: usize,
    pub value_dim: usize,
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
    pub mamba: Option<mamba::DeviceMamba>,

    /// Dense FFN weights; absent on routed layers, which use `moe`.
    pub ffn_up: Option<DeviceWeight>,
    pub ffn_gate: Option<DeviceWeight>,
    pub ffn_down: Option<DeviceWeight>,
    pub moe: Option<crate::moe::DeviceMoe>,

    pub layer_scale: f32,
    pub ffn_activation: FfnAct,
    pub round_activations_bf16: bool,
}

/// A device-resident model running on Vulkan compute.
pub struct VulkanModel {
    pub(crate) dev: VulkanDevice,
    pub(crate) reg: PipelineRegistry,
    pub(crate) arena: DeviceArena,
    pub(crate) staging: ModelTransfers,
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
    pub(crate) ple: Option<ple::DevicePle>,
    media: media::Media,
    pub(crate) output_norm: BufferSlice,
    pub(crate) output_head: DeviceWeight,
    pub(crate) layers: Vec<DeviceLayer>,
    pub(crate) kv_caches: Vec<Option<KvCacheLayer>>,
    pub(crate) scratch: ScratchBuffers,
    extras: qwen4::Extras,
    pub(crate) moe_scratch: Option<crate::moe::MoeScratch>,
    pub(crate) has_recurrent: bool,

    pub(crate) pos: usize,
    /// Rewinding the cursor does not bring back overwritten ring slots.
    pub(crate) kv_high_water: usize,
    pub(crate) block_start: Option<usize>,
    pub(crate) residency: VulkanResidencyReport,
    pub(crate) profiler_handle: Option<Arc<std::sync::Mutex<String>>>,
}

impl VulkanModel {
    pub fn arch(&self) -> &str {
        &self.arch
    }

    pub fn max_context(&self) -> usize {
        self.max_context
    }

    pub fn position(&self) -> usize {
        self.pos
    }

    pub fn residency(&self) -> &VulkanResidencyReport {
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

    pub fn profiler_handle(&self) -> Option<Arc<std::sync::Mutex<String>>> {
        self.profiler_handle.clone()
    }
}

impl Drop for VulkanModel {
    fn drop(&mut self) {
        self.cmd.destroy(&self.dev);
        self.extras.destroy(&self.dev);
        self.scratch.destroy(&self.dev);
        if let Some(ple) = &mut self.ple {
            ple.destroy(&self.dev);
        }
        if let Some(m) = &mut self.moe_scratch {
            m.destroy(&self.dev);
        }
        for kv in self.kv_caches.iter_mut().flatten() {
            kv.destroy(&self.dev);
        }
        for l in &mut self.layers {
            match &mut l.mixer {
                LayerMixer::Attention(_) | LayerMixer::MambaOnly => {}
                LayerMixer::ShortConv(sc) => sc.state.destroy(&self.dev),
                LayerMixer::DeltaNet(dn) => {
                    dn.conv_state.destroy(&self.dev);
                    dn.rec_state.destroy(&self.dev);
                }
            }
        }
        self.staging.destroy(&self.dev);
        self.arena.destroy(&self.dev);
        self.reg.destroy(&self.dev);
    }
}
