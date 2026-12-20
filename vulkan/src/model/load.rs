//! Loading an `Instance` into `VulkanModel` with VRAM residency planning.

use std::path::Path;
use std::sync::{Arc, Mutex};

use mantle_engine::kv::KvDtype;
use mantle_engine::loader::{self, LoadOptions};
use mantle_engine::runtime::{HeadInput, Instance, Residual, largest_context_within};

use super::kv_cache::{KvCacheLayer, layer_ring_len, planned_kv_bytes};
use super::options::{VulkanDeviceOptions, VulkanKvType, VulkanResidencyReport};
use super::resident::{planned_weight_bytes, upload_f32_slice, upload_weight};
use super::validate::validate_supported;
use super::{
    DECODE_MAX_SPLITS, DeviceLayer, FfnAct, MAX_VERIFY_BLOCK, PREFILL_CHUNK, ScratchBuffers,
    VulkanModel,
};
use crate::cmd::CommandRecorder;
use crate::context::VulkanDevice;
use crate::error::VulkanError;
use crate::memory::{
    DEFAULT_STAGING_BYTES, DeviceArena, DeviceBuffer, StagingBuffer, query_vram_info,
};
use crate::ops::elementwise::ARGMAX_STAGE1_GROUPS;
use crate::ops::register_all_ops;
use crate::pipeline::PipelineRegistry;

fn load_options(opts: &VulkanDeviceOptions) -> Result<LoadOptions, VulkanError> {
    if opts.max_context == 0 {
        return Err(VulkanError::Unsupported(
            "max_context must be greater than zero".into(),
        ));
    }
    Ok(LoadOptions {
        build_quant_cache: false,
        cache_q8: false,
        cache_type: match opts.kv_type {
            VulkanKvType::F16 => KvDtype::F16,
            VulkanKvType::Q8 => KvDtype::Q8,
        },
        disable_swa: opts.disable_swa,
        load_mtp: false,
    })
}

fn ffn_activation(name: &str) -> FfnAct {
    match name {
        "gelu" | "gelu_pytorch_tanh" | "geglu" => FfnAct::Gelu,
        _ => FfnAct::Silu,
    }
}

fn planned_scratch_bytes(instance: &Instance) -> usize {
    let chunk = PREFILL_CHUNK;
    let hidden = instance.config.embedding_length;
    let max_q = instance
        .layers
        .iter()
        .map(|l| l.head_count.max(instance.head_count) * l.head_dim)
        .max()
        .unwrap_or(hidden);
    let max_kv = instance
        .layers
        .iter()
        .map(|l| l.head_kv * l.head_dim)
        .max()
        .unwrap_or(hidden);
    let max_ffn = instance
        .layers
        .iter()
        .filter_map(|l| l.ffn_up.as_ref().map(|w| w.rows()))
        .max()
        .unwrap_or(hidden);
    let max_cols = hidden.max(max_q).max(max_ffn);
    let vocab = instance.config.vocab_size;

    let f32_bytes = |n: usize| n * 4;
    chunk * 4 // tokens
        + f32_bytes(chunk * hidden) * 3 // hidden, norm_buf, ffn_down
        + f32_bytes(chunk * max_q) * 4 // q_buf, attn_out, attn_gate, q_gate_tmp(2x max_q -> covered)
        + f32_bytes(chunk * max_q) // extra half for q_gate_tmp
        + f32_bytes(chunk * max_kv) * 2 // k_buf, v_buf
        + f32_bytes(chunk * max_ffn) * 2 // ffn_gate, ffn_up
        + max_cols // act_q
        + (max_cols.div_ceil(32) * 4) // act_s
        + f32_bytes(instance.head_count.max(1) * DECODE_MAX_SPLITS * 2)
        + f32_bytes(instance.head_count.max(1) * DECODE_MAX_SPLITS * 512)
        + f32_bytes(MAX_VERIFY_BLOCK * vocab) // logits
        + (ARGMAX_STAGE1_GROUPS as usize * 8 + 16)
}

impl VulkanModel {
    pub fn load(
        path: impl AsRef<Path>,
        options: &VulkanDeviceOptions,
    ) -> Result<Self, VulkanError> {
        let path = path.as_ref();
        let set = mcf::ContainerSet::map(path).map_err(loader::LoadError::from)?;
        Self::load_from_set(&set, &path.display().to_string(), options)
    }

    pub fn load_from_set(
        set: &mcf::ContainerSet,
        label: &str,
        options: &VulkanDeviceOptions,
    ) -> Result<Self, VulkanError> {
        let load_opts = load_options(options)?;
        let instance = loader::load_model_from_set(set, label, options.max_context, &load_opts)?;
        Self::from_instance(instance, options)
    }

    pub fn from_instance(
        instance: Instance,
        options: &VulkanDeviceOptions,
    ) -> Result<Self, VulkanError> {
        if options.max_context == 0 {
            return Err(VulkanError::Unsupported(
                "max_context must be greater than zero".into(),
            ));
        }
        validate_supported(&instance)?;

        let dev = VulkanDevice::new()?;
        let mut reg = PipelineRegistry::new();
        if let Err(e) = register_all_ops(&dev, &mut reg) {
            reg.destroy(&dev);
            return Err(e);
        }
        let arena = DeviceArena::new(&dev);
        let mut staging = match StagingBuffer::new(&dev, DEFAULT_STAGING_BYTES) {
            Ok(s) => s,
            Err(e) => {
                reg.destroy(&dev);
                return Err(e);
            }
        };
        let cmd = match CommandRecorder::new(&dev, options.profile) {
            Ok(c) => c,
            Err(e) => {
                staging.destroy(&dev);
                reg.destroy(&dev);
                return Err(e);
            }
        };

        Self::build_on_device(dev, reg, arena, staging, cmd, &instance, options)
    }

    fn build_on_device(
        dev: VulkanDevice,
        mut reg: PipelineRegistry,
        mut arena: DeviceArena,
        mut staging: StagingBuffer,
        mut cmd: CommandRecorder,
        instance: &Instance,
        options: &VulkanDeviceOptions,
    ) -> Result<Self, VulkanError> {
        let vram = query_vram_info(&dev, 0);
        let budget = options
            .vram_budget
            .map(|b| (b as u64).min(vram.free))
            .unwrap_or(vram.free) as usize;

        let tied = std::ptr::eq(
            instance.embeddings.raw().as_ptr(),
            instance.output.raw().as_ptr(),
        );
        let mut weights_bytes = planned_weight_bytes(&instance.embeddings);
        if !tied {
            weights_bytes += planned_weight_bytes(&instance.output);
        }
        for l in &instance.layers {
            for w in [
                l.wq.as_ref(),
                l.wk.as_ref(),
                l.wv.as_ref(),
                l.wo.as_ref(),
                l.attn_gate.as_ref(),
                l.ffn_up.as_ref(),
                l.ffn_gate.as_ref(),
                l.ffn_down.as_ref(),
            ]
            .into_iter()
            .flatten()
            {
                weights_bytes += planned_weight_bytes(w);
            }
        }
        let scratch_bytes = planned_scratch_bytes(instance);
        let requested = instance.max_context;
        let floor = options.fit_context.map_or(requested, |f| f.min(requested));
        let headroom = 64 * 1024 * 1024usize;
        let avail_for_kv = budget.saturating_sub(weights_bytes + scratch_bytes + headroom);

        let (context, requested_context) =
            match largest_context_within(requested, avail_for_kv, |ctx| {
                Some(planned_kv_bytes(instance, options.kv_type, ctx))
            }) {
                Some(fit_ctx) if fit_ctx >= floor => {
                    (fit_ctx, (fit_ctx < requested).then_some(requested))
                }
                _ => {
                    let kv_floor = planned_kv_bytes(instance, options.kv_type, floor);
                    let needed = weights_bytes + scratch_bytes + kv_floor;
                    cmd.destroy(&dev);
                    staging.destroy(&dev);
                    arena.destroy(&dev);
                    reg.destroy(&dev);
                    return Err(VulkanError::InsufficientVram {
                        needed,
                        free: budget,
                        weights: weights_bytes,
                        kv: kv_floor,
                        scratch: scratch_bytes,
                        context: floor,
                    });
                }
            };

        let kv_bytes = planned_kv_bytes(instance, options.kv_type, context);

        // Upload embeddings & output head
        let embedding = upload_weight(&dev, &mut arena, &staging, &mut cmd, &instance.embeddings)?;
        let output_head = if tied {
            embedding.clone()
        } else {
            upload_weight(&dev, &mut arena, &staging, &mut cmd, &instance.output)?
        };
        let HeadInput::Norm(ref out_norm_vec) = instance.head_input else {
            unreachable!("validated in validate_supported");
        };
        let output_norm =
            upload_f32_slice(&dev, &mut arena, &staging, &mut cmd, &out_norm_vec.values)?;

        // Upload layers
        let mut layers = Vec::with_capacity(instance.layers.len());
        let mut kv_caches = Vec::with_capacity(instance.layers.len());
        for (i, l) in instance.layers.iter().enumerate() {
            let Residual::Single {
                ref attn_norm,
                ref ffn_norm,
            } = l.residual
            else {
                unreachable!();
            };
            let attn_norm_buf =
                upload_f32_slice(&dev, &mut arena, &staging, &mut cmd, &attn_norm.values)?;
            let ffn_norm_buf =
                upload_f32_slice(&dev, &mut arena, &staging, &mut cmd, &ffn_norm.values)?;
            let post_attn_norm = l
                .post_attn_norm
                .as_ref()
                .map(|v| upload_f32_slice(&dev, &mut arena, &staging, &mut cmd, &v.values))
                .transpose()?;
            let post_ffn_norm = l
                .post_ffn_norm
                .as_ref()
                .map(|v| upload_f32_slice(&dev, &mut arena, &staging, &mut cmd, &v.values))
                .transpose()?;
            let attn_q_norm = l
                .attn_q_norm
                .as_ref()
                .map(|v| upload_f32_slice(&dev, &mut arena, &staging, &mut cmd, &v.values))
                .transpose()?;
            let attn_k_norm = l
                .attn_k_norm
                .as_ref()
                .map(|v| upload_f32_slice(&dev, &mut arena, &staging, &mut cmd, &v.values))
                .transpose()?;

            let wq = upload_weight(&dev, &mut arena, &staging, &mut cmd, l.wq.as_ref().unwrap())?;
            let wk = upload_weight(&dev, &mut arena, &staging, &mut cmd, l.wk.as_ref().unwrap())?;
            let wv =
                l.wv.as_ref()
                    .map(|w| upload_weight(&dev, &mut arena, &staging, &mut cmd, w))
                    .transpose()?;
            let wo = upload_weight(&dev, &mut arena, &staging, &mut cmd, l.wo.as_ref().unwrap())?;
            let wq_bias = l
                .wq_bias
                .as_ref()
                .map(|v| upload_f32_slice(&dev, &mut arena, &staging, &mut cmd, &v.values))
                .transpose()?;
            let wk_bias = l
                .wk_bias
                .as_ref()
                .map(|v| upload_f32_slice(&dev, &mut arena, &staging, &mut cmd, &v.values))
                .transpose()?;
            let wv_bias = l
                .wv_bias
                .as_ref()
                .map(|v| upload_f32_slice(&dev, &mut arena, &staging, &mut cmd, &v.values))
                .transpose()?;
            let attn_gate = l
                .attn_gate
                .as_ref()
                .map(|w| upload_weight(&dev, &mut arena, &staging, &mut cmd, w))
                .transpose()?;

            let ffn_up = upload_weight(
                &dev,
                &mut arena,
                &staging,
                &mut cmd,
                l.ffn_up.as_ref().unwrap(),
            )?;
            let ffn_gate = upload_weight(
                &dev,
                &mut arena,
                &staging,
                &mut cmd,
                l.ffn_gate.as_ref().unwrap(),
            )?;
            let ffn_down = upload_weight(
                &dev,
                &mut arena,
                &staging,
                &mut cmd,
                l.ffn_down.as_ref().unwrap(),
            )?;

            let (inv_freq_f64, rope_attn_scale) = l.rope(instance);
            let inv_freq_f32: Vec<f32> = inv_freq_f64.iter().map(|&v| v as f32).collect();
            let rope_half = inv_freq_f32.len();
            let rope_inv_freq =
                upload_f32_slice(&dev, &mut arena, &staging, &mut cmd, &inv_freq_f32)?;

            let head_count = if l.head_count > 0 {
                l.head_count
            } else {
                instance.head_count
            };
            let attn_scale = if l.attn_scale > 0.0 {
                l.attn_scale
            } else {
                1.0 / (l.head_dim as f32).sqrt()
            };

            let head_kv = l
                .shared_kv_source
                .and_then(|src| instance.layers.get(src))
                .map_or(l.head_kv, |owner| owner.head_kv);
            let act_name = if l.ffn_activation.is_empty() {
                instance.config.hidden_act.as_str()
            } else {
                l.ffn_activation.as_str()
            };

            layers.push(DeviceLayer {
                attn_norm: attn_norm_buf,
                ffn_norm: ffn_norm_buf,
                post_attn_norm,
                post_ffn_norm,
                attn_q_norm,
                attn_k_norm,
                wq,
                wk,
                wv,
                wo,
                wq_bias,
                wk_bias,
                wv_bias,
                attn_gate,
                ffn_up,
                ffn_gate,
                ffn_down,
                head_count,
                head_kv,
                head_dim: l.head_dim,
                attn_window: if l.store_full_kv { 0 } else { l.attn_window },
                attn_scale,
                no_rope: l.no_rope,
                fused_q_gate: l.fused_q_gate,
                value_from_key: l.value_from_key,
                shared_kv_source: l.shared_kv_source,
                rope_inv_freq,
                rope_half,
                rope_attn_scale: if rope_attn_scale == 0.0 {
                    1.0
                } else {
                    rope_attn_scale
                },
                layer_scale: l.layer_scale,
                ffn_activation: ffn_activation(act_name),
                round_activations_bf16: l.round_activations_bf16,
            });

            if l.shared_kv_source.is_some() {
                kv_caches.push(None);
            } else {
                let ring = layer_ring_len(instance, i, context);
                let stride = l.head_kv * l.head_dim;
                kv_caches.push(Some(KvCacheLayer::new(
                    &dev,
                    ring,
                    stride,
                    options.kv_type,
                )?));
            }
        }

        // Allocate scratch buffers
        let hidden = instance.config.embedding_length;
        let max_q = layers
            .iter()
            .map(|l| l.head_count * l.head_dim)
            .max()
            .unwrap_or(hidden);
        let max_kv = layers
            .iter()
            .map(|l| l.head_kv * l.head_dim)
            .max()
            .unwrap_or(hidden);
        let max_ffn = layers
            .iter()
            .map(|l| l.ffn_up.meta.rows as usize)
            .max()
            .unwrap_or(hidden);
        let max_heads = layers.iter().map(|l| l.head_count).max().unwrap_or(1);
        let max_hd = layers.iter().map(|l| l.head_dim).max().unwrap_or(64);
        let max_cols = hidden.max(max_q).max(max_ffn);
        let vocab = instance.config.vocab_size;

        let scratch = ScratchBuffers {
            tokens: DeviceBuffer::new_device_local(&dev, (PREFILL_CHUNK * 4) as u64)?,
            hidden: DeviceBuffer::new_device_local(&dev, (PREFILL_CHUNK * hidden * 4) as u64)?,
            norm_buf: DeviceBuffer::new_device_local(&dev, (PREFILL_CHUNK * hidden * 4) as u64)?,
            q_buf: DeviceBuffer::new_device_local(&dev, (PREFILL_CHUNK * max_q * 4) as u64)?,
            k_buf: DeviceBuffer::new_device_local(&dev, (PREFILL_CHUNK * max_kv * 4) as u64)?,
            v_buf: DeviceBuffer::new_device_local(&dev, (PREFILL_CHUNK * max_kv * 4) as u64)?,
            attn_out: DeviceBuffer::new_device_local(&dev, (PREFILL_CHUNK * max_q * 4) as u64)?,
            attn_gate: DeviceBuffer::new_device_local(&dev, (PREFILL_CHUNK * max_q * 4) as u64)?,
            q_gate_tmp: DeviceBuffer::new_device_local(&dev, (PREFILL_CHUNK * max_q * 8) as u64)?,
            ffn_gate: DeviceBuffer::new_device_local(&dev, (PREFILL_CHUNK * max_ffn * 4) as u64)?,
            ffn_up: DeviceBuffer::new_device_local(&dev, (PREFILL_CHUNK * max_ffn * 4) as u64)?,
            ffn_down: DeviceBuffer::new_device_local(&dev, (PREFILL_CHUNK * hidden * 4) as u64)?,
            act_q: DeviceBuffer::new_device_local(&dev, max_cols.max(32) as u64)?,
            act_s: DeviceBuffer::new_device_local(
                &dev,
                (max_cols.div_ceil(32) * 4).max(16) as u64,
            )?,
            attn_partial_ml: DeviceBuffer::new_device_local(
                &dev,
                (max_heads * DECODE_MAX_SPLITS * 8) as u64,
            )?,
            attn_partial_acc: DeviceBuffer::new_device_local(
                &dev,
                (max_heads * DECODE_MAX_SPLITS * max_hd * 4) as u64,
            )?,
            logits: DeviceBuffer::new_device_local(&dev, (MAX_VERIFY_BLOCK * vocab * 4) as u64)?,
            argmax_vals: DeviceBuffer::new_device_local(&dev, (ARGMAX_STAGE1_GROUPS * 4) as u64)?,
            argmax_idx: DeviceBuffer::new_device_local(&dev, (ARGMAX_STAGE1_GROUPS * 4) as u64)?,
            argmax_out: DeviceBuffer::new_device_local(&dev, 16)?,
        };

        let emb_mult = if instance.config.embedding_multiplier == 0.0 {
            1.0
        } else {
            instance.config.embedding_multiplier
        };
        let mu_p = if instance.mu_p_scale == 0.0 {
            1.0
        } else {
            instance.mu_p_scale
        };
        let lm_mult = if instance.config.lm_head_multiplier == 0.0 {
            1.0
        } else {
            instance.config.lm_head_multiplier
        };
        let res_scale = if instance.config.residual_scale == 0.0 {
            1.0
        } else {
            instance.config.residual_scale
        };
        let post_norm_eps = if instance.config.post_norm_eps > 0.0 {
            instance.config.post_norm_eps as f32
        } else {
            instance.rms_epsilon
        };

        let residency = VulkanResidencyReport {
            device_name: dev.info().name.clone(),
            context,
            requested_context,
            weights_bytes: arena.used_bytes() as usize,
            kv_bytes,
            scratch_bytes,
            total_vram_bytes: vram.total as usize,
            free_vram_bytes: vram.free as usize,
            kv_type: options.kv_type,
        };

        let profiler_handle = options.profile.then(|| Arc::new(Mutex::new(String::new())));

        Ok(Self {
            dev,
            reg,
            arena,
            staging,
            cmd,
            arch: instance.config.arch.clone(),
            hidden,
            vocab_size: vocab,
            unpadded_vocab_size: instance.config.unpadded_vocab_size,
            max_context: context,
            rms_epsilon: instance.rms_epsilon,
            post_norm_eps,
            residual_scale: res_scale,
            embedding_scale: emb_mult * mu_p,
            lm_head_multiplier: lm_mult,
            attn_logit_softcap: instance.config.attn_logit_softcap,
            final_logit_softcap: instance.config.final_logit_softcap,
            embedding,
            output_norm,
            output_head,
            layers,
            kv_caches,
            scratch,
            pos: 0,
            block_start: None,
            residency,
            profiler_handle,
        })
    }
}
