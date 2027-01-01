//! Loading an MCF container or `Instance` onto the Metal GPU device.

use std::sync::{Arc, Mutex};

use mantle_engine::loader::{self, LoadOptions};
use mantle_engine::runtime::{Instance, KvDtype, Layer, MoEExperts};
use mcf::ContainerSet;

use crate::cmd::CommandRecorder;
use crate::context::MetalDevice;
use crate::error::MetalError;
use crate::memory::{MetalArena, MetalBuffer};
use crate::model::kv_cache::{KvCacheLayer, layer_ring_len, planned_kv_bytes};
use crate::model::options::{MetalDeviceOptions, MetalKvType, MetalResidencyReport};
use crate::model::resident::{planned_weight_bytes, upload_f32_slice, upload_weight};
use crate::model::validate::validate_supported;
use crate::model::{
    DECODE_MAX_SPLITS, DeviceAttention, DeviceDeltaNet, DeviceLayer, DeviceShortConv, LayerMixer,
    MetalModel, ScratchBuffers,
};
use crate::moe::{DeviceMoe, ExpertWeights, MoeScratch, SharedExpert};
use crate::ops::GateAct;
use crate::pipeline::PipelineRegistry;

impl MetalModel {
    /// Load a model from a `ContainerSet` directly into unified Metal memory.
    pub fn load_from_set(
        set: &ContainerSet,
        label: &str,
        opts: &MetalDeviceOptions,
    ) -> Result<Self, MetalError> {
        let load_opts = LoadOptions {
            cache_type: match opts.kv_type {
                MetalKvType::Q8 => KvDtype::Q8,
                MetalKvType::F16 => KvDtype::F16,
            },
            disable_swa: opts.disable_swa,
            ..LoadOptions::default()
        };
        let instance = loader::load_model_from_set(set, label, opts.max_context, &load_opts)?;
        Self::from_instance(&instance, opts)
    }

    /// Build a `MetalModel` from an already-loaded engine `Instance`.
    pub fn from_instance(
        instance: &Instance,
        opts: &MetalDeviceOptions,
    ) -> Result<Self, MetalError> {
        validate_supported(instance, opts.kv_type)?;
        let dev = MetalDevice::new()?;
        let reg = PipelineRegistry::new(&dev)?;
        let cmd = CommandRecorder::new(opts.profile);
        let mut arena = MetalArena::new(&dev);

        let cfg = &instance.config;
        let hidden = cfg.embedding_length;
        let vocab_size = instance.embeddings.rows();
        let requested_context = opts.fit_context.or(Some(opts.max_context));
        let context = opts.max_context.min(instance.max_context.max(1));

        let weights_bytes = estimate_weights_bytes(instance);
        let kv_bytes = planned_kv_bytes(instance, opts.kv_type, context);
        let scratch_bytes = estimate_scratch_bytes(instance);
        let needed = weights_bytes
            .saturating_add(kv_bytes)
            .saturating_add(scratch_bytes);
        let free = opts
            .memory_budget
            .unwrap_or_else(|| dev.free_memory_bytes());
        if free > 0 && needed > free {
            return Err(MetalError::InsufficientMemory {
                needed,
                free,
                weights: weights_bytes,
                kv: kv_bytes,
                scratch: scratch_bytes,
                context,
            });
        }

        let embedding = upload_weight(&dev, &mut arena, &instance.embeddings)?;
        let embedding_norm = match &instance.embedding_norm {
            Some(n) => Some(upload_f32_slice(&dev, &mut arena, &n.values)?),
            None => None,
        };
        let output_norm = upload_f32_slice(&dev, &mut arena, &instance.output_norm.values)?;
        let output_head = upload_weight(&dev, &mut arena, &instance.output)?;

        let mut layers = Vec::with_capacity(instance.layers.len());
        let mut kv_caches = Vec::with_capacity(instance.layers.len());
        let mut has_recurrent = false;
        let mut max_experts = 0usize;
        let mut max_top_k = 0usize;

        for (i, layer) in instance.layers.iter().enumerate() {
            let attn_norm = upload_f32_slice(&dev, &mut arena, &layer.attn_norm.values)?;
            let ffn_norm = upload_f32_slice(&dev, &mut arena, &layer.ffn_norm.values)?;
            let post_attn_norm = match &layer.post_attn_norm {
                Some(n) => Some(upload_f32_slice(&dev, &mut arena, &n.values)?),
                None => None,
            };
            let post_ffn_norm = match &layer.post_ffn_norm {
                Some(n) => Some(upload_f32_slice(&dev, &mut arena, &n.values)?),
                None => None,
            };

            let (mixer, kv) = build_mixer(&dev, &mut arena, instance, layer, i, context, opts)?;
            if matches!(mixer, LayerMixer::ShortConv(_) | LayerMixer::DeltaNet(_)) {
                has_recurrent = true;
            }
            kv_caches.push(kv);

            let (ffn_up, ffn_gate, ffn_down, moe) = if let Some(block) = &layer.moe {
                max_experts = max_experts.max(block.experts.len());
                max_top_k = max_top_k.max(block.top_k);
                let router = upload_weight(&dev, &mut arena, &block.router)?;
                let bias_vec = if block.expert_bias.values.is_empty() {
                    vec![0.0f32; block.experts.len()]
                } else {
                    block.expert_bias.values.clone()
                };
                let expert_bias = upload_f32_slice(&dev, &mut arena, &bias_vec)?;
                let experts = match &block.experts {
                    MoEExperts::Separate(list) => {
                        let mut out = Vec::with_capacity(list.len());
                        for e in list {
                            out.push(ExpertWeights {
                                gate: upload_weight(&dev, &mut arena, &e.gate)?,
                                up: upload_weight(&dev, &mut arena, &e.up)?,
                                down: upload_weight(&dev, &mut arena, &e.down)?,
                            });
                        }
                        out
                    }
                    MoEExperts::Stacked(_) => {
                        return Err(MetalError::Unsupported(format!(
                            "layer {i}: stacked MoE experts are not yet wired for Metal"
                        )));
                    }
                };
                let shared = match &block.shared {
                    Some(s) => Some(SharedExpert {
                        gate: upload_weight(&dev, &mut arena, &s.gate)?,
                        up: upload_weight(&dev, &mut arena, &s.up)?,
                        down: upload_weight(&dev, &mut arena, &s.down)?,
                        output_gate: match &s.output_gate {
                            Some(g) => Some(upload_weight(&dev, &mut arena, g)?),
                            None => None,
                        },
                    }),
                    None => None,
                };
                (
                    None,
                    None,
                    None,
                    Some(DeviceMoe {
                        router,
                        expert_bias,
                        experts,
                        shared,
                        top_k: block.top_k,
                        use_sigmoid: block.use_sigmoid,
                        renormalize: block.norm_weights,
                        route_scale: block.route_scale,
                    }),
                )
            } else {
                let up = match &layer.ffn_up {
                    Some(w) => Some(upload_weight(&dev, &mut arena, w)?),
                    None => None,
                };
                let gate = match &layer.ffn_gate {
                    Some(w) => Some(upload_weight(&dev, &mut arena, w)?),
                    None => None,
                };
                let down = match &layer.ffn_down {
                    Some(w) => Some(upload_weight(&dev, &mut arena, w)?),
                    None => None,
                };
                (up, gate, down, None)
            };

            let ffn_activation = match layer.ffn_activation.as_str() {
                "gelu" => GateAct::Gelu,
                "gelu_pytorch_tanh" | "geglu" => GateAct::GeluTanh,
                _ => GateAct::Silu,
            };

            layers.push(DeviceLayer {
                attn_norm,
                ffn_norm,
                post_attn_norm,
                post_ffn_norm,
                mixer,
                ffn_up,
                ffn_gate,
                ffn_down,
                moe,
                layer_scale: layer.layer_scale,
                ffn_activation,
            });
        }

        let max_q = instance
            .layers
            .iter()
            .map(|l| l.head_count * l.head_dim)
            .max()
            .unwrap_or(hidden)
            .max(hidden);
        let max_kv = instance
            .layers
            .iter()
            .map(|l| l.head_kv * l.head_dim)
            .max()
            .unwrap_or(hidden)
            .max(hidden);
        let max_ffn = instance
            .layers
            .iter()
            .filter_map(|l| l.ffn_up.as_ref().map(|w| w.rows()))
            .max()
            .unwrap_or(hidden)
            .max(hidden);
        let max_heads = instance
            .layers
            .iter()
            .map(|l| l.head_count)
            .max()
            .unwrap_or(1)
            .max(1);
        let max_head_dim = instance
            .layers
            .iter()
            .map(|l| l.head_dim)
            .max()
            .unwrap_or(64)
            .max(64);
        let max_blocks = max_q.max(max_ffn).div_ceil(32);

        let scratch = ScratchBuffers {
            tokens: MetalBuffer::new_shared(&dev, 64 * 4)?,
            hidden: MetalBuffer::new_shared(&dev, (hidden * 4) as u64)?,
            norm_buf: MetalBuffer::new_shared(&dev, (hidden * 4) as u64)?,
            q_buf: MetalBuffer::new_shared(&dev, (max_q * 4) as u64)?,
            k_buf: MetalBuffer::new_shared(&dev, (max_kv * 4) as u64)?,
            v_buf: MetalBuffer::new_shared(&dev, (max_kv * 4) as u64)?,
            attn_out: MetalBuffer::new_shared(&dev, (max_q * 4) as u64)?,
            attn_gate: MetalBuffer::new_shared(&dev, (max_q * 4) as u64)?,
            ffn_gate: MetalBuffer::new_shared(&dev, (max_ffn * 4) as u64)?,
            ffn_up: MetalBuffer::new_shared(&dev, (max_ffn * 4) as u64)?,
            ffn_down: MetalBuffer::new_shared(&dev, (hidden * 4) as u64)?,
            act_q: MetalBuffer::new_shared(&dev, (max_blocks * 32) as u64)?,
            act_s: MetalBuffer::new_shared(&dev, (max_blocks * 4) as u64)?,
            attn_partial_ml: MetalBuffer::new_shared(
                &dev,
                (max_heads * DECODE_MAX_SPLITS * 2 * 4) as u64,
            )?,
            attn_partial_acc: MetalBuffer::new_shared(
                &dev,
                (max_heads * DECODE_MAX_SPLITS * max_head_dim * 4) as u64,
            )?,
            rec_proj: MetalBuffer::new_shared(&dev, (max_q * 4) as u64)?,
            rec_out: MetalBuffer::new_shared(&dev, (max_q * 4) as u64)?,
            logits: MetalBuffer::new_shared(&dev, (vocab_size * 4) as u64)?,
            argmax_vals: MetalBuffer::new_shared(&dev, 64 * 4)?,
            argmax_idx: MetalBuffer::new_shared(&dev, 64 * 4)?,
            argmax_out: MetalBuffer::new_shared(&dev, 16)?,
        };

        let moe_scratch = if max_experts > 0 {
            Some(MoeScratch::new(&dev, max_experts, max_top_k, hidden)?)
        } else {
            None
        };

        let residency = MetalResidencyReport {
            device_name: dev.info().name.clone(),
            context,
            requested_context,
            weights_bytes: arena.allocated_bytes(),
            kv_bytes,
            scratch_bytes,
            total_memory_bytes: dev.info().recommended_working_set_bytes as usize,
            free_memory_bytes: dev.free_memory_bytes(),
            kv_type: opts.kv_type,
        };

        let profiler_handle = opts.profile.then(|| Arc::new(Mutex::new(String::new())));

        Ok(Self {
            dev,
            reg,
            arena,
            cmd,
            arch: cfg.architecture.clone(),
            hidden,
            vocab_size,
            unpadded_vocab_size: cfg.unpadded_vocab_size,
            max_context: context,
            rms_epsilon: cfg.rms_epsilon,
            post_norm_eps: cfg.rms_epsilon,
            residual_scale: cfg.residual_scale,
            embedding_scale: cfg.embedding_scale,
            lm_head_multiplier: if cfg.lm_head_multiplier > 0.0 {
                cfg.lm_head_multiplier
            } else {
                1.0
            },
            attn_logit_softcap: cfg.attn_logit_softcap,
            final_logit_softcap: cfg.final_logit_softcap,
            embedding,
            embedding_norm,
            output_norm,
            output_head,
            layers,
            kv_caches,
            scratch,
            moe_scratch,
            has_recurrent,
            pos: 0,
            kv_high_water: 0,
            block_start: None,
            residency,
            profiler_handle,
        })
    }
}

fn build_mixer(
    dev: &MetalDevice,
    arena: &mut MetalArena,
    instance: &Instance,
    layer: &Layer,
    idx: usize,
    context: usize,
    opts: &MetalDeviceOptions,
) -> Result<(LayerMixer, Option<KvCacheLayer>), MetalError> {
    if let Some(sc) = &layer.shortconv {
        let state_len = sc.klen.saturating_sub(1);
        let state = MetalBuffer::new_shared(dev, (sc.embd * state_len * 4).max(16) as u64)?;
        return Ok((
            LayerMixer::ShortConv(DeviceShortConv {
                in_proj: upload_weight(dev, arena, &sc.in_proj)?,
                out_proj: upload_weight(dev, arena, &sc.out_proj)?,
                conv_w: upload_f32_slice(dev, arena, &sc.conv.values)?,
                state,
                embd: sc.embd,
                klen: sc.klen,
            }),
            None,
        ));
    }
    if let Some(dn) = &layer.deltanet {
        let state_len = dn.conv_klen.saturating_sub(1);
        let conv_state =
            MetalBuffer::new_shared(dev, (dn.conv_dim * state_len * 4).max(16) as u64)?;
        let rec_state = MetalBuffer::new_shared(
            dev,
            (dn.num_value_heads * dn.head_key_dim * dn.head_value_dim * 4).max(16) as u64,
        )?;
        return Ok((
            LayerMixer::DeltaNet(DeviceDeltaNet {
                qkv_proj: upload_weight(dev, arena, &dn.qkv_proj)?,
                a_proj: upload_weight(dev, arena, &dn.a_proj)?,
                b_proj: upload_weight(dev, arena, &dn.b_proj)?,
                z_proj: upload_weight(dev, arena, &dn.z_proj)?,
                out_proj: upload_weight(dev, arena, &dn.out_proj)?,
                conv_w: upload_f32_slice(dev, arena, &dn.conv.values)?,
                norm: upload_f32_slice(dev, arena, &dn.norm.values)?,
                a_log: upload_f32_slice(dev, arena, &dn.a_log.values)?,
                dt_bias: upload_f32_slice(dev, arena, &dn.dt_bias.values)?,
                conv_state,
                rec_state,
                conv_dim: dn.conv_dim,
                conv_klen: dn.conv_klen,
                num_key_heads: dn.num_key_heads,
                num_value_heads: dn.num_value_heads,
                head_key_dim: dn.head_key_dim,
                head_value_dim: dn.head_value_dim,
                is_sigmoid: dn.is_sigmoid,
            }),
            None,
        ));
    }
    if layer.mamba.is_some() {
        return Ok((LayerMixer::MambaOnly, None));
    }

    let wq = layer
        .wq
        .as_ref()
        .ok_or_else(|| MetalError::Unsupported(format!("layer {idx}: missing wq")))?;
    let wk = layer
        .wk
        .as_ref()
        .ok_or_else(|| MetalError::Unsupported(format!("layer {idx}: missing wk")))?;
    let wo = layer
        .wo
        .as_ref()
        .ok_or_else(|| MetalError::Unsupported(format!("layer {idx}: missing wo")))?;

    let rope_half = layer.head_dim / 2;
    let inv_freq: Vec<f32> = (0..rope_half)
        .map(|i| {
            let base = if instance.config.rope_theta > 0.0 {
                instance.config.rope_theta
            } else {
                10000.0
            };
            1.0 / base.powf((2 * i) as f32 / layer.head_dim as f32)
        })
        .collect();

    let attn = DeviceAttention {
        attn_q_norm: match &layer.attn_q_norm {
            Some(n) => Some(upload_f32_slice(dev, arena, &n.values)?),
            None => None,
        },
        attn_k_norm: match &layer.attn_k_norm {
            Some(n) => Some(upload_f32_slice(dev, arena, &n.values)?),
            None => None,
        },
        wq: upload_weight(dev, arena, wq)?,
        wk: upload_weight(dev, arena, wk)?,
        wv: match &layer.wv {
            Some(w) => Some(upload_weight(dev, arena, w)?),
            None => None,
        },
        wo: upload_weight(dev, arena, wo)?,
        attn_gate: match &layer.attn_gate {
            Some(w) => Some(upload_weight(dev, arena, w)?),
            None => None,
        },
        head_count: layer.head_count,
        head_kv: layer.head_kv,
        head_dim: layer.head_dim,
        attn_window: if opts.disable_swa {
            0
        } else {
            layer.attn_window
        },
        attn_scale: if layer.attn_scale > 0.0 {
            layer.attn_scale
        } else {
            1.0 / (layer.head_dim as f32).sqrt()
        },
        no_rope: layer.no_rope,
        shared_kv_source: layer.shared_kv_source,
        rope_inv_freq: upload_f32_slice(dev, arena, &inv_freq)?,
        rope_half,
        rope_attn_scale: 1.0,
    };

    let kv = if layer.shared_kv_source.is_some() {
        None
    } else {
        let ring = layer_ring_len(instance, idx, context);
        Some(KvCacheLayer::new(
            dev,
            ring,
            layer.head_kv,
            layer.head_dim,
            opts.kv_type,
        )?)
    };

    Ok((LayerMixer::Attention(attn), kv))
}

fn estimate_weights_bytes(instance: &Instance) -> usize {
    let mut total =
        planned_weight_bytes(&instance.embeddings) + planned_weight_bytes(&instance.output);
    for layer in &instance.layers {
        for w in [
            layer.wq.as_ref(),
            layer.wk.as_ref(),
            layer.wv.as_ref(),
            layer.wo.as_ref(),
            layer.ffn_up.as_ref(),
            layer.ffn_gate.as_ref(),
            layer.ffn_down.as_ref(),
        ]
        .into_iter()
        .flatten()
        {
            total = total.saturating_add(planned_weight_bytes(w));
        }
    }
    total
}

fn estimate_scratch_bytes(instance: &Instance) -> usize {
    let hidden = instance.config.embedding_length;
    let vocab = instance.embeddings.rows();
    (hidden * 16 + vocab * 4).max(16 * 1024 * 1024)
}
