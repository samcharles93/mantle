use std::mem::size_of_val;

use mantle_engine::audio::AudioTower;
use mantle_engine::runtime::{Instance, LoadedVec, Weight};
use mantle_engine::vision::{VisionTower, VisionTowerInner};

use super::super::resident::{planned_weight_bytes, upload_f32_slice, upload_weight};
use super::super::validate::validate_weight_dtype;
use super::super::{CommandRecorder, DeviceArena, ModelTransfers, PipelineRegistry, VulkanDevice};
use super::*;

/// The same tensor list drives the load budget and the uploads. Only the
/// resulting device slices and encoder geometry survive model construction.
#[derive(Default)]
pub(in crate::model) struct Plan<'a> {
    media: Media,
    matrices: Vec<&'a Weight>,
    vectors: Vec<&'a [f32]>,
}

impl<'a> Plan<'a> {
    pub(in crate::model) fn new(instance: &'a Instance) -> Result<Self> {
        let mut plan = Self::default();
        if let Some(spec) = &instance.mrope {
            plan.media.axes = spec.axis_map.iter().map(|&a| u32::from(a)).collect();
        }
        if let Some(v) = &instance.vision {
            if v.config().text_hidden_size != instance.config.embedding_length {
                return Err(shape("vision projector does not match decoder width"));
            }
            plan.media.vision = Some(Box::new(plan.vision(v)?));
        }
        if let Some(a) = &instance.audio {
            if a.config().text_hidden_size != instance.config.embedding_length {
                return Err(shape("audio projector does not match decoder width"));
            }
            plan.media.audio = Some(Box::new(plan.audio(a)?));
        }
        for w in &plan.matrices {
            validate_weight_dtype(w)?;
        }
        Ok(plan)
    }

    pub(in crate::model) fn register(
        &self,
        dev: &VulkanDevice,
        reg: &mut PipelineRegistry,
    ) -> Result<()> {
        let limit = dev.caps.max_storage_buffer_range as usize;
        if self.matrices.iter().any(|w| w.raw().len() > limit)
            || self.vectors.iter().any(|v| size_of_val(*v) > limit)
        {
            return Err(VulkanError::Unsupported(
                "tower weights exceed Vulkan storage buffer range".into(),
            ));
        }
        macro_rules! shader {
            ($name:literal, $bindings:literal, $words:literal) => {
                reg.register(
                    dev,
                    $name,
                    include_bytes!(concat!(env!("OUT_DIR"), "/", $name, ".spv")),
                    $bindings,
                    $words * 4,
                )?
            };
        }
        shader!("media_splice", 2, 3);
        if !self.media.axes.is_empty() {
            shader!("media_mrope", 3, 4);
        }
        if self.media.vision.is_some() || self.media.audio.is_some() {
            shader!("tower_attention", 4, 4);
            shader!("tower_norm", 4, 3);
            shader!("tower_activation", 1, 2);
        }
        if let Some(v) = &self.media.vision {
            shader!("vision_axial", 3, 3);
            match v.body {
                VisionBody::Qwen { .. } => {
                    shader!("vision_position", 4, 2);
                    shader!("vision_split", 4, 2);
                }
                VisionBody::Lfm { .. } => shader!("vision_conv", 3, 6),
            }
        }
        if self.media.audio.is_some() {
            shader!("audio_stride", 4, 5);
            shader!("audio_flatten", 2, 4);
        }
        Ok(())
    }

    pub(in crate::model) fn bytes(&self) -> usize {
        self.vectors
            .iter()
            .map(|v| size_of_val(*v).max(16))
            .sum::<usize>()
            + self
                .matrices
                .iter()
                .map(|w| planned_weight_bytes(w).max(16))
                .sum::<usize>()
    }

    pub(in crate::model) fn upload(
        mut self,
        dev: &VulkanDevice,
        arena: &mut DeviceArena,
        staging: &ModelTransfers,
        cmd: &mut CommandRecorder,
    ) -> Result<Media> {
        for w in self.matrices {
            self.media
                .matrices
                .push(upload_weight(dev, arena, staging, cmd, w)?);
        }
        for v in self.vectors {
            self.media
                .vectors
                .push(upload_f32_slice(dev, arena, staging, cmd, v)?);
        }
        Ok(self.media)
    }

    fn vec(&mut self, values: &'a [f32]) -> Vector {
        let index = self.vectors.len();
        self.vectors.push(values);
        Vector(index)
    }

    fn norm(&mut self, w: &'a LoadedVec, b: Option<&'a LoadedVec>) -> Norm {
        Norm {
            weight: self.vec(&w.values),
            bias: b.map(|v| self.vec(&v.values)),
        }
    }

    fn linear(&mut self, w: &'a Weight, b: Option<&'a LoadedVec>) -> Linear {
        let weight = self.matrices.len();
        self.matrices.push(w);
        Linear {
            weight,
            bias: b.map(|v| self.vec(&v.values)),
        }
    }

    fn layer(
        &mut self,
        norm: &'a LoadedVec,
        attn: Option<([&'a Weight; 4], [&'a LoadedVec; 2])>,
        conv: Option<(&'a Weight, &'a [f32], &'a Weight)>,
        ffn_norm: &'a LoadedVec,
        ffn: [&'a Weight; 3],
    ) -> Result<Layer> {
        let mixer = match (attn, conv) {
            (Some(([q, k, v, o], norms)), None) => Mixer::Gqa {
                qkv: [q, k, v].map(|w| self.linear(w, None)),
                norms: norms.map(|n| self.vec(&n.values)),
                output: self.linear(o, None),
            },
            (None, Some((input, taps, output))) => Mixer::Conv {
                input: self.linear(input, None),
                kernel: self.vec(taps),
                output: self.linear(output, None),
            },
            _ => return Err(shape("expected one mixer per LFM encoder layer")),
        };
        Ok(Layer {
            norm: self.vec(&norm.values),
            mixer,
            ffn_norm: self.vec(&ffn_norm.values),
            ffn: ffn.map(|w| self.linear(w, None)),
        })
    }

    fn vision(&mut self, tower: &'a VisionTower) -> Result<Vision> {
        let cfg = tower.config();
        if cfg.head_dim > 128
            || cfg.head_dim == 0
            || !cfg.head_dim.is_multiple_of(4)
            || cfg.num_kv_heads == 0
            || !cfg.num_heads.is_multiple_of(cfg.num_kv_heads)
            || cfg.num_heads * cfg.head_dim != cfg.hidden_size
            || cfg.downsample_factor == 0
            || cfg.downsample_factor != cfg.preprocess.merge_size
        {
            return Err(VulkanError::Unsupported("vision requires integral GQA, aligned axial heads <=128 and matching merge factors".into()));
        }
        let (patch, body, p) = match tower.inner() {
            VisionTowerInner::Lfm3Vl(v) => {
                let mut layers = Vec::new();
                for l in &v.layers {
                    if l.conv.is_some() && cfg.conv_kernel_size.is_multiple_of(2) {
                        return Err(shape("vision convolution needs an odd kernel"));
                    }
                    layers.push(
                        self.layer(
                            &l.operator_norm,
                            l.attention
                                .as_ref()
                                .map(|a| ([&a.q, &a.k, &a.v, &a.o], [&a.q_norm, &a.k_norm])),
                            l.conv
                                .as_ref()
                                .map(|c| (&c.in_proj, c.kernel.data.as_slice(), &c.out_proj)),
                            &l.ffn_norm,
                            [&l.w1, &l.w2, &l.w3],
                        )?,
                    );
                }
                (
                    self.linear(&v.patchifier, None),
                    VisionBody::Lfm {
                        norm: self.vec(&v.embedding_norm.values),
                        layers,
                    },
                    &v.projector,
                )
            }
            VisionTowerInner::Qwen35(v) => {
                let side = cfg.num_position_embeddings.isqrt();
                if side == 0
                    || side * side != cfg.num_position_embeddings
                    || cfg.num_heads != cfg.num_kv_heads
                {
                    return Err(shape(
                        "Qwen vision needs a square position table and equal Q/KV head counts",
                    ));
                }
                let blocks = v
                    .blocks
                    .iter()
                    .map(|b| VitBlock {
                        norm1: self.norm(&b.norm1_w, Some(&b.norm1_b)),
                        qkv: self.linear(&b.qkv, Some(&b.qkv_b)),
                        output: self.linear(&b.proj, Some(&b.proj_b)),
                        norm2: self.norm(&b.norm2_w, Some(&b.norm2_b)),
                        fc1: self.linear(&b.mlp_fc1, Some(&b.mlp_fc1_b)),
                        fc2: self.linear(&b.mlp_fc2, Some(&b.mlp_fc2_b)),
                    })
                    .collect();
                (
                    self.linear(&v.patch_embed, Some(&v.patch_embed_bias)),
                    VisionBody::Qwen {
                        positions: self.vec(&v.pos_embed.values),
                        blocks,
                    },
                    &v.merger,
                )
            }
        };
        for (bias, width) in [
            (&p.norm_b, cfg.hidden_size),
            (&p.linear1_bias, cfg.projector_hidden_size),
            (&p.linear2_bias, cfg.text_hidden_size),
        ] {
            if bias.as_ref().is_some_and(|v| v.values.len() != width) {
                return Err(shape("vision projector bias width mismatch"));
            }
        }
        Ok(Vision {
            cfg: cfg.clone(),
            inv_freq: tower.inv_freq().to_vec(),
            patch,
            body,
            projector: Projector {
                norm: self.norm(&p.norm_w, p.norm_b.as_ref()),
                first: self.linear(&p.linear1, p.linear1_bias.as_ref()),
                second: self.linear(&p.linear2, p.linear2_bias.as_ref()),
            },
        })
    }

    fn audio(&mut self, tower: &'a AudioTower) -> Result<Audio> {
        let cfg = tower.config();
        if cfg.head_dim == 0
            || cfg.head_dim > 128
            || !cfg.head_dim.is_multiple_of(2)
            || cfg.num_kv_heads == 0
            || !cfg.num_heads.is_multiple_of(cfg.num_kv_heads)
            || !cfg.num_mel_bins.is_multiple_of(8)
            || cfg.feature_extractor.encoder_stride != 8
            || cfg.sliding_window == 0
        {
            return Err(VulkanError::Unsupported("audio requires stride 8, integral GQA, even heads <=128 and a positive causal window".into()));
        }
        let mut layers = Vec::new();
        for l in tower.layers() {
            if l.short_conv.is_some() && cfg.conv_kernel_size == 0 {
                return Err(shape("empty audio short-convolution kernel"));
            }
            layers.push(
                self.layer(
                    &l.operator_norm,
                    l.attention
                        .as_ref()
                        .map(|a| ([&a.q, &a.k, &a.v, &a.o], [&a.q_norm, &a.k_norm])),
                    l.short_conv
                        .as_ref()
                        .map(|c| (&c.in_proj, c.kernel.data.as_slice(), &c.out_proj)),
                    &l.ffn_norm,
                    [&l.w1, &l.w2, &l.w3],
                )?,
            );
        }
        let d = tower.downsampler();
        let p = tower.projector();
        Ok(Audio {
            cfg: cfg.clone(),
            inv_freq: tower.inv_freq().iter().map(|&v| v as f32).collect(),
            conv: [&d.conv_in, &d.conv_mid, &d.conv_end]
                .map(|c| (self.vec(&c.weight), self.vec(&c.bias))),
            pointwise: [
                self.linear(&d.lin_mid, Some(&d.lin_mid_bias)),
                self.linear(&d.lin_end, Some(&d.lin_end_bias)),
            ],
            lin_out: self.linear(&d.lin_out, Some(&d.lin_out_bias)),
            layers,
            norm: self.vec(tower.embedding_norm()),
            projector: Projector {
                norm: self.norm(&p.norm_w, Some(&p.norm_b)),
                first: self.linear(&p.linear1, Some(&p.linear1_bias)),
                second: self.linear(&p.linear2, Some(&p.linear2_bias)),
            },
        })
    }
}
