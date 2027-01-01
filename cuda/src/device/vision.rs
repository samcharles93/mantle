use mantle_engine::multimodal::{ExpandedPrompt, MediaInput, expand_with_towers};
use mantle_engine::vision::{Projector, VisionConfig, VisionTower, VisionTowerInner};

use super::prefill::{Gemm, GemmScratch};
use super::*;
use crate::{
    GemmShape, add_bias_rows, add_vectors_n, convert_bf16_to_f32_n, gelu_exact_bias,
    gelu_tanh_bias, layer_norm_rows, rmsnorm_rows, silu_mul_n, vision_add_pos_embed_bilinear,
    vision_attn_segments, vision_conv2d_gated, vision_rope, vision_split_qkv_bias,
};

pub(super) struct ProjectorWeights<M, V> {
    pub(super) norm: (V, Option<V>),
    pub(super) linear1: (M, Option<V>),
    pub(super) linear2: (M, Option<V>),
}

pub(super) struct VisionWeights<M, V> {
    patchifier: M,
    embedding_norm: V,
    layers: Vec<VisionLayerWeights<M, V>>,
    projector: ProjectorWeights<M, V>,
}

pub(super) struct VisionLayerWeights<M, V> {
    operator_norm: V,
    operator: VisionOperator<M, V>,
    ffn_norm: V,
    w1: M,
    w2: M,
    w3: M,
}

pub(super) enum VisionOperator<M, V> {
    Attention {
        q: M,
        k: M,
        v: M,
        o: M,
        q_norm: V,
        k_norm: V,
    },
    Conv {
        in_proj: M,
        out_proj: M,
        kernel: V,
    },
}

pub(super) struct Qwen35BlockDevice<M, V> {
    pub(super) norm1: (V, V),
    pub(super) qkv: (M, V),
    pub(super) proj: (M, V),
    pub(super) norm2: (V, V),
    pub(super) fc1: (M, V),
    pub(super) fc2: (M, V),
}

pub(super) struct Qwen35WeightsDevice<M, V> {
    pub(super) patch_embed: (M, V),
    pub(super) pos_embed: V,
    pub(super) blocks: Vec<Qwen35BlockDevice<M, V>>,
    pub(super) merger: ProjectorWeights<M, V>,
}

pub(super) enum DeviceVisionBody<M, V> {
    Lfm3Vl(VisionWeights<M, V>),
    Qwen35(Qwen35WeightsDevice<M, V>),
}

fn map_projector_weights<M, V>(
    p: &Projector,
    matrix: &mut impl FnMut(&Weight) -> Result<M, DeviceError>,
    vector: &mut impl FnMut(&[f32]) -> Result<V, DeviceError>,
) -> Result<ProjectorWeights<M, V>, DeviceError> {
    Ok(ProjectorWeights {
        norm: (
            vector(&p.norm_w.values)?,
            p.norm_b.as_ref().map(|b| vector(&b.values)).transpose()?,
        ),
        linear1: (
            matrix(&p.linear1)?,
            p.linear1_bias
                .as_ref()
                .map(|b| vector(&b.values))
                .transpose()?,
        ),
        linear2: (
            matrix(&p.linear2)?,
            p.linear2_bias
                .as_ref()
                .map(|b| vector(&b.values))
                .transpose()?,
        ),
    })
}

fn map_vision_weights<M, V>(
    tower: &VisionTower,
    mut matrix: impl FnMut(&Weight) -> Result<M, DeviceError>,
    mut vector: impl FnMut(&[f32]) -> Result<V, DeviceError>,
) -> Result<DeviceVisionBody<M, V>, DeviceError> {
    match tower.inner() {
        VisionTowerInner::Lfm3Vl(lfm3) => {
            let mut layers = Vec::with_capacity(lfm3.layers.len());
            for layer in &lfm3.layers {
                let operator = match (&layer.attention, &layer.conv) {
                    (Some(a), None) => VisionOperator::Attention {
                        q: matrix(&a.q)?,
                        k: matrix(&a.k)?,
                        v: matrix(&a.v)?,
                        o: matrix(&a.o)?,
                        q_norm: vector(&a.q_norm.values)?,
                        k_norm: vector(&a.k_norm.values)?,
                    },
                    (None, Some(c)) => VisionOperator::Conv {
                        in_proj: matrix(&c.in_proj)?,
                        out_proj: matrix(&c.out_proj)?,
                        kernel: vector(&c.kernel.data)?,
                    },
                    _ => return Err(shape("vision", "expected exactly one operator per layer")),
                };
                layers.push(VisionLayerWeights {
                    operator_norm: vector(&layer.operator_norm.values)?,
                    operator,
                    ffn_norm: vector(&layer.ffn_norm.values)?,
                    w1: matrix(&layer.w1)?,
                    w2: matrix(&layer.w2)?,
                    w3: matrix(&layer.w3)?,
                });
            }
            Ok(DeviceVisionBody::Lfm3Vl(VisionWeights {
                patchifier: matrix(&lfm3.patchifier)?,
                embedding_norm: vector(&lfm3.embedding_norm.values)?,
                layers,
                projector: map_projector_weights(&lfm3.projector, &mut matrix, &mut vector)?,
            }))
        }
        VisionTowerInner::Qwen35(qwen) => {
            let mut blocks = Vec::with_capacity(qwen.blocks.len());
            for block in &qwen.blocks {
                blocks.push(Qwen35BlockDevice {
                    norm1: (
                        vector(&block.norm1_w.values)?,
                        vector(&block.norm1_b.values)?,
                    ),
                    qkv: (matrix(&block.qkv)?, vector(&block.qkv_b.values)?),
                    proj: (matrix(&block.proj)?, vector(&block.proj_b.values)?),
                    norm2: (
                        vector(&block.norm2_w.values)?,
                        vector(&block.norm2_b.values)?,
                    ),
                    fc1: (matrix(&block.mlp_fc1)?, vector(&block.mlp_fc1_b.values)?),
                    fc2: (matrix(&block.mlp_fc2)?, vector(&block.mlp_fc2_b.values)?),
                });
            }
            Ok(DeviceVisionBody::Qwen35(Qwen35WeightsDevice {
                patch_embed: (
                    matrix(&qwen.patch_embed)?,
                    vector(&qwen.patch_embed_bias.values)?,
                ),
                pos_embed: vector(&qwen.pos_embed.values)?,
                blocks,
                merger: map_projector_weights(&qwen.merger, &mut matrix, &mut vector)?,
            }))
        }
        VisionTowerInner::MiniCpmo(_) => Err(unsupported(
            "MiniCPM-o vision tower is CPU-only in this build",
        )),
    }
}

pub(super) fn account(
    tower: &VisionTower,
    seen: &mut WeightSeen,
    total: &mut usize,
) -> Result<(), DeviceError> {
    let mut aux = 0usize;
    map_vision_weights(
        tower,
        |w| account_weight(w, seen, total),
        |v| {
            aux = aux
                .checked_add(std::mem::size_of_val(v))
                .ok_or_else(|| shape("vision", "vector bytes overflow"))?;
            Ok(())
        },
    )?;
    *total = total
        .checked_add(aux)
        .ok_or_else(|| shape("vision", "weight bytes overflow"))?;
    Ok(())
}

pub(super) enum DeviceVision {
    Gpu(Box<DeviceVisionTower>),
    Host(Box<VisionTower>),
}

impl DeviceVision {
    pub(super) fn config(&self) -> &VisionConfig {
        match self {
            Self::Gpu(tower) => tower.config(),
            Self::Host(tower) => tower.config(),
        }
    }

    pub(super) fn aux_bytes(&self) -> usize {
        match self {
            Self::Gpu(tower) => tower.aux_bytes,
            Self::Host(_) => 0,
        }
    }

    pub(super) fn aux_count(&self) -> usize {
        match self {
            Self::Gpu(tower) => tower.aux_count,
            Self::Host(_) => 0,
        }
    }

    pub(super) fn is_gpu(&self) -> bool {
        matches!(self, Self::Gpu(_))
    }

    pub(super) fn encode(
        &self,
        gemm: &Gemm<'_>,
        pixel_values: &[f32],
        grids: &[[usize; 3]],
    ) -> Result<Vec<Vec<Vec<f32>>>, String> {
        match self {
            Self::Gpu(tower) => tower
                .encode(gemm, pixel_values, grids)
                .map_err(|err| err.to_string()),
            Self::Host(tower) => tower
                .encode(pixel_values, grids)
                .map_err(|err| err.to_string()),
        }
    }
}

struct AxialBuffers {
    cos: DeviceBuffer,
    sin: DeviceBuffer,
    seg_start: DeviceBuffer,
    seg_len: DeviceBuffer,
    frame_h: DeviceBuffer,
    frame_w: DeviceBuffer,
    n_frames: usize,
    max_frame_tokens: usize,
}

fn upload_axial_buffers(
    cuda: &Cuda,
    inv_freq: &[f64],
    head_dim: usize,
    merge: usize,
    patches: usize,
    grids: &[[usize; 3]],
) -> Result<AxialBuffers, DeviceError> {
    let mut cos_host = vec![0.0f32; patches * head_dim];
    let mut sin_host = vec![0.0f32; patches * head_dim];
    let frames = VisionTower::build_axial_tables(
        inv_freq,
        head_dim,
        merge,
        &mut cos_host,
        &mut sin_host,
        grids,
    );
    let n_frames = frames.len();
    let max_frame_tokens = frames.iter().map(|f| f.end - f.start).max().unwrap_or(0);
    let cos = cuda.alloc_from(&cos_host)?;
    let sin = cuda.alloc_from(&sin_host)?;

    let to_i32 = |v: usize, label: &str| {
        i32::try_from(v).map_err(|_| shape("vision", format!("{label} overflows i32")))
    };
    let mut seg_start_host = Vec::with_capacity(n_frames);
    let mut seg_len_host = Vec::with_capacity(n_frames);
    let mut frame_h_host = Vec::with_capacity(n_frames);
    let mut frame_w_host = Vec::with_capacity(n_frames);
    for frame in &frames {
        seg_start_host.push(to_i32(frame.start, "frame start")?);
        seg_len_host.push(to_i32(frame.end - frame.start, "frame len")?);
        frame_h_host.push(to_i32(frame.height, "frame height")?);
        frame_w_host.push(to_i32(frame.width, "frame width")?);
    }
    let seg_start = cuda.alloc_i32(n_frames)?;
    seg_start.upload_i32(cuda, &seg_start_host)?;
    let seg_len = cuda.alloc_i32(n_frames)?;
    seg_len.upload_i32(cuda, &seg_len_host)?;
    let frame_h = cuda.alloc_i32(n_frames)?;
    frame_h.upload_i32(cuda, &frame_h_host)?;
    let frame_w = cuda.alloc_i32(n_frames)?;
    frame_w.upload_i32(cuda, &frame_w_host)?;

    Ok(AxialBuffers {
        cos,
        sin,
        seg_start,
        seg_len,
        frame_h,
        frame_w,
        n_frames,
        max_frame_tokens,
    })
}

fn alloc_gemm_scratch(
    cuda: &Cuda,
    patches: usize,
    widest: usize,
) -> Result<GemmScratch, DeviceError> {
    let blocks = audio::extent("vision", patches, widest.div_ceil(32))?;
    let staging = audio::extent("vision", patches, widest)?;
    Ok(GemmScratch {
        bf16: vec![cuda.alloc_bf16(staging)?],
        xq: cuda.alloc_i8(blocks * 32)?,
        xsc: cuda.alloc_f32(blocks)?,
        xq2: cuda.alloc_i8(blocks * 32)?,
        xsc2: cuda.alloc_f32(blocks)?,
        reuse: Default::default(),
    })
}

struct VisionGemm<'a, 'b> {
    gemm: &'a Gemm<'b>,
    scratch: GemmScratch,
    // Reused temporary F32 staging for DenseBf16 weights so ViT layers keep
    // full F32 activations without doubling persistent weight VRAM.
    f32_weight: Option<DeviceBuffer>,
}

impl<'a, 'b> VisionGemm<'a, 'b> {
    fn new(
        gemm: &'a Gemm<'b>,
        patches: usize,
        widest: usize,
        max_bf16_weight_elems: usize,
    ) -> Result<Self, DeviceError> {
        let f32_weight = if max_bf16_weight_elems > 0 {
            Some(gemm.cuda.alloc_f32(max_bf16_weight_elems)?)
        } else {
            None
        };
        Ok(Self {
            gemm,
            scratch: alloc_gemm_scratch(gemm.cuda, patches, widest)?,
            f32_weight,
        })
    }

    fn project(
        &mut self,
        op: Op,
        weight: &Resident,
        x: &DeviceBuffer,
        out: &mut DeviceBuffer,
        n: usize,
    ) -> Result<(), DeviceError> {
        if weight.layout == ResidentLayout::DenseBf16 {
            self.scratch.reuse = Default::default();
            let elems = weight
                .rows
                .checked_mul(weight.stride)
                .ok_or_else(|| shape(&weight.name, "weight rows * stride overflow"))?;
            let f32_buf = self.f32_weight.as_mut().ok_or_else(|| {
                shape(
                    &weight.name,
                    "missing F32 staging buffer for DenseBf16 vision weight",
                )
            })?;
            convert_bf16_to_f32_n(self.gemm.cuda, f32_buf, &weight.buffers.primary, elems)?;
            let gemm_shape = GemmShape {
                rows: weight.rows,
                n,
                cols: weight.cols,
                stride: weight.stride,
            };
            self.gemm.blas.gemm_f32(out, f32_buf, x, gemm_shape)?;
            return Ok(());
        }
        self.gemm.project(op, &mut self.scratch, weight, x, out, n)
    }

    fn project_again(
        &mut self,
        op: Op,
        weight: &Resident,
        x: &DeviceBuffer,
        out: &mut DeviceBuffer,
        n: usize,
    ) -> Result<(), DeviceError> {
        if weight.layout == ResidentLayout::DenseBf16 {
            return self.project(op, weight, x, out, n);
        }
        self.gemm
            .project_again(op, &mut self.scratch, weight, x, out, n)
    }
}

#[allow(clippy::too_many_arguments)]
fn run_projector_and_download(
    vg: &mut VisionGemm<'_, '_>,
    cfg: &VisionConfig,
    projector: &ProjectorWeights<Resident, DeviceBuffer>,
    x: &DeviceBuffer,
    normed: &mut DeviceBuffer,
    a: &mut DeviceBuffer,
    b: &mut DeviceBuffer,
    patches: usize,
    merged: usize,
    grids: &[[usize; 3]],
) -> Result<Vec<Vec<Vec<f32>>>, DeviceError> {
    let cuda = vg.gemm.cuda;
    let h = cfg.hidden_size;
    let out_dim = cfg.text_hidden_size;
    let text = audio::extent("vision", merged, out_dim)?;
    layer_norm_rows(
        cuda,
        normed,
        x,
        &projector.norm.0,
        projector.norm.1.as_ref(),
        cfg.projector_layer_norm_eps,
        patches,
        h,
    )?;
    vg.project(Op::Embed, &projector.linear1.0, normed, a, merged)?;
    gelu_exact_bias(
        cuda,
        a,
        projector.linear1.1.as_ref(),
        merged,
        cfg.projector_hidden_size,
    )?;
    vg.project(Op::Embed, &projector.linear2.0, a, b, merged)?;
    if let Some(bias) = &projector.linear2.1 {
        add_bias_rows(cuda, b, bias, merged, out_dim)?;
    }

    let mut result = vec![0.0f32; text];
    b.download_f32_prefix(cuda, &mut result)?;
    let mut images = Vec::with_capacity(grids.len());
    let mut first = 0usize;
    for grid in grids {
        let count = cfg.tokens_per_image(*grid);
        images.push(
            (first..first + count)
                .map(|index| result[index * out_dim..(index + 1) * out_dim].to_vec())
                .collect(),
        );
        first += count;
    }
    Ok(images)
}

pub(super) struct DeviceVisionTower {
    cfg: VisionConfig,
    pub(super) weights: DeviceVisionBody<Resident, DeviceBuffer>,
    inv_freq: Vec<f64>,
    max_bf16_weight_elems: usize,
    pub(super) aux_bytes: usize,
    pub(super) aux_count: usize,
}

impl DeviceVisionTower {
    pub(super) fn config(&self) -> &VisionConfig {
        &self.cfg
    }

    pub(super) fn upload(
        cuda: &Cuda,
        tower: &VisionTower,
        cache: &mut WeightCache,
    ) -> Result<Self, DeviceError> {
        super::validate_vision(tower)?;
        let mut aux_bytes = 0usize;
        let mut aux_count = 0usize;
        let mut max_bf16_weight_elems = 0usize;
        let weights = map_vision_weights(
            tower,
            |w| {
                let resident = upload_weight(cuda, w, cache)?;
                if resident.layout == ResidentLayout::DenseBf16 {
                    let elems = resident
                        .rows
                        .checked_mul(resident.stride)
                        .ok_or_else(|| shape("vision", "BF16 weight element count overflow"))?;
                    max_bf16_weight_elems = max_bf16_weight_elems.max(elems);
                }
                Ok(resident)
            },
            |v| {
                let buffer = cuda.alloc_from(v)?;
                aux_bytes += buffer.byte_len();
                aux_count += 1;
                Ok(buffer)
            },
        )?;
        Ok(Self {
            cfg: tower.config().clone(),
            weights,
            inv_freq: tower.inv_freq().to_vec(),
            max_bf16_weight_elems,
            aux_bytes,
            aux_count,
        })
    }

    pub(super) fn encode(
        &self,
        gemm: &Gemm<'_>,
        pixel_values: &[f32],
        grids: &[[usize; 3]],
    ) -> Result<Vec<Vec<Vec<f32>>>, DeviceError> {
        let cfg = &self.cfg;
        let patch_dim = cfg.patch_dim();
        if patch_dim == 0 || !pixel_values.len().is_multiple_of(patch_dim) {
            return Err(shape(
                "vision",
                format!(
                    "pixel payload size {} is not a multiple of patch dim {patch_dim}",
                    pixel_values.len()
                ),
            ));
        }
        let patches = pixel_values.len() / patch_dim;
        let covered: usize = grids.iter().map(|grid| grid[0] * grid[1] * grid[2]).sum();
        if covered != patches {
            return Err(shape(
                "vision",
                format!("grids cover {covered} patches, payload has {patches}"),
            ));
        }
        let merge = cfg.preprocess.merge_size.max(1);
        for grid in grids {
            if !grid[1].is_multiple_of(merge) || !grid[2].is_multiple_of(merge) {
                return Err(shape(
                    "vision",
                    format!(
                        "patch grid {}x{} is not a whole number of {merge}x{merge} merge blocks",
                        grid[1], grid[2]
                    ),
                ));
            }
        }
        let tokens: usize = grids.iter().map(|grid| cfg.tokens_per_image(*grid)).sum();
        let group = cfg.downsample_factor * cfg.downsample_factor;
        if tokens * group != patches {
            return Err(shape(
                "vision",
                format!("{patches} patches group into {tokens} projected rows of {group} patches"),
            ));
        }
        if patches == 0 {
            return Ok(vec![Vec::new(); grids.len()]);
        }
        let merged = patches / group;
        match &self.weights {
            DeviceVisionBody::Lfm3Vl(w) => {
                self.encode_lfm3(gemm, w, pixel_values, grids, patches, group, merge, merged)
            }
            DeviceVisionBody::Qwen35(w) => {
                self.encode_qwen35(gemm, w, pixel_values, grids, patches, group, merge, merged)
            }
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn encode_lfm3(
        &self,
        gemm: &Gemm<'_>,
        w: &VisionWeights<Resident, DeviceBuffer>,
        pixel_values: &[f32],
        grids: &[[usize; 3]],
        patches: usize,
        group: usize,
        merge: usize,
        merged: usize,
    ) -> Result<Vec<Vec<Vec<f32>>>, DeviceError> {
        let cfg = &self.cfg;
        let cuda = gemm.cuda;
        let h = cfg.hidden_size;
        let d = cfg.head_dim;
        let patch_dim = cfg.patch_dim();
        let q_width = audio::extent("vision", cfg.num_heads, d)?;
        let kv_width = audio::extent("vision", cfg.num_kv_heads, d)?;
        let hidden = audio::extent("vision", patches, h)?;
        let ffn = audio::extent("vision", patches, cfg.intermediate_size)?;
        let conv_in = audio::extent("vision", patches, audio::extent("vision", 3, h)?)?;
        let q_len = audio::extent("vision", patches, q_width)?;
        let kv_len = audio::extent("vision", patches, kv_width)?;
        let proj_hidden = audio::extent("vision", merged, cfg.projector_hidden_size)?;
        let text = audio::extent("vision", merged, cfg.text_hidden_size)?;
        let widest = patch_dim
            .max(h)
            .max(3 * h)
            .max(cfg.intermediate_size)
            .max(q_width)
            .max(h * group)
            .max(cfg.projector_hidden_size)
            .max(cfg.text_hidden_size);
        let mut vg = VisionGemm::new(gemm, patches, widest, self.max_bf16_weight_elems)?;

        let pixels_dev = cuda.alloc_from(pixel_values)?;
        let mut x = cuda.alloc_f32(hidden)?;
        let mut normed = cuda.alloc_f32(hidden)?;
        let mut projected = cuda.alloc_f32(hidden)?;
        let mut a = cuda.alloc_f32(ffn.max(q_len).max(conv_in).max(proj_hidden).max(hidden))?;
        let mut b = cuda.alloc_f32(ffn.max(kv_len).max(hidden).max(text))?;
        let mut c = cuda.alloc_f32(ffn.max(kv_len))?;
        let mut query = cuda.alloc_f32(q_len)?;
        let mut key = cuda.alloc_f32(kv_len)?;
        let mut attended = cuda.alloc_f32(q_len)?;

        vg.project(Op::Embed, &w.patchifier, &pixels_dev, &mut a, patches)?;
        rmsnorm_rows(
            cuda,
            &mut x,
            &a,
            &w.embedding_norm,
            cfg.norm_eps,
            h,
            patches,
        )?;

        let axial = upload_axial_buffers(cuda, &self.inv_freq, d, merge, patches, grids)?;

        for layer in &w.layers {
            rmsnorm_rows(
                cuda,
                &mut normed,
                &x,
                &layer.operator_norm,
                cfg.norm_eps,
                h,
                patches,
            )?;
            match &layer.operator {
                VisionOperator::Attention {
                    q,
                    k,
                    v,
                    o,
                    q_norm,
                    k_norm,
                } => {
                    vg.project(Op::QkvProj, q, &normed, &mut a, patches)?;
                    vg.project_again(Op::QkvProj, k, &normed, &mut b, patches)?;
                    vg.project_again(Op::QkvProj, v, &normed, &mut c, patches)?;
                    rmsnorm_rows(
                        cuda,
                        &mut query,
                        &a,
                        q_norm,
                        cfg.norm_eps,
                        d,
                        patches * cfg.num_heads,
                    )?;
                    rmsnorm_rows(
                        cuda,
                        &mut key,
                        &b,
                        k_norm,
                        cfg.norm_eps,
                        d,
                        patches * cfg.num_kv_heads,
                    )?;
                    vision_rope(
                        cuda,
                        &mut query,
                        &axial.cos,
                        &axial.sin,
                        patches,
                        cfg.num_heads,
                        d,
                    )?;
                    vision_rope(
                        cuda,
                        &mut key,
                        &axial.cos,
                        &axial.sin,
                        patches,
                        cfg.num_kv_heads,
                        d,
                    )?;
                    vision_attn_segments(
                        cuda,
                        &query,
                        &key,
                        &c,
                        &mut attended,
                        &axial.seg_start,
                        &axial.seg_len,
                        axial.n_frames,
                        patches,
                        cfg.num_heads,
                        cfg.num_kv_heads,
                        d,
                        1.0 / (d as f32).sqrt(),
                    )?;
                    vg.project(Op::OProj, o, &attended, &mut projected, patches)?;
                }
                VisionOperator::Conv {
                    in_proj,
                    out_proj,
                    kernel,
                } => {
                    vg.project(Op::RecurrentProj, in_proj, &normed, &mut a, patches)?;
                    vision_conv2d_gated(
                        cuda,
                        &a,
                        kernel,
                        &mut b,
                        &axial.seg_start,
                        &axial.frame_h,
                        &axial.frame_w,
                        axial.n_frames,
                        patches,
                        axial.max_frame_tokens,
                        h,
                        cfg.conv_kernel_size,
                        merge,
                    )?;
                    vg.project(Op::RecurrentProj, out_proj, &b, &mut projected, patches)?;
                }
            }
            add_vectors_n(cuda, &mut x, &projected, hidden)?;
            rmsnorm_rows(
                cuda,
                &mut normed,
                &x,
                &layer.ffn_norm,
                cfg.norm_eps,
                h,
                patches,
            )?;
            vg.project(Op::GateUp, &layer.w1, &normed, &mut a, patches)?;
            vg.project_again(Op::GateUp, &layer.w3, &normed, &mut b, patches)?;
            silu_mul_n(cuda, &mut c, &a, &b, ffn)?;
            vg.project(Op::Down, &layer.w2, &c, &mut projected, patches)?;
            add_vectors_n(cuda, &mut x, &projected, hidden)?;
        }

        run_projector_and_download(
            &mut vg,
            cfg,
            &w.projector,
            &x,
            &mut normed,
            &mut a,
            &mut b,
            patches,
            merged,
            grids,
        )
    }

    #[allow(clippy::too_many_arguments)]
    fn encode_qwen35(
        &self,
        gemm: &Gemm<'_>,
        w: &Qwen35WeightsDevice<Resident, DeviceBuffer>,
        pixel_values: &[f32],
        grids: &[[usize; 3]],
        patches: usize,
        group: usize,
        merge: usize,
        merged: usize,
    ) -> Result<Vec<Vec<Vec<f32>>>, DeviceError> {
        let cfg = &self.cfg;
        let cuda = gemm.cuda;
        let h = cfg.hidden_size;
        let d = cfg.head_dim;
        let patch_dim = cfg.patch_dim();
        let num_pos = cfg.num_position_embeddings;
        let side = super::validate::perfect_square_side(num_pos).ok_or_else(|| {
            shape(
                "vision",
                format!("num_position_embeddings {num_pos} is not a perfect square"),
            )
        })?;
        let hidden = audio::extent("vision", patches, h)?;
        let qkv_elems = audio::extent("vision", patches, audio::extent("vision", 3, h)?)?;
        let ffn = audio::extent("vision", patches, cfg.intermediate_size)?;
        let proj_hidden = audio::extent("vision", merged, cfg.projector_hidden_size)?;
        let text = audio::extent("vision", merged, cfg.text_hidden_size)?;
        let widest = patch_dim
            .max(h)
            .max(3 * h)
            .max(cfg.intermediate_size)
            .max(h * group)
            .max(cfg.projector_hidden_size)
            .max(cfg.text_hidden_size);
        let mut vg = VisionGemm::new(gemm, patches, widest, self.max_bf16_weight_elems)?;

        let pixels_dev = cuda.alloc_from(pixel_values)?;
        let mut x = cuda.alloc_f32(hidden)?;
        let mut normed = cuda.alloc_f32(hidden)?;
        let mut qkv = cuda.alloc_f32(qkv_elems.max(ffn).max(proj_hidden))?;
        let mut q = cuda.alloc_f32(hidden)?;
        let mut k = cuda.alloc_f32(hidden)?;
        let mut v = cuda.alloc_f32(hidden)?;
        let mut attended = cuda.alloc_f32(hidden.max(text))?;
        let mut projected = cuda.alloc_f32(hidden)?;

        vg.project(Op::Embed, &w.patch_embed.0, &pixels_dev, &mut x, patches)?;
        add_bias_rows(cuda, &mut x, &w.patch_embed.1, patches, h)?;

        let (tap_indices, tap_weights) =
            mantle_engine::vision::bilinear_pos_embed_taps(grids, side, merge, true)
                .map_err(|msg| shape("vision", msg))?;
        let mut idx_host = Vec::with_capacity(patches * 4);
        let mut w_host = Vec::with_capacity(patches * 4);
        for (indices, weights) in tap_indices.iter().zip(&tap_weights) {
            for &idx in indices {
                idx_host.push(
                    i32::try_from(idx)
                        .map_err(|_| shape("vision", "bilinear tap index overflows i32"))?,
                );
            }
            w_host.extend_from_slice(weights);
        }
        let idx_dev = cuda.alloc_i32(idx_host.len())?;
        idx_dev.upload_i32(cuda, &idx_host)?;
        let w_dev = cuda.alloc_from(&w_host)?;
        vision_add_pos_embed_bilinear(
            cuda,
            &mut x,
            &w.pos_embed,
            &idx_dev,
            &w_dev,
            patches,
            h,
            num_pos,
        )?;

        let axial = upload_axial_buffers(cuda, &self.inv_freq, d, merge, patches, grids)?;
        let scale = 1.0 / (d as f32).sqrt();

        for block in &w.blocks {
            layer_norm_rows(
                cuda,
                &mut normed,
                &x,
                &block.norm1.0,
                Some(&block.norm1.1),
                cfg.norm_eps,
                patches,
                h,
            )?;
            vg.project(Op::QkvProj, &block.qkv.0, &normed, &mut qkv, patches)?;
            vision_split_qkv_bias(
                cuda,
                &qkv,
                Some(&block.qkv.1),
                &mut q,
                &mut k,
                &mut v,
                patches,
                h,
            )?;
            // Qwen3.5 applies axial 2D RoPE with no Q/K norm.
            vision_rope(
                cuda,
                &mut q,
                &axial.cos,
                &axial.sin,
                patches,
                cfg.num_heads,
                d,
            )?;
            vision_rope(
                cuda,
                &mut k,
                &axial.cos,
                &axial.sin,
                patches,
                cfg.num_heads,
                d,
            )?;
            vision_attn_segments(
                cuda,
                &q,
                &k,
                &v,
                &mut attended,
                &axial.seg_start,
                &axial.seg_len,
                axial.n_frames,
                patches,
                cfg.num_heads,
                cfg.num_heads,
                d,
                scale,
            )?;
            vg.project(Op::OProj, &block.proj.0, &attended, &mut projected, patches)?;
            add_bias_rows(cuda, &mut projected, &block.proj.1, patches, h)?;
            add_vectors_n(cuda, &mut x, &projected, hidden)?;

            layer_norm_rows(
                cuda,
                &mut normed,
                &x,
                &block.norm2.0,
                Some(&block.norm2.1),
                cfg.norm_eps,
                patches,
                h,
            )?;
            vg.project(Op::GateUp, &block.fc1.0, &normed, &mut qkv, patches)?;
            gelu_tanh_bias(
                cuda,
                &mut qkv,
                Some(&block.fc1.1),
                patches,
                cfg.intermediate_size,
            )?;
            vg.project(Op::Down, &block.fc2.0, &qkv, &mut projected, patches)?;
            add_bias_rows(cuda, &mut projected, &block.fc2.1, patches, h)?;
            add_vectors_n(cuda, &mut x, &projected, hidden)?;
        }

        run_projector_and_download(
            &mut vg,
            cfg,
            &w.merger,
            &x,
            &mut normed,
            &mut qkv,
            &mut attended,
            patches,
            merged,
            grids,
        )
    }
}

impl DeviceModel {
    pub fn expand_media_prompt(
        &self,
        media: &MediaInput,
        tokens: &[i32],
        encode_text: &mut dyn FnMut(&str) -> Result<Vec<i32>, String>,
    ) -> Result<ExpandedPrompt, String> {
        let gemm = Gemm::new(&self.cuda, &self.blas, self.mma_terms);
        expand_with_towers(
            self.vision.as_ref().map(DeviceVision::config),
            self.audio.as_ref().map(|a| a.config()),
            media,
            tokens,
            encode_text,
            |pixels, grids| {
                self.vision
                    .as_ref()
                    .expect("configured vision tower")
                    .encode(&gemm, pixels, grids)
            },
            |mels| {
                let audio = self.audio.as_ref().expect("configured audio tower");
                mels.iter()
                    .map(|mel| audio.encode(&gemm, mel).map_err(|err| err.to_string()))
                    .collect()
            },
        )
        .map_err(|err| err.to_string())
    }
}
