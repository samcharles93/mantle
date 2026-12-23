use mantle_engine::multimodal::{ExpandedPrompt, MediaInput, expand_with_towers};
use mantle_engine::vision::{VisionConfig, VisionTower};

use super::prefill::{Gemm, GemmScratch};
use super::*;
use crate::{
    add_bias_rows, add_vectors_n, gelu_exact_bias, layer_norm_rows, rmsnorm_rows, silu_mul_n,
    vision_attn_segments, vision_conv2d_gated, vision_rope,
};

struct VisionWeights<M, V> {
    patchifier: M,
    embedding_norm: V,
    layers: Vec<VisionLayerWeights<M, V>>,
    norm: (V, Option<V>),
    linear1: (M, Option<V>),
    linear2: (M, Option<V>),
}

struct VisionLayerWeights<M, V> {
    operator_norm: V,
    operator: VisionOperator<M, V>,
    ffn_norm: V,
    w1: M,
    w2: M,
    w3: M,
}

enum VisionOperator<M, V> {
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

fn map_vision_weights<M, V>(
    tower: &VisionTower,
    mut matrix: impl FnMut(&Weight) -> Result<M, DeviceError>,
    mut vector: impl FnMut(&[f32]) -> Result<V, DeviceError>,
) -> Result<VisionWeights<M, V>, DeviceError> {
    let Some(lfm3) = tower.as_lfm3() else {
        return Err(unsupported(
            "CUDA vision tower only supports lfm3_vl_vision so far",
        ));
    };
    let p = &lfm3.projector;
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
    Ok(VisionWeights {
        patchifier: matrix(&lfm3.patchifier)?,
        embedding_norm: vector(&lfm3.embedding_norm.values)?,
        layers,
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

pub(super) fn account(
    tower: &VisionTower,
    seen: &mut HashMap<(usize, usize, u8), usize>,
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

pub(super) struct DeviceVisionTower {
    cfg: VisionConfig,
    weights: VisionWeights<Resident, DeviceBuffer>,
    inv_freq: Vec<f64>,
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
        let cfg = tower.config();
        if !cfg.num_heads.is_multiple_of(cfg.num_kv_heads) {
            return Err(unsupported("vision tower requires integral GQA head ratio"));
        }
        if cfg.head_dim > 128 {
            return Err(unsupported(
                "vision tower head_dim exceeds CUDA kernel limit of 128",
            ));
        }
        if cfg.conv_kernel_size == 0 || cfg.conv_kernel_size.is_multiple_of(2) {
            return Err(unsupported(
                "vision tower conv_kernel_size must be positive and odd",
            ));
        }
        let mut aux_bytes = 0usize;
        let mut aux_count = 0usize;
        let weights = map_vision_weights(
            tower,
            |w| upload_weight(cuda, w, cache),
            |v| {
                let buffer = cuda.alloc_from(v)?;
                aux_bytes += buffer.byte_len();
                aux_count += 1;
                Ok(buffer)
            },
        )?;
        Ok(Self {
            cfg: cfg.clone(),
            weights,
            inv_freq: tower.inv_freq().to_vec(),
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
        let h = cfg.hidden_size;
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

        let cuda = gemm.cuda;
        let d = cfg.head_dim;
        let q_width = audio::extent("vision", cfg.num_heads, d)?;
        let kv_width = audio::extent("vision", cfg.num_kv_heads, d)?;
        let hidden = audio::extent("vision", patches, h)?;
        let ffn = audio::extent("vision", patches, cfg.intermediate_size)?;
        let conv_in = audio::extent("vision", patches, audio::extent("vision", 3, h)?)?;
        let q_len = audio::extent("vision", patches, q_width)?;
        let kv_len = audio::extent("vision", patches, kv_width)?;
        let merged = patches / group;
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
        let blocks = audio::extent("vision", patches, widest.div_ceil(32))?;
        let staging = audio::extent("vision", patches, widest)?;
        let mut scratch = GemmScratch {
            bf16: vec![cuda.alloc_bf16(staging)?],
            xq: cuda.alloc_i8(blocks * 32)?,
            xsc: cuda.alloc_f32(blocks)?,
            xq2: cuda.alloc_i8(blocks * 32)?,
            xsc2: cuda.alloc_f32(blocks)?,
            reuse: Default::default(),
        };

        let w = &self.weights;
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

        gemm.project(
            Op::Embed,
            &mut scratch,
            &w.patchifier,
            &pixels_dev,
            &mut a,
            patches,
        )?;
        rmsnorm_rows(
            cuda,
            &mut x,
            &a,
            &w.embedding_norm,
            cfg.norm_eps,
            h,
            patches,
        )?;

        let mut cos_host = vec![0.0f32; patches * d];
        let mut sin_host = vec![0.0f32; patches * d];
        let frames = VisionTower::build_axial_tables(
            &self.inv_freq,
            d,
            merge,
            &mut cos_host,
            &mut sin_host,
            grids,
        );
        let n_frames = frames.len();
        let max_frame_tokens = frames.iter().map(|f| f.end - f.start).max().unwrap_or(0);
        let cos_dev = cuda.alloc_from(&cos_host)?;
        let sin_dev = cuda.alloc_from(&sin_host)?;

        let mut seg_start_host = Vec::with_capacity(n_frames);
        let mut seg_len_host = Vec::with_capacity(n_frames);
        let mut frame_h_host = Vec::with_capacity(n_frames);
        let mut frame_w_host = Vec::with_capacity(n_frames);
        for frame in &frames {
            seg_start_host.push(
                i32::try_from(frame.start)
                    .map_err(|_| shape("vision", "frame start overflows i32"))?,
            );
            seg_len_host.push(
                i32::try_from(frame.end - frame.start)
                    .map_err(|_| shape("vision", "frame len overflows i32"))?,
            );
            frame_h_host.push(
                i32::try_from(frame.height)
                    .map_err(|_| shape("vision", "frame height overflows i32"))?,
            );
            frame_w_host.push(
                i32::try_from(frame.width)
                    .map_err(|_| shape("vision", "frame width overflows i32"))?,
            );
        }
        let seg_start_dev = cuda.alloc_i32(n_frames)?;
        seg_start_dev.upload_i32(cuda, &seg_start_host)?;
        let seg_len_dev = cuda.alloc_i32(n_frames)?;
        seg_len_dev.upload_i32(cuda, &seg_len_host)?;
        let frame_h_dev = cuda.alloc_i32(n_frames)?;
        frame_h_dev.upload_i32(cuda, &frame_h_host)?;
        let frame_w_dev = cuda.alloc_i32(n_frames)?;
        frame_w_dev.upload_i32(cuda, &frame_w_host)?;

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
                    gemm.project(Op::QkvProj, &mut scratch, q, &normed, &mut a, patches)?;
                    gemm.project_again(Op::QkvProj, &mut scratch, k, &normed, &mut b, patches)?;
                    gemm.project_again(Op::QkvProj, &mut scratch, v, &normed, &mut c, patches)?;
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
                        &cos_dev,
                        &sin_dev,
                        patches,
                        cfg.num_heads,
                        d,
                    )?;
                    vision_rope(
                        cuda,
                        &mut key,
                        &cos_dev,
                        &sin_dev,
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
                        &seg_start_dev,
                        &seg_len_dev,
                        n_frames,
                        patches,
                        cfg.num_heads,
                        cfg.num_kv_heads,
                        d,
                        1.0 / (d as f32).sqrt(),
                    )?;
                    gemm.project(
                        Op::OProj,
                        &mut scratch,
                        o,
                        &attended,
                        &mut projected,
                        patches,
                    )?;
                }
                VisionOperator::Conv {
                    in_proj,
                    out_proj,
                    kernel,
                } => {
                    gemm.project(
                        Op::RecurrentProj,
                        &mut scratch,
                        in_proj,
                        &normed,
                        &mut a,
                        patches,
                    )?;
                    vision_conv2d_gated(
                        cuda,
                        &a,
                        kernel,
                        &mut b,
                        &seg_start_dev,
                        &frame_h_dev,
                        &frame_w_dev,
                        n_frames,
                        patches,
                        max_frame_tokens,
                        h,
                        cfg.conv_kernel_size,
                        merge,
                    )?;
                    gemm.project(
                        Op::RecurrentProj,
                        &mut scratch,
                        out_proj,
                        &b,
                        &mut projected,
                        patches,
                    )?;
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
            gemm.project(
                Op::GateUp,
                &mut scratch,
                &layer.w1,
                &normed,
                &mut a,
                patches,
            )?;
            gemm.project_again(
                Op::GateUp,
                &mut scratch,
                &layer.w3,
                &normed,
                &mut b,
                patches,
            )?;
            silu_mul_n(cuda, &mut c, &a, &b, ffn)?;
            gemm.project(
                Op::Down,
                &mut scratch,
                &layer.w2,
                &c,
                &mut projected,
                patches,
            )?;
            add_vectors_n(cuda, &mut x, &projected, hidden)?;
        }

        layer_norm_rows(
            cuda,
            &mut normed,
            &x,
            &w.norm.0,
            w.norm.1.as_ref(),
            cfg.projector_layer_norm_eps,
            patches,
            h,
        )?;
        gemm.project(
            Op::Embed,
            &mut scratch,
            &w.linear1.0,
            &normed,
            &mut a,
            merged,
        )?;
        gelu_exact_bias(
            cuda,
            &mut a,
            w.linear1.1.as_ref(),
            merged,
            cfg.projector_hidden_size,
        )?;
        gemm.project(Op::Embed, &mut scratch, &w.linear2.0, &a, &mut b, merged)?;
        if let Some(bias) = &w.linear2.1 {
            add_bias_rows(cuda, &mut b, bias, merged, cfg.text_hidden_size)?;
        }

        let mut result = vec![0.0f32; text];
        b.download_f32_prefix(cuda, &mut result)?;
        let out_dim = cfg.text_hidden_size;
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
            self.vision.as_ref().map(|v| v.config()),
            self.audio.as_ref().map(|a| a.config()),
            media,
            tokens,
            encode_text,
            |pixels, grids| {
                self.vision
                    .as_ref()
                    .expect("configured vision tower")
                    .encode(&gemm, pixels, grids)
                    .map_err(|err| err.to_string())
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
