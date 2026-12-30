//! CUDA device backend for DSpine2 (`Qwen4DSpine2DraftModel`) zero-KV
//! speculative sidecar drafters.
//!
//! Reads the target model's live QSA KV caches, Gated DeltaNet recurrent states
//! and boundary inputs in place, executes the 5-layer dynamic-conv + QSA/GDN +
//! Token Spine bridge trunk over 7 proposal rows, and runs two-pass
//! `tail_corrector` readout with optional 2-bit `LmHeadScreen` pre-filtering.

use std::collections::HashMap;
use std::rc::Rc;

use mantle_engine::dspine2::DSpine2Weights;
use mantle_engine::model::Mat;
use mantle_engine::runtime::Weight;
use mantle_engine::{DSpine2Config, GdnReaderMode};
use mcf::DType as ModelDType;

use super::graphs::{BoundedGraphs, graphs_env_enabled};
use super::looped::copy_d2d;
use super::prefill::{Gemm, GemmScratch, QuantReuse};
use super::sidecar::{DeviceSidecarDrafter, SidecarCapturedTaps, SidecarTapSpec, SidecarTargetCtx};
use super::{
    Blas, Cuda, DeviceBuffer, DeviceError, DeviceKv, DeviceKvStorage, Resident, ResidentBuffers,
    ResidentLayout, Scratch, TableFormat, WeightCache, branch_scale, capture_graph,
    gather_embedding_row, host_embedding_row, shape, unsupported, upload_values, upload_weight,
};
use crate::profile::Op;
use crate::{
    GatherWeight, LM_HEAD_SCREEN_BATCH_MAX_TOPK, LmHeadScreen, SigmaBlockAttnExtArgs,
    SigmaPrefixKv, add_bias_rows, add_vectors_n, add2, apply_rope_rows_dev, argmax_into_n,
    batch_topk_logits, bridge_alibi_cross_attn, bridge_rms_writeback, bridge_topm_embed,
    copy_strided_rows, dspine_group_rmsnorm_gated, gather_codebook_rows_bf16, gdn_boundary_conv4,
    gdn_inblock_wy_packed_kv, gdn_readonly, grouped_dynamic_conv2, lm_head_gather_dot,
    logit_softcap_n, mul_broadcast, mul_sigmoid_f32, q_scale_unit_offset_in_place,
    quant_decode_quantize_x_batch, rms_concat_pair_weighted_f32, rms_norm_unit_offset_in_place,
    rmsnorm, rmsnorm_rows, scale_f32_in_place, scale_f32_in_place_n, sigma_block_attention_ext,
    silu_f32_in_place_n, silu_mul_n, slot_init_assemble_f32, split_q_gate, weighted_sum_taps6_f32,
};

const BRIDGE_RMS_FLOOR: f32 = 1e-30;
const SCREEN_PASS1_TOPK: usize = LM_HEAD_SCREEN_BATCH_MAX_TOPK;
const DSPINE2_GRAPH_CAP: usize = 8;

#[derive(Clone, Debug, Hash, PartialEq, Eq)]
struct DSpine2QsaGraphKey {
    sparse_len: usize,
    sparse_ptr: usize,
    k_ptr: usize,
    v_ptr: usize,
    k_scales_ptr: usize,
    v_scales_ptr: usize,
    kv_stride: usize,
    ring: bool,
    cache_len: usize,
}

#[derive(Clone, Debug, Hash, PartialEq, Eq)]
struct DSpine2GdnGraphKey {
    rec_state_ptr: usize,
    bnd_ptr: usize,
    bnd_mask: u32,
}

#[derive(Clone, Debug, Hash, PartialEq, Eq)]
struct DSpine2GraphKey {
    n: usize,
    valid: bool,
    has_prefix: bool,
    eff_vocab: usize,
    k_cand: usize,
    head_scale_bits: u32,
    softcap_bits: u32,
    mma_two_terms: bool,
    output_ptr: usize,
    screen_ptr: usize,
    screen_k: usize,
    qsa: Vec<DSpine2QsaGraphKey>,
    gdn: Vec<DSpine2GdnGraphKey>,
}

struct Pass1Plan<'a> {
    n: usize,
    eff_vocab: usize,
    k_cand: usize,
    head_scale: f32,
    screen: Option<&'a LmHeadScreen>,
}

fn res_bytes(r: &Resident) -> usize {
    r.buffers.primary.byte_len()
        + r.buffers.scales.as_ref().map_or(0, |b| b.byte_len())
        + r.buffers.sub_scales.as_ref().map_or(0, |b| b.byte_len())
}

type DecodedDenseMatrix = (usize, usize, ModelDType, Vec<f32>);

fn decode_dense_mat_f32(weight: &Weight) -> Result<Option<DecodedDenseMatrix>, DeviceError> {
    let (Weight::Dense { mat, .. } | Weight::DensePacked { mat, .. }) = weight else {
        return Ok(None);
    };
    if mat.stride != mat.cols {
        return Ok(None);
    }
    let count = mat.rows * mat.cols;
    let raw = mat.raw();
    let vals: Vec<f32> = match mat.dtype {
        ModelDType::F32 => {
            let (chunks, _) = raw.as_chunks::<4>();
            chunks.iter().map(|c| f32::from_le_bytes(*c)).collect()
        }
        ModelDType::BF16 => {
            let (chunks, _) = raw.as_chunks::<2>();
            chunks
                .iter()
                .map(|c| mcf::bf16_to_f32(u16::from_le_bytes(*c)))
                .collect()
        }
        _ => return Ok(None),
    };
    if vals.len() != count {
        return Err(shape(weight.name(), "dense matrix payload length mismatch"));
    }
    Ok(Some((mat.rows, mat.cols, mat.dtype, vals)))
}

fn upload_dense_matrix(
    cuda: &Cuda,
    name: &str,
    rows: usize,
    cols: usize,
    dtype: ModelDType,
    vals: &[f32],
) -> Result<Resident, DeviceError> {
    let mut bytes = Vec::with_capacity(vals.len() * if dtype == ModelDType::BF16 { 2 } else { 4 });
    match dtype {
        ModelDType::BF16 => {
            for &v in vals {
                bytes.extend_from_slice(&mcf::bf16_from_f32(v).to_le_bytes());
            }
        }
        ModelDType::F32 => {
            for &v in vals {
                bytes.extend_from_slice(&v.to_le_bytes());
            }
        }
        _ => {
            return Err(shape(
                name,
                format!("unsupported dense matrix dtype {dtype:?}"),
            ));
        }
    }
    let mat = Mat::from_owned(rows, cols, dtype, bytes).map_err(|e| shape(name, e.to_string()))?;
    let w = Weight::Dense {
        name: name.to_string(),
        mat,
    };
    // Fresh cache per call so freed temporary Vec allocations never alias across layers.
    upload_weight(cuda, &w, &mut HashMap::new())
}

fn embed_token_f32(
    ctx: &SidecarTargetCtx<'_>,
    token: u32,
    host_row: &mut Vec<f32>,
    dst: &mut DeviceBuffer,
) -> Result<(), DeviceError> {
    let embed_mult = branch_scale(ctx.embedding_multiplier);
    let mu_p = ctx.mu_p_scale;
    if let Some(embed_res) = ctx.resident_embedding {
        return gather_embedding_row(ctx.cuda, embed_res, token as usize, dst, embed_mult, mu_p);
    }
    host_embedding_row(ctx.embedding, token, host_row)?;
    if host_row.len() != dst.len() {
        return Err(shape(
            "dspine2.embed",
            format!(
                "embedding row len {} != dst len {}",
                host_row.len(),
                dst.len()
            ),
        ));
    }
    let scale = embed_mult * mu_p;
    if scale != 1.0 {
        for v in &mut *host_row {
            *v *= scale;
        }
    }
    dst.upload_f32_at(ctx.cuda, 0, host_row)?;
    Ok(())
}

#[allow(clippy::too_many_arguments)]
fn copy_qsa_row_to_slot(
    cuda: &Cuda,
    dst_buf: &mut Option<DeviceBuffer>,
    dst_len: &mut usize,
    dst_has: &mut bool,
    src: &DeviceBuffer,
    row: usize,
    row_stride: usize,
    len: usize,
) -> Result<(), DeviceError> {
    if len == 0 {
        *dst_len = 0;
        *dst_has = false;
        return Ok(());
    }
    if len > row_stride {
        return Err(shape(
            "dspine2",
            format!("qsa_indices row_len {len} exceeds row_stride {row_stride}"),
        ));
    }
    let src_off = row * row_stride;
    src.require_len(src_off + len, "dspine2 qsa_indices")?;
    let dst = ensure_i32_buf(cuda, dst_buf, len)?;
    copy_d2d(cuda, dst, 0, src, src_off, len)?;
    *dst_len = len;
    *dst_has = true;
    Ok(())
}

/// Folds per-row `scale_vec` into dense BF16/F32 matrices in F32 before upload;
/// keeps quantized matrices intact and returns `Some(scale_buf)` for post-GEMM scaling.
fn upload_row_scaled_weight(
    cuda: &Cuda,
    weight: &Weight,
    scale_vec: &[f32],
    cache: &mut WeightCache,
) -> Result<(Resident, Option<DeviceBuffer>), DeviceError> {
    if scale_vec.len() != weight.rows() {
        return Err(shape(
            weight.name(),
            format!(
                "scale len {} != weight rows {}",
                scale_vec.len(),
                weight.rows()
            ),
        ));
    }
    if let Some((rows, cols, dtype, mut vals)) = decode_dense_mat_f32(weight)? {
        for r in 0..rows {
            let s = scale_vec[r];
            let row = &mut vals[r * cols..(r + 1) * cols];
            for v in row.iter_mut() {
                *v *= s;
            }
        }
        let res = upload_dense_matrix(cuda, weight.name(), rows, cols, dtype, &vals)?;
        return Ok((res, None));
    }
    let res = upload_weight(cuda, weight, cache)?;
    let scale_buf = cuda.alloc_from(scale_vec)?;
    Ok((res, Some(scale_buf)))
}

/// Folds scalar `scale` into dense BF16/F32 matrices in F32 before upload;
/// keeps quantized matrices intact and returns `Some(scale)` for post-GEMM scaling.
fn upload_scalar_scaled_weight(
    cuda: &Cuda,
    weight: &Weight,
    scale: f32,
    cache: &mut WeightCache,
) -> Result<(Resident, Option<f32>), DeviceError> {
    if let Some((rows, cols, dtype, mut vals)) = decode_dense_mat_f32(weight)? {
        for v in &mut vals {
            *v *= scale;
        }
        let res = upload_dense_matrix(cuda, weight.name(), rows, cols, dtype, &vals)?;
        return Ok((res, None));
    }
    let res = upload_weight(cuda, weight, cache)?;
    Ok((res, Some(scale)))
}

fn resident_to_gather_weight<'a>(
    res: &'a Resident,
    vocab: usize,
) -> Result<GatherWeight<'a>, DeviceError> {
    let vocab = vocab.min(res.rows);
    match res.layout {
        ResidentLayout::DenseBf16 => Ok(GatherWeight::Bf16 {
            weights: &res.buffers.primary,
            vocab,
            stride: res.stride,
        }),
        ResidentLayout::DenseF32 => Ok(GatherWeight::F32 {
            weights: &res.buffers.primary,
            vocab,
            stride: res.stride,
        }),
        ResidentLayout::CachedInt8 { blocks_per_row } => {
            let scales = res
                .buffers
                .scales
                .as_deref()
                .ok_or_else(|| shape(&res.name, "missing Q8 scales"))?;
            Ok(GatherWeight::Q8 {
                q: &res.buffers.primary,
                scales,
                vocab,
                blocks_per_row,
            })
        }
        ResidentLayout::RawK4 { blocks_per_row } => {
            let super_scales = res
                .buffers
                .scales
                .as_deref()
                .ok_or_else(|| shape(&res.name, "missing K4 super scales"))?;
            let sub_scales = res
                .buffers
                .sub_scales
                .as_deref()
                .ok_or_else(|| shape(&res.name, "missing K4 sub scales"))?;
            Ok(GatherWeight::K4 {
                q: &res.buffers.primary,
                super_scales,
                sub_scales,
                vocab,
                blocks_per_row,
            })
        }
        ResidentLayout::RawK6 { blocks_per_row } => {
            let super_scales = res
                .buffers
                .scales
                .as_deref()
                .ok_or_else(|| shape(&res.name, "missing K6 super scales"))?;
            let sub_scales = res
                .buffers
                .sub_scales
                .as_deref()
                .ok_or_else(|| shape(&res.name, "missing K6 sub scales"))?;
            Ok(GatherWeight::K6 {
                q: &res.buffers.primary,
                super_scales,
                sub_scales,
                vocab,
                blocks_per_row,
            })
        }
        ResidentLayout::RawTable {
            blocks_per_row,
            format: TableFormat::Nq4 { group },
        } => {
            let scales = res
                .buffers
                .scales
                .as_deref()
                .ok_or_else(|| shape(&res.name, "missing NQ4 scales"))?;
            Ok(GatherWeight::Nq4 {
                q: &res.buffers.primary,
                scales,
                vocab,
                blocks_per_row,
                groups_per_row: res.cols.div_ceil(group),
                group,
            })
        }
        ResidentLayout::RawAq4 {
            blocks_per_row,
            group,
            form,
        } => {
            let scales = res
                .buffers
                .scales
                .as_deref()
                .ok_or_else(|| shape(&res.name, "missing AQ4 scales"))?;
            let bias = res
                .buffers
                .sub_scales
                .as_deref()
                .ok_or_else(|| shape(&res.name, "missing AQ4 bias"))?;
            Ok(GatherWeight::Aq4 {
                codes: &res.buffers.primary,
                scales,
                bias,
                vocab,
                blocks_per_row,
                groups_per_row: res.cols.div_ceil(group),
                group,
                form,
            })
        }
        _ => Err(unsupported(format!(
            "{}: layout {:?} unsupported by lm_head_gather_dot",
            res.name, res.layout
        ))),
    }
}

fn prefix_kv_view(kv: &DeviceKv) -> Result<SigmaPrefixKv<'_>, DeviceError> {
    match &kv.storage {
        DeviceKvStorage::F16 { k, v } => Ok(SigmaPrefixKv::F16 {
            k,
            v,
            cache_len: kv.cache_len,
        }),
        DeviceKvStorage::Q8 {
            k,
            k_scales,
            v,
            v_scales,
            blocks_per_row,
        } => Ok(SigmaPrefixKv::Q8 {
            k,
            v,
            k_scales,
            v_scales,
            blocks_per_row: *blocks_per_row,
            cache_len: kv.cache_len,
        }),
        _ => Err(unsupported(
            "DSpine2 QSA reader requires a dense F16 or Q8 target KV cache (not FP4 or SpeCache)",
        )),
    }
}

fn ensure_f32_buf<'a>(
    cuda: &Cuda,
    slot: &'a mut Option<DeviceBuffer>,
    needed: usize,
) -> Result<&'a mut DeviceBuffer, DeviceError> {
    if slot.as_ref().is_none_or(|b| b.len() < needed) {
        *slot = Some(cuda.alloc_f32(needed)?);
    }
    Ok(slot.as_mut().expect("allocated f32 buffer"))
}

fn ensure_i32_buf<'a>(
    cuda: &Cuda,
    slot: &'a mut Option<DeviceBuffer>,
    needed: usize,
) -> Result<&'a mut DeviceBuffer, DeviceError> {
    if slot.as_ref().is_none_or(|b| b.len() < needed) {
        *slot = Some(cuda.alloc_i32(needed)?);
    }
    Ok(slot.as_mut().expect("allocated i32 buffer"))
}

struct DeviceConv {
    base_kernel: DeviceBuffer,
    kernel_projection: Resident,
}

impl DeviceConv {
    fn byte_len(&self) -> usize {
        self.base_kernel.byte_len() + res_bytes(&self.kernel_projection)
    }
}

struct DeviceQsaReader {
    q_proj: Resident,
    k_proj: Resident,
    v_proj: Resident,
    o_proj: Resident,
    o_adapt_down: Option<Resident>,
    o_adapt_up: Option<Resident>,
    o_adapt_rank: usize,
    q_norm: DeviceBuffer,
    k_norm: DeviceBuffer,
    q_scale: DeviceBuffer,
    sink_logits: DeviceBuffer,
}

impl DeviceQsaReader {
    fn byte_len(&self) -> usize {
        res_bytes(&self.q_proj)
            + res_bytes(&self.k_proj)
            + res_bytes(&self.v_proj)
            + res_bytes(&self.o_proj)
            + self.o_adapt_down.as_ref().map_or(0, res_bytes)
            + self.o_adapt_up.as_ref().map_or(0, res_bytes)
            + self.q_norm.byte_len()
            + self.k_norm.byte_len()
            + self.q_scale.byte_len()
            + self.sink_logits.byte_len()
    }
}

struct DeviceGdnReader {
    mode: GdnReaderMode,
    target_layer: usize,
    k_heads: usize,
    v_heads: usize,
    head_dim: usize,
    q_proj: Resident,
    conv_q_weight: DeviceBuffer,
    in_proj_z: Resident,
    norm: DeviceBuffer,
    out_proj: Resident,
    base_scale_post: Option<DeviceBuffer>,
    kv_proj: Option<Resident>,
    conv_kv_weight: Option<DeviceBuffer>,
    in_proj_a: Option<Resident>,
    in_proj_b: Option<Resident>,
    a_log: Option<DeviceBuffer>,
    dt_bias: Option<DeviceBuffer>,
}

impl DeviceGdnReader {
    fn byte_len(&self) -> usize {
        res_bytes(&self.q_proj)
            + self.conv_q_weight.byte_len()
            + res_bytes(&self.in_proj_z)
            + self.norm.byte_len()
            + res_bytes(&self.out_proj)
            + self
                .base_scale_post
                .as_ref()
                .map_or(0, DeviceBuffer::byte_len)
            + self.kv_proj.as_ref().map_or(0, res_bytes)
            + self
                .conv_kv_weight
                .as_ref()
                .map_or(0, DeviceBuffer::byte_len)
            + self.in_proj_a.as_ref().map_or(0, res_bytes)
            + self.in_proj_b.as_ref().map_or(0, res_bytes)
            + self.a_log.as_ref().map_or(0, DeviceBuffer::byte_len)
            + self.dt_bias.as_ref().map_or(0, DeviceBuffer::byte_len)
    }
}

struct DeviceDSpine2Layer {
    ctx_inject_proj: Resident,
    ctx_inject_gate_post: Option<DeviceBuffer>,
    input_layernorm: DeviceBuffer,
    post_attention_layernorm: DeviceBuffer,
    attn_conv: DeviceConv,
    mlp_conv: DeviceConv,
    qsa_target_layer: usize,
    qsa_reader: DeviceQsaReader,
    gdn_reader: Option<DeviceGdnReader>,
    mlp_gate: Resident,
    mlp_up: Resident,
    mlp_down: Resident,
}

impl DeviceDSpine2Layer {
    fn byte_len(&self) -> usize {
        res_bytes(&self.ctx_inject_proj)
            + self
                .ctx_inject_gate_post
                .as_ref()
                .map_or(0, DeviceBuffer::byte_len)
            + self.input_layernorm.byte_len()
            + self.post_attention_layernorm.byte_len()
            + self.attn_conv.byte_len()
            + self.mlp_conv.byte_len()
            + self.qsa_reader.byte_len()
            + self
                .gdn_reader
                .as_ref()
                .map_or(0, DeviceGdnReader::byte_len)
            + res_bytes(&self.mlp_gate)
            + res_bytes(&self.mlp_up)
            + res_bytes(&self.mlp_down)
    }
}

struct DeviceBridgeHop {
    emb_norm: DeviceBuffer,
    read_norm: DeviceBuffer,
    state_norm: DeviceBuffer,
    read_down: Resident,
    read_gate: Resident,
    read_up: Resident,
    read_res_scale_post: Option<f32>,
    write_proj: Resident,
}

impl DeviceBridgeHop {
    fn byte_len(&self) -> usize {
        self.emb_norm.byte_len()
            + self.read_norm.byte_len()
            + self.state_norm.byte_len()
            + res_bytes(&self.read_down)
            + res_bytes(&self.read_gate)
            + res_bytes(&self.read_up)
            + res_bytes(&self.write_proj)
    }
}

struct DeviceBridge {
    k_core: usize,
    top_m: usize,
    spine_dim: usize,
    num_heads: usize,
    head_dim: usize,
    trans_rank: usize,
    core_ids_host: Vec<i32>,
    core_ids_i32: DeviceBuffer,
    core_ids_tiled: Option<DeviceBuffer>,
    emb_core: Option<DeviceBuffer>,
    lm_core: Option<Resident>,
    pfx_q: Resident,
    pfx_k: Resident,
    pfx_v: Resident,
    raw_inv_temp: Vec<f32>,
    write_scales: Vec<f32>,
    alibi_slopes: DeviceBuffer,
    hop_layers: Vec<usize>,
    hops: Vec<DeviceBridgeHop>,
}

impl DeviceBridge {
    fn byte_len(&self) -> usize {
        self.core_ids_i32.byte_len()
            + self
                .core_ids_tiled
                .as_ref()
                .map_or(0, DeviceBuffer::byte_len)
            + self.emb_core.as_ref().map_or(0, DeviceBuffer::byte_len)
            + self.lm_core.as_ref().map_or(0, res_bytes)
            + res_bytes(&self.pfx_q)
            + res_bytes(&self.pfx_k)
            + res_bytes(&self.pfx_v)
            + self.alibi_slopes.byte_len()
            + self
                .hops
                .iter()
                .map(DeviceBridgeHop::byte_len)
                .sum::<usize>()
    }

    fn ensure_core_tables(
        &mut self,
        ctx: &SidecarTargetCtx<'_>,
        hidden: usize,
        max_bridge_rows: usize,
    ) -> Result<(), DeviceError> {
        let cuda = ctx.cuda;
        if self.emb_core.is_none() {
            let mult = branch_scale(ctx.embedding_multiplier);
            let mu_p = ctx.mu_p_scale;
            if let Some(embed_res) = ctx.resident_embedding {
                if embed_res.layout == ResidentLayout::DenseBf16
                    && embed_res.stride == hidden
                    && mult == 1.0
                    && mu_p == 1.0
                {
                    let mut buf = cuda.alloc_bf16(self.k_core * hidden)?;
                    gather_codebook_rows_bf16(
                        cuda,
                        &embed_res.buffers.primary,
                        &self.core_ids_i32,
                        &mut buf,
                        embed_res.rows,
                        hidden,
                        self.k_core,
                    )?;
                    self.emb_core = Some(buf);
                } else {
                    let buf = cuda.alloc_f32(self.k_core * hidden)?;
                    for (slot, &id) in self.core_ids_host.iter().enumerate() {
                        let mut dst = buf.view(slot * hidden, hidden)?;
                        gather_embedding_row(cuda, embed_res, id as usize, &mut dst, mult, mu_p)?;
                    }
                    self.emb_core = Some(buf);
                }
            } else {
                if ctx.embedding.cols() != hidden {
                    return Err(shape(
                        "bridge.emb_core",
                        format!("embedding cols {} != hidden {hidden}", ctx.embedding.cols()),
                    ));
                }
                let elems = self
                    .k_core
                    .checked_mul(hidden)
                    .ok_or_else(|| shape("bridge.emb_core", "element count overflows usize"))?;
                let buf = cuda.alloc_bf16(elems)?;
                const CHUNK_ROWS: usize = 256;
                let scale = mult * mu_p;
                let mut row_tmp = Vec::with_capacity(hidden);
                let mut chunk_bytes = vec![0u8; CHUNK_ROWS.min(self.k_core.max(1)) * hidden * 2];
                let mut slot0 = 0usize;
                while slot0 < self.k_core {
                    let rows = (self.k_core - slot0).min(CHUNK_ROWS);
                    let needed_bytes = rows * hidden * 2;
                    for r in 0..rows {
                        let id = u32::try_from(self.core_ids_host[slot0 + r])
                            .map_err(|_| shape("bridge.core_ids", "negative core id"))?;
                        host_embedding_row(ctx.embedding, id, &mut row_tmp)?;
                        let dst = &mut chunk_bytes[r * hidden * 2..(r + 1) * hidden * 2];
                        for (d, &val) in row_tmp[..hidden].iter().enumerate() {
                            let scaled = if scale != 1.0 { val * scale } else { val };
                            let le = mcf::bf16_from_f32(scaled).to_le_bytes();
                            dst[d * 2] = le[0];
                            dst[d * 2 + 1] = le[1];
                        }
                    }
                    buf.upload_bytes_at(cuda, slot0 * hidden, &chunk_bytes[..needed_bytes])?;
                    cuda.synchronize()?;
                    slot0 += rows;
                }
                self.emb_core = Some(buf);
            }
        }
        if self.lm_core.is_none()
            && ctx.output.layout == ResidentLayout::DenseBf16
            && ctx.output.stride == hidden
        {
            let elems = self.k_core * hidden;
            let mut bf16_buf = cuda.alloc_bf16(elems)?;
            gather_codebook_rows_bf16(
                cuda,
                &ctx.output.buffers.primary,
                &self.core_ids_i32,
                &mut bf16_buf,
                ctx.output.rows,
                hidden,
                self.k_core,
            )?;
            self.lm_core = Some(Resident::new(
                "bridge.lm_core",
                ResidentLayout::DenseBf16,
                self.k_core,
                hidden,
                hidden,
                ResidentBuffers {
                    primary: Rc::new(bf16_buf),
                    scales: None,
                    sub_scales: None,
                },
            ));
        }
        if self.lm_core.is_none() && self.core_ids_tiled.is_none() && max_bridge_rows > 0 {
            let mut tiled = Vec::with_capacity(max_bridge_rows * self.k_core);
            for _ in 0..max_bridge_rows {
                tiled.extend_from_slice(&self.core_ids_host);
            }
            let buf = cuda.alloc_i32(tiled.len())?;
            buf.upload_i32(cuda, &tiled)?;
            self.core_ids_tiled = Some(buf);
        }
        Ok(())
    }
}

struct DSpine2Scratch {
    raw_e: DeviceBuffer,
    aux_normed: DeviceBuffer,
    aux_lat: DeviceBuffer,
    h_fused: DeviceBuffer,
    pair_cat: DeviceBuffer,
    h: DeviceBuffer,
    si_lat: DeviceBuffer,
    si_up: DeviceBuffer,
    taps6: DeviceBuffer,
    proj_ctx: DeviceBuffer,
    fused_taps: DeviceBuffer,
    raw_ctx: DeviceBuffer,
    ctx_n: DeviceBuffer,
    ctx_deltas: DeviceBuffer,
    hn: DeviceBuffer,
    hn_conv: DeviceBuffer,
    attn_dyn: DeviceBuffer,
    mlp_dyn: DeviceBuffer,
    qg: DeviceBuffer,
    q: DeviceBuffer,
    gate: DeviceBuffer,
    k: DeviceBuffer,
    v: DeviceBuffer,
    attn_out: DeviceBuffer,
    ao: DeviceBuffer,
    o_adapt_lat: DeviceBuffer,
    o_adapt_out: DeviceBuffer,
    attn_finish: DeviceBuffer,
    mlp_gate: DeviceBuffer,
    mlp_up: DeviceBuffer,
    mlp_act: DeviceBuffer,
    mo: DeviceBuffer,
    mlp_finish: DeviceBuffer,
    h_raw: DeviceBuffer,
    // GDN scratch (sized to max across layers, 1 when absent).
    gdn_bnd_q: DeviceBuffer,
    gdn_blk_q: DeviceBuffer,
    gdn_q: DeviceBuffer,
    gdn_bnd_kv: DeviceBuffer,
    gdn_blk_kv: DeviceBuffer,
    gdn_kv_conv: DeviceBuffer,
    gdn_a: DeviceBuffer,
    gdn_b: DeviceBuffer,
    gdn_z: DeviceBuffer,
    gdn_o_lin: DeviceBuffer,
    gdn_normed: DeviceBuffer,
    gdn_out: DeviceBuffer,
    // Bridge scratch.
    bridge_rn: DeviceBuffer,
    bridge_rg: DeviceBuffer,
    bridge_rd: DeviceBuffer,
    bridge_r_act: DeviceBuffer,
    bridge_r_delta: DeviceBuffer,
    bridge_q_trans: DeviceBuffer,
    bridge_core_logits: DeviceBuffer,
    bridge_e_in: DeviceBuffer,
    bridge_h_normed: DeviceBuffer,
    bridge_e_normed: DeviceBuffer,
    bridge_q: DeviceBuffer,
    bridge_k: DeviceBuffer,
    bridge_v: DeviceBuffer,
    bridge_ctx: DeviceBuffer,
    bridge_u: DeviceBuffer,
    // Readout & tail corrector scratch.
    cand_ids: DeviceBuffer,
    cand_vals: DeviceBuffer,
    cand_ids_host: Vec<i32>,
    p1_logits: Option<DeviceBuffer>,
    p1_packed: Option<DeviceBuffer>,
    screen_xq: Option<DeviceBuffer>,
    screen_xs: Option<DeviceBuffer>,
    screen_scores_scratch: Option<DeviceBuffer>,
    screen_ids: Option<DeviceBuffer>,
    screen_cand_scores: Option<DeviceBuffer>,
    screen_local_idx: Option<DeviceBuffer>,
    screen_ids_host: Vec<i32>,
    screen_local_host: Vec<i32>,
    cur_emb: DeviceBuffer,
    tail_h: DeviceBuffer,
    tail_cat: DeviceBuffer,
    tail_gate: DeviceBuffer,
    tail_up: DeviceBuffer,
    tail_act: DeviceBuffer,
    tail_delta: DeviceBuffer,
    tail_x: DeviceBuffer,
    pass2_scores: DeviceBuffer,
    pass2_scores_host: Vec<f32>,
    best_local_idx: DeviceBuffer,
    gemm: GemmScratch,
}

impl DSpine2Scratch {
    #[allow(clippy::too_many_arguments)]
    fn new(
        cuda: &Cuda,
        hidden: usize,
        inter: usize,
        num_layers: usize,
        max_proposals: usize,
        n_aux: usize,
        aux_rank: usize,
        n_slots_rest: usize,
        slot_rank: usize,
        groups: usize,
        qsa_q_dim: usize,
        qsa_kv_dim: usize,
        max_o_adapt_rank: usize,
        max_gdn_k_dim: usize,
        max_gdn_v_dim: usize,
        max_gdn_v_heads: usize,
        k_core: usize,
        spine_dim: usize,
        trans_rank: usize,
        k_cand: usize,
        tail_inter: usize,
    ) -> Result<Self, DeviceError> {
        let n_taps = n_aux + 1;
        let widest = hidden
            .max(n_aux * hidden)
            .max(n_taps * hidden)
            .max(2 * hidden)
            .max(inter)
            .max(tail_inter)
            .max(qsa_q_dim)
            .max(max_gdn_v_dim)
            .max(spine_dim)
            .max(aux_rank)
            .max(slot_rank)
            .max(trans_rank)
            .max(max_o_adapt_rank);
        let blocks = widest.div_ceil(32);
        let gemm = GemmScratch {
            bf16: vec![cuda.alloc_bf16(max_proposals.max(3) * widest)?],
            xq: cuda.alloc_i8(max_proposals * blocks * 32)?,
            xsc: cuda.alloc_f32(max_proposals * blocks)?,
            xq2: cuda.alloc_i8(max_proposals * blocks * 32)?,
            xsc2: cuda.alloc_f32(max_proposals * blocks)?,
            reuse: QuantReuse::default(),
        };

        let gdn_k = max_gdn_k_dim.max(1);
        let gdn_v = max_gdn_v_dim.max(1);
        let gdn_kv = (max_gdn_k_dim + max_gdn_v_dim).max(1);
        let gdn_vh = max_gdn_v_heads.max(1);
        let n_bridge_rows = max_proposals.saturating_sub(1).max(1);
        let sp_dim = spine_dim.max(1);
        let tr_rank = trans_rank.max(1);
        let kc = k_core.max(1);

        Ok(Self {
            raw_e: cuda.alloc_f32(hidden)?,
            aux_normed: cuda.alloc_f32(n_aux * hidden)?,
            aux_lat: cuda.alloc_f32(aux_rank)?,
            h_fused: cuda.alloc_f32(hidden)?,
            pair_cat: cuda.alloc_f32(2 * hidden)?,
            h: cuda.alloc_f32(max_proposals * hidden)?,
            si_lat: cuda.alloc_f32(n_slots_rest.max(1) * slot_rank)?,
            si_up: cuda.alloc_f32(n_slots_rest.max(1) * hidden)?,
            taps6: cuda.alloc_f32(n_taps.max(6) * hidden)?,
            proj_ctx: cuda.alloc_f32(hidden)?,
            fused_taps: cuda.alloc_f32(num_layers * hidden)?,
            raw_ctx: cuda.alloc_f32(hidden)?,
            ctx_n: cuda.alloc_f32(hidden)?,
            ctx_deltas: cuda.alloc_f32(num_layers * hidden)?,
            hn: cuda.alloc_f32(max_proposals * hidden)?,
            hn_conv: cuda.alloc_f32(max_proposals * hidden)?,
            attn_dyn: cuda.alloc_f32(max_proposals * 4 * groups)?,
            mlp_dyn: cuda.alloc_f32(max_proposals * 4 * groups)?,
            qg: cuda.alloc_f32(max_proposals * 2 * qsa_q_dim)?,
            q: cuda.alloc_f32(max_proposals * qsa_q_dim)?,
            gate: cuda.alloc_f32(max_proposals * qsa_q_dim)?,
            k: cuda.alloc_f32(max_proposals * qsa_kv_dim)?,
            v: cuda.alloc_f32(max_proposals * qsa_kv_dim)?,
            attn_out: cuda.alloc_f32(max_proposals * qsa_q_dim)?,
            ao: cuda.alloc_f32(max_proposals * hidden)?,
            o_adapt_lat: cuda.alloc_f32(max_proposals * max_o_adapt_rank.max(1))?,
            o_adapt_out: cuda.alloc_f32(max_proposals * hidden)?,
            attn_finish: cuda.alloc_f32(max_proposals * hidden)?,
            mlp_gate: cuda.alloc_f32(max_proposals * inter)?,
            mlp_up: cuda.alloc_f32(max_proposals * inter)?,
            mlp_act: cuda.alloc_f32(max_proposals * inter)?,
            mo: cuda.alloc_f32(max_proposals * hidden)?,
            mlp_finish: cuda.alloc_f32(max_proposals * hidden)?,
            h_raw: cuda.alloc_f32(max_proposals * hidden)?,
            gdn_bnd_q: cuda.alloc_f32(3 * gdn_k)?,
            gdn_blk_q: cuda.alloc_f32(max_proposals * gdn_k)?,
            gdn_q: cuda.alloc_f32(max_proposals * gdn_k)?,
            gdn_bnd_kv: cuda.alloc_f32(3 * gdn_kv)?,
            gdn_blk_kv: cuda.alloc_f32(max_proposals * gdn_kv)?,
            gdn_kv_conv: cuda.alloc_f32(max_proposals * gdn_kv)?,
            gdn_a: cuda.alloc_f32(max_proposals * gdn_vh)?,
            gdn_b: cuda.alloc_f32(max_proposals * gdn_vh)?,
            gdn_z: cuda.alloc_f32(max_proposals * gdn_v)?,
            gdn_o_lin: cuda.alloc_f32(max_proposals * gdn_v)?,
            gdn_normed: cuda.alloc_f32(max_proposals * gdn_v)?,
            gdn_out: cuda.alloc_f32(max_proposals * hidden)?,
            bridge_rn: cuda.alloc_f32(n_bridge_rows * hidden)?,
            bridge_rg: cuda.alloc_f32(n_bridge_rows * tr_rank)?,
            bridge_rd: cuda.alloc_f32(n_bridge_rows * tr_rank)?,
            bridge_r_act: cuda.alloc_f32(n_bridge_rows * tr_rank)?,
            bridge_r_delta: cuda.alloc_f32(n_bridge_rows * hidden)?,
            bridge_q_trans: cuda.alloc_f32(n_bridge_rows * hidden)?,
            bridge_core_logits: cuda.alloc_f32(n_bridge_rows * kc)?,
            bridge_e_in: cuda.alloc_f32(max_proposals * hidden)?,
            bridge_h_normed: cuda.alloc_f32(max_proposals * hidden)?,
            bridge_e_normed: cuda.alloc_f32(max_proposals * hidden)?,
            bridge_q: cuda.alloc_f32(max_proposals * sp_dim)?,
            bridge_k: cuda.alloc_f32(max_proposals * sp_dim)?,
            bridge_v: cuda.alloc_f32(max_proposals * sp_dim)?,
            bridge_ctx: cuda.alloc_f32(max_proposals * sp_dim)?,
            bridge_u: cuda.alloc_f32(max_proposals * hidden)?,
            cand_ids: cuda.alloc_i32(max_proposals * k_cand)?,
            cand_vals: cuda.alloc_f32(max_proposals * k_cand)?,
            cand_ids_host: vec![0; max_proposals * k_cand],
            p1_logits: None,
            p1_packed: None,
            screen_xq: None,
            screen_xs: None,
            screen_scores_scratch: None,
            screen_ids: None,
            screen_cand_scores: None,
            screen_local_idx: None,
            screen_ids_host: Vec::new(),
            screen_local_host: Vec::new(),
            cur_emb: cuda.alloc_f32(hidden)?,
            tail_h: cuda.alloc_f32(hidden)?,
            tail_cat: cuda.alloc_f32(2 * hidden)?,
            tail_gate: cuda.alloc_f32(tail_inter)?,
            tail_up: cuda.alloc_f32(tail_inter)?,
            tail_act: cuda.alloc_f32(tail_inter)?,
            tail_delta: cuda.alloc_f32(hidden)?,
            tail_x: cuda.alloc_f32(hidden)?,
            pass2_scores: cuda.alloc_f32(k_cand)?,
            pass2_scores_host: vec![0.0; k_cand],
            best_local_idx: cuda.alloc_i32(1)?,
            gemm,
        })
    }

    fn byte_len(&self) -> usize {
        let bufs: &[&DeviceBuffer] = &[
            &self.raw_e,
            &self.aux_normed,
            &self.aux_lat,
            &self.h_fused,
            &self.pair_cat,
            &self.h,
            &self.si_lat,
            &self.si_up,
            &self.taps6,
            &self.proj_ctx,
            &self.fused_taps,
            &self.raw_ctx,
            &self.ctx_n,
            &self.ctx_deltas,
            &self.hn,
            &self.hn_conv,
            &self.attn_dyn,
            &self.mlp_dyn,
            &self.qg,
            &self.q,
            &self.gate,
            &self.k,
            &self.v,
            &self.attn_out,
            &self.ao,
            &self.o_adapt_lat,
            &self.o_adapt_out,
            &self.attn_finish,
            &self.mlp_gate,
            &self.mlp_up,
            &self.mlp_act,
            &self.mo,
            &self.mlp_finish,
            &self.h_raw,
            &self.gdn_bnd_q,
            &self.gdn_blk_q,
            &self.gdn_q,
            &self.gdn_bnd_kv,
            &self.gdn_blk_kv,
            &self.gdn_kv_conv,
            &self.gdn_a,
            &self.gdn_b,
            &self.gdn_z,
            &self.gdn_o_lin,
            &self.gdn_normed,
            &self.gdn_out,
            &self.bridge_rn,
            &self.bridge_rg,
            &self.bridge_rd,
            &self.bridge_r_act,
            &self.bridge_r_delta,
            &self.bridge_q_trans,
            &self.bridge_core_logits,
            &self.bridge_e_in,
            &self.bridge_h_normed,
            &self.bridge_e_normed,
            &self.bridge_q,
            &self.bridge_k,
            &self.bridge_v,
            &self.bridge_ctx,
            &self.bridge_u,
            &self.cand_ids,
            &self.cand_vals,
            &self.cur_emb,
            &self.tail_h,
            &self.tail_cat,
            &self.tail_gate,
            &self.tail_up,
            &self.tail_act,
            &self.tail_delta,
            &self.tail_x,
            &self.pass2_scores,
            &self.best_local_idx,
            &self.gemm.xq,
            &self.gemm.xsc,
            &self.gemm.xq2,
            &self.gemm.xsc2,
        ];
        let mut total: usize = bufs.iter().map(|b| b.byte_len()).sum();
        total += self
            .gemm
            .bf16
            .iter()
            .map(DeviceBuffer::byte_len)
            .sum::<usize>();
        for opt in [
            &self.p1_logits,
            &self.p1_packed,
            &self.screen_xq,
            &self.screen_xs,
            &self.screen_scores_scratch,
            &self.screen_ids,
            &self.screen_cand_scores,
            &self.screen_local_idx,
        ]
        .into_iter()
        .flatten()
        {
            total += opt.byte_len();
        }
        total
    }
}

/// CUDA device implementation of DSpine2 (`Qwen4DSpine2DraftModel`).
pub(super) struct DeviceDSpine2 {
    hidden: usize,
    inter: usize,
    num_layers: usize,
    block_size: usize,
    num_proposals: usize,
    conv_group_size: usize,
    rms_epsilon: f32,
    aux_rank: usize,
    slot_rank: usize,
    n_slots_rest: usize,
    qsa_heads: usize,
    qsa_kv_heads: usize,
    qsa_hd: usize,
    qsa_rotary_dim: usize,
    qsa_use_qo_adapter: bool,
    pass1_topk_cand: usize,
    tail_inter: usize,
    tap_spec: SidecarTapSpec,
    /// Target layer for each `aux_fusion` slot `0..n_aux` (`target_layer_ids[i] + 1`).
    aux_slot_target_layers: Vec<usize>,
    /// Target QSA layer index for each unique `tap_spec.qsa_layers` slot.
    qsa_tap_layers: Vec<usize>,
    qsa_inv_freq: DeviceBuffer,
    // Entry & context weights.
    aux_norms: Vec<DeviceBuffer>,
    aux_down: Resident,
    aux_up: Resident,
    mtp_enorm: DeviceBuffer,
    mtp_hnorm: DeviceBuffer,
    mtp_eh_proj: Resident,
    mtp_gate_post: Option<DeviceBuffer>,
    si_enorm: DeviceBuffer,
    si_hnorm: DeviceBuffer,
    si_down: Resident,
    slot_init_up_t: Vec<Resident>,
    slot_embed: DeviceBuffer,
    context_proj: Resident,
    context_norm: DeviceBuffer,
    layer_fusion_weights6: DeviceBuffer,
    fusion_probs_host: Vec<f32>,
    norm: DeviceBuffer,
    // Trunk + bridge + tail weights.
    layers: Vec<DeviceDSpine2Layer>,
    bridge: Option<DeviceBridge>,
    tail_h_norm: DeviceBuffer,
    tail_embed_norm: DeviceBuffer,
    tail_gate_proj: Resident,
    tail_up_proj: Resident,
    tail_down_proj: Resident,
    // Mutable sequence state.
    pos: usize,
    pos_dev: DeviceBuffer,
    has_prev_state: bool,
    h_prev: DeviceBuffer,
    aux_prev: DeviceBuffer,
    qsa_selected: Vec<Option<DeviceBuffer>>,
    qsa_selected_len: Vec<usize>,
    has_qsa_selected: Vec<bool>,
    allow_graphs: bool,
    graphs: BoundedGraphs<DSpine2GraphKey>,
    // Pending verify stash.
    verify_start_pos: usize,
    verify_len: usize,
    verify_final_hidden: Option<DeviceBuffer>,
    verify_aux_prev: Vec<Option<DeviceBuffer>>,
    verify_qsa_selected: Vec<Option<DeviceBuffer>>,
    verify_qsa_row_lens: Vec<Vec<usize>>,
    verify_qsa_stride: Vec<usize>,
    verify_qsa_has: Vec<bool>,
    // Reusable host staging & inference scratch.
    host_embed_row: Vec<f32>,
    scratch: DSpine2Scratch,
}

impl DeviceDSpine2 {
    /// Uploads DSpine2 weights onto `cuda`, folding dense BF16/F32 scale
    /// vectors offline and keeping quantized matrices with post-GEMM F32 scales.
    pub(super) fn load(
        cuda: &Cuda,
        _blas: &Blas,
        cfg: &DSpine2Config,
        weights: &DSpine2Weights,
    ) -> Result<Self, DeviceError> {
        let hidden = cfg.hidden_size as usize;
        let inter = cfg.intermediate_size as usize;
        let num_layers = cfg.num_hidden_layers as usize;
        let block_size = cfg.block_size as usize;
        let num_proposals = cfg.num_proposals as usize;
        let conv_group_size = cfg.conv_group_size as usize;
        if hidden == 0 || conv_group_size == 0 || !hidden.is_multiple_of(conv_group_size) {
            return Err(shape(
                "dspine2",
                format!("invalid hidden ({hidden}) / conv_group_size ({conv_group_size})"),
            ));
        }
        let groups = hidden / conv_group_size;
        let n_slots_rest = num_proposals.saturating_sub(1);
        let aux_rank = cfg.aux_fusion_rank as usize;
        let slot_rank = cfg.ctx_slot_rank as usize;
        let qsa_heads = cfg.qsa_num_heads as usize;
        let qsa_kv_heads = cfg.qsa_num_kv_heads as usize;
        let qsa_hd = cfg.qsa_head_dim as usize;
        let qsa_rotary_dim = cfg.qsa_rotary_dim as usize;
        let pass1_topk_cand = cfg.pass1_topk_cand as usize;
        let tail_inter = cfg.tail_intermediate_size as usize;

        let mut cache: WeightCache = HashMap::new();

        // Tap spec (sorted unique target layer indices).
        let aux_slot_target_layers: Vec<usize> = cfg
            .target_layer_ids
            .iter()
            .map(|&l| usize::try_from(l + 1))
            .collect::<Result<Vec<_>, _>>()
            .map_err(|_| shape("dspine2", "negative target_layer_ids"))?;
        let mut aux_prev_layers = aux_slot_target_layers.clone();
        aux_prev_layers.sort_unstable();
        aux_prev_layers.dedup();

        let mut qsa_layers: Vec<usize> = cfg
            .qsa_target_layers
            .iter()
            .map(|&l| usize::try_from(l))
            .collect::<Result<Vec<_>, _>>()
            .map_err(|_| shape("dspine2", "negative qsa_target_layers"))?;
        qsa_layers.sort_unstable();
        qsa_layers.dedup();

        let mut gdn_layers: Vec<usize> = cfg
            .gdn_layer_map
            .iter()
            .flatten()
            .map(|&l| usize::try_from(l))
            .collect::<Result<Vec<_>, _>>()
            .map_err(|_| shape("dspine2", "negative gdn_layer_map"))?;
        gdn_layers.sort_unstable();
        gdn_layers.dedup();

        let tap_spec = SidecarTapSpec {
            hidden_layers: Vec::new(),
            aux_prev_layers,
            qsa_layers: qsa_layers.clone(),
            gdn_layers,
            needs_final_hidden: true,
        };

        let half = qsa_rotary_dim / 2;
        let qsa_inv_freq_host: Vec<f64> = (0..half)
            .map(|i| 1.0 / cfg.rope_theta.powf((2 * i) as f64 / qsa_rotary_dim as f64))
            .collect();
        let qsa_inv_freq = cuda.alloc_from_f64(&qsa_inv_freq_host)?;

        let mut aux_norms = Vec::with_capacity(weights.aux_fusion.norms.len());
        for v in &weights.aux_fusion.norms {
            aux_norms.push(upload_values(cuda, v)?);
        }
        let aux_down = upload_weight(cuda, &weights.aux_fusion.down, &mut cache)?;
        let aux_up = upload_weight(cuda, &weights.aux_fusion.up, &mut cache)?;

        let mtp_enorm = upload_values(cuda, &weights.mtp_slot0.enorm)?;
        let mtp_hnorm = upload_values(cuda, &weights.mtp_slot0.hnorm)?;
        let (mtp_eh_proj, mtp_gate_post) = upload_row_scaled_weight(
            cuda,
            &weights.mtp_slot0.eh_proj,
            &weights.mtp_slot0.gate.values,
            &mut cache,
        )?;

        let si_enorm = upload_values(cuda, &weights.slot_init.enorm)?;
        let si_hnorm = upload_values(cuda, &weights.slot_init.hnorm)?;
        let si_down = upload_weight(cuda, &weights.slot_init.down, &mut cache)?;
        let mut slot_init_up_t = Vec::with_capacity(weights.slot_init.up_transposed.len());
        for w in &weights.slot_init.up_transposed {
            slot_init_up_t.push(upload_weight(cuda, w, &mut cache)?);
        }
        let slot_embed = upload_values(cuda, &weights.slot_init.slot_embed)?;

        let context_proj = upload_weight(cuda, &weights.context_proj, &mut cache)?;
        let context_norm = upload_values(cuda, &weights.context_norm)?;

        let n_taps = aux_slot_target_layers.len() + 1;
        let fusion_raw = &weights.layer_fusion_weights.values;
        let mut fusion_probs_host = Vec::with_capacity(num_layers * n_taps);
        let mut fusion6_padded = vec![-1e30f32; num_layers * 6];
        for l in 0..num_layers {
            let row = &fusion_raw[l * n_taps..(l + 1) * n_taps];
            let mx = row.iter().copied().fold(f32::NEG_INFINITY, f32::max);
            let exps: Vec<f32> = row.iter().map(|&v| (v - mx).exp()).collect();
            let sm: f32 = exps.iter().sum();
            for e in exps {
                fusion_probs_host.push(e / sm);
            }
            if n_taps <= 6 {
                fusion6_padded[l * 6..l * 6 + n_taps].copy_from_slice(row);
            }
        }
        let layer_fusion_weights6 = cuda.alloc_from(&fusion6_padded)?;
        let norm = upload_values(cuda, &weights.norm)?;

        let mut layers = Vec::with_capacity(num_layers);
        let mut max_o_adapt_rank = 0usize;
        let mut max_gdn_k_dim = 0usize;
        let mut max_gdn_v_dim = 0usize;
        let mut max_gdn_v_heads = 0usize;

        for (l, lw) in weights.layers.iter().enumerate() {
            let (ctx_inject_proj, ctx_inject_gate_post) = upload_row_scaled_weight(
                cuda,
                &lw.ctx_inject_proj,
                &lw.ctx_inject_gate.values,
                &mut cache,
            )?;
            let input_layernorm = upload_values(cuda, &lw.input_layernorm)?;
            let post_attention_layernorm = upload_values(cuda, &lw.post_attention_layernorm)?;
            let attn_conv = DeviceConv {
                base_kernel: upload_values(cuda, &lw.attn_conv.base_kernel)?,
                kernel_projection: upload_weight(
                    cuda,
                    &lw.attn_conv.kernel_projection,
                    &mut cache,
                )?,
            };
            let mlp_conv = DeviceConv {
                base_kernel: upload_values(cuda, &lw.mlp_conv.base_kernel)?,
                kernel_projection: upload_weight(cuda, &lw.mlp_conv.kernel_projection, &mut cache)?,
            };

            max_o_adapt_rank = max_o_adapt_rank.max(lw.qsa_reader.o_adapt_rank);
            let qsa_reader = DeviceQsaReader {
                q_proj: upload_weight(cuda, &lw.qsa_reader.q_proj, &mut cache)?,
                k_proj: upload_weight(cuda, &lw.qsa_reader.k_proj, &mut cache)?,
                v_proj: upload_weight(cuda, &lw.qsa_reader.v_proj, &mut cache)?,
                o_proj: upload_weight(cuda, &lw.qsa_reader.o_proj, &mut cache)?,
                o_adapt_down: lw
                    .qsa_reader
                    .o_adapt_down
                    .as_ref()
                    .map(|w| upload_weight(cuda, w, &mut cache))
                    .transpose()?,
                o_adapt_up: lw
                    .qsa_reader
                    .o_adapt_up
                    .as_ref()
                    .map(|w| upload_weight(cuda, w, &mut cache))
                    .transpose()?,
                o_adapt_rank: lw.qsa_reader.o_adapt_rank,
                q_norm: upload_values(cuda, &lw.qsa_reader.q_norm)?,
                k_norm: upload_values(cuda, &lw.qsa_reader.k_norm)?,
                q_scale: upload_values(cuda, &lw.qsa_reader.q_scale)?,
                sink_logits: upload_values(cuda, &lw.qsa_reader.sink_logits)?,
            };

            let gdn_reader = match &lw.gdn_reader {
                Some(gdn) => {
                    let target_layer = cfg.gdn_layer_map[l].ok_or_else(|| {
                        shape("dspine2", format!("missing gdn_layer_map for layer {l}"))
                    })? as usize;
                    max_gdn_k_dim = max_gdn_k_dim.max(gdn.k_heads * gdn.head_dim);
                    max_gdn_v_dim = max_gdn_v_dim.max(gdn.v_heads * gdn.head_dim);
                    max_gdn_v_heads = max_gdn_v_heads.max(gdn.v_heads);
                    let (out_proj, base_scale_post) = upload_row_scaled_weight(
                        cuda,
                        &gdn.out_proj,
                        &gdn.base_scale.values,
                        &mut cache,
                    )?;
                    Some(DeviceGdnReader {
                        mode: gdn.mode,
                        target_layer,
                        k_heads: gdn.k_heads,
                        v_heads: gdn.v_heads,
                        head_dim: gdn.head_dim,
                        q_proj: upload_weight(cuda, &gdn.q_proj, &mut cache)?,
                        conv_q_weight: upload_values(cuda, &gdn.conv_q_weight)?,
                        in_proj_z: upload_weight(cuda, &gdn.in_proj_z, &mut cache)?,
                        norm: upload_values(cuda, &gdn.norm)?,
                        out_proj,
                        base_scale_post,
                        kv_proj: gdn
                            .kv_proj
                            .as_ref()
                            .map(|w| upload_weight(cuda, w, &mut cache))
                            .transpose()?,
                        conv_kv_weight: gdn
                            .conv_kv_weight
                            .as_ref()
                            .map(|v| upload_values(cuda, v))
                            .transpose()?,
                        in_proj_a: gdn
                            .in_proj_a
                            .as_ref()
                            .map(|w| upload_weight(cuda, w, &mut cache))
                            .transpose()?,
                        in_proj_b: gdn
                            .in_proj_b
                            .as_ref()
                            .map(|w| upload_weight(cuda, w, &mut cache))
                            .transpose()?,
                        a_log: gdn
                            .a_log
                            .as_ref()
                            .map(|v| upload_values(cuda, v))
                            .transpose()?,
                        dt_bias: gdn
                            .dt_bias
                            .as_ref()
                            .map(|v| upload_values(cuda, v))
                            .transpose()?,
                    })
                }
                None => None,
            };

            layers.push(DeviceDSpine2Layer {
                ctx_inject_proj,
                ctx_inject_gate_post,
                input_layernorm,
                post_attention_layernorm,
                attn_conv,
                mlp_conv,
                qsa_target_layer: cfg.qsa_target_layers[l] as usize,
                qsa_reader,
                gdn_reader,
                mlp_gate: upload_weight(cuda, &lw.mlp_gate, &mut cache)?,
                mlp_up: upload_weight(cuda, &lw.mlp_up, &mut cache)?,
                mlp_down: upload_weight(cuda, &lw.mlp_down, &mut cache)?,
            });
        }

        let bridge = match &weights.bridge {
            Some(bw) => {
                let k_core = bw.core_ids.len();
                let core_ids_host: Vec<i32> = bw
                    .core_ids
                    .iter()
                    .map(|&id| i32::try_from(id))
                    .collect::<Result<Vec<_>, _>>()
                    .map_err(|_| shape("bridge.core_ids", "core id overflows i32"))?;
                let core_ids_i32 = cuda.alloc_i32(k_core)?;
                core_ids_i32.upload_i32(cuda, &core_ids_host)?;

                let sp_heads = cfg.qsp_num_heads as usize;
                let spine_dim = cfg.qsp_spine_dim as usize;
                let alibi_host: Vec<f32> = (0..sp_heads)
                    .map(|i| -0.25f32 * 2.0f32.powf((i as f32) / 7.0))
                    .collect();
                let alibi_slopes = cuda.alloc_from(&alibi_host)?;
                let hop_layers: Vec<usize> = cfg
                    .qsp_hop_layers
                    .iter()
                    .map(|&l| usize::try_from(l))
                    .collect::<Result<Vec<_>, _>>()
                    .map_err(|_| shape("dspine2", "negative qsp_hop_layers"))?;

                let mut hops = Vec::with_capacity(bw.hops.len());
                for (hop_idx, hw) in bw.hops.iter().enumerate() {
                    let read_scale = bw.read_res_scales.values[hop_idx];
                    let (read_up, read_res_scale_post) =
                        upload_scalar_scaled_weight(cuda, &hw.read_up, read_scale, &mut cache)?;
                    hops.push(DeviceBridgeHop {
                        emb_norm: upload_values(cuda, &hw.emb_norm)?,
                        read_norm: upload_values(cuda, &hw.read_norm)?,
                        state_norm: upload_values(cuda, &hw.state_norm)?,
                        read_down: upload_weight(cuda, &hw.read_down, &mut cache)?,
                        read_gate: upload_weight(cuda, &hw.read_gate, &mut cache)?,
                        read_up,
                        read_res_scale_post,
                        write_proj: upload_weight(cuda, &hw.write_proj, &mut cache)?,
                    });
                }

                Some(DeviceBridge {
                    k_core,
                    top_m: (cfg.qsp_top_m as usize).min(k_core),
                    spine_dim,
                    num_heads: sp_heads,
                    head_dim: spine_dim / sp_heads,
                    trans_rank: cfg.qsp_translator_rank as usize,
                    core_ids_host,
                    core_ids_i32,
                    core_ids_tiled: None,
                    emb_core: None,
                    lm_core: None,
                    pfx_q: upload_weight(cuda, &bw.pfx_q, &mut cache)?,
                    pfx_k: upload_weight(cuda, &bw.pfx_k, &mut cache)?,
                    pfx_v: upload_weight(cuda, &bw.pfx_v, &mut cache)?,
                    raw_inv_temp: bw.raw_inv_temp.values.clone(),
                    write_scales: bw.write_scales.values.clone(),
                    alibi_slopes,
                    hop_layers,
                    hops,
                })
            }
            None => None,
        };

        let tail_h_norm = upload_values(cuda, &weights.tail_corrector.h_norm)?;
        let tail_embed_norm = upload_values(cuda, &weights.tail_corrector.embed_norm)?;
        let tail_gate_proj = upload_weight(cuda, &weights.tail_corrector.gate_proj, &mut cache)?;
        let tail_up_proj = upload_weight(cuda, &weights.tail_corrector.up_proj, &mut cache)?;
        let tail_down_proj = upload_weight(cuda, &weights.tail_corrector.down_proj, &mut cache)?;

        let n_aux = aux_slot_target_layers.len();
        let n_qsa = qsa_layers.len();
        let k_core = bridge.as_ref().map_or(0, |b| b.k_core);
        let spine_dim = bridge.as_ref().map_or(0, |b| b.spine_dim);
        let trans_rank = bridge.as_ref().map_or(0, |b| b.trans_rank);

        let scratch = DSpine2Scratch::new(
            cuda,
            hidden,
            inter,
            num_layers,
            num_proposals,
            n_aux,
            aux_rank,
            n_slots_rest,
            slot_rank,
            groups,
            qsa_heads * qsa_hd,
            qsa_kv_heads * qsa_hd,
            max_o_adapt_rank,
            max_gdn_k_dim,
            max_gdn_v_dim,
            max_gdn_v_heads,
            k_core,
            spine_dim,
            trans_rank,
            pass1_topk_cand,
            tail_inter,
        )?;

        let mut h_prev = cuda.alloc_f32(hidden)?;
        let mut aux_prev = cuda.alloc_f32(n_aux * hidden)?;
        let pos_dev = cuda.alloc_i32(1)?;
        scale_f32_in_place(cuda, &mut h_prev, 0.0)?;
        scale_f32_in_place(cuda, &mut aux_prev, 0.0)?;
        let allow_graphs = graphs_env_enabled(std::env::var("MANTLE_CUDA_GRAPHS").ok().as_deref());

        Ok(Self {
            hidden,
            inter,
            num_layers,
            block_size,
            num_proposals,
            conv_group_size,
            rms_epsilon: cfg.rms_norm_eps as f32,
            aux_rank,
            slot_rank,
            n_slots_rest,
            qsa_heads,
            qsa_kv_heads,
            qsa_hd,
            qsa_rotary_dim,
            qsa_use_qo_adapter: cfg.qsa_use_qo_adapter,
            pass1_topk_cand,
            tail_inter,
            tap_spec,
            aux_slot_target_layers,
            qsa_tap_layers: qsa_layers,
            qsa_inv_freq,
            aux_norms,
            aux_down,
            aux_up,
            mtp_enorm,
            mtp_hnorm,
            mtp_eh_proj,
            mtp_gate_post,
            si_enorm,
            si_hnorm,
            si_down,
            slot_init_up_t,
            slot_embed,
            context_proj,
            context_norm,
            layer_fusion_weights6,
            fusion_probs_host,
            norm,
            layers,
            bridge,
            tail_h_norm,
            tail_embed_norm,
            tail_gate_proj,
            tail_up_proj,
            tail_down_proj,
            pos: 0,
            pos_dev,
            has_prev_state: false,
            h_prev,
            aux_prev,
            qsa_selected: (0..n_qsa).map(|_| None).collect(),
            qsa_selected_len: vec![0; n_qsa],
            has_qsa_selected: vec![false; n_qsa],
            allow_graphs,
            graphs: BoundedGraphs::new(DSPINE2_GRAPH_CAP),
            verify_start_pos: 0,
            verify_len: 0,
            verify_final_hidden: None,
            verify_aux_prev: (0..n_aux).map(|_| None).collect(),
            verify_qsa_selected: (0..n_qsa).map(|_| None).collect(),
            verify_qsa_row_lens: vec![Vec::new(); n_qsa],
            verify_qsa_stride: vec![0; n_qsa],
            verify_qsa_has: vec![false; n_qsa],
            host_embed_row: vec![0.0; hidden],
            scratch,
        })
    }

    fn qsa_slot_for_target(&self, target_layer: usize) -> Option<usize> {
        self.qsa_tap_layers.iter().position(|&l| l == target_layer)
    }

    fn commit_qsa_indices(
        &mut self,
        cuda: &Cuda,
        taps: &SidecarCapturedTaps<'_>,
    ) -> Result<(), DeviceError> {
        let row = taps.seq_len - 1;
        for slot in 0..self.qsa_tap_layers.len() {
            let target_layer = self.qsa_tap_layers[slot];
            if let Some((_, idx_buf, row_lens, row_stride)) = taps
                .qsa_indices
                .iter()
                .find(|(l, _, _, _)| *l == target_layer)
            {
                let len = row_lens.get(row).copied().unwrap_or(0);
                copy_qsa_row_to_slot(
                    cuda,
                    &mut self.qsa_selected[slot],
                    &mut self.qsa_selected_len[slot],
                    &mut self.has_qsa_selected[slot],
                    idx_buf,
                    row,
                    *row_stride,
                    len,
                )?;
            } else {
                self.qsa_selected_len[slot] = 0;
                self.has_qsa_selected[slot] = false;
            }
        }
        Ok(())
    }

    fn qsa_target_kv<'a>(
        ctx: &'a SidecarTargetCtx<'_>,
        target_layer: usize,
        qsa_kv_dim: usize,
    ) -> Result<&'a DeviceKv, DeviceError> {
        let target_kv = ctx
            .kv_cache
            .get(target_layer)
            .and_then(Option::as_ref)
            .ok_or_else(|| {
                shape(
                    "dspine2",
                    format!("missing target kv_cache for QSA layer {target_layer}"),
                )
            })?;
        if target_kv.kv_stride != qsa_kv_dim {
            return Err(shape(
                "dspine2",
                format!(
                    "target kv_stride {} != qsa_kv_dim {qsa_kv_dim}",
                    target_kv.kv_stride
                ),
            ));
        }
        Ok(target_kv)
    }

    fn gdn_target_refs<'a>(
        ctx: &'a SidecarTargetCtx<'_>,
        target_layer: usize,
    ) -> Result<(&'a DeviceBuffer, &'a DeviceBuffer, u32), DeviceError> {
        let rec_state = ctx
            .gdn_states
            .iter()
            .find(|&&(id, _)| id == target_layer)
            .map(|&(_, b)| b)
            .ok_or_else(|| {
                shape(
                    "dspine2",
                    format!("missing target gdn_states for layer {target_layer}"),
                )
            })?;
        let (bnd_x, bnd_valid) = ctx
            .gdn_boundaries
            .iter()
            .find(|&&(id, _, _)| id == target_layer)
            .map(|&(_, b, v)| (b, v))
            .ok_or_else(|| {
                shape(
                    "dspine2",
                    format!("missing target gdn_boundaries for layer {target_layer}"),
                )
            })?;
        let bnd_mask = u32::from(bnd_valid[0])
            | (u32::from(bnd_valid[1]) << 1)
            | (u32::from(bnd_valid[2]) << 2);
        Ok((rec_state, bnd_x, bnd_mask))
    }

    fn eligible_screen<'a>(
        ctx: &'a SidecarTargetCtx<'_>,
        hidden: usize,
        k_cand: usize,
        eff_vocab: usize,
        head_scale: f32,
    ) -> Option<&'a LmHeadScreen> {
        ctx.lm_head_screen.filter(|screen| {
            head_scale > 0.0
                && screen.cols() == hidden
                && screen.rows() >= k_cand
                && screen.rows() <= eff_vocab
                && crate::lm_head_screen_supported_cols(hidden)
        })
    }

    fn ensure_pass1_buffers(
        &mut self,
        cuda: &Cuda,
        output_rows: usize,
        plan: &Pass1Plan<'_>,
    ) -> Result<(), DeviceError> {
        let hidden = self.hidden;
        let s = &mut self.scratch;
        if let Some(screen) = plan.screen {
            let screen_k = SCREEN_PASS1_TOPK.min(screen.rows()).max(plan.k_cand);
            let blocks = hidden / 32;
            if s.screen_xq
                .as_ref()
                .is_none_or(|b| b.len() < plan.n * hidden)
            {
                s.screen_xq = Some(cuda.alloc_i8(self.num_proposals * hidden)?);
            }
            ensure_f32_buf(cuda, &mut s.screen_xs, self.num_proposals * blocks)?;
            ensure_f32_buf(
                cuda,
                &mut s.screen_scores_scratch,
                screen.batch_scratch_elems(self.num_proposals),
            )?;
            ensure_i32_buf(cuda, &mut s.screen_ids, self.num_proposals * screen_k)?;
            ensure_f32_buf(
                cuda,
                &mut s.screen_cand_scores,
                self.num_proposals * screen_k,
            )?;
            ensure_i32_buf(
                cuda,
                &mut s.screen_local_idx,
                self.num_proposals * plan.k_cand,
            )?;
            return Ok(());
        }

        ensure_f32_buf(cuda, &mut s.p1_logits, self.num_proposals * output_rows)?;
        if output_rows != plan.eff_vocab {
            ensure_f32_buf(cuda, &mut s.p1_packed, self.num_proposals * plan.eff_vocab)?;
        }
        Ok(())
    }

    fn build_graph_key(
        &self,
        ctx: &SidecarTargetCtx<'_>,
        valid: bool,
        has_prefix: bool,
        plan: &Pass1Plan<'_>,
    ) -> Result<DSpine2GraphKey, DeviceError> {
        let qsa_kv_dim = self.qsa_kv_heads * self.qsa_hd;
        let mut qsa = Vec::with_capacity(self.num_layers);
        let mut gdn = Vec::new();
        for layer in &self.layers {
            let qsa_slot = self.qsa_slot_for_target(layer.qsa_target_layer);
            let target_kv = Self::qsa_target_kv(ctx, layer.qsa_target_layer, qsa_kv_dim)?;
            let (sparse_len, sparse_ptr) = match qsa_slot {
                Some(slot) if self.has_qsa_selected[slot] && self.qsa_selected_len[slot] > 0 => (
                    self.qsa_selected_len[slot],
                    self.qsa_selected[slot]
                        .as_ref()
                        .map_or(0, DeviceBuffer::address),
                ),
                _ => (0, 0),
            };
            let (k_ptr, v_ptr, k_scales_ptr, v_scales_ptr, cache_len) = if has_prefix {
                match &target_kv.storage {
                    DeviceKvStorage::F16 { k, v } => {
                        (k.address(), v.address(), 0, 0, target_kv.cache_len)
                    }
                    DeviceKvStorage::Q8 {
                        k,
                        k_scales,
                        v,
                        v_scales,
                        ..
                    } => (
                        k.address(),
                        v.address(),
                        k_scales.address(),
                        v_scales.address(),
                        target_kv.cache_len,
                    ),
                    _ => {
                        return Err(unsupported(
                            "DSpine2 QSA reader requires a dense F16 or Q8 target KV cache (not FP4 or SpeCache)",
                        ));
                    }
                }
            } else {
                (0, 0, 0, 0, 0)
            };
            qsa.push(DSpine2QsaGraphKey {
                sparse_len,
                sparse_ptr,
                k_ptr,
                v_ptr,
                k_scales_ptr,
                v_scales_ptr,
                kv_stride: target_kv.kv_stride,
                ring: target_kv.ring,
                cache_len,
            });
            if let Some(g) = &layer.gdn_reader {
                let (rec_state, bnd_x, bnd_mask) = Self::gdn_target_refs(ctx, g.target_layer)?;
                gdn.push(DSpine2GdnGraphKey {
                    rec_state_ptr: rec_state.address(),
                    bnd_ptr: bnd_x.address(),
                    bnd_mask,
                });
            }
        }
        let (screen_ptr, screen_k) = match plan.screen {
            Some(screen) => (
                std::ptr::from_ref(screen) as usize,
                SCREEN_PASS1_TOPK.min(screen.rows()).max(plan.k_cand),
            ),
            None => (0, 0),
        };
        Ok(DSpine2GraphKey {
            n: plan.n,
            valid,
            has_prefix,
            eff_vocab: plan.eff_vocab,
            k_cand: plan.k_cand,
            head_scale_bits: plan.head_scale.to_bits(),
            softcap_bits: ctx.final_logit_softcap.to_bits(),
            mma_two_terms: ctx.mma_terms == super::MmaTerms::Two,
            output_ptr: ctx.output.buffers.primary.address(),
            screen_ptr,
            screen_k,
            qsa,
            gdn,
        })
    }

    fn run_pass1_shortlist_gpu(
        &mut self,
        ctx: &SidecarTargetCtx<'_>,
        cuda: &Cuda,
        plan: &Pass1Plan<'_>,
    ) -> Result<(), DeviceError> {
        let hidden = self.hidden;
        let s = &mut self.scratch;
        if let Some(screen) = plan.screen {
            let screen_k = SCREEN_PASS1_TOPK.min(screen.rows()).max(plan.k_cand);
            let blocks = hidden / 32;
            let xq_buf = s
                .screen_xq
                .as_mut()
                .ok_or_else(|| shape("dspine2", "missing screen_xq"))?;
            let xs_buf = s
                .screen_xs
                .as_mut()
                .ok_or_else(|| shape("dspine2", "missing screen_xs"))?;
            quant_decode_quantize_x_batch(cuda, xq_buf, xs_buf, &s.h_raw, plan.n, hidden, blocks)?;

            let scores_scratch = s
                .screen_scores_scratch
                .as_mut()
                .ok_or_else(|| shape("dspine2", "missing screen_scores_scratch"))?;
            let screen_ids = s
                .screen_ids
                .as_mut()
                .ok_or_else(|| shape("dspine2", "missing screen_ids"))?;
            screen.screen_batch_topk(
                cuda,
                xq_buf,
                xs_buf,
                plan.n,
                screen_k,
                plan.head_scale,
                scores_scratch,
                screen_ids,
            )?;

            let cand_scores = s
                .screen_cand_scores
                .as_mut()
                .ok_or_else(|| shape("dspine2", "missing screen_cand_scores"))?;
            let gw = resident_to_gather_weight(ctx.output, plan.eff_vocab)?;
            lm_head_gather_dot(
                cuda,
                gw,
                &s.h_raw,
                screen_ids,
                cand_scores,
                plan.n,
                screen_k,
                hidden,
                plan.head_scale,
                ctx.final_logit_softcap,
            )?;

            let local_idx = s
                .screen_local_idx
                .as_mut()
                .ok_or_else(|| shape("dspine2", "missing screen_local_idx"))?;
            batch_topk_logits(
                cuda,
                cand_scores,
                local_idx,
                &mut s.cand_vals,
                plan.n,
                screen_k,
                plan.k_cand,
            )?;
            return Ok(());
        }

        // Full LM head fallback.
        let out_rows = ctx.output.rows;
        let p1_logits = s
            .p1_logits
            .as_mut()
            .ok_or_else(|| shape("dspine2", "missing p1_logits"))?;
        let gemm = Gemm::new(cuda, ctx.blas, ctx.mma_terms);
        gemm.project(
            Op::LmHead,
            &mut s.gemm,
            ctx.output,
            &s.h_raw,
            p1_logits,
            plan.n,
        )?;
        let total_p1 = plan.n * out_rows;
        if plan.head_scale != 1.0 {
            scale_f32_in_place_n(cuda, p1_logits, plan.head_scale, total_p1)?;
        }
        if ctx.final_logit_softcap > 0.0 {
            logit_softcap_n(cuda, p1_logits, ctx.final_logit_softcap, total_p1)?;
        }
        if out_rows != plan.eff_vocab {
            let p1_packed = s
                .p1_packed
                .as_mut()
                .ok_or_else(|| shape("dspine2", "missing p1_packed"))?;
            copy_strided_rows(
                cuda,
                p1_packed,
                p1_logits,
                plan.n,
                plan.eff_vocab,
                out_rows,
                0,
            )?;
            batch_topk_logits(
                cuda,
                p1_packed,
                &mut s.cand_ids,
                &mut s.cand_vals,
                plan.n,
                plan.eff_vocab,
                plan.k_cand,
            )?;
        } else {
            batch_topk_logits(
                cuda,
                p1_logits,
                &mut s.cand_ids,
                &mut s.cand_vals,
                plan.n,
                plan.eff_vocab,
                plan.k_cand,
            )?;
        }
        Ok(())
    }

    fn finish_pass1_shortlist_host(
        &mut self,
        cuda: &Cuda,
        plan: &Pass1Plan<'_>,
    ) -> Result<(), DeviceError> {
        let s = &mut self.scratch;
        if let Some(screen) = plan.screen {
            let screen_k = SCREEN_PASS1_TOPK.min(screen.rows()).max(plan.k_cand);
            let screen_ids = s
                .screen_ids
                .as_ref()
                .ok_or_else(|| shape("dspine2", "missing screen_ids"))?;
            let local_idx = s
                .screen_local_idx
                .as_ref()
                .ok_or_else(|| shape("dspine2", "missing screen_local_idx"))?;
            s.screen_ids_host.resize(plan.n * screen_k, 0);
            s.screen_local_host.resize(plan.n * plan.k_cand, 0);
            screen_ids.download_i32_prefix(cuda, &mut s.screen_ids_host)?;
            local_idx.download_i32_prefix(cuda, &mut s.screen_local_host)?;
            for r in 0..plan.n {
                for j in 0..plan.k_cand {
                    let loc = s.screen_local_host[r * plan.k_cand + j] as usize;
                    s.cand_ids_host[r * plan.k_cand + j] = s.screen_ids_host[r * screen_k + loc];
                }
            }
            s.cand_ids
                .upload_i32_prefix(cuda, &s.cand_ids_host[..plan.n * plan.k_cand])?;
            return Ok(());
        }
        s.cand_ids
            .download_i32_prefix(cuda, &mut s.cand_ids_host[..plan.n * plan.k_cand])?;
        Ok(())
    }

    fn run_stage12_and_pass1_gpu(
        &mut self,
        ctx: &SidecarTargetCtx<'_>,
        cuda: &Cuda,
        valid: bool,
        has_prefix: bool,
        plan: &Pass1Plan<'_>,
    ) -> Result<(), DeviceError> {
        let n = plan.n;
        let gemm = Gemm::new(cuda, ctx.blas, ctx.mma_terms);
        let hidden = self.hidden;
        let eps = self.rms_epsilon;
        let n_aux = self.aux_slot_target_layers.len();
        let n_taps = n_aux + 1;

        // Stage 1: Entry & slot init + per-layer context injection.
        {
            let s = &mut self.scratch;
            s.gemm.reuse = QuantReuse::default();

            if valid {
                for i in 0..n_aux {
                    let src_i = self.aux_prev.view(i * hidden, hidden)?;
                    let mut dst_i = s.aux_normed.view(i * hidden, hidden)?;
                    rmsnorm(cuda, &mut dst_i, &src_i, &self.aux_norms[i], eps)?;
                }
                gemm.project(
                    Op::Down,
                    &mut s.gemm,
                    &self.aux_down,
                    &s.aux_normed,
                    &mut s.aux_lat,
                    1,
                )?;
                silu_f32_in_place_n(cuda, &mut s.aux_lat, self.aux_rank)?;
                gemm.project(
                    Op::GateUp,
                    &mut s.gemm,
                    &self.aux_up,
                    &s.aux_lat,
                    &mut s.h_fused,
                    1,
                )?;
                add_vectors_n(cuda, &mut s.h_fused, &self.h_prev, hidden)?;
            } else {
                scale_f32_in_place(cuda, &mut s.h_fused, 0.0)?;
            }

            if valid {
                rms_concat_pair_weighted_f32(
                    cuda,
                    &mut s.pair_cat,
                    &s.raw_e,
                    &s.h_fused,
                    &self.mtp_enorm,
                    &self.mtp_hnorm,
                    eps,
                    1,
                    hidden,
                )?;
                let mut h0 = s.h.view(0, hidden)?;
                gemm.project(
                    Op::GateUp,
                    &mut s.gemm,
                    &self.mtp_eh_proj,
                    &s.pair_cat,
                    &mut h0,
                    1,
                )?;
                if let Some(gate) = &self.mtp_gate_post {
                    mul_broadcast(cuda, &mut h0, gate, 1, hidden)?;
                }
                add_vectors_n(cuda, &mut h0, &s.raw_e, hidden)?;
            } else {
                copy_d2d(cuda, &s.h, 0, &s.raw_e, 0, hidden)?;
            }

            let n_rest = n - 1;
            if n_rest > 0 {
                rms_concat_pair_weighted_f32(
                    cuda,
                    &mut s.pair_cat,
                    &s.raw_e,
                    &s.h_fused,
                    &self.si_enorm,
                    &self.si_hnorm,
                    eps,
                    1,
                    hidden,
                )?;
                gemm.project(
                    Op::Down,
                    &mut s.gemm,
                    &self.si_down,
                    &s.pair_cat,
                    &mut s.si_lat,
                    1,
                )?;
                silu_f32_in_place_n(cuda, &mut s.si_lat, self.n_slots_rest * self.slot_rank)?;
                for j in 0..n_rest {
                    let lat_j = s.si_lat.view(j * self.slot_rank, self.slot_rank)?;
                    let mut up_j = s.si_up.view(j * hidden, hidden)?;
                    gemm.project(
                        Op::GateUp,
                        &mut s.gemm,
                        &self.slot_init_up_t[j],
                        &lat_j,
                        &mut up_j,
                        1,
                    )?;
                }
                let mut h_rest = s.h.view(hidden, n_rest * hidden)?;
                slot_init_assemble_f32(
                    cuda,
                    &mut h_rest,
                    &s.raw_e,
                    &self.slot_embed,
                    &s.si_up,
                    eps,
                    n_rest,
                    hidden,
                )?;
            }

            if valid {
                if n_taps < 6 {
                    scale_f32_in_place(cuda, &mut s.taps6, 0.0)?;
                }
                copy_d2d(cuda, &s.taps6, 0, &self.aux_prev, 0, n_aux * hidden)?;
                copy_d2d(cuda, &s.taps6, n_aux * hidden, &self.h_prev, 0, hidden)?;
                let taps_view = s.taps6.view(0, n_taps * hidden)?;
                gemm.project(
                    Op::Embed,
                    &mut s.gemm,
                    &self.context_proj,
                    &taps_view,
                    &mut s.proj_ctx,
                    1,
                )?;
                if n_taps <= 6 {
                    weighted_sum_taps6_f32(
                        cuda,
                        &mut s.fused_taps,
                        &self.layer_fusion_weights6,
                        &s.taps6,
                        self.num_layers,
                        hidden,
                        false,
                    )?;
                } else {
                    scale_f32_in_place(cuda, &mut s.fused_taps, 0.0)?;
                    for l in 0..self.num_layers {
                        let mut dst = s.fused_taps.view(l * hidden, hidden)?;
                        for t in 0..n_taps {
                            let w = self.fusion_probs_host[l * n_taps + t];
                            let tap_t = s.taps6.view(t * hidden, hidden)?;
                            crate::scale_add(cuda, &mut dst, &tap_t, w)?;
                        }
                    }
                }
                for (l, layer) in self.layers.iter().enumerate() {
                    let fused_l = s.fused_taps.view(l * hidden, hidden)?;
                    add2(cuda, &mut s.raw_ctx, &s.proj_ctx, &fused_l, hidden)?;
                    rmsnorm(cuda, &mut s.ctx_n, &s.raw_ctx, &self.context_norm, eps)?;
                    let mut delta_l = s.ctx_deltas.view(l * hidden, hidden)?;
                    gemm.project(
                        Op::Embed,
                        &mut s.gemm,
                        &layer.ctx_inject_proj,
                        &s.ctx_n,
                        &mut delta_l,
                        1,
                    )?;
                    if let Some(gate) = &layer.ctx_inject_gate_post {
                        mul_broadcast(cuda, &mut delta_l, gate, 1, hidden)?;
                    }
                }
            }
        }

        // Stage 2: Trunk layers.
        let qsa_q_dim = self.qsa_heads * self.qsa_hd;
        let qsa_kv_dim = self.qsa_kv_heads * self.qsa_hd;
        let qsa_scale = (self.qsa_hd as f32).sqrt().recip();
        let rotary_half = self.qsa_rotary_dim / 2;

        for l in 0..self.num_layers {
            let qsa_slot = self.qsa_slot_for_target(self.layers[l].qsa_target_layer);
            let layer = &self.layers[l];
            let s = &mut self.scratch;

            if valid {
                let delta_l = s.ctx_deltas.view(l * hidden, hidden)?;
                add_bias_rows(cuda, &mut s.h, &delta_l, n, hidden)?;
            }

            rmsnorm_rows(
                cuda,
                &mut s.hn,
                &s.h,
                &layer.input_layernorm,
                eps,
                hidden,
                n,
            )?;
            gemm.project(
                Op::QkvProj,
                &mut s.gemm,
                &layer.attn_conv.kernel_projection,
                &s.hn,
                &mut s.attn_dyn,
                n,
            )?;
            let dyn_elems = n * 4 * (hidden / self.conv_group_size);
            grouped_dynamic_conv2(
                cuda,
                &*s.hn.view(0, n * hidden)?,
                &layer.attn_conv.base_kernel,
                &*s.attn_dyn.view(0, dyn_elems)?,
                &mut *s.hn_conv.view(0, n * hidden)?,
                n,
                hidden,
                self.conv_group_size,
                0,
            )?;

            // QSA reader.
            let qr = &layer.qsa_reader;
            gemm.project(
                Op::QkvProj,
                &mut s.gemm,
                &qr.q_proj,
                &s.hn_conv,
                &mut s.qg,
                n,
            )?;
            gemm.project_again(
                Op::QkvProj,
                &mut s.gemm,
                &qr.k_proj,
                &s.hn_conv,
                &mut s.k,
                n,
            )?;
            gemm.project_again(
                Op::QkvProj,
                &mut s.gemm,
                &qr.v_proj,
                &s.hn_conv,
                &mut s.v,
                n,
            )?;
            split_q_gate(
                cuda,
                &mut s.q,
                &mut s.gate,
                &s.qg,
                n,
                self.qsa_heads,
                self.qsa_hd,
                true,
            )?;
            rms_norm_unit_offset_in_place(
                cuda,
                &mut s.q,
                &qr.q_norm,
                eps,
                true,
                n,
                self.qsa_heads,
                self.qsa_hd,
            )?;
            apply_rope_rows_dev(
                cuda,
                &mut s.q,
                &self.qsa_inv_freq,
                &self.pos_dev,
                0,
                1.0,
                self.qsa_hd,
                rotary_half,
                self.qsa_heads,
                n,
            )?;
            q_scale_unit_offset_in_place(
                cuda,
                &mut s.q,
                &qr.q_scale,
                n,
                self.qsa_heads,
                self.qsa_hd,
            )?;
            rms_norm_unit_offset_in_place(
                cuda,
                &mut s.k,
                &qr.k_norm,
                eps,
                true,
                n,
                self.qsa_kv_heads,
                self.qsa_hd,
            )?;
            apply_rope_rows_dev(
                cuda,
                &mut s.k,
                &self.qsa_inv_freq,
                &self.pos_dev,
                0,
                1.0,
                self.qsa_hd,
                rotary_half,
                self.qsa_kv_heads,
                n,
            )?;

            let target_kv = Self::qsa_target_kv(ctx, layer.qsa_target_layer, qsa_kv_dim)?;
            let (prefix, prefix_len_dev) = if has_prefix {
                (prefix_kv_view(target_kv)?, Some(&self.pos_dev))
            } else {
                (SigmaPrefixKv::None, None)
            };
            let (sparse_indices, sparse_len) = match qsa_slot {
                Some(slot) if self.has_qsa_selected[slot] && self.qsa_selected_len[slot] > 0 => (
                    self.qsa_selected[slot].as_ref(),
                    self.qsa_selected_len[slot],
                ),
                _ => (None, 0),
            };
            sigma_block_attention_ext(
                cuda,
                SigmaBlockAttnExtArgs {
                    q: &s.q,
                    k_blk: &s.k,
                    v_blk: &s.v,
                    prefix,
                    out: &mut s.attn_out,
                    block_len: n,
                    prefix_len: 0,
                    prefix_len_dev,
                    sink_logits: Some(&qr.sink_logits),
                    sparse_indices,
                    sparse_len,
                    guided: false,
                    causal_in_block: true,
                    ring: target_kv.ring,
                    kv_stride: target_kv.kv_stride,
                    head_dim: self.qsa_hd,
                    n_head: self.qsa_heads,
                    kv_heads: self.qsa_kv_heads,
                    scale: qsa_scale,
                    softcap: 0.0,
                    window: 0,
                },
            )?;
            mul_sigmoid_f32(cuda, &mut s.attn_out, &s.gate, n * qsa_q_dim)?;
            gemm.project(
                Op::OProj,
                &mut s.gemm,
                &qr.o_proj,
                &s.attn_out,
                &mut s.ao,
                n,
            )?;
            if self.qsa_use_qo_adapter
                && let (Some(ad_down), Some(ad_up)) = (&qr.o_adapt_down, &qr.o_adapt_up)
            {
                gemm.project(
                    Op::OProj,
                    &mut s.gemm,
                    ad_down,
                    &s.ao,
                    &mut s.o_adapt_lat,
                    n,
                )?;
                silu_f32_in_place_n(cuda, &mut s.o_adapt_lat, n * qr.o_adapt_rank)?;
                gemm.project(
                    Op::OProj,
                    &mut s.gemm,
                    ad_up,
                    &s.o_adapt_lat,
                    &mut s.o_adapt_out,
                    n,
                )?;
                add_vectors_n(cuda, &mut s.ao, &s.o_adapt_out, n * hidden)?;
            }

            // GDN reader.
            if let Some(gdn) = &layer.gdn_reader {
                let (rec_state, bnd_x, bnd_mask) = Self::gdn_target_refs(ctx, gdn.target_layer)?;
                let gdn_k_dim = gdn.k_heads * gdn.head_dim;
                let gdn_v_dim = gdn.v_heads * gdn.head_dim;
                let gdn_scale = (gdn.head_dim as f32).sqrt().recip();

                gemm.project(
                    Op::QkvProj,
                    &mut s.gemm,
                    &gdn.q_proj,
                    bnd_x,
                    &mut s.gdn_bnd_q,
                    3,
                )?;
                if gdn.mode == GdnReaderMode::InblockWy {
                    let kv_proj = gdn
                        .kv_proj
                        .as_ref()
                        .ok_or_else(|| shape("dspine2", "missing gdn kv_proj"))?;
                    gemm.project_again(
                        Op::QkvProj,
                        &mut s.gemm,
                        kv_proj,
                        bnd_x,
                        &mut s.gdn_bnd_kv,
                        3,
                    )?;
                }

                gemm.project(
                    Op::QkvProj,
                    &mut s.gemm,
                    &gdn.q_proj,
                    &s.hn_conv,
                    &mut s.gdn_blk_q,
                    n,
                )?;
                if gdn.mode == GdnReaderMode::InblockWy {
                    let kv_proj = gdn
                        .kv_proj
                        .as_ref()
                        .ok_or_else(|| shape("dspine2", "missing gdn kv_proj"))?;
                    let in_a = gdn
                        .in_proj_a
                        .as_ref()
                        .ok_or_else(|| shape("dspine2", "missing gdn in_proj_a"))?;
                    let in_b = gdn
                        .in_proj_b
                        .as_ref()
                        .ok_or_else(|| shape("dspine2", "missing gdn in_proj_b"))?;
                    gemm.project_again(
                        Op::QkvProj,
                        &mut s.gemm,
                        kv_proj,
                        &s.hn_conv,
                        &mut s.gdn_blk_kv,
                        n,
                    )?;
                    gemm.project_again(
                        Op::QkvProj,
                        &mut s.gemm,
                        in_a,
                        &s.hn_conv,
                        &mut s.gdn_a,
                        n,
                    )?;
                    gemm.project_again(
                        Op::QkvProj,
                        &mut s.gemm,
                        in_b,
                        &s.hn_conv,
                        &mut s.gdn_b,
                        n,
                    )?;
                }
                gemm.project_again(
                    Op::QkvProj,
                    &mut s.gemm,
                    &gdn.in_proj_z,
                    &s.hn_conv,
                    &mut s.gdn_z,
                    n,
                )?;

                gdn_boundary_conv4(
                    cuda,
                    &mut s.gdn_q,
                    &s.gdn_bnd_q,
                    &s.gdn_blk_q,
                    &gdn.conv_q_weight,
                    bnd_mask,
                    n,
                    gdn_k_dim,
                    gdn.k_heads,
                )?;

                match gdn.mode {
                    GdnReaderMode::Readonly => {
                        gdn_readonly(
                            cuda,
                            &mut s.gdn_o_lin,
                            &s.gdn_q,
                            rec_state,
                            gdn_scale,
                            n,
                            gdn_k_dim,
                            gdn.head_dim,
                            gdn.head_dim,
                            gdn.v_heads,
                            gdn.k_heads,
                        )?;
                    }
                    GdnReaderMode::InblockWy => {
                        let conv_kv_w = gdn
                            .conv_kv_weight
                            .as_ref()
                            .ok_or_else(|| shape("dspine2", "missing gdn conv_kv_weight"))?;
                        let a_log = gdn
                            .a_log
                            .as_ref()
                            .ok_or_else(|| shape("dspine2", "missing gdn A_log"))?;
                        let dt_bias = gdn
                            .dt_bias
                            .as_ref()
                            .ok_or_else(|| shape("dspine2", "missing gdn dt_bias"))?;
                        let gdn_kv_dim = gdn_k_dim + gdn_v_dim;
                        gdn_boundary_conv4(
                            cuda,
                            &mut s.gdn_kv_conv,
                            &s.gdn_bnd_kv,
                            &s.gdn_blk_kv,
                            conv_kv_w,
                            bnd_mask,
                            n,
                            gdn_kv_dim,
                            gdn.k_heads,
                        )?;
                        gdn_inblock_wy_packed_kv(
                            cuda,
                            &mut s.gdn_o_lin,
                            &s.gdn_q,
                            &s.gdn_kv_conv,
                            &s.gdn_a,
                            &s.gdn_b,
                            a_log,
                            dt_bias,
                            rec_state,
                            gdn_scale,
                            n,
                            gdn_k_dim,
                            gdn.head_dim,
                            gdn.head_dim,
                            gdn.v_heads,
                            gdn.k_heads,
                        )?;
                    }
                    GdnReaderMode::None => unreachable!(),
                }
                dspine_group_rmsnorm_gated(
                    cuda,
                    &mut s.gdn_normed,
                    &s.gdn_o_lin,
                    &s.gdn_z,
                    &gdn.norm,
                    eps,
                    n,
                    gdn.head_dim,
                    gdn.v_heads,
                    true,
                )?;
                gemm.project(
                    Op::OProj,
                    &mut s.gemm,
                    &gdn.out_proj,
                    &s.gdn_normed,
                    &mut s.gdn_out,
                    n,
                )?;
                if let Some(sc) = &gdn.base_scale_post {
                    mul_broadcast(cuda, &mut s.gdn_out, sc, n, hidden)?;
                }
                add_vectors_n(cuda, &mut s.ao, &s.gdn_out, n * hidden)?;
            }

            let dyn_elems = n * 4 * (hidden / self.conv_group_size);
            grouped_dynamic_conv2(
                cuda,
                &*s.ao.view(0, n * hidden)?,
                &layer.attn_conv.base_kernel,
                &*s.attn_dyn.view(0, dyn_elems)?,
                &mut *s.attn_finish.view(0, n * hidden)?,
                n,
                hidden,
                self.conv_group_size,
                1,
            )?;
            add_vectors_n(cuda, &mut s.h, &s.attn_finish, n * hidden)?;

            // Token Spine bridge (pre-MLP).
            if let Some(bridge) = &self.bridge
                && let Some(hop_idx) = bridge.hop_layers.iter().position(|&hl| hl == l)
            {
                let hop = &bridge.hops[hop_idx];
                let n_logit = n - 1;
                if n_logit > 0 {
                    rmsnorm_rows(
                        cuda,
                        &mut s.bridge_rn,
                        &s.h,
                        &hop.read_norm,
                        eps,
                        hidden,
                        n_logit,
                    )?;
                    gemm.project(
                        Op::GateUp,
                        &mut s.gemm,
                        &hop.read_gate,
                        &s.bridge_rn,
                        &mut s.bridge_rg,
                        n_logit,
                    )?;
                    gemm.project_again(
                        Op::Down,
                        &mut s.gemm,
                        &hop.read_down,
                        &s.bridge_rn,
                        &mut s.bridge_rd,
                        n_logit,
                    )?;
                    silu_mul_n(
                        cuda,
                        &mut s.bridge_r_act,
                        &s.bridge_rg,
                        &s.bridge_rd,
                        n_logit * bridge.trans_rank,
                    )?;
                    gemm.project(
                        Op::GateUp,
                        &mut s.gemm,
                        &hop.read_up,
                        &s.bridge_r_act,
                        &mut s.bridge_r_delta,
                        n_logit,
                    )?;
                    if let Some(sc) = hop.read_res_scale_post {
                        scale_f32_in_place_n(cuda, &mut s.bridge_r_delta, sc, n_logit * hidden)?;
                    }
                    add2(
                        cuda,
                        &mut s.bridge_q_trans,
                        &s.bridge_rn,
                        &s.bridge_r_delta,
                        n_logit * hidden,
                    )?;
                    if let Some(lm_core) = &bridge.lm_core {
                        gemm.project(
                            Op::LmHead,
                            &mut s.gemm,
                            lm_core,
                            &s.bridge_q_trans,
                            &mut s.bridge_core_logits,
                            n_logit,
                        )?;
                    } else {
                        let tiled = bridge
                            .core_ids_tiled
                            .as_ref()
                            .ok_or_else(|| shape("bridge", "missing core_ids_tiled"))?;
                        let gw = resident_to_gather_weight(ctx.output, plan.eff_vocab)?;
                        lm_head_gather_dot(
                            cuda,
                            gw,
                            &s.bridge_q_trans,
                            tiled,
                            &mut s.bridge_core_logits,
                            n_logit,
                            bridge.k_core,
                            hidden,
                            1.0,
                            0.0,
                        )?;
                    }
                    let emb_core = bridge
                        .emb_core
                        .as_ref()
                        .ok_or_else(|| shape("bridge", "missing emb_core"))?;
                    bridge_topm_embed(
                        cuda,
                        &mut s.bridge_e_in,
                        &s.bridge_core_logits,
                        emb_core,
                        Some(&s.raw_e),
                        bridge.raw_inv_temp[hop_idx],
                        n_logit,
                        bridge.k_core,
                        hidden,
                        bridge.top_m,
                    )?;
                } else {
                    copy_d2d(cuda, &s.bridge_e_in, 0, &s.raw_e, 0, hidden)?;
                }

                rmsnorm_rows(
                    cuda,
                    &mut s.bridge_h_normed,
                    &s.h,
                    &hop.state_norm,
                    eps,
                    hidden,
                    n,
                )?;
                rmsnorm_rows(
                    cuda,
                    &mut s.bridge_e_normed,
                    &s.bridge_e_in,
                    &hop.emb_norm,
                    eps,
                    hidden,
                    n,
                )?;
                gemm.project(
                    Op::QkvProj,
                    &mut s.gemm,
                    &bridge.pfx_q,
                    &s.bridge_h_normed,
                    &mut s.bridge_q,
                    n,
                )?;
                gemm.project(
                    Op::QkvProj,
                    &mut s.gemm,
                    &bridge.pfx_k,
                    &s.bridge_e_normed,
                    &mut s.bridge_k,
                    n,
                )?;
                gemm.project_again(
                    Op::QkvProj,
                    &mut s.gemm,
                    &bridge.pfx_v,
                    &s.bridge_e_normed,
                    &mut s.bridge_v,
                    n,
                )?;
                let sp_scale = (bridge.head_dim as f32).sqrt().recip();
                bridge_alibi_cross_attn(
                    cuda,
                    &mut s.bridge_ctx,
                    &s.bridge_q,
                    &s.bridge_k,
                    &s.bridge_v,
                    &bridge.alibi_slopes,
                    sp_scale,
                    n,
                    bridge.num_heads,
                    bridge.head_dim,
                )?;
                gemm.project(
                    Op::OProj,
                    &mut s.gemm,
                    &hop.write_proj,
                    &s.bridge_ctx,
                    &mut s.bridge_u,
                    n,
                )?;
                bridge_rms_writeback(
                    cuda,
                    &mut s.h,
                    &s.bridge_u,
                    bridge.write_scales[hop_idx],
                    BRIDGE_RMS_FLOOR,
                    n,
                    hidden,
                )?;
            }

            // MLP sublayer.
            rmsnorm_rows(
                cuda,
                &mut s.hn,
                &s.h,
                &layer.post_attention_layernorm,
                eps,
                hidden,
                n,
            )?;
            gemm.project(
                Op::GateUp,
                &mut s.gemm,
                &layer.mlp_conv.kernel_projection,
                &s.hn,
                &mut s.mlp_dyn,
                n,
            )?;
            let dyn_elems = n * 4 * (hidden / self.conv_group_size);
            grouped_dynamic_conv2(
                cuda,
                &*s.hn.view(0, n * hidden)?,
                &layer.mlp_conv.base_kernel,
                &*s.mlp_dyn.view(0, dyn_elems)?,
                &mut *s.hn_conv.view(0, n * hidden)?,
                n,
                hidden,
                self.conv_group_size,
                0,
            )?;
            gemm.project(
                Op::GateUp,
                &mut s.gemm,
                &layer.mlp_gate,
                &s.hn_conv,
                &mut s.mlp_gate,
                n,
            )?;
            gemm.project_again(
                Op::GateUp,
                &mut s.gemm,
                &layer.mlp_up,
                &s.hn_conv,
                &mut s.mlp_up,
                n,
            )?;
            silu_mul_n(cuda, &mut s.mlp_act, &s.mlp_gate, &s.mlp_up, n * self.inter)?;
            gemm.project(
                Op::Down,
                &mut s.gemm,
                &layer.mlp_down,
                &s.mlp_act,
                &mut s.mo,
                n,
            )?;
            grouped_dynamic_conv2(
                cuda,
                &*s.mo.view(0, n * hidden)?,
                &layer.mlp_conv.base_kernel,
                &*s.mlp_dyn.view(0, dyn_elems)?,
                &mut *s.mlp_finish.view(0, n * hidden)?,
                n,
                hidden,
                self.conv_group_size,
                1,
            )?;
            add_vectors_n(cuda, &mut s.h, &s.mlp_finish, n * hidden)?;
        }

        // Final norm -> h_raw.
        rmsnorm_rows(
            cuda,
            &mut self.scratch.h_raw,
            &self.scratch.h,
            &self.norm,
            eps,
            hidden,
            n,
        )?;

        self.run_pass1_shortlist_gpu(ctx, cuda, plan)
    }

    fn draft_inner(
        &mut self,
        ctx: &SidecarTargetCtx<'_>,
        anchor: u32,
        n: usize,
        mut sample_candidates: Option<&mut super::sidecar::SampleCandidateFn<'_>>,
    ) -> Result<Vec<i32>, DeviceError> {
        let n = n.min(self.num_proposals);
        if n == 0 {
            return Ok(Vec::new());
        }
        let cuda = ctx.cuda;
        let hidden = self.hidden;
        let eps = self.rms_epsilon;
        let valid = self.has_prev_state && ctx.target_pos > 0;
        let has_prefix = ctx.target_pos > 0;
        let eff_vocab = if ctx.unpadded_vocab_size > 0 && ctx.unpadded_vocab_size <= ctx.output.rows
        {
            ctx.unpadded_vocab_size
        } else {
            ctx.output.rows
        };
        let k_cand = self.pass1_topk_cand.min(eff_vocab);
        let head_scale = branch_scale(ctx.lm_head_multiplier);
        let screen = Self::eligible_screen(ctx, hidden, k_cand, eff_vocab, head_scale);
        let plan = Pass1Plan {
            n,
            eff_vocab,
            k_cand,
            head_scale,
            screen,
        };

        if let Some(bridge) = self.bridge.as_mut() {
            bridge.ensure_core_tables(ctx, hidden, self.num_proposals.saturating_sub(1))?;
        }
        self.ensure_pass1_buffers(cuda, ctx.output.rows, &plan)?;

        let target_pos_i32 = i32::try_from(ctx.target_pos)
            .map_err(|_| shape("dspine2", "target_pos overflows i32"))?;
        self.pos_dev
            .upload_bytes_at(cuda, 0, &target_pos_i32.to_le_bytes())?;
        embed_token_f32(
            ctx,
            anchor,
            &mut self.host_embed_row,
            &mut self.scratch.raw_e,
        )?;

        let use_graphs = self.allow_graphs
            && cuda.profile_handle().is_none()
            && !mantle_engine::profile::enabled()
            && graphs_env_enabled(std::env::var("MANTLE_CUDA_GRAPHS").ok().as_deref());

        if use_graphs {
            let key = self.build_graph_key(ctx, valid, has_prefix, &plan)?;
            let mut graphs =
                std::mem::replace(&mut self.graphs, BoundedGraphs::new(DSPINE2_GRAPH_CAP));
            let run_res: Result<(), DeviceError> = (|| {
                if let Some(exec) = graphs.get(&key) {
                    match exec.launch(cuda) {
                        Ok(()) => return Ok(()),
                        Err(error) => {
                            eprintln!(
                                "CUDA dspine2 graph replay disabled, using direct launches: {error}"
                            );
                            self.allow_graphs = false;
                            graphs.execs.clear();
                            graphs.order.clear();
                            return self
                                .run_stage12_and_pass1_gpu(ctx, cuda, valid, has_prefix, &plan);
                        }
                    }
                }
                let mut direct = |launch_cuda: &Cuda| {
                    self.run_stage12_and_pass1_gpu(ctx, launch_cuda, valid, has_prefix, &plan)
                };
                match capture_graph(cuda, &mut direct) {
                    Ok(exec) => match exec.launch(cuda) {
                        Ok(()) => {
                            graphs.insert(key, exec);
                            Ok(())
                        }
                        Err(error) => {
                            drop(exec);
                            eprintln!(
                                "CUDA dspine2 graph replay disabled, using direct launches: {error}"
                            );
                            self.allow_graphs = false;
                            self.run_stage12_and_pass1_gpu(ctx, cuda, valid, has_prefix, &plan)
                        }
                    },
                    Err(reason) => {
                        eprintln!(
                            "CUDA dspine2 graph replay disabled, using direct launches: {reason}"
                        );
                        self.allow_graphs = false;
                        self.run_stage12_and_pass1_gpu(ctx, cuda, valid, has_prefix, &plan)
                    }
                }
            })();
            self.graphs = graphs;
            run_res?;
        } else {
            self.run_stage12_and_pass1_gpu(ctx, cuda, valid, has_prefix, &plan)?;
        }

        self.finish_pass1_shortlist_host(cuda, &plan)?;

        let gemm = Gemm::new(cuda, ctx.blas, ctx.mma_terms);
        let gw = resident_to_gather_weight(ctx.output, eff_vocab)?;
        let mut proposed = Vec::with_capacity(n);
        let mut cur = anchor;
        let mut cands_buf = Vec::new();
        let s = &mut self.scratch;
        s.gemm.reuse = QuantReuse::default();

        for step in 0..n {
            embed_token_f32(ctx, cur, &mut self.host_embed_row, &mut s.cur_emb)?;
            copy_d2d(cuda, &s.tail_h, 0, &s.h_raw, step * hidden, hidden)?;
            rms_concat_pair_weighted_f32(
                cuda,
                &mut s.tail_cat,
                &s.tail_h,
                &s.cur_emb,
                &self.tail_h_norm,
                &self.tail_embed_norm,
                eps,
                1,
                hidden,
            )?;
            gemm.project(
                Op::GateUp,
                &mut s.gemm,
                &self.tail_gate_proj,
                &s.tail_cat,
                &mut s.tail_gate,
                1,
            )?;
            gemm.project(
                Op::GateUp,
                &mut s.gemm,
                &self.tail_up_proj,
                &s.tail_cat,
                &mut s.tail_up,
                1,
            )?;
            silu_mul_n(
                cuda,
                &mut s.tail_act,
                &s.tail_gate,
                &s.tail_up,
                self.tail_inter,
            )?;
            gemm.project(
                Op::Down,
                &mut s.gemm,
                &self.tail_down_proj,
                &s.tail_act,
                &mut s.tail_delta,
                1,
            )?;
            add2(cuda, &mut s.tail_x, &s.tail_h, &s.tail_delta, hidden)?;

            let cand_s = s.cand_ids.view(step * k_cand, k_cand)?;
            lm_head_gather_dot(
                cuda,
                gw,
                &s.tail_x,
                &cand_s,
                &mut s.pass2_scores,
                1,
                k_cand,
                hidden,
                head_scale,
                ctx.final_logit_softcap,
            )?;

            let tok = if let Some(sampler) = sample_candidates.as_deref_mut() {
                s.pass2_scores
                    .download_f32_prefix(cuda, &mut s.pass2_scores_host[..k_cand])?;
                cands_buf.clear();
                for (&id, &logit) in s.cand_ids_host[step * k_cand..(step + 1) * k_cand]
                    .iter()
                    .zip(&s.pass2_scores_host[..k_cand])
                {
                    if id >= 0 {
                        cands_buf.push((id as usize, logit));
                    }
                }
                sampler(&cands_buf)
            } else {
                argmax_into_n(cuda, &s.pass2_scores, k_cand, &mut s.best_local_idx)?;
                let mut idx = [0i32; 1];
                s.best_local_idx.download_i32_prefix(cuda, &mut idx)?;
                s.cand_ids_host[step * k_cand + idx[0] as usize]
            };
            if tok < 0 {
                return Err(shape("dspine2", format!("sampled invalid token {tok}")));
            }
            cur = tok as u32;
            proposed.push(tok);
        }

        Ok(proposed)
    }
}

impl DeviceSidecarDrafter for DeviceDSpine2 {
    fn kind_name(&self) -> &'static str {
        "dspine2"
    }

    fn block_size(&self) -> usize {
        self.block_size
    }

    fn max_draft_tokens(&self) -> usize {
        self.num_proposals
    }

    fn position(&self) -> usize {
        self.pos
    }

    fn vram_bytes(&self) -> usize {
        let mut total = self.qsa_inv_freq.byte_len()
            + self
                .aux_norms
                .iter()
                .map(DeviceBuffer::byte_len)
                .sum::<usize>()
            + res_bytes(&self.aux_down)
            + res_bytes(&self.aux_up)
            + self.mtp_enorm.byte_len()
            + self.mtp_hnorm.byte_len()
            + res_bytes(&self.mtp_eh_proj)
            + self
                .mtp_gate_post
                .as_ref()
                .map_or(0, DeviceBuffer::byte_len)
            + self.si_enorm.byte_len()
            + self.si_hnorm.byte_len()
            + res_bytes(&self.si_down)
            + self.slot_init_up_t.iter().map(res_bytes).sum::<usize>()
            + self.slot_embed.byte_len()
            + res_bytes(&self.context_proj)
            + self.context_norm.byte_len()
            + self.layer_fusion_weights6.byte_len()
            + self.norm.byte_len()
            + self
                .layers
                .iter()
                .map(DeviceDSpine2Layer::byte_len)
                .sum::<usize>()
            + self.bridge.as_ref().map_or(0, DeviceBridge::byte_len)
            + self.tail_h_norm.byte_len()
            + self.tail_embed_norm.byte_len()
            + res_bytes(&self.tail_gate_proj)
            + res_bytes(&self.tail_up_proj)
            + res_bytes(&self.tail_down_proj)
            + self.h_prev.byte_len()
            + self.aux_prev.byte_len()
            + self.pos_dev.byte_len()
            + self.scratch.byte_len();
        for buf in self
            .qsa_selected
            .iter()
            .chain(self.verify_aux_prev.iter())
            .chain(self.verify_qsa_selected.iter())
            .flatten()
        {
            total += buf.byte_len();
        }
        if let Some(b) = &self.verify_final_hidden {
            total += b.byte_len();
        }
        total
    }

    fn tap_spec(&self) -> &SidecarTapSpec {
        &self.tap_spec
    }

    fn on_target_commit(
        &mut self,
        ctx: &SidecarTargetCtx<'_>,
        taps: &SidecarCapturedTaps<'_>,
    ) -> Result<(), DeviceError> {
        if taps.seq_len == 0 {
            return Err(shape("dspine2", "on_target_commit requires seq_len >= 1"));
        }
        let hidden = self.hidden;
        let last = taps.seq_len - 1;
        let final_hidden = taps
            .final_hidden
            .ok_or_else(|| shape("dspine2", "missing final_hidden tap"))?;
        final_hidden.require_len(taps.seq_len * hidden, "dspine2 final_hidden")?;
        copy_d2d(
            ctx.cuda,
            &self.h_prev,
            0,
            final_hidden,
            last * hidden,
            hidden,
        )?;

        for (slot, &target_layer) in self.aux_slot_target_layers.iter().enumerate() {
            let (_, buf) = taps
                .aux_prev_taps
                .iter()
                .find(|(l, _)| *l == target_layer)
                .ok_or_else(|| {
                    shape(
                        "dspine2",
                        format!("missing aux_prev tap for target layer {target_layer}"),
                    )
                })?;
            buf.require_len(taps.seq_len * hidden, "dspine2 aux_prev")?;
            copy_d2d(
                ctx.cuda,
                &self.aux_prev,
                slot * hidden,
                buf,
                last * hidden,
                hidden,
            )?;
        }

        self.commit_qsa_indices(ctx.cuda, taps)?;
        self.pos = taps.start_pos + taps.seq_len;
        self.has_prev_state = true;
        self.verify_len = 0;
        Ok(())
    }

    fn on_verify_taps(
        &mut self,
        ctx: &SidecarTargetCtx<'_>,
        taps: &SidecarCapturedTaps<'_>,
    ) -> Result<(), DeviceError> {
        if taps.seq_len == 0 {
            return Err(shape("dspine2", "on_verify_taps requires seq_len >= 1"));
        }
        let hidden = self.hidden;
        let need = taps.seq_len * hidden;
        let final_hidden = taps
            .final_hidden
            .ok_or_else(|| shape("dspine2", "missing final_hidden verify tap"))?;
        final_hidden.require_len(need, "dspine2 verify final_hidden")?;
        let dst_final = ensure_f32_buf(ctx.cuda, &mut self.verify_final_hidden, need)?;
        copy_d2d(ctx.cuda, dst_final, 0, final_hidden, 0, need)?;

        for (slot, &target_layer) in self.aux_slot_target_layers.iter().enumerate() {
            let (_, buf) = taps
                .aux_prev_taps
                .iter()
                .find(|(l, _)| *l == target_layer)
                .ok_or_else(|| {
                    shape(
                        "dspine2",
                        format!("missing verify aux_prev tap for target layer {target_layer}"),
                    )
                })?;
            buf.require_len(need, "dspine2 verify aux_prev")?;
            let dst = ensure_f32_buf(ctx.cuda, &mut self.verify_aux_prev[slot], need)?;
            copy_d2d(ctx.cuda, dst, 0, buf, 0, need)?;
        }

        for slot in 0..self.qsa_tap_layers.len() {
            let target_layer = self.qsa_tap_layers[slot];
            if let Some((_, idx_buf, row_lens, row_stride)) = taps
                .qsa_indices
                .iter()
                .find(|(l, _, _, _)| *l == target_layer)
                && *row_stride > 0
                && row_lens.iter().any(|&len| len > 0)
            {
                if row_lens.len() < taps.seq_len {
                    return Err(shape(
                        "dspine2",
                        format!(
                            "verify qsa_indices row_lens len {} < seq_len {}",
                            row_lens.len(),
                            taps.seq_len
                        ),
                    ));
                }
                let copy_len = taps.seq_len * *row_stride;
                idx_buf.require_len(copy_len, "dspine2 verify qsa_indices")?;
                let dst = ensure_i32_buf(ctx.cuda, &mut self.verify_qsa_selected[slot], copy_len)?;
                copy_d2d(ctx.cuda, dst, 0, idx_buf, 0, copy_len)?;
                self.verify_qsa_row_lens[slot].clone_from(row_lens);
                self.verify_qsa_stride[slot] = *row_stride;
                self.verify_qsa_has[slot] = true;
            } else {
                self.verify_qsa_row_lens[slot].clear();
                self.verify_qsa_stride[slot] = 0;
                self.verify_qsa_has[slot] = false;
            }
        }

        self.verify_start_pos = taps.start_pos;
        self.verify_len = taps.seq_len;
        Ok(())
    }

    fn on_commit_block(
        &mut self,
        ctx: &SidecarTargetCtx<'_>,
        accepted_count: usize,
    ) -> Result<(), DeviceError> {
        if self.verify_len == 0 || accepted_count == 0 || accepted_count > self.verify_len {
            return Err(shape(
                "dspine2",
                format!(
                    "on_commit_block accepted_count={accepted_count} invalid for verify_len={}",
                    self.verify_len
                ),
            ));
        }
        let row = accepted_count - 1;
        let hidden = self.hidden;
        let src_final = self
            .verify_final_hidden
            .as_ref()
            .ok_or_else(|| shape("dspine2", "missing verify_final_hidden"))?;
        copy_d2d(ctx.cuda, &self.h_prev, 0, src_final, row * hidden, hidden)?;

        for (slot, src_opt) in self.verify_aux_prev.iter().enumerate() {
            let src = src_opt
                .as_ref()
                .ok_or_else(|| shape("dspine2", "missing verify_aux_prev"))?;
            copy_d2d(
                ctx.cuda,
                &self.aux_prev,
                slot * hidden,
                src,
                row * hidden,
                hidden,
            )?;
        }

        for slot in 0..self.qsa_tap_layers.len() {
            if self.verify_qsa_has[slot] {
                let len = self.verify_qsa_row_lens[slot]
                    .get(row)
                    .copied()
                    .unwrap_or(0);
                let src = self.verify_qsa_selected[slot]
                    .as_ref()
                    .ok_or_else(|| shape("dspine2", "missing verify_qsa_selected"))?;
                copy_qsa_row_to_slot(
                    ctx.cuda,
                    &mut self.qsa_selected[slot],
                    &mut self.qsa_selected_len[slot],
                    &mut self.has_qsa_selected[slot],
                    src,
                    row,
                    self.verify_qsa_stride[slot],
                    len,
                )?;
            } else {
                self.qsa_selected_len[slot] = 0;
                self.has_qsa_selected[slot] = false;
            }
        }

        self.pos = self.verify_start_pos + accepted_count;
        self.has_prev_state = true;
        self.verify_len = 0;
        Ok(())
    }

    fn draft_greedy(
        &mut self,
        ctx: &SidecarTargetCtx<'_>,
        _scratch: &mut Scratch,
        anchor: u32,
        n: usize,
    ) -> Result<Vec<i32>, DeviceError> {
        self.draft_inner(ctx, anchor, n, None)
    }

    fn draft_stochastic(
        &mut self,
        ctx: &SidecarTargetCtx<'_>,
        _scratch: &mut Scratch,
        anchor: u32,
        n: usize,
        sample_candidates: &mut super::sidecar::SampleCandidateFn<'_>,
    ) -> Result<Vec<i32>, DeviceError> {
        self.draft_inner(ctx, anchor, n, Some(sample_candidates))
    }

    fn truncate(&mut self, cuda: &Cuda, pos: usize) -> Result<(), DeviceError> {
        if pos > self.pos {
            return Err(shape(
                "dspine2",
                format!("truncate pos {pos} exceeds committed pos {}", self.pos),
            ));
        }
        if pos == 0 {
            return self.reset(cuda);
        }
        if pos < self.pos {
            self.pos = pos;
            self.has_prev_state = false;
            self.has_qsa_selected.fill(false);
            self.verify_len = 0;
        }
        Ok(())
    }

    fn reset(&mut self, cuda: &Cuda) -> Result<(), DeviceError> {
        self.pos = 0;
        self.has_prev_state = false;
        self.has_qsa_selected.fill(false);
        self.verify_len = 0;
        self.verify_start_pos = 0;
        self.graphs = BoundedGraphs::new(DSPINE2_GRAPH_CAP);
        scale_f32_in_place(cuda, &mut self.h_prev, 0.0)?;
        scale_f32_in_place(cuda, &mut self.aux_prev, 0.0)?;
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use std::path::PathBuf;

    use mantle_engine::dspine2::load_dspine2_weights_safetensors;
    use mantle_engine::loader::LoadOptions;
    use mantle_model::sidecar::{SidecarConfig, parse_sidecar_config};

    use super::*;
    use crate::device::{Dims, Int8Decode, MmaTerms};
    use crate::{store_kv_f16_rows, store_kv_q8_rows};

    fn oracle_dir() -> PathBuf {
        PathBuf::from(env!("CARGO_MANIFEST_DIR"))
            .join("..")
            .join("oracle")
            .join("dspine2")
    }

    fn alloc_i32_from(cuda: &Cuda, data: &[i32]) -> DeviceBuffer {
        let buf = cuda.alloc_i32(data.len().max(1)).expect("alloc i32");
        if !data.is_empty() {
            buf.upload_i32(cuda, data).expect("upload i32");
        }
        buf
    }

    fn f32_to_bf16_le(v: f32) -> [u8; 2] {
        (((v.to_bits() >> 16) & 0xffff) as u16).to_le_bytes()
    }

    fn make_bf16_weight(name: &str, rows: usize, cols: usize, fill: f32) -> Weight {
        let bits = f32_to_bf16_le(fill);
        let mut bytes = Vec::with_capacity(rows * cols * 2);
        for i in 0..rows * cols {
            let v = if i.is_multiple_of(cols + 1) {
                f32_to_bf16_le(fill * 0.5)
            } else {
                bits
            };
            bytes.extend_from_slice(&v);
        }
        let mat = Mat::from_owned(rows, cols, ModelDType::BF16, bytes).expect("mat");
        Weight::Dense {
            name: name.to_string(),
            mat,
        }
    }

    fn make_f32_vec(name: &str, len: usize, fill: f32) -> mantle_engine::runtime::LoadedVec {
        mantle_engine::runtime::LoadedVec {
            name: name.to_string(),
            dtype: ModelDType::F32,
            values: vec![fill; len],
        }
    }

    fn make_synth_256_config() -> DSpine2Config {
        DSpine2Config {
            architectures: vec!["Qwen4DSpine2DraftModel".to_string()],
            vocab_size: 64,
            hidden_size: 256,
            intermediate_size: 64,
            num_hidden_layers: 1,
            num_attention_heads: 1,
            num_key_value_heads: 1,
            head_dim: 64,
            rms_norm_eps: 1e-6,
            rope_theta: 10000.0,
            block_size: 4,
            num_proposals: 3,
            num_target_layers: Some(4),
            target_layer_ids: vec![0, 1],
            aux_fusion_rank: 16,
            ctx_slot_rank: 16,
            conv_group_size: 16,
            qsa_num_heads: 1,
            qsa_num_kv_heads: 1,
            qsa_head_dim: 64,
            qsa_rotary_dim: 64,
            qsa_use_qo_adapter: false,
            qsa_target_layers: vec![1],
            gdn_layer_map: vec![None],
            enable_qsp_bridge: false,
            qsp_core_k: 0,
            qsp_top_m: 0,
            qsp_spine_dim: 0,
            qsp_num_heads: 0,
            qsp_translator_rank: 0,
            qsp_hop_layers: vec![],
            pass1_topk_cand: 16,
            tail_intermediate_size: 64,
            ..DSpine2Config::default()
        }
    }

    fn make_synth_256_weights(cfg: &DSpine2Config) -> DSpine2Weights {
        use mantle_engine::dspine2::*;
        let h = cfg.hidden_size as usize;
        let inter = cfg.intermediate_size as usize;
        let n_aux = cfg.target_layer_ids.len();
        let aux_r = cfg.aux_fusion_rank as usize;
        let slot_r = cfg.ctx_slot_rank as usize;
        let n_rest = cfg.num_proposals as usize - 1;
        let g = h / cfg.conv_group_size as usize;
        let qd = (cfg.qsa_num_heads * cfg.qsa_head_dim) as usize;
        let kvd = (cfg.qsa_num_kv_heads * cfg.qsa_head_dim) as usize;
        let tail_i = cfg.tail_intermediate_size as usize;

        DSpine2Weights {
            aux_fusion: DSpine2AuxFusionWeights {
                norms: (0..n_aux)
                    .map(|i| make_f32_vec(&format!("aux.n{i}"), h, 1.0))
                    .collect(),
                down: make_bf16_weight("aux.down", aux_r, n_aux * h, 0.01),
                up: make_bf16_weight("aux.up", h, aux_r, 0.01),
            },
            mtp_slot0: DSpine2MtpSlot0Weights {
                enorm: make_f32_vec("mtp.enorm", h, 1.0),
                hnorm: make_f32_vec("mtp.hnorm", h, 1.0),
                gate: make_f32_vec("mtp.gate", h, 0.5),
                eh_proj: make_bf16_weight("mtp.eh", h, 2 * h, 0.01),
            },
            slot_init: DSpine2SlotInitWeights {
                enorm: make_f32_vec("si.enorm", h, 1.0),
                hnorm: make_f32_vec("si.hnorm", h, 1.0),
                down: make_bf16_weight("si.down", n_rest * slot_r, 2 * h, 0.01),
                up: make_bf16_weight("si.up", n_rest * slot_r, h, 0.01),
                up_transposed: (0..n_rest)
                    .map(|j| make_bf16_weight(&format!("si.up_t{j}"), h, slot_r, 0.01))
                    .collect(),
                slot_embed: make_f32_vec("si.emb", n_rest * h, 0.02),
            },
            context_proj: make_bf16_weight("ctx.proj", h, (n_aux + 1) * h, 0.01),
            context_norm: make_f32_vec("ctx.norm", h, 1.0),
            layer_fusion_weights: make_f32_vec("fusion", n_aux + 1, 0.0),
            norm: make_f32_vec("norm", h, 1.0),
            layers: vec![DSpine2LayerWeights {
                ctx_inject_gate: make_f32_vec("l0.cg", h, 0.5),
                ctx_inject_proj: make_bf16_weight("l0.cp", h, h, 0.01),
                input_layernorm: make_f32_vec("l0.in_ln", h, 1.0),
                post_attention_layernorm: make_f32_vec("l0.post_ln", h, 1.0),
                attn_conv: DSpine2ConvWeights {
                    base_kernel: make_f32_vec("l0.ac.base", 4 * h, 0.25),
                    kernel_projection: make_bf16_weight("l0.ac.kp", 4 * g, h, 0.01),
                },
                mlp_conv: DSpine2ConvWeights {
                    base_kernel: make_f32_vec("l0.mc.base", 4 * h, 0.25),
                    kernel_projection: make_bf16_weight("l0.mc.kp", 4 * g, h, 0.01),
                },
                qsa_reader: DSpine2QsaReaderWeights {
                    q_proj: make_bf16_weight("l0.qp", 2 * qd, h, 0.02),
                    k_proj: make_bf16_weight("l0.kp", kvd, h, 0.02),
                    v_proj: make_bf16_weight("l0.vp", kvd, h, 0.02),
                    o_proj: make_bf16_weight("l0.op", h, qd, 0.02),
                    o_adapt_down: None,
                    o_adapt_up: None,
                    q_norm: make_f32_vec("l0.qn", cfg.qsa_head_dim as usize, 0.0),
                    k_norm: make_f32_vec("l0.kn", cfg.qsa_head_dim as usize, 0.0),
                    q_scale: make_f32_vec("l0.qs", qd, 0.0),
                    sink_logits: make_f32_vec("l0.sink", cfg.qsa_num_heads as usize, 0.0),
                    o_adapt_rank: 0,
                },
                gdn_reader: None,
                mlp_gate: make_bf16_weight("l0.mg", inter, h, 0.02),
                mlp_up: make_bf16_weight("l0.mu", inter, h, 0.02),
                mlp_down: make_bf16_weight("l0.md", h, inter, 0.02),
            }],
            bridge: None,
            tail_corrector: DSpine2TailWeights {
                h_norm: make_f32_vec("tail.hn", h, 1.0),
                embed_norm: make_f32_vec("tail.en", h, 1.0),
                gate_proj: make_bf16_weight("tail.gp", tail_i, 2 * h, 0.01),
                up_proj: make_bf16_weight("tail.up", tail_i, 2 * h, 0.01),
                down_proj: make_bf16_weight("tail.dp", h, tail_i, 0.01),
            },
        }
    }

    fn load_st_bf16_weight(
        st: &mcf::SafetensorsModel,
        name: &str,
        rows: usize,
        cols: usize,
    ) -> Weight {
        let tref = st
            .tensors
            .get(name)
            .unwrap_or_else(|| panic!("missing {name}"));
        let bytes = tref.read_all().expect("read safetensors");
        let mat = Mat::from_owned(rows, cols, ModelDType::BF16, bytes).expect("mat");
        Weight::Dense {
            name: name.to_string(),
            mat,
        }
    }

    fn load_st_bf16_resident(
        cuda: &Cuda,
        st: &mcf::SafetensorsModel,
        name: &str,
        rows: usize,
        cols: usize,
        cache: &mut WeightCache,
    ) -> Resident {
        let w = load_st_bf16_weight(st, name, rows, cols);
        upload_weight(cuda, &w, cache).expect("upload resident")
    }

    fn load_st_f32_vec(st: &mcf::SafetensorsModel, name: &str) -> Vec<f32> {
        let tref = st
            .tensors
            .get(name)
            .unwrap_or_else(|| panic!("missing {name}"));
        let bytes = tref.read_all().expect("read safetensors");
        let (chunks, _) = bytes.as_chunks::<4>();
        chunks.iter().map(|c| f32::from_le_bytes(*c)).collect()
    }

    fn load_st_i32_vec(st: &mcf::SafetensorsModel, name: &str) -> Vec<i32> {
        let tref = st
            .tensors
            .get(name)
            .unwrap_or_else(|| panic!("missing {name}"));
        let bytes = tref.read_all().expect("read safetensors");
        let (chunks, _) = bytes.as_chunks::<8>();
        chunks
            .iter()
            .map(|c| i64::from_le_bytes(*c) as i32)
            .collect()
    }

    fn minimal_test_dims(hidden: usize, vocab: usize) -> Dims {
        Dims {
            hidden,
            vocab,
            max_ffn: hidden,
            head_count: 1,
            max_q_dim: 64,
            max_fused_q_dim: 0,
            max_kv_stride: 64,
            max_delta_key_dim: 0,
            max_delta_value_dim: 0,
            max_delta_conv_dim: 0,
            max_delta_value_heads: 0,
            max_mamba_proj: 0,
            max_mamba_inner: 0,
            max_mamba_conv_channels: 0,
            max_mamba_heads: 0,
            ple_hidden: 0,
            ple_layer_count: 0,
            max_gate_concat: 0,
            has_v_norm: false,
            streams: 0,
            max_stream_rank: 0,
            max_ngram_embed: 0,
            max_qsa_heads: 0,
            max_qsa_head_dim: 0,
            max_qsa_keep: 0,
            max_qsa_selected_len: 0,
            max_qsa_blocks: 0,
            max_context: 64,
        }
    }

    fn weight_to_f32(w: &Weight) -> Weight {
        let (rows, cols, _, vals) = decode_dense_mat_f32(w)
            .expect("decode weight")
            .expect("dense matrix");
        let mut bytes = Vec::with_capacity(vals.len() * 4);
        for v in vals {
            bytes.extend_from_slice(&v.to_le_bytes());
        }
        let mat = Mat::from_owned(rows, cols, ModelDType::F32, bytes).expect("f32 mat");
        Weight::Dense {
            name: w.name().to_string(),
            mat,
        }
    }

    fn dspine2_weights_to_f32(src: &DSpine2Weights) -> DSpine2Weights {
        use mantle_engine::dspine2::*;
        DSpine2Weights {
            aux_fusion: DSpine2AuxFusionWeights {
                norms: src.aux_fusion.norms.clone(),
                down: weight_to_f32(&src.aux_fusion.down),
                up: weight_to_f32(&src.aux_fusion.up),
            },
            mtp_slot0: DSpine2MtpSlot0Weights {
                enorm: src.mtp_slot0.enorm.clone(),
                hnorm: src.mtp_slot0.hnorm.clone(),
                gate: src.mtp_slot0.gate.clone(),
                eh_proj: weight_to_f32(&src.mtp_slot0.eh_proj),
            },
            slot_init: DSpine2SlotInitWeights {
                enorm: src.slot_init.enorm.clone(),
                hnorm: src.slot_init.hnorm.clone(),
                down: weight_to_f32(&src.slot_init.down),
                up: weight_to_f32(&src.slot_init.up),
                up_transposed: src
                    .slot_init
                    .up_transposed
                    .iter()
                    .map(weight_to_f32)
                    .collect(),
                slot_embed: src.slot_init.slot_embed.clone(),
            },
            context_proj: weight_to_f32(&src.context_proj),
            context_norm: src.context_norm.clone(),
            layer_fusion_weights: src.layer_fusion_weights.clone(),
            norm: src.norm.clone(),
            layers: src
                .layers
                .iter()
                .map(|l| DSpine2LayerWeights {
                    ctx_inject_gate: l.ctx_inject_gate.clone(),
                    ctx_inject_proj: weight_to_f32(&l.ctx_inject_proj),
                    input_layernorm: l.input_layernorm.clone(),
                    post_attention_layernorm: l.post_attention_layernorm.clone(),
                    attn_conv: DSpine2ConvWeights {
                        base_kernel: l.attn_conv.base_kernel.clone(),
                        kernel_projection: weight_to_f32(&l.attn_conv.kernel_projection),
                    },
                    mlp_conv: DSpine2ConvWeights {
                        base_kernel: l.mlp_conv.base_kernel.clone(),
                        kernel_projection: weight_to_f32(&l.mlp_conv.kernel_projection),
                    },
                    qsa_reader: DSpine2QsaReaderWeights {
                        q_proj: weight_to_f32(&l.qsa_reader.q_proj),
                        k_proj: weight_to_f32(&l.qsa_reader.k_proj),
                        v_proj: weight_to_f32(&l.qsa_reader.v_proj),
                        o_proj: weight_to_f32(&l.qsa_reader.o_proj),
                        o_adapt_down: l.qsa_reader.o_adapt_down.as_ref().map(weight_to_f32),
                        o_adapt_up: l.qsa_reader.o_adapt_up.as_ref().map(weight_to_f32),
                        q_norm: l.qsa_reader.q_norm.clone(),
                        k_norm: l.qsa_reader.k_norm.clone(),
                        q_scale: l.qsa_reader.q_scale.clone(),
                        sink_logits: l.qsa_reader.sink_logits.clone(),
                        o_adapt_rank: l.qsa_reader.o_adapt_rank,
                    },
                    gdn_reader: l.gdn_reader.as_ref().map(|g| DSpine2GdnReaderWeights {
                        mode: g.mode,
                        base_scale: g.base_scale.clone(),
                        q_proj: weight_to_f32(&g.q_proj),
                        conv_q_weight: g.conv_q_weight.clone(),
                        in_proj_z: weight_to_f32(&g.in_proj_z),
                        norm: g.norm.clone(),
                        out_proj: weight_to_f32(&g.out_proj),
                        kv_proj: g.kv_proj.as_ref().map(weight_to_f32),
                        conv_kv_weight: g.conv_kv_weight.clone(),
                        in_proj_a: g.in_proj_a.as_ref().map(weight_to_f32),
                        in_proj_b: g.in_proj_b.as_ref().map(weight_to_f32),
                        a_log: g.a_log.clone(),
                        dt_bias: g.dt_bias.clone(),
                        k_heads: g.k_heads,
                        v_heads: g.v_heads,
                        head_dim: g.head_dim,
                    }),
                    mlp_gate: weight_to_f32(&l.mlp_gate),
                    mlp_up: weight_to_f32(&l.mlp_up),
                    mlp_down: weight_to_f32(&l.mlp_down),
                })
                .collect(),
            bridge: src.bridge.as_ref().map(|b| DSpine2BridgeWeights {
                core_ids: b.core_ids.clone(),
                pfx_q: weight_to_f32(&b.pfx_q),
                pfx_k: weight_to_f32(&b.pfx_k),
                pfx_v: weight_to_f32(&b.pfx_v),
                raw_inv_temp: b.raw_inv_temp.clone(),
                read_res_scales: b.read_res_scales.clone(),
                write_scales: b.write_scales.clone(),
                hops: b
                    .hops
                    .iter()
                    .map(|h| DSpine2BridgeHopWeights {
                        emb_norm: h.emb_norm.clone(),
                        read_norm: h.read_norm.clone(),
                        state_norm: h.state_norm.clone(),
                        read_down: weight_to_f32(&h.read_down),
                        read_gate: weight_to_f32(&h.read_gate),
                        read_up: weight_to_f32(&h.read_up),
                        write_proj: weight_to_f32(&h.write_proj),
                    })
                    .collect(),
            }),
            tail_corrector: DSpine2TailWeights {
                h_norm: src.tail_corrector.h_norm.clone(),
                embed_norm: src.tail_corrector.embed_norm.clone(),
                gate_proj: weight_to_f32(&src.tail_corrector.gate_proj),
                up_proj: weight_to_f32(&src.tail_corrector.up_proj),
                down_proj: weight_to_f32(&src.tail_corrector.down_proj),
            },
        }
    }

    #[test]
    fn device_dspine2_matches_oracle_tokens_and_lifecycle() {
        let Ok(cuda) = Cuda::new() else {
            eprintln!("skip: no CUDA device");
            return;
        };
        let _guard = mantle_testkit::gpu_lock();
        let blas = Blas::new(&cuda).expect("blas");

        let dir = oracle_dir();
        let cfg_bytes = std::fs::read(dir.join("tiny-model/config.json")).expect("config");
        let SidecarConfig::DSpine2(cfg) = parse_sidecar_config(&cfg_bytes)
            .expect("parse")
            .expect("dspine2")
        else {
            panic!("expected DSpine2Config");
        };
        let model_st = mcf::SafetensorsModel::open(dir.join("tiny-model/model.safetensors"))
            .expect("model safetensors");
        let weights = load_dspine2_weights_safetensors(&model_st, &cfg, &LoadOptions::default())
            .expect("load weights");
        let mut drafter = DeviceDSpine2::load(&cuda, &blas, &cfg, &weights).expect("load device");
        assert!(drafter.vram_bytes() > 0);
        assert_eq!(drafter.block_size(), cfg.block_size as usize);
        assert_eq!(drafter.max_draft_tokens(), cfg.num_proposals as usize);
        // BF16 checkpoints must stay native DenseBf16 (not promoted to F32).
        assert_eq!(drafter.aux_down.layout, ResidentLayout::DenseBf16);
        assert_eq!(drafter.layers[0].mlp_gate.layout, ResidentLayout::DenseBf16);

        let ti_st = mcf::SafetensorsModel::open(dir.join("target_inputs.safetensors"))
            .expect("target_inputs");
        let hidden = cfg.hidden_size as usize;
        let vocab = cfg.vocab_size as usize;
        let mut cache: WeightCache = HashMap::new();
        let embed_w = load_st_bf16_weight(&ti_st, "target_embed", vocab, hidden);
        let embed_res = upload_weight(&cuda, &embed_w, &mut cache).expect("upload embed");
        let lm_res =
            load_st_bf16_resident(&cuda, &ti_st, "target_lm_head", vocab, hidden, &mut cache);

        let expected: serde_json::Value = serde_json::from_slice(
            &std::fs::read(dir.join("expected.json")).expect("expected.json"),
        )
        .expect("parse expected");
        let prefix_len = expected["config"]["prefix_len"].as_u64().unwrap() as usize;
        let anchor = expected["config"]["anchor_token"].as_u64().unwrap() as u32;
        let want_tokens: Vec<i32> = expected["proposed_tokens"]
            .as_array()
            .unwrap()
            .iter()
            .map(|v| v.as_i64().unwrap() as i32)
            .collect();
        assert_eq!(want_tokens, vec![82, 156, 50, 6, 5, 2, 204]);

        let h_prev_v = load_st_f32_vec(&ti_st, "h_prev");
        let aux_prev_v = load_st_f32_vec(&ti_st, "aux_prev");
        let d_h_prev = cuda.alloc_from(&h_prev_v).expect("h_prev");
        let d_aux_prev_0 = cuda.alloc_from(&aux_prev_v[..hidden]).expect("aux_0");
        let d_aux_prev_1 = cuda.alloc_from(&aux_prev_v[hidden..]).expect("aux_1");

        let qsa_k1 = cuda
            .alloc_from(&load_st_f32_vec(&ti_st, "qsa_k_1"))
            .expect("k1");
        let qsa_v1 = cuda
            .alloc_from(&load_st_f32_vec(&ti_st, "qsa_v_1"))
            .expect("v1");
        let qsa_sel1_v = load_st_i32_vec(&ti_st, "qsa_selected_1");
        let qsa_sel2_v = load_st_i32_vec(&ti_st, "qsa_selected_2");
        let qsa_stride1 = qsa_sel1_v.len();
        let qsa_stride2 = qsa_sel2_v.len();
        let mut qsa_sel1_seq_v = vec![0i32; prefix_len * qsa_stride1];
        qsa_sel1_seq_v[(prefix_len - 1) * qsa_stride1..].copy_from_slice(&qsa_sel1_v);
        let qsa_sel1 = alloc_i32_from(&cuda, &qsa_sel1_seq_v);
        let qsa_k2 = cuda
            .alloc_from(&load_st_f32_vec(&ti_st, "qsa_k_2"))
            .expect("k2");
        let qsa_v2 = cuda
            .alloc_from(&load_st_f32_vec(&ti_st, "qsa_v_2"))
            .expect("v2");
        let mut qsa_sel2_seq_v = vec![0i32; prefix_len * qsa_stride2];
        qsa_sel2_seq_v[(prefix_len - 1) * qsa_stride2..].copy_from_slice(&qsa_sel2_v);
        let qsa_sel2 = alloc_i32_from(&cuda, &qsa_sel2_seq_v);

        let kv_stride = (cfg.qsa_num_kv_heads * cfg.qsa_head_dim) as usize;
        let mut kv_caches = Vec::with_capacity(3);
        let mut q8_kv_caches = Vec::with_capacity(3);
        let q8_blocks = kv_stride.div_ceil(32);
        for idx in 0..3 {
            let mut k_buf = cuda.alloc_f16(prefix_len * kv_stride).expect("kv k");
            let mut v_buf = cuda.alloc_f16(prefix_len * kv_stride).expect("kv v");
            let mut k_q8 = cuda.alloc_i8(prefix_len * kv_stride).expect("k q8");
            let mut k_sc = cuda.alloc_f32(prefix_len * q8_blocks).expect("k sc");
            let mut v_q8 = cuda.alloc_i8(prefix_len * kv_stride).expect("v q8");
            let mut v_sc = cuda.alloc_f32(prefix_len * q8_blocks).expect("v sc");
            if idx == 1 {
                store_kv_f16_rows(
                    &cuda, &mut k_buf, &mut v_buf, &qsa_k1, &qsa_v1, 0, 0, prefix_len, kv_stride,
                    prefix_len,
                )
                .unwrap();
                store_kv_q8_rows(
                    &cuda, &mut k_q8, &mut k_sc, &mut v_q8, &mut v_sc, &qsa_k1, &qsa_v1, 0, 0,
                    prefix_len, kv_stride, q8_blocks, prefix_len,
                )
                .unwrap();
            } else if idx == 2 {
                store_kv_f16_rows(
                    &cuda, &mut k_buf, &mut v_buf, &qsa_k2, &qsa_v2, 0, 0, prefix_len, kv_stride,
                    prefix_len,
                )
                .unwrap();
                store_kv_q8_rows(
                    &cuda, &mut k_q8, &mut k_sc, &mut v_q8, &mut v_sc, &qsa_k2, &qsa_v2, 0, 0,
                    prefix_len, kv_stride, q8_blocks, prefix_len,
                )
                .unwrap();
            }
            kv_caches.push(Some(DeviceKv {
                storage: DeviceKvStorage::F16 { k: k_buf, v: v_buf },
                kv_stride,
                cache_len: prefix_len,
                ring: false,
                qsa_tail: None,
                qsa_blocks: None,
            }));
            q8_kv_caches.push(Some(DeviceKv {
                storage: DeviceKvStorage::Q8 {
                    k: k_q8,
                    k_scales: k_sc,
                    v: v_q8,
                    v_scales: v_sc,
                    blocks_per_row: q8_blocks,
                },
                kv_stride,
                cache_len: prefix_len,
                ring: false,
                qsa_tail: None,
                qsa_blocks: None,
            }));
        }

        let d_gdn_state = cuda
            .alloc_from(&load_st_f32_vec(&ti_st, "gdn_state_2"))
            .expect("gdn_state_2");
        let d_gdn_bnd_x = cuda
            .alloc_from(&load_st_f32_vec(&ti_st, "gdn_bnd_x_2"))
            .expect("gdn_bnd_x_2");
        let bnd_valid_i32 = load_st_i32_vec(&ti_st, "gdn_bnd_valid_2");
        let bnd_valid = [
            bnd_valid_i32[0] != 0,
            bnd_valid_i32[1] != 0,
            bnd_valid_i32[2] != 0,
        ];

        let mut scratch = Scratch::new(&cuda, &minimal_test_dims(hidden, vocab)).expect("scratch");
        let ctx_unscreened = SidecarTargetCtx {
            cuda: &cuda,
            blas: &blas,
            mma_terms: MmaTerms::One,
            int8_decode: Int8Decode::Fast,
            embedding: &embed_w,
            resident_embedding: Some(&embed_res),
            embedding_norm: None,
            output: &lm_res,
            lm_head_screen: None,
            target_hidden: hidden,
            embedding_multiplier: 1.0,
            mu_p_scale: 1.0,
            lm_head_multiplier: 1.0,
            final_logit_softcap: 0.0,
            rms_epsilon: cfg.rms_norm_eps as f32,
            unpadded_vocab_size: vocab,
            kv_cache: &kv_caches,
            gdn_states: &[(2, &d_gdn_state)],
            gdn_boundaries: &[(2, &d_gdn_bnd_x, bnd_valid)],
            target_pos: prefix_len,
        };

        let aux1_seq = cuda.alloc_f32(prefix_len * hidden).unwrap();
        let aux2_seq = cuda.alloc_f32(prefix_len * hidden).unwrap();
        let fh_seq = cuda.alloc_f32(prefix_len * hidden).unwrap();
        copy_d2d(
            &cuda,
            &aux1_seq,
            (prefix_len - 1) * hidden,
            &d_aux_prev_0,
            0,
            hidden,
        )
        .unwrap();
        copy_d2d(
            &cuda,
            &aux2_seq,
            (prefix_len - 1) * hidden,
            &d_aux_prev_1,
            0,
            hidden,
        )
        .unwrap();
        copy_d2d(
            &cuda,
            &fh_seq,
            (prefix_len - 1) * hidden,
            &d_h_prev,
            0,
            hidden,
        )
        .unwrap();
        let commit_taps = SidecarCapturedTaps {
            start_pos: 0,
            seq_len: prefix_len,
            hidden_taps: &[],
            aux_prev_taps: &[(1, aux1_seq), (2, aux2_seq)],
            final_hidden: Some(&fh_seq),
            gdn_views: &[],
            qsa_indices: &[
                (1, qsa_sel1, vec![qsa_stride1; prefix_len], qsa_stride1),
                (2, qsa_sel2, vec![qsa_stride2; prefix_len], qsa_stride2),
            ],
        };
        drafter
            .on_target_commit(&ctx_unscreened, &commit_taps)
            .expect("on_target_commit");
        assert_eq!(drafter.position(), prefix_len);

        let got_unscreened = drafter
            .draft_greedy(&ctx_unscreened, &mut scratch, anchor, 7)
            .expect("draft_greedy unscreened");
        assert_eq!(got_unscreened.len(), 7);
        assert_eq!(got_unscreened[..3], want_tokens[..3]);
        assert_eq!(got_unscreened[5..], want_tokens[5..]);

        let want_h_raw: Vec<f32> = expected["h_raw"]["values"]
            .as_array()
            .unwrap()
            .iter()
            .flat_map(|row| {
                row.as_array()
                    .unwrap()
                    .iter()
                    .map(|v| v.as_f64().unwrap() as f32)
            })
            .collect();
        let mut got_h_raw = vec![0.0f32; want_h_raw.len()];
        drafter
            .scratch
            .h_raw
            .download_f32_prefix(&cuda, &mut got_h_raw)
            .expect("download h_raw");
        let h_raw_diff = mantle_testkit::max_abs_diff(&got_h_raw, &want_h_raw);
        assert!(
            h_raw_diff < 0.35,
            "native BF16 h_raw max abs diff {h_raw_diff} exceeds 0.35"
        );
        let dot: f64 = got_h_raw
            .iter()
            .zip(&want_h_raw)
            .map(|(&a, &b)| f64::from(a) * f64::from(b))
            .sum();
        let norm_g: f64 = got_h_raw
            .iter()
            .map(|&a| f64::from(a) * f64::from(a))
            .sum::<f64>()
            .sqrt();
        let norm_w: f64 = want_h_raw
            .iter()
            .map(|&b| f64::from(b) * f64::from(b))
            .sum::<f64>()
            .sqrt();
        let cosine = dot / (norm_g * norm_w);
        assert!(
            cosine > 0.99,
            "native BF16 h_raw cosine {cosine} dropped below 0.99"
        );

        // Fresh drafter with host-RAM embeddings (resident_embedding == None) must
        // populate bridge emb_core via host_embedding_row and match native BF16 tokens.
        let mut host_drafter =
            DeviceDSpine2::load(&cuda, &blas, &cfg, &weights).expect("load host drafter");
        let ctx_host_emb = SidecarTargetCtx {
            resident_embedding: None,
            ..ctx_unscreened
        };
        host_drafter
            .on_target_commit(&ctx_host_emb, &commit_taps)
            .expect("host on_target_commit");
        let got_host_emb = host_drafter
            .draft_greedy(&ctx_host_emb, &mut scratch, anchor, 7)
            .expect("draft_greedy host_emb");
        assert_eq!(got_host_emb, got_unscreened);

        let got_stoch = drafter
            .draft_stochastic(&ctx_unscreened, &mut scratch, anchor, 7, &mut |cands| {
                cands
                    .iter()
                    .copied()
                    .max_by(|a, b| a.1.total_cmp(&b.1))
                    .map_or(0, |(tok, _)| tok as i32)
            })
            .expect("draft_stochastic");
        assert_eq!(got_stoch, got_unscreened);

        // Also promote BF16 weights to F32 inside the test to verify exact token-for-token
        // parity against the F32 PyTorch oracle (`[82, 156, 50, 6, 5, 2, 204]`).
        let f32_weights = dspine2_weights_to_f32(&weights);
        let mut f32_drafter =
            DeviceDSpine2::load(&cuda, &blas, &cfg, &f32_weights).expect("load f32 drafter");
        let f32_embed_w = weight_to_f32(&embed_w);
        let f32_lm_w = weight_to_f32(&load_st_bf16_weight(
            &ti_st,
            "target_lm_head",
            vocab,
            hidden,
        ));
        let mut f32_cache: WeightCache = HashMap::new();
        let f32_embed_res = upload_weight(&cuda, &f32_embed_w, &mut f32_cache).expect("f32 embed");
        let f32_lm_res = upload_weight(&cuda, &f32_lm_w, &mut f32_cache).expect("f32 lm");
        let ctx_f32 = SidecarTargetCtx {
            embedding: &f32_embed_w,
            resident_embedding: Some(&f32_embed_res),
            embedding_norm: None,
            output: &f32_lm_res,
            ..ctx_unscreened
        };
        f32_drafter
            .on_target_commit(&ctx_f32, &commit_taps)
            .expect("f32 on_target_commit");
        let got_f32 = f32_drafter
            .draft_greedy(&ctx_f32, &mut scratch, anchor, 7)
            .expect("f32 draft_greedy");
        assert_eq!(got_f32, want_tokens);
        let mut got_f32_h_raw = vec![0.0f32; want_h_raw.len()];
        f32_drafter
            .scratch
            .h_raw
            .download_f32_prefix(&cuda, &mut got_f32_h_raw)
            .expect("download f32 h_raw");
        let h_raw_f32_diff = mantle_testkit::max_abs_diff(&got_f32_h_raw, &want_h_raw);
        assert!(
            h_raw_f32_diff < 2e-3,
            "F32 oracle h_raw max abs diff {h_raw_f32_diff} exceeds 2e-3"
        );

        // Verify Q8 prefix KV cache path executes cleanly.
        let ctx_q8 = SidecarTargetCtx {
            kv_cache: &q8_kv_caches,
            ..ctx_unscreened
        };
        let got_q8 = drafter
            .draft_greedy(&ctx_q8, &mut scratch, anchor, 7)
            .expect("draft_greedy q8 kv");
        assert_eq!(got_q8.len(), 7);
        assert!(got_q8.iter().all(|&t| t >= 0 && (t as usize) < vocab));

        // Exercise verify + partial block commit, truncate, and reset.
        let aux1_ver = cuda.alloc_f32(3 * hidden).unwrap();
        let aux2_ver = cuda.alloc_f32(3 * hidden).unwrap();
        let fh_ver = cuda.alloc_f32(3 * hidden).unwrap();
        copy_d2d(&cuda, &aux1_ver, hidden, &d_aux_prev_0, 0, hidden).unwrap();
        copy_d2d(&cuda, &aux2_ver, hidden, &d_aux_prev_1, 0, hidden).unwrap();
        copy_d2d(&cuda, &fh_ver, hidden, &d_h_prev, 0, hidden).unwrap();
        let mut sel1_ver_v = vec![0i32; 3 * qsa_stride1];
        sel1_ver_v[qsa_stride1..2 * qsa_stride1].copy_from_slice(&qsa_sel1_v);
        let sel1_ver = alloc_i32_from(&cuda, &sel1_ver_v);
        let mut sel2_ver_v = vec![0i32; 3 * qsa_stride2];
        sel2_ver_v[qsa_stride2..2 * qsa_stride2].copy_from_slice(&qsa_sel2_v);
        let sel2_ver = alloc_i32_from(&cuda, &sel2_ver_v);
        let verify_taps = SidecarCapturedTaps {
            start_pos: prefix_len,
            seq_len: 3,
            hidden_taps: &[],
            aux_prev_taps: &[(1, aux1_ver), (2, aux2_ver)],
            final_hidden: Some(&fh_ver),
            gdn_views: &[],
            qsa_indices: &[
                (1, sel1_ver, vec![2, qsa_stride1, 0], qsa_stride1),
                (2, sel2_ver, vec![0, qsa_stride2, 3], qsa_stride2),
            ],
        };
        drafter
            .on_verify_taps(&ctx_unscreened, &verify_taps)
            .expect("on_verify_taps");
        drafter
            .on_commit_block(&ctx_unscreened, 2)
            .expect("on_commit_block");
        assert_eq!(drafter.position(), prefix_len + 2);
        let got_after_commit = drafter
            .draft_greedy(&ctx_unscreened, &mut scratch, anchor, 7)
            .expect("draft_greedy after commit");
        assert_eq!(got_after_commit, got_unscreened);

        // Zero-length row in qsa_indices clears has_qsa_selected.
        let empty_sel1 = alloc_i32_from(&cuda, &vec![0i32; 3 * qsa_stride1]);
        let empty_sel2 = alloc_i32_from(&cuda, &vec![0i32; 3 * qsa_stride2]);
        let zero_row_taps = SidecarCapturedTaps {
            start_pos: prefix_len + 2,
            seq_len: 3,
            hidden_taps: &[],
            aux_prev_taps: &[
                (1, cuda.alloc_f32(3 * hidden).unwrap()),
                (2, cuda.alloc_f32(3 * hidden).unwrap()),
            ],
            final_hidden: Some(&cuda.alloc_f32(3 * hidden).unwrap()),
            gdn_views: &[],
            qsa_indices: &[
                (
                    1,
                    empty_sel1,
                    vec![qsa_stride1, 0, qsa_stride1],
                    qsa_stride1,
                ),
                (
                    2,
                    empty_sel2,
                    vec![qsa_stride2, 0, qsa_stride2],
                    qsa_stride2,
                ),
            ],
        };
        drafter
            .on_verify_taps(&ctx_unscreened, &zero_row_taps)
            .expect("on_verify_taps zero row");
        drafter
            .on_commit_block(&ctx_unscreened, 2)
            .expect("on_commit_block zero row");
        assert!(drafter.has_qsa_selected.iter().all(|&has| !has));

        drafter.truncate(&cuda, prefix_len).expect("truncate");
        assert_eq!(drafter.position(), prefix_len);
        drafter.reset(&cuda).expect("reset");
        assert_eq!(drafter.position(), 0);
    }

    #[test]
    fn upload_row_scaled_weight_does_not_alias_across_calls() {
        let Ok(cuda) = Cuda::new() else {
            eprintln!("skip: no CUDA device");
            return;
        };
        let _guard = mantle_testkit::gpu_lock();
        let mut cache: WeightCache = HashMap::new();
        let w1 = make_bf16_weight("l0.cp", 4, 8, 1.0);
        let w2 = make_bf16_weight("l1.cp", 4, 8, 2.0);
        let scales1 = vec![1.0f32; 4];
        let scales2 = vec![3.0f32; 4];
        let (r1, p1) =
            upload_row_scaled_weight(&cuda, &w1, &scales1, &mut cache).expect("upload 1");
        let (r2, p2) =
            upload_row_scaled_weight(&cuda, &w2, &scales2, &mut cache).expect("upload 2");
        assert!(p1.is_none() && p2.is_none());
        assert_ne!(
            r1.buffers.primary.address(),
            r2.buffers.primary.address(),
            "temporary F32 staging buffers must not alias via WeightCache"
        );
    }

    #[test]
    fn device_dspine2_pass1_screened_matches_unscreened_hidden256() {
        let Ok(cuda) = Cuda::new() else {
            eprintln!("skip: no CUDA device");
            return;
        };
        let _guard = mantle_testkit::gpu_lock();
        let blas = Blas::new(&cuda).expect("blas");

        let cfg = make_synth_256_config();
        let weights = make_synth_256_weights(&cfg);
        let mut drafter = DeviceDSpine2::load(&cuda, &blas, &cfg, &weights).expect("load 256");

        let hidden = cfg.hidden_size as usize;
        let vocab = cfg.vocab_size as usize;
        let mut cache: WeightCache = HashMap::new();
        let embed_w = make_bf16_weight("target.embed", vocab, hidden, 0.05);
        let lm_w = make_bf16_weight("target.lm", vocab, hidden, 0.04);
        let embed_res = upload_weight(&cuda, &embed_w, &mut cache).expect("embed res");
        let lm_res = upload_weight(&cuda, &lm_w, &mut cache).expect("lm res");
        let screen =
            LmHeadScreen::pack_bf16(&cuda, &lm_res.buffers.primary, vocab, lm_res.stride, hidden)
                .expect("pack screen");

        let kv_caches: Vec<Option<DeviceKv>> = (0..2)
            .map(|_| {
                Some(DeviceKv {
                    storage: DeviceKvStorage::F16 {
                        k: cuda.alloc_f16(4 * 64).unwrap(),
                        v: cuda.alloc_f16(4 * 64).unwrap(),
                    },
                    kv_stride: 64,
                    cache_len: 4,
                    ring: false,
                    qsa_tail: None,
                    qsa_blocks: None,
                })
            })
            .collect();
        let mut scratch = Scratch::new(&cuda, &minimal_test_dims(hidden, vocab)).expect("scratch");
        let ctx_unscreened = SidecarTargetCtx {
            cuda: &cuda,
            blas: &blas,
            mma_terms: MmaTerms::One,
            int8_decode: Int8Decode::Fast,
            embedding: &embed_w,
            resident_embedding: Some(&embed_res),
            embedding_norm: None,
            output: &lm_res,
            lm_head_screen: None,
            target_hidden: hidden,
            embedding_multiplier: 1.0,
            mu_p_scale: 1.0,
            lm_head_multiplier: 1.0,
            final_logit_softcap: 0.0,
            rms_epsilon: cfg.rms_norm_eps as f32,
            unpadded_vocab_size: vocab,
            kv_cache: &kv_caches,
            gdn_states: &[],
            gdn_boundaries: &[],
            target_pos: 0,
        };
        let ctx_screened = SidecarTargetCtx {
            lm_head_screen: Some(&screen),
            ..ctx_unscreened
        };

        let got_unscreened = drafter
            .draft_greedy(&ctx_unscreened, &mut scratch, 3, 3)
            .expect("unscreened 256");
        let got_screened = drafter
            .draft_greedy(&ctx_screened, &mut scratch, 3, 3)
            .expect("screened 256");
        assert_eq!(got_unscreened.len(), 3);
        assert_eq!(got_screened, got_unscreened);
    }

    #[allow(clippy::too_many_arguments)]
    fn assert_dspine2_graph_parity(
        cuda: &Cuda,
        ungraphed: &mut DeviceDSpine2,
        graphed: &mut DeviceDSpine2,
        ctx: &SidecarTargetCtx<'_>,
        scratch: &mut Scratch,
        anchor: u32,
        n: usize,
        k_cand: usize,
        label: &str,
    ) -> Vec<i32> {
        let want_toks = ungraphed
            .draft_greedy(ctx, scratch, anchor, n)
            .unwrap_or_else(|e| panic!("{label}: ungraphed draft failed: {e}"));
        let got_toks = graphed
            .draft_greedy(ctx, scratch, anchor, n)
            .unwrap_or_else(|e| panic!("{label}: graphed draft failed: {e}"));
        assert_eq!(got_toks, want_toks, "{label}: draft tokens mismatch");

        let h_len = n * ungraphed.hidden;
        let mut want_h = vec![0.0f32; h_len];
        let mut got_h = vec![0.0f32; h_len];
        ungraphed
            .scratch
            .h_raw
            .download_f32_prefix(cuda, &mut want_h)
            .expect("download want h_raw");
        graphed
            .scratch
            .h_raw
            .download_f32_prefix(cuda, &mut got_h)
            .expect("download got h_raw");
        let h_diff = mantle_testkit::max_abs_diff(&got_h, &want_h);
        assert!(h_diff < 1e-6, "{label}: h_raw max_abs_diff {h_diff}");

        let cand_len = n * k_cand;
        let mut want_vals = vec![0.0f32; cand_len];
        let mut got_vals = vec![0.0f32; cand_len];
        ungraphed
            .scratch
            .cand_vals
            .download_f32_prefix(cuda, &mut want_vals)
            .expect("download want cand_vals");
        graphed
            .scratch
            .cand_vals
            .download_f32_prefix(cuda, &mut got_vals)
            .expect("download got cand_vals");
        let val_diff = mantle_testkit::max_abs_diff(&got_vals, &want_vals);
        assert!(
            val_diff < 1e-6,
            "{label}: cand_vals max_abs_diff {val_diff}"
        );

        assert_eq!(
            &graphed.scratch.cand_ids_host[..cand_len],
            &ungraphed.scratch.cand_ids_host[..cand_len],
            "{label}: cand_ids mismatch"
        );
        got_toks
    }

    #[test]
    fn device_dspine2_cuda_graph_matches_ungraphed_across_rounds_and_reset() {
        let Ok(cuda) = Cuda::new() else {
            eprintln!("skip: no CUDA device");
            return;
        };
        if !graphs_env_enabled(std::env::var("MANTLE_CUDA_GRAPHS").ok().as_deref())
            || mantle_engine::profile::enabled()
        {
            eprintln!("skip: CUDA graphs disabled or profiling enabled");
            return;
        }
        let _guard = mantle_testkit::gpu_lock();
        let blas = Blas::new(&cuda).expect("blas");

        let dir = oracle_dir();
        let cfg_bytes = std::fs::read(dir.join("tiny-model/config.json")).expect("config");
        let SidecarConfig::DSpine2(cfg) = parse_sidecar_config(&cfg_bytes)
            .expect("parse")
            .expect("dspine2")
        else {
            panic!("expected DSpine2Config");
        };
        let model_st = mcf::SafetensorsModel::open(dir.join("tiny-model/model.safetensors"))
            .expect("model safetensors");
        let weights = load_dspine2_weights_safetensors(&model_st, &cfg, &LoadOptions::default())
            .expect("load weights");
        let mut ungraphed =
            DeviceDSpine2::load(&cuda, &blas, &cfg, &weights).expect("load ungraphed");
        let mut graphed = DeviceDSpine2::load(&cuda, &blas, &cfg, &weights).expect("load graphed");
        ungraphed.allow_graphs = false;
        graphed.allow_graphs = true;

        let ti_st = mcf::SafetensorsModel::open(dir.join("target_inputs.safetensors"))
            .expect("target_inputs");
        let hidden = cfg.hidden_size as usize;
        let vocab = cfg.vocab_size as usize;
        let mut cache: WeightCache = HashMap::new();
        let embed_w = load_st_bf16_weight(&ti_st, "target_embed", vocab, hidden);
        let embed_res = upload_weight(&cuda, &embed_w, &mut cache).expect("upload embed");
        let lm_res =
            load_st_bf16_resident(&cuda, &ti_st, "target_lm_head", vocab, hidden, &mut cache);

        let expected: serde_json::Value = serde_json::from_slice(
            &std::fs::read(dir.join("expected.json")).expect("expected.json"),
        )
        .expect("parse expected");
        let prefix_len = expected["config"]["prefix_len"].as_u64().unwrap() as usize;
        let anchor = expected["config"]["anchor_token"].as_u64().unwrap() as u32;
        let want_tokens: Vec<i32> = expected["proposed_tokens"]
            .as_array()
            .unwrap()
            .iter()
            .map(|v| v.as_i64().unwrap() as i32)
            .collect();

        let h_prev_v = load_st_f32_vec(&ti_st, "h_prev");
        let aux_prev_v = load_st_f32_vec(&ti_st, "aux_prev");
        let d_h_prev = cuda.alloc_from(&h_prev_v).expect("h_prev");
        let d_aux_prev_0 = cuda.alloc_from(&aux_prev_v[..hidden]).expect("aux_0");
        let d_aux_prev_1 = cuda.alloc_from(&aux_prev_v[hidden..]).expect("aux_1");

        let qsa_k1 = cuda
            .alloc_from(&load_st_f32_vec(&ti_st, "qsa_k_1"))
            .expect("k1");
        let qsa_v1 = cuda
            .alloc_from(&load_st_f32_vec(&ti_st, "qsa_v_1"))
            .expect("v1");
        let qsa_sel1_v = load_st_i32_vec(&ti_st, "qsa_selected_1");
        let qsa_sel2_v = load_st_i32_vec(&ti_st, "qsa_selected_2");
        let qsa_stride1 = qsa_sel1_v.len();
        let qsa_stride2 = qsa_sel2_v.len();
        let mut qsa_sel1_seq_v = vec![0i32; prefix_len * qsa_stride1];
        qsa_sel1_seq_v[(prefix_len - 1) * qsa_stride1..].copy_from_slice(&qsa_sel1_v);
        let qsa_sel1 = alloc_i32_from(&cuda, &qsa_sel1_seq_v);
        let qsa_k2 = cuda
            .alloc_from(&load_st_f32_vec(&ti_st, "qsa_k_2"))
            .expect("k2");
        let qsa_v2 = cuda
            .alloc_from(&load_st_f32_vec(&ti_st, "qsa_v_2"))
            .expect("v2");
        let mut qsa_sel2_seq_v = vec![0i32; prefix_len * qsa_stride2];
        qsa_sel2_seq_v[(prefix_len - 1) * qsa_stride2..].copy_from_slice(&qsa_sel2_v);
        let qsa_sel2 = alloc_i32_from(&cuda, &qsa_sel2_seq_v);

        let kv_stride = (cfg.qsa_num_kv_heads * cfg.qsa_head_dim) as usize;
        let mut kv_caches = Vec::with_capacity(3);
        for idx in 0..3 {
            let mut k_buf = cuda.alloc_f16(prefix_len * kv_stride).expect("kv k");
            let mut v_buf = cuda.alloc_f16(prefix_len * kv_stride).expect("kv v");
            if idx == 1 {
                store_kv_f16_rows(
                    &cuda, &mut k_buf, &mut v_buf, &qsa_k1, &qsa_v1, 0, 0, prefix_len, kv_stride,
                    prefix_len,
                )
                .unwrap();
            } else if idx == 2 {
                store_kv_f16_rows(
                    &cuda, &mut k_buf, &mut v_buf, &qsa_k2, &qsa_v2, 0, 0, prefix_len, kv_stride,
                    prefix_len,
                )
                .unwrap();
            }
            kv_caches.push(Some(DeviceKv {
                storage: DeviceKvStorage::F16 { k: k_buf, v: v_buf },
                kv_stride,
                cache_len: prefix_len,
                ring: false,
                qsa_tail: None,
                qsa_blocks: None,
            }));
        }

        let d_gdn_state = cuda
            .alloc_from(&load_st_f32_vec(&ti_st, "gdn_state_2"))
            .expect("gdn_state_2");
        let d_gdn_bnd_x = cuda
            .alloc_from(&load_st_f32_vec(&ti_st, "gdn_bnd_x_2"))
            .expect("gdn_bnd_x_2");
        let bnd_valid_i32 = load_st_i32_vec(&ti_st, "gdn_bnd_valid_2");
        let bnd_valid = [
            bnd_valid_i32[0] != 0,
            bnd_valid_i32[1] != 0,
            bnd_valid_i32[2] != 0,
        ];

        let mut scratch = Scratch::new(&cuda, &minimal_test_dims(hidden, vocab)).expect("scratch");
        let ctx_base = SidecarTargetCtx {
            cuda: &cuda,
            blas: &blas,
            mma_terms: MmaTerms::One,
            int8_decode: Int8Decode::Fast,
            embedding: &embed_w,
            resident_embedding: Some(&embed_res),
            embedding_norm: None,
            output: &lm_res,
            lm_head_screen: None,
            target_hidden: hidden,
            embedding_multiplier: 1.0,
            mu_p_scale: 1.0,
            lm_head_multiplier: 1.0,
            final_logit_softcap: 0.0,
            rms_epsilon: cfg.rms_norm_eps as f32,
            unpadded_vocab_size: vocab,
            kv_cache: &kv_caches,
            gdn_states: &[(2, &d_gdn_state)],
            gdn_boundaries: &[(2, &d_gdn_bnd_x, bnd_valid)],
            target_pos: 0,
        };
        let n = cfg.num_proposals as usize;
        let k_cand = (cfg.pass1_topk_cand as usize).min(vocab);

        // Round 1: target_pos == 0 (captures first graph).
        assert_dspine2_graph_parity(
            &cuda,
            &mut ungraphed,
            &mut graphed,
            &ctx_base,
            &mut scratch,
            anchor,
            n,
            k_cand,
            "target_pos=0",
        );
        assert_eq!(graphed.graphs.execs.len(), 1);
        assert!(ungraphed.graphs.execs.is_empty());

        // Commit state with empty qsa_indices (sparse_len == 0) and advance target_pos.
        let aux1_seq = cuda.alloc_f32(prefix_len * hidden).unwrap();
        let aux2_seq = cuda.alloc_f32(prefix_len * hidden).unwrap();
        let fh_seq = cuda.alloc_f32(prefix_len * hidden).unwrap();
        copy_d2d(
            &cuda,
            &aux1_seq,
            (prefix_len - 1) * hidden,
            &d_aux_prev_0,
            0,
            hidden,
        )
        .unwrap();
        copy_d2d(
            &cuda,
            &aux2_seq,
            (prefix_len - 1) * hidden,
            &d_aux_prev_1,
            0,
            hidden,
        )
        .unwrap();
        copy_d2d(
            &cuda,
            &fh_seq,
            (prefix_len - 1) * hidden,
            &d_h_prev,
            0,
            hidden,
        )
        .unwrap();
        let dense_commit_taps = SidecarCapturedTaps {
            start_pos: 0,
            seq_len: prefix_len,
            hidden_taps: &[],
            aux_prev_taps: &[(1, aux1_seq), (2, aux2_seq)],
            final_hidden: Some(&fh_seq),
            gdn_views: &[],
            qsa_indices: &[],
        };
        ungraphed
            .on_target_commit(&ctx_base, &dense_commit_taps)
            .unwrap();
        graphed
            .on_target_commit(&ctx_base, &dense_commit_taps)
            .unwrap();

        let ctx_pos_mid = SidecarTargetCtx {
            target_pos: prefix_len - 2,
            ..ctx_base
        };
        assert_dspine2_graph_parity(
            &cuda,
            &mut ungraphed,
            &mut graphed,
            &ctx_pos_mid,
            &mut scratch,
            anchor,
            n,
            k_cand,
            "target_pos=prefix_len-2 dense",
        );
        assert_eq!(graphed.graphs.execs.len(), 2);

        // Changing target_pos while keeping sparse_len == 0 must replay the cached graph.
        let ctx_pos_full = SidecarTargetCtx {
            target_pos: prefix_len,
            ..ctx_base
        };
        assert_dspine2_graph_parity(
            &cuda,
            &mut ungraphed,
            &mut graphed,
            &ctx_pos_full,
            &mut scratch,
            anchor,
            n,
            k_cand,
            "target_pos=prefix_len dense replay",
        );
        assert_eq!(graphed.graphs.execs.len(), 2);

        // Transition sparse_len 0 -> oracle stride and verify oracle tokens match.
        let aux1_seq2 = cuda.alloc_f32(prefix_len * hidden).unwrap();
        let aux2_seq2 = cuda.alloc_f32(prefix_len * hidden).unwrap();
        let fh_seq2 = cuda.alloc_f32(prefix_len * hidden).unwrap();
        copy_d2d(
            &cuda,
            &aux1_seq2,
            0,
            &dense_commit_taps.aux_prev_taps[0].1,
            0,
            prefix_len * hidden,
        )
        .unwrap();
        copy_d2d(
            &cuda,
            &aux2_seq2,
            0,
            &dense_commit_taps.aux_prev_taps[1].1,
            0,
            prefix_len * hidden,
        )
        .unwrap();
        copy_d2d(&cuda, &fh_seq2, 0, &fh_seq, 0, prefix_len * hidden).unwrap();
        let sparse_commit_taps = SidecarCapturedTaps {
            start_pos: 0,
            seq_len: prefix_len,
            hidden_taps: &[],
            aux_prev_taps: &[(1, aux1_seq2), (2, aux2_seq2)],
            final_hidden: Some(&fh_seq2),
            gdn_views: &[],
            qsa_indices: &[
                (1, qsa_sel1, vec![qsa_stride1; prefix_len], qsa_stride1),
                (2, qsa_sel2, vec![qsa_stride2; prefix_len], qsa_stride2),
            ],
        };
        ungraphed
            .on_target_commit(&ctx_pos_full, &sparse_commit_taps)
            .unwrap();
        graphed
            .on_target_commit(&ctx_pos_full, &sparse_commit_taps)
            .unwrap();

        let got_sparse = assert_dspine2_graph_parity(
            &cuda,
            &mut ungraphed,
            &mut graphed,
            &ctx_pos_full,
            &mut scratch,
            anchor,
            n,
            k_cand,
            "sparse_len=stride",
        );
        assert_eq!(got_sparse[..3], want_tokens[..3]);
        assert_eq!(got_sparse[5..], want_tokens[5..]);
        assert_eq!(graphed.graphs.execs.len(), 3);

        // Transition sparse_len stride -> shorter lengths (2, 3) via verify + commit.
        let aux1_ver = cuda.alloc_f32(2 * hidden).unwrap();
        let aux2_ver = cuda.alloc_f32(2 * hidden).unwrap();
        let fh_ver = cuda.alloc_f32(2 * hidden).unwrap();
        copy_d2d(&cuda, &aux1_ver, hidden, &d_aux_prev_0, 0, hidden).unwrap();
        copy_d2d(&cuda, &aux2_ver, hidden, &d_aux_prev_1, 0, hidden).unwrap();
        copy_d2d(&cuda, &fh_ver, hidden, &d_h_prev, 0, hidden).unwrap();
        let mut sel1_ver_v = vec![0i32; 2 * qsa_stride1];
        sel1_ver_v[qsa_stride1..2 * qsa_stride1].copy_from_slice(&qsa_sel1_v);
        let sel1_ver = alloc_i32_from(&cuda, &sel1_ver_v);
        let mut sel2_ver_v = vec![0i32; 2 * qsa_stride2];
        sel2_ver_v[qsa_stride2..2 * qsa_stride2].copy_from_slice(&qsa_sel2_v);
        let sel2_ver = alloc_i32_from(&cuda, &sel2_ver_v);
        let verify_taps = SidecarCapturedTaps {
            start_pos: prefix_len,
            seq_len: 2,
            hidden_taps: &[],
            aux_prev_taps: &[(1, aux1_ver), (2, aux2_ver)],
            final_hidden: Some(&fh_ver),
            gdn_views: &[],
            qsa_indices: &[
                (1, sel1_ver, vec![0, 2], qsa_stride1),
                (2, sel2_ver, vec![0, 3], qsa_stride2),
            ],
        };
        ungraphed
            .on_verify_taps(&ctx_pos_full, &verify_taps)
            .unwrap();
        graphed.on_verify_taps(&ctx_pos_full, &verify_taps).unwrap();
        ungraphed.on_commit_block(&ctx_pos_full, 2).unwrap();
        graphed.on_commit_block(&ctx_pos_full, 2).unwrap();

        assert_dspine2_graph_parity(
            &cuda,
            &mut ungraphed,
            &mut graphed,
            &ctx_pos_full,
            &mut scratch,
            anchor,
            n,
            k_cand,
            "sparse_len=2,3",
        );
        assert_eq!(graphed.graphs.execs.len(), 4);

        // Truncate (>0) keeps the graph cache; reset clears it.
        ungraphed.truncate(&cuda, prefix_len).unwrap();
        graphed.truncate(&cuda, prefix_len).unwrap();
        assert_eq!(graphed.graphs.execs.len(), 4);

        ungraphed.reset(&cuda).unwrap();
        graphed.reset(&cuda).unwrap();
        assert!(graphed.graphs.execs.is_empty());

        // Post-reset round at target_pos == 0 and then target_pos > 0.
        assert_dspine2_graph_parity(
            &cuda,
            &mut ungraphed,
            &mut graphed,
            &ctx_base,
            &mut scratch,
            anchor,
            n,
            k_cand,
            "post-reset target_pos=0",
        );
        ungraphed
            .on_target_commit(&ctx_pos_full, &sparse_commit_taps)
            .unwrap();
        graphed
            .on_target_commit(&ctx_pos_full, &sparse_commit_taps)
            .unwrap();
        let post_reset = assert_dspine2_graph_parity(
            &cuda,
            &mut ungraphed,
            &mut graphed,
            &ctx_pos_full,
            &mut scratch,
            anchor,
            n,
            k_cand,
            "post-reset target_pos=prefix_len",
        );
        assert_eq!(post_reset, got_sparse);
        assert_eq!(graphed.graphs.execs.len(), 2);

        // Also verify the screened Pass-1 path captures and replays cleanly.
        let cfg256 = make_synth_256_config();
        let weights256 = make_synth_256_weights(&cfg256);
        let mut ungraphed256 =
            DeviceDSpine2::load(&cuda, &blas, &cfg256, &weights256).expect("load ungraphed 256");
        let mut graphed256 =
            DeviceDSpine2::load(&cuda, &blas, &cfg256, &weights256).expect("load graphed 256");
        ungraphed256.allow_graphs = false;
        graphed256.allow_graphs = true;
        let h256 = cfg256.hidden_size as usize;
        let v256 = cfg256.vocab_size as usize;
        let mut cache256: WeightCache = HashMap::new();
        let embed_w256 = make_bf16_weight("target256.embed", v256, h256, 0.05);
        let lm_w256 = make_bf16_weight("target256.lm", v256, h256, 0.04);
        let embed_res256 = upload_weight(&cuda, &embed_w256, &mut cache256).expect("embed256");
        let lm_res256 = upload_weight(&cuda, &lm_w256, &mut cache256).expect("lm256");
        let screen256 = LmHeadScreen::pack_bf16(
            &cuda,
            &lm_res256.buffers.primary,
            v256,
            lm_res256.stride,
            h256,
        )
        .expect("pack screen256");
        let kv256: Vec<Option<DeviceKv>> = (0..2)
            .map(|_| {
                Some(DeviceKv {
                    storage: DeviceKvStorage::F16 {
                        k: cuda.alloc_f16(4 * 64).unwrap(),
                        v: cuda.alloc_f16(4 * 64).unwrap(),
                    },
                    kv_stride: 64,
                    cache_len: 4,
                    ring: false,
                    qsa_tail: None,
                    qsa_blocks: None,
                })
            })
            .collect();
        let mut scratch256 =
            Scratch::new(&cuda, &minimal_test_dims(h256, v256)).expect("scratch256");
        let ctx256 = SidecarTargetCtx {
            cuda: &cuda,
            blas: &blas,
            mma_terms: MmaTerms::One,
            int8_decode: Int8Decode::Fast,
            embedding: &embed_w256,
            resident_embedding: Some(&embed_res256),
            embedding_norm: None,
            output: &lm_res256,
            lm_head_screen: Some(&screen256),
            target_hidden: h256,
            embedding_multiplier: 1.0,
            mu_p_scale: 1.0,
            lm_head_multiplier: 1.0,
            final_logit_softcap: 0.0,
            rms_epsilon: cfg256.rms_norm_eps as f32,
            unpadded_vocab_size: v256,
            kv_cache: &kv256,
            gdn_states: &[],
            gdn_boundaries: &[],
            target_pos: 0,
        };
        let n256 = cfg256.num_proposals as usize;
        let k256 = (cfg256.pass1_topk_cand as usize).min(v256);
        assert_dspine2_graph_parity(
            &cuda,
            &mut ungraphed256,
            &mut graphed256,
            &ctx256,
            &mut scratch256,
            3,
            n256,
            k256,
            "screened capture",
        );
        assert_dspine2_graph_parity(
            &cuda,
            &mut ungraphed256,
            &mut graphed256,
            &ctx256,
            &mut scratch256,
            5,
            n256,
            k256,
            "screened replay",
        );
        assert_eq!(graphed256.graphs.execs.len(), 1);
    }
}
