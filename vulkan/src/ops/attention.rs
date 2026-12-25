//! KV cache store and Flash-Decoding / Prefill GQA attention dispatch helpers.

use crate::cmd::CommandRecorder;
use crate::context::VulkanDevice;
use crate::error::VulkanError;
use crate::memory::BufferSlice;
use crate::pipeline::PipelineRegistry;
use crate::push_bytes;

#[repr(C)]
#[derive(Clone, Copy)]
pub struct KvStoreParams {
    pub batch: u32,
    pub kv_stride: u32,
    pub pos_start: u32,
    pub ring_len: u32,
    pub is_q8: u32,
}

#[repr(C)]
#[derive(Clone, Copy)]
pub struct AttnDecodeParams {
    pub n_heads: u32,
    pub n_kv_heads: u32,
    pub head_dim: u32,
    pub seq_len: u32,
    pub start_pos: u32,
    pub ring_len: u32,
    pub num_splits: u32,
    pub is_q8: u32,
    pub attn_scale: f32,
    pub softcap: f32,
}

#[repr(C)]
#[derive(Clone, Copy)]
pub struct AttnReduceParams {
    pub n_heads: u32,
    pub head_dim: u32,
    pub num_splits: u32,
}

#[repr(C)]
#[derive(Clone, Copy)]
pub struct AttnPrefillParams {
    pub batch: u32,
    pub n_heads: u32,
    pub n_kv_heads: u32,
    pub head_dim: u32,
    pub pos_start: u32,
    pub window: u32,
    pub ring_len: u32,
    pub is_q8: u32,
    pub attn_scale: f32,
    pub softcap: f32,
}

#[allow(clippy::too_many_arguments)]
pub fn kv_store(
    dev: &VulkanDevice,
    reg: &PipelineRegistry,
    cmd: &mut CommandRecorder,
    src: BufferSlice,
    cache_data: BufferSlice,
    cache_scales: Option<BufferSlice>,
    batch: u32,
    kv_stride: u32,
    pos_start: u32,
    ring_len: u32,
    is_q8: bool,
    label: Option<&'static str>,
) -> Result<(), VulkanError> {
    let p = KvStoreParams {
        batch,
        kv_stride,
        pos_start,
        ring_len,
        is_q8: u32::from(is_q8),
    };
    let blocks = kv_stride.div_ceil(32);
    let scales = cache_scales.unwrap_or(cache_data);
    cmd.dispatch(
        dev,
        reg.get("kv_store")?,
        &[src, cache_data, scales],
        push_bytes(&p),
        [blocks, batch, 1],
        label,
    )
}

#[allow(clippy::too_many_arguments)]
pub fn attn_decode(
    dev: &VulkanDevice,
    reg: &PipelineRegistry,
    cmd: &mut CommandRecorder,
    q: BufferSlice,
    k_data: BufferSlice,
    k_scales: Option<BufferSlice>,
    v_data: BufferSlice,
    v_scales: Option<BufferSlice>,
    dst: BufferSlice,
    partial_ml: BufferSlice,
    partial_acc: BufferSlice,
    n_heads: u32,
    n_kv_heads: u32,
    head_dim: u32,
    seq_len: u32,
    start_pos: u32,
    ring_len: u32,
    num_splits: u32,
    is_q8: bool,
    attn_scale: f32,
    softcap: f32,
    label: Option<&'static str>,
) -> Result<(), VulkanError> {
    let p = AttnDecodeParams {
        n_heads,
        n_kv_heads,
        head_dim,
        seq_len,
        start_pos,
        ring_len,
        num_splits,
        is_q8: u32::from(is_q8),
        attn_scale,
        softcap,
    };
    let ks = k_scales.unwrap_or(k_data);
    let vs = v_scales.unwrap_or(v_data);
    let attn_sg = dev.caps.subgroup_arithmetic
        && matches!(dev.caps.subgroup_size, 8 | 16 | 32 | 64)
        && 4 * dev.caps.subgroup_size <= dev.caps.max_workgroup_invocations;
    let pipe_name = if attn_sg {
        match (is_q8, head_dim) {
            (false, 64) => "attn_decode_f16_d64",
            (false, 128) => "attn_decode_f16_d128",
            (false, 256) => "attn_decode_f16_d256",
            (true, 64) => "attn_decode_q8_d64",
            (true, 128) => "attn_decode_q8_d128",
            (true, 256) => "attn_decode_q8_d256",
            _ => "attn_decode",
        }
    } else {
        "attn_decode"
    };
    let pipe = reg.get(pipe_name).or_else(|_| reg.get("attn_decode"))?;
    cmd.dispatch(
        dev,
        pipe,
        &[q, k_data, ks, v_data, vs, dst, partial_ml, partial_acc],
        push_bytes(&p),
        [n_heads, num_splits, 1],
        label,
    )?;

    if num_splits > 1 {
        cmd.barrier(dev);
        let rp = AttnReduceParams {
            n_heads,
            head_dim,
            num_splits,
        };
        cmd.dispatch(
            dev,
            reg.get("attn_decode_reduce")?,
            &[partial_ml, partial_acc, dst],
            push_bytes(&rp),
            [n_heads, 1, 1],
            label,
        )?;
    }
    Ok(())
}

#[allow(clippy::too_many_arguments)]
pub fn attn_prefill(
    dev: &VulkanDevice,
    reg: &PipelineRegistry,
    cmd: &mut CommandRecorder,
    q: BufferSlice,
    k_data: BufferSlice,
    k_scales: Option<BufferSlice>,
    v_data: BufferSlice,
    v_scales: Option<BufferSlice>,
    dst: BufferSlice,
    batch: u32,
    n_heads: u32,
    n_kv_heads: u32,
    head_dim: u32,
    pos_start: u32,
    window: u32,
    ring_len: u32,
    is_q8: bool,
    attn_scale: f32,
    softcap: f32,
    label: Option<&'static str>,
) -> Result<(), VulkanError> {
    let p = AttnPrefillParams {
        batch,
        n_heads,
        n_kv_heads,
        head_dim,
        pos_start,
        window,
        ring_len,
        is_q8: u32::from(is_q8),
        attn_scale,
        softcap,
    };
    let ks = k_scales.unwrap_or(k_data);
    let vs = v_scales.unwrap_or(v_data);
    cmd.dispatch(
        dev,
        reg.get("attn_prefill")?,
        &[q, k_data, ks, v_data, vs, dst],
        push_bytes(&p),
        [n_heads, batch, 1],
        label,
    )
}

#[repr(C)]
#[derive(Clone, Copy)]
pub struct QkPrepDecodeParams {
    pub n_heads: u32,
    pub n_kv_heads: u32,
    pub head_dim: u32,
    pub half_rotary: u32,
    pub pos: u32,
    pub ring_len: u32,
    pub has_q_norm: u32,
    pub has_k_norm: u32,
    pub is_q8: u32,
    pub eps: f32,
    pub rope_attn_scale: f32,
}

#[allow(clippy::too_many_arguments)]
pub fn qk_prep_decode(
    dev: &VulkanDevice,
    reg: &PipelineRegistry,
    cmd: &mut CommandRecorder,
    q: BufferSlice,
    k: BufferSlice,
    v: BufferSlice,
    q_norm: Option<BufferSlice>,
    k_norm: Option<BufferSlice>,
    inv_freq: Option<BufferSlice>,
    k_cache: BufferSlice,
    k_scales: Option<BufferSlice>,
    v_cache: BufferSlice,
    v_scales: Option<BufferSlice>,
    n_heads: u32,
    n_kv_heads: u32,
    head_dim: u32,
    half_rotary: u32,
    pos: u32,
    ring_len: u32,
    is_q8: bool,
    eps: f32,
    rope_attn_scale: f32,
    label: Option<&'static str>,
) -> Result<(), VulkanError> {
    let p = QkPrepDecodeParams {
        n_heads,
        n_kv_heads,
        head_dim,
        half_rotary,
        pos,
        ring_len,
        has_q_norm: u32::from(q_norm.is_some()),
        has_k_norm: u32::from(k_norm.is_some()),
        is_q8: u32::from(is_q8),
        eps,
        rope_attn_scale,
    };
    let qn = q_norm.unwrap_or(q);
    let kn = k_norm.unwrap_or(k);
    let inv = inv_freq.unwrap_or(q);
    let ks = k_scales.unwrap_or(k_cache);
    let vs = v_scales.unwrap_or(v_cache);
    cmd.dispatch(
        dev,
        reg.get("qk_prep_decode")?,
        &[q, k, v, qn, kn, inv, k_cache, ks, v_cache, vs],
        push_bytes(&p),
        [n_heads + 2 * n_kv_heads, 1, 1],
        label,
    )
}
