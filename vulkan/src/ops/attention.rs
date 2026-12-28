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

#[cfg(test)]
mod tests {
    use super::{attn_decode, attn_prefill};
    use crate::{VulkanContext, as_bytes, byte_len, memory::DeviceBuffer, ops::register_all_ops};
    use mantle_testkit::max_abs_diff_checked;

    // Bypass the register templates so non-32 subgroups share each position's dot product.
    const DIM: usize = 96;
    const HEADS: usize = 6;
    const KV_HEADS: usize = 3;
    const KV_STRIDE: usize = KV_HEADS * DIM;
    const BATCH: usize = 5;
    const SEQ: usize = 45;
    const WINDOW: usize = 37;
    const Q8_SCALE: f32 = 1.0 / 64.0;

    fn reference(q: &[f32], k: &[i8], v: &[i8]) -> Vec<f32> {
        let mut out = vec![0.0; q.len()];
        for (i, (query, dst)) in q
            .as_chunks::<DIM>()
            .0
            .iter()
            .zip(out.as_chunks_mut::<DIM>().0)
            .enumerate()
        {
            let end = SEQ - BATCH + i / HEADS + 1;
            let head = i % HEADS / (HEADS / KV_HEADS);
            let offsets = (end - WINDOW..end).map(|p| p * KV_STRIDE + head * DIM);
            let mut scores = offsets
                .clone()
                .map(|base| {
                    let dot: f64 = query
                        .iter()
                        .zip(&k[base..base + DIM])
                        .map(|(&x, &y)| f64::from(x) * f64::from(y) * f64::from(Q8_SCALE))
                        .sum();
                    dot / (DIM as f64).sqrt()
                })
                .collect::<Vec<_>>();
            let max = scores.iter().copied().fold(f64::NEG_INFINITY, f64::max);
            for score in &mut scores {
                *score = (*score - max).exp();
            }
            let sum: f64 = scores.iter().sum();
            for (base, weight) in offsets.zip(scores) {
                for (out, &value) in dst.iter_mut().zip(&v[base..base + DIM]) {
                    *out += (weight / sum) as f32 * f32::from(value) * Q8_SCALE;
                }
            }
        }
        out
    }

    #[test]
    fn generic_q8_attention_preserves_scores_across_positions() {
        let Ok(mut ctx) = VulkanContext::new() else {
            return;
        };
        let dev = &ctx.device;
        register_all_ops(dev, &mut ctx.pipelines).unwrap();
        let q: Vec<f32> = (0..BATCH * HEADS * DIM)
            .map(|i| ((i * 37 % 127) as f32 - 63.0) * Q8_SCALE)
            .collect();
        let mut k: Vec<i8> = (0..SEQ * KV_STRIDE)
            .map(|i| (i * 37 % 127) as i8 - 63)
            .collect();
        let v: Vec<i8> = (0..SEQ * KV_STRIDE)
            .map(|i| (i * 23 % 113) as i8 - 56)
            .collect();
        let scales = vec![Q8_SCALE; k.len() / 32];
        let q_buf = ctx.upload_device_bytes(as_bytes(&q)).unwrap();
        let k_buf = ctx.upload_device_bytes(as_bytes(&k)).unwrap();
        let v_buf = ctx.upload_device_bytes(as_bytes(&v)).unwrap();
        let scale_buf = ctx.upload_device_bytes(as_bytes(&scales)).unwrap();
        let scale = Some(scale_buf.as_slice());
        let row_bytes = byte_len(&q[..HEADS * DIM]);
        let prefill = DeviceBuffer::new_device_local(dev, byte_len(&q)).unwrap();
        let decode = DeviceBuffer::new_device_local(dev, byte_len(&q)).unwrap();
        let ml = DeviceBuffer::new_device_local(dev, byte_len(&q[..HEADS * 2])).unwrap();
        let acc = DeviceBuffer::new_device_local(dev, row_bytes).unwrap();
        let attn_scale = (DIM as f32).sqrt().recip();

        let mut cmd = ctx.cmd.borrow_mut();
        cmd.begin(dev).unwrap();
        attn_prefill(
            dev,
            &ctx.pipelines,
            &mut cmd,
            q_buf.as_slice(),
            k_buf.as_slice(),
            scale,
            v_buf.as_slice(),
            scale,
            prefill.as_slice(),
            BATCH as u32,
            HEADS as u32,
            KV_HEADS as u32,
            DIM as u32,
            (SEQ - BATCH) as u32,
            WINDOW as u32,
            SEQ as u32,
            true,
            attn_scale,
            0.0,
            None,
        )
        .unwrap();
        for b in 0..BATCH {
            let offset = b as u64 * row_bytes;
            let end = SEQ - BATCH + b + 1;
            attn_decode(
                dev,
                &ctx.pipelines,
                &mut cmd,
                q_buf.as_slice().subslice(offset, row_bytes).unwrap(),
                k_buf.as_slice(),
                scale,
                v_buf.as_slice(),
                scale,
                decode.as_slice().subslice(offset, row_bytes).unwrap(),
                ml.as_slice(),
                acc.as_slice(),
                HEADS as u32,
                KV_HEADS as u32,
                DIM as u32,
                end as u32,
                (end - WINDOW) as u32,
                SEQ as u32,
                1,
                true,
                attn_scale,
                0.0,
                None,
            )
            .unwrap();
        }
        cmd.submit_and_wait(dev).unwrap();
        drop(cmd);

        let mut got_prefill = vec![0.0; q.len()];
        let mut got_decode = vec![0.0; q.len()];
        ctx.download_f32(prefill.as_slice(), &mut got_prefill)
            .unwrap();
        ctx.download_f32(decode.as_slice(), &mut got_decode)
            .unwrap();
        for mut buf in [q_buf, k_buf, v_buf, scale_buf, prefill, decode, ml, acc] {
            buf.destroy(dev);
        }

        let expected = reference(&q, &k, &v);
        k.rotate_left(KV_STRIDE);
        let wrong = reference(&q, &k, &v);
        for (name, got) in [("prefill", got_prefill), ("decode", got_decode)] {
            assert!(
                got.iter().all(|x| x.is_finite()),
                "{name}: non-finite output"
            );
            let diff = max_abs_diff_checked(&got, &expected, name);
            let shifted = max_abs_diff_checked(&got, &wrong, name);
            eprintln!(
                "{name} subgroup={} max error={diff} shifted keys={shifted}",
                dev.caps.subgroup_size
            );
            assert!(
                diff < 1e-5 && shifted > 1e-2,
                "{name}: error={diff} shifted keys={shifted}"
            );
        }
    }
}
