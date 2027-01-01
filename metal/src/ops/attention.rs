//! KV store, split-KV decode attention (F16/Q8), and causal prefill attention dispatches.

use crate::cmd::CommandRecorder;
use crate::context::MetalDevice;
use crate::error::MetalError;
use crate::memory::BufferSlice;
use crate::ops::{AttnDecodeParams, AttnPrefillParams, KvStoreParams};
use crate::pipeline::PipelineRegistry;
use crate::push_bytes;

#[allow(clippy::too_many_arguments)]
pub fn dispatch_kv_store_f16(
    dev: &MetalDevice,
    reg: &mut PipelineRegistry,
    cmd: &mut CommandRecorder,
    k: BufferSlice,
    v: BufferSlice,
    kv_k: BufferSlice,
    kv_v: BufferSlice,
    params: KvStoreParams,
) -> Result<(), MetalError> {
    let pipe = reg.get(dev, "kv_store_f16")?;
    cmd.dispatch(
        dev,
        pipe,
        &[k, v, kv_k, kv_v],
        push_bytes(&params),
        [
            u64::from(params.head_dim).div_ceil(32),
            u64::from(params.head_kv),
            u64::from(params.count),
        ],
        [32, 1, 1],
        Some("kv_store_f16"),
    )
}

#[allow(clippy::too_many_arguments)]
pub fn dispatch_kv_store_q8(
    dev: &MetalDevice,
    reg: &mut PipelineRegistry,
    cmd: &mut CommandRecorder,
    k: BufferSlice,
    v: BufferSlice,
    kv_k: BufferSlice,
    kv_v: BufferSlice,
    kv_ks: BufferSlice,
    kv_vs: BufferSlice,
    params: KvStoreParams,
) -> Result<(), MetalError> {
    let pipe = reg.get(dev, "kv_store_q8")?;
    cmd.dispatch(
        dev,
        pipe,
        &[k, v, kv_k, kv_v, kv_ks, kv_vs],
        push_bytes(&params),
        [
            u64::from(params.head_kv).div_ceil(32),
            u64::from(params.count),
            1,
        ],
        [32, 1, 1],
        Some("kv_store_q8"),
    )
}

#[allow(clippy::too_many_arguments)]
pub fn dispatch_attn_decode_f16(
    dev: &MetalDevice,
    reg: &mut PipelineRegistry,
    cmd: &mut CommandRecorder,
    q: BufferSlice,
    kv_k: BufferSlice,
    kv_v: BufferSlice,
    partial_ml: BufferSlice,
    partial_acc: BufferSlice,
    out: BufferSlice,
    params: AttnDecodeParams,
) -> Result<(), MetalError> {
    let p_dec = reg.get(dev, "attn_decode_f16")?;
    cmd.dispatch(
        dev,
        p_dec,
        &[q, kv_k, kv_v, partial_ml.clone(), partial_acc.clone()],
        push_bytes(&params),
        [u64::from(params.head_count), u64::from(params.splits), 1],
        [64, 1, 1],
        Some("attn_decode_f16"),
    )?;
    cmd.barrier();
    let p_red = reg.get(dev, "attn_decode_reduce")?;
    cmd.dispatch(
        dev,
        p_red,
        &[partial_ml, partial_acc, out],
        push_bytes(&params),
        [
            u64::from(params.head_dim).div_ceil(32),
            u64::from(params.head_count),
            1,
        ],
        [32, 1, 1],
        Some("attn_decode_reduce"),
    )
}

#[allow(clippy::too_many_arguments)]
pub fn dispatch_attn_decode_q8(
    dev: &MetalDevice,
    reg: &mut PipelineRegistry,
    cmd: &mut CommandRecorder,
    q: BufferSlice,
    kv_k: BufferSlice,
    kv_v: BufferSlice,
    kv_ks: BufferSlice,
    kv_vs: BufferSlice,
    partial_ml: BufferSlice,
    partial_acc: BufferSlice,
    out: BufferSlice,
    params: AttnDecodeParams,
) -> Result<(), MetalError> {
    let p_dec = reg.get(dev, "attn_decode_q8")?;
    cmd.dispatch(
        dev,
        p_dec,
        &[
            q,
            kv_k,
            kv_v,
            kv_ks,
            kv_vs,
            partial_ml.clone(),
            partial_acc.clone(),
        ],
        push_bytes(&params),
        [u64::from(params.head_count), u64::from(params.splits), 1],
        [64, 1, 1],
        Some("attn_decode_q8"),
    )?;
    cmd.barrier();
    let p_red = reg.get(dev, "attn_decode_reduce")?;
    cmd.dispatch(
        dev,
        p_red,
        &[partial_ml, partial_acc, out],
        push_bytes(&params),
        [
            u64::from(params.head_dim).div_ceil(32),
            u64::from(params.head_count),
            1,
        ],
        [32, 1, 1],
        Some("attn_decode_reduce"),
    )
}

#[allow(clippy::too_many_arguments)]
pub fn dispatch_attn_prefill(
    dev: &MetalDevice,
    reg: &mut PipelineRegistry,
    cmd: &mut CommandRecorder,
    q: BufferSlice,
    kv_k: BufferSlice,
    kv_v: BufferSlice,
    out: BufferSlice,
    params: AttnPrefillParams,
) -> Result<(), MetalError> {
    let pipe = reg.get(dev, "attn_prefill")?;
    cmd.dispatch(
        dev,
        pipe,
        &[q, kv_k, kv_v, out],
        push_bytes(&params),
        [u64::from(params.head_count), u64::from(params.count), 1],
        [64, 1, 1],
        Some("attn_prefill"),
    )
}
