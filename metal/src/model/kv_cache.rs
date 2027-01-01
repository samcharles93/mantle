//! Per-layer KV cache allocation and memory planning for `MetalModel`.

use mantle_engine::runtime::Instance;

use crate::context::MetalDevice;
use crate::error::MetalError;
use crate::memory::MetalBuffer;
use crate::model::options::MetalKvType;

pub struct KvCacheLayer {
    pub k_data: MetalBuffer,
    pub k_scales: Option<MetalBuffer>,
    pub v_data: MetalBuffer,
    pub v_scales: Option<MetalBuffer>,
    pub ring_len: usize,
    pub head_kv: usize,
    pub head_dim: usize,
    pub is_q8: bool,
}

impl KvCacheLayer {
    pub fn new(
        dev: &MetalDevice,
        ring_len: usize,
        head_kv: usize,
        head_dim: usize,
        kv_type: MetalKvType,
    ) -> Result<Self, MetalError> {
        let is_q8 = kv_type == MetalKvType::Q8;
        let stride = head_kv * head_dim;
        let data_bytes = if is_q8 {
            ring_len * stride
        } else {
            ring_len * stride * 2
        };
        let k_data = MetalBuffer::new_shared(dev, data_bytes as u64)?;
        let v_data = MetalBuffer::new_shared(dev, data_bytes as u64)?;
        let (k_scales, v_scales) = if is_q8 {
            let scale_bytes = (ring_len * head_kv * 4) as u64;
            (
                Some(MetalBuffer::new_shared(dev, scale_bytes)?),
                Some(MetalBuffer::new_shared(dev, scale_bytes)?),
            )
        } else {
            (None, None)
        };
        Ok(Self {
            k_data,
            k_scales,
            v_data,
            v_scales,
            ring_len,
            head_kv,
            head_dim,
            is_q8,
        })
    }

    pub fn zero(&self) {
        self.k_data.zero();
        self.v_data.zero();
        if let Some(ref s) = self.k_scales {
            s.zero();
        }
        if let Some(ref s) = self.v_scales {
            s.zero();
        }
    }
}

pub fn layer_ring_len(instance: &Instance, layer_idx: usize, context: usize) -> usize {
    let layer = &instance.layers[layer_idx];
    if layer.attn_window > 0 && !layer.store_full_kv {
        layer.attn_window.min(context)
    } else {
        context
    }
}

pub fn planned_kv_bytes(instance: &Instance, kv_type: MetalKvType, context: usize) -> usize {
    let mut total = 0usize;
    for (i, layer) in instance.layers.iter().enumerate() {
        if layer.is_recurrent || layer.shared_kv_source.is_some() {
            continue;
        }
        let ring = layer_ring_len(instance, i, context);
        let stride = layer.head_kv * layer.head_dim;
        let per_side = match kv_type {
            MetalKvType::F16 => ring * stride * 2,
            MetalKvType::Q8 => ring * stride + ring * layer.head_kv * 4,
        };
        total += per_side * 2;
    }
    total
}
