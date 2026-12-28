//! Per-layer KV cache allocation and planning for `VulkanModel`.

use mantle_engine::runtime::Instance;

use crate::context::VulkanDevice;
use crate::error::VulkanError;
use crate::memory::DeviceBuffer;
use crate::model::options::VulkanKvType;

pub struct KvCacheLayer {
    pub k_data: DeviceBuffer,
    pub k_scales: Option<DeviceBuffer>,
    pub v_data: DeviceBuffer,
    pub v_scales: Option<DeviceBuffer>,
    pub ring_len: usize,
    pub kv_stride: usize,
    pub is_q8: bool,
}

impl KvCacheLayer {
    pub fn new(
        dev: &VulkanDevice,
        ring_len: usize,
        kv_stride: usize,
        kv_type: VulkanKvType,
    ) -> Result<Self, VulkanError> {
        let is_q8 = kv_type == VulkanKvType::Q8;
        let data_bytes = if is_q8 {
            ring_len * kv_stride
        } else {
            ring_len * kv_stride * 2
        };
        let k_data = DeviceBuffer::new_device_local(dev, data_bytes as u64)?;
        let v_data = DeviceBuffer::new_device_local(dev, data_bytes as u64)?;
        let (k_scales, v_scales) = if is_q8 {
            let scale_bytes = (ring_len * (kv_stride / 32) * 4) as u64;
            (
                Some(DeviceBuffer::new_device_local(dev, scale_bytes)?),
                Some(DeviceBuffer::new_device_local(dev, scale_bytes)?),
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
            kv_stride,
            is_q8,
        })
    }

    pub fn destroy(&mut self, dev: &VulkanDevice) {
        self.k_data.destroy(dev);
        self.v_data.destroy(dev);
        if let Some(ref mut s) = self.k_scales {
            s.destroy(dev);
        }
        if let Some(ref mut s) = self.v_scales {
            s.destroy(dev);
        }
    }
}

pub fn layer_ring_len(instance: &Instance, layer_idx: usize, context: usize) -> usize {
    let layer = &instance.layers[layer_idx];
    super::kv_window::ring_len(layer.attn_window, layer.store_full_kv, context)
}

pub fn planned_kv_bytes(instance: &Instance, kv_type: VulkanKvType, context: usize) -> usize {
    let mut total = 0usize;
    for (i, layer) in instance.layers.iter().enumerate() {
        if layer.is_recurrent || layer.shared_kv_source.is_some() {
            continue;
        }
        let ring = layer_ring_len(instance, i, context);
        let stride = layer.head_kv * layer.head_dim;
        if let Some(indexer) = &layer.qsa_indexer {
            total += super::qwen4::cache_bytes(indexer, stride, context, kv_type);
        }
        let per_side = match kv_type {
            VulkanKvType::F16 => ring * stride * 2,
            VulkanKvType::Q8 => ring * stride + ring * (stride / 32) * 4,
        };
        total += per_side * 2;
    }
    total
}
