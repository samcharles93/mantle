//! Resident weight and vector uploads into `DeviceArena`.

use mantle_engine::runtime::Weight;
use mantle_kernels::gemm::layout::quant_layout;
use mcf::DType;

use crate::as_bytes;
use crate::cmd::CommandRecorder;
use crate::context::VulkanDevice;
use crate::error::VulkanError;
use crate::memory::{BufferSlice, DeviceArena, StagingBuffer};
use crate::ops::matmul::WeightMeta;

#[derive(Clone, Debug)]
pub struct DeviceWeight {
    pub slice: BufferSlice,
    pub meta: WeightMeta,
}

pub fn planned_weight_bytes(w: &Weight) -> usize {
    w.raw().len()
}

pub fn upload_weight(
    dev: &VulkanDevice,
    arena: &mut DeviceArena,
    staging: &StagingBuffer,
    cmd: &mut CommandRecorder,
    w: &Weight,
) -> Result<DeviceWeight, VulkanError> {
    let mat = w.mat();
    let raw = w.raw();
    let meta = match mat.dtype {
        DType::F32 | DType::BF16 | DType::F16 => {
            WeightMeta::dense(mat.dtype, mat.rows, mat.cols, mat.stride)
        }
        other => {
            let layout = quant_layout(mat.rows, mat.cols, other, raw.len()).map_err(|msg| {
                VulkanError::Quant {
                    tensor: w.name().to_string(),
                    message: msg,
                }
            })?;
            WeightMeta::quant(other, mat.rows, mat.cols, &layout)
        }
    };

    let slice = arena.alloc(dev, raw.len() as u64)?;
    staging.upload_bytes(dev, cmd, slice, raw)?;
    Ok(DeviceWeight { slice, meta })
}

pub fn upload_f32_slice(
    dev: &VulkanDevice,
    arena: &mut DeviceArena,
    staging: &StagingBuffer,
    cmd: &mut CommandRecorder,
    data: &[f32],
) -> Result<BufferSlice, VulkanError> {
    let bytes = as_bytes(data);
    let slice = arena.alloc(dev, bytes.len().max(4) as u64)?;
    if !bytes.is_empty() {
        staging.upload_bytes(dev, cmd, slice, bytes)?;
    }
    Ok(slice)
}
