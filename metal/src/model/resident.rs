//! Resident weight and vector uploads into unified-memory `MetalArena`.

use mantle_engine::runtime::Weight;
use mantle_kernels::gemm::layout::quant_layout;
use mcf::DType;

use crate::as_bytes;
use crate::context::MetalDevice;
use crate::error::MetalError;
use crate::memory::{BufferSlice, MetalArena};

#[derive(Clone, Debug)]
pub struct WeightMeta {
    pub dtype: DType,
    pub rows: usize,
    pub cols: usize,
    pub stride: usize,
    pub data_off: usize,
    pub scale_off: usize,
    pub sub_scale_off: usize,
    pub blocks_per_row: usize,
    pub super_blocks_per_row: usize,
}

impl WeightMeta {
    pub fn dense(dtype: DType, rows: usize, cols: usize, stride: usize) -> Self {
        Self {
            dtype,
            rows,
            cols,
            stride,
            data_off: 0,
            scale_off: 0,
            sub_scale_off: 0,
            blocks_per_row: 0,
            super_blocks_per_row: 0,
        }
    }

    pub fn quant(
        dtype: DType,
        rows: usize,
        cols: usize,
        data_off: usize,
        scale_off: usize,
        sub_scale_off: usize,
    ) -> Self {
        let blocks_per_row = cols.div_ceil(32);
        let super_blocks_per_row = blocks_per_row.div_ceil(8);
        Self {
            dtype,
            rows,
            cols,
            stride: cols,
            data_off,
            scale_off,
            sub_scale_off,
            blocks_per_row,
            super_blocks_per_row,
        }
    }
}

#[derive(Clone)]
pub struct DeviceWeight {
    pub slice: BufferSlice,
    pub meta: WeightMeta,
}

pub fn planned_weight_bytes(w: &Weight) -> usize {
    w.raw().len()
}

pub fn upload_weight(
    dev: &MetalDevice,
    arena: &mut MetalArena,
    w: &Weight,
) -> Result<DeviceWeight, MetalError> {
    let mat = w.mat();
    let raw = w.raw();
    let meta = match mat.dtype {
        DType::F32 | DType::BF16 | DType::F16 => {
            WeightMeta::dense(mat.dtype, mat.rows, mat.cols, mat.stride)
        }
        other => {
            let layout = quant_layout(mat.rows, mat.cols, other, raw.len()).map_err(|msg| {
                MetalError::Quant {
                    tensor: w.name().to_string(),
                    message: msg,
                }
            })?;
            WeightMeta::quant(
                other,
                mat.rows,
                mat.cols,
                layout.data_off,
                layout.scale_off,
                layout.sub_scale_off,
            )
        }
    };

    let slice = arena.upload(dev, raw)?;
    Ok(DeviceWeight { slice, meta })
}

pub fn upload_f32_slice(
    dev: &MetalDevice,
    arena: &mut MetalArena,
    data: &[f32],
) -> Result<BufferSlice, MetalError> {
    arena.upload(dev, as_bytes(data))
}
