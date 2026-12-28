//! Dense and quantized GEMV (M=1) and tiled GEMM (M>1) dispatch helpers.

use mcf::DType;

use crate::cmd::CommandRecorder;
use crate::context::VulkanDevice;
use crate::error::VulkanError;
use crate::memory::BufferSlice;
use crate::ops::grid_2d;
use crate::pipeline::PipelineRegistry;
use crate::push_bytes;

#[repr(C)]
#[derive(Clone, Copy)]
pub struct QuantActParams {
    pub m: u32,
    pub cols: u32,
    pub blocks_per_row: u32,
    pub mode: u32,
}

#[repr(C)]
#[derive(Clone, Copy)]
pub struct DenseGemvParams {
    pub rows: u32,
    pub cols: u32,
    pub stride: u32,
    pub accumulate: u32,
}

#[repr(C)]
#[derive(Clone, Copy)]
pub struct Q8Q4GemvParams {
    pub rows: u32,
    pub blocks_per_row: u32,
    pub data_off_u32: u32,
    pub accumulate: u32,
}

#[repr(C)]
#[derive(Clone, Copy)]
pub struct K4K6GemvParams {
    pub rows: u32,
    pub blocks_per_row: u32,
    pub super_blocks_per_row: u32,
    pub sub_off_u8: u32,
    pub data_off: u32,
    pub accumulate: u32,
}

#[repr(C)]
#[derive(Clone, Copy)]
pub struct Nq4GemvParams {
    pub rows: u32,
    pub blocks_per_row: u32,
    pub groups_per_row: u32,
    pub group_blocks: u32,
    pub data_off_u32: u32,
    pub accumulate: u32,
}

#[repr(C)]
#[derive(Clone, Copy)]
pub struct DenseGemmParams {
    pub m: u32,
    pub n: u32,
    pub k: u32,
    pub stride_b: u32,
    pub accumulate: u32,
}

#[repr(C)]
#[derive(Clone, Copy)]
pub struct Q8Q4GemmParams {
    pub m: u32,
    pub n: u32,
    pub k: u32,
    pub blocks_per_row: u32,
    pub data_off: u32,
    pub accumulate: u32,
}

#[repr(C)]
#[derive(Clone, Copy)]
pub struct K4K6GemmParams {
    pub m: u32,
    pub n: u32,
    pub k: u32,
    pub blocks_per_row: u32,
    pub super_blocks_per_row: u32,
    pub sub_off_u8: u32,
    pub data_off_u8: u32,
    pub accumulate: u32,
}

#[repr(C)]
#[derive(Clone, Copy)]
pub struct Nq4GemmParams {
    pub m: u32,
    pub n: u32,
    pub k: u32,
    pub blocks_per_row: u32,
    pub groups_per_row: u32,
    pub group_blocks: u32,
    pub data_off_u8: u32,
    pub accumulate: u32,
}

#[repr(C)]
pub(super) struct AffineTernaryParams {
    rows: u32,
    cols: u32,
    batch: u32,
    groups_per_row: u32,
    group_size: u32,
    data_off: u32,
    bias_off: u32,
    dtype: u32,
    accumulate: u32,
}

#[repr(C)]
pub(super) struct TcParams {
    rows: u32,
    cols: u32,
    batch: u32,
    groups_per_row: u32,
    group_size: u32,
    data_off: u32,
    bits: u32,
    accumulate: u32,
    signs_lo: u32,
    signs_hi: u32,
    scale: f32,
}

const TC_SIGNS_LO: u32 = mcf::TC_RHT_SIGNS as u32;
const TC_SIGNS_HI: u32 = (mcf::TC_RHT_SIGNS >> 32) as u32;

/// Metadata describing a dense or quantized weight matrix stored in device memory.
#[derive(Clone, Copy, Debug)]
pub struct WeightMeta {
    pub dtype: DType,
    pub rows: u32,
    pub cols: u32,
    pub stride_elems: u32,
    pub blocks_per_row: u32,
    pub super_blocks_per_row: u32,
    pub groups_per_row: u32,
    pub group_blocks: u32,
    pub sub_off_u8: u32,
    pub data_off_u8: u32,
}

impl WeightMeta {
    pub fn dense(dtype: DType, rows: usize, cols: usize, stride_elems: usize) -> Self {
        Self {
            dtype,
            rows: rows as u32,
            cols: cols as u32,
            stride_elems: stride_elems as u32,
            blocks_per_row: 0,
            super_blocks_per_row: 0,
            groups_per_row: 0,
            group_blocks: 0,
            sub_off_u8: 0,
            data_off_u8: 0,
        }
    }

    pub fn quant(
        dtype: DType,
        rows: usize,
        cols: usize,
        layout: &mantle_kernels::gemm::layout::QuantLayout,
    ) -> Self {
        Self {
            dtype,
            rows: rows as u32,
            cols: cols as u32,
            stride_elems: cols as u32,
            blocks_per_row: layout.blocks_per_row as u32,
            super_blocks_per_row: if layout.family == mantle_kernels::gemm::layout::Family::K {
                layout.blocks_per_row.div_ceil(8) as u32
            } else {
                0
            },
            groups_per_row: layout.groups_per_row as u32,
            group_blocks: if layout.group > 0 {
                (layout.group / 32).max(1) as u32
            } else {
                0
            },
            sub_off_u8: if dtype.is_aq() {
                layout.bias_off as u32
            } else {
                layout.sub_scale_off as u32
            },
            data_off_u8: layout.data_off as u32,
        }
    }

    pub fn is_quant(&self) -> bool {
        !matches!(self.dtype, DType::F32 | DType::BF16 | DType::F16)
    }

    /// Affine and ternary projections read spatial f32 activations. Trellis
    /// projections transform the full f32 blocks before the dot product.
    pub(crate) fn needs_q8(&self) -> bool {
        matches!(self.dtype, DType::Q8 | DType::K4 | DType::Q4 | DType::K6) || self.dtype.is_nq()
    }

    pub(super) fn tc_params(&self, batch: u32, accumulate: bool, scale: f32) -> TcParams {
        let (bits, group_size) = mcf::tc_params(self.dtype).expect("trellis dtype");
        TcParams {
            rows: self.rows,
            cols: self.cols,
            batch,
            groups_per_row: self.groups_per_row,
            group_size,
            data_off: self.data_off_u8,
            bits,
            accumulate: u32::from(accumulate),
            signs_lo: TC_SIGNS_LO,
            signs_hi: TC_SIGNS_HI,
            scale,
        }
    }

    fn affine_params(
        &self,
        batch: u32,
        accumulate: bool,
    ) -> Result<AffineTernaryParams, VulkanError> {
        Ok(AffineTernaryParams {
            rows: self.rows,
            cols: self.cols,
            batch,
            groups_per_row: self.groups_per_row,
            group_size: self.group_blocks * 32,
            data_off: self.data_off_u8,
            bias_off: self.sub_off_u8,
            dtype: self.embed_dtype_code()?,
            accumulate: u32::from(accumulate),
        })
    }

    fn nq_params(&self, accumulate: bool) -> Nq4GemvParams {
        Nq4GemvParams {
            rows: self.rows,
            blocks_per_row: self.blocks_per_row,
            groups_per_row: self.groups_per_row,
            group_blocks: self.group_blocks,
            data_off_u32: self.data_off_u8 / 4,
            accumulate: u32::from(accumulate),
        }
    }

    pub fn embed_dtype_code(&self) -> Result<u32, VulkanError> {
        match self.dtype {
            DType::F32 => Ok(0),
            DType::BF16 => Ok(1),
            DType::F16 => Ok(2),
            DType::Q8 => Ok(3),
            DType::K4 => Ok(4),
            DType::Q4 => Ok(5),
            DType::K6 => Ok(6),
            d if d.is_nq() => Ok(7),
            d if d.is_aq() => match mcf::aq_params(d).expect("affine dtype").0 {
                mcf::AqForm::Offset => Ok(8),
                mcf::AqForm::Min => Ok(9),
            },
            d if d.is_tq() => Ok(10),
            other => Err(VulkanError::Unsupported(format!("embedding dtype {other}"))),
        }
    }
}

/// Quantizes `[m, cols]` f32 activations into `xq` and `xs` on the GPU.
#[allow(clippy::too_many_arguments)]
pub fn quantize_act_q8(
    dev: &VulkanDevice,
    reg: &PipelineRegistry,
    cmd: &mut CommandRecorder,
    x: BufferSlice,
    xq: BufferSlice,
    xs: BufferSlice,
    m: u32,
    cols: u32,
    mode: u32,
    label: Option<&'static str>,
) -> Result<(), VulkanError> {
    let bpr = cols.div_ceil(32);
    let params = QuantActParams {
        m,
        cols,
        blocks_per_row: bpr,
        mode,
    };
    let pipe = reg.get("quantize_act_q8")?;
    cmd.dispatch(
        dev,
        pipe,
        &[x, xq, xs],
        push_bytes(&params),
        [bpr, m, 1],
        label,
    )
}

/// Dispatches M=1 GEMV for dense or quantized weights.
/// For formats using Q8 activations, `act_q` and `act_s` must already be quantized from `x`.
#[allow(clippy::too_many_arguments)]
pub fn dispatch_gemv(
    dev: &VulkanDevice,
    reg: &PipelineRegistry,
    cmd: &mut CommandRecorder,
    w: BufferSlice,
    meta: &WeightMeta,
    x: BufferSlice,
    act_q: BufferSlice,
    act_s: BufferSlice,
    dst: BufferSlice,
    accumulate: bool,
    label: Option<&'static str>,
) -> Result<(), VulkanError> {
    let rows_per_wg = crate::ops::subgroup_rows_per_workgroup(dev).unwrap_or(4);
    let groups = grid_2d(meta.rows.div_ceil(rows_per_wg));
    let portable_groups = grid_2d(meta.rows.div_ceil(4));
    let wide_groups = grid_2d(meta.rows);
    let use_wide = meta.rows <= 2048 && meta.cols >= 1024;
    let vec4_ok = meta.cols.is_multiple_of(8) && meta.stride_elems.is_multiple_of(8);
    let acc = u32::from(accumulate);

    let select_dense = |base: &str,
                        vec4: &str,
                        wide: &str|
     -> Result<(&crate::pipeline::ComputePipeline, [u32; 3]), VulkanError> {
        if vec4_ok {
            if use_wide && let Ok(p) = reg.get(wide) {
                return Ok((p, wide_groups));
            }
            if let Ok(p) = reg.get(vec4) {
                return Ok((p, groups));
            }
        }
        Ok((reg.get(base)?, portable_groups))
    };

    let select_quant = |base: &str,
                        wide: &str|
     -> Result<(&crate::pipeline::ComputePipeline, [u32; 3]), VulkanError> {
        if use_wide && let Ok(p) = reg.get(wide) {
            return Ok((p, wide_groups));
        }
        Ok((reg.get(base)?, groups))
    };

    match meta.dtype {
        DType::F32 => {
            let p = DenseGemvParams {
                rows: meta.rows,
                cols: meta.cols,
                stride: meta.stride_elems,
                accumulate: acc,
            };
            cmd.dispatch(
                dev,
                reg.get("f32_gemv")?,
                &[w, x, dst],
                push_bytes(&p),
                portable_groups,
                label,
            )
        }
        DType::BF16 => {
            if !meta.stride_elems.is_multiple_of(2) {
                return dispatch_gemm(dev, reg, cmd, w, meta, x, dst, 1, accumulate, label);
            }
            let p = DenseGemvParams {
                rows: meta.rows,
                cols: meta.cols,
                stride: meta.stride_elems / 2,
                accumulate: acc,
            };
            let (pipe, dispatch_groups) =
                select_dense("bf16_matvec", "bf16_matvec_vec4", "bf16_matvec_wide")?;
            cmd.dispatch(
                dev,
                pipe,
                &[w, x, dst],
                push_bytes(&p),
                dispatch_groups,
                label,
            )
        }
        DType::F16 => {
            if !meta.stride_elems.is_multiple_of(2) {
                return dispatch_gemm(dev, reg, cmd, w, meta, x, dst, 1, accumulate, label);
            }
            let p = DenseGemvParams {
                rows: meta.rows,
                cols: meta.cols,
                stride: meta.stride_elems / 2,
                accumulate: acc,
            };
            let (pipe, dispatch_groups) =
                select_dense("f16_matvec", "f16_matvec_vec4", "f16_matvec_wide")?;
            cmd.dispatch(
                dev,
                pipe,
                &[w, x, dst],
                push_bytes(&p),
                dispatch_groups,
                label,
            )
        }
        DType::Q8 => {
            let p = Q8Q4GemvParams {
                rows: meta.rows,
                blocks_per_row: meta.blocks_per_row,
                data_off_u32: meta.data_off_u8 / 4,
                accumulate: acc,
            };
            let (pipe, dispatch_groups) = select_quant("q8_matvec", "q8_matvec_wide")?;
            cmd.dispatch(
                dev,
                pipe,
                &[w, act_q, act_s, dst],
                push_bytes(&p),
                dispatch_groups,
                label,
            )
        }
        DType::Q4 => {
            let p = Q8Q4GemvParams {
                rows: meta.rows,
                blocks_per_row: meta.blocks_per_row,
                data_off_u32: meta.data_off_u8 / 4,
                accumulate: acc,
            };
            let (pipe, dispatch_groups) = select_quant("q4_matvec", "q4_matvec_wide")?;
            cmd.dispatch(
                dev,
                pipe,
                &[w, act_q, act_s, dst],
                push_bytes(&p),
                dispatch_groups,
                label,
            )
        }
        DType::K4 => {
            let p = K4K6GemvParams {
                rows: meta.rows,
                blocks_per_row: meta.blocks_per_row,
                super_blocks_per_row: meta.super_blocks_per_row,
                sub_off_u8: meta.sub_off_u8,
                data_off: meta.data_off_u8 / 4,
                accumulate: acc,
            };
            let (pipe, dispatch_groups) = select_quant("k4_matvec_raw", "k4_matvec_wide")?;
            cmd.dispatch(
                dev,
                pipe,
                &[w, act_q, act_s, dst],
                push_bytes(&p),
                dispatch_groups,
                label,
            )
        }
        DType::K6 => {
            let p = K4K6GemvParams {
                rows: meta.rows,
                blocks_per_row: meta.blocks_per_row,
                super_blocks_per_row: meta.super_blocks_per_row,
                sub_off_u8: meta.sub_off_u8,
                data_off: meta.data_off_u8,
                accumulate: acc,
            };
            cmd.dispatch(
                dev,
                reg.get("k6_matvec")?,
                &[w, act_q, act_s, dst],
                push_bytes(&p),
                groups,
                label,
            )
        }
        d if d.is_nq() => {
            let p = meta.nq_params(accumulate);
            let (pipe, dispatch_groups) = select_quant("nq4_matvec", "nq4_matvec_wide")?;
            cmd.dispatch(
                dev,
                pipe,
                &[w, act_q, act_s, dst],
                push_bytes(&p),
                dispatch_groups,
                label,
            )
        }
        d if d.is_tc() || d.is_tq() || d.is_aq() => {
            dispatch_gemm(dev, reg, cmd, w, meta, x, dst, 1, accumulate, label)
        }
        other => Err(VulkanError::Unsupported(format!(
            "gemv weight dtype {other}"
        ))),
    }
}

/// The transformed activation is valid only until the next workspace write.
pub(crate) fn tc_rht(
    dev: &VulkanDevice,
    reg: &PipelineRegistry,
    cmd: &mut CommandRecorder,
    a: BufferSlice,
    cols: u32,
    m: u32,
) -> Result<BufferSlice, VulkanError> {
    let bytes = u64::from(cols) * u64::from(m) * 4;
    let transformed = cmd.reserve_workspace(dev, bytes)?;
    let rht = [cols, TC_SIGNS_LO, TC_SIGNS_HI];
    // A previous projection may still be reading the same scratch.
    cmd.barrier(dev);
    cmd.dispatch(
        dev,
        reg.get("tc_rht")?,
        &[a, transformed],
        push_bytes(&rht),
        [cols.div_ceil(64), m, 1],
        Some("tc_rht"),
    )?;
    cmd.barrier(dev);
    Ok(transformed)
}

fn packed_dispatch(
    dev: &VulkanDevice,
    rows: u32,
    batch: u32,
    [decode, batch4, tile]: [&'static str; 3],
) -> (&'static str, [u32; 3]) {
    if batch >= 16 && rows.div_ceil(32) <= 65535 {
        return (tile, [rows.div_ceil(32), batch.div_ceil(32), 1]);
    }
    if batch >= 4 {
        let [x, y, _] = grid_2d(rows);
        return (batch4, [x, y, batch.div_ceil(4)]);
    }
    let [x, y, _] = grid_2d(rows.div_ceil(super::packed_rows(dev)));
    (decode, [x, y, batch])
}

#[allow(clippy::too_many_arguments)]
pub(crate) fn dispatch_tc_matmul(
    dev: &VulkanDevice,
    reg: &PipelineRegistry,
    cmd: &mut CommandRecorder,
    w: BufferSlice,
    meta: &WeightMeta,
    transformed: BufferSlice,
    c: BufferSlice,
    m: u32,
    accumulate: bool,
    label: Option<&'static str>,
) -> Result<(), VulkanError> {
    let p = meta.tc_params(m, accumulate, 1.0);
    let lut = cmd.tc_lut(dev)?;
    let (name, grid) = packed_dispatch(
        dev,
        meta.rows,
        m,
        ["tc_matmul", "tc_matmul_batch4", "tc_matmul_tile"],
    );
    cmd.dispatch(
        dev,
        reg.get(name)?,
        &[w, transformed, c, lut],
        push_bytes(&p),
        grid,
        label,
    )
}

/// Dispatches M > 1 tiled GEMM: `C[m, rows] = A[m, cols] * B^T[rows, cols]`.
#[allow(clippy::too_many_arguments)]
pub fn dispatch_gemm(
    dev: &VulkanDevice,
    reg: &PipelineRegistry,
    cmd: &mut CommandRecorder,
    w: BufferSlice,
    meta: &WeightMeta,
    a: BufferSlice,
    c: BufferSlice,
    m: u32,
    accumulate: bool,
    label: Option<&'static str>,
) -> Result<(), VulkanError> {
    let groups = [meta.rows.div_ceil(64), m.div_ceil(64), 1];
    let acc = u32::from(accumulate);
    let select_gemm =
        |base: &str, coop: &str| -> Result<&crate::pipeline::ComputePipeline, VulkanError> {
            if m >= 16
                && let Ok(p) = reg.get(coop)
            {
                return Ok(p);
            }
            reg.get(base)
        };

    match meta.dtype {
        DType::F32 => {
            let p = DenseGemmParams {
                m,
                n: meta.rows,
                k: meta.cols,
                stride_b: meta.stride_elems,
                accumulate: acc,
            };
            cmd.dispatch(
                dev,
                reg.get("f32_gemm")?,
                &[w, a, c],
                push_bytes(&p),
                groups,
                label,
            )
        }
        DType::BF16 => {
            let p = DenseGemmParams {
                m,
                n: meta.rows,
                k: meta.cols,
                stride_b: meta.stride_elems,
                accumulate: acc,
            };
            cmd.dispatch(
                dev,
                select_gemm("bf16_gemm", "bf16_gemm_coop")?,
                &[w, a, c],
                push_bytes(&p),
                groups,
                label,
            )
        }
        DType::F16 => {
            let p = DenseGemmParams {
                m,
                n: meta.rows,
                k: meta.cols,
                stride_b: meta.stride_elems,
                accumulate: acc,
            };
            cmd.dispatch(
                dev,
                select_gemm("f16_gemm", "f16_gemm_coop")?,
                &[w, a, c],
                push_bytes(&p),
                groups,
                label,
            )
        }
        DType::Q8 => {
            let p = Q8Q4GemmParams {
                m,
                n: meta.rows,
                k: meta.cols,
                blocks_per_row: meta.blocks_per_row,
                data_off: meta.data_off_u8 / 4,
                accumulate: acc,
            };
            cmd.dispatch(
                dev,
                select_gemm("q8_gemm", "q8_gemm_coop")?,
                &[w, a, c],
                push_bytes(&p),
                groups,
                label,
            )
        }
        DType::Q4 => {
            let p = Q8Q4GemmParams {
                m,
                n: meta.rows,
                k: meta.cols,
                blocks_per_row: meta.blocks_per_row,
                data_off: meta.data_off_u8,
                accumulate: acc,
            };
            cmd.dispatch(
                dev,
                select_gemm("q4_gemm", "q4_gemm_coop")?,
                &[w, a, c],
                push_bytes(&p),
                groups,
                label,
            )
        }
        DType::K4 => {
            let p = K4K6GemmParams {
                m,
                n: meta.rows,
                k: meta.cols,
                blocks_per_row: meta.blocks_per_row,
                super_blocks_per_row: meta.super_blocks_per_row,
                sub_off_u8: meta.sub_off_u8,
                data_off_u8: meta.data_off_u8,
                accumulate: acc,
            };
            cmd.dispatch(
                dev,
                select_gemm("k4_gemm", "k4_gemm_coop")?,
                &[w, a, c],
                push_bytes(&p),
                groups,
                label,
            )
        }
        DType::K6 => {
            let p = K4K6GemmParams {
                m,
                n: meta.rows,
                k: meta.cols,
                blocks_per_row: meta.blocks_per_row,
                super_blocks_per_row: meta.super_blocks_per_row,
                sub_off_u8: meta.sub_off_u8,
                data_off_u8: meta.data_off_u8,
                accumulate: acc,
            };
            cmd.dispatch(
                dev,
                select_gemm("k6_gemm", "k6_gemm_coop")?,
                &[w, a, c],
                push_bytes(&p),
                groups,
                label,
            )
        }
        d if d.is_nq() => {
            let p = Nq4GemmParams {
                m,
                n: meta.rows,
                k: meta.cols,
                blocks_per_row: meta.blocks_per_row,
                groups_per_row: meta.groups_per_row,
                group_blocks: meta.group_blocks,
                data_off_u8: meta.data_off_u8,
                accumulate: acc,
            };
            cmd.dispatch(
                dev,
                select_gemm("nq4_gemm", "nq4_gemm_coop")?,
                &[w, a, c],
                push_bytes(&p),
                groups,
                label,
            )
        }
        d if d.is_aq() || d.is_tq() => {
            let p = meta.affine_params(m, accumulate)?;
            let (name, grid) = packed_dispatch(
                dev,
                meta.rows,
                m,
                ["aq_tq_matmul", "aq_tq_matmul_batch4", "aq_tq_matmul_tile"],
            );
            cmd.dispatch(dev, reg.get(name)?, &[w, a, c], push_bytes(&p), grid, label)
        }
        d if d.is_tc() => {
            let transformed = tc_rht(dev, reg, cmd, a, meta.cols, m)?;
            dispatch_tc_matmul(dev, reg, cmd, w, meta, transformed, c, m, accumulate, label)
        }
        other => Err(VulkanError::Unsupported(format!(
            "gemm weight dtype {other}"
        ))),
    }
}

#[repr(C)]
#[derive(Clone, Copy)]
pub struct DenseGateUpParams {
    pub rows: u32,
    pub cols: u32,
    pub stride_u32: u32,
    pub act_type: u32,
}

#[repr(C)]
#[derive(Clone, Copy)]
pub struct Q8GateUpParams {
    pub rows: u32,
    pub blocks_per_row: u32,
    pub data_off_u32: u32,
    pub act_type: u32,
}

#[repr(C)]
#[derive(Clone, Copy)]
pub struct K4GateUpParams {
    pub rows: u32,
    pub blocks_per_row: u32,
    pub super_blocks_per_row: u32,
    pub sub_off_u8: u32,
    pub data_off_u32: u32,
    pub act_type: u32,
}

/// Returns true when `gate` and `up` weights can use a fused decode `gate_up_act` GEMV.
pub fn can_fuse_gate_up_act(gate: &WeightMeta, up: &WeightMeta) -> bool {
    if gate.dtype != up.dtype || gate.rows != up.rows || gate.cols != up.cols {
        return false;
    }
    match gate.dtype {
        DType::BF16 | DType::F16 => {
            gate.stride_elems == up.stride_elems && gate.stride_elems.is_multiple_of(2)
        }
        DType::Q8 => gate.blocks_per_row == up.blocks_per_row && gate.data_off_u8 == up.data_off_u8,
        DType::K4 => {
            gate.blocks_per_row == up.blocks_per_row
                && gate.super_blocks_per_row == up.super_blocks_per_row
                && gate.sub_off_u8 == up.sub_off_u8
                && gate.data_off_u8 == up.data_off_u8
        }
        d if d.is_nq() || d.is_tc() || d.is_aq() || d.is_tq() => {
            gate.blocks_per_row == up.blocks_per_row
                && gate.groups_per_row == up.groups_per_row
                && gate.group_blocks == up.group_blocks
                && gate.sub_off_u8 == up.sub_off_u8
                && gate.data_off_u8 == up.data_off_u8
        }
        _ => false,
    }
}

/// Dispatches fused M=1 gate + up GEMV + SiLU/GELU activation into `dst`.
#[allow(clippy::too_many_arguments)]
pub fn dispatch_gate_up_act(
    dev: &VulkanDevice,
    reg: &PipelineRegistry,
    cmd: &mut CommandRecorder,
    w_gate: BufferSlice,
    gate_meta: &WeightMeta,
    w_up: BufferSlice,
    up_meta: &WeightMeta,
    x: BufferSlice,
    act_q: BufferSlice,
    act_s: BufferSlice,
    dst: BufferSlice,
    is_gelu: bool,
    label: Option<&'static str>,
) -> Result<(), VulkanError> {
    if !can_fuse_gate_up_act(gate_meta, up_meta) {
        return Err(VulkanError::Unsupported(format!(
            "incompatible gate/up weights ({:?} vs {:?}) for fused gate_up_act",
            gate_meta.dtype, up_meta.dtype
        )));
    }
    let groups = grid_2d(gate_meta.rows.div_ceil(4));
    let act_type = u32::from(is_gelu);

    match gate_meta.dtype {
        DType::BF16 => {
            let p = DenseGateUpParams {
                rows: gate_meta.rows,
                cols: gate_meta.cols,
                stride_u32: gate_meta.stride_elems / 2,
                act_type,
            };
            cmd.dispatch(
                dev,
                reg.get("bf16_gate_up_act")?,
                &[w_gate, w_up, x, dst],
                push_bytes(&p),
                groups,
                label,
            )
        }
        DType::F16 => {
            let p = DenseGateUpParams {
                rows: gate_meta.rows,
                cols: gate_meta.cols,
                stride_u32: gate_meta.stride_elems / 2,
                act_type,
            };
            cmd.dispatch(
                dev,
                reg.get("f16_gate_up_act")?,
                &[w_gate, w_up, x, dst],
                push_bytes(&p),
                groups,
                label,
            )
        }
        DType::Q8 => {
            let p = Q8GateUpParams {
                rows: gate_meta.rows,
                blocks_per_row: gate_meta.blocks_per_row,
                data_off_u32: gate_meta.data_off_u8 / 4,
                act_type,
            };
            cmd.dispatch(
                dev,
                reg.get("q8_gate_up_act")?,
                &[w_gate, w_up, act_q, act_s, dst],
                push_bytes(&p),
                groups,
                label,
            )
        }
        DType::K4 => {
            let p = K4GateUpParams {
                rows: gate_meta.rows,
                blocks_per_row: gate_meta.blocks_per_row,
                super_blocks_per_row: gate_meta.super_blocks_per_row,
                sub_off_u8: gate_meta.sub_off_u8,
                data_off_u32: gate_meta.data_off_u8 / 4,
                act_type,
            };
            cmd.dispatch(
                dev,
                reg.get("k4_gate_up_act")?,
                &[w_gate, w_up, act_q, act_s, dst],
                push_bytes(&p),
                groups,
                label,
            )
        }
        // The fused variants use the accumulate slot for the activation selector.
        d if d.is_nq() => {
            let p = gate_meta.nq_params(is_gelu);
            cmd.dispatch(
                dev,
                reg.get("nq4_gate_up_act")?,
                &[w_gate, act_q, act_s, dst, w_up],
                push_bytes(&p),
                groups,
                label,
            )
        }
        d if d.is_tc() || d.is_aq() || d.is_tq() => {
            let grid = grid_2d(gate_meta.rows.div_ceil(super::packed_rows(dev)));
            if d.is_tc() {
                let transformed = tc_rht(dev, reg, cmd, x, gate_meta.cols, 1)?;
                let lut = cmd.tc_lut(dev)?;
                let p = gate_meta.tc_params(1, is_gelu, 1.0);
                cmd.dispatch(
                    dev,
                    reg.get("tc_matmul_gate")?,
                    &[w_gate, transformed, dst, lut, w_up],
                    push_bytes(&p),
                    grid,
                    label,
                )
            } else {
                let p = gate_meta.affine_params(1, is_gelu)?;
                cmd.dispatch(
                    dev,
                    reg.get("aq_tq_matmul_gate")?,
                    &[w_gate, x, dst, w_up],
                    push_bytes(&p),
                    grid,
                    label,
                )
            }
        }
        other => Err(VulkanError::Unsupported(format!(
            "fused gate_up_act dtype {other}"
        ))),
    }
}
