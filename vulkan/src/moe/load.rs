//! Uploading a routed block's weights, one device matrix per expert.

use mantle_engine::model::Mat;
use mantle_engine::runtime::{MoEExperts, MoELayer, StackedExperts, Weight};
use mantle_kernels::gemm::layout::{QuantLayout, quant_layout};
use mcf::DType;

use super::{DeviceExpert, DeviceMoe, DeviceSharedExpert, ExpertProj, stacked_mat};
use crate::cmd::CommandRecorder;
use crate::context::VulkanDevice;
use crate::error::VulkanError;
use crate::memory::{DeviceArena, ModelTransfers};
use crate::model::resident::{DeviceWeight, upload_weight};
use crate::ops::matmul::WeightMeta;

fn unsupported(msg: impl Into<String>) -> VulkanError {
    VulkanError::Unsupported(msg.into())
}

struct Uploader<'a> {
    dev: &'a VulkanDevice,
    arena: &'a mut DeviceArena,
    staging: &'a ModelTransfers,
    cmd: &'a mut CommandRecorder,
}

impl Uploader<'_> {
    fn weight(&mut self, w: &Weight) -> Result<DeviceWeight, VulkanError> {
        upload_weight(self.dev, self.arena, self.staging, self.cmd, w)
    }

    /// Uploads a standalone `[rows, cols]` matrix cut from a stacked tensor.
    fn matrix(
        &mut self,
        name: &str,
        dtype: DType,
        rows: usize,
        cols: usize,
        stride: usize,
        raw: &[u8],
    ) -> Result<DeviceWeight, VulkanError> {
        let meta = if matches!(dtype, DType::F32 | DType::BF16 | DType::F16) {
            WeightMeta::dense(dtype, rows, cols, stride)
        } else {
            let layout = quant_layout(rows, cols, dtype, raw.len()).map_err(|message| {
                VulkanError::Quant {
                    tensor: name.to_string(),
                    message,
                }
            })?;
            WeightMeta::quant(dtype, rows, cols, &layout)
        };
        let slice = self.arena.upload(self.dev, self.staging, self.cmd, raw)?;
        Ok(DeviceWeight { slice, meta })
    }
}

/// Only the rows, not the alignment padding between regions, divide by expert.
fn regions(layout: QuantLayout) -> [(usize, usize); 3] {
    let scale_bytes = layout.scale_count * size_of::<u16>();
    [
        (layout.scale_off, scale_bytes),
        if layout.bias_off != 0 {
            // AQ has one f16 offset or minimum per f16 scale.
            (layout.bias_off, scale_bytes)
        } else {
            // K has a byte per block; other families have no second region.
            (layout.sub_scale_off, layout.sub_scale_count)
        },
        (layout.data_off, layout.data_bytes),
    ]
}

/// Reuse one standalone payload, including its zero alignment padding.
fn split_quant_stack<T>(
    name: &str,
    mat: &Mat,
    experts: usize,
    rows: usize,
    mut upload: impl FnMut(&[u8]) -> Result<T, VulkanError>,
) -> Result<Vec<T>, VulkanError> {
    let bad = |message: &str| VulkanError::Quant {
        tensor: name.to_string(),
        message: message.to_string(),
    };
    let raw = mat.raw();
    let full = quant_layout(mat.rows, mat.cols, mat.dtype, raw.len()).map_err(|m| bad(&m))?;
    let one_len = mcf::quant_payload_size(&[rows as u64, mat.cols as u64], mat.dtype)
        .map_err(|e| bad(&e.to_string()))?;
    let one_len = usize::try_from(one_len).map_err(|_| bad("expert payload too large"))?;
    let one = quant_layout(rows, mat.cols, mat.dtype, one_len).map_err(|m| bad(&m))?;
    let parts = regions(full).into_iter().zip(regions(one));
    for ((src, total), (dst, len)) in parts.clone() {
        if len.checked_mul(experts) != Some(total)
            || src.checked_add(total).is_none_or(|end| end > raw.len())
            || dst.checked_add(len).is_none_or(|end| end > one_len)
        {
            return Err(bad("invalid stacked expert region bounds"));
        }
    }
    let mut buf = vec![0u8; one_len];
    (0..experts)
        .map(|e| {
            for ((src, _), (dst, len)) in parts.clone() {
                let start = src + e * len;
                buf[dst..dst + len].copy_from_slice(&raw[start..start + len]);
            }
            upload(&buf)
        })
        .collect()
}

/// One stacked tensor as `experts` standalone device matrices.
fn upload_stack(
    up: &mut Uploader<'_>,
    name: &str,
    stack: &mantle_engine::runtime::StackedMat,
    experts: usize,
    rows: usize,
) -> Result<Vec<DeviceWeight>, VulkanError> {
    let mat = stacked_mat(stack).ok_or_else(|| {
        unsupported(format!(
            "{name}: native {} expert blocks are not read by the Vulkan kernels",
            stack.dtype()
        ))
    })?;
    if experts == 0 || experts.checked_mul(rows) != Some(mat.rows) {
        return Err(VulkanError::Shape {
            tensor: name.to_string(),
            message: format!("{} rows is not {experts} experts of {rows}", mat.rows),
        });
    }
    if matches!(mat.dtype, DType::F32 | DType::BF16 | DType::F16) {
        return (0..experts)
            .map(|e| {
                let view =
                    mat.slice_rows(e * rows, (e + 1) * rows)
                        .map_err(|err| VulkanError::Shape {
                            tensor: name.to_string(),
                            message: err.to_string(),
                        })?;
                up.matrix(name, mat.dtype, rows, mat.cols, view.stride, view.raw())
            })
            .collect();
    }
    split_quant_stack(name, mat, experts, rows, |raw| {
        up.matrix(name, mat.dtype, rows, mat.cols, mat.cols, raw)
    })
}

fn upload_stacked(
    up: &mut Uploader<'_>,
    s: &StackedExperts,
) -> Result<Vec<DeviceExpert>, VulkanError> {
    let width = s.intermediate;
    let gate_rows = width.checked_mul(2).ok_or_else(|| VulkanError::Shape {
        tensor: s.gate_up_name.clone(),
        message: "gate/up row count overflow".into(),
    })?;
    let gate_up = upload_stack(up, &s.gate_up_name, &s.gate_up, s.experts, gate_rows)?;
    let down = upload_stack(up, &s.down_name, &s.down, s.experts, s.gate_up.cols())?;
    Ok(gate_up
        .into_iter()
        .zip(down)
        .map(|(gate_up, down)| DeviceExpert {
            proj: ExpertProj::Fused {
                gate_up,
                rows: s.rows,
            },
            down,
            width,
        })
        .collect())
}

fn split_expert(
    up: &mut Uploader<'_>,
    gate: &Weight,
    up_w: &Weight,
    down: &Weight,
) -> Result<DeviceExpert, VulkanError> {
    Ok(DeviceExpert {
        width: up_w.rows(),
        proj: ExpertProj::Split {
            gate: up.weight(gate)?,
            up: up.weight(up_w)?,
        },
        down: up.weight(down)?,
    })
}

pub(crate) fn upload_moe(
    dev: &VulkanDevice,
    arena: &mut DeviceArena,
    staging: &ModelTransfers,
    cmd: &mut CommandRecorder,
    block: &MoELayer,
) -> Result<DeviceMoe, VulkanError> {
    let mut up = Uploader {
        dev,
        arena,
        staging,
        cmd,
    };
    let router = up.weight(&block.router)?;
    let shared = block
        .shared
        .as_ref()
        .map(|s| {
            Ok::<_, VulkanError>(DeviceSharedExpert {
                expert: split_expert(&mut up, &s.gate, &s.up, &s.down)?,
                output_gate: s.output_gate.as_ref().map(|w| up.weight(w)).transpose()?,
            })
        })
        .transpose()?;
    let experts = match &block.experts {
        MoEExperts::Separate(list) => list
            .iter()
            .map(|e| split_expert(&mut up, &e.gate, &e.up, &e.down))
            .collect::<Result<Vec<_>, _>>()?,
        MoEExperts::Stacked(s) => upload_stacked(&mut up, s)?,
    };
    Ok(DeviceMoe {
        router,
        bias: block.expert_bias.values.clone(),
        shared,
        experts,
        activation: block.activation,
        router_score: block.router_score,
        top_k: block.top_k,
        route_scale: block.route_scale,
        norm_eps: block.norm_eps,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn split_matches_independently_encoded_experts_with_partial_groups_and_padding() {
        let (experts, rows, cols) = (5, 7, 289);
        let values: Vec<_> = (0..experts * rows * cols)
            .map(|i| (i * 43 % 251) as f32 / 100.0 - 1.0)
            .collect();
        for dtype in [
            DType::K4,
            mcf::aq_dtype(mcf::AqForm::Offset),
            mcf::aq_dtype(mcf::AqForm::Min),
        ] {
            let encode = |src: &[f32]| {
                let n = src.len() / cols;
                if dtype == DType::K4 {
                    mcf::encode_k_tensor(src, n, cols, 4).unwrap()
                } else {
                    mcf::encode_aq_tensor(src, n, cols, dtype).unwrap()
                }
            };
            let mat = Mat::from_owned_raw(experts * rows, cols, dtype, encode(&values)).unwrap();
            let mut inputs = values.chunks_exact(rows * cols);
            split_quant_stack("gate_up", &mat, experts, rows, |raw| {
                assert_eq!(raw, encode(inputs.next().unwrap()), "{dtype}");
                Ok(())
            })
            .unwrap();
            assert_eq!(inputs.len(), 0);
        }
    }

    #[test]
    fn invalid_stack_bounds_fail_before_upload() {
        let raw = mcf::encode_k_tensor(&[0.5; 6 * 32], 6, 32, 4).unwrap();
        let mut mat = Mat::from_owned_raw(6, 32, DType::K4, raw).unwrap();
        let reject = |mat: &Mat, experts, rows| {
            let result = split_quant_stack::<()>("down", mat, experts, rows, |_| unreachable!());
            assert!(matches!(result, Err(VulkanError::Quant { .. })));
        };
        reject(&mat, 0, 3);
        reject(&mat, 3, 3);
        reject(&mat, usize::MAX, 3);
        mat.rows += 2;
        reject(&mat, 2, 4);
    }
}
