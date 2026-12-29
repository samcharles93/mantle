//! CPU reference and weight loader for DSpine2 (`Qwen4DSpine2DraftModel`)
//! zero-KV speculative sidecar drafters.
//!
//! `load_dspine2_weights` reads the standalone or `draft.`-prefixed tensor set
//! from an MCF container, preserving control tensors in F32 while keeping linear
//! projections in their stored dense or quantized format. `CpuDSpine2` runs the
//! exact F32 reference forward for parity verification against the CUDA backend
//! and upstream fixtures.

use mantle_kernels::gemm::quant::dequantize_row;
use mantle_model::sidecar::{DSpine2Config, GdnReaderMode};
use mantle_ops::{
    activations::{exact_sigmoid, exact_silu, exact_softplus, fast_softcap},
    norm::rms_norm,
    rope::apply_rope,
    softmax::softmax,
};
use mcf::DType;

use crate::forward::{embed_row, matvec, quant_blocks_of, quant_mat_for_batch};
use crate::loader::{LoadError, LoadOptions, weight_from_mat};
use crate::model::{Mat, ModelFile};
use crate::runtime::{LoadedVec, Weight};

/// Fixed DSpine2 GDN head dimension (`DS_GDN_HEAD_DIM` in CUDA kernels).
pub const DSPINE2_GDN_HEAD_DIM: usize = 128;

/// RMS floor used in Token Spine writeback (`bridge_rms_writeback`).
const BRIDGE_RMS_FLOOR: f32 = 1e-30;

/// Entry `aux_fusion` weights.
pub struct DSpine2AuxFusionWeights {
    pub norms: Vec<LoadedVec>,
    pub down: Weight,
    pub up: Weight,
}

/// Entry `mtp_slot0` weights.
pub struct DSpine2MtpSlot0Weights {
    pub enorm: LoadedVec,
    pub hnorm: LoadedVec,
    pub gate: LoadedVec,
    pub eh_proj: Weight,
}

/// Entry `slot_init` weights.
pub struct DSpine2SlotInitWeights {
    pub enorm: LoadedVec,
    pub hnorm: LoadedVec,
    pub down: Weight,
    pub up: Weight,
    /// Per-slot transposed `[H, ctx_slot_rank]` dense matrices derived from
    /// `slot_init.up` (`[n_slots_rest, ctx_slot_rank, H]`) so `si_lat[j] @ up[j]`
    /// executes via standard `W * x` matvec.
    pub up_transposed: Vec<Weight>,
    pub slot_embed: LoadedVec,
}

/// Grouped dynamic 2-tap causal convolution weights.
pub struct DSpine2ConvWeights {
    pub base_kernel: LoadedVec,
    pub kernel_projection: Weight,
}

/// Target QSA KV reader weights for one draft layer.
pub struct DSpine2QsaReaderWeights {
    pub q_proj: Weight,
    pub k_proj: Weight,
    pub v_proj: Weight,
    pub o_proj: Weight,
    pub o_adapt_down: Option<Weight>,
    pub o_adapt_up: Option<Weight>,
    pub q_norm: LoadedVec,
    pub k_norm: LoadedVec,
    pub q_scale: LoadedVec,
    pub sink_logits: LoadedVec,
    pub o_adapt_rank: usize,
}

/// Non-mutating Gated DeltaNet reader weights for one draft layer.
pub struct DSpine2GdnReaderWeights {
    pub mode: GdnReaderMode,
    pub base_scale: LoadedVec,
    pub q_proj: Weight,
    pub conv_q_weight: LoadedVec,
    pub in_proj_z: Weight,
    pub norm: LoadedVec,
    pub out_proj: Weight,
    pub kv_proj: Option<Weight>,
    pub conv_kv_weight: Option<LoadedVec>,
    pub in_proj_a: Option<Weight>,
    pub in_proj_b: Option<Weight>,
    pub a_log: Option<LoadedVec>,
    pub dt_bias: Option<LoadedVec>,
    pub k_heads: usize,
    pub v_heads: usize,
    pub head_dim: usize,
}

/// Weights for one DSpine2 trunk layer.
pub struct DSpine2LayerWeights {
    pub ctx_inject_gate: LoadedVec,
    pub ctx_inject_proj: Weight,
    pub input_layernorm: LoadedVec,
    pub post_attention_layernorm: LoadedVec,
    pub attn_conv: DSpine2ConvWeights,
    pub mlp_conv: DSpine2ConvWeights,
    pub qsa_reader: DSpine2QsaReaderWeights,
    pub gdn_reader: Option<DSpine2GdnReaderWeights>,
    pub mlp_gate: Weight,
    pub mlp_up: Weight,
    pub mlp_down: Weight,
}

/// Per-hop Token Spine bridge weights.
pub struct DSpine2BridgeHopWeights {
    pub emb_norm: LoadedVec,
    pub read_norm: LoadedVec,
    pub state_norm: LoadedVec,
    pub read_down: Weight,
    pub read_gate: Weight,
    pub read_up: Weight,
    pub write_proj: Weight,
}

/// Token Spine (`bridge`) weights.
pub struct DSpine2BridgeWeights {
    pub core_ids: Vec<i64>,
    pub pfx_q: Weight,
    pub pfx_k: Weight,
    pub pfx_v: Weight,
    pub raw_inv_temp: LoadedVec,
    pub read_res_scales: LoadedVec,
    pub write_scales: LoadedVec,
    pub hops: Vec<DSpine2BridgeHopWeights>,
}

/// Fused Readout Pass-2 `tail_corrector` weights.
pub struct DSpine2TailWeights {
    pub h_norm: LoadedVec,
    pub embed_norm: LoadedVec,
    pub gate_proj: Weight,
    pub up_proj: Weight,
    pub down_proj: Weight,
}

/// Complete loaded DSpine2 drafter weights.
pub struct DSpine2Weights {
    pub aux_fusion: DSpine2AuxFusionWeights,
    pub mtp_slot0: DSpine2MtpSlot0Weights,
    pub slot_init: DSpine2SlotInitWeights,
    pub context_proj: Weight,
    pub context_norm: LoadedVec,
    pub layer_fusion_weights: LoadedVec,
    pub norm: LoadedVec,
    pub layers: Vec<DSpine2LayerWeights>,
    pub bridge: Option<DSpine2BridgeWeights>,
    pub tail_corrector: DSpine2TailWeights,
}

trait TensorSource {
    fn has_tensor(&self, name: &str) -> bool;
    fn read_f32_shaped(&self, name: &str, want_shape: &[usize]) -> Result<LoadedVec, LoadError>;
    fn read_i64_1d(&self, name: &str, want_len: usize) -> Result<Vec<i64>, LoadError>;
    fn load_mat_2d(
        &self,
        name: &str,
        want_rows: Option<usize>,
        want_cols: usize,
        opts: &LoadOptions,
    ) -> Result<Weight, LoadError>;
    fn load_mat_3d_flat(
        &self,
        name: &str,
        want_shape: [usize; 3],
        opts: &LoadOptions,
    ) -> Result<Weight, LoadError>;
}

fn check_shape_mismatch(name: &str, got: &[usize], want: &[usize]) -> Result<(), LoadError> {
    if got != want {
        return Err(LoadError::Shape {
            name: name.to_string(),
            message: format!("shape {got:?}, expected {want:?}"),
        });
    }
    Ok(())
}

fn decode_dense_to_f32(
    name: &str,
    dtype: DType,
    bytes: &[u8],
    count: usize,
) -> Result<Vec<f32>, LoadError> {
    let mut out = Vec::with_capacity(count);
    match dtype {
        DType::F32 => {
            let (chunks, rem) = bytes.as_chunks::<4>();
            if !rem.is_empty() {
                return Err(LoadError::Shape {
                    name: name.to_string(),
                    message: "F32 payload has trailing bytes".to_string(),
                });
            }
            out.extend(chunks.iter().map(|c| f32::from_le_bytes(*c)));
        }
        DType::BF16 => {
            let (chunks, rem) = bytes.as_chunks::<2>();
            if !rem.is_empty() {
                return Err(LoadError::Shape {
                    name: name.to_string(),
                    message: "BF16 payload has trailing bytes".to_string(),
                });
            }
            out.extend(
                chunks
                    .iter()
                    .map(|c| mcf::bf16_to_f32(u16::from_le_bytes(*c))),
            );
        }
        DType::F16 => {
            let (chunks, rem) = bytes.as_chunks::<2>();
            if !rem.is_empty() {
                return Err(LoadError::Shape {
                    name: name.to_string(),
                    message: "F16 payload has trailing bytes".to_string(),
                });
            }
            out.extend(
                chunks
                    .iter()
                    .map(|c| mcf::fp16_to_f32(u16::from_le_bytes(*c))),
            );
        }
        other => {
            return Err(LoadError::UnsupportedDtype {
                name: name.to_string(),
                dtype: other,
            });
        }
    }
    if out.len() != count {
        return Err(LoadError::Shape {
            name: name.to_string(),
            message: format!("decoded {} elements, expected {count}", out.len()),
        });
    }
    Ok(out)
}

impl TensorSource for ModelFile {
    fn has_tensor(&self, name: &str) -> bool {
        self.tensor(name).is_some()
    }

    fn read_f32_shaped(&self, name: &str, want_shape: &[usize]) -> Result<LoadedVec, LoadError> {
        let entry = self.tensor(name).ok_or_else(|| LoadError::MissingTensor {
            name: name.to_string(),
        })?;
        check_shape_mismatch(name, &entry.shape, want_shape)?;
        let count: usize = want_shape.iter().product();
        let values = self.read_f32(name)?;
        if values.len() != count {
            return Err(LoadError::Shape {
                name: name.to_string(),
                message: format!("{} values, expected {count}", values.len()),
            });
        }
        Ok(LoadedVec {
            name: name.to_string(),
            dtype: entry.dtype,
            values,
        })
    }

    fn read_i64_1d(&self, name: &str, want_len: usize) -> Result<Vec<i64>, LoadError> {
        let entry = self.tensor(name).ok_or_else(|| LoadError::MissingTensor {
            name: name.to_string(),
        })?;
        check_shape_mismatch(name, &entry.shape, &[want_len])?;
        if entry.dtype != DType::I64 {
            return Err(LoadError::UnsupportedDtype {
                name: name.to_string(),
                dtype: entry.dtype,
            });
        }
        let bytes = self.bytes(name)?;
        let want_bytes = want_len.checked_mul(8).ok_or_else(|| LoadError::Shape {
            name: name.to_string(),
            message: "I64 byte length overflow".to_string(),
        })?;
        if bytes.len() != want_bytes {
            return Err(LoadError::Shape {
                name: name.to_string(),
                message: format!("payload {} bytes, expected {want_bytes}", bytes.len()),
            });
        }
        let (chunks, _) = bytes.as_chunks::<8>();
        Ok(chunks.iter().map(|c| i64::from_le_bytes(*c)).collect())
    }

    fn load_mat_2d(
        &self,
        name: &str,
        want_rows: Option<usize>,
        want_cols: usize,
        opts: &LoadOptions,
    ) -> Result<Weight, LoadError> {
        let entry = self.tensor(name).ok_or_else(|| LoadError::MissingTensor {
            name: name.to_string(),
        })?;
        if entry.shape.len() != 2 {
            return Err(LoadError::Shape {
                name: name.to_string(),
                message: format!("expected rank-2 matrix, got {:?}", entry.shape),
            });
        }
        if let Some(r) = want_rows
            && entry.shape[0] != r
        {
            return Err(LoadError::Shape {
                name: name.to_string(),
                message: format!("rows {}, expected {r}", entry.shape[0]),
            });
        }
        if entry.shape[1] != want_cols {
            return Err(LoadError::Shape {
                name: name.to_string(),
                message: format!("cols {}, expected {want_cols}", entry.shape[1]),
            });
        }
        let mat = Mat::from_model_raw(self, name)?;
        weight_from_mat(name, mat, false, opts)
    }

    fn load_mat_3d_flat(
        &self,
        name: &str,
        want_shape: [usize; 3],
        opts: &LoadOptions,
    ) -> Result<Weight, LoadError> {
        let entry = self.tensor(name).ok_or_else(|| LoadError::MissingTensor {
            name: name.to_string(),
        })?;
        check_shape_mismatch(name, &entry.shape, &want_shape)?;
        let mat = Mat::from_model_flattened(self, name)?;
        weight_from_mat(name, mat, false, opts)
    }
}

fn to_pos_usize(val: i64, field: &str) -> Result<usize, LoadError> {
    if val <= 0 {
        return Err(LoadError::Unsupported(format!(
            "DSpine2 config {field} must be positive, got {val}"
        )));
    }
    usize::try_from(val).map_err(|_| LoadError::Unsupported(format!("{field} overflows usize")))
}

fn dequant_weight_to_f32_rows(weight: &Weight) -> Result<Vec<f32>, LoadError> {
    let rows = weight.rows();
    let cols = weight.cols();
    let mut out = vec![0.0f32; rows * cols];
    match weight {
        Weight::Dense { mat, .. } | Weight::DensePacked { mat, .. } => {
            if mat.stride != cols {
                return Err(LoadError::Shape {
                    name: weight.name().to_string(),
                    message: format!("stride {} != cols {cols}", mat.stride),
                });
            }
            let decoded = decode_dense_to_f32(weight.name(), mat.dtype, mat.raw(), rows * cols)?;
            out.copy_from_slice(&decoded);
        }
        Weight::Quant { .. } | Weight::Packed4 { .. } | Weight::QuantRaw { .. } => {
            let qmat = quant_mat_for_batch(weight);
            for r in 0..rows {
                dequantize_row(&mut out[r * cols..(r + 1) * cols], &qmat, r).map_err(|msg| {
                    LoadError::Quant {
                        name: weight.name().to_string(),
                        message: msg,
                    }
                })?;
            }
        }
    }
    Ok(out)
}

/// Transposes `[n_slots, rank, hidden]` (`slot_init.up`) into `n_slots` dense
/// `[hidden, rank]` matrices so `si_lat[j] @ up[j]` runs via `W * x` matvec.
/// Preserves exact BF16 bits when the source is BF16; otherwise emits F32.
fn transpose_slot_init_up(
    weight: &Weight,
    n_slots: usize,
    rank: usize,
    hidden: usize,
) -> Result<Vec<Weight>, LoadError> {
    if let Weight::Dense { mat, .. } = weight
        && mat.dtype == DType::BF16
        && mat.stride == hidden
    {
        let (words, _) = mat.raw().as_chunks::<2>();
        let mut out = Vec::with_capacity(n_slots);
        for j in 0..n_slots {
            let base = j * rank * hidden;
            let mut bytes = Vec::with_capacity(hidden * rank * 2);
            for h in 0..hidden {
                for r in 0..rank {
                    bytes.extend_from_slice(&words[base + r * hidden + h]);
                }
            }
            let mat_t = Mat::from_owned(hidden, rank, DType::BF16, bytes)?;
            out.push(Weight::Dense {
                name: format!("{}.slot_{j}.T", weight.name()),
                mat: mat_t,
            });
        }
        return Ok(out);
    }

    let flat = dequant_weight_to_f32_rows(weight)?;
    let mut out = Vec::with_capacity(n_slots);
    for j in 0..n_slots {
        let base = j * rank * hidden;
        let mut bytes = Vec::with_capacity(hidden * rank * 4);
        for h in 0..hidden {
            for r in 0..rank {
                bytes.extend_from_slice(&flat[base + r * hidden + h].to_le_bytes());
            }
        }
        let mat_t = Mat::from_owned(hidden, rank, DType::F32, bytes)?;
        out.push(Weight::Dense {
            name: format!("{}.slot_{j}.T", weight.name()),
            mat: mat_t,
        });
    }
    Ok(out)
}

fn load_conv_weights(
    src: &impl TensorSource,
    prefix: &str,
    sub_name: &str,
    hidden: usize,
    groups: usize,
    opts: &LoadOptions,
) -> Result<DSpine2ConvWeights, LoadError> {
    let base_kernel =
        src.read_f32_shaped(&format!("{prefix}{sub_name}.base_kernel"), &[2, 2, hidden])?;
    let kernel_projection = src.load_mat_2d(
        &format!("{prefix}{sub_name}.kernel_projection.weight"),
        Some(4 * groups),
        hidden,
        opts,
    )?;
    Ok(DSpine2ConvWeights {
        base_kernel,
        kernel_projection,
    })
}

fn load_dspine2_weights_from(
    src: &impl TensorSource,
    cfg: &DSpine2Config,
    opts: &LoadOptions,
) -> Result<DSpine2Weights, LoadError> {
    let prefix = if !src.has_tensor("norm.weight") && src.has_tensor("draft.norm.weight") {
        "draft."
    } else {
        ""
    };
    let n = |key: &str| format!("{prefix}{key}");

    let hidden = to_pos_usize(cfg.hidden_size, "hidden_size")?;
    let inter = to_pos_usize(cfg.intermediate_size, "intermediate_size")?;
    let num_layers = to_pos_usize(cfg.num_hidden_layers, "num_hidden_layers")?;
    let num_proposals = to_pos_usize(cfg.num_proposals, "num_proposals")?;
    let block_size = to_pos_usize(cfg.block_size, "block_size")?;
    if num_proposals + 1 != block_size {
        return Err(LoadError::Unsupported(format!(
            "DSpine2 requires num_proposals + 1 == block_size, got {num_proposals} + 1 != {block_size}"
        )));
    }
    let n_slots_rest = num_proposals - 1;
    let n_aux = cfg.target_layer_ids.len();
    if n_aux == 0 {
        return Err(LoadError::Unsupported(
            "DSpine2 target_layer_ids must not be empty".to_string(),
        ));
    }
    let n_taps = n_aux + 1;
    let aux_rank = to_pos_usize(cfg.aux_fusion_rank, "aux_fusion_rank")?;
    let slot_rank = to_pos_usize(cfg.ctx_slot_rank, "ctx_slot_rank")?;
    let conv_group = to_pos_usize(cfg.conv_group_size, "conv_group_size")?;
    if !hidden.is_multiple_of(conv_group) {
        return Err(LoadError::Unsupported(format!(
            "hidden_size ({hidden}) must be divisible by conv_group_size ({conv_group})"
        )));
    }
    let groups = hidden / conv_group;

    let qsa_heads = to_pos_usize(cfg.qsa_num_heads, "qsa_num_heads")?;
    let qsa_kv_heads = to_pos_usize(cfg.qsa_num_kv_heads, "qsa_num_kv_heads")?;
    let qsa_hd = to_pos_usize(cfg.qsa_head_dim, "qsa_head_dim")?;
    let qsa_rotary = to_pos_usize(cfg.qsa_rotary_dim, "qsa_rotary_dim")?;
    if qsa_rotary > qsa_hd
        || !qsa_rotary.is_multiple_of(2)
        || !qsa_heads.is_multiple_of(qsa_kv_heads)
    {
        return Err(LoadError::Unsupported(
            "DSpine2 invalid QSA head geometry".to_string(),
        ));
    }
    if cfg.qsa_target_layers.len() != num_layers {
        return Err(LoadError::Unsupported(format!(
            "DSpine2 qsa_target_layers len {} != num_hidden_layers {num_layers}",
            cfg.qsa_target_layers.len()
        )));
    }

    // Entry & context.
    let mut aux_norms = Vec::with_capacity(n_aux);
    for i in 0..n_aux {
        aux_norms
            .push(src.read_f32_shaped(&n(&format!("aux_fusion.norms.{i}.weight")), &[hidden])?);
    }
    let aux_fusion = DSpine2AuxFusionWeights {
        norms: aux_norms,
        down: src.load_mat_2d(
            &n("aux_fusion.down.weight"),
            Some(aux_rank),
            n_aux * hidden,
            opts,
        )?,
        up: src.load_mat_2d(&n("aux_fusion.up.weight"), Some(hidden), aux_rank, opts)?,
    };

    let mtp_slot0 = DSpine2MtpSlot0Weights {
        enorm: src.read_f32_shaped(&n("mtp_slot0.enorm.weight"), &[hidden])?,
        hnorm: src.read_f32_shaped(&n("mtp_slot0.hnorm.weight"), &[hidden])?,
        gate: src.read_f32_shaped(&n("mtp_slot0.gate"), &[hidden])?,
        eh_proj: src.load_mat_2d(
            &n("mtp_slot0.eh_proj.weight"),
            Some(hidden),
            2 * hidden,
            opts,
        )?,
    };

    let slot_up =
        src.load_mat_3d_flat(&n("slot_init.up"), [n_slots_rest, slot_rank, hidden], opts)?;
    let slot_up_t = transpose_slot_init_up(&slot_up, n_slots_rest, slot_rank, hidden)?;
    let slot_init = DSpine2SlotInitWeights {
        enorm: src.read_f32_shaped(&n("slot_init.enorm.weight"), &[hidden])?,
        hnorm: src.read_f32_shaped(&n("slot_init.hnorm.weight"), &[hidden])?,
        down: src.load_mat_2d(
            &n("slot_init.down.weight"),
            Some(n_slots_rest * slot_rank),
            2 * hidden,
            opts,
        )?,
        up: slot_up,
        up_transposed: slot_up_t,
        slot_embed: src.read_f32_shaped(&n("slot_init.slot_embed"), &[n_slots_rest, hidden])?,
    };

    let context_proj = src.load_mat_2d(
        &n("context_proj.weight"),
        Some(hidden),
        n_taps * hidden,
        opts,
    )?;
    let context_norm = src.read_f32_shaped(&n("context_norm.weight"), &[hidden])?;
    let layer_fusion_weights =
        src.read_f32_shaped(&n("layer_fusion_weights"), &[num_layers, n_taps])?;
    let norm = src.read_f32_shaped(&n("norm.weight"), &[hidden])?;

    // Trunk layers.
    let mut layers = Vec::with_capacity(num_layers);
    for l in 0..num_layers {
        let lp = format!("{prefix}layers.{l}.");
        let ctx_inject_gate = src.read_f32_shaped(&format!("{lp}ctx_inject_gate"), &[hidden])?;
        let ctx_inject_proj = src.load_mat_2d(
            &format!("{lp}ctx_inject_proj.weight"),
            Some(hidden),
            hidden,
            opts,
        )?;
        let input_layernorm =
            src.read_f32_shaped(&format!("{lp}input_layernorm.weight"), &[hidden])?;
        let post_attention_layernorm =
            src.read_f32_shaped(&format!("{lp}post_attention_layernorm.weight"), &[hidden])?;
        let attn_conv = load_conv_weights(src, &lp, "attn_conv", hidden, groups, opts)?;
        let mlp_conv = load_conv_weights(src, &lp, "mlp_conv", hidden, groups, opts)?;

        let qsa_q_dim = qsa_heads * qsa_hd;
        let qsa_kv_dim = qsa_kv_heads * qsa_hd;
        let (o_adapt_down, o_adapt_up, o_adapt_rank) = if cfg.qsa_use_qo_adapter {
            let down = src.load_mat_2d(
                &format!("{lp}qsa_reader.o_adapt_down.weight"),
                None,
                hidden,
                opts,
            )?;
            let rank = down.rows();
            let up = src.load_mat_2d(
                &format!("{lp}qsa_reader.o_adapt_up.weight"),
                Some(hidden),
                rank,
                opts,
            )?;
            (Some(down), Some(up), rank)
        } else {
            (None, None, 0)
        };
        let qsa_reader = DSpine2QsaReaderWeights {
            q_proj: src.load_mat_2d(
                &format!("{lp}qsa_reader.q_proj.weight"),
                Some(2 * qsa_q_dim),
                hidden,
                opts,
            )?,
            k_proj: src.load_mat_2d(
                &format!("{lp}qsa_reader.k_proj.weight"),
                Some(qsa_kv_dim),
                hidden,
                opts,
            )?,
            v_proj: src.load_mat_2d(
                &format!("{lp}qsa_reader.v_proj.weight"),
                Some(qsa_kv_dim),
                hidden,
                opts,
            )?,
            o_proj: src.load_mat_2d(
                &format!("{lp}qsa_reader.o_proj.weight"),
                Some(hidden),
                qsa_q_dim,
                opts,
            )?,
            o_adapt_down,
            o_adapt_up,
            q_norm: src.read_f32_shaped(&format!("{lp}qsa_reader.q_norm.weight"), &[qsa_hd])?,
            k_norm: src.read_f32_shaped(&format!("{lp}qsa_reader.k_norm.weight"), &[qsa_hd])?,
            q_scale: src
                .read_f32_shaped(&format!("{lp}qsa_reader.q_scale"), &[qsa_heads, qsa_hd])?,
            sink_logits: src
                .read_f32_shaped(&format!("{lp}qsa_reader.sink_logits"), &[qsa_heads])?,
            o_adapt_rank,
        };

        let gdn_mode = if cfg.enable_clsm_gdn {
            cfg.gdn_modes.get(l).copied().unwrap_or(GdnReaderMode::None)
        } else {
            GdnReaderMode::None
        };
        let gdn_reader = if gdn_mode != GdnReaderMode::None {
            if cfg.gdn_layer_map.get(l).copied().flatten().is_none() {
                return Err(LoadError::Unsupported(format!(
                    "DSpine2 layer {l} has gdn_mode {gdn_mode:?} but null gdn_layer_map"
                )));
            }
            let base_scale =
                src.read_f32_shaped(&format!("{lp}clsm_gate.base_scale"), &[hidden])?;
            let q_proj =
                src.load_mat_2d(&format!("{lp}gdn_reader.q_proj.weight"), None, hidden, opts)?;
            let gdn_k_dim = q_proj.rows();
            let in_proj_z = src.load_mat_2d(
                &format!("{lp}gdn_reader.in_proj_z.weight"),
                None,
                hidden,
                opts,
            )?;
            let gdn_v_dim = in_proj_z.rows();
            let gdn_norm = src.read_f32_shaped(
                &format!("{lp}gdn_reader.norm.weight"),
                &[DSPINE2_GDN_HEAD_DIM],
            )?;
            if !gdn_k_dim.is_multiple_of(DSPINE2_GDN_HEAD_DIM)
                || !gdn_v_dim.is_multiple_of(DSPINE2_GDN_HEAD_DIM)
            {
                return Err(LoadError::Shape {
                    name: format!("{lp}gdn_reader"),
                    message: format!(
                        "gdn_k_dim ({gdn_k_dim}) and gdn_v_dim ({gdn_v_dim}) must be multiples of {DSPINE2_GDN_HEAD_DIM}"
                    ),
                });
            }
            let k_heads = gdn_k_dim / DSPINE2_GDN_HEAD_DIM;
            let v_heads = gdn_v_dim / DSPINE2_GDN_HEAD_DIM;
            if k_heads == 0 || !v_heads.is_multiple_of(k_heads) {
                return Err(LoadError::Shape {
                    name: format!("{lp}gdn_reader"),
                    message: format!(
                        "v_heads ({v_heads}) must be a positive multiple of k_heads ({k_heads})"
                    ),
                });
            }
            let conv_q_weight =
                src.read_f32_shaped(&format!("{lp}gdn_reader.conv_q_weight"), &[gdn_k_dim, 4])?;
            let out_proj = src.load_mat_2d(
                &format!("{lp}gdn_reader.out_proj.weight"),
                Some(hidden),
                gdn_v_dim,
                opts,
            )?;

            let (kv_proj, conv_kv_weight, in_proj_a, in_proj_b, a_log, dt_bias) =
                if gdn_mode == GdnReaderMode::InblockWy {
                    let kv_dim = gdn_k_dim + gdn_v_dim;
                    (
                        Some(src.load_mat_2d(
                            &format!("{lp}gdn_reader.kv_proj.weight"),
                            Some(kv_dim),
                            hidden,
                            opts,
                        )?),
                        Some(src.read_f32_shaped(
                            &format!("{lp}gdn_reader.conv_kv_weight"),
                            &[kv_dim, 4],
                        )?),
                        Some(src.load_mat_2d(
                            &format!("{lp}gdn_reader.in_proj_a.weight"),
                            Some(v_heads),
                            hidden,
                            opts,
                        )?),
                        Some(src.load_mat_2d(
                            &format!("{lp}gdn_reader.in_proj_b.weight"),
                            Some(v_heads),
                            hidden,
                            opts,
                        )?),
                        Some(src.read_f32_shaped(&format!("{lp}gdn_reader.A_log"), &[v_heads])?),
                        Some(src.read_f32_shaped(&format!("{lp}gdn_reader.dt_bias"), &[v_heads])?),
                    )
                } else {
                    (None, None, None, None, None, None)
                };

            Some(DSpine2GdnReaderWeights {
                mode: gdn_mode,
                base_scale,
                q_proj,
                conv_q_weight,
                in_proj_z,
                norm: gdn_norm,
                out_proj,
                kv_proj,
                conv_kv_weight,
                in_proj_a,
                in_proj_b,
                a_log,
                dt_bias,
                k_heads,
                v_heads,
                head_dim: DSPINE2_GDN_HEAD_DIM,
            })
        } else {
            None
        };

        layers.push(DSpine2LayerWeights {
            ctx_inject_gate,
            ctx_inject_proj,
            input_layernorm,
            post_attention_layernorm,
            attn_conv,
            mlp_conv,
            qsa_reader,
            gdn_reader,
            mlp_gate: src.load_mat_2d(
                &format!("{lp}mlp.gate_proj.weight"),
                Some(inter),
                hidden,
                opts,
            )?,
            mlp_up: src.load_mat_2d(
                &format!("{lp}mlp.up_proj.weight"),
                Some(inter),
                hidden,
                opts,
            )?,
            mlp_down: src.load_mat_2d(
                &format!("{lp}mlp.down_proj.weight"),
                Some(hidden),
                inter,
                opts,
            )?,
        });
    }

    // Token Spine bridge.
    let bridge = if cfg.enable_qsp_bridge {
        let k_core = to_pos_usize(cfg.qsp_core_k, "qsp_core_k")?;
        let n_hops = cfg.qsp_hop_layers.len();
        if n_hops == 0 {
            return Err(LoadError::Unsupported(
                "DSpine2 enable_qsp_bridge=true requires non-empty qsp_hop_layers".to_string(),
            ));
        }
        let spine_dim = to_pos_usize(cfg.qsp_spine_dim, "qsp_spine_dim")?;
        let sp_heads = to_pos_usize(cfg.qsp_num_heads, "qsp_num_heads")?;
        if !spine_dim.is_multiple_of(sp_heads) {
            return Err(LoadError::Unsupported(format!(
                "qsp_spine_dim ({spine_dim}) must be divisible by qsp_num_heads ({sp_heads})"
            )));
        }
        let trans_rank = to_pos_usize(cfg.qsp_translator_rank, "qsp_translator_rank")?;
        let core_ids = src.read_i64_1d(&n("bridge.core_ids"), k_core)?;
        let vocab = cfg.vocab_size;
        for (pos, &id) in core_ids.iter().enumerate() {
            if id < 0 || id >= vocab {
                return Err(LoadError::Shape {
                    name: n("bridge.core_ids"),
                    message: format!("core_ids[{pos}] = {id} out of range 0..{vocab}"),
                });
            }
        }
        let pfx_q = src.load_mat_2d(&n("bridge.pfx_q.weight"), Some(spine_dim), hidden, opts)?;
        let pfx_k = src.load_mat_2d(&n("bridge.pfx_k.weight"), Some(spine_dim), hidden, opts)?;
        let pfx_v = src.load_mat_2d(&n("bridge.pfx_v.weight"), Some(spine_dim), hidden, opts)?;
        let raw_inv_temp = src.read_f32_shaped(&n("bridge.raw_inv_temp"), &[n_hops])?;
        let read_res_scales = src.read_f32_shaped(&n("bridge.read_res_scales"), &[n_hops])?;
        let write_scales = src.read_f32_shaped(&n("bridge.write_scales"), &[n_hops])?;
        let mut hops = Vec::with_capacity(n_hops);
        for hop in 0..n_hops {
            hops.push(DSpine2BridgeHopWeights {
                emb_norm: src
                    .read_f32_shaped(&n(&format!("bridge.emb_norms.{hop}.weight")), &[hidden])?,
                read_norm: src
                    .read_f32_shaped(&n(&format!("bridge.read_norms.{hop}.weight")), &[hidden])?,
                state_norm: src
                    .read_f32_shaped(&n(&format!("bridge.state_norms.{hop}.weight")), &[hidden])?,
                read_down: src.load_mat_2d(
                    &n(&format!("bridge.read_down.{hop}.weight")),
                    Some(trans_rank),
                    hidden,
                    opts,
                )?,
                read_gate: src.load_mat_2d(
                    &n(&format!("bridge.read_gate.{hop}.weight")),
                    Some(trans_rank),
                    hidden,
                    opts,
                )?,
                read_up: src.load_mat_2d(
                    &n(&format!("bridge.read_up.{hop}.weight")),
                    Some(hidden),
                    trans_rank,
                    opts,
                )?,
                write_proj: src.load_mat_2d(
                    &n(&format!("bridge.write_projs.{hop}.weight")),
                    Some(hidden),
                    spine_dim,
                    opts,
                )?,
            });
        }
        Some(DSpine2BridgeWeights {
            core_ids,
            pfx_q,
            pfx_k,
            pfx_v,
            raw_inv_temp,
            read_res_scales,
            write_scales,
            hops,
        })
    } else {
        None
    };

    let tail_inter = to_pos_usize(cfg.tail_intermediate_size, "tail_intermediate_size")?;
    let tail_corrector = DSpine2TailWeights {
        h_norm: src.read_f32_shaped(&n("tail_corrector.h_norm.weight"), &[hidden])?,
        embed_norm: src.read_f32_shaped(&n("tail_corrector.embed_norm.weight"), &[hidden])?,
        gate_proj: src.load_mat_2d(
            &n("tail_corrector.gate_proj.weight"),
            Some(tail_inter),
            2 * hidden,
            opts,
        )?,
        up_proj: src.load_mat_2d(
            &n("tail_corrector.up_proj.weight"),
            Some(tail_inter),
            2 * hidden,
            opts,
        )?,
        down_proj: src.load_mat_2d(
            &n("tail_corrector.down_proj.weight"),
            Some(hidden),
            tail_inter,
            opts,
        )?,
    };

    Ok(DSpine2Weights {
        aux_fusion,
        mtp_slot0,
        slot_init,
        context_proj,
        context_norm,
        layer_fusion_weights,
        norm,
        layers,
        bridge,
        tail_corrector,
    })
}

/// Loads all DSpine2 drafter weights from an opened MCF [`ModelFile`].
pub fn load_dspine2_weights(
    model: &ModelFile,
    cfg: &DSpine2Config,
    opts: &LoadOptions,
) -> Result<DSpine2Weights, LoadError> {
    load_dspine2_weights_from(model, cfg, opts)
}

/// Loads all DSpine2 drafter weights from an opened [`mcf::SafetensorsModel`].
pub fn load_dspine2_weights_safetensors(
    model: &mcf::SafetensorsModel,
    cfg: &DSpine2Config,
    opts: &LoadOptions,
) -> Result<DSpine2Weights, LoadError> {
    load_dspine2_weights_from(model, cfg, opts)
}

/// Host-side inputs passed to [`CpuDSpine2::draft_step`] for oracle parity.
pub struct CpuDSpine2Inputs<'a> {
    pub target_embed: &'a Weight,
    pub target_lm_head: &'a Weight,
    pub h_prev: &'a [f32],
    pub aux_prev: &'a [f32],
    pub qsa_k_caches: &'a [(usize, &'a [f32])],
    pub qsa_v_caches: &'a [(usize, &'a [f32])],
    pub qsa_selected: &'a [(usize, &'a [i64])],
    pub gdn_states: &'a [(usize, &'a [f32])],
    pub gdn_bnd_x: &'a [(usize, &'a [f32])],
    pub gdn_bnd_valid: &'a [(usize, [bool; 3])],
    pub prefix_len: usize,
    pub valid: bool,
    pub embedding_multiplier: f32,
    pub mu_p_scale: f32,
    pub lm_head_multiplier: f32,
    pub final_logit_softcap: f32,
}

/// Intermediate activations and final proposals recorded by [`CpuDSpine2`].
#[derive(Debug, Clone)]
pub struct CpuDSpine2Trace {
    pub h_fused: Vec<f32>,
    pub slot_init_h: Vec<f32>,
    pub ctx_deltas: Vec<Vec<f32>>,
    pub layers: Vec<Vec<f32>>,
    pub gdn_readonly: Option<(usize, Vec<f32>, Vec<f32>)>,
    pub gdn_inblock_wy: Vec<(usize, Vec<f32>, Vec<f32>)>,
    pub bridge_out: Vec<(usize, usize, Vec<f32>, Vec<f32>)>,
    pub h_raw: Vec<f32>,
    pub pass1_cand_ids: Vec<Vec<i32>>,
    pub pass1_cand_logits: Vec<Vec<f32>>,
    pub pass2_scores: Vec<Vec<f32>>,
    pub proposed_tokens: Vec<i32>,
}

/// CPU reference implementation of DSpine2 block drafting.
pub struct CpuDSpine2 {
    cfg: DSpine2Config,
    weights: DSpine2Weights,
    hidden: usize,
    num_layers: usize,
    num_proposals: usize,
    conv_group_size: usize,
    qsa_heads: usize,
    qsa_kv_heads: usize,
    qsa_hd: usize,
    qsa_inv_freq: Vec<f64>,
    alibi_slopes: Vec<f32>,
    fusion_probs: Vec<f32>,
    max_quant_blocks: usize,
}

struct QuantScratch {
    q16: Vec<i16>,
    scales: Vec<f32>,
}

impl QuantScratch {
    fn new(blocks: usize) -> Self {
        Self {
            q16: vec![0; blocks.max(1) * 32],
            scales: vec![0.0; blocks.max(1)],
        }
    }

    fn matvec(&mut self, dst: &mut [f32], w: &Weight, x: &[f32]) -> Result<(), String> {
        matvec(dst, w, x, &mut self.q16, &mut self.scales).map_err(|e| e.to_string())
    }
}

fn consider_quant_blocks(max_b: &mut usize, w: &Weight) -> Result<(), String> {
    let b = quant_blocks_of(w).map_err(|e| e.to_string())?;
    *max_b = (*max_b).max(b);
    Ok(())
}

impl CpuDSpine2 {
    pub fn new(cfg: DSpine2Config, weights: DSpine2Weights) -> Result<Self, String> {
        let hidden = cfg.hidden_size as usize;
        let num_layers = cfg.num_hidden_layers as usize;
        let num_proposals = cfg.num_proposals as usize;
        let conv_group_size = cfg.conv_group_size as usize;
        let qsa_heads = cfg.qsa_num_heads as usize;
        let qsa_kv_heads = cfg.qsa_num_kv_heads as usize;
        let qsa_hd = cfg.qsa_head_dim as usize;
        let qsa_rotary = cfg.qsa_rotary_dim as usize;

        let half = qsa_rotary / 2;
        let theta = cfg.rope_theta;
        let qsa_inv_freq: Vec<f64> = (0..half)
            .map(|i| 1.0 / theta.powf((2 * i) as f64 / qsa_rotary as f64))
            .collect();

        let sp_heads = if cfg.enable_qsp_bridge {
            cfg.qsp_num_heads as usize
        } else {
            0
        };
        let alibi_slopes: Vec<f32> = (0..sp_heads)
            .map(|i| -0.25f32 * 2.0f32.powf((i as f32) / 7.0))
            .collect();

        let n_taps = cfg.target_layer_ids.len() + 1;
        let mut fusion_probs = weights.layer_fusion_weights.values.clone();
        for l in 0..num_layers {
            softmax(&mut fusion_probs[l * n_taps..(l + 1) * n_taps]);
        }

        let mut max_quant_blocks = hidden.div_ceil(32);
        consider_quant_blocks(&mut max_quant_blocks, &weights.aux_fusion.down)?;
        consider_quant_blocks(&mut max_quant_blocks, &weights.aux_fusion.up)?;
        consider_quant_blocks(&mut max_quant_blocks, &weights.mtp_slot0.eh_proj)?;
        consider_quant_blocks(&mut max_quant_blocks, &weights.slot_init.down)?;
        for w in &weights.slot_init.up_transposed {
            consider_quant_blocks(&mut max_quant_blocks, w)?;
        }
        consider_quant_blocks(&mut max_quant_blocks, &weights.context_proj)?;
        for layer in &weights.layers {
            for w in [
                &layer.ctx_inject_proj,
                &layer.attn_conv.kernel_projection,
                &layer.mlp_conv.kernel_projection,
                &layer.qsa_reader.q_proj,
                &layer.qsa_reader.k_proj,
                &layer.qsa_reader.v_proj,
                &layer.qsa_reader.o_proj,
                &layer.mlp_gate,
                &layer.mlp_up,
                &layer.mlp_down,
            ] {
                consider_quant_blocks(&mut max_quant_blocks, w)?;
            }
            if let Some(w) = &layer.qsa_reader.o_adapt_down {
                consider_quant_blocks(&mut max_quant_blocks, w)?;
            }
            if let Some(w) = &layer.qsa_reader.o_adapt_up {
                consider_quant_blocks(&mut max_quant_blocks, w)?;
            }
            if let Some(gdn) = &layer.gdn_reader {
                for w in [&gdn.q_proj, &gdn.in_proj_z, &gdn.out_proj] {
                    consider_quant_blocks(&mut max_quant_blocks, w)?;
                }
                for w in [&gdn.kv_proj, &gdn.in_proj_a, &gdn.in_proj_b]
                    .into_iter()
                    .flatten()
                {
                    consider_quant_blocks(&mut max_quant_blocks, w)?;
                }
            }
        }
        if let Some(bridge) = &weights.bridge {
            for w in [&bridge.pfx_q, &bridge.pfx_k, &bridge.pfx_v] {
                consider_quant_blocks(&mut max_quant_blocks, w)?;
            }
            for hop in &bridge.hops {
                for w in [
                    &hop.read_down,
                    &hop.read_gate,
                    &hop.read_up,
                    &hop.write_proj,
                ] {
                    consider_quant_blocks(&mut max_quant_blocks, w)?;
                }
            }
        }
        for w in [
            &weights.tail_corrector.gate_proj,
            &weights.tail_corrector.up_proj,
            &weights.tail_corrector.down_proj,
        ] {
            consider_quant_blocks(&mut max_quant_blocks, w)?;
        }

        Ok(Self {
            cfg,
            weights,
            hidden,
            num_layers,
            num_proposals,
            conv_group_size,
            qsa_heads,
            qsa_kv_heads,
            qsa_hd,
            qsa_inv_freq,
            alibi_slopes,
            fusion_probs,
            max_quant_blocks,
        })
    }

    pub fn config(&self) -> &DSpine2Config {
        &self.cfg
    }

    pub fn weights(&self) -> &DSpine2Weights {
        &self.weights
    }

    pub fn draft_greedy(
        &self,
        inputs: &CpuDSpine2Inputs<'_>,
        anchor: i32,
    ) -> Result<Vec<i32>, String> {
        Ok(self.draft_step(inputs, anchor)?.proposed_tokens)
    }

    pub fn draft_step(
        &self,
        inputs: &CpuDSpine2Inputs<'_>,
        anchor: i32,
    ) -> Result<CpuDSpine2Trace, String> {
        let h_len = self.hidden;
        let eps = self.cfg.rms_norm_eps as f32;
        let n = self.num_proposals;
        let n_aux = self.cfg.target_layer_ids.len();
        let n_taps = n_aux + 1;
        let vocab = inputs.target_lm_head.rows();
        if anchor < 0 || (anchor as usize) >= inputs.target_embed.rows() {
            return Err(format!("anchor token {anchor} out of range"));
        }
        if inputs.valid {
            if inputs.h_prev.len() != h_len {
                return Err(format!(
                    "h_prev len {} != hidden {h_len}",
                    inputs.h_prev.len()
                ));
            }
            if inputs.aux_prev.len() != n_aux * h_len {
                return Err(format!(
                    "aux_prev len {} != {}",
                    inputs.aux_prev.len(),
                    n_aux * h_len
                ));
            }
        }

        let mut qs = QuantScratch::new(self.max_quant_blocks);
        let mut raw_e = vec![0.0f32; h_len];
        load_scaled_embed(
            inputs.target_embed,
            anchor as usize,
            &mut raw_e,
            inputs.embedding_multiplier,
            inputs.mu_p_scale,
        )?;
        let mean_sq_e = raw_e.iter().map(|&v| v * v).sum::<f32>() / (h_len as f32);
        let anc_rms = mean_sq_e.max(eps).sqrt();

        // 1. Entry & slot init.
        let mut h_fused = vec![0.0f32; h_len];
        if inputs.valid {
            let mut aux_normed = vec![0.0f32; n_aux * h_len];
            for i in 0..n_aux {
                rms_norm(
                    &mut aux_normed[i * h_len..(i + 1) * h_len],
                    &inputs.aux_prev[i * h_len..(i + 1) * h_len],
                    &self.weights.aux_fusion.norms[i].values,
                    eps,
                );
            }
            let aux_rank = self.weights.aux_fusion.down.rows();
            let mut down = vec![0.0f32; aux_rank];
            qs.matvec(&mut down, &self.weights.aux_fusion.down, &aux_normed)?;
            for v in &mut down {
                *v = exact_silu(*v);
            }
            qs.matvec(&mut h_fused, &self.weights.aux_fusion.up, &down)?;
            for (dst, &prev) in h_fused.iter_mut().zip(inputs.h_prev) {
                *dst += prev;
            }
        }

        let mut h = vec![0.0f32; n * h_len];
        if inputs.valid {
            let mut mtp_cat = vec![0.0f32; 2 * h_len];
            rms_norm(
                &mut mtp_cat[..h_len],
                &raw_e,
                &self.weights.mtp_slot0.enorm.values,
                eps,
            );
            rms_norm(
                &mut mtp_cat[h_len..],
                &h_fused,
                &self.weights.mtp_slot0.hnorm.values,
                eps,
            );
            let mut h0_delta = vec![0.0f32; h_len];
            qs.matvec(&mut h0_delta, &self.weights.mtp_slot0.eh_proj, &mtp_cat)?;
            for c in 0..h_len {
                h[c] = raw_e[c] + h0_delta[c] * self.weights.mtp_slot0.gate.values[c];
            }
        } else {
            h[..h_len].copy_from_slice(&raw_e);
        }

        let n_slots_rest = n - 1;
        if n_slots_rest > 0 {
            let slot_rank = self.cfg.ctx_slot_rank as usize;
            let mut si_cat = vec![0.0f32; 2 * h_len];
            rms_norm(
                &mut si_cat[..h_len],
                &raw_e,
                &self.weights.slot_init.enorm.values,
                eps,
            );
            rms_norm(
                &mut si_cat[h_len..],
                &h_fused,
                &self.weights.slot_init.hnorm.values,
                eps,
            );
            let mut si_lat = vec![0.0f32; n_slots_rest * slot_rank];
            qs.matvec(&mut si_lat, &self.weights.slot_init.down, &si_cat)?;
            for v in &mut si_lat {
                *v = exact_silu(*v);
            }
            let mut si_delta = vec![0.0f32; h_len];
            for j in 0..n_slots_rest {
                qs.matvec(
                    &mut si_delta,
                    &self.weights.slot_init.up_transposed[j],
                    &si_lat[j * slot_rank..(j + 1) * slot_rank],
                )?;
                let emb_j = &self.weights.slot_init.slot_embed.values[j * h_len..(j + 1) * h_len];
                let dst = &mut h[(j + 1) * h_len..(j + 2) * h_len];
                for c in 0..h_len {
                    dst[c] = anc_rms * (emb_j[c] + si_delta[c]);
                }
            }
        }
        let slot_init_h = h.clone();

        // Context injection vectors per layer.
        let mut ctx_deltas = vec![vec![0.0f32; h_len]; self.num_layers];
        if inputs.valid {
            let mut taps = Vec::with_capacity(n_taps * h_len);
            taps.extend_from_slice(inputs.aux_prev);
            taps.extend_from_slice(inputs.h_prev);
            let mut proj_ctx = vec![0.0f32; h_len];
            qs.matvec(&mut proj_ctx, &self.weights.context_proj, &taps)?;
            let mut raw_ctx = vec![0.0f32; h_len];
            let mut ctx_n = vec![0.0f32; h_len];
            for (l, layer) in self.weights.layers.iter().enumerate() {
                raw_ctx.copy_from_slice(&proj_ctx);
                for t in 0..n_taps {
                    let w = self.fusion_probs[l * n_taps + t];
                    let tap = &taps[t * h_len..(t + 1) * h_len];
                    for c in 0..h_len {
                        raw_ctx[c] += w * tap[c];
                    }
                }
                rms_norm(&mut ctx_n, &raw_ctx, &self.weights.context_norm.values, eps);
                qs.matvec(&mut ctx_deltas[l], &layer.ctx_inject_proj, &ctx_n)?;
                for c in 0..h_len {
                    ctx_deltas[l][c] *= layer.ctx_inject_gate.values[c];
                }
            }
        }

        // Prepare Token Spine core tables once when bridge is enabled.
        let (emb_core, lm_core) = if let Some(bridge) = &self.weights.bridge {
            let k_core = bridge.core_ids.len();
            let mut ec = vec![0.0f32; k_core * h_len];
            let mut lc = vec![0.0f32; k_core * h_len];
            for (pos, &id) in bridge.core_ids.iter().enumerate() {
                let id_u = id as usize;
                load_scaled_embed(
                    inputs.target_embed,
                    id_u,
                    &mut ec[pos * h_len..(pos + 1) * h_len],
                    inputs.embedding_multiplier,
                    inputs.mu_p_scale,
                )?;
                embed_row(
                    inputs.target_lm_head,
                    id_u,
                    &mut lc[pos * h_len..(pos + 1) * h_len],
                )
                .map_err(|e| e.to_string())?;
            }
            (ec, lc)
        } else {
            (Vec::new(), Vec::new())
        };

        // 2. Trunk layers.
        let groups = h_len / self.conv_group_size;
        let qsa_q_dim = self.qsa_heads * self.qsa_hd;
        let qsa_kv_dim = self.qsa_kv_heads * self.qsa_hd;
        let mut layer_outputs = Vec::with_capacity(self.num_layers);
        let mut gdn_readonly = None;
        let mut gdn_inblock_wy = Vec::new();
        let mut bridge_out = Vec::new();

        for (l, layer) in self.weights.layers.iter().enumerate() {
            if inputs.valid {
                for r in 0..n {
                    for c in 0..h_len {
                        h[r * h_len + c] += ctx_deltas[l][c];
                    }
                }
            }

            let mut hn = vec![0.0f32; n * h_len];
            let mut attn_dyn = vec![0.0f32; n * 4 * groups];
            for r in 0..n {
                rms_norm(
                    &mut hn[r * h_len..(r + 1) * h_len],
                    &h[r * h_len..(r + 1) * h_len],
                    &layer.input_layernorm.values,
                    eps,
                );
                qs.matvec(
                    &mut attn_dyn[r * 4 * groups..(r + 1) * 4 * groups],
                    &layer.attn_conv.kernel_projection,
                    &hn[r * h_len..(r + 1) * h_len],
                )?;
            }
            let hn_conv = cpu_grouped_dynamic_conv2(
                &hn,
                &layer.attn_conv.base_kernel.values,
                &attn_dyn,
                n,
                h_len,
                self.conv_group_size,
                0,
            );

            // QSA reader.
            let mut ao = self.run_qsa_reader(
                &mut qs, layer, l, &hn_conv, n, inputs, eps, qsa_q_dim, qsa_kv_dim,
            )?;

            // GDN reader.
            if let Some(gdn) = &layer.gdn_reader {
                let target_gdn_layer = self.cfg.gdn_layer_map[l]
                    .ok_or_else(|| format!("missing gdn_layer_map for layer {l}"))?
                    as usize;
                let state = find_slice(inputs.gdn_states, target_gdn_layer, "gdn_states")?;
                let bnd_x = find_slice(inputs.gdn_bnd_x, target_gdn_layer, "gdn_bnd_x")?;
                let bnd_valid = inputs
                    .gdn_bnd_valid
                    .iter()
                    .find(|&&(id, _)| id == target_gdn_layer)
                    .map(|&(_, v)| v)
                    .ok_or_else(|| format!("missing gdn_bnd_valid for layer {target_gdn_layer}"))?;
                let (o_lin, gdn_out) =
                    self.run_gdn_reader(&mut qs, gdn, &hn_conv, state, bnd_x, bnd_valid, n, eps)?;
                for i in 0..n * h_len {
                    ao[i] += gdn_out[i];
                }
                match gdn.mode {
                    GdnReaderMode::Readonly => gdn_readonly = Some((l, o_lin, gdn_out)),
                    GdnReaderMode::InblockWy => gdn_inblock_wy.push((l, o_lin, gdn_out)),
                    GdnReaderMode::None => {}
                }
            }

            let attn_finish = cpu_grouped_dynamic_conv2(
                &ao,
                &layer.attn_conv.base_kernel.values,
                &attn_dyn,
                n,
                h_len,
                self.conv_group_size,
                1,
            );
            for i in 0..n * h_len {
                h[i] += attn_finish[i];
            }

            // Token Spine bridge (pre-MLP).
            if let Some(bridge) = &self.weights.bridge
                && let Some(hop) = self
                    .cfg
                    .qsp_hop_layers
                    .iter()
                    .position(|&hl| hl == l as i64)
            {
                let e_in = self.run_bridge_hop(
                    &mut qs, bridge, hop, &mut h, &raw_e, &emb_core, &lm_core, n, eps,
                )?;
                bridge_out.push((hop, l, e_in, h.clone()));
            }

            // MLP sublayer.
            let mut mn = vec![0.0f32; n * h_len];
            let mut mlp_dyn = vec![0.0f32; n * 4 * groups];
            for r in 0..n {
                rms_norm(
                    &mut mn[r * h_len..(r + 1) * h_len],
                    &h[r * h_len..(r + 1) * h_len],
                    &layer.post_attention_layernorm.values,
                    eps,
                );
                qs.matvec(
                    &mut mlp_dyn[r * 4 * groups..(r + 1) * 4 * groups],
                    &layer.mlp_conv.kernel_projection,
                    &mn[r * h_len..(r + 1) * h_len],
                )?;
            }
            let mn_conv = cpu_grouped_dynamic_conv2(
                &mn,
                &layer.mlp_conv.base_kernel.values,
                &mlp_dyn,
                n,
                h_len,
                self.conv_group_size,
                0,
            );
            let inter = layer.mlp_gate.rows();
            let mut gate = vec![0.0f32; inter];
            let mut up = vec![0.0f32; inter];
            let mut act = vec![0.0f32; inter];
            let mut mo = vec![0.0f32; n * h_len];
            for r in 0..n {
                let x_r = &mn_conv[r * h_len..(r + 1) * h_len];
                qs.matvec(&mut gate, &layer.mlp_gate, x_r)?;
                qs.matvec(&mut up, &layer.mlp_up, x_r)?;
                for i in 0..inter {
                    act[i] = exact_silu(gate[i]) * up[i];
                }
                qs.matvec(&mut mo[r * h_len..(r + 1) * h_len], &layer.mlp_down, &act)?;
            }
            let mlp_finish = cpu_grouped_dynamic_conv2(
                &mo,
                &layer.mlp_conv.base_kernel.values,
                &mlp_dyn,
                n,
                h_len,
                self.conv_group_size,
                1,
            );
            for i in 0..n * h_len {
                h[i] += mlp_finish[i];
            }
            layer_outputs.push(h.clone());
        }

        let mut h_raw = vec![0.0f32; n * h_len];
        for r in 0..n {
            rms_norm(
                &mut h_raw[r * h_len..(r + 1) * h_len],
                &h[r * h_len..(r + 1) * h_len],
                &self.weights.norm.values,
                eps,
            );
        }

        // 3. Fused Readout (Pass 1 + Pass 2 tail_corrector).
        let k_cand = (self.cfg.pass1_topk_cand as usize).min(vocab);
        let mut p1_row = vec![0.0f32; vocab];
        let mut pass1_cand_ids: Vec<Vec<i32>> = Vec::with_capacity(n);
        let mut pass1_cand_logits: Vec<Vec<f32>> = Vec::with_capacity(n);
        for r in 0..n {
            qs.matvec(
                &mut p1_row,
                inputs.target_lm_head,
                &h_raw[r * h_len..(r + 1) * h_len],
            )?;
            apply_head_post(
                &mut p1_row,
                inputs.lm_head_multiplier,
                inputs.final_logit_softcap,
            );
            let topk = deterministic_topk(&p1_row, k_cand);
            pass1_cand_ids.push(topk.iter().map(|&(idx, _)| idx as i32).collect());
            pass1_cand_logits.push(topk.iter().map(|&(_, val)| val).collect());
        }

        let tail_inter = self.weights.tail_corrector.gate_proj.rows();
        let mut tail_cat = vec![0.0f32; 2 * h_len];
        let mut cur_emb = vec![0.0f32; h_len];
        let mut tail_gate = vec![0.0f32; tail_inter];
        let mut tail_up = vec![0.0f32; tail_inter];
        let mut tail_act = vec![0.0f32; tail_inter];
        let mut tail_delta = vec![0.0f32; h_len];
        let mut tail_x = vec![0.0f32; h_len];
        let mut lm_row = vec![0.0f32; h_len];

        let mut pass2_scores = Vec::with_capacity(n);
        let mut proposed_tokens = Vec::with_capacity(n);
        let mut cur = anchor;

        for s in 0..n {
            load_scaled_embed(
                inputs.target_embed,
                cur as usize,
                &mut cur_emb,
                inputs.embedding_multiplier,
                inputs.mu_p_scale,
            )?;
            let hr = &h_raw[s * h_len..(s + 1) * h_len];
            rms_norm(
                &mut tail_cat[..h_len],
                hr,
                &self.weights.tail_corrector.h_norm.values,
                eps,
            );
            rms_norm(
                &mut tail_cat[h_len..],
                &cur_emb,
                &self.weights.tail_corrector.embed_norm.values,
                eps,
            );
            qs.matvec(
                &mut tail_gate,
                &self.weights.tail_corrector.gate_proj,
                &tail_cat,
            )?;
            qs.matvec(
                &mut tail_up,
                &self.weights.tail_corrector.up_proj,
                &tail_cat,
            )?;
            for i in 0..tail_inter {
                tail_act[i] = exact_silu(tail_gate[i]) * tail_up[i];
            }
            qs.matvec(
                &mut tail_delta,
                &self.weights.tail_corrector.down_proj,
                &tail_act,
            )?;
            for c in 0..h_len {
                tail_x[c] = hr[c] + tail_delta[c];
            }

            let mut scores = Vec::with_capacity(k_cand);
            let mut best_k = 0usize;
            let mut best_sc = f32::NEG_INFINITY;
            for (k_idx, &tok_id) in pass1_cand_ids[s].iter().enumerate() {
                embed_row(inputs.target_lm_head, tok_id as usize, &mut lm_row)
                    .map_err(|e| e.to_string())?;
                let mut sc = dot_f32(&lm_row, &tail_x);
                if inputs.lm_head_multiplier != 0.0 && inputs.lm_head_multiplier != 1.0 {
                    sc *= inputs.lm_head_multiplier;
                }
                if inputs.final_logit_softcap > 0.0 {
                    sc = fast_softcap(sc, inputs.final_logit_softcap);
                }
                scores.push(sc);
                if sc > best_sc {
                    best_sc = sc;
                    best_k = k_idx;
                }
            }
            cur = pass1_cand_ids[s][best_k];
            proposed_tokens.push(cur);
            pass2_scores.push(scores);
        }

        Ok(CpuDSpine2Trace {
            h_fused,
            slot_init_h,
            ctx_deltas,
            layers: layer_outputs,
            gdn_readonly,
            gdn_inblock_wy,
            bridge_out,
            h_raw,
            pass1_cand_ids,
            pass1_cand_logits,
            pass2_scores,
            proposed_tokens,
        })
    }

    #[allow(clippy::too_many_arguments)]
    fn run_qsa_reader(
        &self,
        qs: &mut QuantScratch,
        layer: &DSpine2LayerWeights,
        layer_idx: usize,
        hn_conv: &[f32],
        n: usize,
        inputs: &CpuDSpine2Inputs<'_>,
        eps: f32,
        qsa_q_dim: usize,
        qsa_kv_dim: usize,
    ) -> Result<Vec<f32>, String> {
        let h_len = self.hidden;
        let hd = self.qsa_hd;
        let heads = self.qsa_heads;
        let kv_heads = self.qsa_kv_heads;
        let qr = &layer.qsa_reader;

        let mut qg = vec![0.0f32; 2 * qsa_q_dim];
        let mut q_blk = vec![0.0f32; n * qsa_q_dim];
        let mut gate_blk = vec![0.0f32; n * qsa_q_dim];
        let mut k_blk = vec![0.0f32; n * qsa_kv_dim];
        let mut v_blk = vec![0.0f32; n * qsa_kv_dim];
        let q_norm_1p: Vec<f32> = qr.q_norm.values.iter().map(|&w| 1.0 + w).collect();
        let k_norm_1p: Vec<f32> = qr.k_norm.values.iter().map(|&w| 1.0 + w).collect();

        for r in 0..n {
            let x_r = &hn_conv[r * h_len..(r + 1) * h_len];
            qs.matvec(&mut qg, &qr.q_proj, x_r)?;
            let qr_slice = &mut q_blk[r * qsa_q_dim..(r + 1) * qsa_q_dim];
            let gr_slice = &mut gate_blk[r * qsa_q_dim..(r + 1) * qsa_q_dim];
            // Per-head interleaved split: [heads, 2, hd].
            for head in 0..heads {
                let src = head * (2 * hd);
                let dst = head * hd;
                qr_slice[dst..dst + hd].copy_from_slice(&qg[src..src + hd]);
                gr_slice[dst..dst + hd].copy_from_slice(&qg[src + hd..src + 2 * hd]);
                let head_q = &mut qr_slice[dst..dst + hd];
                let mut normed = vec![0.0f32; hd];
                rms_norm(&mut normed, head_q, &q_norm_1p, eps);
                head_q.copy_from_slice(&normed);
            }
            apply_rope(
                qr_slice,
                heads,
                hd,
                inputs.prefix_len + r,
                &self.qsa_inv_freq,
                1.0,
            );
            for (dst, &sc) in qr_slice.iter_mut().zip(&qr.q_scale.values) {
                *dst *= 1.0 + sc;
            }

            let kr_slice = &mut k_blk[r * qsa_kv_dim..(r + 1) * qsa_kv_dim];
            qs.matvec(kr_slice, &qr.k_proj, x_r)?;
            for kvh in 0..kv_heads {
                let head_k = &mut kr_slice[kvh * hd..(kvh + 1) * hd];
                let mut normed = vec![0.0f32; hd];
                rms_norm(&mut normed, head_k, &k_norm_1p, eps);
                head_k.copy_from_slice(&normed);
            }
            apply_rope(
                kr_slice,
                kv_heads,
                hd,
                inputs.prefix_len + r,
                &self.qsa_inv_freq,
                1.0,
            );
            qs.matvec(
                &mut v_blk[r * qsa_kv_dim..(r + 1) * qsa_kv_dim],
                &qr.v_proj,
                x_r,
            )?;
        }

        let tl = self.cfg.qsa_target_layers[layer_idx] as usize;
        let k_cache = find_slice(inputs.qsa_k_caches, tl, "qsa_k_caches")?;
        let v_cache = find_slice(inputs.qsa_v_caches, tl, "qsa_v_caches")?;
        let sel_opt = inputs
            .qsa_selected
            .iter()
            .find(|&&(id, _)| id == tl)
            .map(|&(_, s)| s);

        let prefix_indices: Vec<usize> = match sel_opt {
            Some(sel) if inputs.prefix_len > sel.len() => sel
                .iter()
                .filter_map(|&p| (p >= 0 && (p as usize) < inputs.prefix_len).then_some(p as usize))
                .collect(),
            _ => (0..inputs.prefix_len).collect(),
        };

        let scale = (hd as f32).sqrt().recip();
        let group = heads / kv_heads;
        let mut qsa_ctx = vec![0.0f32; n * qsa_q_dim];
        let mut scores = Vec::with_capacity(prefix_indices.len() + n);

        for r in 0..n {
            for head in 0..heads {
                let kvh = head / group;
                let q_vec = &q_blk[(r * heads + head) * hd..(r * heads + head + 1) * hd];
                scores.clear();
                for &p in &prefix_indices {
                    let k_vec = &k_cache[(p * kv_heads + kvh) * hd..(p * kv_heads + kvh + 1) * hd];
                    scores.push(dot_f32(k_vec, q_vec) * scale);
                }
                for j in 0..=r {
                    let k_vec = &k_blk[(j * kv_heads + kvh) * hd..(j * kv_heads + kvh + 1) * hd];
                    scores.push(dot_f32(k_vec, q_vec) * scale);
                }
                let sink = qr.sink_logits.values[head];
                let mut m = sink;
                for &s in &scores {
                    m = m.max(s);
                }
                let mut denom = (sink - m).exp();
                let mut probs = Vec::with_capacity(scores.len());
                for &s in &scores {
                    let ex = (s - m).exp();
                    denom += ex;
                    probs.push(ex);
                }
                let out_head = &mut qsa_ctx[(r * heads + head) * hd..(r * heads + head + 1) * hd];
                for p in &mut probs {
                    *p /= denom;
                }
                let n_pre = prefix_indices.len();
                for (idx, &p) in prefix_indices.iter().enumerate() {
                    let pr = probs[idx];
                    let v_vec = &v_cache[(p * kv_heads + kvh) * hd..(p * kv_heads + kvh + 1) * hd];
                    for d in 0..hd {
                        out_head[d] += pr * v_vec[d];
                    }
                }
                for j in 0..=r {
                    let pr = probs[n_pre + j];
                    let v_vec = &v_blk[(j * kv_heads + kvh) * hd..(j * kv_heads + kvh + 1) * hd];
                    for d in 0..hd {
                        out_head[d] += pr * v_vec[d];
                    }
                }
            }
        }

        for i in 0..n * qsa_q_dim {
            qsa_ctx[i] *= exact_sigmoid(gate_blk[i]);
        }

        let mut ao = vec![0.0f32; n * h_len];
        for r in 0..n {
            let ao_r = &mut ao[r * h_len..(r + 1) * h_len];
            qs.matvec(
                ao_r,
                &qr.o_proj,
                &qsa_ctx[r * qsa_q_dim..(r + 1) * qsa_q_dim],
            )?;
            if let (Some(down), Some(up)) = (&qr.o_adapt_down, &qr.o_adapt_up) {
                let mut ad = vec![0.0f32; qr.o_adapt_rank];
                qs.matvec(&mut ad, down, ao_r)?;
                for v in &mut ad {
                    *v = exact_silu(*v);
                }
                let mut au = vec![0.0f32; h_len];
                qs.matvec(&mut au, up, &ad)?;
                for c in 0..h_len {
                    ao_r[c] += au[c];
                }
            }
        }
        Ok(ao)
    }

    #[allow(clippy::too_many_arguments)]
    fn run_gdn_reader(
        &self,
        qs: &mut QuantScratch,
        gdn: &DSpine2GdnReaderWeights,
        hn_conv: &[f32],
        state: &[f32],
        bnd_x: &[f32],
        bnd_valid: [bool; 3],
        n: usize,
        eps: f32,
    ) -> Result<(Vec<f32>, Vec<f32>), String> {
        let h_len = self.hidden;
        let hd = gdn.head_dim;
        let k_heads = gdn.k_heads;
        let v_heads = gdn.v_heads;
        let k_dim = k_heads * hd;
        let v_dim = v_heads * hd;
        let group = v_heads / k_heads;
        let scale = (hd as f32).sqrt().recip();

        let mut gdn_q = cpu_gdn_boundary_conv4(
            qs,
            bnd_x,
            bnd_valid,
            hn_conv,
            &gdn.q_proj,
            &gdn.conv_q_weight.values,
            n,
            h_len,
            k_dim,
        )?;
        l2_normalize_heads(&mut gdn_q, n, k_heads, hd);

        let mut o_lin = vec![0.0f32; n * v_dim];
        match gdn.mode {
            GdnReaderMode::Readonly => {
                for r in 0..n {
                    for hv in 0..v_heads {
                        let hk = hv / group;
                        let qv = &gdn_q[(r * k_heads + hk) * hd..(r * k_heads + hk + 1) * hd];
                        let st = &state[hv * hd * hd..(hv + 1) * hd * hd];
                        let dst = &mut o_lin[(r * v_heads + hv) * hd..(r * v_heads + hv + 1) * hd];
                        for kk in 0..hd {
                            let qk = qv[kk] * scale;
                            let row = &st[kk * hd..(kk + 1) * hd];
                            for vd in 0..hd {
                                dst[vd] += qk * row[vd];
                            }
                        }
                    }
                }
            }
            GdnReaderMode::InblockWy => {
                let kv_proj = gdn.kv_proj.as_ref().ok_or("missing gdn kv_proj")?;
                let conv_kv_w = gdn
                    .conv_kv_weight
                    .as_ref()
                    .ok_or("missing gdn conv_kv_weight")?;
                let in_a = gdn.in_proj_a.as_ref().ok_or("missing gdn in_proj_a")?;
                let in_b = gdn.in_proj_b.as_ref().ok_or("missing gdn in_proj_b")?;
                let a_log = gdn.a_log.as_ref().ok_or("missing gdn A_log")?;
                let dt_bias = gdn.dt_bias.as_ref().ok_or("missing gdn dt_bias")?;

                let kv_dim = k_dim + v_dim;
                let kv_conv = cpu_gdn_boundary_conv4(
                    qs,
                    bnd_x,
                    bnd_valid,
                    hn_conv,
                    kv_proj,
                    &conv_kv_w.values,
                    n,
                    h_len,
                    kv_dim,
                )?;
                let mut gdn_k = vec![0.0f32; n * k_dim];
                let mut gdn_v = vec![0.0f32; n * v_dim];
                for r in 0..n {
                    gdn_k[r * k_dim..(r + 1) * k_dim]
                        .copy_from_slice(&kv_conv[r * kv_dim..r * kv_dim + k_dim]);
                    gdn_v[r * v_dim..(r + 1) * v_dim]
                        .copy_from_slice(&kv_conv[r * kv_dim + k_dim..(r + 1) * kv_dim]);
                }
                l2_normalize_heads(&mut gdn_k, n, k_heads, hd);

                let mut g_step = vec![0.0f32; n * v_heads];
                let mut beta = vec![0.0f32; n * v_heads];
                let mut a_row = vec![0.0f32; v_heads];
                let mut b_row = vec![0.0f32; v_heads];
                for r in 0..n {
                    let xr = &hn_conv[r * h_len..(r + 1) * h_len];
                    qs.matvec(&mut a_row, in_a, xr)?;
                    qs.matvec(&mut b_row, in_b, xr)?;
                    for hv in 0..v_heads {
                        let sp = exact_softplus(a_row[hv] + dt_bias.values[hv]);
                        g_step[r * v_heads + hv] = -a_log.values[hv].exp() * sp;
                        beta[r * v_heads + hv] = exact_sigmoid(b_row[hv]);
                    }
                }

                // Compact WY (non-mutating over `state`).
                let mut cg = vec![0.0f32; n * v_heads];
                for hv in 0..v_heads {
                    let mut acc = 0.0f32;
                    for r in 0..n {
                        acc += g_step[r * v_heads + hv];
                        cg[r * v_heads + hv] = acc;
                    }
                }

                for hv in 0..v_heads {
                    let hk = hv / group;
                    let st = &state[hv * hd * hd..(hv + 1) * hd * hd];

                    let mut l_mat = vec![0.0f32; n * n];
                    for i in 0..n {
                        let ki = &gdn_k[(i * k_heads + hk) * hd..(i * k_heads + hk + 1) * hd];
                        for j in 0..i {
                            let kj = &gdn_k[(j * k_heads + hk) * hd..(j * k_heads + hk + 1) * hd];
                            let decay = (cg[i * v_heads + hv] - cg[j * v_heads + hv]).exp();
                            l_mat[i * n + j] = beta[i * v_heads + hv] * dot_f32(ki, kj) * decay;
                        }
                    }

                    let mut r_mat = vec![0.0f32; n * hd];
                    for i in 0..n {
                        let ki = &gdn_k[(i * k_heads + hk) * hd..(i * k_heads + hk + 1) * hd];
                        let vi = &gdn_v[(i * v_heads + hv) * hd..(i * v_heads + hv + 1) * hd];
                        let decay = cg[i * v_heads + hv].exp();
                        let bet = beta[i * v_heads + hv];
                        for vd in 0..hd {
                            let mut ks = 0.0f32;
                            for kk in 0..hd {
                                ks += ki[kk] * st[kk * hd + vd];
                            }
                            r_mat[i * hd + vd] = bet * (vi[vd] - decay * ks);
                        }
                    }

                    // Solve `(I + L) * delta = r_mat` by forward substitution, identical
                    // to `(I - L)(I + L^2)(I + L^4)` since `L` is strictly lower triangular.
                    let mut delta = vec![0.0f32; n * hd];
                    for i in 0..n {
                        for vd in 0..hd {
                            let mut acc = r_mat[i * hd + vd];
                            for j in 0..i {
                                acc -= l_mat[i * n + j] * delta[j * hd + vd];
                            }
                            delta[i * hd + vd] = acc;
                        }
                    }

                    for i in 0..n {
                        let qi = &gdn_q[(i * k_heads + hk) * hd..(i * k_heads + hk + 1) * hd];
                        let dst = &mut o_lin[(i * v_heads + hv) * hd..(i * v_heads + hv + 1) * hd];
                        let decay_i = cg[i * v_heads + hv].exp();
                        for vd in 0..hd {
                            let mut sq = 0.0f32;
                            for kk in 0..hd {
                                sq += st[kk * hd + vd] * qi[kk];
                            }
                            let mut acc = decay_i * sq;
                            for j in 0..=i {
                                let kj =
                                    &gdn_k[(j * k_heads + hk) * hd..(j * k_heads + hk + 1) * hd];
                                let dec_ij = (cg[i * v_heads + hv] - cg[j * v_heads + hv]).exp();
                                acc += dec_ij * dot_f32(kj, qi) * delta[j * hd + vd];
                            }
                            dst[vd] = acc * scale;
                        }
                    }
                }
            }
            GdnReaderMode::None => unreachable!(),
        }

        let mut z_row = vec![0.0f32; v_dim];
        let mut gdn_normed = vec![0.0f32; v_dim];
        let mut norm_tmp = vec![0.0f32; hd];
        let mut gdn_out = vec![0.0f32; n * h_len];
        for r in 0..n {
            qs.matvec(
                &mut z_row,
                &gdn.in_proj_z,
                &hn_conv[r * h_len..(r + 1) * h_len],
            )?;
            for hv in 0..v_heads {
                let off = hv * hd;
                rms_norm(
                    &mut norm_tmp,
                    &o_lin[r * v_dim + off..r * v_dim + off + hd],
                    &gdn.norm.values,
                    eps,
                );
                for d in 0..hd {
                    gdn_normed[off + d] = norm_tmp[d] * exact_sigmoid(z_row[off + d]);
                }
            }
            let dst = &mut gdn_out[r * h_len..(r + 1) * h_len];
            qs.matvec(dst, &gdn.out_proj, &gdn_normed)?;
            for (v, &sc) in dst.iter_mut().zip(&gdn.base_scale.values) {
                *v *= sc;
            }
        }
        Ok((o_lin, gdn_out))
    }

    #[allow(clippy::too_many_arguments)]
    fn run_bridge_hop(
        &self,
        qs: &mut QuantScratch,
        bridge: &DSpine2BridgeWeights,
        hop_idx: usize,
        h: &mut [f32],
        raw_e: &[f32],
        emb_core: &[f32],
        lm_core: &[f32],
        n: usize,
        eps: f32,
    ) -> Result<Vec<f32>, String> {
        let h_len = self.hidden;
        let hop = &bridge.hops[hop_idx];
        let k_core = bridge.core_ids.len();
        let top_m = (self.cfg.qsp_top_m as usize).min(k_core);
        let rank = hop.read_down.rows();
        let spine_dim = bridge.pfx_q.rows();
        let sp_heads = self.alibi_slopes.len();
        let sp_hd = spine_dim / sp_heads;

        let mut e_in = vec![0.0f32; n * h_len];
        e_in[..h_len].copy_from_slice(raw_e);

        if n > 1 {
            let beta = 0.5 + 11.5 * exact_sigmoid(bridge.raw_inv_temp.values[hop_idx]);
            let read_scale = bridge.read_res_scales.values[hop_idx];
            let mut rn = vec![0.0f32; h_len];
            let mut rg = vec![0.0f32; rank];
            let mut rd = vec![0.0f32; rank];
            let mut r_delta = vec![0.0f32; h_len];
            let mut q_trans = vec![0.0f32; h_len];
            let mut core_logits = vec![0.0f32; k_core];

            for s in 0..(n - 1) {
                rms_norm(
                    &mut rn,
                    &h[s * h_len..(s + 1) * h_len],
                    &hop.read_norm.values,
                    eps,
                );
                qs.matvec(&mut rg, &hop.read_gate, &rn)?;
                qs.matvec(&mut rd, &hop.read_down, &rn)?;
                for i in 0..rank {
                    rg[i] = exact_silu(rg[i]) * rd[i];
                }
                qs.matvec(&mut r_delta, &hop.read_up, &rg)?;
                for c in 0..h_len {
                    q_trans[c] = rn[c] + read_scale * r_delta[c];
                }
                for (k_idx, logit) in core_logits.iter_mut().enumerate() {
                    *logit = dot_f32(&q_trans, &lm_core[k_idx * h_len..(k_idx + 1) * h_len]);
                }
                let topk = deterministic_topk(&core_logits, top_m);
                let mut probs: Vec<f32> = topk.iter().map(|&(_, sc)| sc * beta).collect();
                softmax(&mut probs);
                let dst = &mut e_in[(s + 1) * h_len..(s + 2) * h_len];
                for (&(core_pos, _), &pr) in topk.iter().zip(&probs) {
                    let emb_row = &emb_core[core_pos * h_len..(core_pos + 1) * h_len];
                    for c in 0..h_len {
                        dst[c] += pr * emb_row[c];
                    }
                }
            }
        }

        let mut h_normed = vec![0.0f32; h_len];
        let mut e_normed = vec![0.0f32; h_len];
        let mut q_sp = vec![0.0f32; n * spine_dim];
        let mut k_sp = vec![0.0f32; n * spine_dim];
        let mut v_sp = vec![0.0f32; n * spine_dim];
        for r in 0..n {
            rms_norm(
                &mut h_normed,
                &h[r * h_len..(r + 1) * h_len],
                &hop.state_norm.values,
                eps,
            );
            rms_norm(
                &mut e_normed,
                &e_in[r * h_len..(r + 1) * h_len],
                &hop.emb_norm.values,
                eps,
            );
            qs.matvec(
                &mut q_sp[r * spine_dim..(r + 1) * spine_dim],
                &bridge.pfx_q,
                &h_normed,
            )?;
            qs.matvec(
                &mut k_sp[r * spine_dim..(r + 1) * spine_dim],
                &bridge.pfx_k,
                &e_normed,
            )?;
            qs.matvec(
                &mut v_sp[r * spine_dim..(r + 1) * spine_dim],
                &bridge.pfx_v,
                &e_normed,
            )?;
        }

        let sp_scale = (sp_hd as f32).sqrt().recip();
        let mut sp_ctx = vec![0.0f32; n * spine_dim];
        let mut sc = Vec::with_capacity(n);
        for row in 0..n {
            for head in 0..sp_heads {
                let qv =
                    &q_sp[(row * sp_heads + head) * sp_hd..(row * sp_heads + head + 1) * sp_hd];
                sc.clear();
                for j in 0..=row {
                    let kv =
                        &k_sp[(j * sp_heads + head) * sp_hd..(j * sp_heads + head + 1) * sp_hd];
                    let dist = (row - j) as f32;
                    sc.push(dot_f32(kv, qv) * sp_scale + self.alibi_slopes[head] * dist);
                }
                softmax(&mut sc);
                let dst = &mut sp_ctx
                    [(row * sp_heads + head) * sp_hd..(row * sp_heads + head + 1) * sp_hd];
                for (j, &pr) in sc.iter().enumerate() {
                    let vv =
                        &v_sp[(j * sp_heads + head) * sp_hd..(j * sp_heads + head + 1) * sp_hd];
                    for d in 0..sp_hd {
                        dst[d] += pr * vv[d];
                    }
                }
            }
        }

        let write_scale = bridge.write_scales.values[hop_idx];
        let mut u_sp = vec![0.0f32; h_len];
        for r in 0..n {
            qs.matvec(
                &mut u_sp,
                &hop.write_proj,
                &sp_ctx[r * spine_dim..(r + 1) * spine_dim],
            )?;
            let hr = &mut h[r * h_len..(r + 1) * h_len];
            let mean_sq = hr.iter().map(|&v| v * v).sum::<f32>() / (h_len as f32);
            let h_rms = mean_sq.sqrt().max(BRIDGE_RMS_FLOOR);
            let mult = h_rms * write_scale;
            for c in 0..h_len {
                hr[c] += mult * u_sp[c];
            }
        }
        Ok(e_in)
    }
}

fn load_scaled_embed(
    table: &Weight,
    tok: usize,
    out: &mut [f32],
    mult: f32,
    mu_p: f32,
) -> Result<(), String> {
    embed_row(table, tok, out).map_err(|e| e.to_string())?;
    if mult != 0.0 && mult != 1.0 {
        for v in out.iter_mut() {
            *v *= mult;
        }
    }
    if mu_p != 1.0 {
        for v in out.iter_mut() {
            *v *= mu_p;
        }
    }
    Ok(())
}

fn apply_head_post(logits: &mut [f32], mult: f32, softcap: f32) {
    if mult != 0.0 && mult != 1.0 {
        for v in logits.iter_mut() {
            *v *= mult;
        }
    }
    if softcap > 0.0 {
        for v in logits.iter_mut() {
            *v = fast_softcap(*v, softcap);
        }
    }
}

fn find_slice<'a>(
    list: &'a [(usize, &'a [f32])],
    layer: usize,
    name: &str,
) -> Result<&'a [f32], String> {
    list.iter()
        .find(|&&(id, _)| id == layer)
        .map(|&(_, s)| s)
        .ok_or_else(|| format!("missing {name} for target layer {layer}"))
}

fn dot_f32(a: &[f32], b: &[f32]) -> f32 {
    a.iter().zip(b).map(|(&x, &y)| x * y).sum()
}

fn deterministic_topk(scores: &[f32], k: usize) -> Vec<(usize, f32)> {
    let mut pairs: Vec<(usize, f32)> = scores.iter().copied().enumerate().collect();
    pairs.sort_by(|&(ia, a), &(ib, b)| {
        let ord = b.total_cmp(&a);
        if ord == std::cmp::Ordering::Equal {
            ia.cmp(&ib)
        } else {
            ord
        }
    });
    pairs.truncate(k);
    pairs
}

fn cpu_grouped_dynamic_conv2(
    x: &[f32],
    base_kernel: &[f32],
    dyn_w: &[f32],
    rows: usize,
    hidden: usize,
    group_size: usize,
    stage: usize,
) -> Vec<f32> {
    let groups = hidden / group_size;
    let mut out = vec![0.0f32; rows * hidden];
    for t in 0..rows {
        for c in 0..hidden {
            let g = c / group_size;
            let b0 = base_kernel[(stage * 2) * hidden + c];
            let b1 = base_kernel[(stage * 2 + 1) * hidden + c];
            let d0 = dyn_w[(t * 4 + stage * 2) * groups + g];
            let d1 = dyn_w[(t * 4 + stage * 2 + 1) * groups + g];
            let cur = x[t * hidden + c];
            let prev = if t > 0 { x[(t - 1) * hidden + c] } else { 0.0 };
            out[t * hidden + c] = (b0 + d0) * cur + (b1 + d1) * prev;
        }
    }
    out
}

#[allow(clippy::too_many_arguments)]
fn cpu_gdn_boundary_conv4(
    qs: &mut QuantScratch,
    bnd_x: &[f32],
    bnd_valid: [bool; 3],
    blk_x: &[f32],
    proj_w: &Weight,
    conv_w: &[f32],
    rows: usize,
    hidden: usize,
    conv_dim: usize,
) -> Result<Vec<f32>, String> {
    let mut seq = vec![0.0f32; (3 + rows) * conv_dim];
    for slot in 0..3 {
        if bnd_valid[slot] {
            qs.matvec(
                &mut seq[slot * conv_dim..(slot + 1) * conv_dim],
                proj_w,
                &bnd_x[slot * hidden..(slot + 1) * hidden],
            )?;
        }
    }
    for t in 0..rows {
        qs.matvec(
            &mut seq[(3 + t) * conv_dim..(4 + t) * conv_dim],
            proj_w,
            &blk_x[t * hidden..(t + 1) * hidden],
        )?;
    }
    let mut out = vec![0.0f32; rows * conv_dim];
    for t in 0..rows {
        for c in 0..conv_dim {
            let mut acc = 0.0f32;
            for tap in 0..4 {
                acc += conv_w[c * 4 + tap] * seq[(t + tap) * conv_dim + c];
            }
            out[t * conv_dim + c] = exact_silu(acc);
        }
    }
    Ok(out)
}

fn l2_normalize_heads(buf: &mut [f32], rows: usize, n_heads: usize, hd: usize) {
    for r in 0..rows {
        for h in 0..n_heads {
            let s = &mut buf[(r * n_heads + h) * hd..(r * n_heads + h + 1) * hd];
            let sq: f32 = s.iter().map(|&v| v * v).sum();
            let inv = (sq + 1e-6f32).sqrt().recip();
            for v in s.iter_mut() {
                *v *= inv;
            }
        }
    }
}

fn st_dtype(raw: &str) -> Result<DType, LoadError> {
    match raw {
        "F32" => Ok(DType::F32),
        "BF16" => Ok(DType::BF16),
        "F16" => Ok(DType::F16),
        "I64" => Ok(DType::I64),
        other => Err(LoadError::Unsupported(format!(
            "unsupported safetensors dtype {other}"
        ))),
    }
}

fn st_shape_usize(shape: &[i64]) -> Vec<usize> {
    shape.iter().map(|&d| d as usize).collect()
}

impl TensorSource for mcf::SafetensorsModel {
    fn has_tensor(&self, name: &str) -> bool {
        self.tensors.contains_key(name)
    }

    fn read_f32_shaped(&self, name: &str, want_shape: &[usize]) -> Result<LoadedVec, LoadError> {
        let tref = self
            .tensors
            .get(name)
            .ok_or_else(|| LoadError::MissingTensor {
                name: name.to_string(),
            })?;
        let got = st_shape_usize(&tref.info.shape);
        check_shape_mismatch(name, &got, want_shape)?;
        let dtype = st_dtype(&tref.info.dtype)?;
        let bytes = tref.read_all()?;
        let count: usize = want_shape.iter().product();
        let values = decode_dense_to_f32(name, dtype, &bytes, count)?;
        Ok(LoadedVec {
            name: name.to_string(),
            dtype,
            values,
        })
    }

    fn read_i64_1d(&self, name: &str, want_len: usize) -> Result<Vec<i64>, LoadError> {
        let tref = self
            .tensors
            .get(name)
            .ok_or_else(|| LoadError::MissingTensor {
                name: name.to_string(),
            })?;
        let got = st_shape_usize(&tref.info.shape);
        check_shape_mismatch(name, &got, &[want_len])?;
        let dtype = st_dtype(&tref.info.dtype)?;
        if dtype != DType::I64 {
            return Err(LoadError::UnsupportedDtype {
                name: name.to_string(),
                dtype,
            });
        }
        let bytes = tref.read_all()?;
        let (chunks, _) = bytes.as_chunks::<8>();
        Ok(chunks.iter().map(|c| i64::from_le_bytes(*c)).collect())
    }

    fn load_mat_2d(
        &self,
        name: &str,
        want_rows: Option<usize>,
        want_cols: usize,
        opts: &LoadOptions,
    ) -> Result<Weight, LoadError> {
        let tref = self
            .tensors
            .get(name)
            .ok_or_else(|| LoadError::MissingTensor {
                name: name.to_string(),
            })?;
        let got = st_shape_usize(&tref.info.shape);
        if got.len() != 2 {
            return Err(LoadError::Shape {
                name: name.to_string(),
                message: format!("expected rank-2, got {got:?}"),
            });
        }
        if let Some(r) = want_rows
            && got[0] != r
        {
            return Err(LoadError::Shape {
                name: name.to_string(),
                message: format!("rows {}, expected {r}", got[0]),
            });
        }
        if got[1] != want_cols {
            return Err(LoadError::Shape {
                name: name.to_string(),
                message: format!("cols {}, expected {want_cols}", got[1]),
            });
        }
        let dtype = st_dtype(&tref.info.dtype)?;
        let bytes = tref.read_all()?;
        let mat = Mat::from_owned(got[0], got[1], dtype, bytes)?;
        weight_from_mat(name, mat, false, opts)
    }

    fn load_mat_3d_flat(
        &self,
        name: &str,
        want_shape: [usize; 3],
        opts: &LoadOptions,
    ) -> Result<Weight, LoadError> {
        let tref = self
            .tensors
            .get(name)
            .ok_or_else(|| LoadError::MissingTensor {
                name: name.to_string(),
            })?;
        let got = st_shape_usize(&tref.info.shape);
        check_shape_mismatch(name, &got, &want_shape)?;
        let dtype = st_dtype(&tref.info.dtype)?;
        let bytes = tref.read_all()?;
        let mat = Mat::from_owned(want_shape[0] * want_shape[1], want_shape[2], dtype, bytes)?;
        weight_from_mat(name, mat, false, opts)
    }
}

#[cfg(test)]
mod tests {
    use std::path::PathBuf;

    use mantle_model::sidecar::{SidecarConfig, parse_sidecar_config};

    use super::*;

    fn oracle_dir() -> PathBuf {
        PathBuf::from(env!("CARGO_MANIFEST_DIR"))
            .join("..")
            .join("oracle")
            .join("dspine2")
    }

    fn flatten_f32_json(val: &serde_json::Value) -> Vec<f32> {
        let mut out = Vec::new();
        fn rec(v: &serde_json::Value, out: &mut Vec<f32>) {
            match v {
                serde_json::Value::Number(n) => out.push(n.as_f64().unwrap() as f32),
                serde_json::Value::Array(arr) => {
                    for item in arr {
                        rec(item, out);
                    }
                }
                other => panic!("unexpected json value in array: {other}"),
            }
        }
        rec(val, &mut out);
        out
    }

    fn max_abs_diff(a: &[f32], b: &[f32]) -> f32 {
        assert_eq!(
            a.len(),
            b.len(),
            "slice length mismatch {} vs {}",
            a.len(),
            b.len()
        );
        a.iter()
            .zip(b)
            .map(|(&x, &y)| (x - y).abs())
            .fold(0.0f32, f32::max)
    }

    #[test]
    fn cpu_dspine2_matches_oracle_fixture_activations_and_tokens() {
        let dir = oracle_dir();
        let cfg_bytes = std::fs::read(dir.join("tiny-model/config.json")).expect("read config");
        let SidecarConfig::DSpine2(cfg) = parse_sidecar_config(&cfg_bytes)
            .expect("parse config")
            .expect("dspine2 arch")
        else {
            panic!("expected DSpine2Config");
        };
        let model_st = mcf::SafetensorsModel::open(dir.join("tiny-model/model.safetensors"))
            .expect("open tiny-model safetensors");
        let opts = LoadOptions::default();
        let weights =
            load_dspine2_weights_from(&model_st, &cfg, &opts).expect("load tiny-model weights");
        let cpu = CpuDSpine2::new(cfg.clone(), weights).expect("build CpuDSpine2");

        let ti_st = mcf::SafetensorsModel::open(dir.join("target_inputs.safetensors"))
            .expect("open target_inputs");
        let hidden = cfg.hidden_size as usize;
        let vocab = cfg.vocab_size as usize;
        let target_embed = ti_st
            .load_mat_2d("target_embed", Some(vocab), hidden, &opts)
            .expect("target_embed");
        let target_lm_head = ti_st
            .load_mat_2d("target_lm_head", Some(vocab), hidden, &opts)
            .expect("target_lm_head");
        let h_prev = ti_st.read_f32_shaped("h_prev", &[hidden]).expect("h_prev");
        let aux_prev = ti_st
            .read_f32_shaped("aux_prev", &[cfg.target_layer_ids.len(), hidden])
            .expect("aux_prev");
        let qsa_k_1 = ti_st
            .read_f32_shaped("qsa_k_1", &[10, 1, 64])
            .expect("qsa_k_1");
        let qsa_v_1 = ti_st
            .read_f32_shaped("qsa_v_1", &[10, 1, 64])
            .expect("qsa_v_1");
        let qsa_sel_1 = ti_st
            .read_i64_1d("qsa_selected_1", 6)
            .expect("qsa_selected_1");
        let qsa_k_2 = ti_st
            .read_f32_shaped("qsa_k_2", &[10, 1, 64])
            .expect("qsa_k_2");
        let qsa_v_2 = ti_st
            .read_f32_shaped("qsa_v_2", &[10, 1, 64])
            .expect("qsa_v_2");
        let qsa_sel_2 = ti_st
            .read_i64_1d("qsa_selected_2", 6)
            .expect("qsa_selected_2");
        let gdn_state_2 = ti_st
            .read_f32_shaped("gdn_state_2", &[2, 128, 128])
            .expect("gdn_state_2");
        let gdn_bnd_x_2 = ti_st
            .read_f32_shaped("gdn_bnd_x_2", &[3, hidden])
            .expect("gdn_bnd_x_2");
        let gdn_bnd_valid_raw = ti_st
            .read_i64_1d("gdn_bnd_valid_2", 3)
            .expect("gdn_bnd_valid_2");
        let bnd_valid_2 = [
            gdn_bnd_valid_raw[0] != 0,
            gdn_bnd_valid_raw[1] != 0,
            gdn_bnd_valid_raw[2] != 0,
        ];

        let expected: serde_json::Value = serde_json::from_slice(
            &std::fs::read(dir.join("expected.json")).expect("read expected.json"),
        )
        .expect("parse expected.json");
        let anchor = expected["config"]["anchor_token"].as_i64().unwrap() as i32;
        let prefix_len = expected["config"]["prefix_len"].as_u64().unwrap() as usize;

        let inputs = CpuDSpine2Inputs {
            target_embed: &target_embed,
            target_lm_head: &target_lm_head,
            h_prev: &h_prev.values,
            aux_prev: &aux_prev.values,
            qsa_k_caches: &[(1, &qsa_k_1.values), (2, &qsa_k_2.values)],
            qsa_v_caches: &[(1, &qsa_v_1.values), (2, &qsa_v_2.values)],
            qsa_selected: &[(1, &qsa_sel_1), (2, &qsa_sel_2)],
            gdn_states: &[(2, &gdn_state_2.values)],
            gdn_bnd_x: &[(2, &gdn_bnd_x_2.values)],
            gdn_bnd_valid: &[(2, bnd_valid_2)],
            prefix_len,
            valid: true,
            embedding_multiplier: 1.0,
            mu_p_scale: 1.0,
            lm_head_multiplier: 1.0,
            final_logit_softcap: 0.0,
        };

        let trace = cpu.draft_step(&inputs, anchor).expect("draft_step");

        let tol = 2e-4f32;
        assert!(
            max_abs_diff(
                &trace.h_fused,
                &flatten_f32_json(&expected["h_fused"]["values"])
            ) < tol,
            "h_fused mismatch"
        );
        assert!(
            max_abs_diff(
                &trace.slot_init_h,
                &flatten_f32_json(&expected["slot_init_h"]["values"]),
            ) < tol,
            "slot_init_h mismatch"
        );
        for (l, layer_out) in trace.layers.iter().enumerate().take(3) {
            let key = format!("layer{l}");
            let want = flatten_f32_json(&expected[&key]["values"]);
            let diff = max_abs_diff(layer_out, &want);
            assert!(diff < tol, "{key} diff={diff}");
        }
        let (_, _, ro_out) = trace.gdn_readonly.as_ref().expect("gdn_readonly");
        assert!(
            max_abs_diff(
                ro_out,
                &flatten_f32_json(&expected["gdn_readonly"]["values"])
            ) < tol,
            "gdn_readonly mismatch"
        );
        let (_, _, wy_out) = trace.gdn_inblock_wy.first().expect("gdn_inblock_wy");
        assert!(
            max_abs_diff(
                wy_out,
                &flatten_f32_json(&expected["gdn_inblock_wy"]["values"])
            ) < tol,
            "gdn_inblock_wy mismatch"
        );
        for (hop, layer_idx, _, post_h) in &trace.bridge_out {
            let key = format!("hop{hop}_layer{layer_idx}");
            let want = flatten_f32_json(&expected["bridge_out"][&key]["values"]);
            let diff = max_abs_diff(post_h, &want);
            assert!(diff < tol, "bridge_out {key} diff={diff}");
        }
        assert!(
            max_abs_diff(
                &trace.h_raw,
                &flatten_f32_json(&expected["h_raw"]["values"])
            ) < tol,
            "h_raw mismatch"
        );

        let want_p2 = flatten_f32_json(&expected["pass2_scores"]["scores"]);
        let got_p2: Vec<f32> = trace.pass2_scores.iter().flatten().copied().collect();
        let p2_diff = max_abs_diff(&got_p2, &want_p2);
        assert!(p2_diff < tol, "pass2_scores diff={p2_diff}");

        let want_tokens: Vec<i32> = expected["proposed_tokens"]
            .as_array()
            .unwrap()
            .iter()
            .map(|v| v.as_i64().unwrap() as i32)
            .collect();
        assert_eq!(want_tokens, vec![82, 156, 50, 6, 5, 2, 204]);
        assert_eq!(trace.proposed_tokens, want_tokens);
    }
}
