//! The traffic and arithmetic of each timed operation, for the profile table.
//!
//! Every figure comes from the shapes the call was made with and the buffers
//! the weights occupy, so a new model or weight format needs no table here.
//! Each cost is a lower bound: what the operation has to read and write once.

use crate::profile::{Compute, Cost};

use super::{DeviceAttention, DeviceKv, Resident, ResidentLayout};

/// Bytes of an f32 activation of `elements` values.
fn f32_bytes(elements: usize) -> usize {
    elements * 4
}

impl Resident {
    /// Bytes the matrix occupies on the device, scales included.
    pub(super) fn resident_bytes(&self) -> usize {
        self.buffers.primary.byte_len()
            + self.buffers.scales.as_ref().map_or(0, |b| b.byte_len())
            + self.buffers.sub_scales.as_ref().map_or(0, |b| b.byte_len())
    }

    fn is_quantized(&self) -> bool {
        !matches!(
            self.layout,
            ResidentLayout::DenseBf16 | ResidentLayout::DenseF32
        )
    }
}

/// `n` rows through `weight`. A quantised matrix reads its activations as int8
/// codes plus one f32 scale per 32 values, which a separate quantise step wrote
/// (and is costed on its own); a dense one reads f32.
pub(super) fn project(weight: &Resident, n: usize, compute: Compute) -> Cost {
    let input = if weight.is_quantized() {
        n * weight.cols + f32_bytes(n * weight.cols.div_ceil(32))
    } else {
        f32_bytes(n * weight.cols)
    };
    Cost::work(
        weight.resident_bytes() + input + f32_bytes(n * weight.rows),
        2 * n * weight.rows * weight.cols,
        compute,
    )
}

/// The compute unit of a batched projection: the int8 tensor cores for a
/// quantised matrix of at least `mma_rows` rows when the device has them, the
/// f16 tensor cores for a dense bf16 one, else the f32 cores.
pub(super) fn gemm_unit(weight: &Resident, n: usize, mma_rows: usize, mma: bool) -> Compute {
    match weight.layout {
        ResidentLayout::DenseBf16 => Compute::TensorF16,
        ResidentLayout::DenseF32 => Compute::Fp32,
        _ if mma && n >= mma_rows => Compute::TensorI8,
        _ => Compute::Fp32,
    }
}

/// A one-row matvec: `__dp4a` over int8 codes when quantised.
pub(super) fn matvec(weight: &Resident) -> Cost {
    let unit = if weight.is_quantized() {
        Compute::Dp4a
    } else {
        Compute::Fp32
    };
    project(weight, 1, unit)
}

/// Two-stage 2-bit LM head screening: reads the 2.5-bit/weight proxy once plus
/// the quantized activation and writes the per-tile candidate scratch.
pub(super) fn lm_head_screen(screen: &crate::LmHeadScreen) -> Cost {
    let act = screen.cols() + f32_bytes(screen.cols().div_ceil(32));
    let scratch = crate::lm_head_screen_scratch_bytes(screen.rows());
    Cost::work(
        screen.weight_bytes() + act + scratch * 2,
        2 * screen.rows() * screen.cols(),
        Compute::Dp4a,
    )
}

/// `rows` vectors of `width` normalised and scaled by a `width` weight.
pub(super) fn rmsnorm(rows: usize, width: usize) -> Cost {
    Cost::traffic(f32_bytes(2 * rows * width + width))
}

/// A norm of `elements` values that also leaves int8 blocks of `quant` columns.
pub(super) fn norm(elements: usize, quant: Option<usize>) -> Cost {
    let norm = rmsnorm(1, elements);
    match quant {
        Some(cols) => norm.plus(Cost::quantize_activations(1, cols)),
        None => norm,
    }
}

/// The residual add and the norm after it over `rows` vectors of `width` in
/// one launch, plus the activation quantise when `quant` is set.
pub(super) fn residual_norm_rows(
    rows: usize,
    width: usize,
    post_norm: bool,
    quant: Option<usize>,
) -> Cost {
    let base = residual(rows * width, post_norm).plus(rmsnorm(rows, width));
    match quant {
        Some(cols) => base.plus(Cost::quantize_activations(rows, cols)),
        None => base,
    }
}

/// The residual add and the norm after it in one launch, plus the activation
/// quantise when `quant` is set. The norm reads the vector the add just wrote,
/// so the fused launch moves less than the two costs summed.
pub(super) fn residual_norm(elements: usize, post_norm: bool, quant: Option<usize>) -> Cost {
    residual_norm_rows(1, elements, post_norm, quant)
}

/// A residual add over `elements` values, preceded by the layer's post-norm
/// when it has one.
pub(super) fn residual(elements: usize, post_norm: bool) -> Cost {
    let add = elementwise(elements, 3);
    if post_norm {
        add.plus(rmsnorm(1, elements))
    } else {
        add
    }
}

/// An elementwise pass over `elements` values that touches `streams` f32
/// arrays, each read or written once.
pub(super) fn elementwise(elements: usize, streams: usize) -> Cost {
    Cost::traffic(f32_bytes(streams * elements))
}

/// `rows` vectors of `width` values read and written once.
pub(super) fn read_write(rows: usize, width: usize) -> Cost {
    elementwise(rows * width, 2)
}

/// Bias, per-head norm and RoPE over `n` rows of Q and K: each stage that the
/// layer has reads and writes the rows once.
pub(super) fn qk_prep(attention: &DeviceAttention, n: usize, n_head: usize) -> Cost {
    let has_bias = attention.q_bias.is_some() || attention.k_bias.is_some();
    let stages =
        1 + usize::from(attention.apply_rope && attention.rope_half > 0) + usize::from(has_bias);
    let width = (n_head + attention.kv_heads) * attention.head_dim;
    Cost::traffic(f32_bytes(2 * stages * n * width))
}

/// Attention of `n` new rows starting at `start_pos` over `cache`.
///
/// Each row attends to the positions up to itself, clamped to the layer's
/// window. Traffic is each distinct cached position read once plus Q in and the
/// output out; arithmetic is a dot and an accumulate over the head dimension
/// per head and position.
pub(super) fn attention(
    attention: &DeviceAttention,
    cache: &DeviceKv,
    n_head: usize,
    n: usize,
    start_pos: usize,
    compute: Compute,
) -> Cost {
    let window = if attention.window > 0 {
        attention.window
    } else {
        usize::MAX
    };
    let mut positions = 0usize;
    for row in 0..n {
        positions += (start_pos + row + 1).min(window);
    }
    let distinct = if attention.window > 0 {
        (start_pos + n).min(n + attention.window - 1)
    } else {
        start_pos + n
    };
    let per_position = cache.byte_len() / cache.cache_len.max(1);
    let q_dim = n_head * attention.head_dim;
    Cost::work(
        distinct * per_position + f32_bytes(2 * n * q_dim),
        4 * n_head * attention.head_dim * positions,
        compute,
    )
}

/// One embedding row gathered from a resident table and written as f32.
pub(super) fn embed_gather(table: &Resident) -> Cost {
    let blocks = table.cols.div_ceil(32);
    let row = match table.layout {
        ResidentLayout::DenseBf16 => 2 * table.cols,
        ResidentLayout::DenseF32 => 4 * table.cols,
        // Codes plus one scale per block; k4 reads 4-bit codes plus its scales.
        ResidentLayout::CachedInt8 { .. } => table.cols + 4 * blocks,
        ResidentLayout::RawK6 { .. } => blocks * 24 + blocks,
        _ => table.cols / 2 + 2 * blocks,
    };
    Cost::traffic(row + f32_bytes(table.cols))
}

/// One decode stream-mixer read (grouped norm, optional write-back, down/up
/// projections, and optional inject projection).
pub(super) fn stream_mix(
    mixer: &super::streams::DeviceStreamMixer,
    hidden: usize,
    write_back: bool,
) -> Cost {
    let width = mixer.streams * hidden;
    let norm = rmsnorm(1, width).plus(if write_back {
        Cost::traffic(f32_bytes(width + hidden))
    } else {
        Cost::traffic(0)
    });
    let base = norm.plus(matvec(&mixer.down)).plus(matvec(&mixer.up));
    match &mixer.inject {
        Some(inj) => base.plus(matvec(inj)),
        None => base,
    }
}
