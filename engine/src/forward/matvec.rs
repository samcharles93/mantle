//! Weight matvec dispatch, quantized activation preparation and embedding lookup.

use super::{ForwardError, native_expert_matvec, shape_error, unsupported};

use mantle_kernels::gemm::layout::{
    Family, QuantLayout, grouped_regions, is_packed4_dtype, quant_layout,
};
use mantle_kernels::gemm::quant::{
    Packed4x8Ref, QuantCacheRef, QuantMat, dequantize_row, matvec_packed4, matvec_packed4_group,
};
use mantle_kernels::gemm::quant_act::{QuantOutputs, quantize_activation_blocks};
use mantle_kernels::quant::{
    Aq4Weights, BLOCK, DecodedWeights, K6Weights, Nq4Weights, Q8Weights, QuantVec, TcWeights,
    TqWeights, WScales, rht64_forward_into,
};
use mantle_kernels::{bf16, cpu, parallel};
use mcf::DType;

use crate::model::Mat;
use crate::profile::{self, Phase};
use crate::runtime::{StackedMat, Weight};

/// Matvec activation scratch for the multimodal towers, sized once per encode
/// call rather than once per matvec.
///
/// The buffers only hold anything for a quantized weight; a dense one ignores
/// them. Both are sized from the widest activation the caller feeds a matvec.
pub(crate) struct MatvecScratch {
    pub(crate) q16: Vec<i16>,
    pub(crate) scales: Vec<f32>,
}

impl MatvecScratch {
    pub(crate) fn new(columns: usize) -> Self {
        Self {
            q16: vec![0i16; columns],
            scales: vec![0.0f32; columns / 32 + 1],
        }
    }
}

pub(crate) fn matvec(
    dst: &mut [f32],
    weight: &Weight,
    x: &[f32],
    quant_q16: &mut [i16],
    quant_scales: &mut [f32],
) -> Result<(), ForwardError> {
    let rows = weight.rows();
    let cols = weight.cols();
    if dst.len() < rows {
        return Err(shape_error(
            weight.name(),
            format!("destination {} shorter than {rows} rows", dst.len()),
        ));
    }
    if x.len() < cols {
        return Err(shape_error(
            weight.name(),
            format!("activation {} shorter than {cols} columns", x.len()),
        ));
    }
    let dst = &mut dst[..rows];
    let name = weight.name();
    profile::mark(Phase::Matvec);
    // A probe scores a candidate quantisation on the rows this matvec actually
    // consumes. With no session open this is one relaxed load.
    crate::taps::record(name, &x[..cols]);

    match weight {
        Weight::Dense { mat, .. } | Weight::DensePacked { mat, .. } => {
            dense_matvec(dst, mat, x, name)
        }
        Weight::Quant { cache, .. } => {
            let bpr = cache.blocks_per_row;
            if !cpu::features().avx2 {
                return Err(unsupported(name, "quantized matvec needs AVX2"));
            }
            let qx = prepare_quant_vec(name, cols, bpr, x, quant_q16, quant_scales)?;
            parallel::quant_matvec(dst, &cache.q, WScales::F32(&cache.scales), bpr, &qx, cols);
            Ok(())
        }
        Weight::QuantRaw { mat, .. } if !is_packed4_dtype(mat.dtype) => {
            // Raw in-place decode supports `q8`, `k6`, `nq4`, `tq` and `tc`
            // directly from the mapping with no resident int8 copy.
            let layout = raw_layout(name, mat)?;
            let bpr = layout.blocks_per_row;
            if layout.family == Family::Q && layout.bits == 8 {
                let qx = prepare_quant_vec(name, cols, bpr, x, quant_q16, quant_scales)?;
                let (data, scales) = raw_q8_slices(name, mat.raw(), &layout)?;
                parallel::quant_matvec(dst, data, WScales::F16(scales), bpr, &qx, cols);
                Ok(())
            } else if decodes_in_matvec(mat.dtype) {
                let decoded = raw_decoded_weights(name, mat)?;
                let qx = prepare_decoded_quant_vec(
                    name,
                    cols,
                    bpr,
                    x,
                    &decoded,
                    quant_q16,
                    quant_scales,
                )?;
                parallel::quant_matvec_decoded(dst, &decoded, bpr, &qx, cols);
                Ok(())
            } else {
                Err(unsupported(
                    name,
                    format!("on-disk decode for {} is not ported", mat.dtype),
                ))
            }
        }
        Weight::Packed4 { mat, .. } | Weight::QuantRaw { mat, .. }
            if is_packed4_dtype(mat.dtype) =>
        {
            matvec_packed4(dst, &quant_mat(weight), x).map_err(|message| shape_error(name, message))
        }
        Weight::Packed4 { .. } | Weight::QuantRaw { .. } => Err(unsupported(
            name,
            "uncached quantized matvec is not ported for this dtype",
        )),
    }
}

fn bpr_covers(bpr: usize, cols: usize) -> bool {
    bpr != 0 && bpr.checked_mul(BLOCK) == Some(cols)
}

pub(super) fn prepare_quant_vec<'a>(
    name: &str,
    cols: usize,
    bpr: usize,
    x: &[f32],
    quant_q16: &'a mut [i16],
    quant_scales: &'a mut [f32],
) -> Result<QuantVec<'a>, ForwardError> {
    if !bpr_covers(bpr, cols) {
        return Err(shape_error(
            name,
            format!("{bpr} blocks per row do not cover {cols} columns"),
        ));
    }
    let n16 = bpr * BLOCK;
    if quant_q16.len() < n16 || quant_scales.len() < bpr {
        return Err(shape_error(name, "activation quant scratch too small"));
    }
    let q16 = &mut quant_q16[..n16];
    let scales = &mut quant_scales[..bpr];
    quantize_activation_blocks(
        x,
        bpr,
        scales,
        QuantOutputs {
            q16: Some(q16),
            ..Default::default()
        },
    );
    Ok(QuantVec { q16, scales })
}

thread_local! {
    static TC_RHT_SCRATCH: std::cell::RefCell<Vec<f32>> = const { std::cell::RefCell::new(Vec::new()) };
}

/// Applies the forward block-64 RHT (`H_64 * D`) into thread-local scratch and
/// quantises the transformed activation blocks for `tc*` matvecs.
pub(super) fn prepare_quant_vec_rht64<'a>(
    name: &str,
    cols: usize,
    bpr: usize,
    x: &[f32],
    quant_q16: &'a mut [i16],
    quant_scales: &'a mut [f32],
) -> Result<QuantVec<'a>, ForwardError> {
    TC_RHT_SCRATCH.with(|cell| {
        let mut buf = cell.borrow_mut();
        if buf.len() < cols {
            buf.resize(cols, 0.0);
        }
        rht64_forward_into(&mut buf[..cols], x, cols);
        prepare_quant_vec(name, cols, bpr, &buf[..cols], quant_q16, quant_scales)
    })
}

/// Quantises the activation for decoded-in-matvec weights, applying the
/// block-64 RHT first when the family stores block-64 RHT coordinates.
fn prepare_decoded_quant_vec<'a>(
    name: &str,
    cols: usize,
    bpr: usize,
    x: &[f32],
    decoded: &DecodedWeights<'_>,
    quant_q16: &'a mut [i16],
    quant_scales: &'a mut [f32],
) -> Result<QuantVec<'a>, ForwardError> {
    if decoded.wants_rht64() {
        prepare_quant_vec_rht64(name, cols, bpr, x, quant_q16, quant_scales)
    } else {
        prepare_quant_vec(name, cols, bpr, x, quant_q16, quant_scales)
    }
}

/// Dtypes whose matvec decodes the packed payload on the fly.
pub(super) fn decodes_in_matvec(dtype: DType) -> bool {
    dtype == DType::K6 || dtype.is_nq() || dtype.is_tq() || dtype.is_tc() || dtype.is_aq()
}

/// Dtypes whose stacked expert matvec decodes from the mapped payload on the fly.
pub(super) fn decodes_in_stacked_matvec(dtype: DType) -> bool {
    dtype == DType::Q8 || decodes_in_matvec(dtype)
}

fn raw_layout(name: &str, mat: &Mat) -> Result<QuantLayout, ForwardError> {
    quant_layout(mat.rows, mat.cols, mat.dtype, mat.raw().len())
        .map_err(|message| shape_error(name, message))
}

/// A bounds-checked `start..start + len` region of a raw quant payload.
fn checked_region<'a>(
    raw: &'a [u8],
    name: &str,
    start: usize,
    len: usize,
    label: &str,
) -> Result<&'a [u8], ForwardError> {
    let out_of_range = || shape_error(name, format!("{label} out of range"));
    let end = start.checked_add(len).ok_or_else(out_of_range)?;
    raw.get(start..end).ok_or_else(out_of_range)
}

fn raw_q8_decoded<'a>(
    name: &str,
    mat: &'a Mat,
    layout: &QuantLayout,
) -> Result<DecodedWeights<'a>, ForwardError> {
    let (q, scales) = raw_q8_slices(name, mat.raw(), layout)?;
    Ok(DecodedWeights::Q8(Q8Weights { q, scales }))
}

fn raw_aq4_decoded<'a>(
    name: &str,
    mat: &'a Mat,
    layout: &QuantLayout,
) -> Result<DecodedWeights<'a>, ForwardError> {
    let raw = mat.raw();
    let form = mcf::aq_params(mat.dtype)
        .map(|(form, _)| form)
        .ok_or_else(|| shape_error(name, format!("unsupported aq4 dtype {}", mat.dtype)))?;
    let scale_bytes = mat
        .rows
        .checked_mul(layout.groups_per_row)
        .and_then(|n| n.checked_mul(2))
        .ok_or_else(|| shape_error(name, "aq4 scale size overflow"))?;
    let data_bytes_per_row = layout.blocks_per_row * mcf::AQ4_BLOCK_BYTES;
    let data_bytes = mat
        .rows
        .checked_mul(data_bytes_per_row)
        .ok_or_else(|| shape_error(name, "aq4 data size overflow"))?;
    let scales = checked_region(raw, name, layout.scale_off, scale_bytes, "aq4 scales")?;
    let bias = checked_region(raw, name, layout.bias_off, scale_bytes, "aq4 bias")?;
    let data = checked_region(raw, name, layout.data_off, data_bytes, "aq4 data")?;
    Ok(DecodedWeights::Aq4(Aq4Weights {
        data,
        scales,
        bias,
        form,
        group: layout.group,
        groups_per_row: layout.groups_per_row,
    }))
}

fn raw_grouped_decoded<'a>(
    name: &str,
    mat: &'a Mat,
    layout: &QuantLayout,
) -> Result<DecodedWeights<'a>, ForwardError> {
    let raw = mat.raw();
    let supers_per_row = layout.blocks_per_row.div_ceil(8);
    let blocks64_per_row = layout.blocks_per_row.div_ceil(2);
    let data_bytes_per_row = match layout.family {
        Family::N => layout.blocks_per_row * 16,
        Family::T => supers_per_row * mcf::TQ_SUPER_BYTES,
        Family::C => blocks64_per_row * mcf::tc_block_bytes(layout.bits as u32),
        _ => unreachable!(),
    };
    let regions = grouped_regions(raw, layout, mat.rows, data_bytes_per_row)
        .ok_or_else(|| shape_error(name, format!("{} regions out of range", mat.dtype)))?;
    let (data, scales, groups_per_row, blocks_per_group) = (
        regions.data,
        regions.scales,
        regions.groups_per_row,
        regions.blocks_per_group,
    );
    Ok(match layout.family {
        Family::N => DecodedWeights::Nq4(Nq4Weights {
            data,
            scales,
            groups_per_row,
            blocks_per_group,
        }),
        Family::T => DecodedWeights::Tq(TqWeights {
            data,
            scales,
            groups_per_row,
            blocks_per_group,
            supers_per_row,
        }),
        Family::C => DecodedWeights::Tc(TcWeights {
            data,
            scales,
            bits: layout.bits as u32,
            blocks64_per_row,
            groups_per_row,
            blocks_per_group,
        }),
        _ => unreachable!(),
    })
}

fn raw_k6_decoded<'a>(
    name: &str,
    mat: &'a Mat,
    layout: &QuantLayout,
) -> Result<DecodedWeights<'a>, ForwardError> {
    let raw = mat.raw();
    let data = checked_region(
        raw,
        name,
        layout.data_off,
        layout.data_bytes,
        "k6 packed data",
    )?;
    let super_scales = checked_region(
        raw,
        name,
        layout.scale_off,
        layout.scale_count * 2,
        "k6 super scales",
    )?;
    let super_scales = bytes_as_u16(super_scales)
        .ok_or_else(|| shape_error(name, "k6 super scales out of range"))?;
    let sub_scales = checked_region(
        raw,
        name,
        layout.sub_scale_off,
        layout.sub_scale_count,
        "k6 sub scales",
    )?;
    Ok(DecodedWeights::K6(K6Weights {
        data,
        super_scales,
        sub_scales,
        super_blocks_per_row: layout.blocks_per_row.div_ceil(8),
    }))
}

/// The packed `q8`, `k6`, `nq4`, `tq`, `tc` or `aq4` payload of `mat`, viewed in place.
pub(super) fn raw_decoded_weights<'a>(
    name: &str,
    mat: &'a Mat,
) -> Result<DecodedWeights<'a>, ForwardError> {
    let layout = raw_layout(name, mat)?;
    if layout.family == Family::Q && layout.bits == 8 {
        return raw_q8_decoded(name, mat, &layout);
    }
    if layout.family == Family::A {
        return raw_aq4_decoded(name, mat, &layout);
    }
    if matches!(layout.family, Family::N | Family::T | Family::C) {
        return raw_grouped_decoded(name, mat, &layout);
    }
    if layout.family != Family::K || layout.bits != 6 {
        return Err(unsupported(
            name,
            format!("expected k6, nq4, tq or tc, got {}", mat.dtype),
        ));
    }
    raw_k6_decoded(name, mat, &layout)
}

/// One matvec through the shared kernel, with the scratch the towers size once
/// per encode call.
pub(crate) fn linear(
    dst: &mut [f32],
    weight: &Weight,
    x: &[f32],
    scratch: &mut MatvecScratch,
) -> Result<(), ForwardError> {
    matvec(dst, weight, x, &mut scratch.q16, &mut scratch.scales)
}

pub(super) fn raw_q8_slices<'a>(
    name: &str,
    raw: &'a [u8],
    layout: &QuantLayout,
) -> Result<(&'a [i8], &'a [u16]), ForwardError> {
    if !cpu::features().avx2 {
        return Err(unsupported(name, "quantized matvec needs AVX2"));
    }
    let data = checked_region(
        raw,
        name,
        layout.data_off,
        layout.data_bytes,
        "int8 block data",
    )?;
    let data =
        bytes_as_i8(data).ok_or_else(|| shape_error(name, "int8 block data out of range"))?;
    let scales = checked_region(
        raw,
        name,
        layout.scale_off,
        layout.scale_count * 2,
        "block scales",
    )?;
    let scales =
        bytes_as_u16(scales).ok_or_else(|| shape_error(name, "block scales out of range"))?;
    Ok((data, scales))
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum GroupBackend {
    Packed4,
    RawDecoded,
    RawDecodedTc,
    RawQ8,
    QuantCached,
    DenseBf16,
}

pub(super) fn weight_group_backend(weight: &Weight) -> Option<GroupBackend> {
    match weight {
        Weight::Packed4 { mat, .. } | Weight::QuantRaw { mat, .. }
            if is_packed4_dtype(mat.dtype) =>
        {
            Some(GroupBackend::Packed4)
        }
        Weight::QuantRaw { mat, .. } if mat.dtype.is_tc() => Some(GroupBackend::RawDecodedTc),
        Weight::QuantRaw { mat, .. } if decodes_in_matvec(mat.dtype) => {
            Some(GroupBackend::RawDecoded)
        }
        Weight::QuantRaw { mat, .. } if mat.dtype == DType::Q8 => Some(GroupBackend::RawQ8),
        Weight::Quant { .. } => Some(GroupBackend::QuantCached),
        Weight::Dense { mat, .. } | Weight::DensePacked { mat, .. } if mat.dtype == DType::BF16 => {
            Some(GroupBackend::DenseBf16)
        }
        _ => None,
    }
}

pub(super) fn weights_share_group_backend(weights: &[&Weight]) -> Option<GroupBackend> {
    let first = weight_group_backend(*weights.first()?)?;
    weights
        .iter()
        .skip(1)
        .all(|w| weight_group_backend(w) == Some(first))
        .then_some(first)
}

/// Moves the destination slices out once a backend arm has validated the
/// group and is about to dispatch it.
fn take_dst<'a, const N: usize>(dst: &mut Option<[&'a mut [f32]; N]>) -> [&'a mut [f32]; N] {
    dst.take().expect("taken once")
}

fn matvec_group_packed4<const N: usize>(
    dst: &mut Option<[&mut [f32]; N]>,
    weight: &[&Weight],
    x: &[f32],
) -> Result<(), ForwardError> {
    // Packed 4-bit path: the kernel owns the activation tables and the row
    // split, so the whole group goes in one call.
    let mats: [QuantMat<'_>; N] = std::array::from_fn(|i| quant_mat(weight[i]));
    let refs: [&QuantMat<'_>; N] = std::array::from_fn(|i| &mats[i]);
    crate::taps::record_group(weight, x);
    let slices = take_dst(dst);
    matvec_packed4_group(slices, refs, x).map_err(|message| shape_error(weight[0].name(), message))
}

fn matvec_group_raw_decoded<const N: usize>(
    dst: &mut Option<[&mut [f32]; N]>,
    weight: &[&Weight],
    x: &[f32],
    quant_q16: &mut [i16],
    quant_scales: &mut [f32],
) -> Result<bool, ForwardError> {
    // Raw `k6`/`nq4`/`tq`/`tc` path: quantise the activation once (in the
    // RHT-64 basis when the whole group is `tc*`) and decode the packed
    // payloads from the mapping.
    let cols = weight[0].cols();
    let bpr = cols / BLOCK;
    if !bpr_covers(bpr, cols) || !weight.iter().all(|w| w.cols() == cols) {
        return Ok(false);
    }
    let mut decoded = Vec::with_capacity(N);
    for w in weight {
        decoded.push(raw_decoded_weights(w.name(), w.mat())?);
    }
    let decoded: [DecodedWeights<'_>; N] = decoded.try_into().expect("N elements");
    let qx = prepare_decoded_quant_vec(
        weight[0].name(),
        cols,
        bpr,
        x,
        &decoded[0],
        quant_q16,
        quant_scales,
    )?;
    crate::taps::record_group(weight, x);
    let slices = take_dst(dst);
    parallel::quant_matvec_decoded_group(slices, decoded, bpr, &qx, cols);
    Ok(true)
}

fn matvec_group_raw_q8<const N: usize>(
    dst: &mut Option<[&mut [f32]; N]>,
    weight: &[&Weight],
    x: &[f32],
    quant_q16: &mut [i16],
    quant_scales: &mut [f32],
) -> Result<bool, ForwardError> {
    // Zero-copy on-disk `q8`: quantise the activation once, then one split.
    let cols = weight[0].cols();
    let bpr = cols / BLOCK;
    if x.len() < cols
        || !bpr_covers(bpr, cols)
        || !weight.iter().all(|w| w.cols() == cols)
        || !dst
            .as_ref()
            .is_some_and(|s| s.iter().zip(weight).all(|(d, w)| d.len() == w.rows()))
    {
        return Ok(false);
    }
    let mut qs = Vec::with_capacity(N);
    let mut ws = Vec::with_capacity(N);
    for w in weight {
        let mat = w.mat();
        let layout = raw_layout(w.name(), mat)?;
        if layout.blocks_per_row != bpr {
            return Err(shape_error(
                w.name(),
                format!("{} blocks per row != group {bpr}", layout.blocks_per_row),
            ));
        }
        let (data, scales) = raw_q8_slices(w.name(), mat.raw(), &layout)?;
        qs.push(data);
        ws.push(WScales::F16(scales));
    }
    let q: [&[i8]; N] = qs.try_into().expect("N elements");
    let scales: [WScales<'_>; N] = ws.try_into().expect("N elements");
    let qx = prepare_quant_vec(weight[0].name(), cols, bpr, x, quant_q16, quant_scales)?;
    crate::taps::record_group(weight, x);
    let slices = take_dst(dst);
    parallel::quant_matvec_group(slices, q, scales, bpr, &qx, cols);
    Ok(true)
}

fn matvec_group_quant_cached<const N: usize>(
    dst: &mut Option<[&mut [f32]; N]>,
    weight: &[&Weight],
    x: &[f32],
    quant_q16: &mut [i16],
    quant_scales: &mut [f32],
) -> Result<bool, ForwardError> {
    // Load-time int8 cache path: quantise the activation once, then one split.
    let caches: [&_; N] = std::array::from_fn(|i| match &weight[i] {
        Weight::Quant { cache, .. } => cache,
        _ => unreachable!("filtered above"),
    });
    let bpr = caches[0].blocks_per_row;
    let cols = weight[0].cols();
    if !bpr_covers(bpr, cols) || !caches.iter().all(|c| c.blocks_per_row == bpr) {
        return Ok(false);
    }
    let qx = prepare_quant_vec(weight[0].name(), cols, bpr, x, quant_q16, quant_scales)?;
    let q: [&[i8]; N] = std::array::from_fn(|i| caches[i].q.as_slice());
    let scales: [WScales<'_>; N] =
        std::array::from_fn(|i| WScales::F32(caches[i].scales.as_slice()));
    crate::taps::record_group(weight, x);
    let slices = take_dst(dst);
    parallel::quant_matvec_group(slices, q, scales, bpr, &qx, cols);
    Ok(true)
}

fn matvec_group_dense_bf16<const N: usize>(
    dst: &mut Option<[&mut [f32]; N]>,
    weight: &[&Weight],
    x: &[f32],
) -> Result<bool, ForwardError> {
    // Dense BF16: only the row split is shared, so fuse the handoff.
    let mats: [&Mat; N] = std::array::from_fn(|i| weight[i].mat());
    let stride = mats[0].stride;
    let cols = mats[0].cols;
    let uniform = mats.iter().all(|m| m.stride == stride && m.cols == cols);
    if !uniform {
        return Ok(false);
    }
    let each: [Option<&[u16]>; N] = std::array::from_fn(|i| bytes_as_u16(mats[i].raw()));
    let words = each
        .into_iter()
        .collect::<Option<Vec<_>>>()
        .and_then(|v| <[&[u16]; N]>::try_from(v).ok());
    let Some(words) = words else {
        return Ok(false);
    };
    crate::taps::record_group(weight, x);
    let slices = take_dst(dst);
    parallel::bf16_matvec_group(slices, words, stride, cols, x);
    Ok(true)
}

pub(super) fn matvec_group<const N: usize>(
    dst: [&mut [f32]; N],
    weight: [&Weight; N],
    x: &[f32],
    quant_q16: &mut [i16],
    quant_scales: &mut [f32],
) -> Result<(), ForwardError> {
    if N >= 2 {
        profile::mark(Phase::MatvecGroup);
    }
    let mut dst = Some(dst);

    if N >= 2 {
        let handled = match weights_share_group_backend(&weight) {
            Some(GroupBackend::Packed4) => {
                matvec_group_packed4(&mut dst, &weight, x)?;
                true
            }
            Some(GroupBackend::RawDecoded) | Some(GroupBackend::RawDecodedTc) => {
                matvec_group_raw_decoded(&mut dst, &weight, x, quant_q16, quant_scales)?
            }
            Some(GroupBackend::RawQ8) => {
                matvec_group_raw_q8(&mut dst, &weight, x, quant_q16, quant_scales)?
            }
            Some(GroupBackend::QuantCached) => {
                matvec_group_quant_cached(&mut dst, &weight, x, quant_q16, quant_scales)?
            }
            Some(GroupBackend::DenseBf16) => matvec_group_dense_bf16(&mut dst, &weight, x)?,
            None => false,
        };
        if handled {
            return Ok(());
        }
    }

    let slices = dst.take().expect("not taken");
    for (out, w) in slices.into_iter().zip(weight) {
        matvec(out, w, x, quant_q16, quant_scales)?;
    }
    Ok(())
}

pub(super) fn dense_matvec(
    dst: &mut [f32],
    mat: &Mat,
    x: &[f32],
    name: &str,
) -> Result<(), ForwardError> {
    let raw = mat.raw();
    match mat.dtype {
        DType::BF16 => {
            if let Some(words) = bytes_as_u16(raw) {
                let need = (mat.rows - 1) * mat.stride + mat.cols;
                if words.len() < need {
                    return Err(shape_error(
                        name,
                        format!("bf16 payload {} elements, need {need}", words.len()),
                    ));
                }
                parallel::bf16_matvec(dst, words, mat.stride, mat.cols, x);
                Ok(())
            } else {
                bf16_matvec_bytes(dst, raw, mat.stride, mat.cols, x, name)
            }
        }
        DType::F16 => {
            let (words, remainder) = raw.as_chunks::<2>();
            if !remainder.is_empty() {
                return Err(shape_error(name, "f16 payload has an odd byte length"));
            }
            f16_matvec(dst, words, mat.stride, mat.cols, x, name)
        }
        DType::F32 => {
            if let Some(w) = bytes_as_f32(raw) {
                let need = (mat.rows - 1) * mat.stride + mat.cols;
                if w.len() < need {
                    return Err(shape_error(
                        name,
                        format!("f32 payload {} elements, need {need}", w.len()),
                    ));
                }
                parallel::f32_matvec(dst, w, mat.stride, mat.cols, x);
                return Ok(());
            }
            let (words, remainder) = raw.as_chunks::<4>();
            if !remainder.is_empty() {
                return Err(shape_error(
                    name,
                    "f32 payload is not a multiple of 4 bytes",
                ));
            }
            f32_matvec(dst, words, mat.stride, mat.cols, x, name)
        }
        other => Err(unsupported(name, format!("dense matvec dtype {other}"))),
    }
}

pub(super) fn stacked_matvec(
    dst: &mut [f32],
    mat: &StackedMat,
    expert: usize,
    x: &[f32],
    name: &str,
    quant_q16: &mut [i16],
    quant_scales: &mut [f32],
) -> Result<(), ForwardError> {
    match mat {
        StackedMat::Dense(dense) => {
            let rows = dst.len();
            let row = expert * rows;
            let view = dense
                .slice_rows(row, row + rows)
                .map_err(|err| shape_error(name, err.to_string()))?;
            dense_matvec(dst, &view, x, name)
        }
        StackedMat::Native(native) => native_expert_matvec(dst, native, expert, x, name),
        StackedMat::Quant(quant) => {
            let rows = dst.len();
            let cols = quant.cols;
            let end = (expert + 1)
                .checked_mul(rows)
                .filter(|&end| end <= quant.rows)
                .ok_or_else(|| shape_error(name, format!("expert {expert} is past the stack")))?;
            if x.len() < cols || !decodes_in_stacked_matvec(quant.dtype) {
                return Err(shape_error(
                    name,
                    format!("{} stack over {} activations", quant.dtype, x.len()),
                ));
            }
            let layout = raw_layout(name, quant)?;
            let bpr = layout.blocks_per_row;
            let decoded = raw_decoded_weights(name, quant)?.slice_rows(end - rows, bpr);
            let qx =
                prepare_decoded_quant_vec(name, cols, bpr, x, &decoded, quant_q16, quant_scales)?;
            parallel::quant_matvec_decoded(dst, &decoded, bpr, &qx, cols);
            Ok(())
        }
    }
}

/// Borrow a u16 payload: even length and a two-byte-aligned
/// pointer. MCF aligns tensor payloads, so the byte-wise fallback below is
/// defensive rather than used.
pub(super) fn bytes_as_u16(raw: &[u8]) -> Option<&[u16]> {
    if raw.is_empty() || !raw.len().is_multiple_of(2) {
        return None;
    }
    if !(raw.as_ptr() as usize).is_multiple_of(2) {
        return None;
    }
    // SAFETY: the length is a whole number of u16 and the pointer satisfies
    // u16's alignment. The shared result borrows the same immutable mapping for
    // the same lifetime, so no aliasing rule is broken.
    Some(unsafe { std::slice::from_raw_parts(raw.as_ptr().cast::<u16>(), raw.len() / 2) })
}

/// Borrow an int8 payload. No alignment requirement, so this rejects only a
/// byte length that is not a whole number of elements (it always is).
pub(super) fn bytes_as_i8(raw: &[u8]) -> Option<&[i8]> {
    if raw.is_empty() {
        return None;
    }
    // SAFETY: every byte pattern is a valid i8 and the pointer is aligned for
    // i8 by construction. The borrow is shared and lives as long as `raw`.
    Some(unsafe { std::slice::from_raw_parts(raw.as_ptr().cast::<i8>(), raw.len()) })
}

#[allow(clippy::too_many_arguments)]
pub(super) fn fp16_matvec_words(
    dst: &mut [f32],
    words: &[[u8; 2]],
    stride: usize,
    cols: usize,
    x: &[f32],
    name: &str,
    label: &str,
    convert: fn([u8; 2]) -> f32,
) -> Result<(), ForwardError> {
    for (r, out) in dst.iter_mut().enumerate() {
        let row = words
            .get(r * stride..r * stride + cols)
            .ok_or_else(|| shape_error(name, format!("{label} row out of range")))?;
        let mut sum = 0.0f32;
        let mut j = 0usize;
        while j + 8 <= cols {
            let mut group = convert(row[j]) * x[j];
            for k in 1..8 {
                group += convert(row[j + k]) * x[j + k];
            }
            sum += group;
            j += 8;
        }
        while j < cols {
            sum += convert(row[j]) * x[j];
            j += 1;
        }
        *out = sum;
    }
    Ok(())
}

/// BF16 matvec for an unaligned payload, reproducing `matVecRangeBF16Scalar`:
/// eight products summed left to right per group, then the scalar tail.
pub(super) fn bf16_matvec_bytes(
    dst: &mut [f32],
    raw: &[u8],
    stride: usize,
    cols: usize,
    x: &[f32],
    name: &str,
) -> Result<(), ForwardError> {
    let (words, remainder) = raw.as_chunks::<2>();
    if !remainder.is_empty() {
        return Err(shape_error(name, "bf16 payload has an odd byte length"));
    }
    fp16_matvec_words(dst, words, stride, cols, x, name, "bf16", bf16_of)
}

pub(super) fn bf16_of(chunk: [u8; 2]) -> f32 {
    bf16::bf16_to_f32(u16::from_le_bytes(chunk))
}

pub(super) fn f16_of(chunk: [u8; 2]) -> f32 {
    mcf::fp16_to_f32(u16::from_le_bytes(chunk))
}

/// F16 matvec, reproducing `matVecRangeF16Scalar`.
pub(super) fn f16_matvec(
    dst: &mut [f32],
    words: &[[u8; 2]],
    stride: usize,
    cols: usize,
    x: &[f32],
    name: &str,
) -> Result<(), ForwardError> {
    fp16_matvec_words(dst, words, stride, cols, x, name, "f16", f16_of)
}

/// F32 matvec: one eight-lane FMA accumulator fed in element order, lanes
/// summed left to right, then a scalar tail (or a plain left-to-right sum
/// without AVX2).
pub(super) fn f32_matvec(
    dst: &mut [f32],
    words: &[[u8; 4]],
    stride: usize,
    cols: usize,
    x: &[f32],
    name: &str,
) -> Result<(), ForwardError> {
    let f = cpu::features();
    let simd_order = f.avx2 && f.fma;
    for (r, out) in dst.iter_mut().enumerate() {
        let row = words
            .get(r * stride..r * stride + cols)
            .ok_or_else(|| shape_error(name, "f32 row out of range"))?;
        let mut sum = 0.0f32;
        if simd_order {
            let mut acc = [0.0f32; 8];
            let mut j = 0usize;
            while j + 8 <= cols {
                for k in 0..8 {
                    let w = f32::from_le_bytes(row[j + k]);
                    acc[k] = w.mul_add(x[j + k], acc[k]);
                }
                j += 8;
            }
            let mut group = acc[0];
            for lane in &acc[1..] {
                group += *lane;
            }
            sum += group;
            while j < cols {
                sum += f32::from_le_bytes(row[j]) * x[j];
                j += 1;
            }
        } else {
            for (j, chunk) in row.iter().enumerate() {
                sum += f32::from_le_bytes(*chunk) * x[j];
            }
        }
        *out = sum;
    }
    Ok(())
}

pub(crate) fn quant_mat(weight: &Weight) -> QuantMat<'_> {
    let mat = weight.mat();
    QuantMat {
        rows: mat.rows,
        cols: mat.cols,
        dtype: mat.dtype,
        raw: mat.raw(),
        cache: None,
        packed4x8: weight.packed4().map(|packed| Packed4x8Ref {
            data: &packed.data,
            groups: packed.groups,
            blocks_per_row: packed.blocks_per_row,
        }),
    }
}

/// The quant view the batched GEMM dispatcher reads, including the load-time
/// int8 cache. `quant_mat` deliberately leaves the cache out for the packed-4
/// decode matvec, which must read the repacked payload instead.
pub(crate) fn quant_mat_for_batch(weight: &Weight) -> QuantMat<'_> {
    let mat = weight.mat();
    QuantMat {
        rows: mat.rows,
        cols: mat.cols,
        dtype: mat.dtype,
        raw: mat.raw(),
        cache: weight.quant_cache().map(|cache| QuantCacheRef {
            q: &cache.q,
            scales: &cache.scales,
            blocks_per_row: cache.blocks_per_row,
        }),
        packed4x8: weight.packed4().map(|packed| Packed4x8Ref {
            data: &packed.data,
            groups: packed.groups,
            blocks_per_row: packed.blocks_per_row,
        }),
    }
}

/// Borrow a f32 payload, mirroring `bytes_as_u16`. MCF aligns
/// tensor payloads to at least four bytes, so the alignment check is
/// validation-first rather than an assumption.
pub(crate) fn bytes_as_f32(raw: &[u8]) -> Option<&[f32]> {
    if raw.is_empty() || !raw.len().is_multiple_of(4) {
        return None;
    }
    if !(raw.as_ptr() as usize).is_multiple_of(4) {
        return None;
    }
    // SAFETY: the length is a whole number of f32 and the pointer satisfies
    // f32's alignment. The shared result borrows the same immutable mapping for
    // the same lifetime, so no aliasing rule is broken.
    Some(unsafe { std::slice::from_raw_parts(raw.as_ptr().cast::<f32>(), raw.len() / 4) })
}

pub(crate) fn embed_row(weight: &Weight, tok: usize, out: &mut [f32]) -> Result<(), ForwardError> {
    let mat = weight.mat();
    if !matches!(weight, Weight::Dense { .. } | Weight::DensePacked { .. }) {
        return dequantize_row(out, &quant_mat(weight), tok)
            .map_err(|message| shape_error(weight.name(), message));
    }
    if tok >= mat.rows || out.len() < mat.cols {
        return Err(shape_error(
            weight.name(),
            format!(
                "token {tok} outside {} rows or output shorter than {}",
                mat.rows, mat.cols
            ),
        ));
    }
    let cols = mat.cols;
    let raw = mat.raw();
    let start = tok
        .checked_mul(mat.stride)
        .ok_or_else(|| shape_error(weight.name(), "row offset overflow"))?;
    match mat.dtype {
        DType::BF16 => {
            let (words, _) = raw.as_chunks::<2>();
            let row = words
                .get(start..start + cols)
                .ok_or_else(|| shape_error(weight.name(), "embedding row out of range"))?;
            for (dst, chunk) in out.iter_mut().zip(row) {
                *dst = bf16_of(*chunk);
            }
        }
        DType::F16 => {
            let (words, _) = raw.as_chunks::<2>();
            let row = words
                .get(start..start + cols)
                .ok_or_else(|| shape_error(weight.name(), "embedding row out of range"))?;
            for (dst, chunk) in out.iter_mut().zip(row) {
                *dst = f16_of(*chunk);
            }
        }
        DType::F32 => {
            let (words, _) = raw.as_chunks::<4>();
            let row = words
                .get(start..start + cols)
                .ok_or_else(|| shape_error(weight.name(), "embedding row out of range"))?;
            for (dst, chunk) in out.iter_mut().zip(row) {
                *dst = f32::from_le_bytes(*chunk);
            }
        }
        other => {
            return Err(unsupported(
                weight.name(),
                format!("embedding dtype {other}"),
            ));
        }
    }
    Ok(())
}
