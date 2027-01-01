//! compressed-tensors "pack-quantized" import.
//!
//! Symmetric integer checkpoints (llm-compressor, compressed-tensors) store
//! each quantised linear layer as three tensors:
//!
//! - `<module>.weight_packed`: int32 `[rows, ceil(cols*b/32)]`, codes offset by
//!   `2^(b-1)` to unsigned and packed densely LSB first along each row;
//! - `<module>.weight_scale`: float `[rows, ceil(cols/G)]`;
//! - `<module>.weight_shape`: int `[2] = (rows, cols)`.
//!
//! 4-bit tensors transcode directly into GPU-native `aq4-256` (when the source
//! group is a multiple of 256) or `aq4m-32` (when it is a multiple of 32), and
//! 8-bit tensors transcode into `q8`, all without re-quantising. Any supported
//! bit width (2..=8) can also be dequantised to `BF16` via
//! [`dequantize_compressed_tensors_to_bf16`].

use std::collections::{BTreeMap, BTreeSet};

use serde::Deserialize;

use crate::aq::{AQ4_MIN_GROUP, AQ4_OFFSET_GROUP, AqForm, aq_dtype, pack_aq_codes};
use crate::dtype::DType;
use crate::error::{Result, import_error as err};
use crate::fp::{bf16_from_f32, bf16_to_f32, float32_to_fp16, fp16_to_f32};
use crate::quant_encode::pack_q8_packed;

pub const CT_PACKED_SUFFIX: &str = ".weight_packed";
pub const CT_SCALE_SUFFIX: &str = ".weight_scale";
pub const CT_SHAPE_SUFFIX: &str = ".weight_shape";
pub const CT_ZERO_SUFFIX: &str = ".weight_zero_point";
pub const CT_GIDX_SUFFIX: &str = ".weight_g_idx";

const MIN_BITS: usize = 2;
const MAX_BITS: usize = 8;

/// The validated weight scheme of a compressed-tensors checkpoint.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct CompressedTensorsScheme {
    /// Every code width the config declares.
    pub bits: BTreeSet<usize>,
}

#[derive(Deserialize, Default)]
#[serde(default)]
struct QuantArgs {
    num_bits: i64,
    #[serde(rename = "type")]
    kind: String,
    symmetric: bool,
    strategy: String,
    dynamic: Option<serde_json::Value>,
    actorder: Option<serde_json::Value>,
}

#[derive(Deserialize, Default)]
#[serde(default)]
struct Group {
    weights: Option<QuantArgs>,
    input_activations: Option<serde_json::Value>,
    format: String,
}

#[derive(Deserialize, Default)]
#[serde(default)]
struct QuantConfig {
    quant_method: String,
    format: String,
    config_groups: BTreeMap<String, Group>,
}

#[derive(Deserialize, Default)]
#[serde(default)]
struct Config {
    quantization_config: Option<QuantConfig>,
}

/// Returns `true` when the JSON value is present and not `null` or `false`.
fn truthy(value: &Option<serde_json::Value>) -> bool {
    !matches!(
        value,
        None | Some(serde_json::Value::Null | serde_json::Value::Bool(false))
    )
}

/// Reads `quantization_config` from an HF `config.json`. `Ok(None)` when the
/// checkpoint is not compressed-tensors; an error when it uses an unsupported
/// compressed-tensors scheme. Groups are checked in name order.
pub fn parse_compressed_tensors_scheme(
    config_json: &[u8],
) -> Result<Option<CompressedTensorsScheme>> {
    let cfg: Config =
        serde_json::from_slice(config_json).map_err(|e| err(format!("mcf: config.json: {e}")))?;
    let Some(qc) = cfg.quantization_config else {
        return Ok(None);
    };
    if qc.quant_method != "compressed-tensors" {
        return Ok(None);
    }
    let mut bits = BTreeSet::new();
    for (name, group) in &qc.config_groups {
        let Some(w) = &group.weights else {
            continue;
        };
        let format = if group.format.is_empty() {
            &qc.format
        } else {
            &group.format
        };
        let group_err =
            |message: String| err(format!("mcf: compressed-tensors group {name}: {message}"));
        if format != "pack-quantized" {
            return Err(group_err(format!(
                "format {format:?} unsupported (want pack-quantized)"
            )));
        }
        if w.kind != "int" || !w.symmetric {
            return Err(group_err("only symmetric int weights are supported".into()));
        }
        if w.strategy != "group" && w.strategy != "channel" {
            return Err(group_err(format!(
                "strategy {:?} unsupported (want group or channel)",
                w.strategy
            )));
        }
        if truthy(&w.dynamic) {
            return Err(group_err("dynamic weight quantization unsupported".into()));
        }
        if matches!(&w.actorder, Some(serde_json::Value::String(s)) if s == "group") {
            return Err(group_err("group act-order (g_idx) unsupported".into()));
        }
        if !matches!(
            group.input_activations,
            None | Some(serde_json::Value::Null)
        ) {
            return Err(group_err(
                "activation quantization unsupported (weight-only checkpoints only)".into(),
            ));
        }
        if w.num_bits < MIN_BITS as i64 || w.num_bits > MAX_BITS as i64 {
            return Err(group_err(format!("{}-bit weights unsupported", w.num_bits)));
        }
        bits.insert(w.num_bits as usize);
    }
    if bits.is_empty() {
        return Err(err(
            "mcf: compressed-tensors config has no weight quantization groups",
        ));
    }
    Ok(Some(CompressedTensorsScheme { bits }))
}

/// The module of a compressed-tensors companion tensor, and whether `name` is
/// the packed weight that drives transcoding.
pub fn compressed_tensors_module(name: &str) -> Option<(&str, bool)> {
    [
        CT_PACKED_SUFFIX,
        CT_SCALE_SUFFIX,
        CT_SHAPE_SUFFIX,
        CT_ZERO_SUFFIX,
        CT_GIDX_SUFFIX,
    ]
    .into_iter()
    .find_map(|suffix| {
        name.strip_suffix(suffix)
            .map(|module| (module, suffix == CT_PACKED_SUFFIX))
    })
}

/// The raw parts of one quantised module.
#[derive(Clone, Copy, Debug)]
pub struct CompressedTensorsTensor<'a> {
    /// Int32 words.
    pub packed: &'a [u8],
    pub packed_cols: usize,
    pub scale: &'a [u8],
    /// Safetensors dtype of the scales: BF16, F16 or F32.
    pub scale_dtype: &'a str,
    pub scale_cols: usize,
    pub rows: usize,
    pub cols: usize,
}

fn validate_and_resolve(
    t: &CompressedTensorsTensor<'_>,
    scheme: &CompressedTensorsScheme,
) -> Result<(usize, usize, Vec<f32>)> {
    if t.rows == 0 || t.cols == 0 || t.scale_cols == 0 {
        return Err(err("mcf: compressed-tensors: invalid shape"));
    }
    let mut bits = 0usize;
    for b in MIN_BITS..=MAX_BITS {
        if (t.cols * b).div_ceil(32) == t.packed_cols && scheme.bits.contains(&b) {
            if bits != 0 {
                return Err(err(format!(
                    "mcf: compressed-tensors: packed width {} is ambiguous for {} columns",
                    t.packed_cols, t.cols
                )));
            }
            bits = b;
        }
    }
    if bits == 0 {
        return Err(err(format!(
            "mcf: compressed-tensors: packed width {} matches no declared bit width for {} columns",
            t.packed_cols, t.cols
        )));
    }
    let src_group = t.cols.div_ceil(t.scale_cols);
    if t.cols.div_ceil(src_group) != t.scale_cols {
        return Err(err(format!(
            "mcf: compressed-tensors: {} scales per row do not tile {} columns",
            t.scale_cols, t.cols
        )));
    }
    let packed_len = t
        .rows
        .checked_mul(t.packed_cols)
        .and_then(|n| n.checked_mul(4));
    if packed_len != Some(t.packed.len()) {
        return Err(err("mcf: compressed-tensors: packed tensor size mismatch"));
    }
    let scale_count = t
        .rows
        .checked_mul(t.scale_cols)
        .ok_or_else(|| err("mcf: compressed-tensors: scale tensor size overflow"))?;
    let src_scales = scales_f32(t.scale, t.scale_dtype, scale_count)?;
    Ok((bits, src_group, src_scales))
}

fn unpack_unsigned_codes(t: &CompressedTensorsTensor<'_>, bits: usize) -> Vec<u8> {
    let mut codes = vec![0u8; t.rows * t.cols];
    let row_bytes = t.packed_cols * 4;
    for r in 0..t.rows {
        let row = &t.packed[r * row_bytes..(r + 1) * row_bytes];
        for c in 0..t.cols {
            let bit = c * bits;
            let mut u = 0u32;
            for i in 0..bits {
                let p = bit + i;
                u |= u32::from((row[p >> 3] >> (p & 7)) & 1) << i;
            }
            codes[r * t.cols + c] = u as u8;
        }
    }
    codes
}

fn checked_f16(value: f32, what: &str) -> Result<u16> {
    if !value.is_finite() {
        return Err(err(format!(
            "mcf: compressed-tensors: non-finite {what} {value}"
        )));
    }
    let bits = float32_to_fp16(value);
    if bits & 0x7C00 == 0x7C00 {
        return Err(err(format!(
            "mcf: compressed-tensors: {what} {value} overflows IEEE f16"
        )));
    }
    Ok(bits)
}

/// Converts one pack-quantized module into a GPU-native quantised payload
/// without re-quantising.
///
/// - 4-bit weights transcode to `aq4-256` (`w = (q - 8) * scale`) when the
///   source group is a multiple of 256, or `aq4m-32` (`w = q * scale - 8 * scale`)
///   when it is a multiple of 32.
/// - 8-bit weights transcode to `q8` (`w = code * scale`) when the source group
///   is a multiple of 32.
///
/// Returns `(dtype, block_size, payload)`. Other bit widths or group sizes
/// return an error directing callers to [`dequantize_compressed_tensors_to_bf16`].
pub fn transcode_compressed_tensors(
    t: &CompressedTensorsTensor<'_>,
    scheme: &CompressedTensorsScheme,
) -> Result<(DType, u16, Vec<u8>)> {
    let (bits, src_group, src_scales) = validate_and_resolve(t, scheme)?;
    if !src_group.is_multiple_of(32) {
        return Err(err(format!(
            "mcf: compressed-tensors: group size {src_group} is not a multiple of 32 \
             (use --dequant-compressed-tensors to unpack to bf16)"
        )));
    }

    match bits {
        4 => {
            let (form, group) = if src_group.is_multiple_of(AQ4_OFFSET_GROUP as usize) {
                (AqForm::Offset, AQ4_OFFSET_GROUP as usize)
            } else {
                (AqForm::Min, AQ4_MIN_GROUP as usize)
            };
            let dtype = aq_dtype(form);
            let groups_per_row = t.cols.div_ceil(group);
            let mut scales_f16 = vec![0u16; t.rows * groups_per_row];
            let mut bias_f16 = vec![0u16; t.rows * groups_per_row];
            let neg_eight = float32_to_fp16(-8.0);
            for r in 0..t.rows {
                for g in 0..groups_per_row {
                    let s = src_scales[r * t.scale_cols + g * group / src_group];
                    let s_bits = checked_f16(s, "scale")?;
                    let b_bits = match form {
                        AqForm::Offset => neg_eight,
                        AqForm::Min => checked_f16(-8.0 * s, "min")?,
                    };
                    scales_f16[r * groups_per_row + g] = s_bits;
                    bias_f16[r * groups_per_row + g] = b_bits;
                }
            }
            let codes = unpack_unsigned_codes(t, 4);
            let payload = pack_aq_codes(dtype, &scales_f16, &bias_f16, &codes, t.rows, t.cols)?;
            Ok((dtype, group as u16, payload))
        }
        8 => {
            let blocks_per_row = t.cols.div_ceil(32);
            let mut scales_f16 = vec![0u16; t.rows * blocks_per_row];
            for r in 0..t.rows {
                for b in 0..blocks_per_row {
                    let s = src_scales[r * t.scale_cols + b * 32 / src_group];
                    scales_f16[r * blocks_per_row + b] = checked_f16(s, "scale")?;
                }
            }
            let unsigned = unpack_unsigned_codes(t, 8);
            let signed: Vec<i8> = unsigned
                .into_iter()
                .map(|u| (i32::from(u) - 128) as i8)
                .collect();
            let payload = pack_q8_packed(t.rows, t.cols, &signed, &scales_f16)?;
            Ok((DType::Q8, 32, payload))
        }
        other => Err(err(format!(
            "mcf: compressed-tensors: {other}-bit pack-quantized weights have no direct \
             GPU-native target dtype (only 4-bit -> aq4 and 8-bit -> q8 transcode directly; \
             use --dequant-compressed-tensors to unpack to bf16)"
        ))),
    }
}

/// Dequantises one pack-quantized module of any supported bit width (2..=8)
/// and group size directly into little-endian `BF16` bytes (`[rows, cols]`).
pub fn dequantize_compressed_tensors_to_bf16(
    t: &CompressedTensorsTensor<'_>,
    scheme: &CompressedTensorsScheme,
) -> Result<Vec<u8>> {
    let (bits, src_group, src_scales) = validate_and_resolve(t, scheme)?;
    let unsigned = unpack_unsigned_codes(t, bits);
    let offset = 1i32 << (bits - 1);
    let mut out = vec![0u8; t.rows * t.cols * 2];
    for r in 0..t.rows {
        for c in 0..t.cols {
            let s = src_scales[r * t.scale_cols + c / src_group];
            if !s.is_finite() {
                return Err(err(format!(
                    "mcf: compressed-tensors: non-finite scale {s}"
                )));
            }
            let code = i32::from(unsigned[r * t.cols + c]) - offset;
            let bf16 = bf16_from_f32(code as f32 * s);
            let dst = (r * t.cols + c) * 2;
            out[dst..dst + 2].copy_from_slice(&bf16.to_le_bytes());
        }
    }
    Ok(out)
}

fn scales_f32(raw: &[u8], dtype: &str, n: usize) -> Result<Vec<f32>> {
    let upper = dtype.to_ascii_uppercase();
    let elem = match upper.as_str() {
        "BF16" | "F16" => 2,
        "F32" => 4,
        _ => {
            return Err(err(format!(
                "mcf: compressed-tensors: scale dtype {dtype} unsupported"
            )));
        }
    };
    if raw.len() != n * elem {
        return Err(err("mcf: compressed-tensors: scale tensor size mismatch"));
    }
    match upper.as_str() {
        "BF16" => Ok(raw
            .as_chunks::<2>()
            .0
            .iter()
            .map(|b| bf16_to_f32(u16::from_le_bytes(*b)))
            .collect()),
        "F16" => Ok(raw
            .as_chunks::<2>()
            .0
            .iter()
            .map(|b| fp16_to_f32(u16::from_le_bytes(*b)))
            .collect()),
        _ => Ok(raw
            .as_chunks::<4>()
            .0
            .iter()
            .map(|b| f32::from_le_bytes(*b))
            .collect()),
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::aq::{aq_payload_layout_for, decode_aq_row};
    use crate::quant_payload::align64;

    fn scheme(bits: &[usize]) -> CompressedTensorsScheme {
        CompressedTensorsScheme {
            bits: bits.iter().copied().collect(),
        }
    }

    fn pack_ct_codes(codes: &[i32], rows: usize, cols: usize, bits: usize) -> (Vec<u8>, usize) {
        let offset = 1i32 << (bits - 1);
        let packed_cols = (cols * bits).div_ceil(32);
        let mut packed = vec![0u8; rows * packed_cols * 4];
        for r in 0..rows {
            for c in 0..cols {
                let u = (codes[r * cols + c] + offset) as u32;
                for i in 0..bits {
                    let p = c * bits + i;
                    packed[r * packed_cols * 4 + (p >> 3)] |= (((u >> i) & 1) as u8) << (p & 7);
                }
            }
        }
        (packed, packed_cols)
    }

    #[test]
    fn non_compressed_configs_are_ignored() {
        assert_eq!(
            parse_compressed_tensors_scheme(br#"{"model_type":"qwen3"}"#).unwrap(),
            None
        );
        let gptq = br#"{"quantization_config":{"quant_method":"gptq"}}"#;
        assert_eq!(parse_compressed_tensors_scheme(gptq).unwrap(), None);
    }

    #[test]
    fn scheme_validation_matches_the_reference() {
        let ok = br#"{"quantization_config":{"quant_method":"compressed-tensors","format":"pack-quantized",
            "config_groups":{"g0":{"weights":{"num_bits":4,"type":"int","symmetric":true,"strategy":"group","group_size":128,"dynamic":false,"actorder":null}}}}}"#;
        assert_eq!(
            parse_compressed_tensors_scheme(ok).unwrap(),
            Some(scheme(&[4]))
        );
        for (bad, why) in [
            (r#""symmetric":false"#, "symmetric"),
            (r#""strategy":"tensor""#, "strategy"),
            (r#""dynamic":true"#, "dynamic"),
            (r#""actorder":"group""#, "act-order"),
            (r#""num_bits":1"#, "1-bit"),
        ] {
            let key = bad.split(':').next().unwrap();
            let base = r#"{"num_bits":4,"type":"int","symmetric":true,"strategy":"group","dynamic":false,"actorder":null}"#;
            let start = base.find(key).unwrap();
            let end = start + base[start..].find([',', '}']).unwrap();
            let weights = format!("{}{}{}", &base[..start], bad, &base[end..]);
            let cfg = format!(
                r#"{{"quantization_config":{{"quant_method":"compressed-tensors","format":"pack-quantized","config_groups":{{"g":{{"weights":{weights}}}}}}}}}"#
            );
            let message = parse_compressed_tensors_scheme(cfg.as_bytes())
                .expect_err(why)
                .to_string();
            assert!(message.contains(why), "{why}: {message}");
        }
    }

    #[test]
    fn module_suffixes() {
        assert_eq!(
            compressed_tensors_module("m.q.weight_packed"),
            Some(("m.q", true))
        );
        assert_eq!(
            compressed_tensors_module("m.q.weight_scale"),
            Some(("m.q", false))
        );
        assert_eq!(compressed_tensors_module("m.q.weight"), None);
    }

    /// 4-bit group-128 compressed-tensors transcodes losslessly into GPU-native
    /// `aq4m-32`, and group-256 transcodes into `aq4-256`.
    #[test]
    fn transcode_4bit_targets_aq4m_32_and_aq4_256_losslessly() {
        let (rows, cols) = (3usize, 256usize);
        let codes: Vec<i32> = (0..rows * cols).map(|i| (i as i32 * 5 % 16) - 8).collect();
        let (packed, packed_cols) = pack_ct_codes(&codes, rows, cols, 4);

        for (src_group, want_dtype, want_block) in [
            (128usize, aq_dtype(AqForm::Min), 32u16),
            (256usize, aq_dtype(AqForm::Offset), 256u16),
        ] {
            let scale_cols = cols / src_group;
            let scale_vals: Vec<f32> = (0..rows * scale_cols)
                .map(|i| 0.5 + i as f32 * 0.25)
                .collect();
            let scale: Vec<u8> = scale_vals.iter().flat_map(|v| v.to_le_bytes()).collect();
            let t = CompressedTensorsTensor {
                packed: &packed,
                packed_cols,
                scale: &scale,
                scale_dtype: "F32",
                scale_cols,
                rows,
                cols,
            };
            let (dtype, block_size, payload) =
                transcode_compressed_tensors(&t, &scheme(&[4])).expect("transcode");
            assert_eq!(dtype, want_dtype);
            assert_eq!(block_size, want_block);
            let layout = aq_payload_layout_for(&[rows as u64, cols as u64], dtype).expect("layout");
            let mut out = vec![0f32; cols];
            for r in 0..rows {
                decode_aq_row(&payload, &layout, r, &mut out).expect("decode");
                for c in 0..cols {
                    let want =
                        codes[r * cols + c] as f32 * scale_vals[r * scale_cols + c / src_group];
                    assert_eq!(out[c], want, "group {src_group} row {r} col {c}");
                }
            }
        }
    }

    #[test]
    fn transcode_8bit_targets_q8_and_other_widths_direct_to_dequant() {
        let (rows, cols) = (2usize, 128usize);
        let codes: Vec<i32> = (0..rows * cols)
            .map(|i| ((i as i32 * 13) % 256) - 128)
            .collect();
        let (packed, packed_cols) = pack_ct_codes(&codes, rows, cols, 8);
        let scale_vals = [0.25f32, 0.5f32];
        let scale: Vec<u8> = scale_vals.iter().flat_map(|v| v.to_le_bytes()).collect();
        let t = CompressedTensorsTensor {
            packed: &packed,
            packed_cols,
            scale: &scale,
            scale_dtype: "F32",
            scale_cols: 1,
            rows,
            cols,
        };
        let (dtype, block_size, payload) =
            transcode_compressed_tensors(&t, &scheme(&[8])).expect("transcode q8");
        assert_eq!(dtype, DType::Q8);
        assert_eq!(block_size, 32);
        let blocks_per_row = cols / 32;
        let data_off = align64((rows * blocks_per_row * 2) as u64).unwrap() as usize;
        for r in 0..rows {
            for b in 0..blocks_per_row {
                let s = fp16_to_f32(u16::from_le_bytes([
                    payload[(r * blocks_per_row + b) * 2],
                    payload[(r * blocks_per_row + b) * 2 + 1],
                ]));
                assert_eq!(s, scale_vals[r]);
            }
            for c in 0..cols {
                let q = payload[data_off + r * cols + c] as i8;
                assert_eq!(i32::from(q), codes[r * cols + c]);
            }
        }

        // 3-bit cannot transcode directly, but dequantises cleanly to BF16.
        let codes3: Vec<i32> = (0..rows * cols).map(|i| (i as i32 % 8) - 4).collect();
        let (packed3, packed_cols3) = pack_ct_codes(&codes3, rows, cols, 3);
        let t3 = CompressedTensorsTensor {
            packed: &packed3,
            packed_cols: packed_cols3,
            scale: &scale,
            scale_dtype: "F32",
            scale_cols: 1,
            rows,
            cols,
        };
        let err = transcode_compressed_tensors(&t3, &scheme(&[3]))
            .expect_err("3-bit rejected for direct transcode")
            .to_string();
        assert!(err.contains("--dequant-compressed-tensors"), "{err}");

        let bf16_bytes =
            dequantize_compressed_tensors_to_bf16(&t3, &scheme(&[3])).expect("dequant to bf16");
        assert_eq!(bf16_bytes.len(), rows * cols * 2);
        for r in 0..rows {
            for c in 0..cols {
                let idx = (r * cols + c) * 2;
                let got = bf16_to_f32(u16::from_le_bytes([bf16_bytes[idx], bf16_bytes[idx + 1]]));
                let want = bf16_to_f32(bf16_from_f32(codes3[r * cols + c] as f32 * scale_vals[r]));
                assert_eq!(got, want);
            }
        }
    }

    #[test]
    fn overflowing_f16_scale_is_refused() {
        let t = CompressedTensorsTensor {
            packed: &[0u8; 16 * 4],
            packed_cols: 16,
            scale: &10_000.0f32.to_le_bytes(), // -8 * 10000 overflows f16 max 65504
            scale_dtype: "F32",
            scale_cols: 1,
            rows: 1,
            cols: 128,
        };
        let err = transcode_compressed_tensors(&t, &scheme(&[4]))
            .expect_err("overflowing min rejected")
            .to_string();
        assert!(err.contains("overflows"), "{err}");
    }
}
