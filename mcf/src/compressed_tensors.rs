//! compressed-tensors "pack-quantized" import, ported from Go's
//! `pkg/mcf/compressed_tensors.go`.
//!
//! Symmetric integer checkpoints (GSQ, RCO, llm-compressor) store each
//! quantized linear layer as three tensors:
//!
//! - `<module>.weight_packed`: int32 `[rows, ceil(cols*b/32)]`, codes offset by
//!   `2^(b-1)` to unsigned and packed densely LSB first along each row, words
//!   little-endian;
//! - `<module>.weight_scale`: float `[rows, ceil(cols/G)]`;
//! - `<module>.weight_shape`: int `[2] = (rows, cols)`.
//!
//! These transcode exactly, without re-quantizing, into gq* tensors named
//! `<module>.weight`.

use std::collections::{BTreeMap, BTreeSet};

use serde::Deserialize;

use crate::dtype::DType;
use crate::error::{McfError, Result};
use crate::fp::{bf16_from_f32, bf16_to_f32, fp16_to_f32};
use crate::gq::{encode_gq_payload, gq_dtype};

pub const CT_PACKED_SUFFIX: &str = ".weight_packed";
pub const CT_SCALE_SUFFIX: &str = ".weight_scale";
pub const CT_SHAPE_SUFFIX: &str = ".weight_shape";
pub const CT_ZERO_SUFFIX: &str = ".weight_zero_point";
pub const CT_GIDX_SUFFIX: &str = ".weight_g_idx";

const MIN_BITS: usize = 2;
const MAX_BITS: usize = 8;

fn err(message: impl Into<String>) -> McfError {
    McfError::Import(message.into())
}

/// The validated weight scheme of a compressed-tensors checkpoint.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct CompressedTensorsScheme {
    /// Every code width the config declares; RCO mixes several.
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

/// Go's `isTruthyJSON`: present and not `null` or `false`.
fn truthy(value: &Option<serde_json::Value>) -> bool {
    !matches!(
        value,
        None | Some(serde_json::Value::Null | serde_json::Value::Bool(false))
    )
}

/// Reads `quantization_config` from an HF `config.json`. `Ok(None)` when the
/// checkpoint is not compressed-tensors; an error when it is but uses a scheme
/// gq* cannot hold exactly. Groups are checked in name order.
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

/// The raw parts of one quantized module.
#[derive(Clone, Copy, Debug)]
pub struct CompressedTensorsTensor<'a> {
    /// Little-endian int32 words.
    pub packed: &'a [u8],
    pub packed_cols: usize,
    pub scale: &'a [u8],
    /// Safetensors dtype of the scales: BF16, F16 or F32.
    pub scale_dtype: &'a str,
    pub scale_cols: usize,
    pub rows: usize,
    pub cols: usize,
}

/// Converts one pack-quantized module into a gq* payload without
/// re-quantizing. The code width comes from the packed width and must be one
/// the scheme declares; the group size comes from the scale width and maps
/// onto the largest gq* group (128, 64, 32) dividing it, each source scale
/// repeated across the gq* groups it covers.
pub fn transcode_compressed_tensors(
    t: &CompressedTensorsTensor<'_>,
    scheme: &CompressedTensorsScheme,
) -> Result<(DType, Vec<u8>)> {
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
    let Some(group) = [128usize, 64, 32]
        .into_iter()
        .find(|g| src_group.is_multiple_of(*g))
    else {
        return Err(err(format!(
            "mcf: compressed-tensors: group size {src_group} is not a multiple of 32"
        )));
    };
    let packed_len = t
        .rows
        .checked_mul(t.packed_cols)
        .and_then(|n| n.checked_mul(4));
    if packed_len != Some(t.packed.len()) {
        return Err(err("mcf: compressed-tensors: packed tensor size mismatch"));
    }
    let src_scales = scales_bf16(t.scale, t.scale_dtype, t.rows * t.scale_cols)?;

    let dtype = gq_dtype(bits as u32, group as u32)?;
    let groups_per_row = t.cols.div_ceil(group);
    let mut scales = vec![0u16; t.rows * groups_per_row];
    for r in 0..t.rows {
        for g in 0..groups_per_row {
            scales[r * groups_per_row + g] = src_scales[r * t.scale_cols + g * group / src_group];
        }
    }

    let mut codes = vec![0i8; t.rows * t.cols];
    let offset = 1i32 << (bits - 1);
    let row_bytes = t.packed_cols * 4;
    for r in 0..t.rows {
        let row = &t.packed[r * row_bytes..(r + 1) * row_bytes];
        for c in 0..t.cols {
            let bit = c * bits;
            // Words are little-endian, so the row is an LSB-first bit stream.
            let mut u = 0u32;
            for i in 0..bits {
                let p = bit + i;
                u |= u32::from((row[p >> 3] >> (p & 7)) & 1) << i;
            }
            codes[r * t.cols + c] = (u as i32 - offset) as i8;
        }
    }
    let payload = encode_gq_payload(&[t.rows as u64, t.cols as u64], dtype, &scales, &codes)?;
    Ok((dtype, payload))
}

/// `n` scales as bf16 bits, failing if any value is not exactly a bf16.
fn scales_bf16(raw: &[u8], dtype: &str, n: usize) -> Result<Vec<u16>> {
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
    if upper == "BF16" {
        return Ok(raw
            .as_chunks::<2>()
            .0
            .iter()
            .map(|b| u16::from_le_bytes(*b))
            .collect());
    }
    raw.chunks_exact(elem)
        .map(|b| {
            let f = if elem == 2 {
                fp16_to_f32(u16::from_le_bytes([b[0], b[1]]))
            } else {
                f32::from_le_bytes([b[0], b[1], b[2], b[3]])
            };
            let h = bf16_from_f32(f);
            if bf16_to_f32(h) != f {
                return Err(err(format!(
                    "mcf: compressed-tensors: {dtype} scale {f} is not exactly representable in bf16"
                )));
            }
            Ok(h)
        })
        .collect()
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::gq::{decode_gq_row, gq_payload_layout_for};

    fn scheme(bits: &[usize]) -> CompressedTensorsScheme {
        CompressedTensorsScheme {
            bits: bits.iter().copied().collect(),
        }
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

    /// Pack known 4-bit codes the compressed-tensors way, transcode, and decode
    /// the gq* rows back: every code and scale must survive exactly.
    #[test]
    fn transcode_round_trips_codes_and_scales() {
        let (rows, cols, bits) = (3usize, 256usize, 4usize);
        let codes: Vec<i32> = (0..rows * cols).map(|i| (i as i32 * 5 % 16) - 8).collect();
        let packed_cols = (cols * bits).div_ceil(32);
        let mut packed = vec![0u8; rows * packed_cols * 4];
        for r in 0..rows {
            for c in 0..cols {
                let u = (codes[r * cols + c] + 8) as u32;
                for i in 0..bits {
                    let p = c * bits + i;
                    packed[r * packed_cols * 4 + (p >> 3)] |= (((u >> i) & 1) as u8) << (p & 7);
                }
            }
        }
        // One scale per 128 columns, exactly representable in bf16.
        let scale_cols = cols / 128;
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
        let (dtype, payload) = transcode_compressed_tensors(&t, &scheme(&[4])).expect("transcode");
        assert_eq!(dtype, gq_dtype(4, 128).unwrap());
        let layout = gq_payload_layout_for(&[rows as u64, cols as u64], dtype).expect("layout");
        let mut out = vec![0f32; cols];
        for r in 0..rows {
            decode_gq_row(&payload, &layout, r, cols, &mut out).expect("decode");
            for c in 0..cols {
                let want = codes[r * cols + c] as f32 * scale_vals[r * scale_cols + c / 128];
                assert_eq!(out[c], want, "row {r} col {c}");
            }
        }
    }

    #[test]
    fn inexact_scales_are_refused() {
        let t = CompressedTensorsTensor {
            packed: &[0u8; 16 * 4],
            packed_cols: 16,
            scale: &1.000_000_1f32.to_le_bytes(),
            scale_dtype: "F32",
            scale_cols: 1,
            rows: 1,
            cols: 128,
        };
        assert!(transcode_compressed_tensors(&t, &scheme(&[4])).is_err());
    }
}
