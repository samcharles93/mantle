//! Quantization payload, codec and metadata tests.

use mcf::{
    DType, FLAG_TENSOR_DATA_ALIGNED64, File, GQPayloadLayout, McfError, QUANT_BLOCK_SIZE,
    QUANT_INFO_VERSION, QUANT_SUPER_SIZE, QuantDomain, QuantInfo, QuantRecord, SectionType,
    TENSOR_INDEX_VERSION, TensorIndex, TensorIndexRecord, Writer, bf16_from_f32, bf16_to_f32,
    decode_gq_row, decode_uq_row, encode_gq_payload, encode_gq_tensor, encode_k_tensor,
    encode_q_tensor, encode_quant_info_section, encode_tensor_index_section, encode_uq_payload,
    encode_uq_tensor, expected_tensor_size, float32_to_fp16, fp16_to_f32, gq_dtype, gq_name,
    gq_params, gq_payload_layout_for, is_gq_dtype, is_uq_dtype, quant_payload_size, uq_bits,
    uq_dtype_for_bits, uq_payload_layout_for, validate_quant_record, validate_tensor_store,
};

fn splitmix(state: &mut u64) -> u64 {
    *state = state.wrapping_add(0x9E37_79B9_7F4A_7C15);
    let mut z = *state;
    z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
    z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
    z ^ (z >> 31)
}

fn unit(state: &mut u64) -> f64 {
    (splitmix(state) >> 11) as f64 / (1u64 << 53) as f64
}

fn synthetic_weights(rows: usize, cols: usize, seed: u64) -> Vec<f32> {
    let mut state = seed;
    let mut out = vec![0f32; rows * cols];
    for row in 0..rows {
        let row_scale = 0.01 + 0.04 * unit(&mut state);
        for col in 0..cols {
            let mut value = (unit(&mut state) * 2.0 - 1.0) * row_scale;
            if splitmix(&mut state).is_multiple_of(200) {
                value *= 6.0;
            }
            out[row * cols + col] = value as f32;
        }
    }
    out
}

fn absmax_error_bf16(x: &[f32], hi: i32) -> f64 {
    let mut amax = 0f32;
    for &value in x {
        amax = amax.max(value.abs());
    }
    let s = bf16_to_f32(bf16_from_f32(amax / hi as f32));
    let mut error = 0f64;
    for &value in x {
        let q = if s != 0.0 {
            (f64::from(value) / f64::from(s))
                .round()
                .clamp(f64::from(-hi), f64::from(hi))
        } else {
            0.0
        };
        let delta = f64::from(value) - f64::from(s) * q;
        error += f64::from(value) * f64::from(value) * delta * delta;
    }
    error
}

fn unpack_codes(src: &[u8], bits: u32) -> [i8; 32] {
    let mut out = [0i8; 32];
    let mut bit_pos = 0usize;
    for slot in &mut out {
        let mut value = 0u32;
        for bit in 0..bits as usize {
            if src[bit_pos >> 3] >> (bit_pos & 7) & 1 == 1 {
                value |= 1 << bit;
            }
            bit_pos += 1;
        }
        let shift = 32 - bits;
        *slot = ((value << shift) as i32 >> shift) as i8;
    }
    out
}

fn align64(value: u64) -> u64 {
    (value + 63) & !63
}

// ---------------------------------------------------------------- gq*

#[test]
fn gq_dtype_registry() {
    let mut seen = Vec::new();
    for group in [32u32, 64, 128] {
        for bits in 2u32..=8 {
            let dtype = gq_dtype(bits, group).expect("dtype");
            assert!(dtype.0 <= 0xFF, "dtype does not fit QuantRecord.Method");
            assert!(!seen.contains(&dtype), "dtype assigned twice");
            seen.push(dtype);
            assert_eq!(gq_params(dtype), Some((bits, group)));
            assert!(dtype.requires_aligned64());
            assert!(!is_uq_dtype(dtype));
            assert_eq!(gq_name(dtype), Some(format!("gq{bits}-{group}")));
        }
    }
    for (bits, group) in [(1, 128), (9, 128), (4, 16), (4, 256)] {
        assert!(gq_dtype(bits, group).is_err());
    }
    for dtype in [
        DType::Q4,
        DType::K4,
        DType::UQ4,
        DType(0x0057),
        DType(0x004F),
        DType(0x0077),
    ] {
        assert!(!is_gq_dtype(dtype));
    }
}

#[test]
fn gq_payload_layout_and_size() {
    let dtype = gq_dtype(3, 128).expect("dtype");
    let layout = gq_payload_layout_for(&[5, 300], dtype).expect("layout");
    let expected = GQPayloadLayout {
        bits: 3,
        group: 128,
        groups_per_row: 3,
        blocks_per_row: 10,
        block_data_bytes: 12,
        scale_off: 0,
        scale_bytes: 30,
        data_off: 64,
        data_bytes: 600,
        total_bytes: 664,
    };
    assert_eq!(layout, expected);
    assert_eq!(
        quant_payload_size(&[5, 300], dtype).expect("size"),
        expected.total_bytes
    );
}

#[test]
fn encode_gq_payload_is_exact() {
    let mut state = 7u64;
    const ROWS: usize = 6;
    const COLS: usize = 200;
    for group in [32u32, 64, 128] {
        for bits in 2u32..=8 {
            let dtype = gq_dtype(bits, group).expect("dtype");
            let layout = gq_payload_layout_for(&[ROWS as u64, COLS as u64], dtype).expect("layout");
            let mut scales = vec![0u16; ROWS * layout.groups_per_row as usize];
            for scale in &mut scales {
                *scale = bf16_from_f32(((unit(&mut state) * 2.0 - 1.0) * 0.01) as f32);
            }
            let lo = -(1i32 << (bits - 1));
            let hi = (1i32 << (bits - 1)) - 1;
            let mut codes = vec![0i8; ROWS * COLS];
            for code in &mut codes {
                *code = (lo + (splitmix(&mut state) % (hi - lo + 1) as u64) as i32) as i8;
            }
            codes[0] = lo as i8;
            codes[1] = hi as i8;
            let payload = encode_gq_payload(&[ROWS as u64, COLS as u64], dtype, &scales, &codes)
                .expect("encode");
            let mut row = vec![0f32; COLS];
            for r in 0..ROWS {
                decode_gq_row(&payload, &layout, r, COLS, &mut row).expect("decode");
                for (c, value) in row.iter().enumerate() {
                    let want = bf16_to_f32(
                        scales[r * layout.groups_per_row as usize + c / group as usize],
                    ) * codes[r * COLS + c] as f32;
                    assert_eq!(*value, want, "bits={bits} group={group} r={r} c={c}");
                }
            }
        }
    }
}

#[test]
fn encode_gq_payload_rejects_bad_input() {
    let dtype = gq_dtype(2, 32).expect("dtype");
    let shape = [1u64, 32];
    let mut codes = vec![0i8; 32];
    codes[3] = 2;
    assert!(encode_gq_payload(&shape, dtype, &[0x3F80], &codes).is_err());
    assert!(encode_gq_payload(&shape, dtype, &[], &[0i8; 32]).is_err());
    assert!(encode_gq_payload(&shape, DType::Q4, &[0], &[0i8; 32]).is_err());
}

#[test]
fn encode_gq_tensor_beats_absmax() {
    const ROWS: usize = 16;
    const COLS: usize = 384;
    let src = synthetic_weights(ROWS, COLS, 9);
    for group in [32usize, 128] {
        for bits in [2u32, 3, 4, 8] {
            let (dtype, payload) =
                encode_gq_tensor(&src, ROWS, COLS, bits, group as u32).expect("encode");
            let layout = gq_payload_layout_for(&[ROWS as u64, COLS as u64], dtype).expect("layout");
            assert_eq!(payload.len() as u64, layout.total_bytes);
            let mut row = vec![0f32; COLS];
            let mut err_sq = 0f64;
            let mut base_sq = 0f64;
            for r in 0..ROWS {
                decode_gq_row(&payload, &layout, r, COLS, &mut row).expect("decode");
                for g in (0..COLS).step_by(group) {
                    let x = &src[r * COLS + g..r * COLS + g + group];
                    for (i, value) in row[g..g + group].iter().enumerate() {
                        let delta = f64::from(*value) - f64::from(x[i]);
                        err_sq += f64::from(x[i]) * f64::from(x[i]) * delta * delta;
                    }
                    base_sq += absmax_error_bf16(x, (1 << (bits - 1)) - 1);
                }
            }
            assert!(
                err_sq < base_sq,
                "bits={bits} group={group}: weighted error {err_sq} not below absmax {base_sq}"
            );
        }
    }
}

#[test]
fn quant_info_validates_gq() {
    let dtype = gq_dtype(4, 64).expect("dtype");
    let good = QuantRecord {
        tensor_index: 0,
        method: dtype.0 as u8,
        domain: QuantDomain::Weights as u8,
        block_size: 64,
        super_size: 0,
        min_clip: 0.0,
        max_clip: 0.0,
    };
    validate_quant_record(&good).expect("valid gq record");
    for mut bad in [good; 3] {
        bad.block_size = 32;
        assert!(validate_quant_record(&bad).is_err());
        bad = good;
        bad.super_size = 256;
        assert!(validate_quant_record(&bad).is_err());
        bad = good;
        bad.domain = QuantDomain::Activations as u8;
        assert!(validate_quant_record(&bad).is_err());
    }
}

#[test]
fn bf16_helpers() {
    for value in [0f32, 1.0, -2.5, 0.007_812_5, 3.0e-6] {
        let back = bf16_to_f32(bf16_from_f32(value));
        assert!((back - value).abs() <= value.abs() / 128.0);
    }
}

// ---------------------------------------------------------------- uq*

#[test]
fn uq_codec_round_trip() {
    for dtype in [
        DType::UQ2,
        DType::UQ3,
        DType::UQ4,
        DType::UQ5,
        DType::UQ6,
        DType::UQ7,
        DType::UQ8,
    ] {
        let bits = uq_bits(dtype).expect("bits");
        let (rows, cols) = (3u64, 96u64);
        let layout = uq_payload_layout_for(&[rows, cols], dtype).expect("layout");
        let size = quant_payload_size(&[rows, cols], dtype).expect("size");
        assert_eq!(layout.total_bytes, size);

        let cb_elems = 1u64 << bits;
        let mut codebooks = vec![0f32; (layout.super_count * cb_elems) as usize];
        for (i, value) in codebooks.iter_mut().enumerate() {
            *value = (i as u64 % cb_elems) as f32 * 0.25 - 2.0;
        }
        let scales: Vec<f32> = (0..layout.total_blocks)
            .map(|i| 0.01 * (i + 1) as f32)
            .collect();
        let indices: Vec<u8> = (0..rows * cols).map(|i| (i % cb_elems) as u8).collect();
        let payload =
            encode_uq_payload(&[rows, cols], dtype, &codebooks, &scales, &indices).expect("encode");
        assert_eq!(payload.len() as u64, size);

        let mut dst = vec![0f32; cols as usize];
        for r in 0..rows as usize {
            decode_uq_row(&payload, &layout, r, cols as usize, &mut dst).expect("decode");
            for c in 0..cols as usize {
                let block = r * layout.blocks_per_row as usize + c / 32;
                let super_block = r * layout.super_blocks_per_row as usize + (c / 32) / 8;
                let index = indices[r * cols as usize + c] as u64;
                let want_scale = fp16_to_f32(float32_to_fp16(scales[block]));
                let want_cb = fp16_to_f32(float32_to_fp16(
                    codebooks[super_block * cb_elems as usize + index as usize],
                ));
                assert!((dst[c] - want_scale * want_cb).abs() <= 1e-6);
            }
        }
    }
}

#[test]
fn uq_errors() {
    assert!(is_uq_dtype(DType::UQ4));
    assert!(!is_uq_dtype(DType::K4));
    assert_eq!(uq_bits(DType::UQ4), Some(4));
    assert_eq!(uq_bits(DType::F32), None);
    assert!(uq_payload_layout_for(&[2, 2, 4, 4], DType::UQ4).is_err());
    assert_eq!(
        uq_payload_layout_for(&[2, 2, 32], DType::UQ4)
            .expect("rank3 uq4")
            .total_bytes,
        uq_payload_layout_for(&[4, 32], DType::UQ4)
            .expect("rank2 uq4")
            .total_bytes,
    );
    assert!(uq_payload_layout_for(&[2, 64], DType::K4).is_err());

    let layout = uq_payload_layout_for(&[1, 32], DType::UQ2).expect("layout");
    let codebooks = vec![0f32; (layout.super_count * 4) as usize];
    let mut indices = vec![0u8; 32];
    indices[0] = 4;
    assert!(encode_uq_payload(&[1, 32], DType::UQ2, &codebooks, &[0.5], &indices).is_err());

    let payload = encode_uq_payload(
        &[1, 32],
        DType::UQ2,
        &[1.0, 2.0, 3.0, 4.0],
        &[0.5],
        &[0u8; 32],
    )
    .expect("encode");
    assert!(
        decode_uq_row(
            &payload[..payload.len() - 1],
            &layout,
            0,
            32,
            &mut [0f32; 32]
        )
        .is_err()
    );
}

#[test]
fn encode_uq_tensor_derived_codebook() {
    const ROWS: usize = 4;
    const COLS: usize = 256;
    let mut state = 7u64;
    let src: Vec<f32> = (0..ROWS * COLS)
        .map(|_| ((unit(&mut state) * 2.0 - 1.0) * 0.05) as f32)
        .collect();
    let (dtype, payload) = encode_uq_tensor(&src, ROWS, COLS, 4, None).expect("encode");
    assert_eq!(dtype, DType::UQ4);
    let layout = uq_payload_layout_for(&[ROWS as u64, COLS as u64], dtype).expect("layout");
    assert_eq!(payload.len() as u64, layout.total_bytes);

    let mut dst = vec![0f32; COLS];
    let sum_sq: f64 = src.iter().map(|v| f64::from(*v) * f64::from(*v)).sum();
    let rms = (sum_sq / src.len() as f64).sqrt();
    let mut sum_err_sq = 0f64;
    for r in 0..ROWS {
        decode_uq_row(&payload, &layout, r, COLS, &mut dst).expect("decode");
        for c in 0..COLS {
            let delta = f64::from(dst[c]) - f64::from(src[r * COLS + c]);
            sum_err_sq += delta * delta;
        }
    }
    let rmse = (sum_err_sq / src.len() as f64).sqrt();
    assert!(rmse <= 0.25 * rms, "rmse {rmse} too large vs rms {rms}");
}

#[test]
fn encode_uq_tensor_explicit_codebook() {
    const ROWS: usize = 1;
    const COLS: usize = 256;
    let levels: Vec<f32> = (0..16).map(|i| i as f32 - 8.0).collect();
    let src: Vec<f32> = (0..COLS).map(|i| (i % 16) as f32 - 8.0).collect();
    let codebooks = [levels];
    let (dtype, payload) = encode_uq_tensor(&src, ROWS, COLS, 4, Some(&codebooks)).expect("encode");
    let layout = uq_payload_layout_for(&[1, COLS as u64], dtype).expect("layout");
    let mut dst = vec![0f32; COLS];
    decode_uq_row(&payload, &layout, 0, COLS, &mut dst).expect("decode");
    for i in 0..COLS {
        assert!(
            (f64::from(dst[i]) - f64::from(src[i])).abs() <= 0.51,
            "elem {i}: got {} want {}",
            dst[i],
            src[i]
        );
    }
    let (_, payload2) = encode_uq_tensor(&src, ROWS, COLS, 4, Some(&codebooks)).expect("encode");
    assert_eq!(payload, payload2, "encode not deterministic");
}

#[test]
fn uq_dtype_for_bits_mapping() {
    for bits in 2u32..=8 {
        let dtype = uq_dtype_for_bits(bits).expect("dtype");
        assert_eq!(uq_bits(dtype), Some(bits));
    }
    assert!(uq_dtype_for_bits(1).is_err());
    assert!(uq_dtype_for_bits(9).is_err());
}

// ---------------------------------------------------------------- q*/k*

#[test]
fn encode_q_tensor_layout_and_range() {
    const ROWS: usize = 16;
    const COLS: usize = 200;
    let src = synthetic_weights(ROWS, COLS, 2);
    for bits in [4u32, 8] {
        let payload = encode_q_tensor(&src, ROWS, COLS, bits).expect("encode");
        let dtype = mcf::q_dtype_for_bits(bits).expect("dtype");
        let want = quant_payload_size(&[ROWS as u64, COLS as u64], dtype).expect("size");
        assert_eq!(payload.len() as u64, want);

        let blocks_per_row = COLS.div_ceil(32);
        let data_off = align64((ROWS * blocks_per_row * 2) as u64) as usize;
        let (lo, hi) = mcf::quant_code_range(bits);
        let block_bytes = (32 * bits / 8) as usize;
        let mut saw_lo = false;
        for block in 0..ROWS * blocks_per_row {
            let codes = unpack_codes(&payload[data_off + block * block_bytes..], bits);
            let valid = 32.min(COLS - (block % blocks_per_row) * 32);
            for (i, code) in codes.iter().enumerate() {
                assert!(i32::from(*code) >= lo && i32::from(*code) <= hi);
                if i >= valid {
                    assert_eq!(*code, 0, "padding code must be zero");
                }
                saw_lo |= i32::from(*code) == lo;
            }
        }
        assert!(saw_lo, "bits={bits}: most negative code never used");
    }
}

#[test]
fn encode_k_tensor_uses_full_sub_scale_range() {
    const ROWS: usize = 8;
    const COLS: usize = 512;
    let src = synthetic_weights(ROWS, COLS, 3);
    for bits in [2u32, 3, 4, 6] {
        let payload = encode_k_tensor(&src, ROWS, COLS, bits).expect("encode");
        let dtype = mcf::k_dtype_for_bits(bits).expect("dtype");
        let want = quant_payload_size(&[ROWS as u64, COLS as u64], dtype).expect("size");
        assert_eq!(payload.len() as u64, want);

        let blocks_per_row = COLS / 32;
        let sub_off = align64((ROWS * blocks_per_row.div_ceil(8) * 2) as u64) as usize;
        let mut max_u = 0u8;
        for &u in &payload[sub_off..sub_off + ROWS * blocks_per_row] {
            assert!(u <= 63, "sub-scale exceeds 6 bits");
            max_u = max_u.max(u);
        }
        assert!(
            max_u >= 60,
            "bits={bits}: largest sub-scale {max_u}, want near 63"
        );
    }
}

#[test]
fn encode_is_deterministic_and_handles_zero_tensor() {
    const ROWS: usize = 33;
    const COLS: usize = 96;
    let src = synthetic_weights(ROWS, COLS, 4);
    let q1 = encode_q_tensor(&src, ROWS, COLS, 4).expect("q");
    let q2 = encode_q_tensor(&src, ROWS, COLS, 4).expect("q");
    let k1 = encode_k_tensor(&src, ROWS, COLS, 3).expect("k");
    let k2 = encode_k_tensor(&src, ROWS, COLS, 3).expect("k");
    assert_eq!(q1, q2);
    assert_eq!(k1, k2);

    let zeros = vec![0f32; 4 * 64];
    let q = encode_q_tensor(&zeros, 4, 64, 4).expect("q");
    let k = encode_k_tensor(&zeros, 4, 64, 4).expect("k");
    assert!(q.iter().all(|byte| *byte == 0));
    assert!(k.iter().all(|byte| *byte == 0));
}

#[test]
fn encode_rejects_bad_input() {
    let mut src = vec![0f32; 64];
    src[5] = f32::NAN;
    assert!(encode_q_tensor(&src, 2, 32, 4).is_err());
    assert!(encode_k_tensor(&[0f32; 10], 2, 32, 4).is_err());
    assert!(encode_k_tensor(&[0f32; 64], 2, 32, 5).is_err());
    assert!(encode_q_tensor(&[0f32; 64], 2, 32, 6).is_err());
    assert!(encode_q_tensor(&[0f32; 64], 0, 32, 4).is_err());
    assert!(encode_q_tensor(&[0f32; 64], 2, 32, 4).is_ok());
}

#[test]
fn quant_payload_sizes() {
    assert_eq!(quant_payload_size(&[2, 64], DType::Q8).expect("q8"), 192);
    assert_eq!(quant_payload_size(&[2, 64], DType::Q4).expect("q4"), 128);
    assert_eq!(quant_payload_size(&[2, 64], DType::K4).expect("k4"), 192);
    assert_eq!(quant_payload_size(&[1, 64], DType::UQ4).expect("uq4"), 160);
    assert_eq!(
        quant_payload_size(&[1, 64], DType(0x0052)).expect("gq4"),
        96
    );
    assert!(quant_payload_size(&[1, 64], DType::F32).is_err());
    assert_eq!(
        quant_payload_size(&[2, 1, 64], DType::Q4).expect("rank3 q4"),
        128
    );
    assert!(quant_payload_size(&[1, 1, 64, 4], DType::Q4).is_err());
    assert!(quant_payload_size(&[0, 64], DType::Q4).is_err());

    assert!(DType::INT8.requires_aligned64());
    assert!(DType::INT4.requires_aligned64());
    assert_eq!(
        quant_payload_size(&[2, 64], DType::INT8).expect("int8"),
        64 + 128
    );
    assert_eq!(
        quant_payload_size(&[100], DType::INT8).expect("1d int8"),
        64 + 100
    );
    assert_eq!(
        quant_payload_size(&[2, 64], DType::INT4).expect("int4"),
        64 + 64
    );
    assert_eq!(
        quant_payload_size(&[3, 5], DType::INT4).expect("odd int4"),
        64 + 8
    );
    assert_eq!(
        expected_tensor_size(&[3, 5], DType::INT4).expect("expected odd int4"),
        64 + 8
    );
    assert!(quant_payload_size(&[0, 64], DType::INT8).is_err());
    assert!(quant_payload_size(&[u64::MAX, 2], DType::INT8).is_err());
}

// ---------------------------------------------------------------- QuantInfo

fn q4_record() -> QuantRecord {
    QuantRecord {
        tensor_index: 0,
        method: DType::Q4.0 as u8,
        domain: QuantDomain::Weights as u8,
        block_size: QUANT_BLOCK_SIZE as u16,
        super_size: 0,
        min_clip: -1.0,
        max_clip: 1.0,
    }
}

#[test]
fn quant_info_round_trip_and_validation() {
    let record = q4_record();
    let bytes = mcf::encode_quant_info_section(&[record]).expect("encode");
    let info = mcf::QuantInfo::parse(&bytes).expect("parse");
    assert_eq!(info.count(), 1);
    assert_eq!(info.record(0).expect("record"), record);
    assert!(info.record(1).is_err());

    let mut bad = record;
    bad.super_size = 256;
    assert!(validate_quant_record(&bad).is_err());
    assert!(mcf::encode_quant_info_section(&[bad]).is_err());

    let mut bad = record;
    bad.domain = 2;
    assert!(mcf::encode_quant_info_section(&[bad]).is_err());

    let mut int8 = record;
    int8.method = DType::INT8.0 as u8;
    int8.domain = QuantDomain::Activations as u8;
    int8.block_size = 0;
    int8.super_size = 0;
    assert!(validate_quant_record(&int8).is_ok());

    let mut k = record;
    k.method = DType::K4.0 as u8;
    k.super_size = QUANT_SUPER_SIZE as u16;
    assert!(validate_quant_record(&k).is_ok());

    assert!(mcf::encode_quant_info_section(&[]).is_ok());
    let empty = mcf::encode_quant_info_section(&[]).expect("encode");
    assert_eq!(mcf::QuantInfo::parse(&empty).expect("parse").count(), 0);
}

#[test]
fn quant_info_rejects_corrupt_input() {
    let good = mcf::encode_quant_info_section(&[q4_record()]).expect("encode");

    let mut reserved = good.clone();
    reserved[18] = 1;
    assert!(matches!(
        mcf::QuantInfo::parse(&reserved),
        Err(McfError::Corrupt(_))
    ));

    let mut domain = good.clone();
    domain[13] = 2;
    assert!(mcf::QuantInfo::parse(&domain).is_err());

    let mut version = good.clone();
    version[0] = 2;
    assert!(matches!(
        mcf::QuantInfo::parse(&version),
        Err(McfError::UnsupportedMinor(2))
    ));

    let mut non_quant_unknown = good.clone();
    non_quant_unknown[12] = DType::UNKNOWN.0 as u8;
    assert!(matches!(
        QuantInfo::parse(&non_quant_unknown),
        Err(McfError::Corrupt(_))
    ));

    let mut non_quant_f32 = good.clone();
    non_quant_f32[12] = DType::F32.0 as u8;
    assert!(matches!(
        QuantInfo::parse(&non_quant_f32),
        Err(McfError::Corrupt(_))
    ));

    // Invalid geometry for a known method is still rejected on read.
    let mut bad_q4_block = good.clone();
    bad_q4_block[14..16].copy_from_slice(&64u16.to_le_bytes());
    assert!(matches!(
        QuantInfo::parse(&bad_q4_block),
        Err(McfError::Corrupt(_))
    ));

    assert!(QuantInfo::parse(&good[..7]).is_err());
    assert!(QuantInfo::parse(&good[..good.len() - 1]).is_err());

    let mut count_overflow = good.clone();
    count_overflow[4..8].copy_from_slice(&u32::MAX.to_le_bytes());
    assert!(QuantInfo::parse(&count_overflow).is_err());
}

fn raw_quant_info_bytes(records: &[QuantRecord]) -> Vec<u8> {
    let mut out = vec![0u8; 8 + records.len() * 24];
    out[0..4].copy_from_slice(&QUANT_INFO_VERSION.to_le_bytes());
    out[4..8].copy_from_slice(&(records.len() as u32).to_le_bytes());
    for (i, rec) in records.iter().enumerate() {
        let base = 8 + i * 24;
        out[base..base + 4].copy_from_slice(&rec.tensor_index.to_le_bytes());
        out[base + 4] = rec.method;
        out[base + 5] = rec.domain;
        out[base + 6..base + 8].copy_from_slice(&rec.block_size.to_le_bytes());
        out[base + 8..base + 10].copy_from_slice(&rec.super_size.to_le_bytes());
        out[base + 16..base + 20].copy_from_slice(&rec.min_clip.to_le_bytes());
        out[base + 20..base + 24].copy_from_slice(&rec.max_clip.to_le_bytes());
    }
    out
}

#[test]
fn quant_info_tolerates_unknown_future_method_on_read_but_rejects_on_write() {
    let future_rec = QuantRecord {
        tensor_index: 0,
        method: 0xC5,
        domain: QuantDomain::Weights as u8,
        block_size: 128,
        super_size: 512,
        min_clip: -2.0,
        max_clip: 2.0,
    };

    // Writers and strict record validation still reject unknown methods.
    assert!(validate_quant_record(&future_rec).is_err());
    assert!(encode_quant_info_section(&[future_rec]).is_err());

    // Readers tolerate unknown future methods when structural checks pass.
    let raw = raw_quant_info_bytes(&[future_rec]);
    let parsed = QuantInfo::parse(&raw).expect("unknown future method tolerated on read");
    assert_eq!(parsed.count(), 1);
    assert_eq!(parsed.record(0).expect("record"), future_rec);

    // Structural invariants still hold for unknown methods.
    let mut bad_reserved = raw.clone();
    bad_reserved[8 + 10] = 0x01;
    assert!(matches!(
        QuantInfo::parse(&bad_reserved),
        Err(McfError::Corrupt(_))
    ));

    let dup = raw_quant_info_bytes(&[future_rec, future_rec]);
    assert!(matches!(QuantInfo::parse(&dup), Err(McfError::Corrupt(_))));

    let mut bad_domain = future_rec;
    bad_domain.domain = 2;
    assert!(matches!(
        QuantInfo::parse(&raw_quant_info_bytes(&[bad_domain])),
        Err(McfError::Corrupt(_))
    ));

    let mut non_finite = future_rec;
    non_finite.max_clip = f32::INFINITY;
    assert!(matches!(
        QuantInfo::parse(&raw_quant_info_bytes(&[non_finite])),
        Err(McfError::Corrupt(_))
    ));

    let mut trailing = raw.clone();
    trailing.push(0);
    assert!(matches!(
        QuantInfo::parse(&trailing),
        Err(McfError::Corrupt(_))
    ));

    // Full container validation accepts a future-dtype tensor with matching
    // QuantInfo method and rejects a dtype/method mismatch.
    let build_future_container = |tensor_dtype: DType| -> File {
        let mut writer = Writer::new(std::io::Cursor::new(Vec::new())).expect("writer");
        let mut td = writer
            .begin_section(SectionType::TENSOR_DATA, 1)
            .expect("begin data");
        td.align(64).expect("align");
        let off = td.current_abs_offset().expect("off");
        td.write_all(&[0u8; 96]).expect("write");
        td.end().expect("end");
        let idx = encode_tensor_index_section(&[TensorIndexRecord {
            name: "future.weight".to_string(),
            dtype: tensor_dtype,
            shape: vec![4, 32],
            shard_index: 0,
            data_off: off,
            data_size: 96,
        }])
        .expect("encode index");
        writer
            .write_section(SectionType::TENSOR_INDEX, TENSOR_INDEX_VERSION, &idx)
            .expect("write index");
        writer
            .write_section(SectionType::QUANT_INFO, QUANT_INFO_VERSION, &raw)
            .expect("write quant");
        writer.finalise().expect("finalise");
        File::from_bytes(writer.into_inner().into_inner()).expect("open")
    };

    let matching = build_future_container(DType(0x00C5));
    let idx_bytes = matching
        .section_data(matching.section(SectionType::TENSOR_INDEX).unwrap())
        .unwrap();
    let idx = TensorIndex::parse(idx_bytes).unwrap();
    validate_tensor_store(&matching, &idx).expect("matching future method validates");

    let mismatched = build_future_container(DType(0x00C6));
    let idx_bytes = mismatched
        .section_data(mismatched.section(SectionType::TENSOR_INDEX).unwrap())
        .unwrap();
    let idx = TensorIndex::parse(idx_bytes).unwrap();
    let err = validate_tensor_store(&mismatched, &idx).expect_err("mismatched method rejected");
    assert!(err.to_string().contains("does not match"), "{err}");
}

fn build_int_container(
    dtype: DType,
    shape: Vec<u64>,
    payload_size: u64,
    flags: u64,
    align_payload: bool,
    domain: Option<QuantDomain>,
) -> File {
    let mut writer = Writer::new(std::io::Cursor::new(Vec::new())).expect("writer");
    if flags != 0 {
        writer.add_flags(flags).expect("flags");
    }
    let mut td = writer
        .begin_section(SectionType::TENSOR_DATA, 1)
        .expect("begin data");
    td.align(64).expect("align64");
    if !align_payload {
        td.write_all(&[0u8; 8]).expect("misalign");
    }
    let off = td.current_abs_offset().expect("off");
    td.write_all(&vec![0u8; payload_size as usize])
        .expect("write payload");
    td.end().expect("end data");

    let idx = encode_tensor_index_section(&[TensorIndexRecord {
        name: "act".to_string(),
        dtype,
        shape,
        shard_index: 0,
        data_off: off,
        data_size: payload_size,
    }])
    .expect("encode index");
    writer
        .write_section(SectionType::TENSOR_INDEX, TENSOR_INDEX_VERSION, &idx)
        .expect("write index");
    if let Some(domain) = domain {
        let qbytes = encode_quant_info_section(&[QuantRecord {
            tensor_index: 0,
            method: dtype.0 as u8,
            domain: domain as u8,
            block_size: 0,
            super_size: 0,
            min_clip: -1.0,
            max_clip: 1.0,
        }])
        .expect("encode quant");
        writer
            .write_section(SectionType::QUANT_INFO, QUANT_INFO_VERSION, &qbytes)
            .expect("write quant");
    }
    writer.finalise().expect("finalise");
    File::from_bytes(writer.into_inner().into_inner()).expect("open")
}

#[test]
fn validate_tensor_store_enforces_int8_and_int4_layout_and_alignment() {
    let cases = [
        (DType::INT8, vec![2u64, 37], 74u64),
        (DType::INT8, vec![19u64], 19u64),
        (DType::INT4, vec![2u64, 37], 37u64),
        (DType::INT4, vec![3u64, 5], 8u64),
    ];

    for (dtype, shape, data_bytes) in cases {
        let weights_size = 64 + data_bytes;
        let act_size = 128 + data_bytes;

        // DomainWeights with matching QuantInfo passes; Activations size rejected.
        let file = build_int_container(
            dtype,
            shape.clone(),
            weights_size,
            FLAG_TENSOR_DATA_ALIGNED64,
            true,
            Some(QuantDomain::Weights),
        );
        let idx = TensorIndex::parse(
            file.section_data(file.section(SectionType::TENSOR_INDEX).unwrap())
                .unwrap(),
        )
        .unwrap();
        validate_tensor_store(&file, &idx).expect("weights int* valid");

        let wrong_for_weights = build_int_container(
            dtype,
            shape.clone(),
            act_size,
            FLAG_TENSOR_DATA_ALIGNED64,
            true,
            Some(QuantDomain::Weights),
        );
        let idx = TensorIndex::parse(
            wrong_for_weights
                .section_data(
                    wrong_for_weights
                        .section(SectionType::TENSOR_INDEX)
                        .unwrap(),
                )
                .unwrap(),
        )
        .unwrap();
        let err = validate_tensor_store(&wrong_for_weights, &idx)
            .expect_err("activations size must fail under DomainWeights");
        assert!(err.to_string().contains("size mismatch"), "{err}");

        // DomainActivations with matching QuantInfo passes; Weights size rejected.
        let file = build_int_container(
            dtype,
            shape.clone(),
            act_size,
            FLAG_TENSOR_DATA_ALIGNED64,
            true,
            Some(QuantDomain::Activations),
        );
        let idx = TensorIndex::parse(
            file.section_data(file.section(SectionType::TENSOR_INDEX).unwrap())
                .unwrap(),
        )
        .unwrap();
        validate_tensor_store(&file, &idx).expect("activations int* valid");

        let wrong_for_act = build_int_container(
            dtype,
            shape.clone(),
            weights_size,
            FLAG_TENSOR_DATA_ALIGNED64,
            true,
            Some(QuantDomain::Activations),
        );
        let idx = TensorIndex::parse(
            wrong_for_act
                .section_data(wrong_for_act.section(SectionType::TENSOR_INDEX).unwrap())
                .unwrap(),
        )
        .unwrap();
        let err = validate_tensor_store(&wrong_for_act, &idx)
            .expect_err("weights size must fail under DomainActivations");
        assert!(err.to_string().contains("size mismatch"), "{err}");

        // Without QuantInfo, either valid domain size passes, other sizes fail.
        for valid_size in [weights_size, act_size] {
            let file = build_int_container(
                dtype,
                shape.clone(),
                valid_size,
                FLAG_TENSOR_DATA_ALIGNED64,
                true,
                None,
            );
            let idx = TensorIndex::parse(
                file.section_data(file.section(SectionType::TENSOR_INDEX).unwrap())
                    .unwrap(),
            )
            .unwrap();
            validate_tensor_store(&file, &idx).expect("int* without quantinfo valid");
        }
        let bad_size = build_int_container(
            dtype,
            shape.clone(),
            weights_size + 1,
            FLAG_TENSOR_DATA_ALIGNED64,
            true,
            None,
        );
        let idx = TensorIndex::parse(
            bad_size
                .section_data(bad_size.section(SectionType::TENSOR_INDEX).unwrap())
                .unwrap(),
        )
        .unwrap();
        assert!(validate_tensor_store(&bad_size, &idx).is_err());

        // Missing FLAG_TENSOR_DATA_ALIGNED64 is rejected.
        let missing_flag = build_int_container(
            dtype,
            shape.clone(),
            act_size,
            0,
            true,
            Some(QuantDomain::Activations),
        );
        let idx = TensorIndex::parse(
            missing_flag
                .section_data(missing_flag.section(SectionType::TENSOR_INDEX).unwrap())
                .unwrap(),
        )
        .unwrap();
        let err = validate_tensor_store(&missing_flag, &idx).expect_err("missing flag rejected");
        assert!(err.to_string().contains("FlagTensorDataAligned64"), "{err}");

        // Misaligned payload offset is rejected.
        let misaligned = build_int_container(
            dtype,
            shape,
            act_size,
            FLAG_TENSOR_DATA_ALIGNED64,
            false,
            Some(QuantDomain::Activations),
        );
        let idx = TensorIndex::parse(
            misaligned
                .section_data(misaligned.section(SectionType::TENSOR_INDEX).unwrap())
                .unwrap(),
        )
        .unwrap();
        let err = validate_tensor_store(&misaligned, &idx).expect_err("misaligned rejected");
        assert!(err.to_string().contains("64-byte aligned"), "{err}");
    }
}

// ---------------------------------------------------------------- audio tokenizer

#[test]
fn audio_tokenizer_round_trip() {
    let config = br#"{"model_type":"liquid_codec","fsq_levels":[8,7,6,6]}"#;
    let safetensors = b"\x08\x00\x00\x00\x00\x00\x00\x00{}fake safetensors payload";
    let blob = mcf::encode_audio_tokenizer_section(config, safetensors);
    assert_eq!(
        blob.len(),
        mcf::AUDIO_TOKENIZER_HEADER_SIZE + config.len() + safetensors.len()
    );
    assert_eq!(
        u32::from_le_bytes(blob[0..4].try_into().expect("magic")),
        mcf::AUDIO_TOKENIZER_MAGIC
    );
    assert_eq!(
        u32::from_le_bytes(blob[4..8].try_into().expect("version")),
        mcf::AUDIO_TOKENIZER_VERSION
    );
    let decoded = mcf::decode_audio_tokenizer_section(&blob).expect("decode");
    assert_eq!(decoded.config_json, config);
    assert_eq!(decoded.safetensors, safetensors);
}

#[test]
fn audio_tokenizer_errors() {
    let good = mcf::encode_audio_tokenizer_section(b"{}", b"st-bytes");
    let cases: Vec<(&str, Vec<u8>)> = vec![
        ("empty", Vec::new()),
        (
            "short header",
            good[..mcf::AUDIO_TOKENIZER_HEADER_SIZE - 1].to_vec(),
        ),
        ("bad magic", {
            let mut bytes = good.clone();
            bytes[0..4].copy_from_slice(&0xDEAD_BEEFu32.to_le_bytes());
            bytes
        }),
        ("bad version", {
            let mut bytes = good.clone();
            bytes[4..8].copy_from_slice(&99u32.to_le_bytes());
            bytes
        }),
        (
            "truncated config",
            good[..mcf::AUDIO_TOKENIZER_HEADER_SIZE + 1].to_vec(),
        ),
        ("truncated safetensors", good[..good.len() - 1].to_vec()),
        ("huge config size", {
            let mut bytes = good.clone();
            bytes[8..16].copy_from_slice(&0xFFFF_FFFF_FFFF_FFF0u64.to_le_bytes());
            bytes
        }),
        ("huge safetensors size", {
            let mut bytes = good.clone();
            bytes[16..24].copy_from_slice(&(1u64 << 62).to_le_bytes());
            bytes
        }),
        ("sizes overflow", {
            let mut bytes = good.clone();
            bytes[8..16].copy_from_slice(&(1u64 << 62).to_le_bytes());
            bytes[16..24].copy_from_slice(&(1u64 << 62).to_le_bytes());
            bytes
        }),
    ];
    for (name, data) in cases {
        let err = mcf::decode_audio_tokenizer_section(&data).expect_err(name);
        assert!(err.to_string().contains("audio_tokenizer"), "{name}: {err}");
    }
}

// ---------------------------------------------------------------- ModelInfo

#[test]
fn model_info_rejects_invalid_extras() {
    use mcf::{Arch, ExtrasValue, ModelInfo};
    let mut info = ModelInfo {
        arch: Arch::LLAMA,
        ..ModelInfo::default()
    };
    info.extras
        .insert("nan".to_string(), ExtrasValue::F32(f32::NAN));
    assert!(mcf::encode_model_info(&info).is_err());

    let mut info = ModelInfo {
        arch: Arch::LLAMA,
        ..ModelInfo::default()
    };
    info.extras.insert(String::new(), ExtrasValue::U32(1));
    assert!(mcf::encode_model_info(&info).is_err());

    let mut info = ModelInfo {
        arch: Arch::LLAMA,
        ..ModelInfo::default()
    };
    info.extras.insert("skip".to_string(), ExtrasValue::Nil);
    let with_skip = mcf::encode_model_info(&info).expect("encode");
    info.extras.clear();
    let without = mcf::encode_model_info(&info).expect("encode");
    // The key blob is written before the `nil` case skips the entry, so the
    // payload grows by the blob and no KV row is emitted.
    assert_eq!(with_skip.len(), without.len() + 8);
}
