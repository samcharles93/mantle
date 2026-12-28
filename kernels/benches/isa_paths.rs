//! Decode matvec and prefill GEMM hot paths per weight format, one line per
//! case: `label<TAB>microseconds`. Run it twice, with and without
//! `MANTLE_NO_AVX512=1`, to compare the 512-bit paths with the 256-bit ones in
//! the same binary.
//!
//! The single-thread cases keep the weights cache-resident so they time the
//! arithmetic. The all-thread decode cases walk `COPIES` distinct matrices so
//! they time what decode pays: the memory stream.
//!
//! ```sh
//! cargo bench -p mantle-kernels --bench isa_paths
//! MANTLE_NO_AVX512=1 cargo bench -p mantle-kernels --bench isa_paths
//! ```

use std::hint::black_box;
use std::time::Instant;

use mantle_kernels::gemm::layout::{QuantLayout, quant_layout};
use mantle_kernels::gemm::quant::{
    Packed4x8Ref, QuantCacheRef, QuantMat, build_packed4x8, build_quant_cache, matmat_quant,
    matmat_quant_serial,
};
use mantle_kernels::quant::{
    Aq4Weights, BLOCK, DecodedWeights, NQ4_BLOCK_BYTES, Nq4Weights, Q8Weights, QuantVec, TcWeights,
    TqWeights, WScales, matvec_cached, nq4_planes,
};
use mantle_kernels::{bf16, parallel};

const COPIES: usize = 12;
const DEC_ROWS: usize = 4096;
const COLS: usize = 2048;
const PREFILL_N: usize = 32;

fn best_of<F: FnMut()>(iters: usize, mut f: F) -> f64 {
    for _ in 0..iters / 5 + 1 {
        f();
    }
    let mut best = f64::MAX;
    for _ in 0..7 {
        let start = Instant::now();
        for _ in 0..iters {
            f();
        }
        best = best.min(start.elapsed().as_secs_f64() / iters as f64);
    }
    best
}

fn emit(label: &str, secs: f64) {
    println!("{label}\t{:.2}", secs * 1e6);
}

fn view<'a>(
    dtype: mcf::DType,
    p: &'a [u8],
    layout: &QuantLayout,
    rows: usize,
) -> DecodedWeights<'a> {
    let bpr = layout.blocks_per_row;
    let scales = &p[layout.scale_off..layout.scale_off + rows * layout.groups_per_row * 2];
    let bps = layout.group / BLOCK;
    if dtype == mcf::DType::Q8 {
        let q = &p[layout.data_off..layout.data_off + rows * bpr * BLOCK];
        // SAFETY: i8 and u8 share size and alignment; the region is in range.
        let q = unsafe { std::slice::from_raw_parts(q.as_ptr().cast::<i8>(), q.len()) };
        let s = &p[layout.scale_off..layout.scale_off + rows * bpr * 2];
        // SAFETY: the scale region is 2-byte aligned for this payload.
        let s = unsafe { std::slice::from_raw_parts(s.as_ptr().cast::<u16>(), rows * bpr) };
        return DecodedWeights::Q8(Q8Weights { q, scales: s });
    }
    if dtype.is_nq() {
        return DecodedWeights::Nq4(Nq4Weights {
            data: &p[layout.data_off..layout.data_off + rows * bpr * NQ4_BLOCK_BYTES],
            scales,
            groups_per_row: layout.groups_per_row,
            blocks_per_group: bps,
        });
    }
    if dtype.is_tq() {
        let supers = bpr.div_ceil(8);
        return DecodedWeights::Tq(TqWeights {
            data: &p[layout.data_off..layout.data_off + rows * supers * mcf::TQ_SUPER_BYTES],
            scales,
            groups_per_row: layout.groups_per_row,
            blocks_per_group: bps,
            supers_per_row: supers,
        });
    }
    if dtype.is_tc() {
        let (bits, _) = mcf::tc_params(dtype).expect("tc params");
        let b64 = COLS / 64;
        return DecodedWeights::Tc(TcWeights {
            data: &p[layout.data_off..],
            scales,
            bits,
            blocks64_per_row: b64,
            groups_per_row: layout.groups_per_row,
            blocks_per_group: bps,
        });
    }
    let aq = mcf::aq_payload_layout_for(&[rows as u64, COLS as u64], dtype).expect("aq layout");
    DecodedWeights::Aq4(Aq4Weights::from_payload(p, &aq).expect("aq view"))
}

fn decode_case(name: &str, dtype: mcf::DType, raw: Vec<u8>) {
    let rows = DEC_ROWS;
    let bpr = COLS / BLOCK;
    let layout = quant_layout(rows, COLS, dtype, raw.len()).expect("layout");
    let q16: Vec<i16> = (0..COLS).map(|i| ((i * 37 % 255) as i16) - 127).collect();
    let xs: Vec<f32> = (0..bpr).map(|i| 0.001 + i as f32 * 1e-6).collect();
    let x = QuantVec {
        q16: &q16,
        scales: &xs,
    };
    let planes = nq4_planes(&x, bpr);
    let pref = planes.as_ref().map(|p| p.as_ref_planes());
    let one = view(dtype, &raw, &layout, rows);
    let mut out = vec![0.0f32; rows];
    emit(
        &format!("decode1t {name}"),
        best_of(30, || {
            one.matvec_prepared(black_box(&mut out), bpr, &x, COLS, pref)
        }),
    );

    let copies: Vec<Vec<u8>> = (0..COPIES).map(|_| raw.clone()).collect();
    let views: Vec<DecodedWeights<'_>> = copies
        .iter()
        .map(|p| view(dtype, p, &layout, rows))
        .collect();
    emit(
        &format!("decodeMT-streamed {name}"),
        best_of(4, || {
            for v in &views {
                parallel::quant_matvec_decoded(black_box(&mut out), v, bpr, &x, COLS);
            }
        }) / COPIES as f64,
    );
}

fn prefill_case(name: &str, dtype: mcf::DType, raw: &[u8], repack: bool, cache: bool) {
    let rows = DEC_ROWS;
    let x: Vec<f32> = (0..PREFILL_N * COLS)
        .map(|i| ((i * 7919) % 2003) as f32 / 1001.0 - 1.0)
        .collect();
    let mut w = QuantMat {
        rows,
        cols: COLS,
        dtype,
        raw,
        cache: None,
        packed4x8: None,
    };
    let built4 = if repack {
        build_packed4x8(&w).ok()
    } else {
        None
    };
    if let Some(b) = built4.as_ref() {
        w.packed4x8 = Some(Packed4x8Ref {
            data: &b.data,
            groups: b.groups,
            blocks_per_row: b.blocks_per_row,
        });
    }
    let built = if cache {
        build_quant_cache(&w).ok()
    } else {
        None
    };
    if let Some(b) = built.as_ref() {
        w.cache = Some(QuantCacheRef {
            q: &b.q,
            scales: &b.scales,
            blocks_per_row: b.blocks_per_row,
        });
    }
    if !mantle_kernels::gemm::quant::can_batch_quant(&w) {
        println!("prefill {name}\tskipped");
        return;
    }
    let mut dst = vec![0.0f32; PREFILL_N * rows];
    emit(
        &format!("prefill1t n{PREFILL_N} {name}"),
        best_of(2, || {
            matmat_quant_serial(black_box(&mut dst), &w, &x, PREFILL_N)
        }),
    );
    emit(
        &format!("prefillMT n{PREFILL_N} {name}"),
        best_of(4, || matmat_quant(black_box(&mut dst), &w, &x, PREFILL_N)),
    );
}

fn main() {
    let src: Vec<f32> = (0..DEC_ROWS * COLS)
        .map(|i| ((i as u64).wrapping_mul(0x9e37_79b9_7f4a_7c15) >> 40) as f32 / 8e6 - 1.0)
        .collect();
    let rows = DEC_ROWS;

    let q8 = mcf::encode_q_tensor(&src, rows, COLS, 8).expect("q8");
    let (nq, nq4) = mcf::encode_nq_tensor(&src, rows, COLS, 32).expect("nq4");
    let (tq, tq2) = mcf::encode_tq_tensor(&src, rows, COLS, 128).expect("tq");
    let (tc2d, tc2) = mcf::encode_tc_tensor(&src, rows, COLS, 2, 128).expect("tc2");
    let (tc3d, tc3) = mcf::encode_tc_tensor(&src, rows, COLS, 3, 128).expect("tc3");
    let aqo = mcf::aq_dtype(mcf::AqForm::Offset);
    let aqm = mcf::aq_dtype(mcf::AqForm::Min);
    let aq_o = mcf::encode_aq_tensor(&src, rows, COLS, aqo).expect("aq4");
    let aq_m = mcf::encode_aq_tensor(&src, rows, COLS, aqm).expect("aq4m");
    let k4 = mcf::encode_k_tensor(&src, rows, COLS, 4).expect("k4");
    let k6 = mcf::encode_k_tensor(&src, rows, COLS, 6).expect("k6");

    // Int8-cache decode (matvec_cached) for the formats that keep a resident copy.
    {
        let w = QuantMat {
            rows,
            cols: COLS,
            dtype: mcf::DType::Q8,
            raw: &q8,
            cache: None,
            packed4x8: None,
        };
        let c = build_quant_cache(&w).expect("cache");
        let bpr = COLS / BLOCK;
        let q16: Vec<i16> = (0..COLS).map(|i| ((i * 37 % 255) as i16) - 127).collect();
        let xs: Vec<f32> = (0..bpr).map(|i| 0.001 + i as f32 * 1e-6).collect();
        let x = QuantVec {
            q16: &q16,
            scales: &xs,
        };
        let mut out = vec![0.0f32; rows];
        emit(
            "decode1t int8-cache",
            best_of(30, || {
                matvec_cached(
                    black_box(&mut out),
                    &c.q,
                    WScales::F32(&c.scales),
                    bpr,
                    &x,
                    COLS,
                )
            }),
        );
    }

    decode_case("q8", mcf::DType::Q8, q8.clone());
    decode_case("nq4", nq, nq4.clone());
    decode_case("tq", tq, tq2.clone());
    decode_case("tc2", tc2d, tc2.clone());
    decode_case("tc3", tc3d, tc3.clone());
    decode_case("aq4", aqo, aq_o.clone());
    decode_case("aq4m", aqm, aq_m.clone());

    prefill_case("q8", mcf::DType::Q8, &q8, false, false);
    prefill_case("q8-cache", mcf::DType::Q8, &q8, false, true);
    prefill_case("k4-repack", mcf::DType::K4, &k4, true, false);
    prefill_case("k6", mcf::DType::K6, &k6, false, false);
    prefill_case("nq4", nq, &nq4, false, false);
    prefill_case("tq", tq, &tq2, false, false);
    prefill_case("tc2", tc2d, &tc2, false, false);
    prefill_case("tc3", tc3d, &tc3, false, false);
    prefill_case("aq4", aqo, &aq_o, false, false);
    prefill_case("aq4m", aqm, &aq_m, false, false);

    // BF16 matvec: bandwidth-bound, kept to show the memory ceiling.
    let raw16: Vec<u16> = src.iter().map(|v| (v.to_bits() >> 16) as u16).collect();
    let xf: Vec<f32> = (0..COLS).map(|i| i as f32 * 1e-3).collect();
    let mut out = vec![0.0f32; 512];
    emit(
        "decode1t bf16 (512 rows)",
        best_of(60, || {
            bf16::matvec(black_box(&mut out), &raw16[..512 * COLS], COLS, COLS, &xf)
        }),
    );
}
