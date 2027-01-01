//! The tensor-core quant GEMM over shapes that leave partial tiles.
//!
//! Weight rows that are not a multiple of the 64-row tile, activation counts
//! that leave a short last tile of every width the launcher picks, and a block
//! count that is odd (so the last k-tile holds one block) each exercise a clamped
//! or zero-filled copy. The K4 weights go through the decode-in-registers path
//! and the cached int8 weights through the cp.async path; each runs with one
//! activation term and with two.
//!
//! The reference is the f64 product of the dequantised weights and the f32
//! activations. The kernel quantises activations to int8 per 32-block, so its
//! error is bounded by half a quantisation step per element, which gives each
//! output a bound of `sum_b max|x_b| / 254 * sum_k |w_k|`. A mis-indexed tile
//! lands far outside it; the control run compares against the product with the
//! activation rows rotated by one and must exceed the same bound.
//!
//! Batches of up to 32 activation rows take the few-row kernel for k4 and nq4,
//! which splits K across warps and reads the weights through per-warp rings.
//! Its shapes cover every column-group count, row counts off the 32-row tile,
//! block counts that leave a short last ring stage, and nq4 scale groups whose
//! per-row scale runs start at odd elements. Wider k4 and nq4 batches go to
//! whichever of the 64-row tile kernel, the 128-row wide kernel (32, 64, 96 or
//! 128 columns) or the few-row kernel the launcher's wave estimate favours;
//! the wide shapes are picked so that a 16-SM part runs each of them, and
//! every one leaves partial row and column tiles.
//!
//! Without a CUDA device the test prints why it skipped.

use mantle_cuda::{
    Cuda, DeviceBuffer, TableFormat, quant_batch_mma_supported, quant_matvec_cached_batch_mma_hilo,
    quant_matvec_k4_batch_mma_hilo, quant_matvec_table_batch_mma_hilo,
};

/// (weight rows, activation rows, columns). Columns of 1056 are 33 blocks.
const SHAPES: [(usize, usize, usize); 6] = [
    (130, 20, 1056),
    (1000, 33, 2560),
    (64, 100, 64),
    (257, 200, 1056),
    (192, 65, 96),
    (70, 400, 2048),
];

struct Lcg(u64);

impl Lcg {
    fn next(&mut self) -> u32 {
        self.0 = self
            .0
            .wrapping_mul(6364136223846793005)
            .wrapping_add(1442695040888963407);
        (self.0 >> 33) as u32
    }
}

fn device_or_skip() -> Option<Cuda> {
    match Cuda::new() {
        Ok(cuda) => Some(cuda),
        Err(error) if error.is_unavailable() => {
            println!("skipping quant gemm shapes: {error}");
            None
        }
        Err(error) => panic!("cuda: {error}"),
    }
}

/// f16 bits and value of `2^-shift`, a normal f16 for the shifts used here.
fn f16_pow2(shift: u32) -> (u16, f32) {
    (((15 - shift) as u16) << 10, 2f32.powi(-(shift as i32)))
}

struct Case {
    rows: usize,
    n: usize,
    cols: usize,
    /// Dequantised weights, row major.
    weights: Vec<f32>,
    x: Vec<f32>,
}

/// y[row n][weight row] in f64, with activation row `n` read from `x_row(n)`.
fn reference(case: &Case, x_row: impl Fn(usize) -> usize) -> Vec<f64> {
    let mut out = vec![0f64; case.n * case.rows];
    for n in 0..case.n {
        let x = &case.x[x_row(n) * case.cols..][..case.cols];
        for r in 0..case.rows {
            let w = &case.weights[r * case.cols..][..case.cols];
            out[n * case.rows + r] = w.iter().zip(x).map(|(w, x)| *w as f64 * *x as f64).sum();
        }
    }
    out
}

/// The per-output bound from the int8 activation quantisation.
fn bounds(case: &Case) -> Vec<f64> {
    let blocks = case.cols / 32;
    let mut out = vec![0f64; case.n * case.rows];
    for n in 0..case.n {
        let x = &case.x[n * case.cols..][..case.cols];
        for r in 0..case.rows {
            let w = &case.weights[r * case.cols..][..case.cols];
            let mut bound = 0f64;
            for b in 0..blocks {
                let max = x[b * 32..][..32].iter().fold(0f32, |m, v| m.max(v.abs())) as f64;
                let abs: f64 = w[b * 32..][..32].iter().map(|v| v.abs() as f64).sum();
                bound += max / 254.0 * abs;
            }
            out[n * case.rows + r] = bound * 1.05 + 1e-6;
        }
    }
    out
}

fn worst_ratio(got: &[f32], want: &[f64], bound: &[f64]) -> f64 {
    got.iter()
        .zip(want)
        .zip(bound)
        .map(|((g, w), b)| (*g as f64 - w).abs() / b)
        .fold(0.0, f64::max)
}

struct CaseData {
    k4_case: Case,
    int8: Vec<i8>,
    scales: Vec<f32>,
    packed: Vec<u8>,
    super_bits: Vec<u16>,
    sub_scales: Vec<u8>,
}

fn make_case(rng: &mut Lcg, rows: usize, n: usize, cols: usize) -> CaseData {
    let blocks = cols / 32;
    let super_blocks = blocks.div_ceil(8);
    // Cached int8 weights and their f32 block scales.
    let mut int8 = vec![0i8; rows * cols];
    let mut scales = vec![0f32; rows * blocks];
    // K4 weights: two's complement nibbles, low nibble first, f16 super-scales
    // (1 per 8 blocks) and 6-bit sub-scales (`u6 / 32.0`).
    let mut packed = vec![0u8; rows * cols / 2];
    let mut super_bits = vec![0u16; rows * super_blocks];
    let mut sub_scales = vec![0u8; rows * blocks];
    let mut k4_weights = vec![0f32; rows * cols];
    for r in 0..rows {
        let mut super_vals = vec![0f32; super_blocks];
        for sb in 0..super_blocks {
            let (bits, super_scale) = f16_pow2(4 + rng.next() % 4);
            super_bits[r * super_blocks + sb] = bits;
            super_vals[sb] = super_scale;
        }
        for b in 0..blocks {
            let (_, int8_scale) = f16_pow2(4 + rng.next() % 4);
            scales[r * blocks + b] = int8_scale;
            let u6 = (1 + rng.next() % 63) as u8;
            sub_scales[r * blocks + b] = u6;
            let k4_scale = super_vals[b / 8] * (u6 as f32 / 32.0);
            for k in 0..32 {
                let index = r * cols + b * 32 + k;
                let nibble = (rng.next() % 16) as u8;
                let signed = if nibble >= 8 {
                    nibble as i32 - 16
                } else {
                    nibble as i32
                };
                packed[index / 2] |= nibble << ((index & 1) * 4);
                k4_weights[index] = signed as f32 * k4_scale;
                let value = (rng.next() % 255) as i32 - 127;
                int8[index] = value as i8;
            }
        }
    }
    let x: Vec<f32> = (0..n * cols)
        .map(|_| ((rng.next() % 2001) as f32 - 1000.0) / 250.0)
        .collect();
    let k4_case = Case {
        rows,
        n,
        cols,
        weights: k4_weights,
        x,
    };
    CaseData {
        k4_case,
        int8,
        scales,
        packed,
        super_bits,
        sub_scales,
    }
}

fn run_case(cuda: &Cuda, rows: usize, n: usize, cols: usize, seed: u64) {
    let mut rng = Lcg(seed);
    let blocks = cols / 32;
    let super_blocks = blocks.div_ceil(8);
    let CaseData {
        k4_case,
        int8,
        scales,
        packed,
        super_bits,
        sub_scales,
    } = make_case(&mut rng, rows, n, cols);
    let q8_case = Case {
        rows,
        n,
        cols,
        weights: int8
            .iter()
            .enumerate()
            .map(|(i, v)| *v as f32 * scales[i / 32])
            .collect(),
        x: k4_case.x.clone(),
    };

    let x = cuda.alloc_from(&k4_case.x).unwrap();
    let k4 = cuda.alloc_u8(packed.len()).unwrap();
    k4.upload_u8(cuda, &packed).unwrap();
    let k4_supers = cuda.alloc_f16(rows * super_blocks).unwrap();
    k4_supers.upload_u16(cuda, &super_bits).unwrap();
    let k4_subs = cuda.alloc_u8(rows * blocks).unwrap();
    k4_subs.upload_u8(cuda, &sub_scales).unwrap();
    let q8 = cuda.alloc_i8(int8.len()).unwrap();
    q8.upload_i8(cuda, &int8).unwrap();
    let q8_scales = cuda.alloc_from(&scales).unwrap();

    for (name, case, two_term) in [
        ("k4", &k4_case, false),
        ("k4", &k4_case, true),
        ("cached", &q8_case, false),
        ("cached", &q8_case, true),
    ] {
        let mut xq = cuda.alloc_i8(n * cols).unwrap();
        let mut xsc = cuda.alloc_f32(n * blocks).unwrap();
        let mut xq2 = cuda.alloc_i8(n * cols).unwrap();
        let mut xsc2 = cuda.alloc_f32(n * blocks).unwrap();
        let mut y = cuda.alloc_f32(n * rows).unwrap();
        let (r2, s2): (Option<&mut DeviceBuffer>, Option<&mut DeviceBuffer>) = if two_term {
            (Some(&mut xq2), Some(&mut xsc2))
        } else {
            (None, None)
        };
        if name == "k4" {
            quant_matvec_k4_batch_mma_hilo(
                cuda, &k4, &k4_supers, &k4_subs, &x, &mut xq, &mut xsc, r2, s2, &mut y, rows, n,
                cols, blocks,
            )
            .unwrap();
        } else {
            quant_matvec_cached_batch_mma_hilo(
                cuda, &q8, &q8_scales, &x, &mut xq, &mut xsc, r2, s2, &mut y, rows, n, cols, blocks,
            )
            .unwrap();
        }
        let mut got = vec![0f32; n * rows];
        y.download(cuda, &mut got).unwrap();

        let want = reference(case, |n| n);
        let bound = bounds(case);
        let ratio = worst_ratio(&got, &want, &bound);
        let control = reference(case, |i| (i + 1) % n);
        let control_ratio = if n > 1 {
            worst_ratio(&got, &control, &bound)
        } else {
            f64::INFINITY
        };
        println!(
            "{name} {} term, {rows}x{n}x{cols}: worst error {ratio:.3} of bound, \
             rotated-rows control {control_ratio:.1}",
            if two_term { "two" } else { "one" }
        );
        assert!(
            ratio <= 1.0,
            "{name} {rows}x{n}x{cols} two_term={two_term}: error {ratio} of the quantisation bound"
        );
        assert!(
            control_ratio > 1.0,
            "{name} {rows}x{n}x{cols}: the control is inside the bound, so the check cannot tell"
        );
    }
}

#[test]
fn partial_tiles_stay_inside_the_quantisation_bound() {
    let Some(cuda) = device_or_skip() else {
        return;
    };
    if !quant_batch_mma_supported(&cuda) {
        println!(
            "skipping quant gemm shapes: device does not support sm_80+ tensor-core quant GEMM"
        );
        return;
    }
    for (seed, (rows, n, cols)) in SHAPES.into_iter().enumerate() {
        run_case(&cuda, rows, n, cols, 17 + seed as u64);
    }
}

/// (weight rows, activation rows, columns, nq4 group) for the few-row kernel.
/// 1056 columns are 33 blocks, one past a whole ring stage; 96 columns and
/// group 64 give an odd number of scales per row.
const FEW_SHAPES: [(usize, usize, usize, usize); 7] = [
    (40, 16, 1056, 32),
    (100, 23, 2560, 32),
    (33, 24, 96, 64),
    (512, 25, 1056, 128),
    (70, 32, 4096, 32),
    (17, 9, 96, 32),
    (130, 1, 1056, 64),
];

fn bf16_bits(value: f32) -> u16 {
    (value.to_bits() >> 16) as u16
}

fn run_nq4_case(cuda: &Cuda, rows: usize, n: usize, cols: usize, group: usize, seed: u64) {
    let mut rng = Lcg(seed);
    let blocks = cols / 32;
    let groups = cols.div_ceil(group);
    let mut packed = vec![0u8; rows * blocks * 16];
    let mut scale_bits = vec![0u16; rows * groups];
    let mut scale = vec![0f32; rows * groups];
    for (i, bits) in scale_bits.iter_mut().enumerate() {
        // Powers of two, so the bf16 scale is exact.
        let value = 2f32.powi(-((4 + rng.next() % 4) as i32));
        *bits = bf16_bits(value);
        scale[i] = value;
    }
    let mut weights = vec![0f32; rows * cols];
    for r in 0..rows {
        for k in 0..cols {
            let nibble = (rng.next() % 16) as u8;
            let index = r * cols + k;
            packed[index / 2] |= nibble << ((index & 1) * 4);
            weights[index] =
                mcf::NQ4_LEVELS[nibble as usize] as f32 * scale[r * groups + k / group];
        }
    }
    let x: Vec<f32> = (0..n * cols)
        .map(|_| ((rng.next() % 2001) as f32 - 1000.0) / 250.0)
        .collect();
    let case = Case {
        rows,
        n,
        cols,
        weights,
        x,
    };

    let d_x = cuda.alloc_from(&case.x).unwrap();
    let q = cuda.alloc_u8(packed.len()).unwrap();
    q.upload_u8(cuda, &packed).unwrap();
    // The table kernels take the raw bf16 bits through an f16-typed buffer.
    let scales = cuda.alloc_f16(scale_bits.len()).unwrap();
    scales.upload_u16(cuda, &scale_bits).unwrap();
    let mut xq = cuda.alloc_i8(n * cols).unwrap();
    let mut xsc = cuda.alloc_f32(n * blocks).unwrap();
    let mut y = cuda.alloc_f32(n * rows).unwrap();
    quant_matvec_table_batch_mma_hilo(
        cuda,
        &q,
        &scales,
        TableFormat::Nq4 { group },
        &d_x,
        &mut xq,
        &mut xsc,
        None,
        None,
        &mut y,
        rows,
        n,
        cols,
        blocks,
    )
    .unwrap();
    let mut got = vec![0f32; n * rows];
    y.download(cuda, &mut got).unwrap();

    let want = reference(&case, |n| n);
    let bound = bounds(&case);
    let ratio = worst_ratio(&got, &want, &bound);
    // With one activation row the control is the row against a scaled copy
    // of itself, which a mis-indexed weight tile would also fail.
    let control = if n > 1 {
        reference(&case, |i| (i + 1) % n)
    } else {
        want.iter().map(|v| v * 0.5).collect()
    };
    let control_ratio = worst_ratio(&got, &control, &bound);
    println!(
        "nq4-{group} one term, {rows}x{n}x{cols}: worst error {ratio:.3} of bound, control {control_ratio:.1}"
    );
    assert!(
        ratio <= 1.0,
        "nq4-{group} {rows}x{n}x{cols}: error {ratio} of the quantisation bound"
    );
    assert!(
        control_ratio > 1.0,
        "nq4-{group} {rows}x{n}x{cols}: the control is inside the bound, so the check cannot tell"
    );
}

#[test]
fn few_row_batches_stay_inside_the_quantisation_bound() {
    let Some(cuda) = device_or_skip() else {
        return;
    };
    if !quant_batch_mma_supported(&cuda) {
        println!(
            "skipping quant gemm shapes: device does not support sm_80+ tensor-core quant GEMM"
        );
        return;
    }
    for (seed, (rows, n, cols, group)) in FEW_SHAPES.into_iter().enumerate() {
        run_case(&cuda, rows, n, cols, 101 + seed as u64);
        run_nq4_case(&cuda, rows, n, cols, group, 201 + seed as u64);
    }
}

/// (weight rows, activation rows, columns, nq4 group) wider than 32 rows. On a
/// 16-SM device these land on the few-row kernel, the wide kernel at 32, 64,
/// 96 and 128 columns, and the 64-row tile kernel, in that order.
const WIDE_SHAPES: [(usize, usize, usize, usize); 7] = [
    (40, 33, 1056, 32),
    (40, 100, 1056, 64),
    (40, 615, 1056, 32),
    (257, 400, 1056, 128),
    (257, 615, 1056, 32),
    (1000, 65, 1056, 64),
    (1000, 33, 2560, 32),
];

#[test]
fn wide_batches_stay_inside_the_quantisation_bound() {
    let Some(cuda) = device_or_skip() else {
        return;
    };
    if !quant_batch_mma_supported(&cuda) {
        println!(
            "skipping quant gemm shapes: device does not support sm_80+ tensor-core quant GEMM"
        );
        return;
    }
    for (seed, (rows, n, cols, group)) in WIDE_SHAPES.into_iter().enumerate() {
        run_case(&cuda, rows, n, cols, 301 + seed as u64);
        run_nq4_case(&cuda, rows, n, cols, group, 401 + seed as u64);
    }
}
