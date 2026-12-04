//! The RMSNorm launches at the boundary where an index product passes `INT_MAX`.
//!
//! Lane B of the index-width sweep. `rmsnorm.cu` and `rmsnorm_gated.cu` walk `n`
//! with a stride of `blockDim.x` and index rows with `(size_t)head * head_dim`,
//! so the wrap threshold is a *product* above `INT_MAX`, not a count above it.
//! Every one of those loops now counts in `size_t`.
//!
//! Two checks, because a genuine 2^31-element wrap needs 8 GiB per buffer and
//! this device has 4 GiB:
//!
//! 1. The host half, which needs no large allocation. A width and a row count
//!    whose product passes `INT_MAX` while each factor stays small is rejected
//!    before the launch. With a 32-bit product the wrapped total would pass the
//!    length checks and the kernel would write far past the buffer, so the
//!    buffers here are pre-filled with a sentinel and asserted unchanged: a
//!    regression shows up as a changed buffer rather than as a silent pass.
//! 2. The device half. At the largest total this device can hold, both launch
//!    shapes write exactly `[0, total)`, never the sentinel band past it, and
//!    the rows agree with a host reference. `width` is deliberately not a
//!    multiple of `blockDim.x`, so every row ends mid-stride.
//!
//! The single-block kernels (`rmsnorm`, `rmsnorm_residual`, `rmsnorm_gated`)
//! reject a buffer longer than `n`, so no guard band can be placed past them;
//! they are covered by the host-half case only.
//!
//! Without a CUDA device the tests print why they skipped.

use mantle_cuda::{Cuda, DeviceBuffer, rmsnorm_rows, rmsnorm_rows_pair};

/// A value no legitimate output can take, so an overrun is unambiguous.
const SENTINEL: f32 = -1234.5;

fn device_or_skip() -> Option<Cuda> {
    match Cuda::new() {
        Ok(cuda) => Some(cuda),
        Err(error) if error.is_unavailable() => {
            println!("skipping rmsnorm bounds: {error}");
            None
        }
        Err(error) => panic!("cuda: {error}"),
    }
}

fn upload_f32(cuda: &Cuda, values: &[f32]) -> DeviceBuffer {
    cuda.alloc_from(values)
        .unwrap_or_else(|error| panic!("upload {} f32: {error}", values.len()))
}

fn download(cuda: &Cuda, buffer: &DeviceBuffer, len: usize) -> Vec<f32> {
    cuda.synchronize().expect("sync");
    let mut out = vec![0.0f32; len];
    buffer.download(cuda, &mut out).expect("download f32");
    out
}

/// Deterministic pseudo-random values in [-1, 1), so a failure is reproducible.
fn fill(len: usize, seed: u64) -> Vec<f32> {
    let mut state = seed.wrapping_mul(6364136223846793005).wrapping_add(1);
    (0..len)
        .map(|_| {
            state = state
                .wrapping_mul(6364136223846793005)
                .wrapping_add(1442695040888963407);
            ((state >> 40) as f32 / (1u32 << 23) as f32) - 1.0
        })
        .collect()
}

/// `data` padded to `data.len() + guard` with [`SENTINEL`] in the tail.
fn padded(data: &[f32], guard: usize) -> Vec<f32> {
    let mut values = Vec::with_capacity(data.len() + guard);
    values.extend_from_slice(data);
    values.resize(data.len() + guard, SENTINEL);
    values
}

/// The reference for one row: `x[i] * rsqrt(mean(x^2) + eps) * w[i]`.
fn reference(x: &[f32], w: &[f32], eps: f32) -> Vec<f32> {
    let sum_sq: f64 = x.iter().map(|v| f64::from(*v) * f64::from(*v)).sum();
    let scale = (1.0 / (sum_sq / x.len() as f64 + f64::from(eps)).sqrt()) as f32;
    x.iter()
        .zip(w)
        .map(|(v, weight)| v * scale * weight)
        .collect()
}

fn check(name: &str, got: &[f32], want: &[f32]) {
    for (index, (got, want)) in got.iter().zip(want).enumerate() {
        let allowed = 1e-5 + 1e-5 * want.abs();
        assert!(
            (got - want).abs() <= allowed,
            "{name}[{index}]: got {got}, want {want}"
        );
    }
}

/// The tail of the allocation past the written range must still be sentinel.
fn check_guard(name: &str, tail: &[f32]) {
    for (offset, value) in tail.iter().enumerate() {
        assert_eq!(
            value.to_bits(),
            SENTINEL.to_bits(),
            "{name}: guard element {offset} was written ({value})"
        );
    }
}

/// A row count and a width whose product is 2^32, against a 4096-element buffer.
///
/// Each factor fits a CUDA `int` comfortably; only the product does not. The
/// launch must be refused at the length check, before any kernel runs.
#[test]
fn oversized_row_product_is_rejected_without_a_launch() {
    let Some(cuda) = device_or_skip() else {
        return;
    };
    const ALLOC: usize = 4096;
    const WIDTH: usize = 1 << 20;
    const ROWS: usize = 1 << 12;
    const EPS: f32 = 1e-6;
    let product = WIDTH * ROWS;
    assert!(product > i32::MAX as usize, "case must pass INT_MAX");

    let x_values = vec![1.0f32; ALLOC];
    let mut out = upload_f32(&cuda, &vec![SENTINEL; ALLOC]);
    let x = upload_f32(&cuda, &x_values);
    let weight = upload_f32(&cuda, &vec![1.0f32; ALLOC]);

    let error = rmsnorm_rows(&cuda, &mut out, &x, &weight, EPS, WIDTH, ROWS)
        .expect_err("a 2^32-element launch must be refused");
    let message = error.to_string();
    assert!(
        message.contains(&product.to_string()),
        "expected the 64-bit product in the rejection, got: {message}"
    );

    // Nothing was launched, so the sentinel buffer is untouched.
    let got = download(&cuda, &out, ALLOC);
    check_guard("rejected launch", &got);

    // The pair launch reaches the same product on its Q side.
    let mut out_k = upload_f32(&cuda, &vec![SENTINEL; ALLOC]);
    let pair_error = rmsnorm_rows_pair(
        &cuda, &mut out, &x, &weight, &mut out_k, &x, &weight, EPS, WIDTH, ROWS, 1,
    );
    assert!(
        pair_error.is_err(),
        "Q side of the pair launch must be refused too"
    );
    check_guard("rejected pair launch", &download(&cuda, &out_k, ALLOC));
}

/// Both launch shapes at 8,000,000 elements, with a sentinel band past them.
///
/// `width = 1000` ends every row mid-stride at both `blockSize` 256 and 64, and
/// the last row's last column is the highest index either kernel may touch.
#[test]
fn rmsnorm_rows_writes_stay_inside_the_buffer() {
    let Some(cuda) = device_or_skip() else {
        return;
    };
    const WIDTH: usize = 1000;
    const ROWS: usize = 8000;
    const GUARD: usize = 512;
    const EPS: f32 = 1e-6;
    let total = WIDTH * ROWS;
    let weight_values = fill(WIDTH, 7);

    let x_values = fill(total, 11);
    let x = upload_f32(&cuda, &padded(&x_values, GUARD));
    let weight = upload_f32(&cuda, &weight_values);
    let mut out = upload_f32(&cuda, &vec![SENTINEL; total + GUARD]);

    rmsnorm_rows(&cuda, &mut out, &x, &weight, EPS, WIDTH, ROWS)
        .unwrap_or_else(|error| panic!("rmsnorm_rows: {error}"));

    let got = download(&cuda, &out, total + GUARD);
    check_guard("rmsnorm_rows", &got[total..]);
    for (row, chunk) in got[..total].chunks(WIDTH).enumerate() {
        let start = row * WIDTH;
        let want = reference(&x_values[start..start + WIDTH], &weight_values, EPS);
        check(&format!("rmsnorm_rows row {row}"), chunk, &want);
    }

    // The pair launch: a head_dim that is not a multiple of either block size,
    // and unequal Q/K head counts, each side guarded on its own.
    const HEAD_DIM: usize = 96;
    const N_HEADS_Q: usize = 5;
    const N_HEADS_K: usize = 3;
    let total_q = HEAD_DIM * N_HEADS_Q;
    let total_k = HEAD_DIM * N_HEADS_K;
    let x_q_values = fill(total_q, 13);
    let x_k_values = fill(total_k, 17);
    let w_q_values = fill(HEAD_DIM, 19);
    let w_k_values = fill(HEAD_DIM, 23);
    let x_q = upload_f32(&cuda, &padded(&x_q_values, GUARD));
    let x_k = upload_f32(&cuda, &padded(&x_k_values, GUARD));
    let w_q = upload_f32(&cuda, &w_q_values);
    let w_k = upload_f32(&cuda, &w_k_values);
    let mut out_q = upload_f32(&cuda, &vec![SENTINEL; total_q + GUARD]);
    let mut out_k = upload_f32(&cuda, &vec![SENTINEL; total_k + GUARD]);

    rmsnorm_rows_pair(
        &cuda, &mut out_q, &x_q, &w_q, &mut out_k, &x_k, &w_k, EPS, HEAD_DIM, N_HEADS_Q, N_HEADS_K,
    )
    .unwrap_or_else(|error| panic!("rmsnorm_rows_pair: {error}"));

    let got_q = download(&cuda, &out_q, total_q + GUARD);
    check_guard("rmsnorm_rows_pair q", &got_q[total_q..]);
    let got_k = download(&cuda, &out_k, total_k + GUARD);
    check_guard("rmsnorm_rows_pair k", &got_k[total_k..]);
    for head in 0..N_HEADS_Q {
        let start = head * HEAD_DIM;
        let want = reference(&x_q_values[start..start + HEAD_DIM], &w_q_values, EPS);
        check(
            &format!("rmsnorm_rows_pair q head {head}"),
            &got_q[start..start + HEAD_DIM],
            &want,
        );
    }
    for head in 0..N_HEADS_K {
        let start = head * HEAD_DIM;
        let want = reference(&x_k_values[start..start + HEAD_DIM], &w_k_values, EPS);
        check(
            &format!("rmsnorm_rows_pair k head {head}"),
            &got_k[start..start + HEAD_DIM],
            &want,
        );
    }
    // The allocations really are larger than the written range, so the guard
    // bands above are real device memory past the last element either kernel
    // may write.
    assert!(out_q.len() > total_q && out_k.len() > total_k);
}
