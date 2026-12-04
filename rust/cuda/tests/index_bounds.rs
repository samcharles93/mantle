//! Index bounds in the prefill attention and short-conv kernels.
//!
//! Two failures the `dim()` guard cannot catch, both reachable from a launch
//! whose every argument fits in a CUDA `int`:
//!
//! - `store_kv_f16_rows` turns a KV position into a ring slot with
//!   `(start_pos + row) % modulo_len`. `start_pos` is a position, so it runs to
//!   `INT_MAX` in a long generation while the cache stays small; summed
//!   narrow, `start_pos + row` wrapped negative and the f16 store landed
//!   *before* the cache.
//! - `apply_rope_rows` and `shortconv_depthwise_batch` put the prompt rows on
//!   `gridDim.y`, which stops at 65535, so a chunk past that length failed to
//!   launch at all. Both put the rows on `gridDim.x` now.
//!
//! The first is bounded with a matching residue and a guard band past the end:
//! a huge `start_pos` and a small one that share `modulo_len` must write the same
//! slots, and neither may write past the ring. The other two assert the whole
//! output past the old 65535-row ceiling against a host reference.
//!
//! Without a CUDA device the tests print why they skipped.

use mantle_cuda::{
    Cuda, DType, DeviceBuffer, apply_rope_rows, shortconv_depthwise_batch, store_kv_f16_rows,
};

fn device_or_skip() -> Option<Cuda> {
    match Cuda::new() {
        Ok(cuda) => Some(cuda),
        Err(error) if error.is_unavailable() => {
            println!("skipping index bound tests: {error}");
            None
        }
        Err(error) => panic!("cuda: {error}"),
    }
}

fn alloc_f32(cuda: &Cuda, len: usize) -> DeviceBuffer {
    cuda.alloc_typed(DType::F32, len)
        .unwrap_or_else(|error| panic!("alloc {len} f32: {error}"))
}

fn alloc_f16(cuda: &Cuda, len: usize) -> DeviceBuffer {
    cuda.alloc_typed(DType::F16, len)
        .unwrap_or_else(|error| panic!("alloc {len} f16: {error}"))
}

fn upload_f32(cuda: &Cuda, values: &[f32]) -> DeviceBuffer {
    cuda.alloc_from(values)
        .unwrap_or_else(|error| panic!("upload {} f32: {error}", values.len()))
}

fn download_f32(cuda: &Cuda, buffer: &DeviceBuffer, len: usize) -> Vec<f32> {
    cuda.synchronize().expect("sync");
    let mut out = vec![0.0f32; len];
    buffer.download(cuda, &mut out).expect("download f32");
    out
}

fn download_f16(cuda: &Cuda, buffer: &DeviceBuffer, len: usize) -> Vec<u16> {
    cuda.synchronize().expect("sync");
    let mut out = vec![0u16; len];
    buffer.download_u16(cuda, &mut out).expect("download f16");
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

const KV_STRIDE: usize = 8;
const MODULO: usize = 64;
/// One ring's worth of f16 past the end of the cache, so a slot computed outside
/// `0..modulo_len` shows up. There is deliberately no band *before* the ring:
/// [`store_kv_f16_rows`] writes from the buffer base with no offset argument, so
/// slot 0 lands on the first element and a prefix band could never stay
/// untouched. A negative residue is caught by the host guard and by the two
/// runs below having to agree.
const GUARD: usize = MODULO * KV_STRIDE;
const SENTINEL: u16 = 0xdead;

/// Stores `rows` rows through the fused KV store into a cache with guard bands,
/// and returns both caches as they read back.
fn guarded_store(
    cuda: &Cuda,
    k: &DeviceBuffer,
    v: &DeviceBuffer,
    start_pos: usize,
    rows: usize,
) -> (Vec<u16>, Vec<u16>) {
    let total = MODULO * KV_STRIDE + GUARD;
    let seed = vec![SENTINEL; total];
    let mut cache_k = alloc_f16(cuda, total);
    let mut cache_v = alloc_f16(cuda, total);
    cache_k.upload_u16(cuda, &seed).expect("seed cache k");
    cache_v.upload_u16(cuda, &seed).expect("seed cache v");
    store_kv_f16_rows(
        cuda,
        &mut cache_k,
        &mut cache_v,
        k,
        v,
        start_pos,
        0,
        rows,
        KV_STRIDE,
        MODULO,
    )
    .expect("store kv rows");
    (
        download_f16(cuda, &cache_k, total),
        download_f16(cuda, &cache_v, total),
    )
}

/// A KV position of INT_MAX and one of 63 pick the same ring slot (`INT_MAX`
/// is `64 * k + 63`), so the two runs must produce identical caches. The
/// narrowed sum wrapped for the first of them and wrote before the ring.
#[test]
fn store_kv_rows_keeps_the_ring_slot_inside_the_cache() {
    let Some(cuda) = device_or_skip() else { return };
    // Integers under 2048 are exact in f16, so the two runs compare bit for bit.
    let k_host: Vec<f32> = (0..MODULO * KV_STRIDE).map(|i| 1000.0 + i as f32).collect();
    let v_host: Vec<f32> = (0..MODULO * KV_STRIDE).map(|i| 1500.0 + i as f32).collect();
    let k = upload_f32(&cuda, &k_host);
    let v = upload_f32(&cuda, &v_host);

    let small = guarded_store(&cuda, &k, &v, 63, MODULO);
    let big = guarded_store(&cuda, &k, &v, i32::MAX as usize, MODULO);

    let ring = 0..MODULO * KV_STRIDE;
    for (label, (cache_k, cache_v)) in [("small", &small), ("INT_MAX", &big)] {
        for (which, cache) in [("k", cache_k), ("v", cache_v)] {
            assert!(
                cache[ring.end..].iter().all(|&bits| bits == SENTINEL),
                "{label}: cache {which} wrote {} slots past the ring",
                cache[ring.end..]
                    .iter()
                    .filter(|&&bits| bits != SENTINEL)
                    .count()
            );
            assert!(
                cache[ring.clone()].iter().all(|&bits| bits != SENTINEL),
                "{label}: cache {which} has ring slots the store never wrote"
            );
        }
    }
    assert_eq!(big.0, small.0, "cache k: INT_MAX must pick the 63 slots");
    assert_eq!(big.1, small.1, "cache v: INT_MAX must pick the 63 slots");
}

/// 70000 prompt rows is past `gridDim.y`'s 65535 cap, so this launch used to
/// fail outright. Every row must be rotated, which the reference checks.
#[test]
fn rope_rows_launch_past_the_grid_y_cap() {
    let Some(cuda) = device_or_skip() else { return };
    const ROWS: usize = 70_000;
    const HEAD_DIM: usize = 32;
    const HALF: usize = HEAD_DIM / 2;

    // `apply_rope_rows` takes the table in f64 since `d409041`: the angle is
    // reduced in f64 on the device, so an f32 table would reintroduce the drift
    // that change removed.
    let inv_host: Vec<f64> = (1..=HALF).map(|i| 0.001 * i as f64).collect();
    let values = fill(ROWS * HEAD_DIM, 7);
    let mut x = upload_f32(&cuda, &values);
    let inv_freq = match cuda.alloc_from_f64(&inv_host) {
        Ok(buffer) => buffer,
        Err(error) => panic!("upload inv_freq: {error}"),
    };

    apply_rope_rows(&cuda, &mut x, &inv_freq, 0, 1.0, HEAD_DIM, HALF, 1, ROWS)
        .expect("rope over more rows than gridDim.y allows");
    let got = download_f32(&cuda, &x, ROWS * HEAD_DIM);

    let mut worst = 0.0f64;
    for (row, (got_row, src_row)) in got
        .chunks(HEAD_DIM)
        .zip(values.chunks(HEAD_DIM))
        .enumerate()
    {
        let pos = row as f64;
        for (i, &freq) in inv_host.iter().enumerate() {
            // The device reduces the angle in f64 now, so the reference does too.
            let angle = pos * freq;
            let (sin, cos) = angle.sin_cos();
            let x0 = f64::from(src_row[i]);
            let x1 = f64::from(src_row[i + HALF]);
            let want = [x0 * cos - x1 * sin, x0 * sin + x1 * cos];
            for (offset, want) in want.iter().enumerate() {
                let slot = if offset == 0 { i } else { i + HALF };
                worst = worst.max((f64::from(got_row[slot]) - want).abs());
            }
        }
    }
    // `__sincosf` is a fast approximation, and the angles run past 2*pi here.
    assert!(worst < 1e-3, "rope row reference mismatch: {worst:e}");
}

/// 65537 chunk rows is past `gridDim.y`'s 65535 cap with a single channel
/// block, so this launch used to fail outright. Every row must be convolved.
#[test]
fn shortconv_batch_launches_past_the_grid_y_cap() {
    let Some(cuda) = device_or_skip() else { return };
    const ROWS: usize = 65_537;
    const EMBD: usize = 8;
    // Two taps keep the reference readable: one from the chunk or the state,
    // one from the row itself.
    const KLEN: usize = 2;

    let proj_host = fill(ROWS * 3 * EMBD, 11);
    let conv_host = fill(EMBD * KLEN, 12);
    let state_host = fill(EMBD * (KLEN - 1), 13);
    let proj = upload_f32(&cuda, &proj_host);
    let conv_w = upload_f32(&cuda, &conv_host);
    let state = upload_f32(&cuda, &state_host);
    let mut out = alloc_f32(&cuda, ROWS * EMBD);
    let mut bx_all = alloc_f32(&cuda, ROWS * EMBD);

    shortconv_depthwise_batch(
        &cuda,
        &proj,
        &conv_w,
        &state,
        &mut out,
        Some(&mut bx_all),
        ROWS,
        EMBD,
        KLEN,
    )
    .expect("shortconv over more rows than gridDim.y allows");
    let got = download_f32(&cuda, &out, ROWS * EMBD);
    let got_bx = download_f32(&cuda, &bx_all, ROWS * EMBD);

    let mut worst = 0.0f64;
    for (row, (proj_row, (got_row, bx_row))) in proj_host
        .chunks(3 * EMBD)
        .zip(got.chunks(EMBD).zip(got_bx.chunks(EMBD)))
        .enumerate()
    {
        for (channel, got_c) in got_row.iter().enumerate() {
            let bx = f64::from(proj_row[channel]) * f64::from(proj_row[2 * EMBD + channel]);
            let previous = if row == 0 {
                f64::from(state_host[channel])
            } else {
                let prev_row = &proj_host[(row - 1) * 3 * EMBD..row * 3 * EMBD];
                f64::from(prev_row[channel]) * f64::from(prev_row[2 * EMBD + channel])
            };
            let sum = f64::from(conv_host[channel * KLEN]) * previous
                + f64::from(conv_host[channel * KLEN + KLEN - 1]) * bx;
            let want = f64::from(proj_row[EMBD + channel]) * sum;
            worst = worst.max((f64::from(*got_c) - want).abs());
            worst = worst.max((f64::from(bx_row[channel]) - bx).abs());
        }
    }
    assert!(worst < 1e-5, "shortconv row reference mismatch: {worst:e}");
}
