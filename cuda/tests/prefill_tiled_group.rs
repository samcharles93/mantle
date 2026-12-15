//! The tiled prefill attention against the row-at-a-time kernel it replaces.
//!
//! `attention_prefill_f16` stages `QV = PREFILL_WARPS * QPW` query vectors in
//! one block, and it used to require the KV `group` to divide `QV`. Any layout
//! with a non-power-of-two group (`granite-4.2-3b`: 40 heads over 8 KV heads,
//! group 5) therefore fell back to the row-at-a-time path. The tile is now a run
//! of `QV` consecutive `(row, head-in-group)` pairs, so the group only decides
//! how many rows the block spans and whether its last row is partial.
//!
//! The reference here is the pair the fallback itself uses: store the chunk into
//! the f16 cache, then `attention_inner_f16_cache_batch` over the whole chunk.
//! Both paths apply the same causal (and sliding-window) bounds and stage K/V
//! through f16, so they differ only in the order the sums are associated.
//!
//! Every case asserts the layout is supported first, so a gate regression that
//! sent the layout back to the fallback fails here instead of comparing two runs
//! of the same kernel.
//!
//! Without a CUDA device the tests print why they skipped.

use mantle_cuda::{
    Cuda, DType, DeviceBuffer, PrefillBias, attention_inner_f16_cache_batch, attention_prefill_f16,
    attention_prefill_f16_supported, store_kv_f16_rows,
};

/// `head_dim`s with a different queries-per-warp, hence a different tile width.
const HEAD_DIMS: [usize; 2] = [64, 128];
/// Groups around the interesting shapes: one head per KV head, the divisors of
/// the 32-vector tile, the non-divisors, and a group equal to the whole tile.
const GROUPS: [usize; 7] = [1, 2, 3, 4, 5, 8, 32];
const KV_HEADS: usize = 8;
/// Query rows: not a multiple of any tile, and several 64-key tiles long, so
/// the last block is partial and the online softmax carries across tiles.
const N: usize = 150;
/// Positions already in the cache, so the chunk reads older keys as well.
const START: usize = 70;
const CACHE_LEN: usize = 256;

fn device_or_skip() -> Option<Cuda> {
    match Cuda::new() {
        Ok(cuda) => Some(cuda),
        Err(error) if error.is_unavailable() => {
            println!("skipping tiled prefill attention: {error}");
            None
        }
        Err(error) => panic!("cuda: {error}"),
    }
}

fn alloc_f32(cuda: &Cuda, len: usize) -> DeviceBuffer {
    cuda.alloc_typed(DType::F32, len)
        .unwrap_or_else(|error| panic!("alloc {len} f32: {error}"))
}

fn upload_f32(cuda: &Cuda, values: &[f32]) -> DeviceBuffer {
    cuda.alloc_from(values)
        .unwrap_or_else(|error| panic!("upload f32: {error}"))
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

/// The tensor-core kernel rounds Q and the probabilities to f16 where the
/// row-at-a-time reference keeps them f32, so the two agree to f16 precision
/// (2^-11 relative per rounded operand) rather than to f32 reassociation.
const ABS_TOL: f32 = 1e-3;
const REL_TOL: f32 = 1e-3;

/// The worst `|got - want|`; with `enforce` it also fails past the tolerance.
fn check(name: &str, got: &[f32], want: &[f32], enforce: bool) -> f32 {
    assert_eq!(got.len(), want.len(), "{name}: length");
    let mut worst = 0.0f32;
    for (index, (got, want)) in got.iter().zip(want).enumerate() {
        assert!(
            got.is_finite() && want.is_finite(),
            "{name}: [{index}] got {got:?} want {want:?}"
        );
        let diff = (got - want).abs();
        let allowed = ABS_TOL + REL_TOL * want.abs();
        assert!(
            !enforce || diff <= allowed,
            "{name}: [{index}] got {got:?} want {want:?} (|diff| = {diff:e}, allowed {allowed:e})"
        );
        worst = worst.max(diff);
    }
    worst
}

/// Runs both paths over the same cache and returns `max |tiled - row batch|`.
fn compare(cuda: &Cuda, head_dim: usize, group: usize, window: usize) -> f32 {
    compare_case(cuda, head_dim, group, window, window, 30.0, true)
}

/// As [`compare`], with the reference run under its own window and the
/// tolerance optionally not enforced, so a wrong-input residual can be read.
fn compare_windows(
    cuda: &Cuda,
    head_dim: usize,
    group: usize,
    window: usize,
    ref_window: usize,
    enforce: bool,
) -> f32 {
    compare_case(cuda, head_dim, group, window, ref_window, 30.0, enforce)
}

fn compare_case(
    cuda: &Cuda,
    head_dim: usize,
    group: usize,
    window: usize,
    ref_window: usize,
    softcap: f32,
    enforce: bool,
) -> f32 {
    let name = format!("head_dim {head_dim}, group {group}, window {window}, softcap {softcap}");
    let n_head = KV_HEADS * group;
    let kv_stride = KV_HEADS * head_dim;
    let q_dim = n_head * head_dim;
    let scale = 1.0 / (head_dim as f32).sqrt();
    assert!(
        attention_prefill_f16_supported(cuda, head_dim, n_head, KV_HEADS)
            .expect("prefill supported"),
        "{name}: the tiled kernel must take this layout"
    );

    let q = upload_f32(cuda, &fill(N * q_dim, 1));
    let chunk_k = upload_f32(cuda, &fill(N * kv_stride, 2));
    let chunk_v = upload_f32(cuda, &fill(N * kv_stride, 3));
    // Positions below the chunk, seeded through the store so the cache holds
    // exactly the f16 bytes both paths read.
    let older_k = upload_f32(cuda, &fill(START * kv_stride, 4));
    let older_v = upload_f32(cuda, &fill(START * kv_stride, 5));
    let mut cache_k = cuda
        .alloc_typed(DType::F16, CACHE_LEN * kv_stride)
        .expect("alloc cache k");
    let mut cache_v = cuda
        .alloc_typed(DType::F16, CACHE_LEN * kv_stride)
        .expect("alloc cache v");
    store_kv_f16_rows(
        cuda,
        &mut cache_k,
        &mut cache_v,
        &older_k,
        &older_v,
        0,
        0,
        START,
        kv_stride,
        CACHE_LEN,
    )
    .expect("store older positions");

    // The tiled launch reads the chunk's own rows from its f32 inputs, so it
    // runs before the store.
    let mut tiled = alloc_f32(cuda, N * q_dim);
    attention_prefill_f16(
        cuda,
        &q,
        Some(&chunk_k),
        Some(&chunk_v),
        &cache_k,
        &cache_v,
        &mut tiled,
        N,
        START,
        kv_stride,
        head_dim,
        n_head,
        KV_HEADS,
        CACHE_LEN,
        scale,
        softcap,
        window,
        PrefillBias::default(),
    )
    .expect("tiled prefill attention");

    // The fallback: store first, then one row per block over the whole chunk.
    store_kv_f16_rows(
        cuda,
        &mut cache_k,
        &mut cache_v,
        &chunk_k,
        &chunk_v,
        START,
        0,
        N,
        kv_stride,
        CACHE_LEN,
    )
    .expect("store chunk");
    let mut row_batch = alloc_f32(cuda, N * q_dim);
    attention_inner_f16_cache_batch(
        cuda,
        &q,
        &cache_k,
        &cache_v,
        &mut row_batch,
        N,
        START,
        kv_stride,
        head_dim,
        n_head,
        KV_HEADS,
        CACHE_LEN,
        scale,
        softcap,
        ref_window,
        // The chunk fits the cache, so nothing wraps.
        false,
    )
    .expect("row batch attention");

    let worst = check(
        &name,
        &download(cuda, &tiled, N * q_dim),
        &download(cuda, &row_batch, N * q_dim),
        enforce,
    );
    println!("{name}: max |delta| {worst:e}");
    worst
}

#[test]
fn divisible_and_indivisible_groups_take_the_tiled_path() {
    let Some(cuda) = device_or_skip() else { return };
    let _guard = mantle_testkit::gpu_lock();
    for head_dim in HEAD_DIMS {
        for group in GROUPS {
            compare(&cuda, head_dim, group, 0);
        }
    }
    for group in [1, 2, 5, 8] {
        compare(&cuda, 256, group, 0);
    }
    if attention_prefill_f16_supported(&cuda, 256, KV_HEADS * 32, KV_HEADS).expect("supported") {
        compare(&cuda, 256, 32, 0);
    } else {
        println!("head_dim 256, group 32: skipped (exceeds device opt-in shared memory)");
    }
    for group in [1, 2, 5, 8, 16] {
        if attention_prefill_f16_supported(&cuda, 512, KV_HEADS * group, KV_HEADS)
            .expect("supported")
        {
            compare(&cuda, 512, group, 0);
        } else {
            println!("head_dim 512, group {group}: skipped (exceeds device opt-in shared memory)");
        }
    }
}

/// A sliding window bounds the first row of a block differently from the last,
/// which is where a tile that spans rows has to get its key range right.
#[test]
fn sliding_window_over_an_indivisible_group() {
    let Some(cuda) = device_or_skip() else { return };
    let _guard = mantle_testkit::gpu_lock();
    compare(&cuda, 64, 5, 7);
    compare(&cuda, 64, 3, 1);
    compare(&cuda, 128, 8, 45);
    compare(&cuda, 256, 5, 19);
    if attention_prefill_f16_supported(&cuda, 512, KV_HEADS * 5, KV_HEADS).expect("supported") {
        compare(&cuda, 512, 5, 19);
    } else {
        println!("head_dim 512, group 5, window 19: skipped (exceeds device opt-in shared memory)");
    }
}

/// The bound above only means something if a wrong result clears it: a
/// reference under a different window must miss by far more than the tolerance
/// the matching comparison passes with.
#[test]
fn a_wrong_window_is_far_outside_the_tolerance() {
    let Some(cuda) = device_or_skip() else { return };
    let _guard = mantle_testkit::gpu_lock();
    let right = compare_windows(&cuda, 64, 5, 7, 7, true);
    let wrong = compare_windows(&cuda, 64, 5, 7, 0, false);
    println!("matching window {right:e}, wrong window {wrong:e}");
    assert!(
        wrong > 100.0 * (ABS_TOL + REL_TOL),
        "a window mismatch left a residual of only {wrong:e}"
    );
}

/// A group wider than the tile stays on the per-row paths, so a layout the
/// kernel cannot lay out never silently runs with the wrong head mapping.
#[test]
fn a_group_wider_than_the_tile_is_still_refused() {
    let Some(cuda) = device_or_skip() else { return };
    // 32 query vectors per tile at head_dim <= 256, 16 at head_dim 512.
    assert!(
        !attention_prefill_f16_supported(&cuda, 64, KV_HEADS * 33, KV_HEADS).expect("supported"),
        "group 33 must not fit a 32-vector tile"
    );
    assert!(
        !attention_prefill_f16_supported(&cuda, 512, KV_HEADS * 17, KV_HEADS).expect("supported"),
        "group 17 must not fit a 16-vector tile"
    );
    assert!(
        attention_prefill_f16_supported(&cuda, 64, KV_HEADS * 32, KV_HEADS).expect("supported"),
        "group 32 is exactly one tile"
    );
    assert!(
        !attention_prefill_f16_supported(&cuda, 48, KV_HEADS * 2, KV_HEADS).expect("supported"),
        "head_dim 48 has no tiled kernel"
    );
}

/// Uncapped attention (`softcap = 0.0`) exercises the unmasked interior-tile
/// fast path across every MMA head dimension and sliding-window boundary.
#[test]
fn uncapped_attention_matches_row_batch_across_head_dims() {
    let Some(cuda) = device_or_skip() else { return };
    let _guard = mantle_testkit::gpu_lock();
    for (head_dim, group, window) in [
        (64usize, 5usize, 0usize),
        (64, 5, 19),
        (128, 4, 0),
        (128, 8, 45),
        (256, 4, 0),
        (256, 8, 45),
        (512, 8, 0),
    ] {
        if head_dim == 512
            && !attention_prefill_f16_supported(&cuda, head_dim, KV_HEADS * group, KV_HEADS)
                .expect("supported")
        {
            continue;
        }
        compare_case(&cuda, head_dim, group, window, window, 0.0, true);
    }
}
