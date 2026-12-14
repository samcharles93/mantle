//! The tiled prefill attention over a q8 KV cache against the row-at-a-time
//! kernel that q8 prefill used to take.
//!
//! The reference is the pair the `BatchRows` fallback runs: store the chunk
//! into the q8 cache, then `attention_inner_mixed_cache_batch` over the whole
//! chunk. The tiled path stores the same rows the same way and reads every key
//! back from the cache, so both see identical int8 values and scales; they
//! differ in the f16 staging of the dequantised K/V, the f16 Q and P operands
//! of the tensor-core kernel, and the order the sums are associated.
//!
//! `head_dim` 64 and 128 take the tensor-core kernel on sm_80+ (eight-element
//! cache loads); 32, 256 and 512 take the scalar kernel (one-element loads), so
//! both cache readers are covered.
//!
//! Without a CUDA device the tests print why they skipped.

use mantle_cuda::{
    Cuda, DType, DeviceBuffer, PrefillBias, Q8ChunkStaging, attention_inner_f16_cache_batch,
    attention_inner_mixed_cache_batch, attention_prefill_f16_supported, attention_prefill_q8,
    attention_prefill_q8_ring, store_kv_f16_rows, store_kv_pairs_q8_row_broadcast,
    store_kv_q8_rows,
};

const KV_HEADS: usize = 8;
/// Query rows: not a multiple of any tile, and several key tiles long, so the
/// last block is partial and the online softmax carries across tiles.
const N: usize = 150;
/// Positions already in the cache, so the chunk reads older keys as well.
const START: usize = 70;
const CACHE_LEN: usize = 256;

/// The tiled kernels round each dequantised K/V value, and in the tensor-core
/// kernel Q and the probabilities, to f16 where the reference keeps them f32:
/// a relative 2^-11 per rounded operand. Measured worst |delta| 2.95e-4
/// (head_dim 64, group 5, window 7); the same data attended from an unquantised
/// f16 cache misses by 8.3e-4 to 4.4e-3, and a wrong window by 0.40 to 1.22
/// (RTX 3050 Laptop, sm_86, release).
const ABS_TOL: f32 = 1e-3;
const REL_TOL: f32 = 1e-3;

fn device_or_skip() -> Option<Cuda> {
    match Cuda::new() {
        Ok(cuda) => Some(cuda),
        Err(error) if error.is_unavailable() => {
            println!("skipping tiled q8 prefill attention: {error}");
            None
        }
        Err(error) => panic!("CUDA: {error}"),
    }
}

fn alloc(cuda: &Cuda, dtype: DType, len: usize) -> DeviceBuffer {
    cuda.alloc_typed(dtype, len)
        .unwrap_or_else(|error| panic!("alloc {len} {dtype:?}: {error}"))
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

struct Q8Cache {
    k: DeviceBuffer,
    k_scales: DeviceBuffer,
    v: DeviceBuffer,
    v_scales: DeviceBuffer,
    blocks_per_row: usize,
}

impl Q8Cache {
    fn new(cuda: &Cuda, kv_stride: usize) -> Self {
        let blocks_per_row = kv_stride.div_ceil(32);
        Self {
            k: alloc(cuda, DType::I8, CACHE_LEN * kv_stride),
            k_scales: alloc(cuda, DType::F32, CACHE_LEN * blocks_per_row),
            v: alloc(cuda, DType::I8, CACHE_LEN * kv_stride),
            v_scales: alloc(cuda, DType::F32, CACHE_LEN * blocks_per_row),
            blocks_per_row,
        }
    }

    fn store_rows(
        &mut self,
        cuda: &Cuda,
        k: &DeviceBuffer,
        v: &DeviceBuffer,
        start_pos: usize,
        n_rows: usize,
        kv_stride: usize,
    ) {
        store_kv_q8_rows(
            cuda,
            &mut self.k,
            &mut self.k_scales,
            &mut self.v,
            &mut self.v_scales,
            k,
            v,
            start_pos,
            0,
            n_rows,
            kv_stride,
            self.blocks_per_row,
            CACHE_LEN,
        )
        .expect("store q8 rows");
    }

    fn download(&self, cuda: &Cuda) -> (Vec<i8>, Vec<f32>, Vec<i8>, Vec<f32>) {
        cuda.synchronize().expect("sync");
        let mut k = vec![0i8; self.k.len()];
        let mut v = vec![0i8; self.v.len()];
        let mut ks = vec![0f32; self.k_scales.len()];
        let mut vs = vec![0f32; self.v_scales.len()];
        self.k.download_i8(cuda, &mut k).expect("download k");
        self.v.download_i8(cuda, &mut v).expect("download v");
        self.k_scales
            .download(cuda, &mut ks)
            .expect("download k scales");
        self.v_scales
            .download(cuda, &mut vs)
            .expect("download v scales");
        (k, ks, v, vs)
    }
}

/// The residuals one layout yields: the tiled q8 kernel against the q8 row
/// batch (the gate), against the row batch under another window, and against
/// the same data attended from an unquantised f16 cache.
struct Residuals {
    matching: f32,
    wrong_window: f32,
    f16_cache: f32,
}

fn compare(
    cuda: &Cuda,
    head_dim: usize,
    group: usize,
    window: usize,
    wrong_window: usize,
) -> Residuals {
    let name = format!("q8 head_dim {head_dim}, group {group}, window {window}");
    let n_head = KV_HEADS * group;
    let kv_stride = KV_HEADS * head_dim;
    let q_dim = n_head * head_dim;
    let scale = 1.0 / (head_dim as f32).sqrt();
    let softcap = 30.0;
    assert!(
        attention_prefill_f16_supported(cuda, head_dim, n_head, KV_HEADS)
            .expect("prefill supported"),
        "{name}: the tiled kernel must take this layout"
    );

    let q = upload_f32(cuda, &fill(N * q_dim, 1));
    let older_k = upload_f32(cuda, &fill(START * kv_stride, 4));
    let older_v = upload_f32(cuda, &fill(START * kv_stride, 5));
    let chunk_k = upload_f32(cuda, &fill(N * kv_stride, 2));
    let chunk_v = upload_f32(cuda, &fill(N * kv_stride, 3));

    // Both q8 paths store the chunk before attending, so one cache serves both.
    let mut cache = Q8Cache::new(cuda, kv_stride);
    cache.store_rows(cuda, &older_k, &older_v, 0, START, kv_stride);
    cache.store_rows(cuda, &chunk_k, &chunk_v, START, N, kv_stride);

    let mut tiled = alloc(cuda, DType::F32, N * q_dim);
    attention_prefill_q8(
        cuda,
        &q,
        &cache.k,
        &cache.v,
        &cache.k_scales,
        &cache.v_scales,
        &mut tiled,
        N,
        START,
        kv_stride,
        head_dim,
        n_head,
        KV_HEADS,
        CACHE_LEN,
        cache.blocks_per_row,
        scale,
        softcap,
        window,
        PrefillBias::default(),
    )
    .expect("tiled q8 prefill attention");
    let tiled = download(cuda, &tiled, N * q_dim);

    let row_batch = |ref_window: usize| {
        let mut out = alloc(cuda, DType::F32, N * q_dim);
        attention_inner_mixed_cache_batch(
            cuda,
            &q,
            &mut out,
            None,
            None,
            Some(&cache.k),
            Some(&cache.v),
            Some(&cache.k_scales),
            Some(&cache.v_scales),
            true,
            true,
            N,
            START,
            kv_stride,
            head_dim,
            n_head,
            KV_HEADS,
            CACHE_LEN,
            cache.blocks_per_row,
            scale,
            softcap,
            ref_window,
            false,
        )
        .expect("q8 row batch attention");
        download(cuda, &out, N * q_dim)
    };

    let matching = check(&name, &tiled, &row_batch(window), true);
    let wrong_window = check(&name, &tiled, &row_batch(wrong_window), false);

    let mut f16_k = alloc(cuda, DType::F16, CACHE_LEN * kv_stride);
    let mut f16_v = alloc(cuda, DType::F16, CACHE_LEN * kv_stride);
    for (k, v, start, rows) in [
        (&older_k, &older_v, 0, START),
        (&chunk_k, &chunk_v, START, N),
    ] {
        store_kv_f16_rows(
            cuda, &mut f16_k, &mut f16_v, k, v, start, 0, rows, kv_stride, CACHE_LEN,
        )
        .expect("store f16 rows");
    }
    let mut f16_out = alloc(cuda, DType::F32, N * q_dim);
    attention_inner_f16_cache_batch(
        cuda,
        &q,
        &f16_k,
        &f16_v,
        &mut f16_out,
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
        false,
    )
    .expect("f16 row batch attention");
    let f16_cache = check(&name, &tiled, &download(cuda, &f16_out, N * q_dim), false);

    println!(
        "{name}: max |delta| {matching:e} (wrong window {wrong_window:e}, f16 cache {f16_cache:e})"
    );
    Residuals {
        matching,
        wrong_window,
        f16_cache,
    }
}

/// Every layout agrees with the q8 row batch, and the gate can fail: another
/// window misses by far more than the tolerance, and attending the same data
/// unquantised misses by more than the tiled path does, so the comparison sees
/// the quantisation of every key, the chunk's own included.
#[test]
fn tiled_q8_matches_the_row_batch_it_replaces() {
    let Some(cuda) = device_or_skip() else { return };
    let _guard = mantle_testkit::gpu_lock();
    let cases: &[(usize, &[usize])] = &[
        (32, &[1, 5]),
        (64, &[1, 2, 5, 8, 32]),
        (128, &[1, 5, 8]),
        (256, &[1, 5]),
        (512, &[1, 5]),
    ];
    for &(head_dim, groups) in cases {
        for &group in groups {
            if head_dim == 512
                && !attention_prefill_f16_supported(&cuda, head_dim, KV_HEADS * group, KV_HEADS)
                    .expect("supported")
            {
                println!(
                    "head_dim {head_dim}, group {group}: skipped (exceeds device opt-in shared memory)"
                );
                continue;
            }
            let r = compare(&cuda, head_dim, group, 0, 7);
            assert!(
                r.wrong_window > 100.0 * (ABS_TOL + REL_TOL),
                "head_dim {head_dim}, group {group}: a window mismatch left only {:e}",
                r.wrong_window
            );
            assert!(
                r.f16_cache > 2.0 * r.matching,
                "head_dim {head_dim}, group {group}: the unquantised cache ({:e}) must sit \
                 above the gate residual ({:e})",
                r.f16_cache,
                r.matching
            );
        }
    }
}

/// A sliding window bounds the first row of a block differently from the last.
#[test]
fn tiled_q8_under_a_sliding_window() {
    let Some(cuda) = device_or_skip() else { return };
    let _guard = mantle_testkit::gpu_lock();
    compare(&cuda, 64, 5, 7, 0);
    compare(&cuda, 128, 8, 45, 0);
    compare(&cuda, 256, 3, 1, 0);
}

/// The batched store writes the bytes and scales of one per-row store per
/// row, including rows that wrap the ring.
#[test]
fn batched_q8_store_matches_the_per_row_store() {
    let Some(cuda) = device_or_skip() else { return };
    let _guard = mantle_testkit::gpu_lock();
    // kv_stride 200 is not a multiple of 32, so the last block of a row is short.
    for kv_stride in [512usize, 200] {
        let rows = 120;
        // Rows 0..56 land at the ring's end, the rest wrap to its start.
        let start = CACHE_LEN - 56;
        let k = upload_f32(&cuda, &fill(rows * kv_stride, 11));
        let v = upload_f32(&cuda, &fill(rows * kv_stride, 12));

        let mut batched = Q8Cache::new(&cuda, kv_stride);
        batched.store_rows(&cuda, &k, &v, start, rows, kv_stride);

        let mut per_row = Q8Cache::new(&cuda, kv_stride);
        let k_host = fill(rows * kv_stride, 11);
        let v_host = fill(rows * kv_stride, 12);
        for row in 0..rows {
            let span = row * kv_stride..(row + 1) * kv_stride;
            let k_row = upload_f32(&cuda, &k_host[span.clone()]);
            let v_row = upload_f32(&cuda, &v_host[span]);
            store_kv_pairs_q8_row_broadcast(
                &cuda,
                &mut per_row.k,
                &mut per_row.k_scales,
                &mut per_row.v,
                &mut per_row.v_scales,
                &k_row,
                &v_row,
                (start + row) % CACHE_LEN,
                kv_stride,
                per_row.blocks_per_row,
            )
            .expect("per-row q8 store");
        }

        let (bk, bks, bv, bvs) = batched.download(&cuda);
        let (pk, pks, pv, pvs) = per_row.download(&cuda);
        assert_eq!(bk, pk, "kv_stride {kv_stride}: K bytes");
        assert_eq!(bv, pv, "kv_stride {kv_stride}: V bytes");
        let bits = |values: &[f32]| values.iter().map(|v| v.to_bits()).collect::<Vec<_>>();
        assert_eq!(bits(&bks), bits(&pks), "kv_stride {kv_stride}: K scales");
        assert_eq!(bits(&bvs), bits(&pvs), "kv_stride {kv_stride}: V scales");
        assert!(
            bk.iter().any(|&b| b != 0) && bks.iter().any(|&s| s != 0.0),
            "kv_stride {kv_stride}: the store must have written something"
        );
    }
}

/// A q8 chunk is stored before it is attended, so one that wraps the ring
/// would overwrite keys its own earlier rows read; the launch refuses it.
#[test]
fn tiled_q8_refuses_a_chunk_that_wraps_the_ring() {
    let Some(cuda) = device_or_skip() else { return };
    let _guard = mantle_testkit::gpu_lock();
    let head_dim = 64;
    let n_head = KV_HEADS * 2;
    let kv_stride = KV_HEADS * head_dim;
    let cache = Q8Cache::new(&cuda, kv_stride);
    let n = 16;
    let q = alloc(&cuda, DType::F32, n * n_head * head_dim);
    let mut out = alloc(&cuda, DType::F32, n * n_head * head_dim);
    let launch = |start_pos: usize, out: &mut DeviceBuffer| {
        attention_prefill_q8(
            &cuda,
            &q,
            &cache.k,
            &cache.v,
            &cache.k_scales,
            &cache.v_scales,
            out,
            n,
            start_pos,
            kv_stride,
            head_dim,
            n_head,
            KV_HEADS,
            CACHE_LEN,
            cache.blocks_per_row,
            0.125,
            0.0,
            // Even a window inside the ring cannot save a store-first chunk.
            8,
            PrefillBias::default(),
        )
    };
    assert!(
        launch(CACHE_LEN - n, &mut out).is_ok(),
        "a chunk ending at the ring's end fits"
    );
    assert!(
        launch(CACHE_LEN - n + 1, &mut out).is_err(),
        "a chunk one past the ring's end must be refused"
    );
}

/// The output and the ring a wrapping chunk leaves behind, from
/// `attention_prefill_q8_ring`, beside the store-first launch over a cache long
/// enough not to wrap.
struct RingRun {
    ring_out: Vec<f32>,
    flat_out: Vec<f32>,
    /// The flat launch under another window, to show the comparison can fail.
    wrong_window_out: Vec<f32>,
    ring_cache: (Vec<i8>, Vec<f32>, Vec<i8>, Vec<f32>),
    /// The flat cache's last `ring_len` positions, laid out at their ring slots.
    flat_tail: (Vec<i8>, Vec<f32>, Vec<i8>, Vec<f32>),
}

fn ring_run(cuda: &Cuda, head_dim: usize, ring_len: usize, window: usize) -> RingRun {
    const RING_START: usize = 100;
    const RING_N: usize = 150;
    let total = RING_START + RING_N;
    let n_head = KV_HEADS * 2;
    let kv_stride = KV_HEADS * head_dim;
    let bpr = kv_stride.div_ceil(32);
    let q_dim = n_head * head_dim;
    let scale = 1.0 / (head_dim as f32).sqrt();
    let q = upload_f32(cuda, &fill(RING_N * q_dim, 11));
    let older_k = upload_f32(cuda, &fill(RING_START * kv_stride, 12));
    let older_v = upload_f32(cuda, &fill(RING_START * kv_stride, 13));
    let chunk_k = upload_f32(cuda, &fill(RING_N * kv_stride, 14));
    let chunk_v = upload_f32(cuda, &fill(RING_N * kv_stride, 15));
    let caches = |len: usize| {
        (
            alloc(cuda, DType::I8, len * kv_stride),
            alloc(cuda, DType::F32, len * bpr),
            alloc(cuda, DType::I8, len * kv_stride),
            alloc(cuda, DType::F32, len * bpr),
        )
    };
    let fetch = |(k, ks, v, vs): &(DeviceBuffer, DeviceBuffer, DeviceBuffer, DeviceBuffer)| {
        cuda.synchronize().expect("sync");
        let mut out = (
            vec![0i8; k.len()],
            vec![0f32; ks.len()],
            vec![0i8; v.len()],
            vec![0f32; vs.len()],
        );
        k.download_i8(cuda, &mut out.0).expect("download k");
        ks.download(cuda, &mut out.1).expect("download k scales");
        v.download_i8(cuda, &mut out.2).expect("download v");
        vs.download(cuda, &mut out.3).expect("download v scales");
        out
    };

    // The ring holds the older positions the chunk's window can still reach.
    let mut ring = caches(ring_len);
    store_kv_q8_rows(
        cuda,
        &mut ring.0,
        &mut ring.1,
        &mut ring.2,
        &mut ring.3,
        &older_k,
        &older_v,
        0,
        RING_START - ring_len,
        RING_START,
        kv_stride,
        bpr,
        ring_len,
    )
    .expect("store older rows into the ring");
    let mut staging = Q8ChunkStaging::new(cuda, RING_N, kv_stride).expect("staging");
    let mut ring_out = alloc(cuda, DType::F32, RING_N * q_dim);
    attention_prefill_q8_ring(
        cuda,
        &q,
        &chunk_k,
        &chunk_v,
        &mut ring.0,
        &mut ring.2,
        &mut ring.1,
        &mut ring.3,
        &mut staging,
        &mut ring_out,
        RING_N,
        RING_START,
        kv_stride,
        head_dim,
        n_head,
        KV_HEADS,
        ring_len,
        bpr,
        scale,
        0.0,
        window,
        PrefillBias::default(),
    )
    .expect("q8 ring prefill attention");

    let mut flat = caches(total);
    for (k, v, start, rows) in [
        (&older_k, &older_v, 0, RING_START),
        (&chunk_k, &chunk_v, RING_START, RING_N),
    ] {
        store_kv_q8_rows(
            cuda,
            &mut flat.0,
            &mut flat.1,
            &mut flat.2,
            &mut flat.3,
            k,
            v,
            start,
            0,
            rows,
            kv_stride,
            bpr,
            total,
        )
        .expect("store flat rows");
    }
    let flat_launch = |window: usize| {
        let mut out = alloc(cuda, DType::F32, RING_N * q_dim);
        attention_prefill_q8(
            cuda,
            &q,
            &flat.0,
            &flat.2,
            &flat.1,
            &flat.3,
            &mut out,
            RING_N,
            RING_START,
            kv_stride,
            head_dim,
            n_head,
            KV_HEADS,
            total,
            bpr,
            scale,
            0.0,
            window,
            PrefillBias::default(),
        )
        .expect("flat q8 prefill attention");
        download(cuda, &out, RING_N * q_dim)
    };

    let flat_cache = fetch(&flat);
    let mut flat_tail = (
        vec![0i8; ring_len * kv_stride],
        vec![0f32; ring_len * bpr],
        vec![0i8; ring_len * kv_stride],
        vec![0f32; ring_len * bpr],
    );
    for pos in total - ring_len..total {
        let slot = pos % ring_len;
        let (q_dst, s_dst) = (
            slot * kv_stride..(slot + 1) * kv_stride,
            slot * bpr..(slot + 1) * bpr,
        );
        let (q_src, s_src) = (
            pos * kv_stride..(pos + 1) * kv_stride,
            pos * bpr..(pos + 1) * bpr,
        );
        flat_tail.0[q_dst.clone()].copy_from_slice(&flat_cache.0[q_src.clone()]);
        flat_tail.1[s_dst.clone()].copy_from_slice(&flat_cache.1[s_src.clone()]);
        flat_tail.2[q_dst].copy_from_slice(&flat_cache.2[q_src]);
        flat_tail.3[s_dst].copy_from_slice(&flat_cache.3[s_src]);
    }
    RingRun {
        ring_out: download(cuda, &ring_out, RING_N * q_dim),
        flat_out: flat_launch(window),
        wrong_window_out: flat_launch(window - 1),
        ring_cache: fetch(&ring),
        flat_tail,
    }
}

/// A chunk that wraps a sliding-window ring several times attends each row
/// over exactly the keys, and the f16 values of them, that a store-first
/// launch over an unwrapped cache reads, so the outputs are bit-identical; and
/// the ring ends holding the bytes the unwrapped cache holds for the last
/// `ring_len` positions. A window one shorter changes the output, so equality
/// is not vacuous.
#[test]
fn a_chunk_that_wraps_a_q8_ring_matches_the_unwrapped_launch() {
    let Some(cuda) = device_or_skip() else { return };
    let _guard = mantle_testkit::gpu_lock();
    // 32 takes the scalar kernel, 64 the tensor-core kernel; a window equal to
    // the ring and one shorter than it.
    for (head_dim, ring_len, window) in [(32usize, 64usize, 64usize), (64, 64, 48), (64, 40, 40)] {
        let run = ring_run(&cuda, head_dim, ring_len, window);
        let name = format!("head_dim {head_dim}, ring {ring_len}, window {window}");
        let differing = run
            .ring_out
            .iter()
            .zip(&run.flat_out)
            .filter(|(a, b)| a.to_bits() != b.to_bits())
            .count();
        let wrong = check(&name, &run.flat_out, &run.wrong_window_out, false);
        println!(
            "{name}: {differing} outputs differ in bits; a window one shorter moves them {wrong:e}"
        );
        assert_eq!(
            differing, 0,
            "{name}: the ring launch must match the unwrapped launch bit for bit"
        );
        assert!(
            wrong > ABS_TOL,
            "{name}: a shorter window moved the output only {wrong:e}"
        );
        assert!(
            run.ring_cache == run.flat_tail,
            "{name}: the ring must hold the last {ring_len} positions' bytes"
        );
    }
}

/// A q8 block whose absmax lies past the f16 range dequantises to values the
/// tile cannot hold. They saturate at the f16 limit, as the CPU f16 store does,
/// instead of turning into infinities that softmax spreads as NaN. No softcap,
/// because its tanh would turn an infinite score back into a finite one.
#[test]
fn tiled_q8_saturates_values_past_the_f16_range() {
    let Some(cuda) = device_or_skip() else { return };
    let _guard = mantle_testkit::gpu_lock();
    // 32 takes the one-element loads, 64 the eight-element loads.
    for head_dim in [32usize, 64] {
        let n_head = KV_HEADS * 2;
        let kv_stride = KV_HEADS * head_dim;
        let q_dim = n_head * head_dim;
        let rows = START + N;
        let huge = |seed| {
            let mut values = fill(rows * kv_stride, seed);
            for row in values.chunks_mut(kv_stride) {
                row[3] = 1.0e5;
                row[kv_stride - 1] = -1.0e5;
            }
            upload_f32(&cuda, &values)
        };
        let (k, v) = (huge(21), huge(22));
        let mut cache = Q8Cache::new(&cuda, kv_stride);
        cache.store_rows(&cuda, &k, &v, 0, rows, kv_stride);

        let q = upload_f32(&cuda, &fill(N * q_dim, 23));
        let mut out = alloc(&cuda, DType::F32, N * q_dim);
        attention_prefill_q8(
            &cuda,
            &q,
            &cache.k,
            &cache.v,
            &cache.k_scales,
            &cache.v_scales,
            &mut out,
            N,
            START,
            kv_stride,
            head_dim,
            n_head,
            KV_HEADS,
            CACHE_LEN,
            cache.blocks_per_row,
            1.0 / (head_dim as f32).sqrt(),
            0.0,
            0,
            PrefillBias::default(),
        )
        .expect("tiled q8 prefill attention");
        let out = download(&cuda, &out, N * q_dim);
        let bad = out.iter().filter(|v| !v.is_finite()).count();
        assert_eq!(
            bad,
            0,
            "head_dim {head_dim}: {bad} of {} outputs not finite",
            out.len()
        );
    }
}
