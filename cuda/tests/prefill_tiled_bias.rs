//! The tiled prefill attention with attention sinks and a relative-position
//! bias (Inkling's attention) against the per-row batch kernel the looped
//! prefill used before, `attention_batch_mixed_biased`.
//!
//! Both read the same cache. The tiled path adds the bias from a table that
//! `rel_bias_table` fills, so it differs from the reference only in the f16
//! staging of K/V (exact for an f16 cache), the f16 operands of the
//! tensor-core kernel, the order its sums associate, and the bias dot
//! product's summation order.
//!
//! `head_dim` 64 and 128 take the tensor-core kernel on sm_80+; 32 takes the
//! scalar kernel. The bias extent is shorter than the keys a row reaches, so
//! keys past it (which get no bias) are covered.
//!
//! Without a CUDA device the tests print why they skipped.

use mantle_cuda::{
    AttentionBiasInputs, Cuda, DType, DeviceBuffer, PrefillBias, Q8ChunkStaging,
    attention_batch_mixed_biased, attention_prefill_f16, attention_prefill_f16_supported,
    attention_prefill_q8_ring, rel_bias_table, store_kv_f16_rows, store_kv_q8_rows,
};

const KV_HEADS: usize = 8;
/// Query rows: not a multiple of any tile, several key tiles long.
const N: usize = 150;
/// Positions already in the cache, so rows read older keys as well.
const START: usize = 70;
const CACHE_LEN: usize = 256;
const D_REL: usize = 16;
/// Shorter than the keys most rows reach, so some keys get no bias.
const EXTENT: usize = 48;

/// Same bound as the unbiased tiled gate (`prefill_tiled_q8.rs`): the f16
/// operands of the tiled kernels give a relative 2^-11 per rounded operand.
const ABS_TOL: f32 = 1e-3;
const REL_TOL: f32 = 1e-3;

fn device_or_skip() -> Option<Cuda> {
    match Cuda::new() {
        Ok(cuda) => Some(cuda),
        Err(error) if error.is_unavailable() => {
            println!("skipping tiled biased prefill attention: {error}");
            None
        }
        Err(error) => panic!("CUDA: {error}"),
    }
}

fn alloc(cuda: &Cuda, dtype: DType, len: usize) -> DeviceBuffer {
    cuda.alloc_typed(dtype, len)
        .unwrap_or_else(|error| panic!("alloc {len} {dtype:?}: {error}"))
}

fn upload(cuda: &Cuda, values: &[f32]) -> DeviceBuffer {
    cuda.alloc_from(values)
        .unwrap_or_else(|error| panic!("upload f32: {error}"))
}

fn download(cuda: &Cuda, buffer: &DeviceBuffer, len: usize) -> Vec<f32> {
    cuda.synchronize().expect("sync");
    let mut out = vec![0.0f32; len];
    buffer.download(cuda, &mut out).expect("download f32");
    out
}

/// Deterministic pseudo-random values in `[-amp, amp)`.
fn fill(len: usize, seed: u64, amp: f32) -> Vec<f32> {
    let mut state = seed.wrapping_mul(6364136223846793005).wrapping_add(1);
    (0..len)
        .map(|_| {
            state = state
                .wrapping_mul(6364136223846793005)
                .wrapping_add(1442695040888963407);
            amp * (((state >> 40) as f32 / (1u32 << 23) as f32) - 1.0)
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

#[derive(Clone, Copy, PartialEq)]
enum Kv {
    F16,
    Q8,
}

/// One layout's inputs: queries, older and chunk K/V, sinks, relative states
/// and projection.
struct Case {
    head_dim: usize,
    n_head: usize,
    kv_stride: usize,
    window: usize,
    q: DeviceBuffer,
    older_k: DeviceBuffer,
    older_v: DeviceBuffer,
    chunk_k: DeviceBuffer,
    chunk_v: DeviceBuffer,
    sinks: DeviceBuffer,
    rel_states: DeviceBuffer,
    rel_proj: DeviceBuffer,
}

impl Case {
    fn new(cuda: &Cuda, head_dim: usize, group: usize, window: usize) -> Self {
        let n_head = KV_HEADS * group;
        let kv_stride = KV_HEADS * head_dim;
        Self {
            head_dim,
            n_head,
            kv_stride,
            window,
            q: upload(cuda, &fill(N * n_head * head_dim, 1, 1.0)),
            older_k: upload(cuda, &fill(START * kv_stride, 2, 1.0)),
            older_v: upload(cuda, &fill(START * kv_stride, 3, 1.0)),
            chunk_k: upload(cuda, &fill(N * kv_stride, 4, 1.0)),
            chunk_v: upload(cuda, &fill(N * kv_stride, 5, 1.0)),
            // A row spreads its weight over about a hundred keys, so a sink
            // takes a real share only when it is a few units above the scores.
            sinks: upload(cuda, &fill(N * n_head, 6, 6.0)),
            rel_states: upload(cuda, &fill(N * n_head * D_REL, 7, 0.5)),
            rel_proj: upload(cuda, &fill(EXTENT * D_REL, 8, 0.5)),
        }
    }

    fn scale(&self) -> f32 {
        1.0 / (self.head_dim as f32).sqrt()
    }

    fn q_elems(&self) -> usize {
        N * self.n_head * self.head_dim
    }

    fn table(&self, cuda: &Cuda) -> DeviceBuffer {
        let mut table = alloc(cuda, DType::F32, N * self.n_head * EXTENT);
        rel_bias_table(
            cuda,
            &self.rel_states,
            &self.rel_proj,
            &mut table,
            N,
            self.n_head,
            D_REL,
            EXTENT,
        )
        .expect("rel bias table");
        table
    }
}

/// A cache of either type holding the older positions, and optionally the
/// chunk too (the reference reads every position from the cache).
struct Cache {
    k: DeviceBuffer,
    v: DeviceBuffer,
    k_scales: DeviceBuffer,
    v_scales: DeviceBuffer,
    blocks_per_row: usize,
}

impl Cache {
    fn new(cuda: &Cuda, case: &Case, kv: Kv, with_chunk: bool) -> Self {
        let stride = case.kv_stride;
        let blocks_per_row = stride.div_ceil(32);
        let (dtype, scale_len) = match kv {
            Kv::F16 => (DType::F16, 1),
            Kv::Q8 => (DType::I8, CACHE_LEN * blocks_per_row),
        };
        let mut cache = Self {
            k: alloc(cuda, dtype, CACHE_LEN * stride),
            v: alloc(cuda, dtype, CACHE_LEN * stride),
            k_scales: alloc(cuda, DType::F32, scale_len),
            v_scales: alloc(cuda, DType::F32, scale_len),
            blocks_per_row,
        };
        let mut parts = vec![(&case.older_k, &case.older_v, 0, START)];
        if with_chunk {
            parts.push((&case.chunk_k, &case.chunk_v, START, N));
        }
        for (k, v, start, rows) in parts {
            match kv {
                Kv::F16 => store_kv_f16_rows(
                    cuda,
                    &mut cache.k,
                    &mut cache.v,
                    k,
                    v,
                    start,
                    0,
                    rows,
                    stride,
                    CACHE_LEN,
                ),
                Kv::Q8 => store_kv_q8_rows(
                    cuda,
                    &mut cache.k,
                    &mut cache.k_scales,
                    &mut cache.v,
                    &mut cache.v_scales,
                    k,
                    v,
                    start,
                    0,
                    rows,
                    stride,
                    blocks_per_row,
                    CACHE_LEN,
                ),
            }
            .expect("store rows");
        }
        cache
    }
}

/// The per-row reference over a cache holding the chunk, with the given
/// sinks and relative bias.
fn reference(
    cuda: &Cuda,
    case: &Case,
    kv: Kv,
    sinks: Option<&DeviceBuffer>,
    rel: Option<(&DeviceBuffer, &DeviceBuffer)>,
) -> Vec<f32> {
    let cache = Cache::new(cuda, case, kv, true);
    let mut out = alloc(cuda, DType::F32, case.q_elems());
    let q8 = kv == Kv::Q8;
    attention_batch_mixed_biased(
        cuda,
        &case.q,
        &mut out,
        (!q8).then_some(&cache.k),
        (!q8).then_some(&cache.v),
        q8.then_some(&cache.k),
        q8.then_some(&cache.v),
        q8.then_some(&cache.k_scales),
        q8.then_some(&cache.v_scales),
        q8,
        q8,
        N,
        START,
        case.kv_stride,
        case.head_dim,
        case.n_head,
        KV_HEADS,
        CACHE_LEN,
        cache.blocks_per_row,
        case.scale(),
        30.0,
        case.window,
        false,
        AttentionBiasInputs {
            sinks,
            rel_bias: rel.map(|(states, proj)| (states, proj, D_REL, EXTENT)),
        },
    )
    .expect("per-row biased attention");
    download(cuda, &out, case.q_elems())
}

/// The tiled path as the looped prefill runs it: the chunk attended from its
/// own rows and stored afterwards.
fn tiled(cuda: &Cuda, case: &Case, kv: Kv, table: &DeviceBuffer) -> Vec<f32> {
    let mut cache = Cache::new(cuda, case, kv, false);
    let mut out = alloc(cuda, DType::F32, case.q_elems());
    let bias = PrefillBias {
        sinks: Some(&case.sinks),
        rel: Some((table, EXTENT)),
    };
    match kv {
        Kv::F16 => attention_prefill_f16(
            cuda,
            &case.q,
            Some(&case.chunk_k),
            Some(&case.chunk_v),
            &cache.k,
            &cache.v,
            &mut out,
            N,
            START,
            case.kv_stride,
            case.head_dim,
            case.n_head,
            KV_HEADS,
            CACHE_LEN,
            case.scale(),
            30.0,
            case.window,
            bias,
        ),
        Kv::Q8 => {
            let mut staging = Q8ChunkStaging::new(cuda, N, case.kv_stride).expect("staging");
            attention_prefill_q8_ring(
                cuda,
                &case.q,
                &case.chunk_k,
                &case.chunk_v,
                &mut cache.k,
                &mut cache.v,
                &mut cache.k_scales,
                &mut cache.v_scales,
                &mut staging,
                &mut out,
                N,
                START,
                case.kv_stride,
                case.head_dim,
                case.n_head,
                KV_HEADS,
                CACHE_LEN,
                cache.blocks_per_row,
                case.scale(),
                30.0,
                case.window,
                bias,
            )
        }
    }
    .expect("tiled biased attention");
    download(cuda, &out, case.q_elems())
}

/// The tiled kernels match the per-row reference with sinks and a relative
/// bias, on both caches and both kernel variants, and the comparison can
/// fail: dropping the sinks or the bias from the reference misses by far more
/// than the tolerance.
#[test]
fn tiled_prefill_with_sinks_and_relative_bias_matches_the_per_row_kernel() {
    let Some(cuda) = device_or_skip() else { return };
    let _guard = mantle_testkit::gpu_lock();
    // (head_dim, group, window): 32 takes the scalar kernel; 64 and 128 the
    // tensor-core kernel. Group 3 is Inkling's (24 heads over 8 KV heads).
    let cases = [
        (32usize, 3usize, 0usize),
        (64, 1, 0),
        (64, 3, 40),
        (128, 3, 0),
        (128, 3, 100),
    ];
    for (head_dim, group, window) in cases {
        assert!(
            attention_prefill_f16_supported(&cuda, head_dim, KV_HEADS * group, KV_HEADS)
                .expect("supported"),
            "the tiled kernel must take head_dim {head_dim}, group {group}"
        );
        let case = Case::new(&cuda, head_dim, group, window);
        let table = case.table(&cuda);
        for kv in [Kv::F16, Kv::Q8] {
            let name = format!(
                "{} head_dim {head_dim}, group {group}, window {window}",
                if kv == Kv::F16 { "f16" } else { "q8" }
            );
            let got = tiled(&cuda, &case, kv, &table);
            let rel = Some((&case.rel_states, &case.rel_proj));
            let matching = check(
                &name,
                &got,
                &reference(&cuda, &case, kv, Some(&case.sinks), rel),
                true,
            );
            let no_sinks = check(&name, &got, &reference(&cuda, &case, kv, None, rel), false);
            let no_bias = check(
                &name,
                &got,
                &reference(&cuda, &case, kv, Some(&case.sinks), None),
                false,
            );
            println!(
                "{name}: max |delta| {matching:e} (without sinks {no_sinks:e}, without bias {no_bias:e})"
            );
            for (what, miss) in [("sinks", no_sinks), ("bias", no_bias)] {
                assert!(
                    miss > 10.0 * (ABS_TOL + REL_TOL),
                    "{name}: dropping the {what} moved the output only {miss:e}"
                );
            }
        }
    }
}
