//! The split decode attention, against the un-split batched kernel.
//!
//! Decode attention splits its KV scan over blocks whenever the context is long
//! enough (`decode_chunks` above one). The batched kernel
//! (`attention_inner_f16_cache_batch`) is the same online-softmax recurrence
//! walked by one block per query row, so it stays the reference: identical
//! inputs through both must agree to f32 rounding, in both cache layouts, and
//! across the sliding-window ring wrap that the chunks have to straddle.
//!
//! Every case asserts the split was actually taken, so a policy change that
//! quietly dropped to one chunk cannot turn this into a no-op.
//!
//! Without a CUDA device the test prints why it skipped.

use mantle_cuda::{
    AttentionSplits, Cuda, DType, DeviceBuffer, attention_inner_f16_cache,
    attention_inner_f16_cache_batch, attention_inner_mixed_cache,
    attention_inner_mixed_cache_batch, convert_f32_to_f16, decode_chunks, decode_heads_per_warp,
};

/// Context lengths that force a split scan at every geometry below, from just
/// past the shortest chunk floor (97 positions) to the longest (7001).
const CONTEXTS: [usize; 4] = [97, 1261, 2001, 7001];

/// Query head layouts `(head_dim, n_head, kv_heads, pad)`. The two head dims the
/// device path runs in the corpus at GQA ratios 5 and 2; head_dim 64 at 12 heads,
/// which leaves the last head block partly empty and whose group of 3 is not a
/// power of two; and head_dim 64 with a padded stash stride, which drops the
/// vector lane shape and takes the strided fallback. `pad` widens the KV stride
/// past `kv_heads * head_dim`.
const GEOMETRIES: [(usize, usize, usize, usize); 4] = [
    (64, 40, 8, 0),
    (128, 16, 8, 0),
    (64, 12, 4, 0),
    (64, 12, 4, 2),
];

fn device_or_skip() -> Option<Cuda> {
    match Cuda::new() {
        Ok(cuda) => Some(cuda),
        Err(error) if error.is_unavailable() => {
            println!("skipping split decode attention: {error}");
            None
        }
        Err(error) => panic!("cuda: {error}"),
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

fn upload_i8(cuda: &Cuda, values: &[i8]) -> DeviceBuffer {
    let buffer = alloc(cuda, DType::I8, values.len());
    buffer.upload_i8(cuda, values).expect("upload i8");
    buffer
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

/// Quantizes a cache to absmax int8 per 32-element block, the layout the Q8 store
/// writes. Returns the data and the per-block scales.
fn quantize_q8(values: &[f32], rows: usize, stride: usize) -> (Vec<i8>, Vec<f32>) {
    let blocks = stride / 32;
    let mut data = vec![0i8; rows * stride];
    let mut scales = vec![0.0f32; rows * blocks];
    for row in 0..rows {
        for block in 0..blocks {
            let base = row * stride + block * 32;
            let absmax = values[base..base + 32]
                .iter()
                .fold(0.0f32, |acc, value| acc.max(value.abs()));
            let scale = if absmax > 0.0 { absmax / 127.0 } else { 0.0 };
            scales[row * blocks + block] = scale;
            for offset in 0..32 {
                let quantized = match scale > 0.0 {
                    true => (values[base + offset] / scale).round().clamp(-127.0, 127.0),
                    false => 0.0,
                };
                data[base + offset] = quantized as i8;
            }
        }
    }
    (data, scales)
}

fn check(name: &str, got: &[f32], want: &[f32]) {
    assert_eq!(got.len(), want.len(), "{name}: length");
    let mut worst = 0.0f32;
    for (index, (got, want)) in got.iter().zip(want).enumerate() {
        assert!(
            got.is_finite() && want.is_finite(),
            "{name}: [{index}] got {got:?} want {want:?}"
        );
        let diff = (got - want).abs();
        let allowed = 1e-5 + 1e-5 * want.abs();
        assert!(
            diff <= allowed,
            "{name}: [{index}] got {got:?} want {want:?} (|diff| = {diff:e}, allowed {allowed:e})"
        );
        worst = worst.max(diff);
    }
    println!("{name}: max |delta| {worst:e}");
}

#[test]
fn decode_chunks_policy() {
    // Head dim 64 packs two heads into a warp, so a block covers eight heads.
    assert_eq!(decode_heads_per_warp(64), 2);
    assert_eq!(decode_heads_per_warp(128), 1);
    assert_eq!(decode_heads_per_warp(32), 1);
    assert_eq!(decode_chunks(1, 40, 64), 1, "one position cannot be split");
    assert_eq!(
        decode_chunks(16, 40, 64),
        1,
        "one chunk at the minimum size for a two-head warp"
    );
    assert_eq!(
        decode_chunks(17, 40, 64),
        2,
        "a second chunk for 17 positions"
    );
    assert_eq!(
        decode_chunks(32, 40, 128),
        1,
        "one chunk at the minimum size for a one-head warp"
    );
    // Granite 40 heads at head_dim 64: five blocks per chunk, so 39 chunks
    // reach the 192-block target.
    assert_eq!(decode_chunks(8192, 40, 64), 39);
    // The same heads at head_dim 128 put one head in a warp: ten blocks per
    // chunk reach the target at 20 chunks.
    assert_eq!(decode_chunks(8192, 40, 128), 20);
    // Qwen3 16 heads: four blocks per chunk needs 48 chunks to fill.
    assert_eq!(decode_chunks(8192, 16, 128), 48);
    assert_eq!(
        decode_chunks(8192, 8, 128),
        64,
        "capped by the partial rows"
    );
    assert_eq!(
        decode_chunks(1 << 20, 16, 128),
        48,
        "capped, not proportional"
    );
}

#[test]
fn split_decode_matches_unsplit_f16() {
    let Some(cuda) = device_or_skip() else { return };
    let softcap = 30.0;

    for (head_dim, n_head, kv_heads, pad) in GEOMETRIES {
        let kv_stride = kv_heads * head_dim + pad;
        let q_dim = n_head * head_dim;
        let scale = 1.0 / (head_dim as f32).sqrt();
        let q = upload_f32(&cuda, &fill(q_dim, 11));

        for context in CONTEXTS {
            // An exact ring that fits the context, then two sliding-window rings
            // short enough that the wrap lands inside the split.
            for (cache_len, label) in [(context + 1, "no ring"), (64, "ring 64"), (160, "ring 160")]
            {
                let positions = cache_len * kv_stride;
                let k_f32 = upload_f32(&cuda, &fill(positions, 7 + context as u64));
                let v_f32 = upload_f32(&cuda, &fill(positions, 13 + context as u64));
                let mut k = alloc(&cuda, DType::F16, positions);
                let mut v = alloc(&cuda, DType::F16, positions);
                convert_f32_to_f16(&cuda, &mut k, &k_f32).expect("k to f16");
                convert_f32_to_f16(&cuda, &mut v, &v_f32).expect("v to f16");

                let pos = context - 1;
                // A wrapping ring may only scan the slots it still holds. The
                // kernel used to reduce the position modulo `cache_len` and read
                // overwritten slots; since `e66342f` that is an error, so the
                // window starts where the ring does.
                let start = (pos + 1).saturating_sub(cache_len);
                let n_chunks = decode_chunks(pos - start + 1, n_head, head_dim);
                assert!(
                    n_chunks > 1,
                    "hd {head_dim} pos {pos} {label}: expected a split scan, got {n_chunks} chunk"
                );

                let mut splits = AttentionSplits::new(&cuda, q_dim, n_head).expect("splits");
                let mut split_out = alloc(&cuda, DType::F32, q_dim);
                attention_inner_f16_cache(
                    &cuda,
                    &q,
                    &k,
                    &v,
                    &mut split_out,
                    &mut splits,
                    pos,
                    start,
                    kv_stride,
                    head_dim,
                    n_head,
                    kv_heads,
                    cache_len,
                    cache_len <= pos,
                    scale,
                    softcap,
                )
                .expect("split decode");

                let mut unsplit_out = alloc(&cuda, DType::F32, q_dim);
                attention_inner_f16_cache_batch(
                    &cuda,
                    &q,
                    &k,
                    &v,
                    &mut unsplit_out,
                    1,
                    pos,
                    kv_stride,
                    head_dim,
                    n_head,
                    kv_heads,
                    cache_len,
                    scale,
                    softcap,
                    // The batched launch has no `start`, so the scan the split
                    // call takes from `start` is a window of its length here.
                    pos + 1 - start,
                    cache_len <= pos,
                )
                .expect("unsplit decode");

                check(
                    &format!(
                        "f16 hd {head_dim} heads {n_head} pad {pad} pos {pos} {label} chunks {n_chunks}"
                    ),
                    &download(&cuda, &split_out, q_dim),
                    &download(&cuda, &unsplit_out, q_dim),
                );
            }
        }
    }
}

#[test]
fn split_decode_matches_unsplit_q8() {
    let Some(cuda) = device_or_skip() else { return };

    for (head_dim, n_head, kv_heads, pad) in GEOMETRIES {
        // The q8 layout puts one scale per 32-element block, so its stride is
        // always a multiple of 32 and cannot be padded; the padded case is the
        // f16 strided fallback only.
        if pad != 0 {
            continue;
        }
        let kv_stride = kv_heads * head_dim + pad;
        let blocks_per_row = kv_stride / 32;
        let q_dim = n_head * head_dim;
        let scale = 1.0 / (head_dim as f32).sqrt();
        let q = upload_f32(&cuda, &fill(q_dim, 17));

        for context in CONTEXTS {
            // A ring shorter than every context, so the split chunks wrap too,
            // then one ring that holds the whole context.
            for rows in [128, context + 1] {
                let positions = rows * kv_stride;
                let (k_q8, k_scales) = quantize_q8(&fill(positions, 5), rows, kv_stride);
                let (v_q8, v_scales) = quantize_q8(&fill(positions, 23), rows, kv_stride);

                let k = upload_i8(&cuda, &k_q8);
                let v = upload_i8(&cuda, &v_q8);
                let k_scales_dev = upload_f32(&cuda, &k_scales);
                let v_scales_dev = upload_f32(&cuda, &v_scales);

                let pos = context - 1;
                // Same window correction as the f16 case above.
                let start = (pos + 1).saturating_sub(rows);
                let n_chunks = decode_chunks(pos - start + 1, n_head, head_dim);
                assert!(
                    n_chunks > 1,
                    "hd {head_dim} pos {pos}: expected a split scan, got {n_chunks} chunk"
                );

                let mut splits = AttentionSplits::new(&cuda, q_dim, n_head).expect("splits");
                let mut split_out = alloc(&cuda, DType::F32, q_dim);
                attention_inner_mixed_cache(
                    &cuda,
                    &q,
                    &mut split_out,
                    &mut splits,
                    None,
                    None,
                    Some(&k),
                    Some(&v),
                    Some(&k_scales_dev),
                    Some(&v_scales_dev),
                    true,
                    true,
                    pos,
                    start,
                    kv_stride,
                    head_dim,
                    n_head,
                    kv_heads,
                    rows,
                    blocks_per_row,
                    rows <= pos,
                    scale,
                    0.0,
                )
                .expect("split q8 decode");

                let mut unsplit_out = alloc(&cuda, DType::F32, q_dim);
                attention_inner_mixed_cache_batch(
                    &cuda,
                    &q,
                    &mut unsplit_out,
                    None,
                    None,
                    Some(&k),
                    Some(&v),
                    Some(&k_scales_dev),
                    Some(&v_scales_dev),
                    true,
                    true,
                    1,
                    pos,
                    kv_stride,
                    head_dim,
                    n_head,
                    kv_heads,
                    rows,
                    blocks_per_row,
                    scale,
                    0.0,
                    // Same window reconstruction as the f16 case.
                    pos + 1 - start,
                    rows <= pos,
                )
                .expect("unsplit q8 decode");

                check(
                    &format!(
                        "q8 hd {head_dim} heads {n_head} pos {pos} rows {rows} chunks {n_chunks}"
                    ),
                    &download(&cuda, &split_out, q_dim),
                    &download(&cuda, &unsplit_out, q_dim),
                );
            }
        }
    }
}
