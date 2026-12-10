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
    AttentionBiasInputs, AttentionSplits, Cuda, DType, DeviceBuffer, attention_decode_mixed_biased,
    attention_decode_mixed_biased_dev, attention_inner_f16_cache, attention_inner_f16_cache_batch,
    attention_inner_f16_cache_dev, attention_inner_mixed_cache, attention_inner_mixed_cache_batch,
    convert_f32_to_f16, decode_chunks, decode_head_warps, store_kv_pairs_f16,
    store_kv_pairs_f16_dev, store_kv_pairs_q8_row_broadcast, store_kv_pairs_q8_row_broadcast_dev,
};

/// Context lengths that force a split scan at every geometry below, from just
/// past the shortest chunk floor (385 positions) to the longest (7001).
const CONTEXTS: [usize; 4] = [385, 1261, 2001, 7001];

/// Query head layouts `(head_dim, n_head, kv_heads, pad)`. The two head dims the
/// device path runs in the corpus at GQA ratios 5 and 2; head_dim 64 at 12 heads,
/// which leaves the last head block partly empty and whose group of 3 is not a
/// power of two; and head_dim 64 with a padded stash stride, which drops the
/// vector lane shape and takes the strided fallback. `pad` widens the KV stride
/// past `kv_heads * head_dim`.
const GEOMETRIES: [(usize, usize, usize, usize); 27] = [
    (64, 40, 8, 0),
    (64, 12, 2, 0),
    (64, 14, 2, 0),
    (64, 16, 2, 0),
    (64, 18, 2, 0),
    (64, 32, 2, 0),
    (64, 33, 1, 0),
    (64, 128, 1, 0),
    (64, 10, 4, 0),
    (128, 10, 2, 0),
    (128, 12, 2, 0),
    (128, 14, 2, 0),
    (128, 18, 2, 0),
    (128, 34, 2, 0),
    (128, 33, 1, 0),
    (128, 128, 1, 0),
    (128, 16, 8, 0),
    (64, 12, 4, 0),
    (64, 12, 4, 2),
    // Gemma-style heads: one KV head under eight query heads at 256, and two KV
    // heads under eight at 512, which puts two vectors on each lane.
    (256, 8, 1, 0),
    (256, 6, 2, 0),
    (256, 10, 2, 0),
    (256, 18, 2, 0),
    (512, 8, 2, 0),
    // One query head per KV head, a GQA group of 8 over 4 KV heads, and head
    // counts that do not divide, which keep one head per warp.
    (128, 8, 8, 0),
    (128, 32, 4, 0),
    (128, 10, 4, 0),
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

/// Largest absolute difference between two equal-length rows.
fn max_delta(a: &[f32], b: &[f32]) -> f32 {
    a.iter()
        .zip(b)
        .fold(0.0f32, |worst, (a, b)| worst.max((a - b).abs()))
}

/// `check`, plus the same distance to a reference computed from the wrong input
/// (one position short). A gate that cannot tell right from wrong passes
/// anything, so the residual is printed beside that distance and has to sit far
/// below it.
fn check_discriminating(name: &str, got: &[f32], want: &[f32], wrong: &[f32]) {
    check(name, got, want);
    let residual = max_delta(got, want);
    let wrong_delta = max_delta(got, wrong);
    println!("{name}: residual {residual:e}, wrong-input distance {wrong_delta:e}");
    assert!(
        wrong_delta > 50.0 * residual.max(1e-9),
        "{name}: residual {residual:e} is not far enough below the wrong-input distance {wrong_delta:e}"
    );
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
    const SMS: usize = 16;
    assert_eq!(decode_chunks(1, 40, SMS), 1, "one position cannot be split");
    assert_eq!(
        decode_chunks(8, 40, SMS),
        1,
        "one chunk at the minimum size"
    );
    assert_eq!(decode_chunks(9, 40, SMS), 2, "a second chunk past it");
    // 40 head warps are ten blocks per chunk, so 4 chunks fill the 32 blocks
    // two per SM.
    assert_eq!(decode_chunks(8192, 40, SMS), 4);
    // 8 head warps are two blocks per chunk and need 16 chunks.
    assert_eq!(decode_chunks(8192, 8, SMS), 16);
    // 2 head warps pack 2 chunks per block, so 32 blocks need 64 chunks.
    assert_eq!(decode_chunks(8192, 2, SMS), 64);
    assert_eq!(
        decode_chunks(1 << 20, 2, SMS),
        64,
        "capped, not proportional"
    );
    // 1 head warp packs 4 chunks per block, hitting the 128-chunk cap.
    assert_eq!(decode_chunks(1 << 20, 1, SMS), 128);
    // A wider device splits wider, up to the partial rows reserved.
    assert_eq!(decode_chunks(8192, 40, 2 * SMS), 7);
    assert_eq!(
        decode_chunks(1 << 20, 2, 8 * SMS),
        128,
        "capped by the partial rows"
    );
    // A group of 3 to 8 heads at one vector per lane takes one warp (head_dim 64/128);
    // wider head_dims cap at four heads per warp so registers stay in bounds.
    assert_eq!(decode_head_warps(32, 4, 128), 8);
    assert_eq!(decode_head_warps(40, 8, 64), 8);
    assert_eq!(decode_head_warps(12, 2, 64), 2);
    assert_eq!(decode_head_warps(14, 2, 128), 4);
    assert_eq!(decode_head_warps(6, 2, 64), 2);
    assert_eq!(decode_head_warps(18, 2, 64), 6);
    assert_eq!(decode_head_warps(16, 8, 128), 8);
    assert_eq!(decode_head_warps(8, 1, 256), 2);
    assert_eq!(decode_head_warps(8, 1, 512), 4);
    assert_eq!(decode_head_warps(10, 4, 128), 10);
}

#[test]
fn split_decode_matches_unsplit_f16() {
    let Some(cuda) = device_or_skip() else { return };
    for (head_dim, n_head, kv_heads, pad) in GEOMETRIES {
        let kv_stride = kv_heads * head_dim + pad;
        let q_dim = n_head * head_dim;
        let scale = 1.0 / (head_dim as f32).sqrt();
        let q = upload_f32(&cuda, &fill(q_dim, 11));

        for context in CONTEXTS {
            let softcap = if context == CONTEXTS[0] { 0.0 } else { 30.0 };
            // An exact ring that fits the context, then two sliding-window rings
            // short enough that the wrap lands inside the split.
            for (cache_len, label) in [
                (context + 1, "no ring"),
                (160, "ring 160"),
                (256, "ring 256"),
            ] {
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
                let n_chunks = decode_chunks(
                    pos - start + 1,
                    decode_head_warps(n_head, kv_heads, head_dim),
                    cuda.sm_count(),
                );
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

                let mut wrong_out = alloc(&cuda, DType::F32, q_dim);
                attention_inner_f16_cache_batch(
                    &cuda,
                    &q,
                    &k,
                    &v,
                    &mut wrong_out,
                    1,
                    pos - 1,
                    kv_stride,
                    head_dim,
                    n_head,
                    kv_heads,
                    cache_len,
                    scale,
                    softcap,
                    pos - start,
                    cache_len <= pos,
                )
                .expect("wrong-input decode");

                check_discriminating(
                    &format!(
                        "f16 hd {head_dim} heads {n_head} kv {kv_heads} pad {pad} pos {pos} {label} chunks {n_chunks}"
                    ),
                    &download(&cuda, &split_out, q_dim),
                    &download(&cuda, &unsplit_out, q_dim),
                    &download(&cuda, &wrong_out, q_dim),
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
            let softcap = if context == CONTEXTS[0] { 0.0 } else { 30.0 };
            // A ring shorter than every context, so the split chunks wrap too,
            // then one ring that holds the whole context.
            for rows in [160, context + 1] {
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
                let n_chunks = decode_chunks(
                    pos - start + 1,
                    decode_head_warps(n_head, kv_heads, head_dim),
                    cuda.sm_count(),
                );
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
                    softcap,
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
                    softcap,
                    // Same window reconstruction as the f16 case.
                    pos + 1 - start,
                    rows <= pos,
                )
                .expect("unsplit q8 decode");

                let mut wrong_out = alloc(&cuda, DType::F32, q_dim);
                attention_inner_mixed_cache_batch(
                    &cuda,
                    &q,
                    &mut wrong_out,
                    None,
                    None,
                    Some(&k),
                    Some(&v),
                    Some(&k_scales_dev),
                    Some(&v_scales_dev),
                    true,
                    true,
                    1,
                    pos - 1,
                    kv_stride,
                    head_dim,
                    n_head,
                    kv_heads,
                    rows,
                    blocks_per_row,
                    scale,
                    softcap,
                    pos - start,
                    rows <= pos,
                )
                .expect("wrong-input q8 decode");

                check_discriminating(
                    &format!(
                        "q8 hd {head_dim} heads {n_head} pos {pos} rows {rows} chunks {n_chunks}"
                    ),
                    &download(&cuda, &split_out, q_dim),
                    &download(&cuda, &unsplit_out, q_dim),
                    &download(&cuda, &wrong_out, q_dim),
                );
            }
        }
    }
}

/// Sinks and the relative-position bias, which the batched kernel does not take,
/// against a host softmax over the same f16-exact caches. One context stays in a
/// single chunk (the sink is seeded there) and one is split (the reduce seeds it).
#[test]
fn split_decode_sinks_and_bias_match_cpu() {
    let Some(cuda) = device_or_skip() else { return };
    const D_REL: usize = 3;
    const EXTENT: usize = 40;
    let scale = 0.17f32;
    for (head_dim, n_head, kv_heads) in [
        (128usize, 16usize, 4usize),
        (256, 8, 1),
        (64, 6, 2),
        (64, 18, 2),
        (128, 34, 2),
    ] {
        for context in [12usize, 700] {
            let kv_stride = kv_heads * head_dim;
            let q_dim = n_head * head_dim;
            // Multiples of 1/32 up to 1 are exact in f16, so the device sees the
            // same K and V the host does.
            let exact = |len: usize, seed: u64| -> Vec<f32> {
                fill(len, seed)
                    .iter()
                    .map(|v| (v * 32.0).round() / 32.0)
                    .collect()
            };
            let q = exact(q_dim, 3);
            let k = exact(context * kv_stride, 5);
            let v = exact(context * kv_stride, 7);
            let sinks = fill(n_head, 11);
            let states = fill(n_head * D_REL, 13);
            let proj = fill(D_REL * EXTENT, 17);

            let upload_f16 = |values: &[f32]| {
                let f32_buffer = upload_f32(&cuda, values);
                let mut f16_buffer = alloc(&cuda, DType::F16, values.len());
                convert_f32_to_f16(&cuda, &mut f16_buffer, &f32_buffer).expect("to f16");
                f16_buffer
            };
            let (k_dev, v_dev) = (upload_f16(&k), upload_f16(&v));
            let mut proj_t = vec![0.0f32; D_REL * EXTENT];
            for r in 0..D_REL {
                for dist in 0..EXTENT {
                    proj_t[dist * D_REL + r] = proj[r * EXTENT + dist];
                }
            }
            let (q_dev, sinks_dev) = (upload_f32(&cuda, &q), upload_f32(&cuda, &sinks));
            let (states_dev, proj_dev) = (upload_f32(&cuda, &states), upload_f32(&cuda, &proj_t));

            let pos = context - 1;
            let run = |with_sinks: bool, with_bias: bool| -> Vec<f32> {
                let mut out = alloc(&cuda, DType::F32, q_dim);
                let mut splits = AttentionSplits::new(&cuda, q_dim, n_head).expect("splits");
                let extras = AttentionBiasInputs {
                    sinks: with_sinks.then_some(&sinks_dev),
                    rel_bias: with_bias.then_some((&states_dev, &proj_dev, D_REL, EXTENT)),
                };
                attention_decode_mixed_biased(
                    &cuda,
                    &q_dev,
                    &mut out,
                    &mut splits,
                    Some(&k_dev),
                    Some(&v_dev),
                    None,
                    None,
                    None,
                    None,
                    false,
                    false,
                    pos,
                    0,
                    kv_stride,
                    head_dim,
                    n_head,
                    kv_heads,
                    context,
                    0,
                    false,
                    scale,
                    0.0,
                    extras,
                )
                .expect("biased decode");
                download(&cuda, &out, q_dim)
            };

            let host = |with_sinks: bool, with_bias: bool| -> Vec<f32> {
                let mut out = vec![0.0f32; q_dim];
                for h in 0..n_head {
                    let kv_head = h * kv_heads / n_head;
                    let scores: Vec<f32> = (0..context)
                        .map(|t| {
                            let row = t * kv_stride + kv_head * head_dim;
                            let mut dot = 0.0f64;
                            for d in 0..head_dim {
                                dot += f64::from(q[h * head_dim + d]) * f64::from(k[row + d]);
                            }
                            let mut score = dot as f32 * scale;
                            let dist = pos - t;
                            if with_bias && dist < EXTENT {
                                for r in 0..D_REL {
                                    score += states[h * D_REL + r] * proj[r * EXTENT + dist];
                                }
                            }
                            score
                        })
                        .collect();
                    let sink = if with_sinks { Some(sinks[h]) } else { None };
                    let max = scores
                        .iter()
                        .copied()
                        .fold(sink.unwrap_or(f32::MIN), f32::max);
                    let mut denom = sink.map_or(0.0, |s| f64::from((s - max).exp()));
                    for d in 0..head_dim {
                        let mut acc = 0.0f64;
                        for (t, score) in scores.iter().enumerate() {
                            acc += f64::from((score - max).exp())
                                * f64::from(v[t * kv_stride + kv_head * head_dim + d]);
                        }
                        out[h * head_dim + d] = acc as f32;
                    }
                    for score in &scores {
                        denom += f64::from((score - max).exp());
                    }
                    for d in 0..head_dim {
                        out[h * head_dim + d] = (f64::from(out[h * head_dim + d]) / denom) as f32;
                    }
                }
                out
            };

            let plain = host(false, false);
            for (with_sinks, with_bias) in [(true, false), (false, true), (true, true)] {
                let name = format!(
                    "hd {head_dim} heads {n_head} kv {kv_heads} ctx {context} sinks {with_sinks} bias {with_bias}"
                );
                // The wrong input is the same call without the feature, so the
                // check shows the feature changes the answer and the kernel
                // follows the host.
                check_discriminating(
                    &name,
                    &run(with_sinks, with_bias),
                    &host(with_sinks, with_bias),
                    &plain,
                );
            }
        }
    }
}

#[test]
fn dev_meta_store_and_attention_match_scalar_bit_for_bit() {
    let Some(cuda) = device_or_skip() else { return };
    let step_meta = cuda.alloc_i32(2).expect("step_meta");
    let (head_dim, n_head, kv_heads) = (64usize, 12usize, 2usize);
    let kv_stride = kv_heads * head_dim;
    let q_dim = n_head * head_dim;
    let scale = 1.0 / (head_dim as f32).sqrt();
    let cache_len = 16usize;
    let bpr = kv_stride / 32;
    let q = upload_f32(&cuda, &fill(q_dim, 101));
    let mut splits = AttentionSplits::new(&cuda, q_dim, n_head).expect("splits");

    const D_REL: usize = 4;
    const EXTENT: usize = 32;
    let sinks_dev = upload_f32(&cuda, &fill(n_head, 102));
    let rel_states_dev = upload_f32(&cuda, &fill(n_head * D_REL, 103));
    let rel_proj_dev = upload_f32(&cuda, &fill(D_REL * EXTENT, 104));

    // Exercise sequential stores wrapping around a sliding ring cache (`cache_len = 16`),
    // both F16 and Q8 storage, windowed and non-windowed, with sinks & rel_bias,
    // and with chunk counts 1 and 2.
    let mut k_f16_ref = alloc(&cuda, DType::F16, cache_len * kv_stride);
    let mut v_f16_ref = alloc(&cuda, DType::F16, cache_len * kv_stride);
    let mut k_f16_dev = alloc(&cuda, DType::F16, cache_len * kv_stride);
    let mut v_f16_dev = alloc(&cuda, DType::F16, cache_len * kv_stride);

    let mut k_q8_ref = alloc(&cuda, DType::I8, cache_len * kv_stride);
    let mut v_q8_ref = alloc(&cuda, DType::I8, cache_len * kv_stride);
    let mut k_q8_sc_ref = alloc(&cuda, DType::F32, cache_len * bpr);
    let mut v_q8_sc_ref = alloc(&cuda, DType::F32, cache_len * bpr);
    let mut k_q8_dev = alloc(&cuda, DType::I8, cache_len * kv_stride);
    let mut v_q8_dev = alloc(&cuda, DType::I8, cache_len * kv_stride);
    let mut k_q8_sc_dev = alloc(&cuda, DType::F32, cache_len * bpr);
    let mut v_q8_sc_dev = alloc(&cuda, DType::F32, cache_len * bpr);

    let mut out_ref = alloc(&cuda, DType::F32, q_dim);
    let mut out_dev = alloc(&cuda, DType::F32, q_dim);
    let mut out_wrong = alloc(&cuda, DType::F32, q_dim);

    for pos in 0..20usize {
        let k_row = upload_f32(&cuda, &fill(kv_stride, 200 + pos as u64));
        let v_row = upload_f32(&cuda, &fill(kv_stride, 300 + pos as u64));
        let slot = pos % cache_len;
        step_meta
            .upload_i32_async(&cuda, &[0, pos as i32])
            .expect("upload meta");

        store_kv_pairs_f16(
            &cuda,
            &mut k_f16_ref,
            &mut v_f16_ref,
            &k_row,
            &v_row,
            slot,
            kv_stride,
        )
        .expect("f16 ref");
        store_kv_pairs_f16_dev(
            &cuda,
            &mut k_f16_dev,
            &mut v_f16_dev,
            &k_row,
            &v_row,
            &step_meta,
            cache_len,
            kv_stride,
        )
        .expect("f16 dev");

        store_kv_pairs_q8_row_broadcast(
            &cuda,
            &mut k_q8_ref,
            &mut k_q8_sc_ref,
            &mut v_q8_ref,
            &mut v_q8_sc_ref,
            &k_row,
            &v_row,
            slot,
            kv_stride,
            bpr,
        )
        .expect("q8 ref");
        store_kv_pairs_q8_row_broadcast_dev(
            &cuda,
            &mut k_q8_dev,
            &mut k_q8_sc_dev,
            &mut v_q8_dev,
            &mut v_q8_sc_dev,
            &k_row,
            &v_row,
            &step_meta,
            cache_len,
            kv_stride,
            bpr,
        )
        .expect("q8 dev");

        // Compare outputs at pos = 0, 7, 15, 19 across both windowed and full KV cache.
        if !matches!(pos, 0 | 7 | 15 | 19) {
            continue;
        }
        let window = 10usize;
        let start = pos.saturating_sub(window - 1);
        let ring = pos >= cache_len;
        // Ensure when ring is false we fit `cache_len`, and when ring is true `window < cache_len`.
        let n_chunks = decode_chunks(
            pos - start + 1,
            decode_head_warps(n_head, kv_heads, head_dim),
            cuda.sm_count(),
        );
        attention_inner_f16_cache(
            &cuda,
            &q,
            &k_f16_ref,
            &v_f16_ref,
            &mut out_ref,
            &mut splits,
            pos,
            start,
            kv_stride,
            head_dim,
            n_head,
            kv_heads,
            cache_len,
            ring,
            scale,
            0.0,
        )
        .expect("f16 attn ref");
        attention_inner_f16_cache_dev(
            &cuda,
            &q,
            &k_f16_dev,
            &v_f16_dev,
            &mut out_dev,
            &mut splits,
            &step_meta,
            window,
            n_chunks,
            kv_stride,
            head_dim,
            n_head,
            kv_heads,
            cache_len,
            ring,
            scale,
            0.0,
        )
        .expect("f16 attn dev");
        let want_f16 = download(&cuda, &out_ref, q_dim);
        let got_f16 = download(&cuda, &out_dev, q_dim);
        assert_eq!(
            got_f16.iter().map(|v| v.to_bits()).collect::<Vec<_>>(),
            want_f16.iter().map(|v| v.to_bits()).collect::<Vec<_>>(),
            "f16 dev attn mismatch at pos={pos}"
        );

        let extras = AttentionBiasInputs {
            sinks: Some(&sinks_dev),
            rel_bias: Some((&rel_states_dev, &rel_proj_dev, D_REL, EXTENT)),
        };
        attention_decode_mixed_biased(
            &cuda,
            &q,
            &mut out_ref,
            &mut splits,
            None,
            None,
            Some(&k_q8_ref),
            Some(&v_q8_ref),
            Some(&k_q8_sc_ref),
            Some(&v_q8_sc_ref),
            true,
            true,
            pos,
            start,
            kv_stride,
            head_dim,
            n_head,
            kv_heads,
            cache_len,
            bpr,
            ring,
            scale,
            30.0,
            extras,
        )
        .expect("q8 biased ref");
        attention_decode_mixed_biased_dev(
            &cuda,
            &q,
            &mut out_dev,
            &mut splits,
            None,
            None,
            Some(&k_q8_dev),
            Some(&v_q8_dev),
            Some(&k_q8_sc_dev),
            Some(&v_q8_sc_dev),
            true,
            true,
            &step_meta,
            window,
            n_chunks,
            kv_stride,
            head_dim,
            n_head,
            kv_heads,
            cache_len,
            bpr,
            ring,
            scale,
            30.0,
            extras,
        )
        .expect("q8 biased dev");
        let want_q8 = download(&cuda, &out_ref, q_dim);
        let got_q8 = download(&cuda, &out_dev, q_dim);
        assert_eq!(
            got_q8.iter().map(|v| v.to_bits()).collect::<Vec<_>>(),
            want_q8.iter().map(|v| v.to_bits()).collect::<Vec<_>>(),
            "q8 biased dev attn mismatch at pos={pos}"
        );
        if pos > 0 {
            step_meta.upload_i32_async(&cuda, &[0, 0]).expect("meta 0");
            attention_decode_mixed_biased_dev(
                &cuda,
                &q,
                &mut out_wrong,
                &mut splits,
                None,
                None,
                Some(&k_q8_dev),
                Some(&v_q8_dev),
                Some(&k_q8_sc_dev),
                Some(&v_q8_sc_dev),
                true,
                true,
                &step_meta,
                0,
                1,
                kv_stride,
                head_dim,
                n_head,
                kv_heads,
                cache_len,
                bpr,
                ring,
                scale,
                30.0,
                extras,
            )
            .expect("wrong pos");
            assert_ne!(download(&cuda, &out_wrong, q_dim), want_q8);
        }
    }

    // Explicitly verify multi-chunk (n_chunks >= 2) with window == 0 past single-chunk limit.
    let big_len = 160usize;
    let k_big_host = upload_f32(&cuda, &fill(big_len * kv_stride, 401));
    let v_big_host = upload_f32(&cuda, &fill(big_len * kv_stride, 402));
    let mut k_big_f16 = alloc(&cuda, DType::F16, big_len * kv_stride);
    let mut v_big_f16 = alloc(&cuda, DType::F16, big_len * kv_stride);
    convert_f32_to_f16(&cuda, &mut k_big_f16, &k_big_host).expect("cvt k big");
    convert_f32_to_f16(&cuda, &mut v_big_f16, &v_big_host).expect("cvt v big");
    let pos = 140usize;
    let chunks = decode_chunks(
        pos + 1,
        decode_head_warps(n_head, kv_heads, head_dim),
        cuda.sm_count(),
    );
    assert!(chunks >= 2, "pos=140 should use multi-chunk split decode");
    step_meta
        .upload_i32_async(&cuda, &[0, pos as i32])
        .expect("meta 140");
    attention_inner_f16_cache(
        &cuda,
        &q,
        &k_big_f16,
        &v_big_f16,
        &mut out_ref,
        &mut splits,
        pos,
        0,
        kv_stride,
        head_dim,
        n_head,
        kv_heads,
        big_len,
        false,
        scale,
        0.0,
    )
    .expect("big ref");
    attention_inner_f16_cache_dev(
        &cuda,
        &q,
        &k_big_f16,
        &v_big_f16,
        &mut out_dev,
        &mut splits,
        &step_meta,
        0,
        chunks,
        kv_stride,
        head_dim,
        n_head,
        kv_heads,
        big_len,
        false,
        scale,
        0.0,
    )
    .expect("big dev");
    let want_big = download(&cuda, &out_ref, q_dim);
    let got_big = download(&cuda, &out_dev, q_dim);
    assert_eq!(
        got_big.iter().map(|v| v.to_bits()).collect::<Vec<_>>(),
        want_big.iter().map(|v| v.to_bits()).collect::<Vec<_>>(),
        "multi-chunk dev attn mismatch at pos={pos}"
    );
    step_meta
        .upload_i32_async(&cuda, &[0, (pos - 1) as i32])
        .expect("meta 34");
    attention_inner_f16_cache_dev(
        &cuda,
        &q,
        &k_big_f16,
        &v_big_f16,
        &mut out_wrong,
        &mut splits,
        &step_meta,
        0,
        chunks,
        kv_stride,
        head_dim,
        n_head,
        kv_heads,
        big_len,
        false,
        scale,
        0.0,
    )
    .expect("big wrong");
    assert_ne!(download(&cuda, &out_wrong, q_dim), want_big);
}

#[test]
fn decode_epilogue_gate_and_quant_matches_standalone() {
    let Some(cuda) = device_or_skip() else { return };
    let (head_dim, n_head, kv_heads) = (128usize, 16usize, 2usize);
    let kv_stride = kv_heads * head_dim;
    let q_dim = n_head * head_dim;
    let bpr = kv_stride / 32;
    let q_bpr = q_dim / 32;
    let scale = 1.0 / (head_dim as f32).sqrt();
    let cache_len = 192usize;

    let q = upload_f32(&cuda, &fill(q_dim, 51));
    let k_raw = upload_f32(&cuda, &fill(cache_len * kv_stride, 52));
    let v_raw = upload_f32(&cuda, &fill(cache_len * kv_stride, 53));
    let mut k_q8 = alloc(&cuda, DType::I8, cache_len * kv_stride);
    let mut v_q8 = alloc(&cuda, DType::I8, cache_len * kv_stride);
    let mut k_sc = alloc(&cuda, DType::F32, cache_len * bpr);
    let mut v_sc = alloc(&cuda, DType::F32, cache_len * bpr);
    mantle_cuda::store_kv_q8_rows(
        &cuda, &mut k_q8, &mut k_sc, &mut v_q8, &mut v_sc, &k_raw, &v_raw, 0, 0, cache_len,
        kv_stride, bpr, cache_len,
    )
    .expect("store kv q8");

    let gate_elem = upload_f32(&cuda, &fill(q_dim, 54));
    let gate_head = upload_f32(&cuda, &fill(n_head, 55));
    let mut splits = AttentionSplits::new(&cuda, q_dim, n_head).expect("splits");

    for (pos, per_head) in [
        (6usize, false),
        (20usize, false),
        (160usize, true),
        (160usize, false),
    ] {
        let gate_buf = if per_head { &gate_head } else { &gate_elem };
        let mut ref_out = alloc(&cuda, DType::F32, q_dim);
        let mut ref_xq = alloc(&cuda, DType::I8, q_dim);
        let mut ref_xs = alloc(&cuda, DType::F32, q_bpr);
        mantle_cuda::attention_decode_mixed_biased(
            &cuda,
            &q,
            &mut ref_out,
            &mut splits,
            None,
            None,
            Some(&k_q8),
            Some(&v_q8),
            Some(&k_sc),
            Some(&v_sc),
            true,
            true,
            pos,
            0,
            kv_stride,
            head_dim,
            n_head,
            kv_heads,
            cache_len,
            bpr,
            false,
            scale,
            0.0,
            AttentionBiasInputs::default(),
        )
        .expect("ref attn");
        mantle_cuda::attn_gate_scale_quant(
            &cuda,
            &mut ref_out,
            gate_buf,
            1,
            q_dim,
            n_head,
            head_dim,
            per_head,
            Some(mantle_cuda::QuantTarget {
                xq: &mut ref_xq,
                xs: &mut ref_xs,
                cols: q_dim,
            }),
        )
        .expect("ref gate quant");

        let mut got_out = alloc(&cuda, DType::F32, q_dim);
        let mut got_xq = alloc(&cuda, DType::I8, q_dim);
        let mut got_xs = alloc(&cuda, DType::F32, q_bpr);
        mantle_cuda::attention_decode_mixed_biased_epilogue(
            &cuda,
            &q,
            &mut got_out,
            &mut splits,
            None,
            None,
            Some(&k_q8),
            Some(&v_q8),
            Some(&k_sc),
            Some(&v_sc),
            true,
            true,
            Some((pos, 0)),
            None,
            kv_stride,
            head_dim,
            n_head,
            kv_heads,
            cache_len,
            bpr,
            false,
            scale,
            0.0,
            AttentionBiasInputs::default(),
            mantle_cuda::AttentionOutEpilogue {
                gate: Some(gate_buf),
                per_head,
                xq: Some(&mut got_xq),
                xs: Some(&mut got_xs),
            },
        )
        .expect("fused epilogue");

        let want_out = download(&cuda, &ref_out, q_dim);
        let got_out_h = download(&cuda, &got_out, q_dim);
        check(
            &format!("epilogue out pos={pos} per_head={per_head}"),
            &got_out_h,
            &want_out,
        );

        let want_xs = download(&cuda, &ref_xs, q_bpr);
        let got_xs_h = download(&cuda, &got_xs, q_bpr);
        check(
            &format!("epilogue xs pos={pos} per_head={per_head}"),
            &got_xs_h,
            &want_xs,
        );

        let mut want_xq = vec![0i8; q_dim];
        let mut got_xq_h = vec![0i8; q_dim];
        ref_xq.download_i8(&cuda, &mut want_xq).expect("dl want xq");
        got_xq.download_i8(&cuda, &mut got_xq_h).expect("dl got xq");
        assert_eq!(got_xq_h, want_xq, "epilogue xq mismatch pos={pos}");
    }
}
