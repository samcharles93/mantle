//! Long-context numerics: the RoPE angle, the Q8 KV block scale, and the ring
//! flag.
//!
//! Three device paths went wrong only once the context grew, and none of them
//! reported an error:
//!
//! - RoPE multiplied an `f32` position by an `f32` inverse frequency and fed
//!   the product to `__sincosf`. At position 16,000 the angle alone is off by
//!   about a milliradian, which is a different rotation, while the CPU path
//!   multiplies in `f64`.
//! - The Q8 KV store reduced one absmax over the whole row and broadcast it to
//!   every 32-element block, so one loud head flattened the range of the heads
//!   beside it.
//! - The wrap was inferred from `cache_len < pos + 1`, so a caller with a
//!   mis-sized cache turned a full cache into a ring that overwrote itself.
//!
//! The first two tests are pure host arithmetic and pin the defect the fixes
//! address; the device tests pin the fixes; the model test quotes the result
//! per layer at the two positions the brief names.

use mantle_cuda::{
    AttentionSplits, Cuda, DType, DeviceBuffer, apply_rope_inplace, apply_rope_pair,
    apply_rope_rows, attention_inner_f16_cache, attention_inner_f16_cache_batch,
    store_kv_q8_row_broadcast,
};
use mantle_testkit::{max_abs_diff, skip};

/// The positions the brief calls out. The `f32` angle has to be visibly wrong
/// here, and the `f64` one has to agree with the CPU.
const LONG_POSITIONS: [usize; 2] = [10_000, 16_000];

/// The tolerances `tests/parity.rs` already uses for a CPU-reference case: the
/// kernels keep the reference's formula and operation order but call a hardware
/// trig routine, so bit equality is not expected.
const ROPE_ATOL: f32 = 1e-6;
const ROPE_RTOL: f32 = 1e-5;

/// Device-vs-CPU logit agreement, relative to the largest reference logit. The
/// K4 matvec already differs by a couple of percent, so this bound is a sanity
/// gate on the container, not evidence about RoPE: the per-layer numbers below
/// are that evidence.
#[cfg(feature = "full-parity")]
const LOGIT_RTOL: f32 = 0.15;

fn device_or_skip() -> Option<Cuda> {
    match Cuda::new() {
        Ok(cuda) => Some(cuda),
        Err(error) if error.is_unavailable() => {
            skip!("skipping long-context numerics: {error}");
            None
        }
        Err(error) => panic!("CUDA device exists but initialization failed: {error}"),
    }
}

fn alloc(cuda: &Cuda, dtype: DType, len: usize) -> DeviceBuffer {
    cuda.alloc_typed(dtype, len)
        .unwrap_or_else(|error| panic!("alloc {len} {dtype:?}: {error}"))
}

fn upload_f32(cuda: &Cuda, values: &[f32]) -> DeviceBuffer {
    match cuda.alloc_from(values) {
        Ok(buffer) => buffer,
        Err(error) => panic!("upload f32: {error}"),
    }
}

fn download_f32(cuda: &Cuda, buffer: &DeviceBuffer, len: usize) -> Vec<f32> {
    cuda.synchronize().expect("sync");
    let mut out = vec![0.0f32; len];
    buffer.download(cuda, &mut out).expect("download f32");
    out
}

/// Deterministic values in `[-1, 1)`, the shape of a normalised head row.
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

/// `theta^(-2i/head_dim)`, the default table the loader builds.
fn inv_freq_table(head_dim: usize, half: usize, theta: f64) -> Vec<f64> {
    (0..half)
        .map(|index| 1.0 / theta.powf((2 * index) as f64 / head_dim as f64))
        .collect()
}

fn assert_rope_close(label: &str, got: &[f32], want: &[f32]) -> f32 {
    assert_eq!(got.len(), want.len(), "{label}: length");
    let mut worst = 0.0f32;
    for (index, (got, want)) in got.iter().zip(want).enumerate() {
        let diff = (got - want).abs();
        let allowed = ROPE_ATOL + ROPE_RTOL * want.abs();
        assert!(
            diff <= allowed,
            "{label}: [{index}] device {got:?} cpu {want:?} (|diff| = {diff:e}, allowed {allowed:e})"
        );
        worst = worst.max(diff);
    }
    worst
}

// ---------------------------------------------------------------------------
// A. The angle the old kernel computed
// ---------------------------------------------------------------------------

/// The defect part A names: `(float)pos * (float)inv_freq` loses the angle long
/// before the trig does. This is host arithmetic, so it pins the size of the
/// error the device test below measures the fix for.
#[test]
fn the_f32_angle_loses_a_milliradian_by_ten_thousand() {
    let (head_dim, half, theta) = (128usize, 64usize, 1_000_000.0f64);
    let inv_freq = inv_freq_table(head_dim, half, theta);
    for pos in LONG_POSITIONS {
        let mut worst = 0.0f64;
        let mut worst_index = 0usize;
        for (index, freq) in inv_freq.iter().enumerate() {
            let exact = pos as f64 * freq;
            let narrowed = (pos as f32) * (*freq as f32);
            let delta = (narrowed as f64 - exact).abs();
            if delta > worst {
                worst = delta;
                worst_index = index;
            }
        }
        println!("pos {pos}: worst f32 angle error {worst:e} rad at i {worst_index}");
        assert!(
            worst > 1e-4,
            "pos {pos}: an f32 angle is only {worst:e} rad out, which is not the defect this \
             change fixes"
        );
    }
}

// ---------------------------------------------------------------------------
// B. The error a row-wide Q8 scale injects into a quiet block
// ---------------------------------------------------------------------------

/// One loud head and one quiet one, the shape part B names. The row-wide scale
/// is 30/127, so the quiet head's 0.01 reconstructs as zero; its own block scale
/// keeps it. Pure host arithmetic: the device test below checks the kernel
/// writes exactly these block scales.
#[test]
fn a_row_scale_destroys_a_quiet_block() {
    let quiet = 0.01f32;
    let loud = 30.0f32;
    let row_scale = loud / 127.0;
    let block_scale = quiet / 127.0;
    let row_quantized = (quiet / row_scale + 0.5).trunc() * row_scale;
    let block_quantized = (quiet / block_scale + 0.5).trunc() * block_scale;
    let row_error = (row_quantized - quiet).abs();
    let block_error = (block_quantized - quiet).abs();
    println!("quiet block: row scale error {row_error:e}, block scale error {block_error:e}");
    assert!(
        row_error > 0.9 * quiet,
        "a row scale should erase a quiet block beside a 30.0 outlier"
    );
    assert!(
        block_error <= 0.5 * block_scale,
        "a block scale should keep half a step of {block_scale:e}, got {block_error:e}"
    );
}

// ---------------------------------------------------------------------------
// A. Device RoPE against the CPU path
// ---------------------------------------------------------------------------

#[test]
fn rope_matches_the_cpu_path_at_long_positions() {
    let Some(cuda) = device_or_skip() else { return };
    let (head_dim, half, n_heads, scale) = (128usize, 64usize, 8usize, 1.0f32);
    let inv_freq = inv_freq_table(head_dim, half, 1_000_000.0);
    let freq = match cuda.alloc_from_f64(&inv_freq) {
        Ok(buffer) => buffer,
        Err(error) => panic!("upload inv_freq: {error}"),
    };
    let x0 = fill(n_heads * head_dim, 3);

    // Position 7 covers the short-context baseline alongside the long-context cases.
    for pos in [7, LONG_POSITIONS[0], LONG_POSITIONS[1]] {
        // apply_rope_inplace
        let mut device = upload_f32(&cuda, &x0);
        apply_rope_inplace(
            &cuda,
            &mut device,
            &freq,
            pos as i32,
            scale,
            head_dim,
            half,
            n_heads,
        )
        .expect("device rope inplace");
        let mut cpu = x0.clone();
        mantle_ops::apply_rope(&mut cpu, n_heads, head_dim, pos, &inv_freq, scale);
        let delta = assert_rope_close(
            &format!("inplace pos {pos}"),
            &download_f32(&cuda, &device, x0.len()),
            &cpu,
        );
        println!("pos {pos}: inplace max |device-cpu| {delta:e}");

        // apply_rope_pair, at the same position.
        let mut q = upload_f32(&cuda, &x0);
        let mut k = upload_f32(&cuda, &fill(n_heads * head_dim, 7));
        apply_rope_pair(
            &cuda, &mut q, &mut k, &freq, pos as i32, scale, head_dim, half, n_heads, n_heads,
        )
        .expect("device rope pair");
        let mut cpu_k = fill(n_heads * head_dim, 7);
        mantle_ops::apply_rope(&mut cpu_k, n_heads, head_dim, pos, &inv_freq, scale);
        let delta = assert_rope_close(
            &format!("pair pos {pos}"),
            &download_f32(&cuda, &q, x0.len()),
            &cpu,
        );
        assert_rope_close(
            &format!("pair K pos {pos}"),
            &download_f32(&cuda, &k, cpu_k.len()),
            &cpu_k,
        );
        println!("pos {pos}: pair Q max |device-cpu| {delta:e}");
    }
}

#[test]
fn rope_rows_matches_the_cpu_path_at_long_positions() {
    let Some(cuda) = device_or_skip() else { return };
    let (head_dim, half, n_heads, scale) = (128usize, 64usize, 4usize, 1.0f32);
    let inv_freq = inv_freq_table(head_dim, half, 1_000_000.0);
    let freq = match cuda.alloc_from_f64(&inv_freq) {
        Ok(buffer) => buffer,
        Err(error) => panic!("upload inv_freq: {error}"),
    };
    // Two rows that straddle 16,000, so the batched launch covers a position
    // past every power of two in the table.
    let n_rows = 2usize;
    let x0 = fill(n_rows * n_heads * head_dim, 11);
    let mut device = upload_f32(&cuda, &x0);
    apply_rope_rows(
        &cuda,
        &mut device,
        &freq,
        15_999,
        scale,
        head_dim,
        half,
        n_heads,
        n_rows,
    )
    .expect("device rope rows");
    let got = download_f32(&cuda, &device, x0.len());

    let row_len = n_heads * head_dim;
    let mut worst = 0.0f32;
    for row in 0..n_rows {
        let start = row * row_len;
        let mut cpu = x0[start..start + row_len].to_vec();
        mantle_ops::apply_rope(&mut cpu, n_heads, head_dim, 15_999 + row, &inv_freq, scale);
        worst = worst.max(assert_rope_close(
            &format!("rows pos {}", 15_999 + row),
            &got[start..start + row_len],
            &cpu,
        ));
    }
    println!("rows 15999..16000: max |device-cpu| {worst:e}");
}

// ---------------------------------------------------------------------------
// B. The device store writes one scale per 32-element block
// ---------------------------------------------------------------------------

#[test]
fn q8_kv_store_writes_one_scale_per_block() {
    let Some(cuda) = device_or_skip() else { return };
    // Qwen3 0.6B's KV geometry: eight KV heads of 128, so 1024 per row and 32
    // blocks. Head 0 is an outlier, the rest are quiet, which is the case the
    // row broadcast handled worst.
    let (kv_heads, head_dim) = (8usize, 128usize);
    let kv_stride = kv_heads * head_dim;
    let blocks = kv_stride / 32;
    let mut src = vec![0.01f32; kv_stride];
    src[0] = 30.0;
    src[1] = -12.0;
    src[kv_stride - 1] = 0.02;

    let mut q8 = alloc(&cuda, DType::I8, kv_stride);
    let mut scales = alloc(&cuda, DType::F32, blocks);
    let src_device = upload_f32(&cuda, &src);
    store_kv_q8_row_broadcast(
        &cuda,
        &mut q8,
        &mut scales,
        &src_device,
        0,
        kv_stride,
        blocks,
    )
    .expect("store q8 row");

    let got_scales = download_f32(&cuda, &scales, blocks);
    let mut worst_scale_delta = 0.0f32;
    for (block, got) in got_scales.iter().enumerate() {
        let base = block * 32;
        let absmax = src[base..base + 32]
            .iter()
            .fold(0.0f32, |acc, value| acc.max(value.abs()));
        let want = absmax / 127.0;
        assert_eq!(
            got.to_bits(),
            want.to_bits(),
            "block {block}: scale {got} is not absmax/127 ({want})"
        );
        worst_scale_delta = worst_scale_delta.max((got - want).abs());
    }
    // A per-block store cannot write the same value everywhere on this row: the
    // outlier block's scale is three orders of magnitude above a quiet one.
    let distinct = got_scales
        .iter()
        .filter(|value| **value != got_scales[0])
        .count();
    assert!(
        distinct > 0,
        "every block carries the same scale, so the row broadcast is still in place"
    );
    println!(
        "q8 store: {blocks} blocks, max |scale - absmax/127| {worst_scale_delta:e}, \
         {distinct} blocks differ from block 0"
    );

    // The quantised bytes reconstruct their own block to within half a step,
    // which a row scale cannot do for the quiet blocks (see the host test).
    cuda.synchronize().expect("sync");
    let mut got_q = vec![0i8; kv_stride];
    q8.download_i8(&cuda, &mut got_q).expect("download i8");
    let mut worst_reconstruction = 0.0f32;
    for (block, scale) in got_scales.iter().enumerate() {
        let scale = *scale;
        for offset in 0..32 {
            let index = block * 32 + offset;
            let rebuilt = f32::from(got_q[index]) * scale;
            let error = (rebuilt - src[index]).abs();
            assert!(
                error <= 0.5 * scale * 1.0001,
                "block {block} element {index}: {rebuilt} against {} is {error:e} out, over half \
                 the block step {:e}",
                src[index],
                0.5 * scale
            );
            worst_reconstruction = worst_reconstruction.max(error);
        }
    }
    println!("q8 store: max reconstruction error {worst_reconstruction:e}");
}

// ---------------------------------------------------------------------------
// C. The ring flag
// ---------------------------------------------------------------------------

/// A cache whose every slot is distinguishable, so a wrapped read lands on
/// visibly different data from an unwrapped one.
fn attention_cache(cuda: &Cuda, slots: usize, kv_stride: usize, seed: u64) -> Vec<DeviceBuffer> {
    let k = upload_f32(cuda, &fill(slots * kv_stride, seed));
    let v = upload_f32(cuda, &fill(slots * kv_stride, seed + 1));
    let mut k_f16 = alloc(cuda, DType::F16, slots * kv_stride);
    let mut v_f16 = alloc(cuda, DType::F16, slots * kv_stride);
    mantle_cuda::convert_f32_to_f16(cuda, &mut k_f16, &k).expect("k to f16");
    mantle_cuda::convert_f32_to_f16(cuda, &mut v_f16, &v).expect("v to f16");
    vec![k_f16, v_f16]
}

#[test]
fn ring_flag_reads_a_full_cache_unwrapped() {
    let Some(cuda) = device_or_skip() else { return };
    let (head_dim, n_head, kv_heads) = (64usize, 8usize, 8usize);
    let kv_stride = kv_heads * head_dim;
    let q_dim = n_head * head_dim;
    let scale = 1.0 / (head_dim as f32).sqrt();
    let q = upload_f32(&cuda, &fill(q_dim, 31));

    // A cache exactly full: 32 slots, queried at position 31. Every position it
    // attends lives in its own slot, so the flag must be off and no modulo may
    // run.
    let (cache_len, pos) = (32usize, 31usize);
    let caches = attention_cache(&cuda, cache_len, kv_stride, 41);
    let (cache_k, cache_v) = (&caches[0], &caches[1]);

    let mut single = alloc(&cuda, DType::F32, q_dim);
    let mut splits = AttentionSplits::new(&cuda, q_dim, n_head).expect("splits");
    attention_inner_f16_cache(
        &cuda,
        &q,
        cache_k,
        cache_v,
        &mut single,
        &mut splits,
        pos,
        0,
        kv_stride,
        head_dim,
        n_head,
        kv_heads,
        cache_len,
        false,
        scale,
        0.0,
    )
    .expect("unwrapped decode");

    // The batched kernel over the same single row is an independent path to the
    // same unwrapped scan.
    let mut batched = alloc(&cuda, DType::F32, q_dim);
    attention_inner_f16_cache_batch(
        &cuda,
        &q,
        cache_k,
        cache_v,
        &mut batched,
        1,
        pos,
        kv_stride,
        head_dim,
        n_head,
        kv_heads,
        cache_len,
        scale,
        0.0,
        0,
        false,
    )
    .expect("unwrapped batch decode");

    // The two kernels merge their softmax recurrences in a different order (the
    // split path folds per-chunk partials, the batch path runs one serial scan),
    // so the same scan agrees to a rounding, not bit for bit. `decode_split`
    // holds the same pair to the same bound.
    let single_values = download_f32(&cuda, &single, q_dim);
    let batched_values = download_f32(&cuda, &batched, q_dim);
    let delta = max_abs_diff(&single_values, &batched_values);
    println!("ring off, full cache: max |single-batch| {delta:e}");
    for (index, (got, want)) in single_values.iter().zip(&batched_values).enumerate() {
        let allowed = 1e-5 + 1e-5 * want.abs();
        assert!(
            (got - want).abs() <= allowed,
            "an unwrapped scan must not depend on which kernel ran it: \
             [{index}] split {got:?} batch {want:?}"
        );
    }
}

#[test]
fn ring_flag_wraps_exactly_when_the_host_says_so() {
    let Some(cuda) = device_or_skip() else { return };
    let (head_dim, n_head, kv_heads) = (64usize, 8usize, 8usize);
    let kv_stride = kv_heads * head_dim;
    let q_dim = n_head * head_dim;
    let scale = 1.0 / (head_dim as f32).sqrt();
    let q = upload_f32(&cuda, &fill(q_dim, 37));

    // 16 slots holding positions 16..32, read as a ring at position 31: the
    // scan covers slots 0..15 in order.
    let (ring_len, pos) = (16usize, 31usize);
    let caches = attention_cache(&cuda, ring_len, kv_stride, 43);
    let (cache_k, cache_v) = (&caches[0], &caches[1]);
    let mut wrapped = alloc(&cuda, DType::F32, q_dim);
    let mut splits = AttentionSplits::new(&cuda, q_dim, n_head).expect("splits");
    attention_inner_f16_cache(
        &cuda,
        &q,
        cache_k,
        cache_v,
        &mut wrapped,
        &mut splits,
        pos,
        pos + 1 - ring_len,
        kv_stride,
        head_dim,
        n_head,
        kv_heads,
        ring_len,
        true,
        scale,
        0.0,
    )
    .expect("wrapped decode");

    // The same slots, read without the ring at position 15. Identical slot
    // sequence and identical query, so the outputs must agree bit for bit.
    let mut unwrapped = alloc(&cuda, DType::F32, q_dim);
    attention_inner_f16_cache(
        &cuda,
        &q,
        cache_k,
        cache_v,
        &mut unwrapped,
        &mut splits,
        ring_len - 1,
        0,
        kv_stride,
        head_dim,
        n_head,
        kv_heads,
        ring_len,
        false,
        scale,
        0.0,
    )
    .expect("unwrapped decode over the same slots");

    let wrapped_values = download_f32(&cuda, &wrapped, q_dim);
    let unwrapped_values = download_f32(&cuda, &unwrapped, q_dim);
    let delta = max_abs_diff(&wrapped_values, &unwrapped_values);
    println!("ring on, wrapped scan: max |wrapped-unwrapped| {delta:e}");
    assert_eq!(
        wrapped_values, unwrapped_values,
        "a wrapped scan reads slots 0..cache_len in position order"
    );
}

#[test]
fn ring_flag_refuses_a_scan_the_cache_cannot_hold() {
    let Some(cuda) = device_or_skip() else { return };
    let (head_dim, n_head, kv_heads) = (64usize, 8usize, 8usize);
    let kv_stride = kv_heads * head_dim;
    let q_dim = n_head * head_dim;
    let cache_len = 16usize;
    let q = upload_f32(&cuda, &fill(q_dim, 53));
    let caches = attention_cache(&cuda, cache_len, kv_stride, 59);
    let (cache_k, cache_v) = (&caches[0], &caches[1]);
    let mut out = alloc(&cuda, DType::F32, q_dim);
    let mut splits = AttentionSplits::new(&cuda, q_dim, n_head).expect("splits");

    let mut run = |cuda: &Cuda, pos: usize, start: usize, ring: bool, out: &mut DeviceBuffer| {
        attention_inner_f16_cache(
            cuda,
            &q,
            cache_k,
            cache_v,
            out,
            &mut splits,
            pos,
            start,
            kv_stride,
            head_dim,
            n_head,
            kv_heads,
            cache_len,
            ring,
            scale_of(head_dim),
            0.0,
        )
    };

    // A position outside a cache that is not a ring used to be wrapped silently.
    let error = run(&cuda, cache_len, 0, false, &mut out)
        .expect_err("a full cache read past its length must be refused");
    println!("ring off, pos {cache_len} of {cache_len}: {error}");
    // And a ring that cannot hold the scan would read slots it overwrote.
    let error = run(&cuda, cache_len * 2 - 1, 0, true, &mut out)
        .expect_err("a scan longer than the ring must be refused");
    println!("ring on, 32 positions over {cache_len} slots: {error}");
    // The largest scan the ring can hold is accepted.
    run(&cuda, cache_len - 1, 0, true, &mut out).expect("a scan the ring holds must run");

    // A batched launch has no `start`: with no window its row reads from
    // position 0, which over a ring that has wrapped means slots it has already
    // overwritten. Refusing on the position alone hid that, so the scan is
    // measured from where the row actually starts.
    let run_batch =
        |cuda: &Cuda, start_pos: usize, window: usize, ring: bool, out: &mut DeviceBuffer| {
            attention_inner_f16_cache_batch(
                cuda,
                &q,
                cache_k,
                cache_v,
                out,
                1,
                start_pos,
                kv_stride,
                head_dim,
                n_head,
                kv_heads,
                cache_len,
                scale_of(head_dim),
                0.0,
                window,
                ring,
            )
        };

    let error = run_batch(&cuda, cache_len, 0, true, &mut out)
        .expect_err("a windowless batched launch scans from 0, past the wrapped ring");
    println!("ring on, no window at pos {cache_len}: {error}");
    run_batch(&cuda, cache_len, cache_len, true, &mut out)
        .expect("the same row with a window the ring holds must run");
}

fn scale_of(head_dim: usize) -> f32 {
    1.0 / (head_dim as f32).sqrt()
}

// ---------------------------------------------------------------------------
// A. The model's own tables, per layer, at 10,000 and 16,000
// ---------------------------------------------------------------------------

/// Model-loading tests are slow and need the corpus.
#[cfg(feature = "full-parity")]
mod model {
    use super::*;
    use std::sync::Mutex;

    use std::path::PathBuf;

    use mantle_cuda::{DeviceKvType, DeviceModel, DeviceOptions};
    use mantle_engine::forward::Model as CpuModel;
    use mantle_engine::kv::KvDtype;
    use mantle_engine::loader::{self, LoadOptions};
    use mantle_testkit::argmax;

    /// The device chain gives the card to one model at a time.
    static GPU_LOCK: Mutex<()> = Mutex::new(());

    const MODEL: &str = "/work/models/mcf/Qwen3-0.6B.k4.mcf";

    fn model_path() -> Option<PathBuf> {
        let path = PathBuf::from(MODEL);
        if path.exists() {
            return Some(path);
        }
        skip!(
            "skipping long-context model numerics: {} is absent",
            path.display()
        );
        None
    }

    /// Deterministic in-vocabulary ids: Qwen3's vocabulary runs past 150k, so
    /// anything under 1000 is a plain text token rather than a special one.
    fn token_sequence(len: usize, seed: u64) -> Vec<u32> {
        let mut state = seed.wrapping_mul(6364136223846793005).wrapping_add(1);
        (0..len)
            .map(|_| {
                state = state
                    .wrapping_mul(6364136223846793005)
                    .wrapping_add(1442695040888963407);
                100 + (state >> 40) as u32 % 800
            })
            .collect()
    }

    /// Every rotary layer's own table, applied to a full head block at both
    /// positions: the per-layer evidence part A asks for, without the rest of
    /// the forward pass in the way.
    #[test]
    fn every_layer_rotary_matches_the_cpu_at_long_positions() {
        let Some(path) = model_path() else { return };
        let Some(cuda) = device_or_skip() else { return };
        let instance = loader::load_model(&path, 512, &LoadOptions::default()).expect("load model");

        let mut checked = 0usize;
        let mut worst_overall = 0.0f32;
        for layer in &instance.layers {
            if layer.no_rope || layer.head_dim == 0 {
                continue;
            }
            let (inv_freq, attn_scale) = layer.rope(&instance);
            let half = inv_freq.len();
            if half == 0 || half * 2 > layer.head_dim {
                continue;
            }
            let freq = match cuda.alloc_from_f64(inv_freq) {
                Ok(buffer) => buffer,
                Err(error) => panic!("upload inv_freq: {error}"),
            };
            let n_heads = layer.head_count.max(layer.head_kv).max(1);
            let x0 = fill(n_heads * layer.head_dim, 101 + layer.index as u64);
            for pos in LONG_POSITIONS {
                let mut device = upload_f32(&cuda, &x0);
                apply_rope_inplace(
                    &cuda,
                    &mut device,
                    &freq,
                    pos as i32,
                    attn_scale,
                    layer.head_dim,
                    half,
                    n_heads,
                )
                .expect("device rope");
                let mut cpu = x0.clone();
                mantle_ops::apply_rope(
                    &mut cpu,
                    n_heads,
                    layer.head_dim,
                    pos,
                    inv_freq,
                    attn_scale,
                );
                let delta = assert_rope_close(
                    &format!("layer {} pos {pos}", layer.index),
                    &download_f32(&cuda, &device, x0.len()),
                    &cpu,
                );
                println!(
                    "layer {} pos {pos}: rotary dim {} max |device-cpu| {delta:e}",
                    layer.index,
                    half * 2
                );
                worst_overall = worst_overall.max(delta);
                checked += 1;
            }
        }
        assert!(checked > 0, "no rotary layer was checked");
        println!("{checked} layer/position pairs, max |device-cpu| {worst_overall:e}");
    }

    /// The whole forward pass at 10,000 and 16,000 positions, CPU against
    /// device on the same token sequence. The per-layer numbers above are what
    /// pins RoPE; this shows the container still agrees end to end at a length
    /// where the old angle was a milliradian out.
    #[test]
    fn logits_match_the_cpu_at_ten_and_sixteen_thousand() {
        let Some(path) = model_path() else { return };
        let _guard = GPU_LOCK.lock().unwrap_or_else(|error| error.into_inner());
        let Some(cuda) = device_or_skip() else { return };

        let mut device = {
            let options = DeviceOptions {
                max_context: 16_384,
                kv_type: DeviceKvType::F16,
                ..DeviceOptions::default()
            };
            DeviceModel::load(cuda, path.clone(), &options).expect("load device model")
        };

        for tokens in [10_001usize, 16_001] {
            let prompt = token_sequence(tokens, 17 + tokens as u64);

            let cpu_logits = {
                let options = LoadOptions {
                    cache_type: KvDtype::F16,
                    ..LoadOptions::default()
                };
                let instance = loader::load_model(&path, 16_384, &options).expect("load CPU model");
                let mut model = CpuModel::new(instance).expect("init CPU model");
                let ids: Vec<i32> = prompt.iter().map(|&id| id as i32).collect();
                model.prefill(&ids).expect("CPU prefill")
            };

            device.reset().expect("reset device model");
            let device_logits = device.prefill(&prompt).expect("device prefill");

            let delta = max_abs_diff(&device_logits, &cpu_logits);
            let scale = cpu_logits
                .iter()
                .fold(0.0f32, |acc, value| acc.max(value.abs()));
            let relative = if scale > 0.0 { delta / scale } else { delta };
            let (cpu_top, device_top) = (argmax(&cpu_logits), argmax(&device_logits));
            println!(
                "{tokens} positions: max |logit delta| {delta:e}, relative {relative:e}, \
                 argmax cpu {cpu_top} device {device_top}"
            );
            assert_eq!(
                cpu_top, device_top,
                "{tokens} positions: the two backends pick different tokens"
            );
            assert!(
                relative <= LOGIT_RTOL,
                "{tokens} positions: relative logit delta {relative:e} exceeds {LOGIT_RTOL:e}"
            );
        }
    }
}
