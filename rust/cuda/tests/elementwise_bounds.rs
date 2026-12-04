//! The elementwise kernels over the tail of their last block.
//!
//! `add_vectors_f32`, `scale_add_f32`, `round_bf16_inplace_f32` and
//! `scale_round_bf16_inplace_f32` are flat: one `size_t` index per thread,
//! guarded by `idx < (size_t)n`, launched with a grid of `ceil(n / 256)` blocks.
//! Their int32 failure mode is the host grid, which only overflows within 255 of
//! `2^31` elements, and 8 GiB of f32 does not fit on this device, so what a test
//! can reach is the other half of the same guard: the 255 lanes of the last
//! block that must not touch memory.
//!
//! Each case runs one kernel over a small prefix of a larger sentinel buffer.
//! The prefix must match what the host computes element by element, and every
//! element after it must come back bit-identical. The sentinel carries set low
//! mantissa bits, so it is not a fixed point of BF16 rounding: a stray write to
//! the tail changes it and fails the comparison.
//!
//! Without a CUDA device the test prints why it skipped.

use mantle_cuda::{
    Cuda, CudaError, DeviceBuffer, add_vectors_n, round_bf16_n, scale_add, scale_round_bf16_n,
};

/// Four blocks of 256 threads, so the last one is only ever partly used.
const CAPACITY: usize = 1024;

/// Counts that land mid-block, on both sides of a boundary and inside the last
/// block. `1` leaves 255 idle lanes of one block, `257` leaves 255 idle lanes of
/// a second block.
const COUNTS: [usize; 5] = [1, 255, 256, 257, 1000];

/// A power of two, so `src * SCALE` is exact and no fused multiply-add can
/// change the sum the host computes below.
const SCALE: f32 = 2.0;

fn device_or_skip() -> Option<Cuda> {
    match Cuda::new() {
        Ok(cuda) => Some(cuda),
        Err(error) if error.is_unavailable() => {
            println!("skipping elementwise bounds: {error}");
            None
        }
        Err(error) => panic!("cuda: {error}"),
    }
}

/// Values near 1.0 whose low mantissa bits are set.
fn sentinel() -> Vec<f32> {
    (0..CAPACITY)
        .map(|i| f32::from_bits(0x3F80_0000 | (i as u32 & 0x3FF) | 1))
        .collect()
}

/// Exactly representable addends, so the device and the host round the same sum
/// the same way.
fn source() -> Vec<f32> {
    (0..CAPACITY).map(|i| (i as f32) * 0.25).collect()
}

/// The BF16 round-to-nearest-even the kernels apply in place.
fn bf16_round(value: f32) -> f32 {
    let bits = value.to_bits();
    let lsb = (bits >> 16) & 1;
    f32::from_bits((bits + 0x7FFF + lsb) & 0xFFFF_0000)
}

/// Runs `apply` over the first `n` elements of a full sentinel buffer, then
/// checks that prefix against `expected` and every element after it against the
/// input.
fn check(
    cuda: &Cuda,
    name: &str,
    n: usize,
    expected: impl Fn(usize, f32) -> f32,
    apply: impl Fn(&Cuda, &mut DeviceBuffer, &DeviceBuffer) -> Result<(), CudaError>,
) {
    let data = sentinel();
    let src = source();
    let mut buffer = cuda.alloc_from(&data).expect("upload data");
    let src_device = cuda.alloc_from(&src).expect("upload source");
    apply(cuda, &mut buffer, &src_device).unwrap_or_else(|error| panic!("{name}: {error}"));
    let mut out = vec![0.0f32; CAPACITY];
    buffer.download(cuda, &mut out).expect("download");

    for index in 0..n {
        assert_eq!(
            out[index].to_bits(),
            expected(index, data[index]).to_bits(),
            "{name}: n={n} element {index} was not written as expected"
        );
    }
    for index in n..CAPACITY {
        assert_eq!(
            out[index].to_bits(),
            data[index].to_bits(),
            "{name}: n={n} wrote past the end at element {index}"
        );
    }
}

#[test]
fn last_block_tail_is_untouched() {
    let Some(cuda) = device_or_skip() else {
        return;
    };
    let _gpu_guard = mantle_testkit::gpu_lock();
    let src = source();

    for n in COUNTS {
        check(
            &cuda,
            "add_vectors_n",
            n,
            |index, value| value + src[index],
            |cuda, dst, source| add_vectors_n(cuda, dst, source, n),
        );
        check(
            &cuda,
            "round_bf16_n",
            n,
            |_, value| bf16_round(value),
            |cuda, dst, _| round_bf16_n(cuda, dst, n),
        );
        check(
            &cuda,
            "scale_round_bf16_n",
            n,
            |_, value| bf16_round(value * SCALE),
            |cuda, dst, _| scale_round_bf16_n(cuda, dst, SCALE, n),
        );
    }

    // `scale_add` has no `_n` form, so it always runs the whole destination and
    // has no tail to leave alone. Cover it at full length so its kernel is
    // exercised by the same comparison.
    check(
        &cuda,
        "scale_add",
        CAPACITY,
        |index, value| value + src[index] * SCALE,
        |cuda, dst, source| scale_add(cuda, dst, source, SCALE),
    );
}
