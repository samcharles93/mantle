//! Helpers shared by Mantle's integration tests and benchmarks.
//!
//! Cargo compiles every `tests/*.rs` into its own crate, so a helper cannot be
//! shared by `mod` alone and was previously retyped per file: `read_f32` had
//! seventeen copies, `argmax` sixteen, `model_dir` fifteen. This crate is the
//! one copy.
//!
//! Signatures were chosen from the dominant shape in the tree. Where a call
//! site used a different shape, import the variant under its old name:
//!
//! ```ignore
//! use mantle_testkit::{argmax_i32 as argmax, max_abs_diff_checked as max_abs_diff};
//! ```

use std::collections::HashMap;
use std::fs;
use std::path::{Path, PathBuf};

/// Read a whole file, naming the path in the panic message.
pub fn read_bytes(path: &Path) -> Vec<u8> {
    fs::read(path).unwrap_or_else(|error| panic!("{}: {error}", path.display()))
}

/// Split a file into whole `N`-byte elements, refusing a ragged tail.
///
/// All six engine parity suites asserted this before the helpers were shared.
/// Dropping a partial element silently would hide a truncated or regenerated
/// fixture, so the shared reader keeps the strictest of the copies.
fn read_chunks<const N: usize>(path: &Path) -> Vec<[u8; N]> {
    let bytes = read_bytes(path);
    let len = bytes.len();
    let (chunks, remainder) = bytes.as_chunks::<N>();
    assert!(
        remainder.is_empty(),
        "{}: {len} bytes is not a whole number of {N}-byte elements",
        path.display()
    );
    chunks.to_vec()
}

/// Read little-endian `f32` values.
pub fn read_f32(path: &Path) -> Vec<f32> {
    read_chunks::<4>(path)
        .into_iter()
        .map(|chunk| f32::from_bits(u32::from_le_bytes(chunk)))
        .collect()
}

/// Read little-endian `f64` values.
pub fn read_f64(path: &Path) -> Vec<f64> {
    read_chunks::<8>(path)
        .into_iter()
        .map(|chunk| f64::from_bits(u64::from_le_bytes(chunk)))
        .collect()
}

/// Read little-endian `u16` values.
pub fn read_u16(path: &Path) -> Vec<u16> {
    read_chunks::<2>(path)
        .into_iter()
        .map(u16::from_le_bytes)
        .collect()
}

/// Read little-endian `i32` values.
pub fn read_i32(path: &Path) -> Vec<i32> {
    read_chunks::<4>(path)
        .into_iter()
        .map(i32::from_le_bytes)
        .collect()
}

/// Read the bytes of a file as `i8`.
pub fn read_i8(path: &Path) -> Vec<i8> {
    read_bytes(path)
        .into_iter()
        .map(|byte| byte as i8)
        .collect()
}

/// Read a `key=value` per line fixture into a map.
pub fn read_meta(path: &Path) -> HashMap<String, String> {
    let text = read_bytes(path);
    let text = String::from_utf8(text)
        .unwrap_or_else(|error| panic!("{}: not utf8: {error}", path.display()));
    let mut meta = HashMap::new();
    for line in text.lines() {
        let line = line.trim();
        if line.is_empty() || line.starts_with('#') {
            continue;
        }
        let Some((key, value)) = line.split_once('=') else {
            panic!("{}: {line:?} is not key=value", path.display());
        };
        meta.insert(key.trim().to_string(), value.trim().to_string());
    }
    meta
}

/// Index of the largest value, first on ties, and `0` for an empty slice.
///
/// The copies this replaces disagreed on two edges. On an empty slice the
/// `f32::NEG_INFINITY` fold and the `values[best]` scan used by
/// `cuda/tests/generate_device.rs` and `engine/tests/gemma_prefill.rs` returned
/// `0`, while the `best_v = values[0]` seed panicked. On a leading NaN the fold
/// let a later finite value win while the seed froze at index 0. This keeps `0`
/// for empty, so no call site gains a panic, and the seed, which is what eight
/// of the twelve call sites used. A NaN logit means the forward pass is already
/// broken, so the tie-break only has to be deterministic.
pub fn argmax(values: &[f32]) -> usize {
    let Some((&first, rest)) = values.split_first() else {
        return 0;
    };
    let mut best = 0usize;
    let mut best_v = first;
    for (index, &value) in rest.iter().enumerate() {
        if value > best_v {
            best_v = value;
            best = index + 1;
        }
    }
    best
}

/// [`argmax`] as `i32`, for the call sites that feed a token id straight on.
pub fn argmax_i32(values: &[f32]) -> i32 {
    argmax(values) as i32
}

/// Largest absolute difference, panicking on a length mismatch.
///
/// Two of the six copies compared only the shared prefix. Asserting is the
/// stricter reading and turns a silently truncated comparison into a failure.
pub fn max_abs_diff(a: &[f32], b: &[f32]) -> f32 {
    max_abs_diff_checked(a, b, "output")
}

/// [`max_abs_diff`] naming what was compared in the panic message.
pub fn max_abs_diff_checked(a: &[f32], b: &[f32], what: &str) -> f32 {
    assert_eq!(a.len(), b.len(), "{what}: length mismatch");
    let mut worst = 0.0f32;
    for (got, want) in a.iter().zip(b) {
        let diff = (got - want).abs();
        if diff > worst {
            worst = diff;
        }
    }
    worst
}

/// Directory holding the `.mcf` models, overridable with `MANTLE_MCF_DIR`.
pub fn model_dir() -> PathBuf {
    std::env::var_os("MANTLE_MCF_DIR")
        .map(PathBuf::from)
        .unwrap_or_else(|| PathBuf::from("/work/models/mcf"))
}

/// The Go reference binary, overridable with `MANTLE_GO_BIN`.
pub fn go_bin() -> PathBuf {
    std::env::var_os("MANTLE_GO_BIN")
        .map(PathBuf::from)
        .unwrap_or_else(|| PathBuf::from("/work/apps/mantle-go/bin/mantle"))
}

/// Skip a test with a reason, and fail instead when `MANTLE_STRICT_FIXTURES` is set.
///
/// For the `eprintln!`-then-`return` sites, keeping their wording.
///
/// It fires for every reason a test cannot run, not only a missing fixture: a
/// CUDA device that is unavailable and a fixture directory with no cases also
/// route through here. `MANTLE_STRICT_FIXTURES` is therefore all-or-nothing. It
/// asserts that nothing was skipped, which is what CI wants; it does not assert
/// that a specific model or a GPU was present, so a CPU-only runner needs the
/// CUDA tiers excluded rather than only the models present.
#[macro_export]
macro_rules! skip {
    ($($arg:tt)*) => {{
        if ::std::env::var_os("MANTLE_STRICT_FIXTURES").is_some() {
            panic!($($arg)*);
        }
        eprintln!($($arg)*);
    }};
}
/// Serializes GPU model loads across Cargo test binaries.
#[must_use = "the GPU lock is released when the guard is dropped"]
pub struct GpuLock(fs::File);

impl Drop for GpuLock {
    fn drop(&mut self) {
        if let Err(error) = self.0.unlock() {
            eprintln!("mantle GPU lock: {error}");
        }
    }
}

/// Blocks until this process owns the shared full-parity GPU lock.
pub fn gpu_lock() -> GpuLock {
    let path = std::env::temp_dir().join("mantle-cuda-full-parity.lock");
    let file = fs::OpenOptions::new()
        .create(true)
        .truncate(false)
        .read(true)
        .write(true)
        .open(&path)
        .unwrap_or_else(|error| panic!("{}: {error}", path.display()));
    file.lock()
        .unwrap_or_else(|error| panic!("{}: {error}", path.display()));
    GpuLock(file)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn temp_dir() -> PathBuf {
        let dir = std::env::temp_dir().join(format!(
            "mantle-testkit-{}-{:?}",
            std::process::id(),
            std::thread::current().id()
        ));
        fs::create_dir_all(&dir).expect("temp dir");
        dir
    }

    #[test]
    fn readers_are_little_endian_and_round_trip() {
        let dir = temp_dir();
        let f32_path = dir.join("f32.bin");
        fs::write(&f32_path, [1.5f32, -2.25].map(f32::to_le_bytes).concat()).expect("write");
        assert_eq!(read_f32(&f32_path), vec![1.5, -2.25]);

        let u16_path = dir.join("u16.bin");
        fs::write(
            &u16_path,
            [0x0102u16, 0xfffe].map(u16::to_le_bytes).concat(),
        )
        .expect("write");
        assert_eq!(read_u16(&u16_path), vec![0x0102, 0xfffe]);

        let i32_path = dir.join("i32.bin");
        fs::write(&i32_path, [-7i32, 9].map(i32::to_le_bytes).concat()).expect("write");
        assert_eq!(read_i32(&i32_path), vec![-7, 9]);

        let f64_path = dir.join("f64.bin");
        fs::write(&f64_path, [0.5f64].map(f64::to_le_bytes).concat()).expect("write");
        assert_eq!(read_f64(&f64_path), vec![0.5]);

        let i8_path = dir.join("i8.bin");
        fs::write(&i8_path, [0xffu8, 0x01]).expect("write");
        assert_eq!(read_i8(&i8_path), vec![-1, 1]);

        fs::remove_dir_all(&dir).ok();
    }

    #[test]
    fn read_meta_skips_blanks_and_comments() {
        let dir = temp_dir();
        let path = dir.join("meta.txt");
        fs::write(&path, "# comment\n\ndtype = f32 \nrows=4\n").expect("write");
        let meta = read_meta(&path);
        assert_eq!(meta.get("dtype").map(String::as_str), Some("f32"));
        assert_eq!(meta.get("rows").map(String::as_str), Some("4"));
        assert_eq!(meta.len(), 2);
        fs::remove_dir_all(&dir).ok();
    }

    #[test]
    fn argmax_breaks_ties_toward_the_first() {
        assert_eq!(argmax(&[0.5, 2.0, 2.0, -1.0]), 1);
        assert_eq!(argmax_i32(&[0.5, 2.0, 2.0, -1.0]), 1);
        assert_eq!(argmax(&[-3.0]), 0);
    }

    #[test]
    fn argmax_does_not_panic_on_empty_or_freeze_differently_on_nan() {
        // Two of the replaced copies returned 0 here rather than panicking.
        assert_eq!(argmax(&[]), 0);
        // A leading NaN wins on the seed, which is deterministic and documented.
        assert_eq!(argmax(&[f32::NAN, 5.0]), 0);
        // A NaN that is not first never beats the running best.
        assert_eq!(argmax(&[1.0, f32::NAN, 0.5]), 0);
    }

    #[test]
    #[should_panic(expected = "not a whole number of 4-byte elements")]
    fn readers_refuse_a_ragged_tail() {
        // The six engine parity copies asserted this before the helpers merged.
        let dir = temp_dir();
        let path = dir.join("ragged.bin");
        fs::write(&path, [0u8; 6]).expect("write");
        let _ = read_f32(&path);
        fs::remove_dir_all(&dir).ok();
    }

    #[test]
    fn gpu_lock_can_be_reacquired_after_drop() {
        let first = gpu_lock();
        drop(first);
        let second = gpu_lock();
        drop(second);
    }

    #[test]
    fn gpu_lock_serializes_threads_in_one_process() {
        use std::sync::{
            Arc, Barrier,
            atomic::{AtomicUsize, Ordering},
        };
        use std::thread;
        use std::time::Duration;

        let live = Arc::new(AtomicUsize::new(0));
        let ready = Arc::new(Barrier::new(3));
        let threads: Vec<_> = (0..2)
            .map(|_| {
                let live = Arc::clone(&live);
                let ready = Arc::clone(&ready);
                thread::spawn(move || {
                    ready.wait();
                    let _guard = gpu_lock();
                    assert_eq!(live.fetch_add(1, Ordering::SeqCst), 0);
                    thread::sleep(Duration::from_millis(20));
                    live.fetch_sub(1, Ordering::SeqCst);
                })
            })
            .collect();
        ready.wait();
        for thread in threads {
            thread.join().expect("GPU lock thread");
        }
    }

    #[test]
    fn max_abs_diff_finds_the_worst_lane() {
        assert_eq!(max_abs_diff(&[1.0, 2.0, 3.0], &[1.0, 2.5, 2.0]), 1.0);
        assert_eq!(max_abs_diff(&[], &[]), 0.0);
    }

    #[test]
    #[should_panic(expected = "logits: length mismatch")]
    fn max_abs_diff_checked_names_the_mismatch() {
        max_abs_diff_checked(&[1.0], &[1.0, 2.0], "logits");
    }
}
