//! Loaded weights stay in the mapping instead of being copied onto the heap.
//!
//! A decoder that widens or duplicates a weight buffer costs the file size in
//! anonymous pages: a `bf16` copy or an `f32` widening of a `k4` payload, a
//! dequantize-at-load, a `to_vec()` of a mapped slice. This checks the resident
//! anonymous growth against the container size, one model per process so the
//! numbers are not polluted by the previous model's freed pages.
//!
//! Linux only: the measurement is `/proc/self/status` `RssAnon`.

use std::ffi::OsStr;
use std::process::Command;

use mantle_engine::loader::{LoadOptions, load_model};

const PROBE_ENV: &str = "MANTLE_MEM_PROBE_MODEL";

/// `bf16` weights are read from the mapping as they are: measured 0.00 GB of
/// anonymous growth for a 1.52 GB container. Anything above a few percent is a
/// copy or a widening.
const MAX_ANON_FRACTION_BF16: f64 = 0.05;
/// `k4` weights are repacked once at load into the decode layout, and that
/// repack is the only heap copy: measured 0.22 GB for a 0.42 GB container (52%,
/// the 4-bit payload). A second copy or a widening past 4 bits is over 100%.
const MAX_ANON_FRACTION_K4: f64 = 0.60;

/// `q8` is left out on purpose: the resident int8 copy is still what the
/// batched prefill GEMM reads, so the zero-copy number is not settled yet.
const CASES: [(&str, f64); 2] = [
    ("Qwen3-0.6B.mcf", MAX_ANON_FRACTION_BF16),
    ("Qwen3-0.6B.k4.mcf", MAX_ANON_FRACTION_K4),
];

fn model_dir() -> std::path::PathBuf {
    std::path::PathBuf::from(
        std::env::var("MANTLE_MCF_DIR").unwrap_or_else(|_| "/work/models/mcf".to_string()),
    )
}

fn rss_anon_bytes() -> u64 {
    let status = std::fs::read_to_string("/proc/self/status").expect("read /proc/self/status");
    let line = status
        .lines()
        .find(|line| line.starts_with("RssAnon:"))
        .expect("RssAnon in /proc/self/status");
    let kb: u64 = line
        .split_whitespace()
        .nth(1)
        .and_then(|value| value.parse().ok())
        .expect("RssAnon size");
    kb * 1024
}

/// Child side: load one model and report the anonymous growth it caused.
fn probe(path: &OsStr) {
    let path = std::path::Path::new(path);
    let before = rss_anon_bytes();
    let instance = load_model(path, 0, &LoadOptions::default()).expect("load model");
    let after = rss_anon_bytes();
    // Keep the weights resident past the second measurement.
    std::hint::black_box(&instance);
    let file = std::fs::metadata(path).expect("stat model").len();
    println!(
        "PROBE {} {} {}",
        path.display(),
        after.saturating_sub(before),
        file
    );
}

#[test]
fn loading_weights_does_not_copy_them_onto_the_heap() {
    if let Some(path) = std::env::var_os(PROBE_ENV) {
        probe(&path);
        return;
    }
    if !cfg!(target_os = "linux") {
        eprintln!(
            "skip: resident-anonymous measurement reads /proc/self/status, which is Linux only"
        );
        return;
    }
    let exe = std::env::current_exe().expect("test binary path");
    for (name, bound) in CASES {
        let path = model_dir().join(name);
        if !path.exists() {
            eprintln!("skip {name}: {} not present", path.display());
            continue;
        }
        let output = Command::new(&exe)
            .arg("--nocapture")
            .env(PROBE_ENV, &path)
            .output()
            .expect("spawn probe");
        let stdout = String::from_utf8_lossy(&output.stdout);
        assert!(
            output.status.success(),
            "{name}: probe failed\n{stdout}\n{}",
            String::from_utf8_lossy(&output.stderr)
        );
        let measured = stdout
            .lines()
            .find_map(|line| line.strip_prefix("PROBE "))
            .unwrap_or_else(|| panic!("{name}: no probe line in\n{stdout}"))
            .split_whitespace()
            .skip(1)
            .map(|value| value.parse::<u64>().expect("probe number"))
            .collect::<Vec<u64>>();
        let (anon, file) = (measured[0], measured[1]);
        let fraction = anon as f64 / file as f64;
        println!(
            "{name}: anonymous growth {:.2} GB of {:.2} GB file ({:.1}%), bound {:.0}%",
            anon as f64 / 1e9,
            file as f64 / 1e9,
            fraction * 100.0,
            bound * 100.0
        );
        assert!(
            fraction <= bound,
            "{name}: loading allocated {anon} bytes of anonymous memory for a {file} byte \
             container ({:.1}% > {:.0}%): the weights are being copied or widened",
            fraction * 100.0,
            bound * 100.0
        );
    }
}
