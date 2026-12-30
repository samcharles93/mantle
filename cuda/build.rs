//! Compiles the preserved CUDA C kernels with `nvcc` into a static archive and
//! links the CUDA runtime.
//!
//! Uses `-O3` (plus `-lineinfo` when `MANTLE_CUDA_LINEINFO` is enabled),
//! a single `sm_<cap>` gencode for the installed GPU by default (or a
//! multi-architecture fatbin via `MANTLE_CUDA_ARCH`, such as `all` or
//! `75,80,86,89,90,100,120+ptx`), and the same host-GCC fallback because nvcc
//! rejects a `g++` newer than the maximum in `crt/host_config.h`.

use std::collections::BTreeSet;
use std::env;
use std::fs;
use std::path::{Path, PathBuf};
use std::process::Command;

/// Compute capabilities compiled into portable release fatbins when
/// `MANTLE_CUDA_ARCH=all` (filtered to what the active `nvcc` supports, plus
/// PTX for the highest selected capability for forward JIT).
const PORTABLE_CUDA_ARCHES: &[u32] = &[75, 80, 86, 89, 90, 100, 120];

/// The kernel set compiled from `kernels/`. All sources live in `kernels/`
/// and are built directly into the crate. Ordered roughly heaviest-first for
/// LPT scheduling across the parallel `nvcc` worker pool.
const KERNELS: &[&str] = &[
    "attn_prefill_fp4_scalar",
    "attn_prefill_q8_scalar",
    "quant_batch_aq4",
    "quant_batch_k4",
    "quant_batch_nq4",
    "quant_batch_q4",
    "attn_prefill_f16_scalar",
    "quant_batch_tq",
    "quant_batch_tc3",
    "quant_batch_tc2",
    "tc_encode",
    "native_experts",
    "streams",
    "specache",
    "deltanet_recurrent",
    "attn_decode_general_hd64",
    "quant_decode_table_mixed",
    "attn_decode_general_hd128",
    "attn_prefill_fp4_mma",
    "attn_prefill_q8_mma",
    "attn_prefill_f16_mma",
    "attn_decode_q8_hd64",
    "attn_decode_fp4_hd64",
    "attn_decode_q8_sparse_hd64",
    "attn_decode_f16_hd64",
    "attn_decode_f16_sparse_hd64",
    "quant_batch_cached_k6",
    "softmax",
    "attn_decode_fp4_hd128",
    "attn_decode_q8_sparse_hd128",
    "attn_decode_q8_hd128",
    "attn_decode_f16_sparse_hd128",
    "attn_decode_f16_hd128",
    "quant_decode_tq",
    "quant_decode_tc3",
    "quant_decode_k",
    "quant_decode_tc2",
    "quant_decode_nq4",
    "quant_batch_q8table",
    "quant_decode_q8",
    "quant_decode",
    "quant_batch",
    "attn_prefill",
    "attn_fused",
    "block_residual",
    "qsa",
    "lm_head_screen",
    "latent_loop",
    "shortconv",
    "decode_fused",
    "moe_router",
    "vision",
    "sigma",
    "aq4_decode",
    "fused_rmsnorm_matvec",
    "rmsnorm",
    "add_vectors",
    "round_bf16",
    "scale_round_bf16",
    "strided_rows",
    "mamba_depthwise_conv",
    "mamba_activation",
    "mamba_ssm_scan",
    "mamba_dt",
    "rmsnorm_gated",
    "deltanet_l2norm",
    "moe_accumulate",
    "audio",
    "small_bf16",
    "mtp",
    "nvtx_shim",
    "memcpy_batch",
    "mistral5",
    "sidecar_conv",
    "dspine_ops",
    "dflash_ops",
    "dspark",
];

fn main() {
    println!("cargo:rerun-if-changed=kernels");
    for kernel in KERNELS {
        println!("cargo:rerun-if-changed=kernels/{kernel}.cu");
    }
    println!("cargo:rerun-if-changed=kernels/softmax.h");
    println!("cargo:rerun-if-changed=kernels/nq4_lut.h");
    println!("cargo:rerun-if-changed=kernels/table_format.h");
    println!("cargo:rerun-if-changed=../mcf/src/tc.rs");
    println!("cargo:rerun-if-changed=kernels/quant_act.h");
    println!("cargo:rerun-if-changed=kernels/q8_dot.h");
    println!("cargo:rerun-if-changed=kernels/k4_dot.h");
    println!("cargo:rerun-if-changed=kernels/k6_dot.h");
    println!("cargo:rerun-if-changed=kernels/table_dot.h");
    println!("cargo:rerun-if-changed=kernels/rope.h");
    println!("cargo:rerun-if-changed=kernels/kv_fp4.h");
    println!("cargo:rerun-if-changed=kernels/pdl.h");
    println!("cargo:rerun-if-changed=kernels/mma_utils.h");
    println!("cargo:rerun-if-changed=kernels/quant_batch_common.cuh");
    println!("cargo:rerun-if-changed=kernels/attn_prefill_common.cuh");
    println!("cargo:rerun-if-changed=kernels/attn_decode_split.cuh");
    println!("cargo:rerun-if-changed=kernels/quant_decode_common.cuh");
    println!("cargo:rerun-if-env-changed=MANTLE_CUDA_ARCH");
    println!("cargo:rerun-if-env-changed=MANTLE_CUDA_HOST_COMPILER");
    println!("cargo:rerun-if-env-changed=MANTLE_CUDA_LINEINFO");
    println!("cargo:rerun-if-env-changed=NVCC");

    let manifest_dir = PathBuf::from(env::var("CARGO_MANIFEST_DIR").expect("CARGO_MANIFEST_DIR"));
    let kernel_dir = manifest_dir.join("kernels");
    let out_dir = PathBuf::from(env::var("OUT_DIR").expect("OUT_DIR"));
    write_tc_lut(&out_dir);

    let nvcc = resolve_nvcc();
    let cuda_lib = cuda_lib_dir(&nvcc);
    let arch_flags = arch_flags(&nvcc);
    let host_flags = host_flags(&nvcc);
    let lineinfo = lineinfo_enabled();

    let jobs = env::var("NUM_JOBS")
        .ok()
        .and_then(|v| v.parse::<usize>().ok())
        .filter(|&n| n > 0)
        .unwrap_or_else(|| {
            std::thread::available_parallelism()
                .map(std::num::NonZeroUsize::get)
                .unwrap_or(4)
                .min(16)
        });
    let next_idx = std::sync::atomic::AtomicUsize::new(0);
    std::thread::scope(|scope| {
        let workers = jobs.min(KERNELS.len()).max(1);
        let mut handles = Vec::with_capacity(workers);
        for _ in 0..workers {
            handles.push(scope.spawn(|| {
                loop {
                    let idx = next_idx.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
                    let Some(&kernel) = KERNELS.get(idx) else {
                        break;
                    };
                    let source = kernel_dir.join(format!("{kernel}.cu"));
                    let object = out_dir.join(format!("{kernel}.o"));
                    let mut command = Command::new(&nvcc);
                    command.arg("-O3");
                    if lineinfo {
                        command.arg("-lineinfo");
                    }
                    command
                        // Rust links a PIE, and a non-PIC object cannot be linked into one.
                        .arg("-Xcompiler")
                        .arg("-fPIC")
                        .args(&host_flags)
                        .args(&arch_flags)
                        .arg(format!("-I{}", out_dir.display()))
                        .arg(format!("-I{}", kernel_dir.display()))
                        .arg("-c")
                        .arg(&source)
                        .arg("-o")
                        .arg(&object);
                    run(&mut command, &format!("nvcc ({kernel}.cu)"));
                }
            }));
        }
        for handle in handles {
            if let Err(err) = handle.join() {
                std::panic::resume_unwind(err);
            }
        }
    });
    let objects: Vec<PathBuf> = KERNELS
        .iter()
        .map(|kernel| out_dir.join(format!("{kernel}.o")))
        .collect();

    let archive = out_dir.join("libmantle_cuda_kernels.a");
    let mut ar = Command::new("ar");
    ar.arg("rcs").arg(&archive).args(&objects);
    run(&mut ar, "ar (kernel archive)");

    println!("cargo:rustc-link-search=native={}", out_dir.display());
    println!("cargo:rustc-link-lib=static=mantle_cuda_kernels");
    println!("cargo:rustc-link-search=native={}", cuda_lib.display());
    println!("cargo:rustc-link-lib=dylib=cudart");
    // The dense decode path uses `cublasGemmEx` for every projection (the `.cu`
    // kernels deliberately contain no dense matvec).
    println!("cargo:rustc-link-lib=dylib=cublas");
    // The nvcc host objects carry C++ runtime references.
    println!("cargo:rustc-link-lib=dylib=stdc++");
    println!("cargo:rustc-link-arg=-Wl,-rpath,{}", cuda_lib.display());
}

fn write_tc_lut(out_dir: &Path) {
    let lut = &mcf::TC_LUT_I8;
    let mut header = String::from(
        "#pragma once\n\n#include <cstdint>\n\n// Two signed int8 levels per 10-bit trellis index, packed low byte first.\n",
    );
    header.push_str(&format!(
        "static __device__ __align__(16) const uint16_t TC_PAIR_LUT_I8[{}] = {{\n",
        lut.len()
    ));
    for (index, pair) in lut.iter().enumerate() {
        if index % 8 == 0 {
            header.push_str("    ");
        }
        let packed = u16::from(pair[0] as u8) | (u16::from(pair[1] as u8) << 8);
        header.push_str(&format!("0x{packed:04x}u"));
        if index + 1 == lut.len() {
            header.push('\n');
        } else if index % 8 == 7 {
            header.push_str(",\n");
        } else {
            header.push_str(", ");
        }
    }
    header.push_str("};\n");
    fs::write(out_dir.join("tc_lut.h"), header).expect("write generated tc_lut.h");
}

fn lineinfo_enabled() -> bool {
    env::var("MANTLE_CUDA_LINEINFO").is_ok_and(|raw| {
        matches!(
            raw.trim().to_ascii_lowercase().as_str(),
            "1" | "true" | "yes" | "on"
        )
    })
}

fn run(command: &mut Command, what: &str) {
    let status = command
        .status()
        .unwrap_or_else(|error| panic!("failed to run {what}: {error}"));
    if !status.success() {
        panic!("{what} failed with {status}");
    }
}

fn resolve_nvcc() -> PathBuf {
    let requested = env::var("NVCC").unwrap_or_else(|_| "nvcc".to_owned());
    let path = if requested.contains('/') {
        PathBuf::from(&requested)
    } else {
        find_in_path(&requested)
            .unwrap_or_else(|| panic!("{requested} not found in PATH; install the CUDA toolkit"))
    };
    fs::canonicalize(&path).unwrap_or(path)
}

fn cuda_lib_dir(nvcc: &Path) -> PathBuf {
    // <cuda>/bin/nvcc -> <cuda>
    let root = nvcc
        .parent()
        .and_then(Path::parent)
        .unwrap_or_else(|| Path::new("/usr/local/cuda"));
    let candidates = [
        root.join("lib64"),
        root.join("targets/x86_64-linux/lib"),
        PathBuf::from("/usr/local/cuda/lib64"),
        PathBuf::from("/usr/lib/x86_64-linux-gnu"),
    ];
    for candidate in &candidates {
        if candidate.join("libcudart.so").exists() || candidate.join("libcudart_static.a").exists()
        {
            return candidate.clone();
        }
    }
    panic!(
        "libcudart not found under {} or the standard CUDA directories",
        root.display()
    );
}

fn arch_flags(nvcc: &Path) -> Vec<String> {
    let supported = supported_caps(nvcc);
    let mut sass_caps = BTreeSet::new();
    let mut ptx_caps = BTreeSet::new();
    let mut want_top_ptx = false;

    if let Ok(spec) = env::var("MANTLE_CUDA_ARCH")
        && !spec.trim().is_empty()
    {
        for raw in spec
            .split(|c: char| c == ',' || c == ';' || c.is_ascii_whitespace())
            .filter(|token| !token.is_empty())
        {
            if raw.eq_ignore_ascii_case("all") {
                for &cap in PORTABLE_CUDA_ARCHES {
                    if supported.is_empty() || supported.contains(&cap) {
                        sass_caps.insert(cap);
                    }
                }
                want_top_ptx = true;
                continue;
            }
            if raw.eq_ignore_ascii_case("ptx") {
                want_top_ptx = true;
                continue;
            }
            let (token, with_ptx) = strip_ptx_suffix(raw);
            let requested = normalize_cap(token)
                .unwrap_or_else(|| panic!("invalid MANTLE_CUDA_ARCH entry {raw:?} in {spec:?}"));
            let target = clamp_cap(requested, &supported);
            sass_caps.insert(target);
            if with_ptx || target < requested {
                ptx_caps.insert(target);
            }
        }
        assert!(
            !sass_caps.is_empty(),
            "MANTLE_CUDA_ARCH={spec:?} matched no compute capabilities supported by {}",
            nvcc.display()
        );
    } else {
        let detected = detected_cap().unwrap_or(86);
        let target = clamp_cap(detected, &supported);
        sass_caps.insert(target);
        if target < detected {
            // nvcc lacks native SASS for the installed GPU; ship PTX for forward JIT.
            ptx_caps.insert(target);
        }
    }

    if want_top_ptx && let Some(&top) = sass_caps.iter().next_back() {
        ptx_caps.insert(top);
    }

    let mut flags = Vec::with_capacity((sass_caps.len() + ptx_caps.len()) * 2);
    for cap in sass_caps {
        flags.push("-gencode".to_owned());
        flags.push(format!("arch=compute_{cap},code=sm_{cap}"));
    }
    for cap in ptx_caps {
        flags.push("-gencode".to_owned());
        flags.push(format!("arch=compute_{cap},code=compute_{cap}"));
    }
    flags
}

fn strip_ptx_suffix(token: &str) -> (&str, bool) {
    if let Some((prefix, suffix)) = token.rsplit_once('+')
        && suffix.eq_ignore_ascii_case("ptx")
    {
        return (prefix, true);
    }
    (token, false)
}

fn clamp_cap(requested: u32, supported: &[u32]) -> u32 {
    supported
        .iter()
        .copied()
        .filter(|cap| *cap <= requested)
        .max()
        .or_else(|| supported.iter().copied().min())
        .unwrap_or(requested)
}

fn normalize_cap(value: &str) -> Option<u32> {
    let digits: String = value.chars().filter(char::is_ascii_digit).collect();
    if digits.is_empty() {
        None
    } else {
        digits.parse().ok()
    }
}

fn detected_cap() -> Option<u32> {
    let output = Command::new("nvidia-smi")
        .args(["--query-gpu=compute_cap", "--format=csv,noheader"])
        .output()
        .ok()?;
    if !output.status.success() {
        return None;
    }
    let text = String::from_utf8_lossy(&output.stdout);
    text.lines().next().and_then(normalize_cap)
}

fn supported_caps(nvcc: &Path) -> Vec<u32> {
    let Ok(output) = Command::new(nvcc).arg("--help").output() else {
        return Vec::new();
    };
    let text = String::from_utf8_lossy(&output.stdout);
    let mut caps = Vec::new();
    for token in text.split(|c: char| !(c.is_ascii_alphanumeric() || c == '_')) {
        if let Some(digits) = token.strip_prefix("sm_")
            && let Ok(cap) = digits.parse::<u32>()
            && !caps.contains(&cap)
        {
            caps.push(cap);
        }
    }
    caps.sort_unstable();
    caps
}

fn host_flags(nvcc: &Path) -> Vec<String> {
    if let Ok(compiler) = env::var("MANTLE_CUDA_HOST_COMPILER") {
        return vec!["-ccbin".to_owned(), compiler];
    }
    let Some(max_gcc) = host_gcc_limit(nvcc) else {
        return Vec::new();
    };
    let Some(default_gcc) = gcc_major("g++") else {
        return Vec::new();
    };
    if default_gcc <= max_gcc {
        return Vec::new();
    }
    for major in (10..=max_gcc).rev() {
        let candidate = format!("g++-{major}");
        if find_in_path(&candidate).is_some() {
            return vec!["-ccbin".to_owned(), candidate];
        }
    }
    panic!(
        "nvcc supports host GCC <= {max_gcc}, default g++ is {default_gcc}, and no \
         g++-N fallback (10..={max_gcc}) is installed; set MANTLE_CUDA_HOST_COMPILER"
    );
}

fn host_gcc_limit(nvcc: &Path) -> Option<u32> {
    let root = nvcc.parent().and_then(Path::parent)?;
    let mut paths = vec![root.join("include/crt/host_config.h")];
    paths.push(PathBuf::from("/usr/local/cuda/include/crt/host_config.h"));
    for path in paths {
        let Ok(text) = fs::read_to_string(path) else {
            continue;
        };
        for line in text.lines() {
            let Some(rest) = line.split("gcc versions later than").nth(1) else {
                continue;
            };
            let digits: String = rest
                .trim_start()
                .chars()
                .take_while(char::is_ascii_digit)
                .collect();
            if let Ok(limit) = digits.parse() {
                return Some(limit);
            }
        }
    }
    None
}

fn gcc_major(compiler: &str) -> Option<u32> {
    let output = Command::new(compiler).arg("-dumpversion").output().ok()?;
    if !output.status.success() {
        return None;
    }
    let text = String::from_utf8_lossy(&output.stdout);
    text.trim().split('.').next()?.parse().ok()
}

fn find_in_path(program: &str) -> Option<PathBuf> {
    let path = env::var_os("PATH")?;
    env::split_paths(&path)
        .map(|dir| dir.join(program))
        .find(|candidate| candidate.is_file())
}
