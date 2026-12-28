//! CPU feature detection. Kernels dispatch per call through a cached snapshot,
//! so the detection cost is a relaxed load after the first call.

use std::sync::OnceLock;

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Features {
    pub avx2: bool,
    pub fma: bool,
    /// Hardware binary16-to-f32 conversion (`vcvtph2ps`).
    pub f16c: bool,
    /// AVX-VNNI (`vpdpwssd`/`vpdpbusd`), present on Alder Lake and later.
    pub avxvnni: bool,
    pub avx512f: bool,
    pub avx512bw: bool,
    pub avx512vnni: bool,
    pub avx512vl: bool,
    /// ARMv8/v9 NEON (baseline on AArch64).
    pub neon: bool,
    /// ARMv8.2-A `dotprod` (`sdot`/`udot`).
    pub dotprod: bool,
    /// ARMv8.6-A `i8mm` (`smmla`/`ummla`).
    pub i8mm: bool,
    /// ARMv8.2-A `fp16` vector arithmetic.
    pub fp16: bool,
    /// ARMv8.6-A `bf16` (`bfdot`/`bfmmla`).
    pub bf16: bool,
}

impl Features {
    /// Everything the 512-bit integer-dot kernels enable: EVEX VNNI on zmm
    /// registers plus the AVX2/FMA/F16C scale fold they share with the
    /// 256-bit kernels.
    pub fn zmm_vnni(&self) -> bool {
        self.avx2
            && self.fma
            && self.f16c
            && self.avx512f
            && self.avx512bw
            && self.avx512vl
            && self.avx512vnni
    }
}

static FEATURES: OnceLock<Features> = OnceLock::new();

pub fn features() -> Features {
    *FEATURES.get_or_init(detect)
}

/// `MANTLE_NO_AVX512=1` hides AVX-512 so one binary can A/B the 256-bit paths
/// against the 512-bit ones on the same machine.
#[cfg(target_arch = "x86_64")]
fn avx512_allowed() -> bool {
    std::env::var_os("MANTLE_NO_AVX512").is_none_or(|v| v.is_empty() || v == "0")
}

fn detect() -> Features {
    #[cfg(target_arch = "x86_64")]
    {
        let wide = avx512_allowed();
        Features {
            avx2: std::arch::is_x86_feature_detected!("avx2"),
            fma: std::arch::is_x86_feature_detected!("fma"),
            f16c: std::arch::is_x86_feature_detected!("f16c"),
            avxvnni: std::arch::is_x86_feature_detected!("avxvnni"),
            avx512f: wide && std::arch::is_x86_feature_detected!("avx512f"),
            avx512bw: wide && std::arch::is_x86_feature_detected!("avx512bw"),
            avx512vnni: wide && std::arch::is_x86_feature_detected!("avx512vnni"),
            avx512vl: wide && std::arch::is_x86_feature_detected!("avx512vl"),
            ..Features::default()
        }
    }
    #[cfg(target_arch = "aarch64")]
    {
        Features {
            neon: std::arch::is_aarch64_feature_detected!("neon"),
            dotprod: std::arch::is_aarch64_feature_detected!("dotprod"),
            i8mm: std::arch::is_aarch64_feature_detected!("i8mm"),
            fp16: std::arch::is_aarch64_feature_detected!("fp16"),
            bf16: std::arch::is_aarch64_feature_detected!("bf16"),
            ..Features::default()
        }
    }
    #[cfg(not(any(target_arch = "x86_64", target_arch = "aarch64")))]
    {
        Features::default()
    }
}

/// Number of physical cores visible to this process, where the platform
/// exposes it.
///
/// Logical CPUs include SMT siblings. Memory-bound kernels run slower when two
/// threads share one core's caches, so thread pools are capped at this number.
/// On this machine (i5-12500H) the logical count is 16 and the physical count
/// is 12; the extra four SMT siblings cost 15 to 25% on both matvec kernels.
///
/// On heterogeneous ARM64 SoCs (e.g., Pixel Tensor big.LITTLE), efficiency
/// cores run at much lower frequency and bandwidth and stall barrier-synced
/// matvec splits; when `cpufreq` exposes distinct max-frequency tiers, only
/// the non-efficiency cores are counted.
pub fn physical_cores() -> Option<usize> {
    #[cfg(any(target_os = "linux", target_os = "android"))]
    {
        let logical = std::thread::available_parallelism()
            .map(|n| n.get())
            .unwrap_or(1);

        if cfg!(target_arch = "aarch64")
            && let Some(big) = performance_cpu_ids()
        {
            return Some(big.len().clamp(1, logical));
        }

        let mut groups = std::collections::BTreeSet::new();
        let dir = std::fs::read_dir("/sys/devices/system/cpu").ok()?;
        for entry in dir.flatten() {
            let name = entry.file_name();
            let name = name.to_string_lossy();
            let Some(num) = name.strip_prefix("cpu") else {
                continue;
            };
            if num.is_empty() || !num.bytes().all(|b| b.is_ascii_digit()) {
                continue;
            }
            let Ok(list) =
                std::fs::read_to_string(entry.path().join("topology/thread_siblings_list"))
            else {
                continue;
            };
            // A sibling list like "0,4" or "8" identifies one physical core by
            // its lowest CPU number.
            let first = list
                .split(',')
                .next()
                .and_then(|s| s.split('-').next())
                .and_then(|s| s.trim().parse::<u32>().ok());
            if let Some(cpu) = first {
                groups.insert(cpu);
            }
        }
        if groups.is_empty() {
            return None;
        }
        Some(groups.len().clamp(1, logical))
    }
    #[cfg(not(any(target_os = "linux", target_os = "android")))]
    {
        None
    }
}

/// Returns the CPU indices belonging to the non-efficiency performance tier(s)
/// on a heterogeneous big.LITTLE SoC (e.g., Pixel Tensor's 1x X4 + 3x A720),
/// or `None` when all CPUs have uniform capacity/frequency or sysfs is
/// unreadable.
#[cfg(any(target_os = "linux", target_os = "android"))]
pub fn performance_cpu_ids() -> Option<Vec<usize>> {
    let dir = std::fs::read_dir("/sys/devices/system/cpu").ok()?;
    let mut scores: Vec<(usize, u64)> = Vec::new();
    for entry in dir.flatten() {
        let name = entry.file_name();
        let name = name.to_string_lossy();
        let Some(num) = name.strip_prefix("cpu") else {
            continue;
        };
        if num.is_empty() || !num.bytes().all(|b| b.is_ascii_digit()) {
            continue;
        }
        let Ok(cpu_id) = num.parse::<usize>() else {
            continue;
        };
        let path = entry.path();
        let score = std::fs::read_to_string(path.join("cpufreq/cpuinfo_max_freq"))
            .or_else(|_| std::fs::read_to_string(path.join("cpu_capacity")))
            .ok()
            .and_then(|raw| raw.trim().parse::<u64>().ok());
        if let Some(v) = score {
            scores.push((cpu_id, v));
        }
    }
    if scores.len() < 2 {
        return None;
    }
    let min = scores.iter().map(|&(_, v)| v).min()?;
    let max = scores.iter().map(|&(_, v)| v).max()?;
    if max <= min {
        return None;
    }
    let mut perf: Vec<usize> = scores
        .into_iter()
        .filter(|&(_, v)| v > min)
        .map(|(id, _)| id)
        .collect();
    perf.sort_unstable();
    if perf.is_empty() { None } else { Some(perf) }
}

/// Pins the calling thread to `cpu_ids` via Linux/Android `sched_setaffinity`.
#[cfg(all(target_os = "android", target_arch = "aarch64"))]
pub fn pin_current_thread(cpu_ids: &[usize]) {
    unsafe extern "C" {
        fn sched_setaffinity(pid: i32, cpusetsize: usize, mask: *const usize) -> i32;
    }
    // 1024-bit cpu_set_t (16 x 64-bit words on aarch64).
    let mut mask = [0usize; 16];
    let bits = usize::BITS as usize;
    for &id in cpu_ids {
        let word = id / bits;
        if word < mask.len() {
            mask[word] |= 1usize << (id % bits);
        }
    }
    // SAFETY: `pid = 0` targets the calling thread; `mask` is 128 bytes.
    unsafe {
        let _ = sched_setaffinity(0, std::mem::size_of_val(&mask), mask.as_ptr());
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn vnni_implies_avx2() {
        let f = features();
        if f.avxvnni {
            assert!(f.avx2, "avxvnni cannot exist without avx2");
        }
    }

    #[test]
    fn physical_cores_bounded_by_logical() {
        let logical = std::thread::available_parallelism()
            .map(|n| n.get())
            .unwrap_or(1);
        if let Some(physical) = physical_cores() {
            assert!(physical >= 1);
            assert!(
                physical <= logical,
                "physical {physical} > logical {logical}"
            );
        }
    }
}
