//! CPU feature detection. The Go backend detects these once at package init;
//! the Rust kernels dispatch per call through a cached snapshot instead, so the
//! detection cost is a relaxed load after the first call.

use std::sync::OnceLock;

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Features {
    pub avx2: bool,
    pub fma: bool,
    /// AVX-VNNI (`vpdpwssd`/`vpdpbusd`). Present on Alder Lake and later, and the
    /// instruction family Go's `simd/archsimd` does not expose.
    pub avxvnni: bool,
    pub avx512f: bool,
    pub avx512bw: bool,
    pub avx512vnni: bool,
}

static FEATURES: OnceLock<Features> = OnceLock::new();

pub fn features() -> Features {
    *FEATURES.get_or_init(detect)
}

fn detect() -> Features {
    #[cfg(target_arch = "x86_64")]
    {
        Features {
            avx2: std::arch::is_x86_feature_detected!("avx2"),
            fma: std::arch::is_x86_feature_detected!("fma"),
            avxvnni: std::arch::is_x86_feature_detected!("avxvnni"),
            avx512f: std::arch::is_x86_feature_detected!("avx512f"),
            avx512bw: std::arch::is_x86_feature_detected!("avx512bw"),
            avx512vnni: std::arch::is_x86_feature_detected!("avx512vnni"),
        }
    }
    #[cfg(not(target_arch = "x86_64"))]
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
pub fn physical_cores() -> Option<usize> {
    #[cfg(target_os = "linux")]
    {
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
        let logical = std::thread::available_parallelism()
            .map(|n| n.get())
            .unwrap_or(1);
        Some(groups.len().clamp(1, logical))
    }
    #[cfg(not(target_os = "linux"))]
    {
        None
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn detection_is_stable() {
        assert_eq!(features(), features());
    }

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
