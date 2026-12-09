//! CPU feature detection, cached after the first call. The Rust kernels
//! dispatch per call through this cached snapshot.

use std::sync::OnceLock;

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Features {
    pub avx2: bool,
    pub fma: bool,
    pub avx512f: bool,
    pub neon: bool,
    pub fp16: bool,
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
            avx512f: std::arch::is_x86_feature_detected!("avx512f"),
            ..Features::default()
        }
    }
    #[cfg(target_arch = "aarch64")]
    {
        Features {
            neon: std::arch::is_aarch64_feature_detected!("neon"),
            fp16: std::arch::is_aarch64_feature_detected!("fp16"),
            ..Features::default()
        }
    }
    #[cfg(not(any(target_arch = "x86_64", target_arch = "aarch64")))]
    {
        Features::default()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn avx512_implies_avx2() {
        let f = features();
        if f.avx512f {
            assert!(f.avx2, "avx512f cannot exist without avx2");
        }
    }
}
