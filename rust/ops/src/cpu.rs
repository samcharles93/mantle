//! CPU feature detection, cached after the first call. The Go backend detects
//! these once at package init; the Rust kernels dispatch per call through a
//! cached snapshot instead.

use std::sync::OnceLock;

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Features {
    pub avx2: bool,
    pub fma: bool,
    pub avx512f: bool,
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
        }
    }
    #[cfg(not(target_arch = "x86_64"))]
    {
        Features::default()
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
    fn avx512_implies_avx2() {
        let f = features();
        if f.avx512f {
            assert!(f.avx2, "avx512f cannot exist without avx2");
        }
    }
}
