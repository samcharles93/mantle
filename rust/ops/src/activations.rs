//! Scalar activations from `ops.go`. The fast approximations are the ones the
//! decoders use; the exact `math.Exp` variants are not reachable from these
//! entry points.

use crate::fastmath::fast_exp;
use crate::gomath::go_log1p;

/// `fastSigmoid` (`ops.go:96`). Saturates outside ±10 before calling the fast
/// exponential.
#[inline]
pub fn fast_sigmoid(x: f32) -> f32 {
    if x > 10.0 {
        return 1.0;
    }
    if x < -10.0 {
        return 0.0;
    }
    1.0 / (1.0 + fast_exp(-x))
}

/// `fastTanh` (`ops.go:108`).
#[inline]
pub fn fast_tanh(x: f32) -> f32 {
    if x > 10.0 {
        return 1.0;
    }
    if x < -10.0 {
        return -1.0;
    }
    let e2x = fast_exp(2.0 * x);
    (e2x - 1.0) / (e2x + 1.0)
}

/// `fastSilu` (`ops.go:121`).
#[inline]
pub fn fast_silu(x: f32) -> f32 {
    x * fast_sigmoid(x)
}

/// `Sigmoid` (`ops.go:126`).
#[inline]
pub fn sigmoid(x: f32) -> f32 {
    fast_sigmoid(x)
}

/// `Silu` (`ops.go:133`).
#[inline]
pub fn silu(x: f32) -> f32 {
    fast_silu(x)
}

/// `Gelu` (`ops.go:142`), the `gelu_pytorch_tanh` approximation:
/// `0.5 * x * (1 + tanh(sqrt(2/pi) * (x + 0.044715 * x^3)))`.
#[inline]
pub fn gelu(x: f32) -> f32 {
    const SQRT2_OVER_PI: f32 = f32::from_bits(0x3f4c422a);
    let inner = SQRT2_OVER_PI * (x + 0.044715 * x * x * x);
    0.5 * x * (1.0 + fast_tanh(inner))
}

/// `Softplus` (`ops.go:149`). The `log1p` uses the ported Go `math.Log1p`, not
/// the platform libm, to keep the last bits identical.
#[inline]
pub fn softplus(x: f32) -> f32 {
    if x > 20.0 {
        return x;
    }
    if x < -20.0 {
        return fast_exp(x);
    }
    go_log1p(fast_exp(x) as f64) as f32
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn sigmoid_known_values() {
        assert_eq!(sigmoid(0.0), 0.5);
        assert_eq!(sigmoid(100.0), 1.0);
        assert_eq!(sigmoid(-100.0), 0.0);
    }

    #[test]
    fn silu_matches_definition() {
        for v in [-4.0f32, -1.0, 0.0, 1.0, 4.0] {
            let want = v * sigmoid(v);
            assert_eq!(silu(v).to_bits(), want.to_bits(), "v={v}");
        }
    }

    #[test]
    fn gelu_tanh_shape() {
        assert_eq!(gelu(0.0), 0.0);
        assert!(gelu(1.0) > 0.8 && gelu(1.0) < 0.9);
        assert!(gelu(-1.0) < 0.0 && gelu(-1.0) > -0.2);
    }

    #[test]
    fn softplus_saturates() {
        assert_eq!(softplus(100.0), 100.0);
        assert_eq!(softplus(-100.0), 0.0);
        let v = softplus(0.0);
        assert!((v - core::f32::consts::LN_2).abs() < 1e-6);
    }
}
