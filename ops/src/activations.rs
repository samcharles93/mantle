//! Scalar activations. The fast approximations are the ones the decoders use;
//! the exact `exp` variants are separate entry points.

use crate::fastmath::fast_exp;
use crate::special::erf;

/// Fast sigmoid. Saturates outside ±10 before calling the fast exponential.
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

/// Fast tanh. Saturates outside ±10 before calling the fast exponential.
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

/// Fast SiLU: `x * fast_sigmoid(x)`.
#[inline]
pub fn fast_silu(x: f32) -> f32 {
    x * fast_sigmoid(x)
}

/// Sigmoid (delegates to [`fast_sigmoid`]).
#[inline]
pub fn sigmoid(x: f32) -> f32 {
    fast_sigmoid(x)
}

/// SiLU (delegates to [`fast_silu`]).
#[inline]
pub fn silu(x: f32) -> f32 {
    fast_silu(x)
}

/// Exact f32 sigmoid: `1 / (1 + exp(-x))`.
///
/// The oracle gates compare against torch, which computes sigmoid from the
/// exact exponential; [`sigmoid`] above is the fast approximation and is not
/// accurate enough for that comparison.
#[inline]
pub fn exact_sigmoid(x: f32) -> f32 {
    1.0 / (1.0 + (-x).exp())
}

/// Softcap: `cap * tanh(x / cap)`.
///
/// Used by the logit head and both factors of the softcapped SwiGLU. `cap`
/// must be finite and non-zero; callers validate it.
#[inline]
pub fn softcap(x: f32, cap: f32) -> f32 {
    cap * (x / cap).tanh()
}

/// Applies [`softcap`] in place over `dst`.
pub fn softcap_vec(dst: &mut [f32], cap: f32) {
    for value in dst.iter_mut() {
        *value = softcap(*value, cap);
    }
}

/// Softcap with the fast tanh: `cap * fast_tanh(x / cap)`.
///
/// This is the arithmetic the decoders use. Reference comparisons use
/// [`softcap`], whose std `tanh` is exact.
#[inline]
pub fn fast_softcap(x: f32, cap: f32) -> f32 {
    cap * fast_tanh(x / cap)
}

/// Softcapped SwiGLU unit: `softcap(gate, cap_g) * sigmoid(gate) *
/// softcap(up, cap_u)`.
///
/// The sigmoid sees the raw gate and the caps bound only the two linear
/// factors. This is not SiLU: `silu(gate) * up` leaves the gate unbounded.
/// `gate_cap` and `up_cap` must be finite and non-zero; the MoE op validates
/// that before calling.
#[inline]
pub fn softcapped_swiglu(gate: f32, up: f32, gate_cap: f32, up_cap: f32) -> f32 {
    softcap(gate, gate_cap) * exact_sigmoid(gate) * softcap(up, up_cap)
}

/// The `gelu_pytorch_tanh` approximation:
/// `0.5 * x * (1 + tanh(sqrt(2/pi) * (x + 0.044715 * x^3)))`.
#[inline]
pub fn gelu(x: f32) -> f32 {
    const SQRT2_OVER_PI: f32 = f32::from_bits(0x3f4c422a);
    let inner = SQRT2_OVER_PI * (x + 0.044715 * x * x * x);
    0.5 * x * (1.0 + fast_tanh(inner))
}

/// Exact `gelu_pytorch_tanh`: `0.5 * x * (1 + tanh(sqrt(2/pi) * (x + 0.044715 * x^3)))`
/// using `std` `f32::tanh` rather than [`fast_tanh`], for vision towers gated
/// against float32 HF references.
#[inline]
pub fn gelu_tanh_exact(x: f32) -> f32 {
    const SQRT2_OVER_PI: f32 = f32::from_bits(0x3f4c422a);
    let inner = SQRT2_OVER_PI * (x + 0.044_715 * x * x * x);
    0.5 * x * (1.0 + inner.tanh())
}

/// Exact GELU: `0.5 * x * (1 + erf(x / sqrt(2)))`, with `erf` in f64 narrowed
/// to f32.
///
/// This is a different function from [`gelu`], the `gelu_pytorch_tanh`
/// approximation the decoders' FFNs use: HF's `gelu` (the multimodal
/// projectors' `hidden_act`) is the erf form. The two disagree by up to about
/// 1e-3, so a projector that mixes them up fails its fixture by more than f32
/// noise.
#[inline]
pub fn gelu_exact(x: f32) -> f32 {
    0.5 * x * (1.0 + erf(x as f64 / core::f64::consts::SQRT_2) as f32)
}

/// Exact SiLU: `x / (1 + exp(-x))`, with `exp` in f64 narrowed to f32 and then a
/// division, as the multimodal towers compute it.
///
/// Not [`silu`], which is the fast approximation. The division form and the f32
/// narrowing after the f64 exponential are both load-bearing: `x * (1/(1+e))`
/// rounds differently.
#[inline]
pub fn exact_silu(x: f32) -> f32 {
    x / (1.0 + (-(x as f64)).exp() as f32)
}

/// `Softplus`. Uses `std`'s `f64::ln_1p` on `fast_exp(x)` narrowed back to `f32`.
#[inline]
pub fn softplus(x: f32) -> f32 {
    if x > 20.0 {
        return x;
    }
    if x < -20.0 {
        return fast_exp(x);
    }
    (fast_exp(x) as f64).ln_1p() as f32
}

/// Exact f32 softplus matching PyTorch's `F.softplus(x, beta=1.0, threshold=20.0)`.
#[inline]
pub fn exact_softplus(x: f32) -> f32 {
    if x > 20.0 { x } else { x.exp().ln_1p() }
}

/// Squared ReLU in place: `dst[i] = max(dst[i], 0)^2`.
pub fn relu2_in_place(dst: &mut [f32]) {
    for v in dst.iter_mut() {
        let r = v.max(0.0);
        *v = r * r;
    }
}

/// The activation a gate applies before it multiplies.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum GateActivation {
    /// `silu(g)`, the Qwen3.5 and Mamba output gate.
    #[default]
    Silu,
    /// `sigmoid(g)` with the exact exponential (Qwen4's DeltaNet output gate).
    Sigmoid,
}

impl GateActivation {
    #[inline]
    pub fn apply(self, gate: f32) -> f32 {
        match self {
            Self::Silu => silu(gate),
            Self::Sigmoid => exact_sigmoid(gate),
        }
    }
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
    fn gelu_exact_is_the_erf_form_not_the_tanh_form() {
        assert_eq!(gelu_exact(0.0), 0.0);
        // Known values of x * Phi(x).
        assert!((gelu_exact(1.0) - 0.841_344_8).abs() < 1e-6);
        assert!((gelu_exact(-1.0) + 0.158_655_25).abs() < 1e-6);
        assert!((gelu_exact(2.0) - 1.954_499_7).abs() < 1e-6);
        // The tanh approximation differs by more than f32 noise, which is why
        // the projectors cannot use it.
        for x in [1.0f32, -3.0, 2.5, -2.5] {
            assert!(
                (gelu(x) - gelu_exact(x)).abs() > 1e-4,
                "gelu({x}) and gelu_exact({x}) must not be interchangeable"
            );
        }
    }

    #[test]
    fn gelu_tanh_exact_matches_f64_reference_and_beats_fast_and_erf() {
        let ref_tanh = |x: f32| -> f64 {
            let x64 = f64::from(x);
            let k = (2.0 / core::f64::consts::PI).sqrt();
            0.5 * x64 * (1.0 + (k * (x64 + 0.044_715 * x64 * x64 * x64)).tanh())
        };
        assert_eq!(gelu_tanh_exact(0.0), 0.0);

        let mut total_exact_err = 0.0f64;
        let mut total_fast_err = 0.0f64;
        // Step across [-6.0, 6.0] in 0.25 increments so 0.0, -1.0, 1.0, -2.5, 2.5 are all included.
        for step in -24..=24 {
            let x = step as f32 * 0.25;
            let want = ref_tanh(x);
            let exact_err = (f64::from(gelu_tanh_exact(x)) - want).abs();
            let fast_err = (f64::from(gelu(x)) - want).abs();
            assert!(
                exact_err < 1e-6,
                "gelu_tanh_exact({x}) err {exact_err:e} exceeds 1e-6"
            );
            total_exact_err += exact_err;
            total_fast_err += fast_err;
        }
        // Compare cumulative error over the grid: at x=5.0 the true value sits
        // slightly closer to 5.0 than the nearest lower f32, so fast_tanh
        // overshooting to 1.0 happens to beat f32::tanh by 0.04 ULP there.
        assert!(
            total_exact_err < total_fast_err,
            "total exact tanh err {total_exact_err:e} must be strictly smaller than fast tanh err {total_fast_err:e}"
        );
        for x in [-3.0f32, -2.5, 1.0, 2.5] {
            assert!(
                (gelu_tanh_exact(x) - gelu_exact(x)).abs() > 1e-4,
                "gelu_tanh_exact({x}) and gelu_exact({x}) must remain distinguishable"
            );
        }
        for x in [-3.0f32, -1.0, 1.0] {
            let want = ref_tanh(x);
            let exact_err = (f64::from(gelu_tanh_exact(x)) - want).abs();
            let fast_err = (f64::from(gelu(x)) - want).abs();
            assert!(
                exact_err < fast_err,
                "at x={x}, exact err {exact_err:e} must be strictly smaller than fast err {fast_err:e}"
            );
        }
    }

    #[test]
    fn exact_silu_divides_after_narrowing() {
        assert_eq!(exact_silu(0.0), 0.0);
        assert!((exact_silu(1.0) - 0.731_058_6).abs() < 1e-6);
        assert!((exact_silu(-1.0) + 0.268_941_4).abs() < 1e-6);
        // Same function as the fast approximation, but not bit-identical to it.
        assert!((exact_silu(2.0) - silu(2.0)).abs() < 1e-3);
    }

    #[test]
    fn exact_sigmoid_matches_the_exponential() {
        assert_eq!(exact_sigmoid(0.0), 0.5);
        assert!((exact_sigmoid(1.0) - 0.731_058_6).abs() < 1e-6);
        assert!((exact_sigmoid(-1.0) - 0.268_941_4).abs() < 1e-6);
    }

    #[test]
    fn fast_softcap_matches_the_inline_form() {
        for (x, cap) in [
            (0.0f32, 30.0f32),
            (1.0, 30.0),
            (100.0, 30.0),
            (-100.0, 30.0),
        ] {
            let want = fast_tanh(x / cap) * cap;
            assert_eq!(fast_softcap(x, cap).to_bits(), want.to_bits(), "x={x}");
        }
    }

    #[test]
    fn softcap_bounds_large_values() {
        assert_eq!(softcap(0.0, 30.0), 0.0);
        assert!((softcap(1.0, 30.0) - 0.999_629_6).abs() < 1e-6);
        assert!((softcap(1000.0, 30.0) - 30.0).abs() < 1e-4);
        assert!((softcap(-1000.0, 30.0) + 30.0).abs() < 1e-4);
    }

    #[test]
    fn softcapped_swiglu_caps_the_gate_and_is_not_silu() {
        let gate = 10.0f32;
        let up = 1.0f32;
        let got = softcapped_swiglu(gate, up, 4.0, 25.0);
        let want =
            4.0 * (10.0f32 / 4.0).tanh() * exact_sigmoid(10.0) * 25.0 * (1.0f32 / 25.0).tanh();
        assert!((got - want).abs() < 1e-6);
        // SiLU leaves the gate unbounded; the softcap makes it about 4.
        assert!((got - silu(gate) * up).abs() > 1.0);
        assert_eq!(softcapped_swiglu(0.0, 1.0, 4.0, 25.0), 0.0);
    }

    #[test]
    fn softplus_saturates() {
        assert_eq!(softplus(100.0), 100.0);
        assert_eq!(softplus(-100.0), 0.0);
        let v = softplus(0.0);
        assert!((v - core::f32::consts::LN_2).abs() < 1e-6);
    }

    #[test]
    fn exact_softplus_and_relu2_match_definitions() {
        assert_eq!(exact_softplus(25.0), 25.0);
        assert!((exact_softplus(0.0) - core::f32::consts::LN_2).abs() < 1e-6);
        assert!(exact_softplus(-30.0) > 0.0 && exact_softplus(-30.0) < 1e-12);

        let mut xs = [-3.0f32, 0.0, 2.5, -0.1, 4.0];
        relu2_in_place(&mut xs);
        assert_eq!(xs, [0.0, 0.0, 6.25, 0.0, 16.0]);
    }
}
