#ifndef MANTLE_ROPE_H
#define MANTLE_ROPE_H

// Device trig for RoPE, shared by the single-row (attn_fused.cu) and batched
// (attn_prefill.cu) kernels. Each `.cu` is compiled as its own translation unit
// without relocatable device code, so this lives in a header rather than in one
// of them.
//
// The CPU reference multiplies the position by an F64 inv_freq and takes an F64
// sine, so an F32 angle loses precision the moment the position passes a few
// thousand: at pos 16000 the products disagree by around a milliradian, which
// is a visibly different rotation. The angle and its range reduction therefore
// stay in F64, and only the reduced angle (|r| <= pi) reaches the trig, where
// the F32 functions are accurate.
//
// Two-part Cody-Waite: each `fma` subtracts one half of 2*pi and rounds once, so
// the residual keeps the full F64 precision of the angle.
//
// `shortcut:` positions beyond 10^7 lose range-reduction precision, upgrade to
// a Payne-Hanek reduction if a model ever carries a context that long.
__device__ __forceinline__ void rope_sincosf(double pos, double inv_freq,
                                             float* sin_out, float* cos_out)
{
  const double two_pi_hi = 6.283185307179586232e+00;
  const double two_pi_lo = 2.449293598294706414e-16;
  const double inv_two_pi = 0.15915494309189533577;
  const double angle = pos * inv_freq;
  const double turns = rint(angle * inv_two_pi);
  double reduced = fma(-turns, two_pi_hi, angle);
  reduced = fma(-turns, two_pi_lo, reduced);
  sincosf(static_cast<float>(reduced), sin_out, cos_out);
}

#endif
