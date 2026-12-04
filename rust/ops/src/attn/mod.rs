//! Decode-path attention kernel, ported from Mantle's Go backend.
//!
//! The target is `RunAttnHeads` in `internal/backend/simd/attnpool.go`: the
//! per-head loop that turns a query row and a key/value cache into `AttnOut`
//! for one token. The model-level `Attention(m *Instance, ...)` wrapper and
//! `attn_batch.go` are engine-tier code and are deliberately not ported here.
//!
//! # What is covered
//!
//! * Full attention and sliding windows (`start > 0`).
//! * A ring cache (`cache_len` smaller than `pos + 1`, so `cache_pos = t %
//!   cache_len`).
//! * Logit softcapping (`softcap > 0`), through the same `fastTanh` as Go.
//! * f32, f16 (`u16` bit patterns) and q8 (`i8` plus a per-position scale)
//!   K/V caches, with the row stride and GQA head mapping of
//!   `core.AttnCache` (`K16`/`V16`, `KQ8`/`VQ8`/`KQ8S`/`VQ8S`, `KvStride`).
//! * `head_dim` divisible or not divisible by 8.
//! * `KvHeads < NHead` (grouped-query attention).
//! * Softmax supplied by the caller through [`SoftmaxOp`], or the default
//!   `ops::softmax` when no op is set.
//!
//! Batched prefill attention lives in [`prefill`]: a tile of consecutive query
//! rows shares one K-row conversion and one V-row read, and every output lane is
//! bit-identical to [`run_attn_heads`] on the same row.
//!
//! # Parity
//!
//! Outputs are bit-identical to the Go kernel on the reference machine
//! (AVX2 + FMA, no AVX-512). The f32 `Dot` is delegated to `mantle-ops`, whose
//! AVX-512/AVX2/scalar dispatch mirrors Go's; the f16, q8 and value-vector
//! kernels live in [`simd`].

pub mod prefill;
pub mod simd;

use crate::fastmath::fast_exp;
use crate::softmax::softmax as default_softmax;

/// Elements per q8 scale block in a KV cache row.
///
/// A block is 32 consecutive elements of the row, which puts a block inside one
/// KV head whenever `head_dim` is a multiple of 32 (every architecture in the
/// tree). One scale per block instead of one per position stops an outlier head
/// from flattening the resolution of its siblings.
pub const KV_Q8_BLOCK: usize = 32;

/// How many scale slots one q8 cache row occupies.
pub fn q8_row_scales(kv_stride: usize) -> usize {
    kv_stride.div_ceil(KV_Q8_BLOCK)
}

/// One q8 scale block of a KV head: its index in the cache row, and the
/// half-open element range that index covers inside this head.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Q8Block {
    pub block: usize,
    pub lo: usize,
    pub hi: usize,
}

/// The blocks covering the `head_dim` elements of `kv_head`, whose first element
/// sits at `kv_head * head_dim` of the cache row.
pub fn q8_head_blocks(kv_head: usize, head_dim: usize) -> impl Iterator<Item = Q8Block> {
    let base = kv_head * head_dim;
    let first = base / KV_Q8_BLOCK;
    let last = (base + head_dim).div_ceil(KV_Q8_BLOCK).saturating_sub(1);
    (first..=last).map(move |block| Q8Block {
        block,
        lo: (block * KV_Q8_BLOCK).max(base) - base,
        hi: ((block + 1) * KV_Q8_BLOCK).min(base + head_dim) - base,
    })
}

/// Softmax hook for [`AttnContext::ops`]. Go calls `ctx.Ops.Softmax(scores)`
/// when `ctx.Ops` is non-nil and the package-level `Softmax` otherwise; this
/// trait is the same seam.
pub trait SoftmaxOp {
    fn softmax(&mut self, x: &mut [f32]);
}

/// Fresh `&mut dyn SoftmaxOp`, usable when no caller op is set.
#[derive(Clone, Copy, Debug, Default)]
pub struct DefaultSoftmaxOp;

impl SoftmaxOp for DefaultSoftmaxOp {
    fn softmax(&mut self, x: &mut [f32]) {
        default_softmax(x);
    }
}

/// Inputs and outputs of one `RunAttnHeads` call.
///
/// The fields mirror `simd.AttnContext` (`attnpool.go:5`) one for one. Go
/// distinguishes KV dtypes with `nil` slice fields; here each dtype is an
/// `Option`, and the same priority applies: q8 first, then f16, then f32.
pub struct AttnContext<'a, 'o> {
    /// Query rows, `n_head * head_dim` long.
    pub q: &'a [f32],
    /// f32 key cache, indexed by `cache_pos * kv_stride + kv_head * head_dim`.
    pub cache_k: Option<&'a [f32]>,
    /// f32 value cache, same layout as `cache_k`.
    pub cache_v: Option<&'a [f32]>,
    /// f16 key cache as raw IEEE half bits (`core.AttnCache.K16`).
    pub cache_k16: Option<&'a [u16]>,
    /// f16 value cache as raw IEEE half bits (`core.AttnCache.V16`).
    pub cache_v16: Option<&'a [u16]>,
    /// q8 key cache (`core.AttnCache.KQ8`).
    pub cache_kq8: Option<&'a [i8]>,
    /// q8 value cache (`core.AttnCache.VQ8`).
    pub cache_vq8: Option<&'a [i8]>,
    /// Per-cache-position q8 key scales (`core.AttnCache.KQ8S`).
    pub cache_kq8s: Option<&'a [f32]>,
    /// Per-cache-position q8 value scales (`core.AttnCache.VQ8S`).
    pub cache_vq8s: Option<&'a [f32]>,
    /// Output rows, `n_head * head_dim` long.
    pub attn_out: &'a mut [f32],
    /// Optional softmax override, matching `ctx.Ops` in Go.
    pub ops: Option<&'o mut dyn SoftmaxOp>,

    /// Absolute position of the query token.
    pub pos: usize,
    /// First cached position visible to the query (sliding window start).
    pub start: usize,
    /// Distance between adjacent cache rows in elements.
    pub kv_stride: usize,
    /// Attention head width.
    pub head_dim: usize,
    /// Number of query heads.
    pub n_head: usize,
    /// Number of KV heads (`< n_head` for GQA).
    pub kv_heads: usize,
    /// Query scale, normally `1 / sqrt(head_dim)`.
    pub scale: f32,
    /// Logit softcap; `0` disables it.
    pub softcap: f32,
    /// Ring-cache length; `0` or a value at least `pos + 1` disables wrapping.
    pub cache_len: usize,
}

/// `fastTanh` from `ops.go:108`, built on the same scalar `FastExp`.
pub fn fast_tanh(x: f32) -> f32 {
    if x > 10.0 {
        1.0
    } else if x < -10.0 {
        -1.0
    } else {
        let e2x = fast_exp(2.0 * x);
        (e2x - 1.0) / (e2x + 1.0)
    }
}

/// Compute `attn_out[h * head_dim..]` for every head `h` in `rs..re`.
///
/// This is `RunAttnHeads(ctx, scoresBuf, rs, re)` (`attnpool.go:21`). The
/// kernel is single-threaded and deterministic, and every head's output is
/// bit-identical to Go's.
///
/// # Scores buffer and GQA grouping
///
/// `scores_buf` must hold at least `pos - start + 1` values, as in Go. When it
/// holds a multiple of that, consecutive heads that share a KV head (up to
/// [`simd::MAX_GROUP`] of them, and never more than fit) run as one pass: each
/// K and V row is read and converted once for the whole pass instead of once
/// per head. A caller that wants this for every group sizes the buffer at
/// `(n_head / kv_heads).min(MAX_GROUP) * window`. Grouping changes only the
/// order in which independent values are computed: each score is the same
/// dot, softmax runs once per head in head order, and every output lane sums
/// its terms in ascending position order, so the bits do not depend on the
/// buffer size. Go never reads the buffer back, and neither contract defines
/// its contents on return.
///
/// # Panics
///
/// Go panics on two caller mistakes, and so does this port:
///
/// * `start > pos`: `"invalid attention window start"`.
/// * `pos - start + 1 > scores_buf.len()`: `"attention scores buffer too
///   small"`.
///
/// As in Go, the check is skipped when `rs >= re`, and reading past a short
/// `q`, KV cache, scale array or `attn_out` panics through slice bounds (Go
/// panics through slice bounds too).
pub fn run_attn_heads(ctx: &mut AttnContext<'_, '_>, scores_buf: &mut [f32], rs: usize, re: usize) {
    run_attn_heads_with_base(ctx, scores_buf, rs, re, 0);
}

/// [`run_attn_heads`] for a caller that owns one slice of the heads, so several
/// threads can each run their own heads over a shared cache.
///
/// `head_base` is the absolute index of head 0 of `ctx.q`, `ctx.attn_out` and
/// `scores_buf`; the KV-head mapping has to use the absolute index, or a slice
/// that starts anywhere but head 0 reads another head's cache rows. Each head
/// keeps its own dot products and softmax in the same order, so a head's result
/// is bit-identical to the unsliced call.
pub fn run_attn_heads_slice(
    ctx: &mut AttnContext<'_, '_>,
    scores_buf: &mut [f32],
    head_base: usize,
    heads: usize,
) {
    run_attn_heads_with_base(ctx, scores_buf, 0, heads, head_base);
}

fn run_attn_heads_with_base(
    ctx: &mut AttnContext<'_, '_>,
    scores_buf: &mut [f32],
    rs: usize,
    re: usize,
    head_base: usize,
) {
    if rs >= re {
        return;
    }
    assert!(ctx.start <= ctx.pos, "invalid attention window start");
    let win_len = ctx.pos - ctx.start + 1;
    assert!(
        win_len <= scores_buf.len(),
        "attention scores buffer too small"
    );

    let per_pass = (scores_buf.len() / win_len).min(simd::MAX_GROUP);
    let (kv_heads, n_head) = (ctx.kv_heads, ctx.n_head);
    let kv_head_of = |h: usize| (head_base + h) * kv_heads / n_head;
    let mut h = rs;
    while h < re {
        let kv_head = kv_head_of(h);
        let mut end = h + 1;
        while end < re && end - h < per_pass && kv_head_of(end) == kv_head {
            end += 1;
        }
        let scores = &mut scores_buf[..(end - h) * win_len];
        // The arms cover 1..=MAX_GROUP; the assertion keeps them in step.
        const _: () = assert!(simd::MAX_GROUP == 4);
        match end - h {
            1 => run_group::<1>(ctx, scores, h, kv_head),
            2 => run_group::<2>(ctx, scores, h, kv_head),
            3 => run_group::<3>(ctx, scores, h, kv_head),
            4 => run_group::<4>(ctx, scores, h, kv_head),
            g => unreachable!("pass of {g} heads exceeds MAX_GROUP"),
        }
        h = end;
    }
}

/// One pass over `G` consecutive heads starting at `h0`, all mapped to
/// `kv_head`. `scores` holds one window-long row per head.
fn run_group<const G: usize>(
    ctx: &mut AttnContext<'_, '_>,
    scores: &mut [f32],
    h0: usize,
    kv_head: usize,
) {
    let head_dim = ctx.head_dim;
    let kv_stride = ctx.kv_stride;
    let scale = ctx.scale;
    let softcap = ctx.softcap;
    let start = ctx.start;
    let cache_len = ctx.cache_len;
    let use_ring = cache_len > 0 && cache_len < ctx.pos + 1;
    let win_len = ctx.pos - start + 1;
    debug_assert_eq!(scores.len(), G * win_len);

    let q = ctx.q;
    let qs: [&[f32]; G] = std::array::from_fn(|i| {
        let base = (h0 + i) * head_dim;
        &q[base..base + head_dim]
    });
    let cache_pos_of = |idx: usize| {
        let t = start + idx;
        if use_ring { t % cache_len } else { t }
    };
    let row_of = |cache_pos: usize| cache_pos * kv_stride + kv_head * head_dim;

    // Key dots for every head of the pass, one KV row at a time.
    if let Some(kq8) = ctx.cache_kq8 {
        let k_scales = ctx.cache_kq8s.unwrap_or(&[]);
        let scale_slots = q8_row_scales(kv_stride);
        // Eight positions per call, one per lane, so every dot keeps DotQ8's
        // left-to-right order. Each block of the row is a separate dot because
        // its scale applies before the sum, so a head accumulates one rounded
        // `block sum * block scale` per block and multiplies by `ctx.scale`
        // once at the end.
        //
        // shortcut: one kernel call per block per eight positions, re-paying the
        // call overhead `head_dim / 32` times; fold the block scales into the
        // dot kernel when decode attention is next rewritten.
        let mut idx = 0usize;
        while idx + 8 <= win_len {
            let mut acc = [[0.0f32; 8]; G];
            for blk in q8_head_blocks(kv_head, head_dim) {
                let rows: [&[i8]; 8] = std::array::from_fn(|j| {
                    let off = row_of(cache_pos_of(idx + j)) + blk.lo;
                    &kq8[off..off + (blk.hi - blk.lo)]
                });
                let qsub: [&[f32]; G] = std::array::from_fn(|i| &qs[i][blk.lo..blk.hi]);
                let sums = simd::dot_q8_x8_group(&qsub, &rows);
                let mut scale_row = [0.0f32; 8];
                for (j, slot) in scale_row.iter_mut().enumerate() {
                    *slot = k_scales[cache_pos_of(idx + j) * scale_slots + blk.block];
                }
                for (head_acc, lanes) in acc.iter_mut().zip(sums) {
                    for j in 0..8 {
                        head_acc[j] += lanes[j] * scale_row[j];
                    }
                }
            }
            for (row, head_acc) in scores.chunks_exact_mut(win_len).zip(acc) {
                for (slot, sum) in row[idx..idx + 8].iter_mut().zip(head_acc) {
                    *slot = sum * scale;
                }
            }
            idx += 8;
        }
        for idx in idx..win_len {
            let cache_pos = cache_pos_of(idx);
            let base = row_of(cache_pos);
            let mut acc = [0.0f32; G];
            for blk in q8_head_blocks(kv_head, head_dim) {
                let row = &kq8[base + blk.lo..base + blk.hi];
                let block_scale = k_scales[cache_pos * scale_slots + blk.block];
                for (slot, qh) in acc.iter_mut().zip(qs) {
                    *slot += simd::dot_q8(&qh[blk.lo..blk.hi], row, block_scale);
                }
            }
            for (row, sum) in scores.chunks_exact_mut(win_len).zip(acc) {
                row[idx] = sum * scale;
            }
        }
    } else if let Some(k16) = ctx.cache_k16 {
        for idx in 0..win_len {
            let off = row_of(cache_pos_of(idx));
            let dots = simd::dot_f16_group(&qs, &k16[off..off + head_dim]);
            for (row, dot) in scores.chunks_exact_mut(win_len).zip(dots) {
                row[idx] = dot * scale;
            }
        }
    } else {
        let k = ctx.cache_k.unwrap_or(&[]);
        for idx in 0..win_len {
            let off = row_of(cache_pos_of(idx));
            let dots = simd::dot_f32_group(&qs, &k[off..off + head_dim]);
            for (row, dot) in scores.chunks_exact_mut(win_len).zip(dots) {
                row[idx] = dot * scale;
            }
        }
    }
    if softcap > 0.0 {
        for slot in scores.iter_mut() {
            *slot = fast_tanh(*slot / softcap) * softcap;
        }
    }

    // The caller's softmax, once per head in head order.
    for row in scores.chunks_exact_mut(win_len) {
        if let Some(op) = ctx.ops.as_deref_mut() {
            op.softmax(row);
        } else {
            default_softmax(row);
        }
    }

    // Values. Go walks positions outermost with one lane per d for f32 and
    // f16 V on AVX2 hosts when head_dim % 8 == 0, and d-outermost otherwise
    // (always for q8). Either way each out[d] starts at +0.0 and adds its own
    // terms in ascending position order with the same roundings, so the
    // position-outer form here gives the same bits for every head_dim and
    // dtype while reading each V row once per pass.
    let out = &mut ctx.attn_out[h0 * head_dim..(h0 + G) * head_dim];
    out.fill(0.0);
    let probs = |idx: usize| -> [f32; G] { std::array::from_fn(|i| scores[i * win_len + idx]) };
    if let Some(vq8) = ctx.cache_vq8 {
        let v_scales = ctx.cache_vq8s.unwrap_or(&[]);
        let scale_slots = q8_row_scales(kv_stride);
        // shortcut: one accumulate call per block per head per position, so the
        // call overhead is paid `head_dim / 32` times more than before; fold the
        // block scales into the value accumulation when decode attention is next
        // rewritten. Each output lane belongs to exactly one block, so its
        // position order is unchanged.
        for idx in 0..win_len {
            let cache_pos = cache_pos_of(idx);
            let base = row_of(cache_pos);
            let p = probs(idx);
            for blk in q8_head_blocks(kv_head, head_dim) {
                let block_scale = v_scales[cache_pos * scale_slots + blk.block];
                let vrow = &vq8[base + blk.lo..base + blk.hi];
                for (i, head_out) in out.chunks_exact_mut(head_dim).enumerate() {
                    simd::accumulate_scaled_q8(
                        &mut head_out[blk.lo..blk.hi],
                        p[i],
                        block_scale,
                        vrow,
                    );
                }
            }
        }
    } else if let Some(v16) = ctx.cache_v16 {
        for idx in 0..win_len {
            let off = row_of(cache_pos_of(idx));
            simd::accumulate_scaled_f16_group(
                out,
                head_dim,
                &probs(idx),
                &v16[off..off + head_dim],
            );
        }
    } else {
        let v = ctx.cache_v.unwrap_or(&[]);
        for idx in 0..win_len {
            let off = row_of(cache_pos_of(idx));
            simd::accumulate_scaled_f32_group(out, head_dim, &probs(idx), &v[off..off + head_dim]);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn fill(x: &mut [f32], scale: f32) {
        for (i, v) in x.iter_mut().enumerate() {
            *v = scale * ((i % 29) as f32 - 14.0);
        }
    }

    #[test]
    fn fast_tanh_matches_formula() {
        for x in [-20.0f32, -10.5, -10.0, -1.0, 0.0, 1.0, 10.0, 10.5, 20.0] {
            let got = fast_tanh(x);
            let want = if x > 10.0 {
                1.0
            } else if x < -10.0 {
                -1.0
            } else {
                let e = fast_exp(2.0 * x);
                (e - 1.0) / (e + 1.0)
            };
            assert_eq!(got.to_bits(), want.to_bits());
        }
    }

    #[test]
    fn rs_ge_re_is_a_no_op() {
        let q = vec![0.0f32; 8];
        let mut out = vec![1.0f32; 8];
        let mut ctx = AttnContext {
            q: &q,
            cache_k: None,
            cache_v: None,
            cache_k16: None,
            cache_v16: None,
            cache_kq8: None,
            cache_vq8: None,
            cache_kq8s: None,
            cache_vq8s: None,
            attn_out: &mut out,
            ops: None,
            pos: 3,
            start: 5, // would panic if validated
            kv_stride: 2,
            head_dim: 2,
            n_head: 1,
            kv_heads: 1,
            scale: 1.0,
            softcap: 0.0,
            cache_len: 4,
        };
        let mut scores = [0.0f32; 4];
        run_attn_heads(&mut ctx, &mut scores, 3, 3);
        assert_eq!(out, vec![1.0f32; 8]);
    }

    #[test]
    fn q8_block_scales_are_applied_per_block() {
        const HEAD_DIM: usize = 64;
        const POS: usize = 4;
        const BLOCKS: usize = 2;
        assert_eq!(q8_row_scales(HEAD_DIM), BLOCKS);

        // Two blocks three decades apart. A row-wide scale would flatten the
        // small block to a few levels, so a reader that picks the wrong block
        // scale cannot match the dequantised reference below.
        let mut k8 = [0i8; POS * HEAD_DIM];
        let mut v8 = [0i8; POS * HEAD_DIM];
        let mut k_scales = [0.0f32; POS * BLOCKS];
        let mut v_scales = [0.0f32; POS * BLOCKS];
        for pos in 0..POS {
            for b in 0..BLOCKS {
                let scale = if b == 0 { 1.0 / 127.0 } else { 1.0e-3 / 127.0 };
                k_scales[pos * BLOCKS + b] = scale;
                v_scales[pos * BLOCKS + b] = scale;
            }
            for d in 0..HEAD_DIM {
                let q = (((pos * 31 + d * 17) % 251) as i32 - 125) as i8;
                k8[pos * HEAD_DIM + d] = q;
                v8[pos * HEAD_DIM + d] = q / 2;
            }
        }
        let dequant = |q8: &[i8], scales: &[f32]| -> Vec<f32> {
            (0..POS * HEAD_DIM)
                .map(|i| {
                    let block = (i % HEAD_DIM) / KV_Q8_BLOCK;
                    f32::from(q8[i]) * scales[(i / HEAD_DIM) * BLOCKS + block]
                })
                .collect()
        };
        let k32 = dequant(&k8, &k_scales);
        let v32 = dequant(&v8, &v_scales);

        let q: Vec<f32> = (0..HEAD_DIM)
            .map(|i| ((i % 13) as f32 - 6.0) * 0.1)
            .collect();
        let scale = 1.0 / (HEAD_DIM as f32).sqrt();
        let base = || AttnContext {
            q: &q,
            cache_k: None,
            cache_v: None,
            cache_k16: None,
            cache_v16: None,
            cache_kq8: None,
            cache_vq8: None,
            cache_kq8s: None,
            cache_vq8s: None,
            attn_out: &mut [],
            ops: None,
            pos: POS - 1,
            start: 0,
            kv_stride: HEAD_DIM,
            head_dim: HEAD_DIM,
            n_head: 1,
            kv_heads: 1,
            scale,
            softcap: 0.0,
            cache_len: 0,
        };

        let mut out8 = [0.0f32; HEAD_DIM];
        let mut ctx8 = AttnContext {
            cache_kq8: Some(&k8),
            cache_vq8: Some(&v8),
            cache_kq8s: Some(&k_scales),
            cache_vq8s: Some(&v_scales),
            attn_out: &mut out8,
            ..base()
        };
        let mut scores8 = [0.0f32; POS];
        run_attn_heads(&mut ctx8, &mut scores8, 0, 1);

        let mut out32 = [0.0f32; HEAD_DIM];
        let mut ctx32 = AttnContext {
            cache_k: Some(&k32),
            cache_v: Some(&v32),
            attn_out: &mut out32,
            ..base()
        };
        let mut scores32 = [0.0f32; POS];
        run_attn_heads(&mut ctx32, &mut scores32, 0, 1);

        for i in 0..HEAD_DIM {
            assert!(
                (out8[i] - out32[i]).abs() <= 1e-6,
                "out[{i}]: q8 {} dequantised {}",
                out8[i],
                out32[i]
            );
        }
        for pos in 0..POS {
            assert!(
                (scores8[pos] - scores32[pos]).abs() <= 1e-5,
                "score[{pos}]: q8 {} dequantised {}",
                scores8[pos],
                scores32[pos]
            );
        }
    }

    #[test]
    fn invalid_window_panics() {
        let q = vec![0.0f32; 8];
        let k = vec![0.0f32; 8];
        let v = vec![0.0f32; 8];
        let mut out = vec![0.0f32; 8];
        let mut ctx = AttnContext {
            q: &q,
            cache_k: Some(&k),
            cache_v: Some(&v),
            cache_k16: None,
            cache_v16: None,
            cache_kq8: None,
            cache_vq8: None,
            cache_kq8s: None,
            cache_vq8s: None,
            attn_out: &mut out,
            ops: None,
            pos: 1,
            start: 2,
            kv_stride: 8,
            head_dim: 8,
            n_head: 1,
            kv_heads: 1,
            scale: 1.0,
            softcap: 0.0,
            cache_len: 2,
        };
        let mut scores = [0.0f32; 2];
        let result = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
            run_attn_heads(&mut ctx, &mut scores, 0, 1);
        }));
        assert!(result.is_err());
    }

    #[test]
    fn short_scores_buffer_panics() {
        let q = vec![0.0f32; 8];
        let k = vec![0.0f32; 16];
        let v = vec![0.0f32; 16];
        let mut out = vec![0.0f32; 8];
        let mut ctx = AttnContext {
            q: &q,
            cache_k: Some(&k),
            cache_v: Some(&v),
            cache_k16: None,
            cache_v16: None,
            cache_kq8: None,
            cache_vq8: None,
            cache_kq8s: None,
            cache_vq8s: None,
            attn_out: &mut out,
            ops: None,
            pos: 1,
            start: 0,
            kv_stride: 8,
            head_dim: 8,
            n_head: 1,
            kv_heads: 1,
            scale: 1.0,
            softcap: 0.0,
            cache_len: 2,
        };
        let mut scores = [0.0f32; 1];
        let result = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
            run_attn_heads(&mut ctx, &mut scores, 0, 1);
        }));
        assert!(result.is_err());
    }

    #[test]
    fn full_f32_matches_scalar_reference() {
        // Same shape as TestRunAttnHeadsMatchesReferenceFull.
        const N_HEAD: usize = 4;
        const KV_HEADS: usize = 2;
        const HEAD_DIM: usize = 8;
        const POS: usize = 5;
        let kv_stride = KV_HEADS * HEAD_DIM;
        let mut q = vec![0.0f32; N_HEAD * HEAD_DIM];
        let mut k = vec![0.0f32; (POS + 1) * kv_stride];
        let mut v = vec![0.0f32; (POS + 1) * kv_stride];
        fill(&mut q, 0.1);
        fill(&mut k, 0.2);
        fill(&mut v, 0.3);

        let mut out = vec![0.0f32; N_HEAD * HEAD_DIM];
        let mut ctx = AttnContext {
            q: &q,
            cache_k: Some(&k),
            cache_v: Some(&v),
            cache_k16: None,
            cache_v16: None,
            cache_kq8: None,
            cache_vq8: None,
            cache_kq8s: None,
            cache_vq8s: None,
            attn_out: &mut out,
            ops: None,
            pos: POS,
            start: 0,
            kv_stride,
            head_dim: HEAD_DIM,
            n_head: N_HEAD,
            kv_heads: KV_HEADS,
            scale: 1.0 / (HEAD_DIM as f32).sqrt(),
            softcap: 0.0,
            cache_len: POS + 1,
        };
        let mut scores = vec![0.0f32; POS + 1];
        run_attn_heads(&mut ctx, &mut scores, 0, N_HEAD);

        let want = reference(
            &q,
            &k,
            &v,
            HEAD_DIM,
            N_HEAD,
            KV_HEADS,
            kv_stride,
            POS,
            0,
            1.0 / (HEAD_DIM as f32).sqrt(),
        );
        for (a, b) in out.iter().zip(want.iter()) {
            // The kernel's K dot uses the AVX2 reduction, the reference below
            // uses one running sum, so only rounding can differ.
            assert!((a - b).abs() <= 1e-5, "got {a}, want {b}");
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn reference(
        q: &[f32],
        k: &[f32],
        v: &[f32],
        head_dim: usize,
        n_head: usize,
        kv_heads: usize,
        kv_stride: usize,
        pos: usize,
        start: usize,
        scale: f32,
    ) -> Vec<f32> {
        let win = pos - start + 1;
        let mut out = vec![0.0f32; n_head * head_dim];
        let mut scores = vec![0.0f32; win];
        for h in 0..n_head {
            let kv_head = h * kv_heads / n_head;
            let qh = &q[h * head_dim..(h + 1) * head_dim];
            for t in start..=pos {
                let koff = t * kv_stride + kv_head * head_dim;
                let mut sum = 0.0f32;
                for i in 0..head_dim {
                    sum += qh[i] * k[koff + i];
                }
                scores[t - start] = sum * scale;
            }
            default_softmax(&mut scores);
            for d in 0..head_dim {
                let mut sum = 0.0f32;
                for (idx, &s) in scores.iter().enumerate() {
                    let t = start + idx;
                    sum += s * v[t * kv_stride + kv_head * head_dim + d];
                }
                out[h * head_dim + d] = sum;
            }
        }
        out
    }
}
