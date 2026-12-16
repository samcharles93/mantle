//! Tiled batched-prefill attention.
//!
//! A prompt chunk is a run of consecutive positions, so nearly every row of a
//! tile reads the same cache rows. [`crate::attn::run_attn_heads`] is called once per
//! row and loads and converts each K and V row again for every row of the
//! chunk; this module runs a tile of rows together, so one K-row conversion and
//! one V-row read feed every query vector in the tile.
//!
//! # Shape
//!
//! A tile is at most [`MAX_TILE_ROWS`] rows of consecutive positions with one
//! layer's geometry: head layout, cache dtype, ring length, scale and softcap.
//! Heads that share a KV head are grouped exactly as the decode path groups them
//! (up to [`simd::MAX_GROUP`]), so one pass owns `rows * group` query vectors.
//!
//! Positions are visited in ascending order. At each position the rows that
//! include it form a contiguous interval, because both the window starts and the
//! query positions rise with the row index; the interval's query vectors share
//! one K row for the key dots and one V row for the value accumulation.
//!
//! # Parity
//!
//! Every output lane is bit-identical to [`crate::attn::run_attn_heads`] on the same
//! inputs:
//!
//! * key dots run through the same grouped kernels the decode path uses, and a
//!   dot's own reduction order does not depend on how many query vectors share
//!   the call;
//! * softcap and softmax touch one query vector's row at a time;
//! * each value lane starts at `+0.0` and adds its terms in ascending position
//!   order;
//! * a query vector never accumulates a position outside its own window, because
//!   the interval excludes rows whose window has not started or has ended.
//!
//! # Sorting the cache dtype
//!
//! The dtype is chosen exactly as the decode path chooses it: q8 first, then
//! f16, then f32. q8 rows keep the decode kernel's eight-positions-per-call
//! shape (one position per lane), because within a block of eight positions the
//! participating row set still changes; f32 and f16 rows share one converted K
//! row across the interval.

use crate::softmax::softmax as default_softmax;

use super::{AttnContext, fast_tanh, q8_head_blocks, q8_row_scales, simd};

/// Rows one tile may cover. A tile's score buffer is `rows * group * window`
/// floats, so this is the memory knob as well as the reuse knob.
pub const MAX_TILE_ROWS: usize = 4;

/// Query vectors one dot or accumulate call handles. The grouped kernels hold
/// two vector accumulators per query vector; past this the accumulators spill.
const QV_PER_CALL: usize = 8;

/// Most query vectors a tile can need: every row times the widest grouping.
pub const MAX_TILE_QV: usize = MAX_TILE_ROWS * simd::MAX_GROUP;

/// Score floats one tile of `rows` rows needs for a window of `win_max`.
pub fn tile_scores_len(rows: usize, group: usize, win_max: usize) -> usize {
    rows * group.max(1) * win_max.max(1)
}

/// Output floats one tile needs, whatever the head layout.
pub fn tile_out_len(head_dim: usize) -> usize {
    MAX_TILE_QV * head_dim
}

/// Dispatch a query-vector count in `1..=`[`QV_PER_CALL`] to a const generic
/// argument. Every arm binds `NQ`, which the call site uses as a const.
macro_rules! dispatch_qv {
    ($nq:expr, |NQ| $body:block) => {
        match $nq {
            1 => {
                const NQ: usize = 1;
                $body
            }
            2 => {
                const NQ: usize = 2;
                $body
            }
            3 => {
                const NQ: usize = 3;
                $body
            }
            4 => {
                const NQ: usize = 4;
                $body
            }
            5 => {
                const NQ: usize = 5;
                $body
            }
            6 => {
                const NQ: usize = 6;
                $body
            }
            7 => {
                const NQ: usize = 7;
                $body
            }
            8 => {
                const NQ: usize = 8;
                $body
            }
            _ => unreachable!("query-vector chunk outside 1..=8"),
        }
    };
}

/// Cache dtype of one tile, chosen in the decode path's priority order.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Cache {
    Q8,
    F16,
    F32,
}

/// Geometry and per-row windows of one tile.
struct Tile {
    rows: usize,
    head_dim: usize,
    kv_stride: usize,
    n_head: usize,
    kv_heads: usize,
    scale: f32,
    softcap: f32,
    cache_len: usize,
    cache: Cache,
    ring: bool,
    win_max: usize,
    start: [usize; MAX_TILE_ROWS],
    pos: [usize; MAX_TILE_ROWS],
}

impl Tile {
    fn new(ctxs: &[AttnContext<'_, '_>], cache: Cache) -> Self {
        let first = &ctxs[0];
        let ring = first.cache_len > 0 && first.cache_len < first.pos + 1;
        let mut start = [0usize; MAX_TILE_ROWS];
        let mut pos = [0usize; MAX_TILE_ROWS];
        let mut win_max = 0usize;
        for (r, ctx) in ctxs.iter().enumerate() {
            assert!(
                ctx.head_dim == first.head_dim
                    && ctx.kv_stride == first.kv_stride
                    && ctx.n_head == first.n_head
                    && ctx.kv_heads == first.kv_heads
                    && ctx.cache_len == first.cache_len
                    && ctx.scale.to_bits() == first.scale.to_bits()
                    && ctx.softcap.to_bits() == first.softcap.to_bits(),
                "tile rows must share one layer's attention geometry"
            );
            assert!(ctx.start <= ctx.pos, "invalid attention window start");
            let row_ring = ctx.cache_len > 0 && ctx.cache_len < ctx.pos + 1;
            assert!(
                row_ring == ring,
                "a tile may not straddle the ring boundary"
            );
            start[r] = ctx.start;
            pos[r] = ctx.pos;
            win_max = win_max.max(ctx.pos - ctx.start + 1);
        }
        Self {
            rows: ctxs.len(),
            head_dim: first.head_dim,
            kv_stride: first.kv_stride,
            n_head: first.n_head,
            kv_heads: first.kv_heads,
            scale: first.scale,
            softcap: first.softcap,
            cache_len: first.cache_len,
            cache,
            ring,
            win_max,
            start,
            pos,
        }
    }

    /// Cache slot of position `t`.
    #[inline]
    fn slot(&self, t: usize) -> usize {
        if self.ring { t % self.cache_len } else { t }
    }

    /// First position the tile visits.
    fn t_first(&self) -> usize {
        self.start[..self.rows].iter().copied().min().unwrap_or(0)
    }

    /// Last position the tile visits.
    fn t_last(&self) -> usize {
        self.pos[..self.rows].iter().copied().max().unwrap_or(0)
    }

    /// Rows that include position `t`, as a contiguous `(first, last)` pair.
    /// `None` when no row of the tile reaches `t`.
    fn rows_at(&self, t: usize) -> Option<(usize, usize)> {
        let mut lo = usize::MAX;
        let mut hi = 0usize;
        for r in 0..self.rows {
            if self.start[r] <= t && t <= self.pos[r] {
                lo = lo.min(r);
                hi = hi.max(r);
            }
        }
        if lo == usize::MAX {
            return None;
        }
        for r in lo..=hi {
            debug_assert!(
                self.start[r] <= t && t <= self.pos[r],
                "rows including a position must be contiguous"
            );
        }
        Some((lo, hi))
    }
}

/// Attend every row of one tile, writing each row's heads into its own
/// `attn_out`.
///
/// `scores` must hold [`tile_scores_len`] floats for the widest head grouping of
/// this layer and `tile_out` [`tile_out_len`] floats. Both are scratch: their
/// contents are overwritten and never read back.
///
/// # Panics
///
/// Panics when a row has an invalid window (`start > pos`), when the tile mixes
/// geometries, when it straddles a ring boundary, or when the scratch is too
/// small. The decode path panics on the first of those too.
pub fn run_attn_prefill(
    ctxs: &mut [AttnContext<'_, '_>],
    scores: &mut [f32],
    tile_out: &mut [f32],
) {
    if ctxs.is_empty() {
        return;
    }
    let n_head = ctxs[0].n_head;
    run_attn_prefill_with_base(ctxs, scores, tile_out, 0, n_head);
}

/// [`run_attn_prefill`] for a caller that owns one slice of the query heads,
/// so several threads can each run their own KV heads over a shared cache.
///
/// `head_base` is the absolute index of head 0 of every row's `ctx.q` and
/// `ctx.attn_out`; `heads` is the number of heads in each row's slice. The
/// KV-head mapping uses the absolute index `(head_base + h) * kv_heads / n_head`,
/// keeping every dot, softmax, and value reduction in the exact same order as
/// [`run_attn_prefill`].
pub fn run_attn_prefill_slice(
    ctxs: &mut [AttnContext<'_, '_>],
    scores: &mut [f32],
    tile_out: &mut [f32],
    head_base: usize,
    heads: usize,
) {
    run_attn_prefill_with_base(ctxs, scores, tile_out, head_base, heads);
}

fn run_attn_prefill_with_base(
    ctxs: &mut [AttnContext<'_, '_>],
    scores: &mut [f32],
    tile_out: &mut [f32],
    head_base: usize,
    heads: usize,
) {
    if ctxs.is_empty() || heads == 0 {
        return;
    }
    assert!(
        ctxs.len() <= MAX_TILE_ROWS,
        "a tile holds at most {MAX_TILE_ROWS} rows"
    );
    let cache = match (ctxs[0].cache_kq8, ctxs[0].cache_k16, ctxs[0].cache_k) {
        (Some(_), _, _) => Cache::Q8,
        (None, Some(_), _) => Cache::F16,
        _ => Cache::F32,
    };
    let tile = Tile::new(ctxs, cache);
    assert!(
        head_base + heads <= tile.n_head,
        "prefill head slice {head_base}..{} out of bounds for {} heads",
        head_base + heads,
        tile.n_head
    );
    let group = (tile.n_head / tile.kv_heads.max(1))
        .min(simd::MAX_GROUP)
        .min(heads);
    let qv_max = tile.rows * group;
    assert!(
        scores.len() >= tile_scores_len(tile.rows, group, tile.win_max),
        "prefill scores buffer too small"
    );
    assert!(
        tile_out.len() >= qv_max * tile.head_dim,
        "prefill output buffer too small"
    );

    let mut h = 0usize;
    while h < heads {
        let kv_head = kv_head_of(head_base + h, tile.kv_heads, tile.n_head);
        let mut end = h + 1;
        while end < heads
            && end - h < simd::MAX_GROUP
            && kv_head_of(head_base + end, tile.kv_heads, tile.n_head) == kv_head
        {
            end += 1;
        }
        run_block(ctxs, &tile, h, end - h, kv_head, scores, tile_out);
        h = end;
    }
}

/// `kvHeadOf` from the decode path: query head `h` reads KV head
/// `h * kv_heads / n_head`.
#[inline]
fn kv_head_of(h: usize, kv_heads: usize, n_head: usize) -> usize {
    h * kv_heads / n_head
}

/// One pass over `heads` consecutive query heads that all share `kv_head`.
fn run_block(
    ctxs: &mut [AttnContext<'_, '_>],
    tile: &Tile,
    h0: usize,
    heads: usize,
    kv_head: usize,
    scores: &mut [f32],
    tile_out: &mut [f32],
) {
    let qv_max = tile.rows * heads;
    let qs: Vec<&[f32]> = (0..qv_max)
        .map(|qv| {
            let (r, i) = (qv / heads, qv % heads);
            let base = (h0 + i) * tile.head_dim;
            &ctxs[r].q[base..base + tile.head_dim]
        })
        .collect();
    let win_max = tile.win_max;
    let head_off = kv_head * tile.head_dim;
    let kv_stride = tile.kv_stride;
    let head_dim = tile.head_dim;

    // Key dots, one cache row per position, shared by the rows that reach it.
    let t_first = tile.t_first();
    let t_last = tile.t_last();
    match tile.cache {
        Cache::F32 => {
            let k = ctxs[0].cache_k.unwrap_or(&[]);
            for t in t_first..=t_last {
                let Some((lo, hi)) = tile.rows_at(t) else {
                    continue;
                };
                let off = tile.slot(t) * kv_stride + head_off;
                let krow = &k[off..off + head_dim];
                for_each_qv_chunk(lo * heads, (hi + 1) * heads, |start, nq| {
                    dispatch_qv!(nq, |NQ| {
                        let sub: &[&[f32]; NQ] = qs[start..start + NQ].try_into().unwrap();
                        let dots = simd::dot_f32_group::<NQ>(sub, krow);
                        write_scores(tile, heads, scores, start, &dots, t);
                    });
                });
            }
        }
        Cache::F16 => {
            let k = ctxs[0].cache_k16.unwrap_or(&[]);
            for t in t_first..=t_last {
                let Some((lo, hi)) = tile.rows_at(t) else {
                    continue;
                };
                let off = tile.slot(t) * kv_stride + head_off;
                let krow = &k[off..off + head_dim];
                for_each_qv_chunk(lo * heads, (hi + 1) * heads, |start, nq| {
                    dispatch_qv!(nq, |NQ| {
                        let sub: &[&[f32]; NQ] = qs[start..start + NQ].try_into().unwrap();
                        let dots = simd::dot_f16_group::<NQ>(sub, krow);
                        write_scores(tile, heads, scores, start, &dots, t);
                    });
                });
            }
        }
        Cache::Q8 => {
            // Eight positions per call, one per lane, exactly as the decode
            // kernel does it: a block of eight positions has one participating
            // row set per position, so rows stay separate here. Each scale block
            // of the row is its own dot, because the scale applies before the
            // sum.
            let k = ctxs[0].cache_kq8.unwrap_or(&[]);
            let k_scales = ctxs[0].cache_kq8s.unwrap_or(&[]);
            let scale_slots = q8_row_scales(kv_stride);
            for r in 0..tile.rows {
                let qv0 = r * heads;
                let sub = &qs[qv0..qv0 + heads];
                let mut t = tile.start[r];
                while t + 8 <= tile.pos[r] + 1 {
                    dispatch_qv!(heads, |NQ| {
                        let sub: &[&[f32]; NQ] = sub[..NQ].try_into().unwrap();
                        let mut acc = [[0.0f32; 8]; NQ];
                        for blk in q8_head_blocks(kv_head, head_dim) {
                            let rows8: [&[i8]; 8] = std::array::from_fn(|j| {
                                let off = tile.slot(t + j) * kv_stride + head_off + blk.lo;
                                &k[off..off + (blk.hi - blk.lo)]
                            });
                            let qsub: [&[f32]; NQ] =
                                std::array::from_fn(|i| &sub[i][blk.lo..blk.hi]);
                            let sums = simd::dot_q8_x8_group::<NQ>(&qsub, &rows8);
                            let mut scale_row = [0.0f32; 8];
                            for (j, slot) in scale_row.iter_mut().enumerate() {
                                *slot = k_scales[tile.slot(t + j) * scale_slots + blk.block];
                            }
                            for (head_acc, lanes) in acc.iter_mut().zip(sums) {
                                for j in 0..8 {
                                    head_acc[j] += lanes[j] * scale_row[j];
                                }
                            }
                        }
                        for (i, lanes) in acc.into_iter().enumerate() {
                            let qv = qv0 + i;
                            for (j, sum) in lanes.into_iter().enumerate() {
                                scores[qv * win_max + (t + j - tile.start[r])] = sum * tile.scale;
                            }
                        }
                    });
                    t += 8;
                }
                while t <= tile.pos[r] {
                    let base = tile.slot(t) * kv_stride + head_off;
                    let cache_pos = tile.slot(t);
                    dispatch_qv!(heads, |NQ| {
                        let sub: &[&[f32]; NQ] = sub[..NQ].try_into().unwrap();
                        for (i, q) in sub.iter().enumerate() {
                            let mut acc = 0.0f32;
                            for blk in q8_head_blocks(kv_head, head_dim) {
                                let row = &k[base + blk.lo..base + blk.hi];
                                let block_scale = k_scales[cache_pos * scale_slots + blk.block];
                                acc += simd::dot_q8(&q[blk.lo..blk.hi], row, block_scale);
                            }
                            scores[(qv0 + i) * win_max + (t - tile.start[r])] = acc * tile.scale;
                        }
                    });
                    t += 1;
                }
            }
        }
    }

    // Softcap, then the caller's softmax once per query vector.
    for qv in 0..qv_max {
        let r = qv / heads;
        let win = tile.pos[r] - tile.start[r] + 1;
        let row = &mut scores[qv * win_max..qv * win_max + win];
        if tile.softcap > 0.0 {
            for slot in row.iter_mut() {
                *slot = fast_tanh(*slot / tile.softcap) * tile.softcap;
            }
        }
        match ctxs[r].ops.as_deref_mut() {
            Some(op) => op.softmax(row),
            None => default_softmax(row),
        }
    }

    // Values: each lane starts at +0.0 and adds its own terms in ascending
    // position order, over exactly the positions inside its window.
    tile_out[..qv_max * head_dim].fill(0.0);
    let mut probs = [0.0f32; QV_PER_CALL];
    for t in t_first..=t_last {
        let Some((lo, hi)) = tile.rows_at(t) else {
            continue;
        };
        let off = tile.slot(t) * kv_stride + head_off;
        for_each_qv_chunk(lo * heads, (hi + 1) * heads, |start, nq| {
            for (i, slot) in probs[..nq].iter_mut().enumerate() {
                let qv = start + i;
                let r = qv / heads;
                *slot = scores[qv * win_max + (t - tile.start[r])];
            }
            dispatch_qv!(nq, |NQ| {
                let out = &mut tile_out[start * head_dim..(start + NQ) * head_dim];
                let rows = &probs[..NQ];
                match tile.cache {
                    Cache::F32 => {
                        let v = ctxs[0].cache_v.unwrap_or(&[]);
                        let vrow = &v[off..off + head_dim];
                        let s: &[f32; NQ] = rows.try_into().unwrap();
                        simd::accumulate_scaled_f32_group::<NQ>(out, head_dim, s, vrow);
                    }
                    Cache::F16 => {
                        let v = ctxs[0].cache_v16.unwrap_or(&[]);
                        let vrow = &v[off..off + head_dim];
                        let s: &[f32; NQ] = rows.try_into().unwrap();
                        simd::accumulate_scaled_f16_group::<NQ>(out, head_dim, s, vrow);
                    }
                    Cache::Q8 => {
                        let v = ctxs[0].cache_vq8.unwrap_or(&[]);
                        let v_scales = ctxs[0].cache_vq8s.unwrap_or(&[]);
                        let scale_base = tile.slot(t) * q8_row_scales(kv_stride);
                        let s: &[f32; NQ] = rows.try_into().unwrap();
                        // One call per block per query vector: the block scale
                        // applies before the sum, and each output lane belongs
                        // to exactly one block, so its position order holds.
                        for blk in q8_head_blocks(kv_head, head_dim) {
                            let block_scale = v_scales[scale_base + blk.block];
                            let vrow = &v[off + blk.lo..off + blk.hi];
                            for (i, head_out) in out.chunks_exact_mut(head_dim).enumerate() {
                                simd::accumulate_scaled_q8(
                                    &mut head_out[blk.lo..blk.hi],
                                    s[i],
                                    block_scale,
                                    vrow,
                                );
                            }
                        }
                    }
                }
            });
        });
    }

    for qv in 0..qv_max {
        let (r, i) = (qv / heads, qv % heads);
        let dst = (h0 + i) * head_dim;
        ctxs[r].attn_out[dst..dst + head_dim]
            .copy_from_slice(&tile_out[qv * head_dim..(qv + 1) * head_dim]);
    }
}

/// Write one interval's raw dots into their score rows, scaled by the layer's
/// `AttnScale`. `q8` keys fold their per-position scale in before this call,
/// exactly as the decode path does.
#[inline]
fn write_scores(
    tile: &Tile,
    heads: usize,
    scores: &mut [f32],
    start: usize,
    dots: &[f32],
    t: usize,
) {
    for (i, &dot) in dots.iter().enumerate() {
        let qv = start + i;
        let r = qv / heads;
        scores[qv * tile.win_max + (t - tile.start[r])] = dot * tile.scale;
    }
}

/// Walk `[from, to)` in chunks of at most [`QV_PER_CALL`], handing each chunk's
/// start offset and length to `f`.
#[inline]
fn for_each_qv_chunk(mut from: usize, to: usize, mut f: impl FnMut(usize, usize)) {
    while from < to {
        let nq = (to - from).min(QV_PER_CALL);
        f(from, nq);
        from += nq;
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::attn::run_attn_heads;

    /// Deterministic pseudo-random values in `[-1, 1)`, so a failure is
    /// reproducible and the cache stays inside f16's exact range.
    fn fill(seed: &mut u64) -> f32 {
        *seed = seed
            .wrapping_mul(6364136223846793005)
            .wrapping_add(1442695040888963407);
        ((*seed >> 33) as f32 / (1u64 << 31) as f32) - 1.0
    }

    fn f32_to_f16_bits(x: f32) -> u16 {
        // Round to nearest even through the f16 conversion the caches use.
        let bits = x.to_bits();
        let sign = ((bits >> 16) & 0x8000) as u16;
        let exp = ((bits >> 23) & 0xff) as i32;
        let mant = bits & 0x7f_ffff;
        let e = exp - 127 + 15;
        if e <= 0 {
            return sign;
        }
        if e >= 0x1f {
            return sign | 0x7c00;
        }
        let half = (e as u16) << 10 | (mant >> 13) as u16;
        sign | half
    }

    struct Case {
        n_head: usize,
        kv_heads: usize,
        head_dim: usize,
        window: usize,
        softcap: f32,
        rows: usize,
        start_pos: usize,
        cache_len: usize,
    }

    /// Run the same tile through the per-row decode kernel and the tiled
    /// kernel, and require identical bits.
    fn check(case: &Case, cache: Cache, negative_zeros: bool) {
        let kv_stride = case.kv_heads * case.head_dim;
        let q_dim = case.n_head * case.head_dim;
        let total = (case.start_pos + case.rows).max(case.cache_len);
        let mut seed = 0x5eed_1234_u64;
        let q: Vec<f32> = (0..case.rows * q_dim).map(|_| fill(&mut seed)).collect();
        let kf: Vec<f32> = (0..total * kv_stride).map(|_| fill(&mut seed)).collect();
        let vf: Vec<f32> = (0..total * kv_stride)
            .map(|_| {
                if negative_zeros {
                    -0.0
                } else {
                    fill(&mut seed)
                }
            })
            .collect();
        let k16: Vec<u16> = kf.iter().map(|&x| f32_to_f16_bits(x)).collect();
        let v16: Vec<u16> = vf.iter().map(|&x| f32_to_f16_bits(x)).collect();
        let k8: Vec<i8> = kf.iter().map(|&x| (x * 100.0) as i8).collect();
        let v8: Vec<i8> = vf.iter().map(|&x| (x * 100.0) as i8).collect();
        // One scale per block of the row, as the q8 caches store them.
        let blocks = q8_row_scales(kv_stride);
        let scale_of = |t: usize, b: usize| 0.01 + 0.001 * ((t + b) % 7) as f32;
        let k8s: Vec<f32> = (0..total * blocks)
            .map(|i| scale_of(i / blocks, i % blocks))
            .collect();
        let v8s: Vec<f32> = (0..total * blocks)
            .map(|i| scale_of(i / blocks, i % blocks))
            .collect();
        let scale = 1.0 / (case.head_dim as f32).sqrt();

        // Per-row reference through the decode kernel.
        let mut want = vec![0.0f32; case.rows * q_dim];
        let mut row_scores = vec![0.0f32; case.n_head * (case.start_pos + case.rows + 1)];
        for r in 0..case.rows {
            let pos = case.start_pos + r;
            let start = if case.window > 0 {
                pos.saturating_sub(case.window - 1)
            } else {
                0
            };
            let mut ctx = AttnContext {
                q: &q[r * q_dim..(r + 1) * q_dim],
                cache_k: (cache == Cache::F32).then_some(&kf[..]),
                cache_v: (cache == Cache::F32).then_some(&vf[..]),
                cache_k16: (cache == Cache::F16).then_some(&k16[..]),
                cache_v16: (cache == Cache::F16).then_some(&v16[..]),
                cache_kq8: (cache == Cache::Q8).then_some(&k8[..]),
                cache_vq8: (cache == Cache::Q8).then_some(&v8[..]),
                cache_kq8s: (cache == Cache::Q8).then_some(&k8s[..]),
                cache_vq8s: (cache == Cache::Q8).then_some(&v8s[..]),
                attn_out: &mut want[r * q_dim..(r + 1) * q_dim],
                ops: None,
                pos,
                start,
                kv_stride,
                head_dim: case.head_dim,
                n_head: case.n_head,
                kv_heads: case.kv_heads,
                scale,
                softcap: case.softcap,
                cache_len: case.cache_len,
            };
            run_attn_heads(&mut ctx, &mut row_scores, 0, case.n_head);
        }

        // Tiled kernel over the same rows.
        let mut got = vec![0.0f32; case.rows * q_dim];
        let mut ctxs: Vec<AttnContext<'_, '_>> = Vec::with_capacity(case.rows);
        for (r, out_row) in got.chunks_mut(q_dim).enumerate() {
            let pos = case.start_pos + r;
            let start = if case.window > 0 {
                pos.saturating_sub(case.window - 1)
            } else {
                0
            };
            ctxs.push(AttnContext {
                q: &q[r * q_dim..(r + 1) * q_dim],
                cache_k: (cache == Cache::F32).then_some(&kf[..]),
                cache_v: (cache == Cache::F32).then_some(&vf[..]),
                cache_k16: (cache == Cache::F16).then_some(&k16[..]),
                cache_v16: (cache == Cache::F16).then_some(&v16[..]),
                cache_kq8: (cache == Cache::Q8).then_some(&k8[..]),
                cache_vq8: (cache == Cache::Q8).then_some(&v8[..]),
                cache_kq8s: (cache == Cache::Q8).then_some(&k8s[..]),
                cache_vq8s: (cache == Cache::Q8).then_some(&v8s[..]),
                attn_out: out_row,
                ops: None,
                pos,
                start,
                kv_stride,
                head_dim: case.head_dim,
                n_head: case.n_head,
                kv_heads: case.kv_heads,
                scale,
                softcap: case.softcap,
                cache_len: case.cache_len,
            });
        }
        let group = (case.n_head / case.kv_heads).min(simd::MAX_GROUP);
        let widest = case.start_pos + case.rows;
        let win_max = if case.window > 0 {
            case.window.min(widest)
        } else {
            widest
        };
        let mut scores = vec![0.0f32; tile_scores_len(case.rows, group, win_max)];
        let mut tile_out = vec![0.0f32; tile_out_len(case.head_dim)];
        run_attn_prefill(&mut ctxs, &mut scores, &mut tile_out);

        for (i, (a, b)) in got.iter().zip(want.iter()).enumerate() {
            assert_eq!(
                a.to_bits(),
                b.to_bits(),
                "row {} head {} lane {}: tiled {b:?} != per-row {a:?}",
                i / q_dim,
                (i % q_dim) / case.head_dim,
                i % case.head_dim
            );
        }

        // Sliced tiled kernel split across whole KV heads must also match bit-for-bit.
        if case.kv_heads > 1 && case.n_head.is_multiple_of(case.kv_heads) {
            let per_unit = case.n_head / case.kv_heads;
            let mut sliced = vec![0.0f32; case.rows * q_dim];
            for kv in 0..case.kv_heads {
                let head_base = kv * per_unit;
                let base_off = head_base * case.head_dim;
                let span = per_unit * case.head_dim;
                let mut slice_ctxs: Vec<AttnContext<'_, '_>> = Vec::with_capacity(case.rows);
                for (r, out_row) in sliced.chunks_mut(q_dim).enumerate() {
                    let pos = case.start_pos + r;
                    let start = if case.window > 0 {
                        pos.saturating_sub(case.window - 1)
                    } else {
                        0
                    };
                    slice_ctxs.push(AttnContext {
                        q: &q[r * q_dim + base_off..r * q_dim + base_off + span],
                        cache_k: (cache == Cache::F32).then_some(&kf[..]),
                        cache_v: (cache == Cache::F32).then_some(&vf[..]),
                        cache_k16: (cache == Cache::F16).then_some(&k16[..]),
                        cache_v16: (cache == Cache::F16).then_some(&v16[..]),
                        cache_kq8: (cache == Cache::Q8).then_some(&k8[..]),
                        cache_vq8: (cache == Cache::Q8).then_some(&v8[..]),
                        cache_kq8s: (cache == Cache::Q8).then_some(&k8s[..]),
                        cache_vq8s: (cache == Cache::Q8).then_some(&v8s[..]),
                        attn_out: &mut out_row[base_off..base_off + span],
                        ops: None,
                        pos,
                        start,
                        kv_stride,
                        head_dim: case.head_dim,
                        n_head: case.n_head,
                        kv_heads: case.kv_heads,
                        scale,
                        softcap: case.softcap,
                        cache_len: case.cache_len,
                    });
                }
                run_attn_prefill_slice(
                    &mut slice_ctxs,
                    &mut scores,
                    &mut tile_out,
                    head_base,
                    per_unit,
                );
            }
            for (i, (a, b)) in sliced.iter().zip(want.iter()).enumerate() {
                assert_eq!(
                    a.to_bits(),
                    b.to_bits(),
                    "row {} head {} lane {}: sliced {a:?} != per-row {b:?}",
                    i / q_dim,
                    (i % q_dim) / case.head_dim,
                    i % case.head_dim
                );
            }
        }
    }

    #[test]
    fn tiled_matches_per_row_f32() {
        let case = Case {
            n_head: 8,
            kv_heads: 2,
            head_dim: 8,
            window: 0,
            softcap: 0.0,
            rows: 4,
            start_pos: 5,
            cache_len: 16,
        };
        check(&case, Cache::F32, false);
    }

    #[test]
    fn tiled_matches_per_row_f16() {
        let case = Case {
            n_head: 8,
            kv_heads: 2,
            head_dim: 16,
            window: 0,
            softcap: 0.0,
            rows: 4,
            start_pos: 6,
            cache_len: 16,
        };
        check(&case, Cache::F16, false);
    }

    #[test]
    fn tiled_matches_per_row_q8() {
        // head_dim 64 over two KV heads spans four scale blocks, so the tiled
        // and per-row readers have to agree about block boundaries too.
        let case = Case {
            n_head: 8,
            kv_heads: 2,
            head_dim: 64,
            window: 0,
            softcap: 0.0,
            rows: 3,
            start_pos: 9,
            cache_len: 16,
        };
        check(&case, Cache::Q8, false);
    }

    #[test]
    fn tiled_matches_per_row_sliding_window() {
        let case = Case {
            n_head: 4,
            kv_heads: 1,
            head_dim: 8,
            window: 3,
            softcap: 0.0,
            rows: 4,
            start_pos: 6,
            cache_len: 16,
        };
        for cache in [Cache::F32, Cache::F16, Cache::Q8] {
            check(&case, cache, false);
        }
    }

    #[test]
    fn tiled_matches_per_row_with_softcap() {
        let case = Case {
            n_head: 8,
            kv_heads: 4,
            head_dim: 8,
            window: 0,
            softcap: 30.0,
            rows: 4,
            start_pos: 4,
            cache_len: 12,
        };
        for cache in [Cache::F32, Cache::F16, Cache::Q8] {
            check(&case, cache, false);
        }
    }

    #[test]
    fn tiled_matches_per_row_ring() {
        // cache_len smaller than pos+1, so every row wraps its slots.
        let case = Case {
            n_head: 8,
            kv_heads: 2,
            head_dim: 8,
            window: 5,
            softcap: 0.0,
            rows: 4,
            start_pos: 20,
            cache_len: 16,
        };
        for cache in [Cache::F32, Cache::F16, Cache::Q8] {
            check(&case, cache, false);
        }
    }

    #[test]
    fn tiled_matches_per_row_negative_zero_values() {
        // A windowed tile where a later row's window opens after the tile's
        // first position. Negative-zero V values would show any `p * v` added
        // outside a window.
        let case = Case {
            n_head: 4,
            kv_heads: 2,
            head_dim: 8,
            window: 2,
            softcap: 0.0,
            rows: 4,
            start_pos: 5,
            cache_len: 16,
        };
        for cache in [Cache::F32, Cache::F16, Cache::Q8] {
            check(&case, cache, true);
        }
    }

    #[test]
    fn tile_rejects_mixed_geometry() {
        let q = [0.0f32; 16];
        let k = [0.0f32; 32];
        let v = [0.0f32; 32];
        let mut out = [0.0f32; 16];
        let (a, b) = out.split_at_mut(8);
        let mut ctxs = [
            AttnContext {
                q: &q[..8],
                cache_k: Some(&k),
                cache_v: Some(&v),
                cache_k16: None,
                cache_v16: None,
                cache_kq8: None,
                cache_vq8: None,
                cache_kq8s: None,
                cache_vq8s: None,
                attn_out: a,
                ops: None,
                pos: 1,
                start: 0,
                kv_stride: 8,
                head_dim: 8,
                n_head: 1,
                kv_heads: 1,
                scale: 1.0,
                softcap: 0.0,
                cache_len: 4,
            },
            AttnContext {
                q: &q[..8],
                cache_k: Some(&k),
                cache_v: Some(&v),
                cache_k16: None,
                cache_v16: None,
                cache_kq8: None,
                cache_vq8: None,
                cache_kq8s: None,
                cache_vq8s: None,
                attn_out: b,
                ops: None,
                pos: 2,
                start: 0,
                kv_stride: 8,
                head_dim: 4,
                n_head: 1,
                kv_heads: 1,
                scale: 1.0,
                softcap: 0.0,
                cache_len: 4,
            },
        ];
        let mut scores = vec![0.0f32; 64];
        let mut tile_out = vec![0.0f32; 64];
        let result = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
            run_attn_prefill(&mut ctxs, &mut scores, &mut tile_out);
        }));
        assert!(result.is_err());
    }

    #[test]
    fn tile_rejects_ring_straddle() {
        // cache_len 4: pos 2 does not wrap, pos 4 does.
        let q = [0.0f32; 16];
        let k = [0.0f32; 32];
        let v = [0.0f32; 32];
        let mut out = [0.0f32; 16];
        fn mk<'a>(
            q: &'a [f32],
            k: &'a [f32],
            v: &'a [f32],
            attn_out: &'a mut [f32],
            pos: usize,
        ) -> AttnContext<'a, 'static> {
            AttnContext {
                q,
                cache_k: Some(k),
                cache_v: Some(v),
                cache_k16: None,
                cache_v16: None,
                cache_kq8: None,
                cache_vq8: None,
                cache_kq8s: None,
                cache_vq8s: None,
                attn_out,
                ops: None,
                pos,
                start: 0,
                kv_stride: 8,
                head_dim: 8,
                n_head: 1,
                kv_heads: 1,
                scale: 1.0,
                softcap: 0.0,
                cache_len: 4,
            }
        }
        let (a, b) = out.split_at_mut(8);
        let mut ctxs = [mk(&q[..8], &k, &v, a, 2), mk(&q[..8], &k, &v, b, 4)];
        let mut scores = vec![0.0f32; 64];
        let mut tile_out = vec![0.0f32; 64];
        let result = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
            run_attn_prefill(&mut ctxs, &mut scores, &mut tile_out);
        }));
        assert!(result.is_err());
    }
}
