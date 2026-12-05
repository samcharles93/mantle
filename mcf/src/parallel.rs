//! Contiguous splits for the quantized payload encoders.
//!
//! Every encoder writes disjoint output regions per row, so splitting the row
//! range cannot change an output byte. The split mirrors Go's `parallelRows`:
//! one contiguous chunk per worker, `ceil(items / workers)` items per chunk,
//! and a single inline chunk when the pool has one worker.
//!
//! The worker count comes from rayon's global pool. `RAYON_NUM_THREADS`
//! therefore fixes it, and nothing here builds a separate pool or caps it.

/// Items per contiguous chunk for `items` independent items.
///
/// Returns at least one so a caller can size chunked slices without a
/// zero-length special case.
pub(crate) fn chunk_len(items: usize) -> usize {
    let workers = rayon::current_num_threads().max(1).min(items.max(1));
    items.div_ceil(workers).max(1)
}
