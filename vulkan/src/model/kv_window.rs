//! Capacity and rewind rules for a store-before-attention KV ring.

pub(crate) const PREFILL_CHUNK: usize = 512;
pub(crate) const MAX_VERIFY_BLOCK: usize = 32;
const _: () = assert!(MAX_VERIFY_BLOCK <= PREFILL_CHUNK);

pub(crate) fn ring_len(window: usize, store_full: bool, context: usize) -> usize {
    if window == 0 || store_full {
        return context;
    }
    // All new rows land before the first query reads its window. Its own
    // row is in the chunk, so only window - 1 earlier rows must survive.
    (window - 1).saturating_add(PREFILL_CHUNK).min(context)
}

pub(crate) fn can_rewind(window: usize, capacity: usize, high_water: usize, pos: usize) -> bool {
    let oldest = high_water.saturating_sub(capacity);
    window == 1 || oldest == 0 || (window > 0 && pos.saturating_sub(window - 1) >= oldest)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn whole_chunks_preserve_every_causal_window_across_wraps() {
        for window in [1, 8, PREFILL_CHUNK, PREFILL_CHUNK + 7] {
            let context = 4 * PREFILL_CHUNK;
            let capacity = ring_len(window, false, context);
            let mut slots = vec![usize::MAX; capacity];
            for start in (0..context).step_by(PREFILL_CHUNK) {
                let end = start + PREFILL_CHUNK;
                for p in start..end {
                    slots[p % capacity] = p;
                }
                for p in (start + 1).saturating_sub(window)..end {
                    assert_eq!(slots[p % capacity], p, "window={window}, start={start}");
                }
                assert!(can_rewind(window, capacity, end, start));
                if window > 1 && end > capacity {
                    assert!(!can_rewind(window, capacity, end, start - 1));
                }
            }
        }
    }

    #[test]
    fn full_storage_and_short_context_keep_the_entire_prefix() {
        let context = 3 * PREFILL_CHUNK;
        for (window, full) in [(0, false), (8, true), (context, false), (usize::MAX, false)] {
            let capacity = ring_len(window, full, context);
            assert_eq!(capacity, context);
            assert!(can_rewind(window, capacity, context, 1));
        }
    }
}
