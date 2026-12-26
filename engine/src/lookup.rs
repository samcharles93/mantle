//! Prompt- and workspace-lookup drafting: propose a continuation by copying
//! what followed an earlier occurrence of the context's last few tokens,
//! either from the live prompt buffer or from a pre-tokenized workspace index.
//!
//! Needs no weights. It pays off where output repeats its context (code
//! edits, quoted tool output, retrieved text) or emits verbatim paths and
//! symbols grounded in the workspace. On fresh prose most proposals are wrong,
//! and a wrong one costs more than a plain step, so [`LookupDrafter`] adapts
//! prompt and workspace windows independently: shortening drafts and raising
//! the minimum match length on misses, and relaxing again on full hits.

use std::sync::Arc;

const DEFAULT_MAX_TOKENS: usize = 2 * 1024 * 1024;
const INDEX_MIN_NGRAM: usize = 2;
const INDEX_MAX_NGRAM: usize = 6;

/// Sentinel separating documents inside a [`LookupIndex`] token arena.
/// Never equals any valid vocabulary id (`>= 0`), so n-grams never span two
/// files and drafted continuations stop at document boundaries.
const DOC_BOUNDARY: i32 = i32::MIN;

/// Empty-slot marker in compact open-addressed `u32` offset tables.
const EMPTY_SLOT: u32 = u32::MAX;

/// Deterministic, fast 64-bit hash over a slice of token ids (SplitMix64 mixing).
#[inline]
fn hash_ngram(slice: &[i32]) -> u64 {
    let mut h: u64 = 0x9e37_79b9_7f4a_7c15 ^ (slice.len() as u64);
    for &tok in slice {
        let mut x = (tok as u32 as u64).wrapping_add(0x9e37_79b9_7f4a_7c15);
        x = (x ^ (x >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
        x = (x ^ (x >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
        h = h.rotate_left(13) ^ (x ^ (x >> 31));
    }
    h ^= h >> 33;
    h = h.wrapping_mul(0xff51_afd7_ed55_8ccd);
    h ^= h >> 33;
    h
}

/// Compact open-addressed table storing `u32` starting offsets into a token
/// slice (`EMPTY_SLOT` = empty). Overwriting on key match preserves recency
/// (most recent occurrence wins).
#[derive(Clone, Debug)]
struct OffsetTable {
    slots: Vec<u32>,
    mask: usize,
    entries: usize,
    n: usize,
}

impl OffsetTable {
    fn new(n: usize, initial_cap: usize) -> Self {
        let cap = initial_cap.max(16).next_power_of_two();
        Self {
            slots: vec![EMPTY_SLOT; cap],
            mask: cap - 1,
            entries: 0,
            n,
        }
    }

    fn clear(&mut self) {
        self.slots.fill(EMPTY_SLOT);
        self.entries = 0;
    }

    #[inline]
    fn memory_bytes(&self) -> usize {
        self.slots.capacity() * std::mem::size_of::<u32>()
    }

    fn grow(&mut self, tokens: &[i32]) {
        let new_cap = (self.slots.len() * 2).max(16);
        let new_mask = new_cap - 1;
        let mut new_slots = vec![EMPTY_SLOT; new_cap];
        let n = self.n;
        for &pos in &self.slots {
            if pos == EMPTY_SLOT {
                continue;
            }
            let p = pos as usize;
            let mut idx = (hash_ngram(&tokens[p..p + n]) as usize) & new_mask;
            while new_slots[idx] != EMPTY_SLOT {
                idx = (idx + 1) & new_mask;
            }
            new_slots[idx] = pos;
        }
        self.slots = new_slots;
        self.mask = new_mask;
    }

    #[inline]
    fn insert(&mut self, tokens: &[i32], pos: u32) {
        // Keep load factor <= 0.60 so probes stay within 1-2 cache lines.
        if (self.entries + 1) * 10 > self.slots.len() * 6 {
            self.grow(tokens);
        }
        let n = self.n;
        let p = pos as usize;
        let key = &tokens[p..p + n];
        let mut idx = (hash_ngram(key) as usize) & self.mask;
        loop {
            let slot = self.slots[idx];
            if slot == EMPTY_SLOT {
                self.slots[idx] = pos;
                self.entries += 1;
                return;
            }
            let s = slot as usize;
            if &tokens[s..s + n] == key {
                // Same n-gram: overwrite with newer position.
                self.slots[idx] = pos;
                return;
            }
            idx = (idx + 1) & self.mask;
        }
    }

    #[inline]
    fn lookup(&self, tokens: &[i32], key: &[i32]) -> Option<usize> {
        if self.entries == 0 || key.len() != self.n {
            return None;
        }
        let n = self.n;
        let mut idx = (hash_ngram(key) as usize) & self.mask;
        loop {
            let slot = self.slots[idx];
            if slot == EMPTY_SLOT {
                return None;
            }
            let s = slot as usize;
            if &tokens[s..s + n] == key {
                return Some(s);
            }
            idx = (idx + 1) & self.mask;
        }
    }
}

/// A bounded, pre-tokenized corpus of documents with compact O(1) multi-gram
/// suffix tables (`n = 2..=6`).
///
/// Documents are stored in a flat `Vec<i32>` separated by `DOC_BOUNDARY` so
/// matches never span across files and continuations stop at document ends.
/// Later documents overwrite earlier entries for identical n-grams.
#[derive(Clone, Debug)]
pub struct LookupIndex {
    max_tokens: usize,
    tokens_len: usize,
    doc_count: usize,
    tokens: Vec<i32>,
    tables: Vec<OffsetTable>,
}

impl Default for LookupIndex {
    fn default() -> Self {
        Self::new()
    }
}

/// Magic and version for persistent [`LookupIndex`] binary snapshots.
const LOOKUP_MAGIC: &[u8; 4] = b"MLKX";
const LOOKUP_VERSION: u32 = 1;
const LOOKUP_HEADER_BYTES: usize = 40;

impl LookupIndex {
    /// An empty index holding up to 2M tokens.
    pub fn new() -> Self {
        Self::with_max_tokens(DEFAULT_MAX_TOKENS)
    }

    /// An empty index that refuses tokens once it holds `max_tokens`.
    pub fn with_max_tokens(max_tokens: usize) -> Self {
        let tables = (INDEX_MIN_NGRAM..=INDEX_MAX_NGRAM)
            .map(|n| OffsetTable::new(n, 16))
            .collect();
        Self {
            max_tokens,
            tokens_len: 0,
            doc_count: 0,
            tokens: Vec::new(),
            tables,
        }
    }

    /// Add one document, returning how many of its tokens fit.
    pub fn add_tokens(&mut self, tokens: &[i32]) -> usize {
        let take = tokens
            .len()
            .min(self.max_tokens.saturating_sub(self.tokens_len));
        if take == 0 {
            return 0;
        }
        let start = self.tokens.len();
        self.tokens.extend_from_slice(&tokens[..take]);
        let end = self.tokens.len();
        self.tokens.push(DOC_BOUNDARY);

        for table in &mut self.tables {
            let n = table.n;
            // Need at least one continuation token after the n-gram inside the same doc.
            if end - start <= n {
                continue;
            }
            for pos in start..(end - n) {
                if pos < u32::MAX as usize {
                    table.insert(&self.tokens, pos as u32);
                }
            }
        }
        self.tokens_len += take;
        self.doc_count += 1;
        take
    }

    pub fn tokens_len(&self) -> usize {
        self.tokens_len
    }

    pub fn doc_count(&self) -> usize {
        self.doc_count
    }

    pub fn is_empty(&self) -> bool {
        self.tokens_len == 0
    }

    /// Exact heap bytes occupied by the token arena and offset tables.
    pub fn memory_bytes(&self) -> usize {
        let arena = self.tokens.capacity() * std::mem::size_of::<i32>();
        let tables: usize = self.tables.iter().map(OffsetTable::memory_bytes).sum();
        arena + tables
    }

    /// Encode this index into a deterministic little-endian byte snapshot.
    ///
    /// Only the token arena and metadata are written; [`Self::from_bytes`]
    /// rebuilds the in-memory offset tables on load.
    pub fn to_bytes(&self) -> Vec<u8> {
        let mut out = Vec::with_capacity(LOOKUP_HEADER_BYTES + self.tokens.len() * 4);
        out.extend_from_slice(LOOKUP_MAGIC);
        out.extend_from_slice(&LOOKUP_VERSION.to_le_bytes());
        out.extend_from_slice(&(self.max_tokens as u64).to_le_bytes());
        out.extend_from_slice(&(self.tokens_len as u64).to_le_bytes());
        out.extend_from_slice(&(self.doc_count as u64).to_le_bytes());
        out.extend_from_slice(&(self.tokens.len() as u64).to_le_bytes());
        for &tok in &self.tokens {
            out.extend_from_slice(&tok.to_le_bytes());
        }
        out
    }

    /// Decode a snapshot written by [`Self::to_bytes`] and rebuild its offset
    /// tables. Bounds-checked and overflow-safe against corrupt inputs.
    pub fn from_bytes(bytes: &[u8]) -> Result<Self, String> {
        if bytes.len() < LOOKUP_HEADER_BYTES {
            return Err("lookup snapshot truncated".to_string());
        }
        if &bytes[0..4] != LOOKUP_MAGIC {
            return Err("lookup snapshot bad magic".to_string());
        }
        let version = u32::from_le_bytes(bytes[4..8].try_into().unwrap());
        if version != LOOKUP_VERSION {
            return Err(format!("lookup snapshot unsupported version {version}"));
        }
        let read_u64 =
            |off: usize| -> u64 { u64::from_le_bytes(bytes[off..off + 8].try_into().unwrap()) };
        let max_tokens = usize::try_from(read_u64(8))
            .map_err(|_| "lookup snapshot max_tokens overflow".to_string())?;
        let tokens_len = usize::try_from(read_u64(16))
            .map_err(|_| "lookup snapshot tokens_len overflow".to_string())?;
        let doc_count = usize::try_from(read_u64(24))
            .map_err(|_| "lookup snapshot doc_count overflow".to_string())?;
        let arena_len = usize::try_from(read_u64(32))
            .map_err(|_| "lookup snapshot arena_len overflow".to_string())?;
        if tokens_len > max_tokens {
            return Err("lookup snapshot tokens_len exceeds max_tokens".to_string());
        }
        let want_bytes = arena_len
            .checked_mul(4)
            .and_then(|n| n.checked_add(LOOKUP_HEADER_BYTES))
            .ok_or_else(|| "lookup snapshot byte length overflow".to_string())?;
        if bytes.len() != want_bytes {
            return Err(format!(
                "lookup snapshot length mismatch: got {}, want {want_bytes}",
                bytes.len()
            ));
        }

        let mut index = Self::with_max_tokens(max_tokens);
        let mut cur_doc = Vec::new();
        for chunk in bytes[LOOKUP_HEADER_BYTES..].chunks_exact(4) {
            let tok = i32::from_le_bytes(chunk.try_into().unwrap());
            if tok == DOC_BOUNDARY {
                if !cur_doc.is_empty() {
                    index.add_tokens(&cur_doc);
                    cur_doc.clear();
                }
            } else if tok < 0 {
                return Err(format!("lookup snapshot invalid negative token {tok}"));
            } else {
                cur_doc.push(tok);
            }
        }
        if !cur_doc.is_empty() {
            index.add_tokens(&cur_doc);
        }
        if index.tokens_len != tokens_len || index.doc_count != doc_count {
            return Err("lookup snapshot header counts disagree with payload".to_string());
        }
        Ok(index)
    }

    fn match_ngram(&self, suffix: &[i32], max_len: usize, out: &mut Vec<i32>) -> bool {
        let n = suffix.len();
        if max_len == 0 || !(INDEX_MIN_NGRAM..=INDEX_MAX_NGRAM).contains(&n) {
            return false;
        }
        let table = &self.tables[n - INDEX_MIN_NGRAM];
        let Some(pos) = table.lookup(&self.tokens, suffix) else {
            return false;
        };
        let start = pos + n;
        let end = (start + max_len).min(self.tokens.len());
        out.clear();
        for &tok in &self.tokens[start..end] {
            if tok == DOC_BOUNDARY {
                break;
            }
            out.push(tok);
        }
        !out.is_empty()
    }
}

/// Lookup settings. `max_draft` is the longest proposal; the n-gram bounds
/// set how much of the context's tail must match before copying.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct PromptLookup {
    pub min_ngram: usize,
    pub max_ngram: usize,
    pub max_draft: usize,
}

impl PromptLookup {
    /// Lookup with the default n-gram bounds (2..=6 tokens) and up to
    /// `max_draft` proposed tokens per round.
    pub fn new(max_draft: usize) -> Self {
        Self {
            min_ngram: 2,
            max_ngram: 6,
            max_draft,
        }
    }
}

/// Adaptive draft length and n-gram floor state for one drafting source.
#[derive(Clone, Copy, Debug)]
struct AdaptiveWindow {
    lookup: PromptLookup,
    len: usize,
    floor: usize,
    min_len: usize,
}

impl AdaptiveWindow {
    fn new(lookup: PromptLookup) -> Self {
        Self {
            lookup,
            len: lookup.max_draft,
            floor: lookup.min_ngram,
            min_len: 1,
        }
    }

    #[inline]
    fn enabled(&self) -> bool {
        self.lookup.max_draft > 0
            && self.lookup.min_ngram > 0
            && self.lookup.max_ngram >= self.lookup.min_ngram
    }

    fn set_min_len(&mut self, min_len: usize) {
        self.min_len = min_len.max(1).min(self.lookup.max_draft);
        self.len = self.len.max(self.min_len);
    }

    fn record(&mut self, drafted: usize, accepted: usize) {
        if drafted == 0 || !self.enabled() {
            return;
        }
        if accepted == 0 {
            self.len = (self.len / 2).max(self.min_len);
            self.floor = (self.floor + 1).min(self.lookup.max_ngram);
        } else if accepted == drafted {
            self.len = (self.len * 2).min(self.lookup.max_draft);
            self.floor = self.lookup.min_ngram;
        }
    }
}

/// Copy `len` tokens starting at `from` in `ctx`, continuing into `out` when
/// `from + j` reaches `ctx.len()` so periodic spans propose full-length drafts.
fn copy_periodic(ctx: &[i32], from: usize, len: usize, out: &mut Vec<i32>) {
    out.reserve(len);
    for j in 0..len {
        let at = from + j;
        let tok = if at < ctx.len() {
            ctx[at]
        } else {
            out[at - ctx.len()]
        };
        out.push(tok);
    }
}

/// Incremental O(1)-amortized suffix table over the live prompt context `ctx`.
///
/// Tracks `synced_len` so each new token appended to `ctx` inserts at most one
/// starting position per n-gram length, always leaving the current suffix
/// `ctx[ctx.len() - n..]` unindexed so lookups strictly match earlier positions
/// with recency semantics.
#[derive(Clone, Debug)]
struct PromptIndex {
    min_ngram: usize,
    max_ngram: usize,
    tables: Vec<OffsetTable>,
    synced_len: usize,
    first_tok: i32,
    last_tok: i32,
}

impl PromptIndex {
    fn new(min_ngram: usize, max_ngram: usize) -> Self {
        let min_n = min_ngram.max(1);
        let max_n = max_ngram.max(min_n);
        let tables = (min_n..=max_n).map(|n| OffsetTable::new(n, 256)).collect();
        Self {
            min_ngram: min_n,
            max_ngram: max_n,
            tables,
            synced_len: 0,
            first_tok: DOC_BOUNDARY,
            last_tok: DOC_BOUNDARY,
        }
    }

    fn reset(&mut self) {
        for table in &mut self.tables {
            table.clear();
        }
        self.synced_len = 0;
        self.first_tok = DOC_BOUNDARY;
        self.last_tok = DOC_BOUNDARY;
    }

    fn sync(&mut self, ctx: &[i32]) {
        if ctx.is_empty() {
            if self.synced_len > 0 {
                self.reset();
            }
            return;
        }
        let diverged = self.synced_len > ctx.len()
            || (self.synced_len > 0
                && (ctx[0] != self.first_tok || ctx[self.synced_len - 1] != self.last_tok));
        if diverged {
            self.reset();
        }
        if ctx.len() == self.synced_len {
            return;
        }
        let prev_len = self.synced_len;
        let new_len = ctx.len();
        for table in &mut self.tables {
            let n = table.n;
            // Valid match positions for length `n` are `0..new_len.saturating_sub(n)`.
            let old_end = prev_len.saturating_sub(n);
            let new_end = new_len.saturating_sub(n);
            for pos in old_end..new_end {
                if pos < u32::MAX as usize {
                    table.insert(ctx, pos as u32);
                }
            }
        }
        self.synced_len = new_len;
        self.first_tok = ctx[0];
        self.last_tok = ctx[new_len - 1];
    }

    fn match_ngram(&self, ctx: &[i32], n: usize, max_len: usize, out: &mut Vec<i32>) -> bool {
        if max_len == 0 || n < self.min_ngram || n > self.max_ngram || ctx.len() <= n {
            return false;
        }
        let suffix = &ctx[ctx.len() - n..];
        let table = &self.tables[n - self.min_ngram];
        let Some(pos) = table.lookup(ctx, suffix) else {
            return false;
        };
        out.clear();
        copy_periodic(ctx, pos + n, max_len, out);
        !out.is_empty()
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum DraftSource {
    None,
    Prompt,
    Workspace,
}

/// Lookup drafter with an incremental O(1) prompt suffix index, an optional
/// workspace [`LookupIndex`], and independent adaptive windows for each source.
///
/// A draft rejected at its first token halves that source's draft length and
/// raises its shortest match accepted, up to `max_ngram`. A fully accepted
/// draft doubles the length, up to `max_draft`, and lowers the floor back to
/// `min_ngram`. A partial acceptance leaves both alone.
#[derive(Clone, Debug)]
pub struct LookupDrafter {
    prompt_index: PromptIndex,
    prompt_state: AdaptiveWindow,
    workspace_state: AdaptiveWindow,
    index: Option<Arc<LookupIndex>>,
    last_source: DraftSource,
}

impl LookupDrafter {
    /// Start at full length and the loosest match, so a reply that copies
    /// from the start pays off at once.
    pub fn new(lookup: PromptLookup) -> Self {
        let prompt_index = PromptIndex::new(lookup.min_ngram, lookup.max_ngram);
        Self {
            prompt_index,
            prompt_state: AdaptiveWindow::new(lookup),
            workspace_state: AdaptiveWindow::new(lookup),
            index: None,
            last_source: DraftSource::None,
        }
    }

    /// Start with an optional workspace index to consult alongside the live
    /// prompt context.
    pub fn with_index(lookup: PromptLookup, index: Option<Arc<LookupIndex>>) -> Self {
        Self {
            index,
            ..Self::new(lookup)
        }
    }

    pub fn set_index(&mut self, index: Option<Arc<LookupIndex>>) {
        self.index = index;
    }

    /// Never shrink a draft below `min_len` tokens (nor past `max_draft`),
    /// for a driver whose batched verify costs more than it saves on short
    /// blocks.
    pub fn set_min_len(&mut self, min_len: usize) {
        self.prompt_state.set_min_len(min_len);
        self.workspace_state.set_min_len(min_len);
    }

    /// Fill `out` with the current draft length of tokens that followed the
    /// most recent earlier match of the longest matching suffix of `ctx`, no
    /// shorter than the active floor. Longer suffixes are tried first across
    /// both the prompt and (when attached) the workspace index, with prompt
    /// matches breaking ties over workspace matches at equal n-gram length.
    /// Leaves `out` empty when nothing matches.
    pub fn propose(&mut self, ctx: &[i32], out: &mut Vec<i32>) {
        out.clear();
        self.last_source = DraftSource::None;
        if !self.prompt_state.enabled() {
            return;
        }
        self.prompt_index.sync(ctx);

        let prompt_max = self.prompt_state.lookup.max_ngram;
        let ws_max = if self.index.is_some() {
            self.workspace_state.lookup.max_ngram.min(INDEX_MAX_NGRAM)
        } else {
            0
        };
        let top = prompt_max.max(ws_max);
        let bot = if self.index.is_some() {
            self.prompt_state.floor.min(self.workspace_state.floor)
        } else {
            self.prompt_state.floor
        };
        if top < bot || bot == 0 {
            return;
        }

        for n in (bot..=top).rev() {
            if n >= self.prompt_state.floor
                && n <= prompt_max
                && self
                    .prompt_index
                    .match_ngram(ctx, n, self.prompt_state.len, out)
            {
                self.last_source = DraftSource::Prompt;
                return;
            }
            if let Some(index) = &self.index
                && n >= self.workspace_state.floor
                && n <= ws_max
                && ctx.len() >= n
            {
                let suffix = &ctx[ctx.len() - n..];
                if index.match_ngram(suffix, self.workspace_state.len, out) {
                    self.last_source = DraftSource::Workspace;
                    return;
                }
            }
        }
    }

    /// Adapt the source that produced the last draft to how many of `drafted`
    /// proposed tokens the target accepted.
    pub fn record(&mut self, drafted: usize, accepted: usize) {
        match self.last_source {
            DraftSource::Workspace => self.workspace_state.record(drafted, accepted),
            DraftSource::Prompt | DraftSource::None => self.prompt_state.record(drafted, accepted),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn propose(lookup: PromptLookup, ctx: &[i32]) -> Vec<i32> {
        let mut out = vec![99];
        LookupDrafter::new(lookup).propose(ctx, &mut out);
        out
    }

    fn propose_with(drafter: &mut LookupDrafter, ctx: &[i32]) -> Vec<i32> {
        let mut out = Vec::new();
        drafter.propose(ctx, &mut out);
        out
    }

    #[test]
    fn copies_what_followed_the_match() {
        let ctx = [1, 2, 3, 4, 5, 6, 9, 1, 2, 3];
        assert_eq!(propose(PromptLookup::new(3), &ctx), vec![4, 5, 6]);
    }

    #[test]
    fn longest_suffix_wins_over_a_more_recent_shorter_match() {
        // Suffix [7, 2, 3]: the 3-gram matches at 0 (followed by 10), the
        // 2-gram [2, 3] also matches later at 5 (followed by 20).
        let ctx = [7, 2, 3, 10, 0, 2, 3, 20, 7, 2, 3];
        assert_eq!(propose(PromptLookup::new(1), &ctx), vec![10]);
    }

    #[test]
    fn most_recent_match_wins_among_equal_lengths() {
        let lookup = PromptLookup {
            min_ngram: 2,
            max_ngram: 2,
            max_draft: 1,
        };
        let ctx = [2, 3, 10, 2, 3, 20, 2, 3];
        assert_eq!(propose(lookup, &ctx), vec![20]);
    }

    #[test]
    fn a_copy_that_reaches_the_end_continues_the_repeat() {
        // [3, 4] last occurred two tokens back, so the copy reaches the end
        // after two tokens and continues with the period-3 cycle.
        let ctx = [9, 3, 4, 5, 3, 4];
        assert_eq!(
            propose(PromptLookup::new(7), &ctx),
            vec![5, 3, 4, 5, 3, 4, 5]
        );
    }

    #[test]
    fn no_match_and_short_contexts_propose_nothing() {
        assert_eq!(
            propose(PromptLookup::new(4), &[1, 2, 3, 4, 5]),
            Vec::<i32>::new()
        );
        assert_eq!(propose(PromptLookup::new(4), &[1, 1]), Vec::<i32>::new());
        assert_eq!(propose(PromptLookup::new(4), &[]), Vec::<i32>::new());
        assert_eq!(
            propose(PromptLookup::new(0), &[1, 2, 1, 2]),
            Vec::<i32>::new()
        );
    }

    #[test]
    fn misses_shorten_drafts_and_demand_longer_matches() {
        let mut drafter = LookupDrafter::new(PromptLookup::new(8));
        // [2, 3] recurs; [1, 2, 3] does not.
        let ctx = [2, 3, 10, 11, 12, 13, 14, 15, 16, 17, 1, 2, 3];
        assert_eq!(propose_with(&mut drafter, &ctx).len(), 8);

        drafter.record(8, 0);
        // Floor 3: [1, 2, 3] has no earlier match, so nothing is proposed.
        assert_eq!(propose_with(&mut drafter, &ctx), Vec::<i32>::new());
        assert_eq!(
            (drafter.prompt_state.len, drafter.prompt_state.floor),
            (4, 3)
        );

        drafter.record(4, 0);
        drafter.record(2, 0);
        drafter.record(1, 0);
        drafter.record(1, 0);
        drafter.record(1, 0);
        assert_eq!(
            (drafter.prompt_state.len, drafter.prompt_state.floor),
            (1, 6),
            "bounded below and above"
        );
    }

    #[test]
    fn hits_restore_length_and_floor_and_partials_hold() {
        let mut drafter = LookupDrafter::new(PromptLookup::new(8));
        drafter.record(8, 0);
        drafter.record(4, 0);
        assert_eq!(
            (drafter.prompt_state.len, drafter.prompt_state.floor),
            (2, 4)
        );

        drafter.record(2, 1);
        assert_eq!(
            (drafter.prompt_state.len, drafter.prompt_state.floor),
            (2, 4),
            "partial holds"
        );

        drafter.record(2, 2);
        assert_eq!(
            (drafter.prompt_state.len, drafter.prompt_state.floor),
            (4, 2)
        );
        drafter.record(4, 4);
        drafter.record(8, 8);
        assert_eq!(
            (drafter.prompt_state.len, drafter.prompt_state.floor),
            (8, 2),
            "bounded by max_draft"
        );
    }

    #[test]
    fn a_minimum_length_bounds_the_halving() {
        let mut drafter = LookupDrafter::new(PromptLookup::new(8));
        drafter.set_min_len(3);
        drafter.record(8, 0);
        drafter.record(4, 0);
        assert_eq!(drafter.prompt_state.len, 3);

        let mut short = LookupDrafter::new(PromptLookup::new(2));
        short.set_min_len(3);
        assert_eq!(short.prompt_state.len, 2, "clamped to max_draft");
    }

    fn with_docs(lookup: PromptLookup, docs: &[&[i32]]) -> LookupDrafter {
        let mut index = LookupIndex::new();
        for doc in docs {
            index.add_tokens(doc);
        }
        LookupDrafter::with_index(lookup, Some(Arc::new(index)))
    }

    #[test]
    fn index_proposes_when_the_context_has_no_match() {
        let mut drafter = with_docs(PromptLookup::new(2), &[&[8, 3, 10, 9, 6]]);
        assert_eq!(propose_with(&mut drafter, &[8, 3]), vec![10, 9]);
    }

    #[test]
    fn context_match_wins_over_an_index_match() {
        let lookup = PromptLookup {
            min_ngram: 2,
            max_ngram: 2,
            max_draft: 1,
        };
        let mut drafter = with_docs(lookup, &[&[2, 3, 20]]);
        let ctx = [2, 3, 10, 2, 3];
        assert_eq!(propose_with(&mut drafter, &ctx), vec![10]);
    }

    #[test]
    fn longer_index_match_beats_shorter_context_match() {
        let mut drafter = with_docs(PromptLookup::new(2), &[&[7, 8, 9, 10, 50, 51]]);
        // Context has a 2-gram match [9, 10] -> [20, 21], while index has 4-gram [7, 8, 9, 10] -> [50, 51].
        let ctx = [9, 10, 20, 21, 7, 8, 9, 10];
        assert_eq!(propose_with(&mut drafter, &ctx), vec![50, 51]);
    }

    #[test]
    fn index_proposals_stop_at_the_document_boundary() {
        let mut drafter = with_docs(PromptLookup::new(4), &[&[1, 2, 3, 4], &[5, 6, 7, 8]]);
        assert_eq!(propose_with(&mut drafter, &[1, 2]), vec![3, 4]);
    }

    #[test]
    fn later_documents_overwrite_earlier_ones() {
        let mut drafter = with_docs(PromptLookup::new(4), &[&[1, 2, 3, 4], &[9, 9, 1, 2, 7, 8]]);
        assert_eq!(propose_with(&mut drafter, &[1, 2]), vec![7, 8]);
    }

    #[test]
    fn corpus_cap_refuses_further_tokens() {
        let mut index = LookupIndex::with_max_tokens(4);
        assert!(index.is_empty());
        assert_eq!(index.add_tokens(&[1, 2, 3]), 3);
        assert_eq!(index.tokens_len(), 3);
        assert!(!index.is_empty());
        assert_eq!(index.add_tokens(&[4, 5, 6]), 1);
        assert_eq!(index.tokens_len(), 4);
        assert_eq!(index.add_tokens(&[7, 8]), 0);
        assert_eq!(index.tokens_len(), 4);

        let mut drafter = LookupDrafter::with_index(PromptLookup::new(4), Some(Arc::new(index)));
        assert_eq!(propose_with(&mut drafter, &[1, 2]), vec![3]);
        assert_eq!(propose_with(&mut drafter, &[3, 4]), Vec::<i32>::new());

        let mut empty = LookupIndex::with_max_tokens(0);
        assert!(empty.is_empty());
        assert_eq!(empty.add_tokens(&[1, 2, 3]), 0);
    }

    #[test]
    fn drafter_adapts_workspace_independently_of_prompt() {
        let mut drafter = with_docs(
            PromptLookup::new(8),
            &[&[1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11]],
        );
        assert_eq!(propose_with(&mut drafter, &[1, 2]).len(), 8);

        // Miss on workspace proposal shrinks workspace state without penalising prompt state.
        drafter.record(8, 0);
        assert_eq!(
            (drafter.workspace_state.len, drafter.workspace_state.floor),
            (4, 3)
        );
        assert_eq!(
            (drafter.prompt_state.len, drafter.prompt_state.floor),
            (8, 2),
            "prompt window must remain untouched by workspace miss"
        );
        assert_eq!(propose_with(&mut drafter, &[1, 2]), Vec::<i32>::new());
        assert_eq!(propose_with(&mut drafter, &[1, 2, 3]), vec![4, 5, 6, 7]);

        drafter.record(4, 4);
        assert_eq!(
            (drafter.workspace_state.len, drafter.workspace_state.floor),
            (8, 2)
        );
        assert_eq!(propose_with(&mut drafter, &[1, 2]).len(), 8);
    }

    #[test]
    fn prompt_index_tracks_incremental_growth_and_rewind() {
        let mut drafter = LookupDrafter::new(PromptLookup::new(4));
        let mut ctx = vec![10, 20, 30, 40, 50, 10, 20];
        assert_eq!(propose_with(&mut drafter, &ctx), vec![30, 40, 50, 10]);

        ctx.push(30);
        assert_eq!(propose_with(&mut drafter, &ctx), vec![40, 50, 10, 20]);

        // Rewind to a different prompt and verify stale entries do not leak.
        let fresh = vec![99, 98, 10, 20];
        assert_eq!(propose_with(&mut drafter, &fresh), Vec::<i32>::new());
    }

    #[test]
    fn empty_and_disabled_indexes_propose_nothing() {
        let mut empty =
            LookupDrafter::with_index(PromptLookup::new(4), Some(Arc::new(LookupIndex::new())));
        assert_eq!(propose_with(&mut empty, &[1, 2]), Vec::<i32>::new());

        let mut short = with_docs(PromptLookup::new(4), &[&[1, 2]]);
        assert_eq!(propose_with(&mut short, &[1, 2]), Vec::<i32>::new());

        let mut off = with_docs(PromptLookup::new(0), &[&[1, 2, 3, 4]]);
        assert_eq!(propose_with(&mut off, &[1, 2]), Vec::<i32>::new());

        let mut cleared = with_docs(PromptLookup::new(4), &[&[1, 2, 3, 4]]);
        assert_eq!(propose_with(&mut cleared, &[1, 2]), vec![3, 4]);
        cleared.set_index(None);
        assert_eq!(propose_with(&mut cleared, &[1, 2]), Vec::<i32>::new());
    }

    #[test]
    fn lookup_index_round_trip_bytes_and_rejects_corrupt() {
        let mut idx = LookupIndex::with_max_tokens(128);
        idx.add_tokens(&[1, 2, 3, 4, 5]);
        idx.add_tokens(&[10, 20, 30, 40]);
        idx.add_tokens(&[1, 2, 99, 100]);

        let raw = idx.to_bytes();
        let restored = LookupIndex::from_bytes(&raw).expect("decode snapshot");
        assert_eq!(restored.tokens_len(), idx.tokens_len());
        assert_eq!(restored.doc_count(), idx.doc_count());

        let mut d_orig = LookupDrafter::with_index(PromptLookup::new(4), Some(Arc::new(idx)));
        let mut d_rest = LookupDrafter::with_index(PromptLookup::new(4), Some(Arc::new(restored)));
        assert_eq!(
            propose_with(&mut d_rest, &[1, 2]),
            propose_with(&mut d_orig, &[1, 2])
        );
        assert_eq!(propose_with(&mut d_rest, &[10, 20]), vec![30, 40]);

        assert!(LookupIndex::from_bytes(&raw[..10]).is_err());
        let mut bad_magic = raw.clone();
        bad_magic[0] = b'X';
        assert!(LookupIndex::from_bytes(&bad_magic).is_err());
        let mut truncated = raw.clone();
        truncated.pop();
        assert!(LookupIndex::from_bytes(&truncated).is_err());
    }
}
