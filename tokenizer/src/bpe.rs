//! Byte-pair encoding (`HFTokenizer.bpe`).
//!
//! Repeatedly merges the adjacent pair with the lowest rank using a min-heap
//! over a doubly-linked symbol list (`O(n log n)`), breaking rank ties by
//! leftmost position. This matches Hugging Face `tokenizers` (`Word::merge_all`)
//! both in asymptotic cost on long unsplit inputs and in merge order when a
//! newly formed symbol has a lower-ranked merge with its neighbour than later
//! occurrences of the previous pair (as in Gemma/SentencePiece BPE tables where
//! longer runs carry lower ranks).

use std::cmp::Ordering;
use std::collections::{BinaryHeap, HashMap};
use std::sync::{Arc, Mutex};

/// Maximum pre-token byte length cached in [`BpeModel`]. Avoids pinning
/// whole unsplit documents in the per-token cache.
const MAX_CACHED_TOKEN_BYTES: usize = 256;

/// Sentinel symbol id for characters that never appear in any merge rule.
const UNINTERNED: u32 = u32::MAX;

/// A pair of BPE tokens and its merge rank.
pub struct BpeRanks {
    intern: HashMap<String, u32>,
    symbols: Vec<String>,
    merges: HashMap<(u32, u32), (u32, u32)>,
}

impl BpeRanks {
    pub fn new() -> Self {
        Self {
            intern: HashMap::new(),
            symbols: Vec::new(),
            merges: HashMap::new(),
        }
    }

    fn intern_symbol(&mut self, text: &str) -> u32 {
        if let Some(&id) = self.intern.get(text) {
            return id;
        }
        let id = u32::try_from(self.symbols.len()).expect("BPE symbol count fits in u32");
        self.symbols.push(text.to_string());
        self.intern.insert(text.to_string(), id);
        id
    }

    /// Inserts a pair if unseen. Duplicates do not consume a rank, matching the
    /// reference's `if _, ok := bpeRanks[p]; !ok` check.
    pub fn insert(&mut self, first: &str, second: &str, rank: u32) -> bool {
        let a = self.intern_symbol(first);
        let b = self.intern_symbol(second);
        if self.merges.contains_key(&(a, b)) {
            return false;
        }
        let mut merged = String::with_capacity(first.len() + second.len());
        merged.push_str(first);
        merged.push_str(second);
        let merged_id = self.intern_symbol(&merged);
        self.merges.insert((a, b), (rank, merged_id));
        true
    }

    #[cfg(test)]
    pub fn rank(&self, first: &str, second: &str) -> Option<u32> {
        let &a = self.intern.get(first)?;
        let &b = self.intern.get(second)?;
        self.merges.get(&(a, b)).map(|&(rank, _)| rank)
    }

    #[cfg(test)]
    pub fn len(&self) -> usize {
        self.merges.len()
    }
}

impl Default for BpeRanks {
    fn default() -> Self {
        Self::new()
    }
}

/// The BPE engine: merge ranks plus the per-token result cache.
pub struct BpeModel {
    ranks: BpeRanks,
    cache: Mutex<HashMap<String, Arc<[String]>>>,
}

impl BpeModel {
    pub fn new(ranks: BpeRanks) -> Self {
        Self {
            ranks,
            cache: Mutex::new(HashMap::new()),
        }
    }

    /// Applies merges to one pre-token.
    ///
    /// `known` mirrors the `ignore_merges` fast path: when the whole token is
    /// already in the vocabulary, the reference returns it without merging.
    pub fn encode(&self, token: &str, known: bool) -> Arc<[String]> {
        let cacheable = token.len() <= MAX_CACHED_TOKEN_BYTES;
        if cacheable
            && let Ok(cache) = self.cache.lock()
            && let Some(hit) = cache.get(token)
        {
            return Arc::clone(hit);
        }
        let result: Arc<[String]> = if known {
            Arc::from([token.to_string()])
        } else {
            Arc::from(merge_word(token, &self.ranks))
        };
        if cacheable && let Ok(mut cache) = self.cache.lock() {
            cache.insert(token.to_string(), Arc::clone(&result));
        }
        result
    }
}

struct Symbol {
    /// Interned symbol id, or [`UNINTERNED`] if the character is absent from
    /// all merge rules (in which case `raw` holds the character).
    id: u32,
    raw: char,
    prev: isize,
    next: isize,
    alive: bool,
}

#[derive(Clone, Copy, Eq, PartialEq)]
struct MergeCandidate {
    pos: usize,
    rank: u32,
    new_id: u32,
}

impl Ord for MergeCandidate {
    fn cmp(&self, other: &Self) -> Ordering {
        // Min-heap: lowest rank first, breaking ties by leftmost position.
        other
            .rank
            .cmp(&self.rank)
            .then_with(|| other.pos.cmp(&self.pos))
    }
}

impl PartialOrd for MergeCandidate {
    fn partial_cmp(&self, other: &Self) -> Option<Ordering> {
        Some(self.cmp(other))
    }
}

fn merge_word(token: &str, ranks: &BpeRanks) -> Vec<String> {
    let mut symbols: Vec<Symbol> = Vec::new();
    let mut char_buf = [0u8; 4];
    for ch in token.chars() {
        let idx = symbols.len();
        let s = ch.encode_utf8(&mut char_buf);
        let id = ranks.intern.get(s).copied().unwrap_or(UNINTERNED);
        symbols.push(Symbol {
            id,
            raw: ch,
            prev: idx as isize - 1,
            next: idx as isize + 1,
            alive: true,
        });
    }
    if symbols.len() <= 1 {
        return symbols.into_iter().map(|sym| sym.raw.to_string()).collect();
    }
    if let Some(last) = symbols.last_mut() {
        last.next = -1;
    }

    let mut queue: BinaryHeap<MergeCandidate> = BinaryHeap::with_capacity(symbols.len());
    for i in 0..symbols.len() - 1 {
        let (a, b) = (symbols[i].id, symbols[i + 1].id);
        if a != UNINTERNED
            && b != UNINTERNED
            && let Some(&(rank, new_id)) = ranks.merges.get(&(a, b))
        {
            queue.push(MergeCandidate {
                pos: i,
                rank,
                new_id,
            });
        }
    }

    while let Some(top) = queue.pop() {
        let i = top.pos;
        if !symbols[i].alive || symbols[i].next < 0 {
            continue;
        }
        let j = symbols[i].next as usize;
        if !symbols[j].alive {
            continue;
        }
        let Some(&(cur_rank, cur_new)) = ranks.merges.get(&(symbols[i].id, symbols[j].id)) else {
            continue;
        };
        if cur_rank != top.rank || cur_new != top.new_id {
            continue;
        }

        symbols[i].id = top.new_id;
        let next_j = symbols[j].next;
        symbols[i].next = next_j;
        if next_j >= 0 {
            symbols[next_j as usize].prev = i as isize;
        }
        symbols[j].alive = false;

        if symbols[i].prev >= 0 {
            let p = symbols[i].prev as usize;
            let a = symbols[p].id;
            let b = symbols[i].id;
            if a != UNINTERNED
                && let Some(&(rank, new_id)) = ranks.merges.get(&(a, b))
            {
                queue.push(MergeCandidate {
                    pos: p,
                    rank,
                    new_id,
                });
            }
        }
        if symbols[i].next >= 0 {
            let n = symbols[i].next as usize;
            let a = symbols[i].id;
            let b = symbols[n].id;
            if b != UNINTERNED
                && let Some(&(rank, new_id)) = ranks.merges.get(&(a, b))
            {
                queue.push(MergeCandidate {
                    pos: i,
                    rank,
                    new_id,
                });
            }
        }
    }

    let mut out = Vec::new();
    let mut cur = 0isize;
    while cur >= 0 {
        let sym = &symbols[cur as usize];
        if sym.id == UNINTERNED {
            out.push(sym.raw.to_string());
        } else {
            out.push(ranks.symbols[sym.id as usize].clone());
        }
        cur = sym.next;
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    fn ranks(pairs: &[(&str, &str)]) -> BpeRanks {
        let mut ranks = BpeRanks::new();
        for (i, (a, b)) in pairs.iter().enumerate() {
            assert!(ranks.insert(a, b, i as u32));
        }
        ranks
    }

    #[test]
    fn merges_lowest_rank_first() {
        // a b (rank 0) and b c (rank 1): "abc" -> "ab" + "c".
        let model = BpeModel::new(ranks(&[("a", "b"), ("b", "c"), ("ab", "c")]));
        let out = model.encode("abc", false);
        assert_eq!(&*out, &["abc".to_string()]);
    }

    #[test]
    fn merges_all_occurrences_in_one_pass() {
        let model = BpeModel::new(ranks(&[("a", "a"), ("aa", "a")]));
        let out = model.encode("aaaa", false);
        assert_eq!(&*out, &["aa".to_string(), "aa".to_string()]);
    }

    #[test]
    fn newly_formed_lower_rank_merge_preempts_later_same_rank_pair() {
        // Mirrors Gemma/SentencePiece BPE tables where longer run merges carry
        // lower ranks than shorter ones: after the leftmost ("a","a") merges to
        // "aa", ("aa","a") (rank 0) must fire before the trailing ("a","a")
        // (rank 1).
        let model = BpeModel::new(ranks(&[("aa", "a"), ("a", "a")]));
        let out = model.encode("aaaa", false);
        assert_eq!(&*out, &["aaa".to_string(), "a".to_string()]);
    }

    #[test]
    fn no_matching_pair_leaves_runes() {
        let model = BpeModel::new(ranks(&[("x", "y")]));
        let out = model.encode("abc", false);
        assert_eq!(&*out, &["a".to_string(), "b".to_string(), "c".to_string()]);
    }

    #[test]
    fn ignore_merges_returns_known_token_whole() {
        let model = BpeModel::new(ranks(&[("a", "b")]));
        let out = model.encode("ab", true);
        assert_eq!(&*out, &["ab".to_string()]);
    }

    #[test]
    fn duplicate_ranks_do_not_consume_a_rank() {
        let mut ranks = BpeRanks::new();
        assert!(ranks.insert("a", "b", 0));
        assert!(!ranks.insert("a", "b", 1));
        assert!(ranks.insert("b", "c", 1));
        assert_eq!(ranks.len(), 2);
        assert_eq!(ranks.rank("b", "c"), Some(1));
    }

    #[test]
    fn cache_returns_the_same_result() {
        let model = BpeModel::new(ranks(&[("a", "b")]));
        let first = model.encode("ab", false);
        let second = model.encode("ab", false);
        assert!(Arc::ptr_eq(&first, &second));
    }
}
