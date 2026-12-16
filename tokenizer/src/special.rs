//! Added-token splitting.
//!
//! Splits added/special tokens before (unnormalized) or after (normalized)
//! normalization, scanning bytes left to right and matching leftmost-longest
//! via a byte trie (handling large added vocabularies such as Gemma's 6,400+
//! entries).
//!
//! Both Gemma's `<end_of_turn>` / `\n\n` style tokens and ChatML's `<|im_end|>`
//! are matched directly from the trie without assuming any `<|` or `<...>` shape.

use std::collections::HashMap;

/// A byte trie mapping added-token byte strings to their token ids.
pub struct SpecialTrie {
    nodes: Vec<Node>,
    /// Direct lookup table for the root node's children (`0` means absent).
    root: [usize; 256],
}

#[derive(Default)]
struct Node {
    children: HashMap<u8, usize>,
    token_id: Option<u32>,
}

impl Default for SpecialTrie {
    fn default() -> Self {
        Self {
            nodes: vec![Node::default()],
            root: [0; 256],
        }
    }
}

impl SpecialTrie {
    pub fn from_entries(entries: &[(Vec<u8>, u32)]) -> Self {
        let mut trie = Self::default();
        for (token, id) in entries {
            if token.is_empty() {
                continue;
            }
            let first = token[0];
            let mut node = trie.root[usize::from(first)];
            if node == 0 {
                node = trie.nodes.len();
                trie.nodes.push(Node::default());
                trie.root[usize::from(first)] = node;
            }
            for &byte in &token[1..] {
                let next = match trie.nodes[node].children.get(&byte) {
                    Some(&next) => next,
                    None => {
                        let next = trie.nodes.len();
                        trie.nodes.push(Node::default());
                        trie.nodes[node].children.insert(byte, next);
                        next
                    }
                };
                node = next;
            }
            trie.nodes[node].token_id = Some(*id);
        }
        trie
    }

    pub fn is_empty(&self) -> bool {
        self.nodes.len() == 1
    }

    /// Length and token id of the longest added token that prefixes `bytes`.
    pub fn longest_match(&self, bytes: &[u8]) -> Option<(usize, u32)> {
        let &first = bytes.first()?;
        let mut node = self.root[usize::from(first)];
        if node == 0 {
            return None;
        }
        let mut best = self.nodes[node].token_id.map(|id| (1, id));
        for (offset, &byte) in bytes[1..].iter().enumerate() {
            let next = match self.nodes[node].children.get(&byte) {
                Some(&next) => next,
                None => break,
            };
            node = next;
            if let Some(id) = self.nodes[node].token_id {
                best = Some((offset + 2, id));
            }
        }
        best
    }
}

/// One piece of text after added-token splitting.
pub struct Part<'a> {
    pub text: &'a [u8],
    pub token_id: Option<u32>,
}

/// Splits `text` into unmatched byte slices (`token_id: None`) and matched
/// added tokens (`token_id: Some(id)`), leftmost-longest.
///
/// With an empty trie the whole input is one unmatched part, including an empty
/// input. With entries, empty input produces no parts and unmatched runs are
/// returned as plain parts.
pub fn split_specials<'a>(text: &'a [u8], specials: &SpecialTrie) -> Vec<Part<'a>> {
    if specials.is_empty() {
        return vec![Part {
            text,
            token_id: None,
        }];
    }
    let mut parts = Vec::new();
    let mut start = 0;
    let mut i = 0;
    while i < text.len() {
        match specials.longest_match(&text[i..]) {
            Some((len, id)) => {
                if i > start {
                    parts.push(Part {
                        text: &text[start..i],
                        token_id: None,
                    });
                }
                parts.push(Part {
                    text: &text[i..i + len],
                    token_id: Some(id),
                });
                i += len;
                start = i;
            }
            None => i += 1,
        }
    }
    if start < text.len() {
        parts.push(Part {
            text: &text[start..],
            token_id: None,
        });
    }
    parts
}

#[cfg(test)]
mod tests {
    use super::*;

    fn trie(tokens: &[&str]) -> SpecialTrie {
        let entries: Vec<(Vec<u8>, u32)> = tokens
            .iter()
            .enumerate()
            .map(|(idx, t)| (t.as_bytes().to_vec(), idx as u32))
            .collect();
        SpecialTrie::from_entries(&entries)
    }

    fn render(parts: &[Part<'_>]) -> Vec<(String, bool)> {
        parts
            .iter()
            .map(|p| {
                (
                    String::from_utf8(p.text.to_vec()).expect("test input is UTF-8"),
                    p.token_id.is_some(),
                )
            })
            .collect()
    }

    #[test]
    fn gemma_style_tokens_split_without_pipe_prefix() {
        // Regression guard: tokens without `<|` prefix must still split.
        let specials = trie(&["<start_of_turn>", "<end_of_turn>"]);
        let parts = split_specials(b"<start_of_turn>user\nHi<end_of_turn>", &specials);
        let got = render(&parts);
        assert_eq!(
            got,
            vec![
                ("<start_of_turn>".to_string(), true),
                ("user\nHi".to_string(), false),
                ("<end_of_turn>".to_string(), true),
            ]
        );
    }

    #[test]
    fn chatml_tokens_split() {
        let specials = trie(&["<|im_start|>", "<|im_end|>"]);
        let parts = split_specials(b"<|im_start|>user<|im_end|>", &specials);
        assert_eq!(
            render(&parts),
            vec![
                ("<|im_start|>".to_string(), true),
                ("user".to_string(), false),
                ("<|im_end|>".to_string(), true),
            ]
        );
    }

    #[test]
    fn longest_match_wins() {
        let specials = trie(&["<s>", "<start_of_turn>"]);
        let parts = split_specials(b"<start_of_turn>x", &specials);
        assert_eq!(parts[0].text, b"<start_of_turn>");
        assert_eq!(parts[0].token_id, Some(1));
    }

    #[test]
    fn ties_and_prefixes_are_leftmost_longest() {
        let specials = trie(&["ab", "abc", "b"]);
        let parts = split_specials(b"zabcz", &specials);
        assert_eq!(
            render(&parts),
            vec![
                ("z".to_string(), false),
                ("abc".to_string(), true),
                ("z".to_string(), false),
            ]
        );
    }

    #[test]
    fn empty_and_unmatched_inputs() {
        let empty = trie(&[]);
        let parts = split_specials(b"plain text", &empty);
        assert_eq!(parts.len(), 1);
        assert!(parts[0].token_id.is_none());

        let specials = trie(&["<x>"]);
        let parts = split_specials(b"plain text", &specials);
        assert_eq!(render(&parts), vec![("plain text".to_string(), false)]);

        let parts = split_specials(b"", &specials);
        assert!(parts.is_empty());
    }

    #[test]
    fn specials_are_matched_at_byte_positions_inside_utf8() {
        let specials = trie(&["<x>"]);
        let text = b"a\xFF<x>b";
        let parts = split_specials(text, &specials);
        let specials_seen: Vec<bool> = parts.iter().map(|p| p.token_id.is_some()).collect();
        assert_eq!(specials_seen, vec![false, true, false]);
    }
}
