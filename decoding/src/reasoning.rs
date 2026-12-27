//! Incremental `<think>` splitter.
//! Incrementally splits a stream into content and reasoning blocks based on thinking tags.
//!
/// Kind of a streamed delta.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum DeltaKind {
    Content,
    Reasoning,
}

/// One ordered piece of output from the splitter.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Delta {
    pub kind: DeltaKind,
    pub text: String,
}

/// Final split of the whole stream.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct SplitResult {
    pub content: String,
    pub reasoning: String,
}

const THINK_OPEN: &str = "<think>";
const THINK_CLOSE: &str = "</think>";

/// One model family's spelling of a thinking block.
///
/// ChatML-family templates use `<think>`; Inkling wraps a turn as
/// `<|message_model|><|content_thinking|>…<|end_message|>` and then
/// `<|message_model|><|content_text|>…<|end_message|>`, so its block opens on one
/// token and closes on the message terminator.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ThinkTags {
    pub open: String,
    pub close: String,
}

impl ThinkTags {
    pub fn new(open: impl Into<String>, close: impl Into<String>) -> Self {
        Self {
            open: open.into(),
            close: close.into(),
        }
    }

    pub fn chatml() -> Self {
        Self::new(THINK_OPEN, THINK_CLOSE)
    }

    /// The tags for an architecture name, used when the template does not spell
    /// its own block. ChatML's `<think>` is the default because every template
    /// without an explicit reasoning marker behaves that way.
    pub fn for_arch(arch: &str) -> Self {
        match arch.trim().to_ascii_lowercase().as_str() {
            "inkling2_loop" | "inkling2" => Self::new("<|content_thinking|>", "<|end_message|>"),
            "gemma4" => Self::new("<|channel>thought", "<channel|>"),
            "muse_glimmer" | "muse_glimmer_text" => Self::new(" to=self<|message|>", "<|eom|>"),
            _ => Self::chatml(),
        }
    }
}

/// Incremental thinking-block splitter.
#[derive(Debug, Default)]
pub struct Splitter {
    raw: String,
    content: String,
    reasoning: String,
    cursor: usize,
    in_think: bool,
    tags: ThinkTags,
    reasoning_budget: i32,
    has_reasoning_budget: bool,
    reasoning_chars: i32,
}

impl Default for ThinkTags {
    fn default() -> Self {
        Self::chatml()
    }
}

impl Splitter {
    pub fn new() -> Self {
        Self::default()
    }

    /// A splitter for a family whose block uses its own vocabulary.
    pub fn with_tags(tags: ThinkTags) -> Self {
        Self {
            tags,
            ..Self::default()
        }
    }

    /// Marks the block as already open, for a prompt that ended with the open tag.
    ///
    /// Chat templates end their generation prompt with the open tag (LFM3's
    /// `enable_thinking` branch, Qwen3's equivalent), so the model's stream
    /// contains the reasoning and the closing tag but never the opening one.
    /// Starting outside would classify a whole thinking block as content.
    pub fn start_inside_thinking(&mut self) {
        self.in_think = true;
    }

    /// Set the maximum number of reasoning characters to emit. Negative means
    /// unlimited; unset also means unlimited.
    pub fn set_reasoning_budget(&mut self, budget: i32) {
        self.reasoning_budget = budget;
        self.has_reasoning_budget = true;
    }

    /// Feed a streamed chunk and return the deltas it completes.
    pub fn push(&mut self, delta: &str) -> Vec<Delta> {
        if delta.is_empty() {
            return Vec::new();
        }
        self.raw.push_str(delta);
        self.process(false)
    }

    /// Emit text held back in case it was the start of a tag split across
    /// chunks. Call this at the end of the stream.
    pub fn flush(&mut self) -> Vec<Delta> {
        self.process(true)
    }

    pub fn result(&self) -> SplitResult {
        SplitResult {
            content: self.content.clone(),
            reasoning: self.reasoning.clone(),
        }
    }

    /// Whether the stream ended inside a thinking block that never closed.
    /// Call after [`Self::flush`] to detect a budget that ran out mid-reasoning.
    pub fn ended_inside_thinking(&self) -> bool {
        self.in_think
    }

    fn process(&mut self, flush: bool) -> Vec<Delta> {
        if self.cursor >= self.raw.len() {
            return Vec::new();
        }
        let mut out = Vec::new();
        let mut i = self.cursor;

        while i < self.raw.len() {
            if self.in_think {
                match find_tag(&self.raw[i..], &self.tags.close) {
                    None => {
                        let mut emit_end = self.raw.len();
                        if !flush {
                            emit_end -=
                                partial_suffix_len(&self.raw[i..], self.tags.close.as_bytes());
                        }
                        if emit_end > i {
                            let text = self.raw[i..emit_end].to_owned();
                            self.append_reasoning(&text, &mut out);
                        }
                        i = emit_end;
                        break;
                    }
                    Some((start, end)) => {
                        let start = i + start;
                        let end = i + end;
                        let text = self.raw[i..start].to_owned();
                        self.append_reasoning(&text, &mut out);
                        i = end;
                        self.in_think = false;
                    }
                }
                continue;
            }

            let open = find_tag(&self.raw[i..], &self.tags.open);
            let close = find_tag(&self.raw[i..], &self.tags.close);
            // In content mode, the splitter silently drops stray closing tags instead of printing them.
            // Either the prompt opened the block, or the model hallucinated the tag.
            // Real opening tags still start a block as usual.
            // Because the splitter already emits any text before a stray close as content,
            // use `Splitter::starting_inside_thinking` if the prompt started inside a thinking block.
            let stray_close = match (open, close) {
                (Some((open_start, _)), Some((close_start, _))) if close_start < open_start => {
                    close
                }
                (None, Some(_)) => close,
                (Some(_), _) | (None, None) => None,
            };
            if let Some((start, end)) = stray_close {
                let start = i + start;
                if start > i {
                    let text = self.raw[i..start].to_owned();
                    self.append_content(&text, &mut out);
                }
                i += end;
                continue;
            }
            match open {
                None => {
                    let mut emit_end = self.raw.len();
                    if !flush {
                        // Hold back a tag still arriving across a chunk boundary,
                        // either kind: a partial `</think>` must not print as
                        // text any more than a partial `<think>`.
                        let held =
                            partial_suffix_len(&self.raw[i..], self.tags.open.as_bytes()).max(
                                partial_suffix_len(&self.raw[i..], self.tags.close.as_bytes()),
                            );
                        emit_end -= held;
                    }
                    if emit_end > i {
                        let text = self.raw[i..emit_end].to_owned();
                        self.append_content(&text, &mut out);
                    }
                    i = emit_end;
                    break;
                }
                Some((start, end)) => {
                    let start = i + start;
                    let end = i + end;
                    if start > i {
                        let text = self.raw[i..start].to_owned();
                        self.append_content(&text, &mut out);
                    }
                    i = end;
                    self.in_think = true;
                }
            }
        }

        self.cursor = i;
        out
    }

    fn append_content(&mut self, text: &str, out: &mut Vec<Delta>) {
        if text.is_empty() {
            return;
        }
        self.content.push_str(text);
        out.push(Delta {
            kind: DeltaKind::Content,
            text: text.to_owned(),
        });
    }

    fn append_reasoning(&mut self, text: &str, out: &mut Vec<Delta>) {
        let trimmed = self.limit_reasoning(text);
        if trimmed.is_empty() {
            return;
        }
        self.reasoning.push_str(&trimmed);
        out.push(Delta {
            kind: DeltaKind::Reasoning,
            text: trimmed,
        });
    }

    fn limit_reasoning(&mut self, text: &str) -> String {
        if !self.has_reasoning_budget || self.reasoning_budget < 0 {
            return text.to_owned();
        }
        let remaining = self.reasoning_budget - self.reasoning_chars;
        if remaining <= 0 {
            return String::new();
        }
        let count = text.chars().count() as i32;
        if count <= remaining {
            self.reasoning_chars += count;
            return text.to_owned();
        }
        self.reasoning_chars = self.reasoning_budget;
        text.chars().take(remaining as usize).collect()
    }
}

/// Case-insensitive tag search, returning the byte range of the matched source
/// span in `hay`.
fn find_tag(hay: &str, tag: &str) -> Option<(usize, usize)> {
    let mut tag_chars = tag.chars();
    let first = tag_chars.next()?;
    for (idx, ch) in hay.char_indices() {
        if !tag_char_matches(ch, first) {
            continue;
        }
        let mut it = hay[idx..].char_indices();
        let mut ok = true;
        let mut end = idx;
        for tc in tag.chars() {
            match it.next() {
                Some((off, c)) if tag_char_matches(c, tc) => {
                    end = idx + off + c.len_utf8();
                }
                _ => {
                    ok = false;
                    break;
                }
            }
        }
        if ok {
            return Some((idx, end));
        }
    }
    None
}

/// Whether `c` lowercases to the ASCII tag character `t`, for the subset of
/// non-ASCII characters whose simple lowercase is an ASCII letter in the tags
/// used here.
fn tag_char_matches(c: char, t: char) -> bool {
    c.is_ascii() && t.is_ascii() && c.eq_ignore_ascii_case(&t)
}

/// Longest suffix of `text` that is a proper prefix of `tag`, byte-based and
/// case-insensitive.
fn partial_suffix_len(text: &str, tag: &[u8]) -> usize {
    let bytes = text.as_bytes();
    let max_n = tag.len().saturating_sub(1).min(bytes.len());
    for n in (1..=max_n).rev() {
        if suffix_matches(&bytes[bytes.len() - n..], &tag[..n]) {
            return n;
        }
    }
    0
}

fn suffix_matches(suffix: &[u8], tag_prefix: &[u8]) -> bool {
    suffix.len() == tag_prefix.len()
        && suffix
            .iter()
            .zip(tag_prefix)
            .all(|(a, b)| a.eq_ignore_ascii_case(b))
}

#[cfg(test)]
mod tests {
    use super::*;

    fn kinds(deltas: &[Delta]) -> Vec<(DeltaKind, &str)> {
        deltas.iter().map(|d| (d.kind, d.text.as_str())).collect()
    }

    #[test]
    fn inkling_frames_a_turn_with_its_own_tags() {
        let mut s = Splitter::with_tags(ThinkTags::for_arch("inkling2_loop"));
        let deltas = s.push("<|message_model|><|content_thinking|>planning<|end_message|><|message_model|><|content_text|>answer");
        let kinds: Vec<DeltaKind> = deltas.iter().map(|d| d.kind).collect();
        assert!(
            kinds.contains(&DeltaKind::Reasoning) && kinds.contains(&DeltaKind::Content),
            "the block has to split at its own tags: {kinds:?}"
        );
        let reasoning: String = deltas
            .iter()
            .filter(|d| d.kind == DeltaKind::Reasoning)
            .map(|d| d.text.as_str())
            .collect();
        assert_eq!(reasoning, "planning");
        let content: String = deltas
            .iter()
            .filter(|d| d.kind == DeltaKind::Content)
            .map(|d| d.text.as_str())
            .collect();
        assert!(
            content.ends_with("answer"),
            "the answer survives the framing: {content:?}"
        );
        assert!(
            !content.contains("<|end_message|>"),
            "the terminator is framing, not text: {content:?}"
        );
    }

    #[test]
    fn the_architecture_chooses_the_tags() {
        assert_eq!(
            ThinkTags::for_arch("Inkling2LoopForConditionalGeneration").open,
            ThinkTags::chatml().open
        );
        assert_eq!(
            ThinkTags::for_arch("inkling2_loop").open,
            "<|content_thinking|>"
        );
        assert_eq!(
            ThinkTags::for_arch("gemma4"),
            ThinkTags::new("<|channel>thought", "<channel|>")
        );
        assert_eq!(ThinkTags::for_arch("lfm3").open, "<think>");
    }

    #[test]
    fn gemma4_splits_thought_channel_across_chunks_and_prompt_open() {
        let tags = ThinkTags::for_arch("gemma4");
        let mut s = Splitter::with_tags(tags.clone());
        let mut deltas = Vec::new();
        for chunk in [
            "<|chan",
            "nel>thought\nchecking files",
            "<chan",
            "nel|>Here is the answer.",
        ] {
            deltas.extend(s.push(chunk));
        }
        deltas.extend(s.flush());
        assert_eq!(s.result().reasoning, "\nchecking files");
        assert_eq!(s.result().content, "Here is the answer.");

        let mut opened = Splitter::with_tags(tags);
        opened.start_inside_thinking();
        let d2 = opened.push("plan<channel|>done");
        assert_eq!(
            kinds(&d2),
            vec![(DeltaKind::Reasoning, "plan"), (DeltaKind::Content, "done"),]
        );
    }

    #[test]
    fn starting_inside_a_prompt_opened_block_classifies_reasoning_first() {
        let mut s = Splitter::new();
        s.start_inside_thinking();
        let deltas = s.push("planning</think>the answer");
        assert_eq!(
            kinds(&deltas),
            vec![
                (DeltaKind::Reasoning, "planning"),
                (DeltaKind::Content, "the answer")
            ]
        );
        let text: String = deltas.iter().map(|d| d.text.clone()).collect();
        assert_eq!(text, "planningthe answer", "the close tag is consumed");
    }

    #[test]
    fn a_close_tag_with_no_open_tag_never_reaches_the_text() {
        // A no-template run: the model closes a block it never opened.
        let mut s = Splitter::new();
        let deltas = s.push("reasoning</think>answer");
        assert_eq!(
            kinds(&deltas),
            vec![
                (DeltaKind::Content, "reasoning"),
                (DeltaKind::Content, "answer")
            ]
        );
        let text: String = deltas.iter().map(|d| d.text.clone()).collect();
        assert_eq!(text, "reasoninganswer");
    }

    #[test]
    fn a_close_tag_arriving_in_two_chunks_is_held_back() {
        let mut s = Splitter::new();
        s.start_inside_thinking();
        let first = s.push("plan</thi");
        assert_eq!(
            kinds(&first),
            vec![(DeltaKind::Reasoning, "plan")],
            "the partial tag must not be printed"
        );
        let second = s.push("nk>answer");
        let text: String = second.iter().map(|d| d.text.clone()).collect();
        assert_eq!(text, "answer");
    }

    #[test]
    fn push_splits_open_and_close() {
        let mut s = Splitter::new();
        assert_eq!(
            kinds(&s.push("<think>abc")),
            vec![(DeltaKind::Reasoning, "abc")]
        );
        assert_eq!(
            kinds(&s.push("</think>Hello")),
            vec![(DeltaKind::Content, "Hello")]
        );
        assert_eq!(
            s.result(),
            SplitResult {
                content: "Hello".into(),
                reasoning: "abc".into()
            }
        );
    }

    #[test]
    fn tag_across_chunks() {
        let mut s = Splitter::new();
        assert_eq!(kinds(&s.push("hello")), vec![(DeltaKind::Content, "hello")]);
        assert!(s.push("<th").is_empty());
        assert_eq!(
            kinds(&s.push("ink>reasoning</th")),
            vec![(DeltaKind::Reasoning, "reasoning")]
        );
        assert_eq!(
            kinds(&s.push("ink>more")),
            vec![(DeltaKind::Content, "more")]
        );
    }

    #[test]
    fn flush_releases_partial_tag() {
        let mut s = Splitter::new();
        assert_eq!(
            kinds(&s.push("hello<th")),
            vec![(DeltaKind::Content, "hello")]
        );
        assert_eq!(kinds(&s.flush()), vec![(DeltaKind::Content, "<th")]);
    }

    #[test]
    fn budget_zero_suppresses_reasoning() {
        let mut s = Splitter::new();
        s.set_reasoning_budget(0);
        let deltas = s.push("<think>secret reasoning</think>visible");
        assert_eq!(
            deltas
                .iter()
                .filter(|d| d.kind == DeltaKind::Reasoning)
                .count(),
            0
        );
        assert_eq!(s.result().content, "visible");
    }

    #[test]
    fn budget_counts_chars() {
        let mut s = Splitter::new();
        s.set_reasoning_budget(5);
        s.push("<think>ABCDEFGHIJ</think>hello");
        assert_eq!(s.result().reasoning, "ABCDE");
        assert_eq!(s.result().content, "hello");
    }

    #[test]
    fn budget_negative_is_unlimited() {
        let mut s = Splitter::new();
        s.set_reasoning_budget(-1);
        s.push("<think>all reasoning</think>content");
        assert_eq!(s.result().reasoning, "all reasoning");
    }

    #[test]
    fn preserves_delta_order() {
        let mut s = Splitter::new();
        assert_eq!(
            kinds(&s.push("A<think>R</think>B")),
            vec![
                (DeltaKind::Content, "A"),
                (DeltaKind::Reasoning, "R"),
                (DeltaKind::Content, "B"),
            ]
        );
    }

    #[test]
    fn unicode_content_preserved() {
        let mut s = Splitter::new();
        s.push("héllo 世界 🎉<think>思考</think>ok");
        assert_eq!(s.result().content, "héllo 世界 🎉ok");
        assert_eq!(s.result().reasoning, "思考");
    }

    #[test]
    fn ended_inside_thinking_detects_unclosed_block() {
        // Closed block: not inside thinking at end.
        let mut s = Splitter::new();
        s.push("<think>reasoning</think>answer");
        s.flush();
        assert!(!s.ended_inside_thinking());

        // Unclosed block: budget ran out mid-reasoning.
        let mut s = Splitter::new();
        s.push("<think>still reasoning");
        s.flush();
        assert!(s.ended_inside_thinking());

        // Prompt opened the block, model never closed it.
        let mut s = Splitter::new();
        s.start_inside_thinking();
        s.push("reasoning without end");
        s.flush();
        assert!(s.ended_inside_thinking());

        // Prompt opened, model closed: not inside at end.
        let mut s = Splitter::new();
        s.start_inside_thinking();
        s.push("reasoning</think>answer");
        s.flush();
        assert!(!s.ended_inside_thinking());

        // No thinking at all.
        let mut s = Splitter::new();
        s.push("just content");
        s.flush();
        assert!(!s.ended_inside_thinking());
    }
}
