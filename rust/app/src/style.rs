//! Terminal styling for streamed output.
//!
//! The reasoning splitter already marks each delta as [`DeltaKind::Reasoning`]
//! or [`DeltaKind::Content`]; this decides how that difference looks. It exists
//! because a model that thinks out loud otherwise prints one undifferentiated
//! wall of text, with the plan and the answer in the same ink.

use mantle_decoding::reasoning::DeltaKind;

/// The grey llama.cpp's CLI uses for a thinking block, so the two tools read the
/// same in a side-by-side.
const REASONING: &str = "\x1b[38;2;98;104;128m";
const RESET: &str = "\x1b[0m";

/// Whether to colour, and where the stream is inside a thinking block.
///
/// Rendering is incremental: `render` is called once per delta and returns
/// exactly what to print for it, including the `[Start thinking]` and
/// `[End thinking]` markers when a block opens or closes.
#[derive(Clone, Copy, Debug)]
pub struct ReasoningStyle {
    enabled: bool,
    in_reasoning: bool,
}

impl ReasoningStyle {
    /// Colour only on a terminal, and only when `NO_COLOR` is unset, so a pipe,
    /// a log file or a test sees the same bytes as before.
    pub fn auto() -> Self {
        Self::new(use_colour())
    }

    pub fn new(enabled: bool) -> Self {
        Self {
            enabled,
            in_reasoning: false,
        }
    }

    /// What to print for one delta.
    pub fn render(&mut self, kind: DeltaKind, text: &str) -> String {
        if !self.enabled {
            self.in_reasoning = matches!(kind, DeltaKind::Reasoning);
            return text.to_string();
        }
        match kind {
            DeltaKind::Reasoning => {
                let opening = if self.in_reasoning {
                    String::new()
                } else {
                    self.in_reasoning = true;
                    format!("{REASONING}[Start thinking]{RESET}\n\n")
                };
                format!("{opening}{REASONING}{text}{RESET}")
            }
            DeltaKind::Content => {
                let closing = if self.in_reasoning {
                    self.in_reasoning = false;
                    format!("{REASONING}[End thinking]{RESET}\n\n")
                } else {
                    String::new()
                };
                format!("{closing}{text}")
            }
        }
    }

    /// Closes an unterminated thinking block, for a stream cut off by the token
    /// limit while the model was still reasoning.
    pub fn finish(&mut self) -> String {
        if !(self.enabled && self.in_reasoning) {
            return String::new();
        }
        self.in_reasoning = false;
        format!("\n{REASONING}[End thinking]{RESET}\n")
    }
}

/// Whether stdout is a terminal and colour is not switched off.
fn use_colour() -> bool {
    use std::io::IsTerminal;
    colour_allowed(
        std::io::stdout().is_terminal(),
        std::env::var_os("NO_COLOR").is_some_and(|value| !value.is_empty()),
        std::env::var("TERM").is_ok_and(|term| term == "dumb"),
    )
}

/// The decision itself, so it can be tested without a terminal.
fn colour_allowed(is_terminal: bool, no_color: bool, term_dumb: bool) -> bool {
    is_terminal && !no_color && !term_dumb
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_thinking_block_is_marked_and_coloured_once() {
        let mut style = ReasoningStyle::new(true);
        let first = style.render(DeltaKind::Reasoning, "weighing options");
        assert!(first.starts_with("\x1b[38;2;98;104;128m[Start thinking]\x1b[0m\n\n"));
        assert!(first.ends_with("\x1b[38;2;98;104;128mweighing options\x1b[0m"));

        let second = style.render(DeltaKind::Reasoning, " and more");
        assert!(!second.contains("[Start thinking]"));
        assert!(second.starts_with("\x1b[38;2;98;104;128m"));

        let answer = style.render(DeltaKind::Content, "The answer.");
        assert!(answer.starts_with("\x1b[38;2;98;104;128m[End thinking]\x1b[0m\n\n"));
        assert!(answer.ends_with("The answer."));
        assert!(!answer.contains("\x1b[38;2;98;104;128mThe"));
    }

    #[test]
    fn a_stream_that_never_thinks_is_untouched() {
        let mut style = ReasoningStyle::new(true);
        assert_eq!(style.render(DeltaKind::Content, "plain"), "plain");
        assert_eq!(style.finish(), "");
    }

    #[test]
    fn disabled_style_is_byte_identical_to_the_old_output() {
        let mut style = ReasoningStyle::new(false);
        assert_eq!(style.render(DeltaKind::Reasoning, "plan"), "plan");
        assert_eq!(style.render(DeltaKind::Content, "answer"), "answer");
        assert_eq!(style.finish(), "");
    }

    #[test]
    fn a_cut_off_thinking_block_is_closed_on_finish() {
        let mut style = ReasoningStyle::new(true);
        let _ = style.render(DeltaKind::Reasoning, "still planning");
        let closing = style.finish();
        assert!(closing.contains("[End thinking]"));
        assert_eq!(style.finish(), "", "closing twice adds nothing");
    }

    #[test]
    fn colour_needs_a_terminal_and_no_opt_out() {
        assert!(colour_allowed(true, false, false));
        assert!(!colour_allowed(false, false, false), "a pipe stays plain");
        assert!(!colour_allowed(true, true, false), "NO_COLOR wins");
        assert!(!colour_allowed(true, false, true), "TERM=dumb wins");
    }
}
