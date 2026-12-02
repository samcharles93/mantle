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

/// Everything a run reports about itself.
pub struct RunSummary {
    pub gen_tps: f64,
    pub gen_tokens: usize,
    pub gen_secs: f64,
    pub prompt_tps: f64,
    pub prompt_tokens: usize,
    pub prompt_secs: f64,
    pub total_secs: f64,
    pub context: usize,
}

impl ReasoningStyle {
    pub fn enabled(&self) -> bool {
        self.enabled
    }
}

/// The run's figures, one line when piped and a small table on a terminal.
///
/// The one-line form is kept byte for byte: `scripts/extract_model_output.sh`
/// filters it by prefix, and a log should not depend on who read it.
pub fn render_summary(summary: &RunSummary, colour: bool) -> String {
    let RunSummary {
        gen_tps,
        gen_tokens,
        gen_secs,
        prompt_tps,
        prompt_tokens,
        prompt_secs,
        total_secs,
        context,
    } = *summary;
    let plain = format!(
        "Stats: {gen_tps:.2} gen TPS ({gen_tokens} tokens in {gen_secs:.2}s), \
         {prompt_tps:.2} prompt TPS ({prompt_tokens} tokens in {prompt_secs:.2}s), \
         total {total_secs:.2}s, context {context}\n"
    );
    if !colour {
        return plain;
    }
    // Right-aligned columns read down the tps column, which is the number a run
    // is compared on. Seconds stay visible because they are the honest figure
    // when a model reasons: tokens/s excludes everything before the first token.
    let rows = [
        (
            "gen",
            format!("{gen_tps:.2} tok/s"),
            format!("{gen_tokens} tok"),
            format!("{gen_secs:.2} s"),
        ),
        (
            "prompt",
            format!("{prompt_tps:.2} tok/s"),
            format!("{prompt_tokens} tok"),
            format!("{prompt_secs:.2} s"),
        ),
        (
            "total",
            String::new(),
            String::new(),
            format!("{total_secs:.2} s"),
        ),
        (
            "context",
            String::new(),
            format!("{context} tok"),
            String::new(),
        ),
    ];
    let label = rows.iter().map(|row| row.0.len()).max().unwrap_or(0);
    let tps = rows.iter().map(|row| row.1.len()).max().unwrap_or(0);
    let tokens = rows.iter().map(|row| row.2.len()).max().unwrap_or(0);
    let secs = rows.iter().map(|row| row.3.len()).max().unwrap_or(0);
    let mut out = String::from("\n");
    for (name, rate, count, time) in rows {
        out.push_str(&format!(
            "{REASONING}  {name:<label$}  {rate:>tps$}  {count:>tokens$}  {time:>secs$}{RESET}\n"
        ));
    }
    out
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

    fn sample() -> RunSummary {
        RunSummary {
            gen_tps: 61.77,
            gen_tokens: 1649,
            gen_secs: 26.69,
            prompt_tps: 148.1,
            prompt_tokens: 15,
            prompt_secs: 0.1,
            total_secs: 26.8,
            context: 1664,
        }
    }

    #[test]
    fn the_plain_summary_is_the_line_the_logs_already_parse() {
        let line = render_summary(&sample(), false);
        assert_eq!(
            line,
            "Stats: 61.77 gen TPS (1649 tokens in 26.69s), 148.10 prompt TPS (15 tokens in 0.10s), \
             total 26.80s, context 1664\n"
        );
    }

    #[test]
    fn the_styled_summary_is_one_row_per_figure() {
        let block = render_summary(&sample(), true);
        let lines: Vec<&str> = block.trim_end().lines().collect();
        assert_eq!(lines.len(), 5, "blank line, four rows: {block:?}");
        assert!(lines[0].is_empty());
        assert!(lines[1].contains("gen") && lines[1].contains("61.77 tok/s"));
        assert!(lines[2].contains("prompt") && lines[2].contains("148.10 tok/s"));
        assert!(lines[3].contains("total") && lines[3].contains("26.80 s"));
        assert!(lines[4].contains("context") && lines[4].contains("1664 tok"));
        assert!(
            lines[1].starts_with(REASONING),
            "dim, like the thinking block"
        );
    }

    #[test]
    fn colour_needs_a_terminal_and_no_opt_out() {
        assert!(colour_allowed(true, false, false));
        assert!(!colour_allowed(false, false, false), "a pipe stays plain");
        assert!(!colour_allowed(true, true, false), "NO_COLOR wins");
        assert!(!colour_allowed(true, false, true), "TERM=dumb wins");
    }
}
