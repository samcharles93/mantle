//! Where a run's output goes, and what it looks like there.
//!
//! One decision, made once at startup from `stdout.is_terminal()`, separates the
//! answer from everything else:
//!
//! | | thinking, diagnostics, stats | the answer |
//! | --- | --- | --- |
//! | interactive | stdout, styled | stdout, styled |
//! | piped or redirected | **stderr** | stdout, plain Markdown, no ANSI |
//!
//! So `mantle run ... > essay.md` and `mantle run ... | wl-copy` carry the answer
//! and nothing else, with no `--raw` or `--no-stats` flag to remember. Reasoning
//! deltas arrive already separated from content by the decoding crate.

use std::io::{IsTerminal, Write};
use std::time::Instant;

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
}

/// Everything printed for one run, and where each kind of it belongs.
///
/// Constructed once, from the terminal check, so the streams cannot disagree
/// with the styling: a run either has a terminal to decorate or a stdout worth
/// keeping clean, never both.
pub struct Output {
    tty: bool,
    style: ReasoningStyle,
    thinking_started: Option<Instant>,
    thinking_chars: usize,
}

impl Output {
    pub fn detect() -> Self {
        let tty = std::io::stdout().is_terminal();
        Self {
            tty,
            style: ReasoningStyle::new(tty && colour_allowed(tty, no_color(), term_dumb())),
            thinking_started: None,
            thinking_chars: 0,
        }
    }

    /// The answer. Always stdout, never styled.
    pub fn content(&self, text: &str) {
        print!("{text}");
    }

    /// A reasoning delta: a styled live preview on a terminal, raw text on
    /// stderr when stdout is redirected.
    pub fn reasoning(&mut self, text: &str) {
        self.thinking_started.get_or_insert_with(Instant::now);
        self.thinking_chars += text.chars().count();
        if self.tty {
            print!("{}", self.style.render(DeltaKind::Reasoning, text));
            let _ = std::io::stdout().flush();
        } else {
            let _ = std::io::stderr().write_all(text.as_bytes());
            let _ = std::io::stderr().flush();
        }
    }

    /// Closes the block: the marker, then a one-line summary of what it cost.
    pub fn end_thinking(&mut self) {
        let Some(started) = self.thinking_started.take() else {
            return;
        };
        print!("{}", self.style.render(DeltaKind::Content, ""));
        if self.tty {
            let secs = started.elapsed().as_secs_f64();
            println!(
                "{REASONING}[thought {} chars in {secs:.1} s]{RESET}",
                self.thinking_chars
            );
        }
        self.thinking_chars = 0;
    }

    /// The run's figures: a rule and a dim table on a terminal, the plain line on
    /// stderr when stdout is redirected.
    pub fn summary(&self, summary: &RunSummary) {
        let text = render_summary(summary, self.tty && self.style.enabled());
        if self.tty {
            print!("{}{text}", rule());
        } else {
            eprint!("{text}");
        }
    }
}

/// A line that is not part of the answer: the token echo, progress notes.
///
/// Kept as a free function because it is called before a run's [`Output`] exists,
/// and two `Output`s could disagree about the terminal.
pub fn diagnostic(text: &str) {
    if std::io::stdout().is_terminal() {
        println!("{text}");
    } else {
        eprintln!("{text}");
    }
}

/// A horizontal rule above the footer, so it does not read as part of the answer.
fn rule() -> String {
    format!("{REASONING}{}{RESET}\n", "─".repeat(58))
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

/// `NO_COLOR` set to anything non-empty.
fn no_color() -> bool {
    std::env::var_os("NO_COLOR").is_some_and(|value| !value.is_empty())
}

/// `TERM=dumb`, where escape sequences are noise.
fn term_dumb() -> bool {
    std::env::var("TERM").is_ok_and(|term| term == "dumb")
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
        assert_eq!(
            style.render(DeltaKind::Content, ""),
            "",
            "no block to close, so no marker"
        );
    }

    #[test]
    fn disabled_style_is_byte_identical_to_the_old_output() {
        let mut style = ReasoningStyle::new(false);
        assert_eq!(style.render(DeltaKind::Reasoning, "plan"), "plan");
        assert_eq!(style.render(DeltaKind::Content, "answer"), "answer");
        assert_eq!(style.render(DeltaKind::Content, ""), "");
    }

    #[test]
    fn an_empty_content_delta_closes_an_unterminated_block() {
        // What Output::end_thinking does when generation stops mid-thought.
        let mut style = ReasoningStyle::new(true);
        let _ = style.render(DeltaKind::Reasoning, "still planning");
        let closing = style.render(DeltaKind::Content, "");
        assert!(closing.contains("[End thinking]"));
        assert_eq!(
            style.render(DeltaKind::Content, ""),
            "",
            "closing twice adds nothing"
        );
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
