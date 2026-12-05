//! Output routing and styling for `run`.
//!
//! The answer goes to stdout unchanged. Everything else goes to stderr, styled
//! only when stderr is a terminal:
//!
//! | | stream | interactive | piped or redirected |
//! | --- | --- | --- | --- |
//! | the answer | stdout | the model's bytes | the model's bytes |
//! | thinking, diagnostics, stats | stderr | dim, live | plain |
//!
//! Reasoning ends with a status line showing its token count and time.
//!
//! No Markdown rendering, wrapping or alternate screen: the terminal shows the
//! same bytes as a redirect.

use std::io::{IsTerminal, Write};
use std::time::Instant;

use crate::human;

/// Dim rather than a colour, to suit light and dark themes.
const DIM: &str = "\x1b[2m";
const RESET: &str = "\x1b[0m";

/// Formats and routes everything `run` prints.
pub struct Output {
    colour: bool,
    /// Framing tokens to strip, for example: `<|message_model|>`.
    framing: Vec<String>,
    /// When the thinking block opened.
    thinking: Option<Instant>,
    thinking_tokens: usize,
}

impl Output {
    pub fn detect() -> Self {
        // Styled output goes to stderr, so check stderr.
        let stderr_tty = std::io::stderr().is_terminal();
        Self {
            colour: colour_allowed(stderr_tty, no_color(), term_dumb()),
            framing: Vec::new(),
            thinking: None,
            thinking_tokens: 0,
        }
    }

    /// Sets the framing tokens to strip from the answer.
    pub fn with_framing(mut self, framing: Vec<String>) -> Self {
        self.framing = framing;
        self
    }

    /// `text` with every framing token removed.
    fn unframed<'a>(&self, text: &'a str) -> std::borrow::Cow<'a, str> {
        if self.framing.is_empty()
            || !self
                .framing
                .iter()
                .any(|token| text.contains(token.as_str()))
        {
            return std::borrow::Cow::Borrowed(text);
        }
        let mut cleaned = text.to_string();
        for token in &self.framing {
            if cleaned.contains(token.as_str()) {
                cleaned = cleaned.replace(token.as_str(), "");
            }
        }
        std::borrow::Cow::Owned(cleaned)
    }

    /// Writes answer text to stdout, minus framing tokens. The first call
    /// closes the thinking block.
    pub fn content(&mut self, text: &str) {
        self.end_thinking();
        let text = self.unframed(text);
        print!("{text}");
        let _ = std::io::stdout().flush();
    }

    /// Writes reasoning text to stderr.
    pub fn reasoning(&mut self, text: &str) {
        self.thinking.get_or_insert_with(Instant::now);
        self.thinking_tokens += 1;
        let text = self.unframed(text);
        let mut err = std::io::stderr();
        let _ = match self.colour {
            true => write!(err, "{DIM}{text}{RESET}"),
            false => write!(err, "{text}"),
        };
        let _ = err.flush();
    }

    /// Closes the thinking block with a status line.
    pub fn end_thinking(&mut self) {
        let Some(started) = self.thinking.take() else {
            return;
        };
        let tokens = std::mem::take(&mut self.thinking_tokens);
        if let Some(block) = thought_block(tokens, started.elapsed().as_secs_f64()) {
            let _ = write!(std::io::stderr(), "{block}");
            let _ = std::io::stderr().flush();
        }
    }

    /// Prints the run statistics to stderr.
    pub fn summary(&self, summary: &RunSummary) {
        // Separate the statistics from the answer.
        let text = match self.colour {
            true => {
                let block = format!("{}\n{}", rule(), render_summary(summary, true));
                format!("\n{}{}{RESET}\n", DIM, block.trim_end())
            }
            false => render_summary(summary, false),
        };
        let _ = write!(std::io::stderr(), "{text}");
        let _ = std::io::stderr().flush();
    }

    /// Thinking tokens so far; zero once the block has closed.
    pub fn thought_tokens(&self) -> usize {
        self.thinking_tokens
    }
}

/// Returns the status line that closes a thinking block, or `None` if the
/// model did not think.
fn thought_block(tokens: usize, secs: f64) -> Option<String> {
    match tokens {
        0 => None,
        _ => Some(format!(
            "\n  ✓ thought · {} tok · {}\n\n",
            human::count(tokens),
            human::duration(secs)
        )),
    }
}

/// Prints a non-answer line to stderr.
pub fn diagnostic(text: &str) {
    eprintln!("{text}");
}

/// Prints a warning to stderr in dim amber.
pub fn warning(text: &str) {
    let mut stderr = std::io::stderr();
    if colour_allowed(stderr.is_terminal(), no_color(), term_dumb()) {
        let _ = writeln!(stderr, "\x1b[2;33m  ! {text}\x1b[0m");
    } else {
        let _ = writeln!(stderr, "warning: {text}");
    }
}

/// A horizontal rule above the footer.
fn rule() -> String {
    "─".repeat(58)
}

/// Statistics for one run.
pub struct RunSummary {
    pub gen_tps: f64,
    pub gen_tokens: usize,
    pub gen_secs: f64,
    pub prompt_tps: f64,
    pub prompt_tokens: usize,
    pub prompt_secs: f64,
    pub total_secs: f64,
    pub context: usize,
    /// Tokens used by the thinking block. Already counted inside `gen_tokens`.
    pub thought_tokens: usize,
}

/// Formats the run statistics: one line when plain, a table when styled.
/// `scripts/extract_model_output.sh` parses the plain form.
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
        thought_tokens,
    } = *summary;
    if !colour {
        return format!(
            "Stats: {gen_tps:.2} gen TPS ({gen_tokens} tokens in {gen_secs:.2}s), \
             {prompt_tps:.2} prompt TPS ({prompt_tokens} tokens in {prompt_secs:.2}s), \
             total {total_secs:.2}s, context {context}\n"
        );
    }
    // `generate` includes thinking tokens. `context` is prompt plus generated
    // tokens.
    let generate = if thought_tokens > 0 {
        (
            "generate",
            human::rate(gen_tps),
            format!("{} tok", human::count(gen_tokens)),
            format!(
                "{} incl {} think",
                human::duration(gen_secs),
                human::count(thought_tokens)
            ),
        )
    } else {
        (
            "generate",
            human::rate(gen_tps),
            format!("{} tok", human::count(gen_tokens)),
            human::duration(gen_secs),
        )
    };
    let rows = [
        (
            "prefill",
            human::rate(prompt_tps),
            format!("{} tok", human::count(prompt_tokens)),
            format!("{} to first token", human::duration(prompt_secs)),
        ),
        generate,
        (
            "wall",
            String::new(),
            String::new(),
            format!("{} total", human::duration(total_secs)),
        ),
        (
            "context",
            String::new(),
            format!("{} tok", human::count(context)),
            String::new(),
        ),
    ];
    let label = rows.iter().map(|row| row.0.len()).max().unwrap_or(0);
    let rate = rows.iter().map(|row| row.1.len()).max().unwrap_or(0);
    let count = rows.iter().map(|row| row.2.len()).max().unwrap_or(0);
    let secs_width = rows.iter().map(|row| row.3.len()).max().unwrap_or(0);
    let mut out = String::new();
    for (name, tps, tokens, time) in rows {
        // Trailing padding on a row with no time is noise in a terminal.
        let line = format!("  {name:<label$}  {tps:>rate$}  {tokens:>count$}  {time:>secs_width$}");
        out.push_str(line.trim_end());
        out.push('\n');
    }
    out
}

/// Styling needs a terminal, with neither `NO_COLOR` nor `TERM=dumb` set.
fn colour_allowed(is_terminal: bool, no_color: bool, term_dumb: bool) -> bool {
    is_terminal && !no_color && !term_dumb
}

fn no_color() -> bool {
    std::env::var_os("NO_COLOR").is_some_and(|value| !value.is_empty())
}

fn term_dumb() -> bool {
    std::env::var("TERM").is_ok_and(|term| term == "dumb")
}

#[cfg(test)]
mod tests {
    use super::*;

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
            thought_tokens: 358,
        }
    }

    #[test]
    fn colour_needs_a_terminal_and_no_opt_out() {
        assert!(colour_allowed(true, false, false));
        assert!(!colour_allowed(false, false, false), "a pipe stays plain");
        assert!(!colour_allowed(true, true, false), "NO_COLOR wins");
        assert!(!colour_allowed(true, false, true), "TERM=dumb wins");
    }

    #[test]
    fn the_state_line_is_separated_on_both_sides() {
        let block = thought_block(358, 4.14).expect("a block that thought");
        assert_eq!(block, "\n  ✓ thought · 358 tok · 4.14s\n\n");
        assert!(block.starts_with('\n') && block.ends_with("\n\n"));
    }

    #[test]
    fn a_block_that_did_not_think_reports_nothing() {
        assert_eq!(thought_block(0, 0.0), None);
    }

    #[test]
    fn the_plain_summary_keeps_the_line_the_logs_parse() {
        assert_eq!(
            render_summary(&sample(), false),
            "Stats: 61.77 gen TPS (1649 tokens in 26.69s), 148.10 prompt TPS (15 tokens in 0.10s), \
             total 26.80s, context 1664\n"
        );
    }

    #[test]
    fn the_styled_summary_labels_what_each_row_counts() {
        let block = render_summary(&sample(), true);
        let lines: Vec<&str> = block.lines().collect();
        assert_eq!(lines.len(), 4, "{block:?}");
        assert!(
            lines[0].contains("prefill") && lines[0].contains("to first token"),
            "{:?}",
            lines[0]
        );
        assert!(
            lines[1].contains("generate") && lines[1].contains("incl 358 think"),
            "the generate row must reconcile with the thought count: {:?}",
            lines[1]
        );
        assert!(
            lines[0].contains("148.1 tok/s"),
            "rates carry their unit and their scale: {:?}",
            lines[0]
        );
        assert!(
            lines[0].contains("100ms to first token"),
            "durations read the way every other command prints them: {:?}",
            lines[0]
        );
        assert!(lines[2].contains("wall") && lines[2].contains("total"));
        assert!(
            lines[3].contains("context") && lines[3].contains("1664 tok"),
            "a four-digit count stays exact: {:?}",
            lines[3]
        );
        assert!(!block.contains('\x1b'), "styling is the caller's job");
    }

    #[test]
    fn a_run_that_never_thought_has_no_thought_note() {
        let mut summary = sample();
        summary.thought_tokens = 0;
        let block = render_summary(&summary, true);
        assert!(!block.contains("think"), "{block:?}");
        assert!(block.contains("generate"), "{block:?}");
    }

    #[test]
    fn no_row_ends_in_padding() {
        for line in render_summary(&sample(), true).lines() {
            assert_eq!(line, line.trim_end(), "trailing space in {line:?}");
        }
    }
}
