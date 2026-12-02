//! Where a run's output goes, and what it looks like there.
//!
//! Two terminals matter, not one. The answer goes to stdout and its bytes are
//! never touched; everything else goes to stderr, and only its *presentation*
//! depends on whether stderr is a terminal:
//!
//! | | stream | interactive | piped or redirected |
//! | --- | --- | --- | --- |
//! | the answer | stdout | the model's bytes | the model's bytes |
//! | thinking, diagnostics, stats | stderr | dim, live | plain |
//!
//! So `mantle run ... > essay.md` and `mantle run ... | wl-copy` carry exactly
//! what the model produced, while a terminal still shows the reasoning.
//!
//! Thinking is shown rather than hidden: it streams dim as the model produces it,
//! because that is the evidence for what the model is doing. What it must not do
//! is run into the answer, so the block closes with a state line between the two,
//! blank lines on either side, carrying the count and the clock once at the end
//! rather than as a running commentary competing with the text.
//!
//! What this deliberately does not do: render Markdown, wrap text the model
//! wrote, or take the alternate screen. A single-shot `run` is a stream to the
//! terminal's own scrollback, and a renderer that reflows it makes the terminal
//! and a redirect disagree about the same bytes.

use std::io::{IsTerminal, Write};
use std::time::Instant;

use crate::human;

/// Dim, not a colour: it composites against whatever foreground the user's theme
/// already chose, so it reads correctly on light and dark backgrounds alike.
const DIM: &str = "\x1b[2m";
const RESET: &str = "\x1b[0m";

/// Everything printed for a run, and where each kind of it belongs.
///
/// Content never passes through here: it is written to stdout by the caller, so
/// no formatting decision can touch it.
pub struct Output {
    colour: bool,
    /// Message-framing tokens to swallow, e.g. Inkling's `<|message_model|>`.
    framing: &'static [&'static str],
    /// Set when the thinking block opens, so its cost is reported once.
    thinking: Option<Instant>,
    thinking_tokens: usize,
}

impl Output {
    pub fn detect() -> Self {
        // The trace's presentation follows *stderr*, because that is where it
        // goes. Judging it by stdout would silence the trace during a redirect
        // that leaves the terminal attached.
        let stderr_tty = std::io::stderr().is_terminal();
        Self {
            colour: colour_allowed(stderr_tty, no_color(), term_dumb()),
            framing: &[],
            thinking: None,
            thinking_tokens: 0,
        }
    }

    /// Tokens the model emits as structure rather than text.
    ///
    /// A family whose template wraps each content block in its own markers would
    /// otherwise spill `<|message_model|><|content_text|>` into the answer.
    pub fn with_framing(mut self, framing: &'static [&'static str]) -> Self {
        self.framing = framing;
        self
    }

    /// `text` with every framing token removed.
    fn unframed<'a>(&self, text: &'a str) -> std::borrow::Cow<'a, str> {
        if self.framing.is_empty() || !self.framing.iter().any(|token| text.contains(token)) {
            return std::borrow::Cow::Borrowed(text);
        }
        let mut cleaned = text.to_string();
        for token in self.framing {
            if cleaned.contains(token) {
                cleaned = cleaned.replace(token, "");
            }
        }
        std::borrow::Cow::Owned(cleaned)
    }

    /// The answer. Always stdout, always the model's own bytes.
    ///
    /// The first content delta also closes the thinking block: that transition is
    /// where the reasoning ends, and waiting for the end of generation left the
    /// state line at the bottom of the answer.
    pub fn content(&mut self, text: &str) {
        self.end_thinking();
        let text = self.unframed(text);
        print!("{text}");
        let _ = std::io::stdout().flush();
    }

    /// One generated token's worth of reasoning, streamed as it arrives.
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

    /// Closes the block: one state line, separated from the thoughts above and
    /// the answer below.
    pub fn end_thinking(&mut self) {
        let Some(started) = self.thinking.take() else {
            return;
        };
        let tokens = std::mem::take(&mut self.thinking_tokens);
        if let Some(block) = thought_block(tokens, started.elapsed().as_secs_f64()) {
            let _ = write!(std::io::stderr(), "{}", self.dim(&block));
            let _ = std::io::stderr().flush();
        }
    }

    /// The run's figures: a dim table on a terminal, the plain line otherwise.
    /// Both go to stderr, so a redirect keeps them out of the answer.
    pub fn summary(&self, summary: &RunSummary) {
        // A blank line and a rule: without them the first row continues the
        // answer's last line, and the figures read as part of the essay.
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

    /// The thinking token count. Zero once the block has closed.
    pub fn thought_tokens(&self) -> usize {
        self.thinking_tokens
    }

    fn dim(&self, text: &str) -> String {
        match self.colour {
            true => format!("{DIM}{text}{RESET}"),
            false => text.to_string(),
        }
    }
}

/// The state line that closes a thinking block, or `None` if the model did not
/// think at all. The blank lines on both sides are what keep it from reading as
/// the last line of the reasoning or the first line of the answer.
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

/// A line that is not part of the answer. Always stderr, so `> essay.md` stays
/// clean whether or not a terminal is attached.
pub fn diagnostic(text: &str) {
    eprintln!("{text}");
}

/// A warning: the run continues, but the caller asked for something the model
/// cannot do exactly as asked. Amber and dim, because it is information rather
/// than a failure, and stderr so it never lands in a redirected answer.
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
    /// Tokens the thinking block used. They are already inside `gen_tokens`.
    pub thought_tokens: usize,
}

/// The run's figures, one line when plain and a small table when styled.
///
/// The plain form is kept byte for byte: `scripts/extract_model_output.sh`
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
        thought_tokens,
    } = *summary;
    if !colour {
        return format!(
            "Stats: {gen_tps:.2} gen TPS ({gen_tokens} tokens in {gen_secs:.2}s), \
             {prompt_tps:.2} prompt TPS ({prompt_tokens} tokens in {prompt_secs:.2}s), \
             total {total_secs:.2}s, context {context}\n"
        );
    }
    // Right-aligned columns read down the rate column, which is the figure a run
    // is compared on. Styling is the caller's job, so this stays plain text.
    //
    // Each label says what it counts. `prefill` and `generate` are the two loops;
    // `generate` covers every decoded token, so when the model thought it is
    // larger than the answer and the note says why, rather than leaving two
    // counters that cannot be reconciled. `wall` is the whole call. `context` is
    // what the cache holds: the prompt plus the generated tokens.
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

/// Whether a terminal gets styling: it must be one, and the user must not have
/// asked for plain output.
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
