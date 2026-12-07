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
//! `--quiet` keeps stderr for errors only; a conversation prints one short
//! stats line per reply; `--stats json` prints one JSON object instead.
//!
//! No Markdown rendering, wrapping or alternate screen: the terminal shows the
//! same bytes as a redirect.

use std::io::{IsTerminal, Write};
use std::sync::atomic::{AtomicBool, Ordering};
use std::time::Instant;

use crate::human;

/// Dim rather than a colour, to suit light and dark themes.
const DIM: &str = "\x1b[2m";
const RESET: &str = "\x1b[0m";

/// Set by `--quiet`: warnings and notices are dropped, errors still print.
static QUIET: AtomicBool = AtomicBool::new(false);

/// Silences warnings and notices for the rest of the process.
pub fn set_quiet(quiet: bool) {
    QUIET.store(quiet, Ordering::Relaxed);
}

fn quiet() -> bool {
    QUIET.load(Ordering::Relaxed)
}

/// How the statistics after a reply are shown.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Stats {
    /// The table on a terminal, the `Stats:` line otherwise.
    Full,
    /// One short line, for a conversation.
    Line,
    /// One JSON object on stderr.
    Json,
    /// Nothing.
    Off,
}

/// Formats and routes everything `run` prints.
pub struct Output {
    colour: bool,
    stats: Stats,
    /// Thinking goes unprinted; only the answer shows.
    hide_thinking: bool,
    /// Framing tokens to strip, for example: `<|message_model|>`.
    framing: Vec<String>,
    /// When the thinking block opened.
    thinking: Option<Instant>,
    /// Tokens in the open thinking block, for its status line.
    thinking_tokens: usize,
    /// Thinking tokens across the turn. Closing a block leaves this alone,
    /// because the turn closes any open block before the summary reads it.
    thought_total: usize,
    /// Whether any answer text has been printed yet.
    answered: bool,
    /// Optional filter that hides raw tool-call markup from stdout.
    tool_filter: Option<mantle_app::tools::parse::ToolStreamFilter>,
}

impl Output {
    pub fn detect() -> Self {
        // Styled output goes to stderr, so check stderr.
        let stderr_tty = std::io::stderr().is_terminal();
        Self {
            colour: colour_allowed(stderr_tty, no_color(), term_dumb()),
            stats: Stats::Full,
            hide_thinking: quiet(),
            framing: Vec::new(),
            thinking: None,
            thinking_tokens: 0,
            thought_total: 0,
            answered: false,
            tool_filter: None,
        }
    }

    /// Suppresses raw tool-call markup on stdout while keeping prose streaming.
    pub fn with_tool_filter(mut self, enabled: bool) -> Self {
        self.tool_filter = enabled.then(mantle_app::tools::parse::ToolStreamFilter::new);
        self
    }

    /// True if any answer text was written to stdout during this turn.
    pub fn has_answered(&self) -> bool {
        self.answered
    }

    /// Sets the framing tokens to strip from the answer.
    pub fn with_framing(mut self, framing: Vec<String>) -> Self {
        self.framing = framing;
        self
    }

    /// Sets how statistics are shown. `--quiet` overrides it.
    pub fn with_stats(mut self, stats: Stats) -> Self {
        self.stats = if quiet() { Stats::Off } else { stats };
        self
    }

    /// `text` with every framing token removed.
    pub fn unframed<'a>(&self, text: &'a str) -> std::borrow::Cow<'a, str> {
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
        if let Some(filter) = self.tool_filter.as_mut() {
            let safe = filter.push(&text);
            self.write_answer(&safe);
        } else {
            self.write_answer(&text);
        }
    }

    /// Flushes any tail held back by the tool-call stream filter.
    pub fn finish_content(&mut self) {
        if let Some(filter) = self.tool_filter.as_mut() {
            let tail = filter.flush();
            self.write_answer(&tail);
        }
    }

    fn write_answer(&mut self, text: &str) {
        // Blank lines a model leaves after its thinking block are not answer.
        let text = match self.answered {
            true => text,
            false => text.trim_start_matches(['\n', '\r']),
        };
        if text.is_empty() {
            return;
        }
        self.answered = true;
        print!("{text}");
        let _ = std::io::stdout().flush();
    }

    /// Writes reasoning text to stderr.
    pub fn reasoning(&mut self, text: &str) {
        self.thinking.get_or_insert_with(Instant::now);
        self.thinking_tokens += 1;
        self.thought_total += 1;
        if self.hide_thinking {
            return;
        }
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
        if self.hide_thinking {
            return;
        }
        if let Some(block) = thought_block(tokens, started.elapsed().as_secs_f64()) {
            let _ = write!(std::io::stderr(), "{block}");
            let _ = std::io::stderr().flush();
        }
    }

    /// Prints the run statistics to stderr, in the chosen form. `model` and
    /// `seed` go into the JSON form.
    pub fn summary(&self, summary: &RunSummary, model: &str, seed: i64) {
        let text = match (self.stats, self.colour) {
            (Stats::Off, _) => return,
            (Stats::Json, _) => format!("{}\n", summary_json(summary, model, seed)),
            (Stats::Line, true) => format!("{DIM}  {}{RESET}\n", summary_line(summary)),
            (Stats::Line, false) => format!("  {}\n", summary_line(summary)),
            (Stats::Full, true) => {
                let block = format!("{}\n{}", rule(), render_summary(summary, true));
                format!("\n{}{}{RESET}\n", DIM, block.trim_end())
            }
            (Stats::Full, false) => render_summary(summary, false),
        };
        let _ = write!(std::io::stderr(), "{text}");
        let _ = std::io::stderr().flush();
    }

    /// Thinking tokens this turn, whether or not the block has closed. An
    /// `Output` lives for one turn.
    pub fn thought_tokens(&self) -> usize {
        self.thought_total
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

/// Prints `styled` on a terminal, `plain` otherwise, unless `--quiet`.
fn emit(styled: &str, plain: &str) {
    if quiet() {
        return;
    }
    let mut stderr = std::io::stderr();
    let line = match colour_allowed(stderr.is_terminal(), no_color(), term_dumb()) {
        true => styled,
        false => plain,
    };
    let _ = writeln!(stderr, "{line}");
}

/// Prints a dim note to stderr, unless `--quiet`.
pub fn notice(text: &str) {
    emit(&format!("{DIM}{text}{RESET}"), text);
}

/// Prints a warning to stderr in dim amber, unless `--quiet`.
pub fn warning(text: &str) {
    emit(
        &format!("\x1b[2;33m  ! {text}\x1b[0m"),
        &format!("warning: {text}"),
    );
}

/// Prints a tool invocation line to stderr, unless `--quiet`.
pub fn tool_call(summary: &str) {
    emit(
        &format!("{DIM}  ⚙ {summary}{RESET}"),
        &format!("tool: {summary}"),
    );
}

/// Prints a tool outcome line to stderr, unless `--quiet`.
pub fn tool_result(name: &str, brief: &str, is_error: bool) {
    if is_error {
        emit(
            &format!("\x1b[2;33m  ✗ {name} · {brief}\x1b[0m"),
            &format!("tool {name} error: {brief}"),
        );
    } else {
        emit(
            &format!("{DIM}  ✓ {name} · {brief}{RESET}"),
            &format!("tool {name}: {brief}"),
        );
    }
}

/// Prompts on stderr to confirm running a tool call (`--confirm`).
pub fn confirm_tool(summary: &str) -> bool {
    let mut stderr = std::io::stderr();
    let _ = write!(stderr, "  ⚙ {summary} — run? [y/N] ");
    let _ = stderr.flush();
    let mut line = String::new();
    let read_ok = std::fs::File::open("/dev/tty")
        .ok()
        .and_then(|tty| {
            let mut reader = std::io::BufReader::new(tty);
            std::io::BufRead::read_line(&mut reader, &mut line).ok()
        })
        .or_else(|| std::io::stdin().read_line(&mut line).ok())
        .is_some();
    if !read_ok {
        return false;
    }
    matches!(line.trim().to_ascii_lowercase().as_str(), "y" | "yes")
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
    /// The context limit, 0 when unknown.
    pub context_limit: usize,
    /// Why the reply ended: `eos`, `length`, `context` or `cancelled`.
    pub stop: &'static str,
}

/// One line for a conversation: speed, size, time and how full the context
/// is. The stop reason shows only when it was not the model's own choice.
pub fn summary_line(summary: &RunSummary) -> String {
    let mut parts = vec![
        human::rate(summary.gen_tps),
        format!("{} tok", human::count(summary.gen_tokens)),
        human::duration(summary.total_secs),
    ];
    parts.push(match summary.context_limit {
        0 => format!("ctx {}", summary.context),
        limit => format!("ctx {}/{limit}", summary.context),
    });
    if summary.stop != "eos" {
        parts.push(format!("stopped: {}", summary.stop));
    }
    parts.join(" · ")
}

/// The statistics as one JSON object, for tools.
pub fn summary_json(summary: &RunSummary, model: &str, seed: i64) -> String {
    serde_json::json!({
        "model": model,
        "seed": seed,
        "stop": summary.stop,
        "prompt_tokens": summary.prompt_tokens,
        "prompt_seconds": summary.prompt_secs,
        "prompt_tps": summary.prompt_tps,
        "generated_tokens": summary.gen_tokens,
        "thought_tokens": summary.thought_tokens,
        "generate_seconds": summary.gen_secs,
        "generate_tps": summary.gen_tps,
        "total_seconds": summary.total_secs,
        "context": summary.context,
        "context_limit": summary.context_limit,
    })
    .to_string()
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
        context_limit,
        stop,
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
            match context_limit {
                0 => format!("{} tok", human::count(context)),
                limit => format!("{} / {limit} tok", human::count(context)),
            },
            match stop {
                "eos" => String::new(),
                other => format!("stopped: {other}"),
            },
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
            context_limit: 0,
            stop: "eos",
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
    fn the_thought_count_survives_the_block_closing() {
        let mut output = Output::detect();
        output.hide_thinking = true;
        assert_eq!(output.thought_tokens(), 0);
        for _ in 0..3 {
            output.reasoning("step");
        }
        output.end_thinking();
        assert_eq!(
            output.thought_tokens(),
            3,
            "the turn closes the block first"
        );
        output.reasoning("again");
        output.end_thinking();
        assert_eq!(output.thought_tokens(), 4, "every block in the turn counts");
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
    fn the_conversation_line_shows_the_stop_only_when_it_was_not_eos() {
        let mut summary = sample();
        summary.context_limit = 4096;
        assert_eq!(
            summary_line(&summary),
            "61.8 tok/s · 1649 tok · 26.8s · ctx 1664/4096"
        );
        summary.stop = "length";
        assert!(summary_line(&summary).ends_with(" · stopped: length"));
    }

    #[test]
    fn the_json_summary_names_the_model_seed_and_stop() {
        let json: serde_json::Value =
            serde_json::from_str(&summary_json(&sample(), "m.k4", 42)).expect("valid JSON");
        assert_eq!(json["model"], "m.k4");
        assert_eq!(json["seed"], 42);
        assert_eq!(json["stop"], "eos");
        assert_eq!(json["generated_tokens"], 1649);
    }

    #[test]
    fn no_row_ends_in_padding() {
        for line in render_summary(&sample(), true).lines() {
            assert_eq!(line, line.trim_end(), "trailing space in {line:?}");
        }
    }
}
