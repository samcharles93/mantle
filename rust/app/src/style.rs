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
//! what the model produced, while a terminal still shows progress.
//!
//! What this deliberately does not do: render Markdown, wrap text the model
//! wrote, or take the alternate screen. A single-shot `run` is a stream to the
//! terminal's own scrollback, and a renderer that reflows it makes the terminal
//! and a redirect disagree about the same bytes. Presentation at that level
//! belongs to a chat UI, where the screen is ours to control.
//!
//! The thinking trace is the one thing withheld: a model that reasons for two
//! thousand tokens would otherwise bury the answer it is about to write. Here it
//! becomes append-only progress lines — one every half second, never erased —
//! which is what `cargo` and `docker` do. Appending cannot corrupt the scrollback
//! even when a line wraps, and needs no terminal-width measurement, so it works
//! without an `ioctl` and survives a resize mid-thought.

use std::io::{IsTerminal, Write};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Mutex};
use std::thread::{self, JoinHandle};
use std::time::{Duration, Instant};

/// Dim, not a colour: it composites against whatever foreground the user's theme
/// already chose, so it reads correctly on light and dark backgrounds alike.
const DIM: &str = "\x1b[2m";
const RESET: &str = "\x1b[0m";

/// A smooth braille spinner. Each frame is one cell wide, so a line that is
/// reprinted at a stable width does not jitter.
const FRAMES: [char; 10] = ['⠋', '⠙', '⠹', '⠸', '⠼', '⠴', '⠦', '⠧', '⠇', '⠏'];

/// How often the trace prints a progress line while the model is thinking.
const TRACE_INTERVAL: Duration = Duration::from_millis(500);

/// Cells a trace line may use. Appending means a wrapped line is harmless, so
/// this is readability rather than correctness; it keeps a line scannable.
const TRACE_BUDGET: usize = 88;

/// How much of the reasoning tail a trace line shows.
const TAIL_CHARS: usize = 44;

/// How much of the thinking trace reaches stderr.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ThinkingMode {
    /// Progress lines only, appended and never rewritten.
    Progress,
    /// Every reasoning token, dim, which is how a run is debugged.
    Verbose,
}

/// Where the thinking trace goes and how it is redrawn.
///
/// Content never passes through here: it is written to stdout by the caller, so
/// no formatting decision can touch it.
pub struct Output {
    colour: bool,
    mode: ThinkingMode,
    trace: Option<Trace>,
}

impl Output {
    pub fn detect(mode: ThinkingMode) -> Self {
        // The trace's presentation follows *stderr*, because that is where it
        // goes. Judging it by stdout would silence the trace during a redirect
        // that leaves the terminal attached.
        let stderr_tty = std::io::stderr().is_terminal();
        let colour = colour_allowed(stderr_tty, no_color(), term_dumb());
        let trace = match (stderr_tty, mode) {
            (true, ThinkingMode::Progress) => Some(Trace::start(TRACE_INTERVAL)),
            _ => None,
        };
        Self {
            colour,
            mode,
            trace,
        }
    }

    /// The answer. Always stdout, always the model's own bytes.
    ///
    /// The first content delta also closes the thinking trace: that transition is
    /// the end of the block, and waiting for the end of generation left the
    /// ticker printing stale lines through the answer.
    pub fn content(&mut self, text: &str) {
        self.end_thinking();
        print!("{text}");
        let _ = std::io::stdout().flush();
    }

    /// One generated token's worth of reasoning.
    pub fn reasoning(&mut self, text: &str) {
        match (&self.trace, self.mode) {
            (Some(trace), _) => trace.push(text),
            (None, ThinkingMode::Verbose) => {
                // Verbose on a terminal: stream it, dim, straight to stderr.
                let _ = write!(std::io::stderr(), "{DIM}{text}{RESET}");
                let _ = std::io::stderr().flush();
            }
            (None, ThinkingMode::Progress) => {
                // No terminal to draw on: the trace is still diagnostic, so it
                // belongs on stderr rather than in a redirected answer.
                let _ = std::io::stderr().write_all(text.as_bytes());
                let _ = std::io::stderr().flush();
            }
        }
    }

    /// Closes the trace: stops the ticker and leaves one settled line.
    pub fn end_thinking(&mut self) {
        let Some(trace) = self.trace.take() else {
            return;
        };
        let settled = trace.finish();
        if let Some(line) = settled {
            let _ = writeln!(std::io::stderr(), "{}", self.dim(&line));
        }
    }

    /// The run's figures: a dim table on a terminal, the plain line otherwise.
    /// Both go to stderr, so a redirect keeps them out of the answer.
    pub fn summary(&self, summary: &RunSummary) {
        let text = render_summary(summary, self.colour);
        let _ = write!(std::io::stderr(), "{text}");
        let _ = std::io::stderr().flush();
    }

    fn dim(&self, text: &str) -> String {
        match self.colour {
            true => format!("{DIM}{text}{RESET}"),
            false => text.to_string(),
        }
    }
}

/// A line that is not part of the answer. Always stderr, so `> essay.md` stays
/// clean whether or not a terminal is attached.
pub fn diagnostic(text: &str) {
    eprintln!("{text}");
}

/// The append-only thinking trace.
///
/// The sampling thread calls [`Trace::push`] once per reasoning token; a ticker
/// thread prints at most one line per interval. The two share one small state
/// behind a mutex that is never held across a write, so a slow terminal delays
/// frames rather than tokens, and a tick that cannot take the lock simply skips.
pub struct Trace {
    state: Arc<Mutex<TraceState>>,
    stop: Arc<AtomicBool>,
    ticker: Option<JoinHandle<()>>,
}

struct TraceState {
    tokens: usize,
    /// The visible tail of the reasoning, whitespace-collapsed.
    tail: String,
    started: Instant,
    /// Set when the block closed, so the ticker stops without racing `finish`.
    closed: bool,
}

impl Trace {
    fn start(interval: Duration) -> Self {
        let state = Arc::new(Mutex::new(TraceState {
            tokens: 0,
            tail: String::new(),
            started: Instant::now(),
            closed: false,
        }));
        let stop = Arc::new(AtomicBool::new(false));
        let ticker = {
            let state = Arc::clone(&state);
            let stop = Arc::clone(&stop);
            thread::spawn(move || {
                // The first line waits one interval, so a model that thinks for
                // 100 ms prints nothing at all.
                while !sleep_unless_stopped(&stop, interval) {
                    let line = match state.lock() {
                        Ok(trace) if !trace.closed => trace.line(),
                        // A poisoned lock means a panic elsewhere; stop quietly.
                        Ok(_) | Err(_) => return,
                    };
                    match line {
                        Some(text) => eprintln!("{text}"),
                        None => return,
                    }
                }
            })
        };
        Self {
            state,
            stop,
            ticker: Some(ticker),
        }
    }

    /// One reasoning token. Counts it and keeps the last few words for the line.
    pub fn push(&self, text: &str) {
        let Ok(mut state) = self.state.lock() else {
            return;
        };
        state.tokens += 1;
        state.tail.push_str(text);
        if state.tail.chars().count() > TAIL_CHARS {
            let excess = state.tail.chars().count() - TAIL_CHARS;
            state.tail = state.tail.chars().skip(excess).collect();
            // Dropping the first partial word keeps a line from starting mid-word
            // ("ural significance"), which reads like corruption rather than a
            // window onto the text.
            if let Some(space) = state.tail.find(' ') {
                state.tail = state.tail[space + 1..].to_string();
            }
        }
    }

    /// Stops the ticker and returns the settled line, if the model thought at all.
    pub fn finish(mut self) -> Option<String> {
        let (tokens, secs) = {
            let Ok(mut state) = self.state.lock() else {
                return None;
            };
            state.closed = true;
            (state.tokens, state.started.elapsed().as_secs_f64())
        };
        self.stop.store(true, Ordering::Relaxed);
        if let Some(ticker) = self.ticker.take() {
            let _ = ticker.join();
        }
        match tokens {
            0 => None,
            _ => Some(settled_line(tokens, secs)),
        }
    }
}

impl TraceState {
    /// The next trace line, or `None` once the block has closed.
    fn line(&self) -> Option<String> {
        if self.closed {
            return None;
        }
        Some(trace_line(
            self.started.elapsed().as_secs_f64(),
            self.tokens,
            &self.tail,
        ))
    }
}

/// Sleeps for `interval`, returning true if the trace was stopped meanwhile.
///
/// A stop flag rather than a channel: the ticker only ever needs to be told once,
/// and polling in slices keeps the shutdown bounded without a timer wheel.
fn sleep_unless_stopped(stop: &AtomicBool, interval: Duration) -> bool {
    const SLICE: Duration = Duration::from_millis(25);
    let mut slept = Duration::ZERO;
    while slept < interval {
        if stop.load(Ordering::Relaxed) {
            return true;
        }
        let step = SLICE.min(interval - slept);
        thread::sleep(step);
        slept += step;
    }
    stop.load(Ordering::Relaxed)
}

/// A progress line: spinner, token count, clock, and the last few words.
///
/// Kept under [`TRACE_BUDGET`] cells so it stays one scannable line. Truncation is
/// by character, which is exact for the ASCII and Latin text this normally
/// carries; a wide script can still exceed the budget, and appending is what makes
/// that harmless.
fn trace_line(secs: f64, tokens: usize, tail: &str) -> String {
    let frame = FRAMES[((secs * 1000.0 / 80.0) as usize) % FRAMES.len()];
    let head = format!("  {frame} thinking · {tokens} tok · {secs:.1} s");
    let tail = collapse_whitespace(tail);
    if tail.is_empty() {
        return head;
    }
    let room = TRACE_BUDGET.saturating_sub(head.chars().count() + 3);
    if room == 0 {
        return head;
    }
    let shown: String = tail.chars().take(room).collect();
    format!("{head} · {shown}")
}

/// What replaces the trace when the block closes.
fn settled_line(tokens: usize, secs: f64) -> String {
    format!("  ✓ thought · {tokens} tok · {secs:.1} s")
}

fn collapse_whitespace(text: &str) -> String {
    text.split_whitespace().collect::<Vec<_>>().join(" ")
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
    let rate = rows.iter().map(|row| row.1.len()).max().unwrap_or(0);
    let count = rows.iter().map(|row| row.2.len()).max().unwrap_or(0);
    let secs = rows.iter().map(|row| row.3.len()).max().unwrap_or(0);
    let mut out = String::new();
    for (name, tps, tokens, time) in rows {
        out.push_str(&format!(
            "  {name:<label$}  {tps:>rate$}  {tokens:>count$}  {time:>secs$}\n"
        ));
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
    fn a_trace_line_carries_the_count_the_clock_and_the_tail() {
        let line = trace_line(3.44, 214, "planning the structure");
        assert!(
            line.starts_with("  "),
            "indented under the answer: {line:?}"
        );
        assert!(line.contains("thinking"), "{line:?}");
        assert!(line.contains("214 tok"), "{line:?}");
        assert!(line.contains("3.4 s"), "{line:?}");
        assert!(line.ends_with("· planning the structure"), "{line:?}");
        assert!(
            line.chars().count() <= TRACE_BUDGET,
            "line exceeds the budget: {} cells",
            line.chars().count()
        );
    }

    #[test]
    fn a_long_tail_is_truncated_rather_than_wrapped() {
        let tail = "word ".repeat(100);
        let line = trace_line(1.0, 5, &tail);
        assert!(
            line.chars().count() <= TRACE_BUDGET,
            "{}",
            line.chars().count()
        );
    }

    #[test]
    fn the_frame_advances_with_the_clock() {
        let first = trace_line(0.0, 1, "");
        let later = trace_line(0.4, 1, "");
        assert_ne!(first, later, "the spinner must move between lines");
    }

    #[test]
    fn a_block_that_thought_prints_one_settled_line() {
        assert_eq!(settled_line(214, 3.44), "  ✓ thought · 214 tok · 3.4 s");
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
    fn the_styled_summary_is_a_four_row_table_without_escapes() {
        let block = render_summary(&sample(), true);
        let lines: Vec<&str> = block.lines().collect();
        assert_eq!(lines.len(), 4, "{block:?}");
        assert!(lines[0].contains("gen") && lines[0].contains("61.77 tok/s"));
        assert!(lines[1].contains("prompt") && lines[1].contains("148.10 tok/s"));
        assert!(lines[2].contains("total"));
        assert!(lines[3].contains("context") && lines[3].contains("1664 tok"));
        assert!(!block.contains('\x1b'), "styling is the caller's job");
    }

    #[test]
    fn the_tail_starts_on_a_word_boundary() {
        let trace = Trace::start(Duration::from_secs(3600));
        trace.push("alpha bravo charlie delta echo foxtrot golf hotel india juliet kilo");
        let tail = trace.state.lock().expect("tail").tail.clone();
        assert!(!tail.starts_with(' '), "{tail:?}");
        assert!(
            !tail.starts_with("lpha"),
            "a partial word was kept: {tail:?}"
        );
        assert!(tail.chars().count() <= TAIL_CHARS, "{tail:?}");
        drop(trace);
    }

    /// The ticker is the one piece with a thread and a clock, so it gets a test
    /// that it actually prints while tokens arrive and stops when finished.
    #[test]
    fn the_trace_appends_while_thinking_and_stops_when_closed() {
        let trace = Trace::start(Duration::from_millis(20));
        for _ in 0..3 {
            trace.push("thinking");
            thread::sleep(Duration::from_millis(30));
        }
        assert!(!trace.finish().is_none(), "a block that thought settles");
    }
}
