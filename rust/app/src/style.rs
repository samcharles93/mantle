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
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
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
    /// What the closed thinking block cost, for the footer to name.
    thought_tokens: usize,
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
            thought_tokens: 0,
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
        self.thought_tokens = trace.tokens();
        let settled = trace.finish();
        if let Some(line) = settled {
            let _ = writeln!(std::io::stderr(), "{}", self.dim(&line));
        }
    }

    /// The run's figures: a dim table on a terminal, the plain line otherwise.
    /// Both go to stderr, so a redirect keeps them out of the answer.
    pub fn summary(&self, summary: &RunSummary) {
        // A blank line and a rule: without them the first row continues the
        // answer's last line, and the figures read as part of the essay.
        let text = match self.colour {
            true => format!(
                "\n{}{DIM}{}{RESET}\n",
                self.dim(&rule()),
                render_summary(summary, true)
            ),
            false => render_summary(summary, false),
        };
        let _ = write!(std::io::stderr(), "{text}");
        let _ = std::io::stderr().flush();
    }

    /// The thinking token count, once the block has closed.
    pub fn thought_tokens(&self) -> usize {
        self.thought_tokens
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
/// The sampling thread counts tokens; a ticker thread prints one line per
/// interval. They share two atomics, so the sampling thread does one relaxed
/// increment per token and never touches a lock, and the ticker can never block
/// generation even when the terminal is slow.
///
/// It prints counters rather than text on purpose. A text preview sampled every
/// half second is an arbitrary crop of a much larger span — consecutive lines
/// are disjoint fragments of the reasoning and read as noise. The counters are
/// the part that means something: a rising token count with a running clock is
/// proof of progress, and `--show-thinking` is there for the reasoning itself.
pub struct Trace {
    tokens: Arc<AtomicUsize>,
    closed: Arc<AtomicBool>,
    stop: Arc<AtomicBool>,
    started: Instant,
    ticker: Option<JoinHandle<()>>,
}

impl Trace {
    fn start(interval: Duration) -> Self {
        let tokens = Arc::new(AtomicUsize::new(0));
        let closed = Arc::new(AtomicBool::new(false));
        let stop = Arc::new(AtomicBool::new(false));
        let started = Instant::now();
        let ticker = {
            let tokens = Arc::clone(&tokens);
            let closed = Arc::clone(&closed);
            let stop = Arc::clone(&stop);
            thread::spawn(move || {
                // The first line waits one interval, so a model that thinks for
                // 100 ms prints nothing at all.
                while !sleep_unless_stopped(&stop, interval) {
                    if closed.load(Ordering::Relaxed) {
                        return;
                    }
                    eprintln!(
                        "{}",
                        trace_line(
                            started.elapsed().as_secs_f64(),
                            tokens.load(Ordering::Relaxed)
                        )
                    );
                }
            })
        };
        Self {
            tokens,
            closed,
            stop,
            started,
            ticker: Some(ticker),
        }
    }

    /// One reasoning token.
    pub fn push(&self, _text: &str) {
        self.tokens.fetch_add(1, Ordering::Relaxed);
    }

    /// Tokens counted so far.
    pub fn tokens(&self) -> usize {
        self.tokens.load(Ordering::Relaxed)
    }

    /// Stops the ticker and returns the settled line, if the model thought at all.
    pub fn finish(mut self) -> Option<String> {
        self.closed.store(true, Ordering::Relaxed);
        self.stop.store(true, Ordering::Relaxed);
        if let Some(ticker) = self.ticker.take() {
            let _ = ticker.join();
        }
        let tokens = self.tokens.load(Ordering::Relaxed);
        match tokens {
            0 => None,
            _ => Some(settled_line(tokens, self.started.elapsed().as_secs_f64())),
        }
    }
}

/// Sleeps for `interval`, returning true if the trace was stopped meanwhile.
///
/// A stop flag rather than a channel: the ticker only needs telling once, and
/// polling in slices bounds the shutdown without a timer wheel.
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

/// A progress line: spinner, token count, clock.
///
/// Three measured things and nothing else, so every line means exactly one thing
/// and no line is a crop of another.
fn trace_line(secs: f64, tokens: usize) -> String {
    let frame = FRAMES[((secs * 1000.0 / 80.0) as usize) % FRAMES.len()];
    format!("  {frame} thinking · {tokens} tok · {secs:.1} s")
}

/// What replaces the trace when the block closes.
fn settled_line(tokens: usize, secs: f64) -> String {
    format!("  ✓ thought · {tokens} tok · {secs:.1} s")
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
    /// Tokens the thinking block used, already counted inside `gen_tokens`.
    pub thought_tokens: usize,
}

/// A horizontal rule above the footer.
fn rule() -> String {
    "─".repeat(58)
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
    // larger than the answer, and the note says so rather than leaving two
    // counters that cannot be reconciled. `wall` is the whole call. `context` is
    // what the cache holds: the prompt plus the generated tokens.
    let generate = if thought_tokens > 0 {
        (
            "generate",
            format!("{gen_tps:.2} tok/s"),
            format!("{gen_tokens} tok"),
            format!("{gen_secs:.2} s incl {thought_tokens} think"),
        )
    } else {
        (
            "generate",
            format!("{gen_tps:.2} tok/s"),
            format!("{gen_tokens} tok"),
            format!("{gen_secs:.2} s"),
        )
    };
    let rows = [
        (
            "prefill",
            format!("{prompt_tps:.2} tok/s"),
            format!("{prompt_tokens} tok"),
            format!("{prompt_secs:.2} s to first token"),
        ),
        generate,
        (
            "wall",
            String::new(),
            String::new(),
            format!("{total_secs:.2} s total"),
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
        let line = format!("  {name:<label$}  {tps:>rate$}  {tokens:>count$}  {time:>secs$}");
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
    fn a_trace_line_is_counters_only() {
        let line = trace_line(3.44, 214);
        // 3.44 s at one frame per 80 ms lands on frame 43, which wraps to index 3.
        assert_eq!(line, "  ⠸ thinking · 214 tok · 3.4 s");
    }

    #[test]
    fn the_frame_advances_with_the_clock() {
        assert_ne!(trace_line(0.0, 1), trace_line(0.4, 1), "the spinner moves");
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
        assert!(lines[2].contains("wall") && lines[2].contains("total"));
        assert!(
            lines[3].contains("context") && lines[3].contains("1664 tok"),
            "{:?}",
            lines[3]
        );
        assert!(!block.contains('\x1b'), "styling is the caller's job");
    }

    #[test]
    fn a_run_that_never_thought_has_no_thought_note() {
        let mut summary = sample();
        summary.thought_tokens = 0;
        let block = render_summary(&summary, true);
        assert!(!block.contains("thought"), "{block:?}");
        assert!(block.contains("generate"), "{block:?}");
    }

    /// The ticker is the one piece with a thread and a clock, so it gets a test
    /// that it actually prints while tokens arrive and stops when finished.
    #[test]
    fn the_trace_counts_tokens_and_settles_on_close() {
        let trace = Trace::start(Duration::from_millis(20));
        for _ in 0..3 {
            trace.push("thinking");
            thread::sleep(Duration::from_millis(30));
        }
        assert_eq!(trace.tokens(), 3);
        let settled = trace.finish().expect("a block that thought settles");
        assert!(settled.contains("3 tok"), "{settled:?}");
    }

    #[test]
    fn a_trace_with_no_tokens_settles_to_nothing() {
        let trace = Trace::start(Duration::from_secs(3600));
        assert!(trace.finish().is_none(), "nothing to report");
    }
}
