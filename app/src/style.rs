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

use std::borrow::Cow;
use std::io::{IsTerminal, Write};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Condvar, Mutex};
use std::time::{Duration, Instant};

use crate::human;

/// Dim rather than a colour, to suit light and dark themes.
const DIM: &str = "\x1b[2m";
const RESET: &str = "\x1b[0m";
/// Minimum interval between in-place TTY tool-suppression status redraws.
const TOOL_STATUS_TTY_INTERVAL: Duration = Duration::from_millis(250);
/// Minimum interval between non-TTY heartbeat lines while a tool call streams.
const TOOL_STATUS_NONTTY_HEARTBEAT: Duration = Duration::from_secs(15);

/// Set by `--quiet`: warnings and notices are dropped, errors still print.
static QUIET: AtomicBool = AtomicBool::new(false);
/// Tracks whether an erasable single-line status update is on stderr so
/// notices clear it before printing.
static PROGRESS_ACTIVE: AtomicBool = AtomicBool::new(false);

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
    /// One JSON object on stderr.
    Json,
    /// Nothing.
    Off,
}

/// Formats and routes everything `run` prints.
pub struct Output<'a> {
    colour: bool,
    stats: Stats,
    /// Thinking goes unprinted; only the answer shows.
    hide_thinking: bool,
    /// Framing tokens to strip, for example: `<|message_model|>`.
    framing: &'a [String],
    /// Trailing partial framing prefix held across answer chunks.
    content_framing_pending: String,
    /// Trailing partial framing prefix held across reasoning chunks.
    reasoning_framing_pending: String,
    /// When the thinking block opened.
    thinking: Option<Instant>,
    /// Optional start instant recorded when turn generation began, so the first
    /// thinking block measures real generation time even when reasoning tokens
    /// arrive in a synchronous burst (such as block diffusion).
    thinking_origin: Option<Instant>,
    /// Tokens in the open thinking block, for its status line.
    thinking_tokens: usize,
    /// Thinking tokens across the turn. Closing a block leaves this alone,
    /// because the turn closes any open block before the summary reads it.
    thought_total: usize,
    /// Whether any answer text has been printed yet.
    answered: bool,
    /// Optional filter that hides raw tool-call markup from stdout.
    tool_filter: Option<mantle_app::tools::parse::ToolStreamFilter>,
    /// When the current suppressed tool-call block began.
    tool_suppressed_since: Option<Instant>,
    /// Suppressed chunks seen in the current tool-call block.
    tool_suppressed_tokens: usize,
    /// Last time the in-place TTY tool-suppression status line was redrawn.
    tool_status_last_draw: Option<Instant>,
    /// Whether an erasable TTY tool-suppression progress line is on stderr.
    tool_status_shown: bool,
    /// Whether a non-TTY start line has been emitted for the current block.
    tool_nontty_announced: bool,
    /// Last time a non-TTY tool-suppression status line was emitted.
    tool_nontty_last_heartbeat: Option<Instant>,
    /// Tool name most recently announced on non-TTY stderr for this block.
    tool_nontty_last_name: Option<String>,
}

#[derive(Clone, Debug, PartialEq, Eq)]
enum SuppressionUpdate {
    TtyProgress(String),
    NonTtyLine(String),
}

impl<'a> Output<'a> {
    pub fn detect() -> Self {
        Self {
            colour: stderr_styled(),
            stats: Stats::Full,
            hide_thinking: quiet(),
            framing: &[],
            content_framing_pending: String::new(),
            reasoning_framing_pending: String::new(),
            thinking: None,
            thinking_origin: None,
            thinking_tokens: 0,
            thought_total: 0,
            answered: false,
            tool_filter: None,
            tool_suppressed_since: None,
            tool_suppressed_tokens: 0,
            tool_status_last_draw: None,
            tool_status_shown: false,
            tool_nontty_announced: false,
            tool_nontty_last_heartbeat: None,
            tool_nontty_last_name: None,
        }
    }

    /// Suppresses raw tool-call markup on stdout while keeping prose streaming.
    pub fn with_tool_filter(mut self, enabled: bool) -> Self {
        self.tool_filter = enabled.then(mantle_app::tools::parse::ToolStreamFilter::new);
        self
    }

    /// True if the tool-call stream filter suppressed any markup during this turn.
    pub fn had_tool_suppression(&self) -> bool {
        self.tool_filter
            .as_ref()
            .is_some_and(mantle_app::tools::parse::ToolStreamFilter::had_suppression)
    }

    /// Records when turn generation started so the first thinking block
    /// measures elapsed generation time rather than just callback flush time
    /// when reasoning tokens arrive in a batch (e.g. block diffusion).
    pub fn note_generation_start(&mut self, at: Instant) {
        self.thinking_origin = Some(at);
    }

    /// True if any answer text was written to stdout during this turn.
    pub fn has_answered(&self) -> bool {
        self.answered
    }

    /// Sets the framing tokens to strip from the answer.
    pub fn with_framing(mut self, framing: &'a [String]) -> Self {
        self.framing = framing;
        self
    }

    /// Sets how statistics are shown. `--quiet` overrides it.
    pub fn with_stats(mut self, stats: Stats) -> Self {
        self.stats = if quiet() { Stats::Off } else { stats };
        self
    }

    /// `text` with every framing token removed.
    pub fn unframed(&self, text: String) -> String {
        strip_owned(self.framing, text)
    }

    /// Writes answer text to stdout, minus framing tokens. The first call
    /// closes the thinking block.
    pub fn content(&mut self, text: &str) {
        self.end_thinking();
        let (filtered, suppression) = match self.tool_filter.as_mut() {
            Some(filter) => {
                let out = filter.push(text);
                let state = filter
                    .suppressed()
                    .then(|| filter.active_tool_name().map(str::to_owned));
                (Some(out), state)
            }
            None => (None, None),
        };
        let cleaned = filter_framing(
            self.framing,
            &mut self.content_framing_pending,
            filtered.as_deref().unwrap_or(text),
        );
        if suppression.is_none() {
            self.reset_tool_suppression_status();
        }
        let _ = self.write_answer(&cleaned);
        if let Some(tool_name) = suppression
            && !text.is_empty()
        {
            self.tick_tool_suppression(tool_name.as_deref());
        }
    }

    /// Flushes any tail held back by the tool-call stream filter or framing
    /// prefix holdback.
    pub fn finish_content(&mut self) {
        self.reset_tool_suppression_status();
        if let Some(filter) = self.tool_filter.as_mut() {
            let tail = filter.flush();
            let cleaned = filter_framing(self.framing, &mut self.content_framing_pending, &tail);
            let _ = self.write_answer(&cleaned);
        }
        let framing_tail = flush_framing(self.framing, &mut self.content_framing_pending);
        let _ = self.write_answer(&framing_tail);
    }

    /// Prints any text held back by the tool-call stream filter to stdout
    /// (with framing tokens stripped), clears the suppressed buffer, and
    /// returns `true` if any non-empty text was printed.
    pub fn flush_suppressed(&mut self) -> bool {
        self.reset_tool_suppression_status();
        let Some(filter) = self.tool_filter.as_mut() else {
            return false;
        };
        let suppressed = filter.take_suppressed();
        if suppressed.is_empty() {
            return false;
        }
        let mut cleaned =
            push_framing(self.framing, &mut self.content_framing_pending, &suppressed);
        cleaned.push_str(&flush_framing(
            self.framing,
            &mut self.content_framing_pending,
        ));
        self.write_answer(&cleaned)
    }

    /// Discards held-back suppressed tool-call text without printing it.
    pub fn clear_suppressed(&mut self) {
        self.reset_tool_suppression_status();
        if let Some(filter) = self.tool_filter.as_mut() {
            filter.clear_suppressed();
        }
    }

    fn clear_tool_status_line(&mut self) {
        if self.tool_status_shown {
            clear_progress_line();
            self.tool_status_shown = false;
        }
    }

    fn reset_tool_suppression_status(&mut self) {
        self.clear_tool_status_line();
        self.tool_suppressed_since = None;
        self.tool_suppressed_tokens = 0;
        self.tool_status_last_draw = None;
        self.tool_nontty_announced = false;
        self.tool_nontty_last_heartbeat = None;
        self.tool_nontty_last_name = None;
    }

    fn tick_tool_suppression(&mut self, tool_name: Option<&str>) {
        let Some(update) =
            self.advance_tool_suppression(tool_name, Instant::now(), stderr_interactive())
        else {
            return;
        };
        match update {
            SuppressionUpdate::TtyProgress(line) => progress_line(&line),
            SuppressionUpdate::NonTtyLine(line) => {
                let mut err = std::io::stderr();
                let _ = writeln!(err, "{line}");
                let _ = err.flush();
            }
        }
    }

    fn advance_tool_suppression(
        &mut self,
        tool_name: Option<&str>,
        now: Instant,
        interactive: bool,
    ) -> Option<SuppressionUpdate> {
        if self.hide_thinking || quiet() {
            return None;
        }
        let tool_name = tool_name.filter(|name| !name.is_empty());
        let since = *self.tool_suppressed_since.get_or_insert(now);
        self.tool_suppressed_tokens += 1;
        let elapsed = now.saturating_duration_since(since);

        if interactive {
            let should_draw = self
                .tool_status_last_draw
                .is_none_or(|last| now.saturating_duration_since(last) >= TOOL_STATUS_TTY_INTERVAL);
            if should_draw {
                self.tool_status_last_draw = Some(now);
                self.tool_status_shown = true;
                return Some(SuppressionUpdate::TtyProgress(
                    format_tool_suppression_status(
                        tool_name,
                        self.tool_suppressed_tokens,
                        elapsed.as_secs_f64(),
                    ),
                ));
            }
            return None;
        }

        if !self.tool_nontty_announced {
            self.tool_nontty_announced = true;
            self.tool_nontty_last_heartbeat = Some(now);
            self.tool_nontty_last_name = tool_name.map(str::to_owned);
            return Some(SuppressionUpdate::NonTtyLine(
                format_tool_suppression_start(tool_name),
            ));
        }

        if let Some(name) = tool_name
            && self.tool_nontty_last_name.as_deref() != Some(name)
        {
            self.tool_nontty_last_name = Some(name.to_owned());
            self.tool_nontty_last_heartbeat = Some(now);
            return Some(SuppressionUpdate::NonTtyLine(
                format_tool_suppression_start(Some(name)),
            ));
        }

        let last_heartbeat = self.tool_nontty_last_heartbeat.unwrap_or(since);
        if now.saturating_duration_since(last_heartbeat) >= TOOL_STATUS_NONTTY_HEARTBEAT {
            self.tool_nontty_last_heartbeat = Some(now);
            let active_name = tool_name.or(self.tool_nontty_last_name.as_deref());
            return Some(SuppressionUpdate::NonTtyLine(
                format_tool_suppression_heartbeat(
                    active_name,
                    self.tool_suppressed_tokens,
                    elapsed.as_secs_f64(),
                ),
            ));
        }

        None
    }

    fn write_answer(&mut self, text: &str) -> bool {
        // Blank lines a model leaves after its thinking block are not answer.
        let text = match self.answered {
            true => text,
            false => text.trim_start_matches(['\n', '\r']),
        };
        if text.is_empty() {
            return false;
        }
        self.clear_tool_status_line();
        self.answered = true;
        self.thinking_origin = None;
        print!("{text}");
        let _ = std::io::stdout().flush();
        true
    }

    /// Writes reasoning text to stderr.
    pub fn reasoning(&mut self, text: &str) {
        self.thought_total += 1;
        if self.hide_thinking {
            return;
        }
        self.clear_tool_status_line();
        self.thinking
            .get_or_insert_with(|| self.thinking_origin.take().unwrap_or_else(Instant::now));
        self.thinking_tokens += 1;
        let text = filter_framing(self.framing, &mut self.reasoning_framing_pending, text);
        self.write_reasoning(&text);
    }

    fn write_reasoning(&self, text: &str) {
        if text.is_empty() {
            return;
        }
        let mut err = std::io::stderr();
        let _ = match self.colour {
            true => write!(err, "{DIM}{text}{RESET}"),
            false => write!(err, "{text}"),
        };
        let _ = err.flush();
    }

    fn take_thought_block(&mut self) -> Option<(String, Option<String>)> {
        let started = self.thinking.take()?;
        self.thinking_origin = None;
        let tokens = std::mem::take(&mut self.thinking_tokens);
        let tail = flush_framing(self.framing, &mut self.reasoning_framing_pending);
        if self.hide_thinking {
            return None;
        }
        let block = thought_block(tokens, started.elapsed().as_secs_f64());
        Some((tail, block))
    }

    /// Closes the thinking block with a status line.
    pub fn end_thinking(&mut self) {
        let Some((tail, block)) = self.take_thought_block() else {
            return;
        };
        self.write_reasoning(&tail);
        if let Some(block) = block {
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

impl Drop for Output<'_> {
    fn drop(&mut self) {
        self.clear_tool_status_line();
    }
}

fn format_tool_suppression_status(name: Option<&str>, tokens: usize, elapsed_secs: f64) -> String {
    let count = human::count(tokens);
    let elapsed = human::duration(elapsed_secs);
    match name.filter(|name| !name.is_empty()) {
        Some(name) => format!("  generating tool call ({name})… {count} tok · {elapsed}"),
        None => format!("  generating tool call… {count} tok · {elapsed}"),
    }
}

fn format_tool_suppression_start(name: Option<&str>) -> String {
    match name.filter(|name| !name.is_empty()) {
        Some(name) => format!("tool: generating {name}..."),
        None => "tool: generating call...".to_string(),
    }
}

fn format_tool_suppression_heartbeat(
    name: Option<&str>,
    tokens: usize,
    elapsed_secs: f64,
) -> String {
    let target = name.filter(|name| !name.is_empty()).unwrap_or("call");
    format!(
        "tool: still generating {target} ({} tok, {:.1}s)...",
        human::count(tokens),
        elapsed_secs.max(0.0)
    )
}

/// Strips all non-empty framing tokens from `text`.
pub(crate) fn strip_framing_tokens<'a>(framing: &[String], text: &'a str) -> Cow<'a, str> {
    let mut cleaned = Cow::Borrowed(text);
    loop {
        let mut changed = false;
        for token in framing {
            if !token.is_empty() && cleaned.contains(token.as_str()) {
                cleaned = Cow::Owned(cleaned.replace(token.as_str(), ""));
                changed = true;
            }
        }
        if !changed {
            break;
        }
    }
    cleaned
}

fn strip_owned(framing: &[String], text: String) -> String {
    match strip_framing_tokens(framing, &text) {
        Cow::Borrowed(_) => text,
        Cow::Owned(cleaned) => cleaned,
    }
}

/// Stateful chunk framing filter: strips complete framing tokens and holds back
/// any trailing proper prefix of a framing token until the next chunk arrives.
pub(crate) fn push_framing(framing: &[String], pending: &mut String, chunk: &str) -> String {
    filter_framing(framing, pending, chunk).into_owned()
}

pub(crate) fn filter_framing<'a>(
    framing: &[String],
    pending: &mut String,
    chunk: &'a str,
) -> Cow<'a, str> {
    // No marker (or partial marker) can begin without its first byte.
    if framing.is_empty()
        || chunk.is_empty()
        || (pending.is_empty()
            && !framing.iter().any(|token| {
                token
                    .as_bytes()
                    .first()
                    .is_some_and(|b| chunk.as_bytes().contains(b))
            }))
    {
        return Cow::Borrowed(chunk);
    }
    pending.push_str(chunk);
    if let Cow::Owned(cleaned) = strip_framing_tokens(framing, pending) {
        *pending = cleaned;
    }
    let hold = trailing_framing_prefix_len(pending, framing);
    if hold == 0 {
        return Cow::Owned(std::mem::take(pending));
    }
    let emit_len = pending.len() - hold;
    if emit_len == 0 {
        return Cow::Borrowed("");
    }
    let out = pending[..emit_len].to_string();
    pending.drain(..emit_len);
    Cow::Owned(out)
}

pub(crate) fn flush_framing(framing: &[String], pending: &mut String) -> String {
    if pending.is_empty() {
        return String::new();
    }
    strip_owned(framing, std::mem::take(pending))
}

fn trailing_framing_prefix_len(s: &str, framing: &[String]) -> usize {
    let mut best = 0usize;
    for token in framing {
        let max_check = token.len().saturating_sub(1).min(s.len());
        for len in (1..=max_check).rev() {
            if len <= best {
                break;
            }
            if s.is_char_boundary(s.len() - len) && token.starts_with(&s[s.len() - len..]) {
                best = len;
                break;
            }
        }
    }
    best
}

/// Rolling holdback buffer that trims user-supplied stop strings before
/// emitting text downstream, so matched stop suffixes are never streamed.
pub(crate) struct StopMatcher {
    stops: Vec<String>,
    max_len: usize,
    pending: String,
}

impl StopMatcher {
    pub(crate) fn new(stops: &[String]) -> Self {
        let filtered: Vec<String> = stops.iter().filter(|s| !s.is_empty()).cloned().collect();
        let max_len = filtered.iter().map(String::len).max().unwrap_or(0);
        Self {
            stops: filtered,
            max_len,
            pending: String::new(),
        }
    }

    pub(crate) fn push<'a>(&mut self, chunk: &'a str) -> (Cow<'a, str>, bool) {
        if self.stops.is_empty() {
            return (Cow::Borrowed(chunk), false);
        }
        if !chunk.is_empty() {
            self.pending.push_str(chunk);
        }
        let earliest = self
            .stops
            .iter()
            .filter_map(|stop| self.pending.find(stop.as_str()))
            .min();
        if let Some(pos) = earliest {
            let out = self.pending[..pos].to_string();
            self.pending.clear();
            return (Cow::Owned(out), true);
        }
        let hold = self.max_len.saturating_sub(1);
        if self.pending.len() <= hold {
            return (Cow::Borrowed(""), false);
        }
        let mut emit_len = self.pending.len() - hold;
        while emit_len > 0 && !self.pending.is_char_boundary(emit_len) {
            emit_len -= 1;
        }
        let out = self.pending[..emit_len].to_string();
        self.pending.drain(..emit_len);
        (Cow::Owned(out), false)
    }

    pub(crate) fn flush(&mut self) -> String {
        std::mem::take(&mut self.pending)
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
pub fn input_tokens(ids: &[i32]) {
    let mut stderr = std::io::BufWriter::new(std::io::stderr().lock());
    let _ = writeln!(stderr, "Input tokens ({}): {ids:?}", ids.len());
}

/// Prints `styled` on a terminal, `plain` otherwise, unless `--quiet`.
fn emit(styled: &str, plain: &str) {
    if quiet() {
        return;
    }
    let mut stderr = std::io::stderr();
    if PROGRESS_ACTIVE.swap(false, Ordering::SeqCst) && stderr_interactive() {
        let _ = write!(stderr, "\r\x1b[2K");
    }
    let line = match stderr_styled() {
        true => styled,
        false => plain,
    };
    let _ = writeln!(stderr, "{line}");
}

/// Prints a dim note to stderr, unless `--quiet`.
pub fn notice(text: &str) {
    emit(&format!("{DIM}{text}{RESET}"), text);
}

fn stderr_interactive() -> bool {
    std::io::stderr().is_terminal() && !term_dumb()
}

/// True when stderr is an interactive terminal and `--quiet` is not set.
pub fn is_interactive() -> bool {
    !quiet() && stderr_interactive()
}

fn write_progress(styled: &str, plain: &str) {
    if quiet() || !stderr_interactive() {
        return;
    }
    PROGRESS_ACTIVE.store(true, Ordering::SeqCst);
    let mut err = std::io::stderr();
    let _ = match stderr_styled() {
        true => write!(err, "\r\x1b[2K{styled}"),
        false => write!(err, "\r\x1b[2K{plain}"),
    };
    let _ = err.flush();
}

/// Writes an erasable single-line status update on an interactive stderr TTY
/// (`\r\x1b[2K...`), doing nothing under `--quiet` or when stderr is not a TTY.
pub fn progress_line(text: &str) {
    write_progress(&format!("{DIM}{text}{RESET}"), text);
}

/// Clears an in-place TTY status line previously written by [`progress_line`].
pub fn clear_progress_line() {
    PROGRESS_ACTIVE.store(false, Ordering::SeqCst);
    if quiet() || !stderr_interactive() {
        return;
    }
    let mut err = std::io::stderr();
    let _ = write!(err, "\r\x1b[2K");
    let _ = err.flush();
}

/// Animated braille spinner on interactive stderr, falling back to a single
/// notice line when stderr is not a terminal.
pub struct Spinner {
    started: Instant,
    state: Option<Arc<(Mutex<bool>, Condvar)>>,
    handle: Option<std::thread::JoinHandle<()>>,
}

impl Spinner {
    /// Starts a spinner for `label` and clears it automatically on [`Self::finish`] or drop.
    pub fn start(label: impl Into<String>) -> Self {
        const FRAMES: &[&str] = &["⠋", "⠙", "⠹", "⠸", "⠼", "⠴", "⠦", "⠧", "⠇", "⠏"];
        let label = label.into();
        let started = Instant::now();
        if quiet() {
            return Self {
                started,
                state: None,
                handle: None,
            };
        }
        if !is_interactive() {
            notice(&format!("{label}…"));
            return Self {
                started,
                state: None,
                handle: None,
            };
        }
        let state = Arc::new((Mutex::new(false), Condvar::new()));
        let thread_state = Arc::clone(&state);
        let handle = std::thread::Builder::new()
            .name("spinner".into())
            .spawn(move || {
                let (lock, cvar) = &*thread_state;
                let mut guard = lock.lock().unwrap_or_else(|e| e.into_inner());
                let tick = Duration::from_millis(80);
                let mut idx = 0usize;
                while !*guard {
                    let frame = FRAMES[idx % FRAMES.len()];
                    idx = idx.wrapping_add(1);
                    let elapsed = started.elapsed();
                    let suffix = if elapsed >= Duration::from_millis(300) {
                        format!(" {}", human::duration(elapsed.as_secs_f64()))
                    } else {
                        String::new()
                    };
                    let styled = format!("  \x1b[36m{frame}{RESET} {DIM}{label}…{suffix}{RESET}");
                    let plain = format!("  {frame} {label}…{suffix}");
                    write_progress(&styled, &plain);
                    let (g, _) = cvar
                        .wait_timeout(guard, tick)
                        .unwrap_or_else(|e| e.into_inner());
                    guard = g;
                }
            })
            .ok();
        Self {
            started,
            state: handle.as_ref().map(|_| state),
            handle,
        }
    }

    /// Stops the spinner, clears its line, and returns the elapsed duration.
    pub fn finish(mut self) -> Duration {
        self.stop_inner();
        self.started.elapsed()
    }

    fn stop_inner(&mut self) {
        let Some(handle) = self.handle.take() else {
            return;
        };
        if let Some(state) = self.state.take() {
            let (lock, cvar) = &*state;
            if let Ok(mut done) = lock.lock() {
                *done = true;
                cvar.notify_one();
            }
        }
        let _ = handle.join();
        clear_progress_line();
    }
}

impl Drop for Spinner {
    fn drop(&mut self) {
        self.stop_inner();
    }
}

/// Formats a block-character context gauge and clamped fill percentage `0..=100`.
pub fn context_bar(used: usize, limit: usize, width: usize) -> (String, u8) {
    if limit == 0 {
        return ("░".repeat(width), 0);
    }
    let ratio = (used as f64 / limit as f64).clamp(0.0, 1.0);
    let pct = (ratio * 100.0).round() as u8;
    let filled = ((ratio * width as f64).round() as usize).min(width);
    let bar = format!("{}{}", "█".repeat(filled), "░".repeat(width - filled));
    (bar, pct)
}

/// Prints a pre-styled notice on a colour terminal, or `plain` otherwise,
/// unless `--quiet`.
pub fn styled_notice(styled: &str, plain: &str) {
    emit(styled, plain);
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

/// Prints an automated decision-gate approval line to stderr, unless `--quiet`.
pub fn decide_approved(summary: &str, score: f64, threshold: f32) {
    emit(
        &format!("{DIM}  ⚙ {summary} · decide {score:.2} >= {threshold:.2}{RESET}"),
        &format!("tool: {summary} (decide {score:.2} >= {threshold:.2})"),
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

/// Result of prompting the user to confirm a tool call.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ConfirmOutcome {
    Yes,
    No,
    Eof,
    Cancelled,
}

fn format_confirm_prompt(summary: &str, is_tty: bool) -> String {
    if is_tty {
        format!("  ⚙ {summary} — run? [y/N] ")
    } else {
        format!("tool: {summary} — run? [y/N] ")
    }
}

fn parse_confirm_line(line: &str) -> ConfirmOutcome {
    if matches!(line.trim().to_ascii_lowercase().as_str(), "y" | "yes") {
        ConfirmOutcome::Yes
    } else {
        ConfirmOutcome::No
    }
}

fn confirm_tool_with_io(
    summary: &str,
    is_tty: bool,
    reader: &mut dyn std::io::BufRead,
    writer: &mut dyn Write,
) -> ConfirmOutcome {
    let prompt = format_confirm_prompt(summary, is_tty);
    let _ = write!(writer, "{prompt}");
    let _ = writer.flush();
    let mut line = String::new();
    let outcome = match reader.read_line(&mut line) {
        Ok(0) | Err(_) => ConfirmOutcome::Eof,
        Ok(_) => parse_confirm_line(&line),
    };
    if outcome == ConfirmOutcome::Eof {
        let _ = writeln!(writer);
        let _ = writer.flush();
    }
    outcome
}

/// Polls `fd` for a confirmation line while watching `cancel`, so Ctrl-C
/// interrupts immediately even when `ctrlc` installs SIGINT with `SA_RESTART`.
#[cfg(unix)]
fn confirm_tool_tty_fd(
    summary: &str,
    is_tty: bool,
    fd: std::os::fd::RawFd,
    cancel: &AtomicBool,
    writer: &mut dyn Write,
) -> ConfirmOutcome {
    if cancel.load(Ordering::SeqCst) {
        return ConfirmOutcome::Cancelled;
    }
    let prompt = format_confirm_prompt(summary, is_tty);
    let _ = write!(writer, "{prompt}");
    let _ = writer.flush();

    let mut buf = Vec::new();
    let mut chunk = [0u8; 64];
    loop {
        if cancel.load(Ordering::SeqCst) {
            let _ = writeln!(writer);
            let _ = writer.flush();
            return ConfirmOutcome::Cancelled;
        }
        let mut pfd = libc::pollfd {
            fd,
            events: libc::POLLIN,
            revents: 0,
        };
        let rc = unsafe { libc::poll(&mut pfd, 1, 50) };
        if rc < 0 {
            let err = std::io::Error::last_os_error();
            if err.kind() == std::io::ErrorKind::Interrupted {
                continue;
            }
            let _ = writeln!(writer);
            let _ = writer.flush();
            return ConfirmOutcome::Eof;
        }
        if rc == 0 {
            continue;
        }
        if cancel.load(Ordering::SeqCst) {
            let _ = writeln!(writer);
            let _ = writer.flush();
            return ConfirmOutcome::Cancelled;
        }
        let n = unsafe { libc::read(fd, chunk.as_mut_ptr().cast(), chunk.len()) };
        if n < 0 {
            let err = std::io::Error::last_os_error();
            if err.kind() == std::io::ErrorKind::Interrupted {
                continue;
            }
            let _ = writeln!(writer);
            let _ = writer.flush();
            return ConfirmOutcome::Eof;
        }
        if n == 0 {
            if buf.is_empty() {
                let _ = writeln!(writer);
                let _ = writer.flush();
                return ConfirmOutcome::Eof;
            }
            break;
        }
        buf.extend_from_slice(&chunk[..n as usize]);
        if buf.contains(&b'\n') {
            break;
        }
    }
    parse_confirm_line(&String::from_utf8_lossy(&buf))
}

/// Prompts on stderr to confirm running a tool call (`--confirm`),
/// distinguishing an explicit decline, EOF / Ctrl-D, and Ctrl-C cancellation.
pub fn confirm_tool_checked(summary: &str, cancel: &AtomicBool) -> ConfirmOutcome {
    if cancel.load(Ordering::SeqCst) {
        return ConfirmOutcome::Cancelled;
    }
    let mut stderr = std::io::stderr();
    let is_tty = stderr.is_terminal();
    #[cfg(unix)]
    {
        use std::os::fd::AsRawFd;
        if let Ok(tty) = std::fs::File::open("/dev/tty") {
            return confirm_tool_tty_fd(summary, is_tty, tty.as_raw_fd(), cancel, &mut stderr);
        }
        let stdin = std::io::stdin();
        if stdin.is_terminal() {
            return confirm_tool_tty_fd(summary, is_tty, stdin.as_raw_fd(), cancel, &mut stderr);
        }
        let mut reader = stdin.lock();
        confirm_tool_with_io(summary, is_tty, &mut reader, &mut stderr)
    }
    #[cfg(not(unix))]
    {
        match std::fs::File::open("/dev/tty") {
            Ok(tty) => {
                let mut reader = std::io::BufReader::new(tty);
                confirm_tool_with_io(summary, is_tty, &mut reader, &mut stderr)
            }
            Err(_) => {
                let stdin = std::io::stdin();
                let mut reader = stdin.lock();
                confirm_tool_with_io(summary, is_tty, &mut reader, &mut stderr)
            }
        }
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
    /// The context limit, 0 when unknown.
    pub context_limit: usize,
    /// Why the reply ended: `eos`, `length`, `context`, `context_limit`,
    /// `turn_limit`, `repeated_tool_call`, `time_budget`, `token_budget`, or `cancelled`.
    pub stop: &'static str,
    /// Speculative decoding rounds (`0` for plain decode).
    pub spec_rounds: usize,
    /// Total draft tokens proposed across speculative rounds.
    pub spec_drafted: usize,
    /// Total draft tokens accepted across speculative rounds.
    pub spec_accepted: usize,
}

/// The statistics as one JSON object, for tools.
pub fn summary_json(summary: &RunSummary, model: &str, seed: i64) -> String {
    let mut obj = serde_json::json!({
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
    });
    if summary.spec_rounds > 0
        && let Some(map) = obj.as_object_mut()
    {
        let mean =
            (summary.spec_rounds + summary.spec_accepted) as f64 / summary.spec_rounds as f64;
        let rate = if summary.spec_drafted > 0 {
            summary.spec_accepted as f64 / summary.spec_drafted as f64
        } else {
            0.0
        };
        map.insert("spec_rounds".into(), serde_json::json!(summary.spec_rounds));
        map.insert(
            "spec_drafted".into(),
            serde_json::json!(summary.spec_drafted),
        );
        map.insert(
            "spec_accepted".into(),
            serde_json::json!(summary.spec_accepted),
        );
        map.insert("spec_mean_tokens".into(), serde_json::json!(mean));
        map.insert("spec_accept_rate".into(), serde_json::json!(rate));
    }
    obj.to_string()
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
        spec_rounds,
        spec_drafted,
        spec_accepted,
    } = *summary;
    if !colour {
        let spec_suffix = if spec_rounds > 0 {
            let mean = (spec_rounds + spec_accepted) as f64 / spec_rounds as f64;
            let rate = if spec_drafted > 0 {
                100.0 * spec_accepted as f64 / spec_drafted as f64
            } else {
                0.0
            };
            format!(", spec {mean:.2} tok/step ({rate:.1}% accept)")
        } else {
            String::new()
        };
        let stop_suffix = if stop != "eos" {
            format!(", stopped: {stop}")
        } else {
            String::new()
        };
        return format!(
            "Stats: {gen_tps:.2} gen TPS ({gen_tokens} tokens in {gen_secs:.2}s), \
             {prompt_tps:.2} prompt TPS ({prompt_tokens} tokens in {prompt_secs:.2}s), \
             total {total_secs:.2}s, context {context}{spec_suffix}{stop_suffix}\n"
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
    let mut rows = vec![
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
    if spec_rounds > 0 {
        let mean = (spec_rounds + spec_accepted) as f64 / spec_rounds as f64;
        let rate = if spec_drafted > 0 {
            100.0 * spec_accepted as f64 / spec_drafted as f64
        } else {
            0.0
        };
        rows.push((
            "spec",
            format!("{mean:.2} tok/step"),
            format!("{rate:.1}% accept"),
            format!("{spec_accepted}/{spec_drafted} in {spec_rounds} rounds"),
        ));
    }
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

/// Whether text on stderr may use colour and other terminal attributes.
pub fn stderr_styled() -> bool {
    colour_allowed(std::io::stderr().is_terminal(), no_color(), term_dumb())
}

/// Whether text on stdout may use colour and other terminal attributes.
pub fn stdout_styled() -> bool {
    colour_allowed(std::io::stdout().is_terminal(), no_color(), term_dumb())
}

/// True when `TERM=dumb` is set.
pub fn is_dumb_term() -> bool {
    term_dumb()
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
            spec_rounds: 0,
            spec_drafted: 0,
            spec_accepted: 0,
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
    fn the_json_summary_names_the_model_seed_and_stop() {
        let json: serde_json::Value =
            serde_json::from_str(&summary_json(&sample(), "m.k4", 42)).expect("valid JSON");
        assert_eq!(json["model"], "m.k4");
        assert_eq!(json["seed"], 42);
        assert_eq!(json["stop"], "eos");
        assert_eq!(json["generated_tokens"], 1649);
    }

    #[test]
    fn non_eos_stop_reason_is_surfaced_in_plain_styled_and_json_summaries() {
        for reason in [
            "repeated_tool_call",
            "time_budget",
            "token_budget",
            "turn_limit",
            "context_limit",
            "cancelled",
        ] {
            let mut s = sample();
            s.stop = reason;
            let plain = render_summary(&s, false);
            assert!(
                plain.contains(&format!("stopped: {reason}")),
                "plain missing {reason}: {plain}"
            );
            let styled = render_summary(&s, true);
            assert!(
                styled.contains(&format!("stopped: {reason}")),
                "styled missing {reason}: {styled}"
            );
            let json: serde_json::Value =
                serde_json::from_str(&summary_json(&s, "m.k4", 42)).expect("json");
            assert_eq!(json["stop"], reason);
        }
    }

    #[test]
    fn no_row_ends_in_padding() {
        for line in render_summary(&sample(), true).lines() {
            assert_eq!(line, line.trim_end(), "trailing space in {line:?}");
        }
    }

    #[test]
    fn split_framing_tokens_never_leak_across_chunks() {
        let framing = vec![
            "<|message_model|>".to_string(),
            "<|content_text|>".to_string(),
            "<|end_message|>".to_string(),
        ];
        let mut pending = String::new();
        let mut out = String::new();
        for chunk in [
            "<|mes",
            "sage_model|><|con",
            "tent_text|>Hello <",
            "world<|end_",
            "message|>",
        ] {
            out.push_str(&push_framing(&framing, &mut pending, chunk));
        }
        out.push_str(&flush_framing(&framing, &mut pending));
        assert_eq!(out, "Hello <world");
    }

    #[test]
    fn plain_chunks_are_borrowed_but_held_markers_still_finish() {
        let framing = ["<end>".to_string()];
        let mut pending = String::new();
        assert!(matches!(
            filter_framing(&framing, &mut pending, "hello"),
            Cow::Borrowed("hello")
        ));
        assert_eq!(filter_framing(&framing, &mut pending, " 👋<e"), " 👋");
        assert_eq!(filter_framing(&framing, &mut pending, "nd>!"), "!");
        assert!(pending.is_empty());
    }

    #[test]
    fn suppressed_buffer_can_be_flushed_or_cleared() {
        let framing = ["<|message_model|>".to_string()];
        let mut out = Output::detect()
            .with_framing(&framing)
            .with_tool_filter(true);
        out.content("<tool_call>{not a valid call}</tool_call>");
        out.finish_content();
        assert!(out.flush_suppressed());
        assert!(!out.flush_suppressed());

        let mut prose = Output::detect().with_tool_filter(true);
        prose.content("<tool_call>not a valid call</tool_call>");
        prose.finish_content();
        assert!(!prose.had_tool_suppression());
        assert!(!prose.flush_suppressed());

        let mut cleared = Output::detect().with_tool_filter(true);
        cleared.content("<tool_call>{}</tool_call>");
        cleared.finish_content();
        cleared.clear_suppressed();
        assert!(!cleared.flush_suppressed());
    }

    #[test]
    fn confirm_prompt_uses_plain_when_not_tty_and_emits_newline_on_eof() {
        let mut writer = Vec::new();
        let mut reader = std::io::Cursor::new(b"");
        let eof = confirm_tool_with_io("read Cargo.toml", false, &mut reader, &mut writer);
        assert_eq!(eof, ConfirmOutcome::Eof);
        assert_eq!(
            String::from_utf8(writer).unwrap(),
            "tool: read Cargo.toml — run? [y/N] \n"
        );

        let mut tty_writer = Vec::new();
        let mut yes_reader = std::io::Cursor::new(b"yes\n");
        let yes = confirm_tool_with_io("ls src", true, &mut yes_reader, &mut tty_writer);
        assert_eq!(yes, ConfirmOutcome::Yes);
        assert_eq!(
            String::from_utf8(tty_writer).unwrap(),
            "  ⚙ ls src — run? [y/N] "
        );

        let mut no_writer = Vec::new();
        let mut no_reader = std::io::Cursor::new(b"n\n");
        let no = confirm_tool_with_io("ls src", false, &mut no_reader, &mut no_writer);
        assert_eq!(no, ConfirmOutcome::No);
        assert_eq!(
            String::from_utf8(no_writer).unwrap(),
            "tool: ls src — run? [y/N] "
        );
    }

    #[test]
    fn thinking_timer_uses_generation_start_across_delayed_block_flush() {
        let mut output = Output::detect();
        output.hide_thinking = false;
        let started = Instant::now() - std::time::Duration::from_millis(3250);
        output.note_generation_start(started);
        // Simulate a block callback flushing 24 reasoning tokens synchronously.
        for _ in 0..24 {
            output.reasoning("tok ");
        }
        let (_, block) = output.take_thought_block().expect("thought block");
        let block = block.expect("formatted thought line");
        assert!(
            block.contains("24 tok"),
            "expected 24 tok in thought line: {block:?}"
        );
        assert!(
            !block.contains("µs") && !block.contains("ms"),
            "delayed block flush must report elapsed seconds, not callback flush time: {block:?}"
        );
        assert!(
            block.contains("3.2") || block.contains("3.3"),
            "expected ~3.25s duration in thought line: {block:?}"
        );

        // A second thinking block in the same turn starts fresh at Instant::now().
        output.reasoning("later");
        let (_, second) = output.take_thought_block().expect("second thought block");
        let second = second.expect("second formatted line");
        assert!(
            second.contains("ns") || second.contains("µs") || second.contains("ms"),
            "second block must not reuse initial turn start: {second:?}"
        );
    }

    #[test]
    fn thinking_origin_is_cleared_after_answer_content() {
        let mut output = Output::detect();
        output.hide_thinking = false;
        let started = Instant::now() - std::time::Duration::from_secs(3);
        output.note_generation_start(started);
        output.content("answer first");
        output.reasoning("late thought");
        let (_, block) = output.take_thought_block().expect("late thought block");
        let block = block.expect("formatted line");
        assert!(
            block.contains("ns") || block.contains("µs") || block.contains("ms"),
            "thinking after answer content must measure from when it opened: {block:?}"
        );
    }

    #[cfg(unix)]
    #[test]
    fn confirm_tool_tty_fd_interrupts_on_cancel() {
        use std::sync::Arc;
        let mut fds = [0 as libc::c_int; 2];
        assert_eq!(unsafe { libc::pipe(fds.as_mut_ptr()) }, 0);
        let (rfd, wfd) = (fds[0], fds[1]);

        // Pre-cancelled flag returns immediately without printing the prompt.
        let preset = AtomicBool::new(true);
        let mut out = Vec::new();
        assert_eq!(
            confirm_tool_tty_fd("bash ls", false, rfd, &preset, &mut out),
            ConfirmOutcome::Cancelled
        );
        assert!(out.is_empty(), "pre-cancelled prompt must not write");

        // Waiting on an idle pipe exits promptly when cancel flips true.
        let cancel = Arc::new(AtomicBool::new(false));
        let trigger = Arc::clone(&cancel);
        let handle = std::thread::spawn(move || {
            std::thread::sleep(std::time::Duration::from_millis(30));
            trigger.store(true, Ordering::SeqCst);
        });
        let started = Instant::now();
        let outcome = confirm_tool_tty_fd("bash ls", false, rfd, &cancel, &mut out);
        handle.join().expect("trigger thread");
        assert_eq!(outcome, ConfirmOutcome::Cancelled);
        assert!(
            started.elapsed() < std::time::Duration::from_secs(1),
            "cancel took too long: {:?}",
            started.elapsed()
        );
        assert!(String::from_utf8(out).unwrap().ends_with('\n'));

        // Normal "y\n" input still confirms.
        let fresh = AtomicBool::new(false);
        let msg = b"y\n";
        assert_eq!(
            unsafe { libc::write(wfd, msg.as_ptr().cast(), msg.len()) },
            msg.len() as isize
        );
        let mut yes_out = Vec::new();
        assert_eq!(
            confirm_tool_tty_fd("bash ls", false, rfd, &fresh, &mut yes_out),
            ConfirmOutcome::Yes
        );

        // Closing the write end reports EOF.
        unsafe { libc::close(wfd) };
        let mut eof_out = Vec::new();
        assert_eq!(
            confirm_tool_tty_fd("bash ls", false, rfd, &fresh, &mut eof_out),
            ConfirmOutcome::Eof
        );
        unsafe { libc::close(rfd) };
    }

    #[test]
    fn context_bar_handles_zero_partial_full_and_overflow() {
        assert_eq!(context_bar(0, 100, 10), ("░░░░░░░░░░".into(), 0));
        assert_eq!(context_bar(50, 100, 10), ("█████░░░░░".into(), 50));
        assert_eq!(context_bar(100, 100, 10), ("██████████".into(), 100));
        assert_eq!(context_bar(250, 100, 10), ("██████████".into(), 100));
        assert_eq!(context_bar(42, 0, 8), ("░░░░░░░░".into(), 0));
        assert_eq!(context_bar(50, 100, 0), ("".into(), 50));
    }

    #[test]
    fn spinner_finish_and_progress_flag_clean_up() {
        PROGRESS_ACTIVE.store(true, Ordering::SeqCst);
        let spinner = Spinner::start("loading test");
        let _elapsed = spinner.finish();
        assert!(!PROGRESS_ACTIVE.load(Ordering::SeqCst));
    }

    #[test]
    fn tool_suppression_status_formatting_covers_named_and_unnamed_calls() {
        assert_eq!(
            format_tool_suppression_status(None, 42, 1.2),
            "  generating tool call… 42 tok · 1.2s"
        );
        assert_eq!(
            format_tool_suppression_status(Some("write"), 42, 1.2),
            "  generating tool call (write)… 42 tok · 1.2s"
        );
        assert_eq!(
            format_tool_suppression_status(Some(""), 7, 0.5),
            "  generating tool call… 7 tok · 500ms"
        );
        assert_eq!(
            format_tool_suppression_start(None),
            "tool: generating call..."
        );
        assert_eq!(
            format_tool_suppression_start(Some("write")),
            "tool: generating write..."
        );
        assert_eq!(
            format_tool_suppression_heartbeat(Some("write"), 412, 15.0),
            "tool: still generating write (412 tok, 15.0s)..."
        );
        assert_eq!(
            format_tool_suppression_heartbeat(None, 10_500, 30.24),
            "tool: still generating call (10.5k tok, 30.2s)..."
        );
    }

    #[test]
    fn tool_suppression_tty_throttles_and_clears_on_lifecycle_methods() {
        let mut out = Output::detect();
        out.hide_thinking = false;
        let t0 = Instant::now();

        let first = out.advance_tool_suppression(None, t0, true);
        assert_eq!(
            first,
            Some(SuppressionUpdate::TtyProgress(
                format_tool_suppression_status(None, 1, 0.0)
            ))
        );
        assert!(out.tool_status_shown);
        assert_eq!(out.tool_suppressed_tokens, 1);

        // Within 250ms, token counter advances without redrawing.
        let throttled =
            out.advance_tool_suppression(Some("write"), t0 + Duration::from_millis(100), true);
        assert_eq!(throttled, None);
        assert_eq!(out.tool_suppressed_tokens, 2);

        // At 250ms+, redraws with updated name, token count, and elapsed time.
        let redrawn =
            out.advance_tool_suppression(Some("write"), t0 + Duration::from_millis(250), true);
        assert_eq!(
            redrawn,
            Some(SuppressionUpdate::TtyProgress(
                format_tool_suppression_status(Some("write"), 3, 0.25)
            ))
        );

        // write_answer clears the active TTY status line before printing prose.
        assert!(out.write_answer("done"));
        assert!(!out.tool_status_shown);

        // finish_content, clear_suppressed, and flush_suppressed all clear and reset state.
        out.tool_status_shown = true;
        out.finish_content();
        assert!(!out.tool_status_shown);
        assert!(out.tool_suppressed_since.is_none());
        assert_eq!(out.tool_suppressed_tokens, 0);

        let _ = out.advance_tool_suppression(Some("read"), t0, true);
        assert!(out.tool_status_shown);
        out.clear_suppressed();
        assert!(!out.tool_status_shown);
        assert!(out.tool_suppressed_since.is_none());

        let _ = out.advance_tool_suppression(Some("read"), t0, true);
        assert!(out.tool_status_shown);
        let _ = out.flush_suppressed();
        assert!(!out.tool_status_shown);
        assert!(out.tool_suppressed_since.is_none());
    }

    #[test]
    fn tool_suppression_nontty_announces_name_and_emits_heartbeats() {
        let mut out = Output::detect();
        out.hide_thinking = false;
        let t0 = Instant::now();

        assert_eq!(
            out.advance_tool_suppression(None, t0, false),
            Some(SuppressionUpdate::NonTtyLine(
                "tool: generating call...".to_string()
            ))
        );
        // Same unnamed state within 15s stays quiet.
        assert_eq!(
            out.advance_tool_suppression(None, t0 + Duration::from_secs(1), false),
            None
        );
        // Once the tool name becomes known, announce it once.
        assert_eq!(
            out.advance_tool_suppression(Some("write"), t0 + Duration::from_secs(2), false),
            Some(SuppressionUpdate::NonTtyLine(
                "tool: generating write...".to_string()
            ))
        );
        // Repeating the same name within 15s of the announcement stays quiet.
        assert_eq!(
            out.advance_tool_suppression(Some("write"), t0 + Duration::from_secs(16), false),
            None
        );
        // At >= 15s after the last notice, emit a periodic heartbeat.
        assert_eq!(
            out.advance_tool_suppression(Some("write"), t0 + Duration::from_secs(17), false),
            Some(SuppressionUpdate::NonTtyLine(
                "tool: still generating write (5 tok, 17.0s)...".to_string()
            ))
        );
        // Next token right after the heartbeat stays quiet until another 15s pass.
        assert_eq!(
            out.advance_tool_suppression(Some("write"), t0 + Duration::from_secs(20), false),
            None
        );
        assert_eq!(
            out.advance_tool_suppression(Some("write"), t0 + Duration::from_secs(32), false),
            Some(SuppressionUpdate::NonTtyLine(
                "tool: still generating write (7 tok, 32.0s)...".to_string()
            ))
        );

        // Resetting (as happens on </tool_call>) allows a second tool block to announce fresh.
        out.reset_tool_suppression_status();
        assert!(!out.tool_nontty_announced);
        assert!(out.tool_nontty_last_name.is_none());
        assert_eq!(
            out.advance_tool_suppression(Some("bash"), t0 + Duration::from_secs(35), false),
            Some(SuppressionUpdate::NonTtyLine(
                "tool: generating bash...".to_string()
            ))
        );
    }

    #[test]
    fn tool_suppression_respects_hide_thinking() {
        let mut out = Output::detect();
        out.hide_thinking = true;
        let t0 = Instant::now();
        assert_eq!(out.advance_tool_suppression(Some("write"), t0, true), None);
        assert_eq!(out.advance_tool_suppression(Some("write"), t0, false), None);
        assert!(!out.tool_status_shown);
        assert!(!out.tool_nontty_announced);
        assert_eq!(out.tool_suppressed_tokens, 0);
    }

    #[test]
    fn had_tool_suppression_tracks_filtered_markup_and_resets_live_ticker_after_close() {
        let no_filter = Output::detect();
        assert!(!no_filter.had_tool_suppression());

        let mut out = Output::detect().with_tool_filter(true);
        out.hide_thinking = false;
        out.content("plain prose");
        assert!(!out.had_tool_suppression());

        out.content("<tool_call>{\"name\":\"write\"");
        assert!(out.had_tool_suppression());
        assert!(out.tool_suppressed_since.is_some());
        assert_eq!(out.tool_suppressed_tokens, 1);

        out.content(",\"arguments\":{}}</tool_call>");
        assert!(out.had_tool_suppression());
        assert!(out.tool_suppressed_since.is_none());
        assert_eq!(out.tool_suppressed_tokens, 0);
        assert!(!out.tool_status_shown);
    }
}
