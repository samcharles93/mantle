//! Typing while a reply streams.
//!
//! A terminal in canonical mode hands over input a line at a time and echoes
//! it into the reply. For the length of a turn the keys go to a thread
//! instead: stdin switches to non-canonical input without echo, and in a
//! conversation the reply scrolls above an input line pinned to the bottom of
//! the screen. Enter queues the typed message, to be sent when the reply ends;
//! whatever is still unsent comes back at the next prompt. A lone Esc stops the
//! reply. Signals stay on, so Ctrl-C keeps working.
//!
//! Only a terminal on stdin is read, and the bar needs stdout and stderr on a
//! terminal too; piped input and output are untouched.

use std::collections::VecDeque;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Mutex, MutexGuard};

/// The watcher of the turn in progress, if stdin is a terminal.
static ACTIVE: Mutex<Option<imp::Watcher>> = Mutex::new(None);
/// What was typed during turns and not yet taken by the conversation.
static TYPED: Mutex<LineEditor> = Mutex::new(LineEditor::new());
/// Set by a conversation: elsewhere nothing would send a queued message, so
/// there is no bar and only Esc is read.
static BAR: AtomicBool = AtomicBool::new(false);

/// Arrow-key sequences arrive in one read on a local terminal; this is the
/// wait for the rest of one that a slow link split.
#[cfg(unix)]
const SEQUENCE_GAP_MS: i32 = 50;

fn lock<T>(mutex: &Mutex<T>) -> MutexGuard<'_, T> {
    mutex
        .lock()
        .unwrap_or_else(|poisoned| poisoned.into_inner())
}

/// Shows the input bar during the turns that follow.
pub fn enable_bar() {
    BAR.store(true, Ordering::SeqCst);
}

/// Messages queued with Enter, oldest first, and the unsent rest of the line.
#[derive(Debug, Default, PartialEq)]
pub struct Typed {
    pub queued: Vec<String>,
    pub draft: String,
}

/// Takes what was typed during the last turns.
pub fn take() -> Typed {
    lock(&TYPED).take()
}

/// Pops the oldest queued line without disturbing remaining queued lines or
/// the unsubmitted draft, so the streaming input bar keeps showing them across
/// consecutive queued turns.
pub fn pop_queued() -> Option<String> {
    lock(&TYPED).pop_queued()
}

/// Takes only the unsubmitted draft text, leaving the queue untouched.
pub fn take_draft() -> String {
    lock(&TYPED).take_draft()
}

/// Seeds queued lines and a draft in unit tests without opening a terminal.
#[cfg(test)]
pub fn seed_for_test(queued: Vec<String>, draft: &str) {
    let mut editor = lock(&TYPED);
    editor.queued = queued.into();
    editor.draft = draft.to_string();
}

/// Returns the terminal column count used by the prompt divider rule when the
/// interactive chat bar is active on a terminal.
pub fn prompt_cols() -> Option<usize> {
    if !BAR.load(Ordering::SeqCst) {
        return None;
    }
    bar_cols()
}

/// Prints the prompt divider rule matching the streaming input bar when the
/// interactive chat bar is active on a terminal.
pub fn print_prompt_rule() {
    let Some(cols) = prompt_cols() else {
        return;
    };
    let styled = rule_line(cols, 0, true);
    let plain = rule_line(cols, 0, false);
    crate::style::styled_notice(&styled, &plain);
}

#[cfg(unix)]
fn bar_cols() -> Option<usize> {
    imp::bar_cols()
}

#[cfg(windows)]
fn bar_cols() -> Option<usize> {
    use std::io::{self, IsTerminal};
    use std::os::windows::io::AsRawHandle;
    if !(io::stdout().is_terminal() && io::stderr().is_terminal()) {
        return None;
    }
    let (rows, cols) = imp::size(io::stderr().as_raw_handle())?;
    (rows >= 6 && cols >= 20).then_some(cols as usize)
}

#[cfg(not(any(unix, windows)))]
fn bar_cols() -> Option<usize> {
    None
}

/// Stops the watcher and restores the terminal when dropped.
pub struct Guard;

impl Drop for Guard {
    fn drop(&mut self) {
        if let Some(watcher) = lock(&ACTIVE).take() {
            watcher.finish();
        }
    }
}

/// Reads the keys until the guard drops, setting `cancel` on a lone Esc.
pub fn watch(cancel: &'static AtomicBool) -> Guard {
    let mut slot = lock(&ACTIVE);
    if let Some(previous) = slot.take() {
        previous.finish();
    }
    *slot = imp::Watcher::start_stdin(cancel, BAR.load(Ordering::SeqCst), &TYPED);
    Guard
}

/// Runs `f` with the terminal as it was before the turn, for a prompt that
/// reads a line in the middle of one (tool confirmation), then reads again.
pub fn released<T>(f: impl FnOnce() -> T) -> T {
    let paused = lock(&ACTIVE).take().map(|watcher| {
        let cancel = watcher.cancel();
        watcher.finish();
        cancel
    });
    let out = f();
    if let Some(cancel) = paused {
        *lock(&ACTIVE) = imp::Watcher::start_stdin(cancel, BAR.load(Ordering::SeqCst), &TYPED);
    }
    out
}

/// Where the reader is inside an escape sequence.
#[cfg(any(unix, test))]
#[derive(Clone, Copy, Debug, PartialEq)]
enum Escape {
    None,
    /// An Esc with nothing after it yet: a press, or the start of a sequence.
    Started,
    /// `Esc [`: parameters until a final byte in `@..=~`.
    Csi,
    /// `Esc O`: one more byte.
    Ss3,
}

/// The line typed under a streaming reply.
#[derive(Debug)]
pub struct LineEditor {
    draft: String,
    queued: VecDeque<String>,
    #[cfg(any(unix, test))]
    escape: Escape,
    /// The start of a UTF-8 character whose other bytes have not arrived.
    #[cfg(any(unix, test))]
    partial: Vec<u8>,
}

impl LineEditor {
    const fn new() -> Self {
        Self {
            draft: String::new(),
            queued: VecDeque::new(),
            #[cfg(any(unix, test))]
            escape: Escape::None,
            #[cfg(any(unix, test))]
            partial: Vec::new(),
        }
    }

    fn take(&mut self) -> Typed {
        Typed {
            queued: std::mem::take(&mut self.queued).into(),
            draft: std::mem::take(&mut self.draft),
        }
    }

    fn pop_queued(&mut self) -> Option<String> {
        self.queued.pop_front()
    }

    fn take_draft(&mut self) -> String {
        std::mem::take(&mut self.draft)
    }
}

#[cfg(any(unix, test))]
impl LineEditor {
    /// Applies bytes read from the terminal. Invalid UTF-8 is dropped.
    fn feed(&mut self, bytes: &[u8]) {
        self.partial.extend_from_slice(bytes);
        let pending = std::mem::take(&mut self.partial);
        let mut rest = &pending[..];
        loop {
            match std::str::from_utf8(rest) {
                Ok(text) => {
                    text.chars().for_each(|c| self.key(c));
                    return;
                }
                Err(err) => {
                    let (valid, after) = rest.split_at(err.valid_up_to());
                    String::from_utf8_lossy(valid)
                        .chars()
                        .for_each(|c| self.key(c));
                    match err.error_len() {
                        Some(len) => rest = &after[len..],
                        None => {
                            self.partial = after.to_vec();
                            return;
                        }
                    }
                }
            }
        }
    }

    fn key(&mut self, c: char) {
        match self.escape {
            Escape::Started => {
                self.escape = match c {
                    '[' => Escape::Csi,
                    'O' => Escape::Ss3,
                    '\x1b' => Escape::Started,
                    // Alt with a key: neither text nor a stop.
                    _ => Escape::None,
                };
                return;
            }
            Escape::Csi => {
                if ('@'..='~').contains(&c) {
                    self.escape = Escape::None;
                }
                return;
            }
            Escape::Ss3 => {
                self.escape = Escape::None;
                return;
            }
            Escape::None => {}
        }
        if c == '\x1b' {
            self.escape = Escape::Started;
        } else {
            self.edit(c);
        }
    }

    fn esc_pending(&self) -> bool {
        self.escape == Escape::Started
    }

    fn esc_handled(&mut self) {
        self.escape = Escape::None;
    }
}

#[cfg(any(unix, windows, test))]
impl LineEditor {
    fn edit(&mut self, c: char) {
        match c {
            '\r' | '\n' => {
                let line = self.draft.trim();
                if !line.is_empty() {
                    self.queued.push_back(line.to_string());
                }
                self.draft.clear();
            }
            '\x7f' | '\x08' => {
                self.draft.pop();
            }
            // Ctrl-U clears the line, as at the prompt.
            '\x15' => self.draft.clear(),
            c if c.is_control() => {}
            c => self.draft.push(c),
        }
    }

    #[cfg(any(windows, test))]
    fn edit_utf16(&mut self, lead: &mut Option<u16>, unit: u16, repeat: u16) {
        if (0xd800..=0xdbff).contains(&unit) {
            *lead = Some(unit);
            return;
        }
        for c in char::decode_utf16(lead.take().into_iter().chain([unit])).flatten() {
            for _ in 0..repeat {
                self.edit(c);
            }
        }
    }
}

/// The divider rule above the input line (`cols - 1` wide so it never wraps),
/// labelling the queued message count when non-zero.
#[cfg(any(unix, windows, test))]
pub(crate) fn rule_line(cols: usize, queued: usize, styled: bool) -> String {
    let width = cols.saturating_sub(1);
    let rule: String = match queued {
        0 => std::iter::repeat_n('─', width).collect(),
        n => {
            let label = format!(" {n} queued ");
            "──"
                .chars()
                .chain(label.chars())
                .chain(std::iter::repeat('─'))
                .take(width)
                .collect()
        }
    };
    if styled {
        format!("\x1b[2m{rule}\x1b[0m")
    } else {
        rule
    }
}

/// The bar's two rows, `cols` wide at most: a subtle rule (showing queued count
/// when non-zero), and the line being typed (its end, when wider than the screen).
#[cfg(any(unix, windows, test))]
fn bar_rows(cols: usize, editor: &LineEditor, styled: bool) -> (String, String) {
    let width = cols.saturating_sub(1);
    let rule = rule_line(cols, editor.queued.len(), styled);
    let prompt = "> ";
    let room = width.saturating_sub(prompt.chars().count() + 1);
    let count = editor.draft.chars().count();
    let shown: String = editor
        .draft
        .chars()
        .skip(count.saturating_sub(room))
        .collect();
    match styled {
        true => (rule, format!("{prompt}{shown}\x1b[7m \x1b[0m")),
        false => (rule, format!("{prompt}{shown}_")),
    }
}

#[cfg(any(unix, windows))]
struct Bar {
    out: imp::Output,
    rows: u16,
    cols: u16,
    styled: bool,
}

#[cfg(any(unix, windows))]
impl Bar {
    fn open(out: imp::Output) -> Option<Self> {
        let (rows, cols) = imp::size(out)?;
        if rows < 6 || cols < 20 {
            return None;
        }
        // Two index moves scroll when the cursor is on the bottom rows so
        // the last line stays above the bar. Setting the region homes the
        // cursor, hence the save and restore.
        imp::write(
            out,
            &format!("\x1bD\x1bD\x1b[2A\x1b7\x1b[1;{}r\x1b8", rows - 2),
        );
        Some(Self {
            out,
            rows,
            cols,
            styled: crate::style::stderr_styled(),
        })
    }

    fn draw(&self, editor: &LineEditor) {
        let (rule, line) = bar_rows(self.cols as usize, editor, self.styled);
        imp::write(
            self.out,
            &format!(
                "\x1b7\x1b[{};1H\x1b[2K{rule}\x1b[{};1H\x1b[2K{line}\x1b8",
                self.rows - 1,
                self.rows
            ),
        );
    }

    fn resized(&self) -> bool {
        imp::size(self.out).is_some_and(|now| now != (self.rows, self.cols))
    }
}

#[cfg(any(unix, windows))]
impl Drop for Bar {
    fn drop(&mut self) {
        imp::write(
            self.out,
            &format!(
                "\x1b7\x1b[r\x1b[{};1H\x1b[2K\x1b[{};1H\x1b[2K\x1b8",
                self.rows - 1,
                self.rows
            ),
        );
    }
}

#[cfg(unix)]
mod imp {
    use std::mem::MaybeUninit;
    use std::os::fd::RawFd;
    use std::sync::atomic::{AtomicBool, Ordering};
    use std::sync::{Arc, Mutex};
    use std::thread::JoinHandle;

    use super::{Bar, LineEditor, SEQUENCE_GAP_MS, lock};

    pub(super) type Output = RawFd;

    /// How often the thread looks at its stop flag and the screen size.
    const POLL_MS: i32 = 50;

    pub struct Watcher {
        fd: RawFd,
        saved: libc::termios,
        stop: Arc<AtomicBool>,
        cancel: &'static AtomicBool,
        thread: JoinHandle<()>,
    }

    fn is_terminal(fd: RawFd) -> bool {
        // SAFETY: isatty only inspects the descriptor.
        unsafe { libc::isatty(fd) == 1 }
    }

    pub(super) fn bar_cols() -> Option<usize> {
        if !(is_terminal(libc::STDOUT_FILENO) && is_terminal(libc::STDERR_FILENO)) {
            return None;
        }
        let (rows, cols) = size(libc::STDERR_FILENO)?;
        (rows >= 6 && cols >= 20).then_some(cols as usize)
    }

    impl Watcher {
        pub fn start_stdin(
            cancel: &'static AtomicBool,
            bar: bool,
            typed: &'static Mutex<LineEditor>,
        ) -> Option<Self> {
            let out = (bar && is_terminal(libc::STDOUT_FILENO) && is_terminal(libc::STDERR_FILENO))
                .then_some(libc::STDERR_FILENO);
            Self::start(libc::STDIN_FILENO, out, cancel, typed)
        }

        /// Reads keys from `fd` and, with `out`, draws the bar on that
        /// terminal. `None` when `fd` is not a terminal or its mode cannot be
        /// changed.
        pub fn start(
            fd: RawFd,
            out: Option<RawFd>,
            cancel: &'static AtomicBool,
            typed: &'static Mutex<LineEditor>,
        ) -> Option<Self> {
            if !is_terminal(fd) {
                return None;
            }
            let mut saved = MaybeUninit::<libc::termios>::uninit();
            // SAFETY: tcgetattr fills the termios on success, checked before
            // it is read.
            if unsafe { libc::tcgetattr(fd, saved.as_mut_ptr()) } != 0 {
                return None;
            }
            // SAFETY: tcgetattr succeeded, so the struct is initialised.
            let saved = unsafe { saved.assume_init() };
            let mut keys = saved;
            keys.c_lflag &= !(libc::ICANON | libc::ECHO);
            keys.c_cc[libc::VMIN] = 0;
            keys.c_cc[libc::VTIME] = 0;
            // SAFETY: `keys` is a valid termios derived from the current one.
            if unsafe { libc::tcsetattr(fd, libc::TCSANOW, &keys) } != 0 {
                return None;
            }
            let bar = out.and_then(Bar::open);
            if let Some(bar) = &bar {
                bar.draw(&lock(typed));
            }
            let stop = Arc::new(AtomicBool::new(false));
            let spawned = {
                let stop = Arc::clone(&stop);
                std::thread::Builder::new()
                    .name("keys".into())
                    .spawn(move || read_loop(fd, out, bar, &stop, cancel, typed))
            };
            match spawned {
                Ok(thread) => Some(Self {
                    fd,
                    saved,
                    stop,
                    cancel,
                    thread,
                }),
                Err(_) => {
                    restore(fd, &saved);
                    None
                }
            }
        }

        pub fn cancel(&self) -> &'static AtomicBool {
            self.cancel
        }

        /// Stops the thread, which takes the bar down, then puts the terminal
        /// back as it was. The join comes first so nothing reads the terminal
        /// once the prompt returns.
        pub fn finish(self) {
            self.stop.store(true, Ordering::SeqCst);
            let _ = self.thread.join();
            restore(self.fd, &self.saved);
        }
    }

    fn restore(fd: RawFd, saved: &libc::termios) {
        // SAFETY: `saved` came from tcgetattr on this descriptor.
        unsafe { libc::tcsetattr(fd, libc::TCSANOW, saved) };
    }

    enum Ready {
        Input,
        Timeout,
        /// Hang-up or error: nothing to read, and poll would not wait.
        Closed,
    }

    fn poll(fd: RawFd, timeout_ms: i32) -> Ready {
        let mut entry = libc::pollfd {
            fd,
            events: libc::POLLIN,
            revents: 0,
        };
        // SAFETY: one valid pollfd entry.
        let ready = unsafe { libc::poll(&mut entry, 1, timeout_ms) };
        match ready {
            0 => Ready::Timeout,
            _ if ready > 0 && entry.revents & libc::POLLIN != 0 => Ready::Input,
            _ if ready < 0
                && std::io::Error::last_os_error().kind() == std::io::ErrorKind::Interrupted =>
            {
                Ready::Timeout
            }
            _ => Ready::Closed,
        }
    }

    pub(super) fn size(fd: RawFd) -> Option<(u16, u16)> {
        let mut ws = MaybeUninit::<libc::winsize>::zeroed();
        // SAFETY: TIOCGWINSZ fills a winsize on success, checked before it is
        // read.
        if unsafe { libc::ioctl(fd, libc::TIOCGWINSZ, ws.as_mut_ptr()) } != 0 {
            return None;
        }
        // SAFETY: zero-initialised and filled by a successful ioctl.
        let ws = unsafe { ws.assume_init() };
        Some((ws.ws_row, ws.ws_col))
    }

    pub(super) fn write(out: Output, text: &str) {
        use std::io::Write;
        let mut stdout = std::io::stdout().lock();
        let _stderr = std::io::stderr().lock();
        let _ = stdout.flush();
        let mut bytes = text.as_bytes();
        while !bytes.is_empty() {
            // SAFETY: `bytes` is valid for its length.
            let n = unsafe { libc::write(out, bytes.as_ptr().cast(), bytes.len()) };
            match usize::try_from(n) {
                Ok(n) if n > 0 => bytes = &bytes[n..],
                _ if std::io::Error::last_os_error().kind() == std::io::ErrorKind::Interrupted => {}
                _ => return,
            }
        }
    }

    fn read_loop(
        fd: RawFd,
        out: Option<RawFd>,
        mut bar: Option<Bar>,
        stop: &AtomicBool,
        cancel: &AtomicBool,
        typed: &Mutex<LineEditor>,
    ) {
        let mut buf = [0u8; 256];
        while !stop.load(Ordering::SeqCst) {
            if bar.as_ref().is_some_and(Bar::resized) {
                drop(bar.take());
                bar = out.and_then(Bar::open);
                if let Some(bar) = &bar {
                    bar.draw(&lock(typed));
                }
            }
            match poll(fd, POLL_MS) {
                Ready::Timeout => continue,
                Ready::Closed => {
                    std::thread::sleep(std::time::Duration::from_millis(POLL_MS as u64));
                    continue;
                }
                Ready::Input => {}
            }
            // SAFETY: `buf` is valid for `buf.len()` bytes.
            let n = unsafe { libc::read(fd, buf.as_mut_ptr().cast(), buf.len()) };
            let Ok(n) = usize::try_from(n) else { continue };
            let esc_pending = {
                let mut editor = lock(typed);
                editor.feed(&buf[..n]);
                editor.esc_pending()
            };
            if esc_pending && !matches!(poll(fd, SEQUENCE_GAP_MS), Ready::Input) {
                lock(typed).esc_handled();
                cancel.store(true, Ordering::SeqCst);
            }
            if let Some(bar) = &bar {
                bar.draw(&lock(typed));
            }
        }
    }
}

#[cfg(windows)]
mod windows;
#[cfg(windows)]
use windows as imp;

#[cfg(not(any(unix, windows)))]
mod imp {
    use std::sync::Mutex;
    use std::sync::atomic::AtomicBool;

    use super::LineEditor;

    pub enum Watcher {}

    impl Watcher {
        pub fn start_stdin(
            _cancel: &'static AtomicBool,
            _bar: bool,
            _typed: &'static Mutex<LineEditor>,
        ) -> Option<Self> {
            None
        }

        pub fn cancel(&self) -> &'static AtomicBool {
            match *self {}
        }

        pub fn finish(self) {
            match self {}
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn typed(chunks: &[&[u8]]) -> LineEditor {
        let mut editor = LineEditor::new();
        for chunk in chunks {
            editor.feed(chunk);
        }
        editor
    }

    #[test]
    fn split_console_characters_and_repeats_edit_the_same_draft() {
        let mut editor = LineEditor::new();
        let mut lead = None;
        for (unit, repeat) in [
            (0xd83d, 1),
            (0xde00, 2),
            (8, 1),
            (13, 1),
            (0xd800, 1),
            (97, 3),
        ] {
            editor.edit_utf16(&mut lead, unit, repeat);
        }
        assert_eq!(
            editor.take(),
            Typed {
                queued: vec!["😀".into()],
                draft: "aaa".into(),
            }
        );
    }

    #[test]
    fn enter_queues_the_line_and_the_rest_stays_a_draft() {
        let mut editor = typed(&[b"first\r", b"  \r", b"second\n", b"third"]);
        assert!(!editor.esc_pending());
        assert_eq!(
            editor.take(),
            Typed {
                queued: vec!["first".into(), "second".into()],
                draft: "third".into(),
            },
            "an empty line queues nothing"
        );
        assert_eq!(editor.take(), Typed::default(), "take empties it");
    }

    #[test]
    fn backspace_and_ctrl_u_edit_the_draft() {
        let mut editor = typed(&[b"helo\x7f\x7flp", b" me\x08\x08\x08", b"!"]);
        assert_eq!(editor.take().draft, "help!");
        let mut editor = typed(&[b"all of this goes", b"\x15kept"]);
        assert_eq!(editor.take().draft, "kept", "Ctrl-U clears the whole line");
    }

    #[test]
    fn a_character_split_across_reads_is_joined() {
        // "é" is c3 a9, "→" is e2 86 92; invalid bytes are dropped.
        let mut editor = typed(&[b"caf\xc3", b"\xa9 \xe2\x86", b"\x92 \xff!"]);
        assert_eq!(editor.take().draft, "café → !");
    }

    #[test]
    fn escape_sequences_are_not_text_and_not_a_stop() {
        // Up arrow, F5, SS3 Home, Alt-x, then a sequence split across reads.
        let mut editor = typed(&[
            b"a\x1b[A",
            b"\x1b[15~b",
            b"\x1bOHc",
            b"\x1bxd",
            b"\x1b",
            b"[Be",
        ]);
        assert!(!editor.esc_pending());
        assert_eq!(editor.take().draft, "abcde");
    }

    #[test]
    fn a_trailing_esc_is_pending_until_handled() {
        let mut editor = typed(&[b"text\x1b"]);
        assert!(editor.esc_pending(), "a read ending in Esc may be a press");
        editor.esc_handled();
        editor.feed(b"[A");
        assert_eq!(
            editor.take().draft,
            "text[A",
            "after a handled press, the next bytes are text again"
        );
    }

    #[test]
    fn the_bar_shows_queued_count_and_fits_the_width() {
        let mut editor = typed(&[b"one\r", b"a long draft that will not fit"]);
        let (rule, line) = bar_rows(30, &editor, false);
        assert_eq!(rule.chars().count(), 29, "one column spare, so no wrap");
        assert!(rule.starts_with("── 1 queued ─"), "{rule}");
        // 29 columns: the prompt, the last 26 characters of the draft and the
        // cursor.
        assert_eq!(
            line, "> ng draft that will not fit_",
            "the end of the draft shows"
        );
        editor.take();
        let (rule, line) = bar_rows(80, &editor, false);
        assert_eq!(rule.chars().count(), 79);
        assert!(rule.chars().all(|c| c == '─'), "{rule}");
        assert_eq!(line, "> _");
    }

    #[test]
    fn pop_queued_preserves_remaining_queue_and_draft_for_the_bar() {
        let mut editor = typed(&[b"/tools code\r", b"/tools coding\r", b"testing..."]);
        assert_eq!(editor.pop_queued().as_deref(), Some("/tools code"));
        let (rule, line) = bar_rows(30, &editor, false);
        assert!(rule.starts_with("── 1 queued ─"), "{rule}");
        assert_eq!(line, "> testing..._");

        assert_eq!(editor.pop_queued().as_deref(), Some("/tools coding"));
        let (rule, line) = bar_rows(30, &editor, false);
        assert!(rule.chars().all(|c| c == '─'), "{rule}");
        assert_eq!(line, "> testing..._");

        assert_eq!(editor.pop_queued(), None);
        assert_eq!(editor.take_draft(), "testing...");
        assert_eq!(editor.take(), Typed::default());
    }

    #[test]
    fn rule_line_matches_bar_width_plain_and_styled() {
        let plain = rule_line(40, 0, false);
        assert_eq!(plain.chars().count(), 39);
        assert!(plain.chars().all(|c| c == '─'), "{plain}");
        let styled = rule_line(40, 0, true);
        assert_eq!(styled, format!("\x1b[2m{plain}\x1b[0m"));
    }
}

#[cfg(all(test, target_os = "linux"))]
mod pty_tests {
    use std::os::fd::RawFd;
    use std::sync::Mutex;
    use std::sync::atomic::{AtomicBool, Ordering};
    use std::time::{Duration, Instant};

    use super::LineEditor;
    use super::imp::Watcher;

    /// A pseudo-terminal pair: keys written to `master` arrive on `slave`, and
    /// what is drawn on `slave` can be read from `master`.
    struct Pty {
        master: RawFd,
        slave: RawFd,
    }

    impl Pty {
        fn open(rows: u16, cols: u16) -> Self {
            let (mut master, mut slave) = (0, 0);
            let ws = libc::winsize {
                ws_row: rows,
                ws_col: cols,
                ws_xpixel: 0,
                ws_ypixel: 0,
            };
            // SAFETY: openpty writes both descriptors on success; the name and
            // termios are optional and null, the window size is valid.
            let rc = unsafe {
                libc::openpty(
                    &mut master,
                    &mut slave,
                    std::ptr::null_mut(),
                    std::ptr::null(),
                    &ws,
                )
            };
            assert_eq!(rc, 0, "openpty: {}", std::io::Error::last_os_error());
            Self { master, slave }
        }

        fn press(&self, keys: &[u8]) {
            // SAFETY: `keys` is valid for its length.
            let n = unsafe { libc::write(self.master, keys.as_ptr().cast(), keys.len()) };
            assert_eq!(n, keys.len() as isize, "write to the pty master");
        }

        /// Everything drawn on the slave so far.
        fn drawn(&self) -> String {
            let mut out = Vec::new();
            let mut buf = [0u8; 4096];
            loop {
                let mut entry = libc::pollfd {
                    fd: self.master,
                    events: libc::POLLIN,
                    revents: 0,
                };
                // SAFETY: one valid pollfd entry.
                if unsafe { libc::poll(&mut entry, 1, 100) } <= 0 {
                    break;
                }
                // SAFETY: `buf` is valid for its length.
                let n = unsafe { libc::read(self.master, buf.as_mut_ptr().cast(), buf.len()) };
                let Ok(n) = usize::try_from(n) else { break };
                if n == 0 {
                    break;
                }
                out.extend_from_slice(&buf[..n]);
            }
            String::from_utf8_lossy(&out).into_owned()
        }

        fn lflag(&self) -> libc::tcflag_t {
            let mut t = std::mem::MaybeUninit::<libc::termios>::uninit();
            // SAFETY: checked tcgetattr on an open terminal.
            assert_eq!(unsafe { libc::tcgetattr(self.slave, t.as_mut_ptr()) }, 0);
            // SAFETY: tcgetattr succeeded.
            unsafe { t.assume_init() }.c_lflag
        }
    }

    impl Drop for Pty {
        fn drop(&mut self) {
            // SAFETY: both descriptors came from openpty and are closed once.
            unsafe {
                libc::close(self.master);
                libc::close(self.slave);
            }
        }
    }

    fn within(limit: Duration, done: impl Fn() -> bool) -> bool {
        let start = Instant::now();
        while start.elapsed() < limit {
            if done() {
                return true;
            }
            std::thread::sleep(Duration::from_millis(5));
        }
        done()
    }

    #[test]
    fn a_lone_esc_cancels_and_the_terminal_is_restored() {
        static CANCEL: AtomicBool = AtomicBool::new(false);
        static TYPED: Mutex<LineEditor> = Mutex::new(LineEditor::new());
        let pty = Pty::open(24, 80);
        let before = pty.lflag();
        assert!(before & libc::ICANON != 0, "a new pty starts canonical");
        let watcher =
            Watcher::start(pty.slave, None, &CANCEL, &TYPED).expect("a pty is a terminal");
        assert_eq!(
            pty.lflag() & (libc::ICANON | libc::ECHO),
            0,
            "keys arrive one at a time, unechoed"
        );
        pty.press(b"\x1b");
        assert!(
            within(Duration::from_secs(2), || CANCEL.load(Ordering::SeqCst)),
            "Esc must set the flag"
        );
        watcher.finish();
        assert_eq!(pty.lflag(), before, "finish restores the terminal");
    }

    #[test]
    fn typed_keys_queue_and_arrow_keys_do_not_cancel() {
        static CANCEL: AtomicBool = AtomicBool::new(false);
        static TYPED: Mutex<LineEditor> = Mutex::new(LineEditor::new());
        let pty = Pty::open(24, 80);
        let watcher =
            Watcher::start(pty.slave, None, &CANCEL, &TYPED).expect("a pty is a terminal");
        // As a terminal sends them: each key or sequence in one write.
        for keys in [&b"\x1b[A"[..], b"\x1b[15~", b"next ", b"one\r", b"draft"] {
            pty.press(keys);
        }
        assert!(
            within(Duration::from_secs(2), || TYPED.lock().unwrap().draft
                == "draft"),
            "the keys must reach the line"
        );
        assert!(
            !within(Duration::from_millis(200), || CANCEL.load(Ordering::SeqCst)),
            "escape sequences and text must not cancel"
        );
        // The control: the same watcher still stops on a lone Esc.
        pty.press(b"\x1b");
        assert!(
            within(Duration::from_secs(2), || CANCEL.load(Ordering::SeqCst)),
            "a lone Esc after them must still cancel"
        );
        watcher.finish();
        let typed = TYPED.lock().unwrap().take();
        assert_eq!(typed.queued, vec!["next one".to_string()]);
        assert_eq!(typed.draft, "draft");
    }

    #[test]
    fn the_bar_holds_the_bottom_rows_until_the_turn_ends() {
        static CANCEL: AtomicBool = AtomicBool::new(false);
        static TYPED: Mutex<LineEditor> = Mutex::new(LineEditor::new());
        let pty = Pty::open(24, 80);
        let watcher = Watcher::start(pty.slave, Some(pty.slave), &CANCEL, &TYPED)
            .expect("a pty is a terminal");
        pty.press(b"hi");
        assert!(within(Duration::from_secs(2), || TYPED
            .lock()
            .unwrap()
            .draft
            == "hi"));
        // The draw after a key follows the feed; give it a poll cycle.
        std::thread::sleep(Duration::from_millis(100));
        let open = pty.drawn();
        assert!(
            open.contains("\x1b[1;22r"),
            "the reply scrolls in rows 1-22: {open:?}"
        );
        assert!(
            open.contains("\x1b[24;1H\x1b[2K> hi"),
            "the line is drawn on row 24: {open:?}"
        );
        watcher.finish();
        let close = pty.drawn();
        assert!(
            close.contains("\x1b[r"),
            "the whole screen is given back: {close:?}"
        );
    }

    #[test]
    fn the_bar_renders_existing_queue_and_draft_immediately_on_open() {
        static CANCEL: AtomicBool = AtomicBool::new(false);
        static TYPED: Mutex<LineEditor> = Mutex::new(LineEditor::new());
        {
            let mut editor = TYPED.lock().unwrap();
            editor.take();
            editor.feed(b"second msg\rtesting...");
        }
        let pty = Pty::open(24, 80);
        let watcher = Watcher::start(pty.slave, Some(pty.slave), &CANCEL, &TYPED)
            .expect("a pty is a terminal");
        let open = pty.drawn();
        assert!(
            open.contains("── 1 queued ─"),
            "remaining queue count must render immediately on open: {open:?}"
        );
        assert!(
            open.contains("> testing..."),
            "existing draft must render immediately on open: {open:?}"
        );
        watcher.finish();
        TYPED.lock().unwrap().take();
    }

    #[test]
    fn a_small_screen_or_a_pipe_gets_no_bar() {
        static CANCEL: AtomicBool = AtomicBool::new(false);
        static TYPED: Mutex<LineEditor> = Mutex::new(LineEditor::new());
        let pty = Pty::open(4, 80);
        let watcher = Watcher::start(pty.slave, Some(pty.slave), &CANCEL, &TYPED)
            .expect("a pty is a terminal");
        std::thread::sleep(Duration::from_millis(100));
        watcher.finish();
        assert!(
            !pty.drawn().contains("\x1b[1;"),
            "four rows leave no room for a bar"
        );

        let mut fds = [0; 2];
        // SAFETY: pipe writes two descriptors into the array on success.
        assert_eq!(unsafe { libc::pipe(fds.as_mut_ptr()) }, 0);
        assert!(Watcher::start(fds[0], None, &CANCEL, &TYPED).is_none());
        // SAFETY: both descriptors came from pipe and are closed once.
        unsafe {
            libc::close(fds[0]);
            libc::close(fds[1]);
        }
    }
}
