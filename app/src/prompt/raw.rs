//! Multi-line terminal prompt editor with Shift-Enter support.
//!
//! On Unix terminals this drives raw mode directly so Kitty keyboard protocol
//! (`\x1b[13;2u`), xterm `modifyOtherKeys` (`\x1b[27;2;13~`), and `Esc+Enter`
//! all insert newlines on `Shift-Enter`, while plain `Enter` submits the
//! message. History uses rustyline's `#V2` file format so existing history
//! files remain compatible.

use super::SlashCompletion;

const HISTORY_LIMIT: usize = 1000;
const HISTORY_HEADER: &str = "#V2";

/// Key events produced by [`KeyParser`].
#[derive(Clone, Debug, PartialEq, Eq)]
pub(crate) enum Key {
    Char(char),
    Paste(String),
    Enter,
    Newline,
    Tab,
    BackTab,
    Escape,
    Backspace,
    Delete,
    Left,
    Right,
    Up,
    Down,
    Home,
    End,
    WordLeft,
    WordRight,
    KillToStart,
    KillToEnd,
    KillWordBack,
    ClearScreen,
    Interrupt,
    Eof,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum ParseState {
    Normal,
    Esc,
    Csi,
    Ss3,
    Paste,
    PasteEsc,
    PasteCsi,
}

/// Stateful byte/char decoder for terminal input, including Kitty CSI-u,
/// xterm `modifyOtherKeys`, bracketed paste, and standard VT sequences.
#[derive(Debug)]
pub(crate) struct KeyParser {
    state: ParseState,
    buf: String,
    paste: String,
    utf8: Vec<u8>,
}

impl KeyParser {
    pub(crate) fn new() -> Self {
        Self {
            state: ParseState::Normal,
            buf: String::new(),
            paste: String::new(),
            utf8: Vec::new(),
        }
    }

    #[cfg(unix)]
    pub(crate) fn esc_pending(&self) -> bool {
        self.state == ParseState::Esc
    }

    /// Aborts a lone `Esc` wait once the inter-byte timeout expires and emits
    /// `Key::Escape`.
    #[cfg(unix)]
    pub(crate) fn finish_esc(&mut self, out: &mut Vec<Key>) {
        if self.state == ParseState::Esc {
            self.state = ParseState::Normal;
            out.push(Key::Escape);
        }
    }

    /// Feeds raw bytes from the terminal and appends decoded keys to `out`.
    pub(crate) fn feed(&mut self, bytes: &[u8], out: &mut Vec<Key>) {
        self.utf8.extend_from_slice(bytes);
        let pending = std::mem::take(&mut self.utf8);
        let mut rest = &pending[..];
        loop {
            match std::str::from_utf8(rest) {
                Ok(text) => {
                    for ch in text.chars() {
                        self.push_char(ch, out);
                    }
                    return;
                }
                Err(err) => {
                    let (valid, after) = rest.split_at(err.valid_up_to());
                    for ch in String::from_utf8_lossy(valid).chars() {
                        self.push_char(ch, out);
                    }
                    match err.error_len() {
                        Some(len) => rest = &after[len..],
                        None => {
                            self.utf8 = after.to_vec();
                            return;
                        }
                    }
                }
            }
        }
    }

    fn push_char(&mut self, ch: char, out: &mut Vec<Key>) {
        match self.state {
            ParseState::Normal => self.push_normal(ch, out),
            ParseState::Esc => self.push_esc(ch, out),
            ParseState::Csi => self.push_csi(ch, out),
            ParseState::Ss3 => {
                self.state = ParseState::Normal;
                if let Some(key) = decode_ss3(ch) {
                    out.push(key);
                }
            }
            ParseState::Paste => {
                if ch == '\x1b' {
                    self.state = ParseState::PasteEsc;
                } else {
                    self.paste.push(ch);
                }
            }
            ParseState::PasteEsc => {
                if ch == '[' {
                    self.buf.clear();
                    self.state = ParseState::PasteCsi;
                } else {
                    self.paste.push('\x1b');
                    self.paste.push(ch);
                    self.state = ParseState::Paste;
                }
            }
            ParseState::PasteCsi => {
                if ('@'..='~').contains(&ch) {
                    if ch == '~' && self.buf == "201" {
                        let raw = std::mem::take(&mut self.paste);
                        let normalized = raw.replace("\r\n", "\n").replace('\r', "\n");
                        if !normalized.is_empty() {
                            out.push(Key::Paste(normalized));
                        }
                        self.state = ParseState::Normal;
                    } else {
                        self.paste.push_str("\x1b[");
                        self.paste.push_str(&self.buf);
                        self.paste.push(ch);
                        self.state = ParseState::Paste;
                    }
                    self.buf.clear();
                } else if self.buf.len() < 16 {
                    self.buf.push(ch);
                } else {
                    self.paste.push_str("\x1b[");
                    self.paste.push_str(&self.buf);
                    self.paste.push(ch);
                    self.buf.clear();
                    self.state = ParseState::Paste;
                }
            }
        }
    }

    fn push_normal(&mut self, ch: char, out: &mut Vec<Key>) {
        match ch {
            '\x1b' => self.state = ParseState::Esc,
            '\r' => out.push(Key::Enter),
            '\n' => out.push(Key::Newline),
            '\t' => out.push(Key::Tab),
            '\x03' => out.push(Key::Interrupt),
            '\x04' => out.push(Key::Eof),
            '\x01' => out.push(Key::Home),
            '\x05' => out.push(Key::End),
            '\x02' => out.push(Key::Left),
            '\x06' => out.push(Key::Right),
            '\x10' => out.push(Key::Up),
            '\x0e' => out.push(Key::Down),
            '\x0b' => out.push(Key::KillToEnd),
            '\x0c' => out.push(Key::ClearScreen),
            '\x15' => out.push(Key::KillToStart),
            '\x17' => out.push(Key::KillWordBack),
            '\x7f' | '\x08' => out.push(Key::Backspace),
            c if c.is_control() => {}
            c => out.push(Key::Char(c)),
        }
    }

    fn push_esc(&mut self, ch: char, out: &mut Vec<Key>) {
        match ch {
            '[' => {
                self.buf.clear();
                self.state = ParseState::Csi;
            }
            'O' => self.state = ParseState::Ss3,
            '\x1b' => self.state = ParseState::Esc,
            '\r' | '\n' => {
                self.state = ParseState::Normal;
                out.push(Key::Newline);
            }
            '\x7f' | '\x08' => {
                self.state = ParseState::Normal;
                out.push(Key::KillWordBack);
            }
            'b' | 'B' => {
                self.state = ParseState::Normal;
                out.push(Key::WordLeft);
            }
            'f' | 'F' => {
                self.state = ParseState::Normal;
                out.push(Key::WordRight);
            }
            _ => self.state = ParseState::Normal,
        }
    }

    fn push_csi(&mut self, ch: char, out: &mut Vec<Key>) {
        if ('@'..='~').contains(&ch) {
            let params = std::mem::take(&mut self.buf);
            if ch == '~' && params == "200" {
                self.paste.clear();
                self.state = ParseState::Paste;
                return;
            }
            self.state = ParseState::Normal;
            if let Some(key) = decode_csi(&params, ch) {
                out.push(key);
            }
        } else if self.buf.len() < 64 {
            self.buf.push(ch);
        } else {
            self.buf.clear();
            self.state = ParseState::Normal;
        }
    }
}

fn decode_ss3(final_byte: char) -> Option<Key> {
    match final_byte {
        'A' => Some(Key::Up),
        'B' => Some(Key::Down),
        'C' => Some(Key::Right),
        'D' => Some(Key::Left),
        'H' => Some(Key::Home),
        'F' => Some(Key::End),
        'M' => Some(Key::Enter),
        _ => None,
    }
}

fn parse_subparam(field: Option<&str>, sub: usize) -> Option<u32> {
    field?.split(':').nth(sub)?.parse::<u32>().ok()
}

fn decode_modifiers(raw: Option<u32>) -> (bool, bool, bool) {
    let bits = raw.unwrap_or(1).saturating_sub(1);
    let shift = (bits & 1) != 0;
    let alt = (bits & 2) != 0;
    let ctrl = (bits & 4) != 0;
    (shift, alt, ctrl)
}

fn decode_csi(params: &str, final_byte: char) -> Option<Key> {
    let parts: Vec<&str> = if params.is_empty() {
        Vec::new()
    } else {
        params.split(';').collect()
    };
    if final_byte == 'u' {
        return decode_kitty_u(&parts);
    }
    let first = parse_subparam(parts.first().copied(), 0);
    let (shift, alt, ctrl) = decode_modifiers(parse_subparam(parts.get(1).copied(), 0));
    match final_byte {
        'A' => Some(Key::Up),
        'B' => Some(Key::Down),
        'C' => Some(if ctrl || alt {
            Key::WordRight
        } else {
            Key::Right
        }),
        'D' => Some(if ctrl || alt {
            Key::WordLeft
        } else {
            Key::Left
        }),
        'H' => Some(Key::Home),
        'F' => Some(Key::End),
        'Z' => Some(Key::BackTab),
        '~' => match first {
            Some(1 | 7) => Some(Key::Home),
            Some(4 | 8) => Some(Key::End),
            Some(3) => Some(Key::Delete),
            Some(27) => {
                // xterm modifyOtherKeys: CSI 27 ; <mods> ; <codepoint> ~
                let code = parse_subparam(parts.get(2).copied(), 0)?;
                decode_codepoint(code, None, shift, alt, ctrl)
            }
            _ => None,
        },
        _ => None,
    }
}

fn decode_kitty_u(parts: &[&str]) -> Option<Key> {
    // Reject private-prefixed sequences like `CSI ? ... u` (status replies).
    let first_field = parts.first().copied()?;
    if first_field.starts_with(['?', '>', '<', '=']) {
        return None;
    }
    // Ignore key-release events (event_type == 3).
    if parse_subparam(parts.get(1).copied(), 1) == Some(3) {
        return None;
    }
    let code = parse_subparam(Some(first_field), 0)?;
    let shifted = parse_subparam(Some(first_field), 1);
    let (shift, alt, ctrl) = decode_modifiers(parse_subparam(parts.get(1).copied(), 0));
    decode_codepoint(code, shifted, shift, alt, ctrl)
}

fn decode_codepoint(
    code: u32,
    shifted: Option<u32>,
    shift: bool,
    alt: bool,
    ctrl: bool,
) -> Option<Key> {
    match code {
        // Enter or keypad Enter
        13 | 57414 => {
            if shift || alt || ctrl {
                Some(Key::Newline)
            } else {
                Some(Key::Enter)
            }
        }
        9 => Some(if shift { Key::BackTab } else { Key::Tab }),
        27 if !ctrl && !alt => Some(Key::Escape),
        127 | 8 => Some(if ctrl || alt {
            Key::KillWordBack
        } else {
            Key::Backspace
        }),
        // Ctrl-letter shortcuts
        99 if ctrl && !alt => Some(Key::Interrupt),
        100 if ctrl && !alt => Some(Key::Eof),
        97 if ctrl && !alt => Some(Key::Home),
        101 if ctrl && !alt => Some(Key::End),
        98 if ctrl && !alt => Some(Key::Left),
        102 if ctrl && !alt => Some(Key::Right),
        112 if ctrl && !alt => Some(Key::Up),
        110 if ctrl && !alt => Some(Key::Down),
        107 if ctrl && !alt => Some(Key::KillToEnd),
        108 if ctrl && !alt => Some(Key::ClearScreen),
        117 if ctrl && !alt => Some(Key::KillToStart),
        119 if ctrl && !alt => Some(Key::KillWordBack),
        106 if ctrl && !alt => Some(Key::Newline),
        // Alt-letter navigation
        98 | 66 if alt && !ctrl => Some(Key::WordLeft),
        102 | 70 if alt && !ctrl => Some(Key::WordRight),
        _ if !ctrl && !alt => {
            let effective = if shift { shifted.unwrap_or(code) } else { code };
            char::from_u32(effective)
                .filter(|c| !c.is_control())
                .map(Key::Char)
        }
        _ => None,
    }
}

/// Multi-line editing buffer with history navigation.
#[derive(Debug)]
pub(crate) struct Buffer<'a> {
    text: String,
    cursor: usize,
    history: &'a [String],
    history_idx: Option<usize>,
    draft: String,
}

impl<'a> Buffer<'a> {
    pub(crate) fn new(history: &'a [String], initial: &str) -> Self {
        Self {
            text: initial.to_string(),
            cursor: initial.len(),
            history,
            history_idx: None,
            draft: String::new(),
        }
    }

    pub(crate) fn text(&self) -> &str {
        &self.text
    }

    #[cfg(unix)]
    pub(crate) fn is_empty(&self) -> bool {
        self.text.is_empty()
    }

    pub(crate) fn replace(&mut self, text: &str) {
        self.text = text.to_string();
        self.cursor = self.text.len();
        self.history_idx = None;
    }

    pub(crate) fn apply(&mut self, key: Key) {
        match key {
            Key::Char(c) => {
                self.text.insert(self.cursor, c);
                self.cursor += c.len_utf8();
            }
            Key::Paste(s) => {
                self.text.insert_str(self.cursor, &s);
                self.cursor += s.len();
            }
            Key::Newline => {
                self.text.insert(self.cursor, '\n');
                self.cursor += 1;
            }
            Key::Backspace => {
                if self.cursor > 0 {
                    let prev = prev_char_boundary(&self.text, self.cursor);
                    self.text.drain(prev..self.cursor);
                    self.cursor = prev;
                }
            }
            Key::Delete => {
                if self.cursor < self.text.len() {
                    let next = next_char_boundary(&self.text, self.cursor);
                    self.text.drain(self.cursor..next);
                }
            }
            Key::Left => {
                if self.cursor > 0 {
                    self.cursor = prev_char_boundary(&self.text, self.cursor);
                }
            }
            Key::Right => {
                if self.cursor < self.text.len() {
                    self.cursor = next_char_boundary(&self.text, self.cursor);
                }
            }
            Key::Home => {
                self.cursor = line_start(&self.text, self.cursor);
            }
            Key::End => {
                self.cursor = line_end(&self.text, self.cursor);
            }
            Key::WordLeft => {
                self.cursor = word_left(&self.text, self.cursor);
            }
            Key::WordRight => {
                self.cursor = word_right(&self.text, self.cursor);
            }
            Key::KillToStart => {
                let start = line_start(&self.text, self.cursor);
                self.text.drain(start..self.cursor);
                self.cursor = start;
            }
            Key::KillToEnd => {
                let end = line_end(&self.text, self.cursor);
                self.text.drain(self.cursor..end);
            }
            Key::KillWordBack => {
                let prev = word_left(&self.text, self.cursor);
                self.text.drain(prev..self.cursor);
                self.cursor = prev;
            }
            Key::Up => self.move_up(),
            Key::Down => self.move_down(),
            Key::Enter
            | Key::Tab
            | Key::BackTab
            | Key::Escape
            | Key::ClearScreen
            | Key::Interrupt
            | Key::Eof => {}
        }
    }

    fn move_up(&mut self) {
        let cur_start = line_start(&self.text, self.cursor);
        if cur_start > 0 {
            let col_chars = self.text[cur_start..self.cursor].chars().count();
            let prev_end = cur_start - 1;
            let prev_start = line_start(&self.text, prev_end);
            self.cursor =
                byte_at_char_col(&self.text[prev_start..prev_end], col_chars) + prev_start;
            return;
        }
        if self.history.is_empty() {
            return;
        }
        let next_idx = match self.history_idx {
            None => {
                self.draft = std::mem::take(&mut self.text);
                self.history.len() - 1
            }
            Some(0) => return,
            Some(idx) => idx - 1,
        };
        self.history_idx = Some(next_idx);
        self.text = self.history[next_idx].clone();
        self.cursor = self.text.len();
    }

    fn move_down(&mut self) {
        let cur_end = line_end(&self.text, self.cursor);
        if cur_end < self.text.len() {
            let cur_start = line_start(&self.text, self.cursor);
            let col_chars = self.text[cur_start..self.cursor].chars().count();
            let next_start = cur_end + 1;
            let next_end = line_end(&self.text, next_start);
            self.cursor =
                byte_at_char_col(&self.text[next_start..next_end], col_chars) + next_start;
            return;
        }
        let Some(idx) = self.history_idx else {
            return;
        };
        if idx + 1 < self.history.len() {
            let next_idx = idx + 1;
            self.history_idx = Some(next_idx);
            self.text = self.history[next_idx].clone();
        } else {
            self.history_idx = None;
            self.text = std::mem::take(&mut self.draft);
        }
        self.cursor = self.text.len();
    }
}

fn prev_char_boundary(s: &str, idx: usize) -> usize {
    let mut i = idx.saturating_sub(1);
    while i > 0 && !s.is_char_boundary(i) {
        i -= 1;
    }
    i
}

fn next_char_boundary(s: &str, idx: usize) -> usize {
    let mut i = idx + 1;
    while i < s.len() && !s.is_char_boundary(i) {
        i += 1;
    }
    i.min(s.len())
}

fn line_start(s: &str, cursor: usize) -> usize {
    s[..cursor].rfind('\n').map_or(0, |pos| pos + 1)
}

fn line_end(s: &str, cursor: usize) -> usize {
    s[cursor..].find('\n').map_or(s.len(), |pos| cursor + pos)
}

fn byte_at_char_col(line: &str, col_chars: usize) -> usize {
    line.char_indices()
        .nth(col_chars)
        .map_or(line.len(), |(idx, _)| idx)
}

fn word_left(s: &str, cursor: usize) -> usize {
    let mut pos = cursor;
    while pos > 0 {
        let prev = prev_char_boundary(s, pos);
        if !s[prev..pos].chars().all(char::is_whitespace) {
            break;
        }
        pos = prev;
    }
    while pos > 0 {
        let prev = prev_char_boundary(s, pos);
        if s[prev..pos].chars().all(char::is_whitespace) {
            break;
        }
        pos = prev;
    }
    pos
}

fn word_right(s: &str, cursor: usize) -> usize {
    let mut pos = cursor;
    while pos < s.len() {
        let next = next_char_boundary(s, pos);
        if !s[pos..next].chars().all(char::is_whitespace) {
            break;
        }
        pos = next;
    }
    while pos < s.len() {
        let next = next_char_boundary(s, pos);
        if s[pos..next].chars().all(char::is_whitespace) {
            break;
        }
        pos = next;
    }
    pos
}

/// Terminal layout metrics for a rendered multi-line buffer.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct Layout {
    pub(crate) end_row: usize,
    pub(crate) cursor_row: usize,
    pub(crate) cursor_col: usize,
}

/// Computes visual row and column positions for `text` rendered with `prompt`
/// at width `cols`, assuming VT100 delayed wrap (xenl) at the right margin.
pub(crate) fn compute_layout(prompt: &str, text: &str, cursor: usize, cols: usize) -> Layout {
    let cols = cols.max(1);
    let prefix_w = display_width(prompt);
    let mut row = 0usize;
    let mut col = prefix_w.min(cols.saturating_sub(1));
    let mut cursor_row = 0usize;
    let mut cursor_col = col;
    let mut cursor_set = false;

    for (idx, ch) in text.char_indices() {
        if idx == cursor {
            cursor_row = row;
            cursor_col = col;
            cursor_set = true;
        }
        if ch == '\n' {
            row += 1;
            col = prefix_w.min(cols.saturating_sub(1));
            continue;
        }
        let w = char_width(ch).min(cols);
        if col + w > cols {
            row += 1;
            col = 0;
        }
        col += w;
        if col >= cols && idx + ch.len_utf8() < text.len() {
            // Only advance if the next character isn't a newline (newlines leave
            // xenl state and move down one row on `\r\n`).
            let next_is_nl = text[idx + ch.len_utf8()..].starts_with('\n');
            if !next_is_nl {
                row += 1;
                col = 0;
            }
        }
    }
    if !cursor_set {
        cursor_row = row;
        cursor_col = col.min(cols.saturating_sub(1));
    } else if cursor_col >= cols {
        cursor_col = cols - 1;
    }
    Layout {
        end_row: row,
        cursor_row,
        cursor_col,
    }
}

fn display_width(s: &str) -> usize {
    s.chars().map(char_width).sum()
}

fn char_width(ch: char) -> usize {
    if ch.is_control() { 0 } else { 1 }
}

/// Inline slash-command completion state while typing `/...` at the prompt.
#[derive(Debug)]
pub(crate) struct PopupState {
    completions: &'static [SlashCompletion],
    pub(crate) selected: usize,
    pub(crate) dismissed: bool,
}

impl PopupState {
    pub(crate) fn new(completions: &'static [SlashCompletion]) -> Self {
        Self {
            completions,
            selected: 0,
            dismissed: false,
        }
    }

    pub(crate) fn matches(&self, text: &str) -> Vec<&'static SlashCompletion> {
        if self.completions.is_empty()
            || self.dismissed
            || text.contains('\n')
            || !text.starts_with('/')
            || text.chars().any(char::is_whitespace)
        {
            return Vec::new();
        }
        let needle = text.to_ascii_lowercase();
        let mut prefix = Vec::new();
        let mut sub = Vec::new();
        for item in self.completions {
            let cmd = item.cmd.to_ascii_lowercase();
            if cmd.starts_with(&needle) {
                prefix.push(item);
            } else if cmd.contains(&needle) {
                sub.push(item);
            }
        }
        prefix.extend(sub);
        prefix
    }

    pub(crate) fn move_down(&mut self, count: usize) {
        if count > 0 {
            self.selected = (self.selected + 1) % count;
        }
    }

    pub(crate) fn move_up(&mut self, count: usize) {
        if count > 0 {
            self.selected = (self.selected + count - 1) % count;
        }
    }

    pub(crate) fn clamp(&mut self, count: usize) {
        if count == 0 {
            self.selected = 0;
        } else if self.selected >= count {
            self.selected = count - 1;
        }
    }
}

/// Formats one render frame together with up to `rows - end_row - 2` inline
/// slash-command completion rows underneath the prompt.
#[allow(clippy::too_many_arguments)]
pub(crate) fn render_frame_with_popup(
    prompt: &str,
    buf: &Buffer<'_>,
    cols: usize,
    rows: usize,
    prev_cursor_row: usize,
    matches: &[&SlashCompletion],
    selected: usize,
    colour: bool,
) -> (String, Layout) {
    let layout = compute_layout(prompt, buf.text(), buf.cursor, cols);
    let cont_prefix = " ".repeat(display_width(prompt));
    let mut out = String::new();
    if prev_cursor_row > 0 {
        out.push_str(&format!("\x1b[{prev_cursor_row}A"));
    }
    out.push_str("\r\x1b[J");
    for (i, line) in buf.text().split('\n').enumerate() {
        if i > 0 {
            out.push_str("\r\n");
            out.push_str(&cont_prefix);
        } else {
            out.push_str(prompt);
        }
        out.push_str(line);
    }

    let max_popup = rows.saturating_sub(layout.end_row + 2).min(8);
    let shown = if matches.is_empty() || cols < 16 {
        0
    } else {
        matches.len().min(max_popup)
    };
    let line_cap = cols.saturating_sub(1);
    for (idx, item) in matches.iter().take(shown).enumerate() {
        out.push_str("\r\n");
        let is_sel = idx == selected;
        let left_plain = match item.arg {
            Some(arg) => format!("{} [{arg}]", item.cmd),
            None => item.cmd.to_string(),
        };
        let col_w = 16usize;
        let pad = col_w.saturating_sub(left_plain.chars().count());
        let desc_room = line_cap.saturating_sub(2 + left_plain.chars().count() + pad + 1);
        let desc_shown: String = item.desc.chars().take(desc_room).collect();
        if colour {
            let marker = if is_sel { "\x1b[36m▸\x1b[0m " } else { "  " };
            let cmd = match (is_sel, item.arg) {
                (true, Some(arg)) => {
                    format!("\x1b[1;33m{}\x1b[0m \x1b[33m[{arg}]\x1b[0m", item.cmd)
                }
                (true, None) => format!("\x1b[1;33m{}\x1b[0m", item.cmd),
                (false, Some(arg)) => format!("\x1b[33m{}\x1b[0m \x1b[2m[{arg}]\x1b[0m", item.cmd),
                (false, None) => format!("\x1b[33m{}\x1b[0m", item.cmd),
            };
            let pad_str = " ".repeat(pad);
            if desc_shown.is_empty() {
                out.push_str(&format!("{marker}{cmd}"));
            } else {
                out.push_str(&format!(
                    "{marker}{cmd}{pad_str} \x1b[2m{desc_shown}\x1b[0m"
                ));
            }
        } else {
            let marker = if is_sel { "▸ " } else { "  " };
            let pad_str = " ".repeat(pad);
            let plain = if desc_shown.is_empty() {
                format!("{marker}{left_plain}")
            } else {
                format!("{marker}{left_plain}{pad_str} {desc_shown}")
            };
            let clamped: String = plain.chars().take(line_cap).collect();
            out.push_str(&clamped);
        }
    }

    let total_end_row = layout.end_row + shown;
    if total_end_row > layout.cursor_row {
        out.push_str(&format!("\x1b[{}A", total_end_row - layout.cursor_row));
    }
    out.push('\r');
    if layout.cursor_col > 0 {
        out.push_str(&format!("\x1b[{}C", layout.cursor_col));
    }
    (out, layout)
}

/// Formats the escape sequence that finishes the current prompt line cleanly,
/// moving past the bottom row of a multi-line buffer and clearing any popup.
pub(crate) fn finish_frame(layout: Layout) -> String {
    let mut out = String::new();
    if layout.end_row > layout.cursor_row {
        out.push_str(&format!("\x1b[{}B", layout.end_row - layout.cursor_row));
    }
    out.push_str("\r\n\x1b[J");
    out
}

/// Loads `#V2` history entries from `raw` (compatible with rustyline's file format).
pub(crate) fn parse_history(raw: &str) -> Vec<String> {
    let mut lines = raw.lines();
    let Some(first) = lines.next() else {
        return Vec::new();
    };
    let v2 = first == HISTORY_HEADER;
    let mut out = Vec::new();
    if !v2 {
        out.push(first.to_string());
    }
    for line in lines {
        if line.is_empty() {
            continue;
        }
        out.push(if v2 {
            unescape_v2(line)
        } else {
            line.to_string()
        });
    }
    if out.len() > HISTORY_LIMIT {
        out.drain(..out.len() - HISTORY_LIMIT);
    }
    out
}

/// Serializes history entries in rustyline's `#V2` format.
pub(crate) fn format_history(entries: &[String]) -> String {
    let start = entries.len().saturating_sub(HISTORY_LIMIT);
    let mut out = String::from("#V2\n");
    for entry in &entries[start..] {
        for ch in entry.chars() {
            match ch {
                '\\' => out.push_str("\\\\"),
                '\n' => out.push_str("\\n"),
                '\r' => {}
                c => out.push(c),
            }
        }
        out.push('\n');
    }
    out
}

fn unescape_v2(line: &str) -> String {
    let mut out = String::with_capacity(line.len());
    let mut chars = line.chars();
    while let Some(ch) = chars.next() {
        if ch == '\\' {
            match chars.next() {
                Some('n') => out.push('\n'),
                Some('\\') => out.push('\\'),
                Some(other) => {
                    out.push('\\');
                    out.push(other);
                }
                None => out.push('\\'),
            }
        } else {
            out.push(ch);
        }
    }
    out
}

#[cfg(unix)]
mod imp {
    use std::io::{BufRead, Write};
    use std::mem::MaybeUninit;
    use std::os::fd::{AsRawFd, RawFd};
    use std::path::PathBuf;

    use super::{
        Buffer, HISTORY_LIMIT, Key, KeyParser, Layout, PopupState, SlashCompletion, finish_frame,
        format_history, parse_history, render_frame_with_popup,
    };
    use crate::chat::Input;

    const ESC_GAP_MS: i32 = 50;
    const KITTY_AND_PASTE_ENABLE: &str = "\x1b[>1u\x1b[?2004h";
    const KITTY_AND_PASTE_DISABLE: &str = "\x1b[<u\x1b[?2004l";

    pub(crate) struct PromptEditor {
        history: Vec<String>,
        history_path: Option<PathBuf>,
        completions: &'static [SlashCompletion],
    }

    impl PromptEditor {
        #[allow(dead_code)]
        pub(crate) fn new(history_path: Option<PathBuf>) -> Result<Self, String> {
            Self::with_completions(history_path, &[])
        }

        pub(crate) fn with_completions(
            history_path: Option<PathBuf>,
            completions: &'static [SlashCompletion],
        ) -> Result<Self, String> {
            let history = match &history_path {
                Some(path) => match std::fs::read_to_string(path) {
                    Ok(raw) => parse_history(&raw),
                    Err(_) => Vec::new(),
                },
                None => Vec::new(),
            };
            Ok(Self {
                history,
                history_path,
                completions,
            })
        }

        pub(crate) fn read(&mut self, prompt: &str, initial: &str) -> Input {
            let stdin = std::io::stdin();
            let stdout = std::io::stdout();
            let in_fd = stdin.as_raw_fd();
            let out_fd = stdout.as_raw_fd();
            // SAFETY: `isatty` checks whether the descriptors refer to a terminal.
            let is_tty = unsafe { libc::isatty(in_fd) == 1 && libc::isatty(out_fd) == 1 };
            if !is_tty {
                let mut line = String::new();
                return match stdin.lock().read_line(&mut line) {
                    Ok(0) | Err(_) => Input::End,
                    Ok(_) => Input::Line(line.trim_end_matches(['\r', '\n']).to_string()),
                };
            }
            let mut out = stdout.lock();
            read_tty(
                in_fd,
                out_fd,
                &mut out,
                prompt,
                initial,
                &self.history,
                self.completions,
            )
        }

        pub(crate) fn remember(&mut self, line: &str) {
            if line.is_empty() || self.history.last().is_some_and(|last| last == line) {
                return;
            }
            self.history.push(line.to_string());
            if self.history.len() > HISTORY_LIMIT {
                self.history.drain(..self.history.len() - HISTORY_LIMIT);
            }
            if let Some(path) = &self.history_path {
                if let Some(dir) = path.parent() {
                    let _ = std::fs::create_dir_all(dir);
                }
                let _ = std::fs::write(path, format_history(&self.history));
            }
        }
    }

    struct RawModeGuard<'a, W: Write> {
        fd: RawFd,
        saved: libc::termios,
        out: &'a mut W,
    }

    impl<'a, W: Write> RawModeGuard<'a, W> {
        fn enter(fd: RawFd, out: &'a mut W) -> std::io::Result<Self> {
            let mut saved = MaybeUninit::<libc::termios>::uninit();
            // SAFETY: `fd` is a valid terminal descriptor and `saved` is a valid out-pointer.
            if unsafe { libc::tcgetattr(fd, saved.as_mut_ptr()) } != 0 {
                return Err(std::io::Error::last_os_error());
            }
            // SAFETY: `tcgetattr` succeeded and initialized `saved`.
            let saved = unsafe { saved.assume_init() };
            let mut raw = saved;
            raw.c_iflag &= !(libc::ICRNL | libc::IXON | libc::ISTRIP);
            raw.c_lflag &= !(libc::ICANON | libc::ECHO | libc::ISIG | libc::IEXTEN);
            raw.c_cc[libc::VMIN] = 1;
            raw.c_cc[libc::VTIME] = 0;
            // SAFETY: `raw` is a modified copy of `saved` from `tcgetattr`.
            if unsafe { libc::tcsetattr(fd, libc::TCSANOW, &raw) } != 0 {
                return Err(std::io::Error::last_os_error());
            }
            let _ = out.write_all(KITTY_AND_PASTE_ENABLE.as_bytes());
            let _ = out.flush();
            Ok(Self { fd, saved, out })
        }
    }

    impl<W: Write> Drop for RawModeGuard<'_, W> {
        fn drop(&mut self) {
            let _ = self.out.write_all(KITTY_AND_PASTE_DISABLE.as_bytes());
            let _ = self.out.flush();
            // SAFETY: `self.saved` came from `tcgetattr` on `self.fd`.
            unsafe {
                libc::tcsetattr(self.fd, libc::TCSANOW, &self.saved);
            }
        }
    }

    fn terminal_size(fd: RawFd) -> (usize, usize) {
        let mut ws = MaybeUninit::<libc::winsize>::uninit();
        // SAFETY: `TIOCGWINSZ` writes a `winsize` struct to `ws`.
        let ok = unsafe { libc::ioctl(fd, libc::TIOCGWINSZ, ws.as_mut_ptr()) } == 0;
        if ok {
            // SAFETY: `ioctl` succeeded and initialized `ws`.
            let ws = unsafe { ws.assume_init() };
            let rows = usize::from(ws.ws_row);
            let cols = usize::from(ws.ws_col);
            if cols > 0 && rows > 0 {
                return (rows, cols);
            }
        }
        (24, 80)
    }

    fn poll_readable(fd: RawFd, timeout_ms: i32) -> std::io::Result<bool> {
        let mut entry = libc::pollfd {
            fd,
            events: libc::POLLIN,
            revents: 0,
        };
        loop {
            // SAFETY: `entry` is a valid single-element `pollfd`.
            let rc = unsafe { libc::poll(&mut entry, 1, timeout_ms) };
            if rc < 0 {
                let err = std::io::Error::last_os_error();
                if err.kind() == std::io::ErrorKind::Interrupted {
                    continue;
                }
                return Err(err);
            }
            return Ok(
                rc > 0 && (entry.revents & (libc::POLLIN | libc::POLLHUP | libc::POLLERR)) != 0
            );
        }
    }

    pub(super) fn read_tty<W: Write>(
        in_fd: RawFd,
        out_fd: RawFd,
        out: &mut W,
        prompt: &str,
        initial: &str,
        history: &[String],
        completions: &'static [SlashCompletion],
    ) -> Input {
        read_tty_with_ready(
            in_fd,
            out_fd,
            out,
            prompt,
            initial,
            history,
            completions,
            || {},
        )
    }

    #[allow(clippy::too_many_arguments)]
    pub(super) fn read_tty_with_ready<W: Write>(
        in_fd: RawFd,
        out_fd: RawFd,
        out: &mut W,
        prompt: &str,
        initial: &str,
        history: &[String],
        completions: &'static [SlashCompletion],
        on_ready: impl FnOnce(),
    ) -> Input {
        let Ok(guard) = RawModeGuard::enter(in_fd, out) else {
            return Input::End;
        };
        let mut buf = Buffer::new(history, initial);
        let mut popup = PopupState::new(completions);
        let mut parser = KeyParser::new();
        let mut keys = Vec::new();
        let mut byte_buf = [0u8; 256];
        let mut layout = Layout {
            end_row: 0,
            cursor_row: 0,
            cursor_col: 0,
        };
        let mut drawn = false;
        let colour = crate::style::stdout_styled();

        let redraw = |out: &mut W,
                      buf: &Buffer<'_>,
                      popup: &mut PopupState,
                      layout: &mut Layout,
                      drawn: &mut bool| {
            let prev_row = if *drawn { layout.cursor_row } else { 0 };
            let (rows, cols) = terminal_size(out_fd);
            let matches = popup.matches(buf.text());
            popup.clamp(matches.len());
            let (frame, next) = render_frame_with_popup(
                prompt,
                buf,
                cols,
                rows,
                prev_row,
                &matches,
                popup.selected,
                colour,
            );
            let _ = out.write_all(frame.as_bytes());
            let _ = out.flush();
            *layout = next;
            *drawn = true;
        };

        redraw(guard.out, &buf, &mut popup, &mut layout, &mut drawn);
        on_ready();

        loop {
            let timeout = if parser.esc_pending() { ESC_GAP_MS } else { -1 };
            match poll_readable(in_fd, timeout) {
                Ok(false) => {
                    parser.finish_esc(&mut keys);
                    if keys.is_empty() {
                        continue;
                    }
                }
                Err(_) => {
                    let _ = guard.out.write_all(finish_frame(layout).as_bytes());
                    let _ = guard.out.flush();
                    return Input::End;
                }
                Ok(true) => {
                    // SAFETY: `byte_buf` is valid for its length.
                    let n =
                        unsafe { libc::read(in_fd, byte_buf.as_mut_ptr().cast(), byte_buf.len()) };
                    if n < 0 {
                        let err = std::io::Error::last_os_error();
                        if err.kind() == std::io::ErrorKind::Interrupted {
                            continue;
                        }
                        let _ = guard.out.write_all(finish_frame(layout).as_bytes());
                        let _ = guard.out.flush();
                        return Input::End;
                    }
                    if n == 0 {
                        let _ = guard.out.write_all(finish_frame(layout).as_bytes());
                        let _ = guard.out.flush();
                        return Input::End;
                    }
                    parser.feed(&byte_buf[..n as usize], &mut keys);
                }
            }
            let mut changed = false;
            for key in keys.drain(..) {
                let matches = popup.matches(buf.text());
                let popup_active = !matches.is_empty();
                match key {
                    Key::Enter => {
                        if popup_active {
                            popup.clamp(matches.len());
                            let exact = completions
                                .iter()
                                .any(|c| c.cmd.eq_ignore_ascii_case(buf.text().trim()));
                            if !exact {
                                let chosen = matches[popup.selected];
                                if chosen.auto_submit {
                                    let _ = guard.out.write_all(finish_frame(layout).as_bytes());
                                    let _ = guard.out.flush();
                                    return Input::Line(chosen.cmd.to_string());
                                }
                                buf.replace(&format!("{} ", chosen.cmd));
                                popup.selected = 0;
                                changed = true;
                                continue;
                            }
                        }
                        let _ = guard.out.write_all(finish_frame(layout).as_bytes());
                        let _ = guard.out.flush();
                        return Input::Line(buf.text().to_string());
                    }
                    Key::Tab if popup_active => {
                        popup.clamp(matches.len());
                        let chosen = matches[popup.selected];
                        let fill = if chosen.arg.is_some() {
                            format!("{} ", chosen.cmd)
                        } else {
                            chosen.cmd.to_string()
                        };
                        buf.replace(&fill);
                        popup.selected = 0;
                        changed = true;
                    }
                    Key::BackTab if popup_active => {
                        popup.move_up(matches.len());
                        changed = true;
                    }
                    Key::Up if popup_active => {
                        popup.move_up(matches.len());
                        changed = true;
                    }
                    Key::Down if popup_active => {
                        popup.move_down(matches.len());
                        changed = true;
                    }
                    Key::Escape => {
                        if popup_active {
                            popup.dismissed = true;
                            changed = true;
                        }
                    }
                    Key::Interrupt => {
                        let had_text = !buf.is_empty();
                        let _ = guard.out.write_all(finish_frame(layout).as_bytes());
                        let _ = guard.out.flush();
                        return Input::Interrupted { had_text };
                    }
                    Key::Eof => {
                        if buf.is_empty() {
                            let _ = guard.out.write_all(finish_frame(layout).as_bytes());
                            let _ = guard.out.flush();
                            return Input::End;
                        }
                    }
                    Key::ClearScreen => {
                        let _ = guard.out.write_all(b"\x1b[2J\x1b[H");
                        layout.cursor_row = 0;
                        changed = true;
                    }
                    other => {
                        popup.dismissed = false;
                        popup.selected = 0;
                        buf.apply(other);
                        changed = true;
                    }
                }
            }
            if changed {
                redraw(guard.out, &buf, &mut popup, &mut layout, &mut drawn);
            }
        }
    }
}

#[cfg(unix)]
pub(crate) use imp::PromptEditor;

#[cfg(test)]
mod tests {
    use super::*;

    fn parse(bytes: &[u8]) -> Vec<Key> {
        let mut p = KeyParser::new();
        let mut out = Vec::new();
        p.feed(bytes, &mut out);
        out
    }

    #[test]
    fn parser_decodes_shift_enter_and_enter_variants() {
        assert_eq!(parse(b"\r"), [Key::Enter]);
        assert_eq!(parse(b"\n"), [Key::Newline]);
        assert_eq!(parse(b"\x1b\r"), [Key::Newline]);
        assert_eq!(parse(b"\x1b\n"), [Key::Newline]);
        // Kitty CSI-u: Shift+Enter (press and repeat), keypad Shift+Enter, plain Enter
        assert_eq!(parse(b"\x1b[13;2u"), [Key::Newline]);
        assert_eq!(parse(b"\x1b[13;2:1u"), [Key::Newline]);
        assert_eq!(parse(b"\x1b[13;2:2u"), [Key::Newline]);
        assert_eq!(parse(b"\x1b[57414;2u"), [Key::Newline]);
        assert_eq!(parse(b"\x1b[13u"), [Key::Enter]);
        assert_eq!(parse(b"\x1b[13;1u"), [Key::Enter]);
        // Kitty key release is ignored
        assert_eq!(parse(b"\x1b[13;2:3u"), []);
        // xterm modifyOtherKeys Shift+Enter and plain Enter
        assert_eq!(parse(b"\x1b[27;2;13~"), [Key::Newline]);
        assert_eq!(parse(b"\x1b[27;1;13~"), [Key::Enter]);
        // Kitty Ctrl-C and Ctrl-D
        assert_eq!(parse(b"\x1b[99;5u"), [Key::Interrupt]);
        assert_eq!(parse(b"\x1b[100;5u"), [Key::Eof]);
    }

    #[test]
    fn parser_decodes_bracketed_paste_and_navigation() {
        assert_eq!(
            parse(b"\x1b[200~line1\r\nline2\rline3\x1b[201~"),
            [Key::Paste("line1\nline2\nline3".to_string())]
        );
        assert_eq!(
            parse(b"\x1b[A\x1b[B\x1b[C\x1b[D\x1b[1;5D\x1b[1;5C\x1b[3~"),
            [
                Key::Up,
                Key::Down,
                Key::Right,
                Key::Left,
                Key::WordLeft,
                Key::WordRight,
                Key::Delete,
            ]
        );
    }

    #[test]
    fn buffer_edits_multiline_text_and_navigates_lines_then_history() {
        let history = ["older".into(), "newer".into()];
        let mut buf = Buffer::new(&history, "");
        for ch in "hello".chars() {
            buf.apply(Key::Char(ch));
        }
        buf.apply(Key::Newline);
        for ch in "world!".chars() {
            buf.apply(Key::Char(ch));
        }
        assert_eq!(buf.text(), "hello\nworld!");

        // Up from line 2 moves to line 1 at the same column (clamped to "hello" len 5)
        buf.apply(Key::Up);
        buf.apply(Key::Char('X'));
        assert_eq!(buf.text(), "helloX\nworld!");

        // Backspace at start of line 2 joins the two lines
        buf.apply(Key::Down);
        buf.apply(Key::Home);
        buf.apply(Key::Backspace);
        assert_eq!(buf.text(), "helloXworld!");

        // Up on first line enters history and Down returns to draft
        buf.apply(Key::Up);
        assert_eq!(buf.text(), "newer");
        buf.apply(Key::Up);
        assert_eq!(buf.text(), "older");
        buf.apply(Key::Down);
        assert_eq!(buf.text(), "newer");
        buf.apply(Key::Down);
        assert_eq!(buf.text(), "helloXworld!");
    }

    #[test]
    fn history_round_trips_multiline_entries_in_v2_format() {
        let entries = vec!["single line".to_string(), "line1\nline2\\slash".to_string()];
        let encoded = format_history(&entries);
        assert!(encoded.starts_with("#V2\n"));
        assert_eq!(parse_history(&encoded), entries);
    }

    #[test]
    fn layout_accounts_for_multiline_and_wrapped_rows() {
        let l1 = compute_layout("> ", "ab\ncd", 5, 80);
        assert_eq!(
            l1,
            Layout {
                end_row: 1,
                cursor_row: 1,
                cursor_col: 4,
            }
        );
        // 10-column screen, "> " (2 cols) + 9 chars = 11 cols -> wraps to row 1 col 1.
        let l2 = compute_layout("> ", "123456789", 9, 10);
        assert_eq!(
            l2,
            Layout {
                end_row: 1,
                cursor_row: 1,
                cursor_col: 1,
            }
        );
    }

    #[cfg(unix)]
    mod pty_tests {
        use std::io::Write;
        use std::os::fd::RawFd;

        use super::super::imp::read_tty_with_ready;
        use crate::chat::Input;
        use crate::prompt::SlashCompletion;

        struct Pty {
            master: RawFd,
            slave: RawFd,
        }

        impl Pty {
            fn open(cols: u16, rows: u16) -> Self {
                let mut master = 0;
                let mut slave = 0;
                let ws = libc::winsize {
                    ws_row: rows,
                    ws_col: cols,
                    ws_xpixel: 0,
                    ws_ypixel: 0,
                };
                // SAFETY: `openpty` initializes `master` and `slave` on success.
                let rc = unsafe {
                    libc::openpty(
                        &mut master,
                        &mut slave,
                        std::ptr::null_mut(),
                        std::ptr::null(),
                        &ws,
                    )
                };
                assert_eq!(rc, 0, "openpty failed");
                Self { master, slave }
            }

            fn send(&self, bytes: &[u8]) {
                // SAFETY: `bytes` is valid for its length.
                let n = unsafe { libc::write(self.master, bytes.as_ptr().cast(), bytes.len()) };
                assert_eq!(n, bytes.len() as isize);
            }

            fn lflag(&self) -> libc::tcflag_t {
                let mut t = std::mem::MaybeUninit::<libc::termios>::uninit();
                // SAFETY: `self.slave` is a valid pty slave fd.
                assert_eq!(unsafe { libc::tcgetattr(self.slave, t.as_mut_ptr()) }, 0);
                // SAFETY: `tcgetattr` succeeded.
                unsafe { t.assume_init() }.c_lflag
            }
        }

        impl Drop for Pty {
            fn drop(&mut self) {
                // SAFETY: both fds come from `openpty`.
                unsafe {
                    libc::close(self.master);
                    libc::close(self.slave);
                }
            }
        }

        #[test]
        fn tty_shift_enter_paste_and_ctrl_c_restore_terminal() {
            let pty = Pty::open(80, 24);
            let before = pty.lflag();
            let mut out = Vec::<u8>::new();

            // Kitty Shift-Enter joins lines into one message on Enter.
            let r1 =
                read_tty_with_ready(pty.slave, pty.slave, &mut out, "> ", "", &[], &[], || {
                    pty.send(b"first\x1b[13;2usecond\r");
                });
            assert_eq!(r1, Input::Line("first\nsecond".into()));

            // xterm modifyOtherKeys Shift-Enter also inserts a newline.
            let r2 =
                read_tty_with_ready(pty.slave, pty.slave, &mut out, "> ", "", &[], &[], || {
                    pty.send(b"a\x1b[27;2;13~b\r");
                });
            assert_eq!(r2, Input::Line("a\nb".into()));

            // Bracketed paste preserves newlines without premature submit.
            let r_paste =
                read_tty_with_ready(pty.slave, pty.slave, &mut out, "> ", "", &[], &[], || {
                    pty.send(b"\x1b[200~p1\r\np2\x1b[201~\r");
                });
            assert_eq!(r_paste, Input::Line("p1\np2".into()));

            // Ctrl-C distinguishes non-empty vs empty buffer.
            let r3 =
                read_tty_with_ready(pty.slave, pty.slave, &mut out, "> ", "", &[], &[], || {
                    pty.send(b"draft\x03");
                });
            assert_eq!(r3, Input::Interrupted { had_text: true });

            let r4 =
                read_tty_with_ready(pty.slave, pty.slave, &mut out, "> ", "", &[], &[], || {
                    pty.send(b"\x03");
                });
            assert_eq!(r4, Input::Interrupted { had_text: false });

            // Ctrl-D on empty buffer exits.
            let r5 =
                read_tty_with_ready(pty.slave, pty.slave, &mut out, "> ", "", &[], &[], || {
                    pty.send(b"\x04");
                });
            assert_eq!(r5, Input::End);

            // Slash-command popup completes with Tab and dismisses with Esc.
            const CMDS: &[SlashCompletion] = &[
                SlashCompletion {
                    cmd: "/model",
                    arg: Some("name"),
                    desc: "load",
                    auto_submit: true,
                },
                SlashCompletion {
                    cmd: "/tools",
                    arg: Some("list"),
                    desc: "tools",
                    auto_submit: false,
                },
            ];
            let r_tab =
                read_tty_with_ready(pty.slave, pty.slave, &mut out, "> ", "", &[], CMDS, || {
                    pty.send(b"/\x1b[B\tread\r");
                });
            assert_eq!(r_tab, Input::Line("/tools read".into()));

            let master = pty.master;
            let mut esc_writer = None;
            let r_esc =
                read_tty_with_ready(pty.slave, pty.slave, &mut out, "> ", "", &[], CMDS, || {
                    pty.send(b"/m\x1b");
                    esc_writer = Some(std::thread::spawn(move || {
                        std::thread::sleep(std::time::Duration::from_millis(80));
                        // SAFETY: `master` stays open until `esc_writer` is joined below.
                        unsafe {
                            libc::write(master, b"\r".as_ptr().cast(), 1);
                        }
                    }));
                });
            if let Some(handle) = esc_writer {
                handle.join().expect("esc writer");
            }
            assert_eq!(r_esc, Input::Line("/m".into()));

            let _ = out.flush();
            let drawn = String::from_utf8_lossy(&out);
            assert!(drawn.contains("\x1b[>1u"), "enables Kitty keyboard mode");
            assert!(drawn.contains("\x1b[<u"), "restores keyboard mode on exit");
            assert_eq!(pty.lflag(), before, "termios restored");
        }
    }

    #[test]
    fn parser_decodes_tab_backtab_and_kitty_escape() {
        assert_eq!(parse(b"\t"), [Key::Tab]);
        assert_eq!(parse(b"\x1b[Z"), [Key::BackTab]);
        assert_eq!(parse(b"\x1b[9;2u"), [Key::BackTab]);
        assert_eq!(parse(b"\x1b[9u"), [Key::Tab]);
        assert_eq!(parse(b"\x1b[27u"), [Key::Escape]);
    }

    #[test]
    fn popup_state_filters_navigates_and_renders_within_terminal() {
        const CMDS: &[SlashCompletion] = &[
            SlashCompletion {
                cmd: "/model",
                arg: Some("name"),
                desc: "load a different model",
                auto_submit: true,
            },
            SlashCompletion {
                cmd: "/tools",
                arg: Some("list"),
                desc: "built-in tools",
                auto_submit: false,
            },
            SlashCompletion {
                cmd: "/help",
                arg: None,
                desc: "show commands",
                auto_submit: true,
            },
        ];
        let mut popup = PopupState::new(CMDS);
        assert_eq!(popup.matches("/").len(), 3);
        assert_eq!(popup.matches("hello").len(), 0);
        assert_eq!(popup.matches("/model ").len(), 0);
        assert_eq!(popup.matches("/mo")[0].cmd, "/model");
        popup.move_down(3);
        assert_eq!(popup.selected, 1);
        popup.move_up(3);
        assert_eq!(popup.selected, 0);

        let mut buf = Buffer::new(&[], "/");
        let matches = popup.matches(buf.text());
        let (frame, layout) =
            render_frame_with_popup("> ", &buf, 60, 20, 0, &matches, popup.selected, false);
        assert!(frame.contains("▸ /model [name]"), "{frame:?}");
        assert!(frame.contains("\x1b[3A\r\x1b[3C"), "{frame:?}");
        assert_eq!(finish_frame(layout), "\r\n\x1b[J");
        buf.replace("/model");
        assert_eq!(buf.text(), "/model");
    }

    #[test]
    fn popup_state_clamp_bounds_selection_for_shrinking_or_empty_matches() {
        const CMDS: &[SlashCompletion] = &[
            SlashCompletion {
                cmd: "/model",
                arg: Some("name"),
                desc: "load a different model",
                auto_submit: true,
            },
            SlashCompletion {
                cmd: "/tools",
                arg: Some("list"),
                desc: "built-in tools",
                auto_submit: false,
            },
        ];
        let mut popup = PopupState::new(CMDS);
        popup.move_down(2);
        assert_eq!(popup.selected, 1);

        popup.clamp(2);
        assert_eq!(popup.selected, 1);

        popup.clamp(1);
        assert_eq!(popup.selected, 0);

        popup.selected = 3;
        popup.clamp(0);
        assert_eq!(popup.selected, 0);
    }
}
