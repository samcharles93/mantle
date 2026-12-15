use std::io::{self, IsTerminal};
use std::os::windows::io::{AsHandle, AsRawHandle, OwnedHandle};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Mutex};
use std::thread::JoinHandle;

use windows_sys::Win32::Foundation::{HANDLE, WAIT_OBJECT_0, WAIT_TIMEOUT};
use windows_sys::Win32::System::Console::*;
use windows_sys::Win32::System::IO::CancelSynchronousIo;
use windows_sys::Win32::System::Threading::WaitForSingleObject;
use windows_sys::Win32::UI::Input::KeyboardAndMouse::{VK_BACK, VK_ESCAPE, VK_RETURN};

use super::{Bar, LineEditor, lock};

pub(super) type Output = HANDLE;
const POLL_MS: u32 = 50;

struct Mode {
    handle: OwnedHandle,
    saved: u32,
}

impl Mode {
    fn set(stream: impl AsHandle, change: impl FnOnce(u32) -> u32) -> Option<Self> {
        let handle = stream.as_handle().try_clone_to_owned().ok()?;
        let mut saved = 0;
        // SAFETY: an owned handle and a writable mode word. Pipes fail here.
        if unsafe { GetConsoleMode(handle.as_raw_handle(), &mut saved) } == 0 {
            return None;
        }
        // SAFETY: the handle is still open and the mode derives from its current mode.
        if unsafe { SetConsoleMode(handle.as_raw_handle(), change(saved)) } == 0 {
            return None;
        }
        Some(Self { handle, saved })
    }
}

impl Drop for Mode {
    fn drop(&mut self) {
        // SAFETY: this mode was read from the same still-live handle.
        unsafe { SetConsoleMode(self.handle.as_raw_handle(), self.saved) };
    }
}

pub(super) struct Watcher {
    stop: Arc<AtomicBool>,
    cancel: &'static AtomicBool,
    thread: JoinHandle<()>,
}

impl Watcher {
    pub(super) fn start_stdin(
        cancel: &'static AtomicBool,
        bar: bool,
        typed: &'static Mutex<LineEditor>,
    ) -> Option<Self> {
        if !io::stdin().is_terminal() {
            return None;
        }
        let input = Mode::set(io::stdin(), |mode| {
            (mode | ENABLE_PROCESSED_INPUT)
                & !(ENABLE_LINE_INPUT | ENABLE_ECHO_INPUT | ENABLE_VIRTUAL_TERMINAL_INPUT)
        })?;
        let output = if bar && io::stdout().is_terminal() && io::stderr().is_terminal() {
            Mode::set(io::stderr(), |mode| {
                mode | ENABLE_PROCESSED_OUTPUT | ENABLE_VIRTUAL_TERMINAL_PROCESSING
            })
        } else {
            None
        };
        let stop = Arc::new(AtomicBool::new(false));
        let signal = Arc::clone(&stop);
        let thread = std::thread::Builder::new()
            .name("keys".into())
            .spawn(move || {
                read_loop(
                    input.handle.as_raw_handle(),
                    output.as_ref().map(|out| out.handle.as_raw_handle()),
                    &signal,
                    cancel,
                    bar.then_some(typed),
                )
            })
            .ok()?;
        Some(Self {
            stop,
            cancel,
            thread,
        })
    }

    pub(super) fn cancel(&self) -> &'static AtomicBool {
        self.cancel
    }

    pub(super) fn finish(self) {
        self.stop.store(true, Ordering::SeqCst);
        let thread = self.thread.as_raw_handle();
        // A console flush can empty the buffer between wait and read. Cancel
        // that synchronous read rather than waiting for another keystroke.
        // SAFETY: the join handle owns this thread handle until join below.
        while unsafe { WaitForSingleObject(thread, 2 * POLL_MS) } == WAIT_TIMEOUT {
            // SAFETY: only the dedicated reader's outstanding I/O is targeted.
            unsafe { CancelSynchronousIo(thread) };
        }
        let _ = self.thread.join();
    }
}

fn read_loop(
    input: HANDLE,
    output: Option<Output>,
    stop: &AtomicBool,
    cancel: &AtomicBool,
    typed: Option<&Mutex<LineEditor>>,
) {
    let mut bar = output.and_then(Bar::open);
    if let (Some(bar), Some(typed)) = (&bar, typed) {
        bar.draw(&lock(typed));
    }
    let mut lead = None;
    let mut records = [INPUT_RECORD::default(); 64];
    while !stop.load(Ordering::SeqCst) {
        if bar.as_ref().is_some_and(Bar::resized) {
            drop(bar.take());
            bar = output.and_then(Bar::open);
            if let (Some(bar), Some(typed)) = (&bar, typed) {
                bar.draw(&lock(typed));
            }
        }
        // SAFETY: both console mode guards live for the whole read loop.
        match unsafe { WaitForSingleObject(input, POLL_MS) } {
            WAIT_TIMEOUT => continue,
            WAIT_OBJECT_0 if !stop.load(Ordering::SeqCst) => {}
            _ => break,
        }
        let mut count = 0;
        // SAFETY: `records` has capacity for the requested event count.
        if unsafe {
            ReadConsoleInputW(
                input,
                records.as_mut_ptr(),
                records.len() as u32,
                &mut count,
            )
        } == 0
        {
            break;
        }
        let mut editor = typed.map(lock);
        let mut changed = false;
        for record in &records[..count as usize] {
            if u32::from(record.EventType) == KEY_EVENT {
                // SAFETY: the event tag selects KeyEvent in the union.
                let key = unsafe { record.Event.KeyEvent };
                changed |= handle_key(key, cancel, editor.as_deref_mut(), &mut lead);
            }
        }
        if changed && let (Some(bar), Some(editor)) = (&bar, editor) {
            bar.draw(&editor);
        }
    }
}

fn handle_key(
    key: KEY_EVENT_RECORD,
    cancel: &AtomicBool,
    editor: Option<&mut LineEditor>,
    lead: &mut Option<u16>,
) -> bool {
    if key.bKeyDown == 0 {
        return false;
    }
    let modifiers = LEFT_CTRL_PRESSED
        | RIGHT_CTRL_PRESSED
        | LEFT_ALT_PRESSED
        | RIGHT_ALT_PRESSED
        | SHIFT_PRESSED;
    if key.wVirtualKeyCode == VK_ESCAPE {
        if key.dwControlKeyState & modifiers == 0 {
            cancel.store(true, Ordering::SeqCst);
        }
        return false;
    }
    let Some(editor) = editor else { return false };
    let unit = match key.wVirtualKeyCode {
        VK_RETURN => u16::from(b'\r'),
        VK_BACK => 8,
        // SAFETY: ReadConsoleInputW fills the Unicode member.
        _ => unsafe { key.uChar.UnicodeChar },
    };
    if unit == 0 {
        return false;
    }
    editor.edit_utf16(lead, unit, key.wRepeatCount.max(1));
    true
}

pub(super) fn size(out: Output) -> Option<(u16, u16)> {
    let mut info = CONSOLE_SCREEN_BUFFER_INFO::default();
    // SAFETY: a live output handle and a writable screen buffer descriptor.
    if unsafe { GetConsoleScreenBufferInfo(out, &mut info) } == 0 {
        return None;
    }
    let window = info.srWindow;
    Some((
        (window.Bottom - window.Top + 1) as u16,
        (window.Right - window.Left + 1) as u16,
    ))
}

pub(super) fn write(out: Output, text: &str) {
    let wide: Vec<_> = text.encode_utf16().collect();
    let mut written = 0;
    // SAFETY: one complete cursor update on the live console, in UTF-16 units.
    unsafe {
        WriteConsoleW(
            out,
            wide.as_ptr(),
            wide.len() as u32,
            &mut written,
            std::ptr::null(),
        )
    };
}

#[cfg(test)]
mod tests {
    use super::*;
    use windows_sys::Win32::UI::Input::KeyboardAndMouse::VK_UP;

    #[test]
    fn only_a_lone_escape_key_down_stops_the_reply() {
        let cancel = AtomicBool::new(false);
        let mut editor = LineEditor::new();
        let mut lead = None;
        let mut press = |code, down, modifiers| {
            let key = KEY_EVENT_RECORD {
                bKeyDown: down,
                wVirtualKeyCode: code,
                dwControlKeyState: modifiers,
                ..Default::default()
            };
            handle_key(key, &cancel, Some(&mut editor), &mut lead);
        };
        press(VK_UP, 1, 0);
        press(VK_ESCAPE, 0, 0);
        press(VK_ESCAPE, 1, LEFT_ALT_PRESSED);
        assert!(!cancel.load(Ordering::SeqCst));
        press(VK_ESCAPE, 1, 0);
        assert!(cancel.load(Ordering::SeqCst));
        assert_eq!(editor.take(), super::super::Typed::default());
    }
}
