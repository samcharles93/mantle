//! Text-to-token encoding and terminal sanitization helpers.

use std::borrow::Cow;

use mantle_tokenizer::Tokenizer;

/// Encodes `text` into the i32 vocabulary ids the runners take.
pub(crate) fn encode(tokenizer: &Tokenizer, text: &str) -> Result<Vec<i32>, String> {
    Ok(tokenizer
        .encode(text)
        .map_err(|e| e.to_string())?
        .iter()
        .map(|&id| id as i32)
        .collect())
}

/// Neutralizes C0/C1 control characters and ANSI/OSC escape sequences in
/// untrusted container metadata before writing to a terminal.
///
/// Newlines and tabs are preserved only when `allow_multiline` is true; all
/// other control characters (including ESC `0x1b`, CSI `0x9b`, DEL `0x7f`, and
/// bidi override code points) are rendered as `\xNN` / `\u{NNNN}` escapes.
pub(crate) fn sanitize_terminal(text: &str, allow_multiline: bool) -> Cow<'_, str> {
    let needs_escape = |ch: char| -> bool {
        if allow_multiline && matches!(ch, '\n' | '\t') {
            return false;
        }
        ch.is_control()
            || matches!(
                ch,
                '\u{202A}'..='\u{202E}' | '\u{2066}'..='\u{2069}' | '\u{200E}' | '\u{200F}'
            )
    };
    if !text.chars().any(needs_escape) {
        return Cow::Borrowed(text);
    }
    let mut out = String::with_capacity(text.len() + 16);
    for ch in text.chars() {
        if needs_escape(ch) {
            let code = ch as u32;
            if code <= 0xFF {
                out.push_str(&format!("\\x{code:02x}"));
            } else {
                out.push_str(&format!("\\u{{{code:x}}}"));
            }
        } else {
            out.push(ch);
        }
    }
    Cow::Owned(out)
}
