//! JSON string span paths (`json_spans.py`) and strict number/date parsers
//! (`parsing.py`) for D1 pointer extraction answers.

/// A JSON string value's byte range `(start, end)` (excluding quotes) and its
/// RFC 6901 JSON Pointer path (e.g. `"/customer"`).
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct JsonStringSpan {
    pub start: usize,
    pub end: usize,
    pub path: String,
}

/// Decodes a slice of a rendered JSON string into its logical characters,
/// leaving it unchanged if the slice cuts across an escape sequence.
pub fn json_text(escaped: &str) -> String {
    let wrapped = format!("\"{escaped}\"");
    serde_json::from_str::<String>(&wrapped).unwrap_or_else(|_| escaped.to_string())
}

/// Finds all string-value byte spans (excluding surrounding quotes) in rendered
/// JSON text along with their RFC 6901 paths (`json_spans.py:string_paths`).
pub fn json_string_paths(text: &str) -> Result<Vec<JsonStringSpan>, String> {
    let bytes = text.as_bytes();
    let mut ranges = Vec::new();
    let end = parse_json_value(text, bytes, 0, "", &mut ranges)?;
    let end = skip_ws(bytes, end);
    if end != bytes.len() {
        return Err("trailing JSON text".to_string());
    }
    Ok(ranges)
}

fn skip_ws(bytes: &[u8], mut at: usize) -> usize {
    while at < bytes.len() && bytes[at].is_ascii_whitespace() {
        at += 1;
    }
    at
}

fn scan_json_string(text: &str, bytes: &[u8], start: usize) -> Result<(String, usize), String> {
    if bytes.get(start) != Some(&b'"') {
        return Err("expected JSON string".to_string());
    }
    let mut i = start + 1;
    while i < bytes.len() {
        match bytes[i] {
            b'\\' => i += 2,
            b'"' => {
                let raw = &text[start..=i];
                let decoded: String =
                    serde_json::from_str(raw).map_err(|e| format!("invalid JSON string: {e}"))?;
                return Ok((decoded, i + 1));
            }
            _ => i += 1,
        }
    }
    Err("unterminated JSON string".to_string())
}

fn parse_json_value(
    text: &str,
    bytes: &[u8],
    at: usize,
    path: &str,
    ranges: &mut Vec<JsonStringSpan>,
) -> Result<usize, String> {
    let mut at = skip_ws(bytes, at);
    let Some(&ch) = bytes.get(at) else {
        return Err("unexpected end of JSON".to_string());
    };
    match ch {
        b'{' => {
            at = skip_ws(bytes, at + 1);
            if bytes.get(at) == Some(&b'}') {
                return Ok(at + 1);
            }
            loop {
                let (key, after_key) = scan_json_string(text, bytes, at)?;
                let colon = skip_ws(bytes, after_key);
                if bytes.get(colon) != Some(&b':') {
                    return Err("expected ':' in JSON object".to_string());
                }
                let escaped_key = key.replace('~', "~0").replace('/', "~1");
                let child_path = format!("{path}/{escaped_key}");
                at = parse_json_value(text, bytes, colon + 1, &child_path, ranges)?;
                at = skip_ws(bytes, at);
                match bytes.get(at) {
                    Some(&b',') => at = skip_ws(bytes, at + 1),
                    Some(&b'}') => return Ok(at + 1),
                    _ => return Err("invalid JSON object separator".to_string()),
                }
            }
        }
        b'[' => {
            at = skip_ws(bytes, at + 1);
            if bytes.get(at) == Some(&b']') {
                return Ok(at + 1);
            }
            let mut idx = 0usize;
            loop {
                let child_path = format!("{path}/{idx}");
                at = parse_json_value(text, bytes, at, &child_path, ranges)?;
                at = skip_ws(bytes, at);
                idx += 1;
                match bytes.get(at) {
                    Some(&b',') => at = skip_ws(bytes, at + 1),
                    Some(&b']') => return Ok(at + 1),
                    _ => return Err("invalid JSON array separator".to_string()),
                }
            }
        }
        b'"' => {
            let (_, end) = scan_json_string(text, bytes, at)?;
            ranges.push(JsonStringSpan {
                start: at + 1,
                end: end - 1,
                path: path.to_string(),
            });
            Ok(end)
        }
        _ => {
            // Primitive: true, false, null, or number.
            let start = at;
            while at < bytes.len()
                && !bytes[at].is_ascii_whitespace()
                && !matches!(bytes[at], b',' | b'}' | b']')
            {
                at += 1;
            }
            let slice = &text[start..at];
            serde_json::from_str::<serde_json::Value>(slice)
                .map_err(|e| format!("invalid JSON primitive {slice:?}: {e}"))?;
            Ok(at)
        }
    }
}

const CURRENCY_TOKENS: &[(&str, Option<char>)] = &[
    ("$", Some('.')),
    ("£", Some('.')),
    ("₹", Some('.')),
    ("USD", Some('.')),
    ("GBP", Some('.')),
    ("CAD", Some('.')),
    ("AUD", Some('.')),
    ("NZD", Some('.')),
    ("INR", Some('.')),
    ("Rs.", Some('.')),
    ("Rs", Some('.')),
    ("MXN", Some('.')),
    ("CNY", Some('.')),
    ("RMB", Some('.')),
    ("元", Some('.')),
    ("HKD", Some('.')),
    ("SGD", Some('.')),
    ("R$", Some(',')),
    ("BRL", Some(',')),
    ("₽", Some(',')),
    ("RUB", Some(',')),
    ("zł", Some(',')),
    ("PLN", Some(',')),
    ("kr", Some(',')),
    ("SEK", Some(',')),
    ("NOK", Some(',')),
    ("DKK", Some(',')),
    ("₺", Some(',')),
    ("TRY", Some(',')),
    ("¥", None),
    ("￥", None),
    ("円", None),
    ("₩", None),
    ("₫", None),
    ("JPY", None),
    ("KRW", None),
    ("VND", None),
    ("€", None),
    ("EUR", None),
    ("CHF", None),
];

/// Returns an explicitly written `%` or currency marker inside `text`.
pub fn written_unit(text: &str) -> Option<String> {
    if text.trim_end().ends_with('%') {
        return Some("%".to_string());
    }
    let mut found: Option<&str> = None;
    for &(marker, _) in CURRENCY_TOKENS {
        if contains_currency_marker(text, marker) {
            if let Some(prev) = found {
                if !prev.eq_ignore_ascii_case(marker) && !prev.contains(marker) {
                    return None;
                }
            } else {
                found = Some(marker);
            }
        }
    }
    found.map(str::to_string)
}

fn contains_currency_marker(text: &str, marker: &str) -> bool {
    let is_word = marker
        .chars()
        .next()
        .is_some_and(|c| c.is_ascii_alphabetic());
    if !is_word {
        return text.contains(marker);
    }
    let lower = text.to_ascii_lowercase();
    let needle = marker.to_ascii_lowercase();
    let bytes = lower.as_bytes();
    let mut offset = 0;
    while let Some(pos) = lower[offset..].find(&needle) {
        let abs = offset + pos;
        let left_ok = abs == 0 || !bytes[abs - 1].is_ascii_alphabetic();
        let right = abs + needle.len();
        let right_ok = right >= bytes.len() || !bytes[right].is_ascii_alphabetic();
        if left_ok && right_ok {
            return true;
        }
        offset = abs + 1;
    }
    false
}

/// Parses a written numeric span (with optional currency symbol, `%`, sign,
/// parentheses for negative, thousands separators, and magnitude words) into a
/// JSON number (`i64` when integral, `f64` otherwise).
pub fn parse_number(text: &str, _context: &str, _unit: Option<&str>) -> Option<serde_json::Value> {
    let mut s = text
        .trim()
        .replace('\u{2212}', "-")
        .replace(['\u{00a0}', '\u{202f}'], " ");
    if let Some(stripped) = s.strip_suffix('%') {
        s = stripped.trim_end().to_string();
    }
    let negative_parens = s.starts_with('(') && s.ends_with(')');
    if negative_parens {
        s = s[1..s.len() - 1].trim().to_string();
    }
    let mut sign: Option<char> = None;
    let mut had_currency = false;
    for _ in 0..2 {
        if !had_currency {
            for &(marker, _) in CURRENCY_TOKENS {
                if let Some(rest) = strip_prefix_ci(&s, marker) {
                    s = rest.trim_start().to_string();
                    had_currency = true;
                    break;
                } else if let Some(rest) = strip_suffix_ci(&s, marker) {
                    s = rest.trim_end().to_string();
                    had_currency = true;
                    break;
                }
            }
        }
        if sign.is_none()
            && let Some(first) = s.chars().next()
            && (first == '-' || first == '+')
        {
            sign = Some(first);
            s = s[first.len_utf8()..].trim_start().to_string();
        }
    }
    if negative_parens && sign.is_some() {
        return None;
    }
    let is_neg = negative_parens || sign == Some('-');

    let mut scale: f64 = 1.0;
    let lower = s.to_ascii_lowercase();
    for &(word, mult) in &[
        ("trillion", 1e12),
        ("billions", 1e9),
        ("billion", 1e9),
        ("millions", 1e6),
        ("million", 1e6),
        ("thousand", 1e3),
    ] {
        if let Some(prefix) = lower.strip_suffix(word) {
            scale = mult;
            s = s[..prefix.len()].trim_end().to_string();
            break;
        }
    }

    let cleaned = normalize_digits(&s)?;
    let mag: f64 = cleaned.parse().ok()?;
    let val = if is_neg { -mag * scale } else { mag * scale };
    if !val.is_finite() {
        return None;
    }
    if val.fract() == 0.0 && val >= (i64::MIN as f64) && val <= (i64::MAX as f64) {
        Some(serde_json::Value::from(val as i64))
    } else {
        serde_json::Number::from_f64(val).map(serde_json::Value::Number)
    }
}

fn strip_prefix_ci<'a>(s: &'a str, marker: &str) -> Option<&'a str> {
    if marker.is_ascii() {
        let len = marker.len();
        if s.len() >= len && s.is_char_boundary(len) && s[..len].eq_ignore_ascii_case(marker) {
            let rest = &s[len..];
            if marker.chars().all(|c| c.is_ascii_alphabetic())
                && rest.chars().next().is_some_and(|c| c.is_ascii_alphabetic())
            {
                return None;
            }
            return Some(rest);
        }
        None
    } else {
        s.strip_prefix(marker)
    }
}

fn strip_suffix_ci<'a>(s: &'a str, marker: &str) -> Option<&'a str> {
    if marker.is_ascii() {
        let len = marker.len();
        if s.len() >= len
            && s.is_char_boundary(s.len() - len)
            && s[s.len() - len..].eq_ignore_ascii_case(marker)
        {
            let rest = &s[..s.len() - len];
            if marker.chars().all(|c| c.is_ascii_alphabetic())
                && rest
                    .chars()
                    .next_back()
                    .is_some_and(|c| c.is_ascii_alphabetic())
            {
                return None;
            }
            return Some(rest);
        }
        None
    } else {
        s.strip_suffix(marker)
    }
}

fn normalize_digits(raw: &str) -> Option<String> {
    let s = raw.replace([' ', '\'', '\u{2019}'], "");
    if s.is_empty()
        || !s
            .bytes()
            .all(|b| b.is_ascii_digit() || b == b'.' || b == b',')
    {
        return None;
    }
    let has_dot = s.contains('.');
    let has_comma = s.contains(',');
    match (has_dot, has_comma) {
        (false, false) => Some(s),
        (true, true) => {
            if s.rfind('.') > s.rfind(',') {
                Some(s.replace(',', ""))
            } else {
                Some(s.replace('.', "").replace(',', "."))
            }
        }
        (true, false) => {
            let parts: Vec<&str> = s.split('.').collect();
            if parts.iter().any(|p| p.is_empty()) {
                return None;
            }
            if parts.len() > 2 && parts[1..].iter().all(|p| p.len() == 3) {
                Some(parts.concat())
            } else if parts.len() == 2 {
                Some(s)
            } else {
                None
            }
        }
        (false, true) => {
            let parts: Vec<&str> = s.split(',').collect();
            if parts.iter().any(|p| p.is_empty()) {
                return None;
            }
            if parts[1..].iter().all(|p| p.len() == 3) {
                Some(parts.concat())
            } else if parts.len() == 2 {
                Some(s.replace(',', "."))
            } else {
                None
            }
        }
    }
}

/// Parses an ISO (`YYYY-MM-DD`, `YYYY/MM/DD`), numeric (`MM/DD/YYYY` or
/// `DD/MM/YYYY` when unambiguous), or English word date (`November 3, 2026`,
/// `3 Nov 2026`) into canonical ISO `YYYY-MM-DD`.
pub fn parse_date(text: &str) -> Option<String> {
    let s = text.trim();
    // ISO YYYY-MM-DD / YYYY/MM/DD / YYYY.MM.DD
    for sep in ['-', '/', '.'] {
        let parts: Vec<&str> = s.split(sep).collect();
        if parts.len() == 3
            && parts[0].len() == 4
            && let (Ok(y), Ok(m), Ok(d)) = (
                parts[0].parse::<u32>(),
                parts[1].parse::<u32>(),
                parts[2].parse::<u32>(),
            )
            && valid_ymd(y, m, d)
        {
            return Some(format!("{y:04}-{m:02}-{d:02}"));
        }
        if parts.len() == 3
            && parts[2].len() == 4
            && let (Ok(a), Ok(b), Ok(y)) = (
                parts[0].parse::<u32>(),
                parts[1].parse::<u32>(),
                parts[2].parse::<u32>(),
            )
        {
            if a > 12 && valid_ymd(y, b, a) {
                return Some(format!("{y:04}-{b:02}-{a:02}"));
            }
            if b > 12 && valid_ymd(y, a, b) {
                return Some(format!("{y:04}-{a:02}-{b:02}"));
            }
            if a == b && valid_ymd(y, a, b) {
                return Some(format!("{y:04}-{a:02}-{b:02}"));
            }
        }
    }
    // Word date: "3 Nov 2026" or "November 3, 2026"
    let tokens: Vec<String> = s
        .split(|c: char| c.is_whitespace() || c == ',' || c == '.')
        .filter(|t| !t.is_empty())
        .map(|t| t.to_ascii_lowercase())
        .collect();
    if tokens.len() == 3 {
        if let (Some(m), Ok(d), Ok(y)) = (
            month_number(&tokens[0]),
            strip_ordinal(&tokens[1]).parse::<u32>(),
            tokens[2].parse::<u32>(),
        ) && y >= 1000
            && valid_ymd(y, m, d)
        {
            return Some(format!("{y:04}-{m:02}-{d:02}"));
        }
        if let (Ok(d), Some(m), Ok(y)) = (
            strip_ordinal(&tokens[0]).parse::<u32>(),
            month_number(&tokens[1]),
            tokens[2].parse::<u32>(),
        ) && y >= 1000
            && valid_ymd(y, m, d)
        {
            return Some(format!("{y:04}-{m:02}-{d:02}"));
        }
    }
    None
}

fn strip_ordinal(s: &str) -> &str {
    s.trim_end_matches("st")
        .trim_end_matches("nd")
        .trim_end_matches("rd")
        .trim_end_matches("th")
}

fn month_number(s: &str) -> Option<u32> {
    match s {
        "jan" | "january" => Some(1),
        "feb" | "february" => Some(2),
        "mar" | "march" => Some(3),
        "apr" | "april" => Some(4),
        "may" => Some(5),
        "jun" | "june" => Some(6),
        "jul" | "july" => Some(7),
        "aug" | "august" => Some(8),
        "sep" | "sept" | "september" => Some(9),
        "oct" | "october" => Some(10),
        "nov" | "november" => Some(11),
        "dec" | "december" => Some(12),
        _ => None,
    }
}

fn valid_ymd(y: u32, m: u32, d: u32) -> bool {
    if !(1..=12).contains(&m) || d == 0 {
        return false;
    }
    let leap = (y.is_multiple_of(4) && !y.is_multiple_of(100)) || y.is_multiple_of(400);
    let max_d = match m {
        1 | 3 | 5 | 7 | 8 | 10 | 12 => 31,
        4 | 6 | 9 | 11 => 30,
        2 => {
            if leap {
                29
            } else {
                28
            }
        }
        _ => return false,
    };
    d <= max_d
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn parses_json_string_paths_numbers_and_dates() {
        let json = "{\n  \"customer\": \"Alice Mercer\",\n  \"amount\": \"$149.50\"\n}";
        let spans = json_string_paths(json).expect("paths");
        assert_eq!(spans.len(), 2);
        assert_eq!(spans[0].path, "/customer");
        assert_eq!(&json[spans[0].start..spans[0].end], "Alice Mercer");
        assert_eq!(spans[1].path, "/amount");
        assert_eq!(&json[spans[1].start..spans[1].end], "$149.50");

        assert_eq!(
            parse_number("$149.50", "", Some("USD")),
            Some(serde_json::json!(149.5))
        );
        assert_eq!(
            parse_number("1,200", "", None),
            Some(serde_json::json!(1200))
        );
        assert_eq!(parse_date("2026-11-03").as_deref(), Some("2026-11-03"));
        assert_eq!(
            parse_date("November 3rd, 2026").as_deref(),
            Some("2026-11-03")
        );
    }
}
