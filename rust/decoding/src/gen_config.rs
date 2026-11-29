//! Generation defaults and stop-token construction.
//!
//! Port of `parseHFGenerationDefaults` and `BuildStopTokens`
//! (`internal/inference/loader.go:365`, `internal/inference/stop_tokens.go:13`).
//!
//! The JSON rules are Go's: any field with the wrong type fails the whole
//! unmarshal and every default is dropped, unknown fields are ignored, and
//! `eos_token_id` may be one integer or an array of integers (attempted in that
//! order, with a failed array leaving the list empty).

use serde::Deserialize;
use serde_json::Value;

/// Values read from `generation_config.json`. `None` means absent, matching
/// Go's pointer fields.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct GenDefaults {
    pub temperature: Option<f64>,
    pub top_k: Option<i64>,
    pub top_p: Option<f64>,
    pub repetition_penalty: Option<f64>,
    pub eos_token_ids: Vec<i32>,
    pub do_sample: Option<bool>,
}

#[derive(Deserialize)]
struct Raw {
    temperature: Option<f64>,
    top_k: Option<i64>,
    top_p: Option<f64>,
    repetition_penalty: Option<f64>,
    eos_token_id: Option<Value>,
    do_sample: Option<bool>,
}

/// Parse a `generation_config.json` payload. Empty or malformed input yields
/// defaults, as Go does.
pub fn parse_hf_generation_defaults(bytes: &[u8]) -> GenDefaults {
    if bytes.is_empty() {
        return GenDefaults::default();
    }
    let Ok(raw) = serde_json::from_slice::<Raw>(bytes) else {
        return GenDefaults::default();
    };
    let eos_token_ids = match raw.eos_token_id {
        Some(Value::Array(items)) => {
            let mut ids = Vec::with_capacity(items.len());
            let mut all_int = true;
            for item in items {
                match item.as_i64() {
                    Some(v) if i32::try_from(v).is_ok() => ids.push(v as i32),
                    _ => {
                        all_int = false;
                        break;
                    }
                }
            }
            // Go tries the array first; when that fails it tries a single int,
            // which cannot succeed for an array, so the list stays empty.
            if all_int { ids } else { Vec::new() }
        }
        Some(Value::Number(n)) => match n.as_i64() {
            Some(v) if i32::try_from(v).is_ok() => vec![v as i32],
            _ => Vec::new(),
        },
        _ => Vec::new(),
    };
    GenDefaults {
        temperature: raw.temperature,
        top_k: raw.top_k,
        top_p: raw.top_p,
        repetition_penalty: raw.repetition_penalty,
        eos_token_ids,
        do_sample: raw.do_sample,
    }
}

/// Token ids that halt generation: the tokenizer EOS first, then any extra ids,
/// deduplicated in order. A negative EOS means none, as in Go.
pub fn build_stop_tokens(eos_token_id: i32, extra_ids: &[i32]) -> Vec<i32> {
    let mut out: Vec<i32> = Vec::new();
    let mut add = |id: i32| {
        if id >= 0 && !out.contains(&id) {
            out.push(id);
        }
    };
    add(eos_token_id);
    for &id in extra_ids {
        add(id);
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn stop_tokens_include_eos_first() {
        assert_eq!(build_stop_tokens(1, &[]), vec![1]);
        assert_eq!(build_stop_tokens(1, &[1, 106]), vec![1, 106]);
        assert_eq!(build_stop_tokens(1, &[1, 2, 1, 2]), vec![1, 2]);
    }

    #[test]
    fn negative_eos_means_none() {
        assert_eq!(build_stop_tokens(-1, &[106]), vec![106]);
        assert!(build_stop_tokens(-1, &[]).is_empty());
    }

    #[test]
    fn generation_defaults_scalar_eos() {
        let d = parse_hf_generation_defaults(
            br#"{"temperature":0.7,"top_k":20,"top_p":0.95,"eos_token_id":2,"do_sample":true}"#,
        );
        assert_eq!(d.temperature, Some(0.7));
        assert_eq!(d.top_k, Some(20));
        assert_eq!(d.top_p, Some(0.95));
        assert_eq!(d.eos_token_ids, vec![2]);
        assert_eq!(d.do_sample, Some(true));
    }

    #[test]
    fn generation_defaults_array_eos() {
        let d = parse_hf_generation_defaults(br#"{"eos_token_id":[1,106]}"#);
        assert_eq!(d.eos_token_ids, vec![1, 106]);
    }

    #[test]
    fn generation_defaults_bad_array_eos_is_empty() {
        let d = parse_hf_generation_defaults(br#"{"eos_token_id":[1,"x"]}"#);
        assert!(d.eos_token_ids.is_empty());
    }

    #[test]
    fn generation_defaults_malformed_is_empty() {
        assert_eq!(
            parse_hf_generation_defaults(b"not json"),
            GenDefaults::default()
        );
        assert_eq!(parse_hf_generation_defaults(b""), GenDefaults::default());
        // A wrong type fails the whole unmarshal, dropping every field.
        assert_eq!(
            parse_hf_generation_defaults(br#"{"temperature":"hot","top_k":5}"#),
            GenDefaults::default()
        );
    }

    #[test]
    fn generation_defaults_ignore_unknown_fields() {
        let d = parse_hf_generation_defaults(br#"{"top_k":5,"something_else":[1,2]}"#);
        assert_eq!(d.top_k, Some(5));
    }
}
