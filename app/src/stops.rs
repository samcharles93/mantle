//! Template-driven stop-token derivation.

use mantle_decoding::gen_config::{GenDefaults, build_stop_tokens};
use mantle_tokenizer::Tokenizer;

use crate::template::resolve::prompt_template;
use crate::template::{Engine as TemplateEngine, Message, RenderOptions, Rendered, Value, render};

/// Returns EOS and `generation_config.json` stop token IDs.
pub fn stop_tokens(tokenizer: &Tokenizer, gen_defaults: &GenDefaults) -> Vec<i32> {
    build_stop_tokens(
        tokenizer.eos_id().map(|id| id as i32).unwrap_or(-1),
        &gen_defaults.eos_token_ids,
    )
}

/// Extends [`stop_tokens`] with the special token emitted after a synthetic
/// assistant reply in the checkpoint's embedded chat template.
pub fn stop_tokens_for(
    tokenizer: &Tokenizer,
    gen_defaults: &GenDefaults,
    tok_cfg: &[u8],
) -> Vec<i32> {
    stop_tokens_for_resolved(tokenizer, gen_defaults, tok_cfg, b"", "", None)
}

/// Extends [`stop_tokens`] using the resolved template, including an explicit
/// `--chat-template` override and architecture defaults.
pub fn stop_tokens_for_resolved(
    tokenizer: &Tokenizer,
    gen_defaults: &GenDefaults,
    tok_cfg: &[u8],
    hf_cfg: &[u8],
    arch: &str,
    template_override: Option<&str>,
) -> Vec<i32> {
    let mut stops = stop_tokens(tokenizer, gen_defaults);
    let resolved = prompt_template(template_override, tok_cfg, hf_cfg, arch);
    let engine = if template_override.is_some_and(|s| !s.trim().is_empty()) {
        TemplateEngine::Jinja
    } else {
        TemplateEngine::Auto
    };
    if let Some(marker) = turn_end_marker(tokenizer, &resolved.template, arch, engine)
        && let Ok(ids) = tokenizer.encode_raw(&marker)
        && ids.len() == 1
    {
        let id = ids[0] as i32;
        if !stops.contains(&id) {
            stops.push(id);
        }
    }
    // MiniCPM-o terminates speech-style turns with a control token that the
    // generation config does not list under eos_token_id.
    if arch.trim().eq_ignore_ascii_case("minicpmo")
        && let Ok(ids) = tokenizer.encode_raw("<|tts_eos|>")
        && let [id] = ids.as_slice()
    {
        let id = *id as i32;
        if !stops.contains(&id) {
            stops.push(id);
        }
    }
    stops
}

const TURN_CONTENT_PROBE: &str = "ZZTURNENDZZ";
const TURN_REASONING_PROBE: &str = "ZZREASONINGZZ";

fn trim_probe_whitespace(text: &str) -> &str {
    text.trim_matches(|ch: char| ch.is_ascii_whitespace())
}

fn render_turn_probe(
    tokenizer: &Tokenizer,
    template: &str,
    arch: &str,
    engine: TemplateEngine,
) -> Option<Rendered> {
    let message = Message {
        role: "assistant".to_string(),
        content: Some(Value::String(TURN_CONTENT_PROBE.to_string())),
        reasoning_content: Some(TURN_REASONING_PROBE.to_string()),
        ..Message::default()
    };
    let bos = tokenizer
        .bos_id()
        .map(|id| tokenizer.token_string(id))
        .unwrap_or_default();
    let eos = tokenizer
        .eos_id()
        .map(|id| tokenizer.token_string(id))
        .unwrap_or_default();
    let rendered = render(&RenderOptions {
        template,
        arch,
        bos_token: bos,
        eos_token: eos,
        add_bos: tokenizer.add_bos(),
        messages: std::slice::from_ref(&message),
        engine,
        ..RenderOptions::default()
    })
    .ok()?;
    rendered.matched.then_some(rendered)
}

/// Returns a final turn marker only when it occurs once in the probe, so a
/// reasoning boundary cannot become a stop token.
fn turn_end_marker(
    tokenizer: &Tokenizer,
    template: &str,
    arch: &str,
    engine: TemplateEngine,
) -> Option<String> {
    let rendered = render_turn_probe(tokenizer, template, arch, engine)?;
    let eos = tokenizer
        .eos_id()
        .map(|id| tokenizer.token_string(id))
        .unwrap_or_default();
    let suffix = trim_probe_whitespace(rendered.output.rsplit_once(TURN_CONTENT_PROBE)?.1);
    let marker = tokenizer
        .special_tokens()
        .into_iter()
        .find(|token| suffix.starts_with(token.as_str()))?;
    if rendered.output.matches(marker.as_str()).count() != 1 {
        return None;
    }

    let mut tail = trim_probe_whitespace(&rendered.output);
    if !eos.is_empty() && marker != eos {
        tail = trim_probe_whitespace(tail.strip_suffix(eos).unwrap_or(tail));
    }
    tail.ends_with(marker.as_str()).then_some(marker)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn probe_tokenizer(tokens: &[(&str, u32)], tok_cfg: &[u8]) -> Tokenizer {
        let added = tokens
            .iter()
            .map(|(text, id)| serde_json::json!({"id": id, "content": text, "special": true}))
            .collect::<Vec<_>>();
        let vocab = tokens
            .iter()
            .map(|(text, id)| ((*text).to_string(), serde_json::json!(id)))
            .collect::<serde_json::Map<String, serde_json::Value>>();
        let json = serde_json::json!({
            "version": "1.0",
            "added_tokens": added,
            "model": {"type": "BPE", "vocab": vocab, "merges": []}
        });
        let bytes = serde_json::to_vec(&json).expect("tokenizer json");
        Tokenizer::from_slices(&bytes, tok_cfg).expect("tokenizer")
    }

    #[test]
    fn stop_tokens_for_adds_chat_template_turn_end_special_token() {
        let tok_json = br#"{
            "version": "1.0",
            "added_tokens": [
                {"id": 0, "content": "<|endoftext|>", "special": true},
                {"id": 1, "content": "<|im_start|>", "special": true},
                {"id": 2, "content": "<|im_end|>", "special": true},
                {"id": 3, "content": "<|eot_id|>", "special": true}
            ],
            "model": {
                "type": "BPE",
                "vocab": {"<|endoftext|>": 0, "<|im_start|>": 1, "<|im_end|>": 2, "<|eot_id|>": 3, "hi": 4},
                "merges": []
            }
        }"#;
        let tok_cfg = br#"{
            "eos_token": "<|endoftext|>",
            "chat_template": "{% for m in messages %}<|im_start|>{{ m['role'] }}\n{{ m['content'] }}<|im_end|>\n{% endfor %}"
        }"#;
        let tokenizer = Tokenizer::from_slices(tok_json, tok_cfg).expect("tokenizer");
        let defaults = GenDefaults::default();
        assert_eq!(stop_tokens(&tokenizer, &defaults), vec![0]);
        let stops = stop_tokens_for(&tokenizer, &defaults, tok_cfg);
        assert_eq!(
            stops,
            vec![0, 2],
            "must add <|im_end|> used by chat_template, without adding unused <|eot_id|>"
        );
    }

    #[test]
    fn stop_tokens_for_derives_a_custom_marker_after_whitespace() {
        let tok_cfg = br#"{
            "eos_token": "<|endoftext|>",
            "chat_template": "{% for m in messages %}<|turn>{{ m['role'] }}\n{{ m['content'] }}\t<turn|>\n{% endfor %}"
        }"#;
        let tokenizer = probe_tokenizer(
            &[("<|endoftext|>", 0), ("<|turn>", 1), ("<turn|>", 2)],
            tok_cfg,
        );
        let stops = stop_tokens_for(&tokenizer, &GenDefaults::default(), tok_cfg);
        assert_eq!(stops, vec![0, 2], "the opener must not become a stop");
    }

    #[test]
    fn stop_tokens_for_rejects_a_reasoning_boundary_marker() {
        let tok_cfg = br#"{
            "eos_token": "<|endoftext|>",
            "chat_template": "{% for m in messages %}<|message_model|>{% if m.role == 'assistant' %}<|content_thinking|>{{ m.reasoning_content }}<|end_message|>{% endif %}<|content_text|>{{ m.content }}<|end_message|>{% endfor %}"
        }"#;
        let tokenizer = probe_tokenizer(
            &[
                ("<|endoftext|>", 0),
                ("<|message_model|>", 1),
                ("<|content_thinking|>", 2),
                ("<|content_text|>", 3),
                ("<|end_message|>", 4),
            ],
            tok_cfg,
        );
        let config: serde_json::Value = serde_json::from_slice(tok_cfg).expect("config");
        let template = config["chat_template"].as_str().expect("chat template");
        let rendered = render_turn_probe(&tokenizer, template, "test", TemplateEngine::Auto)
            .expect("probe renders");
        assert_eq!(
            rendered.output.matches("<|end_message|>").count(),
            2,
            "the probe must reach both reasoning and content boundaries: {}",
            rendered.output
        );
        let stops = stop_tokens_for(&tokenizer, &GenDefaults::default(), tok_cfg);
        assert_eq!(stops, vec![0]);
    }

    #[test]
    fn stop_tokens_for_uses_the_architecture_default_template() {
        let tok_cfg = br#"{"eos_token": "<|endoftext|>"}"#;
        let tokenizer = probe_tokenizer(
            &[("<|endoftext|>", 0), ("<|im_start|>", 1), ("<|im_end|>", 2)],
            tok_cfg,
        );
        let defaults = GenDefaults::default();
        assert_eq!(
            stop_tokens_for_resolved(&tokenizer, &defaults, tok_cfg, b"", "lfm2", None),
            vec![0, 2]
        );
        assert_eq!(
            stop_tokens_for_resolved(&tokenizer, &defaults, tok_cfg, b"", "unknown", None),
            vec![0]
        );
    }

    #[test]
    fn stop_tokens_for_deduplicates_derived_marker_against_gen_defaults() {
        let tok_cfg = br#"{
            "eos_token": "<|endoftext|>",
            "chat_template": "{% for m in messages %}<|open|>{{ m['role'] }}\n{{ m['content'] }}<|custom_done|>{% endfor %}"
        }"#;
        let tokenizer = probe_tokenizer(
            &[
                ("<|endoftext|>", 0),
                ("<|open|>", 1),
                ("<|custom_done|>", 2),
            ],
            tok_cfg,
        );
        let defaults = GenDefaults {
            eos_token_ids: vec![2],
            ..Default::default()
        };
        assert_eq!(
            stop_tokens_for_resolved(&tokenizer, &defaults, tok_cfg, b"", "custom", None),
            vec![0, 2]
        );
    }

    #[test]
    fn stop_tokens_for_resolved_retargets_explicit_chat_template_override() {
        let tok_cfg = br#"{
            "eos_token": "<|endoftext|>",
            "chat_template": "{% for m in messages %}<|im_start|>{{ m['role'] }}\n{{ m['content'] }}<|im_end|>\n{% endfor %}"
        }"#;
        let tokenizer = probe_tokenizer(
            &[
                ("<|endoftext|>", 0),
                ("<|im_start|>", 1),
                ("<|im_end|>", 2),
                ("<|eot_id|>", 3),
                ("<turn|>", 4),
            ],
            tok_cfg,
        );
        let defaults = GenDefaults::default();
        assert_eq!(
            stop_tokens_for_resolved(&tokenizer, &defaults, tok_cfg, b"", "qwen3", None),
            vec![0, 2]
        );
        assert_eq!(
            stop_tokens_for_resolved(&tokenizer, &defaults, tok_cfg, b"", "qwen3", Some("   ")),
            vec![0, 2]
        );

        let override_tpl =
            "{% for m in messages %}{{ m['role'] }}\n{{ m['content'] }}<|eot_id|>\n{% endfor %}";
        assert_eq!(
            stop_tokens_for_resolved(
                &tokenizer,
                &defaults,
                tok_cfg,
                b"",
                "qwen3",
                Some(override_tpl),
            ),
            vec![0, 3],
            "explicit override must retarget to <|eot_id|> instead of embedded <|im_end|>"
        );

        let path =
            std::env::temp_dir().join(format!("mantle_stop_override_{}.jinja", std::process::id()));
        std::fs::write(
            &path,
            "{% for m in messages %}{{ m['role'] }}\n{{ m['content'] }}<turn|>\n{% endfor %}",
        )
        .expect("write override template");
        let stops =
            stop_tokens_for_resolved(&tokenizer, &defaults, tok_cfg, b"", "qwen3", path.to_str());
        std::fs::remove_file(&path).ok();
        assert_eq!(
            stops,
            vec![0, 4],
            "file-path override must retarget to <turn|>"
        );
    }

    #[test]
    fn stop_tokens_for_resolved_does_not_fall_back_to_arch_default_on_bad_override() {
        let tok_cfg = br#"{"eos_token": "<|endoftext|>"}"#;
        let tokenizer = probe_tokenizer(
            &[("<|endoftext|>", 0), ("<|im_start|>", 1), ("<|im_end|>", 2)],
            tok_cfg,
        );
        let defaults = GenDefaults::default();
        assert_eq!(
            stop_tokens_for_resolved(&tokenizer, &defaults, tok_cfg, b"", "lfm2", None),
            vec![0, 2]
        );
        assert_eq!(
            stop_tokens_for_resolved(
                &tokenizer,
                &defaults,
                tok_cfg,
                b"",
                "lfm2",
                Some("{{ raise_exception('bad template') }}"),
            ),
            vec![0],
            "a caller-supplied override must not silently fall back to the lfm2 default"
        );
    }
}
