//! Chat-template selection.
//!
//! Port of `inference.ResolveChatTemplate` (`internal/inference/render.go:11`)
//! and `model.InferChatTemplate` (`internal/model/chat_template.go`).
//!
//! The precedence and the exact source labels matter to the CLI: a path
//! override wins, then the tokenizer config's template, then an architecture
//! default, then nothing. A short string that names an existing file is read as
//! a file and the source gains a `:file` suffix.

use std::path::Path;

/// The template the runtime supplies for LFM2 when the container has none.
pub const LFM2_CHAT_TEMPLATE: &str = "{{ bos_token }}{% for message in messages %}<|im_start|>{{ message['role'] }}\n{{ message['content'] }}<|im_end|>\n{% endfor %}{% if add_generation_prompt %}<|im_start|>assistant\n{% endif %}";

/// Architecture default, when one exists. The runtime decides whether to use it.
pub fn infer_chat_template(arch: &str) -> Option<&'static str> {
    match arch.trim().to_lowercase().as_str() {
        "lfm2" => Some(LFM2_CHAT_TEMPLATE),
        _ => None,
    }
}

/// A selected template and where it came from.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ResolvedTemplate {
    pub template: String,
    pub source: String,
}

/// Resolve the template to render prompts with.
///
/// `override_template` is the CLI flag value, `tokenizer_template` the one in
/// the tokenizer config, and `arch` the detected architecture. `hf_config` is
/// accepted for parity with Go, which does not read it today.
pub fn resolve_chat_template(
    override_template: &str,
    tokenizer_template: &str,
    arch: &str,
    _hf_config: &[u8],
) -> ResolvedTemplate {
    let trimmed_override = override_template.trim();
    let mut template: String;
    let mut source = String::new();
    if !trimmed_override.is_empty() {
        template = trimmed_override.to_string();
        source.push_str("flag");
    } else if !tokenizer_template.trim().is_empty() {
        // Go assigns the raw value here, not the trimmed one.
        template = tokenizer_template.to_string();
        source.push_str("tokenizer_config");
    } else if let Some(inferred) = infer_chat_template(arch) {
        template = inferred.to_string();
        source.push_str("model-default");
    } else {
        return ResolvedTemplate {
            template: String::new(),
            source: "none".to_string(),
        };
    }

    // Go's len() is bytes, and only short strings are treated as paths.
    if template.len() < 256
        && Path::new(&template).exists()
        && let Ok(raw) = std::fs::read(&template)
        && !raw.is_empty()
    {
        template = String::from_utf8_lossy(&raw).into_owned();
        source.push_str(":file");
    }

    ResolvedTemplate { template, source }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn override_wins_and_is_trimmed() {
        let r = resolve_chat_template("  {{ x }}  ", "{{ y }}", "qwen3", b"");
        assert_eq!(r.template, "{{ x }}");
        assert_eq!(r.source, "flag");
    }

    #[test]
    fn tokenizer_template_is_used_untrimmed() {
        let r = resolve_chat_template("", "  {{ y }}  ", "qwen3", b"");
        assert_eq!(r.template, "  {{ y }}  ");
        assert_eq!(r.source, "tokenizer_config");
    }

    #[test]
    fn lfm2_default_is_inferred() {
        let r = resolve_chat_template("", "   ", "LFM2", b"");
        assert_eq!(r.template, LFM2_CHAT_TEMPLATE);
        assert_eq!(r.source, "model-default");
    }

    #[test]
    fn missing_everywhere_is_none() {
        let r = resolve_chat_template("", "", "qwen3", b"");
        assert_eq!(r.template, "");
        assert_eq!(r.source, "none");
    }

    #[test]
    fn short_existing_path_is_read() {
        let dir = std::env::temp_dir();
        let path = dir.join("mantle_resolve_template_test.txt");
        std::fs::write(&path, b"{{ from_file }}").unwrap();
        let r = resolve_chat_template(path.to_str().unwrap(), "", "qwen3", b"");
        assert_eq!(r.template, "{{ from_file }}");
        assert_eq!(r.source, "flag:file");
        std::fs::remove_file(&path).ok();
    }

    #[test]
    fn empty_file_is_not_used() {
        let dir = std::env::temp_dir();
        let path = dir.join("mantle_resolve_template_empty.txt");
        std::fs::write(&path, b"").unwrap();
        let r = resolve_chat_template(path.to_str().unwrap(), "", "qwen3", b"");
        assert_eq!(r.template, path.to_str().unwrap());
        assert_eq!(r.source, "flag");
        std::fs::remove_file(&path).ok();
    }
}
