//! Chat-template selection.
//!
//! Precedence: `--chat-template`, then tokenizer_config.json, then an
//! architecture default. A short override that is an existing file path is read
//! from the file, and its source label gets a `:file` suffix.

use std::cell::RefCell;
use std::path::Path;
use std::rc::Rc;

use super::{DisplayTags, display_tags};

/// The template the runtime supplies for LFM2 when the container has none.
pub const LFM2_CHAT_TEMPLATE: &str = "{{ bos_token }}{% for message in messages %}<|im_start|>{{ message['role'] }}\n{{ message['content'] }}<|im_end|>\n{% endfor %}{% if add_generation_prompt %}<|im_start|>assistant\n{% endif %}";

/// Architecture default, when one exists. The runtime decides whether to use it.
pub fn infer_chat_template(arch: &str) -> Option<&'static str> {
    match arch.trim().to_lowercase().as_str() {
        "lfm2" | "lfm2_moe" => Some(LFM2_CHAT_TEMPLATE),
        _ => None,
    }
}

/// A selected template and where it came from.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ResolvedTemplate {
    pub template: String,
    pub source: String,
}

pub struct PromptTemplate {
    pub template: String,
    pub display: DisplayTags,
}

struct ModelKey {
    tokenizer: Vec<u8>,
    hf: Vec<u8>,
    arch: String,
}

struct CachedTemplate {
    model: Option<ModelKey>,
    prompt: Rc<PromptTemplate>,
}

thread_local! {
    static PROMPT: RefCell<Option<CachedTemplate>> = const { RefCell::new(None) };
}

pub fn prompt_template(
    override_template: Option<&str>,
    tokenizer: &[u8],
    hf: &[u8],
    arch: &str,
) -> Rc<PromptTemplate> {
    // A short override can become a file, disappear or change between turns.
    let flag = override_template.map(str::trim).filter(|s| !s.is_empty());
    let file = flag.and_then(read_override);
    PROMPT.with_borrow_mut(|slot| {
        if let Some(entry) = slot.as_ref() {
            let hit = match (&entry.model, file.as_deref().or(flag)) {
                (Some(key), None) => key.arch == arch && key.tokenizer == tokenizer && key.hf == hf,
                (None, Some(source)) => entry.prompt.template == source,
                _ => false,
            };
            if hit {
                return Rc::clone(&entry.prompt);
            }
        }
        let template = match flag {
            Some(text) => file.unwrap_or_else(|| text.to_owned()),
            None => {
                let cfg: serde_json::Value = serde_json::from_slice(tokenizer).unwrap_or_default();
                let source = cfg
                    .get("chat_template")
                    .and_then(|v| v.as_str())
                    .unwrap_or("");
                resolve_chat_template("", source, arch, hf).template
            }
        };
        let prompt = Rc::new(PromptTemplate {
            display: display_tags(&template),
            template,
        });
        // Do not retain arbitrarily large model metadata on long-lived workers.
        const MAX_KEY_BYTES: usize = 4 * 1024 * 1024;
        if prompt.template.len() <= super::jinja::MAX_TEMPLATE_BYTES
            && (flag.is_some()
                || tokenizer
                    .len()
                    .saturating_add(hf.len())
                    .saturating_add(arch.len())
                    <= MAX_KEY_BYTES)
        {
            *slot = Some(CachedTemplate {
                model: flag.is_none().then(|| ModelKey {
                    tokenizer: tokenizer.to_vec(),
                    hf: hf.to_vec(),
                    arch: arch.to_owned(),
                }),
                prompt: Rc::clone(&prompt),
            });
        }
        prompt
    })
}

// Only an explicit CLI override may resolve a local path; a template
// embedded in an untrusted container must never read host files.
fn read_override(text: &str) -> Option<String> {
    if text.len() >= 256 || !Path::new(text).is_file() {
        return None;
    }
    let raw = std::fs::read(text).ok()?;
    (!raw.is_empty()).then(|| {
        String::from_utf8(raw)
            .unwrap_or_else(|err| String::from_utf8_lossy(err.as_bytes()).into_owned())
    })
}

/// Resolve the template to render prompts with.
///
/// `override_template` is the `--chat-template` value, `tokenizer_template`
/// the one in tokenizer_config.json, and `arch` the detected architecture.
/// `hf_config` is unused.
pub fn resolve_chat_template(
    override_template: &str,
    tokenizer_template: &str,
    arch: &str,
    _hf_config: &[u8],
) -> ResolvedTemplate {
    let trimmed_override = override_template.trim();
    let template: String;
    let mut source = String::new();
    if !trimmed_override.is_empty() {
        if let Some(text) = read_override(trimmed_override) {
            template = text;
            source.push_str("flag:file");
        } else {
            template = trimmed_override.to_string();
            source.push_str("flag");
        }
    } else if !tokenizer_template.trim().is_empty() {
        // Keep the raw value, not the trimmed one.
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
        let flag = path.to_str();
        assert_eq!(
            prompt_template(flag, b"", b"", "qwen3").template,
            "{{ from_file }}"
        );
        std::fs::write(&path, b"{{ file_edit }}").unwrap();
        assert_eq!(
            prompt_template(flag, b"", b"", "qwen3").template,
            "{{ file_edit }}"
        );
        std::fs::remove_file(&path).ok();
        assert_eq!(
            prompt_template(flag, b"", b"", "qwen3").template,
            flag.unwrap()
        );
    }

    #[test]
    fn prompt_cache_tracks_config_architecture_and_overrides() {
        let cfg = br#"{"chat_template":"{{ '<|message_model|>' + message.content }}"}"#;
        let first = prompt_template(None, cfg, b"", "qwen3");
        assert_eq!(first.display.framing, ["<|message_model|>"]);
        assert!(Rc::ptr_eq(
            &first,
            &prompt_template(None, cfg, b"", "qwen3")
        ));
        assert!(
            prompt_template(None, b"{}", b"", "qwen3")
                .display
                .framing
                .is_empty()
        );
        assert_eq!(
            prompt_template(None, b"{}", b"", "lfm2").template,
            LFM2_CHAT_TEMPLATE
        );
        assert_eq!(
            prompt_template(Some("literal"), cfg, b"", "lfm2").template,
            "literal"
        );
        assert_eq!(
            prompt_template(None, cfg, b"", "lfm2").template,
            first.template
        );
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
