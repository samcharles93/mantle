//! Renderer selection.
//!
//! The template engine is tried first, because a model that ships a template is
//! described by it: only an engine can honour the variables a checkpoint declares
//! without code per model. The hand-written renderers are the fallback — a model
//! whose prompt arrives without a template is still described well enough by its
//! architecture name.
//!
//! The hand-written dispatch itself is ported from the Go reference exactly,
//! including its order: architecture name first, then substring signatures.

use crate::template::error::RenderError;
use crate::template::render_chatml::render_chatml;
use crate::template::render_gemma::{render_gemma3, render_gemma4};
use crate::template::render_mistral3::render_mistral3;
use crate::template::render_qwen3::render_qwen3;
use crate::template::types::{Engine, RenderOptions, Rendered};

pub(crate) type RenderResult = Result<(String, bool), RenderError>;

/// Renders `opts` and applies the leading-BOS correction.
pub fn render(opts: &RenderOptions<'_>) -> Result<Rendered, RenderError> {
    let (out, matched) = render_inner(opts)?;
    if !matched {
        return Ok(Rendered {
            output: out,
            matched: false,
        });
    }
    Ok(Rendered {
        output: ensure_leading_bos(&out, opts),
        matched: true,
    })
}

fn render_inner(opts: &RenderOptions<'_>) -> RenderResult {
    if opts.template.is_empty() {
        // Nothing to evaluate: the architecture name is all we have.
        return render_by_arch_default(opts);
    }
    match opts.engine {
        Engine::Ported => return render_ported(opts),
        Engine::Jinja => return crate::template::jinja::render(opts).map(|out| (out, true)),
        Engine::Auto => {}
    }
    match crate::template::jinja::render(opts) {
        Ok(out) => Ok((out, true)),
        Err(err) => {
            // A template the engine cannot render still has a format worth
            // matching, if a hand-written renderer knows this family — but the
            // caller has to hear about it, because the ported renderer does not
            // read the template's variables and the prompt differs.
            let ported = render_ported(opts)?;
            match ported {
                (_, true) => {
                    crate::template::report_fallback(&err);
                    Ok(ported)
                }
                _ => Err(err),
            }
        }
    }
}

/// The hand-written renderers: architecture name first, then signatures.
fn render_ported(opts: &RenderOptions<'_>) -> RenderResult {
    let (out, ok) = render_by_arch_default(opts)?;
    if ok {
        return Ok((out, ok));
    }
    render_by_template_signature(opts)
}

fn render_by_arch_default(opts: &RenderOptions<'_>) -> RenderResult {
    let arch = opts.arch.trim().to_lowercase();
    match arch.as_str() {
        "lfm2" | "lfm3" | "lfm3_vl" | "lfm3_omni" => render_chatml(opts),
        "gemma" => render_gemma3(opts),
        "gemma3_text" | "gemma3" | "gemma3n_text" | "gemma3n" => render_gemma3(opts),
        "gemma4" => render_gemma4(opts),
        "qwen3" | "qwen3_5" => render_qwen3(opts),
        "mistral3" => render_mistral3(opts),
        _ => Ok((String::new(), false)),
    }
}

fn render_by_template_signature(opts: &RenderOptions<'_>) -> RenderResult {
    let tpl = opts.template;
    if tpl.contains("<|turn>") && tpl.contains("<turn|>") {
        render_gemma4(opts)
    } else if tpl.contains("<start_of_turn>") && tpl.contains("<start_function_declaration>") {
        render_gemma3(opts)
    } else if tpl.contains("[SYSTEM_PROMPT]") && tpl.contains("[INST]") {
        render_mistral3(opts)
    } else if tpl.contains("<tools>") || tpl.contains("<tool_call>") {
        render_qwen3(opts)
    } else if tpl.contains("<|im_start|>") && tpl.contains("<|im_end|>") && tpl.contains("messages")
    {
        render_chatml(opts)
    } else {
        Ok((String::new(), false))
    }
}

/// Prepends the tokenizer's BOS token when the source template emits it as its
/// very first content but the selected renderer did not write it.
///
/// Renderers are selected by architecture/signature and re-implement the
/// template in Go rather than evaluating the Jinja source, so a template's
/// explicit leading BOS has to be honoured separately. MiniCPM5 is the
/// motivating case: it is a Llama-family model whose ChatML template starts
/// with `{{- bos_token }}` and mentions `<tools>`, so it dispatches to the
/// Qwen3 renderer, which does not emit BOS. Templates that do not open with
/// `bos_token` are left completely untouched.
fn ensure_leading_bos(out: &str, opts: &RenderOptions<'_>) -> String {
    if opts.bos_token.is_empty() || !template_wants_leading_bos(opts.template) {
        return out.to_string();
    }
    if out.starts_with(opts.bos_token) {
        return out.to_string();
    }
    let mut result = String::with_capacity(opts.bos_token.len() + out.len());
    result.push_str(opts.bos_token);
    result.push_str(out);
    result
}

/// Reports whether the template's first emitted content is its `bos_token`,
/// e.g. `{{- bos_token }}{%- if tools %}`.
fn template_wants_leading_bos(tpl: &str) -> bool {
    let t = tpl.trim();
    if !t.starts_with("{{") {
        return false;
    }
    let Some(end) = t.find("}}") else {
        return false;
    };
    let expr = t[2..end].trim();
    let expr = expr.trim_matches('-').trim();
    expr == "bos_token"
}

/// Emits the empty think block that Qwen3-style ChatML templates produce for
/// `enable_thinking=false`. It only fires when the caller asked for it and the
/// template declares the switch.
pub(crate) fn write_disabled_thinking(b: &mut String, opts: &RenderOptions<'_>) {
    if !opts.disable_thinking || !opts.template.contains("enable_thinking") {
        return;
    }
    b.push_str("<think>\n\n</think>\n\n");
}
