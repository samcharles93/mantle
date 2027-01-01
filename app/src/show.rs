//! `mantle show` and `mantle list-models`.
//!
//! `show` prints one model's metadata; `list-models` prints one row per model
//! in a directory. Neither reads the weights.

use std::fmt::Write as _;
use std::path::Path;

use clap::Args;
use mcf::{File, SectionType};

use crate::catalog;
use crate::inspect::{Exit, HfConfigSummary};
use crate::paths::{Usage, discover_mcf_models, format_model_size, models_dir, resolve_model_arg};

/// Arguments for `mantle show`.
#[derive(Args, Debug)]
#[command(group(clap::ArgGroup::new("model-arg").args(["model_pos", "model"])))]
pub struct ShowArgs {
    /// A model name from `mantle ls`, the start of one, or an .mcf path
    #[arg(index = 1, value_name = "MODEL")]
    pub model_pos: Option<String>,

    /// A model name from `mantle ls`, the start of one, or an .mcf path
    #[arg(short = 'm', long = "model")]
    pub model: Option<String>,

    /// Directory containing .mcf models
    #[arg(long = "models-path", alias = "path")]
    pub models_path: Option<String>,
}

/// Arguments for `mantle list-models`.
#[derive(Args, Debug)]
#[command(group(clap::ArgGroup::new("models-path-arg").args(["models_path_pos", "models_path"])))]
pub struct ListModelsArgs {
    /// Directory containing .mcf models
    #[arg(index = 1, value_name = "DIR")]
    pub models_path_pos: Option<String>,

    /// Directory containing .mcf models
    #[arg(long = "models-path", alias = "path")]
    pub models_path: Option<String>,

    /// Filter models by name, quantisation, architecture or capability
    #[arg(short = 'f', long = "filter")]
    pub filter: Option<String>,
}

/// `mantle show`.
pub fn run_show(mut args: ShowArgs) -> Result<(), Box<dyn std::error::Error>> {
    args.model = crate::either(args.model_pos.take(), args.model.take());
    let path = resolve_model_arg(args.model.as_deref(), args.models_path.as_deref())?;
    let file = File::open(&path).map_err(|e| Exit(format!("error: open mcf: {e}")))?;
    let cfg_bytes = file
        .read_metadata_section(SectionType::HF_CONFIG_JSON)?
        .unwrap_or_default();
    let (info, cfg) = catalog::describe_open(&path, &file, &cfg_bytes);
    let quant = catalog::quant_method(&file);
    let cfg_file = crate::config::load_config();
    let context = cfg_file
        .max_context
        .and_then(|value| usize::try_from(value).ok())
        .unwrap_or(crate::fit::MIN_FITTED_CONTEXT);
    let available = catalog::available_memory();
    let quality = mcf::read_quality_receipt(&file).ok().flatten();
    print!(
        "{}",
        render_show(
            &path,
            &info,
            &cfg,
            !cfg_bytes.is_empty(),
            quant.as_deref(),
            quality.as_ref(),
            context,
            available,
            crate::style::stdout_styled(),
        )
    );
    Ok(())
}

fn format_cap_tags(info: &catalog::ModelInfo, colour: bool) -> Vec<String> {
    let mut tags = Vec::new();
    let push_tag = |tags: &mut Vec<String>, label: &str, code: &str| {
        if colour {
            tags.push(format!("\x1b[{code}m{label}\x1b[0m"));
        } else {
            tags.push(label.to_string());
        }
    };
    if info.is_drafter {
        push_tag(&mut tags, "drafter", "33");
    }
    if info.thinks {
        push_tag(&mut tags, "thinks", "35");
    }
    if info.vision {
        push_tag(&mut tags, "vision", "34");
    }
    if info.audio {
        push_tag(&mut tags, "audio", "36");
    }
    tags
}

#[allow(clippy::too_many_arguments)]
pub(crate) fn render_show(
    path: &Path,
    info: &catalog::ModelInfo,
    cfg: &HfConfigSummary,
    has_cfg: bool,
    quant: Option<&str>,
    quality: Option<&mcf::QualityReceipt>,
    context: usize,
    available: Option<u64>,
    colour: bool,
) -> String {
    let mut out = String::new();
    let name = crate::text::sanitize_terminal(&info.name, false);
    let path_display = path.display().to_string();
    let path_str = crate::text::sanitize_terminal(&path_display, false);
    let label = |text: &str| {
        if colour {
            format!("\x1b[2m{text}\x1b[0m")
        } else {
            text.to_string()
        }
    };
    let section = |out: &mut String, title: &str| {
        if colour {
            let _ = writeln!(out, "\n\x1b[1;36m{title}\x1b[0m");
        } else {
            let _ = writeln!(out, "\n{title}");
        }
    };

    if colour {
        let tags = format_cap_tags(info, true);
        let suffix = if tags.is_empty() {
            String::new()
        } else {
            format!("  {}", tags.join(" \x1b[2m·\x1b[0m "))
        };
        let _ = writeln!(out, "\x1b[1m{name}\x1b[0m{suffix}");
        let _ = writeln!(out, "{}  {path_str}", label("Path: "));
        let _ = writeln!(out, "{}  {}", label("Size: "), format_model_size(info.size));
    } else {
        let _ = writeln!(out, "Model: {name}");
        let _ = writeln!(out, "Path:  {path_str}");
        let _ = writeln!(out, "Size:  {}", format_model_size(info.size));
        let caps = catalog::capabilities(info);
        if !caps.is_empty() {
            let _ = writeln!(out, "Can:   {caps}");
        }
    }

    if has_cfg {
        section(&mut out, "Architecture");
        let model_type = crate::text::sanitize_terminal(&cfg.model_type, false);
        let _ = writeln!(out, "  {}  {model_type}", label("Type:       "));
        if !cfg.architectures.is_empty() {
            let classes: Vec<_> = cfg
                .architectures
                .iter()
                .map(|a| crate::text::sanitize_terminal(a, false))
                .collect();
            let _ = writeln!(out, "  {}  {}", label("Classes:    "), classes.join(", "));
        }
        section(&mut out, "Parameters");
        let _ = writeln!(out, "  {}  {}", label("Layers:     "), cfg.num_layers);
        let _ = writeln!(out, "  {}  {}", label("Hidden Size:"), cfg.hidden_size);
        let _ = writeln!(
            out,
            "  {}  {} heads / {} KV heads",
            label("Attention:  "),
            cfg.head_count,
            cfg.kv_heads
        );
        let _ = writeln!(
            out,
            "  {}  {} tokens",
            label("Context:    "),
            cfg.max_position
        );
        let _ = writeln!(
            out,
            "  {}  {} tokens",
            label("Vocabulary: "),
            cfg.vocab_size
        );
    }

    if let Some(method) = quant {
        let clean = crate::text::sanitize_terminal(method, false);
        section(&mut out, "Quantisation");
        if colour {
            let _ = writeln!(out, "  {}  \x1b[36m{clean}\x1b[0m", label("Method:     "));
        } else {
            let _ = writeln!(out, "  {}  {clean}", label("Method:     "));
        }
    }

    if let Some(q) = quality {
        section(&mut out, "Quality");
        let _ = writeln!(
            out,
            "  {}  {:.4} mean · {:.4} median · {:.4} p99 (max {:.4})",
            label("KL Div:     "),
            q.mean_kl,
            q.median_kl,
            q.p99_kl,
            q.max_kl
        );
        let _ = writeln!(
            out,
            "  {}  {:.2}% top-1 · PPL {:.3} vs {:.3} ref",
            label("Agreement:  "),
            q.top1_agree * 100.0,
            q.model_ppl,
            q.ref_ppl
        );
        let mut eval = vec![format!("{} positions", q.positions)];
        if let Some(corpus) = q.corpus.as_deref() {
            let clean = crate::text::sanitize_terminal(corpus, false);
            if !clean.is_empty() {
                eval.push(clean.into_owned());
            }
        }
        if let Some(backend) = q.backend.as_deref() {
            let clean = crate::text::sanitize_terminal(backend, false);
            if !clean.is_empty() {
                eval.push(clean.into_owned());
            }
        }
        if let Some(cache_type) = q.cache_type.as_deref() {
            let clean = crate::text::sanitize_terminal(cache_type, false);
            if !clean.is_empty() {
                eval.push(clean.into_owned());
            }
        }
        if q.specache {
            eval.push("specache".to_string());
        }
        let _ = writeln!(out, "  {}  {}", label("Evaluated:  "), eval.join(", "));
        if !q.role_dtypes.is_empty() {
            let roles: Vec<String> = q
                .role_dtypes
                .iter()
                .map(|(role, dtype)| {
                    format!(
                        "{}={}",
                        crate::text::sanitize_terminal(role, false),
                        crate::text::sanitize_terminal(dtype, false)
                    )
                })
                .collect();
            let _ = writeln!(out, "  {}  {}", label("Roles:      "), roles.join(", "));
        }
        let mut references: Vec<String> = Vec::new();
        if let Some(digest) = q.reference_root_digest.as_deref() {
            let short = short_digest_prefix(digest, 12);
            if !short.is_empty() {
                references.push(crate::text::sanitize_terminal(&short, false).into_owned());
            }
        }
        if let Some(revision) = q.reference_source_revision.as_deref() {
            let clean = crate::text::sanitize_terminal(revision, false);
            if !clean.is_empty() {
                references.push(clean.chars().take(12).collect());
            }
        }
        if !references.is_empty() {
            let _ = writeln!(
                out,
                "  {}  {}",
                label("Reference:  "),
                references.join(" · ")
            );
        }
    }

    if available.is_some() {
        let needed = info.memory_needed(context);
        let fit = catalog::fit_label(info, context, available);
        let fit_styled = if !colour {
            fit
        } else if fit.starts_with('✓') {
            format!("\x1b[32m{fit}\x1b[0m")
        } else {
            format!("\x1b[31m{fit}\x1b[0m")
        };
        section(&mut out, "Memory");
        let _ = writeln!(
            out,
            "  {}  {} at {} ctx ({fit_styled})",
            label("Estimate:   "),
            format_model_size(needed),
            crate::human::count(context),
        );
    }
    out
}

/// Keep the algorithm prefix of a digest such as `blake3:abcd` and shorten
/// the hex body to `keep` characters.
fn short_digest_prefix(digest: &str, keep: usize) -> String {
    match digest.split_once(':') {
        Some((algorithm, body)) => {
            format!(
                "{algorithm}:{}",
                body.chars().take(keep).collect::<String>()
            )
        }
        None => digest.chars().take(keep).collect(),
    }
}

/// `mantle list-models`: each family, then its variants with size,
/// quantisation and whether they fit in memory at the configured context.
pub fn run_list_models(mut args: ListModelsArgs) -> Result<(), Box<dyn std::error::Error>> {
    args.models_path = crate::either(args.models_path_pos.take(), args.models_path.take());
    let cfg = crate::config::load_config();
    let Some(dir) = models_dir(args.models_path.as_deref(), &cfg.models_dir) else {
        return Err(Usage(
            "no models directory: pass one, or set models_dir in the config file".into(),
        )
        .into());
    };
    let files = discover_mcf_models(&dir).map_err(Usage)?;
    if files.is_empty() {
        eprintln!("no models in {}", dir.display());
        return Ok(());
    }
    let total_files = files.len();
    let context = cfg
        .max_context
        .and_then(|value| usize::try_from(value).ok())
        .unwrap_or(crate::fit::MIN_FITTED_CONTEXT);
    let mut infos: Vec<catalog::ModelInfo> = files.iter().map(|p| catalog::describe(p)).collect();
    if let Some(query) = args
        .filter
        .as_deref()
        .map(str::trim)
        .filter(|q| !q.is_empty())
    {
        infos.retain(|info| crate::picker::model_matches_query(info, Some(&dir), query).is_some());
        if infos.is_empty() {
            eprintln!("no models matching {query} in {}", dir.display());
            return Ok(());
        }
    }
    let matched_count = infos.len();
    let groups = catalog::families(infos);
    let available = catalog::available_memory();
    let colour = crate::style::stdout_styled();
    print!(
        "{}",
        render_families_styled(
            &groups,
            context,
            available,
            cfg.default_model.as_deref(),
            colour,
        )
    );
    if colour {
        let count_text = if matched_count == total_files {
            format!("{matched_count} models")
        } else {
            format!("{matched_count}/{total_files} models")
        };
        let free_note = available
            .map(|mem| format!(" · {} free", format_model_size(mem)))
            .unwrap_or_default();
        println!(
            "\n\x1b[2m{count_text} in {} families · ctx {}{free_note} · {}\x1b[0m",
            groups.len(),
            crate::human::count(context),
            dir.display(),
        );
    } else {
        println!(
            "\n{matched_count} models in {} families in {}",
            groups.len(),
            dir.display()
        );
    }
    Ok(())
}

/// The `ls` listing: a family line with what the models can do, then one
/// indented line per variant. `*` marks the default model.
#[cfg(test)]
fn render_families(
    groups: &[Vec<catalog::ModelInfo>],
    context: usize,
    available: Option<u64>,
    default_model: Option<&str>,
) -> String {
    render_families_styled(groups, context, available, default_model, false)
}

pub(crate) fn render_families_styled(
    groups: &[Vec<catalog::ModelInfo>],
    context: usize,
    available: Option<u64>,
    default_model: Option<&str>,
    colour: bool,
) -> String {
    if !colour {
        let mut out = String::new();
        for group in groups {
            let head = &group[0];
            let mut about = vec![head.arch.clone()];
            if head.max_context > 0 {
                about.push(format!(
                    "{} ctx",
                    crate::human::count(head.max_context as usize)
                ));
            }
            let caps = catalog::capabilities(head);
            if !caps.is_empty() {
                about.push(caps);
            }
            about.retain(|part| !part.is_empty());
            out.push_str(format!("{}  {}", head.family, about.join(" · ")).trim_end());
            out.push('\n');
            for (variant, row) in group
                .iter()
                .zip(catalog::variant_rows(group, context, available))
            {
                let mark = match default_model {
                    Some(name) if name.eq_ignore_ascii_case(&variant.name) => "*",
                    _ => " ",
                };
                out.push_str(&format!("  {mark} {row}\n"));
            }
        }
        return out;
    }

    let name_w = groups
        .iter()
        .flat_map(|g| catalog::display_variant_names(g))
        .map(|label| {
            crate::text::sanitize_terminal(&label, false)
                .chars()
                .count()
        })
        .max()
        .unwrap_or(0);
    let quant_w = groups
        .iter()
        .flat_map(|g| g.iter())
        .map(|v| {
            crate::text::sanitize_terminal(&v.quant, false)
                .chars()
                .count()
        })
        .max()
        .unwrap_or(0);

    let runnable: Vec<&Vec<catalog::ModelInfo>> = groups
        .iter()
        .filter(|g| !g.iter().all(|v| v.is_drafter))
        .collect();
    let drafters: Vec<&Vec<catalog::ModelInfo>> = groups
        .iter()
        .filter(|g| g.iter().all(|v| v.is_drafter))
        .collect();

    let mut out = String::new();
    for group in &runnable {
        append_styled_family(
            &mut out,
            group,
            context,
            available,
            default_model,
            name_w,
            quant_w,
        );
    }
    if !drafters.is_empty() {
        if !runnable.is_empty() {
            out.push('\n');
        }
        out.push_str("\x1b[1;33mDrafters\x1b[0m\n");
        for group in &drafters {
            append_styled_family(
                &mut out,
                group,
                context,
                available,
                default_model,
                name_w,
                quant_w,
            );
        }
    }
    out
}

fn append_styled_family(
    out: &mut String,
    group: &[catalog::ModelInfo],
    context: usize,
    available: Option<u64>,
    default_model: Option<&str>,
    name_w: usize,
    quant_w: usize,
) {
    let head = &group[0];
    let family = crate::text::sanitize_terminal(&head.family, false);
    let mut about: Vec<String> = Vec::new();
    if !head.arch.is_empty() {
        about.push(format!(
            "\x1b[2m{}\x1b[0m",
            crate::text::sanitize_terminal(&head.arch, false)
        ));
    }
    if head.max_context > 0 {
        about.push(format!(
            "\x1b[2m{} ctx\x1b[0m",
            crate::human::count(head.max_context as usize)
        ));
    }
    about.extend(format_cap_tags(head, true));

    if about.is_empty() {
        let _ = writeln!(out, "\x1b[1m{family}\x1b[0m");
    } else {
        let sep = "\x1b[2m · \x1b[0m";
        let _ = writeln!(out, "\x1b[1m{family}\x1b[0m  {}", about.join(sep));
    }

    let labels = catalog::display_variant_names(group);
    let last = group.len().saturating_sub(1);
    for (idx, (variant, label)) in group.iter().zip(labels).enumerate() {
        let branch = if idx == last { "└─" } else { "├─" };
        let is_default = default_model.is_some_and(|name| name.eq_ignore_ascii_case(&variant.name));
        let star = if is_default {
            "\x1b[1;33m★\x1b[0m"
        } else {
            " "
        };
        let v_name = crate::text::sanitize_terminal(&label, false);
        let name_pad = name_w.saturating_sub(v_name.chars().count());
        let name_fmt = if is_default {
            format!("\x1b[1m{v_name}\x1b[0m{}", " ".repeat(name_pad))
        } else {
            format!("{v_name}{}", " ".repeat(name_pad))
        };
        let size = format!("{:>8}", format_model_size(variant.size));
        let v_quant = crate::text::sanitize_terminal(&variant.quant, false);
        let quant_pad = quant_w.saturating_sub(v_quant.chars().count());
        let quant_fmt = format!("\x1b[36m{v_quant}\x1b[0m{}", " ".repeat(quant_pad));
        let fit = catalog::fit_label(variant, context, available);
        let fit_fmt = if fit.is_empty() {
            String::new()
        } else if fit.starts_with('✓') {
            format!("  \x1b[32m{fit}\x1b[0m")
        } else {
            format!("  \x1b[31m{fit}\x1b[0m")
        };
        let _ = writeln!(
            out,
            "  \x1b[2m{branch}\x1b[0m {star} {name_fmt}  {size}  {quant_fmt}{fit_fmt}"
        );
    }
}

/// `mantle version`.
pub fn run_version() {
    println!("version:    {}", mantle_app::VERSION);
    if let Some(commit) = mantle_app::COMMIT {
        println!("commit:     {commit}");
    }
    if let Some(built) = option_env!("MANTLE_BUILD_TIME").filter(|t| !t.is_empty()) {
        println!("build time: {built}");
    }
}

#[cfg(test)]
mod tests {
    use std::path::PathBuf;

    use super::*;

    fn variant(name: &str, family: &str, quant: &str, size: u64) -> catalog::ModelInfo {
        catalog::ModelInfo {
            path: PathBuf::from(format!("/m/{name}.mcf")),
            name: name.to_string(),
            family: family.to_string(),
            size,
            arch: "granite".to_string(),
            quant: quant.to_string(),
            thinks: true,
            max_context: 131072,
            ..catalog::ModelInfo::default()
        }
    }

    #[test]
    fn the_listing_groups_variants_under_their_family_and_marks_the_default() {
        let models = [
            variant("g", "g", "bf16", 3 << 30),
            variant("g.k4", "g", "k4", 1 << 30),
        ];
        let text = render_families(
            &catalog::families(models.into()),
            4096,
            Some(2 << 30),
            Some("g.k4"),
        );
        let lines: Vec<&str> = text.lines().collect();
        assert_eq!(lines[0], "g  granite · 131.1k ctx · thinks");
        assert!(
            lines[1].starts_with("    g     ") && lines[1].contains("✗ needs"),
            "{text}"
        );
        assert!(
            lines[2].starts_with("  * g.k4  ") && lines[2].ends_with("✓ fits"),
            "{text}"
        );
    }

    #[test]
    fn quant_method_reads_container_quant_info_and_arch() {
        let dir = std::env::temp_dir().join(format!("mantle-show-meta-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).expect("mkdir");
        let path = dir.join("arbitrary-name.mcf");
        {
            let mut w = mcf::Writer::new(std::fs::File::create(&path).expect("create")).expect("w");
            let mi = mcf::encode_model_info(&mcf::ModelInfo {
                model_name: "Qwen3-0.6B".into(),
                ..mcf::ModelInfo::default()
            })
            .expect("model_info");
            w.write_section(SectionType::MODEL_INFO, 1, &mi)
                .expect("model_info");
            w.write_section(
                SectionType::HF_CONFIG_JSON,
                1,
                br#"{"model_type":"qwen3","num_hidden_layers":28,"hidden_size":1024}"#,
            )
            .expect("hf_cfg");
            let qbytes = mcf::encode_quant_info_section(&[mcf::QuantRecord {
                tensor_index: 0,
                method: mcf::DType::K4.0 as u8,
                domain: 0,
                block_size: mcf::QUANT_BLOCK_SIZE as u16,
                super_size: mcf::QUANT_SUPER_SIZE as u16,
                min_clip: 0.0,
                max_clip: 0.0,
            }])
            .expect("quant");
            w.write_section(SectionType::QUANT_INFO, 1, &qbytes)
                .expect("quant");
            w.finalise().expect("finalise");
        }
        let file = File::open(&path).expect("open");
        assert_eq!(catalog::quant_method(&file).as_deref(), Some("k4"));
        let info = catalog::describe(&path);
        assert_eq!(info.arch, "qwen3");
        assert_eq!(info.family, "Qwen3-0.6B");
        assert_eq!(info.quant, "k4");
        std::fs::remove_dir_all(&dir).ok();
    }

    #[test]
    fn styled_listing_aligns_columns_and_separates_drafters() {
        let mut drafter = variant("d-draft", "d-draft", "bf16", 200 << 20);
        drafter.is_drafter = true;
        drafter.thinks = false;
        let models = [
            variant("g", "g", "full", 3 << 30),
            variant("g.k4", "g", "k4", 1 << 30),
            drafter,
        ];
        let groups = catalog::families(models.into());
        let styled = render_families_styled(&groups, 4096, Some(2 << 30), Some("g.k4"), true);
        assert!(styled.contains("├─"), "{styled}");
        assert!(styled.contains("└─"), "{styled}");
        assert!(styled.contains("★"), "{styled}");
        assert!(styled.contains("Drafters"), "{styled}");
        assert!(styled.contains("drafter"), "{styled}");
    }

    #[test]
    fn render_show_formats_plain_and_styled_with_memory_fit() {
        let info = variant("g.k4", "g", "k4", 1 << 30);
        let cfg = HfConfigSummary {
            model_type: "granite".into(),
            architectures: vec!["GraniteForCausalLM".into()],
            num_layers: 32,
            hidden_size: 2048,
            head_count: 32,
            kv_heads: 8,
            max_position: 131_072,
            vocab_size: 49_152,
            ..HfConfigSummary::default()
        };
        let plain = render_show(
            Path::new("/m/g.k4.mcf"),
            &info,
            &cfg,
            true,
            Some("k4"),
            None,
            4096,
            Some(2 << 30),
            false,
        );
        assert!(!plain.contains('\x1b'));
        assert!(plain.contains("Model: g.k4"));
        assert!(plain.contains("Quantisation"));
        assert!(plain.contains("✓ fits"));

        let styled = render_show(
            Path::new("/m/g.k4.mcf"),
            &info,
            &cfg,
            true,
            Some("k4"),
            None,
            4096,
            Some(2 << 30),
            true,
        );
        assert!(styled.contains("\x1b[1mg.k4\x1b[0m"));
        assert!(styled.contains("\x1b[32m✓ fits\x1b[0m"));
    }

    #[test]
    fn render_show_displays_embedded_quality_receipt() {
        let info = variant("g.k4", "g", "k4", 1 << 30);
        let cfg = HfConfigSummary {
            model_type: "granite".into(),
            ..HfConfigSummary::default()
        };
        let mut role_dtypes = std::collections::BTreeMap::new();
        role_dtypes.insert("attention".to_string(), "q8".to_string());
        role_dtypes.insert("ffn".to_string(), "k4".to_string());
        let receipt = mcf::QualityReceipt {
            version: 1,
            reference_root_digest: Some("blake3:abcdef0123456789abcdef0123456789".into()),
            reference_source_revision: Some("0123456789abcdeffedcba9876543210".into()),
            corpus: Some("mixed".into()),
            positions: 128,
            backend: Some("cpu".into()),
            cache_type: Some("q8".into()),
            specache: true,
            mean_kl: 0.0123,
            median_kl: 0.0091,
            p99_kl: 0.0456,
            max_kl: 0.0789,
            top1_agree: 0.9375,
            ref_ppl: 7.123,
            model_ppl: 7.456,
            role_dtypes,
        };
        let plain = render_show(
            Path::new("/m/g.k4.mcf"),
            &info,
            &cfg,
            false,
            Some("k4"),
            Some(&receipt),
            4096,
            Some(2 << 30),
            false,
        );
        assert!(!plain.contains('\x1b'));
        assert!(plain.contains("Quality"), "{plain}");
        assert!(
            plain.contains("0.0123 mean · 0.0091 median · 0.0456 p99 (max 0.0789)"),
            "{plain}"
        );
        assert!(
            plain.contains("93.75% top-1 · PPL 7.456 vs 7.123 ref"),
            "{plain}"
        );
        assert!(
            plain.contains("128 positions, mixed, cpu, q8, specache"),
            "{plain}"
        );
        assert!(plain.contains("attention=q8, ffn=k4"), "{plain}");
        assert!(
            plain.contains("blake3:abcdef012345 · 0123456789ab"),
            "{plain}"
        );
        assert!(
            plain.find("Quantisation") < plain.find("Quality"),
            "{plain}"
        );
        assert!(plain.find("Quality") < plain.find("Memory"), "{plain}");

        let styled = render_show(
            Path::new("/m/g.k4.mcf"),
            &info,
            &cfg,
            false,
            Some("k4"),
            Some(&receipt),
            4096,
            Some(2 << 30),
            true,
        );
        assert!(styled.contains("\x1b[1;36mQuality\x1b[0m"), "{styled}");
        assert!(styled.contains("\x1b[2mKL Div:     \x1b[0m"), "{styled}");
    }
}
