//! `mantle show` and `mantle list-models`.
//!
//! `show` prints one model's metadata; `list-models` prints one row per model
//! in a directory. Neither reads the weights.

use clap::Args;
use mcf::{File, SectionType};

use crate::catalog;
use crate::inspect::Exit;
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

    println!(
        "Model: {}",
        crate::text::sanitize_terminal(&info.name, false)
    );
    println!(
        "Path:  {}",
        crate::text::sanitize_terminal(&path.display().to_string(), false)
    );
    println!("Size:  {}", format_model_size(info.size));
    let caps = catalog::capabilities(&info);
    if !caps.is_empty() {
        println!("Can:   {caps}");
    }

    if !cfg_bytes.is_empty() {
        println!("\nArchitecture");
        println!(
            "  Type:         {}",
            crate::text::sanitize_terminal(&cfg.model_type, false)
        );
        if !cfg.architectures.is_empty() {
            let classes: Vec<_> = cfg
                .architectures
                .iter()
                .map(|a| crate::text::sanitize_terminal(a, false))
                .collect();
            println!("  Classes:      {}", classes.join(", "));
        }
        println!("\nParameters");
        println!("  Layers:       {}", cfg.num_layers);
        println!("  Hidden Size:  {}", cfg.hidden_size);
        println!(
            "  Attention:    {} heads / {} KV heads",
            cfg.head_count, cfg.kv_heads
        );
        println!("  Context:      {} tokens", cfg.max_position);
        println!("  Vocabulary:   {} tokens", cfg.vocab_size);
    }

    if let Some(method) = catalog::quant_method(&file) {
        println!("\nQuantization");
        println!("  Method:       {method}");
    }
    Ok(())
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
    let context = cfg
        .max_context
        .and_then(|value| usize::try_from(value).ok())
        .unwrap_or(4096);
    let infos: Vec<catalog::ModelInfo> = files.iter().map(|p| catalog::describe(p)).collect();
    let groups = catalog::families(infos);
    print!(
        "{}",
        render_families(
            &groups,
            context,
            catalog::available_memory(),
            cfg.default_model.as_deref()
        )
    );
    println!(
        "\n{} models in {} families in {}",
        files.len(),
        groups.len(),
        dir.display()
    );
    Ok(())
}

/// The `ls` listing: a family line with what the models can do, then one
/// indented line per variant. `*` marks the default model.
fn render_families(
    groups: &[Vec<catalog::ModelInfo>],
    context: usize,
    available: Option<u64>,
    default_model: Option<&str>,
) -> String {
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
    out
}

/// `mantle version`.
pub fn run_version() {
    println!("version:    {}", env!("CARGO_PKG_VERSION"));
    if let Some(commit) = option_env!("MANTLE_COMMIT").filter(|c| !c.is_empty()) {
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
}
