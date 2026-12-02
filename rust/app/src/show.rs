//! `mantle show` and `mantle list-models` (aliases `ls`, `models`), ported
//! from Go's `cmd/mantle/show.go` and `cmd/mantle/list_models.go`.
//!
//! `show` prints one model's high-level metadata; `list-models` walks a
//! directory and prints one row per container. Both read only the container's
//! resource sections, never the weights.

use clap::Args;
use mcf::{File, QuantInfo, SectionType};

use crate::inspect::{Exit, dtype_name, parse_hf_config};
use crate::paths::{Table, discover_mcf_models, format_model_size, models_dir, resolve_model_path};

/// Arguments for `mantle show`.
#[derive(Args, Debug)]
pub struct ShowArgs {
    /// Path to .mcf file
    #[arg(index = 1, value_name = "MODEL")]
    pub model_pos: Option<String>,

    /// Path to .mcf file (same argument as the positional)
    #[arg(short = 'm', long = "model")]
    pub model: Option<String>,

    /// Path to directory containing .mcf models
    #[arg(long = "models-path", alias = "path")]
    pub models_path: Option<String>,
}

/// Arguments for `mantle list-models`.
#[derive(Args, Debug)]
pub struct ListModelsArgs {
    /// Path to directory containing .mcf models
    #[arg(index = 1, value_name = "DIR")]
    pub models_path_pos: Option<String>,

    /// Path to directory containing .mcf models (same argument as the positional)
    #[arg(long = "models-path", alias = "path")]
    pub models_path: Option<String>,
}

fn section(bytes: Option<Vec<u8>>) -> Vec<u8> {
    bytes.unwrap_or_default()
}

fn read_section(file: &File, ty: SectionType) -> Result<Vec<u8>, mcf::McfError> {
    file.section(ty)
        .map(|s| file.read_section(s))
        .transpose()
        .map(section)
}

/// First quantization record's method name, if the section parses.
fn quant_method(file: &File) -> Option<String> {
    let bytes = read_section(file, SectionType::QUANT_INFO).ok()?;
    let info = QuantInfo::parse(&bytes).ok()?;
    if info.count() == 0 {
        return None;
    }
    let record = info.record(0).ok()?;
    Some(dtype_name(u16::from(record.method)))
}

/// `mantle show`.
pub fn run_show(mut args: ShowArgs) -> Result<(), Box<dyn std::error::Error>> {
    args.model =
        crate::either("show", args.model_pos.take(), args.model.take(), "model").map_err(Exit)?;
    let path = resolve_model_path(args.model.as_deref(), args.models_path.as_deref())
        .map_err(|e| Exit(format!("error: resolve model: {e}")))?;
    let stat = std::fs::metadata(&path)
        .map_err(|e| Exit(format!("error: stat model path {:?}: {e}", path.display())))?;
    let file = File::map(&path).map_err(|e| Exit(format!("error: open mcf: {e}")))?;

    let base = path
        .file_name()
        .map(|n| n.to_string_lossy().into_owned())
        .unwrap_or_default();
    println!("Model: {base}");
    println!("Path:  {}", path.display());
    println!("Size:  {}", format_model_size(stat.len()));

    let cfg_bytes = read_section(&file, SectionType::HF_CONFIG_JSON)?;
    if !cfg_bytes.is_empty() {
        let cfg = parse_hf_config(&cfg_bytes);
        println!("\nArchitecture");
        println!("  Type:         {}", cfg.model_type);
        if !cfg.architectures.is_empty() {
            println!("  Classes:      {}", cfg.architectures.join(", "));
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

    if let Some(method) = quant_method(&file) {
        println!("\nQuantization");
        println!("  Method:       {method}");
    }
    Ok(())
}

/// `mantle list-models`.
pub fn run_list_models(mut args: ListModelsArgs) -> Result<(), Box<dyn std::error::Error>> {
    args.models_path = crate::either(
        "list-models",
        args.models_path_pos.take(),
        args.models_path.take(),
        "models-path",
    )
    .map_err(Exit)?;
    let Some(dir) = models_dir(args.models_path.as_deref()) else {
        return Err(Exit(
            "error: --models-path is required unless MANTLE_MODELS_DIR is set".into(),
        )
        .into());
    };
    let models = discover_mcf_models(&dir).map_err(|e| Exit(format!("error: {e}")))?;
    if models.is_empty() {
        eprintln!("models: no models found in {}", dir.display());
        return Ok(());
    }
    let mut table = Table::new(&["NAME", "SIZE", "ARCH", "QUANT"]);
    for path in &models {
        let name = path
            .file_name()
            .map(|n| n.to_string_lossy().into_owned())
            .unwrap_or_default();
        let Ok(stat) = std::fs::metadata(path) else {
            table.add_row(vec![name, "?".into(), "?".into(), "?".into()]);
            continue;
        };
        let size = format_model_size(stat.len());
        let (arch, quant) = match File::map(path) {
            Ok(file) => {
                let arch = read_section(&file, SectionType::HF_CONFIG_JSON)
                    .map(|bytes| parse_hf_config(&bytes).model_type)
                    .unwrap_or_default();
                let quant = quant_method(&file).unwrap_or_else(|| "none".into());
                (arch, quant)
            }
            Err(_) => (String::new(), "none".into()),
        };
        table.add_row(vec![name, size, arch, quant]);
    }
    // Go prints the table (already newline-terminated) with Println, which
    // leaves one blank line before the count.
    println!("{}", table.render());
    println!("{} model(s) found", models.len());
    Ok(())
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

/// Shared by tests: a model's architecture string as `list-models` prints it.
#[cfg(test)]
fn arch_of(path: &std::path::Path) -> String {
    File::map(path)
        .and_then(|file| read_section(&file, SectionType::HF_CONFIG_JSON))
        .map(|bytes| parse_hf_config(&bytes).model_type)
        .unwrap_or_default()
}

#[cfg(test)]
mod tests {
    use super::*;

    fn model_dir() -> std::path::PathBuf {
        std::env::var_os("MANTLE_MCF_DIR")
            .map(std::path::PathBuf::from)
            .unwrap_or_else(|| std::path::PathBuf::from("/work/models/mcf"))
    }

    #[test]
    fn quant_method_names_the_family() {
        let path = model_dir().join("Qwen3-0.6B.k4.mcf");
        if !path.exists() {
            mantle_testkit::skip!("skip: {} not present", path.display());
            return;
        }
        let file = File::map(&path).expect("map");
        assert_eq!(quant_method(&file).as_deref(), Some("k4"));
        assert_eq!(arch_of(&path), "qwen3");
    }
}
