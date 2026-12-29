//! What each model in the models directory is, read from container headers.
//!
//! Files that differ only by a quantisation suffix (`x.mcf`, `x.k4.mcf`,
//! `x.q8.mcf`) form one family. Choosing between them is the user's call, so
//! the picker shows what tells them apart: size, quantisation and whether the
//! weights plus the KV cache fit in memory.

use std::io::{BufRead, Write};
use std::path::{Path, PathBuf};

use mcf::{File, QuantInfo, SectionType};

use crate::inspect::{HfConfigSummary, dtype_name, parse_hf_config};

/// One model file and what its headers say about it.
#[derive(Clone, Debug, Default)]
pub struct ModelInfo {
    pub path: PathBuf,
    /// File name without `.mcf`, which `run` accepts in place of the path.
    pub name: String,
    pub family: String,
    pub size: u64,
    pub arch: String,
    pub quant: String,
    pub thinks: bool,
    pub vision: bool,
    pub audio: bool,
    pub is_drafter: bool,
    /// The model's own context limit, 0 when the config does not say.
    pub max_context: u64,
    /// KV cache bytes per token at f32, an upper bound for hybrid models
    /// whose recurrent layers keep no per-token cache.
    pub kv_bytes_per_token: u64,
}

impl ModelInfo {
    /// Weights plus the KV cache at `context` tokens (0 means the model
    /// maximum).
    pub fn memory_needed(&self, context: usize) -> u64 {
        let tokens = match (context as u64, self.max_context) {
            (0, max) => max,
            (requested, 0) => requested,
            (requested, max) => requested.min(max),
        };
        self.size
            .saturating_add(tokens.saturating_mul(self.kv_bytes_per_token))
    }
}

/// A file name without `.mcf` (and without any `-00001-of-0000N` split suffix).
pub fn model_name(path: &Path) -> String {
    let name = path
        .file_name()
        .unwrap_or(path.as_os_str())
        .to_string_lossy()
        .into_owned();
    if let Some((stem, _, _)) = mcf::parse_split_shard_name(&name) {
        return stem.to_string();
    }
    match name.len().checked_sub(4) {
        Some(cut) if name[cut..].eq_ignore_ascii_case(".mcf") => name[..cut].to_string(),
        _ => name,
    }
}

/// The quantisation suffix of a model name: a last dot segment that identifies
/// a quantisation scheme or recipe (`k4`, `q8`, `uq4`, `k4m`, `bf16`, `mixed`,
/// `nq4-32`, `nq4-32-q8`, `nq4-32-gptq`, `tq-128`, `nvfp4-nq4-q8`, etc.).
/// Version numbers such as `Qwen3-0.6B` or `granite-4.2-3b` start with a digit
/// after the dot and are kept intact.
pub fn quant_suffix(name: &str) -> Option<&str> {
    let (_, last) = name.rsplit_once('.')?;
    if !last.chars().next().is_some_and(|c| c.is_ascii_alphabetic()) {
        return None;
    }
    if last.eq_ignore_ascii_case("mixed") || last.eq_ignore_ascii_case("quant") {
        return Some(last);
    }
    if !last.chars().any(|c| c.is_ascii_digit()) {
        return None;
    }
    if !last.contains('-') {
        let short = last.len() <= 5 && last.chars().all(|c| c.is_ascii_alphanumeric());
        return short.then_some(last);
    }
    let mut parts = last.split('-');
    let head = parts.next()?.to_ascii_lowercase();
    let valid_parts = last
        .split('-')
        .all(|p| !p.is_empty() && p.chars().all(|c| c.is_ascii_alphanumeric()));
    if !valid_parts {
        return None;
    }
    let is_quant_head = matches!(
        head.as_str(),
        "tq" | "bf16" | "f16" | "f32" | "fp8" | "int4" | "int8" | "nvfp4" | "mxfp8"
    ) || ((head.starts_with('k')
        || head.starts_with('q')
        || head.starts_with("nq")
        || head.starts_with("gq")
        || head.starts_with("uq")
        || head.starts_with("tc"))
        && head.len() <= 5
        && head.chars().any(|c| c.is_ascii_digit()));
    is_quant_head.then_some(last)
}

/// A model name without its quantisation suffix.
pub fn family_of(name: &str) -> &str {
    match quant_suffix(name) {
        Some(suffix) => &name[..name.len() - suffix.len() - 1],
        None => name,
    }
}

fn read_section(file: &File, ty: SectionType) -> Vec<u8> {
    file.read_metadata_section(ty)
        .ok()
        .flatten()
        .unwrap_or_default()
}

/// The first quantisation record's method name, if the section parses.
pub fn quant_method(file: &File) -> Option<String> {
    let bytes = read_section(file, SectionType::QUANT_INFO);
    let info = QuantInfo::parse(&bytes).ok()?;
    if info.count() == 0 {
        return None;
    }
    Some(dtype_name(u16::from(info.record(0).ok()?.method)))
}

/// Whether a chat template has a thinking mode.
fn template_thinks(template: &str) -> bool {
    ["<think>", "enable_thinking", "reasoning_effort"]
        .iter()
        .any(|marker| template.contains(marker))
        || mantle_app::template::display_tags(template)
            .thinking_open
            .is_some()
}

fn file_info(path: &Path, size: u64) -> ModelInfo {
    let name = model_name(path);
    ModelInfo {
        path: path.to_path_buf(),
        family: family_of(&name).to_string(),
        quant: quant_suffix(&name).unwrap_or("full").to_string(),
        size,
        name,
        ..ModelInfo::default()
    }
}

pub fn describe(path: &Path) -> ModelInfo {
    let Ok(file) = File::open(path) else {
        return file_info(path, std::fs::metadata(path).map(|m| m.len()).unwrap_or(0));
    };
    let hf_bytes = read_section(&file, SectionType::HF_CONFIG_JSON);
    let (mut info, _) = describe_open(path, &file, &hf_bytes);
    if quant_suffix(&info.name).is_none()
        && let Some(method) = quant_method(&file)
    {
        info.quant = method;
    }
    info
}

/// True when the HF metadata identifies a speculative draft checkpoint
/// (`DSpark`, `DFlash`, or `DSpine`), which must be paired with a target
/// model via `--draft-model` or a profile rather than served standalone.
pub fn is_drafter_hf_config(hf: &HfConfigSummary) -> bool {
    let has_marker = |raw: &str| {
        let lower = raw.to_ascii_lowercase();
        lower.contains("dspark") || lower.contains("dflash") || lower.contains("dspine")
    };
    has_marker(&hf.model_type)
        || has_marker(&hf.text_model_type)
        || hf.architectures.iter().any(|arch| has_marker(arch))
}

/// True when `path` opens as an `.mcf` container whose HF config marks it as
/// a speculative draft model. Returns `false` if the file cannot be inspected.
pub fn is_drafter_file(path: &Path) -> bool {
    let Ok(file) = File::open(path) else {
        return false;
    };
    let hf_bytes = read_section(&file, SectionType::HF_CONFIG_JSON);
    if hf_bytes.is_empty() {
        return false;
    }
    is_drafter_hf_config(&parse_hf_config(&hf_bytes))
}

pub fn describe_open(path: &Path, file: &File, hf_bytes: &[u8]) -> (ModelInfo, HfConfigSummary) {
    let total_size = match mcf::read_split_manifest(file) {
        Ok(Some(manifest)) if manifest.is_primary() => manifest
            .shards
            .iter()
            .skip(1)
            .fold(file.len(), |acc, s| acc.saturating_add(s.file_size)),
        _ => file.len(),
    };
    let mut info = file_info(path, total_size);
    let hf = parse_hf_config(hf_bytes);
    info.arch = crate::text::sanitize_terminal(&hf.model_type, false).into_owned();
    info.vision = hf.has_vision;
    info.audio = hf.has_audio || file.section(SectionType::AUDIO_TOKENIZER).is_some();
    info.is_drafter = is_drafter_hf_config(&hf);
    info.max_context = u64::try_from(hf.max_position).unwrap_or(0);
    let head_dim = match hf.head_dim {
        0 if hf.head_count > 0 => hf.hidden_size / hf.head_count,
        dim => dim,
    };
    info.kv_bytes_per_token = u64::try_from(hf.num_layers)
        .ok()
        .and_then(|l| l.checked_mul(u64::try_from(hf.kv_heads).ok()?))
        .and_then(|v| v.checked_mul(u64::try_from(head_dim).ok()?))
        .and_then(|v| v.checked_mul(8))
        .unwrap_or(0);
    let tok_cfg: serde_json::Value =
        serde_json::from_slice(&read_section(file, SectionType::TOKENIZER_CONFIG_JSON))
            .unwrap_or_default();
    info.thinks = tok_cfg
        .get("chat_template")
        .and_then(serde_json::Value::as_str)
        .is_some_and(template_thinks);
    (info, hf)
}

/// Short capability labels, for example `thinks · vision`.
pub fn capabilities(info: &ModelInfo) -> String {
    let mut caps = Vec::new();
    if info.thinks {
        caps.push("thinks");
    }
    if info.vision {
        caps.push("vision");
    }
    if info.audio {
        caps.push("audio");
    }
    caps.join(" · ")
}

/// Memory the OS can hand out now, from `/proc/meminfo`.
#[cfg(target_os = "linux")]
pub fn available_memory() -> Option<u64> {
    let text = std::fs::read_to_string("/proc/meminfo").ok()?;
    let line = text
        .lines()
        .find(|line| line.starts_with("MemAvailable:"))?;
    let kib: u64 = line.split_whitespace().nth(1)?.parse().ok()?;
    Some(kib * 1024)
}

#[cfg(windows)]
pub fn available_memory() -> Option<u64> {
    use windows_sys::Win32::System::SystemInformation::{GlobalMemoryStatusEx, MEMORYSTATUSEX};
    let mut status = MEMORYSTATUSEX {
        dwLength: size_of::<MEMORYSTATUSEX>() as u32,
        ..Default::default()
    };
    // SAFETY: the buffer has the advertised size; only use it on success.
    (unsafe { GlobalMemoryStatusEx(&mut status) } != 0).then_some(status.ullAvailPhys)
}

#[cfg(not(any(target_os = "linux", windows)))]
pub fn available_memory() -> Option<u64> {
    None
}

/// `✓` when the model fits in `available`, else what it needs.
pub fn fit_label(info: &ModelInfo, context: usize, available: Option<u64>) -> String {
    let Some(available) = available else {
        return String::new();
    };
    let needed = info.memory_needed(context);
    if needed <= available {
        "✓ fits".to_string()
    } else {
        format!("✗ needs {}", crate::human::bytes(needed))
    }
}

/// The models grouped by family, families and variants sorted by name
/// without regard to case.
pub fn families(mut models: Vec<ModelInfo>) -> Vec<Vec<ModelInfo>> {
    models.sort_by_cached_key(|model| (model.family.to_lowercase(), model.name.to_lowercase()));
    let mut groups: Vec<Vec<ModelInfo>> = Vec::new();
    for info in models {
        match groups.last_mut() {
            Some(group) if group[0].family == info.family => group.push(info),
            _ => groups.push(vec![info]),
        }
    }
    groups
}

/// What the user picked.
#[derive(Debug, PartialEq, Eq)]
pub enum Choice {
    One(usize),
    All,
}

/// A numbered menu. `rows` are pre-formatted lines. Enter takes `default`;
/// `a` takes every row when `allow_all`; a name picks by `names`.
pub struct Menu<'a> {
    pub title: &'a str,
    pub rows: &'a [String],
    pub names: &'a [String],
    pub default: Option<usize>,
    pub allow_all: bool,
}

impl Menu<'_> {
    /// Shows the menu on `out` and reads choices from `input` until one is
    /// valid. End of input or `q` cancels.
    pub fn choose(&self, input: &mut impl BufRead, out: &mut impl Write) -> Result<Choice, String> {
        let io = |err: std::io::Error| err.to_string();
        writeln!(out, "{}", self.title).map_err(io)?;
        for (i, row) in self.rows.iter().enumerate() {
            let mark = if self.default == Some(i) { "*" } else { " " };
            writeln!(out, " {mark}{:>2}  {row}", i + 1).map_err(io)?;
        }
        if self.allow_all {
            writeln!(out, "    a  all {}, one after another", self.rows.len()).map_err(io)?;
        }
        let mut hint = format!("1-{}", self.rows.len());
        if self.allow_all {
            hint.push_str(", a");
        }
        if let Some(default) = self.default {
            hint.push_str(&format!(", Enter for {}", self.names[default]));
        }
        loop {
            write!(out, "Choose [{hint}]: ").map_err(io)?;
            out.flush().map_err(io)?;
            let mut line = String::new();
            if input.read_line(&mut line).map_err(io)? == 0 {
                return Err("no model chosen".to_string());
            }
            let answer = line.trim();
            if answer.is_empty() {
                if let Some(default) = self.default {
                    return Ok(Choice::One(default));
                }
                continue;
            }
            if answer.eq_ignore_ascii_case("q") {
                return Err("no model chosen".to_string());
            }
            if self.allow_all && answer.eq_ignore_ascii_case("a") {
                return Ok(Choice::All);
            }
            let picked = match answer.parse::<usize>() {
                Ok(n) => n.checked_sub(1).filter(|&i| i < self.rows.len()),
                Err(_) => self
                    .names
                    .iter()
                    .position(|name| name.eq_ignore_ascii_case(answer)),
            };
            if let Some(i) = picked {
                return Ok(Choice::One(i));
            }
        }
    }
}

/// One menu row per variant: name, size, quantisation, fit.
pub fn variant_rows(variants: &[ModelInfo], context: usize, available: Option<u64>) -> Vec<String> {
    let width = variants.iter().map(|v| v.name.len()).max().unwrap_or(0);
    let quant_width = variants.iter().map(|v| v.quant.len()).max().unwrap_or(0);
    variants
        .iter()
        .map(|v| {
            let line = format!(
                "{:<width$}  {:>8}  {:<quant_width$}  {}",
                v.name,
                crate::human::bytes(v.size),
                v.quant,
                fit_label(v, context, available)
            );
            line.trim_end().to_string()
        })
        .collect()
}

/// One menu row per family: name, variant count, size range, capabilities.
pub fn family_rows(groups: &[Vec<ModelInfo>]) -> Vec<String> {
    let sizes: Vec<String> = groups
        .iter()
        .map(|group| {
            let smallest = group.iter().map(|v| v.size).min().unwrap_or(0);
            let largest = group.iter().map(|v| v.size).max().unwrap_or(0);
            match smallest == largest {
                true => crate::human::bytes(smallest),
                false => format!(
                    "{}–{}",
                    crate::human::bytes(smallest),
                    crate::human::bytes(largest)
                ),
            }
        })
        .collect();
    let width = groups.iter().map(|g| g[0].family.len()).max().unwrap_or(0);
    let size_width = sizes.iter().map(|s| s.chars().count()).max().unwrap_or(0);
    groups
        .iter()
        .zip(&sizes)
        .map(|(group, size)| {
            let variants = match group.len() {
                1 => "1 variant ".to_string(),
                n => format!("{n} variants"),
            };
            let pad = size_width - size.chars().count();
            let line = format!(
                "{:<width$}  {variants}  {}{size}  {}",
                group[0].family,
                " ".repeat(pad),
                capabilities(&group[0])
            );
            line.trim_end().to_string()
        })
        .collect()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_quant_suffix_is_a_letter_led_segment_with_a_digit() {
        assert_eq!(quant_suffix("granite-4.2-3b.k4"), Some("k4"));
        assert_eq!(quant_suffix("gemma-3-270m-it.uq8"), Some("uq8"));
        assert_eq!(quant_suffix("MiniCPM5-2B-DSpark.k4m"), Some("k4m"));
        assert_eq!(quant_suffix("granite-4.2-3b"), None, "a version dot");
        assert_eq!(quant_suffix("Qwen3-0.6B"), None, "a digit-led segment");
        assert_eq!(quant_suffix("LFM2.5-1.2B-Instruct"), None);
        assert_eq!(quant_suffix("plain"), None);
    }

    #[test]
    fn variants_share_a_family() {
        assert_eq!(family_of("granite-4.2-3b.k4"), "granite-4.2-3b");
        assert_eq!(family_of("granite-4.2-3b"), "granite-4.2-3b");
        assert_eq!(family_of("granite-4.2-3b.nq4-32-q8"), "granite-4.2-3b");
        assert_eq!(family_of("granite-4.2-3b.nq4-32-gptq"), "granite-4.2-3b");
        assert_eq!(family_of("granite-4.2-3b.tq-128"), "granite-4.2-3b");
        assert_eq!(family_of("d1-2B.nq4-32-q8"), "d1-2B");
        assert_eq!(family_of("Inkling-2-Mini.nvfp4-tq64-q8"), "Inkling-2-Mini");
        assert_eq!(family_of("LFM2.5-8B-A1B.mixed"), "LFM2.5-8B-A1B");
        assert_eq!(family_of("Qwen4-35B-A3B.nq4-32-q8-plenq4"), "Qwen4-35B-A3B");
        assert_eq!(family_of("Qwen3-0.6B.q8"), "Qwen3-0.6B");
        assert_eq!(family_of("Qwen3-0.6B"), "Qwen3-0.6B");
        assert_eq!(family_of("Supra2.5-Pro-Instruct"), "Supra2.5-Pro-Instruct");
        assert_eq!(
            family_of("NVIDIA-Nemotron-3.5-Bolt-E4B-BF16"),
            "NVIDIA-Nemotron-3.5-Bolt-E4B-BF16"
        );
    }

    #[test]
    fn model_names_drop_the_extension_in_any_case() {
        assert_eq!(model_name(Path::new("/m/a.k4.mcf")), "a.k4");
        assert_eq!(model_name(Path::new("/m/b.MCF")), "b");
        assert_eq!(model_name(Path::new("/m/c.bin")), "c.bin");
    }

    fn info(name: &str, size: u64) -> ModelInfo {
        ModelInfo {
            path: PathBuf::from(format!("/m/{name}.mcf")),
            name: name.to_string(),
            family: family_of(name).to_string(),
            size,
            ..ModelInfo::default()
        }
    }

    #[test]
    fn families_group_variants_and_sort_without_case() {
        let models = [
            info("zeta.k4", 1),
            info("Alpha", 3),
            info("zeta", 2),
            info("beta.q8", 4),
        ];
        let names: Vec<Vec<String>> = families(models.into())
            .iter()
            .map(|g| g.iter().map(|m| m.name.clone()).collect())
            .collect();
        assert_eq!(
            names,
            [vec!["Alpha"], vec!["beta.q8"], vec!["zeta", "zeta.k4"]]
        );
    }

    #[test]
    fn memory_counts_the_kv_cache_at_the_capped_context() {
        let mut model = info("m", 1000);
        model.kv_bytes_per_token = 10;
        model.max_context = 100;
        assert_eq!(model.memory_needed(50), 1500);
        assert_eq!(
            model.memory_needed(500),
            2000,
            "capped at the model maximum"
        );
        assert_eq!(model.memory_needed(0), 2000, "0 means the model maximum");
        assert_eq!(fit_label(&model, 50, Some(1500)), "✓ fits");
        assert!(fit_label(&model, 50, Some(1499)).starts_with("✗ needs"));
        assert_eq!(fit_label(&model, 50, None), "");
    }

    fn menu_names() -> (Vec<String>, Vec<String>) {
        let names = vec!["a".to_string(), "b".to_string()];
        (names.clone(), names)
    }

    #[test]
    fn the_menu_takes_a_number_a_name_all_or_the_default() {
        let (rows, names) = menu_names();
        let menu = Menu {
            title: "pick",
            rows: &rows,
            names: &names,
            default: Some(1),
            allow_all: true,
        };
        let mut out = Vec::new();
        assert_eq!(
            menu.choose(&mut "9\nzz\n1\n".as_bytes(), &mut out),
            Ok(Choice::One(0))
        );
        let shown = String::from_utf8(out).unwrap();
        assert!(shown.contains(" * 2  b"), "{shown}");
        assert!(shown.contains("a  all 2"), "{shown}");
        assert_eq!(shown.matches("Choose [1-2, a, Enter for b]: ").count(), 3);
        assert_eq!(
            menu.choose(&mut "B\n".as_bytes(), &mut Vec::new()),
            Ok(Choice::One(1))
        );
        assert_eq!(
            menu.choose(&mut "\n".as_bytes(), &mut Vec::new()),
            Ok(Choice::One(1))
        );
        assert_eq!(
            menu.choose(&mut "a\n".as_bytes(), &mut Vec::new()),
            Ok(Choice::All)
        );
        assert!(menu.choose(&mut "q\n".as_bytes(), &mut Vec::new()).is_err());
        assert!(menu.choose(&mut "".as_bytes(), &mut Vec::new()).is_err());
    }

    #[test]
    fn without_all_or_a_default_those_answers_ask_again() {
        let rows = vec!["x".to_string(), "y".to_string()];
        let menu = Menu {
            title: "pick",
            rows: &rows,
            names: &rows,
            default: None,
            allow_all: false,
        };
        assert_eq!(
            menu.choose(&mut "a\n\n2\n".as_bytes(), &mut Vec::new()),
            Ok(Choice::One(1))
        );
        assert_eq!(
            menu.choose(&mut "\n2\n".as_bytes(), &mut Vec::new()),
            Ok(Choice::One(1))
        );
    }

    #[test]
    fn describe_open_normalizes_mistral5_params_json() {
        let dir =
            std::env::temp_dir().join(format!("mantle-catalog-mistral5-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).expect("mkdir");
        let path = dir.join("Mistral-5-Nano.mcf");
        let raw = include_bytes!("../../testdata/mistral5/params-nano.json");
        {
            let out = std::fs::File::create(&path).expect("create");
            let mut writer = mcf::Writer::new(out).expect("writer");
            writer
                .write_section(SectionType::HF_CONFIG_JSON, 1, raw)
                .expect("config");
            writer.finalise().expect("finalise");
        }
        let file = File::open(&path).expect("open mcf");
        let (info, hf) = describe_open(&path, &file, raw);
        assert_eq!(info.arch, "mistral_large5");
        assert!(info.vision);
        assert!(!info.audio);
        assert_eq!(info.max_context, 1_048_576);
        assert_eq!(info.kv_bytes_per_token, 40 * 256 * 8);
        assert_eq!(hf.model_type, "mistral_large5");
        assert_eq!(hf.hidden_size, 3072);
        assert_eq!(hf.num_layers, 40);
        assert!(hf.has_vision);
        assert!(!info.is_drafter);
        std::fs::remove_dir_all(&dir).ok();
    }

    #[test]
    fn drafter_detection_matches_dflash_dspine_and_dspark_only() {
        for raw in [
            br#"{"architectures":["DFlash2DraftModel"],"model_type":"dflash2"}"#.as_slice(),
            br#"{"architectures":["Qwen4DSpine2DraftModel"],"model_type":"qwen4_dspine2"}"#,
            br#"{"architectures":["Qwen3DSparkModel"],"model_type":"dspark"}"#,
            br#"{"text_config":{"model_type":"qwen3_dflash"}}"#,
        ] {
            let hf = parse_hf_config(raw);
            assert!(
                is_drafter_hf_config(&hf),
                "{}",
                String::from_utf8_lossy(raw)
            );
        }
        let regular =
            parse_hf_config(br#"{"architectures":["Qwen3ForCausalLM"],"model_type":"qwen3_moe"}"#);
        assert!(!is_drafter_hf_config(&regular));
    }
}
