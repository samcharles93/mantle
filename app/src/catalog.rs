//! What each model in the models directory is, read from container headers.
//!
//! Family identity and quantisation come from the container's own metadata
//! sections (`MODEL_INFO`, provenance, `QUANT_INFO`, and `TENSOR_INDEX`),
//! never from string-parsing filenames.

use std::collections::BTreeMap;
use std::io::{BufRead, Write};
use std::path::{Path, PathBuf};

use mcf::{DType, File, Provenance, QuantInfo, SectionType, TensorIndex};

use crate::inspect::{HfConfigSummary, dtype_name, parse_hf_config};

/// One model file and what its headers say about it.
#[derive(Clone, Debug, Default)]
pub struct ModelInfo {
    pub path: PathBuf,
    /// Container-derived model name, which `run` accepts in place of the path.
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
/// Used only as a fallback for containers with no `MODEL_INFO` metadata.
fn file_stem_name(path: &Path) -> String {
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

fn read_section(file: &File, ty: SectionType) -> Vec<u8> {
    file.read_metadata_section(ty)
        .ok()
        .flatten()
        .unwrap_or_default()
}

fn read_model_info(file: &File) -> Option<mcf::ModelInfo> {
    let bytes = read_section(file, SectionType::MODEL_INFO);
    if bytes.is_empty() {
        return None;
    }
    mcf::decode_model_info(&bytes).ok()
}

fn clean_metadata(value: &str) -> Option<String> {
    let clean = crate::text::sanitize_terminal(value, false).into_owned();
    (!clean.is_empty()).then_some(clean)
}

fn is_commit_hash(value: &str) -> bool {
    value.len() == 40 && value.bytes().all(|b| b.is_ascii_hexdigit())
}

fn family_from_model_info(info: &mcf::ModelInfo) -> Option<String> {
    // Older packs of Hugging Face cache snapshots recorded the commit SHA as
    // model_name; skip 40-char hex hashes so callers fall back to base_model
    // or the container filename.
    for candidate in [&info.model_name, &info.base_model] {
        if let Some(clean) = clean_metadata(candidate)
            && !is_commit_hash(&clean)
        {
            return Some(clean);
        }
    }
    None
}

/// The user-facing variant name: family plus the quantisation label read from
/// the container. Unquantised containers keep the bare family name.
fn variant_name(family: &str, quant: &str) -> String {
    if quant.is_empty() || quant == "full" || quant == "unknown" {
        family.to_string()
    } else {
        format!("{family}.{quant}")
    }
}

/// The model name `run`, `serve`, and profiles use. It comes from `MODEL_INFO`
/// and the container's quantisation metadata; the filename is only a fallback
/// for containers without `MODEL_INFO`.
pub fn model_name(path: &Path) -> String {
    let fallback = file_stem_name(path);
    let Ok(file) = File::open(path) else {
        return fallback;
    };
    let Some(info) = read_model_info(&file) else {
        return fallback;
    };
    let Some(family) = family_from_model_info(&info) else {
        return fallback;
    };
    variant_name(&family, &container_quant_label(&file))
}

fn format_ranked_dtypes(counts: BTreeMap<String, u64>) -> Option<String> {
    if counts.is_empty() {
        return None;
    }
    let mut ranked: Vec<(String, u64)> = counts.into_iter().collect();
    ranked.sort_by(|a, b| b.1.cmp(&a.1).then_with(|| a.0.cmp(&b.0)));
    Some(
        ranked
            .into_iter()
            .map(|(name, _)| name)
            .collect::<Vec<_>>()
            .join("+"),
    )
}

fn is_unquantized_dtype(dtype: DType) -> bool {
    dtype == DType::UNKNOWN || dtype.element_size().is_some()
}

/// Summarises quantised weight dtypes from `TENSOR_INDEX`, preferring 2D+
/// weight tensors so 1D norm/bias vectors do not dominate the label.
fn tensor_index_quant(file: &File) -> Option<String> {
    let bytes = read_section(file, SectionType::TENSOR_INDEX);
    if bytes.is_empty() {
        return None;
    }
    let index = TensorIndex::parse(&bytes).ok()?;
    let mut matrix_bytes: BTreeMap<String, u64> = BTreeMap::new();
    let mut any_bytes: BTreeMap<String, u64> = BTreeMap::new();
    for i in 0..index.count() {
        let Ok(entry) = index.entry(i) else {
            continue;
        };
        if is_unquantized_dtype(entry.dtype) {
            continue;
        }
        let label = dtype_name(entry.dtype.0);
        let weight = entry.data_size.max(1);
        *any_bytes.entry(label.clone()).or_default() += weight;
        if entry.rank >= 2 {
            *matrix_bytes.entry(label).or_default() += weight;
        }
    }
    let counts = if !matrix_bytes.is_empty() {
        matrix_bytes
    } else {
        any_bytes
    };
    format_ranked_dtypes(counts)
}

/// Quantisation summary read strictly from container metadata: `QUANT_INFO`
/// methods, then provenance `quant_method`, then any quantised weight dtypes
/// in `TENSOR_INDEX`. Returns `None` for unquantised containers.
pub fn quant_method(file: &File) -> Option<String> {
    let bytes = read_section(file, SectionType::QUANT_INFO);
    if !bytes.is_empty()
        && let Ok(info) = QuantInfo::parse(&bytes)
        && info.count() > 0
    {
        let mut counts: BTreeMap<String, u64> = BTreeMap::new();
        for i in 0..info.count() {
            if let Ok(rec) = info.record(i) {
                *counts.entry(dtype_name(u16::from(rec.method))).or_default() += 1;
            }
        }
        if let Some(summary) = format_ranked_dtypes(counts) {
            return Some(summary);
        }
    }
    if let Ok(Some(bytes)) = mcf::read_aux_entry_bytes(file, mcf::PROVENANCE_ENTRY_NAME)
        && let Ok(prov) = serde_json::from_slice::<Provenance>(&bytes)
        && let Some(method) = prov.quant_method
    {
        let clean = crate::text::sanitize_terminal(method.trim(), false).into_owned();
        if !clean.is_empty() && !clean.eq_ignore_ascii_case("keep") {
            return Some(clean);
        }
    }
    tensor_index_quant(file)
}

fn container_quant_label(file: &File) -> String {
    quant_method(file).unwrap_or_else(|| "full".to_string())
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
    let name = file_stem_name(path);
    ModelInfo {
        path: path.to_path_buf(),
        family: name.clone(),
        quant: "unknown".to_string(),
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
    let (info, _) = describe_open(path, &file, &hf_bytes);
    info
}

/// Legacy fallback for containers written before `MODEL_INFO` carried a
/// typed role. Matches only the exact architecture tags and model types of
/// known drafters, never arbitrary substrings.
pub fn is_drafter_hf_config(hf: &HfConfigSummary) -> bool {
    const ARCHITECTURES: &[&str] = &[
        "Qwen3DSparkModel",
        "DFlash2DraftModel",
        "Qwen4DSpine2DraftModel",
    ];
    const MODEL_TYPES: &[&str] = &["dspark", "dflash2", "qwen3_dflash", "qwen4_dspine2"];
    hf.architectures
        .iter()
        .any(|arch| ARCHITECTURES.contains(&arch.as_str()))
        || MODEL_TYPES.contains(&hf.model_type.as_str())
        || MODEL_TYPES.contains(&hf.text_model_type.as_str())
}

/// Declared role from `MODEL_INFO`, or `None` for legacy containers.
pub fn model_role(file: &File) -> Option<mcf::ModelRole> {
    read_model_info(file)?.model_role()
}

/// Declared drafter architecture from `MODEL_INFO`, or `None` when the
/// container does not declare one.
pub fn declared_drafter_arch(file: &File) -> Option<mcf::DrafterArch> {
    read_model_info(file)?.drafter_arch()
}

/// True when `path` opens as an `.mcf` container whose `MODEL_INFO` declares
/// the drafter role. Legacy containers fall back to exact HF architecture
/// tags. Returns `false` if the file cannot be inspected.
pub fn is_drafter_file(path: &Path) -> bool {
    let Ok(file) = File::open(path) else {
        return false;
    };
    if let Some(role) = model_role(&file) {
        return role == mcf::ModelRole::Drafter;
    }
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
    let model_info = read_model_info(file);
    info.quant = container_quant_label(file);
    if let Some(model_info) = &model_info
        && let Some(family) = family_from_model_info(model_info)
    {
        info.family = family;
        info.name = variant_name(&info.family, &info.quant);
    }
    let hf = parse_hf_config(hf_bytes);
    info.arch = crate::text::sanitize_terminal(&hf.model_type, false).into_owned();
    info.vision = hf.has_vision;
    info.audio = hf.has_audio || file.section(SectionType::AUDIO_TOKENIZER).is_some();
    info.is_drafter = match model_info.as_ref().and_then(mcf::ModelInfo::model_role) {
        Some(mcf::ModelRole::Drafter) => true,
        Some(mcf::ModelRole::Target) => false,
        None => is_drafter_hf_config(&hf),
    };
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

/// Returns one display label per entry in `variants`. Whenever two variants in
/// the same family share the same derived `info.name` (for example two
/// quantisation recipes that both summarise to `q8+nq4-32`), every variant in
/// that family falls back to its container filename stem (unless the stem is a
/// 40-character commit hash) so sibling rows stay distinguishable and uniform.
pub fn display_variant_names(variants: &[ModelInfo]) -> Vec<String> {
    let mut name_counts: std::collections::HashMap<String, usize> =
        std::collections::HashMap::new();
    for v in variants {
        *name_counts.entry(v.name.to_lowercase()).or_default() += 1;
    }
    let mut colliding_families: std::collections::HashSet<String> =
        std::collections::HashSet::new();
    for v in variants {
        if name_counts
            .get(&v.name.to_lowercase())
            .copied()
            .unwrap_or(0)
            > 1
        {
            colliding_families.insert(v.family.to_lowercase());
        }
    }
    variants
        .iter()
        .map(|v| {
            if colliding_families.contains(&v.family.to_lowercase()) {
                let stem = file_stem_name(&v.path);
                if !stem.is_empty() && !is_commit_hash(&stem) {
                    return stem;
                }
            }
            v.name.clone()
        })
        .collect()
}

/// One menu row per variant: name, size, quantisation, fit.
pub fn variant_rows(variants: &[ModelInfo], context: usize, available: Option<u64>) -> Vec<String> {
    let labels = display_variant_names(variants);
    let width = labels.iter().map(|s| s.chars().count()).max().unwrap_or(0);
    let quant_width = variants.iter().map(|v| v.quant.len()).max().unwrap_or(0);
    variants
        .iter()
        .zip(labels)
        .map(|(v, label)| {
            let pad = width.saturating_sub(label.chars().count());
            let line = format!(
                "{label}{}  {:>8}  {:<quant_width$}  {}",
                " ".repeat(pad),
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

/// Relative path display for a model file against an optional base directory,
/// normalised with `/` separators and sanitised for terminal output.
pub fn relative_display(path: &Path, base: Option<&Path>) -> String {
    let raw = match base.and_then(|dir| path.strip_prefix(dir).ok()) {
        Some(rel) if !rel.as_os_str().is_empty() => rel.to_string_lossy().into_owned(),
        _ => path
            .file_name()
            .unwrap_or(path.as_os_str())
            .to_string_lossy()
            .into_owned(),
    };
    let normalised = raw.replace('\\', "/");
    crate::text::sanitize_terminal(&normalised, false).into_owned()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn describe_reads_family_and_quant_from_container_metadata_not_filenames() {
        let dir = std::env::temp_dir().join(format!("mantle-catalog-meta-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).expect("mkdir");

        let mi = mcf::encode_model_info(&mcf::ModelInfo {
            model_name: "Inkling-2-Mini".into(),
            ..mcf::ModelInfo::default()
        })
        .expect("encode model_info");

        // Variant 1: arbitrary filename, provenance quant_method wins over filename.
        let p1 = dir.join("arbitrary-alpha-experiment.mcf");
        {
            let mut w = mcf::Writer::new(std::fs::File::create(&p1).expect("create")).expect("w");
            w.write_section(SectionType::MODEL_INFO, 1, &mi)
                .expect("model_info");
            let provenance = serde_json::to_vec(&Provenance {
                quant_method: Some("custom-recipe-v9".into()),
                ..Provenance::default()
            })
            .expect("provenance json");
            let aux = mcf::encode_aux_data(&[mcf::AuxEntryRecord {
                name: mcf::PROVENANCE_ENTRY_NAME.to_string(),
                kind: mcf::AuxKind::Json,
                payload: provenance,
            }])
            .expect("aux");
            w.write_section(SectionType::AUX_DATA, 1, &aux)
                .expect("aux");
            w.finalise().expect("finalise");
        }

        // Variant 2: unrelated filename, QUANT_INFO drives multi-method quant summary.
        let p2 = dir.join("completely-unrelated-name.mcf");
        {
            let mut w = mcf::Writer::new(std::fs::File::create(&p2).expect("create")).expect("w");
            w.write_section(SectionType::MODEL_INFO, 1, &mi)
                .expect("model_info");
            let qbytes = mcf::encode_quant_info_section(&[
                mcf::QuantRecord {
                    tensor_index: 0,
                    method: mcf::nq_dtype(32).expect("nq4-32").0 as u8,
                    domain: 0,
                    block_size: 32,
                    super_size: 0,
                    min_clip: 0.0,
                    max_clip: 0.0,
                },
                mcf::QuantRecord {
                    tensor_index: 1,
                    method: mcf::nq_dtype(32).expect("nq4-32").0 as u8,
                    domain: 0,
                    block_size: 32,
                    super_size: 0,
                    min_clip: 0.0,
                    max_clip: 0.0,
                },
                mcf::QuantRecord {
                    tensor_index: 2,
                    method: mcf::DType::Q8.0 as u8,
                    domain: 0,
                    block_size: 32,
                    super_size: 0,
                    min_clip: 0.0,
                    max_clip: 0.0,
                },
            ])
            .expect("quant_info");
            w.write_section(SectionType::QUANT_INFO, 1, &qbytes)
                .expect("quant");
            w.finalise().expect("finalise");
        }

        // Variant 3: unquantised BF16 container with TENSOR_INDEX only.
        let p3 = dir.join("fake-suffix.k4.mcf");
        {
            let mut w = mcf::Writer::new(std::fs::File::create(&p3).expect("create")).expect("w");
            w.write_section(SectionType::MODEL_INFO, 1, &mi)
                .expect("model_info");
            let idx = mcf::encode_tensor_index_section(&[
                mcf::TensorIndexRecord {
                    name: "norm.weight".into(),
                    dtype: DType::F32,
                    shape: vec![64],
                    shard_index: 0,
                    data_off: 0,
                    data_size: 256,
                },
                mcf::TensorIndexRecord {
                    name: "proj.weight".into(),
                    dtype: DType::BF16,
                    shape: vec![64, 64],
                    shard_index: 0,
                    data_off: 256,
                    data_size: 8192,
                },
            ])
            .expect("index");
            w.write_section(SectionType::TENSOR_INDEX, 1, &idx)
                .expect("index");
            w.finalise().expect("finalise");
        }

        let i1 = describe(&p1);
        let i2 = describe(&p2);
        let i3 = describe(&p3);
        assert_eq!(i1.family, "Inkling-2-Mini");
        assert_eq!(i2.family, "Inkling-2-Mini");
        assert_eq!(i3.family, "Inkling-2-Mini");
        assert_eq!(i1.quant, "custom-recipe-v9");
        assert_eq!(i2.quant, "nq4-32+q8");
        assert_eq!(
            i3.quant, "full",
            "filename .k4 must not spoof container quantisation"
        );
        assert_eq!(i1.name, "Inkling-2-Mini.custom-recipe-v9");
        assert_eq!(i2.name, "Inkling-2-Mini.nq4-32+q8");
        assert_eq!(i3.name, "Inkling-2-Mini");

        let groups = families(vec![i1, i2, i3]);
        assert_eq!(groups.len(), 1, "all variants share MODEL_INFO family");
        assert_eq!(groups[0].len(), 3);
        std::fs::remove_dir_all(&dir).ok();
    }

    #[test]
    fn model_names_drop_the_extension_in_any_case() {
        assert_eq!(model_name(Path::new("/m/a.k4.mcf")), "a.k4");
        assert_eq!(model_name(Path::new("/m/b.MCF")), "b");
        assert_eq!(model_name(Path::new("/m/c.bin")), "c.bin");
    }

    fn info(name: &str, family: &str, size: u64) -> ModelInfo {
        ModelInfo {
            path: PathBuf::from(format!("/m/{name}.mcf")),
            name: name.to_string(),
            family: family.to_string(),
            size,
            ..ModelInfo::default()
        }
    }

    #[test]
    fn families_group_variants_and_sort_without_case() {
        let models = [
            info("zeta-quant", "zeta", 1),
            info("Alpha", "Alpha", 3),
            info("zeta", "zeta", 2),
            info("beta-q8", "beta", 4),
        ];
        let names: Vec<Vec<String>> = families(models.into())
            .iter()
            .map(|g| g.iter().map(|m| m.name.clone()).collect())
            .collect();
        assert_eq!(
            names,
            [vec!["Alpha"], vec!["beta-q8"], vec!["zeta", "zeta-quant"]]
        );
    }

    #[test]
    fn memory_counts_the_kv_cache_at_the_capped_context() {
        let mut model = info("m", "m", 1000);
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

    #[test]
    fn model_info_role_is_authoritative_for_drafter_status() {
        let dir = std::env::temp_dir().join(format!("mantle-catalog-role-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).expect("mkdir");

        let write =
            |name: &str, role: mcf::ModelRole, arch: Option<mcf::DrafterArch>, hf: &[u8]| {
                let path = dir.join(name);
                let mut model_info = mcf::ModelInfo {
                    model_name: "family".into(),
                    ..mcf::ModelInfo::default()
                };
                model_info.set_model_role(role);
                if let Some(arch) = arch {
                    model_info.set_drafter_arch(arch);
                }
                let mut writer = mcf::Writer::new(std::fs::File::create(&path).expect("create"))
                    .expect("writer");
                writer
                    .write_section(
                        SectionType::MODEL_INFO,
                        1,
                        &mcf::encode_model_info(&model_info).expect("model info"),
                    )
                    .expect("model info section");
                writer
                    .write_section(SectionType::HF_CONFIG_JSON, 1, hf)
                    .expect("hf config");
                writer.finalise().expect("finalise");
                path
            };

        let target = write(
            "target.mcf",
            mcf::ModelRole::Target,
            None,
            br#"{\"architectures\":[\"DFlash2DraftModel\"],\"model_type\":\"dflash2\"}"#,
        );
        let drafter = write(
            "drafter.mcf",
            mcf::ModelRole::Drafter,
            Some(mcf::DrafterArch::DSpine2),
            br#"{\"architectures\":[\"Qwen3ForCausalLM\"],\"model_type\":\"qwen3\"}"#,
        );

        assert!(!is_drafter_file(&target));
        assert!(!describe(&target).is_drafter);
        assert!(is_drafter_file(&drafter));
        assert!(describe(&drafter).is_drafter);
        let file = File::open(&drafter).expect("open");
        assert_eq!(model_role(&file), Some(mcf::ModelRole::Drafter));
        assert_eq!(
            declared_drafter_arch(&file),
            Some(mcf::DrafterArch::DSpine2)
        );
        std::fs::remove_dir_all(&dir).ok();
    }

    #[test]
    fn commit_hash_model_name_falls_back_to_filename() {
        let dir = std::env::temp_dir().join(format!("mantle-catalog-sha-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).expect("mkdir");

        let path = dir.join("granite-4.0-350M.mcf");
        let mi = mcf::encode_model_info(&mcf::ModelInfo {
            model_name: "bd8a1497065c0d6ba1ef19af6b0d2b14bacf71c2".into(),
            ..mcf::ModelInfo::default()
        })
        .expect("encode model_info");
        let mut writer =
            mcf::Writer::new(std::fs::File::create(&path).expect("create")).expect("writer");
        writer
            .write_section(SectionType::MODEL_INFO, 1, &mi)
            .expect("model_info");
        writer.finalise().expect("finalise");

        assert_eq!(model_name(&path), "granite-4.0-350M");
        assert_eq!(describe(&path).family, "granite-4.0-350M");
        std::fs::remove_dir_all(&dir).ok();
    }
}
