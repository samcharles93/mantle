//! Model path resolution and discovery, ported from Go's `internal/cli/paths`
//! and the `internal/cli/ux` size formatter.
//!
//! The interactive model chooser is not ported: with several models in the
//! directory and no `--model`, both binaries stop with the same message, which
//! is Go's behaviour whenever stdin is not a terminal.

use std::path::{Component, Path, PathBuf};

/// `MANTLE_MODELS_DIR`: the default model directory.
pub const MODELS_DIR_ENV: &str = "MANTLE_MODELS_DIR";

/// The models directory from a flag, else the environment.
pub fn models_dir(flag: Option<&str>) -> Option<PathBuf> {
    flag.map(str::trim)
        .filter(|s| !s.is_empty())
        .map(PathBuf::from)
        .or_else(|| {
            std::env::var(MODELS_DIR_ENV)
                .ok()
                .map(|v| v.trim().to_string())
                .filter(|v| !v.is_empty())
                .map(PathBuf::from)
        })
}

/// Go's `filepath.Clean` for the paths this CLI sees (no `..` collapsing
/// beyond the lexical components, which is what `Clean` does too).
fn clean(path: &str) -> PathBuf {
    let mut out = PathBuf::new();
    for component in Path::new(path).components() {
        match component {
            Component::CurDir => {}
            other => out.push(other.as_os_str()),
        }
    }
    if out.as_os_str().is_empty() {
        PathBuf::from(".")
    } else {
        out
    }
}

/// Go's `clipaths.ResolveRunModelPath` without the TTY chooser.
pub fn resolve_model_path(
    model_flag: Option<&str>,
    models_path: Option<&str>,
) -> Result<PathBuf, String> {
    let model_flag = model_flag.map(str::trim).unwrap_or("");
    let models = models_dir(models_path);
    if !model_flag.is_empty() {
        let direct = clean(model_flag);
        if direct.exists() {
            return Ok(direct);
        }
        if let Some(dir) = &models
            && !Path::new(model_flag).is_absolute()
            && !model_flag.contains('/')
        {
            let joined = dir.join(model_flag);
            if joined.exists() {
                return Ok(joined);
            }
            if !model_flag.to_lowercase().ends_with(".mcf") {
                let with_ext = dir.join(format!("{model_flag}.mcf"));
                if with_ext.exists() {
                    return Ok(with_ext);
                }
            }
        }
        return Ok(direct);
    }
    let Some(dir) = models else {
        return Err(format!(
            "--model or --models-path is required unless {MODELS_DIR_ENV} is set"
        ));
    };
    let models = discover_mcf_models(&dir)?;
    match models.len() {
        0 => Err(format!("no .mcf models found in {}", dir.display())),
        1 => {
            eprintln!("run: using model {}", models[0].display());
            Ok(models[0].clone())
        }
        _ => Err(format!(
            "multiple models found in {} but stdin is not interactive; set --model",
            dir.display()
        )),
    }
}

/// Sorted `.mcf` files directly in `dir`, as Go's `DiscoverMCFModels`.
pub fn discover_mcf_models(dir: &Path) -> Result<Vec<PathBuf>, String> {
    if dir.as_os_str().is_empty() {
        return Err("models directory is empty".into());
    }
    let meta = std::fs::metadata(dir).map_err(|e| format!("{e}"))?;
    if !meta.is_dir() {
        return Err(format!("models path is not a directory: {}", dir.display()));
    }
    let mut models = Vec::new();
    for entry in std::fs::read_dir(dir).map_err(|e| format!("{e}"))? {
        let entry = entry.map_err(|e| format!("{e}"))?;
        if entry.file_type().map_err(|e| format!("{e}"))?.is_dir() {
            continue;
        }
        let name = entry.file_name().to_string_lossy().to_string();
        if name.to_lowercase().ends_with(".mcf") {
            models.push(entry.path());
        }
    }
    models.sort();
    Ok(models)
}

/// Go's `cliux.FormatModelSize`: 1 KiB = 1024 bytes, one decimal place from
/// KiB up, whole bytes below.
pub fn format_model_size(bytes: u64) -> String {
    const KB: u64 = 1024;
    const MB: u64 = 1024 * KB;
    const GB: u64 = 1024 * MB;
    if bytes >= GB {
        format!("{:.1} GB", bytes as f64 / GB as f64)
    } else if bytes >= MB {
        format!("{:.1} MB", bytes as f64 / MB as f64)
    } else if bytes >= KB {
        format!("{:.1} KB", bytes as f64 / KB as f64)
    } else {
        format!("{bytes} B")
    }
}

/// A left-aligned table with two spaces between columns and a dashed rule,
/// as Go's `cliux.Table`.
pub struct Table {
    header: Vec<String>,
    rows: Vec<Vec<String>>,
}

impl Table {
    pub fn new(header: &[&str]) -> Self {
        Self {
            header: header.iter().map(|h| (*h).to_string()).collect(),
            rows: Vec::new(),
        }
    }

    pub fn add_row(&mut self, row: Vec<String>) {
        self.rows.push(row);
    }

    pub fn render(&self) -> String {
        if self.header.is_empty() && self.rows.is_empty() {
            return String::new();
        }
        let columns = self
            .rows
            .iter()
            .map(Vec::len)
            .max()
            .unwrap_or(0)
            .max(self.header.len());
        let mut widths = vec![0usize; columns];
        for (i, h) in self.header.iter().enumerate() {
            widths[i] = h.chars().count();
        }
        for row in &self.rows {
            for (i, cell) in row.iter().enumerate() {
                widths[i] = widths[i].max(cell.chars().count());
            }
        }
        let mut out = String::new();
        if !self.header.is_empty() {
            for (i, h) in self.header.iter().enumerate() {
                out.push_str(&format!("{h:<width$}  ", width = widths[i]));
            }
            out.push('\n');
            for width in &widths {
                out.push_str(&"-".repeat(*width));
                out.push_str("  ");
            }
            out.push('\n');
        }
        for row in &self.rows {
            for (i, width) in widths.iter().enumerate() {
                let cell = row.get(i).map(String::as_str).unwrap_or("");
                out.push_str(&format!("{cell:<width$}  ", width = *width));
            }
            out.push('\n');
        }
        out
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn sizes_match_go() {
        assert_eq!(format_model_size(0), "0 B");
        assert_eq!(format_model_size(1023), "1023 B");
        assert_eq!(format_model_size(1024), "1.0 KB");
        assert_eq!(format_model_size(1536), "1.5 KB");
        assert_eq!(format_model_size(5 * 1024 * 1024), "5.0 MB");
        assert_eq!(format_model_size(3 * 1024 * 1024 * 1024 + 512), "3.0 GB");
    }

    #[test]
    fn clean_drops_dot_components() {
        assert_eq!(clean("./a/./b"), PathBuf::from("a/b"));
        assert_eq!(clean(""), PathBuf::from("."));
        assert_eq!(clean("/a//b/"), PathBuf::from("/a/b"));
    }

    #[test]
    fn table_matches_go_layout() {
        let mut table = Table::new(&["NAME", "SIZE"]);
        table.add_row(vec!["a.mcf".into(), "1.5 GB".into()]);
        table.add_row(vec!["longer-name.mcf".into(), "2 B".into()]);
        let want = "NAME             SIZE    \n\
                    ---------------  ------  \n\
                    a.mcf            1.5 GB  \n\
                    longer-name.mcf  2 B     \n";
        assert_eq!(table.render(), want);
    }

    #[test]
    fn discovery_is_sorted_and_case_insensitive() {
        let dir = std::env::temp_dir().join(format!("mantle-paths-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).expect("mkdir");
        for name in ["b.mcf", "a.MCF", "note.txt"] {
            std::fs::write(dir.join(name), b"x").expect("write");
        }
        std::fs::create_dir(dir.join("d.mcf")).expect("subdir");
        let found: Vec<String> = discover_mcf_models(&dir)
            .expect("discover")
            .iter()
            .map(|p| p.file_name().unwrap().to_string_lossy().into_owned())
            .collect();
        assert_eq!(found, ["a.MCF", "b.mcf"]);
        std::fs::remove_dir_all(&dir).ok();
    }
}
