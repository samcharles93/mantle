//! Model path resolution and discovery.
//!
//! Without a model argument, a lone model in the models directory is used,
//! and several are offered as a numbered list on a terminal.

use std::io::{BufRead, IsTerminal, Write};
use std::path::{Component, Path, PathBuf};

/// `MANTLE_MODELS_DIR`: the default model directory.
pub const MODELS_DIR_ENV: &str = "MANTLE_MODELS_DIR";

/// The models directory from a flag, else the environment.
pub fn models_dir(flag: Option<&str>) -> Option<PathBuf> {
    let dir = flag
        .map(str::trim)
        .filter(|s| !s.is_empty())
        .map(str::to_string)
        .or_else(|| {
            std::env::var(MODELS_DIR_ENV)
                .ok()
                .map(|v| v.trim().to_string())
                .filter(|v| !v.is_empty())
        })?;
    Some(expand_home(&dir, std::env::var("HOME").ok().as_deref()))
}

/// Expands a leading `~/`, which the shell does not do for config values.
fn expand_home(path: &str, home: Option<&str>) -> PathBuf {
    match (path.strip_prefix("~/"), home) {
        (Some(rest), Some(home)) => Path::new(home).join(rest),
        _ => PathBuf::from(path),
    }
}

/// Removes `.` components from a path; an empty result becomes `.`.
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

/// Resolves the model path from `--model` and the models directory.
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
        return Err(
            "no model given. Pass a .mcf path, or set models_dir in the config file (`mantle config init`) to choose by name"
                .to_string(),
        );
    };
    let models = discover_mcf_models(&dir)?;
    match models.len() {
        0 => Err(format!("no .mcf models in {}", dir.display())),
        1 => Ok(models[0].clone()),
        _ if std::io::stdin().is_terminal() => {
            let stdin = std::io::stdin();
            choose_model(&models, &mut stdin.lock(), &mut std::io::stderr())
        }
        n => Err(format!(
            "{n} models in {}; name one, e.g. `mantle run {}`",
            dir.display(),
            model_name(&models[0])
        )),
    }
}

/// A model's file name without `.mcf`, which `run` accepts in its place.
fn model_name(path: &Path) -> String {
    path.file_stem()
        .unwrap_or(path.as_os_str())
        .to_string_lossy()
        .into_owned()
}

/// Lists `models` with numbers and reads a choice, by number or name.
fn choose_model(
    models: &[PathBuf],
    input: &mut impl BufRead,
    out: &mut impl Write,
) -> Result<PathBuf, String> {
    let io = |err: std::io::Error| err.to_string();
    for (i, model) in models.iter().enumerate() {
        writeln!(out, "  {:>2}  {}", i + 1, model_name(model)).map_err(io)?;
    }
    loop {
        write!(out, "Model [1-{}]: ", models.len()).map_err(io)?;
        out.flush().map_err(io)?;
        let mut line = String::new();
        if input.read_line(&mut line).map_err(io)? == 0 {
            return Err("no model chosen".to_string());
        }
        let choice = line.trim();
        let picked = match choice.parse::<usize>() {
            Ok(n) => n.checked_sub(1).and_then(|i| models.get(i)),
            Err(_) => models.iter().find(|m| model_name(m) == choice),
        };
        if let Some(model) = picked {
            return Ok(model.clone());
        }
    }
}

/// Sorted `.mcf` files directly in `dir`.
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

/// A model size in binary units.
pub fn format_model_size(bytes: u64) -> String {
    crate::human::bytes(bytes)
}

/// A left-aligned table with two spaces between columns and a dashed rule.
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
    fn a_choice_is_read_by_number_or_name_and_bad_input_asks_again() {
        let models = [PathBuf::from("/m/a.mcf"), PathBuf::from("/m/b.mcf")];
        let mut out = Vec::new();
        let picked = choose_model(&models, &mut "9\nzzz\n2\n".as_bytes(), &mut out);
        assert_eq!(picked, Ok(PathBuf::from("/m/b.mcf")));
        let shown = String::from_utf8(out).unwrap();
        assert!(shown.starts_with("   1  a\n   2  b\n"), "{shown}");
        assert_eq!(shown.matches("Model [1-2]: ").count(), 3, "{shown}");

        let picked = choose_model(&models, &mut "a\n".as_bytes(), &mut Vec::new());
        assert_eq!(picked, Ok(PathBuf::from("/m/a.mcf")));
        let picked = choose_model(&models, &mut "".as_bytes(), &mut Vec::new());
        assert_eq!(picked, Err("no model chosen".to_string()));
    }

    #[test]
    fn a_leading_tilde_expands_to_home() {
        assert_eq!(
            expand_home("~/models", Some("/home/u")),
            PathBuf::from("/home/u/models")
        );
        assert_eq!(expand_home("~/models", None), PathBuf::from("~/models"));
        assert_eq!(expand_home("/abs", Some("/home/u")), PathBuf::from("/abs"));
    }

    #[test]
    fn sizes_read_like_every_other_command() {
        assert_eq!(format_model_size(0), "0B");
        assert_eq!(format_model_size(1023), "1023B");
        assert_eq!(format_model_size(1024), "1KiB");
        assert_eq!(format_model_size(1536), "1.5KiB");
        assert_eq!(format_model_size(5 * 1024 * 1024), "5MiB");
        assert_eq!(format_model_size(3 * 1024 * 1024 * 1024 + 512), "3GiB");
    }

    #[test]
    fn clean_drops_dot_components() {
        assert_eq!(clean("./a/./b"), PathBuf::from("a/b"));
        assert_eq!(clean(""), PathBuf::from("."));
        assert_eq!(clean("/a//b/"), PathBuf::from("/a/b"));
    }

    #[test]
    fn table_layout() {
        let mut table = Table::new(&["NAME", "SIZE"]);
        table.add_row(vec!["a.mcf".into(), "1.5GiB".into()]);
        table.add_row(vec!["longer-name.mcf".into(), "2 B".into()]);
        let want = "NAME             SIZE    \n\
                    ---------------  ------  \n\
                    a.mcf            1.5GiB  \n\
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
