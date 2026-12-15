//! Model path resolution and discovery.
//!
//! A model argument is a path, a model name (the file name without `.mcf`) or
//! the start of one. When several files match, the user picks: on a terminal
//! from a menu, otherwise the command fails and lists the candidates, because
//! a script must never get a model it did not name.

use std::io::IsTerminal;
use std::path::{Component, Path, PathBuf};

use crate::catalog::{self, Choice, Menu, ModelInfo};

/// `MANTLE_MODELS_DIR`: the default model directory.
pub const MODELS_DIR_ENV: &str = "MANTLE_MODELS_DIR";

/// A mistake in what was typed, as opposed to a failure while running. Exits
/// with status 2.
#[derive(Debug)]
pub struct Usage(pub String);

impl std::fmt::Display for Usage {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        std::fmt::Display::fmt(&self.0, f)
    }
}

impl std::error::Error for Usage {}

pub(crate) fn home_dir() -> Option<PathBuf> {
    home_from(std::env::var_os)
}

fn home_from(get: impl Fn(&'static str) -> Option<std::ffi::OsString>) -> Option<PathBuf> {
    let vars: &[_] = if cfg!(windows) {
        &["HOME", "USERPROFILE"]
    } else {
        &["HOME"]
    };
    vars.iter()
        .find_map(|name| get(name).filter(|value| !value.is_empty()))
        .map(PathBuf::from)
}

/// The models directory from a flag, else the environment, else the config
/// file's `models_dir`.
pub fn models_dir(flag: Option<&str>, config: &str) -> Option<PathBuf> {
    let non_empty = |value: &str| {
        let value = value.trim();
        (!value.is_empty()).then(|| value.to_string())
    };
    let dir = flag
        .and_then(non_empty)
        .or_else(|| {
            std::env::var(MODELS_DIR_ENV)
                .ok()
                .as_deref()
                .and_then(non_empty)
        })
        .or_else(|| non_empty(config))?;
    Some(expand_home(&dir, home_dir().as_deref()))
}

fn expand_home(path: &str, home: Option<&Path>) -> PathBuf {
    match (Path::new(path).strip_prefix("~"), home) {
        (Ok(rest), Some(home)) => home.join(rest),
        _ => PathBuf::from(path),
    }
}

/// Removes `.` components from a path; an empty result becomes `.`.
fn clean(path: impl AsRef<Path>) -> PathBuf {
    let mut out = PathBuf::new();
    for component in path.as_ref().components() {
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

/// True when a menu can be shown: someone is typing and can see stderr.
pub fn interactive() -> bool {
    std::io::stdin().is_terminal() && std::io::stderr().is_terminal()
}

/// What to resolve and how.
#[derive(Clone)]
pub struct Lookup<'a> {
    /// The model argument, if one was given.
    pub name: Option<&'a str>,
    pub dir: Option<PathBuf>,
    /// The config file's `default_model`.
    pub default_model: Option<&'a str>,
    /// Offer "all" when several match, for a side-by-side run.
    pub allow_all: bool,
    /// Context length for the memory estimate in the menu.
    pub context: usize,
}

/// How the user is asked to choose. Tests script the answers.
pub trait Chooser {
    fn choose(&mut self, menu: &Menu<'_>) -> Result<Choice, String>;
}

/// Asks on the terminal: the menu on stderr, the answer from stdin.
pub struct Terminal;

impl Chooser for Terminal {
    fn choose(&mut self, menu: &Menu<'_>) -> Result<Choice, String> {
        menu.choose(&mut std::io::stdin().lock(), &mut std::io::stderr())
    }
}

/// Resolves one model; "all" is not offered.
pub fn resolve_model(lookup: &Lookup<'_>) -> Result<PathBuf, Box<dyn std::error::Error>> {
    let mut terminal = Terminal;
    let chooser: Option<&mut dyn Chooser> = if interactive() {
        Some(&mut terminal)
    } else {
        None
    };
    let lookup = Lookup {
        allow_all: false,
        ..lookup.clone()
    };
    let mut models = resolve_models(&lookup, chooser)?;
    Ok(models.remove(0))
}

/// The shorthand every model-taking command uses: the argument, the
/// `--models-path` flag, and the config file.
pub fn resolve_model_arg(
    name: Option<&str>,
    models_path: Option<&str>,
) -> Result<PathBuf, Box<dyn std::error::Error>> {
    let cfg = crate::config::load_config();
    resolve_model(&Lookup {
        name,
        dir: models_dir(models_path, &cfg.models_dir),
        default_model: cfg.default_model.as_deref(),
        allow_all: false,
        context: 0,
    })
}

/// Resolves a model argument to one or more files. Several come back only
/// when the user chose "all".
pub fn resolve_models(
    lookup: &Lookup<'_>,
    chooser: Option<&mut dyn Chooser>,
) -> Result<Vec<PathBuf>, Box<dyn std::error::Error>> {
    let name = lookup.name.map(str::trim).filter(|name| !name.is_empty());
    let Some(name) = name else {
        return resolve_unnamed(lookup, chooser);
    };
    let direct = clean(expand_home(name, home_dir().as_deref()));
    if direct.is_file() {
        return Ok(vec![direct]);
    }
    if direct.is_dir() {
        return Err(Usage(format!("{name} is a directory, not an .mcf file")).into());
    }
    // A path is taken literally: matching it loosely could load the wrong file.
    if name.contains(std::path::is_separator) || direct.is_absolute() {
        return Err(Usage(format!("no model file at {name}")).into());
    }
    let Some(dir) = &lookup.dir else {
        return Err(Usage(format!(
            "no model file named {name}, and no models directory is set; \
             set models_dir in {} or pass --models-path",
            config_hint()
        ))
        .into());
    };
    let files = discover_mcf_models(dir).map_err(Usage)?;
    let names: Vec<String> = files.iter().map(|path| catalog::model_name(path)).collect();
    let file_name = |path: &Path| path.file_name().map(|n| n.to_string_lossy().into_owned());
    let exact = files.iter().zip(&names).find(|(path, stem)| {
        stem.eq_ignore_ascii_case(name)
            || file_name(path).is_some_and(|file| file.eq_ignore_ascii_case(name))
    });
    if let Some((path, _)) = exact {
        return Ok(vec![path.clone()]);
    }
    let wanted = name.to_lowercase();
    let mut matches: Vec<&PathBuf> = files
        .iter()
        .zip(&names)
        .filter(|(_, stem)| stem.to_lowercase().starts_with(&wanted))
        .map(|(path, _)| path)
        .collect();
    if matches.is_empty() {
        matches = files
            .iter()
            .zip(&names)
            .filter(|(_, stem)| stem.to_lowercase().contains(&wanted))
            .map(|(path, _)| path)
            .collect();
    }
    match matches.len() {
        0 => Err(Usage(format!(
            "no model matches {name} in {}; `mantle ls` lists them",
            dir.display()
        ))
        .into()),
        1 => Ok(vec![matches[0].clone()]),
        _ => {
            let mut variants: Vec<ModelInfo> =
                matches.iter().map(|path| catalog::describe(path)).collect();
            variants.sort_by_cached_key(|v| v.name.to_lowercase());
            pick_variant(&variants, lookup, chooser, name)
        }
    }
}

/// Where the config file lives, for messages.
fn config_hint() -> String {
    crate::config::config_path()
        .map(|path| path.display().to_string())
        .unwrap_or_else(|| "the config file".to_string())
}

/// Picks among several variants, or fails listing them when nobody can choose.
fn pick_variant(
    variants: &[ModelInfo],
    lookup: &Lookup<'_>,
    chooser: Option<&mut dyn Chooser>,
    asked: &str,
) -> Result<Vec<PathBuf>, Box<dyn std::error::Error>> {
    let names: Vec<String> = variants.iter().map(|v| v.name.clone()).collect();
    let Some(chooser) = chooser else {
        return Err(Usage(format!(
            "{asked} matches {} models; name one of: {}",
            variants.len(),
            names.join(", ")
        ))
        .into());
    };
    let rows = catalog::variant_rows(variants, lookup.context, catalog::available_memory());
    let default = lookup.default_model.and_then(|wanted| {
        names
            .iter()
            .position(|name| name.eq_ignore_ascii_case(wanted))
    });
    let title = format!("{asked} has {} variants:", variants.len());
    let menu = Menu {
        title: &title,
        rows: &rows,
        names: &names,
        default,
        allow_all: lookup.allow_all,
    };
    match chooser.choose(&menu).map_err(Usage)? {
        Choice::One(i) => Ok(vec![variants[i].path.clone()]),
        Choice::All => Ok(variants.iter().map(|v| v.path.clone()).collect()),
    }
}

/// No model argument: the family menu on a terminal, else `default_model`.
fn resolve_unnamed(
    lookup: &Lookup<'_>,
    chooser: Option<&mut dyn Chooser>,
) -> Result<Vec<PathBuf>, Box<dyn std::error::Error>> {
    let Some(chooser) = chooser else {
        if let Some(default) = lookup.default_model.filter(|d| !d.trim().is_empty()) {
            let named = Lookup {
                name: Some(default),
                ..lookup.clone()
            };
            return resolve_models(&named, None);
        }
        return Err(Usage(
            "no model given; name one (`mantle ls` lists them) or set default_model in the config file"
                .to_string(),
        )
        .into());
    };
    let Some(dir) = &lookup.dir else {
        return Err(Usage(format!(
            "no model given and no models directory is set; pass a .mcf path, or set models_dir in {}",
            config_hint()
        ))
        .into());
    };
    let files = discover_mcf_models(dir).map_err(Usage)?;
    if files.is_empty() {
        return Err(Usage(format!("no .mcf models in {}", dir.display())).into());
    }
    let infos: Vec<ModelInfo> = files.iter().map(|path| catalog::describe(path)).collect();
    let groups = catalog::families(infos);
    let family_names: Vec<String> = groups.iter().map(|g| g[0].family.clone()).collect();
    let default_family = lookup.default_model.and_then(|wanted| {
        groups
            .iter()
            .position(|group| group.iter().any(|v| v.name.eq_ignore_ascii_case(wanted)))
    });
    let rows = catalog::family_rows(&groups);
    let title = format!("Models in {}:", dir.display());
    let menu = Menu {
        title: &title,
        rows: &rows,
        names: &family_names,
        default: default_family,
        allow_all: false,
    };
    let Choice::One(family) = chooser.choose(&menu).map_err(Usage)? else {
        unreachable!("the family menu does not offer all");
    };
    let variants = &groups[family];
    if variants.len() == 1 {
        return Ok(vec![variants[0].path.clone()]);
    }
    pick_variant(variants, lookup, Some(chooser), &variants[0].family)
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

    /// A directory of empty `.mcf` files; the names are all that matter.
    fn model_dir(tag: &str, names: &[&str]) -> PathBuf {
        let dir = std::env::temp_dir().join(format!("mantle-resolve-{tag}-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).expect("mkdir");
        for name in names {
            std::fs::write(dir.join(format!("{name}.mcf")), b"").expect("write");
        }
        dir
    }

    /// Answers every menu with the same choice and records the titles.
    struct Answer(Choice, Vec<String>);

    impl Chooser for Answer {
        fn choose(&mut self, menu: &Menu<'_>) -> Result<Choice, String> {
            self.1.push(menu.title.to_string());
            Ok(match self.0 {
                Choice::One(i) => Choice::One(i),
                Choice::All => Choice::All,
            })
        }
    }

    fn lookup<'a>(name: Option<&'a str>, dir: &Path) -> Lookup<'a> {
        Lookup {
            name,
            dir: Some(dir.to_path_buf()),
            default_model: None,
            allow_all: true,
            context: 0,
        }
    }

    fn names(paths: &[PathBuf]) -> Vec<String> {
        paths.iter().map(|p| catalog::model_name(p)).collect()
    }

    #[test]
    fn a_name_resolves_exactly_then_by_a_unique_prefix() {
        let dir = model_dir("names", &["granite-3b", "granite-3b.k4", "Qwen3-0.6B.k4"]);
        let one = |name: &str| names(&resolve_models(&lookup(Some(name), &dir), None).expect(name));
        assert_eq!(one("granite-3b"), ["granite-3b"], "exact beats a prefix");
        assert_eq!(one("granite-3b.k4.mcf"), ["granite-3b.k4"], "the file name");
        assert_eq!(one("qwen3"), ["Qwen3-0.6B.k4"], "a unique prefix, any case");
        assert_eq!(one("0.6B"), ["Qwen3-0.6B.k4"], "a unique substring");
        std::fs::remove_dir_all(&dir).ok();
    }

    #[test]
    fn several_matches_ask_on_a_terminal_and_fail_listing_them_otherwise() {
        let dir = model_dir("several", &["granite-3b.k4", "granite-3b", "granite-tiny"]);
        let err = resolve_models(&lookup(Some("gran"), &dir), None).expect_err("ambiguous");
        assert!(err.is::<Usage>(), "exit 2");
        assert_eq!(
            err.to_string(),
            "gran matches 3 models; name one of: granite-3b, granite-3b.k4, granite-tiny"
        );
        let mut pick = Answer(Choice::One(1), Vec::new());
        let picked = resolve_models(&lookup(Some("gran"), &dir), Some(&mut pick)).expect("pick");
        assert_eq!(
            names(&picked),
            ["granite-3b.k4"],
            "menu rows sorted by name"
        );
        let mut all = Answer(Choice::All, Vec::new());
        let every = resolve_models(&lookup(Some("granite-3b"), &dir), Some(&mut all));
        assert_eq!(
            names(&every.expect("exact")),
            ["granite-3b"],
            "an exact name never asks"
        );
        let every = resolve_models(&lookup(Some("granite"), &dir), Some(&mut all)).expect("all");
        assert_eq!(
            names(&every),
            ["granite-3b", "granite-3b.k4", "granite-tiny"]
        );
        std::fs::remove_dir_all(&dir).ok();
    }

    #[test]
    fn paths_are_literal_and_misses_are_usage_errors() {
        let dir = model_dir("paths", &["m"]);
        let file = dir.join("m.mcf");
        let found = resolve_models(&lookup(Some(file.to_str().unwrap()), &dir), None);
        assert_eq!(found.expect("a path"), [file]);
        for (name, want) in [
            ("/nowhere/m", "no model file at /nowhere/m"),
            ("zzz", "no model matches zzz"),
        ] {
            let err = resolve_models(&lookup(Some(name), &dir), None).expect_err(name);
            assert!(
                err.is::<Usage>() && err.to_string().starts_with(want),
                "{err}"
            );
        }
        let err = resolve_models(&lookup(Some(dir.to_str().unwrap()), &dir), None)
            .expect_err("a directory");
        assert!(
            err.to_string()
                .ends_with("is a directory, not an .mcf file"),
            "{err}"
        );
        std::fs::remove_dir_all(&dir).ok();
    }

    #[test]
    fn no_name_uses_the_default_or_the_family_then_variant_menus() {
        let dir = model_dir("unnamed", &["a", "a.k4", "b"]);
        let err = resolve_models(&lookup(None, &dir), None).expect_err("nobody to ask");
        assert!(err.to_string().contains("default_model"), "{err}");
        let with_default = Lookup {
            default_model: Some("a.k4"),
            ..lookup(None, &dir)
        };
        assert_eq!(
            names(&resolve_models(&with_default, None).expect("default")),
            ["a.k4"]
        );

        let mut first = Answer(Choice::One(0), Vec::new());
        let picked = resolve_models(&lookup(None, &dir), Some(&mut first)).expect("menus");
        assert_eq!(names(&picked), ["a"]);
        assert_eq!(
            first.1.len(),
            2,
            "a family menu, then its variants: {:?}",
            first.1
        );
        let mut second = Answer(Choice::One(1), Vec::new());
        let picked = resolve_models(&lookup(None, &dir), Some(&mut second)).expect("menus");
        assert_eq!(
            names(&picked),
            ["b"],
            "a family of one skips the variant menu"
        );
        assert_eq!(second.1.len(), 1);
        std::fs::remove_dir_all(&dir).ok();
    }

    #[test]
    fn home_precedes_the_windows_profile_even_when_both_are_set() {
        assert_eq!(
            home_from(|name| Some(name.into())),
            Some(PathBuf::from("HOME"))
        );
        let fallback = home_from(|name| Some(if name == "HOME" { "" } else { name }.into()));
        assert_eq!(
            fallback,
            cfg!(windows).then(|| PathBuf::from("USERPROFILE"))
        );
        assert_eq!(home_from(|_| None), None);
    }

    #[test]
    fn a_leading_tilde_expands_to_home() {
        let home = Path::new("/home/u");
        assert_eq!(
            expand_home("~/models", Some(home)),
            PathBuf::from("/home/u/models")
        );
        assert_eq!(expand_home("~", Some(home)), home);
        assert_eq!(expand_home("~other", Some(home)), PathBuf::from("~other"));
        assert_eq!(expand_home("~/models", None), PathBuf::from("~/models"));
        assert_eq!(expand_home("/abs", Some(home)), PathBuf::from("/abs"));
        #[cfg(windows)]
        assert_eq!(expand_home(r"~\models", Some(home)), home.join("models"));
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
