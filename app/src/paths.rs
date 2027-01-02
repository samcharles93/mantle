//! Model path resolution and discovery.
//!
//! A model argument is a path, a model name (the file name without `.mcf`) or
//! the start of one. When several files match, the user picks: on a terminal
//! from a menu, otherwise the command fails and lists the candidates, because
//! a script must never get a model it did not name.

use std::io::IsTerminal;
use std::path::{Component, Path, PathBuf};

use crate::catalog::{self, Choice, Menu, ModelInfo};
use crate::picker::{DrafterChoice, PickOutcome, PickRequest};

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

pub(crate) use mantle_app::home_dir;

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

pub(crate) fn expand_home(path: &str, home: Option<&Path>) -> PathBuf {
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
    /// Hide drafter models by default in interactive pickers.
    pub exclude_drafters: bool,
    /// Offer `Ctrl-O` in the interactive picker to attach a speculative drafter.
    pub allow_drafter: bool,
    /// Pre-configured drafter path highlighted when opening `Ctrl-O`.
    pub initial_drafter: Option<&'a Path>,
}

/// Resolved target model paths plus any drafter attached inside the interactive picker.
#[derive(Debug, PartialEq, Eq)]
pub struct ResolvedModels {
    pub paths: Vec<PathBuf>,
    pub drafter: DrafterChoice,
}

fn menu_pick_catalog<C: Chooser + ?Sized>(
    chooser: &mut C,
    req: &PickRequest<'_>,
) -> Result<Vec<PathBuf>, String> {
    let has_non_drafters = req.models.iter().any(|m| !m.is_drafter);
    let filtered: Vec<ModelInfo> = req
        .models
        .iter()
        .filter(|m| !req.hide_drafters || !has_non_drafters || !m.is_drafter)
        .cloned()
        .collect();
    let groups = catalog::families(filtered);
    let family_names: Vec<String> = groups.iter().map(|g| g[0].family.clone()).collect();
    let default_family = req.default_model.and_then(|wanted| {
        groups
            .iter()
            .position(|group| group.iter().any(|v| v.name.eq_ignore_ascii_case(wanted)))
    });
    let rows = catalog::family_rows(&groups);
    let title = format!("Models in {}:", req.title);
    let menu = Menu {
        title: &title,
        rows: &rows,
        names: &family_names,
        default: default_family,
        allow_all: false,
    };
    let Choice::One(family) = chooser.choose(&menu)? else {
        unreachable!("the family menu does not offer all");
    };
    let variants = &groups[family];
    if variants.len() == 1 {
        return Ok(vec![variants[0].path.clone()]);
    }
    let variant_req = PickRequest {
        title: &variants[0].family,
        base_dir: req.base_dir,
        models: variants,
        drafters: req.drafters,
        default_model: req.default_model,
        allow_all: req.allow_all,
        context: req.context,
        available_memory: req.available_memory,
        hide_drafters: false,
        start_in_variants: true,
        allow_drafter: req.allow_drafter,
        initial_drafter: req.initial_drafter,
        drafter_only: false,
    };
    chooser.pick_variants(&variant_req)
}

fn menu_pick_variants<C: Chooser + ?Sized>(
    chooser: &mut C,
    req: &PickRequest<'_>,
) -> Result<Vec<PathBuf>, String> {
    let names: Vec<String> = req.models.iter().map(|v| v.name.clone()).collect();
    let rows = catalog::variant_rows(req.models, req.context, req.available_memory);
    let default = req.default_model.and_then(|wanted| {
        names
            .iter()
            .position(|name| name.eq_ignore_ascii_case(wanted))
    });
    let title = format!("{} has {} variants:", req.title, req.models.len());
    let menu = Menu {
        title: &title,
        rows: &rows,
        names: &names,
        default,
        allow_all: req.allow_all,
    };
    match chooser.choose(&menu)? {
        Choice::One(i) => Ok(vec![req.models[i].path.clone()]),
        Choice::All => Ok(req.models.iter().map(|v| v.path.clone()).collect()),
    }
}

/// How the user is asked to choose. Tests script the answers.
pub trait Chooser {
    fn choose(&mut self, menu: &Menu<'_>) -> Result<Choice, String>;

    fn pick_catalog(&mut self, req: &PickRequest<'_>) -> Result<Vec<PathBuf>, String> {
        menu_pick_catalog(self, req)
    }

    fn pick_variants(&mut self, req: &PickRequest<'_>) -> Result<Vec<PathBuf>, String> {
        menu_pick_variants(self, req)
    }

    fn pick_catalog_with_drafter(
        &mut self,
        req: &PickRequest<'_>,
    ) -> Result<ResolvedModels, String> {
        Ok(ResolvedModels {
            paths: self.pick_catalog(req)?,
            drafter: None,
        })
    }

    fn pick_variants_with_drafter(
        &mut self,
        req: &PickRequest<'_>,
    ) -> Result<ResolvedModels, String> {
        Ok(ResolvedModels {
            paths: self.pick_variants(req)?,
            drafter: None,
        })
    }
}

/// Asks on the terminal: inline TUI picker when supported, else menu on stderr.
pub struct Terminal;

impl Terminal {
    fn run_with_fallback(
        &mut self,
        req: &PickRequest<'_>,
        fallback: fn(&mut Self, &PickRequest<'_>) -> Result<Vec<PathBuf>, String>,
    ) -> Result<ResolvedModels, String> {
        match crate::picker::run_picker(req) {
            PickOutcome::One { path, drafter } => Ok(ResolvedModels {
                paths: vec![path],
                drafter,
            }),
            PickOutcome::All { paths, drafter } => Ok(ResolvedModels { paths, drafter }),
            PickOutcome::NoDrafter | PickOutcome::Cancelled => Err("no model chosen".to_string()),
            PickOutcome::Fallback => Ok(ResolvedModels {
                paths: fallback(self, req)?,
                drafter: None,
            }),
        }
    }
}

impl Chooser for Terminal {
    fn choose(&mut self, menu: &Menu<'_>) -> Result<Choice, String> {
        menu.choose(&mut std::io::stdin().lock(), &mut std::io::stderr())
    }

    fn pick_catalog(&mut self, req: &PickRequest<'_>) -> Result<Vec<PathBuf>, String> {
        Ok(self.pick_catalog_with_drafter(req)?.paths)
    }

    fn pick_variants(&mut self, req: &PickRequest<'_>) -> Result<Vec<PathBuf>, String> {
        Ok(self.pick_variants_with_drafter(req)?.paths)
    }

    fn pick_catalog_with_drafter(
        &mut self,
        req: &PickRequest<'_>,
    ) -> Result<ResolvedModels, String> {
        self.run_with_fallback(req, menu_pick_catalog)
    }

    fn pick_variants_with_drafter(
        &mut self,
        req: &PickRequest<'_>,
    ) -> Result<ResolvedModels, String> {
        self.run_with_fallback(req, menu_pick_variants)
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
        exclude_drafters: false,
        allow_drafter: false,
        initial_drafter: None,
    })
}

fn file_stem_without_mcf(path: &Path) -> Option<String> {
    let raw = path.file_name()?.to_string_lossy();
    if let Some((primary, _, _)) = mcf::parse_split_shard_name(&raw) {
        return Some(primary.to_string());
    }
    match raw.len().checked_sub(4) {
        Some(cut) if raw[cut..].eq_ignore_ascii_case(".mcf") => Some(raw[..cut].to_string()),
        _ => Some(raw.into_owned()),
    }
}

/// Resolves a model argument to one or more files. Several come back only
/// when the user chose "all".
pub fn resolve_models(
    lookup: &Lookup<'_>,
    chooser: Option<&mut dyn Chooser>,
) -> Result<Vec<PathBuf>, Box<dyn std::error::Error>> {
    Ok(resolve_models_with_drafter(lookup, chooser)?.paths)
}

/// Like [`resolve_models`], returning any speculative drafter attached inside
/// the interactive picker alongside the chosen target paths.
pub fn resolve_models_with_drafter(
    lookup: &Lookup<'_>,
    chooser: Option<&mut dyn Chooser>,
) -> Result<ResolvedModels, Box<dyn std::error::Error>> {
    let name = lookup.name.map(str::trim).filter(|name| !name.is_empty());
    let Some(name) = name else {
        return resolve_unnamed(lookup, chooser);
    };
    let direct = clean(expand_home(name, home_dir().as_deref()));
    if direct.is_file() {
        return Ok(ResolvedModels {
            paths: vec![direct],
            drafter: None,
        });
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
            || file_stem_without_mcf(path).is_some_and(|fstem| fstem.eq_ignore_ascii_case(name))
    });
    if let Some((path, _)) = exact {
        return Ok(ResolvedModels {
            paths: vec![path.clone()],
            drafter: None,
        });
    }
    let wanted = name.to_lowercase();
    let mut matches: Vec<&PathBuf> = files
        .iter()
        .zip(&names)
        .filter(|(path, stem)| {
            (!lookup.exclude_drafters || !catalog::is_drafter_file(path))
                && (stem.to_lowercase().starts_with(&wanted)
                    || file_stem_without_mcf(path)
                        .is_some_and(|fstem| fstem.to_lowercase().starts_with(&wanted)))
        })
        .map(|(path, _)| path)
        .collect();
    if matches.is_empty() {
        matches = files
            .iter()
            .zip(&names)
            .filter(|(path, stem)| {
                (!lookup.exclude_drafters || !catalog::is_drafter_file(path))
                    && (stem.to_lowercase().contains(&wanted)
                        || file_stem_without_mcf(path)
                            .is_some_and(|fstem| fstem.to_lowercase().contains(&wanted)))
            })
            .map(|(path, _)| path)
            .collect();
    }
    if matches.is_empty() && lookup.exclude_drafters {
        matches = files
            .iter()
            .zip(&names)
            .filter(|(path, stem)| {
                stem.to_lowercase().contains(&wanted)
                    || file_stem_without_mcf(path)
                        .is_some_and(|fstem| fstem.to_lowercase().contains(&wanted))
            })
            .map(|(path, _)| path)
            .collect();
    }
    match matches.len() {
        0 => Err(Usage(format!(
            "no model matches {name} in {}; `mantle ls` lists them",
            dir.display()
        ))
        .into()),
        1 => Ok(ResolvedModels {
            paths: vec![matches[0].clone()],
            drafter: None,
        }),
        _ => {
            let mut variants: Vec<ModelInfo> =
                matches.iter().map(|path| catalog::describe(path)).collect();
            variants.sort_by_cached_key(|v| v.name.to_lowercase());
            let drafters: Vec<ModelInfo> = if lookup.allow_drafter {
                files
                    .iter()
                    .filter(|p| catalog::is_drafter_file(p))
                    .map(|p| catalog::describe(p))
                    .collect()
            } else {
                Vec::new()
            };
            pick_variant(&variants, &drafters, lookup, chooser, name)
        }
    }
}

/// Resolves a speculative drafter for `/draft [name|off]`.
/// Returns `Ok(None)` when `name` is `off`/`none`/`clear` or the user picks
/// `"none"` in the interactive drafter picker.
pub fn resolve_drafter(
    name: Option<&str>,
    dir: Option<&Path>,
    initial_drafter: Option<&Path>,
    target_family: Option<&str>,
) -> Result<Option<PathBuf>, Box<dyn std::error::Error>> {
    let trimmed = name.map(str::trim).filter(|s| !s.is_empty());
    if let Some(raw) = trimmed {
        if matches!(raw.to_ascii_lowercase().as_str(), "off" | "none" | "clear") {
            return Ok(None);
        }
        let direct = clean(expand_home(raw, home_dir().as_deref()));
        if direct.is_file() {
            return Ok(Some(direct));
        }
        if direct.is_dir() {
            return Err(Usage(format!("{raw} is a directory, not an .mcf file")).into());
        }
        if raw.contains(std::path::is_separator) || direct.is_absolute() {
            return Err(Usage(format!("no drafter file at {raw}")).into());
        }
        let Some(dir) = dir else {
            return Err(Usage(format!(
                "no drafter file named {raw}, and no models directory is set"
            ))
            .into());
        };
        let files: Vec<PathBuf> = discover_mcf_models(dir)
            .map_err(Usage)?
            .into_iter()
            .filter(|p| catalog::is_drafter_file(p))
            .collect();
        let names: Vec<String> = files.iter().map(|p| catalog::model_name(p)).collect();
        if let Some((found, _)) = files.iter().zip(&names).find(|(path, stem)| {
            stem.eq_ignore_ascii_case(raw)
                || path
                    .file_name()
                    .is_some_and(|f| f.to_string_lossy().eq_ignore_ascii_case(raw))
                || file_stem_without_mcf(path).is_some_and(|fs| fs.eq_ignore_ascii_case(raw))
        }) {
            return Ok(Some(found.clone()));
        }
        let wanted = raw.to_lowercase();
        let mut matches: Vec<&PathBuf> = files
            .iter()
            .zip(&names)
            .filter(|(path, stem)| {
                stem.to_lowercase().starts_with(&wanted)
                    || file_stem_without_mcf(path)
                        .is_some_and(|fs| fs.to_lowercase().starts_with(&wanted))
            })
            .map(|(p, _)| p)
            .collect();
        if matches.is_empty() {
            matches = files
                .iter()
                .zip(&names)
                .filter(|(path, stem)| {
                    stem.to_lowercase().contains(&wanted)
                        || file_stem_without_mcf(path)
                            .is_some_and(|fs| fs.to_lowercase().contains(&wanted))
                })
                .map(|(p, _)| p)
                .collect();
        }
        return match matches.len() {
            0 => Err(Usage(format!(
                "no drafter matches {raw} in {}; `mantle ls` lists discovered models",
                dir.display()
            ))
            .into()),
            1 => Ok(Some(matches[0].clone())),
            _ if !interactive() => {
                let labels: Vec<String> = matches.iter().map(|p| catalog::model_name(p)).collect();
                Err(Usage(format!(
                    "{raw} matches {} drafters; name one of: {}",
                    matches.len(),
                    labels.join(", ")
                ))
                .into())
            }
            _ => {
                let infos: Vec<ModelInfo> = matches.iter().map(|p| catalog::describe(p)).collect();
                pick_drafter_interactive(&infos, Some(dir), initial_drafter, target_family)
            }
        };
    }

    if !interactive() {
        return Err(Usage("pass a drafter name or `off`: /draft <name|off>".to_string()).into());
    }
    let Some(dir) = dir else {
        return Err(Usage(format!(
            "no models directory is set; pass a .mcf path or set models_dir in {}",
            config_hint()
        ))
        .into());
    };
    let infos: Vec<ModelInfo> = discover_mcf_models(dir)
        .map_err(Usage)?
        .iter()
        .map(|p| catalog::describe(p))
        .filter(|m| m.is_drafter)
        .collect();
    if infos.is_empty() {
        return Err(Usage(format!("no drafter .mcf models found in {}", dir.display())).into());
    }
    pick_drafter_interactive(&infos, Some(dir), initial_drafter, target_family)
}

fn pick_drafter_interactive(
    drafters: &[ModelInfo],
    base_dir: Option<&Path>,
    initial_drafter: Option<&Path>,
    target_family: Option<&str>,
) -> Result<Option<PathBuf>, Box<dyn std::error::Error>> {
    let title = target_family.unwrap_or("drafter");
    let req = PickRequest {
        title,
        base_dir,
        models: drafters,
        drafters,
        default_model: None,
        allow_all: false,
        context: 0,
        available_memory: catalog::available_memory(),
        hide_drafters: false,
        start_in_variants: false,
        allow_drafter: false,
        initial_drafter,
        drafter_only: true,
    };
    match crate::picker::run_picker(&req) {
        PickOutcome::One { path, .. } => Ok(Some(path)),
        PickOutcome::NoDrafter => Ok(None),
        PickOutcome::All { mut paths, .. } => Ok(paths.drain(..).next()),
        PickOutcome::Cancelled => Err(Usage("no drafter chosen".to_string()).into()),
        PickOutcome::Fallback => {
            let mut rows = vec!["none (disable speculative drafter)".to_string()];
            rows.extend(catalog::variant_rows(drafters, 0, req.available_memory));
            let mut names = vec!["none".to_string()];
            names.extend(drafters.iter().map(|d| d.name.clone()));
            let default = initial_drafter
                .and_then(|cur| drafters.iter().position(|d| d.path == cur).map(|i| i + 1))
                .or(Some(0));
            let menu_title = format!("Drafters for {title}:");
            let menu = Menu {
                title: &menu_title,
                rows: &rows,
                names: &names,
                default,
                allow_all: false,
            };
            match menu
                .choose(&mut std::io::stdin().lock(), &mut std::io::stderr())
                .map_err(Usage)?
            {
                Choice::One(0) => Ok(None),
                Choice::One(idx) => Ok(Some(drafters[idx - 1].path.clone())),
                Choice::All => unreachable!("drafter menu does not offer all"),
            }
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
    drafters: &[ModelInfo],
    lookup: &Lookup<'_>,
    chooser: Option<&mut dyn Chooser>,
    asked: &str,
) -> Result<ResolvedModels, Box<dyn std::error::Error>> {
    let Some(chooser) = chooser else {
        let names: Vec<String> = variants.iter().map(|v| v.name.clone()).collect();
        return Err(Usage(format!(
            "{asked} matches {} models; name one of: {}",
            variants.len(),
            names.join(", ")
        ))
        .into());
    };
    let req = PickRequest {
        title: asked,
        base_dir: lookup.dir.as_deref(),
        models: variants,
        drafters,
        default_model: lookup.default_model,
        allow_all: lookup.allow_all,
        context: lookup.context,
        available_memory: catalog::available_memory(),
        hide_drafters: lookup.exclude_drafters,
        start_in_variants: true,
        allow_drafter: lookup.allow_drafter,
        initial_drafter: lookup.initial_drafter,
        drafter_only: false,
    };
    chooser
        .pick_variants_with_drafter(&req)
        .map_err(|e| Usage(e).into())
}

/// No model argument: the family menu on a terminal, else `default_model`.
fn resolve_unnamed(
    lookup: &Lookup<'_>,
    chooser: Option<&mut dyn Chooser>,
) -> Result<ResolvedModels, Box<dyn std::error::Error>> {
    let Some(chooser) = chooser else {
        if let Some(default) = lookup.default_model.filter(|d| !d.trim().is_empty()) {
            let named = Lookup {
                name: Some(default),
                ..lookup.clone()
            };
            return resolve_models_with_drafter(&named, None);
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
    let title = dir.display().to_string();
    let req = PickRequest {
        title: &title,
        base_dir: Some(dir.as_path()),
        models: &infos,
        drafters: &[],
        default_model: lookup.default_model,
        allow_all: lookup.allow_all,
        context: lookup.context,
        available_memory: catalog::available_memory(),
        hide_drafters: lookup.exclude_drafters,
        start_in_variants: false,
        allow_drafter: lookup.allow_drafter,
        initial_drafter: lookup.initial_drafter,
        drafter_only: false,
    };
    chooser
        .pick_catalog_with_drafter(&req)
        .map_err(|e| Usage(e).into())
}

/// Maximum directory depth below `models_dir` scanned for `.mcf` files
/// (`0` scans only `models_dir`; `3` covers nested family/variant/shard trees).
pub const MAX_DISCOVER_DEPTH: usize = 3;

/// True when `path` is a secondary shard of a split container. The shard
/// index comes from the container's `SplitManifest`, never from its filename.
fn is_secondary_split_shard(path: &Path) -> bool {
    let Ok(file) = mcf::File::open(path) else {
        return false;
    };
    matches!(
        mcf::read_split_manifest(&file),
        Ok(Some(manifest)) if !manifest.is_primary()
    )
}

/// Sorted `.mcf` files under `dir`, recursing up to [`MAX_DISCOVER_DEPTH`]
/// subdirectory levels without following directory symlinks.
///
/// Discovered paths keep their containing directory so callers can locate
/// companion split shards and external projector files beside the container.
pub fn discover_mcf_models(dir: &Path) -> Result<Vec<PathBuf>, String> {
    discover_mcf_models_within(dir, MAX_DISCOVER_DEPTH)
}

/// Sorted `.mcf` files under `dir` within `max_depth` subdirectory levels.
pub fn discover_mcf_models_within(dir: &Path, max_depth: usize) -> Result<Vec<PathBuf>, String> {
    if dir.as_os_str().is_empty() {
        return Err("models directory is empty".into());
    }
    let meta = std::fs::metadata(dir).map_err(|e| format!("{e}"))?;
    if !meta.is_dir() {
        return Err(format!("models path is not a directory: {}", dir.display()));
    }
    let mut models = Vec::new();
    collect_mcf_models(dir, 0, max_depth, &mut models)?;
    models.sort();
    Ok(models)
}

fn collect_mcf_models(
    dir: &Path,
    depth: usize,
    max_depth: usize,
    models: &mut Vec<PathBuf>,
) -> Result<(), String> {
    let entries = match std::fs::read_dir(dir) {
        Ok(entries) => entries,
        Err(err) if depth == 0 => return Err(format!("{err}")),
        Err(_) => return Ok(()),
    };
    for entry in entries {
        let entry = match entry {
            Ok(entry) => entry,
            Err(err) if depth == 0 => return Err(format!("{err}")),
            Err(_) => continue,
        };
        let Ok(ft) = entry.file_type() else {
            continue;
        };
        let path = entry.path();
        if ft.is_dir() {
            if depth < max_depth {
                collect_mcf_models(&path, depth + 1, max_depth, models)?;
            }
            continue;
        }
        if ft.is_symlink() && !path.is_file() {
            continue;
        }
        let name = entry.file_name().to_string_lossy().into_owned();
        if name.to_ascii_lowercase().ends_with(".mcf") {
            if is_secondary_split_shard(&path) {
                continue;
            }
            models.push(path);
        }
    }
    Ok(())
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
            let (family, quant) = match name.rsplit_once('.') {
                Some((family, "k4")) => (family, Some(mcf::DType::K4)),
                Some((family, "q8")) => (family, Some(mcf::DType::Q8)),
                _ => (*name, None),
            };
            let mut writer = mcf::Writer::new(
                std::fs::File::create(dir.join(format!("{name}.mcf"))).expect("create"),
            )
            .expect("writer");
            let model_info = mcf::encode_model_info(&mcf::ModelInfo {
                model_name: family.to_string(),
                ..mcf::ModelInfo::default()
            })
            .expect("model info");
            writer
                .write_section(mcf::SectionType::MODEL_INFO, 1, &model_info)
                .expect("model info section");
            if let Some(dtype) = quant {
                let quant_info = mcf::encode_quant_info_section(&[mcf::QuantRecord {
                    tensor_index: 0,
                    method: dtype.0 as u8,
                    domain: 0,
                    block_size: mcf::QUANT_BLOCK_SIZE as u16,
                    super_size: mcf::QUANT_SUPER_SIZE as u16,
                    min_clip: 0.0,
                    max_clip: 0.0,
                }])
                .expect("quant info");
                writer
                    .write_section(mcf::SectionType::QUANT_INFO, 1, &quant_info)
                    .expect("quant info section");
            }
            writer.finalise().expect("finalise");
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
            exclude_drafters: false,
            allow_drafter: false,
            initial_drafter: None,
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
        assert_eq!(
            resolve_drafter(Some("off"), Some(&dir), None, None).expect("off"),
            None
        );
        assert_eq!(
            resolve_drafter(Some("none"), Some(&dir), None, None).expect("none"),
            None
        );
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

    #[test]
    fn discovery_recurses_within_depth_limits_and_skips_dir_symlinks() {
        let root = std::env::temp_dir().join(format!("mantle-paths-rec-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&root);
        let d1 = root.join("lvl1");
        let d2 = d1.join("lvl2");
        let d3 = d2.join("lvl3");
        let d4 = d3.join("lvl4");
        std::fs::create_dir_all(&d4).expect("mkdir");
        std::fs::write(root.join("top.mcf"), b"0").expect("write");
        std::fs::write(d1.join("one.mcf"), b"1").expect("write");
        std::fs::write(d2.join("two.mcf"), b"2").expect("write");
        std::fs::write(d3.join("three.mcf"), b"3").expect("write");
        std::fs::write(d4.join("too-deep.mcf"), b"4").expect("write");
        std::fs::create_dir_all(d1.join("dir.mcf")).expect("mkdir .mcf dir");

        let external =
            std::env::temp_dir().join(format!("mantle-paths-ext-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&external);
        std::fs::create_dir_all(&external).expect("mkdir external");
        std::fs::write(external.join("outside.mcf"), b"ext").expect("write");
        #[cfg(unix)]
        std::os::unix::fs::symlink(&external, root.join("symlinked_dir")).expect("symlink");

        let found: Vec<String> = discover_mcf_models(&root)
            .expect("discover")
            .iter()
            .map(|p| {
                p.strip_prefix(&root)
                    .unwrap()
                    .to_string_lossy()
                    .replace('\\', "/")
            })
            .collect();
        assert_eq!(
            found,
            [
                "lvl1/lvl2/lvl3/three.mcf",
                "lvl1/lvl2/two.mcf",
                "lvl1/one.mcf",
                "top.mcf",
            ]
        );
        std::fs::remove_dir_all(&root).ok();
        std::fs::remove_dir_all(&external).ok();
    }
}
