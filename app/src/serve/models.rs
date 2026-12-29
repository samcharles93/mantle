//! Model catalog discovery, safe model-ID resolution, and `GET /v1/models`.

use std::collections::BTreeMap;
use std::path::{Path, PathBuf};

use axum::Json;
use axum::extract::State;
use serde::Serialize;

use crate::catalog::{self, ModelInfo};
use crate::paths;

use super::ServeState;
use super::error::ApiError;
use super::slots::SlotStatusSnapshot;

/// A validated, resolved model entry ready for a worker slot to load.
#[derive(Clone, Debug, PartialEq, Eq)]
pub(crate) struct ResolvedModel {
    pub id: String,
    pub path: PathBuf,
}

/// Safe catalog backed by an optional models directory plus explicit startup
/// model paths. HTTP clients can only address models present in this catalog.
#[derive(Clone, Debug)]
pub(crate) struct ModelCatalog {
    models_dir: Option<PathBuf>,
    // Lowercase ID -> (canonical ID, path).
    explicit: BTreeMap<String, (String, PathBuf)>,
    aliases: BTreeMap<String, (String, PathBuf)>,
}

impl ModelCatalog {
    pub(crate) fn new(models_dir: Option<PathBuf>) -> Self {
        Self {
            models_dir,
            explicit: BTreeMap::new(),
            aliases: BTreeMap::new(),
        }
    }

    /// Registers a model resolved from startup CLI flags (`--model` /
    /// `--decide-model`) under its directory-qualified ID inside the models
    /// directory, or its container model name when it lives elsewhere.
    pub(crate) fn register_startup_model(&mut self, path: &Path) -> String {
        let id = self.canonical_id(path);
        self.explicit
            .insert(id.to_ascii_lowercase(), (id.clone(), path.to_path_buf()));
        id
    }

    /// Registers a named model profile alias pointing to `path`.
    pub(crate) fn register_alias(&mut self, id: String, path: PathBuf) -> Result<(), String> {
        let clean = validate_model_id(&id).map_err(|err| err.message)?;
        let key = model_stem(clean).to_ascii_lowercase();
        let canonical_id = clean.to_string();
        self.aliases.insert(key, (canonical_id, path));
        Ok(())
    }

    /// Returns an alias target if `name` matches a registered profile alias.
    pub(crate) fn lookup_alias(&self, name: &str) -> Option<ResolvedModel> {
        let key = model_stem(name.trim()).to_ascii_lowercase();
        self.aliases.get(&key).map(|(id, path)| ResolvedModel {
            id: id.clone(),
            path: path.clone(),
        })
    }

    fn canonical_id(&self, path: &Path) -> String {
        self.models_dir
            .as_deref()
            .and_then(|dir| relative_model_id(dir, path))
            .unwrap_or_else(|| catalog::model_name(path))
    }

    // Keep discovery live without opening every container for every request.
    fn entries(&self) -> BTreeMap<String, (String, PathBuf)> {
        let mut by_key = BTreeMap::new();
        if let Some(dir) = &self.models_dir
            && let Ok(files) = paths::discover_mcf_models(dir)
        {
            for path in files {
                let id =
                    relative_model_id(dir, &path).unwrap_or_else(|| catalog::model_name(&path));
                by_key.entry(id.to_ascii_lowercase()).or_insert((id, path));
            }
        }
        for (key, entry) in &self.explicit {
            by_key.entry(key.clone()).or_insert_with(|| entry.clone());
        }
        by_key
    }

    fn is_explicit_id(&self, id: &str) -> bool {
        self.explicit.contains_key(&id.to_ascii_lowercase())
    }

    pub(crate) fn list(&self) -> Vec<ModelInfo> {
        let mut entries = BTreeMap::new();
        for (key, (id, path)) in self.entries() {
            let mut info = catalog::describe(&path);
            if info.is_drafter && !self.is_explicit_id(&id) {
                continue;
            }
            info.name = id;
            entries.insert(key, info);
        }
        for (key, (alias_id, path)) in &self.aliases {
            let mut info = catalog::describe(path);
            info.name = alias_id.clone();
            entries.insert(key.clone(), info);
        }
        entries.into_values().collect()
    }

    /// Resolves an HTTP-supplied model ID strictly against discovered `.mcf`
    /// files, explicit startup models, and configured aliases. Directory
    /// components may select models in subdirectories of `models_dir`; `.`,
    /// `..`, backslashes, and absolute paths with `/` are rejected with `400`.
    /// Standalone draft `.mcf` files are rejected so HTTP clients cannot
    /// accidentally load drafters directly.
    pub(crate) fn resolve(&self, requested: &str) -> Result<ResolvedModel, ApiError> {
        let clean = validate_model_id(requested)?;
        let key = model_stem(clean).to_ascii_lowercase();
        if let Some((alias_id, path)) = self.aliases.get(&key) {
            return Ok(ResolvedModel {
                id: alias_id.clone(),
                path: path.clone(),
            });
        }
        let entries = self.entries();
        let found = match entries.get(&key) {
            Some(found) => Some(found.clone()),
            None if key.contains('/') => None,
            None => {
                let matches: Vec<(String, PathBuf)> = entries
                    .values()
                    .filter(|(id, path)| bare_name_matches(id, path, &key))
                    .cloned()
                    .collect();
                match matches.len() {
                    0 => None,
                    1 => matches.into_iter().next(),
                    _ => {
                        let ids: Vec<&str> = matches.iter().map(|(id, _)| id.as_str()).collect();
                        return Err(ApiError::invalid_request(
                            "ambiguous_model_id",
                            format!(
                                "model id {clean:?} matches several models; use one of: {}",
                                ids.join(", ")
                            ),
                        ));
                    }
                }
            }
        };
        let Some((id, path)) = found else {
            return Err(ApiError::not_found(
                "model_not_found",
                format!("model not found: {clean}"),
            ));
        };
        if !self.is_explicit_id(&id) && catalog::is_drafter_file(&path) {
            return Err(ApiError::invalid_request(
                "invalid_model_id",
                format!(
                    "{id} is a draft model and cannot be served standalone; attach it via draft_model in config.yaml or --draft-model"
                ),
            ));
        }
        Ok(ResolvedModel { id, path })
    }
}

/// Directory-qualified model ID (`dir/sub/file.q8`) relative to `models_dir`,
/// with the `.mcf` extension removed from the file name.
fn relative_model_id(dir: &Path, path: &Path) -> Option<String> {
    if let Ok(relative) = path.strip_prefix(dir) {
        return model_id_from_relative(relative);
    }
    let dir = dir.canonicalize().ok()?;
    let path = path.canonicalize().ok()?;
    model_id_from_relative(path.strip_prefix(&dir).ok()?)
}

fn model_id_from_relative(relative: &Path) -> Option<String> {
    let mut parts = Vec::new();
    for component in relative.components() {
        match component {
            std::path::Component::CurDir => {}
            std::path::Component::Normal(part) => {
                parts.push(part.to_string_lossy().into_owned());
            }
            _ => return None,
        }
    }
    let file_name = parts.pop()?;
    let stem = model_stem(&file_name);
    if stem.is_empty() {
        return None;
    }
    parts.push(stem.to_string());
    Some(parts.join("/"))
}

fn bare_name_matches(id: &str, path: &Path, wanted: &str) -> bool {
    let leaf = id.rsplit_once('/').map_or(id, |(_, leaf)| leaf);
    leaf.eq_ignore_ascii_case(wanted) || catalog::model_name(path).eq_ignore_ascii_case(wanted)
}

pub(super) fn model_stem(name: &str) -> &str {
    match name.rsplit_once('.') {
        Some((stem, ext)) if ext.eq_ignore_ascii_case("mcf") => stem,
        _ => name,
    }
}

/// Rejects empty strings, absolute paths, backslashes, NUL bytes, `.`/`..`
/// components, and `..` substrings. Relative `/`-separated paths are allowed.
pub(crate) fn validate_model_id(raw: &str) -> Result<&str, ApiError> {
    let trimmed = raw.trim();
    let invalid =
        || ApiError::invalid_request("invalid_model_id", format!("invalid model id: {raw:?}"));
    if trimmed.is_empty()
        || trimmed.starts_with('/')
        || trimmed.ends_with('/')
        || trimmed.contains('\\')
        || trimmed.contains("..")
        || trimmed.contains('\0')
    {
        return Err(invalid());
    }
    if trimmed
        .split('/')
        .any(|component| component.is_empty() || component == ".")
    {
        return Err(invalid());
    }
    Ok(trimmed)
}

#[derive(Serialize)]
struct ModelsListResponse {
    object: &'static str,
    data: Vec<ModelEntry>,
}

#[derive(Serialize)]
struct ModelEntry {
    id: String,
    object: &'static str,
    owned_by: &'static str,
    architecture: ModelArchitecture,
    mantle: MantleModelMeta,
}

#[derive(Serialize)]
struct ModelArchitecture {
    output_modalities: [&'static str; 2],
}

#[derive(Serialize)]
struct MantleModelMeta {
    family: String,
    arch: String,
    quant: String,
    size_bytes: u64,
    max_context: u64,
    thinks: bool,
    vision: bool,
    audio: bool,
    #[serde(skip_serializing_if = "Option::is_none")]
    slot: Option<&'static str>,
    #[serde(skip_serializing_if = "Option::is_none")]
    backend: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    draft_model: Option<String>,
}

fn slot_assignment(
    model_id: &str,
    snapshot: &SlotStatusSnapshot,
) -> (Option<&'static str>, Option<String>) {
    if let Some(decide) = &snapshot.decide
        && decide
            .model
            .as_deref()
            .is_some_and(|m| m.eq_ignore_ascii_case(model_id))
    {
        return (Some("decide"), decide.backend.clone());
    }
    if snapshot
        .main
        .model
        .as_deref()
        .is_some_and(|m| m.eq_ignore_ascii_case(model_id))
    {
        return (Some("main"), snapshot.main.backend.clone());
    }
    (None, None)
}

/// `GET /v1/models` handler returning the discovered catalog with live slot
/// status.
pub(crate) async fn list_models(State(state): State<ServeState>) -> Json<serde_json::Value> {
    let snapshot = state.slots.snapshot();
    let entries: Vec<ModelEntry> = state
        .catalog
        .list()
        .into_iter()
        .map(|info| {
            let (slot, backend) = slot_assignment(&info.name, &snapshot);
            let draft_model = state.slots.draft_model_for(&info.name);
            ModelEntry {
                id: info.name,
                object: "model",
                owned_by: "mantle",
                architecture: ModelArchitecture {
                    output_modalities: ["text", "decisions"],
                },
                mantle: MantleModelMeta {
                    family: info.family,
                    arch: info.arch,
                    quant: info.quant,
                    size_bytes: info.size,
                    max_context: info.max_context,
                    thinks: info.thinks,
                    vision: info.vision,
                    audio: info.audio,
                    slot,
                    backend,
                    draft_model,
                },
            }
        })
        .collect();
    let payload = ModelsListResponse {
        object: "list",
        data: entries,
    };
    Json(serde_json::to_value(payload).expect("serialize models list"))
}

#[cfg(test)]
mod tests {
    use axum::http::StatusCode;

    use super::*;

    fn temp_models_dir(tag: &str, names: &[&str]) -> PathBuf {
        let dir =
            std::env::temp_dir().join(format!("mantle-serve-models-{tag}-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).expect("mkdir");
        for name in names {
            std::fs::write(dir.join(format!("{name}.mcf")), b"stub").expect("write");
        }
        dir
    }

    #[test]
    fn unsafe_model_ids_are_rejected_with_400() {
        for bad in [
            "",
            "   ",
            ".",
            "..",
            "../secret",
            "a//b",
            "a/",
            "/a",
            "a/./b",
            "a/../b",
            "a\\b",
            "/etc/passwd",
            "model\0name",
        ] {
            let err = validate_model_id(bad).expect_err(bad);
            assert_eq!(err.status, StatusCode::BAD_REQUEST, "{bad}");
            assert_eq!(err.code, "invalid_model_id", "{bad}");
        }
        assert_eq!(
            validate_model_id("Qwen4-35B-A3B/Qwen4-35B-A3B.q8").expect("relative id"),
            "Qwen4-35B-A3B/Qwen4-35B-A3B.q8"
        );
    }

    #[test]
    fn catalog_resolves_discovered_and_startup_models_only() {
        let dir = temp_models_dir("resolve", &["gemma-3-270m-it.k4", "granite-4.2-3b.k4"]);
        let catalog = ModelCatalog::new(Some(dir.clone()));

        let resolved = catalog.resolve("gemma-3-270m-it.k4").expect("exact");
        assert_eq!(resolved.id, "gemma-3-270m-it.k4");
        assert_eq!(resolved.path, dir.join("gemma-3-270m-it.k4.mcf"));

        let with_ext = catalog.resolve("GRANITE-4.2-3B.K4.MCF").expect("with ext");
        assert_eq!(with_ext.id, "granite-4.2-3b.k4");

        let missing = catalog.resolve("nonexistent").expect_err("404");
        assert_eq!(missing.status, StatusCode::NOT_FOUND);
        assert_eq!(missing.code, "model_not_found");
        assert_eq!(
            catalog.resolve("éabc").unwrap_err().status,
            StatusCode::NOT_FOUND
        );

        let traversal = catalog.resolve("../gemma-3-270m-it.k4").expect_err("400");
        assert_eq!(traversal.status, StatusCode::BAD_REQUEST);

        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn directory_qualified_ids_keep_same_named_files_distinct() {
        let dir = temp_models_dir("nested", &["root.q8"]);
        for rel in [
            "Qwen4-35B-A3B/Qwen4-35B-A3B.q8.mcf",
            "family-a/model.q8.mcf",
            "family-b/model.q8.mcf",
        ] {
            let path = dir.join(rel);
            std::fs::create_dir_all(path.parent().expect("parent")).expect("mkdir");
            std::fs::write(&path, b"stub").expect("write");
        }
        let catalog = ModelCatalog::new(Some(dir.clone()));

        let ids: Vec<String> = catalog.list().into_iter().map(|m| m.name).collect();
        assert_eq!(
            ids,
            vec![
                "family-a/model.q8".to_string(),
                "family-b/model.q8".to_string(),
                "Qwen4-35B-A3B/Qwen4-35B-A3B.q8".to_string(),
                "root.q8".to_string(),
            ]
        );

        let a = catalog.resolve("family-a/model.q8").expect("a");
        assert_eq!(a.id, "family-a/model.q8");
        assert_eq!(a.path, dir.join("family-a/model.q8.mcf"));
        let b = catalog.resolve("FAMILY-B/MODEL.Q8.MCF").expect("b");
        assert_eq!(b.id, "family-b/model.q8");
        assert_eq!(b.path, dir.join("family-b/model.q8.mcf"));
        let qwen = catalog
            .resolve("Qwen4-35B-A3B/Qwen4-35B-A3B.q8")
            .expect("qwen");
        assert_eq!(qwen.path, dir.join("Qwen4-35B-A3B/Qwen4-35B-A3B.q8.mcf"));

        let ambiguous = catalog.resolve("model.q8").expect_err("ambiguous");
        assert_eq!(ambiguous.status, StatusCode::BAD_REQUEST);
        assert_eq!(ambiguous.code, "ambiguous_model_id");
        assert!(
            ambiguous.message.contains("family-a/model.q8"),
            "{}",
            ambiguous.message
        );
        assert!(
            ambiguous.message.contains("family-b/model.q8"),
            "{}",
            ambiguous.message
        );

        assert_eq!(catalog.resolve("root.q8").expect("root").id, "root.q8");
        assert_eq!(
            catalog.resolve("ROOT.Q8.MCF").expect("root with ext").id,
            "root.q8"
        );
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn startup_models_use_directory_qualified_ids_inside_models_dir() {
        let dir = temp_models_dir("startup", &[]);
        let nested = dir.join("family/model.q8.mcf");
        std::fs::create_dir_all(nested.parent().expect("parent")).expect("mkdir");
        std::fs::write(&nested, b"stub").expect("write");
        let mut catalog = ModelCatalog::new(Some(dir.clone()));
        assert_eq!(catalog.register_startup_model(&nested), "family/model.q8");
        let listed: Vec<String> = catalog.list().into_iter().map(|m| m.name).collect();
        assert_eq!(listed, vec!["family/model.q8".to_string()]);

        let outside = temp_models_dir("startup-outside", &["external.q8"]);
        let external_path = outside.join("external.q8.mcf");
        let id = catalog.register_startup_model(&external_path);
        assert_eq!(id, "external.q8");
        let _ = std::fs::remove_dir_all(&dir);
        let _ = std::fs::remove_dir_all(&outside);
    }

    #[test]
    fn drafters_are_hidden_from_catalog_and_rejected_standalone_while_aliases_resolve() {
        let dir = temp_models_dir("drafter-filter", &[]);
        let write_mcf = |name: &str, cfg: &[u8]| {
            let p = dir.join(format!("{name}.mcf"));
            let out = std::fs::File::create(&p).expect("create");
            let mut w = mcf::Writer::new(out).expect("writer");
            w.write_section(mcf::SectionType::HF_CONFIG_JSON, 1, cfg)
                .expect("cfg");
            w.finalise().expect("finalise");
            p
        };
        let target = write_mcf(
            "Qwen4-35B",
            br#"{"architectures":["Qwen3MoeForCausalLM"],"model_type":"qwen3_moe"}"#,
        );
        let _dflash = write_mcf(
            "Qwen4-DFlash2",
            br#"{"architectures":["DFlash2DraftModel"],"model_type":"dflash2"}"#,
        );
        let _dspine = write_mcf(
            "Qwen4-DSpine2",
            br#"{"architectures":["Qwen4DSpine2DraftModel"],"model_type":"qwen4_dspine2"}"#,
        );

        let mut catalog = ModelCatalog::new(Some(dir.clone()));
        catalog
            .register_alias("qwen4-dspine2".to_string(), target.clone())
            .expect("alias");

        let ids: Vec<String> = catalog.list().into_iter().map(|m| m.name).collect();
        assert_eq!(
            ids,
            vec!["Qwen4-35B".to_string(), "qwen4-dspine2".to_string()]
        );

        let err = catalog
            .resolve("Qwen4-DFlash2")
            .expect_err("standalone drafter must fail");
        assert_eq!(err.status, StatusCode::BAD_REQUEST);
        assert!(err.message.contains("draft model"), "{}", err.message);

        let alias = catalog.resolve("qwen4-dspine2").expect("alias");
        assert_eq!(alias.id, "qwen4-dspine2");
        assert_eq!(alias.path, target);

        let _ = std::fs::remove_dir_all(&dir);
    }
}
