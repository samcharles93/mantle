//! `mantle serve`: OpenAI-compatible HTTP/1.1 inference server.

pub(crate) mod background;
pub(crate) mod chat;
pub(crate) mod decide;
pub(crate) mod error;
pub(crate) mod lookup_cache;
pub(crate) mod models;
mod realtime;
pub(crate) mod responses;
pub(crate) mod slots;
pub(crate) mod store;
pub(crate) mod tool_stream;
pub(crate) mod wire;

use std::collections::BTreeMap;
use std::net::SocketAddr;
use std::path::{Path, PathBuf};
use std::sync::Arc;
use std::time::Duration;

use axum::extract::{DefaultBodyLimit, State};
use axum::http::HeaderMap;
use axum::routing::{get, post};
use axum::{Json, Router};
use clap::{ArgMatches, Args};
use serde::{Deserialize, Serialize};

use crate::turn::ServeLoadOpts;
use crate::{config, paths, style, verify};

use self::background::BackgroundRegistry;
use self::error::ApiError;
use self::lookup_cache::LookupIndexCache;
use self::models::{ModelCatalog, ResolvedModel};
use self::slots::{ProductionLoader, SlotPool, SlotPoolConfig, SlotStatusSnapshot};
use self::store::ResponseStore;

/// Default maximum accepted HTTP request body size (`16 MiB`).
pub(crate) const DEFAULT_MAX_BODY_BYTES: usize = 16 * 1024 * 1024;

/// Maximum WebSocket message/audio buffer size (`2 MiB`, used by `realtime`).
pub(crate) const MAX_REQUEST_BODY_BYTES: usize = 2 * 1024 * 1024;

/// Default listen port (`MANT` on a telephone keypad).
pub(crate) const DEFAULT_SERVE_PORT: u16 = 6268;

/// Maximum consecutive ports probed above the default port when `--port` is unset.
const MAX_PORT_SCAN: u16 = 100;

/// Arguments for `mantle serve`.
#[derive(Clone, Args, Debug)]
pub(crate) struct ServeArgs {
    /// Path to YAML config file with global defaults and `models:` profiles
    #[arg(
        long = "config",
        value_name = "PATH",
        env = "MANTLE_CONFIG",
        help_heading = "Server"
    )]
    pub config: Option<PathBuf>,

    /// Bind address
    #[arg(long, default_value = "127.0.0.1", help_heading = "Server")]
    pub host: String,

    /// Listen port
    #[arg(long, default_value_t = DEFAULT_SERVE_PORT, help_heading = "Server")]
    pub port: u16,

    /// Directory of .mcf models
    ///
    /// Falls back to `MANTLE_MODELS_DIR` and `config.yaml`.
    #[arg(
        long = "models-path",
        alias = "path",
        value_name = "DIR",
        env = "MANTLE_MODELS_DIR",
        help_heading = "Server"
    )]
    pub models_path: Option<String>,

    /// Max stored responses in memory
    #[arg(
        long = "max-responses",
        value_name = "N",
        default_value_t = 256,
        help_heading = "Server"
    )]
    pub max_responses: usize,

    /// Directory for persistent `<id>.json` response records
    #[arg(
        long = "response-store-dir",
        value_name = "DIR",
        help_heading = "Server"
    )]
    pub response_store_dir: Option<PathBuf>,

    /// Expire stored responses after N seconds (0 disables)
    #[arg(
        long = "response-ttl-secs",
        value_name = "SECS",
        default_value_t = 0,
        help_heading = "Server"
    )]
    pub response_ttl_secs: u64,

    /// Max queued requests per slot before returning 429
    #[arg(
        long = "queue-limit",
        value_name = "N",
        default_value_t = 16,
        help_heading = "Server"
    )]
    pub queue_limit: usize,

    /// Max HTTP request body size in bytes
    #[arg(
        long = "max-body-bytes",
        alias = "max-request-bytes",
        value_name = "BYTES",
        default_value_t = DEFAULT_MAX_BODY_BYTES,
        help_heading = "Server"
    )]
    pub max_body_bytes: usize,

    /// Preload this model into the Main Slot at startup
    #[arg(
        short = 'm',
        long = "model",
        value_name = "NAME",
        help_heading = "Model"
    )]
    pub model: Option<String>,

    /// Main Slot execution backend
    #[arg(
        long = "backend",
        env = "MANTLE_BACKEND",
        default_value = "auto",
        value_parser = ["auto", "cpu", "cuda", "vulkan"],
        help_heading = "Model"
    )]
    pub backend: String,

    /// KV cache precision (defaults to q8; also `-ct`)
    #[arg(
        long = "cache-type",
        value_name = "TYPE",
        value_parser = ["f32", "f16", "q8", "fp4"],
        help_heading = "Model"
    )]
    pub cache_type: Option<String>,

    /// Context limit in tokens (unset fits available VRAM/RAM)
    #[arg(
        short = 'c',
        long = "max-context",
        value_name = "TOKENS",
        visible_aliases = ["max-ctx", "ctx"],
        env = "MANTLE_MAX_CONTEXT",
        help_heading = "Model"
    )]
    pub max_context: Option<usize>,

    /// Recurrent loop passes for variable-loop models such as Dory2.0 (ignored
    /// on non-looped and fixed-depth models; clamped to each model's maximum)
    #[arg(
        long = "loops",
        value_name = "N",
        env = "MANTLE_LOOPS",
        help_heading = "Model"
    )]
    pub loops: Option<usize>,

    /// Unload Main Slot after N idle seconds (0 disables)
    #[arg(
        long = "idle-unload",
        value_name = "SECS",
        default_value_t = 0,
        help_heading = "Model"
    )]
    pub idle_unload: u64,

    /// Pin a model in the dedicated Decide Slot (never evicted)
    #[arg(
        long = "decide-model",
        value_name = "NAME",
        help_heading = "Decide Slot"
    )]
    pub decide_model: Option<String>,

    /// Decide Slot execution backend
    #[arg(
        long = "decide-backend",
        value_name = "MODE",
        default_value = "auto",
        value_parser = ["auto", "cpu", "cuda", "vulkan"],
        help_heading = "Decide Slot"
    )]
    pub decide_backend: String,

    /// Decide Slot context limit in tokens
    #[arg(
        long = "decide-context",
        value_name = "N",
        default_value_t = 2048,
        help_heading = "Decide Slot"
    )]
    pub decide_context: usize,

    /// Maximum cached `/v1/decisions` and `/v1/systemone` responses (0 disables)
    #[arg(
        long = "decide-cache-size",
        value_name = "N",
        default_value_t = decide::DEFAULT_DECIDE_CACHE_SIZE,
        help_heading = "Decide Slot"
    )]
    pub decide_cache_size: usize,

    /// DSpark or sidecar (DFlash2/DSpine2) draft MCF; enables speculative decoding against it
    #[arg(
        long = "draft-model",
        value_name = "PATH",
        env = "MANTLE_DRAFT_MODEL",
        help_heading = "Performance"
    )]
    pub draft_model: Option<PathBuf>,

    /// Draft block length; 0 uses the draft config's block_size
    #[arg(
        long = "draft-tokens",
        value_name = "N",
        default_value_t = 0,
        help_heading = "Performance"
    )]
    pub draft_tokens: usize,

    /// Also accept rejected draft tokens with at least this confidence (0 to
    /// disable)
    #[arg(
        long = "draft-confidence",
        value_name = "P",
        default_value_t = 0.0,
        help_heading = "Performance"
    )]
    pub draft_confidence: f64,

    /// Enable integrated Inkling/Qwen4 MTP speculative decoding when present in the model
    #[arg(long = "mtp", env = "MANTLE_MTP", help_heading = "Performance")]
    pub mtp: bool,

    /// MTP draft tokens per round; unset uses the model's mtp_config block_size
    #[arg(
        long = "mtp-steps",
        value_name = "N",
        env = "MANTLE_MTP_STEPS",
        help_heading = "Performance"
    )]
    pub mtp_steps: Option<usize>,

    /// Hybrid verify-block rollback mode: auto, snapshot, or replay
    #[arg(
        long = "draft-verify-rollback",
        value_enum,
        default_value_t = crate::DraftVerifyRollbackArg::Auto,
        help_heading = "Performance"
    )]
    pub draft_verify_rollback: crate::DraftVerifyRollbackArg,

    /// Where DFlash 2 selector codebooks are placed on CUDA (`auto`, `host`, or `device`)
    #[arg(
        long = "draft-codebook-placement",
        value_enum,
        default_value_t = crate::DraftCodebookPlacementArg::Auto,
        help_heading = "Performance"
    )]
    pub draft_codebook_placement: crate::DraftCodebookPlacementArg,

    /// Draft up to N tokens by copying from earlier context (0 disables)
    ///
    /// Faster when replies repeat earlier context, such as code edits.
    #[arg(
        long = "lookup",
        value_name = "N",
        default_value_t = 0,
        help_heading = "Performance"
    )]
    pub lookup: usize,

    /// Workspace directory to index for prompt-lookup drafting (requires --lookup)
    #[arg(
        long = "lookup-index",
        value_name = "DIR",
        help_heading = "Performance"
    )]
    pub lookup_index: Option<PathBuf>,

    /// Allowed parent directory for dynamic per-request lookup roots (repeatable)
    #[arg(
        long = "lookup-index-allow",
        value_name = "DIR",
        help_heading = "Performance"
    )]
    pub lookup_index_allow: Vec<PathBuf>,

    /// Maximum cached per-repo lookup indexes in LRU order
    #[arg(
        long = "lookup-index-max-repos",
        value_name = "N",
        default_value_t = 8,
        help_heading = "Performance"
    )]
    pub lookup_index_max_repos: usize,

    /// Shared prefix KV cache for CPU batch requests, in tokens (0 disables)
    ///
    /// Lets concurrent requests sharing a system prompt skip its prefill.
    #[arg(
        long = "prefix-cache-tokens",
        value_name = "N",
        default_value_t = 1024,
        help_heading = "Performance"
    )]
    pub prefix_cache_tokens: usize,

    /// Maximum CUDA sequences parked in host RAM for prefix reuse (0 disables)
    #[arg(
        long = "max-parked-sequences",
        value_name = "N",
        default_value_t = 16,
        help_heading = "Performance"
    )]
    pub max_parked_sequences: usize,

    #[command(flatten, next_help_heading = "Performance")]
    pub specache: crate::SpecacheArgs,

    /// Integrity verification policy on load
    #[arg(
        long = "verify",
        value_name = "MODE",
        env = "MANTLE_VERIFY",
        default_value = "auto",
        value_parser = ["auto", "fast", "full", "off"],
        help_heading = "Integrity"
    )]
    pub verify: String,

    /// Ed25519 public key (path or hex) for signature verification
    #[arg(
        long = "verify-key",
        value_name = "KEY",
        env = "MANTLE_VERIFY_KEY",
        help_heading = "Integrity"
    )]
    pub verify_key: Option<String>,

    #[command(flatten, next_help_heading = "Diffusion")]
    pub sigma: crate::sigma::SigmaArgs,
}

/// Shared application state cloned into Axum handlers.
#[derive(Clone)]
pub(crate) struct ServeState {
    pub catalog: Arc<ModelCatalog>,
    pub slots: Arc<SlotPool>,
    pub store: Arc<ResponseStore>,
    pub background: Arc<BackgroundRegistry>,
    pub lookup_enabled: bool,
    pub lookup_cache: Arc<LookupIndexCache>,
    pub decision_cache: Arc<decide::DecisionCache>,
}

/// HTTP header selecting a workspace root for per-turn prompt-lookup drafting.
pub(crate) const LOOKUP_ROOT_HEADER: &str = "x-mantle-lookup-root";

#[derive(Deserialize)]
struct LookupIndexRequest {
    path: String,
    #[serde(default)]
    refresh: bool,
    #[serde(default)]
    model: Option<String>,
}

#[derive(Serialize)]
struct LookupIndexResponse {
    object: &'static str,
    path: String,
    model: String,
    tokens: usize,
    rebuilt: bool,
}

/// Resolves `X-Mantle-Lookup-Root` if present on a generation request.
pub(crate) async fn resolve_lookup_header(
    state: &ServeState,
    headers: &HeaderMap,
    model: Option<&str>,
) -> Result<Option<Arc<mantle_engine::lookup::LookupIndex>>, ApiError> {
    let Some(raw) = headers.get(LOOKUP_ROOT_HEADER) else {
        return Ok(None);
    };
    if !state.lookup_enabled {
        return Err(ApiError::invalid_request(
            "lookup_disabled",
            "prompt lookup is disabled (pass --lookup <N>)",
        ));
    }
    let raw_str = raw.to_str().map_err(|_| {
        ApiError::invalid_request("invalid_lookup_root", "X-Mantle-Lookup-Root must be UTF-8")
    })?;
    let canonical = state.lookup_cache.validate_root(raw_str)?;
    let (index, _, _) = state
        .slots
        .resolve_lookup_index(model, canonical, false, &state.lookup_cache)
        .await?;
    Ok(Some(index))
}

async fn register_lookup_index(
    State(state): State<ServeState>,
    Json(req): Json<LookupIndexRequest>,
) -> Result<Json<LookupIndexResponse>, ApiError> {
    if !state.lookup_enabled {
        return Err(ApiError::invalid_request(
            "lookup_disabled",
            "prompt lookup is disabled (pass --lookup <N>)",
        ));
    }
    let canonical = state.lookup_cache.validate_root(&req.path)?;
    let (index, model, rebuilt) = state
        .slots
        .resolve_lookup_index(
            req.model.as_deref(),
            canonical.clone(),
            req.refresh,
            &state.lookup_cache,
        )
        .await?;
    Ok(Json(LookupIndexResponse {
        object: "lookup_index",
        path: canonical.display().to_string(),
        model,
        tokens: index.tokens_len(),
        rebuilt,
    }))
}

#[derive(Serialize)]
struct HealthResponse {
    status: &'static str,
    slots: SlotStatusSnapshot,
}

async fn healthz(State(state): State<ServeState>) -> Json<HealthResponse> {
    Json(HealthResponse {
        status: "ok",
        slots: state.slots.snapshot(),
    })
}

/// Builds the Axum router with all serving routes and an explicit HTTP body cap.
pub(crate) fn router(state: ServeState, max_body_bytes: usize) -> Router {
    Router::new()
        .route("/healthz", get(healthz))
        .route("/v1/models", get(models::list_models))
        .route("/v1/realtime", get(realtime::upgrade))
        .route("/v1/responses", post(responses::create_response))
        .route(
            "/v1/responses/{id}",
            get(responses::get_response).delete(responses::delete_response),
        )
        .route(
            "/v1/responses/{id}/cancel",
            post(responses::cancel_response),
        )
        .route("/v1/chat/completions", post(chat::create_chat_completion))
        .route("/v1/decisions", post(decide::create_decision))
        .route("/v1/systemone", post(decide::create_system_one))
        .route("/v1/lookup-index", post(register_lookup_index))
        .layer(DefaultBodyLimit::max(max_body_bytes))
        .with_state(state)
}

fn bind_listener(
    addr: SocketAddr,
    explicit_port: bool,
) -> Result<(std::net::TcpListener, SocketAddr), String> {
    use std::io::ErrorKind;

    let bind_one =
        |target: SocketAddr| -> Result<(std::net::TcpListener, SocketAddr), std::io::Error> {
            let listener = std::net::TcpListener::bind(target)?;
            listener.set_nonblocking(true)?;
            let bound = listener.local_addr()?;
            Ok((listener, bound))
        };

    if explicit_port || addr.port() == 0 {
        return bind_one(addr).map_err(|err| {
            if err.kind() == ErrorKind::AddrInUse {
                format!(
                    "cannot bind {addr}: address already in use (pass --port <N> to pick another, or --port 0 for an ephemeral port)"
                )
            } else {
                format!("cannot bind {addr}: {err}")
            }
        });
    }

    for offset in 0..=MAX_PORT_SCAN {
        let Some(port) = addr.port().checked_add(offset) else {
            break;
        };
        let candidate = SocketAddr::new(addr.ip(), port);
        match bind_one(candidate) {
            Ok(bound) => return Ok(bound),
            Err(err) if err.kind() == ErrorKind::AddrInUse => continue,
            Err(err) => return Err(format!("cannot bind {candidate}: {err}")),
        }
    }

    Err(format!(
        "cannot bind {}:{}-{} (all ports in use; pass --port <N> or --port 0 for an ephemeral port)",
        addr.ip(),
        addr.port(),
        addr.port().saturating_add(MAX_PORT_SCAN)
    ))
}

struct LoadFlagCheck<'a> {
    backend: &'a str,
    loops: Option<usize>,
    mtp: bool,
    mtp_steps: Option<usize>,
    draft_model: Option<&'a PathBuf>,
    lookup: usize,
    lookup_index: Option<&'a PathBuf>,
}

fn validate_load_flags(flags: LoadFlagCheck<'_>, label: &str) -> Result<(), String> {
    let LoadFlagCheck {
        backend,
        loops,
        mtp,
        mtp_steps,
        draft_model,
        lookup,
        lookup_index,
    } = flags;
    if loops == Some(0) {
        return Err(format!("{label}: --loops must be at least 1"));
    }
    crate::turn::validate_speculative_flags(
        mtp,
        mtp_steps,
        draft_model.map(PathBuf::as_path),
        lookup,
        lookup_index.map(PathBuf::as_path),
    )
    .map_err(|err| format!("{label}: {err}"))?;
    if mtp && backend.trim().eq_ignore_ascii_case("vulkan") {
        return Err(format!(
            "{label}: --mtp is not supported on the Vulkan backend (use --backend cpu or --backend cuda)"
        ));
    }
    if let Some(draft) = draft_model {
        crate::inspect_draft_model_kind(draft)
            .map_err(|err| format!("{label}: {err}"))?
            .check_backend(backend, label)?;
    }
    if let Some(dir) = lookup_index
        && !dir.is_dir()
    {
        return Err(format!(
            "{label}: --lookup-index {} is not an existing directory",
            dir.display()
        ));
    }
    Ok(())
}

pub(crate) fn validate_serve_load_opts(opts: &ServeLoadOpts, label: &str) -> Result<(), String> {
    validate_load_flags(
        LoadFlagCheck {
            backend: &opts.backend,
            loops: opts.loops,
            mtp: opts.mtp,
            mtp_steps: opts.mtp_steps,
            draft_model: opts.draft_model.as_ref(),
            lookup: opts.lookup,
            lookup_index: opts.lookup_index.as_ref(),
        },
        label,
    )
}

fn validate_args(args: &ServeArgs) -> Result<(), String> {
    if args.queue_limit == 0 {
        return Err("--queue-limit must be at least 1".to_string());
    }
    if args.max_body_bytes == 0 {
        return Err("--max-body-bytes must be at least 1".to_string());
    }
    validate_load_flags(
        LoadFlagCheck {
            backend: &args.backend,
            loops: args.loops,
            mtp: args.mtp,
            mtp_steps: args.mtp_steps,
            draft_model: args.draft_model.as_ref(),
            lookup: args.lookup,
            lookup_index: args.lookup_index.as_ref(),
        },
        "serve",
    )
}

fn resolve_profile_target_path(
    target: &str,
    catalog: &ModelCatalog,
    models_dir: Option<&Path>,
    config_dir: Option<&Path>,
) -> Result<PathBuf, String> {
    let direct = config::resolve_profile_path(target, models_dir, config_dir, true);
    if direct.is_file() {
        return Ok(direct);
    }
    if let Ok(resolved) = catalog.resolve(target) {
        return Ok(resolved.path);
    }
    Err(format!("target model not found: {}", direct.display()))
}

type ModelProfiles = (
    BTreeMap<String, ServeLoadOpts>,
    BTreeMap<String, crate::SamplerOverrides>,
);

fn build_model_profiles(
    cfg: &config::Config,
    main_opts: &ServeLoadOpts,
    catalog: &mut ModelCatalog,
    models_dir: Option<&Path>,
    config_dir: Option<&Path>,
) -> Result<ModelProfiles, String> {
    let mut model_opts = BTreeMap::new();
    let mut model_sampling = BTreeMap::new();
    for (key, profile) in &cfg.models {
        profile.validate(key)?;
        let stem_key = models::model_stem(key.trim()).to_ascii_lowercase();
        if let Some(target_raw) = &profile.model {
            let target_path =
                resolve_profile_target_path(target_raw, catalog, models_dir, config_dir)
                    .map_err(|err| format!("models.{key}: {err}"))?;
            catalog
                .register_alias(key.clone(), target_path)
                .map_err(|err| format!("models.{key}: {err}"))?;
        }
        let mut resolved_opts =
            config::resolve_serve_load_opts(main_opts, profile, models_dir, config_dir)?;
        let label = format!("models.{key}");
        if profile.backend.is_none()
            && let Some(draft) = resolved_opts.draft_model.as_deref()
            && !resolved_opts.backend.trim().eq_ignore_ascii_case("auto")
            && crate::turn::validate_speculative_flags(
                resolved_opts.mtp,
                resolved_opts.mtp_steps,
                Some(draft),
                resolved_opts.lookup,
                resolved_opts.lookup_index.as_deref(),
            )
            .is_ok()
        {
            let kind =
                crate::inspect_draft_model_kind(draft).map_err(|err| format!("{label}: {err}"))?;
            let (effective_backend, notice) =
                kind.resolve_backend(&resolved_opts.backend, &label, true)?;
            if let Some(msg) = notice {
                style::notice(&msg);
            }
            resolved_opts.backend = effective_backend;
        }
        validate_serve_load_opts(&resolved_opts, &label)?;
        model_opts.insert(stem_key.clone(), resolved_opts);
        model_sampling.insert(stem_key, profile.sampler_overrides(cfg));
    }
    Ok((model_opts, model_sampling))
}

/// Entrypoint for `mantle serve`.
pub(crate) fn run(
    mut args: ServeArgs,
    matches: &ArgMatches,
) -> Result<(), Box<dyn std::error::Error>> {
    let (cfg, config_dir) =
        config::load_config_optional(args.config.as_deref()).map_err(paths::Usage)?;
    if !cfg.models_dir.is_empty() && !config::was_set(matches, "models_path") {
        args.models_path = Some(cfg.models_dir.clone());
    }
    if !cfg.backend.is_empty() && !config::was_set(matches, "backend") {
        args.backend = cfg.backend.clone();
    }
    validate_args(&args).map_err(paths::Usage)?;
    verify::VerifyPolicy::parse(&args.verify).map_err(paths::Usage)?;

    let addr: SocketAddr = format!("{}:{}", args.host, args.port)
        .parse()
        .map_err(|err| {
            paths::Usage(format!(
                "invalid bind address {}:{}: {err}",
                args.host, args.port
            ))
        })?;
    let explicit_port = config::was_set(matches, "port");
    let (std_listener, bound) = bind_listener(addr, explicit_port).map_err(paths::Usage)?;

    let models_dir = paths::models_dir(args.models_path.as_deref(), &cfg.models_dir);
    let mut catalog = ModelCatalog::new(models_dir.clone());

    let decide_model = match args.decide_model.as_deref() {
        Some(name) => {
            let path = slots::resolve_startup_path(name, models_dir.clone())?;
            let id = catalog.register_startup_model(&path);
            Some(ResolvedModel { id, path })
        }
        None => None,
    };

    // Unset `--cache-type` defaults to q8.
    let cache_type = args.cache_type.unwrap_or_else(|| "q8".to_string());
    let sigma = crate::sigma::Request::from_sigma_args(&args.sigma, false)?;
    let main_opts = ServeLoadOpts {
        backend: args.backend,
        cache_type: cache_type.clone(),
        max_context: args.max_context,
        loops: args.loops,
        verify: args.verify.clone(),
        verify_key: args.verify_key.clone(),
        mtp: args.mtp,
        mtp_steps: args.mtp_steps,
        draft_verify_rollback: args.draft_verify_rollback,
        draft_model: args.draft_model.clone(),
        draft_tokens: args.draft_tokens,
        draft_confidence: args.draft_confidence,
        draft_codebook_placement: args.draft_codebook_placement,
        lookup: args.lookup,
        lookup_index: args.lookup_index.clone(),
        prefix_cache_tokens: args.prefix_cache_tokens,
        max_parked_sequences: args.max_parked_sequences,
        specache: args.specache.options(),
        sigma,
    };
    let (model_opts, model_sampling) = build_model_profiles(
        &cfg,
        &main_opts,
        &mut catalog,
        models_dir.as_deref(),
        config_dir.as_deref(),
    )
    .map_err(paths::Usage)?;

    let preload_model = match args.model.as_deref() {
        Some(name) => {
            if let Some(alias) = catalog.lookup_alias(name) {
                Some(alias)
            } else {
                let path = slots::resolve_startup_path(name, models_dir.clone())?;
                let id = catalog.register_startup_model(&path);
                Some(ResolvedModel { id, path })
            }
        }
        None => None,
    };
    let decide_opts = decide_model.as_ref().map(|_| ServeLoadOpts {
        backend: args.decide_backend,
        cache_type,
        max_context: Some(args.decide_context),
        loops: None,
        verify: args.verify,
        verify_key: args.verify_key,
        // Decide replies are a few tokens; speculative drafting has nothing to copy.
        mtp: false,
        mtp_steps: None,
        draft_verify_rollback: crate::DraftVerifyRollbackArg::Auto,
        draft_model: None,
        draft_tokens: 0,
        draft_confidence: 0.0,
        draft_codebook_placement: crate::DraftCodebookPlacementArg::Auto,
        lookup: 0,
        lookup_index: None,
        prefix_cache_tokens: 0,
        max_parked_sequences: 0,
        specache: None,
        sigma: crate::sigma::Request {
            show_progress: false,
            ..crate::sigma::Request::default()
        },
    });
    let idle_unload = (args.idle_unload > 0).then(|| Duration::from_secs(args.idle_unload));

    let lookup_enabled = args.lookup > 0 || model_opts.values().any(|opts| opts.lookup > 0);
    let mut allowed_lookup_roots = args.lookup_index_allow.clone();
    if let Some(ref static_root) = args.lookup_index {
        allowed_lookup_roots.push(static_root.clone());
    }
    for opts in model_opts.values() {
        if let Some(ref dir) = opts.lookup_index {
            allowed_lookup_roots.push(dir.clone());
        }
    }
    let lookup_cache = Arc::new(
        LookupIndexCache::new(args.lookup_index_max_repos, allowed_lookup_roots)
            .with_disk_cache(crate::lookup_index::default_cache_dir()),
    );

    let catalog = Arc::new(catalog);
    let slots = Arc::new(SlotPool::start(
        SlotPoolConfig {
            main_opts,
            model_opts,
            model_sampling,
            default_sampling: cfg.global_sampler_overrides(),
            preload_model,
            decide_opts,
            decide_model,
            idle_unload,
            queue_limit: args.queue_limit,
        },
        Arc::clone(&catalog),
        Arc::new(ProductionLoader),
    )?);
    let store = Arc::new(
        ResponseStore::with_persistence(
            args.max_responses,
            args.response_store_dir.clone(),
            args.response_ttl_secs,
        )
        .map_err(paths::Usage)?,
    );

    let background = Arc::new(BackgroundRegistry::new(args.max_responses));
    let state = ServeState {
        catalog,
        slots: Arc::clone(&slots),
        store,
        background: Arc::clone(&background),
        lookup_enabled,
        lookup_cache,
        decision_cache: Arc::new(decide::DecisionCache::new(args.decide_cache_size)),
    };
    let app = router(state, args.max_body_bytes);

    let runtime = tokio::runtime::Builder::new_multi_thread()
        .enable_all()
        .build()?;
    let result = runtime.block_on(async move {
        let listener = tokio::net::TcpListener::from_std(std_listener)?;
        if bound.port() != addr.port() && addr.port() != 0 {
            style::notice(&format!(
                "port {} in use; mantle serve listening on http://{bound}",
                addr.port()
            ));
        } else {
            style::notice(&format!("mantle serve listening on http://{bound}"));
        }
        axum::serve(listener, app)
            .with_graceful_shutdown(shutdown_signal())
            .await?;
        Ok::<(), std::io::Error>(())
    });

    background.cancel_all();
    slots.shutdown();
    result.map_err(Into::into)
}

async fn shutdown_signal() {
    let ctrl_c = async {
        let _ = tokio::signal::ctrl_c().await;
    };

    #[cfg(unix)]
    let terminate = async {
        if let Ok(mut sig) =
            tokio::signal::unix::signal(tokio::signal::unix::SignalKind::terminate())
        {
            sig.recv().await;
        } else {
            std::future::pending::<()>().await;
        }
    };

    #[cfg(not(unix))]
    let terminate = std::future::pending::<()>();

    tokio::select! {
        _ = ctrl_c => {}
        _ = terminate => {}
    }
}

#[cfg(test)]
mod tests {
    use std::collections::BTreeMap;
    use std::io::{BufRead, BufReader, Read, Write};
    use std::net::TcpStream;
    use std::path::{Path, PathBuf};
    use std::sync::Barrier;
    use std::sync::atomic::Ordering;

    use mantle_app::template::{ToolCall, ToolCallFunction, Value};
    use serde_json::json;

    use super::slots::tests::{LifecycleEvent, MockLoader};
    use super::*;

    struct TestServer {
        dir: PathBuf,
        addr: SocketAddr,
        state: ServeState,
        stop_tx: Option<tokio::sync::oneshot::Sender<()>>,
        join: Option<tokio::task::JoinHandle<()>>,
    }

    impl TestServer {
        async fn start(tag: &str, loader: Arc<MockLoader>, queue_limit: usize) -> Self {
            Self::start_with_body_limit(tag, loader, queue_limit, DEFAULT_MAX_BODY_BYTES).await
        }

        async fn start_with_body_limit(
            tag: &str,
            loader: Arc<MockLoader>,
            queue_limit: usize,
            max_body_bytes: usize,
        ) -> Self {
            Self::start_configured(tag, loader, queue_limit, max_body_bytes, false, Vec::new())
                .await
        }

        async fn start_with_lookup(
            tag: &str,
            loader: Arc<MockLoader>,
            allowed_roots: Vec<PathBuf>,
        ) -> Self {
            Self::start_configured(tag, loader, 4, DEFAULT_MAX_BODY_BYTES, true, allowed_roots)
                .await
        }

        async fn start_configured(
            tag: &str,
            loader: Arc<MockLoader>,
            queue_limit: usize,
            max_body_bytes: usize,
            lookup_enabled: bool,
            allowed_roots: Vec<PathBuf>,
        ) -> Self {
            Self::start_with_loader(
                tag,
                loader as Arc<dyn slots::SlotLoader>,
                queue_limit,
                max_body_bytes,
                lookup_enabled,
                allowed_roots,
            )
            .await
        }

        async fn start_with_decide_cache_size(
            tag: &str,
            loader: Arc<MockLoader>,
            decide_cache_size: usize,
        ) -> Self {
            Self::start_with_loader_and_cache(
                tag,
                loader as Arc<dyn slots::SlotLoader>,
                4,
                DEFAULT_MAX_BODY_BYTES,
                false,
                Vec::new(),
                decide_cache_size,
            )
            .await
        }

        async fn start_with_loader(
            tag: &str,
            loader: Arc<dyn slots::SlotLoader>,
            queue_limit: usize,
            max_body_bytes: usize,
            lookup_enabled: bool,
            allowed_roots: Vec<PathBuf>,
        ) -> Self {
            Self::start_with_loader_and_cache(
                tag,
                loader,
                queue_limit,
                max_body_bytes,
                lookup_enabled,
                allowed_roots,
                decide::DEFAULT_DECIDE_CACHE_SIZE,
            )
            .await
        }

        async fn start_with_loader_and_cache(
            tag: &str,
            loader: Arc<dyn slots::SlotLoader>,
            queue_limit: usize,
            max_body_bytes: usize,
            lookup_enabled: bool,
            allowed_roots: Vec<PathBuf>,
            decide_cache_size: usize,
        ) -> Self {
            Self::start_full(
                tag,
                loader,
                queue_limit,
                max_body_bytes,
                lookup_enabled,
                allowed_roots,
                decide_cache_size,
                16,
            )
            .await
        }

        async fn start_with_store_capacity(
            tag: &str,
            loader: Arc<MockLoader>,
            store_capacity: usize,
        ) -> Self {
            Self::start_full(
                tag,
                loader as Arc<dyn slots::SlotLoader>,
                4,
                DEFAULT_MAX_BODY_BYTES,
                false,
                Vec::new(),
                decide::DEFAULT_DECIDE_CACHE_SIZE,
                store_capacity,
            )
            .await
        }

        #[allow(clippy::too_many_arguments)]
        async fn start_full(
            tag: &str,
            loader: Arc<dyn slots::SlotLoader>,
            queue_limit: usize,
            max_body_bytes: usize,
            lookup_enabled: bool,
            allowed_roots: Vec<PathBuf>,
            decide_cache_size: usize,
            store_capacity: usize,
        ) -> Self {
            let dir = std::env::temp_dir()
                .join(format!("mantle-serve-http-{tag}-{}", std::process::id()));
            let _ = std::fs::remove_dir_all(&dir);
            std::fs::create_dir_all(&dir).expect("mkdir");
            std::fs::write(dir.join("gemma-3-270m-it.k4.mcf"), b"stub").expect("write");
            std::fs::write(dir.join("granite-4.2-3b.k4.mcf"), b"stub").expect("write");
            let catalog = Arc::new(ModelCatalog::new(Some(dir.clone())));
            let opts = ServeLoadOpts {
                backend: "cpu".to_string(),
                cache_type: "q8".to_string(),
                max_context: Some(2048),
                loops: None,
                verify: "off".to_string(),
                verify_key: None,
                mtp: false,
                mtp_steps: None,
                draft_verify_rollback: crate::DraftVerifyRollbackArg::Auto,
                draft_model: None,
                draft_tokens: 0,
                draft_confidence: 0.0,
                draft_codebook_placement: crate::DraftCodebookPlacementArg::Auto,
                lookup: 0,
                lookup_index: None,
                prefix_cache_tokens: 0,
                max_parked_sequences: 16,
                specache: None,
                sigma: crate::sigma::Request {
                    show_progress: false,
                    ..crate::sigma::Request::default()
                },
            };
            let slots = Arc::new(
                SlotPool::start(
                    SlotPoolConfig {
                        main_opts: opts.clone(),
                        model_opts: BTreeMap::new(),
                        model_sampling: BTreeMap::new(),
                        default_sampling: crate::SamplerOverrides::default(),
                        preload_model: Some(catalog.resolve("granite-4.2-3b.k4").unwrap()),
                        decide_opts: Some(opts),
                        decide_model: Some(catalog.resolve("gemma-3-270m-it.k4").unwrap()),
                        idle_unload: None,
                        queue_limit,
                    },
                    Arc::clone(&catalog),
                    loader,
                )
                .expect("start slots"),
            );
            let store = Arc::new(ResponseStore::new(store_capacity));
            let state = ServeState {
                catalog,
                slots,
                store,
                background: Arc::new(BackgroundRegistry::new(store_capacity)),
                lookup_enabled,
                lookup_cache: Arc::new(LookupIndexCache::new(8, allowed_roots)),
                decision_cache: Arc::new(decide::DecisionCache::new(decide_cache_size)),
            };
            let app = router(state.clone(), max_body_bytes);
            let listener = tokio::net::TcpListener::bind("127.0.0.1:0")
                .await
                .expect("bind");
            let addr = listener.local_addr().expect("addr");
            let (stop_tx, stop_rx) = tokio::sync::oneshot::channel::<()>();
            let join = tokio::spawn(async move {
                axum::serve(listener, app)
                    .with_graceful_shutdown(async move {
                        let _ = stop_rx.await;
                    })
                    .await
                    .expect("serve");
            });
            Self {
                dir,
                addr,
                state,
                stop_tx: Some(stop_tx),
                join: Some(join),
            }
        }

        async fn shutdown(mut self) {
            if let Some(tx) = self.stop_tx.take() {
                let _ = tx.send(());
            }
            if let Some(join) = self.join.take() {
                join.await.expect("server join");
            }
            self.state.background.cancel_all();
            self.state.slots.shutdown();
            let _ = std::fs::remove_dir_all(&self.dir);
        }
    }

    fn run_async<F: std::future::Future<Output = ()>>(fut: F) {
        let runtime = tokio::runtime::Builder::new_multi_thread()
            .worker_threads(2)
            .enable_all()
            .build()
            .expect("tokio runtime");
        runtime.block_on(fut);
    }

    struct RawHttpResponse {
        status: u16,
        headers: BTreeMap<String, String>,
        body: String,
    }

    fn decode_chunked(raw: &str) -> String {
        let mut out = String::new();
        let mut rest = raw;
        while let Some((size_line, after_size)) = rest.split_once("\r\n") {
            let hex = size_line.split(';').next().unwrap_or("").trim();
            let size = usize::from_str_radix(hex, 16).unwrap_or(0);
            if size == 0 {
                break;
            }
            if after_size.len() < size {
                out.push_str(after_size);
                break;
            }
            out.push_str(&after_size[..size]);
            rest = after_size[size..].strip_prefix("\r\n").unwrap_or("");
        }
        out
    }

    fn http_request(
        addr: SocketAddr,
        method: &str,
        path: &str,
        body: Option<&serde_json::Value>,
    ) -> RawHttpResponse {
        let mut stream = TcpStream::connect(addr).expect("connect");
        let payload = body.map(|v| v.to_string()).unwrap_or_default();
        let req = if body.is_some() {
            format!(
                "{method} {path} HTTP/1.1\r\nHost: localhost\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{payload}",
                payload.len()
            )
        } else {
            format!("{method} {path} HTTP/1.1\r\nHost: localhost\r\nConnection: close\r\n\r\n")
        };
        stream.write_all(req.as_bytes()).expect("write");
        let mut raw = Vec::new();
        stream.read_to_end(&mut raw).expect("read");
        let text = String::from_utf8(raw).expect("utf8");
        let (head, raw_body) = text.split_once("\r\n\r\n").expect("http response split");
        let mut lines = head.lines();
        let status: u16 = lines
            .next()
            .expect("status line")
            .split_whitespace()
            .nth(1)
            .expect("status code")
            .parse()
            .expect("u16");
        let mut headers = BTreeMap::new();
        for line in lines {
            if let Some((k, v)) = line.split_once(':') {
                headers.insert(k.trim().to_ascii_lowercase(), v.trim().to_string());
            }
        }
        let body = if headers
            .get("transfer-encoding")
            .is_some_and(|v| v.to_ascii_lowercase().contains("chunked"))
        {
            decode_chunked(raw_body)
        } else {
            raw_body.to_string()
        };
        RawHttpResponse {
            status,
            headers,
            body,
        }
    }

    async fn req_json(
        addr: SocketAddr,
        method: &'static str,
        path: String,
        body: Option<serde_json::Value>,
    ) -> (u16, BTreeMap<String, String>, serde_json::Value) {
        tokio::task::spawn_blocking(move || {
            let resp = http_request(addr, method, &path, body.as_ref());
            let json: serde_json::Value = serde_json::from_str(&resp.body).unwrap_or_else(|e| {
                panic!(
                    "expected JSON (status {}): {e}\nbody={}",
                    resp.status, resp.body
                )
            });
            (resp.status, resp.headers, json)
        })
        .await
        .expect("http join")
    }

    async fn req_raw(
        addr: SocketAddr,
        method: &'static str,
        path: String,
        body: Option<serde_json::Value>,
    ) -> RawHttpResponse {
        tokio::task::spawn_blocking(move || http_request(addr, method, &path, body.as_ref()))
            .await
            .expect("http join")
    }

    fn parse_sse_frames(body: &str) -> Vec<(Option<String>, String)> {
        let mut frames = Vec::new();
        for block in body.split("\n\n") {
            let mut event = None;
            let mut data_lines = Vec::new();
            for line in block.lines() {
                if let Some(ev) = line.strip_prefix("event:") {
                    event = Some(ev.trim().to_string());
                } else if let Some(d) = line.strip_prefix("data:") {
                    data_lines.push(d.trim().to_string());
                }
            }
            if !data_lines.is_empty() {
                frames.push((event, data_lines.join("\n")));
            }
        }
        frames
    }

    fn sample_tool_call() -> ToolCall {
        ToolCall {
            id: "call_weather_1".to_string(),
            call_type: "function".to_string(),
            function: ToolCallFunction {
                name: "get_weather".to_string(),
                arguments: Some(Value::Object(BTreeMap::from([(
                    "city".to_string(),
                    Value::String("Sydney".to_string()),
                )]))),
            },
        }
    }

    #[test]
    fn healthz_and_models_endpoints_report_live_slots_and_modalities() {
        run_async(async {
            let server = TestServer::start("endpoints", Arc::new(MockLoader::new()), 4).await;

            let (health_status, _, health) =
                req_json(server.addr, "GET", "/healthz".to_string(), None).await;
            assert_eq!(health_status, 200);
            assert_eq!(health["status"], "ok");
            assert_eq!(health["slots"]["main"]["model"], "granite-4.2-3b.k4");
            assert_eq!(health["slots"]["decide"]["model"], "gemma-3-270m-it.k4");

            let (models_status, _, models) =
                req_json(server.addr, "GET", "/v1/models".to_string(), None).await;
            assert_eq!(models_status, 200);
            assert_eq!(models["object"], "list");
            let data = models["data"].as_array().expect("data array");
            assert_eq!(data.len(), 2);
            assert_eq!(data[0]["id"], "gemma-3-270m-it.k4");
            assert_eq!(
                data[0]["architecture"]["output_modalities"],
                json!(["text", "decisions"])
            );
            assert_eq!(data[0]["mantle"]["slot"], "decide");
            assert_eq!(data[0]["mantle"]["backend"], "mock");
            assert_eq!(data[1]["id"], "granite-4.2-3b.k4");
            assert_eq!(data[1]["mantle"]["slot"], "main");

            server.shutdown().await;
        });
    }

    #[test]
    fn unsafe_model_names_are_rejected_with_400_across_all_endpoints() {
        run_async(async {
            let server = TestServer::start("unsafe-models", Arc::new(MockLoader::new()), 4).await;
            for bad in ["../foo", "/etc/passwd", "a\\b"] {
                let (st, _, body) = req_json(
                    server.addr,
                    "POST",
                    "/v1/responses".to_string(),
                    Some(json!({ "model": bad, "input": "hi" })),
                )
                .await;
                assert_eq!(st, 400, "responses {bad}");
                assert_eq!(body["error"]["code"], "invalid_model_id");

                let (st, _, body) = req_json(
                    server.addr,
                    "POST",
                    "/v1/chat/completions".to_string(),
                    Some(json!({
                        "model": bad,
                        "messages": [{"role": "user", "content": "hi"}]
                    })),
                )
                .await;
                assert_eq!(st, 400, "chat {bad}");
                assert_eq!(body["error"]["code"], "invalid_model_id");

                let (st, _, body) = req_json(
                    server.addr,
                    "POST",
                    "/v1/decisions".to_string(),
                    Some(json!({
                        "model": bad,
                        "input": "evidence",
                        "questions": [{ "name": "q", "type": "predicate", "instructions": "yes?" }]
                    })),
                )
                .await;
                assert_eq!(st, 400, "decisions {bad}");
                assert_eq!(body["error"]["code"], "invalid_model_id");
            }
            server.shutdown().await;
        });
    }

    #[test]
    fn responses_non_streaming_chaining_store_delete_and_validation() {
        run_async(async {
            let loader = Arc::new(MockLoader::new());
            loader.profile.lock().unwrap().tool_calls = vec![sample_tool_call()];
            let server = TestServer::start("resp-chain", Arc::clone(&loader), 4).await;

            // Turn 1: stored with reasoning + message + tool call.
            let (st, _, r1) = req_json(
                server.addr,
                "POST",
                "/v1/responses".to_string(),
                Some(json!({
                    "model": "granite-4.2-3b.k4",
                    "instructions": "Be brief.",
                    "input": "Weather in Sydney?",
                    "tools": [{
                        "type": "function",
                        "name": "get_weather",
                        "description": "Weather lookup",
                        "parameters": {"type": "object", "properties": {"city": {"type": "string"}}}
                    }],
                    "tool_choice": "auto",
                    "reasoning": { "effort": "low" }
                })),
            )
            .await;
            assert_eq!(st, 200);
            let id1 = r1["id"].as_str().expect("id1").to_string();
            assert!(id1.starts_with("resp_"));
            assert_eq!(r1["object"], "response");
            assert_eq!(r1["status"], "completed");
            assert_eq!(r1["model"], "granite-4.2-3b.k4");
            assert!(r1["previous_response_id"].is_null());
            let out1 = r1["output"].as_array().expect("output");
            assert_eq!(out1[0]["type"], "reasoning");
            assert_eq!(out1[1]["type"], "message");
            assert_eq!(out1[2]["type"], "function_call");
            assert_eq!(out1[2]["call_id"], "call_weather_1");
            assert_eq!(out1[2]["name"], "get_weather");
            assert_eq!(r1["mantle"]["backend"], "mock");

            // GET retrieves stored response.
            let (st, _, fetched) =
                req_json(server.addr, "GET", format!("/v1/responses/{id1}"), None).await;
            assert_eq!(st, 200);
            assert_eq!(fetched["id"], id1);

            // Turn 2: chain with previous_response_id + function_call_output + effort=none.
            loader.profile.lock().unwrap().tool_calls.clear();
            let (st, _, r2) = req_json(
                server.addr,
                "POST",
                "/v1/responses".to_string(),
                Some(json!({
                    "model": "granite-4.2-3b.k4",
                    "previous_response_id": id1,
                    "input": [{
                        "type": "function_call_output",
                        "call_id": "call_weather_1",
                        "output": "{\"temp_c\": 21}"
                    }],
                    "reasoning": { "effort": "none" }
                })),
            )
            .await;
            assert_eq!(st, 200);
            assert_eq!(r2["previous_response_id"], id1);
            assert!(
                r2["usage"]["input_tokens_details"]["cached_tokens"]
                    .as_u64()
                    .unwrap()
                    > 0,
                "expected KV prefix reuse on chained turn: {r2}"
            );

            // Inspect recorded job 2: resolved tool name and disabled thinking.
            {
                let jobs = loader.recorded_jobs.lock().unwrap();
                let job2 = &jobs[1];
                assert!(job2.disable_thinking);
                let tool_msg = job2.messages.last().expect("tool msg");
                assert_eq!(tool_msg.role, "tool");
                assert_eq!(tool_msg.tool_call_id, "call_weather_1");
                assert_eq!(tool_msg.name, "get_weather");
            }

            // store: false omits persistence.
            let (st, _, r_ephemeral) = req_json(
                server.addr,
                "POST",
                "/v1/responses".to_string(),
                Some(json!({
                    "model": "granite-4.2-3b.k4",
                    "input": "ephemeral",
                    "store": false
                })),
            )
            .await;
            assert_eq!(st, 200);
            let ephemeral_id = r_ephemeral["id"].as_str().unwrap().to_string();
            let (st, _, _) = req_json(
                server.addr,
                "GET",
                format!("/v1/responses/{ephemeral_id}"),
                None,
            )
            .await;
            assert_eq!(st, 404);

            // DELETE removes id1; subsequent GET, DELETE, and previous_response_id return 404.
            let (st, _, del) =
                req_json(server.addr, "DELETE", format!("/v1/responses/{id1}"), None).await;
            assert_eq!(st, 200);
            assert_eq!(del["deleted"], true);

            let (st, _, _) =
                req_json(server.addr, "GET", format!("/v1/responses/{id1}"), None).await;
            assert_eq!(st, 404);

            let (st, _, prev_err) = req_json(
                server.addr,
                "POST",
                "/v1/responses".to_string(),
                Some(json!({
                    "model": "granite-4.2-3b.k4",
                    "previous_response_id": id1,
                    "input": "after delete"
                })),
            )
            .await;
            assert_eq!(st, 404);
            assert_eq!(prev_err["error"]["code"], "previous_response_not_found");

            // Unsupported media items rejected with 400 unsupported_media.
            for media_item in [
                json!({"role": "user", "content": [{"type": "input_image", "image_url": "https://example.com/a.png"}]}),
                json!({"type": "input_audio", "data": "abc"}),
                json!({"type": "input_file", "file_id": "f1"}),
            ] {
                let (st, _, err) = req_json(
                    server.addr,
                    "POST",
                    "/v1/responses".to_string(),
                    Some(json!({ "model": "granite-4.2-3b.k4", "input": [media_item] })),
                )
                .await;
                assert_eq!(st, 400);
                assert_eq!(err["error"]["code"], "unsupported_media");
            }

            // Stateless full-history replay (reasoning + message + function_call + function_call_output).
            let (st, _, r_replay) = req_json(
                server.addr,
                "POST",
                "/v1/responses".to_string(),
                Some(json!({
                    "model": "granite-4.2-3b.k4",
                    "instructions": "You are helpful.",
                    "input": [
                        { "role": "user", "content": [{ "type": "input_text", "text": "Weather?" }] },
                        { "type": "reasoning", "summary": [{ "type": "summary_text", "text": "need tool" }] },
                        { "type": "message", "role": "assistant", "content": [{ "type": "output_text", "text": "Checking." }] },
                        { "type": "function_call", "call_id": "call_r1", "name": "get_weather", "arguments": "{\"city\":\"Sydney\"}" },
                        { "type": "function_call_output", "call_id": "call_r1", "output": "{\"temp_c\": 22}" }
                    ],
                    "store": false
                })),
            )
            .await;
            assert_eq!(st, 200);
            assert_eq!(r_replay["status"], "completed");
            {
                let jobs = loader.recorded_jobs.lock().unwrap();
                let replay_job = jobs.last().expect("replay job");
                assert_eq!(replay_job.messages.len(), 4);
                assert_eq!(replay_job.messages[0].role, "system");
                assert_eq!(replay_job.messages[1].role, "user");
                assert_eq!(replay_job.messages[2].role, "assistant");
                assert_eq!(
                    replay_job.messages[2].reasoning_content.as_deref(),
                    Some("need tool")
                );
                assert_eq!(replay_job.messages[2].tool_calls.len(), 1);
                assert_eq!(replay_job.messages[3].role, "tool");
                assert_eq!(replay_job.messages[3].name, "get_weather");
            }

            server.shutdown().await;
        });
    }

    #[test]
    fn responses_streaming_sse_events_and_post_stream_store() {
        run_async(async {
            let loader = Arc::new(MockLoader::new());
            loader.profile.lock().unwrap().tool_calls = vec![sample_tool_call()];
            let server = TestServer::start("resp-sse", Arc::clone(&loader), 4).await;

            let raw = req_raw(
                server.addr,
                "POST",
                "/v1/responses".to_string(),
                Some(json!({
                    "model": "granite-4.2-3b.k4",
                    "input": "stream weather",
                    "stream": true,
                    "store": true
                })),
            )
            .await;
            assert_eq!(raw.status, 200);
            let frames = parse_sse_frames(&raw.body);
            let names: Vec<Option<&str>> = frames.iter().map(|(e, _)| e.as_deref()).collect();
            assert_eq!(
                names,
                vec![
                    Some("response.created"),
                    Some("response.output_item.added"),
                    Some("response.reasoning_text.delta"),
                    Some("response.output_item.done"),
                    Some("response.output_item.added"),
                    Some("response.output_text.delta"),
                    Some("response.output_item.done"),
                    Some("response.output_item.added"),
                    Some("response.function_call_arguments.delta"),
                    Some("response.function_call_arguments.done"),
                    Some("response.output_item.done"),
                    Some("response.completed"),
                ]
            );

            let completed: serde_json::Value =
                serde_json::from_str(&frames.last().unwrap().1).expect("completed json");
            let resp_id = completed["response"]["id"].as_str().unwrap().to_string();
            assert_eq!(completed["response"]["status"], "completed");

            // Stored after stream finished.
            let (st, _, stored) =
                req_json(server.addr, "GET", format!("/v1/responses/{resp_id}"), None).await;
            assert_eq!(st, 200);
            assert_eq!(stored["id"], resp_id);

            server.shutdown().await;
        });
    }

    #[test]
    fn audio_blocks_reach_the_slot_in_order_and_survive_response_chaining() {
        use base64::{Engine as _, engine::general_purpose::STANDARD};
        run_async(async {
            let loader = Arc::new(MockLoader::new());
            let server = TestServer::start("audio", loader.clone(), 4).await;
            let wav = include_bytes!("../../../testdata/audio/lfm3omni_test.wav");
            let clip = json!({"type":"input_audio","input_audio":{"format":"wav","data":STANDARD.encode(wav)}});
            let user = json!({"role":"user","content":[
                {"type":"text","text":"before"}, clip, {"type":"input_text","text":"after"}
            ]});
            let (status, _, reply) = req_json(
                server.addr,
                "POST",
                "/v1/chat/completions".into(),
                Some(json!({"messages":[user]})),
            )
            .await;
            assert_eq!(status, 200, "{reply}");
            for stream in [false, true] {
                let response = req_raw(
                    server.addr,
                    "POST",
                    "/v1/responses".into(),
                    Some(json!({"input":[user],"stream":stream})),
                )
                .await;
                assert_eq!(response.status, 200, "{}", response.body);
                let payload: serde_json::Value = if stream {
                    let frames = parse_sse_frames(&response.body);
                    let last: serde_json::Value =
                        serde_json::from_str(&frames.last().unwrap().1).unwrap();
                    last["response"].clone()
                } else {
                    serde_json::from_str(&response.body).unwrap()
                };
                let (status, _, child) = req_json(
                    server.addr,
                    "POST",
                    "/v1/responses".into(),
                    Some(json!({"input":"again","previous_response_id":payload["id"]})),
                )
                .await;
                assert_eq!(status, 200, "{child}");
            }
            {
                let jobs = loader.recorded_jobs.lock().unwrap();
                assert_eq!(jobs.len(), 5);
                for job in jobs.iter() {
                    assert_eq!(job.media.audio.len(), 1);
                    assert_eq!(job.media.audio[0], wav.as_slice());
                    assert_eq!(
                        serde_json::to_value(&job.messages[0].content).unwrap(),
                        json!([
                            {"type":"text","text":"before"}, {"type":"audio"}, {"type":"text","text":"after"}
                        ])
                    );
                }
            }
            for (format, data, code) in [
                ("wav", "!", "invalid_audio"),
                ("wav", "YWJj", "invalid_audio"),
                ("mp3", "YWJj", "unsupported_media"),
            ] {
                let (status, _, err) = req_json(server.addr, "POST", "/v1/chat/completions".into(),
                    Some(json!({"messages":[{"role":"user","content":[{"type":"input_audio","input_audio":{"format":format,"data":data}}]}]}))).await;
                assert_eq!(status, 400);
                assert_eq!(err["error"]["code"], code);
            }
            assert_eq!(loader.recorded_jobs.lock().unwrap().len(), 5);
            server.shutdown().await;
        });
    }

    #[test]
    fn chat_completions_non_streaming_and_streaming_wire_contract() {
        run_async(async {
            let loader = Arc::new(MockLoader::new());
            {
                let mut profile = loader.profile.lock().unwrap();
                profile.reasoning_chunks = Vec::new();
                profile.text_chunks = vec!["Hello there.".to_string()];
                profile.tool_calls = Vec::new();
            }
            let server = TestServer::start("chat-wire", Arc::clone(&loader), 4).await;

            // Non-streaming without reasoning/tool calls omits those fields.
            let (st, _, resp) = req_json(
                server.addr,
                "POST",
                "/v1/chat/completions".to_string(),
                Some(json!({
                    "model": "granite-4.2-3b.k4",
                    "messages": [
                        {"role": "developer", "content": "Be helpful."},
                        {"role": "user", "content": [{"type": "text", "text": "Hi"}]}
                    ],
                    "reasoning_effort": "none",
                    "max_completion_tokens": 64
                })),
            )
            .await;
            assert_eq!(st, 200);
            assert!(resp["id"].as_str().unwrap().starts_with("chatcmpl_"));
            assert_eq!(resp["object"], "chat.completion");
            assert_eq!(resp["choices"][0]["message"]["role"], "assistant");
            assert_eq!(resp["choices"][0]["message"]["content"], "Hello there.");
            assert!(
                resp["choices"][0]["message"]
                    .get("reasoning_content")
                    .is_none()
            );
            assert!(resp["choices"][0]["message"].get("tool_calls").is_none());
            assert_eq!(resp["choices"][0]["finish_reason"], "stop");
            assert_eq!(resp["mantle"]["backend"], "mock");

            // Verify developer mapped to system and reasoning_effort=none disabled thinking.
            {
                let jobs = loader.recorded_jobs.lock().unwrap();
                assert_eq!(jobs[0].messages[0].role, "system");
                assert!(jobs[0].disable_thinking);
                assert_eq!(jobs[0].max_output_tokens, Some(64));
            }

            // Streaming with reasoning, text, tool calls, and include_usage: true.
            {
                let mut profile = loader.profile.lock().unwrap();
                profile.reasoning_chunks = vec!["plan".to_string()];
                profile.text_chunks = vec!["Calling tool.".to_string()];
                profile.tool_calls = vec![sample_tool_call()];
            }
            let raw = req_raw(
                server.addr,
                "POST",
                "/v1/chat/completions".to_string(),
                Some(json!({
                    "model": "granite-4.2-3b.k4",
                    "messages": [
                        {"role": "developer", "content": "Be helpful."},
                        {"role": "user", "content": "Hi"},
                        {"role": "assistant", "content": "Hello there."},
                        {"role": "user", "content": "Check Sydney weather."}
                    ],
                    "tools": [{
                        "type": "function",
                        "function": {
                            "name": "get_weather",
                            "description": "Weather lookup",
                            "parameters": {"type": "object"}
                        }
                    }],
                    "stream": true,
                    "stream_options": { "include_usage": true }
                })),
            )
            .await;
            assert_eq!(raw.status, 200);
            let frames = parse_sse_frames(&raw.body);
            assert_eq!(frames.last().unwrap().1, "[DONE]");

            let chunks: Vec<serde_json::Value> = frames[..frames.len() - 1]
                .iter()
                .map(|(_, data)| serde_json::from_str(data).expect("chunk json"))
                .collect();
            assert_eq!(chunks[0]["object"], "chat.completion.chunk");
            assert_eq!(chunks[0]["choices"][0]["delta"]["role"], "assistant");
            assert_eq!(
                chunks[1]["choices"][0]["delta"]["reasoning_content"],
                "plan"
            );
            assert_eq!(chunks[2]["choices"][0]["delta"]["content"], "Calling tool.");
            assert_eq!(
                chunks[3]["choices"][0]["delta"]["tool_calls"][0]["function"]["name"],
                "get_weather"
            );
            assert_eq!(chunks[4]["choices"][0]["finish_reason"], "tool_calls");
            let usage_chunk = chunks.last().unwrap();
            assert_eq!(usage_chunk["choices"].as_array().unwrap().len(), 0);
            assert!(
                usage_chunk["usage"]["prompt_tokens_details"]["cached_tokens"]
                    .as_u64()
                    .unwrap()
                    > 0,
                "multi-turn chat completions should report cached_tokens"
            );
            assert_eq!(
                usage_chunk["usage"]["completion_tokens_details"]["reasoning_tokens"],
                1
            );

            // Unsupported media rejected with 400 unsupported_media.
            let (st, _, err) = req_json(
                server.addr,
                "POST",
                "/v1/chat/completions".to_string(),
                Some(json!({
                    "model": "granite-4.2-3b.k4",
                    "messages": [{
                        "role": "user",
                        "content": [{"type": "image_url", "image_url": {"url": "https://example.com/x.png"}}]
                    }]
                })),
            )
            .await;
            assert_eq!(st, 400);
            assert_eq!(err["error"]["code"], "unsupported_media");

            // Non-streaming with stop_reason = "length" reports finish_reason = "length".
            {
                let mut profile = loader.profile.lock().unwrap();
                profile.reasoning_chunks = Vec::new();
                profile.text_chunks = vec!["cut off".to_string()];
                profile.tool_calls = Vec::new();
                profile.stop_reason = "length";
            }
            let (st, _, len_resp) = req_json(
                server.addr,
                "POST",
                "/v1/chat/completions".to_string(),
                Some(json!({
                    "model": "granite-4.2-3b.k4",
                    "messages": [{"role": "user", "content": "count forever"}],
                    "max_tokens": 4
                })),
            )
            .await;
            assert_eq!(st, 200);
            assert_eq!(len_resp["choices"][0]["finish_reason"], "length");

            server.shutdown().await;
        });
    }

    #[test]
    fn realtime_commits_pcm_streams_text_and_cancels_without_closing_the_socket() {
        use tungstenite::{Message as Frame, WebSocket};
        fn receive(ws: &mut WebSocket<TcpStream>, kind: &str) -> serde_json::Value {
            let event: serde_json::Value =
                serde_json::from_str(ws.read().unwrap().to_text().unwrap()).unwrap();
            assert_eq!(event["type"], kind, "{event}");
            event
        }
        fn send(ws: &mut WebSocket<TcpStream>, event: serde_json::Value) {
            ws.send(Frame::Text(event.to_string().into())).unwrap();
        }
        for cancel in [false, true] {
            run_async(async {
                let gate = cancel.then(|| Arc::new(Barrier::new(2)));
                let loader = Arc::new(MockLoader {
                    gate: gate.clone(),
                    ..MockLoader::new()
                });
                let server = TestServer::start("realtime", loader.clone(), 4).await;
                let addr = server.addr;
                tokio::task::spawn_blocking(move || {
                    let tcp = TcpStream::connect(addr).unwrap();
                    tcp.set_read_timeout(Some(Duration::from_secs(5))).unwrap();
                    let (mut ws, _) = tungstenite::client(format!("ws://{addr}/v1/realtime?model=granite-4.2-3b.k4"), tcp).unwrap();
                    let session = receive(&mut ws, "session.created");
                    assert_eq!(session["session"]["input_audio_sample_rate"], 16000);
                    send(&mut ws, json!({"type":"session.update","session":{"instructions":"Transcribe","modalities":["text"]}}));
                    receive(&mut ws, "session.updated");
                    send(&mut ws, json!({"type":"input_audio_buffer.commit"}));
                    assert_eq!(receive(&mut ws, "error")["error"]["code"], "invalid_audio");
                    send(&mut ws, json!({"type":"input_audio_buffer.append","audio":"AAA="}));
                    ws.send(Frame::Binary(vec![0,64].into())).unwrap();
                    send(&mut ws, json!({"type":"input_audio_buffer.commit"}));
                    receive(&mut ws, "input_audio_buffer.committed");
                    send(&mut ws, json!({"type":"response.create"}));
                    let created = receive(&mut ws, "response.created");
                    let delta = receive(&mut ws, "response.output_text.delta");
                    assert_eq!(delta["delta"], "hello");
                    assert_eq!(delta["response_id"], created["response"]["id"]);
                    if let Some(gate) = gate {
                        ws.send(Frame::Binary(vec![1,2].into())).unwrap();
                        send(&mut ws, json!({"type":"response.cancel","response_id":delta["response_id"]}));
                        gate.wait();
                    } else {
                        assert_eq!(receive(&mut ws, "response.output_text.done")["text"], "hello");
                    }
                    let done = receive(&mut ws, "response.done");
                    assert_eq!(done["response"]["status"], if cancel {"cancelled"} else {"completed"});
                    if cancel {
                        send(&mut ws, json!({"type":"input_audio_buffer.commit"}));
                        receive(&mut ws, "input_audio_buffer.committed");
                    }
                    send(&mut ws, json!({"type":"input_audio_buffer.clear"}));
                    receive(&mut ws, "input_audio_buffer.cleared");
                    ws.close(None).unwrap();
                }).await.unwrap();
                server.shutdown().await;
                assert_eq!(loader.saw_cancel.load(Ordering::Relaxed), cancel);
                let jobs = loader.recorded_jobs.lock().unwrap();
                assert_eq!(jobs.len(), 1);
                assert_eq!(jobs[0].messages[0].text(), Some("Transcribe"));
                let (samples, rate) =
                    mantle_engine::audio::decode_wav(&jobs[0].media.audio[0]).unwrap();
                assert_eq!((samples, rate), (vec![0.0, 0.5], 16000));
            });
        }
    }

    #[test]
    fn disconnect_cancels_streaming_responses_and_chat_completions() {
        for (tag, path, body) in [
            (
                "cancel-resp",
                "/v1/responses",
                json!({"model": "granite-4.2-3b.k4", "input": "hi", "stream": true}),
            ),
            (
                "cancel-chat",
                "/v1/chat/completions",
                json!({"model": "granite-4.2-3b.k4", "messages": [{"role": "user", "content": "hi"}], "stream": true}),
            ),
        ] {
            run_async(async {
                let gate = Arc::new(Barrier::new(2));
                let loader = Arc::new(MockLoader {
                    gate: Some(Arc::clone(&gate)),
                    ..MockLoader::new()
                });
                let saw_cancel = Arc::clone(&loader.saw_cancel);
                let server = TestServer::start(tag, Arc::clone(&loader), 4).await;
                let addr = server.addr;
                let payload = body.to_string();
                let text = json!(loader.profile.lock().unwrap().text_chunks[0]).to_string();

                tokio::task::spawn_blocking(move || {
                    let mut stream = TcpStream::connect(addr).expect("connect");
                    // A missed event fails the read instead of hanging the gate.
                    stream
                        .set_read_timeout(Some(Duration::from_secs(10)))
                        .expect("read timeout");
                    let req = format!(
                        "POST {path} HTTP/1.1\r\nHost: localhost\r\nContent-Type: application/json\r\nContent-Length: {}\r\n\r\n{payload}",
                        payload.len()
                    );
                    stream.write_all(req.as_bytes()).expect("write");
                    // The handler sends its opening event before the worker takes the job,
                    // and a worker drops a job already cancelled, so the mock would never
                    // reach the barrier. The mock's text delta is emitted from inside
                    // execute_generate, past that check, so wait for it.
                    let mut reader = BufReader::new(stream);
                    let mut line = String::new();
                    loop {
                        line.clear();
                        let n = reader.read_line(&mut line).expect("read line");
                        assert!(n > 0, "unexpected EOF before the text delta");
                        if line.starts_with("data:") && line.contains(&text) {
                            break;
                        }
                    }
                    // Drop the TCP stream before releasing the barrier so Axum tears down the SSE stream.
                    drop(reader);
                    gate.wait();
                })
                .await
                .expect("client task");

                let deadline = std::time::Instant::now() + Duration::from_secs(2);
                while !saw_cancel.load(Ordering::Relaxed) && std::time::Instant::now() < deadline {
                    tokio::time::sleep(Duration::from_millis(10)).await;
                }
                assert!(
                    saw_cancel.load(Ordering::Relaxed),
                    "expected disconnect on {path} to flip cancel AtomicBool"
                );
                server.shutdown().await;
            });
        }
    }

    #[test]
    fn decisions_predicate_choice_bool_vs_string_score_and_validation() {
        run_async(async {
            let loader = Arc::new(MockLoader::new());
            loader.profile.lock().unwrap().decide_logits = vec![
                vec![3.0_f32, 1.0_f32],          // predicate
                vec![2.5_f32, 1.0_f32, 0.0_f32], // choice: bool(true) wins over string("true")
                vec![0.0_f32, 1.0_f32, 2.0_f32], // score: 3 levels
            ];
            let server = TestServer::start("decisions", Arc::clone(&loader), 4).await;

            let (st, _, resp) = req_json(
                server.addr,
                "POST",
                "/v1/decisions".to_string(),
                Some(json!({
                    "model": "default",
                    "input": "Customer invoice #4421 was charged twice.",
                    "questions": [
                        {
                            "name": "needs_human",
                            "type": "predicate",
                            "instructions": "Does this require manual billing intervention?"
                        },
                        {
                            "name": "flag_or_label",
                            "type": "choice",
                            "instructions": "Select boolean true vs string true vs false.",
                            "choices": [
                                { "value": true, "description": "JSON boolean true" },
                                { "value": "true", "description": "JSON string true" },
                                { "value": "false", "description": "JSON string false" }
                            ]
                        },
                        {
                            "name": "urgency",
                            "type": "score",
                            "instructions": "Rate response urgency.",
                            "levels": [
                                { "label": "low" },
                                { "label": "medium" },
                                { "label": "high" }
                            ]
                        }
                    ]
                })),
            )
            .await;
            assert_eq!(st, 200);
            assert_eq!(resp["model"], "gemma-3-270m-it.k4");
            assert_eq!(resp["mantle"]["slot"], "decide");
            assert_eq!(resp["usage"]["output_tokens"], 0);
            assert!(
                resp["usage"]["input_tokens_details"]["cached_tokens"]
                    .as_u64()
                    .unwrap()
                    > 0
            );

            let answers = resp["answers"].as_array().expect("answers");
            assert_eq!(answers.len(), 3);

            // Exact f64 softmax for predicate [3.0, 1.0].
            let exp_p_yes = 1.0_f64 / (1.0_f64 + (-2.0_f64).exp());
            assert_eq!(answers[0]["name"], "needs_human");
            assert_eq!(answers[0]["type"], "predicate");
            assert!((answers[0]["probability"].as_f64().unwrap() - exp_p_yes).abs() < 1e-12);
            assert!((answers[0]["confidence"].as_f64().unwrap() - exp_p_yes).abs() < 1e-12);

            // Choice preserves exact bool(true) vs string("true") distinction.
            assert_eq!(answers[1]["name"], "flag_or_label");
            assert_eq!(answers[1]["choice"].as_bool(), Some(true));
            let cprobs = answers[1]["probabilities"].as_array().unwrap();
            assert_eq!(cprobs[0]["value"].as_bool(), Some(true));
            assert_eq!(cprobs[1]["value"].as_str(), Some("true"));
            assert_eq!(cprobs[2]["value"].as_str(), Some("false"));
            let c_sum: f64 = cprobs
                .iter()
                .map(|p| p["probability"].as_f64().unwrap())
                .sum();
            assert!((c_sum - 1.0).abs() < 1e-12);

            // Now flip logits so string("true") wins over bool(true).
            loader.profile.lock().unwrap().decide_logits = vec![vec![0.5_f32, 3.0_f32]];
            let (st, _, resp_str) = req_json(
                server.addr,
                "POST",
                "/v1/decisions".to_string(),
                Some(json!({
                    "model": "granite-4.2-3b.k4",
                    "input": [{"role": "user", "content": [{"type": "input_text", "text": "evidence"}]}],
                    "questions": [{
                        "name": "kind",
                        "type": "choice",
                        "instructions": "Pick one.",
                        "choices": [{ "value": true }, { "value": "true" }]
                    }]
                })),
            )
            .await;
            assert_eq!(st, 200);
            assert_eq!(resp_str["mantle"]["slot"], "main");
            assert_eq!(resp_str["answers"][0]["choice"].as_str(), Some("true"));

            // Exact f64 softmax for score [0.0, 1.0, 2.0] with 3 levels.
            let z0 = 0.0_f64.exp();
            let z1 = 1.0_f64.exp();
            let z2 = 2.0_f64.exp();
            let z_sum = z0 + z1 + z2;
            let expected_score =
                (0.0 * (z0 / z_sum) + 1.0 * (z1 / z_sum) + 2.0 * (z2 / z_sum)) / 2.0;
            assert_eq!(answers[2]["name"], "urgency");
            assert!((answers[2]["score"].as_f64().unwrap() - expected_score).abs() < 1e-12);
            assert!((answers[2]["confidence"].as_f64().unwrap() - (z2 / z_sum)).abs() < 1e-12);
            let sprobs = answers[2]["probabilities"].as_array().unwrap();
            assert_eq!(sprobs[0]["label"], "low");
            assert_eq!(sprobs[0]["value"], 0);
            assert_eq!(sprobs[2]["label"], "high");
            assert_eq!(sprobs[2]["value"], 2);

            // Validation errors return 400.
            for invalid in [
                json!({"input": "x", "questions": []}),
                json!({"input": "", "questions": [{"name": "a", "type": "predicate", "instructions": "q"}]}),
                json!({"input": "x", "questions": [
                    {"name": "dup", "type": "predicate", "instructions": "q1"},
                    {"name": "dup", "type": "predicate", "instructions": "q2"}
                ]}),
                json!({"input": "x", "questions": [{"name": "c", "type": "choice", "instructions": "q", "choices": [{"value": "only"}]}]}),
                json!({"input": "x", "questions": [{"name": "c", "type": "choice", "instructions": "q", "choices": [{"value": 123}, {"value": "ok"}]}]}),
                json!({"input": "x", "questions": [{"name": "s", "type": "score", "instructions": "q", "levels": []}]}),
                json!({"input": [{"role": "user", "content": [{"type": "input_image", "image_url": "https://example.com/a.png"}]}], "questions": [{"name": "p", "type": "predicate", "instructions": "q"}]}),
            ] {
                let (st, _, _) = req_json(
                    server.addr,
                    "POST",
                    "/v1/decisions".to_string(),
                    Some(invalid),
                )
                .await;
                assert_eq!(st, 400);
            }

            server.shutdown().await;
        });
    }

    #[test]
    fn system_one_route_validates_rejects_non_d1_and_routes_slots() {
        run_async(async {
            let loader = Arc::new(MockLoader::new());
            let server = TestServer::start("systemone", Arc::clone(&loader), 4).await;

            // 1. Validation errors return 400 with specific error codes before touching a slot.
            for (payload, expected_code) in [
                (
                    json!({"state": null, "questions": {"q": {"type": "noul", "instructions": "yes?"}}}),
                    "invalid_state",
                ),
                (
                    json!({"state": "hello", "questions": {}}),
                    "invalid_questions",
                ),
                (
                    json!({"state": "hello", "questions": {"q": {"type": "noul", "instructions": "yes?"}}, "score_readout": "bogus"}),
                    "invalid_score_readout",
                ),
                (
                    json!({"state": "hello", "questions": {"q": {"type": "noul", "instructions": "yes?"}}, "abstain_below": 0.0}),
                    "invalid_abstain_below",
                ),
                (
                    json!({"state": "hello", "questions": {"q": {"type": "noul", "instructions": "yes?"}}, "set_size": 0}),
                    "invalid_set_size",
                ),
                (
                    json!({"state": "hello", "questions": {"b": {"type": "box", "instructions": "find cat"}}}),
                    "invalid_question",
                ),
            ] {
                let (st, _, err) = req_json(
                    server.addr,
                    "POST",
                    "/v1/systemone".to_string(),
                    Some(payload),
                )
                .await;
                assert_eq!(st, 400, "expected 400 for {expected_code}, got {err}");
                assert_eq!(err["error"]["code"], expected_code);
            }
            assert!(loader.recorded_system_one.lock().unwrap().is_empty());

            // 2. Non-D1 model rejects /v1/systemone with 400 decision_model_required.
            let valid_body = json!({
                "state": {"invoice": "INV-101", "amount": "$42.50"},
                "questions": {
                    "charged_twice": {"type": "noul", "instructions": "Was the customer double charged?"},
                    "route": {"type": "choice", "instructions": "Which team?", "criteria": {"billing": "Payment or refund", "support": null}},
                    "amount": {"type": "number", "instructions": "Invoice amount", "unit": "USD"}
                },
                "score_readout": "mean",
                "abstain_below": 0.6,
                "set_size": 8
            });
            let (st, _, err) = req_json(
                server.addr,
                "POST",
                "/v1/systemone".to_string(),
                Some(valid_body.clone()),
            )
            .await;
            assert_eq!(st, 400, "{err}");
            assert_eq!(err["error"]["code"], "decision_model_required");

            // 3. When a D1 model is active, default routes to decide slot without evicting main.
            let mut mock_answers = serde_json::Map::new();
            mock_answers.insert(
                "charged_twice".to_string(),
                json!({"type": "noul", "noul": 0.91}),
            );
            mock_answers.insert(
                "route".to_string(),
                json!({"type": "choice", "choice": "billing", "confidence": 0.94}),
            );
            mock_answers.insert(
                "amount".to_string(),
                json!({"type": "number", "number": 42.5, "unit": "USD", "found": 0.99}),
            );
            loader.profile.lock().unwrap().system_one_answers = Some(mock_answers);

            let (st, _, resp) = req_json(
                server.addr,
                "POST",
                "/v1/systemone".to_string(),
                Some(valid_body),
            )
            .await;
            assert_eq!(st, 200, "{resp}");
            assert_eq!(resp["model"], "gemma-3-270m-it.k4");
            assert_eq!(resp["mantle"]["slot"], "decide");
            assert_eq!(resp["usage"]["output_tokens"], 0);
            assert_eq!(resp["usage"]["input_tokens"], 96);
            assert_eq!(resp["answers"]["route"]["choice"], "billing");
            assert_eq!(resp["answers"]["amount"]["number"], 42.5);

            // Verify options & parsed questions reached the slot intact.
            {
                let recorded = loader.recorded_system_one.lock().unwrap();
                let job = recorded.last().expect("recorded system_one");
                assert_eq!(job.questions.len(), 3);
                assert_eq!(
                    job.options.score_readout,
                    mantle_engine::d1::prompt::ScoreReadout::Mean
                );
                assert_eq!(job.options.abstain_below, Some(0.6));
                assert_eq!(job.options.set_size_override, Some(8));
            }

            // 4. Explicit main model name routes to main slot.
            let (st, _, resp_main) = req_json(
                server.addr,
                "POST",
                "/v1/systemone".to_string(),
                Some(json!({
                    "model": "granite-4.2-3b.k4",
                    "state": "Refund requested",
                    "questions": {
                        "urgent": {"type": "noul", "instructions": "Is this urgent?"}
                    }
                })),
            )
            .await;
            assert_eq!(st, 200, "{resp_main}");
            assert_eq!(resp_main["model"], "granite-4.2-3b.k4");
            assert_eq!(resp_main["mantle"]["slot"], "main");

            server.shutdown().await;
        });
    }

    #[test]
    fn http_slot_switching_unloads_before_load_and_queue_full_returns_429() {
        run_async(async {
            // Part 1: strict unload-before-load on dynamic HTTP model switch.
            let loader = Arc::new(MockLoader::new());
            let events = Arc::clone(&loader.events);
            let server = TestServer::start("http-switch", Arc::clone(&loader), 4).await;

            let (st, _, resp) = req_json(
                server.addr,
                "POST",
                "/v1/responses".to_string(),
                Some(json!({ "model": "gemma-3-270m-it.k4", "input": "switch" })),
            )
            .await;
            assert_eq!(st, 200);
            assert_eq!(resp["model"], "gemma-3-270m-it.k4");
            assert_eq!(
                events.lock().unwrap().clone(),
                vec![
                    LifecycleEvent::Load("gemma-3-270m-it.k4".to_string()),
                    LifecycleEvent::Load("granite-4.2-3b.k4".to_string()),
                    LifecycleEvent::Drop("granite-4.2-3b.k4".to_string()),
                    LifecycleEvent::Load("gemma-3-270m-it.k4".to_string()),
                ]
            );
            server.shutdown().await;

            // Part 2: queue full over HTTP returns 429 with Retry-After: 1.
            let gate = Arc::new(Barrier::new(2));
            let busy_loader = Arc::new(MockLoader {
                gate: Some(Arc::clone(&gate)),
                ..MockLoader::new()
            });
            let busy_server = TestServer::start("http-429", Arc::clone(&busy_loader), 1).await;
            let addr = busy_server.addr;

            // Request 1 occupies the worker and waits at the barrier.
            let r1 = tokio::spawn(req_json(
                addr,
                "POST",
                "/v1/responses".to_string(),
                Some(json!({ "model": "granite-4.2-3b.k4", "input": "first" })),
            ));
            let deadline = std::time::Instant::now() + Duration::from_secs(2);
            while busy_loader.recorded_jobs.lock().unwrap().is_empty()
                && std::time::Instant::now() < deadline
            {
                tokio::time::sleep(Duration::from_millis(5)).await;
            }

            // Request 2 fills the single queue slot (`queue_limit = 1`).
            let r2 = tokio::spawn(req_json(
                addr,
                "POST",
                "/v1/responses".to_string(),
                Some(json!({ "model": "granite-4.2-3b.k4", "input": "second" })),
            ));
            // Give Request 2 a brief moment to enter the bounded mpsc channel.
            tokio::time::sleep(Duration::from_millis(40)).await;

            // Request 3 overflows immediately with 429 and Retry-After: 1.
            let (st3, headers3, body3) = req_json(
                addr,
                "POST",
                "/v1/responses".to_string(),
                Some(json!({ "model": "granite-4.2-3b.k4", "input": "third" })),
            )
            .await;
            assert_eq!(st3, 429);
            assert_eq!(headers3.get("retry-after").map(String::as_str), Some("1"));
            assert_eq!(body3["error"]["code"], "server_busy");

            // Release requests 1 and 2 cleanly.
            gate.wait();
            let (st1, _, _) = r1.await.expect("r1 join");
            assert_eq!(st1, 200);
            gate.wait();
            let (st2, _, _) = r2.await.expect("r2 join");
            assert_eq!(st2, 200);

            busy_server.shutdown().await;
        });
    }

    #[test]
    fn serve_cli_flags_parse_with_defaults_and_overrides() {
        use clap::Parser;
        // Pass explicit CLI flags for every env-backed option so ambient
        // `MANTLE_*` variables cannot affect the parsed values.
        let workspace = std::env::temp_dir().to_string_lossy().into_owned();
        let parsed = crate::Cli::try_parse_from([
            "mantle",
            "serve",
            "--host",
            "0.0.0.0",
            "--port",
            "9090",
            "--models-path",
            "/tmp/models",
            "--model",
            "granite-4.2-3b.k4",
            "--backend",
            "cpu",
            "--cache-type",
            "q8",
            "-c",
            "4096",
            "--decide-model",
            "gemma-3-270m-it.k4",
            "--decide-backend",
            "cpu",
            "--decide-context",
            "1024",
            "--idle-unload",
            "300",
            "--lookup",
            "4",
            "--lookup-index",
            workspace.as_str(),
            "--max-responses",
            "128",
            "--queue-limit",
            "8",
            "--max-body-bytes",
            "4194304",
            "--verify",
            "full",
            "--verify-key",
            "deadbeef",
        ])
        .expect("parse serve args");
        let Some(crate::Commands::Serve(args)) = parsed.command else {
            panic!("expected serve command");
        };
        assert_eq!(args.host, "0.0.0.0");
        assert_eq!(args.port, 9090);
        assert_eq!(args.models_path.as_deref(), Some("/tmp/models"));
        assert_eq!(args.model.as_deref(), Some("granite-4.2-3b.k4"));
        assert_eq!(args.backend, "cpu");
        assert_eq!(args.cache_type.as_deref(), Some("q8"));
        assert_eq!(args.max_context, Some(4096));
        assert_eq!(args.decide_model.as_deref(), Some("gemma-3-270m-it.k4"));
        assert_eq!(args.decide_backend, "cpu");
        assert_eq!(args.decide_context, 1024);
        assert_eq!(args.idle_unload, 300);
        assert_eq!(args.lookup, 4);
        assert_eq!(args.lookup_index.as_deref(), Some(Path::new(&workspace)));
        validate_args(&args).expect("lookup index with lookup is valid");
        assert_eq!(args.max_responses, 128);
        assert_eq!(args.queue_limit, 8);
        assert_eq!(args.max_body_bytes, 4 * 1024 * 1024);
        assert_eq!(args.verify, "full");
        assert_eq!(args.verify_key.as_deref(), Some("deadbeef"));

        let parsed =
            crate::Cli::try_parse_from(["mantle", "serve", "--max-request-bytes", "8388608"])
                .expect("parse --max-request-bytes alias");
        let Some(crate::Commands::Serve(alias_args)) = parsed.command else {
            panic!("expected serve command");
        };
        assert_eq!(alias_args.max_body_bytes, 8 * 1024 * 1024);

        let parsed = crate::Cli::try_parse_from(["mantle", "serve", "--max-body-bytes", "0"])
            .expect("parse zero max-body-bytes");
        let Some(crate::Commands::Serve(zero_args)) = parsed.command else {
            panic!("expected serve command");
        };
        let err = validate_args(&zero_args).expect_err("zero max-body-bytes must fail");
        assert!(err.contains("--max-body-bytes"), "{err}");

        let parsed =
            crate::Cli::try_parse_from(["mantle", "serve"]).expect("parse default serve args");
        let Some(crate::Commands::Serve(default_args)) = parsed.command else {
            panic!("expected serve command");
        };
        assert_eq!(default_args.max_body_bytes, DEFAULT_MAX_BODY_BYTES);

        let parsed =
            crate::Cli::try_parse_from(["mantle", "serve", "--lookup-index", "/tmp/workspace"])
                .expect("parse serve args");
        let Some(crate::Commands::Serve(args)) = parsed.command else {
            panic!("expected serve command");
        };
        let err = validate_args(&args).expect_err("index requires lookup");
        assert!(err.contains("--lookup"), "{err}");

        let parsed = crate::Cli::try_parse_from([
            "mantle",
            "serve",
            "--lookup",
            "4",
            "--lookup-index",
            "/definitely/missing/mantle-lookup-index",
        ])
        .expect("parse serve args");
        let Some(crate::Commands::Serve(args)) = parsed.command else {
            panic!("expected serve command");
        };
        let err = validate_args(&args).expect_err("missing directory");
        assert!(err.contains("not an existing directory"), "{err}");
    }

    #[test]
    fn stateless_large_transcript_succeeds_and_custom_body_limit_enforces_413() {
        run_async(async {
            let loader = Arc::new(MockLoader::new());
            let server = TestServer::start("large-body", loader.clone(), 4).await;

            // 45 × 50 KiB tool outputs = 2.25 MiB (> old 2 MiB cap).
            let tool_chunk = "x".repeat(50 * 1024);
            let mut chat_messages = vec![json!({"role": "user", "content": "run tools"})];
            let mut resp_input = vec![json!({
                "role": "user",
                "content": [{"type": "input_text", "text": "run tools"}]
            })];
            for i in 0..45 {
                let call_id = format!("call_{i}");
                chat_messages.push(json!({
                    "role": "assistant",
                    "content": null,
                    "tool_calls": [{
                        "id": call_id,
                        "type": "function",
                        "function": {"name": "read_blob", "arguments": "{}"}
                    }]
                }));
                chat_messages.push(json!({
                    "role": "tool",
                    "tool_call_id": call_id,
                    "content": tool_chunk
                }));
                resp_input.push(json!({
                    "type": "function_call",
                    "call_id": call_id,
                    "name": "read_blob",
                    "arguments": "{}"
                }));
                resp_input.push(json!({
                    "type": "function_call_output",
                    "call_id": call_id,
                    "output": tool_chunk
                }));
            }

            let chat_body = json!({"messages": chat_messages});
            assert!(chat_body.to_string().len() > 2 * 1024 * 1024);
            let (st, _, reply) = req_json(
                server.addr,
                "POST",
                "/v1/chat/completions".into(),
                Some(chat_body),
            )
            .await;
            assert_eq!(st, 200, "{reply}");

            let resp_body = json!({"input": resp_input});
            assert!(resp_body.to_string().len() > 2 * 1024 * 1024);
            let (st, _, reply) =
                req_json(server.addr, "POST", "/v1/responses".into(), Some(resp_body)).await;
            assert_eq!(st, 200, "{reply}");
            server.shutdown().await;

            // Custom smaller limit still enforces 413 Payload Too Large.
            let capped_server =
                TestServer::start_with_body_limit("small-body-cap", loader, 4, 1024).await;
            let oversized = json!({
                "messages": [{"role": "user", "content": "a".repeat(2048)}]
            });
            let raw = req_raw(
                capped_server.addr,
                "POST",
                "/v1/chat/completions".into(),
                Some(oversized),
            )
            .await;
            assert_eq!(raw.status, 413, "{}", raw.body);
            capped_server.shutdown().await;
        });
    }

    #[test]
    fn chat_and_responses_accept_base64_images_and_reject_invalid_media() {
        use base64::{Engine as _, engine::general_purpose::STANDARD};

        run_async(async {
            let loader = Arc::new(MockLoader::new());
            let server = TestServer::start("images", loader.clone(), 4).await;

            let png = vec![0x89, b'P', b'N', b'G', 0x0d, 0x0a, 0x1a, 0x0a, 0x00, 0x01];
            let jpeg = vec![0xff, 0xd8, 0xff, 0xe0, 0x00, 0x10];
            let png_url = format!("data:image/png;base64,{}", STANDARD.encode(&png));
            let jpeg_url = format!("data:image/jpeg;base64,{}", STANDARD.encode(&jpeg));

            // 1. Chat Completions with `image_url`.
            let chat_user = json!({
                "role": "user",
                "content": [
                    {"type": "text", "text": "describe"},
                    {"type": "image_url", "image_url": {"url": png_url}}
                ]
            });
            let (st, _, reply) = req_json(
                server.addr,
                "POST",
                "/v1/chat/completions".into(),
                Some(json!({"messages": [chat_user]})),
            )
            .await;
            assert_eq!(st, 200, "{reply}");

            // 2. Responses API with `input_image` (both non-streaming and streaming) + chaining.
            let resp_user = json!({
                "role": "user",
                "content": [
                    {"type": "input_text", "text": "what is this"},
                    {"type": "input_image", "image_url": jpeg_url}
                ]
            });
            for stream in [false, true] {
                let raw = req_raw(
                    server.addr,
                    "POST",
                    "/v1/responses".into(),
                    Some(json!({"input": [resp_user], "stream": stream})),
                )
                .await;
                assert_eq!(raw.status, 200, "{}", raw.body);
                let payload: serde_json::Value = if stream {
                    let frames = parse_sse_frames(&raw.body);
                    let last: serde_json::Value =
                        serde_json::from_str(&frames.last().unwrap().1).unwrap();
                    last["response"].clone()
                } else {
                    serde_json::from_str(&raw.body).unwrap()
                };
                let (st, _, child) = req_json(
                    server.addr,
                    "POST",
                    "/v1/responses".into(),
                    Some(json!({"input": "follow up", "previous_response_id": payload["id"]})),
                )
                .await;
                assert_eq!(st, 200, "{child}");
            }

            {
                let jobs = loader.recorded_jobs.lock().unwrap();
                assert_eq!(jobs.len(), 5);
                assert_eq!(jobs[0].media.images, vec![png.clone()]);
                assert_eq!(
                    serde_json::to_value(&jobs[0].messages[0].content).unwrap(),
                    json!([{"type": "text", "text": "describe"}, {"type": "image"}])
                );
                for job in &jobs[1..] {
                    assert_eq!(job.media.images, vec![jpeg.clone()]);
                    assert_eq!(
                        serde_json::to_value(&job.messages[0].content).unwrap(),
                        json!([{"type": "text", "text": "what is this"}, {"type": "image"}])
                    );
                }
            }

            // 3. Reject remote URLs, non-base64 data URLs, unsupported MIME, bad base64, non-image bytes.
            for (part, expected_code) in [
                (
                    json!({"type": "image_url", "image_url": {"url": "https://example.com/a.png"}}),
                    "unsupported_media",
                ),
                (
                    json!({"type": "input_image", "image_url": "http://127.0.0.1/secret.png"}),
                    "unsupported_media",
                ),
                (
                    json!({"type": "input_image", "image_url": "data:image/png,abc"}),
                    "unsupported_media",
                ),
                (
                    json!({"type": "input_image", "image_url": "data:image/webp;base64,YWJj"}),
                    "unsupported_media",
                ),
                (
                    json!({"type": "input_image", "image_url": "data:image/png;base64,!"}),
                    "invalid_image",
                ),
                (
                    json!({"type": "input_image", "image_url": format!("data:image/png;base64,{}", STANDARD.encode(b"not-a-png"))}),
                    "invalid_image",
                ),
            ] {
                let (st, _, err) = req_json(
                    server.addr,
                    "POST",
                    "/v1/chat/completions".into(),
                    Some(json!({"messages": [{"role": "user", "content": [part]}]})),
                )
                .await;
                assert_eq!(st, 400, "{err}");
                assert_eq!(err["error"]["code"], expected_code, "{err}");
            }

            // 4. Reject oversized image (>8 MiB decoded) and oversized audio (>2 MiB decoded).
            let mut huge_png = vec![0x89, b'P', b'N', b'G', 0x0d, 0x0a, 0x1a, 0x0a];
            huge_png.resize(8 * 1024 * 1024 + 1, 0);
            let huge_url = format!("data:image/png;base64,{}", STANDARD.encode(&huge_png));
            let (st, _, err) = req_json(
                server.addr,
                "POST",
                "/v1/chat/completions".into(),
                Some(json!({
                    "messages": [{"role": "user", "content": [{"type": "input_image", "image_url": huge_url}]}]
                })),
            )
            .await;
            assert_eq!(st, 400, "{err}");
            assert_eq!(err["error"]["code"], "image_too_large", "{err}");

            // Two ~1.1 MiB valid 16kHz mono PCM WAVs exceed the 2 MiB audio cap.
            let mut big_wav = Vec::with_capacity(44 + 1_100_000);
            big_wav.extend_from_slice(b"RIFF");
            big_wav.extend_from_slice(&(36u32 + 1_100_000).to_le_bytes());
            big_wav.extend_from_slice(b"WAVEfmt ");
            big_wav.extend_from_slice(&16u32.to_le_bytes());
            big_wav.extend_from_slice(&1u16.to_le_bytes());
            big_wav.extend_from_slice(&1u16.to_le_bytes());
            big_wav.extend_from_slice(&16_000u32.to_le_bytes());
            big_wav.extend_from_slice(&32_000u32.to_le_bytes());
            big_wav.extend_from_slice(&2u16.to_le_bytes());
            big_wav.extend_from_slice(&16u16.to_le_bytes());
            big_wav.extend_from_slice(b"data");
            big_wav.extend_from_slice(&1_100_000u32.to_le_bytes());
            big_wav.resize(44 + 1_100_000, 0);
            let wav_b64 = STANDARD.encode(&big_wav);
            let (st, _, err) = req_json(
                server.addr,
                "POST",
                "/v1/responses".into(),
                Some(json!({
                    "input": [{
                        "role": "user",
                        "content": [
                            {"type": "input_audio", "input_audio": {"format": "wav", "data": wav_b64}},
                            {"type": "input_audio", "input_audio": {"format": "wav", "data": wav_b64}}
                        ]
                    }]
                })),
            )
            .await;
            assert_eq!(st, 400, "{err}");
            assert_eq!(err["error"]["code"], "audio_too_large", "{err}");

            server.shutdown().await;
        });
    }

    #[test]
    fn serve_args_defaults_to_mantle_port() {
        #[derive(clap::Parser)]
        struct Wrap {
            #[command(flatten)]
            serve: ServeArgs,
        }
        let parsed = <Wrap as clap::Parser>::parse_from(["mantle"]);
        assert_eq!(parsed.serve.host, "127.0.0.1");
        assert_eq!(parsed.serve.port, 6268);
    }

    #[test]
    fn bind_listener_advances_to_next_port_when_default_is_busy() {
        let occupied = std::net::TcpListener::bind("127.0.0.1:0").expect("bind ephemeral");
        let occupied_port = occupied.local_addr().expect("local addr").port();
        let addr = SocketAddr::new(
            std::net::IpAddr::V4(std::net::Ipv4Addr::LOCALHOST),
            occupied_port,
        );
        let (listener, bound) =
            bind_listener(addr, false).expect("bind_listener must advance past busy port");
        assert!(
            bound.port() > occupied_port
                && bound.port() <= occupied_port.saturating_add(MAX_PORT_SCAN),
            "bound port {} should be > occupied port {}",
            bound.port(),
            occupied_port
        );
        drop(listener);
        drop(occupied);
    }

    #[test]
    fn bind_listener_fails_with_clear_error_when_explicit_port_is_busy() {
        let occupied = std::net::TcpListener::bind("127.0.0.1:0").expect("bind ephemeral");
        let occupied_port = occupied.local_addr().expect("local addr").port();
        let addr = SocketAddr::new(
            std::net::IpAddr::V4(std::net::Ipv4Addr::LOCALHOST),
            occupied_port,
        );
        let err = bind_listener(addr, true).expect_err("explicit busy port must fail");
        assert!(err.contains("cannot bind"), "{err}");
        assert!(err.contains(&occupied_port.to_string()), "{err}");
        assert!(err.contains("address already in use"), "{err}");
        drop(occupied);
    }

    #[test]
    fn serve_args_speculative_flags_parse_and_validate() {
        use clap::Parser;
        // Scrub MANTLE_* env vars in a child process if any speculative env
        // vars are set in the caller's shell.
        if std::env::var_os("MANTLE_MTP").is_some()
            || std::env::var_os("MANTLE_MTP_STEPS").is_some()
            || std::env::var_os("MANTLE_DRAFT_MODEL").is_some()
        {
            let exe = std::env::current_exe().expect("current exe");
            let status = std::process::Command::new(exe)
                .arg("--exact")
                .arg("serve::tests::serve_args_speculative_flags_parse_and_validate")
                .env_remove("MANTLE_MTP")
                .env_remove("MANTLE_MTP_STEPS")
                .env_remove("MANTLE_DRAFT_MODEL")
                .env_remove("MANTLE_BACKEND")
                .status()
                .expect("re-exec");
            assert!(status.success());
            return;
        }

        let parsed = crate::Cli::try_parse_from(["mantle", "serve", "--mtp", "--mtp-steps", "4"])
            .expect("parse --mtp --mtp-steps");
        let Some(crate::Commands::Serve(mtp_args)) = parsed.command else {
            panic!("expected serve command");
        };
        assert!(mtp_args.mtp);
        assert_eq!(mtp_args.mtp_steps, Some(4));
        validate_args(&mtp_args).expect("--mtp with --mtp-steps is valid");

        let write_stub = |name: &str, hf_json: &[u8]| -> PathBuf {
            let dir =
                std::env::temp_dir().join(format!("mantle-serve-draft-{}", std::process::id()));
            std::fs::create_dir_all(&dir).expect("mkdir");
            let path = dir.join(name);
            let mut w = mcf::Writer::new(std::io::Cursor::new(Vec::new())).expect("writer");
            w.write_section(mcf::SectionType::HF_CONFIG_JSON, 1, hf_json)
                .expect("cfg");
            w.finalise().expect("finalise");
            std::fs::write(&path, w.into_inner().into_inner()).expect("write");
            path
        };
        let dspark = write_stub("dspark.mcf", br#"{"architectures":["Qwen3DSparkModel"]}"#);
        let dspark_str = dspark.to_str().expect("utf8");
        let parsed = crate::Cli::try_parse_from([
            "mantle",
            "serve",
            "--draft-model",
            dspark_str,
            "--draft-tokens",
            "6",
            "--draft-confidence",
            "0.4",
        ])
        .expect("parse --draft-model");
        let Some(crate::Commands::Serve(draft_args)) = parsed.command else {
            panic!("expected serve command");
        };
        assert_eq!(draft_args.draft_model.as_deref(), Some(dspark.as_path()));
        assert_eq!(draft_args.draft_tokens, 6);
        assert!((draft_args.draft_confidence - 0.4).abs() < 1e-9);
        validate_args(&draft_args).expect("--draft-model with auto backend is valid");

        unsafe {
            std::env::remove_var("MANTLE_BACKEND");
            std::env::remove_var("MANTLE_DRAFT_MODEL");
        }
        let parsed = crate::Cli::try_parse_from([
            "mantle",
            "serve",
            "--backend",
            "cuda",
            "--draft-model",
            dspark_str,
        ])
        .expect("parse --backend cuda --draft-model");
        let Some(crate::Commands::Serve(cuda_draft)) = parsed.command else {
            panic!("expected serve command");
        };
        validate_args(&cuda_draft).expect("DSpark draft-model on cuda must pass validation");

        let parsed = crate::Cli::try_parse_from([
            "mantle",
            "serve",
            "--backend",
            "vulkan",
            "--draft-model",
            dspark_str,
        ])
        .expect("parse --backend vulkan --draft-model");
        let Some(crate::Commands::Serve(vulkan_draft)) = parsed.command else {
            panic!("expected serve command");
        };
        let err = validate_args(&vulkan_draft).expect_err("DSpark draft-model on vulkan must fail");
        assert!(err.contains("cpu or cuda only"), "{err}");

        let dflash = write_stub("dflash2.mcf", br#"{"architectures":["DFlash2DraftModel"]}"#);
        let dflash_str = dflash.to_str().expect("utf8");
        let parsed = crate::Cli::try_parse_from([
            "mantle",
            "serve",
            "--backend",
            "cuda",
            "--draft-model",
            dflash_str,
        ])
        .expect("parse --backend cuda sidecar --draft-model");
        let Some(crate::Commands::Serve(cuda_sidecar)) = parsed.command else {
            panic!("expected serve command");
        };
        validate_args(&cuda_sidecar).expect("sidecar --draft-model on cuda must pass validation");

        let parsed = crate::Cli::try_parse_from(["mantle", "serve", "--mtp-steps", "3"])
            .expect("parse --mtp-steps alone");
        let Some(crate::Commands::Serve(steps_only)) = parsed.command else {
            panic!("expected serve command");
        };
        let err = validate_args(&steps_only).expect_err("--mtp-steps without --mtp must fail");
        assert!(err.contains("--mtp"), "{err}");

        let parsed =
            crate::Cli::try_parse_from(["mantle", "serve", "--mtp", "--draft-model", "draft.mcf"])
                .expect("parse --mtp --draft-model");
        let Some(crate::Commands::Serve(both)) = parsed.command else {
            panic!("expected serve command");
        };
        let err = validate_args(&both).expect_err("--mtp and --draft-model cannot combine");
        assert!(err.contains("cannot be combined"), "{err}");

        let parsed = crate::Cli::try_parse_from(["mantle", "serve", "--lookup", "4", "--mtp"])
            .expect("parse --lookup --mtp");
        let Some(crate::Commands::Serve(lookup_mtp)) = parsed.command else {
            panic!("expected serve command");
        };
        let err = validate_args(&lookup_mtp).expect_err("--lookup and --mtp cannot combine");
        assert!(err.contains("cannot be combined"), "{err}");

        let parsed =
            crate::Cli::try_parse_from(["mantle", "serve", "--loops", "2"]).expect("parse --loops");
        let Some(crate::Commands::Serve(loop_args)) = parsed.command else {
            panic!("expected serve command");
        };
        assert_eq!(loop_args.loops, Some(2));
        validate_args(&loop_args).expect("--loops 2 is valid");

        let parsed = crate::Cli::try_parse_from(["mantle", "serve", "--loops", "0"])
            .expect("parse --loops 0");
        let Some(crate::Commands::Serve(zero_loops)) = parsed.command else {
            panic!("expected serve command");
        };
        let err = validate_args(&zero_loops).expect_err("--loops 0 must fail");
        assert!(err.contains("--loops"), "{err}");

        let parsed = crate::Cli::try_parse_from([
            "mantle",
            "serve",
            "--draft-model",
            "/nonexistent/mantle-missing-draft.mcf",
        ])
        .expect("parse missing --draft-model under auto");
        let Some(crate::Commands::Serve(missing_draft)) = parsed.command else {
            panic!("expected serve command");
        };
        let err = validate_args(&missing_draft)
            .expect_err("missing --draft-model must fail fast under backend auto");
        assert!(err.contains("open draft model"), "{err}");

        let corrupt = write_stub("corrupt.mcf", br#"{"architectures":["UnknownModel"]}"#);
        let parsed = crate::Cli::try_parse_from([
            "mantle",
            "serve",
            "--draft-model",
            corrupt.to_str().expect("utf8"),
        ])
        .expect("parse corrupt --draft-model under auto");
        let Some(crate::Commands::Serve(corrupt_draft)) = parsed.command else {
            panic!("expected serve command");
        };
        let err = validate_args(&corrupt_draft)
            .expect_err("unrecognised --draft-model must fail fast under backend auto");
        assert!(err.contains("not a recognised draft model"), "{err}");

        let parsed =
            crate::Cli::try_parse_from(["mantle", "serve", "--backend", "vulkan", "--mtp"])
                .expect("parse --backend vulkan --mtp");
        let Some(crate::Commands::Serve(vulkan_mtp)) = parsed.command else {
            panic!("expected serve command");
        };
        let err =
            validate_args(&vulkan_mtp).expect_err("--backend vulkan --mtp must fail at startup");
        assert!(err.contains("Vulkan"), "{err}");
        assert!(err.contains("--mtp"), "{err}");
    }

    #[test]
    fn responses_and_chat_stream_incremental_tool_call_argument_deltas() {
        use super::tool_stream::ToolStreamChunk;

        run_async(async {
            let loader = Arc::new(MockLoader::new());
            {
                let mut profile = loader.profile.lock().unwrap();
                profile.reasoning_chunks.clear();
                profile.text_chunks.clear();
                profile.tool_calls = vec![sample_tool_call()];
                profile.tool_stream_chunks = vec![
                    ToolStreamChunk::Start {
                        index: 0,
                        call_id: "call_1".to_string(),
                        name: "get_weather".to_string(),
                    },
                    ToolStreamChunk::ArgsDelta {
                        index: 0,
                        call_id: "call_1".to_string(),
                        name: "get_weather".to_string(),
                        delta: "{".to_string(),
                    },
                    ToolStreamChunk::ArgsDelta {
                        index: 0,
                        call_id: "call_1".to_string(),
                        name: "get_weather".to_string(),
                        delta: "\"city\":".to_string(),
                    },
                    ToolStreamChunk::ArgsDelta {
                        index: 0,
                        call_id: "call_1".to_string(),
                        name: "get_weather".to_string(),
                        delta: "\"Sydney\"}".to_string(),
                    },
                    ToolStreamChunk::Done {
                        index: 0,
                        call_id: "call_1".to_string(),
                        name: "get_weather".to_string(),
                        arguments: "{\"city\":\"Sydney\"}".to_string(),
                    },
                ];
            }
            let server = TestServer::start("tool-stream-sse", Arc::clone(&loader), 4).await;

            // Responses API: multiple response.function_call_arguments.delta before response.completed.
            let raw = req_raw(
                server.addr,
                "POST",
                "/v1/responses".to_string(),
                Some(json!({
                    "model": "granite-4.2-3b.k4",
                    "input": "stream weather",
                    "stream": true
                })),
            )
            .await;
            assert_eq!(raw.status, 200);
            let frames = parse_sse_frames(&raw.body);
            let names: Vec<Option<&str>> = frames.iter().map(|(e, _)| e.as_deref()).collect();
            assert_eq!(
                names,
                vec![
                    Some("response.created"),
                    Some("response.output_item.added"),
                    Some("response.function_call_arguments.delta"),
                    Some("response.function_call_arguments.delta"),
                    Some("response.function_call_arguments.delta"),
                    Some("response.function_call_arguments.done"),
                    Some("response.output_item.done"),
                    Some("response.completed"),
                ]
            );
            let reassembled: String = frames
                .iter()
                .filter(|(e, _)| e.as_deref() == Some("response.function_call_arguments.delta"))
                .map(|(_, data)| {
                    let v: serde_json::Value = serde_json::from_str(data).unwrap();
                    v["delta"].as_str().unwrap().to_string()
                })
                .collect();
            let parsed_args: serde_json::Value =
                serde_json::from_str(&reassembled).expect("valid JSON args");
            assert_eq!(parsed_args, json!({"city": "Sydney"}));

            // Chat Completions API: incremental delta.tool_calls chunks.
            let chat_raw = req_raw(
                server.addr,
                "POST",
                "/v1/chat/completions".to_string(),
                Some(json!({
                    "model": "granite-4.2-3b.k4",
                    "messages": [{"role": "user", "content": "stream weather"}],
                    "stream": true
                })),
            )
            .await;
            assert_eq!(chat_raw.status, 200);
            let chat_frames = parse_sse_frames(&chat_raw.body);
            let chunks: Vec<serde_json::Value> = chat_frames[..chat_frames.len() - 1]
                .iter()
                .map(|(_, data)| serde_json::from_str(data).expect("chunk json"))
                .collect();
            let chat_args: String = chunks
                .iter()
                .filter_map(|c| c["choices"][0]["delta"]["tool_calls"].as_array())
                .flat_map(|arr| arr.iter())
                .filter_map(|tc| tc["function"]["arguments"].as_str())
                .collect();
            let chat_parsed: serde_json::Value =
                serde_json::from_str(&chat_args).expect("valid chat JSON args");
            assert_eq!(chat_parsed, json!({"city": "Sydney"}));

            server.shutdown().await;
        });
    }

    async fn req_raw_with_headers(
        addr: SocketAddr,
        method: &'static str,
        path: String,
        headers: Vec<(String, String)>,
        body: Option<serde_json::Value>,
    ) -> RawHttpResponse {
        tokio::task::spawn_blocking(move || {
            let mut stream = TcpStream::connect(addr).expect("connect");
            let payload = body.map(|v| serde_json::to_vec(&v).unwrap());
            let mut req =
                format!("{method} {path} HTTP/1.1\r\nHost: localhost\r\nConnection: close\r\n");
            for (k, v) in headers {
                req.push_str(&format!("{k}: {v}\r\n"));
            }
            if let Some(ref bytes) = payload {
                req.push_str(&format!(
                    "Content-Type: application/json\r\nContent-Length: {}\r\n",
                    bytes.len()
                ));
            }
            req.push_str("\r\n");
            stream.write_all(req.as_bytes()).expect("write headers");
            if let Some(ref bytes) = payload {
                stream.write_all(bytes).expect("write body");
            }
            let mut reader = BufReader::new(stream);
            let mut status_line = String::new();
            reader.read_line(&mut status_line).expect("read status");
            let status: u16 = status_line
                .split_whitespace()
                .nth(1)
                .expect("status code")
                .parse()
                .expect("u16");
            let mut resp_headers = BTreeMap::new();
            let mut content_length: Option<usize> = None;
            loop {
                let mut line = String::new();
                reader.read_line(&mut line).expect("read header");
                let trimmed = line.trim_end_matches(['\r', '\n']);
                if trimmed.is_empty() {
                    break;
                }
                if let Some((k, v)) = trimmed.split_once(':') {
                    let key = k.trim().to_ascii_lowercase();
                    let val = v.trim().to_string();
                    if key == "content-length" {
                        content_length = val.parse().ok();
                    }
                    resp_headers.insert(key, val);
                }
            }
            let mut body_bytes = Vec::new();
            if let Some(len) = content_length {
                body_bytes.resize(len, 0);
                reader.read_exact(&mut body_bytes).expect("read exact body");
            } else {
                reader.read_to_end(&mut body_bytes).expect("read body");
            }
            RawHttpResponse {
                status,
                headers: resp_headers,
                body: String::from_utf8_lossy(&body_bytes).to_string(),
            }
        })
        .await
        .expect("http join")
    }

    #[test]
    fn lookup_index_endpoint_and_header_selection() {
        let rt = tokio::runtime::Builder::new_multi_thread()
            .worker_threads(1)
            .enable_all()
            .build()
            .expect("tokio runtime");
        rt.block_on(async {
            let base = std::env::temp_dir()
                .join(format!("mantle-serve-lookup-http-{}", std::process::id()));
            let _ = std::fs::remove_dir_all(&base);
            let allowed = base.join("allowed");
            let repo = allowed.join("repo");
            let outside = base.join("outside");
            std::fs::create_dir_all(&repo).expect("repo");
            std::fs::create_dir_all(&outside).expect("outside");
            std::fs::write(repo.join("code.txt"), "abcdab").expect("write");

            // Disabled lookup returns 400 on /v1/lookup-index.
            let disabled =
                TestServer::start("lookup-disabled", Arc::new(MockLoader::new()), 4).await;
            let res = req_raw(
                disabled.addr,
                "POST",
                "/v1/lookup-index".to_string(),
                Some(json!({"path": repo.to_string_lossy()})),
            )
            .await;
            assert_eq!(res.status, 400);
            disabled.shutdown().await;

            // Enabled lookup validates allowlist, caches index, and populates GenerateJob.
            let loader = Arc::new(MockLoader::new());
            let recorded_jobs = Arc::clone(&loader.recorded_jobs);
            let server =
                TestServer::start_with_lookup("lookup-enabled", loader, vec![allowed.clone()])
                    .await;

            let forbidden = req_raw(
                server.addr,
                "POST",
                "/v1/lookup-index".to_string(),
                Some(json!({"path": outside.to_string_lossy()})),
            )
            .await;
            assert_eq!(forbidden.status, 403);

            let reg = req_raw(
                server.addr,
                "POST",
                "/v1/lookup-index".to_string(),
                Some(json!({"path": repo.to_string_lossy(), "refresh": false})),
            )
            .await;
            assert_eq!(reg.status, 200, "{}", reg.body);
            let reg_json: serde_json::Value = serde_json::from_str(&reg.body).unwrap();
            assert_eq!(reg_json["rebuilt"], true);
            assert_eq!(reg_json["tokens"], 6);

            let chat = req_raw_with_headers(
                server.addr,
                "POST",
                "/v1/chat/completions".to_string(),
                vec![(
                    "X-Mantle-Lookup-Root".to_string(),
                    repo.to_string_lossy().to_string(),
                )],
                Some(json!({
                    "model": "granite-4.2-3b.k4",
                    "messages": [{"role": "user", "content": "hi"}]
                })),
            )
            .await;
            assert_eq!(chat.status, 200, "{}", chat.body);

            let resp = req_raw_with_headers(
                server.addr,
                "POST",
                "/v1/responses".to_string(),
                vec![(
                    "X-Mantle-Lookup-Root".to_string(),
                    repo.to_string_lossy().to_string(),
                )],
                Some(json!({
                    "model": "granite-4.2-3b.k4",
                    "input": "hi"
                })),
            )
            .await;
            assert_eq!(resp.status, 200, "{}", resp.body);

            // Turn without header passes lookup_index: None.
            let plain = req_raw(
                server.addr,
                "POST",
                "/v1/chat/completions".to_string(),
                Some(json!({
                    "model": "granite-4.2-3b.k4",
                    "messages": [{"role": "user", "content": "hi"}]
                })),
            )
            .await;
            assert_eq!(plain.status, 200);

            {
                let jobs = recorded_jobs.lock().unwrap();
                assert_eq!(jobs.len(), 3);
                assert!(jobs[0].lookup_index.is_some());
                assert!(jobs[1].lookup_index.is_some());
                assert!(jobs[2].lookup_index.is_none());
            }

            server.shutdown().await;
            let _ = std::fs::remove_dir_all(&base);
        });
    }

    #[test]
    fn cli_parses_store_and_lookup_cache_flags_with_env_scrubbed() {
        use clap::Parser;
        // Scrub MANTLE_* env vars so ambient environment cannot affect parsing.
        let saved: Vec<(String, String)> = std::env::vars()
            .filter(|(k, _)| k.starts_with("MANTLE_"))
            .collect();
        for (k, _) in &saved {
            unsafe {
                std::env::remove_var(k);
            }
        }
        let parsed = crate::Cli::try_parse_from([
            "mantle",
            "serve",
            "--response-store-dir",
            "/tmp/resp-store",
            "--response-ttl-secs",
            "120",
            "--lookup",
            "4",
            "--lookup-index-allow",
            "/tmp/a",
            "--lookup-index-allow",
            "/tmp/b",
            "--lookup-index-max-repos",
            "16",
            "--max-parked-sequences",
            "8",
        ])
        .expect("parse serve flags");
        for (k, v) in saved {
            unsafe {
                std::env::set_var(k, v);
            }
        }
        let Some(crate::Commands::Serve(args)) = parsed.command else {
            panic!("expected serve command");
        };
        assert_eq!(
            args.response_store_dir.as_deref(),
            Some(Path::new("/tmp/resp-store"))
        );
        assert_eq!(args.response_ttl_secs, 120);
        assert_eq!(
            args.lookup_index_allow,
            vec![PathBuf::from("/tmp/a"), PathBuf::from("/tmp/b")]
        );
        assert_eq!(args.lookup_index_max_repos, 16);
        assert_eq!(args.max_parked_sequences, 8);
    }

    #[test]
    fn response_format_and_text_format_enforce_json_and_reject_invalid_schemas() {
        run_async(async {
            let server = TestServer::start_with_loader(
                "json-constraint",
                Arc::new(super::slots::tests::JsonTinyFixtureLoader),
                4,
                DEFAULT_MAX_BODY_BYTES,
                false,
                Vec::new(),
            )
            .await;

            // Chat Completions: json_object produces a valid JSON object.
            let (st, _, chat_obj) = req_json(
                server.addr,
                "POST",
                "/v1/chat/completions".to_string(),
                Some(json!({
                    "model": "granite-4.2-3b.k4",
                    "messages": [{"role": "user", "content": "0"}],
                    "temperature": 0.0,
                    "max_tokens": 24,
                    "response_format": { "type": "json_object" }
                })),
            )
            .await;
            assert_eq!(st, 200, "chat json_object: {chat_obj}");
            let content = chat_obj["choices"][0]["message"]["content"]
                .as_str()
                .expect("content string");
            let parsed: serde_json::Value =
                serde_json::from_str(content).expect("chat json_object must be valid JSON");
            assert!(parsed.is_object(), "expected JSON object, got {parsed}");

            // Chat Completions: json_schema enforces required properties and types.
            let (st, _, chat_schema) = req_json(
                server.addr,
                "POST",
                "/v1/chat/completions".to_string(),
                Some(json!({
                    "model": "granite-4.2-3b.k4",
                    "messages": [{"role": "user", "content": "0"}],
                    "temperature": 0.0,
                    "max_tokens": 32,
                    "response_format": {
                        "type": "json_schema",
                        "json_schema": {
                            "name": "status_reply",
                            "schema": {
                                "type": "object",
                                "properties": {
                                    "ok": { "type": "boolean" }
                                },
                                "required": ["ok"],
                                "additionalProperties": false
                            }
                        }
                    }
                })),
            )
            .await;
            assert_eq!(st, 200, "chat json_schema: {chat_schema}");
            let content = chat_schema["choices"][0]["message"]["content"]
                .as_str()
                .expect("content string");
            let parsed: serde_json::Value =
                serde_json::from_str(content).expect("chat json_schema must be valid JSON");
            assert!(parsed["ok"].is_boolean(), "expected boolean ok in {parsed}");

            // Responses API: text.format json_object and json_schema.
            let (st, _, resp_obj) = req_json(
                server.addr,
                "POST",
                "/v1/responses".to_string(),
                Some(json!({
                    "model": "granite-4.2-3b.k4",
                    "input": "0",
                    "temperature": 0.0,
                    "max_output_tokens": 24,
                    "text": { "format": { "type": "json_object" } }
                })),
            )
            .await;
            assert_eq!(st, 200, "responses json_object: {resp_obj}");
            let text_out = resp_obj["output"][0]["content"][0]["text"]
                .as_str()
                .expect("output text");
            let parsed: serde_json::Value =
                serde_json::from_str(text_out).expect("responses json_object must be valid JSON");
            assert!(parsed.is_object(), "expected JSON object, got {parsed}");

            let (st, _, resp_schema) = req_json(
                server.addr,
                "POST",
                "/v1/responses".to_string(),
                Some(json!({
                    "model": "granite-4.2-3b.k4",
                    "input": "0",
                    "temperature": 0.0,
                    "max_output_tokens": 32,
                    "text": {
                        "format": {
                            "type": "json_schema",
                            "name": "user_reply",
                            "schema": {
                                "type": "object",
                                "properties": {
                                    "name": { "enum": ["alice"] }
                                },
                                "required": ["name"],
                                "additionalProperties": false
                            }
                        }
                    }
                })),
            )
            .await;
            assert_eq!(st, 200, "responses json_schema: {resp_schema}");
            let text_out = resp_schema["output"][0]["content"][0]["text"]
                .as_str()
                .expect("output text");
            let parsed: serde_json::Value =
                serde_json::from_str(text_out).expect("responses json_schema must be valid JSON");
            assert_eq!(parsed["name"], "alice", "expected enum name in {parsed}");

            // Invalid / unsupported formats return 400 invalid_request.
            for (path, body) in [
                (
                    "/v1/chat/completions",
                    json!({
                        "model": "granite-4.2-3b.k4",
                        "messages": [{"role": "user", "content": "hi"}],
                        "response_format": { "type": "xml" }
                    }),
                ),
                (
                    "/v1/chat/completions",
                    json!({
                        "model": "granite-4.2-3b.k4",
                        "messages": [{"role": "user", "content": "hi"}],
                        "response_format": {
                            "type": "json_schema",
                            "json_schema": { "name": "bad", "schema": { "type": "not_a_type" } }
                        }
                    }),
                ),
                (
                    "/v1/responses",
                    json!({
                        "model": "granite-4.2-3b.k4",
                        "input": "hi",
                        "text": { "format": { "type": "yaml" } }
                    }),
                ),
                (
                    "/v1/responses",
                    json!({
                        "model": "granite-4.2-3b.k4",
                        "input": "hi",
                        "text": {
                            "format": {
                                "type": "json_schema",
                                "name": "missing_schema"
                            }
                        }
                    }),
                ),
            ] {
                let (st, _, err_body) =
                    req_json(server.addr, "POST", path.to_string(), Some(body)).await;
                assert_eq!(st, 400, "{path} should return 400: {err_body}");
                assert_eq!(err_body["error"]["code"], "invalid_request");
            }

            server.shutdown().await;
        });
    }

    #[test]
    fn decision_cache_skips_prefill_on_hit_and_evicts_lru() {
        run_async(async {
            let loader = Arc::new(MockLoader::new());
            let server = TestServer::start_with_decide_cache_size(
                "decide-cache-lru",
                Arc::clone(&loader),
                2,
            )
            .await;

            let req1 = json!({
                "model": "default",
                "input": "policy check alpha",
                "questions": [{
                    "name": "allow",
                    "type": "predicate",
                    "instructions": "Allow action?"
                }]
            });
            let req2 = json!({
                "model": "default",
                "input": "policy check beta",
                "questions": [{
                    "name": "allow",
                    "type": "predicate",
                    "instructions": "Allow action?"
                }]
            });
            let req3 = json!({
                "model": "default",
                "input": "policy check gamma",
                "questions": [{
                    "name": "allow",
                    "type": "predicate",
                    "instructions": "Allow action?"
                }]
            });

            // 1. First req1 -> miss, executes model once.
            let (st, hdrs, body1) = req_json(
                server.addr,
                "POST",
                "/v1/decisions".to_string(),
                Some(req1.clone()),
            )
            .await;
            assert_eq!(st, 200);
            assert_eq!(
                hdrs.get(decide::DECISION_CACHE_HEADER).map(String::as_str),
                Some("miss")
            );
            assert_eq!(loader.recorded_decides.lock().unwrap().len(), 1);

            // 2. Repeated req1 (even with omitted model resolving to same decide slot) -> hit, skips model!
            let mut req1_omitted_model = req1.clone();
            req1_omitted_model.as_object_mut().unwrap().remove("model");
            let (st, hdrs, body1_hit) = req_json(
                server.addr,
                "POST",
                "/v1/decisions".to_string(),
                Some(req1_omitted_model),
            )
            .await;
            assert_eq!(st, 200);
            assert_eq!(
                hdrs.get(decide::DECISION_CACHE_HEADER).map(String::as_str),
                Some("hit")
            );
            assert_eq!(body1_hit, body1);
            assert_eq!(loader.recorded_decides.lock().unwrap().len(), 1);

            // 3. req2 -> miss (cache now holds [req1, req2]).
            let (st, hdrs, _) = req_json(
                server.addr,
                "POST",
                "/v1/decisions".to_string(),
                Some(req2.clone()),
            )
            .await;
            assert_eq!(st, 200);
            assert_eq!(
                hdrs.get(decide::DECISION_CACHE_HEADER).map(String::as_str),
                Some("miss")
            );
            assert_eq!(loader.recorded_decides.lock().unwrap().len(), 2);

            // 4. Touch req1 -> hit, promotes req1 to MRU so req2 is LRU.
            let (st, hdrs, _) = req_json(
                server.addr,
                "POST",
                "/v1/decisions".to_string(),
                Some(req1.clone()),
            )
            .await;
            assert_eq!(st, 200);
            assert_eq!(
                hdrs.get(decide::DECISION_CACHE_HEADER).map(String::as_str),
                Some("hit")
            );
            assert_eq!(loader.recorded_decides.lock().unwrap().len(), 2);

            // 5. req3 -> miss, evicts LRU req2 (cache now holds [req1, req3]).
            let (st, hdrs, _) =
                req_json(server.addr, "POST", "/v1/decisions".to_string(), Some(req3)).await;
            assert_eq!(st, 200);
            assert_eq!(
                hdrs.get(decide::DECISION_CACHE_HEADER).map(String::as_str),
                Some("miss")
            );
            assert_eq!(loader.recorded_decides.lock().unwrap().len(), 3);

            // 6. req1 is still cached -> hit; req2 was evicted -> miss.
            let (st, hdrs, _) =
                req_json(server.addr, "POST", "/v1/decisions".to_string(), Some(req1)).await;
            assert_eq!(st, 200);
            assert_eq!(
                hdrs.get(decide::DECISION_CACHE_HEADER).map(String::as_str),
                Some("hit")
            );
            assert_eq!(loader.recorded_decides.lock().unwrap().len(), 3);

            let (st, hdrs, _) =
                req_json(server.addr, "POST", "/v1/decisions".to_string(), Some(req2)).await;
            assert_eq!(st, 200);
            assert_eq!(
                hdrs.get(decide::DECISION_CACHE_HEADER).map(String::as_str),
                Some("miss")
            );
            assert_eq!(loader.recorded_decides.lock().unwrap().len(), 4);

            server.shutdown().await;
        });
    }

    #[test]
    fn system_one_decision_cache_hit_and_zero_size_disable() {
        run_async(async {
            let mut mock_answers = serde_json::Map::new();
            mock_answers.insert("safe".to_string(), json!({"type": "noul", "noul": 0.95}));

            // 1. Cache enabled: /v1/systemone hits on repeated canonical request without model execution.
            let loader = Arc::new(MockLoader::new());
            loader.profile.lock().unwrap().system_one_answers = Some(mock_answers.clone());
            let server =
                TestServer::start_with_decide_cache_size("sysone-cache", Arc::clone(&loader), 4)
                    .await;

            let sysone_a = json!({
                "model": "granite-4.2-3b.k4",
                "state": { "role": "admin", "action": "delete" },
                "questions": {
                    "safe": { "type": "noul", "instructions": "Is this safe?" }
                }
            });
            let sysone_b = json!({
                "model": "granite-4.2-3b.k4",
                "state": { "action": "delete", "role": "admin" },
                "questions": {
                    "safe": { "instructions": "Is this safe?", "type": "noul" }
                }
            });

            let (st, hdrs, body_a) = req_json(
                server.addr,
                "POST",
                "/v1/systemone".to_string(),
                Some(sysone_a.clone()),
            )
            .await;
            assert_eq!(st, 200);
            assert_eq!(
                hdrs.get(decide::DECISION_CACHE_HEADER).map(String::as_str),
                Some("miss")
            );
            assert_eq!(loader.recorded_system_one.lock().unwrap().len(), 1);

            let (st, hdrs, body_b) = req_json(
                server.addr,
                "POST",
                "/v1/systemone".to_string(),
                Some(sysone_b),
            )
            .await;
            assert_eq!(st, 200);
            assert_eq!(
                hdrs.get(decide::DECISION_CACHE_HEADER).map(String::as_str),
                Some("hit")
            );
            assert_eq!(body_b, body_a);
            assert_eq!(loader.recorded_system_one.lock().unwrap().len(), 1);
            server.shutdown().await;

            // 2. Cache size 0 disables caching completely.
            let disabled_loader = Arc::new(MockLoader::new());
            disabled_loader.profile.lock().unwrap().system_one_answers = Some(mock_answers);
            let disabled_server = TestServer::start_with_decide_cache_size(
                "sysone-cache-off",
                Arc::clone(&disabled_loader),
                0,
            )
            .await;

            for expected_calls in [1, 2] {
                let (st, hdrs, _) = req_json(
                    disabled_server.addr,
                    "POST",
                    "/v1/systemone".to_string(),
                    Some(sysone_a.clone()),
                )
                .await;
                assert_eq!(st, 200);
                assert_eq!(
                    hdrs.get(decide::DECISION_CACHE_HEADER).map(String::as_str),
                    Some("miss")
                );
                assert_eq!(
                    disabled_loader.recorded_system_one.lock().unwrap().len(),
                    expected_calls
                );
            }
            disabled_server.shutdown().await;
        });
    }

    fn write_stub_drafter(path: &Path, arch: &str) {
        let mut w = mcf::Writer::new(std::io::Cursor::new(Vec::new())).expect("writer");
        let json = format!(r#"{{"architectures":["{arch}"]}}"#);
        w.write_section(mcf::SectionType::HF_CONFIG_JSON, 1, json.as_bytes())
            .expect("cfg");
        w.finalise().expect("finalise");
        std::fs::write(path, w.into_inner().into_inner()).expect("write");
    }

    #[test]
    fn build_model_profiles_registers_aliases_and_sampling_overrides() {
        let root = std::env::temp_dir().join(format!("mantle-serve-cfg-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&root);
        let models_dir = root.join("models");
        std::fs::create_dir_all(models_dir.join("drafters")).expect("mkdir");
        std::fs::write(models_dir.join("base.mcf"), b"stub").expect("write");
        write_stub_drafter(&models_dir.join("drafters/d.mcf"), "Qwen3DSparkModel");

        let yaml = r#"
models_dir: /unused
temperature: 0.9
models:
  base-draft:
    model: base
    draft_model: drafters/d.mcf
    temperature: 0.6
    top_k: 20
    min_p: 0.05
    repeat_penalty: 1.05
    seed: 123
"#;
        let cfg: config::Config = serde_yaml_ng::from_str(yaml).expect("parse");
        let base_opts = ServeLoadOpts {
            backend: "auto".into(),
            cache_type: "q8".into(),
            max_context: Some(4096),
            loops: None,
            verify: "auto".into(),
            verify_key: None,
            mtp: false,
            mtp_steps: None,
            draft_verify_rollback: crate::DraftVerifyRollbackArg::Auto,
            draft_codebook_placement: crate::DraftCodebookPlacementArg::Auto,
            draft_model: None,
            draft_tokens: 0,
            draft_confidence: 0.0,
            lookup: 0,
            lookup_index: None,
            prefix_cache_tokens: 1024,
            max_parked_sequences: 16,
            specache: None,
            sigma: crate::sigma::Request::default(),
        };
        let mut catalog = ModelCatalog::new(Some(models_dir.clone()));
        let (model_opts, model_sampling) =
            build_model_profiles(&cfg, &base_opts, &mut catalog, Some(&models_dir), None)
                .expect("build profiles");

        assert!(catalog.lookup_alias("base-draft").is_some());
        assert_eq!(
            model_opts["base-draft"].draft_model,
            Some(models_dir.join("drafters/d.mcf"))
        );
        assert_eq!(model_sampling["base-draft"].temperature, Some(0.6));
        assert_eq!(model_sampling["base-draft"].top_k, Some(20));
        assert_eq!(model_sampling["base-draft"].min_p, Some(0.05));
        assert_eq!(model_sampling["base-draft"].repeat_penalty, Some(1.05));
        assert_eq!(model_sampling["base-draft"].seed, Some(123));

        let _ = std::fs::remove_dir_all(&root);
    }

    #[test]
    fn build_model_profiles_defers_inherited_backend_and_rejects_explicit_mismatch() {
        let root = std::env::temp_dir().join(format!(
            "mantle-serve-profile-backend-{}",
            std::process::id()
        ));
        let _ = std::fs::remove_dir_all(&root);
        let models_dir = root.join("models");
        std::fs::create_dir_all(models_dir.join("drafters")).expect("mkdir");
        std::fs::write(models_dir.join("base.mcf"), b"stub").expect("write");
        write_stub_drafter(&models_dir.join("drafters/dspark.mcf"), "Qwen3DSparkModel");
        write_stub_drafter(
            &models_dir.join("drafters/dflash2.mcf"),
            "DFlash2DraftModel",
        );

        let make_opts = |backend: &str| ServeLoadOpts {
            backend: backend.into(),
            cache_type: "q8".into(),
            max_context: Some(4096),
            loops: None,
            verify: "auto".into(),
            verify_key: None,
            mtp: false,
            mtp_steps: None,
            draft_verify_rollback: crate::DraftVerifyRollbackArg::Auto,
            draft_codebook_placement: crate::DraftCodebookPlacementArg::Auto,
            draft_model: None,
            draft_tokens: 0,
            draft_confidence: 0.0,
            lookup: 0,
            lookup_index: None,
            prefix_cache_tokens: 1024,
            max_parked_sequences: 16,
            specache: None,
            sigma: crate::sigma::Request::default(),
        };

        // Inherited global backend: cuda stays allowed for DSpark, vulkan defers to cuda.
        let cfg: config::Config = serde_yaml_ng::from_str(
            r#"
models:
  dspark-inherited:
    model: base
    draft_model: drafters/dspark.mcf
"#,
        )
        .expect("parse");
        let mut catalog = ModelCatalog::new(Some(models_dir.clone()));
        let (opts, _) = build_model_profiles(
            &cfg,
            &make_opts("cuda"),
            &mut catalog,
            Some(&models_dir),
            None,
        )
        .expect("inherited cuda is valid for DSpark");
        assert_eq!(opts["dspark-inherited"].backend, "cuda");

        let mut catalog = ModelCatalog::new(Some(models_dir.clone()));
        let (opts, _) = build_model_profiles(
            &cfg,
            &make_opts("vulkan"),
            &mut catalog,
            Some(&models_dir),
            None,
        )
        .expect("inherited vulkan must defer to cuda for DSpark");
        assert_eq!(opts["dspark-inherited"].backend, "cuda");

        // Explicit profile backend: vulkan rejects DSpark loudly.
        let cfg: config::Config = serde_yaml_ng::from_str(
            r#"
models:
  dspark-explicit:
    model: base
    backend: vulkan
    draft_model: drafters/dspark.mcf
"#,
        )
        .expect("parse");
        let mut catalog = ModelCatalog::new(Some(models_dir.clone()));
        let err = build_model_profiles(
            &cfg,
            &make_opts("cuda"),
            &mut catalog,
            Some(&models_dir),
            None,
        )
        .expect_err("explicit vulkan must reject DSpark");
        assert!(err.contains("models.dspark-explicit"), "{err}");
        assert!(err.contains("DSpark"), "{err}");
        assert!(err.contains("cpu or cuda only"), "{err}");
        assert!(err.contains("backend: cuda"), "{err}");

        // Inherited global backend: cpu defers to cuda for DFlash2.
        let cfg: config::Config = serde_yaml_ng::from_str(
            r#"
models:
  dflash-inherited:
    model: base
    draft_model: drafters/dflash2.mcf
"#,
        )
        .expect("parse");
        let mut catalog = ModelCatalog::new(Some(models_dir.clone()));
        let (opts, _) = build_model_profiles(
            &cfg,
            &make_opts("cpu"),
            &mut catalog,
            Some(&models_dir),
            None,
        )
        .expect("inherited cpu must defer to cuda for DFlash2");
        assert_eq!(opts["dflash-inherited"].backend, "cuda");

        // Explicit profile backend: cpu rejects DFlash2 loudly.
        let cfg: config::Config = serde_yaml_ng::from_str(
            r#"
models:
  dflash-explicit:
    model: base
    backend: cpu
    draft_model: drafters/dflash2.mcf
"#,
        )
        .expect("parse");
        let mut catalog = ModelCatalog::new(Some(models_dir.clone()));
        let err = build_model_profiles(
            &cfg,
            &make_opts("cpu"),
            &mut catalog,
            Some(&models_dir),
            None,
        )
        .expect_err("explicit cpu must reject DFlash2");
        assert!(err.contains("models.dflash-explicit"), "{err}");
        assert!(err.contains("DFlash2"), "{err}");
        assert!(err.contains("backend: cuda"), "{err}");

        // Explicit profile backend: vulkan rejects mtp loudly.
        let cfg: config::Config = serde_yaml_ng::from_str(
            r#"
models:
  vulkan-mtp:
    model: base
    backend: vulkan
    mtp: true
"#,
        )
        .expect("parse");
        let mut catalog = ModelCatalog::new(Some(models_dir.clone()));
        let err = build_model_profiles(
            &cfg,
            &make_opts("auto"),
            &mut catalog,
            Some(&models_dir),
            None,
        )
        .expect_err("explicit vulkan + mtp must fail");
        assert!(err.contains("models.vulkan-mtp"), "{err}");
        assert!(err.contains("Vulkan"), "{err}");
        assert!(err.contains("--mtp"), "{err}");

        let _ = std::fs::remove_dir_all(&root);
    }

    async fn poll_response_until_status(
        addr: SocketAddr,
        id: &str,
        expected: &[&str],
    ) -> serde_json::Value {
        let deadline = std::time::Instant::now() + Duration::from_secs(5);
        loop {
            let (st, _, body) = req_json(addr, "GET", format!("/v1/responses/{id}"), None).await;
            assert_eq!(st, 200, "GET /v1/responses/{id}: {body}");
            let status = body["status"].as_str().unwrap_or("");
            if expected.contains(&status) {
                return body;
            }
            assert!(
                std::time::Instant::now() < deadline,
                "timed out waiting for {id} to reach {expected:?}; last body: {body}"
            );
            tokio::time::sleep(Duration::from_millis(10)).await;
        }
    }

    #[test]
    fn responses_background_poll_complete_chain_and_validation() {
        run_async(async {
            // Zero store capacity rejects background: true with 400.
            let zero_loader = Arc::new(MockLoader::new());
            let zero_server =
                TestServer::start_with_store_capacity("resp-bg-zero", zero_loader, 0).await;
            let (st, _, err) = req_json(
                zero_server.addr,
                "POST",
                "/v1/responses".to_string(),
                Some(json!({
                    "model": "granite-4.2-3b.k4",
                    "input": "hi",
                    "background": true
                })),
            )
            .await;
            assert_eq!(st, 400);
            assert_eq!(err["error"]["code"], "background_requires_store");
            zero_server.shutdown().await;

            let loader = Arc::new(MockLoader::new());
            loader.profile.lock().unwrap().tool_calls = vec![sample_tool_call()];
            let server = TestServer::start("resp-bg-poll", Arc::clone(&loader), 4).await;

            // background: true with store: false is rejected.
            let (st, _, err) = req_json(
                server.addr,
                "POST",
                "/v1/responses".to_string(),
                Some(json!({
                    "model": "granite-4.2-3b.k4",
                    "input": "hi",
                    "background": true,
                    "store": false
                })),
            )
            .await;
            assert_eq!(st, 400);
            assert_eq!(err["error"]["code"], "background_requires_store");

            // Submit a background response and poll to completion.
            let (st, _, created) = req_json(
                server.addr,
                "POST",
                "/v1/responses".to_string(),
                Some(json!({
                    "model": "granite-4.2-3b.k4",
                    "instructions": "Be brief.",
                    "input": "Weather in Sydney?",
                    "background": true
                })),
            )
            .await;
            assert_eq!(st, 200);
            let bg_id = created["id"].as_str().expect("bg_id").to_string();
            assert_eq!(created["background"], true);
            assert!(
                matches!(created["status"].as_str(), Some("queued" | "in_progress")),
                "expected queued/in_progress initial status: {created}"
            );
            assert!(created["usage"].is_null());

            let done = poll_response_until_status(server.addr, &bg_id, &["completed"]).await;
            assert_eq!(done["id"], bg_id);
            assert_eq!(done["background"], true);
            assert_eq!(done["status"], "completed");
            assert!(done["error"].is_null());
            assert_eq!(done["mantle"]["backend"], "mock");
            let out = done["output"].as_array().expect("output array");
            assert_eq!(out[0]["type"], "reasoning");
            assert_eq!(out[1]["type"], "message");
            assert_eq!(out[2]["type"], "function_call");

            // Cancelling an already-completed background response returns 400.
            let (st, _, err) = req_json(
                server.addr,
                "POST",
                format!("/v1/responses/{bg_id}/cancel"),
                None,
            )
            .await;
            assert_eq!(st, 400);
            assert_eq!(err["error"]["code"], "cannot_cancel_response");

            // GET ?stream=true on a non-streaming background response returns 400.
            let (st, _, err) = req_json(
                server.addr,
                "GET",
                format!("/v1/responses/{bg_id}?stream=true"),
                None,
            )
            .await;
            assert_eq!(st, 400);
            assert_eq!(err["error"]["code"], "stream_not_available");

            // Chain a follow-up turn off the completed background response.
            loader.profile.lock().unwrap().tool_calls.clear();
            let (st, _, fg) = req_json(
                server.addr,
                "POST",
                "/v1/responses".to_string(),
                Some(json!({
                    "model": "granite-4.2-3b.k4",
                    "previous_response_id": bg_id,
                    "input": [{
                        "type": "function_call_output",
                        "call_id": "call_weather_1",
                        "output": "{\"temp_c\": 21}"
                    }]
                })),
            )
            .await;
            assert_eq!(st, 200);
            assert_eq!(fg["background"], false);
            assert!(
                fg["usage"]["input_tokens_details"]["cached_tokens"]
                    .as_u64()
                    .unwrap()
                    > 0,
                "expected KV prefix reuse on turn chained from background response: {fg}"
            );

            // Cancelling a synchronous (non-background) response returns 400.
            let fg_id = fg["id"].as_str().unwrap();
            let (st, _, err) = req_json(
                server.addr,
                "POST",
                format!("/v1/responses/{fg_id}/cancel"),
                None,
            )
            .await;
            assert_eq!(st, 400);
            assert_eq!(err["error"]["code"], "cannot_cancel_response");

            // Cancelling a missing response returns 404.
            let (st, _, err) = req_json(
                server.addr,
                "POST",
                "/v1/responses/resp_does_not_exist/cancel".to_string(),
                None,
            )
            .await;
            assert_eq!(st, 404);
            assert_eq!(err["error"]["code"], "response_not_found");

            server.shutdown().await;
        });
    }

    #[test]
    fn responses_background_cancel_in_progress_queued_idempotent_and_delete() {
        run_async(async {
            let gate = Arc::new(Barrier::new(2));
            let loader = Arc::new(MockLoader {
                gate: Some(Arc::clone(&gate)),
                ..MockLoader::new()
            });
            let saw_cancel = Arc::clone(&loader.saw_cancel);
            let server = TestServer::start("resp-bg-cancel", Arc::clone(&loader), 4).await;

            // Job 1 enters execute_generate and blocks on `gate`.
            let (st, _, r1) = req_json(
                server.addr,
                "POST",
                "/v1/responses".to_string(),
                Some(json!({
                    "model": "granite-4.2-3b.k4",
                    "input": "long 95B task",
                    "background": true
                })),
            )
            .await;
            assert_eq!(st, 200);
            let id1 = r1["id"].as_str().unwrap().to_string();

            let active1 = poll_response_until_status(server.addr, &id1, &["in_progress"]).await;
            assert_eq!(active1["status"], "in_progress");

            // Chaining off an in-progress response is rejected with 400.
            let (st, _, err) = req_json(
                server.addr,
                "POST",
                "/v1/responses".to_string(),
                Some(json!({
                    "model": "granite-4.2-3b.k4",
                    "previous_response_id": id1,
                    "input": "too early"
                })),
            )
            .await;
            assert_eq!(st, 400);
            assert_eq!(err["error"]["code"], "previous_response_not_ready");

            // Job 2 and Job 3 remain queued behind Job 1.
            let (st, _, r2) = req_json(
                server.addr,
                "POST",
                "/v1/responses".to_string(),
                Some(json!({
                    "model": "granite-4.2-3b.k4",
                    "input": "queued job 2",
                    "background": true
                })),
            )
            .await;
            assert_eq!(st, 200);
            let id2 = r2["id"].as_str().unwrap().to_string();
            let (st, _, g2) =
                req_json(server.addr, "GET", format!("/v1/responses/{id2}"), None).await;
            assert_eq!(st, 200);
            assert_eq!(g2["status"], "queued");

            let (st, _, r3) = req_json(
                server.addr,
                "POST",
                "/v1/responses".to_string(),
                Some(json!({
                    "model": "granite-4.2-3b.k4",
                    "input": "queued job 3 to delete",
                    "background": true
                })),
            )
            .await;
            assert_eq!(st, 200);
            let id3 = r3["id"].as_str().unwrap().to_string();

            // DELETE on a queued background job cancels and removes it without zombies.
            let (st, _, del3) =
                req_json(server.addr, "DELETE", format!("/v1/responses/{id3}"), None).await;
            assert_eq!(st, 200);
            assert_eq!(del3["deleted"], true);
            let (st, _, _) =
                req_json(server.addr, "GET", format!("/v1/responses/{id3}"), None).await;
            assert_eq!(st, 404);

            // Cancel queued Job 2 immediately (does not block on Job 1).
            let (st, _, c2) = req_json(
                server.addr,
                "POST",
                format!("/v1/responses/{id2}/cancel"),
                None,
            )
            .await;
            assert_eq!(st, 200);
            assert_eq!(c2["status"], "cancelled");

            // Double-cancel on Job 2 is idempotent.
            let (st, _, c2_again) = req_json(
                server.addr,
                "POST",
                format!("/v1/responses/{id2}/cancel"),
                None,
            )
            .await;
            assert_eq!(st, 200);
            assert_eq!(c2_again["status"], "cancelled");

            // Cancel in-progress Job 1, then release the worker barrier.
            let (st, _, c1) = req_json(
                server.addr,
                "POST",
                format!("/v1/responses/{id1}/cancel"),
                None,
            )
            .await;
            assert_eq!(st, 200);
            assert_eq!(c1["status"], "cancelled");

            gate.wait();

            let deadline = std::time::Instant::now() + Duration::from_secs(2);
            while !saw_cancel.load(Ordering::Relaxed) && std::time::Instant::now() < deadline {
                tokio::time::sleep(Duration::from_millis(10)).await;
            }
            assert!(
                saw_cancel.load(Ordering::Relaxed),
                "expected POST /cancel to flip the worker cancel AtomicBool"
            );

            // Job 1 remains cancelled (monotonic) and cannot be chained.
            let (st, _, g1) =
                req_json(server.addr, "GET", format!("/v1/responses/{id1}"), None).await;
            assert_eq!(st, 200);
            assert_eq!(g1["status"], "cancelled");

            let (st, _, c1_again) = req_json(
                server.addr,
                "POST",
                format!("/v1/responses/{id1}/cancel"),
                None,
            )
            .await;
            assert_eq!(st, 200);
            assert_eq!(c1_again["status"], "cancelled");

            let (st, _, err) = req_json(
                server.addr,
                "POST",
                "/v1/responses".to_string(),
                Some(json!({
                    "model": "granite-4.2-3b.k4",
                    "previous_response_id": id1,
                    "input": "chain after cancel"
                })),
            )
            .await;
            assert_eq!(st, 400);
            assert_eq!(err["error"]["code"], "previous_response_not_completed");

            // Deleted Job 3 stayed absent after worker drained.
            let (st, _, _) =
                req_json(server.addr, "GET", format!("/v1/responses/{id3}"), None).await;
            assert_eq!(st, 404);

            server.shutdown().await;
        });
    }

    #[test]
    fn responses_background_stream_survives_disconnect_and_resumes_from_starting_after() {
        run_async(async {
            let pause_gate = Arc::new(Barrier::new(2));
            let loader = Arc::new(MockLoader {
                pause_gate: Some(Arc::clone(&pause_gate)),
                ..MockLoader::new()
            });
            let saw_cancel = Arc::clone(&loader.saw_cancel);
            let server = TestServer::start("resp-bg-sse", Arc::clone(&loader), 4).await;
            let addr = server.addr;

            // Connect with background: true + stream: true, read through the first
            // output_text.delta, then intentionally drop the TCP connection.
            let (resp_id, last_seq) = tokio::task::spawn_blocking(move || {
                let payload = json!({
                    "model": "granite-4.2-3b.k4",
                    "input": "stream in background",
                    "background": true,
                    "stream": true
                })
                .to_string();
                let mut stream = TcpStream::connect(addr).expect("connect");
                stream
                    .set_read_timeout(Some(Duration::from_secs(10)))
                    .expect("read timeout");
                let req = format!(
                    "POST /v1/responses HTTP/1.1\r\nHost: localhost\r\nContent-Type: application/json\r\nContent-Length: {}\r\n\r\n{payload}",
                    payload.len()
                );
                stream.write_all(req.as_bytes()).expect("write");

                let mut reader = BufReader::new(stream);
                let mut line = String::new();
                let mut resp_id = String::new();
                let mut last_seq = 0u64;
                loop {
                    line.clear();
                    let n = reader.read_line(&mut line).expect("read line");
                    assert!(n > 0, "unexpected EOF before text delta");
                    let trimmed = line.trim();
                    if let Some(data) = trimmed.strip_prefix("data:") {
                        let val: serde_json::Value =
                            serde_json::from_str(data.trim()).expect("sse json");
                        if val["type"] == "response.created" {
                            resp_id = val["response"]["id"].as_str().unwrap().to_string();
                        }
                        if let Some(seq) = val["sequence_number"].as_u64() {
                            last_seq = seq;
                        }
                        if val["type"] == "response.output_text.delta" {
                            break;
                        }
                    }
                }
                // Drop the HTTP client connection before releasing the worker.
                drop(reader);
                (resp_id, last_seq)
            })
            .await
            .expect("client task");

            // Give the dropped socket a brief moment before releasing the worker;
            // background mode must NOT cancel on client disconnect.
            tokio::time::sleep(Duration::from_millis(50)).await;
            pause_gate.wait();

            let done = poll_response_until_status(server.addr, &resp_id, &["completed"]).await;
            assert_eq!(done["status"], "completed");
            assert!(
                !saw_cancel.load(Ordering::Relaxed),
                "background streaming job must survive HTTP disconnect without cancelling"
            );

            // Resume stream from `starting_after = last_seq`: only later frames replay.
            let raw = req_raw(
                server.addr,
                "GET",
                format!("/v1/responses/{resp_id}?stream=true&starting_after={last_seq}"),
                None,
            )
            .await;
            assert_eq!(raw.status, 200);
            let frames = parse_sse_frames(&raw.body);
            assert!(!frames.is_empty(), "expected resumed SSE frames");
            for (_, data) in &frames {
                let val: serde_json::Value = serde_json::from_str(data).expect("frame json");
                let seq = val["sequence_number"].as_u64().expect("sequence_number");
                assert!(seq > last_seq, "expected seq > {last_seq}, got {seq}");
            }
            let last_event = frames.last().unwrap().0.as_deref();
            assert_eq!(last_event, Some("response.completed"));

            // DELETE removes both the stored record and the retained stream log.
            let (st, _, _) = req_json(
                server.addr,
                "DELETE",
                format!("/v1/responses/{resp_id}"),
                None,
            )
            .await;
            assert_eq!(st, 200);
            let (st, _, _) = req_json(
                server.addr,
                "GET",
                format!("/v1/responses/{resp_id}?stream=true"),
                None,
            )
            .await;
            assert_eq!(st, 404);

            server.shutdown().await;
        });
    }

    #[test]
    fn responses_background_worker_error_records_failed_status() {
        run_async(async {
            let loader = Arc::new(MockLoader::new());
            loader.profile.lock().unwrap().generate_error =
                Some(ApiError::context_length_exceeded("context full: 4096"));
            let server = TestServer::start("resp-bg-fail", Arc::clone(&loader), 4).await;

            let (st, _, created) = req_json(
                server.addr,
                "POST",
                "/v1/responses".to_string(),
                Some(json!({
                    "model": "granite-4.2-3b.k4",
                    "input": "too long",
                    "background": true
                })),
            )
            .await;
            assert_eq!(st, 200);
            let id = created["id"].as_str().unwrap().to_string();

            let failed = poll_response_until_status(server.addr, &id, &["failed"]).await;
            assert_eq!(failed["status"], "failed");
            assert_eq!(failed["background"], true);
            assert_eq!(failed["error"]["code"], "context_length_exceeded");
            assert!(
                failed["error"]["message"]
                    .as_str()
                    .unwrap()
                    .contains("context full")
            );

            // Failed responses cannot be cancelled or chained.
            let (st, _, err) = req_json(
                server.addr,
                "POST",
                format!("/v1/responses/{id}/cancel"),
                None,
            )
            .await;
            assert_eq!(st, 400);
            assert_eq!(err["error"]["code"], "cannot_cancel_response");

            let (st, _, err) = req_json(
                server.addr,
                "POST",
                "/v1/responses".to_string(),
                Some(json!({
                    "model": "granite-4.2-3b.k4",
                    "previous_response_id": id,
                    "input": "after failure"
                })),
            )
            .await;
            assert_eq!(st, 400);
            assert_eq!(err["error"]["code"], "previous_response_not_completed");

            server.shutdown().await;
        });
    }
}
