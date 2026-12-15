//! `mantle verify`, `mantle sign`, and `mantle keygen`.
//!
//! Verifies MCF structural invariants, `0x0108 AuxData` BLAKE3 integrity
//! manifests, optional whole-file SHA-256 (matching Hugging Face LFS/Xet), and
//! Ed25519 signature bundles.

use std::fs;
use std::path::{Path, PathBuf};

use clap::Args;
use mcf::{
    File, IntegrityStatus, Provenance, SectionType, SignatureBundle, VerifyMode, VerifyReport,
    file_sha256, generate_keypair, parse_public_key, parse_secret_key, read_embedded_signature,
    sign_container_file, verify_container, verify_signature_bundle, write_public_key_file,
    write_secret_key_file,
};
use serde::Serialize;

use crate::inspect::Exit;
use crate::paths::resolve_model_arg;

/// Runtime verification policy for `mantle run` and other model-loading commands.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum VerifyPolicy {
    /// Verify header binding + all metadata sections (< 2 ms) when `integrity.v1`
    /// is present; allow legacy containers without `integrity.v1`.
    #[default]
    Auto,
    /// Same as `Auto`, explicitly fast metadata-only verification.
    Fast,
    /// Verify every metadata section and every 16 MiB `TensorData` chunk in
    /// parallel via BLAKE3 before inference.
    Full,
    /// Skip `integrity.v1` verification (structural validation still runs).
    Off,
}

impl VerifyPolicy {
    pub fn parse(raw: &str) -> Result<Self, String> {
        match raw.trim().to_ascii_lowercase().as_str() {
            "" | "auto" => Ok(Self::Auto),
            "fast" => Ok(Self::Fast),
            "full" => Ok(Self::Full),
            "off" | "none" => Ok(Self::Off),
            other => Err(format!(
                "invalid --verify mode {other:?} (use auto|fast|full|off)"
            )),
        }
    }
}

/// Arguments for `mantle verify`.
#[derive(Args, Debug)]
#[command(group(clap::ArgGroup::new("model-arg").args(["model_pos", "model"]).required(true)))]
pub struct VerifyArgs {
    /// Model name or path to .mcf file
    #[arg(index = 1, value_name = "MODEL")]
    pub model_pos: Option<String>,

    /// Model name or path to .mcf file
    #[arg(short = 'm', long = "model")]
    pub model: Option<String>,

    /// Directory containing .mcf models
    #[arg(long = "models-path", alias = "path")]
    pub models_path: Option<String>,

    /// Verify structure and metadata sections only; skip TensorData weight chunks
    #[arg(long)]
    pub fast: bool,

    /// Compute and print whole-file SHA-256 (matches Hugging Face LFS/Xet OID)
    #[arg(long)]
    pub sha256: bool,

    /// Fail if the container does not carry an integrity.v1 manifest
    #[arg(long = "require-integrity")]
    pub require_integrity: bool,

    /// Trusted Ed25519 public key (file path or 64-char hex) for signature verification
    #[arg(long = "key")]
    pub key: Option<String>,

    /// Detached signature bundle path (defaults to `<model>.sig.json` or embedded signature.v1)
    #[arg(long = "signature")]
    pub signature: Option<PathBuf>,

    /// Inspect and report embedded chat_template hash and risk indicators
    #[arg(long = "audit-template")]
    pub audit_template: bool,

    /// Emit machine-readable JSON
    #[arg(long)]
    pub json: bool,
}

/// Arguments for `mantle keygen`.
#[derive(Args, Debug)]
pub struct KeygenArgs {
    /// Output path prefix (writes `<prefix>.key` with 0600 perms and `<prefix>.pub`)
    #[arg(index = 1, value_name = "OUTPUT_PREFIX")]
    pub output_prefix: PathBuf,
}

/// Arguments for `mantle sign`.
#[derive(Args, Debug)]
#[command(group(clap::ArgGroup::new("model-arg").args(["model_pos", "model"]).required(true)))]
pub struct SignArgs {
    /// Path to .mcf file
    #[arg(index = 1, value_name = "MODEL")]
    pub model_pos: Option<PathBuf>,

    /// Path to .mcf file
    #[arg(short = 'm', long = "model")]
    pub model: Option<PathBuf>,

    /// Ed25519 secret key file path
    #[arg(long = "key", required = true)]
    pub key: PathBuf,

    /// Output detached signature path (default: `<model>.sig.json`)
    #[arg(short = 'o', long = "output")]
    pub output: Option<PathBuf>,

    /// Optional upstream Hugging Face repo id to record in provenance
    #[arg(long = "source-repo")]
    pub source_repo: Option<String>,

    /// Optional pinned upstream commit SHA to record in provenance
    #[arg(long = "source-rev")]
    pub source_rev: Option<String>,
}

#[derive(Serialize)]
struct VerifyJsonOutput {
    path: String,
    report: VerifyReport,
    /// Always `false` when `report.provenance` is present: provenance sits
    /// outside the integrity root and the signature.
    #[serde(skip_serializing_if = "Option::is_none")]
    provenance_verified: Option<bool>,
    #[serde(skip_serializing_if = "Option::is_none")]
    file_sha256: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    signature_verified: Option<bool>,
    #[serde(skip_serializing_if = "Option::is_none")]
    signature_key_id: Option<String>,
    #[serde(skip_serializing_if = "Vec::is_empty")]
    template_warnings: Vec<String>,
}

/// Default sidecar signature path `<model>.sig.json`.
pub fn default_signature_path(model: &Path) -> PathBuf {
    let mut os = model.as_os_str().to_os_string();
    os.push(".sig.json");
    PathBuf::from(os)
}

/// Loads a public key from either a file path or an inline hex/JSON string.
fn load_public_key_arg(arg: &str) -> Result<([u8; 32], String), Box<dyn std::error::Error>> {
    let path = Path::new(arg);
    let raw = if path.is_file() {
        fs::read_to_string(path)?
    } else {
        arg.to_string()
    };
    Ok(parse_public_key(&raw)?)
}

/// Loads the detached or embedded signature bundle for `model_path`.
fn load_signature_bundle(
    container: &File,
    model_path: &Path,
    explicit_sig: Option<&Path>,
) -> Result<SignatureBundle, Box<dyn std::error::Error>> {
    if let Some(sig_path) = explicit_sig {
        let raw = fs::read(sig_path)?;
        let bundle: SignatureBundle = serde_json::from_slice(&raw)?;
        return Ok(bundle);
    }
    let sidecar = default_signature_path(model_path);
    if sidecar.is_file() {
        let raw = fs::read(&sidecar)?;
        let bundle: SignatureBundle = serde_json::from_slice(&raw)?;
        return Ok(bundle);
    }
    if let Some(embedded) = read_embedded_signature(container)? {
        return Ok(embedded);
    }
    Err(Exit(format!(
        "error: no signature found (expected {} or embedded signature.v1)",
        sidecar.display()
    ))
    .into())
}

/// Verifies an already-mapped container during `mantle run` / `prepare_model`
/// with zero overhead on inference loops.
pub fn verify_for_run(
    container: &File,
    model_path: &Path,
    policy: VerifyPolicy,
    verify_key: Option<&str>,
) -> Result<(), Box<dyn std::error::Error>> {
    let mode = match (policy, verify_key.is_some()) {
        (_, true) | (VerifyPolicy::Full, false) => VerifyMode::Full,
        (VerifyPolicy::Auto | VerifyPolicy::Fast, false) => VerifyMode::Fast,
        (VerifyPolicy::Off, false) => return Ok(()),
    };
    let report = verify_container(container, mode)?;
    if let Some(key_arg) = verify_key {
        let root_digest = report.root_digest.as_deref().ok_or_else(|| {
            Exit("error: --verify-key requires an integrity.v1 manifest in the container".into())
        })?;
        let (pk, _key_id) = load_public_key_arg(key_arg)?;
        let bundle = load_signature_bundle(container, model_path, None)?;
        verify_signature_bundle(&bundle, &pk, root_digest, Some(model_path))?;
    }
    Ok(())
}

/// `mantle verify`.
pub fn run_verify(mut args: VerifyArgs) -> Result<(), Box<dyn std::error::Error>> {
    let model = crate::required(args.model_pos.take(), args.model.take());
    let path = resolve_model_arg(Some(&model), args.models_path.as_deref())?;
    let file = File::open(&path).map_err(|err| Exit(format!("error: open mcf: {err}")))?;

    let mode = if args.fast && args.key.is_none() {
        VerifyMode::Fast
    } else {
        VerifyMode::Full
    };
    let report = verify_container(&file, mode)?;
    if (args.require_integrity || args.key.is_some()) && report.status == IntegrityStatus::Absent {
        return Err(Exit(
            "error: container does not carry an integrity.v1 manifest (re-pack or quantize with current mantle)"
                .into(),
        )
        .into());
    }

    let mut sig_verified = None;
    let mut sig_key_id = None;
    let mut computed_sha256 = None;
    if let Some(key_arg) = args.key.as_deref() {
        let root_digest = report
            .root_digest
            .as_deref()
            .ok_or_else(|| Exit("error: missing integrity.v1 root_digest".into()))?;
        let (pk, key_id) = load_public_key_arg(key_arg)?;
        let bundle = load_signature_bundle(&file, &path, args.signature.as_deref())?;
        verify_signature_bundle(&bundle, &pk, root_digest, Some(&path))?;
        sig_verified = Some(true);
        sig_key_id = Some(key_id);
        // With a path, verification has already compared the signed SHA-256
        // (if present) to a fresh hash of the entire file.
        if args.sha256 {
            computed_sha256 = bundle.subject.file_sha256;
        }
    }

    if args.sha256 && computed_sha256.is_none() {
        computed_sha256 = Some(file_sha256(&path)?.0);
    }

    let template_warnings = if args.audit_template {
        audit_chat_template(&file)
    } else {
        Vec::new()
    };

    if args.json {
        let out = VerifyJsonOutput {
            path: path.display().to_string(),
            provenance_verified: report.provenance.as_ref().map(|_| false),
            report,
            file_sha256: computed_sha256,
            signature_verified: sig_verified,
            signature_key_id: sig_key_id,
            template_warnings,
        };
        println!("{}", serde_json::to_string_pretty(&out)?);
        return Ok(());
    }

    println!(
        "Model:      {}",
        crate::text::sanitize_terminal(&path.display().to_string(), false)
    );
    match report.status {
        IntegrityStatus::VerifiedFull => {
            println!(
                "Integrity:  OK (full: {} metadata sections, {}/{} TensorData chunks)",
                report.sections_checked, report.tensor_chunks_checked, report.tensor_chunks_total
            );
        }
        IntegrityStatus::VerifiedFast => {
            println!(
                "Integrity:  OK (fast: {} metadata sections verified; {} TensorData chunks skipped)",
                report.sections_checked, report.tensor_chunks_total
            );
        }
        IntegrityStatus::Absent => {
            println!("Integrity:  ABSENT (structural checks passed, no integrity.v1 manifest)");
        }
    }
    if let Some(root) = &report.root_digest {
        println!("Root:       blake3:{root}");
    }
    if let Some(sha) = &computed_sha256 {
        println!("SHA-256:    {sha}");
    }
    if let Some(tpl_sha) = &report.chat_template_sha256 {
        println!("Template:   sha256:{tpl_sha}");
    }
    if let Some(prov) = &report.provenance {
        if let Some(repo) = &prov.source_repo {
            println!(
                "Source:     {} (unverified)",
                crate::text::sanitize_terminal(repo, false)
            );
        }
        if let Some(rev) = &prov.source_rev() {
            println!(
                "Revision:   {} (unverified)",
                crate::text::sanitize_terminal(rev, false)
            );
        }
    }
    if sig_verified == Some(true) {
        println!(
            "Signature:  OK (ed25519 key_id={})",
            sig_key_id.as_deref().unwrap_or("")
        );
    }
    for warn in &template_warnings {
        println!("Warning:    {warn}");
    }
    Ok(())
}

trait ProvenanceExt {
    fn source_rev(&self) -> Option<&str>;
}

impl ProvenanceExt for Provenance {
    fn source_rev(&self) -> Option<&str> {
        self.source_revision.as_deref()
    }
}

/// Scans an embedded `chat_template` for common prompt/control-char anomalies.
fn audit_chat_template(file: &File) -> Vec<String> {
    let mut warnings = Vec::new();
    let Ok(Some(raw)) = file.read_metadata_section(SectionType::TOKENIZER_CONFIG_JSON) else {
        return warnings;
    };
    let Ok(val) = serde_json::from_slice::<serde_json::Value>(&raw) else {
        return warnings;
    };
    let Some(tpl) = val.get("chat_template").and_then(|v| v.as_str()) else {
        return warnings;
    };
    if tpl.len() > 64 * 1024 {
        warnings.push(format!(
            "chat_template is unusually large ({} bytes)",
            tpl.len()
        ));
    }
    if tpl
        .chars()
        .any(|c| c.is_control() && !matches!(c, '\n' | '\r' | '\t'))
    {
        warnings.push("chat_template contains non-whitespace control characters".to_string());
    }
    let trimmed = tpl.trim();
    if trimmed.len() < 256 && !trimmed.contains("{{") && !trimmed.contains("{%") {
        warnings.push(
            "chat_template contains no Jinja expressions (could be a stray literal or path)"
                .to_string(),
        );
    }
    warnings
}

/// `mantle keygen`.
pub fn run_keygen(args: KeygenArgs) -> Result<(), Box<dyn std::error::Error>> {
    let pair = generate_keypair()?;
    let secret_path = with_suffix(&args.output_prefix, ".key");
    let public_path = with_suffix(&args.output_prefix, ".pub");
    if let Some(parent) = secret_path.parent().filter(|p| !p.as_os_str().is_empty()) {
        fs::create_dir_all(parent)?;
    }
    write_secret_key_file(&secret_path, &pair.secret)?;
    write_public_key_file(&public_path, &pair.public)?;
    println!("key_id: {}", pair.public.key_id);
    println!("secret: {}", secret_path.display());
    println!("public: {}", public_path.display());
    Ok(())
}

/// `mantle sign`.
pub fn run_sign(mut args: SignArgs) -> Result<(), Box<dyn std::error::Error>> {
    let model = crate::required(args.model_pos.take(), args.model.take());
    let raw_key = fs::read_to_string(&args.key)?;
    let signing_key = parse_secret_key(&raw_key)?;
    let provenance = if args.source_repo.is_some() || args.source_rev.is_some() {
        Some(Provenance {
            source_repo: args.source_repo,
            source_revision: args.source_rev,
            tool: Some(format!("mantle {}", env!("CARGO_PKG_VERSION"))),
            operation: Some("sign".to_string()),
            ..Provenance::default()
        })
    } else {
        None
    };
    let bundle = sign_container_file(&model, &signing_key, provenance)?;
    let out_path = args
        .output
        .unwrap_or_else(|| default_signature_path(&model));
    let json = serde_json::to_string_pretty(&bundle)?;
    fs::write(&out_path, format!("{json}\n"))?;
    println!("signed:    {}", model.display());
    println!("signature: {}", out_path.display());
    println!("key_id:    {}", bundle.key_id);
    println!("root:      blake3:{}", bundle.subject.root_digest);
    if let Some(sha) = &bundle.subject.file_sha256 {
        println!("sha256:    {sha}");
    }
    Ok(())
}

fn with_suffix(prefix: &Path, suffix: &str) -> PathBuf {
    let mut os = prefix.as_os_str().to_os_string();
    os.push(suffix);
    PathBuf::from(os)
}
