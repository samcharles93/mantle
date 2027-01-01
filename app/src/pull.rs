//! Download and verify `.mcf` model containers from Hugging Face.

use std::collections::{BTreeMap, HashMap};
use std::fs::{self, File, OpenOptions};
use std::io::{self, BufRead, Read, Write};
use std::path::{Path, PathBuf};
use std::time::{Duration, Instant};

use mcf::{ContainerSet, VerifyMode};
use serde::Deserialize;

use crate::catalog;
use crate::config;
use crate::inspect::Exit;
use crate::paths;

const DEFAULT_HF_ENDPOINT: &str = "https://huggingface.co";
const HF_ENDPOINT_ENV: &str = "MANTLE_HF_ENDPOINT";
const HF_TOKEN_ENV: &str = "HF_TOKEN";
const MAX_METADATA_BYTES: u64 = 16 * 1024 * 1024;
const PROGRESS_INTERVAL: Duration = Duration::from_millis(120);

/// Arguments for `mantle pull`.
#[derive(Clone, clap::Args, Debug)]
pub struct PullArgs {
    /// Hugging Face repository (`org/repo`), `org/repo:file.mcf`, URL, or model search query
    #[arg(index = 1, value_name = "MODEL")]
    pub model: Option<String>,

    /// Specific `.mcf` filename or substring to select inside the repository
    #[arg(short = 'f', long = "file", value_name = "PATTERN")]
    pub file: Option<String>,

    /// Git revision (branch, tag, or commit SHA)
    #[arg(
        long = "revision",
        alias = "rev",
        default_value = "main",
        value_name = "REV"
    )]
    pub revision: String,

    /// Destination directory (defaults to configured `models_dir`)
    #[arg(long = "models-path", alias = "path", value_name = "DIR")]
    pub models_path: Option<String>,

    /// List `.mcf` variants in the repository without downloading
    #[arg(long = "list")]
    pub list: bool,

    /// Skip confirmation / interactive variant selection when a single best match exists
    #[arg(short = 'y', long = "yes")]
    pub yes: bool,

    /// Re-download even if the local container already exists and verifies
    #[arg(long = "force")]
    pub force: bool,

    /// Verify structure and metadata only after download (skip full BLAKE3 weight chunk check)
    #[arg(long = "fast-verify")]
    pub fast_verify: bool,
}

#[derive(Clone, Debug, PartialEq, Eq)]
enum ParsedQuery {
    Repo {
        endpoint: Option<String>,
        repo_id: String,
        revision: Option<String>,
        pattern: Option<String>,
    },
    Search {
        query: String,
    },
}

#[derive(Clone, Debug, Default, Deserialize)]
struct HfModelSummary {
    #[serde(default)]
    id: String,
    #[serde(default)]
    downloads: u64,
    #[serde(default)]
    likes: u64,
}

#[derive(Clone, Debug, Default, Deserialize)]
struct HfRevisionResponse {
    #[serde(default)]
    siblings: Vec<HfSibling>,
}

#[derive(Clone, Debug, Default, Deserialize)]
struct HfSibling {
    #[serde(default)]
    rfilename: String,
    #[serde(default)]
    size: Option<u64>,
    #[serde(default)]
    lfs: Option<HfLfsInfo>,
}

#[derive(Clone, Debug, Default, Deserialize)]
struct HfLfsInfo {
    #[serde(default)]
    oid: String,
    #[serde(default)]
    size: Option<u64>,
}

#[derive(Clone, Debug, PartialEq, Eq)]
struct RemoteFile {
    /// Repository-relative path returned by the HF API (`rfilename`).
    rfilename: String,
    /// Validated plain basename written inside the destination directory.
    local_name: String,
    /// Expected byte size (0 when the API omitted it).
    size: u64,
    /// Optional 64-char lowercase hex SHA-256 from Git-LFS metadata.
    sha256: Option<String>,
}

#[derive(Clone, Debug, PartialEq, Eq)]
struct ModelVariant {
    /// Display label (e.g. `model.nq4-32.mcf` or `model.mcf (2 shards)`).
    label: String,
    /// Primary filename used for exact pattern matching and `ContainerSet::open`.
    primary_name: String,
    /// Primary shard and any secondary shards in order `0..N`.
    shards: Vec<RemoteFile>,
    /// Optional detached `.sig.json` signature file beside the container.
    signature: Option<RemoteFile>,
    /// Sum of shard byte sizes.
    total_size: u64,
}

#[derive(Clone, Debug)]
struct HfClient {
    endpoint: String,
    token: Option<String>,
    allow_http_loopback: bool,
    metadata_timeout: Duration,
}

impl HfClient {
    fn from_env(override_endpoint: Option<&str>) -> Result<Self, String> {
        let env_endpoint = std::env::var(HF_ENDPOINT_ENV)
            .ok()
            .map(|v| v.trim().to_string())
            .filter(|v| !v.is_empty());
        let raw_token = std::env::var(HF_TOKEN_ENV)
            .ok()
            .map(|v| v.trim().to_string())
            .filter(|v| !v.is_empty());
        Self::from_parts(
            override_endpoint,
            env_endpoint.as_deref(),
            raw_token.as_deref(),
        )
    }

    fn from_parts(
        override_endpoint: Option<&str>,
        env_endpoint: Option<&str>,
        raw_token: Option<&str>,
    ) -> Result<Self, String> {
        let configured_endpoint = env_endpoint
            .map(str::trim)
            .filter(|v| !v.is_empty())
            .unwrap_or(DEFAULT_HF_ENDPOINT)
            .trim_end_matches('/')
            .to_string();
        let endpoint = override_endpoint
            .map(str::trim)
            .filter(|v| !v.is_empty())
            .map(|v| v.trim_end_matches('/').to_string())
            .unwrap_or_else(|| configured_endpoint.clone());

        // Scope HF_TOKEN strictly to the configured Hugging Face endpoint so a
        // third-party URL override cannot exfiltrate credentials.
        let token = if endpoint == configured_endpoint {
            raw_token
                .map(str::trim)
                .filter(|v| !v.is_empty())
                .map(str::to_string)
        } else {
            None
        };

        let client = Self {
            endpoint,
            token,
            allow_http_loopback: true,
            metadata_timeout: Duration::from_secs(30),
        };
        client.validate_url(&client.endpoint)?;
        Ok(client)
    }

    #[cfg(test)]
    fn for_test(endpoint: String) -> Self {
        Self {
            endpoint: endpoint.trim_end_matches('/').to_string(),
            token: None,
            allow_http_loopback: true,
            metadata_timeout: Duration::from_secs(10),
        }
    }

    fn validate_url(&self, url: &str) -> Result<(), String> {
        if url.starts_with("https://") {
            return Ok(());
        }
        if self.allow_http_loopback
            && (url.starts_with("http://127.0.0.1:")
                || url.starts_with("http://localhost:")
                || url.starts_with("http://[::1]:")
                || url == "http://127.0.0.1"
                || url == "http://localhost"
                || url == "http://[::1]")
        {
            return Ok(());
        }
        Err(format!("refusing non-HTTPS URL: {url}"))
    }

    fn agent(&self, total_timeout: Option<Duration>) -> ureq::Agent {
        let mut builder = ureq::Agent::config_builder()
            .timeout_connect(Some(Duration::from_secs(15)))
            .timeout_recv_response(Some(Duration::from_secs(30)))
            .http_status_as_error(false)
            .redirect_auth_headers(ureq::config::RedirectAuthHeaders::Never)
            .user_agent(format!("mantle/{}", mantle_app::VERSION));
        if let Some(t) = total_timeout {
            builder = builder.timeout_global(Some(t));
        }
        builder.build().into()
    }

    fn apply_auth<B>(&self, req: ureq::RequestBuilder<B>) -> ureq::RequestBuilder<B> {
        if let Some(token) = &self.token {
            req.header("Authorization", &format!("Bearer {token}"))
        } else {
            req
        }
    }

    fn search_models(&self, query: &str, only_mantle: bool) -> Result<Vec<HfModelSummary>, String> {
        let encoded = url_encode_component(query);
        let url = if only_mantle {
            format!(
                "{}/api/models?other=mantle&search={encoded}&limit=20",
                self.endpoint
            )
        } else {
            format!("{}/api/models?search={encoded}&limit=20", self.endpoint)
        };
        self.validate_url(&url)?;
        let agent = self.agent(Some(self.metadata_timeout));
        let mut resp = self
            .apply_auth(agent.get(&url))
            .call()
            .map_err(|err| format!("search models on {}: {err}", self.endpoint))?;
        let status = resp.status().as_u16();
        if !(200..300).contains(&status) {
            return Err(format_http_error(status, &url));
        }
        let body = resp
            .body_mut()
            .with_config()
            .limit(MAX_METADATA_BYTES)
            .read_to_string()
            .map_err(|err| format!("read search response: {err}"))?;
        serde_json::from_str(&body).map_err(|err| format!("parse model search JSON: {err}"))
    }

    fn fetch_revision(&self, repo_id: &str, revision: &str) -> Result<HfRevisionResponse, String> {
        let rev_encoded = url_encode_path(revision);
        let url = format!(
            "{}/api/models/{repo_id}/revision/{rev_encoded}?blobs=true",
            self.endpoint
        );
        self.validate_url(&url)?;
        let agent = self.agent(Some(self.metadata_timeout));
        let mut resp = self
            .apply_auth(agent.get(&url))
            .call()
            .map_err(|err| format!("fetch repository metadata for {repo_id}: {err}"))?;
        let status = resp.status().as_u16();
        if !(200..300).contains(&status) {
            return Err(format_http_error(status, &url));
        }
        let body = resp
            .body_mut()
            .with_config()
            .limit(MAX_METADATA_BYTES)
            .read_to_string()
            .map_err(|err| format!("read repository metadata: {err}"))?;
        serde_json::from_str(&body).map_err(|err| format!("parse repository metadata JSON: {err}"))
    }

    fn resolve_url(&self, repo_id: &str, revision: &str, rfilename: &str) -> String {
        let rev_encoded = url_encode_path(revision);
        let file_encoded = url_encode_path(rfilename);
        format!(
            "{}/{repo_id}/resolve/{rev_encoded}/{file_encoded}",
            self.endpoint
        )
    }

    /// Streams `url` into `part_path` with HTTP `Range` resume when a partial
    /// file already exists. Returns `(total_bytes_on_disk, sha256_hex)`.
    fn download_file_resumable(
        &self,
        url: &str,
        part_path: &Path,
        expected_size: u64,
        mut on_progress: impl FnMut(u64, u64, f64),
    ) -> Result<(u64, String), String> {
        self.validate_url(url)?;
        let existing_len = fs::metadata(part_path).map(|m| m.len()).unwrap_or(0);
        let send_range = existing_len > 0 && (expected_size == 0 || existing_len < expected_size);

        if existing_len > 0 && expected_size > 0 && existing_len == expected_size {
            let (digest, total) = mcf::file_sha256(part_path)
                .map_err(|err| format!("hash {}: {err}", part_path.display()))?;
            on_progress(total, expected_size, 0.0);
            return Ok((total, digest));
        }

        // No global timeout: multi-gigabyte model downloads can run for a long
        // time on slower links. Connect and response-header timeouts stay active.
        let agent = self.agent(None);
        let mut req = self.apply_auth(agent.get(url));
        if send_range {
            req = req.header("Range", &format!("bytes={existing_len}-"));
        }

        let resp = req.call().map_err(|err| format!("download {url}: {err}"))?;
        let status = resp.status().as_u16();

        if status == 416 {
            if expected_size > 0 && existing_len == expected_size {
                let (digest, total) = mcf::file_sha256(part_path)
                    .map_err(|err| format!("hash {}: {err}", part_path.display()))?;
                on_progress(total, expected_size, 0.0);
                return Ok((total, digest));
            }
            return Err(format!(
                "server rejected resume range at {existing_len} bytes (HTTP 416); retry with --force"
            ));
        }
        if status != 200 && status != 206 {
            return Err(format_http_error(status, url));
        }

        let resuming = send_range && status == 206;
        let content_len = resp
            .headers()
            .get("content-length")
            .and_then(|v| v.to_str().ok())
            .and_then(|v| v.parse::<u64>().ok());

        let total_expected = if expected_size > 0 {
            expected_size
        } else if resuming {
            content_len
                .map(|n| existing_len.saturating_add(n))
                .unwrap_or(0)
        } else {
            content_len.unwrap_or(0)
        };

        let mut file = if resuming {
            OpenOptions::new()
                .append(true)
                .open(part_path)
                .map_err(|err| format!("open {} for append: {err}", part_path.display()))?
        } else {
            File::create(part_path)
                .map_err(|err| format!("create {}: {err}", part_path.display()))?
        };

        let mut downloaded = if resuming { existing_len } else { 0 };
        let start_bytes = downloaded;
        let start_time = Instant::now();
        let mut last_tick = start_time;

        let mut reader = resp.into_body().into_reader();
        let mut buf = vec![0u8; 64 * 1024];

        loop {
            let n = reader
                .read(&mut buf)
                .map_err(|err| format!("read download stream: {err}"))?;
            if n == 0 {
                break;
            }
            file.write_all(&buf[..n])
                .map_err(|err| format!("write {}: {err}", part_path.display()))?;
            downloaded = downloaded.saturating_add(n as u64);
            if last_tick.elapsed() >= PROGRESS_INTERVAL {
                let elapsed = start_time.elapsed().as_secs_f64();
                let mib_s = if elapsed > 0.0 {
                    (downloaded.saturating_sub(start_bytes) as f64 / (1024.0 * 1024.0)) / elapsed
                } else {
                    0.0
                };
                on_progress(downloaded, total_expected, mib_s);
                last_tick = Instant::now();
            }
        }
        file.flush()
            .map_err(|err| format!("flush {}: {err}", part_path.display()))?;
        drop(file);

        let elapsed = start_time.elapsed().as_secs_f64();
        let mib_s = if elapsed > 0.0 {
            (downloaded.saturating_sub(start_bytes) as f64 / (1024.0 * 1024.0)) / elapsed
        } else {
            0.0
        };
        on_progress(downloaded, total_expected, mib_s);

        let (digest, actual_size) = mcf::file_sha256(part_path)
            .map_err(|err| format!("hash {}: {err}", part_path.display()))?;
        Ok((actual_size, digest))
    }
}

fn format_http_error(status: u16, url: &str) -> String {
    match status {
        401 => format!(
            "HTTP 401 unauthorised for {url}; set {HF_TOKEN_ENV} if this repository is gated or private"
        ),
        403 => format!("HTTP 403 forbidden for {url}; check repository access or {HF_TOKEN_ENV}"),
        404 => format!("HTTP 404 not found: {url}"),
        _ => format!("HTTP {status} from {url}"),
    }
}

fn url_encode_component(raw: &str) -> String {
    let mut out = String::with_capacity(raw.len());
    for byte in raw.bytes() {
        if byte.is_ascii_alphanumeric() || matches!(byte, b'-' | b'_' | b'.' | b'~') {
            out.push(byte as char);
        } else {
            out.push('%');
            const HEX: &[u8; 16] = b"0123456789ABCDEF";
            out.push(HEX[(byte >> 4) as usize] as char);
            out.push(HEX[(byte & 0x0f) as usize] as char);
        }
    }
    out
}

fn url_encode_path(raw: &str) -> String {
    raw.split('/')
        .map(url_encode_component)
        .collect::<Vec<_>>()
        .join("/")
}

/// Parses a `mantle pull` model specification:
/// - Full URL (`https://huggingface.co/<org>/<repo>[/(blob|resolve)/<rev>/<file>]`)
/// - `<org>/<repo>:<pattern>`, `<org>/<repo>@<rev>`, `<org>/<repo>@<rev>:<pattern>`, or `<org>/<repo>`
/// - Bare search query (e.g. `gemma-4`, `LFM3-1.7B`)
fn parse_query(raw: &str) -> Result<ParsedQuery, String> {
    let trimmed = raw.trim();
    if trimmed.is_empty() {
        return Err("model specification is empty".to_string());
    }

    if trimmed.starts_with("https://") || trimmed.starts_with("http://") {
        return parse_url_query(trimmed);
    }

    // Repo specs contain exactly one '/' before any ':' or '@'.
    let head = trimmed.split([':', '@']).next().unwrap_or(trimmed);
    if is_valid_repo_id(head) {
        let rest = &trimmed[head.len()..];
        let (revision, pattern) = if let Some(after_at) = rest.strip_prefix('@') {
            match after_at.split_once(':') {
                Some((rev, pat)) => (non_empty(rev), non_empty(pat)),
                None => (non_empty(after_at), None),
            }
        } else if let Some(after_colon) = rest.strip_prefix(':') {
            (None, non_empty(after_colon))
        } else {
            (None, None)
        };
        return Ok(ParsedQuery::Repo {
            endpoint: None,
            repo_id: head.to_string(),
            revision,
            pattern,
        });
    }

    Ok(ParsedQuery::Search {
        query: trimmed.to_string(),
    })
}

fn parse_url_query(url: &str) -> Result<ParsedQuery, String> {
    let without_fragment = url.split('#').next().unwrap_or(url);
    let without_query = without_fragment
        .split('?')
        .next()
        .unwrap_or(without_fragment);

    let scheme_end = without_query
        .find("://")
        .ok_or_else(|| format!("invalid URL: {url}"))?;
    let after_scheme = &without_query[scheme_end + 3..];
    let (authority, path_raw) = match after_scheme.find('/') {
        Some(idx) => (&after_scheme[..idx], &after_scheme[idx + 1..]),
        None => return Err(format!("URL does not contain a repository path: {url}")),
    };
    if authority.is_empty() {
        return Err(format!("URL has empty host: {url}"));
    }
    let endpoint = format!("{}://{authority}", &without_query[..scheme_end]);
    let parts: Vec<&str> = path_raw.split('/').filter(|p| !p.is_empty()).collect();
    if parts.len() < 2 {
        return Err(format!("URL must include <org>/<repo>: {url}"));
    }
    let repo_id = format!("{}/{}", parts[0], parts[1]);
    if !is_valid_repo_id(&repo_id) {
        return Err(format!("invalid repository id in URL: {repo_id}"));
    }

    let (revision, pattern) = if parts.len() >= 4 && (parts[2] == "blob" || parts[2] == "resolve") {
        let rev = non_empty(parts[3]);
        let pat = if parts.len() >= 5 {
            Some(parts[4..].join("/"))
        } else {
            None
        };
        (rev, pat)
    } else {
        (None, None)
    };

    Ok(ParsedQuery::Repo {
        endpoint: Some(endpoint),
        repo_id,
        revision,
        pattern,
    })
}

fn non_empty(s: &str) -> Option<String> {
    let t = s.trim();
    (!t.is_empty()).then(|| t.to_string())
}

fn is_valid_repo_id(s: &str) -> bool {
    let Some((org, repo)) = s.split_once('/') else {
        return false;
    };
    if repo.contains('/') || org.is_empty() || repo.is_empty() {
        return false;
    }
    if matches!(org, "." | "..") || matches!(repo, "." | "..") {
        return false;
    }
    let ok_char = |b: u8| b.is_ascii_alphanumeric() || matches!(b, b'-' | b'_' | b'.');
    org.bytes().all(ok_char) && repo.bytes().all(ok_char)
}

/// Validates a repository filename and returns the safe plain basename to store
/// in the local models directory. Rejects path traversal, backslashes, NUL
/// bytes, absolute paths, and dot components.
fn sanitize_local_filename(rfilename: &str) -> Result<String, String> {
    if rfilename.is_empty() {
        return Err("empty filename".to_string());
    }
    if rfilename.bytes().any(|b| b == 0 || b == b'\\') {
        return Err(format!(
            "unsafe filename {rfilename:?}: contains separator or NUL"
        ));
    }
    if rfilename.starts_with('/') {
        return Err(format!("unsafe absolute filename {rfilename:?}"));
    }
    let mut last = "";
    for comp in rfilename.split('/') {
        if comp.is_empty() || comp == "." || comp == ".." {
            return Err(format!("unsafe path component in filename {rfilename:?}"));
        }
        if comp.contains(':') {
            return Err(format!(
                "unsafe drive or scheme prefix in filename {rfilename:?}"
            ));
        }
        last = comp;
    }
    if last.is_empty() || last == "." || last == ".." || last.contains('/') || last.contains('\\') {
        return Err(format!("unsafe basename {last:?}"));
    }
    Ok(last.to_string())
}

fn normalize_sha256_hex(oid: &str) -> Option<String> {
    let trimmed = oid.trim();
    if trimmed.len() == 64 && trimmed.bytes().all(|b| b.is_ascii_hexdigit()) {
        Some(trimmed.to_ascii_lowercase())
    } else {
        None
    }
}

fn sibling_to_remote_file(sib: &HfSibling) -> Result<RemoteFile, String> {
    let local_name = sanitize_local_filename(&sib.rfilename)?;
    let size = sib
        .lfs
        .as_ref()
        .and_then(|lfs| lfs.size)
        .or(sib.size)
        .unwrap_or(0);
    let sha256 = sib
        .lfs
        .as_ref()
        .and_then(|lfs| normalize_sha256_hex(&lfs.oid));
    Ok(RemoteFile {
        rfilename: sib.rfilename.clone(),
        local_name,
        size,
        sha256,
    })
}

/// Groups repository siblings into logical single-file and split-container
/// `.mcf` variants, attaching detached `.sig.json` signatures when present.
fn discover_variants(siblings: &[HfSibling]) -> Result<Vec<ModelVariant>, String> {
    let mut sig_files: HashMap<String, RemoteFile> = HashMap::new();
    let mut singles: Vec<RemoteFile> = Vec::new();
    let mut splits: BTreeMap<(String, u32), BTreeMap<u32, RemoteFile>> = BTreeMap::new();

    for sib in siblings {
        let lower = sib.rfilename.to_ascii_lowercase();
        if lower.ends_with(".sig.json") {
            let rf = sibling_to_remote_file(sib)?;
            sig_files.insert(rf.local_name.to_ascii_lowercase(), rf);
            continue;
        }
        if !lower.ends_with(".mcf") {
            continue;
        }
        let rf = sibling_to_remote_file(sib)?;
        if let Some((stem, idx, count)) = mcf::parse_split_shard_name(&rf.local_name) {
            splits
                .entry((stem.to_string(), count))
                .or_default()
                .insert(idx, rf);
        } else {
            singles.push(rf);
        }
    }

    let mut variants = Vec::new();

    for rf in singles {
        let sig = find_signature_for(&rf.local_name, None, &sig_files);
        let total_size = rf.size;
        variants.push(ModelVariant {
            label: rf.local_name.clone(),
            primary_name: rf.local_name.clone(),
            shards: vec![rf],
            signature: sig,
            total_size,
        });
    }

    for ((stem, count), shard_map) in splits {
        let complete = (0..count).all(|idx| shard_map.contains_key(&idx));
        if !complete {
            // Skip incomplete split sets so users cannot accidentally pull a broken model.
            continue;
        }
        let mut shards = Vec::with_capacity(count as usize);
        let mut total_size = 0u64;
        for idx in 0..count {
            let rf = shard_map[&idx].clone();
            total_size = total_size.saturating_add(rf.size);
            shards.push(rf);
        }
        let primary_name = shards[0].local_name.clone();
        let sig = find_signature_for(&primary_name, Some(&stem), &sig_files);
        variants.push(ModelVariant {
            label: format!("{stem}.mcf ({count} shards)"),
            primary_name,
            shards,
            signature: sig,
            total_size,
        });
    }

    variants.sort_by(|a, b| {
        a.label
            .to_ascii_lowercase()
            .cmp(&b.label.to_ascii_lowercase())
    });
    Ok(variants)
}

fn find_signature_for(
    primary_name: &str,
    split_stem: Option<&str>,
    sig_files: &HashMap<String, RemoteFile>,
) -> Option<RemoteFile> {
    let mut candidates = vec![format!("{primary_name}.sig.json")];
    if let Some(stem) = primary_stem_without_mcf(primary_name) {
        candidates.push(format!("{stem}.sig.json"));
    }
    if let Some(stem) = split_stem {
        candidates.push(format!("{stem}.mcf.sig.json"));
        candidates.push(format!("{stem}.sig.json"));
    }
    for cand in candidates {
        if let Some(rf) = sig_files.get(&cand.to_ascii_lowercase()) {
            return Some(rf.clone());
        }
    }
    None
}

fn primary_stem_without_mcf(name: &str) -> Option<&str> {
    name.strip_suffix(".mcf")
        .or_else(|| name.strip_suffix(".MCF"))
}

fn filter_variants<'a>(
    variants: &'a [ModelVariant],
    pattern: Option<&str>,
) -> Vec<&'a ModelVariant> {
    let Some(pat) = pattern.map(str::trim).filter(|s| !s.is_empty()) else {
        return variants.iter().collect();
    };
    let lower = pat.to_ascii_lowercase();
    let exact: Vec<&ModelVariant> = variants
        .iter()
        .filter(|v| {
            v.primary_name.eq_ignore_ascii_case(pat)
                || v.label.eq_ignore_ascii_case(pat)
                || primary_stem_without_mcf(&v.primary_name)
                    .is_some_and(|stem| stem.eq_ignore_ascii_case(pat))
        })
        .collect();
    if !exact.is_empty() {
        return exact;
    }
    variants
        .iter()
        .filter(|v| {
            v.primary_name.to_ascii_lowercase().contains(&lower)
                || v.label.to_ascii_lowercase().contains(&lower)
        })
        .collect()
}

fn pick_best_fit_variant<'a>(
    candidates: &[&'a ModelVariant],
    available_memory: Option<u64>,
) -> &'a ModelVariant {
    if let Some(avail) = available_memory {
        let budget = (avail as f64 * 0.85) as u64;
        if let Some(best) = candidates
            .iter()
            .copied()
            .filter(|v| v.total_size > 0 && v.total_size <= budget)
            .max_by_key(|v| v.total_size)
        {
            return best;
        }
    }
    candidates
        .iter()
        .copied()
        .min_by_key(|v| v.total_size)
        .expect("candidates is non-empty")
}

fn fit_label_for_size(size: u64, available_memory: Option<u64>) -> String {
    let Some(avail) = available_memory else {
        return String::new();
    };
    if size == 0 {
        return String::new();
    }
    if size <= avail {
        "fits".to_string()
    } else {
        format!("needs {}", paths::format_model_size(size))
    }
}

fn print_variants_table(repo_id: &str, variants: &[ModelVariant], available_memory: Option<u64>) {
    let mut table = paths::Table::new(&["#", "VARIANT", "SIZE", "FIT"]);
    for (idx, v) in variants.iter().enumerate() {
        let size = if v.total_size > 0 {
            paths::format_model_size(v.total_size)
        } else {
            "unknown".to_string()
        };
        let sig_note = if v.signature.is_some() { " [sig]" } else { "" };
        table.add_row(vec![
            (idx + 1).to_string(),
            format!("{}{sig_note}", v.label),
            size,
            fit_label_for_size(v.total_size, available_memory),
        ]);
    }
    let mut err = io::stderr();
    let _ = writeln!(err, "Variants in {repo_id}:");
    let _ = write!(err, "{}", table.render());
}

fn prompt_choice(max: usize, label: &str) -> Result<usize, String> {
    let mut err = io::stderr();
    let stdin = io::stdin();
    let mut handle = stdin.lock();
    loop {
        let _ = write!(err, "Select {label} [1-{max}, q to cancel]: ");
        let _ = err.flush();
        let mut line = String::new();
        if handle
            .read_line(&mut line)
            .map_err(|e| format!("read input: {e}"))?
            == 0
        {
            return Err("cancelled".to_string());
        }
        let trimmed = line.trim();
        if trimmed.eq_ignore_ascii_case("q") {
            return Err("cancelled".to_string());
        }
        if let Ok(n) = trimmed.parse::<usize>()
            && (1..=max).contains(&n)
        {
            return Ok(n - 1);
        }
    }
}

fn resolve_dest_dir(flag: Option<&str>) -> Result<PathBuf, String> {
    let cfg = config::load_config();
    let dir = match paths::models_dir(flag, &cfg.models_dir) {
        Some(path) => path,
        None => {
            let home = mantle_app::home_dir()
                .ok_or_else(|| "cannot determine home directory; pass --models-path".to_string())?;
            let fallback = home
                .join(".local")
                .join("share")
                .join("mantle")
                .join("models");
            let _ = writeln!(
                io::stderr(),
                "No models_dir configured; using {} (set it with `mantle config set models_dir <dir>`)",
                fallback.display()
            );
            fallback
        }
    };
    fs::create_dir_all(&dir)
        .map_err(|err| format!("create models directory {}: {err}", dir.display()))?;
    Ok(dir)
}

fn format_progress_line(name: &str, done: u64, total: u64, mib_s: f64) -> String {
    let done_mib = done as f64 / (1024.0 * 1024.0);
    if total > 0 {
        let total_mib = total as f64 / (1024.0 * 1024.0);
        let pct = ((done as f64 / total as f64) * 100.0).min(100.0);
        if mib_s > 0.0 {
            format!("{name}: {done_mib:.1} / {total_mib:.1} MiB ({pct:.0}%) @ {mib_s:.1} MiB/s")
        } else {
            format!("{name}: {done_mib:.1} / {total_mib:.1} MiB ({pct:.0}%)")
        }
    } else if mib_s > 0.0 {
        format!("{name}: {done_mib:.1} MiB @ {mib_s:.1} MiB/s")
    } else {
        format!("{name}: {done_mib:.1} MiB")
    }
}

fn download_and_verify_variant(
    client: &HfClient,
    repo_id: &str,
    revision: &str,
    variant: &ModelVariant,
    dest_dir: &Path,
    mode: VerifyMode,
    show_progress: bool,
) -> Result<PathBuf, String> {
    let mut final_paths: Vec<PathBuf> = Vec::with_capacity(variant.shards.len());
    let mut part_paths: Vec<PathBuf> = Vec::with_capacity(variant.shards.len());

    let mut files_to_fetch: Vec<&RemoteFile> = variant.shards.iter().collect();
    if let Some(sig) = &variant.signature {
        files_to_fetch.push(sig);
    }

    for rf in &files_to_fetch {
        let final_path = dest_dir.join(&rf.local_name);
        let part_path = dest_dir.join(format!("{}.part", rf.local_name));
        let url = client.resolve_url(repo_id, revision, &rf.rfilename);

        let mut stderr = io::stderr();
        let (size, digest) =
            client.download_file_resumable(&url, &part_path, rf.size, |done, total, mib_s| {
                if show_progress {
                    let line = format_progress_line(&rf.local_name, done, total, mib_s);
                    let _ = write!(stderr, "\r{line}\x1b[K");
                    let _ = stderr.flush();
                }
            })?;
        if show_progress {
            let _ = writeln!(stderr);
        }

        if rf.size > 0 && size != rf.size {
            let _ = fs::remove_file(&part_path);
            return Err(format!(
                "size mismatch for {}: downloaded {size} bytes, expected {}",
                rf.local_name, rf.size
            ));
        }

        if let Some(expected_sha) = &rf.sha256
            && digest != *expected_sha
        {
            let _ = fs::remove_file(&part_path);
            return Err(format!(
                "SHA-256 mismatch for {}: expected {expected_sha}, got {digest}",
                rf.local_name
            ));
        }

        part_paths.push(part_path);
        final_paths.push(final_path);
    }

    for (part, final_path) in part_paths.iter().zip(final_paths.iter()) {
        fs::rename(part, final_path).map_err(|err| {
            format!(
                "rename {} to {}: {err}",
                part.display(),
                final_path.display()
            )
        })?;
    }

    let primary_dest = dest_dir.join(&variant.primary_name);
    let verify_result =
        ContainerSet::open(&primary_dest).and_then(|set| mcf::verify_container_set(&set, mode));

    match verify_result {
        Ok(report) => {
            let _ = writeln!(
                io::stderr(),
                "Verified {} ({:?})",
                primary_dest.display(),
                report.status
            );
            Ok(primary_dest)
        }
        Err(err) => {
            for path in &final_paths {
                let _ = fs::remove_file(path);
            }
            Err(format!(
                "container verification failed for {}: {err}",
                primary_dest.display()
            ))
        }
    }
}

fn resolve_search_repo(client: &HfClient, query: &str, yes: bool) -> Result<String, String> {
    let mut hits = client.search_models(query, true)?;
    if hits.is_empty() {
        hits = client.search_models(&format!("{query} MCF"), false)?;
    }
    hits.retain(|h| is_valid_repo_id(&h.id));
    if hits.is_empty() {
        return Err(format!(
            "no Hugging Face repositories found matching {query:?}"
        ));
    }
    if hits.len() == 1 {
        return Ok(hits[0].id.clone());
    }
    if yes {
        hits.sort_by(|a, b| {
            b.downloads
                .cmp(&a.downloads)
                .then_with(|| b.likes.cmp(&a.likes))
                .then_with(|| a.id.cmp(&b.id))
        });
        return Ok(hits[0].id.clone());
    }
    let mut err = io::stderr();
    let _ = writeln!(err, "Repositories matching {query:?}:");
    for (idx, hit) in hits.iter().enumerate() {
        let _ = writeln!(err, "  {:>2}  {}", idx + 1, hit.id);
    }
    if paths::interactive() {
        let choice = prompt_choice(hits.len(), "repository")?;
        return Ok(hits[choice].id.clone());
    }
    let ids: Vec<&str> = hits.iter().map(|h| h.id.as_str()).collect();
    Err(format!(
        "search {query:?} matched {} repositories; specify one of: {}",
        hits.len(),
        ids.join(", ")
    ))
}

/// Entry point for `mantle pull`.
pub fn run(args: PullArgs) -> Result<(), Box<dyn std::error::Error>> {
    let Some(raw_model) = args
        .model
        .as_deref()
        .map(str::trim)
        .filter(|s| !s.is_empty())
    else {
        return Err(Exit(
            "usage: mantle pull <org/repo[:pattern] | url | search-query>".to_string(),
        )
        .into());
    };

    let parsed = parse_query(raw_model).map_err(Exit)?;
    let (override_endpoint, repo_id, revision, url_pattern) = match parsed {
        ParsedQuery::Repo {
            endpoint,
            repo_id,
            revision,
            pattern,
        } => (
            endpoint,
            repo_id,
            revision.unwrap_or_else(|| args.revision.clone()),
            pattern,
        ),
        ParsedQuery::Search { query } => {
            let client = HfClient::from_env(None).map_err(Exit)?;
            let repo_id = resolve_search_repo(&client, &query, args.yes).map_err(Exit)?;
            (None, repo_id, args.revision.clone(), None)
        }
    };

    let client = HfClient::from_env(override_endpoint.as_deref()).map_err(Exit)?;
    let rev_info = client.fetch_revision(&repo_id, &revision).map_err(Exit)?;
    let variants = discover_variants(&rev_info.siblings).map_err(Exit)?;
    if variants.is_empty() {
        return Err(Exit(format!(
            "no .mcf model files found in {repo_id} (revision {revision})"
        ))
        .into());
    }

    let avail_mem = catalog::available_memory();
    if args.list {
        print_variants_table(&repo_id, &variants, avail_mem);
        return Ok(());
    }

    let pattern = args.file.as_deref().or(url_pattern.as_deref());
    let matches = filter_variants(&variants, pattern);
    if matches.is_empty() {
        print_variants_table(&repo_id, &variants, avail_mem);
        return Err(Exit(format!(
            "no .mcf variant in {repo_id} matches {:?}",
            pattern.unwrap_or("")
        ))
        .into());
    }

    let selected = if matches.len() == 1 {
        matches[0]
    } else if args.yes {
        pick_best_fit_variant(&matches, avail_mem)
    } else if paths::interactive() {
        print_variants_table(&repo_id, &variants, avail_mem);
        let idx = prompt_choice(matches.len(), "variant").map_err(Exit)?;
        matches[idx]
    } else {
        let names: Vec<&str> = matches.iter().map(|v| v.primary_name.as_str()).collect();
        return Err(Exit(format!(
            "multiple .mcf variants match in {repo_id}; pass --file <pattern> or --yes: {}",
            names.join(", ")
        ))
        .into());
    };

    let dest_dir = resolve_dest_dir(args.models_path.as_deref()).map_err(Exit)?;
    let primary_dest = dest_dir.join(&selected.primary_name);
    let verify_mode = if args.fast_verify {
        VerifyMode::Fast
    } else {
        VerifyMode::Full
    };

    if primary_dest.exists()
        && !args.force
        && let Ok(set) = ContainerSet::open(&primary_dest)
        && mcf::verify_container_set(&set, verify_mode).is_ok()
    {
        let _ = writeln!(
            io::stderr(),
            "{} already exists and passed verification (pass --force to re-download)",
            primary_dest.display()
        );
        return Ok(());
    }

    let _ = writeln!(
        io::stderr(),
        "Pulling {} from {repo_id}@{revision} into {}",
        selected.label,
        dest_dir.display()
    );
    let path = download_and_verify_variant(
        &client,
        &repo_id,
        &revision,
        selected,
        &dest_dir,
        verify_mode,
        paths::interactive(),
    )
    .map_err(Exit)?;
    println!("{}", path.display());
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::net::TcpListener;
    use std::thread;

    fn sha256_hex_bytes(data: &[u8]) -> String {
        mcf::sha256_hex(data)
    }

    fn build_mini_mcf(name: &str) -> Vec<u8> {
        let mut writer = mcf::Writer::new(io::Cursor::new(Vec::new())).expect("mcf writer");
        let model_info = mcf::encode_model_info(&mcf::ModelInfo {
            model_name: name.to_string(),
            ..mcf::ModelInfo::default()
        })
        .expect("encode model info");
        writer
            .write_section(mcf::SectionType::MODEL_INFO, 1, &model_info)
            .expect("write model info");
        writer.finalise().expect("finalise mcf");
        writer.into_inner().into_inner()
    }

    fn spawn_loopback_server(
        routes: HashMap<String, Vec<u8>>,
        support_range: bool,
    ) -> (String, thread::JoinHandle<()>) {
        let listener = TcpListener::bind("127.0.0.1:0").expect("bind loopback");
        let addr = listener.local_addr().expect("local addr");
        let base_url = format!("http://{addr}");

        let handle = thread::spawn(move || {
            for stream in listener.incoming() {
                let Ok(mut stream) = stream else {
                    break;
                };
                let mut req_buf = [0u8; 4096];
                let Ok(n) = stream.read(&mut req_buf) else {
                    continue;
                };
                if n == 0 {
                    continue;
                }
                let req_text = String::from_utf8_lossy(&req_buf[..n]);
                let first_line = req_text.lines().next().unwrap_or("");
                let mut parts = first_line.split_whitespace();
                let _method = parts.next().unwrap_or("");
                let path = parts.next().unwrap_or("/");
                if path == "/__stop__" {
                    let _ = write!(stream, "HTTP/1.1 200 OK\r\nContent-Length: 0\r\n\r\n");
                    break;
                }

                let range_start = req_text.lines().find_map(|line| {
                    let (k, v) = line.split_once(':')?;
                    if !k.eq_ignore_ascii_case("range") {
                        return None;
                    }
                    let bytes = v.trim().strip_prefix("bytes=")?;
                    let (start, _) = bytes.split_once('-')?;
                    start.parse::<usize>().ok()
                });

                let Some(body) = routes.get(path) else {
                    let _ = write!(
                        stream,
                        "HTTP/1.1 404 Not Found\r\nContent-Length: 0\r\nConnection: close\r\n\r\n"
                    );
                    continue;
                };

                if let Some(start) = range_start
                    && support_range
                {
                    if start >= body.len() {
                        let _ = write!(
                            stream,
                            "HTTP/1.1 416 Range Not Satisfiable\r\nContent-Length: 0\r\nConnection: close\r\n\r\n"
                        );
                        continue;
                    }
                    let slice = &body[start..];
                    let header = format!(
                        "HTTP/1.1 206 Partial Content\r\nContent-Length: {}\r\nContent-Range: bytes {start}-{}/{}\r\nConnection: close\r\n\r\n",
                        slice.len(),
                        body.len() - 1,
                        body.len()
                    );
                    let _ = stream.write_all(header.as_bytes());
                    let _ = stream.write_all(slice);
                } else {
                    let header = format!(
                        "HTTP/1.1 200 OK\r\nContent-Length: {}\r\nConnection: close\r\n\r\n",
                        body.len()
                    );
                    let _ = stream.write_all(header.as_bytes());
                    let _ = stream.write_all(body);
                }
            }
        });
        (base_url, handle)
    }

    fn stop_server(base_url: &str) {
        let client = HfClient::for_test(base_url.to_string());
        let _ = client
            .agent(Some(Duration::from_secs(2)))
            .get(&format!("{base_url}/__stop__"))
            .call();
    }

    #[test]
    fn parses_urls_repo_specs_and_search_queries() {
        assert_eq!(
            parse_query("org/repo").unwrap(),
            ParsedQuery::Repo {
                endpoint: None,
                repo_id: "org/repo".into(),
                revision: None,
                pattern: None,
            }
        );
        assert_eq!(
            parse_query("org/repo:nq4-32").unwrap(),
            ParsedQuery::Repo {
                endpoint: None,
                repo_id: "org/repo".into(),
                revision: None,
                pattern: Some("nq4-32".into()),
            }
        );
        assert_eq!(
            parse_query("org/repo@v1.0:model.mcf").unwrap(),
            ParsedQuery::Repo {
                endpoint: None,
                repo_id: "org/repo".into(),
                revision: Some("v1.0".into()),
                pattern: Some("model.mcf".into()),
            }
        );
        assert_eq!(
            parse_query(
                "https://huggingface.co/acme/gemma/resolve/main/gemma.nq4.mcf?download=true"
            )
            .unwrap(),
            ParsedQuery::Repo {
                endpoint: Some("https://huggingface.co".into()),
                repo_id: "acme/gemma".into(),
                revision: Some("main".into()),
                pattern: Some("gemma.nq4.mcf".into()),
            }
        );
        assert_eq!(
            parse_query("https://huggingface.co/acme/gemma/blob/dev/sub/gemma.mcf#top").unwrap(),
            ParsedQuery::Repo {
                endpoint: Some("https://huggingface.co".into()),
                repo_id: "acme/gemma".into(),
                revision: Some("dev".into()),
                pattern: Some("sub/gemma.mcf".into()),
            }
        );
        assert_eq!(
            parse_query("gemma-4").unwrap(),
            ParsedQuery::Search {
                query: "gemma-4".into(),
            }
        );
    }

    #[test]
    fn rejects_path_traversal_and_unsafe_filenames() {
        assert_eq!(sanitize_local_filename("model.mcf").unwrap(), "model.mcf");
        assert_eq!(
            sanitize_local_filename("q4/model.mcf").unwrap(),
            "model.mcf"
        );
        assert!(sanitize_local_filename("../evil.mcf").is_err());
        assert!(sanitize_local_filename("a/../../evil.mcf").is_err());
        assert!(sanitize_local_filename("/etc/passwd.mcf").is_err());
        assert!(sanitize_local_filename("dir\\model.mcf").is_err());
        assert!(sanitize_local_filename("bad\0.mcf").is_err());
        assert!(sanitize_local_filename(".").is_err());
        assert!(sanitize_local_filename("..").is_err());
        assert!(sanitize_local_filename("").is_err());
    }

    #[test]
    fn groups_single_split_and_signature_variants() {
        let siblings = vec![
            HfSibling {
                rfilename: "tiny.mcf".into(),
                size: Some(100),
                lfs: None,
            },
            HfSibling {
                rfilename: "tiny.mcf.sig.json".into(),
                size: Some(20),
                lfs: None,
            },
            HfSibling {
                rfilename: "big-00001-of-00002.mcf".into(),
                size: Some(500),
                lfs: None,
            },
            HfSibling {
                rfilename: "big-00002-of-00002.mcf".into(),
                size: Some(700),
                lfs: None,
            },
            HfSibling {
                rfilename: "big.sig.json".into(),
                size: Some(25),
                lfs: None,
            },
            HfSibling {
                rfilename: "broken-00001-of-00002.mcf".into(),
                size: Some(50),
                lfs: None,
            },
            HfSibling {
                rfilename: "README.md".into(),
                size: Some(10),
                lfs: None,
            },
        ];

        let variants = discover_variants(&siblings).expect("discover");
        assert_eq!(variants.len(), 2);
        assert_eq!(variants[0].label, "big.mcf (2 shards)");
        assert_eq!(variants[0].total_size, 1200);
        assert_eq!(variants[0].shards.len(), 2);
        assert!(variants[0].signature.is_some());
        assert_eq!(variants[1].label, "tiny.mcf");
        assert_eq!(variants[1].total_size, 100);
        assert!(variants[1].signature.is_some());
    }

    #[test]
    fn resumes_partial_download_with_http_206() {
        let payload = b"0123456789abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ".to_vec();
        let expected_sha = sha256_hex_bytes(&payload);
        let mut routes = HashMap::new();
        routes.insert("/file.bin".to_string(), payload.clone());

        let (base_url, handle) = spawn_loopback_server(routes, true);
        let dir = std::env::temp_dir().join(format!("mantle-pull-resume-{}", std::process::id()));
        let _ = fs::remove_dir_all(&dir);
        fs::create_dir_all(&dir).unwrap();
        let part = dir.join("file.bin.part");
        fs::write(&part, &payload[..16]).unwrap();

        let client = HfClient::for_test(base_url.clone());
        let (size, sha) = client
            .download_file_resumable(
                &format!("{base_url}/file.bin"),
                &part,
                payload.len() as u64,
                |_, _, _| {},
            )
            .expect("resume download");
        stop_server(&base_url);
        let _ = handle.join();

        assert_eq!(size, payload.len() as u64);
        assert_eq!(sha, expected_sha);
        assert_eq!(fs::read(&part).unwrap(), payload);
        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn rejects_sha256_mismatch_and_corrupt_container() {
        let bad_bytes = b"not a valid mcf container at all".to_vec();
        let bad_sha = sha256_hex_bytes(&bad_bytes);
        let mut routes = HashMap::new();
        routes.insert(
            "/acme/test/resolve/main/bad.mcf".to_string(),
            bad_bytes.clone(),
        );

        let (base_url, handle) = spawn_loopback_server(routes, true);
        let dir = std::env::temp_dir().join(format!("mantle-pull-bad-{}", std::process::id()));
        let _ = fs::remove_dir_all(&dir);
        fs::create_dir_all(&dir).unwrap();
        let client = HfClient::for_test(base_url.clone());

        let wrong_sha_variant = ModelVariant {
            label: "bad.mcf".into(),
            primary_name: "bad.mcf".into(),
            shards: vec![RemoteFile {
                rfilename: "bad.mcf".into(),
                local_name: "bad.mcf".into(),
                size: bad_bytes.len() as u64,
                sha256: Some("0".repeat(64)),
            }],
            signature: None,
            total_size: bad_bytes.len() as u64,
        };
        let err = download_and_verify_variant(
            &client,
            "acme/test",
            "main",
            &wrong_sha_variant,
            &dir,
            VerifyMode::Fast,
            false,
        )
        .expect_err("sha mismatch must fail");
        assert!(err.contains("SHA-256 mismatch"), "{err}");
        assert!(!dir.join("bad.mcf").exists());

        let corrupt_variant = ModelVariant {
            label: "bad.mcf".into(),
            primary_name: "bad.mcf".into(),
            shards: vec![RemoteFile {
                rfilename: "bad.mcf".into(),
                local_name: "bad.mcf".into(),
                size: bad_bytes.len() as u64,
                sha256: Some(bad_sha),
            }],
            signature: None,
            total_size: bad_bytes.len() as u64,
        };
        let err = download_and_verify_variant(
            &client,
            "acme/test",
            "main",
            &corrupt_variant,
            &dir,
            VerifyMode::Fast,
            false,
        )
        .expect_err("corrupt mcf must fail");
        assert!(err.contains("verification failed"), "{err}");
        assert!(!dir.join("bad.mcf").exists());

        stop_server(&base_url);
        let _ = handle.join();
        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn downloads_and_verifies_real_mini_mcf_container() {
        let mcf_bytes = build_mini_mcf("mini-test");
        let mcf_sha = sha256_hex_bytes(&mcf_bytes);
        let mut routes = HashMap::new();
        routes.insert(
            "/acme/mini/resolve/main/mini.mcf".to_string(),
            mcf_bytes.clone(),
        );

        let (base_url, handle) = spawn_loopback_server(routes, true);
        let dir = std::env::temp_dir().join(format!("mantle-pull-ok-{}", std::process::id()));
        let _ = fs::remove_dir_all(&dir);
        fs::create_dir_all(&dir).unwrap();

        let client = HfClient::for_test(base_url.clone());
        let variant = ModelVariant {
            label: "mini.mcf".into(),
            primary_name: "mini.mcf".into(),
            shards: vec![RemoteFile {
                rfilename: "mini.mcf".into(),
                local_name: "mini.mcf".into(),
                size: mcf_bytes.len() as u64,
                sha256: Some(mcf_sha),
            }],
            signature: None,
            total_size: mcf_bytes.len() as u64,
        };
        let path = download_and_verify_variant(
            &client,
            "acme/mini",
            "main",
            &variant,
            &dir,
            VerifyMode::Full,
            false,
        )
        .expect("verified pull");
        stop_server(&base_url);
        let _ = handle.join();

        assert_eq!(path, dir.join("mini.mcf"));
        assert_eq!(fs::read(&path).unwrap(), mcf_bytes);
        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn hf_token_is_not_attached_to_untrusted_override_endpoints() {
        let default_client =
            HfClient::from_parts(None, None, Some("hf_test_placeholder")).expect("default");
        assert!(default_client.token.is_some());

        let same_override = HfClient::from_parts(
            Some("https://huggingface.co/"),
            None,
            Some("hf_test_placeholder"),
        )
        .expect("same host");
        assert!(same_override.token.is_some());

        let foreign = HfClient::from_parts(
            Some("https://mirror.example.com"),
            None,
            Some("hf_test_placeholder"),
        )
        .expect("foreign host");
        assert!(foreign.token.is_none());
    }
}
