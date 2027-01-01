//! `mantle self-update`: check for, verify, and install GitHub Releases.
//!
//! Fetches release metadata from GitHub Releases over HTTPS (`ureq` + `rustls`),
//! selects the newest release that satisfies the configured minimum release age
//! (24h by default), verifies `SHA256SUMS` (or the release asset's SHA-256
//! digest), extracts `.tar.gz` (Linux) or `.zip` (Windows) with strict
//! path-traversal guards, runs `<staged> --version` before swapping, and
//! replaces the installed binary (and sibling `lib/` for CUDA builds)
//! atomically.

use std::cmp::Ordering;
use std::fs::{self, File};
use std::io::{self, BufRead, IsTerminal, Read, Write};
use std::path::{Component, Path, PathBuf};
use std::process::Command;
use std::time::{Duration, Instant, SystemTime, UNIX_EPOCH};

use clap::Args;
use flate2::read::GzDecoder;
use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};

use crate::config;
use crate::human;
use crate::inspect::Exit;
use crate::paths::{self, Usage};
use crate::style;

/// Default GitHub Releases API base for Mantle.
const DEFAULT_API_BASE: &str = "https://api.github.com/repos/samcharles93/mantle";
/// Default minimum release age (24 hours), matching `mise`.
pub(crate) const DEFAULT_MIN_RELEASE_AGE_SECS: u64 = 24 * 3600;
/// Cooldown between periodic background checks when `auto_update: true`.
const AUTO_UPDATE_CHECK_INTERVAL_SECS: u64 = 6 * 3600;
/// Maximum size for release metadata and `SHA256SUMS` responses (4 MiB).
const MAX_METADATA_BYTES: u64 = 4 * 1024 * 1024;
/// Maximum uncompressed size allowed for a single extracted archive file (2 GiB).
const MAX_EXTRACTED_FILE_BYTES: u64 = 2 * 1024 * 1024 * 1024;

const DIM: &str = "\x1b[2m";
const GREEN: &str = "\x1b[32m";
const CYAN: &str = "\x1b[36m";
const BOLD: &str = "\x1b[1m";
const RESET: &str = "\x1b[0m";

/// Arguments for `mantle self-update`.
#[derive(Clone, Args, Debug)]
pub struct SelfUpdateArgs {
    /// Specific release tag to install (for example `v1270`). Defaults to the latest eligible release.
    #[arg(value_name = "VERSION")]
    pub version: Option<String>,

    /// Skip the confirmation prompt
    #[arg(short = 'y', long = "yes")]
    pub yes: bool,

    /// Check whether an update is available without downloading or installing it
    #[arg(long = "check")]
    pub check: bool,

    /// Reinstall even when already on the target version
    #[arg(short = 'f', long = "force")]
    pub force: bool,

    /// Include prerelease tags (`vN-...`)
    #[arg(long = "prerelease")]
    pub prerelease: bool,

    /// Minimum age a release must reach before selection (for example `24h`, `0`, `2d`)
    #[arg(
        long = "min-age",
        value_name = "DURATION",
        env = "MANTLE_MIN_RELEASE_AGE"
    )]
    pub min_age: Option<String>,

    /// Release variant to install (`cpu`, `cuda`, or `vulkan`). Defaults to the running binary's variant.
    #[arg(long = "variant", value_name = "VARIANT")]
    pub variant: Option<String>,
}

/// Parsed Mantle `vN` or `vN-prerelease` version tag.
#[derive(Clone, Debug, PartialEq, Eq)]
pub(crate) struct VnVersion {
    pub(crate) count: u64,
    pub(crate) prerelease: Option<String>,
}

impl VnVersion {
    pub(crate) fn parse(raw: &str) -> Option<Self> {
        let rest = raw.trim().strip_prefix('v')?;
        let (digits, suffix) = match rest.split_once('-') {
            Some((digits, suffix)) => (digits, Some(suffix)),
            None => (rest, None),
        };
        if digits.is_empty()
            || digits.starts_with('0')
            || !digits.bytes().all(|b| b.is_ascii_digit())
        {
            return None;
        }
        let count = digits.parse::<u64>().ok()?;
        let prerelease = match suffix {
            Some(s) => {
                if s.is_empty()
                    || !s
                        .bytes()
                        .all(|b| b.is_ascii_alphanumeric() || b == b'.' || b == b'-')
                {
                    return None;
                }
                Some(s.to_string())
            }
            None => None,
        };
        Some(Self { count, prerelease })
    }
}

impl Ord for VnVersion {
    fn cmp(&self, other: &Self) -> Ordering {
        self.count.cmp(&other.count).then_with(|| {
            match (&self.prerelease, &other.prerelease) {
                (None, None) => Ordering::Equal,
                // A stable release ranks ahead of a prerelease with the same count.
                (None, Some(_)) => Ordering::Greater,
                (Some(_), None) => Ordering::Less,
                (Some(a), Some(b)) => a.cmp(b),
            }
        })
    }
}

impl PartialOrd for VnVersion {
    fn partial_cmp(&self, other: &Self) -> Option<Ordering> {
        Some(self.cmp(other))
    }
}

/// Returns true when `candidate` is strictly newer than `current`.
pub(crate) fn is_newer_version(candidate: &str, current: &str) -> bool {
    let Some(cand) = VnVersion::parse(candidate) else {
        return false;
    };
    match VnVersion::parse(current) {
        Some(curr) => cand > curr,
        // A `dev` build without a commit count is treated as older than any tagged release.
        None => true,
    }
}

/// Parses a human release-age duration (`0`, `30m`, `24h`, `2d`, `1w`, `1d12h`) into seconds.
pub(crate) fn parse_release_age_secs(raw: &str) -> Result<u64, String> {
    let s = raw.trim();
    if s.is_empty() {
        return Err("expected a duration such as 24h, 2d, or 0".to_string());
    }
    if s == "0" {
        return Ok(0);
    }
    let bytes = s.as_bytes();
    let mut i = 0usize;
    let mut total: u64 = 0;
    while i < bytes.len() {
        let start = i;
        while i < bytes.len() && bytes[i].is_ascii_digit() {
            i += 1;
        }
        if i == start {
            return Err(format!(
                "invalid duration {raw:?}; expected digits followed by s, m, h, d, or w (or 0)"
            ));
        }
        let value: u64 = s[start..i]
            .parse()
            .map_err(|_| format!("duration out of range: {raw:?}"))?;
        if i >= bytes.len() {
            return Err(format!(
                "missing unit in duration {raw:?}; use s, m, h, d, or w (for example 24h)"
            ));
        }
        let unit = (bytes[i] as char).to_ascii_lowercase();
        i += 1;
        let mult: u64 = match unit {
            's' => 1,
            'm' => 60,
            'h' => 3600,
            'd' => 86_400,
            'w' => 7 * 86_400,
            _ => {
                return Err(format!(
                    "unknown unit {unit:?} in duration {raw:?}; use s, m, h, d, or w"
                ));
            }
        };
        let part = value
            .checked_mul(mult)
            .ok_or_else(|| format!("duration out of range: {raw:?}"))?;
        total = total
            .checked_add(part)
            .ok_or_else(|| format!("duration out of range: {raw:?}"))?;
    }
    Ok(total)
}

/// Formats a duration in seconds compactly (`24h`, `2d`, `45m`, `7h30m`, `0s`).
pub(crate) fn format_release_age(secs: u64) -> String {
    if secs == 0 {
        return "0s".to_string();
    }
    if secs == 86_400 {
        return "24h".to_string();
    }
    if secs.is_multiple_of(86_400) {
        return format!("{}d", secs / 86_400);
    }
    if secs.is_multiple_of(3600) {
        return format!("{}h", secs / 3600);
    }
    if secs.is_multiple_of(60) {
        return format!("{}m", secs / 60);
    }
    if secs >= 86_400 {
        let d = secs / 86_400;
        let h = (secs % 86_400) / 3600;
        return if h > 0 {
            format!("{d}d{h}h")
        } else {
            format!("{d}d")
        };
    }
    if secs >= 3600 {
        let h = secs / 3600;
        let m = (secs % 3600) / 60;
        return if m > 0 {
            format!("{h}h{m}m")
        } else {
            format!("{h}h")
        };
    }
    if secs >= 60 {
        let m = secs / 60;
        let rem = secs % 60;
        return format!("{m}m{rem}s");
    }
    format!("{secs}s")
}

/// Parses an RFC 3339 UTC timestamp (`YYYY-MM-DDTHH:MM:SSZ`, optional fractional
/// seconds or `+00:00`) into Unix epoch seconds.
pub(crate) fn parse_rfc3339_utc(raw: &str) -> Option<u64> {
    let s = raw.trim();
    let s = s.strip_suffix('Z').or_else(|| s.strip_suffix("+00:00"))?;
    let (date, time_full) = s.split_once('T')?;
    let time = time_full.split('.').next()?;

    let mut dparts = date.split('-');
    let year: i64 = dparts.next()?.parse().ok()?;
    let month: u32 = dparts.next()?.parse().ok()?;
    let day: u32 = dparts.next()?.parse().ok()?;
    if dparts.next().is_some() {
        return None;
    }

    let mut tparts = time.split(':');
    let hour: u32 = tparts.next()?.parse().ok()?;
    let minute: u32 = tparts.next()?.parse().ok()?;
    let second: u32 = tparts.next()?.parse().ok()?;
    if tparts.next().is_some() {
        return None;
    }

    if !(1..=12).contains(&month) || !(1..=31).contains(&day) {
        return None;
    }
    if hour > 23 || minute > 59 || second > 60 {
        return None;
    }
    let max_day = days_in_month(year, month);
    if day > max_day {
        return None;
    }

    let days = days_from_civil(year, month, day);
    if days < 0 {
        return None;
    }
    let secs = (days as u64)
        .checked_mul(86_400)?
        .checked_add(u64::from(hour) * 3600)?
        .checked_add(u64::from(minute) * 60)?
        .checked_add(u64::from(second.min(59)))?;
    Some(secs)
}

fn is_leap_year(year: i64) -> bool {
    (year % 4 == 0 && year % 100 != 0) || year % 400 == 0
}

fn days_in_month(year: i64, month: u32) -> u32 {
    match month {
        1 | 3 | 5 | 7 | 8 | 10 | 12 => 31,
        4 | 6 | 9 | 11 => 30,
        2 if is_leap_year(year) => 29,
        2 => 28,
        _ => 0,
    }
}

/// Howard Hinnant's civil-to-days algorithm (days since 1970-01-01).
fn days_from_civil(year: i64, month: u32, day: u32) -> i64 {
    let y = year - i64::from(month <= 2);
    let era = if y >= 0 { y } else { y - 399 } / 400;
    let yoe = (y - era * 400) as u64;
    let m = u64::from(month);
    let doy = (153 * (if m > 2 { m - 3 } else { m + 9 }) + 2) / 5 + u64::from(day) - 1;
    let doe = yoe * 365 + yoe / 4 - yoe / 100 + doy;
    era * 146_097 + doe as i64 - 719_468
}

fn now_unix_secs() -> u64 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map_or(0, |d| d.as_secs())
}

/// GitHub Release JSON subset.
#[derive(Clone, Debug, Deserialize, Serialize)]
pub(crate) struct Release {
    pub(crate) tag_name: String,
    #[serde(default)]
    pub(crate) draft: bool,
    #[serde(default)]
    pub(crate) prerelease: bool,
    #[serde(default)]
    pub(crate) published_at: Option<String>,
    #[serde(default)]
    pub(crate) assets: Vec<ReleaseAsset>,
}

/// GitHub Release asset JSON subset.
#[derive(Clone, Debug, Deserialize, Serialize)]
pub(crate) struct ReleaseAsset {
    pub(crate) name: String,
    pub(crate) browser_download_url: String,
    #[serde(default)]
    pub(crate) size: u64,
    #[serde(default)]
    pub(crate) digest: Option<String>,
}

/// Expected archive stem and filename matching `scripts/package_release.py`.
pub(crate) fn expected_asset_name(tag: &str, target: &str, variant: &str) -> (String, String) {
    let suffix = match variant {
        "cuda" => "-cuda",
        "vulkan" => "-vulkan",
        _ => "",
    };
    let stem = format!("mantle-{tag}-{target}{suffix}");
    let ext = if target.contains("windows") {
        "zip"
    } else {
        "tar.gz"
    };
    (stem.clone(), format!("{stem}.{ext}"))
}

#[derive(Clone, Debug)]
pub(crate) struct SelectQuery<'a> {
    pub(crate) requested_version: Option<&'a str>,
    pub(crate) target: &'a str,
    pub(crate) variant: &'a str,
    pub(crate) include_prerelease: bool,
    pub(crate) min_age_secs: u64,
}

#[derive(Clone, Debug)]
pub(crate) struct HeldBackRelease {
    pub(crate) tag: String,
    pub(crate) age_secs: u64,
}

#[derive(Clone, Debug)]
pub(crate) struct SelectedRelease {
    pub(crate) release: Release,
    pub(crate) asset: ReleaseAsset,
    pub(crate) asset_stem: String,
    pub(crate) checksums_asset: Option<ReleaseAsset>,
    pub(crate) held_back: Option<HeldBackRelease>,
}

/// Selects the target release and its matching archive asset.
pub(crate) fn select_release(
    releases: &[Release],
    now_unix: u64,
    query: &SelectQuery<'_>,
) -> Result<SelectedRelease, String> {
    if let Some(raw_tag) = query.requested_version {
        let wanted = normalize_requested_tag(raw_tag)?;
        let release = releases
            .iter()
            .find(|r| !r.draft && r.tag_name == wanted)
            .ok_or_else(|| format!("release {wanted} not found"))?;
        let (stem, asset_name) =
            expected_asset_name(&release.tag_name, query.target, query.variant);
        let asset = release
            .assets
            .iter()
            .find(|a| a.name == asset_name)
            .cloned()
            .ok_or_else(|| {
                format!(
                    "release {wanted} has no asset {asset_name} for {}/{}",
                    query.target, query.variant
                )
            })?;
        let checksums_asset = release
            .assets
            .iter()
            .find(|a| a.name == "SHA256SUMS")
            .cloned();
        return Ok(SelectedRelease {
            release: release.clone(),
            asset,
            asset_stem: stem,
            checksums_asset,
            held_back: None,
        });
    }

    let mut best: Option<(
        VnVersion,
        Release,
        ReleaseAsset,
        String,
        Option<ReleaseAsset>,
    )> = None;
    let mut held_back: Option<(VnVersion, HeldBackRelease)> = None;

    for release in releases {
        if release.draft {
            continue;
        }
        let Some(ver) = VnVersion::parse(&release.tag_name) else {
            continue;
        };
        let is_pre = release.prerelease || ver.prerelease.is_some();
        if is_pre && !query.include_prerelease {
            continue;
        }
        let (stem, asset_name) =
            expected_asset_name(&release.tag_name, query.target, query.variant);
        let Some(asset) = release
            .assets
            .iter()
            .find(|a| a.name == asset_name)
            .cloned()
        else {
            continue;
        };

        if query.min_age_secs > 0 {
            let Some(published_str) = release.published_at.as_deref() else {
                continue;
            };
            let Some(published_unix) = parse_rfc3339_utc(published_str) else {
                continue;
            };
            let age_secs = now_unix.saturating_sub(published_unix);
            if age_secs < query.min_age_secs {
                let replace = held_back
                    .as_ref()
                    .is_none_or(|(prev_ver, _)| ver > *prev_ver);
                if replace {
                    held_back = Some((
                        ver,
                        HeldBackRelease {
                            tag: release.tag_name.clone(),
                            age_secs,
                        },
                    ));
                }
                continue;
            }
        }

        let replace = best
            .as_ref()
            .is_none_or(|(best_ver, _, _, _, _)| ver > *best_ver);
        if replace {
            let checksums = release
                .assets
                .iter()
                .find(|a| a.name == "SHA256SUMS")
                .cloned();
            best = Some((ver, release.clone(), asset, stem, checksums));
        }
    }

    let held_back_out = held_back.and_then(|(hb_ver, hb)| {
        let newer_than_best = best
            .as_ref()
            .is_none_or(|(best_ver, _, _, _, _)| hb_ver > *best_ver);
        newer_than_best.then_some(hb)
    });

    match best {
        Some((_, release, asset, asset_stem, checksums_asset)) => Ok(SelectedRelease {
            release,
            asset,
            asset_stem,
            checksums_asset,
            held_back: held_back_out,
        }),
        None => {
            if let Some(hb) = held_back_out {
                Err(format!(
                    "no release meets the minimum release age of {} (latest is {}, published {} ago; pass --min-age 0 or set min_release_age in config)",
                    format_release_age(query.min_age_secs),
                    hb.tag,
                    format_release_age(hb.age_secs),
                ))
            } else {
                Err(format!(
                    "no matching release found for {}/{}",
                    query.target, query.variant
                ))
            }
        }
    }
}

fn normalize_requested_tag(raw: &str) -> Result<String, String> {
    let trimmed = raw.trim();
    let candidate = if trimmed.starts_with('v') {
        trimmed.to_string()
    } else {
        format!("v{trimmed}")
    };
    if VnVersion::parse(&candidate).is_none() {
        return Err(format!(
            "invalid release version {raw:?}: expected a vN tag (for example v1270)"
        ));
    }
    Ok(candidate)
}

/// Parses a `SHA256SUMS` manifest and returns the lowercase hex SHA-256 for `filename`.
pub(crate) fn parse_sha256sums(contents: &str, filename: &str) -> Option<String> {
    for line in contents.lines() {
        let trimmed = line.trim();
        if trimmed.is_empty() || trimmed.starts_with('#') {
            continue;
        }
        let mut parts = trimmed.splitn(2, |c: char| c.is_ascii_whitespace());
        let hash = parts.next()?.trim();
        let rest = parts.next()?.trim();
        let entry_name = rest.strip_prefix('*').unwrap_or(rest).trim();
        if entry_name == filename && is_valid_sha256_hex(hash) {
            return Some(hash.to_ascii_lowercase());
        }
    }
    None
}

fn parse_asset_digest(digest: Option<&str>) -> Option<String> {
    let raw = digest?.trim();
    let hex = raw.strip_prefix("sha256:")?;
    is_valid_sha256_hex(hex).then(|| hex.to_ascii_lowercase())
}

fn is_valid_sha256_hex(s: &str) -> bool {
    s.len() == 64 && s.bytes().all(|b| b.is_ascii_hexdigit())
}

fn encode_hex_lower(bytes: &[u8]) -> String {
    const HEX: &[u8; 16] = b"0123456789abcdef";
    let mut out = String::with_capacity(bytes.len() * 2);
    for &b in bytes {
        out.push(HEX[(b >> 4) as usize] as char);
        out.push(HEX[(b & 0x0f) as usize] as char);
    }
    out
}

/// HTTP client wrapper for GitHub Releases and asset downloads.
pub(crate) struct ReleaseClient {
    api_base: String,
    allow_http_loopback: bool,
    metadata_timeout: Duration,
}

impl ReleaseClient {
    fn production(metadata_timeout: Duration) -> Self {
        Self {
            api_base: DEFAULT_API_BASE.to_string(),
            allow_http_loopback: false,
            metadata_timeout,
        }
    }

    #[cfg(test)]
    pub(crate) fn for_test(api_base: String) -> Self {
        Self {
            api_base,
            allow_http_loopback: true,
            metadata_timeout: Duration::from_secs(5),
        }
    }

    fn validate_url(&self, url: &str) -> Result<(), String> {
        if url.starts_with("https://") {
            return Ok(());
        }
        if self.allow_http_loopback
            && (url.starts_with("http://127.0.0.1:") || url.starts_with("http://localhost:"))
        {
            return Ok(());
        }
        Err(format!("refusing non-HTTPS URL: {url}"))
    }

    fn agent(&self, total_timeout: Option<Duration>) -> ureq::Agent {
        let mut builder = ureq::Agent::config_builder()
            .timeout_connect(Some(Duration::from_secs(15)))
            .timeout_recv_response(Some(Duration::from_secs(30)))
            .redirect_auth_headers(ureq::config::RedirectAuthHeaders::Never)
            .user_agent(format!("mantle/{}", mantle_app::VERSION));
        if let Some(t) = total_timeout {
            builder = builder.timeout_global(Some(t));
        }
        builder.build().into()
    }

    fn github_token_for(&self, url: &str) -> Option<String> {
        if !url.starts_with("https://api.github.com/") {
            return None;
        }
        for name in ["GITHUB_TOKEN", "GH_TOKEN"] {
            if let Ok(val) = std::env::var(name) {
                let trimmed = val.trim();
                if !trimmed.is_empty() {
                    return Some(trimmed.to_string());
                }
            }
        }
        None
    }

    pub(crate) fn list_releases(&self) -> Result<Vec<Release>, String> {
        let url = format!("{}/releases?per_page=30", self.api_base);
        self.validate_url(&url)?;
        let agent = self.agent(Some(self.metadata_timeout));
        let mut req = agent
            .get(&url)
            .header("Accept", "application/vnd.github+json")
            .header("X-GitHub-Api-Version", "2022-11-28");
        if let Some(token) = self.github_token_for(&url) {
            req = req.header("Authorization", &format!("Bearer {token}"));
        }
        let mut resp = req
            .call()
            .map_err(|err| format!("fetch releases from {url}: {err}"))?;
        let text = resp
            .body_mut()
            .with_config()
            .limit(MAX_METADATA_BYTES)
            .read_to_string()
            .map_err(|err| format!("read releases response: {err}"))?;
        serde_json::from_str(&text).map_err(|err| format!("parse releases JSON: {err}"))
    }

    pub(crate) fn fetch_text(&self, url: &str) -> Result<String, String> {
        self.validate_url(url)?;
        let agent = self.agent(Some(self.metadata_timeout));
        let mut resp = agent
            .get(url)
            .call()
            .map_err(|err| format!("download {url}: {err}"))?;
        resp.body_mut()
            .with_config()
            .limit(MAX_METADATA_BYTES)
            .read_to_string()
            .map_err(|err| format!("read {url}: {err}"))
    }

    /// Streams `url` to `dest_path`, returning `(bytes_written, sha256_hex)`.
    pub(crate) fn download_with_sha256(
        &self,
        url: &str,
        expected_size: u64,
        dest_path: &Path,
        mut on_progress: impl FnMut(u64, u64),
    ) -> Result<(u64, String), String> {
        self.validate_url(url)?;
        // No global timeout here: a 680 MiB CUDA archive can legitimately take
        // several minutes on slower connections. Connect and initial response
        // headers still enforce bounded timeouts.
        let agent = self.agent(None);
        let resp = agent
            .get(url)
            .call()
            .map_err(|err| format!("download {url}: {err}"))?;

        let content_len = resp
            .headers()
            .get("content-length")
            .and_then(|v| v.to_str().ok())
            .and_then(|v| v.parse::<u64>().ok())
            .unwrap_or(expected_size);

        let mut reader = resp.into_body().into_reader();
        let mut file = File::create(dest_path)
            .map_err(|err| format!("create {}: {err}", dest_path.display()))?;
        let mut hasher = Sha256::new();
        let mut buf = [0u8; 64 * 1024];
        let mut total = 0u64;
        let mut last_tick = Instant::now();

        loop {
            let n = reader
                .read(&mut buf)
                .map_err(|err| format!("read download stream: {err}"))?;
            if n == 0 {
                break;
            }
            file.write_all(&buf[..n])
                .map_err(|err| format!("write {}: {err}", dest_path.display()))?;
            hasher.update(&buf[..n]);
            total += n as u64;
            if last_tick.elapsed() >= Duration::from_millis(75) {
                on_progress(total, content_len);
                last_tick = Instant::now();
            }
        }
        file.flush()
            .map_err(|err| format!("flush {}: {err}", dest_path.display()))?;
        on_progress(total, content_len);
        let digest = encode_hex_lower(&hasher.finalize());
        Ok((total, digest))
    }
}

/// Resolves the expected SHA-256 hex digest for `selected`, failing closed if
/// neither `SHA256SUMS` nor the asset metadata supplies one.
fn resolve_expected_sha256(
    client: &ReleaseClient,
    selected: &SelectedRelease,
) -> Result<String, String> {
    if let Some(sums_asset) = &selected.checksums_asset {
        let text = client.fetch_text(&sums_asset.browser_download_url)?;
        if let Some(hash) = parse_sha256sums(&text, &selected.asset.name) {
            return Ok(hash);
        }
        return Err(format!(
            "SHA256SUMS in {} has no entry for {}",
            selected.release.tag_name, selected.asset.name
        ));
    }
    if let Some(hash) = parse_asset_digest(selected.asset.digest.as_deref()) {
        return Ok(hash);
    }
    Err(format!(
        "release {} provides no SHA-256 checksum for {}; refusing unverified install",
        selected.release.tag_name, selected.asset.name
    ))
}

/// Extracted payload staged inside a temporary directory.
#[derive(Debug)]
pub(crate) struct StagedPayload {
    pub(crate) binary: PathBuf,
    pub(crate) lib_dir: Option<PathBuf>,
}

/// Validates that an archive entry path is relative and free of traversal
/// components, stripping the expected `<stem>/` prefix when present.
fn clean_archive_relpath(raw: &Path, expected_stem: &str) -> Result<Option<PathBuf>, String> {
    let mut parts: Vec<&std::ffi::OsStr> = Vec::new();
    for comp in raw.components() {
        match comp {
            Component::Normal(p) => parts.push(p),
            Component::CurDir => {}
            Component::ParentDir | Component::RootDir | Component::Prefix(_) => {
                return Err(format!("unsafe archive entry path: {}", raw.display()));
            }
        }
    }
    if parts.is_empty() {
        return Ok(None);
    }
    let slice = if parts[0] == expected_stem {
        &parts[1..]
    } else {
        &parts[..]
    };
    if slice.is_empty() {
        return Ok(None);
    }
    let mut rel = PathBuf::new();
    for p in slice {
        rel.push(p);
    }
    Ok(Some(rel))
}

/// Decides whether `rel` (relative to the archive root) is an installable file
/// (`mantle` / `mantle.exe`, or a direct child under `lib/`).
fn is_installable_entry(rel: &Path, exe_name: &str) -> bool {
    let comps: Vec<&std::ffi::OsStr> = rel.iter().collect();
    if comps.len() == 1 && comps[0] == exe_name {
        return true;
    }
    comps.len() == 2 && comps[0] == "lib"
}

fn copy_bounded(mut reader: impl Read, dest: &Path) -> Result<(), String> {
    let mut out = File::create(dest).map_err(|err| format!("create {}: {err}", dest.display()))?;
    let mut limited = reader.by_ref().take(MAX_EXTRACTED_FILE_BYTES + 1);
    let copied = io::copy(&mut limited, &mut out)
        .map_err(|err| format!("extract {}: {err}", dest.display()))?;
    if copied > MAX_EXTRACTED_FILE_BYTES {
        let _ = fs::remove_file(dest);
        return Err(format!(
            "archive entry {} exceeds size limit",
            dest.display()
        ));
    }
    out.flush()
        .map_err(|err| format!("flush {}: {err}", dest.display()))?;
    Ok(())
}

#[cfg(unix)]
fn set_executable(path: &Path) -> Result<(), String> {
    use std::os::unix::fs::PermissionsExt;
    fs::set_permissions(path, fs::Permissions::from_mode(0o755))
        .map_err(|err| format!("chmod {}: {err}", path.display()))
}

#[cfg(not(unix))]
fn set_executable(_path: &Path) -> Result<(), String> {
    Ok(())
}

/// Extracts `mantle` / `mantle.exe` (and optional `lib/*`) from a `.tar.gz` or `.zip` archive.
pub(crate) fn extract_release_archive(
    archive_path: &Path,
    asset_name: &str,
    asset_stem: &str,
    exe_name: &str,
    stage_dir: &Path,
) -> Result<StagedPayload, String> {
    if asset_name.ends_with(".tar.gz") {
        extract_tar_gz(archive_path, asset_stem, exe_name, stage_dir)
    } else if asset_name.ends_with(".zip") {
        extract_zip(archive_path, asset_stem, exe_name, stage_dir)
    } else {
        Err(format!("unsupported archive format: {asset_name}"))
    }
}

fn extract_tar_gz(
    archive_path: &Path,
    asset_stem: &str,
    exe_name: &str,
    stage_dir: &Path,
) -> Result<StagedPayload, String> {
    let file = File::open(archive_path)
        .map_err(|err| format!("open {}: {err}", archive_path.display()))?;
    let gz = GzDecoder::new(file);
    let mut archive = tar::Archive::new(gz);
    let mut found_bin: Option<PathBuf> = None;
    let mut has_lib = false;

    let entries = archive
        .entries()
        .map_err(|err| format!("read tar archive: {err}"))?;
    for entry_res in entries {
        let entry = entry_res.map_err(|err| format!("read tar entry: {err}"))?;
        let entry_type = entry.header().entry_type();
        let raw_path = entry
            .path()
            .map_err(|err| format!("read tar entry path: {err}"))?
            .into_owned();
        if entry_type.is_symlink() || entry_type.is_hard_link() {
            return Err(format!(
                "refusing symlink or hardlink in release archive: {}",
                raw_path.display()
            ));
        }
        if !entry_type.is_file() {
            continue;
        }
        let Some(rel) = clean_archive_relpath(&raw_path, asset_stem)? else {
            continue;
        };
        if !is_installable_entry(&rel, exe_name) {
            continue;
        }
        let dst = stage_dir.join(&rel);
        if let Some(parent) = dst.parent() {
            fs::create_dir_all(parent)
                .map_err(|err| format!("mkdir {}: {err}", parent.display()))?;
        }
        copy_bounded(entry, &dst)?;
        if rel == Path::new(exe_name) {
            set_executable(&dst)?;
            found_bin = Some(dst);
        } else {
            if rel
                .file_name()
                .and_then(|n| n.to_str())
                .is_some_and(|n| n.contains(".so"))
            {
                set_executable(&dst)?;
            }
            has_lib = true;
        }
    }

    let binary = found_bin.ok_or_else(|| {
        format!(
            "archive {} does not contain {exe_name}",
            archive_path.display()
        )
    })?;
    let lib_dir = has_lib.then(|| stage_dir.join("lib"));
    Ok(StagedPayload { binary, lib_dir })
}

fn extract_zip(
    archive_path: &Path,
    asset_stem: &str,
    exe_name: &str,
    stage_dir: &Path,
) -> Result<StagedPayload, String> {
    let file = File::open(archive_path)
        .map_err(|err| format!("open {}: {err}", archive_path.display()))?;
    let mut zip = zip::ZipArchive::new(file).map_err(|err| format!("open zip archive: {err}"))?;
    let mut found_bin: Option<PathBuf> = None;
    let mut has_lib = false;

    for idx in 0..zip.len() {
        let entry = zip
            .by_index(idx)
            .map_err(|err| format!("read zip entry {idx}: {err}"))?;
        if entry.is_dir() {
            continue;
        }
        let raw_name = entry
            .name()
            .map_err(|err| format!("read zip entry name: {err}"))?
            .into_owned();
        if entry.is_symlink() {
            return Err(format!("refusing symlink in release archive: {raw_name}"));
        }
        let enclosed = entry
            .enclosed_name()
            .ok_or_else(|| format!("unsafe zip entry path: {raw_name}"))?;
        let Some(rel) = clean_archive_relpath(&enclosed, asset_stem)? else {
            continue;
        };
        if !is_installable_entry(&rel, exe_name) {
            continue;
        }
        let dst = stage_dir.join(&rel);
        if let Some(parent) = dst.parent() {
            fs::create_dir_all(parent)
                .map_err(|err| format!("mkdir {}: {err}", parent.display()))?;
        }
        copy_bounded(entry, &dst)?;
        if rel == Path::new(exe_name) {
            set_executable(&dst)?;
            found_bin = Some(dst);
        } else {
            has_lib = true;
        }
    }

    let binary = found_bin.ok_or_else(|| {
        format!(
            "archive {} does not contain {exe_name}",
            archive_path.display()
        )
    })?;
    let lib_dir = has_lib.then(|| stage_dir.join("lib"));
    Ok(StagedPayload { binary, lib_dir })
}

/// Runs `<staged_bin> --version` with `LD_LIBRARY_PATH` stripped (exercising
/// bundled CUDA `$ORIGIN/lib` on Linux) and checks it reports `mantle <tag>`.
pub(crate) fn verify_staged_binary(staged_bin: &Path, expected_tag: &str) -> Result<(), String> {
    let output = Command::new(staged_bin)
        .arg("--version")
        .env_remove("LD_LIBRARY_PATH")
        .output()
        .map_err(|err| {
            format!(
                "failed to run downloaded binary {}: {err}",
                staged_bin.display()
            )
        })?;
    if !output.status.success() {
        let stderr = String::from_utf8_lossy(&output.stderr);
        return Err(format!(
            "downloaded binary failed `--version` ({}): {}",
            output.status,
            stderr.trim()
        ));
    }
    let printed = String::from_utf8_lossy(&output.stdout).trim().to_string();
    let expected = format!("mantle {expected_tag}");
    if printed != expected {
        return Err(format!(
            "downloaded binary reported {printed:?}, expected {expected:?}"
        ));
    }
    Ok(())
}

/// Verifies we can create files in `install_dir` before starting a large download.
fn ensure_dir_writable(install_dir: &Path) -> Result<(), String> {
    let probe = install_dir.join(format!(".mantle-write-probe-{}", std::process::id()));
    match fs::OpenOptions::new()
        .write(true)
        .create_new(true)
        .open(&probe)
    {
        Ok(_) => {
            let _ = fs::remove_file(&probe);
            Ok(())
        }
        Err(err) if err.kind() == io::ErrorKind::PermissionDenied => Err(format!(
            "cannot write to {}: permission denied (re-run with elevated permissions or move mantle to a user-writable directory)",
            install_dir.display()
        )),
        Err(err) => Err(format!("cannot write to {}: {err}", install_dir.display())),
    }
}

/// Staging directory inside `install_dir` removed automatically on drop.
struct StageDir(PathBuf);

impl StageDir {
    fn create(install_dir: &Path) -> Result<Self, String> {
        let path = install_dir.join(format!(".mantle-update-{}", std::process::id()));
        let _ = fs::remove_dir_all(&path);
        fs::create_dir_all(&path)
            .map_err(|err| format!("create staging dir {}: {err}", path.display()))?;
        #[cfg(unix)]
        {
            use std::os::unix::fs::PermissionsExt;
            let _ = fs::set_permissions(&path, fs::Permissions::from_mode(0o700));
        }
        Ok(Self(path))
    }

    fn path(&self) -> &Path {
        &self.0
    }
}

impl Drop for StageDir {
    fn drop(&mut self) {
        let _ = fs::remove_dir_all(&self.0);
    }
}

/// Atomically installs `payload` over `target_exe` (and sibling `lib/` when present).
pub(crate) fn install_staged_payload(
    payload: &StagedPayload,
    target_exe: &Path,
) -> Result<(), String> {
    let install_dir = target_exe.parent().ok_or_else(|| {
        format!(
            "target binary {} has no parent directory",
            target_exe.display()
        )
    })?;
    let pid = std::process::id();

    let mut lib_backup: Option<PathBuf> = None;
    let live_lib = install_dir.join("lib");
    if let Some(staged_lib) = &payload.lib_dir {
        if live_lib.exists() {
            let backup = install_dir.join(format!(".lib.old-{pid}"));
            let _ = fs::remove_dir_all(&backup);
            fs::rename(&live_lib, &backup).map_err(|err| {
                format!(
                    "back up existing {} before update: {err}",
                    live_lib.display()
                )
            })?;
            lib_backup = Some(backup);
        }
        if let Err(err) = fs::rename(staged_lib, &live_lib) {
            if let Some(backup) = &lib_backup {
                let _ = fs::rename(backup, &live_lib);
            }
            return Err(format!("install {}: {err}", live_lib.display()));
        }
    }

    let swap_result = swap_executable(&payload.binary, target_exe);
    if let Err(err) = swap_result {
        if payload.lib_dir.is_some() {
            let _ = fs::remove_dir_all(&live_lib);
            if let Some(backup) = &lib_backup {
                let _ = fs::rename(backup, &live_lib);
            }
        }
        return Err(err);
    }

    if let Some(backup) = lib_backup {
        let _ = fs::remove_dir_all(backup);
    }
    Ok(())
}

#[cfg(unix)]
fn swap_executable(staged_bin: &Path, target_exe: &Path) -> Result<(), String> {
    fs::rename(staged_bin, target_exe)
        .map_err(|err| format!("replace {}: {err}", target_exe.display()))
}

#[cfg(windows)]
fn swap_executable(staged_bin: &Path, target_exe: &Path) -> Result<(), String> {
    let mut old_os = target_exe.as_os_str().to_os_string();
    old_os.push(".old");
    let old_exe = PathBuf::from(old_os);
    if old_exe.exists() {
        let _ = fs::remove_file(&old_exe);
    }
    if target_exe.exists() {
        fs::rename(target_exe, &old_exe).map_err(|err| {
            format!(
                "move running binary aside ({}): {err}",
                target_exe.display()
            )
        })?;
    }
    if let Err(err) = fs::rename(staged_bin, target_exe) {
        let _ = fs::rename(&old_exe, target_exe);
        return Err(format!("install {}: {err}", target_exe.display()));
    }
    Ok(())
}

/// Removes a leftover `mantle.exe.old` created during a previous Windows update.
pub(crate) fn cleanup_old_binary() {
    #[cfg(windows)]
    if let Ok(exe) = std::env::current_exe() {
        let resolved = fs::canonicalize(&exe).unwrap_or(exe);
        let mut old_os = resolved.into_os_string();
        old_os.push(".old");
        let old_exe = PathBuf::from(old_os);
        if old_exe.exists() {
            let _ = fs::remove_file(old_exe);
        }
    }
}

fn current_executable_path() -> Result<PathBuf, String> {
    let exe =
        std::env::current_exe().map_err(|err| format!("resolve current executable path: {err}"))?;
    Ok(fs::canonicalize(&exe).unwrap_or(exe))
}

fn resolve_variant(flag: Option<&str>, target: &str) -> Result<String, String> {
    let variant = match flag {
        Some(raw) => raw.trim().to_ascii_lowercase(),
        None => mantle_app::VARIANT.to_string(),
    };
    if !matches!(variant.as_str(), "cpu" | "cuda" | "vulkan") {
        return Err(format!(
            "unknown variant {variant:?}; expected cpu, cuda, or vulkan"
        ));
    }
    if variant == "cuda" && !target.contains("linux") {
        return Err(format!(
            "CUDA release archives are only published for Linux targets (current target: {target})"
        ));
    }
    if variant == "vulkan" && !target.contains("linux") && !target.contains("windows") {
        return Err(format!(
            "Vulkan release archives are only published for Linux and Windows targets (current target: {target})"
        ));
    }
    Ok(variant)
}

fn resolve_min_age_secs(flag: Option<&str>, cfg: &config::Config) -> Result<u64, String> {
    if let Some(raw) = flag {
        return parse_release_age_secs(raw).map_err(|err| format!("--min-age: {err}"));
    }
    if let Some(raw) = cfg.min_release_age.as_deref() {
        return parse_release_age_secs(raw).map_err(|err| format!("config min_release_age: {err}"));
    }
    Ok(DEFAULT_MIN_RELEASE_AGE_SECS)
}

/// Interactive `Update mantle to <tag>? [Y/n]` prompt matching `mise`'s layout.
fn confirm_update(tag: &str, size_bytes: u64) -> Result<bool, String> {
    let mut err = io::stderr();
    let colour = style::stderr_styled();
    let size_note = if size_bytes > 0 {
        format!(" ({})", human::bytes(size_bytes))
    } else {
        String::new()
    };
    let prompt = if colour {
        format!("{BOLD}Update mantle to {tag}{size_note}?{RESET} {DIM}[Y/n]{RESET} ")
    } else {
        format!("Update mantle to {tag}{size_note}? [Y/n] ")
    };
    let _ = write!(err, "{prompt}");
    let _ = err.flush();

    let mut line = String::new();
    let n = io::stdin()
        .lock()
        .read_line(&mut line)
        .map_err(|e| format!("read confirmation: {e}"))?;
    if n == 0 {
        let _ = writeln!(err);
        return Ok(false);
    }
    let answer = line.trim().to_ascii_lowercase();
    let approved = matches!(answer.as_str(), "" | "y" | "yes");

    // On an interactive terminal, rewrite the prompt line cleanly as `Update mantle to v1270? Yes`.
    if io::stderr().is_terminal() {
        let label = if approved { "Yes" } else { "No" };
        let styled_label = if colour && approved {
            format!("{GREEN}{label}{RESET}")
        } else if colour {
            format!("{DIM}{label}{RESET}")
        } else {
            label.to_string()
        };
        let _ = write!(
            err,
            "\x1b[1A\r\x1b[2KUpdate mantle to {tag}{size_note}? {styled_label}\n"
        );
        let _ = err.flush();
    }
    Ok(approved)
}

/// Renders one `self-update     <status> ... <mark>` progress line on stderr.
fn render_step_line(status: &str, detail: Option<&str>, done: bool) {
    let mut err = io::stderr();
    let is_tty = err.is_terminal() && !style::is_dumb_term();
    let colour = style::stderr_styled();
    let left = match detail {
        Some(d) => format!("self-update     {status} ({d})"),
        None => format!("self-update     {status}"),
    };

    if done {
        let mark_plain = "✔";
        let mark = if colour {
            format!("{GREEN}{mark_plain}{RESET}")
        } else {
            mark_plain.to_string()
        };
        if is_tty {
            let width = crossterm::terminal::size()
                .map(|(cols, _)| usize::from(cols))
                .unwrap_or(80);
            let pad = width.saturating_sub(left.chars().count() + 1).max(2);
            let styled_left = if colour {
                format!(
                    "{CYAN}self-update{RESET}     {}",
                    &left["self-update     ".len()..]
                )
            } else {
                left
            };
            let _ = writeln!(err, "\r\x1b[2K{styled_left}{}{mark}", " ".repeat(pad));
        } else {
            let _ = writeln!(err, "{left}  {mark}");
        }
        let _ = err.flush();
        return;
    }

    if is_tty {
        let styled_left = if colour {
            format!(
                "{CYAN}self-update{RESET}     {DIM}{}{RESET}",
                &left["self-update     ".len()..]
            )
        } else {
            left
        };
        let _ = write!(err, "\r\x1b[2K{styled_left}");
        let _ = err.flush();
    }
}

/// Downloads, verifies, extracts, smoke-tests, and installs `selected` over `target_exe`.
pub(crate) fn perform_install(
    client: &ReleaseClient,
    selected: &SelectedRelease,
    target_exe: &Path,
    show_progress: bool,
) -> Result<(), String> {
    let install_dir = target_exe.parent().ok_or_else(|| {
        format!(
            "target binary {} has no parent directory",
            target_exe.display()
        )
    })?;
    ensure_dir_writable(install_dir)?;

    let expected_sha = resolve_expected_sha256(client, selected)?;
    let stage = StageDir::create(install_dir)?;
    let archive_path = stage.path().join(&selected.asset.name);

    let started = Instant::now();
    if show_progress {
        render_step_line("downloading release", None, false);
    }
    let (_, actual_sha) = client.download_with_sha256(
        &selected.asset.browser_download_url,
        selected.asset.size,
        &archive_path,
        |done, total| {
            if !show_progress {
                return;
            }
            let elapsed = started.elapsed().as_secs_f64();
            let rate = if elapsed >= 0.25 && done > 0 {
                format!(", {}/s", human::bytes((done as f64 / elapsed) as u64))
            } else {
                String::new()
            };
            let detail = if total > 0 {
                format!("{} / {}{rate}", human::bytes(done), human::bytes(total))
            } else {
                format!("{}{rate}", human::bytes(done))
            };
            render_step_line("downloading release", Some(&detail), false);
        },
    )?;

    if actual_sha != expected_sha {
        return Err(format!(
            "SHA-256 mismatch for {}: expected {expected_sha}, got {actual_sha}",
            selected.asset.name
        ));
    }

    if show_progress {
        render_step_line("extracting release", None, false);
    }
    let exe_name = if selected.asset.name.ends_with(".zip") {
        "mantle.exe"
    } else {
        "mantle"
    };
    let extract_dir = stage.path().join("extracted");
    fs::create_dir_all(&extract_dir)
        .map_err(|err| format!("create {}: {err}", extract_dir.display()))?;
    let payload = extract_release_archive(
        &archive_path,
        &selected.asset.name,
        &selected.asset_stem,
        exe_name,
        &extract_dir,
    )?;

    if show_progress {
        render_step_line("verifying release", None, false);
    }
    verify_staged_binary(&payload.binary, &selected.release.tag_name)?;
    install_staged_payload(&payload, target_exe)?;

    if show_progress {
        render_step_line("downloading release", None, true);
    }
    Ok(())
}

/// Entry point for `mantle self-update`.
pub fn run(args: SelfUpdateArgs) -> Result<(), Box<dyn std::error::Error>> {
    let cfg = config::load_config();
    let target = mantle_app::TARGET;
    let variant = resolve_variant(args.variant.as_deref(), target).map_err(Usage)?;
    let min_age_secs = resolve_min_age_secs(args.min_age.as_deref(), &cfg).map_err(Usage)?;
    let current = mantle_app::VERSION;
    let client = ReleaseClient::production(Duration::from_secs(15));

    let spinner = style::Spinner::start("Checking for updates");
    let releases = client.list_releases();
    spinner.finish();
    let releases = releases.map_err(|e| Exit(format!("self-update: {e}")))?;

    let query = SelectQuery {
        requested_version: args.version.as_deref(),
        target,
        variant: &variant,
        include_prerelease: args.prerelease,
        min_age_secs,
    };
    let selected = select_release(&releases, now_unix_secs(), &query)
        .map_err(|e| Exit(format!("self-update: {e}")))?;
    let tag = &selected.release.tag_name;

    let mut err = io::stderr();
    let colour = style::stderr_styled();
    if args.version.is_none() && min_age_secs > 0 {
        let _ = writeln!(
            err,
            "Selected mantle {tag} (minimum release age: {})",
            format_release_age(min_age_secs)
        );
    } else {
        let _ = writeln!(err, "Selected mantle {tag}");
    }

    if let Some(hb) = &selected.held_back {
        let note = format!(
            "note: {} was published {} ago (held back by minimum release age {}; pass --min-age 0 to install now)",
            hb.tag,
            format_release_age(hb.age_secs),
            format_release_age(min_age_secs),
        );
        if colour {
            let _ = writeln!(err, "{DIM}{note}{RESET}");
        } else {
            let _ = writeln!(err, "{note}");
        }
    }

    let switching_variant = variant != mantle_app::VARIANT;
    let needs_update =
        args.force || args.version.is_some() || switching_variant || is_newer_version(tag, current);

    if !needs_update {
        let _ = writeln!(err, "mantle {current} is already up to date");
        return Ok(());
    }

    if args.check {
        let _ = writeln!(
            err,
            "Update available: mantle {current} -> {tag} ({})",
            human::bytes(selected.asset.size)
        );
        return Ok(());
    }

    if !args.yes {
        if !paths::interactive() {
            return Err(Box::new(Usage(
                "self-update requires a terminal to confirm (pass --yes to update non-interactively)"
                    .to_string(),
            )));
        }
        if !confirm_update(tag, selected.asset.size)
            .map_err(|e| Exit(format!("self-update: {e}")))?
        {
            let _ = writeln!(err, "Update cancelled.");
            return Ok(());
        }
    }

    let target_exe = current_executable_path().map_err(|e| Exit(format!("self-update: {e}")))?;
    perform_install(&client, &selected, &target_exe, true)
        .map_err(|e| Exit(format!("self-update: {e}")))?;

    let _ = writeln!(err, "Updated mantle to {tag}");
    if cfg.auto_update != Some(true) {
        let hint =
            "mantle hint keep mantle updated automatically with mantle config set auto_update true";
        if colour {
            let _ = writeln!(err, "{DIM}{hint}{RESET}");
        } else {
            let _ = writeln!(err, "{hint}");
        }
    }

    // Record the successful check so startup auto-update doesn't re-query immediately.
    save_check_cache(&CheckCache {
        last_checked_unix: now_unix_secs(),
        declined_tag: None,
        declined_unix: 0,
    });
    Ok(())
}

/// Persisted throttle state for `auto_update: true`.
#[derive(Clone, Debug, Default, Deserialize, Serialize)]
struct CheckCache {
    last_checked_unix: u64,
    #[serde(default)]
    declined_tag: Option<String>,
    #[serde(default)]
    declined_unix: u64,
}

fn check_cache_path() -> Option<PathBuf> {
    config::cache_dir().map(|dir| dir.join("self-update-check.json"))
}

fn load_check_cache() -> CheckCache {
    let Some(path) = check_cache_path() else {
        return CheckCache::default();
    };
    let Ok(bytes) = fs::read(path) else {
        return CheckCache::default();
    };
    serde_json::from_slice(&bytes).unwrap_or_default()
}

fn save_check_cache(cache: &CheckCache) {
    let Some(path) = check_cache_path() else {
        return;
    };
    if let Some(parent) = path.parent() {
        let _ = fs::create_dir_all(parent);
    }
    if let Ok(bytes) = serde_json::to_vec(cache) {
        let _ = fs::write(path, bytes);
    }
}

/// Periodic startup auto-update check when `auto_update: true` in `config.yaml`.
///
/// Runs only on interactive terminals, throttled to once every 6 hours, with a
/// short 3-second network timeout so offline hosts never stall. Errors are
/// silently ignored so normal CLI commands keep working.
pub(crate) fn maybe_auto_update() {
    if !paths::interactive() {
        return;
    }
    if std::env::var_os("MANTLE_NO_AUTO_UPDATE").is_some() || std::env::var_os("CI").is_some() {
        return;
    }
    if mantle_app::VERSION == "dev" {
        return;
    }
    let cfg = config::load_config();
    if cfg.auto_update != Some(true) {
        return;
    }

    let now = now_unix_secs();
    let mut cache = load_check_cache();
    if now.saturating_sub(cache.last_checked_unix) < AUTO_UPDATE_CHECK_INTERVAL_SECS {
        return;
    }

    let min_age_secs = match resolve_min_age_secs(None, &cfg) {
        Ok(secs) => secs,
        Err(_) => DEFAULT_MIN_RELEASE_AGE_SECS,
    };
    let target = mantle_app::TARGET;
    let variant = mantle_app::VARIANT;
    let client = ReleaseClient::production(Duration::from_secs(3));
    let Ok(releases) = client.list_releases() else {
        return;
    };

    cache.last_checked_unix = now;
    save_check_cache(&cache);

    let query = SelectQuery {
        requested_version: None,
        target,
        variant,
        include_prerelease: false,
        min_age_secs,
    };
    let Ok(selected) = select_release(&releases, now, &query) else {
        return;
    };
    let tag = &selected.release.tag_name;
    if !is_newer_version(tag, mantle_app::VERSION) {
        return;
    }
    if cache.declined_tag.as_deref() == Some(tag.as_str())
        && now.saturating_sub(cache.declined_unix) < AUTO_UPDATE_CHECK_INTERVAL_SECS
    {
        return;
    }

    let mut err = io::stderr();
    if min_age_secs > 0 {
        let _ = writeln!(
            err,
            "Selected mantle {tag} (minimum release age: {})",
            format_release_age(min_age_secs)
        );
    } else {
        let _ = writeln!(err, "Selected mantle {tag}");
    }

    match confirm_update(tag, selected.asset.size) {
        Ok(true) => {
            if let Ok(target_exe) = current_executable_path() {
                match perform_install(&client, &selected, &target_exe, true) {
                    Ok(()) => {
                        let _ = writeln!(err, "Updated mantle to {tag}");
                    }
                    Err(msg) => {
                        style::warning(&format!("auto-update failed: {msg}"));
                    }
                }
            }
        }
        Ok(false) => {
            cache.declined_tag = Some(tag.clone());
            cache.declined_unix = now;
            save_check_cache(&cache);
        }
        Err(_) => {}
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use flate2::Compression;
    use flate2::write::GzEncoder;
    use std::net::TcpListener;
    use std::thread;

    fn sample_release(tag: &str, published_at: &str, assets: Vec<ReleaseAsset>) -> Release {
        Release {
            tag_name: tag.to_string(),
            draft: false,
            prerelease: tag.contains('-'),
            published_at: Some(published_at.to_string()),
            assets,
        }
    }

    fn sample_asset(name: &str, url: &str, size: u64, digest: Option<&str>) -> ReleaseAsset {
        ReleaseAsset {
            name: name.to_string(),
            browser_download_url: url.to_string(),
            size,
            digest: digest.map(str::to_string),
        }
    }

    #[test]
    fn expected_asset_name_appends_variant_suffix() {
        let (stem, asset) = expected_asset_name("v1270", "x86_64-unknown-linux-gnu", "cpu");
        assert_eq!(stem, "mantle-v1270-x86_64-unknown-linux-gnu");
        assert_eq!(asset, "mantle-v1270-x86_64-unknown-linux-gnu.tar.gz");

        let (stem, asset) = expected_asset_name("v1270", "x86_64-unknown-linux-gnu", "cuda");
        assert_eq!(stem, "mantle-v1270-x86_64-unknown-linux-gnu-cuda");
        assert_eq!(asset, "mantle-v1270-x86_64-unknown-linux-gnu-cuda.tar.gz");

        let (stem, asset) = expected_asset_name("v1270", "x86_64-unknown-linux-gnu", "vulkan");
        assert_eq!(stem, "mantle-v1270-x86_64-unknown-linux-gnu-vulkan");
        assert_eq!(asset, "mantle-v1270-x86_64-unknown-linux-gnu-vulkan.tar.gz");

        let (stem, asset) = expected_asset_name("v1270", "x86_64-pc-windows-msvc", "vulkan");
        assert_eq!(stem, "mantle-v1270-x86_64-pc-windows-msvc-vulkan");
        assert_eq!(asset, "mantle-v1270-x86_64-pc-windows-msvc-vulkan.zip");

        let (stem, asset) = expected_asset_name("v1270", "aarch64-apple-darwin", "cpu");
        assert_eq!(stem, "mantle-v1270-aarch64-apple-darwin");
        assert_eq!(asset, "mantle-v1270-aarch64-apple-darwin.tar.gz");

        let (stem, asset) = expected_asset_name("v1270", "aarch64-unknown-linux-gnu", "cpu");
        assert_eq!(stem, "mantle-v1270-aarch64-unknown-linux-gnu");
        assert_eq!(asset, "mantle-v1270-aarch64-unknown-linux-gnu.tar.gz");
    }

    #[test]
    fn resolve_variant_accepts_vulkan_on_linux_and_windows() {
        assert_eq!(
            resolve_variant(Some("vulkan"), "x86_64-unknown-linux-gnu").unwrap(),
            "vulkan"
        );
        assert_eq!(
            resolve_variant(Some("vulkan"), "x86_64-pc-windows-msvc").unwrap(),
            "vulkan"
        );
        assert_eq!(
            resolve_variant(Some("CPU"), "aarch64-unknown-linux-gnu").unwrap(),
            "cpu"
        );
        assert_eq!(
            resolve_variant(Some("cpu"), "aarch64-apple-darwin").unwrap(),
            "cpu"
        );
        let err = resolve_variant(Some("vulkan"), "aarch64-apple-darwin").unwrap_err();
        assert!(err.contains("Linux and Windows"), "{err}");
        let err = resolve_variant(Some("cuda"), "aarch64-apple-darwin").unwrap_err();
        assert!(err.contains("Linux"), "{err}");
        let err = resolve_variant(Some("metal"), "aarch64-apple-darwin").unwrap_err();
        assert!(err.contains("unknown variant"), "{err}");
    }

    #[test]
    fn vn_version_parsing_and_ordering() {
        assert!(is_newer_version("v1270", "v1249"));
        assert!(is_newer_version("v1000", "v999"));
        assert!(!is_newer_version("v1270", "v1270"));
        assert!(!is_newer_version("v1249", "v1270"));
        assert!(is_newer_version("v1270", "v1270-rc1"));
        assert!(!is_newer_version("v1270-rc1", "v1270"));
        assert!(is_newer_version("v1270", "dev"));
        assert!(VnVersion::parse("v0123").is_none());
        assert!(VnVersion::parse("1.2.3").is_none());
    }

    #[test]
    fn release_age_parsing_and_formatting() {
        assert_eq!(parse_release_age_secs("0").unwrap(), 0);
        assert_eq!(parse_release_age_secs("0h").unwrap(), 0);
        assert_eq!(parse_release_age_secs("30m").unwrap(), 1800);
        assert_eq!(parse_release_age_secs("24h").unwrap(), 86_400);
        assert_eq!(parse_release_age_secs("2d").unwrap(), 172_800);
        assert_eq!(parse_release_age_secs("1w").unwrap(), 604_800);
        assert_eq!(parse_release_age_secs("1d12h").unwrap(), 129_600);
        assert!(parse_release_age_secs("").is_err());
        assert!(parse_release_age_secs("24").is_err());
        assert!(parse_release_age_secs("-1h").is_err());
        assert!(parse_release_age_secs("5x").is_err());

        assert_eq!(format_release_age(0), "0s");
        assert_eq!(format_release_age(86_400), "24h");
        assert_eq!(format_release_age(172_800), "2d");
        assert_eq!(format_release_age(7 * 3600), "7h");
        assert_eq!(format_release_age(30 * 60), "30m");
    }

    #[test]
    fn rfc3339_utc_parser_handles_leap_years_and_bounds() {
        assert_eq!(parse_rfc3339_utc("1970-01-01T00:00:00Z"), Some(0));
        assert_eq!(
            parse_rfc3339_utc("2026-12-31T15:33:24Z"),
            Some(1_798_731_204)
        );
        assert_eq!(
            parse_rfc3339_utc("2024-02-29T12:00:00.123Z"),
            parse_rfc3339_utc("2024-02-29T12:00:00+00:00")
        );
        assert_eq!(parse_rfc3339_utc("2025-02-29T12:00:00Z"), None);
        assert_eq!(parse_rfc3339_utc("2026-13-01T00:00:00Z"), None);
    }

    #[test]
    fn select_release_respects_min_age_and_reports_held_back_release() {
        let now = parse_rfc3339_utc("2027-01-01T10:00:00Z").unwrap();
        let target = "x86_64-unknown-linux-gnu";
        let releases = vec![
            sample_release(
                "v1270",
                "2027-01-01T03:00:00Z", // 7h old -> held back under 24h
                vec![sample_asset(
                    "mantle-v1270-x86_64-unknown-linux-gnu.tar.gz",
                    "https://example.invalid/v1270.tar.gz",
                    100,
                    None,
                )],
            ),
            sample_release(
                "v1249",
                "2026-12-30T10:00:00Z", // 48h old -> eligible
                vec![sample_asset(
                    "mantle-v1249-x86_64-unknown-linux-gnu.tar.gz",
                    "https://example.invalid/v1249.tar.gz",
                    100,
                    None,
                )],
            ),
        ];

        let sel = select_release(
            &releases,
            now,
            &SelectQuery {
                requested_version: None,
                target,
                variant: "cpu",
                include_prerelease: false,
                min_age_secs: DEFAULT_MIN_RELEASE_AGE_SECS,
            },
        )
        .expect("select v1249");
        assert_eq!(sel.release.tag_name, "v1249");
        let hb = sel.held_back.expect("held back v1270");
        assert_eq!(hb.tag, "v1270");
        assert_eq!(hb.age_secs, 7 * 3600);

        let immediate = select_release(
            &releases,
            now,
            &SelectQuery {
                requested_version: None,
                target,
                variant: "cpu",
                include_prerelease: false,
                min_age_secs: 0,
            },
        )
        .expect("select v1270 with min_age 0");
        assert_eq!(immediate.release.tag_name, "v1270");
        assert!(immediate.held_back.is_none());
    }

    #[test]
    fn select_release_errors_clearly_when_only_release_is_too_new() {
        let now = parse_rfc3339_utc("2027-01-01T10:00:00Z").unwrap();
        let releases = vec![sample_release(
            "v1270",
            "2027-01-01T08:00:00Z",
            vec![sample_asset(
                "mantle-v1270-x86_64-unknown-linux-gnu.tar.gz",
                "https://example.invalid/v1270.tar.gz",
                100,
                None,
            )],
        )];

        let err = select_release(
            &releases,
            now,
            &SelectQuery {
                requested_version: None,
                target: "x86_64-unknown-linux-gnu",
                variant: "cpu",
                include_prerelease: false,
                min_age_secs: DEFAULT_MIN_RELEASE_AGE_SECS,
            },
        )
        .expect_err("too new");
        assert!(
            err.contains("v1270") && err.contains("--min-age 0"),
            "{err}"
        );
    }

    #[test]
    fn parse_sha256sums_handles_standard_and_binary_star_lines() {
        let hash_a = "a".repeat(64);
        let hash_b = "b".repeat(64);
        let manifest = format!(
            "{hash_a}  mantle-v1270-x86_64-unknown-linux-gnu.tar.gz\n\
             {hash_b} *mantle-v1270-x86_64-pc-windows-msvc.zip\n"
        );
        assert_eq!(
            parse_sha256sums(&manifest, "mantle-v1270-x86_64-unknown-linux-gnu.tar.gz"),
            Some(hash_a)
        );
        assert_eq!(
            parse_sha256sums(&manifest, "mantle-v1270-x86_64-pc-windows-msvc.zip"),
            Some(hash_b)
        );
        assert_eq!(parse_sha256sums(&manifest, "missing.tar.gz"), None);
    }

    #[test]
    fn zip_extraction_supports_windows_archive_and_rejects_traversal() {
        let dir = std::env::temp_dir().join(format!("mantle-zip-test-{}", std::process::id()));
        let _ = fs::remove_dir_all(&dir);
        fs::create_dir_all(&dir).unwrap();

        let stem = "mantle-v1270-x86_64-pc-windows-msvc";
        let zip_path = dir.join(format!("{stem}.zip"));
        {
            let f = File::create(&zip_path).unwrap();
            let mut zw = zip::ZipWriter::new(f);
            let opts = zip::write::SimpleFileOptions::default();
            zw.start_file(format!("{stem}/mantle.exe"), opts).unwrap();
            zw.write_all(b"fake-exe").unwrap();
            zw.start_file(format!("{stem}/README.md"), opts).unwrap();
            zw.write_all(b"readme").unwrap();
            zw.finish().unwrap();
        }
        let stage = dir.join("out");
        fs::create_dir_all(&stage).unwrap();
        let payload = extract_release_archive(
            &zip_path,
            &format!("{stem}.zip"),
            stem,
            "mantle.exe",
            &stage,
        )
        .expect("extract zip");
        assert_eq!(fs::read(&payload.binary).unwrap(), b"fake-exe");
        assert!(payload.lib_dir.is_none());
        assert!(!stage.join("README.md").exists());

        // Path traversal must be rejected.
        let bad_zip = dir.join("bad.zip");
        {
            let f = File::create(&bad_zip).unwrap();
            let mut zw = zip::ZipWriter::new(f);
            let opts = zip::write::SimpleFileOptions::default();
            zw.start_file("../escape.exe", opts).unwrap();
            zw.write_all(b"nope").unwrap();
            zw.finish().unwrap();
        }
        let bad_stage = dir.join("bad-out");
        fs::create_dir_all(&bad_stage).unwrap();
        let err = extract_release_archive(&bad_zip, "bad.zip", stem, "mantle.exe", &bad_stage)
            .expect_err("reject traversal");
        assert!(err.contains("unsafe"), "{err}");

        let _ = fs::remove_dir_all(&dir);
    }

    #[cfg(unix)]
    #[test]
    fn end_to_end_local_http_update_verifies_sha256_extracts_cuda_lib_and_swaps() {
        let dir = std::env::temp_dir().join(format!("mantle-e2e-update-{}", std::process::id()));
        let _ = fs::remove_dir_all(&dir);
        let install_dir = dir.join("bin");
        fs::create_dir_all(&install_dir).unwrap();

        // Seed an existing binary and old lib/ directory.
        let target_exe = install_dir.join("mantle");
        fs::write(&target_exe, b"#!/bin/sh\necho 'mantle v1249'\n").unwrap();
        set_executable(&target_exe).unwrap();
        fs::create_dir_all(install_dir.join("lib")).unwrap();
        fs::write(install_dir.join("lib/libcudart.so.12"), b"old-lib").unwrap();

        // Build a real .tar.gz matching `scripts/package_release.py` layout.
        let tag = "v1270";
        let target = "x86_64-unknown-linux-gnu";
        let (stem, asset_name) = expected_asset_name(tag, target, "cuda");
        let tar_bytes = {
            let mut buf = Vec::new();
            {
                let enc = GzEncoder::new(&mut buf, Compression::default());
                let mut builder = tar::Builder::new(enc);

                let new_bin = b"#!/bin/sh\necho 'mantle v1270'\n";
                let mut hdr = tar::Header::new_gnu();
                hdr.set_size(new_bin.len() as u64);
                hdr.set_mode(0o755);
                hdr.set_cksum();
                builder
                    .append_data(&mut hdr, format!("{stem}/mantle"), &new_bin[..])
                    .unwrap();

                let new_lib = b"new-cuda-lib";
                let mut lhdr = tar::Header::new_gnu();
                lhdr.set_size(new_lib.len() as u64);
                lhdr.set_mode(0o755);
                lhdr.set_cksum();
                builder
                    .append_data(
                        &mut lhdr,
                        format!("{stem}/lib/libcudart.so.12"),
                        &new_lib[..],
                    )
                    .unwrap();

                builder.into_inner().unwrap().finish().unwrap();
            }
            buf
        };
        let sha_hex = encode_hex_lower(&Sha256::digest(&tar_bytes));
        let sums_body = format!("{sha_hex}  {asset_name}\n");

        // Serve releases JSON, SHA256SUMS, and the tarball on a real loopback socket.
        let listener = TcpListener::bind("127.0.0.1:0").unwrap();
        let addr = listener.local_addr().unwrap();
        let base = format!("http://{addr}");

        let releases_json = serde_json::to_string(&vec![sample_release(
            tag,
            "2026-12-30T00:00:00Z",
            vec![
                sample_asset(
                    &asset_name,
                    &format!("{base}/download/{asset_name}"),
                    tar_bytes.len() as u64,
                    None,
                ),
                sample_asset(
                    "SHA256SUMS",
                    &format!("{base}/download/SHA256SUMS"),
                    sums_body.len() as u64,
                    None,
                ),
            ],
        )])
        .unwrap();

        let asset_path = format!("/download/{asset_name}");
        let server = thread::spawn(move || {
            for _ in 0..3 {
                let (mut stream, _) = listener.accept().unwrap();
                let mut req_buf = [0u8; 4096];
                let n = stream.read(&mut req_buf).unwrap();
                let req = String::from_utf8_lossy(&req_buf[..n]);
                let path = req
                    .lines()
                    .next()
                    .and_then(|l| l.split_whitespace().nth(1))
                    .unwrap_or("/");
                let (content_type, body): (&str, Vec<u8>) = if path.starts_with("/releases") {
                    ("application/json", releases_json.as_bytes().to_vec())
                } else if path == "/download/SHA256SUMS" {
                    ("text/plain", sums_body.as_bytes().to_vec())
                } else if path == asset_path {
                    ("application/octet-stream", tar_bytes.clone())
                } else {
                    ("text/plain", b"not found".to_vec())
                };
                let status = if body == b"not found" {
                    "404 Not Found"
                } else {
                    "200 OK"
                };
                let header = format!(
                    "HTTP/1.1 {status}\r\nContent-Type: {content_type}\r\nContent-Length: {}\r\nConnection: close\r\n\r\n",
                    body.len()
                );
                stream.write_all(header.as_bytes()).unwrap();
                stream.write_all(&body).unwrap();
            }
        });

        let client = ReleaseClient::for_test(base);
        let releases = client.list_releases().expect("list releases");
        let now = parse_rfc3339_utc("2027-01-01T10:00:00Z").unwrap();
        let selected = select_release(
            &releases,
            now,
            &SelectQuery {
                requested_version: None,
                target,
                variant: "cuda",
                include_prerelease: false,
                min_age_secs: DEFAULT_MIN_RELEASE_AGE_SECS,
            },
        )
        .expect("select release");

        perform_install(&client, &selected, &target_exe, false).expect("perform install");
        server.join().unwrap();

        // Confirm both binary and CUDA lib/ were replaced cleanly.
        let out = Command::new(&target_exe).arg("--version").output().unwrap();
        assert_eq!(String::from_utf8_lossy(&out.stdout).trim(), "mantle v1270");
        assert_eq!(
            fs::read(install_dir.join("lib/libcudart.so.12")).unwrap(),
            b"new-cuda-lib"
        );
        // No staging directories left behind.
        let leftover: Vec<_> = fs::read_dir(&install_dir)
            .unwrap()
            .map(|e| e.unwrap().file_name().to_string_lossy().into_owned())
            .collect();
        assert_eq!(leftover.len(), 2, "unexpected leftovers: {leftover:?}");

        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn checksum_mismatch_aborts_before_touching_installed_binary() {
        let dir = std::env::temp_dir().join(format!("mantle-bad-sha-{}", std::process::id()));
        let _ = fs::remove_dir_all(&dir);
        let install_dir = dir.join("bin");
        fs::create_dir_all(&install_dir).unwrap();
        let target_exe = install_dir.join("mantle");
        fs::write(&target_exe, b"original-binary").unwrap();

        let listener = TcpListener::bind("127.0.0.1:0").unwrap();
        let addr = listener.local_addr().unwrap();
        let base = format!("http://{addr}");
        let asset_name = "mantle-v1270-x86_64-unknown-linux-gnu.tar.gz";
        let wrong_sha = "0".repeat(64);
        let sums_body = format!("{wrong_sha}  {asset_name}\n");

        let server = thread::spawn(move || {
            for _ in 0..2 {
                let (mut stream, _) = listener.accept().unwrap();
                let mut req_buf = [0u8; 4096];
                let n = stream.read(&mut req_buf).unwrap();
                let req = String::from_utf8_lossy(&req_buf[..n]);
                let path = req
                    .lines()
                    .next()
                    .and_then(|l| l.split_whitespace().nth(1))
                    .unwrap_or("/");
                let body = if path == "/sums" {
                    sums_body.as_bytes().to_vec()
                } else {
                    b"corrupted-payload".to_vec()
                };
                let header = format!(
                    "HTTP/1.1 200 OK\r\nContent-Length: {}\r\nConnection: close\r\n\r\n",
                    body.len()
                );
                stream.write_all(header.as_bytes()).unwrap();
                stream.write_all(&body).unwrap();
            }
        });

        let selected = SelectedRelease {
            release: sample_release("v1270", "2026-12-30T00:00:00Z", vec![]),
            asset: sample_asset(asset_name, &format!("{base}/archive"), 17, None),
            asset_stem: "mantle-v1270-x86_64-unknown-linux-gnu".to_string(),
            checksums_asset: Some(sample_asset(
                "SHA256SUMS",
                &format!("{base}/sums"),
                100,
                None,
            )),
            held_back: None,
        };
        let client = ReleaseClient::for_test(base);
        let err = perform_install(&client, &selected, &target_exe, false)
            .expect_err("must reject mismatched sha256");
        server.join().unwrap();

        assert!(err.contains("SHA-256 mismatch"), "{err}");
        assert_eq!(fs::read(&target_exe).unwrap(), b"original-binary");

        let _ = fs::remove_dir_all(&dir);
    }
}
