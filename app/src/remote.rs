//! Remote worker server and cluster-coordinator helpers for the `mantle` CLI.
//!
//! Wires the engine's remote worker, client, planner, protocol and tensor
//! sharing modules behind CLI-friendly argument structs.

use std::collections::BTreeSet;
use std::path::{Path, PathBuf};
use std::time::Duration;

use mantle_engine::generate::Model as _;
use mantle_engine::kv::KvDtype;
use mantle_engine::loader::{LoadOptions, load_model};
use mantle_engine::remote::client;
use mantle_engine::remote::planner::ClusterNode;
use mantle_engine::remote::protocol::{LoadAck, LoadModelReq, NodeInfo};
use mantle_engine::remote::tensor_share::{TensorEntry, TensorShareRegistry};
use mantle_engine::remote::worker::{WorkerBackend, WorkerServer};
use mantle_engine::runner::Runner;
use mcf::{SectionType, TensorIndex};

/// Default TCP port used by remote workers when an address omits one.
const DEFAULT_REMOTE_PORT: u16 = 9140;
/// Timeout for one cluster probe connection and hello exchange.
const PROBE_TIMEOUT: Duration = Duration::from_secs(2);

/// Arguments for `mantle worker`.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct WorkerCliArgs {
    pub bind: String,
    pub models_path: Option<PathBuf>,
    pub tensor_share: bool,
}

impl Default for WorkerCliArgs {
    fn default() -> Self {
        Self {
            bind: format!("0.0.0.0:{DEFAULT_REMOTE_PORT}"),
            models_path: None,
            tensor_share: false,
        }
    }
}

/// Loaded model backend inside [`LocalWorkerBackend`].
enum WorkerModel {
    Cpu(Runner),
    #[cfg(feature = "cuda")]
    Cuda(Box<mantle_cuda::DeviceModel>),
}

impl WorkerModel {
    fn forward_token(&mut self, token_id: i32) -> Result<Vec<f32>, String> {
        match self {
            Self::Cpu(runner) => runner.forward_token(token_id),
            #[cfg(feature = "cuda")]
            Self::Cuda(device) => {
                mantle_engine::generate::Model::forward_token(device.as_mut(), token_id)
            }
        }
    }

    fn reset(&mut self) {
        match self {
            Self::Cpu(runner) => runner.reset(),
            #[cfg(feature = "cuda")]
            Self::Cuda(device) => {
                let _ = mantle_cuda::DeviceModel::reset(device);
            }
        }
    }

    fn rewind(&mut self, pos: usize) -> bool {
        match self {
            Self::Cpu(runner) => runner.rewind(pos),
            #[cfg(feature = "cuda")]
            Self::Cuda(device) => mantle_engine::generate::Model::rewind(device.as_mut(), pos),
        }
    }
}

/// Local worker backend that loads and runs an MCF model on CUDA when
/// available (e.g. Carina's RTX 3060), falling back to the CPU runner.
pub struct LocalWorkerBackend {
    pub models_dir: Option<PathBuf>,
    model: Option<WorkerModel>,
}

impl LocalWorkerBackend {
    pub fn new(models_dir: Option<PathBuf>) -> Self {
        Self {
            models_dir,
            model: None,
        }
    }

    fn resolve_model_path(&self, model_id: &str) -> PathBuf {
        let requested = PathBuf::from(model_id);
        if let Some(dir) = &self.models_dir {
            let candidate = dir.join(&requested);
            if candidate.is_file() {
                return candidate;
            }
            if candidate.extension().is_none() {
                let with_ext = candidate.with_extension("mcf");
                if with_ext.is_file() {
                    return with_ext;
                }
            }
        }
        if requested.is_file() {
            return requested;
        }
        if requested.extension().is_none() {
            let with_ext = requested.with_extension("mcf");
            if with_ext.is_file() {
                return with_ext;
            }
        }
        match &self.models_dir {
            Some(dir) => dir.join(requested),
            None => requested,
        }
    }
}

impl WorkerBackend for LocalWorkerBackend {
    fn node_info(&self) -> NodeInfo {
        local_node_info()
    }

    fn load_model(&mut self, req: &LoadModelReq) -> Result<LoadAck, String> {
        let path = self.resolve_model_path(&req.model_id);
        if !path.is_file() {
            return Err(format!("model not found: {}", path.display()));
        }
        let max_context_req = if req.max_context == 0 {
            usize::MAX
        } else {
            usize::try_from(req.max_context).unwrap_or(usize::MAX)
        };
        #[cfg(feature = "cuda")]
        if let Ok(cuda) = mantle_cuda::Cuda::new() {
            let kv_type = parse_device_kv_type(&req.cache_type)?;
            let opts = mantle_cuda::DeviceOptions {
                max_context: max_context_req,
                kv_type,
                fit_context: Some(crate::fit::MIN_FITTED_CONTEXT),
                moe_placement: Some(mantle_cuda::MoePlacement::Auto),
                ..mantle_cuda::DeviceOptions::default()
            };
            match mantle_cuda::DeviceModel::load(cuda, &path, &opts) {
                Ok(device) => {
                    let ack = LoadAck {
                        vocab_size: u32::try_from(device.vocab_size()).unwrap_or(u32::MAX),
                        max_context: u32::try_from(device.max_context()).unwrap_or(u32::MAX),
                        hidden_size: u32::try_from(device.hidden_size()).unwrap_or(u32::MAX),
                        num_layers: u32::try_from(device.layer_count()).unwrap_or(u32::MAX),
                    };
                    self.model = Some(WorkerModel::Cuda(Box::new(device)));
                    return Ok(ack);
                }
                Err(err) => {
                    eprintln!(
                        "mantle worker: CUDA load failed ({err}), falling back to CPU for {}",
                        path.display()
                    );
                }
            }
        }
        let cache_type = parse_cache_type(&req.cache_type)?;
        let options = LoadOptions {
            cache_type,
            ..LoadOptions::default()
        };
        let instance = load_model(&path, max_context_req, &options)
            .map_err(|err| format!("load {}: {err}", path.display()))?;
        let max_context = instance.max_context;
        let vocab_size = u32::try_from(instance.config.vocab_size).unwrap_or(u32::MAX);
        let hidden_size = u32::try_from(instance.config.embedding_length).unwrap_or(u32::MAX);
        let num_layers = u32::try_from(instance.config.block_count).unwrap_or(u32::MAX);
        let runner = Runner::load(instance)
            .map_err(|err| format!("initialise runner {}: {err}", path.display()))?;
        self.model = Some(WorkerModel::Cpu(runner));
        Ok(LoadAck {
            vocab_size,
            max_context: u32::try_from(max_context).unwrap_or(u32::MAX),
            hidden_size,
            num_layers,
        })
    }

    fn forward_token(&mut self, token_id: i32) -> Result<Vec<f32>, String> {
        let model = self
            .model
            .as_mut()
            .ok_or_else(|| "no model loaded on this worker".to_string())?;
        model.forward_token(token_id)
    }

    fn reset(&mut self) -> Result<(), String> {
        let model = self
            .model
            .as_mut()
            .ok_or_else(|| "no model loaded on this worker".to_string())?;
        model.reset();
        Ok(())
    }

    fn rewind(&mut self, pos: usize) -> Result<bool, String> {
        let model = self
            .model
            .as_mut()
            .ok_or_else(|| "no model loaded on this worker".to_string())?;
        Ok(model.rewind(pos))
    }
}

#[cfg(feature = "cuda")]
fn parse_device_kv_type(raw: &str) -> Result<mantle_cuda::DeviceKvType, String> {
    match raw.trim().to_ascii_lowercase().as_str() {
        "" | "auto" | "q8" => Ok(mantle_cuda::DeviceKvType::Q8),
        "f16" | "fp16" | "f32" | "fp32" => Ok(mantle_cuda::DeviceKvType::F16),
        "fp4" => Ok(mantle_cuda::DeviceKvType::Fp4),
        other => Err(format!("unsupported CUDA cache type {other:?}")),
    }
}

fn parse_cache_type(raw: &str) -> Result<KvDtype, String> {
    match raw.trim().to_ascii_lowercase().as_str() {
        "" | "auto" | "q8" => Ok(KvDtype::Q8),
        "f32" | "fp32" => Ok(KvDtype::F32),
        "f16" | "fp16" => Ok(KvDtype::F16),
        other => Err(format!("unsupported cache type {other:?}")),
    }
}

/// Host facts reported during the worker handshake.
pub fn local_node_info() -> NodeInfo {
    let hostname = local_hostname();
    let ram_free_bytes = std::fs::read_to_string("/proc/meminfo")
        .map(|text| parse_mem_available_bytes(&text))
        .unwrap_or(0);
    #[cfg(feature = "cuda")]
    if let Some((gpu_name, vram_total_bytes, vram_free_bytes)) = query_cuda_info() {
        return NodeInfo {
            hostname,
            gpu_name,
            vram_total_bytes,
            vram_free_bytes,
            ram_free_bytes,
            has_cuda: true,
        };
    }
    NodeInfo {
        hostname,
        gpu_name: "CPU".to_string(),
        vram_total_bytes: 0,
        vram_free_bytes: 0,
        ram_free_bytes,
        has_cuda: false,
    }
}

fn local_hostname() -> String {
    if let Ok(name) = std::env::var("HOSTNAME") {
        let trimmed = name.trim();
        if !trimmed.is_empty() {
            return trimmed.to_string();
        }
    }
    if let Ok(contents) = std::fs::read_to_string("/etc/hostname")
        && let Some(line) = contents.lines().map(str::trim).find(|l| !l.is_empty())
    {
        return line.to_string();
    }
    "unknown".to_string()
}

fn parse_meminfo_kb(text: &str, key: &str) -> Option<u64> {
    for line in text.lines() {
        let Some((name, rest)) = line.split_once(':') else {
            continue;
        };
        if name.trim() != key {
            continue;
        }
        let Some(token) = rest.split_whitespace().next() else {
            continue;
        };
        if let Ok(value) = token.parse::<u64>() {
            return Some(value);
        }
    }
    None
}

fn parse_mem_available_bytes(text: &str) -> u64 {
    parse_meminfo_kb(text, "MemAvailable")
        .or_else(|| parse_meminfo_kb(text, "MemFree"))
        .unwrap_or(0)
        .saturating_mul(1024)
}

#[cfg(feature = "cuda")]
fn query_cuda_info() -> Option<(String, u64, u64)> {
    let cuda = mantle_cuda::Cuda::new().ok()?;
    let (free, total) = cuda.mem_info().ok()?;
    Some((cuda_device_name(), total as u64, free as u64))
}

#[cfg(feature = "cuda")]
fn cuda_device_name() -> String {
    static NAME: std::sync::OnceLock<String> = std::sync::OnceLock::new();
    NAME.get_or_init(|| {
        if let Ok(output) = std::process::Command::new("nvidia-smi")
            .args(["--query-gpu=name", "--format=csv,noheader"])
            .output()
            && output.status.success()
        {
            let text = String::from_utf8_lossy(&output.stdout);
            if let Some(line) = text.lines().map(str::trim).find(|l| !l.is_empty()) {
                return line.to_string();
            }
        }
        "CUDA GPU".to_string()
    })
    .clone()
}

/// Splits comma-separated remote addresses and appends the default port when
/// one is omitted, so `carina` becomes `carina:9140` and IPv6 hosts are
/// bracketed.
pub fn parse_remote_addrs(raw: &[String]) -> Vec<String> {
    let mut out = Vec::new();
    for item in raw {
        for part in item.split(',') {
            let part = part.trim();
            if part.is_empty() {
                continue;
            }
            let normalized = normalize_remote_addr(part);
            if !normalized.is_empty() {
                out.push(normalized);
            }
        }
    }
    out
}

fn normalize_remote_addr(raw: &str) -> String {
    let addr = raw.trim();
    if addr.is_empty() {
        return String::new();
    }
    if addr.starts_with('[') {
        if let Some(close) = addr.find(']') {
            let suffix = &addr[close + 1..];
            if suffix.is_empty() || suffix == ":" {
                return format!("{}:{}", &addr[..=close], DEFAULT_REMOTE_PORT);
            }
            return addr.to_string();
        }
        return format!("[{addr}]:{DEFAULT_REMOTE_PORT}");
    }
    let colons = addr.matches(':').count();
    if colons > 1 {
        return format!("[{addr}]:{DEFAULT_REMOTE_PORT}");
    }
    if colons == 1 {
        let (host, port) = addr.split_once(':').unwrap();
        if port.is_empty() {
            let host = if host.is_empty() { "localhost" } else { host };
            return format!("{host}:{DEFAULT_REMOTE_PORT}");
        }
        if port.chars().all(|c| c.is_ascii_digit()) && port.parse::<u16>().is_ok() {
            return format!("{host}:{port}");
        }
        return addr.to_string();
    }
    format!("{addr}:{DEFAULT_REMOTE_PORT}")
}

/// Probes each remote worker, logs reachable capacity, and returns the local
/// node followed by every reachable remote node.
pub fn probe_cluster(addrs: &[String]) -> Vec<ClusterNode> {
    let mut nodes = vec![ClusterNode {
        addr: "local".to_string(),
        info: local_node_info(),
    }];
    for addr in addrs {
        match client::probe_node(addr, PROBE_TIMEOUT) {
            Ok(info) => {
                if info.has_cuda {
                    eprintln!(
                        "cluster {addr}: {} ({} free / {} total VRAM, {} RAM free)",
                        info.gpu_name,
                        format_gib(info.vram_free_bytes),
                        format_gib(info.vram_total_bytes),
                        format_gib(info.ram_free_bytes)
                    );
                } else {
                    eprintln!(
                        "cluster {addr}: {} (no CUDA GPU, {} RAM free)",
                        info.hostname,
                        format_gib(info.ram_free_bytes)
                    );
                }
                nodes.push(ClusterNode {
                    addr: addr.clone(),
                    info,
                });
            }
            Err(err) => {
                eprintln!("cluster {addr}: unreachable ({err})");
            }
        }
    }
    nodes
}

fn format_gib(bytes: u64) -> String {
    format!("{:.1} GiB", bytes as f64 / (1024.0 * 1024.0 * 1024.0))
}

/// Runs the remote TCP worker server until interrupted.
pub fn run_worker(args: WorkerCliArgs) -> Result<(), Box<dyn std::error::Error>> {
    let info = local_node_info();
    let mut tensors = TensorShareRegistry::new();
    let mut indexed_tensors = 0usize;
    if args.tensor_share {
        match &args.models_path {
            Some(dir) => {
                indexed_tensors = index_mcf_models(dir, &mut tensors);
            }
            None => {
                eprintln!(
                    "mantle worker: --tensor-share is enabled but no models directory was given; sharing no tensors"
                );
            }
        }
    }
    println!("mantle remote worker listening on {}", args.bind);
    if info.has_cuda {
        println!(
            "  node {}: {} ({} free / {} total VRAM, {} RAM free)",
            info.hostname,
            info.gpu_name,
            format_gib(info.vram_free_bytes),
            format_gib(info.vram_total_bytes),
            format_gib(info.ram_free_bytes)
        );
    } else {
        println!(
            "  node {}: {} (no CUDA GPU, {} RAM free)",
            info.hostname,
            info.gpu_name,
            format_gib(info.ram_free_bytes)
        );
    }
    if args.tensor_share {
        println!("  tensor sharing: {indexed_tensors} tensor ranges indexed");
    }
    let backend = LocalWorkerBackend::new(args.models_path.clone());
    let mut server = WorkerServer::new(backend, tensors);
    server.listen_and_serve(&args.bind)?;
    Ok(())
}

fn index_mcf_models(dir: &Path, registry: &mut TensorShareRegistry) -> usize {
    let mut files = Vec::new();
    collect_mcf_files(dir, &mut files);
    files.sort();
    let mut count = 0usize;
    for path in files {
        match index_mcf_file(&path, registry) {
            Ok(n) => count += n,
            Err(err) => eprintln!(
                "mantle worker: skipping tensor sharing for {}: {err}",
                path.display()
            ),
        }
    }
    count
}

fn collect_mcf_files(dir: &Path, out: &mut Vec<PathBuf>) {
    let Ok(entries) = std::fs::read_dir(dir) else {
        return;
    };
    let mut paths: Vec<PathBuf> = entries
        .filter_map(|entry| entry.ok().map(|entry| entry.path()))
        .collect();
    paths.sort();
    for path in paths {
        let Ok(meta) = std::fs::symlink_metadata(&path) else {
            continue;
        };
        if meta.is_dir() {
            collect_mcf_files(&path, out);
        } else if meta.is_file()
            && path
                .extension()
                .and_then(|ext| ext.to_str())
                .is_some_and(|ext| ext.eq_ignore_ascii_case("mcf"))
        {
            out.push(path);
        }
    }
}

fn index_mcf_file(path: &Path, registry: &mut TensorShareRegistry) -> Result<usize, String> {
    let file = mcf::File::open(path).map_err(|err| err.to_string())?;
    let Some(index_bytes) = file
        .read_metadata_section(SectionType::TENSOR_INDEX)
        .map_err(|err| err.to_string())?
    else {
        return Ok(0);
    };
    let Some(data_section) = file.section(SectionType::TENSOR_DATA) else {
        return Ok(0);
    };
    let index = TensorIndex::parse(&index_bytes).map_err(|err| err.to_string())?;
    let model_ids = model_ids_for_path(path);
    let mut count = 0usize;
    for i in 0..index.count() {
        let name = index.name(i).map_err(|err| err.to_string())?;
        let entry = index.entry(i).map_err(|err| err.to_string())?;
        if entry.shard_index != 0 {
            continue;
        }
        let file_offset = data_section
            .offset
            .checked_add(entry.data_off)
            .ok_or_else(|| format!("tensor {name} offset overflow"))?;
        for model_id in &model_ids {
            registry.register(
                model_id.clone(),
                name.to_string(),
                TensorEntry {
                    file_path: path.to_path_buf(),
                    file_offset,
                    byte_len: entry.data_size,
                },
            );
        }
        count += 1;
    }
    Ok(count)
}

fn model_ids_for_path(path: &Path) -> Vec<String> {
    let mut ids = BTreeSet::new();
    if let Some(stem) = path.file_stem().and_then(|s| s.to_str())
        && !stem.is_empty()
    {
        ids.insert(stem.to_string());
    }
    if let Some(name) = path.file_name().and_then(|s| s.to_str())
        && !name.is_empty()
    {
        ids.insert(name.to_string());
    }
    ids.insert(path.to_string_lossy().into_owned());
    ids.into_iter().collect()
}
