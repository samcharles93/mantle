//! `mantle pack`: pack a safetensors checkpoint directory into one `.mcf` file.
//!
//! The same input and flags always produce a byte-identical file. Tensors are
//! stored in byte order of their names.

use std::collections::{BTreeMap, HashMap, HashSet};
use std::fs;
use std::io;
use std::path::{Path, PathBuf};

use clap::{ArgAction, Args};
use mcf::{
    AUDIO_TOKENIZER_VERSION, AqForm, Arch, AuxEntryRecord, AuxKind, CALIBRATION_ENTRY_NAME,
    CT_GIDX_SUFFIX, CT_PACKED_SUFFIX, CT_SCALE_SUFFIX, CT_SHAPE_SUFFIX, CT_ZERO_SUFFIX,
    CompressedTensorsScheme, CompressedTensorsTensor, DType, DrafterArch, ExpertFormat,
    ExpertTensor, ExtrasValue, FLAG_TENSOR_DATA_ALIGNED64, MXFP4_BLOCK_SIZE, MXFP8_BLOCK_SIZE,
    ModelInfo, ModelRole, NVFP4_BLOCK_SIZE, Provenance, QuantDomain, QuantRecord, SafetensorsModel,
    SectionType, SectionWriter, TensorIndexRecord, Writer, aq_dtype, bf16_from_f32, bf16_to_f32,
    compressed_tensors_module, dequantize_compressed_tensors_to_bf16, dequantize_experts_to_bf16,
    dequantize_mxfp4_2d_to_bf16, dequantize_mxfp8_2d_to_bf16, dequantize_nvfp4_2d_to_bf16,
    e4m3_to_f32, encode_audio_tokenizer_section, encode_model_info, encode_native_experts,
    encode_quant_info_section, float32_to_fp16, fp16_to_f32, native_experts_layout_for_shape,
    pack_aq_packed, pack_q8_packed, parse_compressed_tensors_scheme, sha256_hex,
    transcode_compressed_tensors,
};

use crate::split_out::SplitTracker;

const RESOURCE_SECTION_VERSION: u32 = 1;
const TENSOR_DATA_VERSION: u32 = 1;
const MODEL_INFO_VERSION: u32 = 1;
const CHUNK: usize = 1 << 20;
/// `MANTLE_PACK_OUT_DIR`: where a defaulted output path goes.
const PACK_OUT_DIR_ENV: &str = "MANTLE_PACK_OUT_DIR";
/// Optional sidecar/quantizer manifest preserved verbatim in `AuxData`.
const PACKED_QUANT_CONFIG_ENTRY_NAME: &str = "packed_quant_config.json";

/// Arguments for `mantle pack`.
#[derive(Args, Debug)]
pub struct PackArgs {
    /// Model directory
    #[arg(index = 1, value_name = "INPUT")]
    pub input_pos: Option<PathBuf>,

    /// Model directory
    #[arg(long = "input", alias = "in")]
    pub input: Option<PathBuf>,

    /// Output .mcf path (default: ./out/<input-dir-name>.mcf or $MANTLE_PACK_OUT_DIR)
    #[arg(index = 2, value_name = "OUTPUT")]
    pub output_pos: Option<PathBuf>,

    /// Output .mcf path
    #[arg(long = "output", alias = "out")]
    pub output: Option<PathBuf>,

    /// Store identical tensors once
    #[arg(
        long,
        default_value_t = true,
        num_args = 0..=1,
        default_missing_value = "true",
        action = ArgAction::Set
    )]
    pub dedup: bool,

    /// Override the safetensors file (relative to --input unless absolute)
    #[arg(long = "model-safetensors")]
    pub model_safetensors: Option<PathBuf>,

    /// Tensor data alignment in bytes; 1 disables padding, 0 means 64
    #[arg(long = "tensor-align", default_value_t = 64)]
    pub tensor_align: u64,

    /// Cast float tensors: keep, f16, or bf16
    #[arg(long, default_value = "keep")]
    pub cast: String,

    /// Don't embed the config, tokenizer, vocab, and merges files
    #[arg(long = "no-resources")]
    pub no_resources: bool,

    /// Add tensors from another safetensors file under a name prefix, e.g.
    /// `mtp=mtp.safetensors`; repeatable
    #[arg(long = "extra-weights", value_parser = parse_named_path)]
    pub extra_weights: Vec<(String, PathBuf)>,

    /// Convert NVFP4/MXFP8 expert tensors to bf16. For
    /// debugging only.
    #[arg(long = "dequant-experts")]
    pub dequant_experts: bool,

    /// Unpack compressed-tensors `pack-quantized` weights to bf16 instead of
    /// transcoding directly to GPU-native aq4/q8.
    #[arg(long = "dequant-compressed-tensors")]
    pub dequant_compressed_tensors: bool,

    /// Log progress every N tensors; 0 means 50
    #[arg(long = "progress-every", default_value_t = 50)]
    pub progress_every: usize,

    /// Override the config.json path
    #[arg(long = "config-json")]
    pub config_json: Option<PathBuf>,
    /// Override the generation_config.json path
    #[arg(long = "generation-config-json")]
    pub generation_config_json: Option<PathBuf>,
    /// Override the tokenizer.json path
    #[arg(long = "tokenizer-json")]
    pub tokenizer_json: Option<PathBuf>,
    /// Override the tiktoken.model rank file path
    #[arg(long = "tiktoken-model")]
    pub tiktoken_model: Option<PathBuf>,
    /// Override the tekken.json file path
    #[arg(long = "tekken-json")]
    pub tekken_json: Option<PathBuf>,
    /// Override the tokenizer_config.json path
    #[arg(long = "tokenizer-config-json")]
    pub tokenizer_config_json: Option<PathBuf>,
    /// Override the processor_config.json path (multimodal models)
    #[arg(long = "processor-config-json")]
    pub processor_config_json: Option<PathBuf>,
    /// Override the audio_tokenizer/ directory (audio models)
    #[arg(long = "audio-tokenizer-dir")]
    pub audio_tokenizer_dir: Option<PathBuf>,
    /// Override the vocab.json path
    #[arg(long = "vocab-json")]
    pub vocab_json: Option<PathBuf>,
    /// Override the merges.txt path
    #[arg(long = "merges-txt")]
    pub merges_txt: Option<PathBuf>,
    /// Chat template to embed, replacing any the tokenizer config carries
    #[arg(long = "chat-template")]
    pub chat_template: Option<PathBuf>,

    /// Omit the 0x0108 AuxData integrity manifest
    #[arg(long = "no-integrity")]
    pub no_integrity: bool,

    /// Upstream Hugging Face repo id to record in provenance.v1
    #[arg(long = "source-repo")]
    pub source_repo: Option<String>,

    /// Pinned upstream commit SHA to record in provenance.v1
    #[arg(long = "source-rev")]
    pub source_rev: Option<String>,

    /// Model name to store (default: the input directory's name)
    #[arg(long = "name")]
    pub name: Option<String>,

    /// Split output into shards of at most SIZE bytes (e.g. 4G, 4GiB, 512M)
    #[arg(long = "split-size", value_name = "SIZE", value_parser = crate::split_out::parse_byte_size)]
    pub split_size: Option<u64>,
}

/// Converts whole input elements into `out`, returning the bytes written.
type Convert = fn(&[u8], &mut [u8]) -> usize;

/// A pack failure, printed as `pack: <message>`.
#[derive(Debug)]
pub struct PackError(String);

impl std::fmt::Display for PackError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(&self.0)
    }
}

impl std::error::Error for PackError {}

impl From<mcf::McfError> for PackError {
    fn from(error: mcf::McfError) -> Self {
        Self(error.to_string())
    }
}

impl From<io::Error> for PackError {
    fn from(error: io::Error) -> Self {
        Self(error.to_string())
    }
}

fn fail<T>(message: impl Into<String>) -> Result<T, PackError> {
    Err(PackError(message.into()))
}

/// Runs `mantle pack`.
pub fn run(mut args: PackArgs) -> Result<(), PackError> {
    let mut free = crate::Positionals::new(
        "pack",
        [args.input_pos.take(), args.output_pos.take()]
            .into_iter()
            .flatten(),
    );
    let input = free
        .require(args.input.take(), "INPUT", "--input")
        .map_err(PackError)?;
    let output = free.fill(args.output.take());
    free.finish().map_err(PackError)?;
    let (out_path, defaulted) = resolve_pack_out(&input, output.as_deref())
        .map_err(|e| PackError(format!("pack: resolve output: {e}")))?;
    if defaulted {
        eprintln!("using default output path path={}", out_path.display());
    }
    let options = PackOptions::from_args(&args, input, out_path)?;
    pack(&options).map_err(|e| PackError(format!("pack: {e}")))
}

/// Resolved pack inputs; [`pack`] takes no CLI types.
pub struct PackOptions {
    pub input_dir: PathBuf,
    pub model_path: PathBuf,
    pub output: PathBuf,
    pub dedup: bool,
    /// 0 disables padding between tensors.
    pub align: u64,
    pub cast: Cast,
    pub include_resources: bool,
    pub dequant_experts: bool,
    pub dequant_compressed_tensors: bool,
    /// `(prefix, path)` for each extra weights file.
    pub extra_weights: Vec<(String, PathBuf)>,
    pub progress_every: usize,
    pub resources: Resources,
    pub audio_tokenizer_dir: Option<PathBuf>,
    pub include_integrity: bool,
    pub source_repo: Option<String>,
    pub source_rev: Option<String>,
    /// Stored model name. `None` uses the input directory's name, which makes
    /// the output depend on where the checkpoint was downloaded.
    pub model_name: Option<String>,
    /// Maximum target shard size when splitting across multiple `.mcf` files.
    pub split_size: Option<u64>,
}

/// Explicit resource paths; unset ones default to `<input>/<file name>`.
#[derive(Default)]
pub struct Resources {
    pub config_json: Option<PathBuf>,
    pub generation_config_json: Option<PathBuf>,
    pub tokenizer_json: Option<PathBuf>,
    pub tiktoken_model: Option<PathBuf>,
    pub tekken_json: Option<PathBuf>,
    pub tokenizer_config_json: Option<PathBuf>,
    pub processor_config_json: Option<PathBuf>,
    pub vocab_json: Option<PathBuf>,
    pub merges_txt: Option<PathBuf>,
    /// Replaces the tokenizer config's template rather than filling a gap.
    pub chat_template: Option<PathBuf>,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Cast {
    Keep,
    F16,
    Bf16,
}

impl PackOptions {
    fn from_args(args: &PackArgs, input: PathBuf, output: PathBuf) -> Result<Self, PackError> {
        let cast = match args.cast.trim().to_lowercase().as_str() {
            "" | "keep" => Cast::Keep,
            "f16" => Cast::F16,
            "bf16" => Cast::Bf16,
            other => {
                return fail(format!(
                    "pack: mcf: unsupported --cast {other:?} (use keep|f16|bf16)"
                ));
            }
        };
        let model_path = match &args.model_safetensors {
            Some(path) if path.is_absolute() => path.clone(),
            Some(path) => input.join(path),
            None => input.clone(),
        };
        Ok(Self {
            input_dir: input.clone(),
            model_path,
            output,
            dedup: args.dedup,
            align: match args.tensor_align {
                0 => 64,
                1 => 0,
                n => n,
            },
            cast,
            include_resources: !args.no_resources,
            dequant_experts: args.dequant_experts,
            dequant_compressed_tensors: args.dequant_compressed_tensors,
            extra_weights: args.extra_weights.clone(),
            progress_every: if args.progress_every == 0 {
                50
            } else {
                args.progress_every
            },
            resources: Resources {
                config_json: args.config_json.clone(),
                generation_config_json: args.generation_config_json.clone(),
                tokenizer_json: args.tokenizer_json.clone(),
                tiktoken_model: args.tiktoken_model.clone(),
                tekken_json: args.tekken_json.clone(),
                tokenizer_config_json: args.tokenizer_config_json.clone(),
                processor_config_json: args.processor_config_json.clone(),
                vocab_json: args.vocab_json.clone(),
                merges_txt: args.merges_txt.clone(),
                chat_template: args.chat_template.clone(),
            },
            audio_tokenizer_dir: args.audio_tokenizer_dir.clone(),
            include_integrity: !args.no_integrity,
            source_repo: args.source_repo.clone(),
            source_rev: args.source_rev.clone(),
            model_name: args.name.clone(),
            split_size: args.split_size,
        })
    }
}

/// The directory's own name; `.` resolves to the current directory's name.
///
/// Hugging Face Hub cache snapshots store weights under
/// `models--<org>--<repo>/snapshots/<40-hex-sha>`; when given that snapshot
/// directory, return `<repo>` instead of the commit hash.
fn dir_name(path: &Path) -> Option<String> {
    let path = std::path::absolute(path).ok()?;
    let leaf = path.file_name()?.to_string_lossy().into_owned();
    if leaf.len() == 40
        && leaf.bytes().all(|b| b.is_ascii_hexdigit())
        && path
            .parent()
            .and_then(Path::file_name)
            .and_then(|n| n.to_str())
            == Some("snapshots")
        && let Some(repo_dir) = path
            .parent()
            .and_then(Path::parent)
            .and_then(Path::file_name)
            .and_then(|n| n.to_str())
            .filter(|n| n.starts_with("models--"))
        && let Some((_, repo)) = repo_dir.rsplit_once("--")
        && !repo.is_empty()
    {
        return Some(repo.to_string());
    }
    Some(leaf)
}

/// The output path: the given one (parent directory created), or
/// `$MANTLE_PACK_OUT_DIR/<input name>.mcf`, with `./out` as the default
/// directory.
fn resolve_pack_out(input: &Path, output: Option<&Path>) -> io::Result<(PathBuf, bool)> {
    if let Some(out) = output.filter(|p| !p.as_os_str().is_empty()) {
        if let Some(parent) = out.parent().filter(|p| !p.as_os_str().is_empty()) {
            fs::create_dir_all(parent)?;
        }
        return Ok((out.to_path_buf(), false));
    }
    let base = dir_name(input).ok_or_else(|| {
        io::Error::new(
            io::ErrorKind::InvalidInput,
            format!("invalid input directory: {:?}", input.display().to_string()),
        )
    })?;
    let dir = std::env::var(PACK_OUT_DIR_ENV)
        .ok()
        .map(|d| d.trim().to_string())
        .filter(|d| !d.is_empty())
        .map(PathBuf::from)
        .unwrap_or_else(|| PathBuf::from("out"));
    fs::create_dir_all(&dir)?;
    Ok((dir.join(format!("{base}.mcf")), true))
}

/// Packs a checkpoint.
pub fn pack(opts: &PackOptions) -> Result<(), PackError> {
    let st = SafetensorsModel::open(&opts.model_path)?;
    let (staged, out) = crate::staged::StagedOutput::create(&opts.output)?;
    let mut tracker = SplitTracker::new(opts.output.clone(), staged, opts.split_size)?;
    let mut w = Writer::new(out)?;
    let input = &opts.input_dir;
    let res = &opts.resources;
    let canonical_input = fs::canonicalize(input).ok();
    let resolve_resource = |explicit: &Option<PathBuf>, name: &str| {
        resolve_in(canonical_input.as_deref(), input, explicit.as_deref(), name)
    };
    let tokenizer_dir = tokenizer_dir(input, res);
    if tokenizer_dir != *input {
        eprintln!(
            "pack: no tokenizer.json in the input; taking the tokenizer files from {}",
            tokenizer_dir.display()
        );
    }

    let mut chat_template_sha256: Option<String> = None;
    let mut found = FoundResources::default();
    if opts.include_resources {
        // Mistral checkpoints ship `params.json` instead of `config.json`.
        // Embed whichever exists; the loader converts params.json in place.
        let wrote_config = write_optional_file(
            &mut w,
            SectionType::HF_CONFIG_JSON,
            &resolve_resource(&res.config_json, "config.json")?,
        )?;
        if !wrote_config && res.config_json.is_none() {
            write_optional_file(
                &mut w,
                SectionType::HF_CONFIG_JSON,
                &resolve_resource(&res.config_json, "params.json")?,
            )?;
        }
        write_optional_file(
            &mut w,
            SectionType::HF_GENERATION_CONFIG_JSON,
            &resolve_resource(&res.generation_config_json, "generation_config.json")?,
        )?;
        write_tokenizer_resources(
            &mut w,
            canonical_input.as_deref(),
            &tokenizer_dir,
            input,
            res,
            &mut found,
            &mut chat_template_sha256,
        )?;
        write_processor_config(
            &mut w,
            canonical_input.as_deref(),
            input,
            res.processor_config_json.as_deref(),
        )?;
        write_audio_tokenizer(&mut w, input, opts.audio_tokenizer_dir.as_deref())?;
    }
    found.tiktoken = has_tiktoken_ranks(input)?;
    for warning in resource_warnings(opts.include_resources, &found) {
        eprintln!("pack: warning: {warning}");
    }

    let config_bytes = read_if_exists(&resolve_resource(&res.config_json, "config.json")?)?;
    let mut info = model_info_from_hf_config(input).unwrap_or_else(|| ModelInfo {
        model_name: dir_name(input).unwrap_or_default(),
        ..ModelInfo::default()
    });
    if let Some(name) = &opts.model_name {
        info.model_name = name.clone();
    }
    apply_model_role(&mut info, config_bytes.as_deref().unwrap_or_default())?;
    w.write_section(
        SectionType::MODEL_INFO,
        MODEL_INFO_VERSION,
        &encode_model_info(&info)?,
    )?;

    let align64_ok = opts.align >= 64 && opts.align.is_multiple_of(64);
    let scheme = match &config_bytes {
        Some(bytes) => parse_compressed_tensors_scheme(bytes)?,
        None => None,
    };
    if scheme.is_some() && !opts.dequant_compressed_tensors && !align64_ok {
        return fail("mcf: pack: compressed-tensors import needs 64-byte tensor alignment");
    }
    if scheme.is_none()
        && !align64_ok
        && st
            .sorted_names()
            .iter()
            .any(|name| glimmer_quant_import(&st, name).is_some())
    {
        return fail("mcf: pack: packed aq4/q8 import needs 64-byte tensor alignment");
    }
    let unstacked_mxfp4 = collect_unstacked_mxfp4_groups(&st)?;
    if !opts.dequant_experts
        && !align64_ok
        && (st
            .sorted_names()
            .iter()
            .any(|name| expert_import(&st, name).is_some())
            || !unstacked_mxfp4.groups.is_empty())
    {
        return fail("mcf: pack: native NVFP4/MXFP8/MXFP4 experts need 64-byte tensor alignment");
    }
    if let Some(scheme) = &scheme {
        if opts.dequant_compressed_tensors {
            eprintln!(
                "pack: compressed-tensors checkpoint, dequantising pack-quantized weights to bf16 (bits {:?})",
                scheme.bits
            );
        } else {
            eprintln!(
                "pack: compressed-tensors checkpoint, transcoding pack-quantized weights to GPU-native aq4/q8 (bits {:?})",
                scheme.bits
            );
        }
    }
    if align64_ok {
        w.add_flags(FLAG_TENSOR_DATA_ALIGNED64)?;
    }

    let (w, records, quant) = write_tensors(
        w,
        &mut tracker,
        &st,
        opts,
        scheme.as_ref(),
        &unstacked_mxfp4,
    )?;

    let quant_bytes = if !quant.is_empty() {
        let mut order: Vec<&str> = records.iter().map(|r| r.name.as_str()).collect();
        order.sort_unstable();
        let index: HashMap<&str, u32> = order
            .iter()
            .enumerate()
            .map(|(i, n)| (*n, i as u32))
            .collect();
        // `quant` is a BTreeMap, so records come out in sorted name order.
        let qrecs: Vec<QuantRecord> = quant
            .iter()
            .map(|(name, rec)| QuantRecord {
                tensor_index: index[name.as_str()],
                ..*rec
            })
            .collect();
        eprintln!("pack: imported {} pack-quantized tensors", qrecs.len());
        Some(encode_quant_info_section(&qrecs)?)
    } else {
        None
    };
    eprintln!("pack: wrote tensor index with {} records", records.len());
    let mut extra_aux = Vec::new();
    for entry_name in [CALIBRATION_ENTRY_NAME, PACKED_QUANT_CONFIG_ENTRY_NAME] {
        if let Some(entry) = maybe_read_json_aux(&opts.input_dir, entry_name)? {
            extra_aux.push(entry);
        }
    }
    let provenance = Provenance {
        source_repo: opts.source_repo.clone(),
        source_revision: opts.source_rev.clone(),
        tool: Some(format!("mantle {}", mantle_app::VERSION)),
        operation: Some("pack".to_string()),
        quant_method: None,
        chat_template_sha256,
    };
    let committed = tracker.finalise_all(
        w,
        &records,
        quant_bytes.as_deref(),
        &extra_aux,
        opts.include_integrity,
        Some(&provenance),
    )?;
    if committed.len() > 1 {
        eprintln!("pack: wrote {} split shards", committed.len());
    }
    Ok(())
}

type Written = (
    Writer<fs::File>,
    Vec<TensorIndexRecord>,
    BTreeMap<String, QuantRecord>,
);

fn write_tensors(
    mut w: Writer<fs::File>,
    tracker: &mut SplitTracker,
    st: &SafetensorsModel,
    opts: &PackOptions,
    scheme: Option<&CompressedTensorsScheme>,
    unstacked_mxfp4: &UnstackedMxFp4Scan<'_>,
) -> Result<Written, PackError> {
    let names = st.sorted_names();
    let total = names.len();
    let mut records = Vec::with_capacity(total);
    let mut quant = BTreeMap::new();
    let mut dedup = if opts.dedup {
        Some(Deduper::new(fs::File::open(tracker.current_path())?))
    } else {
        None
    };
    let mut td = w.begin_section(SectionType::TENSOR_DATA, TENSOR_DATA_VERSION)?;
    let (mut dedup_count, mut dedup_bytes) = (0usize, 0u64);
    let mut experts = ExpertCounts::default();
    let mut block_fp_2d = BlockFp2dCounts::default();
    let mut glimmer_counts = GlimmerQuantCounts::default();
    let mut qscale_skipped = 0usize;
    let mut qscale_dequant = 0usize;
    let mut mxfp4_iter = unstacked_mxfp4.groups.values().peekable();
    let mut in_buf = vec![0u8; CHUNK];
    let mut out_buf = vec![0u8; CHUNK];

    for (processed, name) in names.iter().enumerate() {
        while let Some(group) = mxfp4_iter.peek()
            && group.out_name.as_str() < name.as_str()
        {
            let group = mxfp4_iter.next().expect("peeked");
            let (need_align, need_bytes) = unstacked_mxfp4_plan(group, opts)?;
            if tracker.needs_roll(td.current_abs_offset()?, need_align, need_bytes) {
                td.end()?;
                w = tracker.advance_shard(w)?;
                td = w.begin_section(SectionType::TENSOR_DATA, TENSOR_DATA_VERSION)?;
                if opts.dedup {
                    dedup = Some(Deduper::new(fs::File::open(tracker.current_path())?));
                }
            }
            emit_unstacked_mxfp4_group(group, tracker, &mut td, opts, &mut experts, &mut records)?;
        }
        let processed = processed + 1;
        if let Some(scheme) = scheme
            && let Some((module, packed)) = compressed_tensors_module(name)
        {
            if name.ends_with(CT_ZERO_SUFFIX) || name.ends_with(CT_GIDX_SUFFIX) {
                return fail(format!(
                    "mcf: pack: {name}: asymmetric or act-order compressed-tensors weights are unsupported"
                ));
            }
            if !packed {
                continue;
            }
            let out_name = format!("{module}.weight");
            if st.tensor(&out_name).is_some() {
                return fail(format!("mcf: pack: {out_name} exists alongside {name}"));
            }
            let (dtype, block_size, payload, rows, cols) =
                transcode_module(st, module, scheme, opts.dequant_compressed_tensors)
                    .map_err(|e| PackError(format!("mcf: pack: {module}: {e}")))?;
            let align = if dtype.requires_aligned64() {
                opts.align.max(64)
            } else {
                opts.align
            };
            if tracker.needs_roll(td.current_abs_offset()?, align, payload.len() as u64) {
                td.end()?;
                w = tracker.advance_shard(w)?;
                td = w.begin_section(SectionType::TENSOR_DATA, TENSOR_DATA_VERSION)?;
                if opts.dedup {
                    dedup = Some(Deduper::new(fs::File::open(tracker.current_path())?));
                }
            }
            if align > 0 {
                td.align(align)?;
            }
            let offset = td.current_abs_offset()?;
            td.write_all(&payload)?;
            tracker.record_tensor(dtype);
            records.push(TensorIndexRecord {
                name: out_name.clone(),
                dtype,
                shape: vec![rows as u64, cols as u64],
                shard_index: tracker.current_shard(),
                data_off: offset,
                data_size: payload.len() as u64,
            });
            if dtype.requires_aligned64() {
                quant.insert(
                    out_name,
                    QuantRecord {
                        tensor_index: 0,
                        method: dtype.0 as u8,
                        domain: QuantDomain::Weights as u8,
                        block_size,
                        super_size: 0,
                        min_clip: 0.0,
                        max_clip: 0.0,
                    },
                );
            }
            continue;
        }

        if scheme.is_none() {
            if is_glimmer_quant_companion(st, name) {
                continue;
            }
            if let Some(import) = glimmer_quant_import(st, name) {
                let transcoded = transcode_glimmer_module(st, &import)
                    .map_err(|e| PackError(format!("mcf: pack: {name}: {e}")))?;
                let align = opts.align.max(64);
                if tracker.needs_roll(
                    td.current_abs_offset()?,
                    align,
                    transcoded.payload.len() as u64,
                ) {
                    td.end()?;
                    w = tracker.advance_shard(w)?;
                    td = w.begin_section(SectionType::TENSOR_DATA, TENSOR_DATA_VERSION)?;
                    if opts.dedup {
                        dedup = Some(Deduper::new(fs::File::open(tracker.current_path())?));
                    }
                }
                td.align(align)?;
                let offset = td.current_abs_offset()?;
                td.write_all(&transcoded.payload)?;
                tracker.record_tensor(transcoded.dtype);
                records.push(TensorIndexRecord {
                    name: transcoded.name.clone(),
                    dtype: transcoded.dtype,
                    shape: vec![transcoded.rows as u64, transcoded.cols as u64],
                    shard_index: tracker.current_shard(),
                    data_off: offset,
                    data_size: transcoded.payload.len() as u64,
                });
                quant.insert(
                    transcoded.name,
                    QuantRecord {
                        tensor_index: 0,
                        method: transcoded.dtype.0 as u8,
                        domain: QuantDomain::Weights as u8,
                        block_size: transcoded.block_size,
                        super_size: 0,
                        min_clip: 0.0,
                        max_clip: 0.0,
                    },
                );
                match import {
                    GlimmerQuant::Aq4Offset { .. } => glimmer_counts.aq4_offset += 1,
                    GlimmerQuant::Aq4Min { .. } => glimmer_counts.aq4_min += 1,
                    GlimmerQuant::Q8 { .. } => glimmer_counts.q8 += 1,
                }
                continue;
            }
        }

        // Inkling-2-Mini NVFP4 and MXFP8 experts are one stacked tensor plus
        // scale, amax and denominator tensors. They keep their published
        // formats (ADR-012) unless --dequant-experts is set.
        if is_expert_companion(st, name) {
            continue;
        }
        if let Some(import) = expert_import(st, name) {
            let (dtype, shape, payload) = if opts.dequant_experts {
                experts.dequantised += 1;
                dequantise_expert(&import)?
            } else {
                experts.native += 1;
                pack_expert_native(&import)?
            };
            let align = if dtype.requires_aligned64() {
                opts.align.max(64)
            } else {
                opts.align
            };
            if tracker.needs_roll(td.current_abs_offset()?, align, payload.len() as u64) {
                td.end()?;
                w = tracker.advance_shard(w)?;
                td = w.begin_section(SectionType::TENSOR_DATA, TENSOR_DATA_VERSION)?;
                if opts.dedup {
                    dedup = Some(Deduper::new(fs::File::open(tracker.current_path())?));
                }
            }
            if align != 0 {
                td.align(align)?;
            }
            let offset = td.current_abs_offset()?;
            td.write_all(&payload)?;
            tracker.record_tensor(dtype);
            records.push(TensorIndexRecord {
                name: name.clone(),
                dtype,
                shape,
                shard_index: tracker.current_shard(),
                data_off: offset,
                data_size: payload.len() as u64,
            });
            match import.format {
                ExpertFormat::NvFp4 => experts.nvfp4 += 1,
                ExpertFormat::MxFp8 => experts.mxfp8 += 1,
                ExpertFormat::MxFp4 => experts.mxfp4 += 1,
            }
            continue;
        }

        if unstacked_mxfp4.skip_names.contains(name.as_str()) {
            continue;
        }

        match classify_qscale_tensor(st, name) {
            QscaleAction::SkipUnquantized => {
                qscale_skipped += 1;
                continue;
            }
            QscaleAction::SkipFp8Companion => continue,
            QscaleAction::DequantFp8 { weight, qscale } => {
                let rows = usize::try_from(weight.info.shape[0])
                    .map_err(|_| PackError(format!("mcf: pack: {name}: rows overflow")))?;
                let cols = usize::try_from(weight.info.shape[1])
                    .map_err(|_| PackError(format!("mcf: pack: {name}: cols overflow")))?;
                let est_bytes = (rows as u64).saturating_mul(cols as u64).saturating_mul(2);
                if tracker.needs_roll(td.current_abs_offset()?, opts.align, est_bytes) {
                    td.end()?;
                    w = tracker.advance_shard(w)?;
                    td = w.begin_section(SectionType::TENSOR_DATA, TENSOR_DATA_VERSION)?;
                    if opts.dedup {
                        dedup = Some(Deduper::new(fs::File::open(tracker.current_path())?));
                    }
                }
                stream_dequant_fp8_qscale(
                    name,
                    weight,
                    qscale,
                    tracker,
                    &mut td,
                    opts,
                    &mut records,
                )?;
                qscale_dequant += 1;
                if processed % opts.progress_every == 0 || processed == total {
                    let pct = 100.0 * processed as f64 / total as f64;
                    eprintln!("pack: {processed}/{total} tensors ({pct:.1}%)");
                }
                continue;
            }
            QscaleAction::None => {}
        }

        // Generic, name-agnostic rank-2 NVFP4 and MXFP8 linear weights
        // (e.g. ModelOpt checkpoints with `_scale` and optional `_scale_2`).
        if is_block_fp_2d_companion(st, name) {
            continue;
        }
        if let Some(import) = block_fp_2d_import(st, name) {
            let spec = validate_block_fp_2d(&import)
                .map_err(|e| PackError(format!("mcf: pack: {name}: {e}")))?;
            if tracker.needs_roll(td.current_abs_offset()?, opts.align, spec.total_out_bytes) {
                td.end()?;
                w = tracker.advance_shard(w)?;
                td = w.begin_section(SectionType::TENSOR_DATA, TENSOR_DATA_VERSION)?;
                if opts.dedup {
                    dedup = Some(Deduper::new(fs::File::open(tracker.current_path())?));
                }
            }
            if opts.align != 0 {
                td.align(opts.align)?;
            }
            let offset = td.current_abs_offset()?;
            stream_dequantise_block_fp_2d(&import, &spec, &mut td)
                .map_err(|e| PackError(format!("mcf: pack: {name}: {e}")))?;
            tracker.record_tensor(DType::BF16);
            records.push(TensorIndexRecord {
                name: name.clone(),
                dtype: DType::BF16,
                shape: vec![spec.rows as u64, spec.cols as u64],
                shard_index: tracker.current_shard(),
                data_off: offset,
                data_size: spec.total_out_bytes,
            });
            match import.format {
                ExpertFormat::NvFp4 => block_fp_2d.nvfp4 += 1,
                ExpertFormat::MxFp8 => block_fp_2d.mxfp8 += 1,
                ExpertFormat::MxFp4 => {}
            }
            if processed % opts.progress_every == 0 || processed == total {
                let pct = 100.0 * processed as f64 / total as f64;
                eprintln!("pack: {processed}/{total} tensors ({pct:.1}%)");
            }
            continue;
        }

        let Some(tensor) = st.tensor(name) else {
            return fail(format!("mcf: safetensors tensor disappeared: {name}"));
        };
        let info = &tensor.info;
        let (in_dtype, elem) = safetensors_dtype(&info.dtype)
            .map_err(|e| PackError(format!("mcf: tensor {name:?}: {e}")))?;
        let (shape, n_elem) = shape_to_u64(&info.shape)
            .map_err(|e| PackError(format!("mcf: tensor {name:?}: {e}")))?;
        let in_bytes = info.size();
        let want = n_elem.checked_mul(elem as u64);
        if want != Some(in_bytes) {
            return fail(format!(
                "mcf: tensor {name:?}: dtype/shape mismatch (want {} bytes, have {in_bytes})",
                want.unwrap_or(u64::MAX)
            ));
        }

        let convert: Option<Convert> = match opts.cast {
            Cast::Keep => None,
            Cast::Bf16 => cast_fn(&info.dtype, "bf16")
                .map_err(|e| PackError(format!("mcf: tensor {name:?}: cast bf16: {e}")))?,
            Cast::F16 => cast_fn(&info.dtype, "f16")
                .map_err(|e| PackError(format!("mcf: tensor {name:?}: cast f16: {e}")))?,
        };
        let out_dtype = match opts.cast {
            Cast::Keep => in_dtype,
            Cast::Bf16 => DType::BF16,
            Cast::F16 => DType::F16,
        };
        let out_elem = out_dtype.element_size().unwrap_or(elem) as u64;
        let est_bytes = n_elem.saturating_mul(out_elem);
        if tracker.needs_roll(td.current_abs_offset()?, opts.align, est_bytes) {
            td.end()?;
            w = tracker.advance_shard(w)?;
            td = w.begin_section(SectionType::TENSOR_DATA, TENSOR_DATA_VERSION)?;
            if opts.dedup {
                dedup = Some(Deduper::new(fs::File::open(tracker.current_path())?));
            }
        }
        if opts.align != 0 {
            td.align(opts.align)?;
        }
        let start = td.current_abs_offset()?;
        let mut hash = WordHash::default();
        let mut written = 0u64;
        let mut done = 0u64;
        // Whole elements per chunk, so conversions never straddle a boundary.
        let step = (CHUNK / elem * elem) as u64;
        while done < in_bytes {
            let n = step.min(in_bytes - done) as usize;
            tensor.file.read_at(info.start + done, &mut in_buf[..n])?;
            let bytes: &[u8] = match convert {
                None => &in_buf[..n],
                Some(f) => {
                    let m = f(&in_buf[..n], &mut out_buf);
                    &out_buf[..m]
                }
            };
            td.write_all(bytes)?;
            if dedup.is_some() {
                hash.update(bytes);
            }
            written += bytes.len() as u64;
            done += n as u64;
        }

        let mut data_off = start;
        if let Some(dedup) = &mut dedup {
            let key = DedupKey {
                sum: hash.finish(),
                dtype: out_dtype,
                size: written,
                rank: shape.len(),
            };
            match dedup.find(&key, &shape, start)? {
                Some((offset, existing)) => {
                    td.truncate_abs(start)?;
                    data_off = offset;
                    dedup_count += 1;
                    dedup_bytes += written;
                    eprintln!("dedup: {name} -> {existing} (off={offset} size={written})");
                }
                None => dedup.add(key, start, &shape, name),
            }
        }
        tracker.record_tensor(out_dtype);
        records.push(TensorIndexRecord {
            name: name.clone(),
            dtype: out_dtype,
            shape,
            shard_index: tracker.current_shard(),
            data_off,
            data_size: written,
        });
        if processed % opts.progress_every == 0 || processed == total {
            let pct = 100.0 * processed as f64 / total as f64;
            eprintln!("pack: {processed}/{total} tensors ({pct:.1}%)");
        }
    }
    for group in mxfp4_iter {
        let (need_align, need_bytes) = unstacked_mxfp4_plan(group, opts)?;
        if tracker.needs_roll(td.current_abs_offset()?, need_align, need_bytes) {
            td.end()?;
            w = tracker.advance_shard(w)?;
            td = w.begin_section(SectionType::TENSOR_DATA, TENSOR_DATA_VERSION)?;
        }
        emit_unstacked_mxfp4_group(group, tracker, &mut td, opts, &mut experts, &mut records)?;
    }
    if glimmer_counts.total() > 0 {
        eprintln!(
            "pack: imported {} aq4-256, {} aq4m-32, {} q8 packed tensors",
            glimmer_counts.aq4_offset, glimmer_counts.aq4_min, glimmer_counts.q8
        );
    }
    if experts.native > 0 {
        eprintln!(
            "pack: stored {} expert tensors natively ({} NVFP4, {} MXFP8, {} MXFP4)",
            experts.native, experts.nvfp4, experts.mxfp8, experts.mxfp4
        );
    }
    if experts.dequantised > 0 {
        eprintln!(
            "pack: dequantised {} expert tensors to bf16 ({} NVFP4, {} MXFP8, {} MXFP4)",
            experts.dequantised, experts.nvfp4, experts.mxfp8, experts.mxfp4
        );
    }
    if qscale_skipped > 0 {
        eprintln!(
            "pack: skipped {qscale_skipped} .qscale_weight tensors paired with already-unscaled float weights"
        );
    }
    if qscale_dequant > 0 {
        eprintln!("pack: dequantised {qscale_dequant} F8_E4M3 tensors with .qscale_weight to bf16");
    }
    if block_fp_2d.total() > 0 {
        eprintln!(
            "pack: dequantised {} 2-D quantized tensors to bf16 ({} NVFP4, {} MXFP8)",
            block_fp_2d.total(),
            block_fp_2d.nvfp4,
            block_fp_2d.mxfp8
        );
    }
    if dedup_count > 0 {
        eprintln!(
            "pack: deduped {dedup_count} tensors, saved {:.2} MiB",
            dedup_bytes as f64 / (1u64 << 20) as f64
        );
    }
    for (prefix, path) in &opts.extra_weights {
        // Relative paths resolve against the checkpoint directory.
        let resolved = if path.is_absolute() {
            path.clone()
        } else {
            opts.input_dir.join(path)
        };
        let model = SafetensorsModel::open(&resolved)?;
        let extra_names = model.sorted_names();
        let mut scratch = Vec::new();
        for name in &extra_names {
            let tensor = model
                .tensor(name)
                .ok_or_else(|| PackError(format!("mcf: safetensors tensor disappeared: {name}")))?;
            let info = &tensor.info;
            let (dtype, elem) = safetensors_dtype(&info.dtype)
                .map_err(|e| PackError(format!("mcf: tensor {name:?}: {e}")))?;
            let (shape, n_elem) = shape_to_u64(&info.shape)
                .map_err(|e| PackError(format!("mcf: tensor {name:?}: {e}")))?;
            if n_elem.checked_mul(elem as u64) != Some(info.size()) {
                return fail(format!("mcf: tensor {name:?}: dtype/shape mismatch"));
            }
            if tracker.needs_roll(td.current_abs_offset()?, opts.align, info.size()) {
                td.end()?;
                w = tracker.advance_shard(w)?;
                td = w.begin_section(SectionType::TENSOR_DATA, TENSOR_DATA_VERSION)?;
            }
            if opts.align != 0 {
                td.align(opts.align)?;
            }
            let offset = td.current_abs_offset()?;
            copy_payload(&mut td, info.start, info.size(), &mut scratch, |at, buf| {
                tensor.file.read_at(at, buf)
            })?;
            tracker.record_tensor(dtype);
            records.push(TensorIndexRecord {
                name: format!("{prefix}.{name}"),
                dtype,
                shape,
                shard_index: tracker.current_shard(),
                data_off: offset,
                data_size: info.size(),
            });
        }
        eprintln!(
            "pack: added {} tensors from {prefix} ({})",
            extra_names.len(),
            resolved.display()
        );
    }
    td.end()?;
    Ok((w, records, quant))
}

/// Reads one module's pack-quantized parts and either transcodes them to
/// GPU-native `aq4`/`q8` or dequantises them to `BF16`.
fn transcode_module(
    st: &SafetensorsModel,
    module: &str,
    scheme: &CompressedTensorsScheme,
    dequant_to_bf16: bool,
) -> Result<(DType, u16, Vec<u8>, usize, usize), String> {
    let get = |suffix: &str| {
        let name = format!("{module}{suffix}");
        st.tensor(&name)
            .ok_or_else(|| format!("safetensors: tensor not found: {name}"))
    };
    let (packed_ref, scale_ref, shape_ref) = (
        get(CT_PACKED_SUFFIX)?,
        get(CT_SCALE_SUFFIX)?,
        get(CT_SHAPE_SUFFIX)?,
    );
    let read = |r: &mcf::SafetensorsTensorRef| r.read_all().map_err(|e| e.to_string());
    let (packed, scale, shape_raw) = (read(packed_ref)?, read(scale_ref)?, read(shape_ref)?);
    let (pinfo, sinfo) = (&packed_ref.info, &scale_ref.info);
    if !pinfo.dtype.eq_ignore_ascii_case("I32") || pinfo.shape.len() != 2 {
        return Err("weight_packed must be a rank-2 I32 tensor".into());
    }
    if sinfo.shape.len() != 2 {
        return Err("weight_scale must be rank-2".into());
    }
    let (rows, cols): (i64, i64) = match shape_ref.info.dtype.to_ascii_uppercase().as_str() {
        "I64" => {
            if shape_raw.len() != 16 {
                return Err("weight_shape must hold two values".into());
            }
            let word =
                |i: usize| i64::from_le_bytes(shape_raw[i..i + 8].try_into().unwrap_or([0; 8]));
            (word(0), word(8))
        }
        "I32" => {
            if shape_raw.len() != 8 {
                return Err("weight_shape must hold two values".into());
            }
            let word = |i: usize| {
                i64::from(i32::from_le_bytes(
                    shape_raw[i..i + 4].try_into().unwrap_or([0; 4]),
                ))
            };
            (word(0), word(4))
        }
        other => return Err(format!("weight_shape dtype {other} unsupported")),
    };
    if rows <= 0
        || cols <= 0
        || rows > i64::from(i32::MAX)
        || cols > i64::from(i32::MAX)
        || pinfo.shape[0] != rows
        || sinfo.shape[0] != rows
    {
        return Err(format!(
            "inconsistent shapes: weight_shape ({rows}, {cols}), packed {:?}, scale {:?}",
            pinfo.shape, sinfo.shape
        ));
    }
    let (rows, cols) = (rows as usize, cols as usize);
    let tensor = CompressedTensorsTensor {
        packed: &packed,
        packed_cols: pinfo.shape[1] as usize,
        scale: &scale,
        scale_dtype: &sinfo.dtype,
        scale_cols: sinfo.shape[1] as usize,
        rows,
        cols,
    };
    if dequant_to_bf16 {
        let payload =
            dequantize_compressed_tensors_to_bf16(&tensor, scheme).map_err(|e| e.to_string())?;
        return Ok((DType::BF16, 0, payload, rows, cols));
    }
    let (dtype, block_size, payload) =
        transcode_compressed_tensors(&tensor, scheme).map_err(|e| e.to_string())?;
    Ok((dtype, block_size, payload, rows, cols))
}

fn read_if_exists(path: &Path) -> Result<Option<Vec<u8>>, PackError> {
    match fs::read(path) {
        Ok(bytes) => Ok(Some(bytes)),
        Err(e) if e.kind() == io::ErrorKind::NotFound => Ok(None),
        Err(e) => Err(e.into()),
    }
}

fn maybe_read_json_aux(dir: &Path, name: &str) -> Result<Option<AuxEntryRecord>, PackError> {
    let path = dir.join(name);
    if !path.is_file() {
        return Ok(None);
    }
    let payload = fs::read(&path)?;
    serde_json::from_slice::<serde_json::Value>(&payload)
        .map_err(|e| PackError(format!("mcf: invalid {name}: {e}")))?;
    eprintln!("pack: embedded {name} ({} bytes) in AuxData", payload.len());
    Ok(Some(AuxEntryRecord {
        name: name.to_string(),
        kind: AuxKind::Json,
        payload,
    }))
}

fn resolve_in(
    canonical_root: Option<&Path>,
    dir: &Path,
    explicit: Option<&Path>,
    name: &str,
) -> Result<PathBuf, PackError> {
    if let Some(path) = explicit {
        return Ok(path.to_path_buf());
    }
    let candidate = dir.join(name);
    if candidate.exists()
        && let Some(root) = canonical_root
    {
        let resolved = fs::canonicalize(&candidate)?;
        if !resolved.starts_with(root) {
            return fail(format!(
                "mcf: pack: {name} resolves outside input directory via symlink"
            ));
        }
    }
    Ok(candidate)
}

fn write_tokenizer_resources(
    w: &mut Writer<fs::File>,
    canonical_root: Option<&Path>,
    dir: &Path,
    root_dir: &Path,
    res: &Resources,
    found: &mut FoundResources,
    chat_template_sha256: &mut Option<String>,
) -> Result<(), PackError> {
    let resolve_tok = |explicit: &Option<PathBuf>, name: &str| {
        resolve_in(canonical_root, dir, explicit.as_deref(), name)
    };
    let resolve_root = |explicit: &Option<PathBuf>, name: &str| {
        resolve_in(canonical_root, root_dir, explicit.as_deref(), name)
    };
    found.tokenizer_json = write_optional_file(
        w,
        SectionType::TOKENIZER_JSON,
        &resolve_tok(&res.tokenizer_json, "tokenizer.json")?,
    )?;
    found.tiktoken_model = write_optional_file(
        w,
        SectionType::TIKTOKEN_MODEL,
        &resolve_root(&res.tiktoken_model, "tiktoken.model")?,
    )?;
    found.tekken_json = write_optional_file(
        w,
        SectionType::TEKKEN_JSON,
        &resolve_root(&res.tekken_json, "tekken.json")?,
    )?;
    if found.tekken_json {
        w.require_minor(8)?;
    }
    found.vocab_json = write_optional_file(
        w,
        SectionType::VOCAB_JSON,
        &resolve_tok(&res.vocab_json, "vocab.json")?,
    )?;
    let template = match &res.chat_template {
        Some(path) => TemplateSource::Replace(path.clone()),
        None => TemplateSource::Fill(resolve_tok(&None, "chat_template.jinja")?),
    };
    let tok_cfg = tokenizer_config_with_template(
        &resolve_tok(&res.tokenizer_config_json, "tokenizer_config.json")?,
        &template,
    )?;
    if !tok_cfg.is_empty() {
        if let Ok(val) = serde_json::from_slice::<serde_json::Value>(&tok_cfg) {
            found.custom_tokenizer_code = val
                .get("auto_map")
                .and_then(|map| map.get("AutoTokenizer"))
                .is_some();
            if let Some(tpl) = val.get("chat_template").and_then(|v| v.as_str())
                && !tpl.is_empty()
            {
                found.chat_template = true;
                *chat_template_sha256 = Some(sha256_hex(tpl.as_bytes()));
            }
        }
        w.write_section(
            SectionType::TOKENIZER_CONFIG_JSON,
            RESOURCE_SECTION_VERSION,
            &tok_cfg,
        )?;
    }
    found.merges_txt = write_optional_file(
        w,
        SectionType::MERGES_TXT,
        &resolve_tok(&res.merges_txt, "merges.txt")?,
    )?;
    Ok(())
}

/// Writes tokenizer sections (`TOKENIZER_JSON`, `VOCAB_JSON`,
/// `TOKENIZER_CONFIG_JSON` with optional `chat_template.jinja` fill, and
/// `MERGES_TXT`) from `dir` into `w`, returning the SHA-256 of any embedded
/// chat template.
pub(crate) fn write_tokenizer_sections_from_dir(
    w: &mut Writer<fs::File>,
    dir: &Path,
) -> Result<Option<String>, PackError> {
    if !dir.is_dir() {
        return fail(format!(
            "mcf: tokenizer directory {} is not a directory",
            dir.display()
        ));
    }
    let resolved_dir = tokenizer_dir(dir, &Resources::default());
    let canonical = fs::canonicalize(dir).ok();
    let mut found = FoundResources::default();
    let mut chat_template_sha256 = None;
    write_tokenizer_resources(
        w,
        canonical.as_deref(),
        &resolved_dir,
        dir,
        &Resources::default(),
        &mut found,
        &mut chat_template_sha256,
    )?;
    if !found.tokenizer_json
        && !found.tekken_json
        && !found.tiktoken_model
        && !found.vocab_json
        && !found.merges_txt
    {
        return fail(format!(
            "mcf: no tokenizer files found in {}",
            resolved_dir.display()
        ));
    }
    Ok(chat_template_sha256)
}

/// Writes the file as a section if it exists, returning whether it did.
fn write_optional_file(
    w: &mut Writer<fs::File>,
    ty: SectionType,
    path: &Path,
) -> Result<bool, PackError> {
    let mut file = match fs::File::open(path) {
        Ok(file) => file,
        Err(e) if e.kind() == io::ErrorKind::NotFound => return Ok(false),
        Err(e) => return Err(e.into()),
    };
    w.write_section_from_reader(ty, RESOURCE_SECTION_VERSION, &mut file)?;
    Ok(true)
}

/// Writes section `0x0106` from an explicit override or from `processor_config.json`,
/// merging `preprocessor_config.json` under `image_processor` and
/// `video_preprocessor_config.json` under `video_processor` when absent or null.
fn write_processor_config(
    w: &mut Writer<fs::File>,
    canonical_input: Option<&Path>,
    input: &Path,
    explicit: Option<&Path>,
) -> Result<(), PackError> {
    if let Some(path) = explicit {
        write_optional_file(w, SectionType::PROCESSOR_CONFIG_JSON, path)?;
        return Ok(());
    }
    let proc_path = resolve_in(canonical_input, input, None, "processor_config.json")?;
    let img_path = resolve_in(canonical_input, input, None, "preprocessor_config.json")?;
    let vid_path = resolve_in(
        canonical_input,
        input,
        None,
        "video_preprocessor_config.json",
    )?;
    let proc_bytes = read_if_exists(&proc_path)?;
    let img_bytes = read_if_exists(&img_path)?;
    let vid_bytes = read_if_exists(&vid_path)?;
    if proc_bytes.is_none() && img_bytes.is_none() && vid_bytes.is_none() {
        return Ok(());
    }
    if img_bytes.is_none() && vid_bytes.is_none() {
        let raw = proc_bytes.unwrap_or_default();
        w.write_section(
            SectionType::PROCESSOR_CONFIG_JSON,
            RESOURCE_SECTION_VERSION,
            &raw,
        )?;
        return Ok(());
    }
    let mut map = match &proc_bytes {
        Some(raw) => match serde_json::from_slice::<serde_json::Value>(raw)
            .map_err(|e| PackError(format!("mcf: processor_config.json: {e}")))?
        {
            serde_json::Value::Object(map) => map,
            _ => return fail("mcf: processor_config.json: not a JSON object"),
        },
        None => serde_json::Map::new(),
    };
    let mut changed = proc_bytes.is_none();
    for (key, filename, bytes) in [
        ("image_processor", "preprocessor_config.json", img_bytes),
        (
            "video_processor",
            "video_preprocessor_config.json",
            vid_bytes,
        ),
    ] {
        let Some(raw) = bytes else { continue };
        if !map.get(key).is_none_or(serde_json::Value::is_null) {
            continue;
        }
        let value: serde_json::Value =
            serde_json::from_slice(&raw).map_err(|e| PackError(format!("mcf: {filename}: {e}")))?;
        map.insert(key.to_string(), value);
        changed = true;
    }
    let out = if changed {
        // `serde_json::Map` uses `BTreeMap` without `preserve_order`, so keys
        // are emitted in deterministic sorted order.
        serde_json::to_vec(&map)
            .map_err(|e| PackError(format!("mcf: processor_config.json: {e}")))?
    } else {
        proc_bytes.unwrap_or_default()
    };
    w.write_section(
        SectionType::PROCESSOR_CONFIG_JSON,
        RESOURCE_SECTION_VERSION,
        &out,
    )?;
    Ok(())
}

/// The directory the tokenizer files come from: the input directory, its
/// preferred fallback directory, or a unique immediate subdirectory that holds
/// a `tokenizer.json`. The fallback is taken as a whole, config and template
/// included, because a top-level config written for a different tokenizer
/// would not match its vocabulary. Explicit paths still win file by file.
fn tokenizer_dir(input: &Path, res: &Resources) -> PathBuf {
    if res.tokenizer_json.is_some() {
        return input.to_path_buf();
    }
    crate::companion::tokenizer_dir(input, |dir| dir.join("tokenizer.json").is_file())
}

/// What the resource pass embedded or saw, for [`resource_warnings`].
#[derive(Default, Debug)]
struct FoundResources {
    tokenizer_json: bool,
    tiktoken_model: bool,
    tekken_json: bool,
    vocab_json: bool,
    merges_txt: bool,
    chat_template: bool,
    custom_tokenizer_code: bool,
    tiktoken: bool,
}

/// Whether the input carries tiktoken rank files not picked up by the
/// resource pass (e.g. a `.tiktoken` extension the embedder does not glob).
fn has_tiktoken_ranks(input: &Path) -> Result<bool, PackError> {
    for entry in fs::read_dir(input)? {
        let name = entry?.file_name();
        let name = name.to_string_lossy();
        if name == "tiktoken.model" || name.ends_with(".tiktoken") {
            return Ok(true);
        }
    }
    Ok(false)
}

/// Problems a packed model will show at run time rather than at pack time.
fn resource_warnings(include_resources: bool, found: &FoundResources) -> Vec<String> {
    if !include_resources {
        return vec![
            "--no-resources: no tokenizer or chat template embedded; mantle run will need \
             --tokenizer-json and --chat-template"
                .into(),
        ];
    }
    let mut warnings = Vec::new();
    let has_tokenizer = found.tokenizer_json
        || found.tiktoken_model
        || found.tekken_json
        || (found.vocab_json && found.merges_txt);
    if !has_tokenizer {
        let mut message = String::from(
            "no tokenizer embedded (tokenizer.json, tiktoken.model, or vocab.json with \
             merges.txt); mantle run will need --tokenizer-json or --tiktoken-model",
        );
        if found.tiktoken && !found.tiktoken_model {
            message.push_str(
                ". The input has tiktoken ranks under a name the packer did not embed; \
                 pass --tiktoken-model <path>",
            );
        }
        warnings.push(message);
    }
    if !found.chat_template {
        warnings.push(
            "no chat template embedded; chat prompts will need --chat-template or \
             --no-template, and pack accepts --chat-template"
                .into(),
        );
    }
    if found.custom_tokenizer_code {
        warnings.push(
            "tokenizer_config.json names custom tokenizer code (auto_map); Mantle never \
             runs it, so tokenisation follows tokenizer.json alone and may differ from \
             the reference"
                .into(),
        );
    }
    warnings
}

/// Where the chat template comes from.
enum TemplateSource {
    /// `chat_template.jinja` beside the config, used only when the config
    /// has no template.
    Fill(PathBuf),
    /// `--chat-template`, which replaces the config's template.
    Replace(PathBuf),
}

/// Section 0x0107 from the audio codec directory (config.json and
/// model.safetensors). A missing directory is skipped; a partial or ambiguous
/// one is an error.
fn write_audio_tokenizer(
    w: &mut Writer<fs::File>,
    input: &Path,
    dir: Option<&Path>,
) -> Result<(), PackError> {
    let explicit = dir.is_some();
    let dir = match dir {
        Some(dir) => dir.to_path_buf(),
        None => discover_audio_tokenizer_dir(input)?,
    };
    let meta = match fs::metadata(&dir) {
        Ok(meta) => meta,
        Err(e) if e.kind() == io::ErrorKind::NotFound => return Ok(()),
        Err(e) => return Err(e.into()),
    };
    if !meta.is_dir() {
        return fail(format!(
            "mcf: pack: audio tokenizer path {} is not a directory",
            dir.display()
        ));
    }
    let root = if explicit {
        fs::canonicalize(&dir).ok()
    } else {
        fs::canonicalize(input).ok()
    };
    let read = |name: &str| {
        let candidate = dir.join(name);
        if let Some(root) = &root {
            let resolved = fs::canonicalize(&candidate)
                .map_err(|e| PackError(format!("mcf: pack: audio_tokenizer: {e}")))?;
            if !resolved.starts_with(root) {
                return fail(format!(
                    "mcf: pack: audio_tokenizer/{name} resolves outside directory via symlink"
                ));
            }
        }
        fs::read(&candidate).map_err(|e| PackError(format!("mcf: pack: audio_tokenizer: {e}")))
    };
    let (config, safetensors) = (read("config.json")?, read("model.safetensors")?);
    let blob = encode_audio_tokenizer_section(&config, &safetensors);
    w.write_section(SectionType::AUDIO_TOKENIZER, AUDIO_TOKENIZER_VERSION, &blob)?;
    eprintln!(
        "pack: wrote audio_tokenizer section 0x0107 (config {} bytes, safetensors {} bytes)",
        config.len(),
        safetensors.len()
    );
    Ok(())
}

fn discover_audio_tokenizer_dir(input: &Path) -> Result<PathBuf, PackError> {
    let conventional = input.join("audio_tokenizer");
    if conventional.exists() {
        return Ok(conventional);
    }
    let has_payload =
        |dir: &Path| dir.join("config.json").is_file() && dir.join("model.safetensors").is_file();
    let found = crate::companion::matching_subdirs(input, has_payload);
    match found.as_slice() {
        [] => Ok(conventional),
        [only] => Ok(only.clone()),
        many => {
            let names = many
                .iter()
                .map(|dir| dir.display().to_string())
                .collect::<Vec<_>>()
                .join(", ");
            fail(format!(
                "mcf: pack: multiple candidate audio tokenizer directories under {}: {names}; pass --audio-tokenizer-dir",
                input.display()
            ))
        }
    }
}

/// Reads the tokenizer config and adds the template: a `Fill` only when the
/// config has none, a `Replace` always. The original bytes are kept unless a
/// template is written.
fn tokenizer_config_with_template(
    cfg_path: &Path,
    template: &TemplateSource,
) -> Result<Vec<u8>, PackError> {
    let (template_path, replace) = match template {
        TemplateSource::Fill(path) => (path, false),
        TemplateSource::Replace(path) => (path, true),
    };
    if replace && !template_path.is_file() {
        return fail(format!(
            "mcf: chat template {} not found",
            template_path.display()
        ));
    }
    let raw = read_if_exists(cfg_path)?.unwrap_or_default();
    let mut map = if raw.is_empty() {
        serde_json::Map::new()
    } else {
        match serde_json::from_slice(&raw)
            .map_err(|e| PackError(format!("mcf: tokenizer_config.json: {e}")))?
        {
            serde_json::Value::Object(map) => map,
            _ => return fail("mcf: tokenizer_config.json: not a JSON object"),
        }
    };
    let template = read_if_exists(template_path)?
        .map(|bytes| String::from_utf8_lossy(&bytes).trim().to_string())
        .filter(|template| !template.is_empty());
    let has_template = map
        .get("chat_template")
        .and_then(serde_json::Value::as_str)
        .is_some_and(|existing| !existing.trim().is_empty());
    let Some(template) = template.filter(|_| replace || !has_template) else {
        return Ok(raw);
    };
    map.insert("chat_template".into(), template.into());
    eprintln!(
        "pack: embedded chat template from {}",
        template_path.display()
    );
    serde_json::to_vec(&map).map_err(|e| PackError(format!("mcf: tokenizer_config.json: {e}")))
}

/// Records the container's role and, for drafters, its architecture in
/// `MODEL_INFO`. The runtime must not have to infer this from filenames or
/// free-form architecture strings.
pub(crate) fn apply_model_role(info: &mut ModelInfo, config: &[u8]) -> Result<(), PackError> {
    info.set_model_role(ModelRole::Target);
    let Ok(serde_json::Value::Object(root)) = serde_json::from_slice(config) else {
        return Ok(());
    };
    let architectures: Vec<&str> = root
        .get("architectures")
        .and_then(serde_json::Value::as_array)
        .into_iter()
        .flatten()
        .filter_map(serde_json::Value::as_str)
        .collect();
    let is_sidecar = architectures
        .iter()
        .any(|arch| matches!(*arch, "DFlash2DraftModel" | "Qwen4DSpine2DraftModel"));
    if is_sidecar {
        let parsed = mantle_engine::parse_sidecar_config(config)
            .map_err(|err| PackError(format!("mcf: pack: sidecar config: {err}")))?;
        let Some(parsed) = parsed else {
            return Ok(());
        };
        let arch = match parsed.arch() {
            mantle_engine::SidecarArch::DFlash2 => DrafterArch::DFlash2,
            mantle_engine::SidecarArch::DSpine2 => DrafterArch::DSpine2,
        };
        info.set_model_role(ModelRole::Drafter);
        info.set_drafter_arch(arch);
    } else if architectures.contains(&"Qwen3DSparkModel") {
        info.set_model_role(ModelRole::Drafter);
        info.set_drafter_arch(DrafterArch::DSpark);
    }
    Ok(())
}

fn arch_from_model_type(model_type: &str) -> Arch {
    let lower = model_type.to_lowercase();
    if lower.contains("llama") {
        Arch::LLAMA
    } else if lower.contains("mistral") {
        Arch::MISTRAL
    } else if lower.contains("qwen") {
        Arch::QWEN
    } else if lower.contains("gemma") {
        Arch::GEMMA
    } else if lower.contains("smollm3") {
        Arch::SMOLLM3
    } else {
        Arch::UNKNOWN
    }
}

/// Reads `<input>/config.json` (falling back to `<input>/params.json`),
/// ignoring `--config-json`. `None` if neither is readable or valid.
fn model_info_from_hf_config(dir: &Path) -> Option<ModelInfo> {
    if let Ok(bytes) = fs::read(dir.join("config.json")) {
        let serde_json::Value::Object(m) = serde_json::from_slice(&bytes).ok()? else {
            return None;
        };
        let mut info = ModelInfo {
            model_name: dir_name(dir).unwrap_or_default(),
            ..ModelInfo::default()
        };
        if let Some(serde_json::Value::String(mt)) = m.get("model_type") {
            info.arch = arch_from_model_type(mt);
            info.extras
                .insert("hf.model_type".into(), ExtrasValue::Str(mt.clone()));
        }
        let read_u32 = |key: &str| -> u32 {
            match m.get(key).and_then(serde_json::Value::as_f64) {
                Some(t) if (0.0..=f64::from(u32::MAX)).contains(&t) => t as u32,
                _ => 0,
            }
        };
        info.vocab_size = read_u32("vocab_size");
        info.hidden_size = read_u32("hidden_size");
        info.layer_count = read_u32("num_hidden_layers");
        info.head_count = read_u32("num_attention_heads");
        info.head_count_kv = read_u32("num_key_value_heads");
        info.context_length = read_u32("max_position_embeddings");
        if let Some(serde_json::Value::Object(rope)) = m.get("rope_scaling")
            && !rope.is_empty()
        {
            info.extras
                .insert("hf.rope_scaling".into(), ExtrasValue::Str("present".into()));
        }
        if let Some(theta) = m.get("rope_theta").and_then(serde_json::Value::as_f64)
            && theta.is_finite()
            && theta.abs() <= f64::from(f32::MAX)
        {
            info.rope_freq_base = theta as f32;
        }
        info.extras
            .insert("hf.config_json_present".into(), ExtrasValue::U32(1));
        return Some(info);
    }

    let bytes = fs::read(dir.join("params.json")).ok()?;
    let cfg = mantle_engine::load_hf_config_bytes(&bytes).ok()?;
    let mut info = ModelInfo {
        model_name: dir_name(dir).unwrap_or_default(),
        ..ModelInfo::default()
    };
    if !cfg.model_type.is_empty() {
        info.arch = arch_from_model_type(&cfg.model_type);
        info.extras.insert(
            "hf.model_type".into(),
            ExtrasValue::Str(cfg.model_type.clone()),
        );
    }
    info.vocab_size = u32::try_from(cfg.vocab_size).unwrap_or(0);
    info.hidden_size = u32::try_from(cfg.hidden_size).unwrap_or(0);
    info.layer_count = u32::try_from(cfg.num_hidden_layers).unwrap_or(0);
    info.head_count = u32::try_from(cfg.num_attention_heads).unwrap_or(0);
    info.head_count_kv = u32::try_from(cfg.num_key_value_heads).unwrap_or(0);
    info.context_length = u32::try_from(cfg.max_position_embeddings).unwrap_or(0);
    if cfg.rope_scaling.is_some() {
        info.extras
            .insert("hf.rope_scaling".into(), ExtrasValue::Str("present".into()));
    }
    if cfg.rope_theta.is_finite()
        && cfg.rope_theta > 0.0
        && cfg.rope_theta.abs() <= f64::from(f32::MAX)
    {
        info.rope_freq_base = cfg.rope_theta as f32;
    }
    info.extras
        .insert("hf.config_json_present".into(), ExtrasValue::U32(1));
    Some(info)
}

fn safetensors_dtype(dtype: &str) -> Result<(DType, usize), String> {
    Ok(match dtype.to_ascii_uppercase().as_str() {
        "F32" => (DType::F32, 4),
        "F16" => (DType::F16, 2),
        "BF16" => (DType::BF16, 2),
        "F64" => (DType::F64, 8),
        "I8" => (DType::I8, 1),
        "U8" => (DType::U8, 1),
        "I16" => (DType::I16, 2),
        "U16" => (DType::U16, 2),
        "I32" => (DType::I32, 4),
        "U32" => (DType::U32, 4),
        "I64" => (DType::I64, 8),
        "U64" => (DType::U64, 8),
        _ => return Err(format!("unsupported safetensors dtype {dtype:?}")),
    })
}

fn shape_to_u64(shape: &[i64]) -> Result<(Vec<u64>, u64), String> {
    let mut n = 1u64;
    let mut out = Vec::with_capacity(shape.len());
    for &d in shape {
        if d <= 0 {
            return Err(format!("invalid dim {d}"));
        }
        n = n.checked_mul(d as u64).ok_or("tensor too large")?;
        out.push(d as u64);
    }
    Ok((out, n))
}

/// The element converter for a cast, or `None` if the input already has the
/// target type. Returns the bytes written into `out`.
fn cast_fn(input: &str, target: &str) -> Result<Option<Convert>, String> {
    let f: Convert = match (input.to_ascii_uppercase().as_str(), target) {
        ("BF16", "bf16") | ("F16", "f16") => return Ok(None),
        ("F32", "bf16") => |src, dst| map_f32(src, dst, |u| bf16_from_f32(f32::from_bits(u))),
        ("F32", "f16") => |src, dst| map_f32(src, dst, |u| float32_to_fp16(f32::from_bits(u))),
        ("F16", "bf16") => |src, dst| map_u16(src, dst, |u| bf16_from_f32(fp16_to_f32(u))),
        ("BF16", "f16") => |src, dst| map_u16(src, dst, |u| float32_to_fp16(bf16_to_f32(u))),
        _ => return Err(format!("cannot cast {input:?} to {target}")),
    };
    Ok(Some(f))
}

fn map_f32(src: &[u8], dst: &mut [u8], f: impl Fn(u32) -> u16) -> usize {
    for (i, b) in src.as_chunks::<4>().0.iter().enumerate() {
        let v = f(u32::from_le_bytes(*b));
        dst[i * 2..i * 2 + 2].copy_from_slice(&v.to_le_bytes());
    }
    src.len() / 2
}

fn map_u16(src: &[u8], dst: &mut [u8], f: impl Fn(u16) -> u16) -> usize {
    for (i, b) in src.as_chunks::<2>().0.iter().enumerate() {
        let v = f(u16::from_le_bytes(*b));
        dst[i * 2..i * 2 + 2].copy_from_slice(&v.to_le_bytes());
    }
    src.len()
}

/// A streaming 64-bit hash of a tensor's bytes, used only as a lookup key.
/// Matches are confirmed by comparing bytes.
#[derive(Default)]
struct WordHash {
    state: u64,
    carry: [u8; 8],
    carry_len: usize,
    len: u64,
}

impl WordHash {
    fn mix(&mut self, word: u64) {
        self.state = (self.state ^ word)
            .wrapping_mul(0x9E37_79B9_7F4A_7C15)
            .rotate_left(29);
    }

    fn update(&mut self, mut bytes: &[u8]) {
        self.len += bytes.len() as u64;
        if self.carry_len > 0 {
            let take = (8 - self.carry_len).min(bytes.len());
            self.carry[self.carry_len..self.carry_len + take].copy_from_slice(&bytes[..take]);
            self.carry_len += take;
            bytes = &bytes[take..];
            if self.carry_len < 8 {
                return;
            }
            self.mix(u64::from_le_bytes(self.carry));
            self.carry_len = 0;
        }
        let (words, rest) = bytes.as_chunks::<8>();
        for word in words {
            self.mix(u64::from_le_bytes(*word));
        }
        self.carry[..rest.len()].copy_from_slice(rest);
        self.carry_len = rest.len();
    }

    fn finish(mut self) -> u64 {
        if self.carry_len > 0 {
            let mut last = [0u8; 8];
            last[..self.carry_len].copy_from_slice(&self.carry[..self.carry_len]);
            self.mix(u64::from_le_bytes(last));
        }
        let len = self.len;
        self.mix(len);
        self.state
    }
}

/// Parses `NAME=PATH` for `--extra-weights`.
fn parse_named_path(raw: &str) -> Result<(String, PathBuf), String> {
    let (name, path) = raw
        .split_once('=')
        .ok_or_else(|| format!("expected NAME=PATH, got {raw:?}"))?;
    if name.is_empty()
        || !name
            .chars()
            .all(|c| c.is_ascii_alphanumeric() || c == '_' || c == '-')
    {
        return Err(format!("component name {name:?} must be [A-Za-z0-9_-]+"));
    }
    if path.is_empty() {
        return Err("component path is empty".into());
    }
    Ok((name.to_string(), PathBuf::from(path)))
}

pub(crate) fn copy_payload(
    dst: &mut SectionWriter<'_, fs::File>,
    mut offset: u64,
    size: u64,
    scratch: &mut Vec<u8>,
    mut read_at: impl FnMut(u64, &mut [u8]) -> mcf::Result<()>,
) -> mcf::Result<()> {
    let end = offset
        .checked_add(size)
        .ok_or(mcf::McfError::Corrupt("payload range overflow"))?;
    if scratch.is_empty() {
        scratch.resize(CHUNK, 0);
    }
    while offset < end {
        let n = (end - offset).min(scratch.len() as u64) as usize;
        read_at(offset, &mut scratch[..n])?;
        dst.write_all(&scratch[..n])?;
        offset += n as u64;
    }
    Ok(())
}

#[derive(Default)]
struct ExpertCounts {
    native: usize,
    dequantised: usize,
    nvfp4: usize,
    mxfp8: usize,
    mxfp4: usize,
}

#[derive(Default)]
struct BlockFp2dCounts {
    nvfp4: usize,
    mxfp8: usize,
}

impl BlockFp2dCounts {
    fn total(&self) -> usize {
        self.nvfp4 + self.mxfp8
    }
}

#[derive(Default)]
struct GlimmerQuantCounts {
    aq4_offset: usize,
    aq4_min: usize,
    q8: usize,
}

impl GlimmerQuantCounts {
    fn total(&self) -> usize {
        self.aq4_offset + self.aq4_min + self.q8
    }
}

enum GlimmerQuant {
    Aq4Offset { prefix: String },
    Aq4Min { prefix: String },
    Q8 { prefix: String },
}

fn glimmer_quant_import(st: &SafetensorsModel, name: &str) -> Option<GlimmerQuant> {
    if let Some(prefix) = name.strip_suffix(".weight_packed") {
        let packed = st.tensor(name)?;
        if !packed.info.dtype.eq_ignore_ascii_case("U8") || packed.info.shape.len() != 2 {
            return None;
        }
        let scale = st.tensor(&format!("{prefix}.weight_scale"))?;
        if !scale.info.dtype.eq_ignore_ascii_case("F16") || scale.info.shape.len() != 2 {
            return None;
        }
        if let Some(offset) = st.tensor(&format!("{prefix}.weight_offset"))
            && offset.info.dtype.eq_ignore_ascii_case("F16")
            && offset.info.shape == scale.info.shape
        {
            return Some(GlimmerQuant::Aq4Offset {
                prefix: prefix.to_string(),
            });
        }
        if let Some(min) = st.tensor(&format!("{prefix}.weight_min"))
            && min.info.dtype.eq_ignore_ascii_case("F16")
            && min.info.shape == scale.info.shape
        {
            return Some(GlimmerQuant::Aq4Min {
                prefix: prefix.to_string(),
            });
        }
        return None;
    }
    if let Some(prefix) = name.strip_suffix(".weight") {
        let weight = st.tensor(name)?;
        if !weight.info.dtype.eq_ignore_ascii_case("I8") || weight.info.shape.len() != 2 {
            return None;
        }
        let scale = st.tensor(&format!("{prefix}.weight_scale"))?;
        if !scale.info.dtype.eq_ignore_ascii_case("F16") || scale.info.shape.len() != 2 {
            return None;
        }
        return Some(GlimmerQuant::Q8 {
            prefix: prefix.to_string(),
        });
    }
    None
}

fn is_glimmer_quant_companion(st: &SafetensorsModel, name: &str) -> bool {
    for suffix in [".weight_scale", ".weight_offset", ".weight_min"] {
        if let Some(prefix) = name.strip_suffix(suffix) {
            return glimmer_quant_import(st, &format!("{prefix}.weight_packed")).is_some()
                || (suffix == ".weight_scale"
                    && glimmer_quant_import(st, &format!("{prefix}.weight")).is_some());
        }
    }
    false
}

fn read_f16_vec(tensor: &mcf::SafetensorsTensorRef) -> Result<Vec<u16>, String> {
    let raw = tensor.read_all().map_err(|e| e.to_string())?;
    if !raw.len().is_multiple_of(2) {
        return Err("odd byte count in F16 tensor".to_string());
    }
    Ok(raw
        .as_chunks::<2>()
        .0
        .iter()
        .map(|&b| u16::from_le_bytes(b))
        .collect())
}

struct TranscodedGlimmerTensor {
    name: String,
    dtype: DType,
    block_size: u16,
    payload: Vec<u8>,
    rows: usize,
    cols: usize,
}

fn transcode_glimmer_module(
    st: &SafetensorsModel,
    import: &GlimmerQuant,
) -> Result<TranscodedGlimmerTensor, String> {
    let require = |suffix: &str, prefix: &str| {
        let name = format!("{prefix}{suffix}");
        st.tensor(&name)
            .ok_or_else(|| format!("safetensors: tensor not found: {name}"))
    };
    match import {
        GlimmerQuant::Aq4Offset { prefix } | GlimmerQuant::Aq4Min { prefix } => {
            let (form, bias_suffix, group) = match import {
                GlimmerQuant::Aq4Offset { .. } => (AqForm::Offset, ".weight_offset", 256usize),
                GlimmerQuant::Aq4Min { .. } => (AqForm::Min, ".weight_min", 32usize),
                GlimmerQuant::Q8 { .. } => unreachable!(),
            };
            let packed_ref = require(".weight_packed", prefix)?;
            let scale_ref = require(".weight_scale", prefix)?;
            let bias_ref = require(bias_suffix, prefix)?;
            let rows = usize::try_from(packed_ref.info.shape[0])
                .map_err(|_| "aq4 rows overflow".to_string())?;
            let half_cols = usize::try_from(packed_ref.info.shape[1])
                .map_err(|_| "aq4 cols overflow".to_string())?;
            let cols = half_cols
                .checked_mul(2)
                .ok_or_else(|| "aq4 cols overflow".to_string())?;
            let want_scale_shape = [rows as i64, cols.div_ceil(group) as i64];
            if scale_ref.info.shape != want_scale_shape || bias_ref.info.shape != want_scale_shape {
                return Err(format!(
                    "aq4 scale/bias shape {:?} mismatch for [{rows}, {cols}] g={group}",
                    scale_ref.info.shape
                ));
            }
            let packed = packed_ref.read_all().map_err(|e| e.to_string())?;
            let scales = read_f16_vec(scale_ref)?;
            let bias = read_f16_vec(bias_ref)?;
            let dtype = aq_dtype(form);
            let payload = pack_aq_packed(dtype, &scales, &bias, &packed, rows, cols)
                .map_err(|e| e.to_string())?;
            Ok(TranscodedGlimmerTensor {
                name: format!("{prefix}.weight"),
                dtype,
                block_size: group as u16,
                payload,
                rows,
                cols,
            })
        }
        GlimmerQuant::Q8 { prefix } => {
            let weight_ref = require(".weight", prefix)?;
            let scale_ref = require(".weight_scale", prefix)?;
            let rows = usize::try_from(weight_ref.info.shape[0])
                .map_err(|_| "q8 rows overflow".to_string())?;
            let cols = usize::try_from(weight_ref.info.shape[1])
                .map_err(|_| "q8 cols overflow".to_string())?;
            if scale_ref.info.shape != [rows as i64, cols.div_ceil(32) as i64] {
                return Err(format!(
                    "q8 scale shape {:?} mismatch for [{rows}, {cols}]",
                    scale_ref.info.shape
                ));
            }
            let raw = weight_ref.read_all().map_err(|e| e.to_string())?;
            let codes: Vec<i8> = raw.into_iter().map(|b| b as i8).collect();
            let scales = read_f16_vec(scale_ref)?;
            let payload = pack_q8_packed(rows, cols, &codes, &scales).map_err(|e| e.to_string())?;
            Ok(TranscodedGlimmerTensor {
                name: format!("{prefix}.weight"),
                dtype: DType::Q8,
                block_size: 32,
                payload,
                rows,
                cols,
            })
        }
    }
}

/// An Inkling-2-Mini expert tensor and the companions its format needs.
struct ExpertImport<'a> {
    format: ExpertFormat,
    packed: &'a mcf::SafetensorsTensorRef,
    scale: &'a mcf::SafetensorsTensorRef,
    amax: Option<&'a mcf::SafetensorsTensorRef>,
    denominator: Option<&'a mcf::SafetensorsTensorRef>,
}

fn expert_import<'a>(st: &'a SafetensorsModel, name: &str) -> Option<ExpertImport<'a>> {
    if !name.contains(".mlp.experts.")
        || !(name.ends_with(".w13_weight") || name.ends_with(".w2_weight"))
    {
        return None;
    }
    let packed = st.tensor(name)?;
    let scale = st.tensor(&format!("{name}_scale"))?;
    let amax = st.tensor(&format!("{name}_amax"));
    let denominator = st.tensor(&format!("{name}_outer_scale_denominator"));
    let format = match (amax, denominator) {
        (Some(_), Some(_)) => ExpertFormat::NvFp4,
        (None, None)
            if packed.info.shape.len() == 3
                && packed.info.dtype.eq_ignore_ascii_case("F8_E4M3") =>
        {
            ExpertFormat::MxFp8
        }
        _ => return None,
    };
    Some(ExpertImport {
        format,
        packed,
        scale,
        amax,
        denominator,
    })
}

fn is_expert_companion(st: &SafetensorsModel, name: &str) -> bool {
    ["_scale", "_amax", "_outer_scale_denominator"]
        .into_iter()
        .any(|suffix| {
            name.strip_suffix(suffix)
                .is_some_and(|base| expert_import(st, base).is_some())
        })
}

/// Dequantises one stacked expert tensor to bf16 bytes.
fn dequantise_expert(import: &ExpertImport<'_>) -> Result<(DType, Vec<u64>, Vec<u8>), PackError> {
    let info = &import.packed.info;
    if info.shape.len() != 3 {
        return fail(format!(
            "mcf: expert tensor requires rank 3, got {:?}",
            info.shape
        ));
    }
    let (experts, rows, packed_cols) = (
        info.shape[0] as usize,
        info.shape[1] as usize,
        info.shape[2] as usize,
    );
    let cols = import.format.columns(packed_cols);
    let packed = import.packed.read_all()?;
    let scale = import.scale.read_all()?;
    let amax = import.amax.map(read_f32_tensor).transpose()?;
    let denominator = import
        .denominator
        .map(read_f32_tensor)
        .transpose()?
        .and_then(|v| v.first().copied())
        .unwrap_or(1.0);
    let mut out = vec![
        0u8;
        experts
            .checked_mul(rows)
            .and_then(|n| n.checked_mul(cols))
            .and_then(|n| n.checked_mul(2))
            .ok_or_else(|| PackError("mcf: expert tensor too large".into()))?
    ];
    let tensor = ExpertTensor {
        format: import.format,
        packed: &packed,
        scale: &scale,
        amax: amax.as_deref(),
        denominator,
        experts,
        rows,
        packed_cols,
    };
    dequantize_experts_to_bf16(&tensor, &mut out).map_err(|e| PackError(e.to_string()))?;
    Ok((
        DType::BF16,
        vec![experts as u64, rows as u64, cols as u64],
        out,
    ))
}

/// Assembles the native NVFP4/MXFP8 payload for one stacked expert tensor,
/// folding `amax / outer_scale_denominator` into the per-expert factors.
fn pack_expert_native(import: &ExpertImport<'_>) -> Result<(DType, Vec<u64>, Vec<u8>), PackError> {
    let info = &import.packed.info;
    if info.shape.len() != 3 {
        return fail(format!(
            "mcf: expert tensor requires rank 3, got {:?}",
            info.shape
        ));
    }
    let (experts, rows, packed_cols) = (
        info.shape[0] as usize,
        info.shape[1] as usize,
        info.shape[2] as usize,
    );
    let shape = vec![
        experts as u64,
        rows as u64,
        import.format.columns(packed_cols) as u64,
    ];
    let codes = import.packed.read_all()?;
    let scales = import.scale.read_all()?;
    let factors: Option<Vec<f32>> = match import.format {
        ExpertFormat::NvFp4 => {
            let amax = import
                .amax
                .ok_or_else(|| PackError("mcf: NVFP4 experts need amax".into()))
                .and_then(read_f32_tensor)?;
            let denominator = import
                .denominator
                .ok_or_else(|| {
                    PackError("mcf: NVFP4 experts need an outer scale denominator".into())
                })
                .and_then(read_f32_tensor)?
                .first()
                .copied()
                .ok_or_else(|| PackError("mcf: empty outer scale denominator".into()))?;
            Some(amax.iter().map(|a| a / denominator).collect())
        }
        ExpertFormat::MxFp8 | ExpertFormat::MxFp4 => None,
    };
    let payload = encode_native_experts(import.format, &shape, &codes, &scales, factors.as_deref())
        .map_err(|e| PackError(e.to_string()))?;
    let dtype = match import.format {
        ExpertFormat::NvFp4 => mcf::NVFP4,
        ExpertFormat::MxFp8 => mcf::MXFP8,
        ExpertFormat::MxFp4 => mcf::MXFP4,
    };
    Ok((dtype, shape, payload))
}

fn read_f32_tensor(tensor: &mcf::SafetensorsTensorRef) -> Result<Vec<f32>, PackError> {
    let bytes = tensor.read_all()?;
    if !bytes.len().is_multiple_of(4) {
        return fail("mcf: F32 companion tensor has a partial element".to_string());
    }
    Ok(bytes
        .as_chunks::<4>()
        .0
        .iter()
        .map(|b| f32::from_le_bytes(*b))
        .collect())
}

/// A generic rank-2 NVFP4 or MXFP8 weight tensor and its companion scales.
struct BlockFp2dImport<'a> {
    format: ExpertFormat,
    packed: &'a mcf::SafetensorsTensorRef,
    scale: &'a mcf::SafetensorsTensorRef,
    scale_2: Option<&'a mcf::SafetensorsTensorRef>,
}

fn block_fp_2d_import<'a>(st: &'a SafetensorsModel, name: &str) -> Option<BlockFp2dImport<'a>> {
    let packed = st.tensor(name)?;
    if packed.info.shape.len() != 2 {
        return None;
    }
    let scale = st.tensor(&format!("{name}_scale"))?;
    if scale.info.shape.len() != 2 {
        return None;
    }
    if packed.info.dtype.eq_ignore_ascii_case("F8_E4M3")
        && scale.info.dtype.eq_ignore_ascii_case("U8")
    {
        return Some(BlockFp2dImport {
            format: ExpertFormat::MxFp8,
            packed,
            scale,
            scale_2: None,
        });
    }
    if packed.info.dtype.eq_ignore_ascii_case("U8")
        && scale.info.dtype.eq_ignore_ascii_case("F8_E4M3")
    {
        let scale_2 = st.tensor(&format!("{name}_scale_2"))?;
        if scale_2.info.dtype.eq_ignore_ascii_case("F32") {
            return Some(BlockFp2dImport {
                format: ExpertFormat::NvFp4,
                packed,
                scale,
                scale_2: Some(scale_2),
            });
        }
    }
    None
}

fn is_block_fp_2d_companion(st: &SafetensorsModel, name: &str) -> bool {
    if let Some(base) = name.strip_suffix("_scale") {
        return block_fp_2d_import(st, base).is_some();
    }
    if let Some(base) = name.strip_suffix("_scale_2") {
        return matches!(
            block_fp_2d_import(st, base),
            Some(BlockFp2dImport {
                format: ExpertFormat::NvFp4,
                ..
            })
        );
    }
    false
}

struct ValidatedBlockFp2d {
    rows: usize,
    cols: usize,
    packed_cols: usize,
    scale_cols: usize,
    scale_2: f32,
    total_out_bytes: u64,
}

fn validate_block_fp_2d(import: &BlockFp2dImport<'_>) -> Result<ValidatedBlockFp2d, PackError> {
    let info = &import.packed.info;
    if info.shape.len() != 2 {
        return fail(format!(
            "2-D quantized tensor requires rank 2, got {:?}",
            info.shape
        ));
    }
    let rows = usize::try_from(info.shape[0])
        .map_err(|_| PackError("2-D quantized rows overflow".into()))?;
    let packed_cols = usize::try_from(info.shape[1])
        .map_err(|_| PackError("2-D quantized cols overflow".into()))?;
    if rows == 0 || packed_cols == 0 {
        return fail("2-D quantized tensor has an empty dimension");
    }
    let (cols, scale_cols, scale_2) = match import.format {
        ExpertFormat::MxFp8 => (packed_cols, packed_cols.div_ceil(MXFP8_BLOCK_SIZE), 1.0f32),
        ExpertFormat::MxFp4 => (
            packed_cols
                .checked_mul(2)
                .ok_or_else(|| PackError("MXFP4 cols overflow".into()))?,
            packed_cols.div_ceil(MXFP4_BLOCK_SIZE / 2),
            1.0f32,
        ),
        ExpertFormat::NvFp4 => {
            let cols = packed_cols
                .checked_mul(2)
                .ok_or_else(|| PackError("NVFP4 cols overflow".into()))?;
            let s2 = import
                .scale_2
                .ok_or_else(|| PackError("NVFP4 tensor missing _scale_2 companion".into()))?;
            if !s2.info.dtype.eq_ignore_ascii_case("F32")
                || !(s2.info.shape.is_empty() || s2.info.shape == [1])
                || s2.info.size() != 4
            {
                return fail(format!(
                    "NVFP4 _scale_2 must be scalar F32 ([] or [1]), got {} {:?}",
                    s2.info.dtype, s2.info.shape
                ));
            }
            let mut raw = [0u8; 4];
            s2.file.read_at(s2.info.start, &mut raw)?;
            let val = f32::from_le_bytes(raw);
            if !val.is_finite() {
                return fail("NVFP4 _scale_2 is not finite");
            }
            (cols, cols.div_ceil(NVFP4_BLOCK_SIZE), val)
        }
    };
    let want_scale_shape = [
        i64::try_from(rows).map_err(|_| PackError("rows overflow".into()))?,
        i64::try_from(scale_cols).map_err(|_| PackError("scale cols overflow".into()))?,
    ];
    if import.scale.info.shape != want_scale_shape {
        return fail(format!(
            "{} scale shape {:?} mismatch for [{rows}, {cols}] (want {want_scale_shape:?})",
            import.format.name(),
            import.scale.info.shape
        ));
    }
    let want_packed_bytes = (rows as u64)
        .checked_mul(packed_cols as u64)
        .ok_or_else(|| PackError("2-D quantized tensor too large".into()))?;
    if import.packed.info.size() != want_packed_bytes {
        return fail(format!(
            "{} packed size mismatch (want {want_packed_bytes} bytes, have {})",
            import.format.name(),
            import.packed.info.size()
        ));
    }
    let want_scale_bytes = (rows as u64)
        .checked_mul(scale_cols as u64)
        .ok_or_else(|| PackError("2-D quantized tensor too large".into()))?;
    if import.scale.info.size() != want_scale_bytes {
        return fail(format!(
            "{} scale size mismatch (want {want_scale_bytes} bytes, have {})",
            import.format.name(),
            import.scale.info.size()
        ));
    }
    let out_row_bytes = (cols as u64)
        .checked_mul(2)
        .ok_or_else(|| PackError("2-D quantized tensor too large".into()))?;
    let total_out_bytes = (rows as u64)
        .checked_mul(out_row_bytes)
        .ok_or_else(|| PackError("2-D quantized tensor too large".into()))?;
    Ok(ValidatedBlockFp2d {
        rows,
        cols,
        packed_cols,
        scale_cols,
        scale_2,
        total_out_bytes,
    })
}

const BLOCK_FP_2D_BATCH_BYTES: usize = 16 << 20;

/// Streams one validated rank-2 NVFP4 or MXFP8 tensor as little-endian bf16
/// rows into `td`, keeping peak buffer memory bounded for wide heads.
fn stream_dequantise_block_fp_2d(
    import: &BlockFp2dImport<'_>,
    spec: &ValidatedBlockFp2d,
    td: &mut SectionWriter<'_, fs::File>,
) -> Result<(), PackError> {
    let out_row_bytes = spec
        .cols
        .checked_mul(2)
        .ok_or_else(|| PackError("2-D quantized row too large".into()))?;
    let batch_rows = (BLOCK_FP_2D_BATCH_BYTES / out_row_bytes)
        .max(1)
        .min(spec.rows);
    let mut packed_buf = vec![0u8; batch_rows * spec.packed_cols];
    let mut scale_buf = vec![0u8; batch_rows * spec.scale_cols];
    let mut out_buf = vec![0u8; batch_rows * out_row_bytes];

    let mut row_start = 0usize;
    while row_start < spec.rows {
        let n = (spec.rows - row_start).min(batch_rows);
        let p_off = (row_start as u64) * (spec.packed_cols as u64);
        let s_off = (row_start as u64) * (spec.scale_cols as u64);
        let p_slice = &mut packed_buf[..n * spec.packed_cols];
        let s_slice = &mut scale_buf[..n * spec.scale_cols];
        let o_slice = &mut out_buf[..n * out_row_bytes];
        import
            .packed
            .file
            .read_at(import.packed.info.start + p_off, p_slice)?;
        import
            .scale
            .file
            .read_at(import.scale.info.start + s_off, s_slice)?;
        match import.format {
            ExpertFormat::MxFp8 => {
                dequantize_mxfp8_2d_to_bf16(p_slice, s_slice, n, spec.cols, o_slice)?;
            }
            ExpertFormat::MxFp4 => {
                dequantize_mxfp4_2d_to_bf16(p_slice, s_slice, n, spec.cols, o_slice)?;
            }
            ExpertFormat::NvFp4 => {
                dequantize_nvfp4_2d_to_bf16(
                    p_slice,
                    s_slice,
                    spec.scale_2,
                    n,
                    spec.packed_cols,
                    o_slice,
                )?;
            }
        }
        td.write_all(o_slice)?;
        row_start += n;
    }
    Ok(())
}

#[derive(Clone, Copy, PartialEq, Eq, Hash)]
struct DedupKey {
    sum: u64,
    dtype: DType,
    size: u64,
    rank: usize,
}

/// Finds an earlier tensor with the same key, shape and bytes; the first match
/// wins.
struct Deduper {
    file: fs::File,
    seen: HashMap<DedupKey, Vec<(u64, Vec<u64>, String)>>,
    a: Vec<u8>,
    b: Vec<u8>,
}

impl Deduper {
    fn new(file: fs::File) -> Self {
        Self {
            file,
            seen: HashMap::new(),
            a: vec![0u8; CHUNK / 2],
            b: vec![0u8; CHUNK / 2],
        }
    }

    fn find(
        &mut self,
        key: &DedupKey,
        shape: &[u64],
        new_off: u64,
    ) -> Result<Option<(u64, String)>, PackError> {
        let Some(candidates) = self.seen.get(key) else {
            return Ok(None);
        };
        for (offset, cand_shape, name) in candidates {
            if cand_shape.as_slice() != shape {
                continue;
            }
            if ranges_equal(
                &self.file,
                *offset,
                new_off,
                key.size,
                &mut self.a,
                &mut self.b,
            )? {
                return Ok(Some((*offset, name.clone())));
            }
        }
        Ok(None)
    }

    fn add(&mut self, key: DedupKey, offset: u64, shape: &[u64], name: &str) {
        self.seen
            .entry(key)
            .or_default()
            .push((offset, shape.to_vec(), name.to_string()));
    }
}

fn ranges_equal(
    file: &fs::File,
    a_off: u64,
    b_off: u64,
    size: u64,
    a: &mut [u8],
    b: &mut [u8],
) -> io::Result<bool> {
    let mut done = 0u64;
    while done < size {
        let n = (a.len() as u64).min(size - done) as usize;
        read_exact_at(file, a_off + done, &mut a[..n])?;
        read_exact_at(file, b_off + done, &mut b[..n])?;
        if a[..n] != b[..n] {
            return Ok(false);
        }
        done += n as u64;
    }
    Ok(true)
}

#[cfg(unix)]
fn read_exact_at(file: &fs::File, offset: u64, buf: &mut [u8]) -> io::Result<()> {
    use std::os::unix::fs::FileExt;
    file.read_exact_at(buf, offset)
}

#[cfg(windows)]
fn read_exact_at(file: &fs::File, mut offset: u64, mut buf: &mut [u8]) -> io::Result<()> {
    use std::os::windows::fs::FileExt;
    while !buf.is_empty() {
        let n = file.seek_read(buf, offset)?;
        if n == 0 {
            return Err(io::ErrorKind::UnexpectedEof.into());
        }
        buf = &mut buf[n..];
        offset += n as u64;
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn dir_name_cases() {
        assert_eq!(dir_name(Path::new("a/b")).as_deref(), Some("b"));
        assert_eq!(dir_name(Path::new("a/b/")).as_deref(), Some("b"));
        assert_eq!(dir_name(Path::new("/")), None);
        let cwd = std::env::current_dir().expect("cwd");
        let cwd_name = cwd
            .file_name()
            .map(|name| name.to_string_lossy().into_owned());
        assert_eq!(dir_name(Path::new(".")), cwd_name);

        assert_eq!(
            dir_name(Path::new(
                "/cache/hub/models--ibm-granite--granite-4.0-350m/snapshots/bd8a1497065c0d6ba1ef19af6b0d2b14bacf71c2"
            ))
            .as_deref(),
            Some("granite-4.0-350m")
        );
        assert_eq!(
            dir_name(Path::new(
                "/cache/hub/models--Qwen--Qwen3-0.6B/snapshots/0123456789abcdef0123456789abcdef01234567"
            ))
            .as_deref(),
            Some("Qwen3-0.6B")
        );
        assert_eq!(
            dir_name(Path::new(
                "/tmp/other/bd8a1497065c0d6ba1ef19af6b0d2b14bacf71c2"
            ))
            .as_deref(),
            Some("bd8a1497065c0d6ba1ef19af6b0d2b14bacf71c2")
        );
        assert_eq!(
            dir_name(Path::new(
                "/cache/hub/models--Qwen--Qwen3-0.6B/snapshots/main"
            ))
            .as_deref(),
            Some("main")
        );
        assert_eq!(
            dir_name(Path::new(
                "/cache/hub/models--/snapshots/0123456789abcdef0123456789abcdef01234567"
            ))
            .as_deref(),
            Some("0123456789abcdef0123456789abcdef01234567")
        );
    }

    #[test]
    fn word_hash_is_chunking_invariant() {
        let data: Vec<u8> = (0..1000u32).map(|i| (i * 31 % 251) as u8).collect();
        let mut whole = WordHash::default();
        whole.update(&data);
        let mut parts = WordHash::default();
        for chunk in data.chunks(13) {
            parts.update(chunk);
        }
        assert_eq!(whole.finish(), parts.finish());
        let mut other = WordHash::default();
        other.update(&data[..999]);
        let mut whole = WordHash::default();
        whole.update(&data);
        assert_ne!(whole.finish(), other.finish());
    }

    #[test]
    fn casts_match_the_reference_conversions() {
        let f = cast_fn("F32", "bf16").unwrap().unwrap();
        let src = 1.0f32.to_le_bytes();
        let mut dst = [0u8; 2];
        assert_eq!(f(&src, &mut dst), 2);
        assert_eq!(u16::from_le_bytes(dst), 0x3F80);
        assert!(cast_fn("BF16", "bf16").unwrap().is_none());
        assert!(cast_fn("I64", "f16").is_err());
    }

    /// With --dequant-experts, a stacked NVFP4 tensor and its companions pack
    /// as one bf16 tensor.
    #[test]
    fn expert_tensors_dequantise_and_drop_companions() {
        let dir = std::env::temp_dir().join(format!("mantle-pack-experts-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();
        let base = "model.layers.0.mlp.experts.w13_weight";
        // Two experts, one row, 16 values each: codes 0..15 in order.
        let mut codes = vec![0u8; 16];
        for (i, byte) in codes.iter_mut().enumerate() {
            *byte = (2 * i) as u8 | (((2 * i + 1) as u8) << 4);
        }
        let mut tensors: Vec<(&str, &str, Vec<u64>, &[u8])> = vec![
            (base, "U8", vec![2, 1, 8], &codes),
            (
                "model.layers.0.mlp.experts.w13_weight_scale",
                "F8_E4M3",
                vec![2, 1, 1],
                &[0x38, 0x38],
            ),
        ];
        let amax: Vec<u8> = [4.0f32, 8.0].iter().flat_map(|v| v.to_le_bytes()).collect();
        let denom: Vec<u8> = 2.0f32.to_le_bytes().to_vec();
        tensors.push((
            "model.layers.0.mlp.experts.w13_weight_amax",
            "F32",
            vec![2],
            &amax,
        ));
        tensors.push((
            "model.layers.0.mlp.experts.w13_weight_outer_scale_denominator",
            "F32",
            vec![1],
            &denom,
        ));
        let plain: [u8; 4] = [0x00, 0x3F, 0x00, 0x40];
        tensors.push(("plain", "BF16", vec![2], &plain));

        let mut entries = Vec::new();
        let mut data = Vec::new();
        for (name, dtype, shape, bytes) in &tensors {
            let start = data.len() as u64;
            data.extend_from_slice(bytes);
            entries.push(format!(
                "{:?}:{{\"dtype\":{dtype:?},\"shape\":{shape:?},\"data_offsets\":[{start},{}]}}",
                name,
                data.len() as u64
            ));
        }
        let header = format!("{{{}}}", entries.join(","));
        let mut file = (header.len() as u64).to_le_bytes().to_vec();
        file.extend_from_slice(header.as_bytes());
        file.extend_from_slice(&data);
        std::fs::write(dir.join("model.safetensors"), &file).unwrap();

        let output = dir.join("out.mcf");
        let options = PackOptions {
            input_dir: dir.clone(),
            model_path: dir.clone(),
            output: output.clone(),
            dedup: false,
            align: 64,
            cast: Cast::Keep,
            include_resources: true,
            dequant_experts: true,
            dequant_compressed_tensors: false,
            extra_weights: Vec::new(),
            progress_every: 50,
            resources: Resources::default(),
            audio_tokenizer_dir: None,
            include_integrity: true,
            source_repo: None,
            source_rev: None,
            model_name: None,
            split_size: None,
        };
        pack(&options).expect("pack");

        let mapped = mcf::File::map(&output).expect("map");
        let section = mapped
            .section(mcf::SectionType::TENSOR_INDEX)
            .expect("index section");
        let bytes = mapped.read_section(section).expect("read");
        let index = mcf::TensorIndex::parse(&bytes).expect("parse index");
        let entry = index.find(base).expect("expert tensor present");
        let entry = index.entry(entry).expect("entry");
        assert_eq!(entry.dtype, mcf::DType::BF16);
        assert_eq!(entry.data_size, 64);
        assert!(index.find(&format!("{base}_scale")).is_none());
        assert!(index.find(&format!("{base}_amax")).is_none());
        assert!(
            index
                .find(&format!("{base}_outer_scale_denominator"))
                .is_none()
        );
        // Read the first expert's 16 values from the mapping.
        let mut row = [0u8; 32];
        mapped.read_range_into(entry.data_off, &mut row).unwrap();
        let v = |i: usize| {
            f32::from_bits(u32::from(u16::from_le_bytes([row[i * 2], row[i * 2 + 1]])) << 16)
        };
        assert_eq!(v(0), 0.0);
        assert_eq!(v(1), 0.5 * 2.0);
        assert_eq!(v(15), -6.0 * 2.0);
        std::fs::remove_dir_all(&dir).ok();
    }

    pub(super) fn write_st(path: &std::path::Path, tensors: &[(&str, &str, Vec<u64>, Vec<u8>)]) {
        let mut entries = Vec::new();
        let mut data = Vec::new();
        for (name, dtype, shape, bytes) in tensors {
            let start = data.len() as u64;
            data.extend_from_slice(bytes);
            entries.push(format!(
                "{:?}:{{\"dtype\":{dtype:?},\"shape\":{shape:?},\"data_offsets\":[{start},{}]}}",
                name,
                data.len() as u64
            ));
        }
        let header = format!("{{{}}}", entries.join(","));
        let mut file = (header.len() as u64).to_le_bytes().to_vec();
        file.extend_from_slice(header.as_bytes());
        file.extend_from_slice(&data);
        std::fs::write(path, file).unwrap();
    }

    /// The same checkpoint in two differently named directories packs to
    /// identical bytes once `--name` is given, and differs without it.
    #[test]
    fn explicit_name_makes_output_independent_of_directory() {
        let root = std::env::temp_dir().join(format!("mantle-pack-name-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&root);
        let pack_from = |dir_name: &str, name: Option<&str>| {
            let dir = root.join(dir_name);
            std::fs::create_dir_all(&dir).unwrap();
            write_st(
                &dir.join("model.safetensors"),
                &[("w", "BF16", vec![2], vec![0, 63, 0, 64])],
            );
            std::fs::write(dir.join("config.json"), br#"{"model_type":"qwen3"}"#).unwrap();
            let output = root.join(format!("{dir_name}-{}.mcf", name.is_some()));
            let options = PackOptions {
                input_dir: dir.clone(),
                model_path: dir.join("model.safetensors"),
                output: output.clone(),
                dedup: false,
                align: 64,
                cast: Cast::Keep,
                include_resources: true,
                dequant_experts: false,
                dequant_compressed_tensors: false,
                extra_weights: Vec::new(),
                progress_every: 50,
                resources: Resources::default(),
                audio_tokenizer_dir: None,
                include_integrity: true,
                source_repo: None,
                source_rev: None,
                model_name: name.map(str::to_owned),
                split_size: None,
            };
            pack(&options).expect("pack");
            std::fs::read(&output).unwrap()
        };
        assert_ne!(pack_from("hf", None), pack_from("q35-08", None));
        assert_eq!(
            pack_from("hf", Some("Qwen3.5-0.8B")),
            pack_from("q35-08", Some("Qwen3.5-0.8B"))
        );
        std::fs::remove_dir_all(&root).ok();
    }

    /// Extra weights files add tensors under a prefix, not a section (ADR-013).
    #[test]
    fn extra_weights_join_under_a_prefix() {
        let dir = std::env::temp_dir().join(format!("mantle-pack-extra-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();
        write_st(
            &dir.join("model.safetensors"),
            &[("w", "BF16", vec![2], vec![0, 63, 0, 64])],
        );
        let extra: Vec<u8> = (0..CHUNK + 6).map(|i| (i % 251) as u8).collect();
        write_st(
            &dir.join("extra.safetensors"),
            &[
                ("x", "BF16", vec![2], vec![0, 63, 0, 63]),
                ("y", "U16", vec![(extra.len() / 2) as u64], extra.clone()),
            ],
        );
        let output = dir.join("out.mcf");
        let options = PackOptions {
            input_dir: dir.clone(),
            model_path: dir.join("model.safetensors"),
            output: output.clone(),
            dedup: false,
            align: 64,
            cast: Cast::F16,
            include_resources: true,
            dequant_experts: false,
            dequant_compressed_tensors: false,
            // Relative to `input_dir`.
            extra_weights: vec![("mtp".into(), PathBuf::from("extra.safetensors"))],
            progress_every: 50,
            resources: Resources::default(),
            audio_tokenizer_dir: None,
            include_integrity: true,
            source_repo: None,
            source_rev: None,
            model_name: None,
            split_size: None,
        };
        pack(&options).expect("pack");
        let mapped = mcf::File::map(&output).expect("map");
        let section = mapped
            .section(mcf::SectionType::TENSOR_INDEX)
            .expect("index");
        let bytes = mapped.read_section(section).expect("read");
        let index = mcf::TensorIndex::parse(&bytes).expect("parse");
        let id = index.find("mtp.x").expect("prefixed tensor");
        assert_eq!(index.entry(id).expect("entry").dtype, mcf::DType::BF16);
        assert_eq!(index.shape(id).expect("shape"), vec![2]);
        assert!(index.find("x").is_none());
        let y = index.find("mtp.y").expect("multi-chunk tensor");
        let entry = index.entry(y).unwrap();
        assert_eq!(entry.dtype, DType::U16);
        assert_eq!(entry.data_off % 64, 0);
        assert_eq!(index.tensor_data(&mapped, y).unwrap(), extra);
        std::fs::remove_dir_all(&dir).ok();
    }

    /// By default experts keep their published format (NVFP4 here), the header
    /// is v1.3, and the companions are folded in.
    #[test]
    fn expert_tensors_pack_natively_by_default() {
        let dir =
            std::env::temp_dir().join(format!("mantle-pack-experts-off-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();
        let base = "model.layers.0.mlp.experts.w2_weight";
        let codes = [0u8; 8];
        let mut tensors: Vec<(&str, &str, Vec<u64>, &[u8])> = vec![
            (base, "U8", vec![1, 1, 8], &codes),
            (
                "model.layers.0.mlp.experts.w2_weight_scale",
                "F8_E4M3",
                vec![1, 1, 1],
                &[0x38],
            ),
        ];
        let amax: Vec<u8> = 1.0f32.to_le_bytes().to_vec();
        let denom: Vec<u8> = 1.0f32.to_le_bytes().to_vec();
        tensors.push((
            "model.layers.0.mlp.experts.w2_weight_amax",
            "F32",
            vec![1],
            &amax,
        ));
        tensors.push((
            "model.layers.0.mlp.experts.w2_weight_outer_scale_denominator",
            "F32",
            vec![1],
            &denom,
        ));
        let mut entries = Vec::new();
        let mut data = Vec::new();
        for (name, dtype, shape, bytes) in &tensors {
            let start = data.len() as u64;
            data.extend_from_slice(bytes);
            entries.push(format!(
                "{:?}:{{\"dtype\":{dtype:?},\"shape\":{shape:?},\"data_offsets\":[{start},{}]}}",
                name,
                data.len() as u64
            ));
        }
        let header = format!("{{{}}}", entries.join(","));
        let mut file = (header.len() as u64).to_le_bytes().to_vec();
        file.extend_from_slice(header.as_bytes());
        file.extend_from_slice(&data);
        std::fs::write(dir.join("model.safetensors"), &file).unwrap();
        let output = dir.join("out.mcf");
        let options = PackOptions {
            input_dir: dir.clone(),
            model_path: dir.clone(),
            output: output.clone(),
            dedup: false,
            align: 64,
            cast: Cast::Keep,
            include_resources: true,
            dequant_experts: false,
            dequant_compressed_tensors: false,
            extra_weights: Vec::new(),
            progress_every: 50,
            resources: Resources::default(),
            audio_tokenizer_dir: None,
            include_integrity: true,
            source_repo: None,
            source_rev: None,
            model_name: None,
            split_size: None,
        };
        pack(&options).expect("pack");

        let file = std::fs::read(&output).unwrap();
        let header = mcf::Header::decode(&file[..mcf::HEADER_SIZE]).expect("header");
        assert_eq!(header.minor, 3, "a native expert file is v1.3");

        let mapped = mcf::File::map(&output).expect("map");
        let section = mapped
            .section(mcf::SectionType::TENSOR_INDEX)
            .expect("index section");
        let bytes = mapped.read_section(section).expect("read");
        let index = mcf::TensorIndex::parse(&bytes).expect("parse index");
        let id = index.find(base).expect("expert tensor present");
        let entry = index.entry(id).expect("entry");
        assert_eq!(entry.dtype, mcf::NVFP4);
        assert_eq!(index.shape(id).expect("shape"), vec![1, 1, 16]);
        assert!(index.find(&format!("{base}_scale")).is_none());

        let payload = mapped.read_range(entry.data_off, entry.data_size).unwrap();
        let layout =
            mcf::native_experts_layout(mcf::ExpertFormat::NvFp4, &[1, 1, 16], payload.len())
                .expect("layout");
        let mut out = vec![0u8; 16 * 2];
        mcf::decode_native_experts_to_bf16(&payload, &layout, &mut out).expect("decode");
        assert!(out.iter().all(|b| *b == 0), "zero codes decode to zero");
        std::fs::remove_dir_all(&dir).ok();
    }

    #[test]
    fn tokenizer_config_is_reencoded() {
        let dir = std::env::temp_dir().join(format!("mantle-pack-tok-{}", std::process::id()));
        fs::create_dir_all(&dir).unwrap();
        let cfg = dir.join("tokenizer_config.json");
        fs::write(&cfg, r#"{"z": 1.0, "a": "<s>"}"#).unwrap();
        let tpl = dir.join("chat_template.jinja");
        fs::write(&tpl, "  {{ x }}\n").unwrap();
        let fill = TemplateSource::Fill(tpl.clone());
        let out = tokenizer_config_with_template(&cfg, &fill).unwrap();
        let parsed: serde_json::Value = serde_json::from_slice(&out).unwrap();
        assert_eq!(
            parsed,
            serde_json::json!({"z": 1.0, "a": "<s>", "chat_template": "{{ x }}"})
        );
        // Without a template to add, the file is passed through unchanged.
        let original = br#"{ "a": 1 }"#;
        fs::write(&cfg, original).unwrap();
        fs::remove_file(&tpl).unwrap();
        assert_eq!(
            tokenizer_config_with_template(&cfg, &fill).unwrap(),
            original
        );
        fs::remove_dir_all(&dir).ok();
    }

    #[test]
    fn an_explicit_template_replaces_the_configs_and_must_exist() {
        let dir = std::env::temp_dir().join(format!("mantle-pack-tpl-{}", std::process::id()));
        let _ = fs::remove_dir_all(&dir);
        fs::create_dir_all(&dir).unwrap();
        let cfg = dir.join("tokenizer_config.json");
        fs::write(&cfg, r#"{"chat_template": "old"}"#).unwrap();
        let tpl = dir.join("chat.jinja");
        fs::write(&tpl, "new\n").unwrap();

        // A template beside the config only fills a gap.
        let kept = tokenizer_config_with_template(&cfg, &TemplateSource::Fill(tpl.clone()));
        assert_eq!(kept.unwrap(), br#"{"chat_template": "old"}"#);
        // --chat-template replaces it.
        let replaced =
            tokenizer_config_with_template(&cfg, &TemplateSource::Replace(tpl.clone())).unwrap();
        let parsed: serde_json::Value = serde_json::from_slice(&replaced).unwrap();
        assert_eq!(parsed, serde_json::json!({"chat_template": "new"}));
        // A missing explicit template is an error, not a silent skip.
        let missing = TemplateSource::Replace(dir.join("absent.jinja"));
        let err = tokenizer_config_with_template(&cfg, &missing).unwrap_err();
        assert!(err.to_string().contains("absent.jinja"), "{err}");
        fs::remove_dir_all(&dir).ok();
    }

    #[test]
    fn the_compat_tokenizer_directory_is_used_only_without_a_top_level_one() {
        let dir = std::env::temp_dir().join(format!("mantle-pack-compat-{}", std::process::id()));
        let _ = fs::remove_dir_all(&dir);
        fs::create_dir_all(dir.join("tokenizer-compat")).unwrap();
        let none = Resources::default();

        // Without a tokenizer.json in the fallback either, stay at the top.
        assert_eq!(tokenizer_dir(&dir, &none), dir);
        fs::write(dir.join("tokenizer-compat/tokenizer.json"), "{}").unwrap();
        assert_eq!(tokenizer_dir(&dir, &none), dir.join("tokenizer-compat"));
        // An explicit tokenizer.json keeps the rest at the top level.
        let explicit = Resources {
            tokenizer_json: Some(dir.join("elsewhere.json")),
            ..Resources::default()
        };
        assert_eq!(tokenizer_dir(&dir, &explicit), dir);
        // So does a top-level tokenizer.json.
        fs::write(dir.join("tokenizer.json"), "{}").unwrap();
        assert_eq!(tokenizer_dir(&dir, &none), dir);
        fs::remove_dir_all(&dir).ok();
    }

    #[test]
    fn tokenizer_dir_finds_a_unique_companion_directory() {
        let dir = std::env::temp_dir().join(format!("mantle-pack-tok-alt-{}", std::process::id()));
        let _ = fs::remove_dir_all(&dir);
        fs::create_dir_all(dir.join("hf-tokenizer")).unwrap();
        fs::write(dir.join("hf-tokenizer/tokenizer.json"), "{}").unwrap();
        let none = Resources::default();
        assert_eq!(tokenizer_dir(&dir, &none), dir.join("hf-tokenizer"));

        fs::create_dir_all(dir.join("other-tokenizer")).unwrap();
        fs::write(dir.join("other-tokenizer/tokenizer.json"), "{}").unwrap();
        assert_eq!(
            tokenizer_dir(&dir, &none),
            dir,
            "ambiguous fallback stays at the top"
        );
        fs::write(dir.join("tokenizer.json"), "{}").unwrap();
        assert_eq!(tokenizer_dir(&dir, &none), dir);
        fs::remove_dir_all(&dir).ok();
    }

    #[test]
    fn audio_tokenizer_directory_is_discovered_by_contents() {
        let dir = std::env::temp_dir().join(format!("mantle-pack-audio-{}", std::process::id()));
        let _ = fs::remove_dir_all(&dir);
        fs::create_dir_all(&dir).unwrap();
        assert_eq!(
            discover_audio_tokenizer_dir(&dir).expect("no directory"),
            dir.join("audio_tokenizer")
        );

        fs::create_dir_all(dir.join("audio_tokenizer")).unwrap();
        fs::write(dir.join("audio_tokenizer/config.json"), "{}").unwrap();
        fs::write(dir.join("audio_tokenizer/model.safetensors"), b"st").unwrap();
        let codec = dir.join("codec");
        fs::create_dir_all(&codec).unwrap();
        fs::write(codec.join("config.json"), "{}").unwrap();
        fs::write(codec.join("model.safetensors"), b"st").unwrap();
        assert_eq!(
            discover_audio_tokenizer_dir(&dir).expect("conventional wins"),
            dir.join("audio_tokenizer")
        );

        fs::remove_dir_all(dir.join("audio_tokenizer")).unwrap();
        assert_eq!(
            discover_audio_tokenizer_dir(&dir).expect("unique alternate"),
            codec
        );

        let speech = dir.join("speech");
        fs::create_dir_all(&speech).unwrap();
        fs::write(speech.join("config.json"), "{}").unwrap();
        fs::write(speech.join("model.safetensors"), b"st").unwrap();
        let err = discover_audio_tokenizer_dir(&dir).expect_err("ambiguous");
        assert!(err.to_string().contains("--audio-tokenizer-dir"), "{err}");
        fs::remove_dir_all(&dir).ok();
    }

    #[test]
    fn resource_warnings_name_what_a_run_will_miss() {
        let complete = FoundResources {
            tokenizer_json: true,
            chat_template: true,
            ..FoundResources::default()
        };
        assert!(resource_warnings(true, &complete).is_empty());
        // vocab.json with merges.txt is a complete tokenizer too.
        let bpe = FoundResources {
            vocab_json: true,
            merges_txt: true,
            chat_template: true,
            ..FoundResources::default()
        };
        assert!(resource_warnings(true, &bpe).is_empty());

        let bare = FoundResources {
            tiktoken: true,
            custom_tokenizer_code: true,
            vocab_json: true,
            ..FoundResources::default()
        };
        let warnings = resource_warnings(true, &bare);
        assert_eq!(warnings.len(), 3, "{warnings:?}");
        assert!(warnings[0].contains("no tokenizer") && warnings[0].contains("tiktoken"));
        assert!(warnings[1].contains("no chat template"));
        assert!(warnings[2].contains("auto_map"));

        let skipped = resource_warnings(false, &FoundResources::default());
        assert_eq!(skipped.len(), 1);
        assert!(skipped[0].contains("--no-resources"));
    }

    #[test]
    fn native_experts_enforce_64_byte_alignment_and_allow_multiples() {
        let dir =
            std::env::temp_dir().join(format!("mantle-pack-expert-align-{}", std::process::id()));
        let _ = fs::remove_dir_all(&dir);
        fs::create_dir_all(&dir).unwrap();

        let nv_base = "model.layers.0.mlp.experts.w2_weight";
        let mx_base = "model.layers.1.mlp.experts.w2_weight";
        write_st(
            &dir.join("model.safetensors"),
            &[
                (nv_base, "U8", vec![1, 1, 8], vec![0u8; 8]),
                (
                    &format!("{nv_base}_scale"),
                    "F8_E4M3",
                    vec![1, 1, 1],
                    vec![0x38],
                ),
                (
                    &format!("{nv_base}_amax"),
                    "F32",
                    vec![1],
                    1.0f32.to_le_bytes().to_vec(),
                ),
                (
                    &format!("{nv_base}_outer_scale_denominator"),
                    "F32",
                    vec![1],
                    1.0f32.to_le_bytes().to_vec(),
                ),
                (mx_base, "F8_E4M3", vec![1, 1, 32], vec![0x38u8; 32]),
                (
                    &format!("{mx_base}_scale"),
                    "U8",
                    vec![1, 1, 1],
                    vec![127u8],
                ),
            ],
        );

        let make_opts = |align: u64, out_name: &str| PackOptions {
            input_dir: dir.clone(),
            model_path: dir.clone(),
            output: dir.join(out_name),
            dedup: false,
            align,
            cast: Cast::Keep,
            include_resources: false,
            dequant_experts: false,
            dequant_compressed_tensors: false,
            extra_weights: Vec::new(),
            progress_every: 50,
            resources: Resources::default(),
            audio_tokenizer_dir: None,
            include_integrity: true,
            source_repo: None,
            source_rev: None,
            model_name: None,
            split_size: None,
        };

        // Unaligned values (8, 0 / --tensor-align 1, 96) must be rejected.
        for bad_align in [0u64, 8, 96] {
            let err = pack(&make_opts(bad_align, &format!("bad-{bad_align}.mcf")))
                .expect_err("misaligned native expert pack must fail");
            assert!(
                err.to_string().contains("64-byte"),
                "align={bad_align}: {err}"
            );
        }

        // 128-byte alignment is a valid multiple of 64: succeeds, sets
        // FLAG_TENSOR_DATA_ALIGNED64, raises minor to 3, and passes validation.
        let out_128 = dir.join("ok-128.mcf");
        pack(&make_opts(128, "ok-128.mcf")).expect("pack with align=128");
        let mapped = mcf::File::map(&out_128).expect("map");
        assert_eq!(mapped.header().minor, 3);
        assert_ne!(mapped.header().flags & FLAG_TENSOR_DATA_ALIGNED64, 0);
        let idx_sec = mapped
            .section(SectionType::TENSOR_INDEX)
            .expect("index section");
        let idx = mcf::TensorIndex::parse(mapped.section_data(idx_sec).expect("index bytes"))
            .expect("parse index");
        mcf::validate_tensor_store(&mapped, &idx).expect("validate_tensor_store passes");
        for name in [nv_base, mx_base] {
            let id = idx.find(name).expect("expert tensor");
            let entry = idx.entry(id).expect("entry");
            assert_eq!(entry.data_off % 128, 0, "{name} aligned to 128");
        }
        fs::remove_dir_all(&dir).ok();
    }

    /// Qwen-style layouts ship `tiktoken.model` at the model root while
    /// `tokenizer.json` lives in `tokenizer-compat/`. The packer must resolve
    /// `tiktoken.model` from the root, not from the tokenizer fallback dir.
    #[test]
    fn tiktoken_model_at_root_is_embedded_with_compat_tokenizer_dir() {
        let dir =
            std::env::temp_dir().join(format!("mantle-pack-tiktoken-root-{}", std::process::id()));
        let _ = fs::remove_dir_all(&dir);
        fs::create_dir_all(dir.join("tokenizer-compat")).unwrap();
        write_st(
            &dir.join("model.safetensors"),
            &[("w", "BF16", vec![2], vec![0, 63, 0, 64])],
        );
        fs::write(dir.join("config.json"), br#"{"model_type":"qwen3"}"#).unwrap();
        fs::write(dir.join("tiktoken.model"), b"IQ== 0\nIg== 1\n").unwrap();
        fs::write(dir.join("tokenizer-compat/tokenizer.json"), "{}").unwrap();

        let output = dir.join("out.mcf");
        let options = PackOptions {
            input_dir: dir.clone(),
            model_path: dir.join("model.safetensors"),
            output: output.clone(),
            dedup: false,
            align: 64,
            cast: Cast::Keep,
            include_resources: true,
            dequant_experts: false,
            dequant_compressed_tensors: false,
            extra_weights: Vec::new(),
            progress_every: 50,
            resources: Resources::default(),
            audio_tokenizer_dir: None,
            include_integrity: true,
            source_repo: None,
            source_rev: None,
            model_name: None,
            split_size: None,
        };
        pack(&options).expect("pack");
        let mapped = mcf::File::map(&output).expect("map");
        assert!(
            mapped.section(SectionType::TIKTOKEN_MODEL).is_some(),
            "TIKTOKEN_MODEL section must be embedded when tiktoken.model is at the model root"
        );
        assert!(
            mapped.section(SectionType::TOKENIZER_JSON).is_some(),
            "TOKENIZER_JSON section must be embedded from tokenizer-compat/"
        );
        fs::remove_dir_all(&dir).ok();
    }

    #[test]
    fn split_pack_quantize_model_file_and_catalog_round_trip() {
        let dir = std::env::temp_dir().join(format!("mantle-split-e2e-{}", std::process::id()));
        let _ = fs::remove_dir_all(&dir);
        let src = dir.join("hf");
        fs::create_dir_all(&src).unwrap();

        let t1: Vec<u8> = (0..64 * 32).map(|i| (i % 251) as u8).collect();
        let t2: Vec<u8> = (0..64 * 32).map(|i| ((i * 3) % 241) as u8).collect();
        let t3: Vec<u8> = (0..64 * 32).map(|i| ((i * 7) % 239) as u8).collect();
        write_st(
            &src.join("model.safetensors"),
            &[
                (
                    "model.layers.0.mlp.up_proj.weight",
                    "BF16",
                    vec![32, 32],
                    t1,
                ),
                (
                    "model.layers.1.mlp.up_proj.weight",
                    "BF16",
                    vec![32, 32],
                    t2,
                ),
                (
                    "model.layers.2.mlp.up_proj.weight",
                    "BF16",
                    vec![32, 32],
                    t3,
                ),
            ],
        );
        fs::write(src.join("config.json"), br#"{"model_type":"qwen3"}"#).unwrap();

        let single_out = dir.join("single.mcf");
        let make_opts = |out: PathBuf, split_size: Option<u64>| PackOptions {
            input_dir: src.clone(),
            model_path: src.join("model.safetensors"),
            output: out,
            dedup: false,
            align: 64,
            cast: Cast::Keep,
            include_resources: true,
            dequant_experts: false,
            dequant_compressed_tensors: false,
            extra_weights: Vec::new(),
            progress_every: 50,
            resources: Resources::default(),
            audio_tokenizer_dir: None,
            include_integrity: true,
            source_repo: None,
            source_rev: None,
            model_name: Some("demo".to_string()),
            split_size,
        };
        pack(&make_opts(single_out.clone(), None)).expect("single pack");

        let split_a_dir = dir.join("split_a");
        let split_b_dir = dir.join("split_b");
        fs::create_dir_all(&split_a_dir).unwrap();
        fs::create_dir_all(&split_b_dir).unwrap();
        let split_a = split_a_dir.join("demo.mcf");
        let split_b = split_b_dir.join("demo.mcf");
        pack(&make_opts(split_a.clone(), Some(2500))).expect("split pack a");
        pack(&make_opts(split_b.clone(), Some(2500))).expect("split pack b");

        let s0_a = split_a_dir.join("demo-00001-of-00003.mcf");
        let s1_a = split_a_dir.join("demo-00002-of-00003.mcf");
        let s2_a = split_a_dir.join("demo-00003-of-00003.mcf");
        assert!(s0_a.is_file() && s1_a.is_file() && s2_a.is_file());
        assert!(!split_a.exists());

        // Determinism: two split packs produce byte-identical shards.
        for name in [
            "demo-00001-of-00003.mcf",
            "demo-00002-of-00003.mcf",
            "demo-00003-of-00003.mcf",
        ] {
            assert_eq!(
                fs::read(split_a_dir.join(name)).unwrap(),
                fs::read(split_b_dir.join(name)).unwrap(),
                "non-deterministic shard {name}"
            );
        }

        // Verify full integrity on the split set.
        let set = mcf::ContainerSet::open(&s0_a).expect("open split set");
        assert!(set.is_split());
        assert_eq!(set.shard_count(), 3);
        let report = mcf::verify_container_set(&set, mcf::VerifyMode::Full).expect("verify split");
        assert_eq!(report.status, mcf::IntegrityStatus::VerifiedFull);

        // ModelFile::map reads every tensor byte-identically to single-file pack.
        let mf_single = mantle_engine::model::ModelFile::map(&single_out).expect("single mf");
        let mf_split = mantle_engine::model::ModelFile::map(&s0_a).expect("split mf");
        for t in mf_single.tensors() {
            assert_eq!(
                mf_split.bytes(&t.name).unwrap(),
                mf_single.bytes(&t.name).unwrap(),
                "mismatch for {}",
                t.name
            );
        }

        // Catalog & directory listing sees split model once with combined size.
        let listed = crate::paths::discover_mcf_models(&split_a_dir).expect("list");
        assert_eq!(listed, vec![s0_a.clone()]);
        let described = crate::catalog::describe(&s0_a);
        assert_eq!(described.name, "demo");
        let expected_total = fs::metadata(&s0_a).unwrap().len()
            + fs::metadata(&s1_a).unwrap().len()
            + fs::metadata(&s2_a).unwrap().len();
        assert_eq!(described.size, expected_total);

        // Quantize reads the split container and outputs a split quantized set.
        let q_dir = dir.join("quant_split");
        fs::create_dir_all(&q_dir).unwrap();
        crate::quantize::run(crate::quantize::QuantizeArgs {
            input_pos: None,
            input: Some(s0_a.clone()),
            output_pos: None,
            output: Some(q_dir.join("demo-q8.mcf")),
            method: "q8".to_string(),
            recipe: "uniform".to_string(),
            min_clip: None,
            max_clip: None,
            assignments: None,
            importance: None,
            calibration: None,
            damp: mcf::DEFAULT_DAMP,
            act_order: false,
            budget_bytes: None,
            no_integrity: false,
            tokenizer_dir: None,
            only: Vec::new(),
            split_size: Some(2500),
            budget: None,
            methods: None,
            calibrate: false,
            corpus: None,
            calib_text: None,
            calib_tokens: 1024,
            calib_chunk: 256,
            calib_rows: 64,
            backend: "cpu".to_string(),
            capture_precision: "source".to_string(),
            save_calibration: None,
            keep: Vec::new(),
            pin: Vec::new(),
            floor: Vec::new(),
            no_arch_defaults: false,
            compare: false,
            no_verify: false,
        })
        .expect("split quantize");
        let q_s0 = q_dir.join("demo-q8-00001-of-00002.mcf");
        let q_set = mcf::ContainerSet::open(&q_s0).expect("open quant split");
        assert_eq!(q_set.shard_count(), 2);
        let q_rep =
            mcf::verify_container_set(&q_set, mcf::VerifyMode::Full).expect("verify quant split");
        assert_eq!(q_rep.status, mcf::IntegrityStatus::VerifiedFull);

        fs::remove_dir_all(&dir).ok();
    }

    #[test]
    fn split_size_larger_than_data_falls_back_to_single_file() {
        let dir = std::env::temp_dir().join(format!("mantle-split-single-{}", std::process::id()));
        let _ = fs::remove_dir_all(&dir);
        fs::create_dir_all(&dir).unwrap();
        write_st(
            &dir.join("model.safetensors"),
            &[("w", "BF16", vec![2, 4], vec![0u8; 16])],
        );
        fs::write(dir.join("config.json"), br#"{"model_type":"qwen3"}"#).unwrap();

        let out = dir.join("single.mcf");
        pack(&PackOptions {
            input_dir: dir.clone(),
            model_path: dir.join("model.safetensors"),
            output: out.clone(),
            dedup: false,
            align: 64,
            cast: Cast::Keep,
            include_resources: true,
            dequant_experts: false,
            dequant_compressed_tensors: false,
            extra_weights: Vec::new(),
            progress_every: 50,
            resources: Resources::default(),
            audio_tokenizer_dir: None,
            include_integrity: true,
            source_repo: None,
            source_rev: None,
            model_name: None,
            split_size: Some(10 * 1024 * 1024),
        })
        .expect("pack");

        assert!(out.is_file());
        let file = mcf::File::open(&out).expect("open");
        assert!(file.section(SectionType::SPLIT_MANIFEST).is_none());
        assert!(file.header().minor < mcf::SPLIT_MIN_MINOR);
        fs::remove_dir_all(&dir).ok();
    }

    #[test]
    fn glimmer_packed_quant_imports_losslessly_across_all_three_schemes() {
        let dir = std::env::temp_dir().join(format!("mantle-glimmer-pack-{}", std::process::id()));
        let _ = fs::remove_dir_all(&dir);
        fs::create_dir_all(&dir).unwrap();

        let f16_bytes =
            |vals: &[u16]| -> Vec<u8> { vals.iter().flat_map(|v| v.to_le_bytes()).collect() };

        // 1) fractional_q4 -> aq4-256: [2, 256]
        let fq_rows = 2usize;
        let fq_cols = 256usize;
        let fq_packed: Vec<u8> = (0..fq_rows * (fq_cols / 2))
            .map(|i| (((i * 5) % 16) as u8) | ((((i * 7 + 3) % 16) as u8) << 4))
            .collect();
        let fq_scales = vec![float32_to_fp16(0.25), float32_to_fp16(0.5)];
        let fq_offsets = vec![float32_to_fp16(-7.5), float32_to_fp16(-6.25)];

        // 2) int4_affine -> aq4m-32: [2, 64]
        let aff_rows = 2usize;
        let aff_cols = 64usize;
        let aff_packed: Vec<u8> = (0..aff_rows * (aff_cols / 2))
            .map(|i| (((i * 3) % 16) as u8) | ((((i * 11 + 1) % 16) as u8) << 4))
            .collect();
        let aff_scales: Vec<u16> = (0..4)
            .map(|i| float32_to_fp16(0.1 * (i + 1) as f32))
            .collect();
        let aff_mins: Vec<u16> = (0..4)
            .map(|i| float32_to_fp16(-0.5 - 0.1 * i as f32))
            .collect();

        // 3) int8_symmetric -> q8: [2, 64]
        let q8_rows = 2usize;
        let q8_cols = 64usize;
        let q8_codes: Vec<u8> = (0..q8_rows * q8_cols)
            .map(|i| (((i % 255) as i32 - 127) as i8) as u8)
            .collect();
        let q8_scales: Vec<u16> = (0..4)
            .map(|i| float32_to_fp16(0.02 * (i + 1) as f32))
            .collect();

        // 4) BF16 norm
        let norm_bytes: Vec<u8> = [0.25f32, -0.5]
            .into_iter()
            .flat_map(|v| bf16_from_f32(v).to_le_bytes())
            .collect();

        write_st(
            &dir.join("model.safetensors"),
            &[
                (
                    "lm_head.weight_packed",
                    "U8",
                    vec![fq_rows as u64, (fq_cols / 2) as u64],
                    fq_packed.clone(),
                ),
                (
                    "lm_head.weight_scale",
                    "F16",
                    vec![fq_rows as u64, 1],
                    f16_bytes(&fq_scales),
                ),
                (
                    "lm_head.weight_offset",
                    "F16",
                    vec![fq_rows as u64, 1],
                    f16_bytes(&fq_offsets),
                ),
                (
                    "vision.q_proj.weight_packed",
                    "U8",
                    vec![aff_rows as u64, (aff_cols / 2) as u64],
                    aff_packed.clone(),
                ),
                (
                    "vision.q_proj.weight_scale",
                    "F16",
                    vec![aff_rows as u64, 2],
                    f16_bytes(&aff_scales),
                ),
                (
                    "vision.q_proj.weight_min",
                    "F16",
                    vec![aff_rows as u64, 2],
                    f16_bytes(&aff_mins),
                ),
                (
                    "vision.v_proj.weight",
                    "I8",
                    vec![q8_rows as u64, q8_cols as u64],
                    q8_codes.clone(),
                ),
                (
                    "vision.v_proj.weight_scale",
                    "F16",
                    vec![q8_rows as u64, 2],
                    f16_bytes(&q8_scales),
                ),
                (
                    "model.language_model.norm.weight",
                    "BF16",
                    vec![2],
                    norm_bytes,
                ),
            ],
        );
        fs::write(dir.join("config.json"), br#"{"model_type":"muse_glimmer"}"#).unwrap();

        let out = dir.join("glimmer.mcf");
        pack(&PackOptions {
            input_dir: dir.clone(),
            model_path: dir.join("model.safetensors"),
            output: out.clone(),
            dedup: false,
            align: 64,
            cast: Cast::Keep,
            include_resources: true,
            dequant_experts: false,
            dequant_compressed_tensors: false,
            extra_weights: Vec::new(),
            progress_every: 50,
            resources: Resources::default(),
            audio_tokenizer_dir: None,
            include_integrity: true,
            source_repo: None,
            source_rev: None,
            model_name: None,
            split_size: None,
        })
        .expect("pack glimmer");

        let mf = mantle_engine::model::ModelFile::map(&out).expect("map");
        assert_eq!(mf.tensor_count(), 4);
        assert_eq!(
            mf.tensor("lm_head.weight").unwrap().dtype,
            aq_dtype(AqForm::Offset)
        );
        assert_eq!(
            mf.tensor("vision.q_proj.weight").unwrap().dtype,
            aq_dtype(AqForm::Min)
        );
        assert_eq!(mf.tensor("vision.v_proj.weight").unwrap().dtype, DType::Q8);
        assert_eq!(
            mf.tensor("model.language_model.norm.weight").unwrap().dtype,
            DType::BF16
        );

        // Verify bit-exact decode against Glimmer's formulas.
        let lm_raw = mf.bytes("lm_head.weight").unwrap();
        let lm_layout =
            mcf::aq_payload_layout_for(&[fq_rows as u64, fq_cols as u64], aq_dtype(AqForm::Offset))
                .unwrap();
        let mut decoded = vec![0.0f32; fq_cols];
        for r in 0..fq_rows {
            mcf::decode_aq_row(lm_raw, &lm_layout, r, &mut decoded).unwrap();
            let s = fp16_to_f32(fq_scales[r]);
            let o = fp16_to_f32(fq_offsets[r]);
            for c in 0..fq_cols {
                let byte = fq_packed[r * (fq_cols / 2) + c / 2];
                let q = if c % 2 == 0 { byte & 0x0F } else { byte >> 4 };
                let want = (f32::from(q) + o) * s;
                assert_eq!(decoded[c], want, "aq4-256 r{r} c{c}");
            }
        }

        let vp_raw = mf.bytes("vision.q_proj.weight").unwrap();
        let vp_layout =
            mcf::aq_payload_layout_for(&[aff_rows as u64, aff_cols as u64], aq_dtype(AqForm::Min))
                .unwrap();
        let mut vp_dec = vec![0.0f32; aff_cols];
        for r in 0..aff_rows {
            mcf::decode_aq_row(vp_raw, &vp_layout, r, &mut vp_dec).unwrap();
            for c in 0..aff_cols {
                let g = c / 32;
                let s = fp16_to_f32(aff_scales[r * 2 + g]);
                let m = fp16_to_f32(aff_mins[r * 2 + g]);
                let byte = aff_packed[r * (aff_cols / 2) + c / 2];
                let q = if c % 2 == 0 { byte & 0x0F } else { byte >> 4 };
                let want = f32::from(q) * s + m;
                assert_eq!(vp_dec[c], want, "aq4m-32 r{r} c{c}");
            }
        }

        fs::remove_dir_all(&dir).ok();
    }

    #[test]
    fn dflash2_draft_model_fractional_q4_packs_to_aq4_256() {
        let dir = std::env::temp_dir().join(format!("mantle-dflash2-pack-{}", std::process::id()));
        let _ = fs::remove_dir_all(&dir);
        fs::create_dir_all(&dir).unwrap();

        let f16_bytes =
            |vals: &[u16]| -> Vec<u8> { vals.iter().flat_map(|v| v.to_le_bytes()).collect() };
        let bf16_bytes = |vals: &[f32]| -> Vec<u8> {
            vals.iter()
                .flat_map(|&v| bf16_from_f32(v).to_le_bytes())
                .collect()
        };
        let f32_bytes =
            |vals: &[f32]| -> Vec<u8> { vals.iter().flat_map(|v| v.to_le_bytes()).collect() };

        let rows = 4usize;
        let cols = 256usize;
        let packed: Vec<u8> = (0..rows * (cols / 2))
            .map(|i| (((i * 5 + 1) % 16) as u8) | ((((i * 3 + 7) % 16) as u8) << 4))
            .collect();
        let scales: Vec<u16> = (0..rows)
            .map(|r| float32_to_fp16(0.25 + 0.125 * r as f32))
            .collect();
        let offsets: Vec<u16> = (0..rows)
            .map(|r| float32_to_fp16(-7.5 + 0.25 * r as f32))
            .collect();

        let mut owned: Vec<(String, &'static str, Vec<u64>, Vec<u8>)> = Vec::new();
        for prefix in [
            "fc",
            "layers.0.self_attn.q_proj",
            "candidate_selector.hidden_projection",
        ] {
            owned.push((
                format!("{prefix}.weight_packed"),
                "U8",
                vec![rows as u64, (cols / 2) as u64],
                packed.clone(),
            ));
            owned.push((
                format!("{prefix}.weight_scale"),
                "F16",
                vec![rows as u64, 1],
                f16_bytes(&scales),
            ));
            owned.push((
                format!("{prefix}.weight_offset"),
                "F16",
                vec![rows as u64, 1],
                f16_bytes(&offsets),
            ));
        }
        owned.push((
            "hidden_norm.weight".to_string(),
            "BF16",
            vec![cols as u64],
            bf16_bytes(&vec![1.0f32; cols]),
        ));
        owned.push((
            "norm.weight".to_string(),
            "BF16",
            vec![cols as u64],
            bf16_bytes(&vec![1.0f32; cols]),
        ));
        owned.push((
            "layers.0.attention_conv.base_kernel".to_string(),
            "F32",
            vec![2, 2, cols as u64],
            f32_bytes(&vec![0.5f32; 4 * cols]),
        ));
        owned.push((
            "candidate_selector.predecessor_codebook".to_string(),
            "BF16",
            vec![16, 8],
            bf16_bytes(&vec![0.25f32; 16 * 8]),
        ));
        owned.push((
            "candidate_selector.successor_codebook".to_string(),
            "BF16",
            vec![16, 8],
            bf16_bytes(&vec![-0.25f32; 16 * 8]),
        ));
        let tensors: Vec<(&str, &str, Vec<u64>, Vec<u8>)> = owned
            .iter()
            .map(|(n, dt, sh, bytes)| (n.as_str(), *dt, sh.clone(), bytes.clone()))
            .collect();

        write_st(&dir.join("model.safetensors"), &tensors);
        let cfg_json = br#"{
  "architectures": ["DFlash2DraftModel"],
  "model_type": "dflash2",
  "hidden_size": 256,
  "vocab_size": 16,
  "draft_vocab_size": 16,
  "max_position_embeddings": 1024,
  "num_hidden_layers": 1,
  "intermediate_size": 512,
  "hidden_act": "silu",
  "rms_norm_eps": 1e-6,
  "num_attention_heads": 2,
  "num_key_value_heads": 1,
  "head_dim": 128,
  "block_size": 16,
  "mask_token_id": 0,
  "dflash_config": {
    "block_size": 16,
    "target_layer_ids": [1, 3, 5, 7],
    "mask_token_id": 0,
    "attention_mode": "zero_kv",
    "conv_kernel_size": 2,
    "conv_group_size": 128,
    "selector_rank": 8,
    "selector_top_k": 4
  }
}"#;
        fs::write(dir.join("config.json"), cfg_json).unwrap();
        let pqc_json = br#"{"quant_method":"fractional_q4","group_size":256}"#;
        fs::write(dir.join("packed_quant_config.json"), pqc_json).unwrap();

        let out = dir.join("dflash2.mcf");
        pack(&PackOptions {
            input_dir: dir.clone(),
            model_path: dir.join("model.safetensors"),
            output: out.clone(),
            dedup: false,
            align: 64,
            cast: Cast::Keep,
            include_resources: true,
            dequant_experts: false,
            dequant_compressed_tensors: false,
            extra_weights: Vec::new(),
            progress_every: 50,
            resources: Resources::default(),
            audio_tokenizer_dir: None,
            include_integrity: true,
            source_repo: None,
            source_rev: None,
            model_name: None,
            split_size: None,
        })
        .expect("pack dflash2 fractional_q4");

        let packed_file = mcf::File::open(&out).expect("open packed");
        let model_info = mcf::decode_model_info(
            &packed_file
                .read_metadata_section(SectionType::MODEL_INFO)
                .expect("read model info")
                .expect("model info section"),
        )
        .expect("decode model info");
        assert_eq!(model_info.model_role(), Some(ModelRole::Drafter));
        assert_eq!(model_info.drafter_arch(), Some(DrafterArch::DFlash2));

        let mf = mantle_engine::model::ModelFile::map(&out).expect("map");
        assert_eq!(mf.tensor_count(), 8);
        for weight_name in [
            "fc.weight",
            "layers.0.self_attn.q_proj.weight",
            "candidate_selector.hidden_projection.weight",
        ] {
            let t = mf.tensor(weight_name).expect(weight_name);
            assert_eq!(t.dtype, aq_dtype(AqForm::Offset));
            assert_eq!(t.shape, vec![rows, cols]);
        }
        assert!(mf.tensor("fc.weight_packed").is_none());
        assert!(mf.tensor("fc.weight_scale").is_none());
        assert!(mf.tensor("fc.weight_offset").is_none());
        assert_eq!(
            mf.tensor("layers.0.attention_conv.base_kernel")
                .unwrap()
                .dtype,
            DType::F32
        );
        assert_eq!(
            mf.tensor("candidate_selector.predecessor_codebook")
                .unwrap()
                .dtype,
            DType::BF16
        );

        let fc_raw = mf.bytes("fc.weight").unwrap();
        let fc_layout =
            mcf::aq_payload_layout_for(&[rows as u64, cols as u64], aq_dtype(AqForm::Offset))
                .unwrap();
        let mut decoded = vec![0.0f32; cols];
        for r in 0..rows {
            mcf::decode_aq_row(fc_raw, &fc_layout, r, &mut decoded).unwrap();
            let s = fp16_to_f32(scales[r]);
            let o = fp16_to_f32(offsets[r]);
            for c in 0..cols {
                let byte = packed[r * (cols / 2) + c / 2];
                let q = if c % 2 == 0 { byte & 0x0F } else { byte >> 4 };
                let want = (f32::from(q) + o) * s;
                assert_eq!(decoded[c], want, "dflash2 aq4-256 r{r} c{c}");
            }
        }

        let hf_bytes = mf
            .section_bytes(SectionType::HF_CONFIG_JSON)
            .expect("hf config");
        let parsed = mantle_engine::parse_sidecar_config(hf_bytes)
            .expect("parse sidecar config")
            .expect("dflash2 config");
        let mantle_engine::SidecarConfig::DFlash2(df) = parsed else {
            panic!("expected DFlash2 config");
        };
        assert_eq!(df.block_size, 16);

        let mcf_file = mcf::File::open(&out).expect("open mcf");
        let aux_pqc = mcf::read_aux_entry_bytes(&mcf_file, "packed_quant_config.json")
            .expect("read aux")
            .expect("packed_quant_config.json preserved");
        assert_eq!(aux_pqc, pqc_json);

        fs::remove_dir_all(&dir).ok();
    }

    fn processor_test_opts(input_dir: &Path, output: PathBuf) -> PackOptions {
        PackOptions {
            input_dir: input_dir.to_path_buf(),
            model_path: input_dir.join("model.safetensors"),
            output,
            dedup: false,
            align: 64,
            cast: Cast::Keep,
            include_resources: true,
            dequant_experts: false,
            dequant_compressed_tensors: false,
            extra_weights: Vec::new(),
            progress_every: 50,
            resources: Resources::default(),
            audio_tokenizer_dir: None,
            include_integrity: true,
            source_repo: None,
            source_rev: None,
            model_name: Some("proc-test".to_string()),
            split_size: None,
        }
    }

    fn pack_and_read_processor_section(dir: &Path, opts: &PackOptions) -> Vec<u8> {
        write_st(
            &dir.join("model.safetensors"),
            &[("w", "BF16", vec![2], vec![0, 63, 0, 64])],
        );
        pack(opts).expect("pack");
        let mapped = mcf::File::map(&opts.output).expect("map");
        let section = mapped
            .section(SectionType::PROCESSOR_CONFIG_JSON)
            .expect("ProcessorConfigJSON section");
        mapped.section_data(section).expect("section data").to_vec()
    }

    #[test]
    fn processor_config_merges_qwen35_split_preprocessor_files() {
        let dir =
            std::env::temp_dir().join(format!("mantle-pack-proc-qwen35-{}", std::process::id()));
        let _ = fs::remove_dir_all(&dir);
        fs::create_dir_all(&dir).unwrap();
        fs::write(dir.join("config.json"), br#"{"model_type":"qwen3_5"}"#).unwrap();
        fs::write(
            dir.join("preprocessor_config.json"),
            br#"{
                "size": {"longest_edge": 16777216, "shortest_edge": 65536},
                "patch_size": 16,
                "temporal_patch_size": 2,
                "merge_size": 2,
                "image_mean": [0.5, 0.5, 0.5],
                "image_std": [0.5, 0.5, 0.5],
                "processor_class": "Qwen3VLProcessor",
                "image_processor_type": "Qwen2VLImageProcessorFast"
            }"#,
        )
        .unwrap();
        fs::write(
            dir.join("video_preprocessor_config.json"),
            br#"{
                "size": {"longest_edge": 25165824, "shortest_edge": 4096},
                "patch_size": 16,
                "temporal_patch_size": 2,
                "merge_size": 2,
                "image_mean": [0.5, 0.5, 0.5],
                "image_std": [0.5, 0.5, 0.5],
                "processor_class": "Qwen3VLProcessor",
                "video_processor_type": "Qwen3VLVideoProcessor"
            }"#,
        )
        .unwrap();

        let opts = processor_test_opts(&dir, dir.join("out.mcf"));
        let raw = pack_and_read_processor_section(&dir, &opts);
        let parsed: serde_json::Value = serde_json::from_slice(&raw).expect("valid merged json");
        let img = &parsed["image_processor"];
        assert_eq!(img["patch_size"], 16);
        assert_eq!(img["merge_size"], 2);
        assert_eq!(img["temporal_patch_size"], 2);
        assert_eq!(img["size"]["shortest_edge"], 65536);
        assert_eq!(img["size"]["longest_edge"], 16777216);
        let vid = &parsed["video_processor"];
        assert_eq!(vid["size"]["shortest_edge"], 4096);
        assert_eq!(vid["size"]["longest_edge"], 25165824);
        assert_eq!(
            raw,
            serde_json::to_vec(&parsed).unwrap(),
            "merged JSON keys must be sorted deterministically"
        );
        fs::remove_dir_all(&dir).ok();
    }

    #[test]
    fn processor_config_merges_gemma3_and_preserves_existing_blocks() {
        let root =
            std::env::temp_dir().join(format!("mantle-pack-proc-gemma3-{}", std::process::id()));
        let _ = fs::remove_dir_all(&root);

        // Gemma 3 layout: minimal processor_config.json + preprocessor_config.json.
        let gemma_dir = root.join("gemma3");
        fs::create_dir_all(&gemma_dir).unwrap();
        fs::write(gemma_dir.join("config.json"), br#"{"model_type":"gemma3"}"#).unwrap();
        fs::write(
            gemma_dir.join("processor_config.json"),
            br#"{"image_seq_length": 256, "processor_class": "Gemma3Processor"}"#,
        )
        .unwrap();
        fs::write(
            gemma_dir.join("preprocessor_config.json"),
            br#"{
                "do_normalize": true,
                "resample": 2,
                "rescale_factor": 0.00392156862745098,
                "size": {"height": 896, "width": 896}
            }"#,
        )
        .unwrap();
        let gemma_raw = pack_and_read_processor_section(
            &gemma_dir,
            &processor_test_opts(&gemma_dir, root.join("gemma3.mcf")),
        );
        let gemma: serde_json::Value = serde_json::from_slice(&gemma_raw).expect("gemma3 json");
        assert_eq!(gemma["image_seq_length"], 256);
        assert_eq!(gemma["processor_class"], "Gemma3Processor");
        assert_eq!(gemma["image_processor"]["size"]["height"], 896);
        assert_eq!(gemma["image_processor"]["size"]["width"], 896);
        assert_eq!(gemma["image_processor"]["resample"], 2);
        assert_eq!(gemma["image_processor"]["do_normalize"], true);

        // Existing image_processor is never overwritten and keeps original bytes verbatim.
        let keep_dir = root.join("keep");
        fs::create_dir_all(&keep_dir).unwrap();
        let original = br#"{ "z_key": 1, "image_processor": { "patch_size": 14, "keep": true } }"#;
        fs::write(keep_dir.join("processor_config.json"), original).unwrap();
        fs::write(
            keep_dir.join("preprocessor_config.json"),
            br#"{"patch_size": 99}"#,
        )
        .unwrap();
        let kept_raw = pack_and_read_processor_section(
            &keep_dir,
            &processor_test_opts(&keep_dir, root.join("keep.mcf")),
        );
        assert_eq!(kept_raw, original);

        // Only processor_config.json present: raw bytes are preserved verbatim.
        let solo_dir = root.join("solo");
        fs::create_dir_all(&solo_dir).unwrap();
        let solo_original = br#"{ "b": 2, "a": 1 }"#;
        fs::write(solo_dir.join("processor_config.json"), solo_original).unwrap();
        let solo_raw = pack_and_read_processor_section(
            &solo_dir,
            &processor_test_opts(&solo_dir, root.join("solo.mcf")),
        );
        assert_eq!(solo_raw, solo_original);

        // Explicit --processor-config-json overrides directory merging.
        let override_dir = root.join("override");
        fs::create_dir_all(&override_dir).unwrap();
        let explicit_path = root.join("custom_proc.json");
        let explicit_bytes = br#"{"explicit": true}"#;
        fs::write(&explicit_path, explicit_bytes).unwrap();
        fs::write(
            override_dir.join("preprocessor_config.json"),
            br#"{"patch_size": 16}"#,
        )
        .unwrap();
        let mut override_opts = processor_test_opts(&override_dir, root.join("override.mcf"));
        override_opts.resources.processor_config_json = Some(explicit_path);
        assert_eq!(
            pack_and_read_processor_section(&override_dir, &override_opts),
            explicit_bytes
        );

        // A null image_processor is filled from preprocessor_config.json.
        let null_dir = root.join("null_img");
        fs::create_dir_all(&null_dir).unwrap();
        fs::write(
            null_dir.join("processor_config.json"),
            br#"{"image_processor": null, "keep": 1}"#,
        )
        .unwrap();
        fs::write(
            null_dir.join("preprocessor_config.json"),
            br#"{"patch_size": 16}"#,
        )
        .unwrap();
        let null_raw = pack_and_read_processor_section(
            &null_dir,
            &processor_test_opts(&null_dir, root.join("null.mcf")),
        );
        let null_val: serde_json::Value = serde_json::from_slice(&null_raw).unwrap();
        assert_eq!(null_val["keep"], 1);
        assert_eq!(null_val["image_processor"]["patch_size"], 16);

        fs::remove_dir_all(&root).ok();
    }

    #[test]
    fn processor_config_rejects_invalid_object_and_symlink_escape() {
        let root =
            std::env::temp_dir().join(format!("mantle-pack-proc-err-{}", std::process::id()));
        let _ = fs::remove_dir_all(&root);

        let bad_dir = root.join("bad");
        fs::create_dir_all(&bad_dir).unwrap();
        write_st(
            &bad_dir.join("model.safetensors"),
            &[("w", "BF16", vec![2], vec![0, 63, 0, 64])],
        );
        fs::write(bad_dir.join("processor_config.json"), br#"[1, 2, 3]"#).unwrap();
        fs::write(
            bad_dir.join("preprocessor_config.json"),
            br#"{"patch_size": 16}"#,
        )
        .unwrap();
        let err = pack(&processor_test_opts(&bad_dir, root.join("bad.mcf"))).unwrap_err();
        assert!(err.to_string().contains("not a JSON object"), "{err}");

        let bad_json_dir = root.join("bad_json");
        fs::create_dir_all(&bad_json_dir).unwrap();
        write_st(
            &bad_json_dir.join("model.safetensors"),
            &[("w", "BF16", vec![2], vec![0, 63, 0, 64])],
        );
        fs::write(bad_json_dir.join("processor_config.json"), b"{").unwrap();
        fs::write(
            bad_json_dir.join("preprocessor_config.json"),
            br#"{"patch_size": 16}"#,
        )
        .unwrap();
        let err = pack(&processor_test_opts(
            &bad_json_dir,
            root.join("bad_json.mcf"),
        ))
        .unwrap_err();
        assert!(err.to_string().contains("processor_config.json"), "{err}");

        #[cfg(unix)]
        {
            let sym_dir = root.join("sym");
            fs::create_dir_all(&sym_dir).unwrap();
            let outside = root.join("outside_preprocessor.json");
            fs::write(&outside, br#"{"patch_size": 16}"#).unwrap();
            write_st(
                &sym_dir.join("model.safetensors"),
                &[("w", "BF16", vec![2], vec![0, 63, 0, 64])],
            );
            std::os::unix::fs::symlink(&outside, sym_dir.join("preprocessor_config.json")).unwrap();
            let err = pack(&processor_test_opts(&sym_dir, root.join("sym.mcf"))).unwrap_err();
            assert!(err.to_string().contains("symlink"), "{err}");
        }

        fs::remove_dir_all(&root).ok();
    }

    #[test]
    fn params_json_fallback_populates_hf_config_and_model_info() {
        let dir =
            std::env::temp_dir().join(format!("mantle-pack-params-json-{}", std::process::id()));
        let _ = fs::remove_dir_all(&dir);
        fs::create_dir_all(&dir).unwrap();

        let params_raw = include_str!("../../testdata/mistral5/params-nano.json");
        fs::write(dir.join("params.json"), params_raw).unwrap();
        write_st(
            &dir.join("model.safetensors"),
            &[("w", "BF16", vec![2], vec![0, 63, 0, 64])],
        );

        let info = model_info_from_hf_config(&dir).expect("model_info from params.json");
        assert_eq!(info.arch, Arch::MISTRAL);
        assert_eq!(info.vocab_size, 262_144);
        assert_eq!(info.hidden_size, 3072);
        assert_eq!(info.layer_count, 40);
        assert_eq!(info.head_count, 16);
        assert_eq!(info.head_count_kv, 1);
        assert_eq!(info.context_length, 1_048_576);
        assert_eq!(info.rope_freq_base, 10_000.0);
        assert_eq!(
            info.extras.get("hf.model_type"),
            Some(&ExtrasValue::Str("mistral_large5".to_string()))
        );
        assert_eq!(
            info.extras.get("hf.config_json_present"),
            Some(&ExtrasValue::U32(1))
        );

        let out = dir.join("nano.mcf");
        let opts = processor_test_opts(&dir, out.clone());
        pack(&opts).expect("pack with params.json");

        let mapped = mcf::File::map(&out).expect("map packed mcf");
        let cfg_sec = mapped
            .section(SectionType::HF_CONFIG_JSON)
            .expect("HF_CONFIG_JSON section");
        let cfg_bytes = mapped.section_data(cfg_sec).expect("HF_CONFIG_JSON bytes");
        let parsed_cfg =
            mantle_engine::load_hf_config_bytes(cfg_bytes).expect("parse embedded params.json");
        assert_eq!(parsed_cfg.model_type, "mistral_large5");
        assert_eq!(parsed_cfg.num_hidden_layers, 40);

        let info_sec = mapped
            .section(SectionType::MODEL_INFO)
            .expect("MODEL_INFO section");
        let info_bytes = mapped.section_data(info_sec).expect("MODEL_INFO bytes");
        let mut expected_info = info;
        expected_info.model_name = "proc-test".to_string();
        expected_info.set_model_role(ModelRole::Target);
        assert_eq!(
            info_bytes,
            encode_model_info(&expected_info).expect("encode expected model_info")
        );

        fs::remove_dir_all(&dir).ok();
    }

    #[test]
    fn generic_2d_nvfp4_and_mxfp8_pack_to_bf16_and_drop_companions() {
        let dir = std::env::temp_dir().join(format!("mantle-pack-2d-fp-{}", std::process::id()));
        let _ = fs::remove_dir_all(&dir);
        fs::create_dir_all(&dir).unwrap();

        // 1) Name-agnostic MXFP8: lm_head.weight [2, 35] (non-multiple of 32).
        let mx_rows = 2usize;
        let mx_cols = 35usize;
        let mx_codes: Vec<u8> = (0..mx_rows * mx_cols)
            .map(|i| match i % 4 {
                0 => 0x38, // 1.0
                1 => 0xBC, // -1.5
                2 => 0x44, // 3.0
                _ => 0x28, // 0.25
            })
            .collect();
        let mx_scales = vec![127u8, 128, 126, 129]; // 1.0, 2.0, 0.5, 4.0

        // 2) NVFP4 with rank-0 scale_2 ([]): [2, 10] packed -> [2, 20] unpacked.
        let nv0_rows = 2usize;
        let nv0_pcols = 10usize;
        let nv0_cols = nv0_pcols * 2;
        let mut nv0_codes = vec![0u8; nv0_rows * nv0_pcols];
        for (i, slot) in nv0_codes.iter_mut().enumerate().take(8) {
            *slot = (2 * i) as u8 | (((2 * i + 1) as u8) << 4);
        }
        nv0_codes[8] = 2 | (13 << 4); // 1.0, -3.0
        nv0_codes[9] = 6 | (10 << 4); // 4.0, -1.0
        for i in 0..nv0_pcols {
            nv0_codes[nv0_pcols + i] = ((i % 7 + 1) as u8) | (((8 + (i % 7 + 1)) as u8) << 4);
        }
        let nv0_scales = vec![0x38u8, 0x40, 0x30, 0x48]; // 1.0, 2.0, 0.5, 4.0
        let nv0_scale2 = 0.25f32;

        // 3) NVFP4 with rank-1 scale_2 ([1]): [1, 8] packed -> [1, 16] unpacked.
        let nv1_codes: Vec<u8> = (0..8)
            .map(|i| (2 * i) as u8 | (((2 * i + 1) as u8) << 4))
            .collect();
        let nv1_scales = vec![0x40u8]; // 2.0
        let nv1_scale2 = 0.5f32;

        // 4) Plain BF16 and plain U8 (without companions) must pass through untouched.
        let plain_bf16 = [1.5f32, -2.0]
            .into_iter()
            .flat_map(|v| bf16_from_f32(v).to_le_bytes())
            .collect::<Vec<u8>>();
        let plain_u8 = vec![10u8, 20, 30, 40];

        write_st(
            &dir.join("model.safetensors"),
            &[
                (
                    "lm_head.weight",
                    "F8_E4M3",
                    vec![mx_rows as u64, mx_cols as u64],
                    mx_codes.clone(),
                ),
                (
                    "lm_head.weight_scale",
                    "U8",
                    vec![mx_rows as u64, 2],
                    mx_scales.clone(),
                ),
                (
                    "model.layers.0.mixer.a_proj.weight",
                    "U8",
                    vec![nv0_rows as u64, nv0_pcols as u64],
                    nv0_codes.clone(),
                ),
                (
                    "model.layers.0.mixer.a_proj.weight_scale",
                    "F8_E4M3",
                    vec![nv0_rows as u64, 2],
                    nv0_scales.clone(),
                ),
                (
                    "model.layers.0.mixer.a_proj.weight_scale_2",
                    "F32",
                    vec![],
                    nv0_scale2.to_le_bytes().to_vec(),
                ),
                (
                    "custom.head.proj.weight",
                    "U8",
                    vec![1, 8],
                    nv1_codes.clone(),
                ),
                (
                    "custom.head.proj.weight_scale",
                    "F8_E4M3",
                    vec![1, 1],
                    nv1_scales.clone(),
                ),
                (
                    "custom.head.proj.weight_scale_2",
                    "F32",
                    vec![1],
                    nv1_scale2.to_le_bytes().to_vec(),
                ),
                ("model.norm.weight", "BF16", vec![2], plain_bf16),
                ("raw.flags", "U8", vec![2, 2], plain_u8.clone()),
            ],
        );

        let out = dir.join("out.mcf");
        pack(&processor_test_opts(&dir, out.clone())).expect("pack 2-D nvfp4/mxfp8");

        let mapped = mcf::File::map(&out).expect("map");
        let report = mcf::verify_container(&mapped, mcf::VerifyMode::Full).expect("verify");
        assert_eq!(report.status, mcf::IntegrityStatus::VerifiedFull);

        let mf = mantle_engine::model::ModelFile::map(&out).expect("model file");
        assert_eq!(mf.tensor_count(), 5);
        for dropped in [
            "lm_head.weight_scale",
            "model.layers.0.mixer.a_proj.weight_scale",
            "model.layers.0.mixer.a_proj.weight_scale_2",
            "custom.head.proj.weight_scale",
            "custom.head.proj.weight_scale_2",
        ] {
            assert!(
                mf.tensor(dropped).is_none(),
                "companion {dropped} must be skipped"
            );
        }

        // Plain U8 stays U8 untouched.
        assert_eq!(mf.tensor("raw.flags").unwrap().dtype, DType::U8);
        assert_eq!(mf.bytes("raw.flags").unwrap(), plain_u8.as_slice());

        let read_bf16_vec = |name: &str| -> Vec<f32> {
            mf.bytes(name)
                .unwrap()
                .as_chunks::<2>()
                .0
                .iter()
                .map(|b| bf16_to_f32(u16::from_le_bytes(*b)))
                .collect()
        };

        // Check MXFP8 values + wrong-scale discrimination.
        let lm = mf.tensor("lm_head.weight").unwrap();
        assert_eq!(lm.dtype, DType::BF16);
        assert_eq!(lm.shape, vec![mx_rows, mx_cols]);
        let lm_vals = read_bf16_vec("lm_head.weight");
        let mut mx_wrong_scale_err = 0.0f32;
        for r in 0..mx_rows {
            for c in 0..mx_cols {
                let q = mcf::e4m3_to_f32(mx_codes[r * mx_cols + c]);
                let blk = c / MXFP8_BLOCK_SIZE;
                let want = bf16_to_f32(bf16_from_f32(q * mcf::e8m0_to_f32(mx_scales[r * 2 + blk])));
                let wrong = q * mcf::e8m0_to_f32(mx_scales[r * 2 + (1 - blk)]);
                assert_eq!(
                    lm_vals[r * mx_cols + c].to_bits(),
                    want.to_bits(),
                    "mx r{r} c{c}"
                );
                mx_wrong_scale_err =
                    mx_wrong_scale_err.max((lm_vals[r * mx_cols + c] - wrong).abs());
            }
        }
        assert!(mx_wrong_scale_err > 1.0, "MXFP8 scale discrimination");

        // Check NVFP4 (shape []) values + wrong nibble order & wrong scale_2 discrimination.
        let nv0 = mf.tensor("model.layers.0.mixer.a_proj.weight").unwrap();
        assert_eq!(nv0.dtype, DType::BF16);
        assert_eq!(nv0.shape, vec![nv0_rows, nv0_cols]);
        let nv0_vals = read_bf16_vec("model.layers.0.mixer.a_proj.weight");
        let mut swapped_nibble_err = 0.0f32;
        let mut missing_scale2_err = 0.0f32;
        for r in 0..nv0_rows {
            for c in 0..nv0_cols {
                let byte = nv0_codes[r * nv0_pcols + c / 2];
                let code = if c % 2 == 0 { byte & 0x0F } else { byte >> 4 };
                let swapped = if c % 2 == 0 { byte >> 4 } else { byte & 0x0F };
                let s = mcf::e4m3_to_f32(nv0_scales[r * 2 + c / NVFP4_BLOCK_SIZE]);
                let want = bf16_to_f32(bf16_from_f32(
                    mcf::E2M1_VALUES[usize::from(code)] * s * nv0_scale2,
                ));
                let got = nv0_vals[r * nv0_cols + c];
                assert_eq!(got.to_bits(), want.to_bits(), "nv0 r{r} c{c}");
                swapped_nibble_err = swapped_nibble_err
                    .max((got - mcf::E2M1_VALUES[usize::from(swapped)] * s * nv0_scale2).abs());
                missing_scale2_err =
                    missing_scale2_err.max((got - mcf::E2M1_VALUES[usize::from(code)] * s).abs());
            }
        }
        assert!(swapped_nibble_err > 1.0, "NVFP4 nibble discrimination");
        assert!(missing_scale2_err > 1.0, "NVFP4 scale_2 discrimination");

        // Check NVFP4 (shape [1]).
        let nv1 = mf.tensor("custom.head.proj.weight").unwrap();
        assert_eq!(nv1.dtype, DType::BF16);
        assert_eq!(nv1.shape, vec![1, 16]);
        let nv1_vals = read_bf16_vec("custom.head.proj.weight");
        for (c, &want_code) in mcf::E2M1_VALUES.iter().enumerate() {
            // scale = 2.0, scale_2 = 0.5 -> net scale 1.0.
            let want = bf16_to_f32(bf16_from_f32(want_code * 2.0 * nv1_scale2));
            assert_eq!(nv1_vals[c].to_bits(), want.to_bits(), "nv1 c{c}");
        }

        fs::remove_dir_all(&dir).ok();
    }

    #[test]
    fn generic_2d_nvfp4_and_mxfp8_reject_malformed_companions() {
        let root = std::env::temp_dir().join(format!("mantle-pack-2d-bad-{}", std::process::id()));
        let _ = fs::remove_dir_all(&root);

        let run_case = |tag: &str, tensors: &[(&str, &str, Vec<u64>, Vec<u8>)]| -> String {
            let dir = root.join(tag);
            fs::create_dir_all(&dir).unwrap();
            write_st(&dir.join("model.safetensors"), tensors);
            pack(&processor_test_opts(&dir, dir.join("out.mcf")))
                .expect_err(&format!("{tag} must fail"))
                .to_string()
        };

        // Bad MXFP8 scale shape.
        let err = run_case(
            "mx-scale-shape",
            &[
                ("w", "F8_E4M3", vec![2, 32], vec![0x38; 64]),
                ("w_scale", "U8", vec![2, 3], vec![127; 6]),
            ],
        );
        assert!(err.contains("MXFP8 scale shape"), "{err}");

        // Bad NVFP4 scale shape.
        let err = run_case(
            "nv-scale-shape",
            &[
                ("w", "U8", vec![2, 8], vec![0; 16]),
                ("w_scale", "F8_E4M3", vec![2, 2], vec![0x38; 4]),
                ("w_scale_2", "F32", vec![], 1.0f32.to_le_bytes().to_vec()),
            ],
        );
        assert!(err.contains("NVFP4 scale shape"), "{err}");

        // Non-scalar NVFP4 scale_2 ([2]).
        let err = run_case(
            "nv-scale2-vec",
            &[
                ("w", "U8", vec![1, 8], vec![0; 8]),
                ("w_scale", "F8_E4M3", vec![1, 1], vec![0x38]),
                (
                    "w_scale_2",
                    "F32",
                    vec![2],
                    [1.0f32, 2.0]
                        .into_iter()
                        .flat_map(f32::to_le_bytes)
                        .collect(),
                ),
            ],
        );
        assert!(err.contains("_scale_2 must be scalar F32"), "{err}");

        // Non-finite NVFP4 scale_2 (NaN).
        let err = run_case(
            "nv-scale2-nan",
            &[
                ("w", "U8", vec![1, 8], vec![0; 8]),
                ("w_scale", "F8_E4M3", vec![1, 1], vec![0x38]),
                ("w_scale_2", "F32", vec![], f32::NAN.to_le_bytes().to_vec()),
            ],
        );
        assert!(err.contains("not finite"), "{err}");

        fs::remove_dir_all(&root).ok();
    }

    #[test]
    fn generic_2d_coexists_with_rank3_inkling_experts() {
        let dir =
            std::env::temp_dir().join(format!("mantle-pack-2d-inkling-{}", std::process::id()));
        let _ = fs::remove_dir_all(&dir);
        fs::create_dir_all(&dir).unwrap();

        let exp_name = "model.layers.0.mlp.experts.w2_weight";
        let expert_like_2d = "model.layers.1.mlp.experts.0.w2_weight";
        let dense_nv = "model.layers.2.self_attn.q_proj.weight";

        write_st(
            &dir.join("model.safetensors"),
            &[
                // Rank-3 Inkling NVFP4 stacked expert -> packed natively as mcf::NVFP4 (v1.3).
                (exp_name, "U8", vec![1, 1, 8], vec![0x22; 8]),
                (
                    &format!("{exp_name}_scale"),
                    "F8_E4M3",
                    vec![1, 1, 1],
                    vec![0x38],
                ),
                (
                    &format!("{exp_name}_amax"),
                    "F32",
                    vec![1],
                    2.0f32.to_le_bytes().to_vec(),
                ),
                (
                    &format!("{exp_name}_outer_scale_denominator"),
                    "F32",
                    vec![1],
                    1.0f32.to_le_bytes().to_vec(),
                ),
                // Rank-2 MXFP8 even under an `.mlp.experts.*.w2_weight` name -> dequantised to BF16.
                (expert_like_2d, "F8_E4M3", vec![1, 32], vec![0x38; 32]),
                (
                    &format!("{expert_like_2d}_scale"),
                    "U8",
                    vec![1, 1],
                    vec![128],
                ),
                // Rank-2 NVFP4 -> dequantised to BF16.
                (dense_nv, "U8", vec![1, 8], vec![0x22; 8]),
                (
                    &format!("{dense_nv}_scale"),
                    "F8_E4M3",
                    vec![1, 1],
                    vec![0x38],
                ),
                (
                    &format!("{dense_nv}_scale_2"),
                    "F32",
                    vec![],
                    3.0f32.to_le_bytes().to_vec(),
                ),
            ],
        );

        let out = dir.join("mixed.mcf");
        pack(&processor_test_opts(&dir, out.clone())).expect("pack mixed rank-3 and rank-2");

        let mapped = mcf::File::map(&out).expect("map");
        assert_eq!(mapped.header().minor, 3);
        let mf = mantle_engine::model::ModelFile::map(&out).expect("model file");
        assert_eq!(mf.tensor_count(), 3);
        assert_eq!(mf.tensor(exp_name).unwrap().dtype, mcf::NVFP4);
        assert_eq!(mf.tensor(exp_name).unwrap().shape, vec![1, 1, 16]);
        assert_eq!(mf.tensor(expert_like_2d).unwrap().dtype, DType::BF16);
        assert_eq!(mf.tensor(expert_like_2d).unwrap().shape, vec![1, 32]);
        assert_eq!(mf.tensor(dense_nv).unwrap().dtype, DType::BF16);
        assert_eq!(mf.tensor(dense_nv).unwrap().shape, vec![1, 16]);

        let mx_vals: Vec<f32> = mf
            .bytes(expert_like_2d)
            .unwrap()
            .as_chunks::<2>()
            .0
            .iter()
            .map(|b| bf16_to_f32(u16::from_le_bytes(*b)))
            .collect();
        assert!(mx_vals.iter().all(|&v| v == 2.0));

        let nv_vals: Vec<f32> = mf
            .bytes(dense_nv)
            .unwrap()
            .as_chunks::<2>()
            .0
            .iter()
            .map(|b| bf16_to_f32(u16::from_le_bytes(*b)))
            .collect();
        assert!(nv_vals.iter().all(|&v| v == 3.0));

        fs::remove_dir_all(&dir).ok();
    }
}

struct UnstackedMxFp4Member<'a> {
    weight: &'a mcf::SafetensorsTensorRef,
    scale: &'a mcf::SafetensorsTensorRef,
}

struct UnstackedMxFp4Group<'a> {
    out_name: String,
    experts: usize,
    rows: usize,
    cols: usize,
    packed_cols: usize,
    scale_cols: usize,
    members: Vec<UnstackedMxFp4Member<'a>>,
}

struct UnstackedMxFp4Scan<'a> {
    groups: BTreeMap<String, UnstackedMxFp4Group<'a>>,
    skip_names: HashSet<String>,
}

fn parse_unstacked_mxfp4_weight_name(name: &str) -> Option<(&str, usize, &str)> {
    let stem = name.strip_suffix(".weight")?;
    let (prefix, rest) = stem.rsplit_once(".experts.")?;
    let (expert_str, proj) = rest.split_once('.')?;
    if proj.is_empty()
        || proj.contains('.')
        || expert_str.is_empty()
        || !expert_str.bytes().all(|b| b.is_ascii_digit())
    {
        return None;
    }
    let expert = expert_str.parse::<usize>().ok()?;
    Some((prefix, expert, proj))
}

fn collect_unstacked_mxfp4_groups<'a>(
    st: &'a SafetensorsModel,
) -> Result<UnstackedMxFp4Scan<'a>, PackError> {
    type CandidateMap<'b> =
        BTreeMap<usize, (&'b mcf::SafetensorsTensorRef, &'b mcf::SafetensorsTensorRef)>;
    let mut by_group: BTreeMap<(String, String), CandidateMap<'a>> = BTreeMap::new();
    for name in st.sorted_names() {
        let Some((prefix, expert, proj)) = parse_unstacked_mxfp4_weight_name(&name) else {
            continue;
        };
        let Some(weight) = st.tensor(&name) else {
            continue;
        };
        let scale_name = format!("{prefix}.experts.{expert}.{proj}.weight_scale");
        let Some(scale) = st.tensor(&scale_name) else {
            continue;
        };
        if !weight.info.dtype.eq_ignore_ascii_case("U8")
            || weight.info.shape.len() != 2
            || !scale.info.dtype.eq_ignore_ascii_case("U8")
            || scale.info.shape.len() != 2
        {
            continue;
        }
        let w_rows = usize::try_from(weight.info.shape[0])
            .map_err(|_| PackError(format!("mcf: pack: {name}: rows overflow")))?;
        let packed_cols = usize::try_from(weight.info.shape[1])
            .map_err(|_| PackError(format!("mcf: pack: {name}: cols overflow")))?;
        let s_rows = usize::try_from(scale.info.shape[0])
            .map_err(|_| PackError(format!("mcf: pack: {scale_name}: rows overflow")))?;
        let scale_cols = usize::try_from(scale.info.shape[1])
            .map_err(|_| PackError(format!("mcf: pack: {scale_name}: cols overflow")))?;
        if w_rows == 0
            || packed_cols == 0
            || w_rows != s_rows
            || packed_cols != scale_cols * (MXFP4_BLOCK_SIZE / 2)
        {
            continue;
        }
        by_group
            .entry((prefix.to_string(), proj.to_string()))
            .or_default()
            .insert(expert, (weight, scale));
    }

    let mut groups = BTreeMap::new();
    let mut skip_names = HashSet::new();
    for ((prefix, proj), map) in by_group {
        let experts = map.len();
        let out_name = format!("{prefix}.experts.{proj}.weight");
        if st.tensor(&out_name).is_some() {
            return fail(format!(
                "mcf: pack: stacked tensor {out_name} already exists alongside unstacked experts"
            ));
        }
        let first = map.get(&0).ok_or_else(|| {
            PackError(format!(
                "mcf: pack: {out_name}: unstacked MXFP4 experts must be indexed 0..{experts}"
            ))
        })?;
        let rows = first.0.info.shape[0] as usize;
        let packed_cols = first.0.info.shape[1] as usize;
        let scale_cols = first.1.info.shape[1] as usize;
        let cols = packed_cols * 2;
        let mut members = Vec::with_capacity(experts);
        for e in 0..experts {
            let Some(&(weight, scale)) = map.get(&e) else {
                return fail(format!(
                    "mcf: pack: {out_name}: missing expert {e} in 0..{experts}"
                ));
            };
            if weight.info.shape != [rows as i64, packed_cols as i64]
                || scale.info.shape != [rows as i64, scale_cols as i64]
            {
                return fail(format!(
                    "mcf: pack: {out_name}: expert {e} shape {:?}/{:?} mismatches expert 0",
                    weight.info.shape, scale.info.shape
                ));
            }
            if weight.info.size() != (rows * packed_cols) as u64
                || scale.info.size() != (rows * scale_cols) as u64
            {
                return fail(format!(
                    "mcf: pack: {out_name}: expert {e} byte size mismatch"
                ));
            }
            skip_names.insert(format!("{prefix}.experts.{e}.{proj}.weight"));
            skip_names.insert(format!("{prefix}.experts.{e}.{proj}.weight_scale"));
            members.push(UnstackedMxFp4Member { weight, scale });
        }
        groups.insert(
            out_name.clone(),
            UnstackedMxFp4Group {
                out_name,
                experts,
                rows,
                cols,
                packed_cols,
                scale_cols,
                members,
            },
        );
    }
    Ok(UnstackedMxFp4Scan { groups, skip_names })
}

fn unstacked_mxfp4_plan(
    group: &UnstackedMxFp4Group<'_>,
    opts: &PackOptions,
) -> Result<(u64, u64), PackError> {
    let shape = [group.experts as u64, group.rows as u64, group.cols as u64];
    if opts.dequant_experts {
        let total = (group.experts as u64)
            .checked_mul(group.rows as u64)
            .and_then(|n| n.checked_mul(group.cols as u64))
            .and_then(|n| n.checked_mul(2))
            .ok_or_else(|| PackError("mcf: pack: dequantised MXFP4 stack overflows".into()))?;
        Ok((opts.align, total))
    } else {
        let layout = native_experts_layout_for_shape(ExpertFormat::MxFp4, &shape)?;
        Ok((opts.align.max(64), layout.total_bytes))
    }
}

fn emit_unstacked_mxfp4_group(
    group: &UnstackedMxFp4Group<'_>,
    tracker: &mut SplitTracker,
    td: &mut SectionWriter<'_, fs::File>,
    opts: &PackOptions,
    experts_cnt: &mut ExpertCounts,
    records: &mut Vec<TensorIndexRecord>,
) -> Result<(), PackError> {
    let shape = vec![group.experts as u64, group.rows as u64, group.cols as u64];
    if opts.dequant_experts {
        experts_cnt.dequantised += 1;
        experts_cnt.mxfp4 += 1;
        let expert_bf16_bytes = (group.rows as u64)
            .checked_mul(group.cols as u64)
            .and_then(|n| n.checked_mul(2))
            .ok_or_else(|| PackError("mcf: pack: dequantised MXFP4 expert overflows".into()))?;
        let total_bytes = (group.experts as u64)
            .checked_mul(expert_bf16_bytes)
            .ok_or_else(|| PackError("mcf: pack: dequantised MXFP4 stack overflows".into()))?;
        if opts.align != 0 {
            td.align(opts.align)?;
        }
        let offset = td.current_abs_offset()?;
        let mut cbuf = vec![0u8; group.rows * group.packed_cols];
        let mut sbuf = vec![0u8; group.rows * group.scale_cols];
        let mut out_buf = vec![0u8; expert_bf16_bytes as usize];
        for member in &group.members {
            member
                .weight
                .file
                .read_at(member.weight.info.start, &mut cbuf)?;
            member
                .scale
                .file
                .read_at(member.scale.info.start, &mut sbuf)?;
            dequantize_mxfp4_2d_to_bf16(&cbuf, &sbuf, group.rows, group.cols, &mut out_buf)?;
            td.write_all(&out_buf)?;
        }
        tracker.record_tensor(DType::BF16);
        records.push(TensorIndexRecord {
            name: group.out_name.clone(),
            dtype: DType::BF16,
            shape,
            shard_index: tracker.current_shard(),
            data_off: offset,
            data_size: total_bytes,
        });
        return Ok(());
    }

    experts_cnt.native += 1;
    experts_cnt.mxfp4 += 1;
    let layout = native_experts_layout_for_shape(ExpertFormat::MxFp4, &shape)?;
    let align = opts.align.max(64);
    td.align(align)?;
    let offset = td.current_abs_offset()?;
    let mut sbuf = vec![0u8; group.rows * group.scale_cols];
    for member in &group.members {
        member
            .scale
            .file
            .read_at(member.scale.info.start, &mut sbuf)?;
        td.write_all(&sbuf)?;
    }
    let pad = (layout.codes_off - layout.scales_len) as usize;
    if pad > 0 {
        td.write_all(&vec![0u8; pad])?;
    }
    let mut cbuf = vec![0u8; group.rows * group.packed_cols];
    for member in &group.members {
        member
            .weight
            .file
            .read_at(member.weight.info.start, &mut cbuf)?;
        td.write_all(&cbuf)?;
    }
    tracker.record_tensor(DType::MXFP4);
    records.push(TensorIndexRecord {
        name: group.out_name.clone(),
        dtype: DType::MXFP4,
        shape,
        shard_index: tracker.current_shard(),
        data_off: offset,
        data_size: layout.total_bytes,
    });
    Ok(())
}

enum QscaleAction<'a> {
    None,
    SkipUnquantized,
    SkipFp8Companion,
    DequantFp8 {
        weight: &'a mcf::SafetensorsTensorRef,
        qscale: &'a mcf::SafetensorsTensorRef,
    },
}

fn classify_qscale_tensor<'a>(st: &'a SafetensorsModel, name: &str) -> QscaleAction<'a> {
    if let Some(base) = name.strip_suffix(".qscale_weight")
        && let Some(sibling) = st.tensor(&format!("{base}.weight"))
    {
        if sibling.info.dtype.eq_ignore_ascii_case("F8_E4M3") && sibling.info.shape.len() == 2 {
            return QscaleAction::SkipFp8Companion;
        }
        if matches!(
            sibling.info.dtype.to_ascii_uppercase().as_str(),
            "BF16" | "F16" | "F32"
        ) {
            return QscaleAction::SkipUnquantized;
        }
    }
    if let Some(base) = name.strip_suffix(".weight")
        && let (Some(weight), Some(qscale)) =
            (st.tensor(name), st.tensor(&format!("{base}.qscale_weight")))
        && weight.info.dtype.eq_ignore_ascii_case("F8_E4M3")
        && weight.info.shape.len() == 2
        && qscale.info.dtype.eq_ignore_ascii_case("F32")
        && qscale.info.shape.len() == 2
    {
        return QscaleAction::DequantFp8 { weight, qscale };
    }
    QscaleAction::None
}

#[allow(clippy::too_many_arguments)]
fn stream_dequant_fp8_qscale(
    name: &str,
    weight: &mcf::SafetensorsTensorRef,
    qscale: &mcf::SafetensorsTensorRef,
    tracker: &mut SplitTracker,
    td: &mut SectionWriter<'_, fs::File>,
    opts: &PackOptions,
    records: &mut Vec<TensorIndexRecord>,
) -> Result<(), PackError> {
    let rows = usize::try_from(weight.info.shape[0])
        .map_err(|_| PackError(format!("mcf: pack: {name}: rows overflow")))?;
    let cols = usize::try_from(weight.info.shape[1])
        .map_err(|_| PackError(format!("mcf: pack: {name}: cols overflow")))?;
    let qcols = usize::try_from(qscale.info.shape[1])
        .map_err(|_| PackError(format!("mcf: pack: {name}: qscale cols overflow")))?;
    if qscale.info.shape[0] as usize != rows || !cols.is_multiple_of(32) || qcols != cols / 32 {
        return fail(format!(
            "mcf: pack: {name}: F8_E4M3 [{rows}, {cols}] incompatible with .qscale_weight {:?}",
            qscale.info.shape
        ));
    }
    let out_bytes = (rows as u64)
        .checked_mul(cols as u64)
        .and_then(|n| n.checked_mul(2))
        .ok_or_else(|| PackError(format!("mcf: pack: {name}: bf16 size overflows")))?;
    if opts.align != 0 {
        td.align(opts.align)?;
    }
    let offset = td.current_abs_offset()?;
    let row_e4m3 = weight.read_all()?;
    let row_qscale = read_f32_tensor(qscale)?;
    let mut bf16_row = vec![0u8; cols * 2];
    for r in 0..rows {
        let e4_slice = &row_e4m3[r * cols..(r + 1) * cols];
        let s_slice = &row_qscale[r * qcols..(r + 1) * qcols];
        for (c, &raw_fp8) in e4_slice.iter().enumerate() {
            let val = e4m3_to_f32(raw_fp8) * s_slice[c / 32];
            bf16_row[c * 2..c * 2 + 2].copy_from_slice(&bf16_from_f32(val).to_le_bytes());
        }
        td.write_all(&bf16_row)?;
    }
    tracker.record_tensor(DType::BF16);
    records.push(TensorIndexRecord {
        name: name.to_string(),
        dtype: DType::BF16,
        shape: vec![rows as u64, cols as u64],
        shard_index: tracker.current_shard(),
        data_off: offset,
        data_size: out_bytes,
    });
    Ok(())
}

#[cfg(test)]
mod nemochonk_tests {
    use super::*;
    use mcf::bf16_from_f32;

    #[test]
    fn nemochonk_consolidated_mxfp4_qscale_and_tekken_pack_and_load() {
        let dir =
            std::env::temp_dir().join(format!("mantle-pack-nemochonk-{}", std::process::id()));
        let _ = fs::remove_dir_all(&dir);
        fs::create_dir_all(&dir).unwrap();

        let bf16_bytes = |n: usize, val: f32| -> Vec<u8> {
            let u = bf16_from_f32(val);
            let mut v = Vec::with_capacity(n * 2);
            for _ in 0..n {
                v.extend_from_slice(&u.to_le_bytes());
            }
            v
        };
        let f32_bytes =
            |vals: &[f32]| -> Vec<u8> { vals.iter().flat_map(|x| x.to_le_bytes()).collect() };

        let dim = 64usize;
        let hidden_dim = 128usize;
        let vocab = 260usize;
        let head_dim = 32usize;
        let n_heads = 2usize;
        let n_kv_heads = 1usize;
        let streams = 2usize;
        let num_experts = 4usize;
        let expert_hidden = 64usize;
        let latent = 64usize;
        let gdp_heads = 2usize;
        let gdp_dk = 32usize;
        let gdp_dv = 32usize;
        let gdp_h = 2usize;
        let conv_k = 4usize;

        let params = format!(
            r#"{{
  "dim": {dim},
  "n_layers": 3,
  "head_dim": {head_dim},
  "hidden_dim": {hidden_dim},
  "n_heads": {n_heads},
  "n_kv_heads": {n_kv_heads},
  "rope_theta": 10000.0,
  "norm_eps": 1e-05,
  "vocab_size": {vocab},
  "tied_embeddings": false,
  "max_position_embeddings": 32,
  "nope": "nope",
  "dsa": {{ "topk": 4, "n_heads": 2, "head_dim": 32, "rope_head_dim": 0, "match_nope": true, "norm_eps": 1e-06, "sharing": "off" }},
  "moe": {{
    "num_experts": {num_experts},
    "num_experts_per_tok": 2,
    "num_expert_groups": 1,
    "num_expert_groups_per_tok": 1,
    "routed_scale": 2.5,
    "expert_hidden_dim": {expert_hidden},
    "num_shared_experts": 1,
    "expert_latent_dim": {latent},
    "expert_latent_rms_norm": true,
    "shortcut_moe_pos1": true,
    "renorm_strategy": "NORMALIZED_SIGMOID",
    "use_load_balancing_bias": true,
    "router_bias_space": "score"
  }},
  "hybrid_layer_pattern": "M*E",
  "ffn_type": "squared_relu",
  "squared_relu_tanh_clamp_scale": 16.0,
  "unemb_logits_in_fp32": true,
  "gdp": {{ "n_qk_heads": {gdp_heads}, "n_v_heads": {gdp_heads}, "qk_head_dim": {gdp_dk}, "v_head_dim": {gdp_dv}, "conv_kernel_size": {conv_k}, "output_gate": "mamba2", "decay": {{ "activation": "softplus", "lower_bound": null }}, "num_householder": {gdp_h} }},
  "residual": {{ "wide_residual": {{ "num_residuals": {streams}, "wide_embedding": false, "write_init_scale": 0.01, "retention": {{ "init": 0.999, "max_forget": 0.1 }} }} }}
}}"#
        );
        fs::write(dir.join("params.json"), params).unwrap();

        let vocab_entries: Vec<String> = (0u8..=255)
            .map(|b| {
                format!(
                    r#"{{"rank":{b},"token_bytes":"{}","token_str":null}}"#,
                    data_encoding_b64(&[b])
                )
            })
            .collect();
        let tekken = format!(
            r#"{{
  "config": {{
    "pattern": "(?i:'s|'t)|\\p{{N}}{{1,3}}(?=(?:\\p{{N}}{{3}})*(?!\\p{{N}}))|\\p{{N}}{{1,2}}|[^\\r\\n\\p{{L}}\\p{{N}}]?[\\p{{Lu}}\\p{{Lt}}\\p{{Lm}}\\p{{Lo}}\\p{{M}}]*[\\p{{Ll}}\\p{{Lm}}\\p{{Lo}}\\p{{M}}]+|\\s+(?!\\S)|\\s+",
    "num_vocab_tokens": 260,
    "default_vocab_size": 260,
    "default_num_special_tokens": 4,
    "version": "v15"
  }},
  "vocab": [{}],
  "special_tokens": [
    {{"rank":0,"token_str":"<unk>","is_control":true}},
    {{"rank":1,"token_str":"<s>","is_control":true}},
    {{"rank":2,"token_str":"</s>","is_control":true}},
    {{"rank":3,"token_str":"[INST]","is_control":false}}
  ]
}}"#,
            vocab_entries.join(",")
        );
        fs::write(dir.join("tekken.json"), tekken).unwrap();

        let q_dim = gdp_heads * gdp_dk;
        let k_dim = q_dim * gdp_h;
        let v_dim = gdp_heads * gdp_dv;
        let vp_dim = v_dim * gdp_h;
        let mut tensors: Vec<(String, &'static str, Vec<u64>, Vec<u8>)> = vec![
            (
                "tok_embeddings.weight".into(),
                "BF16",
                vec![vocab as u64, dim as u64],
                bf16_bytes(vocab * dim, 0.25),
            ),
            (
                "norm.weight".into(),
                "BF16",
                vec![dim as u64],
                bf16_bytes(dim, 1.0),
            ),
            (
                "output.weight".into(),
                "BF16",
                vec![vocab as u64, dim as u64],
                bf16_bytes(vocab * dim, 0.125),
            ),
            (
                "wide_residual_readout.read_logit".into(),
                "BF16",
                vec![streams as u64],
                bf16_bytes(streams, 0.5),
            ),
            // Block 0 (M)
            (
                "layers.0.attention_norm.weight".into(),
                "BF16",
                vec![dim as u64],
                bf16_bytes(dim, 1.0),
            ),
            (
                "layers.0.attention_connection.reader.read_logit".into(),
                "BF16",
                vec![streams as u64],
                bf16_bytes(streams, 0.1),
            ),
            (
                "layers.0.attention_connection.writer.write_logit".into(),
                "BF16",
                vec![streams as u64],
                bf16_bytes(streams, 0.1),
            ),
            (
                "layers.0.attention_connection.writer.discount.retention_logit".into(),
                "BF16",
                vec![streams as u64],
                bf16_bytes(streams, 2.0),
            ),
            (
                "layers.0.attention.wq.weight".into(),
                "BF16",
                vec![q_dim as u64, dim as u64],
                bf16_bytes(q_dim * dim, 0.25),
            ),
            // Unquantized BF16 paired with `.qscale_weight`: must preserve BF16 untouched and skip `.qscale_weight`.
            (
                "layers.0.attention.wq.qscale_weight".into(),
                "F32",
                vec![q_dim as u64, (dim / 32) as u64],
                f32_bytes(&vec![99.0; q_dim * (dim / 32)]),
            ),
            (
                "layers.0.attention.wk.weight".into(),
                "BF16",
                vec![k_dim as u64, dim as u64],
                bf16_bytes(k_dim * dim, 0.25),
            ),
            (
                "layers.0.attention.wv.weight".into(),
                "BF16",
                vec![vp_dim as u64, dim as u64],
                bf16_bytes(vp_dim * dim, 0.25),
            ),
            (
                "layers.0.attention.wo.weight".into(),
                "BF16",
                vec![dim as u64, v_dim as u64],
                bf16_bytes(dim * v_dim, 0.25),
            ),
            (
                "layers.0.attention.wo_gate.weight".into(),
                "BF16",
                vec![v_dim as u64, dim as u64],
                bf16_bytes(v_dim * dim, 0.25),
            ),
            (
                "layers.0.attention.w_beta.weight".into(),
                "BF16",
                vec![(gdp_heads * gdp_h) as u64, dim as u64],
                bf16_bytes(gdp_heads * gdp_h * dim, 0.25),
            ),
            (
                "layers.0.attention.w_decay.weight".into(),
                "BF16",
                vec![gdp_heads as u64, dim as u64],
                bf16_bytes(gdp_heads * dim, 0.25),
            ),
            (
                "layers.0.attention.decay.A_log".into(),
                "BF16",
                vec![gdp_heads as u64],
                bf16_bytes(gdp_heads, -0.5),
            ),
            (
                "layers.0.attention.decay.dt_bias".into(),
                "BF16",
                vec![gdp_heads as u64],
                bf16_bytes(gdp_heads, 0.0),
            ),
            (
                "layers.0.attention.q_conv1d.weight".into(),
                "BF16",
                vec![q_dim as u64, conv_k as u64],
                bf16_bytes(q_dim * conv_k, 0.25),
            ),
            (
                "layers.0.attention.k_conv1d.weight".into(),
                "BF16",
                vec![k_dim as u64, conv_k as u64],
                bf16_bytes(k_dim * conv_k, 0.25),
            ),
            (
                "layers.0.attention.v_conv1d.weight".into(),
                "BF16",
                vec![vp_dim as u64, conv_k as u64],
                bf16_bytes(vp_dim * conv_k, 0.25),
            ),
            (
                "layers.0.attention.o_norm.weight".into(),
                "BF16",
                vec![v_dim as u64],
                bf16_bytes(v_dim, 1.0),
            ),
            // Block 1 (*E)
            (
                "layers.1.attention_norm.weight".into(),
                "BF16",
                vec![dim as u64],
                bf16_bytes(dim, 1.0),
            ),
            (
                "layers.1.attention_connection.reader.read_logit".into(),
                "BF16",
                vec![streams as u64],
                bf16_bytes(streams, 0.1),
            ),
            (
                "layers.1.attention_connection.writer.write_logit".into(),
                "BF16",
                vec![streams as u64],
                bf16_bytes(streams, 0.1),
            ),
            (
                "layers.1.attention_connection.writer.discount.retention_logit".into(),
                "BF16",
                vec![streams as u64],
                bf16_bytes(streams, 2.0),
            ),
            (
                "layers.1.attention.wq.weight".into(),
                "BF16",
                vec![(n_heads * head_dim) as u64, dim as u64],
                bf16_bytes(n_heads * head_dim * dim, 0.25),
            ),
            (
                "layers.1.attention.wk.weight".into(),
                "BF16",
                vec![(n_kv_heads * head_dim) as u64, dim as u64],
                bf16_bytes(n_kv_heads * head_dim * dim, 0.25),
            ),
            (
                "layers.1.attention.wv.weight".into(),
                "BF16",
                vec![(n_kv_heads * head_dim) as u64, dim as u64],
                bf16_bytes(n_kv_heads * head_dim * dim, 0.25),
            ),
            (
                "layers.1.attention.wo.weight".into(),
                "BF16",
                vec![dim as u64, (n_heads * head_dim) as u64],
                bf16_bytes(dim * n_heads * head_dim, 0.25),
            ),
            (
                "layers.1.ffn_norm.weight".into(),
                "BF16",
                vec![dim as u64],
                bf16_bytes(dim, 1.0),
            ),
            (
                "layers.1.ffn_connection.reader.read_logit".into(),
                "BF16",
                vec![streams as u64],
                bf16_bytes(streams, 0.1),
            ),
            (
                "layers.1.ffn_connection.writer.write_logit".into(),
                "BF16",
                vec![streams as u64],
                bf16_bytes(streams, 0.1),
            ),
            (
                "layers.1.ffn_connection.writer.discount.retention_logit".into(),
                "BF16",
                vec![streams as u64],
                bf16_bytes(streams, 2.0),
            ),
            (
                "layers.1.shortcut_moe_reader.read_logit".into(),
                "BF16",
                vec![streams as u64],
                bf16_bytes(streams, 0.1),
            ),
            (
                "layers.1.shortcut_moe_pre_norm.weight".into(),
                "BF16",
                vec![dim as u64],
                bf16_bytes(dim, 1.0),
            ),
            (
                "layers.1.routed_expert_down_proj.weight".into(),
                "BF16",
                vec![latent as u64, dim as u64],
                bf16_bytes(latent * dim, 0.25),
            ),
            (
                "layers.1.routed_expert_norm.weight".into(),
                "BF16",
                vec![latent as u64],
                bf16_bytes(latent, 1.0),
            ),
            (
                "layers.1.routed_expert_up_proj.weight".into(),
                "BF16",
                vec![dim as u64, latent as u64],
                bf16_bytes(dim * latent, 0.25),
            ),
            (
                "layers.1.gate.weight".into(),
                "BF16",
                vec![num_experts as u64, dim as u64],
                bf16_bytes(num_experts * dim, 0.25),
            ),
            (
                "layers.1.router_biases".into(),
                "F32",
                vec![num_experts as u64],
                f32_bytes(&vec![0.0; num_experts]),
            ),
            (
                "layers.1.shared_experts.w1.weight".into(),
                "BF16",
                vec![expert_hidden as u64, dim as u64],
                bf16_bytes(expert_hidden * dim, 0.25),
            ),
            (
                "layers.1.shared_experts.w2.weight".into(),
                "BF16",
                vec![dim as u64, expert_hidden as u64],
                bf16_bytes(dim * expert_hidden, 0.25),
            ),
        ];
        for e in 0..num_experts {
            for (proj, rows, cols) in [("w1", expert_hidden, latent), ("w2", latent, expert_hidden)]
            {
                tensors.push((
                    format!("layers.1.experts.{e}.{proj}.weight"),
                    "U8",
                    vec![rows as u64, (cols / 2) as u64],
                    vec![0x22; rows * cols / 2],
                ));
                tensors.push((
                    format!("layers.1.experts.{e}.{proj}.weight_scale"),
                    "U8",
                    vec![rows as u64, (cols / 32) as u64],
                    vec![127; rows * cols / 32],
                ));
            }
        }
        let tensor_refs: Vec<(&str, &str, Vec<u64>, Vec<u8>)> = tensors
            .iter()
            .map(|(n, dt, sh, b)| (n.as_str(), *dt, sh.clone(), b.clone()))
            .collect();
        let shard_name = "consolidated-00001-of-00001.safetensors";
        super::tests::write_st(&dir.join(shard_name), &tensor_refs);
        let weight_map: BTreeMap<String, &str> = tensors
            .iter()
            .map(|(n, _, _, _)| (n.clone(), shard_name))
            .collect();
        let index_json = serde_json::json!({ "weight_map": weight_map });
        fs::write(
            dir.join("consolidated.safetensors.index.json"),
            serde_json::to_vec(&index_json).unwrap(),
        )
        .unwrap();

        let out = dir.join("nemochonk.mcf");
        let mut opts = PackOptions::from_args(
            &PackArgs {
                input_pos: None,
                input: None,
                output_pos: None,
                output: None,
                dedup: true,
                model_safetensors: None,
                tensor_align: 64,
                cast: "keep".to_string(),
                no_resources: false,
                extra_weights: Vec::new(),
                dequant_experts: false,
                dequant_compressed_tensors: false,
                progress_every: 50,
                config_json: None,
                generation_config_json: None,
                tokenizer_json: None,
                tiktoken_model: None,
                tekken_json: None,
                tokenizer_config_json: None,
                processor_config_json: None,
                audio_tokenizer_dir: None,
                vocab_json: None,
                merges_txt: None,
                chat_template: None,
                no_integrity: true,
                source_repo: None,
                source_rev: None,
                name: None,
                split_size: None,
            },
            dir.clone(),
            out.clone(),
        )
        .unwrap();
        opts.dedup = false;
        pack(&opts).unwrap();

        let mapped = mcf::File::map(&out).unwrap();
        assert_eq!(mapped.header().minor, 8);
        assert!(mapped.section(SectionType::TEKKEN_JSON).is_some());
        let mf = mantle_engine::model::ModelFile::map(&out).unwrap();
        assert!(mf.tensor("layers.0.attention.wq.qscale_weight").is_none());
        assert!(mf.tensor("layers.1.experts.0.w1.weight_scale").is_none());
        let w1 = mf.tensor("layers.1.experts.w1.weight").unwrap();
        assert_eq!(w1.dtype, DType::MXFP4);
        assert_eq!(w1.shape, vec![4, 64, 64]);
        let wq = mf.bytes("layers.0.attention.wq.weight").unwrap();
        assert_eq!(bf16_to_f32(u16::from_le_bytes([wq[0], wq[1]])), 0.25);

        let inst = mantle_engine::loader::load_model(
            &out,
            32,
            &mantle_engine::loader::LoadOptions::default(),
        )
        .unwrap();
        let src = mantle_tokenizer::from_mcf::load_tokenizer_source(
            &mapped,
            &mantle_tokenizer::from_mcf::TokenizerPaths::default(),
        )
        .unwrap();
        let tok = mantle_tokenizer::Tokenizer::from_source(&src).unwrap();
        let ids = tok.encode("[INST]1234").unwrap();
        assert!(!ids.is_empty());
        assert_eq!(inst.layers.len(), 2);

        fs::remove_dir_all(&dir).ok();
    }

    #[test]
    fn compressed_tensors_pack_transcodes_to_aq4m_32_and_dequants_to_bf16() {
        let dir = std::env::temp_dir().join(format!("mantle-pack-ct-{}", std::process::id()));
        let _ = fs::remove_dir_all(&dir);
        fs::create_dir_all(&dir).unwrap();
        let cfg = r#"{
            "model_type": "qwen2",
            "architectures": ["Qwen2ForCausalLM"],
            "hidden_size": 128,
            "num_hidden_layers": 1,
            "num_attention_heads": 2,
            "num_key_value_heads": 2,
            "vocab_size": 16,
            "quantization_config": {
                "quant_method": "compressed-tensors",
                "format": "pack-quantized",
                "config_groups": {
                    "g0": {
                        "weights": {
                            "num_bits": 4,
                            "type": "int",
                            "symmetric": true,
                            "strategy": "group",
                            "group_size": 128,
                            "dynamic": false,
                            "actorder": null
                        }
                    }
                }
            }
        }"#;
        fs::write(dir.join("config.json"), cfg).unwrap();

        let (rows, cols) = (2usize, 128usize);
        let codes: Vec<i32> = (0..rows * cols).map(|i| (i as i32 * 7 % 16) - 8).collect();
        let packed_cols = (cols * 4).div_ceil(32);
        let mut packed = vec![0u8; rows * packed_cols * 4];
        for r in 0..rows {
            for c in 0..cols {
                let u = (codes[r * cols + c] + 8) as u32;
                for i in 0..4 {
                    let p = c * 4 + i;
                    packed[r * packed_cols * 4 + (p >> 3)] |= (((u >> i) & 1) as u8) << (p & 7);
                }
            }
        }
        let scale_vals = [0.25f32, 0.5f32];
        let scale_bytes: Vec<u8> = scale_vals
            .iter()
            .flat_map(|&v| bf16_from_f32(v).to_le_bytes())
            .collect();
        let shape_bytes: Vec<u8> = [rows as i64, cols as i64]
            .iter()
            .flat_map(|v| v.to_le_bytes())
            .collect();
        let norm_bytes: Vec<u8> = (0..cols)
            .flat_map(|_| bf16_from_f32(1.0).to_le_bytes())
            .collect();

        crate::pack::tests::write_st(
            &dir.join("model.safetensors"),
            &[
                (
                    "model.layers.0.self_attn.q_proj.weight_packed",
                    "I32",
                    vec![rows as u64, packed_cols as u64],
                    packed,
                ),
                (
                    "model.layers.0.self_attn.q_proj.weight_scale",
                    "BF16",
                    vec![rows as u64, 1],
                    scale_bytes,
                ),
                (
                    "model.layers.0.self_attn.q_proj.weight_shape",
                    "I64",
                    vec![2],
                    shape_bytes,
                ),
                ("model.norm.weight", "BF16", vec![cols as u64], norm_bytes),
            ],
        );

        // 1. Default pack transcodes 4-bit group-128 to GPU-native aq4m-32
        //    while leaving regular BF16 tensors untouched.
        let out_aq = dir.join("out-aq4m.mcf");
        pack(&PackOptions {
            input_dir: dir.clone(),
            model_path: dir.clone(),
            output: out_aq.clone(),
            dedup: false,
            align: 64,
            cast: Cast::Keep,
            include_resources: true,
            dequant_experts: false,
            dequant_compressed_tensors: false,
            extra_weights: Vec::new(),
            progress_every: 50,
            resources: Resources::default(),
            audio_tokenizer_dir: None,
            include_integrity: false,
            source_repo: None,
            source_rev: None,
            model_name: Some("ct-test".to_string()),
            split_size: None,
        })
        .expect("default compressed-tensors pack");

        let file = mcf::File::open(&out_aq).unwrap();
        assert!(file.header().minor >= 6);
        let idx_bytes = file
            .read_metadata_section(SectionType::TENSOR_INDEX)
            .unwrap()
            .unwrap();
        let idx = mcf::TensorIndex::parse(&idx_bytes).unwrap();
        mcf::validate_tensor_store(&file, &idx).expect("aq4m container validates");
        let q_idx = idx
            .find("model.layers.0.self_attn.q_proj.weight")
            .expect("q_proj");
        let q_entry = idx.entry(q_idx).unwrap();
        assert_eq!(q_entry.dtype, aq_dtype(AqForm::Min));
        let raw = idx.read_tensor_data(&file, q_idx).unwrap();
        let layout =
            mcf::aq_payload_layout_for(&[rows as u64, cols as u64], q_entry.dtype).unwrap();
        let mut decoded = vec![0f32; cols];
        for r in 0..rows {
            mcf::decode_aq_row(&raw, &layout, r, &mut decoded).unwrap();
            for c in 0..cols {
                assert_eq!(decoded[c], codes[r * cols + c] as f32 * scale_vals[r]);
            }
        }
        let norm_idx = idx.find("model.norm.weight").expect("norm");
        assert_eq!(idx.entry(norm_idx).unwrap().dtype, DType::BF16);

        // 2. --dequant-compressed-tensors unpacks to BF16 without QuantInfo.
        let out_bf16 = dir.join("out-bf16.mcf");
        pack(&PackOptions {
            input_dir: dir.clone(),
            model_path: dir.clone(),
            output: out_bf16.clone(),
            dedup: false,
            align: 64,
            cast: Cast::Keep,
            include_resources: true,
            dequant_experts: false,
            dequant_compressed_tensors: true,
            extra_weights: Vec::new(),
            progress_every: 50,
            resources: Resources::default(),
            audio_tokenizer_dir: None,
            include_integrity: false,
            source_repo: None,
            source_rev: None,
            model_name: Some("ct-test-bf16".to_string()),
            split_size: None,
        })
        .expect("dequant compressed-tensors pack");

        let file = mcf::File::open(&out_bf16).unwrap();
        assert!(file.section(SectionType::QUANT_INFO).is_none());
        let idx_bytes = file
            .read_metadata_section(SectionType::TENSOR_INDEX)
            .unwrap()
            .unwrap();
        let idx = mcf::TensorIndex::parse(&idx_bytes).unwrap();
        mcf::validate_tensor_store(&file, &idx).expect("bf16 container validates");
        let q_idx = idx
            .find("model.layers.0.self_attn.q_proj.weight")
            .expect("q_proj");
        assert_eq!(idx.entry(q_idx).unwrap().dtype, DType::BF16);
        let raw = idx.read_tensor_data(&file, q_idx).unwrap();
        for r in 0..rows {
            for c in 0..cols {
                let off = (r * cols + c) * 2;
                let got = bf16_to_f32(u16::from_le_bytes([raw[off], raw[off + 1]]));
                let want = bf16_to_f32(bf16_from_f32(codes[r * cols + c] as f32 * scale_vals[r]));
                assert_eq!(got, want);
            }
        }

        fs::remove_dir_all(&dir).ok();
    }

    fn data_encoding_b64(bytes: &[u8]) -> String {
        const TBL: &[u8; 64] = b"ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/";
        let mut out = String::new();
        for chunk in bytes.chunks(3) {
            let b0 = chunk[0] as usize;
            let b1 = *chunk.get(1).unwrap_or(&0) as usize;
            let b2 = *chunk.get(2).unwrap_or(&0) as usize;
            let n = (b0 << 16) | (b1 << 8) | b2;
            out.push(TBL[(n >> 18) & 63] as char);
            out.push(TBL[(n >> 12) & 63] as char);
            out.push(if chunk.len() > 1 {
                TBL[(n >> 6) & 63] as char
            } else {
                '='
            });
            out.push(if chunk.len() > 2 {
                TBL[n & 63] as char
            } else {
                '='
            });
        }
        out
    }
}
