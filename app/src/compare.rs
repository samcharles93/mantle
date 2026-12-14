//! `mantle compare`: how far a model's next-token predictions are from a
//! reference model's over the same text.
//!
//! Reports KL divergence at every position, top-1 agreement and both
//! perplexities. Both models read the reference tokenizer's tokens one at a
//! time.

use std::io::{BufReader, BufWriter, Read, Write};
use std::path::{Path, PathBuf};
use std::time::Instant;

use clap::Args;
use mantle_engine::generate::Model as GenModel;
use mantle_engine::kv::KvDtype;
use mantle_engine::loader::LoadOptions;
use mantle_engine::runner::Runner;
use mantle_tokenizer::Tokenizer;
use mantle_tokenizer::from_mcf::TokenizerPaths;
use mcf::{File as McfFile, SectionType, TensorIndex};

use crate::text::encode;
use crate::{BackendRequest, Engine, prepare_model};

/// Arguments for `mantle compare`.
#[derive(Args, Debug)]
pub struct CompareArgs {
    /// Reference .mcf file
    #[arg(index = 1, value_name = "REF")]
    pub reference_pos: Option<PathBuf>,

    /// Reference .mcf file
    #[arg(long = "ref")]
    pub reference: Option<PathBuf>,

    /// Models to compare with the reference
    #[arg(index = 3, value_name = "MODEL", num_args = 0..)]
    pub model_pos: Vec<PathBuf>,

    /// Models to compare with the reference
    #[arg(short = 'm', long = "model", num_args = 1..)]
    pub model: Vec<PathBuf>,

    /// Text file to evaluate on
    #[arg(index = 2, value_name = "TEXT_FILE")]
    pub text_file_pos: Option<PathBuf>,

    /// Text file to evaluate on
    #[arg(long = "text-file")]
    pub text_file: Option<PathBuf>,

    /// Evaluate at most this many tokens of the text
    #[arg(long = "max-tokens", default_value_t = 512)]
    pub max_tokens: i64,

    /// Backend for both models
    #[arg(long = "backend", default_value = "cpu", value_parser = ["cpu", "cuda"])]
    pub backend: String,

    /// Cache the reference results in this directory
    #[arg(long = "ref-cache")]
    pub ref_cache: Option<PathBuf>,

    /// Print one JSON line per model (default with more than one model)
    #[arg(long = "jsonl")]
    pub jsonl: bool,

    /// Also write the result as JSON to this path
    #[arg(long = "json")]
    pub json: Option<PathBuf>,

    /// Write the reference and model NLL at every position to this path, one
    /// JSON object per line
    #[arg(long = "positions")]
    pub positions: Option<PathBuf>,

    /// Override the tokenizer.json path
    #[arg(long = "tokenizer-json")]
    pub tokenizer_json: Option<PathBuf>,

    /// Override the tokenizer_config.json path
    #[arg(long = "tokenizer-config")]
    pub tokenizer_config: Option<PathBuf>,
}

/// Summary of the per-position divergence from the reference.
#[derive(Clone, Copy, Debug, Default, PartialEq, serde::Serialize)]
pub struct CompareStats {
    pub positions: usize,
    pub mean_kl: f64,
    pub median_kl: f64,
    pub p99_kl: f64,
    pub max_kl: f64,
    pub top1_agree: f64,
    pub ref_ppl: f64,
    pub model_ppl: f64,
}

/// A reference model's log-probabilities after one prefix, with its argmax.
pub(crate) struct PositionLogProbs {
    log_probs: Vec<f32>,
    argmax: usize,
}

/// Runs `mantle compare`.
pub fn run(mut args: CompareArgs) -> Result<(), Box<dyn std::error::Error>> {
    let mut free = crate::Positionals::new(
        "compare",
        args.reference_pos
            .take()
            .into_iter()
            .chain(args.text_file_pos.take())
            .chain(std::mem::take(&mut args.model_pos)),
    );
    let reference = free.require(args.reference.take(), "REF", "--ref")?;
    let text_file = free.require(args.text_file.take(), "TEXT_FILE", "--text-file")?;
    args.model.extend(free.rest());
    if args.model.is_empty() {
        return Err("compare: missing MODEL (or --model)".into());
    }
    let text = std::fs::read_to_string(&text_file)
        .map_err(|e| format!("compare: {}: {e}", text_file.display()))?;
    if args.max_tokens < 2 {
        return Err("compare: --max-tokens must be at least 2".into());
    }
    let max_tokens = args.max_tokens as usize;
    if args.positions.is_some() && args.model.len() > 1 {
        return Err("compare: --positions needs a single addressable model".into());
    }

    let started = Instant::now();
    let tokenizer_paths = TokenizerPaths {
        tokenizer_json: args.tokenizer_json.clone(),
        tokenizer_config: args.tokenizer_config.clone(),
    };
    let cache_path = match &args.ref_cache {
        Some(dir) => Some(ref_cache_path(dir, &reference, &text, max_tokens)?),
        None => None,
    };

    let (tokens, reference) = if let Some(path) = cache_path.as_ref().filter(|p| p.exists()) {
        eprintln!("compare: loading cached reference {}", path.display());
        read_ref_cache(path)?
    } else {
        eprintln!("compare: loading reference {}", reference.display());
        let (mut reference_model, reference_tokenizer) =
            load(&reference, &args.backend, max_tokens + 1, &tokenizer_paths)?;
        let mut tokens = encode(&reference_tokenizer, &text)?;
        if tokens.len() > max_tokens {
            tokens.truncate(max_tokens);
        }
        if tokens.len() < 2 {
            return Err("compare: text has fewer than two tokens".into());
        }
        let reference = score_reference(reference_model.as_mut(), &tokens)?;
        drop(reference_model);
        drop(reference_tokenizer);
        if let Some(path) = &cache_path {
            write_ref_cache(path, &tokens, &reference)?;
            eprintln!("compare: saved reference cache to {}", path.display());
        }
        (tokens, reference)
    };

    let batch_mode = args.jsonl || args.model.len() > 1;
    let mut batch_rows = Vec::with_capacity(args.model.len());

    for model_path in &args.model {
        let model_started = Instant::now();
        eprintln!(
            "compare: loading model {}, {} positions",
            model_path.display(),
            reference.len()
        );
        let (mut model, tokenizer) = load(
            model_path,
            &args.backend,
            tokens.len() + 1,
            &tokenizer_paths,
        )?;
        let own = encode(&tokenizer, &text)?;
        if own.len() < tokens.len() || own[..tokens.len()] != tokens[..] {
            return Err(format!(
                "compare: {}: tokenizers disagree on the text; models are not comparable",
                model_path.display()
            )
            .into());
        }
        let (stats, positions) = score_candidate(model.as_mut(), &tokens, &reference)?;
        drop(model);
        drop(tokenizer);
        eprintln!(
            "compare: scored {} positions in {:.2}s",
            stats.positions,
            model_started.elapsed().as_secs_f64()
        );

        if batch_mode {
            let (bytes, bpw) = container_size_and_bpw(model_path)?;
            let row = batch_row_json(model_path, bytes, bpw, &stats);
            println!("{row}");
            batch_rows.push(row);
        } else {
            println!("positions      {}", stats.positions);
            println!("mean KL        {:.5}", stats.mean_kl);
            println!("median KL      {:.5}", stats.median_kl);
            println!("p99 KL         {:.5}", stats.p99_kl);
            println!("max KL         {:.5}", stats.max_kl);
            println!("top-1 agree    {:.2}%", 100.0 * stats.top1_agree);
            println!("ref PPL        {:.4}", stats.ref_ppl);
            println!("model PPL      {:.4}", stats.model_ppl);

            if let Some(path) = &args.json {
                let body = stats_json(&stats);
                if let Some(parent) = path.parent().filter(|p| !p.as_os_str().is_empty()) {
                    std::fs::create_dir_all(parent)?;
                }
                std::fs::write(path, body)?;
            }
        }

        if let Some(path) = &args.positions {
            write_positions(path, &positions)?;
            eprintln!(
                "compare: wrote {} positions to {}",
                positions.len(),
                path.display()
            );
        }
    }

    if batch_mode && let Some(path) = &args.json {
        let body = format!("[\n  {}\n]\n", batch_rows.join(",\n  "));
        if let Some(parent) = path.parent().filter(|p| !p.as_os_str().is_empty()) {
            std::fs::create_dir_all(parent)?;
        }
        std::fs::write(path, body)?;
    }
    if batch_mode {
        eprintln!(
            "compare: evaluated {} models in {:.2}s",
            args.model.len(),
            started.elapsed().as_secs_f64()
        );
    }
    Ok(())
}

/// How `compare` loads every model. A weight built in memory for scoring must
/// use the same options to run on the kernels a container would.
pub(crate) fn load_options() -> LoadOptions {
    LoadOptions {
        build_quant_cache: true,
        cache_q8: false,
        cache_type: KvDtype::F32,
        ..LoadOptions::default()
    }
}

/// Loads a model and its tokenizer on the CPU as a [`Runner`], whose weights
/// can be swapped in place.
pub(crate) fn load_runner(
    path: &Path,
    max_context: usize,
) -> Result<(Runner, Tokenizer), Box<dyn std::error::Error>> {
    let paths = TokenizerPaths::default();
    let prepared = prepare_model(
        BackendRequest {
            model: path,
            tokenizer_paths: &paths,
            backend: "cpu",
            max_context: Some(max_context),
            loops: None,
            cpu_only: None,
            profile: false,
            mtp: false,
            mtp_steps: None,
        },
        &load_options(),
    )?;
    match prepared.engine {
        Engine::Cpu(instance) => Ok((Runner::load(*instance)?, prepared.tokenizer)),
        #[cfg(feature = "cuda")]
        Engine::Cuda(_) => Err("compare: a CPU load returned a device model".into()),
    }
}

/// Loads a model and its tokenizer, with the KV cache sized for the text.
fn load(
    path: &Path,
    backend: &str,
    max_context: usize,
    paths: &TokenizerPaths,
) -> Result<(Box<dyn GenModel>, Tokenizer), Box<dyn std::error::Error>> {
    let load_opts = load_options();
    let prepared = prepare_model(
        BackendRequest {
            model: path,
            tokenizer_paths: paths,
            backend,
            max_context: Some(max_context),
            loops: None,
            cpu_only: None,
            profile: false,
            mtp: false,
            mtp_steps: None,
        },
        &load_opts,
    )?;
    let model: Box<dyn GenModel> = match prepared.engine {
        Engine::Cpu(instance) => Box::new(Runner::load(*instance)?),
        #[cfg(feature = "cuda")]
        Engine::Cuda(device) => device,
    };
    Ok((model, prepared.tokenizer))
}

/// One position's divergence from the reference. Position `i` scores the token
/// at `i + 1` given the prefix through `i`, so `ref_nll` here is the same
/// quantity `loss` averages in an HF forward.
#[derive(Debug, serde::Serialize)]
pub(crate) struct PositionRow {
    position: usize,
    token: i32,
    ref_nll: f64,
    model_nll: f64,
    kl: f64,
    agree: bool,
}

/// Runs `input` through `model`, using batched `forward_block` chunks when the
/// driver supports them and falling back to per-token `forward_token` otherwise.
fn forward_positions(
    model: &mut dyn GenModel,
    input: &[i32],
    mut on_position: impl FnMut(usize, &[f32]) -> Result<(), String>,
) -> Result<(), String> {
    const CHUNK: usize = 64;
    let mut pos = 0usize;
    while pos < input.len() {
        let end = (pos + CHUNK).min(input.len());
        let chunk = &input[pos..end];
        if chunk.len() >= 2
            && let Some(block_res) = model.forward_block(chunk)
        {
            let rows = block_res?;
            model.commit_block(chunk.len())?;
            for (offset, logits) in rows.iter().enumerate() {
                on_position(pos + offset, logits)?;
            }
            pos = end;
            continue;
        }
        for (offset, &tok) in chunk.iter().enumerate() {
            let logits = model.forward_token(tok)?;
            on_position(pos + offset, &logits)?;
        }
        pos = end;
    }
    Ok(())
}

/// Runs the reference over multiple independent token windows (resetting state
/// between windows), returning one concatenated position log-prob slice.
pub(crate) fn score_reference_windows(
    model: &mut dyn GenModel,
    windows: &[Vec<i32>],
) -> Result<Vec<PositionLogProbs>, String> {
    let total: usize = windows.iter().map(|w| w.len().saturating_sub(1)).sum();
    let mut out = Vec::with_capacity(total);
    for tokens in windows {
        if tokens.len() < 2 {
            continue;
        }
        model.reset();
        forward_positions(model, &tokens[..tokens.len() - 1], |_i, logits| {
            let mut log_probs = vec![0.0f32; logits.len()];
            let argmax = log_softmax_into(&mut log_probs, logits);
            out.push(PositionLogProbs { log_probs, argmax });
            Ok(())
        })?;
    }
    Ok(out)
}

/// Runs the reference over the text, keeping each position's
/// log-probabilities and argmax.
pub(crate) fn score_reference(
    model: &mut dyn GenModel,
    tokens: &[i32],
) -> Result<Vec<PositionLogProbs>, String> {
    score_reference_windows(model, &[tokens.to_vec()])
}

/// Scores the candidate against the reference across multiple independent token
/// windows (resetting state between windows).
pub(crate) fn score_candidate_windows(
    model: &mut dyn GenModel,
    windows: &[Vec<i32>],
    reference: &[PositionLogProbs],
) -> Result<(CompareStats, Vec<PositionRow>), String> {
    let mut rows = Vec::with_capacity(reference.len());
    let mut agree = 0usize;
    let mut ref_nll = 0.0f64;
    let mut model_nll = 0.0f64;
    let mut global_pos = 0usize;
    for tokens in windows {
        if tokens.len() < 2 {
            continue;
        }
        model.reset();
        let base = global_pos;
        forward_positions(model, &tokens[..tokens.len() - 1], |i, logits| {
            let ref_row = &reference[base + i];
            if logits.len() != ref_row.log_probs.len() {
                return Err(format!(
                    "vocab size {} differs from reference {}",
                    logits.len(),
                    ref_row.log_probs.len()
                ));
            }
            let mut log_probs = vec![0.0f32; logits.len()];
            let argmax = log_softmax_into(&mut log_probs, logits);
            let agree_here = argmax == ref_row.argmax;
            if agree_here {
                agree += 1;
            }
            let next = tokens[i + 1] as usize;
            let ref_here = -f64::from(ref_row.log_probs[next]);
            let model_here = -f64::from(log_probs[next]);
            ref_nll += ref_here;
            model_nll += model_here;
            rows.push(PositionRow {
                position: base + i,
                token: tokens[i + 1],
                ref_nll: ref_here,
                model_nll: model_here,
                kl: kl_divergence(&ref_row.log_probs, &log_probs),
                agree: agree_here,
            });
            Ok(())
        })?;
        global_pos += tokens.len() - 1;
    }
    let kls: Vec<f64> = rows.iter().map(|row| row.kl).collect();
    Ok((summarize_compare(&kls, agree, ref_nll, model_nll), rows))
}

/// Scores the candidate against the reference at every position.
pub(crate) fn score_candidate(
    model: &mut dyn GenModel,
    tokens: &[i32],
    reference: &[PositionLogProbs],
) -> Result<(CompareStats, Vec<PositionRow>), String> {
    score_candidate_windows(model, &[tokens.to_vec()], reference)
}

/// Writes one JSON object per position, in input order.
fn write_positions(path: &Path, rows: &[PositionRow]) -> Result<(), Box<dyn std::error::Error>> {
    if let Some(parent) = path.parent().filter(|p| !p.as_os_str().is_empty()) {
        std::fs::create_dir_all(parent)?;
    }
    let mut body = String::with_capacity(rows.len() * 96);
    for row in rows {
        body.push_str(&serde_json::to_string(row).expect("position row serialises"));
        body.push('\n');
    }
    std::fs::write(path, body)?;
    Ok(())
}

/// Writes log(softmax(logits)) into `dst` and returns the argmax (the first
/// maximum on ties).
fn log_softmax_into(dst: &mut [f32], logits: &[f32]) -> usize {
    let mut argmax = 0usize;
    for (i, &v) in logits.iter().enumerate() {
        if v > logits[argmax] {
            argmax = i;
        }
    }
    let m = f64::from(logits[argmax]);
    let mut sum = 0.0f64;
    for &v in logits {
        sum += (f64::from(v) - m).exp();
    }
    let log_z = m + sum.ln();
    for (slot, &v) in dst.iter_mut().zip(logits) {
        *slot = (f64::from(v) - log_z) as f32;
    }
    argmax
}

/// KL(p || q) for log-probability vectors, clamped at zero.
fn kl_divergence(log_p: &[f32], log_q: &[f32]) -> f64 {
    let mut kl = 0.0f64;
    for (&lp, &lq) in log_p.iter().zip(log_q) {
        let p = f64::from(lp).exp();
        if p == 0.0 {
            continue;
        }
        kl += p * (f64::from(lp) - f64::from(lq));
    }
    kl.max(0.0)
}

fn summarize_compare(kls: &[f64], agree: usize, ref_nll: f64, model_nll: f64) -> CompareStats {
    let n = kls.len();
    if n == 0 {
        return CompareStats::default();
    }
    let mut sorted = kls.to_vec();
    sorted.sort_by(|a, b| a.partial_cmp(b).unwrap_or(std::cmp::Ordering::Equal));
    let sum: f64 = kls.iter().sum();
    let pct = |p: f64| {
        // Nearest-rank percentile: sorted[min(n-1, ceil(p*n)-1)].
        let index = ((p * n as f64).ceil() as usize).clamp(1, n) - 1;
        sorted[index.min(n - 1)]
    };
    CompareStats {
        positions: n,
        mean_kl: sum / n as f64,
        median_kl: pct(0.5),
        p99_kl: pct(0.99),
        max_kl: sorted[n - 1],
        top1_agree: agree as f64 / n as f64,
        ref_ppl: (ref_nll / n as f64).exp(),
        model_ppl: (model_nll / n as f64).exp(),
    }
}

/// The stats as indented JSON with a trailing newline. Non-finite values
/// are `null`.
fn stats_json(stats: &CompareStats) -> String {
    let mut body = serde_json::to_string_pretty(stats).expect("stats serialise");
    body.push('\n');
    body
}

/// One line of `--jsonl` output.
fn batch_row_json(model: &Path, bytes: u64, bpw: f64, stats: &CompareStats) -> String {
    #[derive(serde::Serialize)]
    struct Row<'a> {
        model: String,
        bytes: u64,
        bpw: f64,
        #[serde(flatten)]
        stats: &'a CompareStats,
    }
    let row = Row {
        model: model.display().to_string(),
        bytes,
        bpw,
        stats,
    };
    serde_json::to_string(&row).expect("row serialises")
}

fn container_size_and_bpw(path: &Path) -> Result<(u64, f64), Box<dyn std::error::Error>> {
    let bytes = std::fs::metadata(path)?.len();
    let file = McfFile::open(path)?;
    let Some(section) = file.section(SectionType::TENSOR_INDEX) else {
        return Ok((bytes, 0.0));
    };
    // Copy the section out: `section_data` only works for in-memory or mapped
    // files.
    let index_bytes = file.read_section(section)?;
    let index = TensorIndex::parse(&index_bytes)?;
    let mut elements = 0u64;
    for i in 0..index.count() {
        let shape = index.shape(i)?;
        let count = shape.iter().try_fold(1u64, |acc, &d| acc.checked_mul(d));
        if let Some(c) = count {
            elements = elements.saturating_add(c);
        }
    }
    let bpw = if elements > 0 {
        (bytes as f64) * 8.0 / (elements as f64)
    } else {
        0.0
    };
    Ok((bytes, bpw))
}

const REF_CACHE_MAGIC: &[u8; 8] = b"MCREF001";

fn fnv1a_hash_pair(parts: &[&[u8]]) -> (u64, u64) {
    let mut h1 = 0xcbf29ce484222325u64;
    let mut h2 = 0x9e3779b97f4a7c15u64;
    for part in parts {
        for &b in *part {
            h1 ^= u64::from(b);
            h1 = h1.wrapping_mul(0x100000001b3);
            h2 ^= u64::from(b);
            h2 = h2.wrapping_mul(0xbf58476d1ce4e5b9);
        }
        h1 ^= 0xff;
        h1 = h1.wrapping_mul(0x100000001b3);
        h2 ^= 0x55;
        h2 = h2.wrapping_mul(0xbf58476d1ce4e5b9);
    }
    (h1, h2)
}

fn ref_cache_path(
    dir: &Path,
    reference: &Path,
    text: &str,
    max_tokens: usize,
) -> Result<PathBuf, Box<dyn std::error::Error>> {
    let meta = std::fs::metadata(reference)?;
    let len_bytes = meta.len().to_le_bytes();
    let max_bytes = (max_tokens as u64).to_le_bytes();
    let file = McfFile::open(reference)?;
    let index_bytes = match file.section(SectionType::TENSOR_INDEX) {
        Some(sec) => file.read_section(sec)?,
        None => Vec::new(),
    };
    let (h1, h2) = fnv1a_hash_pair(&[&len_bytes, &index_bytes, text.as_bytes(), &max_bytes]);
    Ok(dir.join(format!("{h1:016x}{h2:016x}.mcref")))
}

fn write_ref_cache(
    path: &Path,
    tokens: &[i32],
    reference: &[PositionLogProbs],
) -> Result<(), Box<dyn std::error::Error>> {
    if let Some(parent) = path.parent().filter(|p| !p.as_os_str().is_empty()) {
        std::fs::create_dir_all(parent)?;
    }
    let tmp = path.with_extension("mcref.tmp");
    let vocab = reference.first().map_or(0, |p| p.log_probs.len());
    {
        let file = std::fs::File::create(&tmp)?;
        let mut w = BufWriter::new(file);
        w.write_all(REF_CACHE_MAGIC)?;
        w.write_all(&(reference.len() as u64).to_le_bytes())?;
        w.write_all(&(vocab as u64).to_le_bytes())?;
        w.write_all(&(tokens.len() as u64).to_le_bytes())?;
        for &tok in tokens {
            w.write_all(&tok.to_le_bytes())?;
        }
        for pos in reference {
            if pos.log_probs.len() != vocab {
                return Err("compare: reference vocab length changed mid-run".into());
            }
            w.write_all(&(pos.argmax as u64).to_le_bytes())?;
            for &lp in &pos.log_probs {
                w.write_all(&lp.to_le_bytes())?;
            }
        }
        w.flush()?;
    }
    std::fs::rename(&tmp, path)?;
    Ok(())
}

fn read_ref_cache(
    path: &Path,
) -> Result<(Vec<i32>, Vec<PositionLogProbs>), Box<dyn std::error::Error>> {
    let file = std::fs::File::open(path)?;
    let mut r = BufReader::new(file);
    let mut magic = [0u8; 8];
    r.read_exact(&mut magic)?;
    if &magic != REF_CACHE_MAGIC {
        return Err(format!("compare: {}: invalid ref cache magic", path.display()).into());
    }
    let read_u64 = |reader: &mut BufReader<std::fs::File>| -> std::io::Result<usize> {
        let mut buf = [0u8; 8];
        reader.read_exact(&mut buf)?;
        usize::try_from(u64::from_le_bytes(buf))
            .map_err(|_| std::io::Error::new(std::io::ErrorKind::InvalidData, "overflow"))
    };
    let positions = read_u64(&mut r)?;
    let vocab = read_u64(&mut r)?;
    let token_len = read_u64(&mut r)?;
    if positions == 0 || vocab == 0 || token_len < 2 {
        return Err(format!("compare: {}: empty ref cache", path.display()).into());
    }
    let mut tokens = Vec::with_capacity(token_len);
    for _ in 0..token_len {
        let mut buf = [0u8; 4];
        r.read_exact(&mut buf)?;
        tokens.push(i32::from_le_bytes(buf));
    }
    let mut reference = Vec::with_capacity(positions);
    for _ in 0..positions {
        let argmax = read_u64(&mut r)?;
        if argmax >= vocab {
            return Err(format!("compare: {}: argmax out of bounds", path.display()).into());
        }
        let mut log_probs = vec![0.0f32; vocab];
        for slot in &mut log_probs {
            let mut buf = [0u8; 4];
            r.read_exact(&mut buf)?;
            *slot = f32::from_le_bytes(buf);
        }
        reference.push(PositionLogProbs { log_probs, argmax });
    }
    Ok((tokens, reference))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn log_softmax_matches_the_reference_definition() {
        let logits = [2.0f32, 0.0, -1.0];
        let mut lp = [0.0f32; 3];
        let argmax = log_softmax_into(&mut lp, &logits);
        assert_eq!(argmax, 0);
        let z = (2.0f64).exp() + 1.0 + (-1.0f64).exp();
        for (i, &v) in logits.iter().enumerate() {
            assert!(
                (f64::from(lp[i]) - (f64::from(v) - z.ln())).abs() < 1e-6,
                "{i}"
            );
        }
        let total: f64 = lp.iter().map(|v| f64::from(*v).exp()).sum();
        assert!((total - 1.0).abs() < 1e-6);
    }

    #[test]
    fn kl_is_zero_for_identical_distributions() {
        let log_p = [-0.5f32, -1.5, -3.0];
        assert_eq!(kl_divergence(&log_p, &log_p), 0.0);
        let log_q = [-1.5f32, -0.5, -3.0];
        assert!(kl_divergence(&log_p, &log_q) > 0.0);
    }

    #[test]
    fn summary_percentiles() {
        let kls = [0.0, 0.1, 0.2, 0.3, 1.0];
        let stats = summarize_compare(&kls, 4, 0.0, 0.0);
        assert_eq!(stats.positions, 5);
        assert!((stats.mean_kl - 0.32).abs() < 1e-12);
        // ceil(0.5*5)-1 = 2, ceil(0.99*5)-1 = 4.
        assert_eq!(stats.median_kl, 0.2);
        assert_eq!(stats.p99_kl, 1.0);
        assert_eq!(stats.max_kl, 1.0);
        assert_eq!(stats.top1_agree, 0.8);
        assert_eq!(stats.ref_ppl, 1.0);
        let one = summarize_compare(&[0.5], 1, 0.0, 0.0);
        assert_eq!(one.median_kl, 0.5);
        assert_eq!(CompareStats::default().positions, 0);
    }

    #[test]
    fn position_rows_average_to_the_reported_perplexity() {
        // Two positions of one nats each average to PPL e; the writer must keep
        // every row, in order, with the NLL that produced the summary.
        let rows: Vec<PositionRow> = (0..2)
            .map(|i| PositionRow {
                position: i,
                token: 100 + i as i32,
                ref_nll: 1.0,
                model_nll: 2.0,
                kl: 0.25,
                agree: i == 0,
            })
            .collect();
        let path = std::env::temp_dir().join(format!(
            "mantle-compare-positions-{}.jsonl",
            std::process::id()
        ));
        write_positions(&path, &rows).unwrap();
        let body = std::fs::read_to_string(&path).unwrap();
        std::fs::remove_file(&path).unwrap();
        let lines: Vec<&str> = body.lines().collect();
        assert_eq!(lines.len(), 2);
        let back: serde_json::Value = serde_json::from_str(lines[1]).unwrap();
        assert_eq!(back["position"], 1);
        assert_eq!(back["token"], 101);
        assert_eq!(back["ref_nll"], 1.0);
        assert_eq!(back["model_nll"], 2.0);
        assert_eq!(back["kl"], 0.25);
        assert_eq!(back["agree"], false);
    }

    #[test]
    fn json_layout() {
        let stats = CompareStats {
            positions: 3,
            mean_kl: 0.125,
            median_kl: 0.1,
            p99_kl: 0.5,
            max_kl: 1.0,
            top1_agree: 1.0,
            ref_ppl: 2.5,
            model_ppl: 2.75,
        };
        let want = "{\n  \"positions\": 3,\n  \"mean_kl\": 0.125,\n  \"median_kl\": 0.1,\n  \"p99_kl\": 0.5,\n  \"max_kl\": 1.0,\n  \"top1_agree\": 1.0,\n  \"ref_ppl\": 2.5,\n  \"model_ppl\": 2.75\n}\n";
        assert_eq!(stats_json(&stats), want);
    }

    #[test]
    fn ref_cache_round_trips_tokens_and_log_probs() {
        let dir = std::env::temp_dir().join(format!("mantle-ref-cache-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        let cache = dir.join("test.mcref");
        let tokens = vec![1i32, 42, 7];
        let reference = vec![
            PositionLogProbs {
                log_probs: vec![-1.0, -0.5, -2.0],
                argmax: 1,
            },
            PositionLogProbs {
                log_probs: vec![-0.25, -3.0, -1.5],
                argmax: 0,
            },
        ];
        write_ref_cache(&cache, &tokens, &reference).expect("write cache");
        let (got_tokens, got_ref) = read_ref_cache(&cache).expect("read cache");
        assert_eq!(got_tokens, tokens);
        assert_eq!(got_ref.len(), 2);
        assert_eq!(got_ref[0].argmax, 1);
        assert_eq!(got_ref[0].log_probs, reference[0].log_probs);
        assert_eq!(got_ref[1].argmax, 0);
        assert_eq!(got_ref[1].log_probs, reference[1].log_probs);

        let bad = dir.join("bad.mcref");
        std::fs::write(&bad, b"BADMAGIC").expect("write bad");
        assert!(read_ref_cache(&bad).is_err());
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn batch_row_json_includes_bytes_bpw_and_stats() {
        let stats = CompareStats {
            positions: 10,
            mean_kl: 0.25,
            median_kl: 0.2,
            p99_kl: 0.5,
            max_kl: 0.75,
            top1_agree: 0.9,
            ref_ppl: 4.0,
            model_ppl: 4.5,
        };
        let row = batch_row_json(Path::new("cand.mcf"), 1024, 3.25, &stats);
        let parsed: serde_json::Value = serde_json::from_str(&row).expect("valid json");
        assert_eq!(parsed["model"], "cand.mcf");
        assert_eq!(parsed["bytes"], 1024);
        assert_eq!(parsed["bpw"], 3.25);
        assert_eq!(parsed["positions"], 10);
        assert_eq!(parsed["mean_kl"], 0.25);
        assert_eq!(parsed["top1_agree"], 0.9);
    }

    #[test]
    fn compare_args_accept_tokenizer_overrides() {
        use clap::Parser;

        #[derive(Parser)]
        struct Cli {
            #[command(flatten)]
            compare: CompareArgs,
        }

        let cli = Cli::try_parse_from([
            "mantle",
            "ref.mcf",
            "text.txt",
            "cand.mcf",
            "--tokenizer-json",
            "tok/tokenizer.json",
            "--tokenizer-config",
            "tok/tokenizer_config.json",
        ])
        .expect("parse compare args");
        assert_eq!(
            cli.compare.tokenizer_json.as_deref(),
            Some(Path::new("tok/tokenizer.json"))
        );
        assert_eq!(
            cli.compare.tokenizer_config.as_deref(),
            Some(Path::new("tok/tokenizer_config.json"))
        );
    }
}
