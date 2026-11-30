//! `mantle compare`, ported from Go's `cmd/mantle/compare.go`.
//!
//! Measures how far a candidate model's next-token distributions are from a
//! reference model's over the same text: KL divergence at every position,
//! top-1 agreement, and both perplexities. Both models run the reference
//! tokenizer's tokens one at a time, as in Go, so the two sides score the same
//! prefix sequence.

use std::path::{Path, PathBuf};
use std::time::Instant;

use clap::Args;
use mantle_engine::forward::Model as ForwardModel;
use mantle_engine::generate::Model as GenModel;
use mantle_engine::kv::KvDtype;
use mantle_engine::loader::LoadOptions;
use mantle_tokenizer::Tokenizer;
use mantle_tokenizer::from_mcf::TokenizerPaths;

use crate::{BackendRequest, Engine, prepare_model};

/// Arguments for `mantle compare`, mirroring the Go flag set.
#[derive(Args, Debug)]
pub struct CompareArgs {
    /// Reference .mcf (for example the bf16 source)
    #[arg(long = "ref")]
    pub reference: PathBuf,

    /// .mcf to evaluate
    #[arg(short = 'm', long = "model")]
    pub model: PathBuf,

    /// Plain text to evaluate over (no chat template)
    #[arg(long = "text-file")]
    pub text_file: PathBuf,

    /// Evaluate at most this many tokens of the text
    #[arg(long = "max-tokens", default_value_t = 512)]
    pub max_tokens: i64,

    /// Backend for both models: cpu|cuda
    #[arg(long = "backend", default_value = "cpu", value_parser = ["cpu", "cuda"])]
    pub backend: String,

    /// Also write the result as JSON to this path
    #[arg(long = "json")]
    pub json: Option<PathBuf>,
}

/// Summary of the per-position divergence from the reference.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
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
struct PositionLogProbs {
    log_probs: Vec<f32>,
    argmax: usize,
}

/// Entry point used by the binary.
pub fn run(args: CompareArgs) -> Result<(), Box<dyn std::error::Error>> {
    let text = std::fs::read_to_string(&args.text_file)
        .map_err(|e| format!("compare: {}: {e}", args.text_file.display()))?;
    if args.max_tokens < 2 {
        return Err("compare: --max-tokens must be at least 2".into());
    }
    let max_tokens = args.max_tokens as usize;

    eprintln!("compare: loading reference {}", args.reference.display());
    let (mut reference_model, reference_tokenizer) =
        load(&args.reference, &args.backend, max_tokens + 1)?;
    let mut tokens = encode(&reference_tokenizer, &text)?;
    if tokens.len() > max_tokens {
        tokens.truncate(max_tokens);
    }
    if tokens.len() < 2 {
        return Err("compare: text has fewer than two tokens".into());
    }
    let started = Instant::now();
    let reference = score_reference(reference_model.as_mut(), &tokens)?;
    drop(reference_model);
    drop(reference_tokenizer);

    eprintln!(
        "compare: loading model {}, {} positions",
        args.model.display(),
        reference.len()
    );
    let (mut model, tokenizer) = load(&args.model, &args.backend, tokens.len() + 1)?;
    let own = encode(&tokenizer, &text)?;
    if own.len() < tokens.len() || own[..tokens.len()] != tokens[..] {
        return Err("compare: tokenizers disagree on the text; models are not comparable".into());
    }
    let stats = score_candidate(model.as_mut(), &tokens, &reference)?;
    eprintln!(
        "compare: scored {} positions in {:.2}s",
        stats.positions,
        started.elapsed().as_secs_f64()
    );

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
    Ok(())
}

/// Loads one side and its tokenizer, with the KV sized for the run.
fn load(
    path: &Path,
    backend: &str,
    max_context: usize,
) -> Result<(Box<dyn GenModel>, Tokenizer), Box<dyn std::error::Error>> {
    let load_opts = LoadOptions {
        build_quant_cache: true,
        cache_q8: false,
        cache_type: KvDtype::F32,
    };
    let paths = TokenizerPaths::default();
    let prepared = prepare_model(
        BackendRequest {
            model: path,
            tokenizer_paths: &paths,
            backend,
            max_context,
            cuda_permitted: true,
        },
        &load_opts,
    )?;
    let model: Box<dyn GenModel> = match prepared.engine {
        Engine::Cpu(instance) => Box::new(ForwardModel::new(*instance)?),
        #[cfg(feature = "cuda")]
        Engine::Cuda(device) => device,
    };
    Ok((model, prepared.tokenizer))
}

fn encode(tokenizer: &Tokenizer, text: &str) -> Result<Vec<i32>, String> {
    Ok(tokenizer
        .encode(text)
        .map_err(|e| e.to_string())?
        .iter()
        .map(|&id| id as i32)
        .collect())
}

/// Runs the reference over every token but the last, keeping each position's
/// log-probabilities and argmax.
fn score_reference(
    model: &mut dyn GenModel,
    tokens: &[i32],
) -> Result<Vec<PositionLogProbs>, String> {
    model.reset();
    let mut out = Vec::with_capacity(tokens.len() - 1);
    for &tok in &tokens[..tokens.len() - 1] {
        let logits = model.forward_token(tok)?;
        let mut log_probs = vec![0.0f32; logits.len()];
        let argmax = log_softmax_into(&mut log_probs, &logits);
        out.push(PositionLogProbs { log_probs, argmax });
    }
    Ok(out)
}

/// Scores the candidate's distribution at every position against the
/// reference's, accumulating KL and both negative log-likelihoods.
fn score_candidate(
    model: &mut dyn GenModel,
    tokens: &[i32],
    reference: &[PositionLogProbs],
) -> Result<CompareStats, String> {
    model.reset();
    let mut kls = Vec::with_capacity(reference.len());
    let mut agree = 0usize;
    let mut ref_nll = 0.0f64;
    let mut model_nll = 0.0f64;
    for (i, &tok) in tokens[..tokens.len() - 1].iter().enumerate() {
        let logits = model.forward_token(tok)?;
        if logits.len() != reference[i].log_probs.len() {
            return Err(format!(
                "vocab size {} differs from reference {}",
                logits.len(),
                reference[i].log_probs.len()
            ));
        }
        let mut log_probs = vec![0.0f32; logits.len()];
        let argmax = log_softmax_into(&mut log_probs, &logits);
        kls.push(kl_divergence(&reference[i].log_probs, &log_probs));
        if argmax == reference[i].argmax {
            agree += 1;
        }
        let next = tokens[i + 1] as usize;
        ref_nll -= f64::from(reference[i].log_probs[next]);
        model_nll -= f64::from(log_probs[next]);
    }
    Ok(summarize_compare(&kls, agree, ref_nll, model_nll))
}

/// Writes log(softmax(logits)) into `dst` and returns the argmax (the first
/// maximum, as Go's `>` comparison leaves it).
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
        // Go: sorted[min(n-1, int(math.Ceil(p*n))-1)]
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

/// Go's `json.MarshalIndent` of the stats struct: two-space indent, field
/// order, Go float formatting, trailing newline.
fn stats_json(stats: &CompareStats) -> String {
    use tplparser::go_json_number;
    let number = |v: f64| go_json_number(v).unwrap_or_else(|_| "null".into());
    let body = format!(
        "{{\n  \"positions\": {},\n  \"mean_kl\": {},\n  \"median_kl\": {},\n  \"p99_kl\": {},\n  \"max_kl\": {},\n  \"top1_agree\": {},\n  \"ref_ppl\": {},\n  \"model_ppl\": {}\n}}\n",
        stats.positions,
        number(stats.mean_kl),
        number(stats.median_kl),
        number(stats.p99_kl),
        number(stats.max_kl),
        number(stats.top1_agree),
        number(stats.ref_ppl),
        number(stats.model_ppl)
    );
    body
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
    fn summary_matches_go_percentiles() {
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
    fn json_is_go_shaped() {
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
        let want = "{\n  \"positions\": 3,\n  \"mean_kl\": 0.125,\n  \"median_kl\": 0.1,\n  \"p99_kl\": 0.5,\n  \"max_kl\": 1,\n  \"top1_agree\": 1,\n  \"ref_ppl\": 2.5,\n  \"model_ppl\": 2.75\n}\n";
        assert_eq!(stats_json(&stats), want);
    }
}
