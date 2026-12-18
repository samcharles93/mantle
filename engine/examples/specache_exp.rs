//! SpeCache 1-bit / 2-bit GPU key proxy + speculative host prefetch evaluation.
//!
//! Evaluates dense KV, pure 1-bit / 2-bit KV (no exact fetch control), Oracle
//! Top-K, live 1-bit / 2-bit proxy + exact F16/Q8 fetch, and speculative
//! lookahead (`q_{t-1}` and `LookupDrafter`-drafted `q_{t+1}`) on realistic
//! long-context multi-turn agentic trajectories with buried needles and bulky
//! tool dumps.
//!
//! Usage:
//!   RAYON_NUM_THREADS=4 cargo run --release -p mantle-engine --example specache_exp -- \
//!       /work/models/mcf/Qwen3-1.7B.k4.mcf --ctx 2048,4096 --kv f16

use std::path::Path;
use std::time::Instant;

use mantle_engine::forward::Model;
use mantle_engine::kv::KvDtype;
use mantle_engine::loader::{LoadOptions, load_model};
use mantle_engine::lookup::{LookupDrafter, PromptLookup};
use mantle_engine::specache::{
    ProxyBits, SpecacheConfig, SpecacheMode, SpecacheStats, compute_hardware_budget,
};
use mantle_testkit::argmax_i32;
use mantle_tokenizer::Tokenizer;
use mantle_tokenizer::from_mcf::{TokenizerPaths, load_tokenizer_bytes};

const NEEDLES: [(&str, &str); 4] = [
    ("incident_id", "INC-48291"),
    ("rollback_sha", "7f4c9a2e"),
    ("canary_port", "8473"),
    ("owner_handle", "mira-sre"),
];

struct CliArgs {
    model_path: String,
    ctx_lens: Vec<usize>,
    k_values: Vec<usize>,
    kv_dtype: KvDtype,
    steps: usize,
    greedy_steps: usize,
    sinks: usize,
    recent: usize,
    ablate_uncal: bool,
}

fn parse_args() -> CliArgs {
    let args: Vec<String> = std::env::args().collect();
    let model_path = args
        .get(1)
        .expect(
            "usage: specache_exp <model.mcf> [--ctx 2048,4096] [--kv f16|q8] [--k 64,128,256,512]",
        )
        .clone();
    let mut ctx_lens = vec![2048usize, 4096];
    let mut k_values = vec![64usize, 128, 256, 512];
    let mut kv_dtype = KvDtype::F16;
    let mut steps = 32usize;
    let mut greedy_steps = 48usize;
    let mut sinks = 4usize;
    let mut recent = 32usize;
    let mut ablate_uncal = false;

    let mut i = 2;
    while i < args.len() {
        match args[i].as_str() {
            "--ctx" => {
                i += 1;
                ctx_lens = args[i]
                    .split(',')
                    .map(|s| s.trim().parse().expect("ctx len"))
                    .collect();
            }
            "--k" => {
                i += 1;
                k_values = args[i]
                    .split(',')
                    .map(|s| s.trim().parse().expect("k value"))
                    .collect();
            }
            "--kv" => {
                i += 1;
                kv_dtype = match args[i].as_str() {
                    "f16" => KvDtype::F16,
                    "q8" => KvDtype::Q8,
                    "f32" => KvDtype::F32,
                    other => panic!("unknown kv dtype: {other}"),
                };
            }
            "--steps" => {
                i += 1;
                steps = args[i].parse().expect("steps");
            }
            "--greedy-steps" => {
                i += 1;
                greedy_steps = args[i].parse().expect("greedy-steps");
            }
            "--sinks" => {
                i += 1;
                sinks = args[i].parse().expect("sinks");
            }
            "--recent" => {
                i += 1;
                recent = args[i].parse().expect("recent");
            }
            "--ablate-uncal" => {
                ablate_uncal = true;
            }
            other => panic!("unknown flag: {other}"),
        }
        i += 1;
    }

    CliArgs {
        model_path,
        ctx_lens,
        k_values,
        kv_dtype,
        steps,
        greedy_steps,
        sinks,
        recent,
        ablate_uncal,
    }
}

/// Build a realistic multi-turn agentic trajectory of exact length `target_tokens`
/// with 4 distinct facts placed in the prefix & early-middle (strictly inside the
/// middle sparse candidate range `[sinks .. target_tokens - recent)`), bulky tool
/// call dumps in the middle, and a structured JSON follow-up prompt at the tail.
fn build_agentic_prompt(
    tokenizer: &Tokenizer,
    target_tokens: usize,
    sinks: usize,
    recent: usize,
) -> (Vec<i32>, Vec<(&'static str, usize)>) {
    let prefix = concat!(
        "System: You are an automated incident-response coding agent. ",
        "Track every ticket identifier, commit hash, port number, and SRE owner across tool calls.\n\n",
        "User: Triage the checkout-api latency spike on cluster eu-west-2.\n",
        "Tool[pagerduty.get_incident]: {\"incident_id\": \"INC-48291\", \"severity\": \"sev1\", ",
        "\"service\": \"checkout-api\", \"region\": \"eu-west-2\", ",
        "\"started_at\": \"2026-12-16T08:14:22Z\", \"summary\": \"p99 latency exceeded 1800ms\"}\n",
        "Assistant: Acknowledged incident INC-48291. Inspecting recent deployments and canary routing.\n",
        "Tool[deploy.history]: {\"current_sha\": \"e91b03d4\", \"rollback_sha\": \"7f4c9a2e\", ",
        "\"deployed_by\": \"ci-bot\", \"pipeline\": 99412, \"artifact\": \"checkout-api:v4.18.2\"}\n",
        "Assistant: Recorded rollback candidate 7f4c9a2e. Now scanning pod logs and service manifests.\n",
    );

    let mid_needle = concat!(
        "Tool[routing.describe_canary]: {\"service\": \"checkout-api\", \"canary_port\": 8473, ",
        "\"weight_pct\": 15, \"owner_handle\": \"mira-sre\", \"escalation_channel\": \"#ops-checkout\"}\n",
        "Assistant: Noted canary port 8473 and on-call owner mira-sre. Continuing bulky log inspection.\n",
    );

    let tail = concat!(
        "\nUser: Stop reading logs. Based strictly on the earlier incident and routing tool outputs, ",
        "emit a single-line JSON object for the rollback tool with exact keys ",
        "\"incident_id\", \"rollback_sha\", \"canary_port\", and \"owner_handle\" and nothing else.\n",
        "Assistant: {"
    );

    let encode = |text: &str| -> Vec<i32> {
        tokenizer
            .encode(text)
            .unwrap_or_else(|e| panic!("encode failed: {e}"))
            .into_iter()
            .map(|id| id as i32)
            .collect()
    };

    let prefix_toks = encode(prefix);
    let mid_needle_toks = encode(mid_needle);
    let tail_toks = encode(tail);

    let fixed_len = prefix_toks.len() + mid_needle_toks.len() + tail_toks.len();
    assert!(
        target_tokens > fixed_len + 64,
        "target_tokens ({target_tokens}) too small for fixed agentic prompt ({fixed_len})"
    );
    let filler_budget = target_tokens - fixed_len;
    let pre_mid_budget = filler_budget / 5; // Place 2nd needle pair ~20-25% into context.
    let post_mid_budget = filler_budget - pre_mid_budget;

    let make_filler = |budget: usize, seed_base: usize| -> Vec<i32> {
        let mut out = Vec::with_capacity(budget + 128);
        let mut idx = seed_base;
        while out.len() < budget {
            let chunk = match idx % 4 {
                0 => format!(
                    "Tool[kubectl.logs shard={idx}]: {{\"ts\":\"2026-12-16T08:{:02}:{:02}Z\",\"pod\":\"checkout-api-{:02}\",\"level\":\"WARN\",\"latency_ms\":{},\"upstream\":\"inventory-svc\",\"retries\":{},\"trace_id\":\"tr-{:08x}\",\"pool_wait_ms\":{}}}\n",
                    (idx / 60) % 60,
                    idx % 60,
                    idx % 12,
                    420 + (idx * 37) % 1400,
                    idx % 4,
                    idx.wrapping_mul(2654435761) & 0xffff_ffff,
                    18 + (idx * 13) % 190
                ),
                1 => format!(
                    "Tool[metrics.query step={idx}]: {{\"metric\":\"http_server_duration_ms\",\"p50\":{},\"p90\":{},\"p99\":{},\"rps\":{},\"error_rate\":0.{:03},\"cpu_pct\":{},\"rss_mb\":{}}}\n",
                    45 + (idx * 7) % 80,
                    210 + (idx * 19) % 350,
                    980 + (idx * 53) % 900,
                    1100 + (idx * 29) % 600,
                    5 + (idx * 11) % 75,
                    52 + (idx * 3) % 41,
                    1420 + (idx * 17) % 512
                ),
                2 => format!(
                    "Tool[git.diff hunk={idx}]: @@ -{},12 +{},14 @@ fn reserve_cart(ctx: &Context, sku: u64) -> Result<Hold> {{\n-    let timeout = Duration::from_millis({});\n+    let timeout = Duration::from_millis({});\n     let conn = pool.acquire_shard({}).await?;\n     conn.execute_batch(sku, {}).await\n}}\n",
                    100 + idx * 7,
                    102 + idx * 7,
                    150 + (idx % 5) * 25,
                    250 + (idx % 5) * 50,
                    idx % 16,
                    16 + (idx % 8) * 4
                ),
                _ => format!(
                    "Tool[sql.explain query={idx}]: {{\"table\":\"cart_holds\",\"index\":\"idx_cart_shard_{}\",\"rows_scanned\":{},\"rows_returned\":{},\"buffer_hits\":{},\"buffer_reads\":{},\"exec_ms\":{}.{}}}\n",
                    idx % 8,
                    1200 + (idx * 97) % 18000,
                    1 + idx % 32,
                    400 + (idx * 41) % 3200,
                    12 + (idx * 23) % 240,
                    14 + (idx * 5) % 85,
                    idx % 10
                ),
            };
            let toks = encode(&chunk);
            out.extend_from_slice(&toks);
            idx += 1;
        }
        out.truncate(budget);
        out
    };

    let filler_a = make_filler(pre_mid_budget, 1);
    let filler_b = make_filler(post_mid_budget, 1001);

    let mut prompt = Vec::with_capacity(target_tokens);
    prompt.extend_from_slice(&prefix_toks);
    prompt.extend_from_slice(&filler_a);
    let mid_needle_offset = prompt.len();
    prompt.extend_from_slice(&mid_needle_toks);
    prompt.extend_from_slice(&filler_b);
    prompt.extend_from_slice(&tail_toks);
    assert_eq!(prompt.len(), target_tokens);

    // Locate each needle's token position inside `prompt` so we prove none fall
    // inside the pinned sinks `[0..sinks)` or recent window `[L-recent..L)`.
    let find_subseq = |haystack: &[i32], needle_str: &str, start_hint: usize| -> usize {
        let sub = encode(needle_str);
        if let Some(pos) = haystack[start_hint..]
            .windows(sub.len())
            .position(|w| w == sub.as_slice())
        {
            return start_hint + pos;
        }
        // Fallback: decode prefix chunk-by-chunk if BPE merges leading quote/space.
        let needle_alt = format!("\"{needle_str}");
        let sub2 = encode(&needle_alt);
        if let Some(pos) = haystack[start_hint..]
            .windows(sub2.len())
            .position(|w| w == sub2.as_slice())
        {
            return start_hint + pos;
        }
        start_hint
    };

    let positions = vec![
        (NEEDLES[0].0, find_subseq(&prompt, NEEDLES[0].1, 0)),
        (NEEDLES[1].0, find_subseq(&prompt, NEEDLES[1].1, 0)),
        (
            NEEDLES[2].0,
            find_subseq(&prompt, NEEDLES[2].1, mid_needle_offset),
        ),
        (
            NEEDLES[3].0,
            find_subseq(&prompt, NEEDLES[3].1, mid_needle_offset),
        ),
    ];
    for &(name, pos) in &positions {
        assert!(
            pos >= sinks && pos + 8 < target_tokens - recent,
            "needle {name} at token {pos} fell outside middle pool [{sinks}..{})",
            target_tokens - recent
        );
    }
    (prompt, positions)
}

fn kl_divergence_f64(ref_logits: &[f32], test_logits: &[f32]) -> f64 {
    assert_eq!(ref_logits.len(), test_logits.len());
    let log_probs = |xs: &[f32]| -> (Vec<f64>, f64) {
        let mut max_v = f64::NEG_INFINITY;
        for &x in xs {
            let xf = f64::from(x);
            if xf > max_v {
                max_v = xf;
            }
        }
        let mut sum_exp = 0.0f64;
        for &x in xs {
            sum_exp += (f64::from(x) - max_v).exp();
        }
        let lse = max_v + sum_exp.ln();
        let lp: Vec<f64> = xs.iter().map(|&x| f64::from(x) - lse).collect();
        (lp, lse)
    };
    let (lp_ref, _) = log_probs(ref_logits);
    let (lp_test, _) = log_probs(test_logits);
    let mut kl = 0.0f64;
    for (&r, &t) in lp_ref.iter().zip(&lp_test) {
        let p = r.exp();
        if p > 1e-18 {
            kl += p * (r - t);
        }
    }
    kl.max(0.0)
}

struct EvalResult {
    label: String,
    k: usize,
    mean_kl: f64,
    max_kl: f64,
    top1_agree: f64,
    mass_recall: f64,
    oracle_overlap: f64,
    prefetch_hit: f64,
    drafted_hit: Option<f64>,
    fallback_hit: Option<f64>,
    lookup_propose_rate: Option<f64>,
    lookup_exact_acc: Option<f64>,
    vram_cache_hit: f64,
    needles_found: usize,
    greedy_preview: String,
    elapsed_s: f64,
}

fn count_needles(text: &str) -> usize {
    NEEDLES
        .iter()
        .filter(|&&(_, val)| text.contains(val))
        .count()
}

/// Evaluate one configuration using teacher-forced 32-step KL/top-1/recall/prefetch
/// plus free-running greedy fact retrieval.
#[allow(clippy::too_many_arguments)]
fn evaluate_config(
    model: &mut Model,
    tokenizer: &Tokenizer,
    prompt: &[i32],
    prefill_len: usize,
    ref_tokens: &[i32],
    ref_logits: &[Vec<f32>],
    label: &str,
    cfg: SpecacheConfig,
    greedy_steps: usize,
    use_lookup_drafter: bool,
) -> EvalResult {
    let t0 = Instant::now();
    assert!(
        model.rewind_with_specache(prefill_len),
        "rewind_with_specache failed at {prefill_len}"
    );
    model.enable_specache(cfg);

    let steps = ref_logits.len();
    let mut kl_sum = 0.0f64;
    let mut kl_max = 0.0f64;
    let mut top1_hits = 0usize;

    let mut drafter = LookupDrafter::new(PromptLookup::new(4));
    let mut draft_buf = Vec::new();
    let mut history: Vec<i32> = prompt[..prefill_len].to_vec();
    let mut lookup_proposed = 0usize;
    let mut lookup_correct = 0usize;
    let mut lookup_opportunities = 0usize;

    // Teacher-forced 32-step pass: step 0 feeds prompt[prefill_len] (last prompt
    // token), step s >= 1 feeds ref_tokens[s - 1].
    for s in 0..steps {
        let tok = if s == 0 {
            prompt[prefill_len]
        } else {
            ref_tokens[s - 1]
        };
        history.push(tok);

        let logits = model.forward_token(tok).expect("forward_token");
        let kl = kl_divergence_f64(&ref_logits[s], &logits);
        kl_sum += kl;
        if kl > kl_max {
            kl_max = kl;
        }
        if argmax_i32(&logits) == ref_tokens[s] {
            top1_hits += 1;
        }

        // Causal lookup-drafted prefetch for step `s + 1` (strictly using `history`
        // up to and including `tok`, NEVER peeking at `ref_tokens[s]`).
        if use_lookup_drafter && s + 1 < steps {
            lookup_opportunities += 1;
            drafter.propose(&history, &mut draft_buf);
            if let Some(&draft_tok) = draft_buf.first() {
                lookup_proposed += 1;
                if draft_tok == ref_tokens[s] {
                    lookup_correct += 1;
                }
                model
                    .specache_probe_draft(draft_tok)
                    .expect("specache_probe_draft");
            } else {
                model.specache_clear_draft();
            }
        }
    }

    let tf_stats: SpecacheStats = model
        .specache_stats()
        .cloned()
        .expect("specache stats missing");

    // Free-running greedy fact-retrieval decode from `prefill_len`.
    assert!(model.rewind_with_specache(prefill_len));
    let mut greedy_cfg = cfg;
    greedy_cfg.track_exact_metrics = false;
    model.enable_specache(greedy_cfg);

    let mut greedy_history: Vec<i32> = prompt[..prefill_len].to_vec();
    let mut generated: Vec<i32> = Vec::with_capacity(greedy_steps);
    let mut next_tok = prompt[prefill_len];
    for g in 0..greedy_steps {
        greedy_history.push(next_tok);
        let logits = model.forward_token(next_tok).expect("greedy forward");
        let pred = argmax_i32(&logits);
        generated.push(pred);

        if use_lookup_drafter && g + 1 < greedy_steps {
            drafter.propose(&greedy_history, &mut draft_buf);
            if let Some(&draft_tok) = draft_buf.first() {
                model.specache_probe_draft(draft_tok).expect("greedy probe");
            } else {
                model.specache_clear_draft();
            }
        }
        next_tok = pred;
    }

    let gen_u32: Vec<u32> = generated.iter().map(|&id| id as u32).collect();
    let decoded = tokenizer
        .decode(&gen_u32)
        .unwrap_or_else(|_| "<decode_err>".into());
    let full_json = format!("{{{decoded}");
    let needles_found = count_needles(&full_json);
    let preview: String = full_json.replace('\n', " ").chars().take(92).collect();

    EvalResult {
        label: label.to_string(),
        k: cfg.top_k,
        mean_kl: kl_sum / steps as f64,
        max_kl: kl_max,
        top1_agree: 100.0 * top1_hits as f64 / steps as f64,
        mass_recall: 100.0 * tf_stats.mean_mass_recall(),
        oracle_overlap: 100.0 * tf_stats.mean_oracle_overlap(),
        prefetch_hit: 100.0 * tf_stats.prefetch_hit_rate(),
        drafted_hit: (tf_stats.drafted_prefetch_total > 0)
            .then_some(100.0 * tf_stats.drafted_prefetch_hit_rate()),
        fallback_hit: (tf_stats.fallback_prefetch_total > 0)
            .then_some(100.0 * tf_stats.fallback_prefetch_hit_rate()),
        lookup_propose_rate: use_lookup_drafter
            .then_some(100.0 * lookup_proposed as f64 / lookup_opportunities.max(1) as f64),
        lookup_exact_acc: (use_lookup_drafter && lookup_proposed > 0)
            .then_some(100.0 * lookup_correct as f64 / lookup_proposed as f64),
        vram_cache_hit: 100.0 * tf_stats.vram_cache_hit_rate(),
        needles_found,
        greedy_preview: preview,
        elapsed_s: t0.elapsed().as_secs_f64(),
    }
}

fn main() {
    let args = parse_args();
    let path = Path::new(&args.model_path);
    let file_bytes = std::fs::metadata(path).expect("model metadata").len();
    let weights_mib = file_bytes as f64 / (1024.0 * 1024.0);

    let mcf_file = mcf::File::map(path).expect("mcf map");
    let (tok_json, tok_cfg) =
        load_tokenizer_bytes(&mcf_file, &TokenizerPaths::default()).expect("tokenizer bytes");
    let tokenizer = Tokenizer::from_slices(&tok_json, &tok_cfg).expect("tokenizer");

    let max_ctx = args.ctx_lens.iter().copied().max().unwrap_or(4096) + args.greedy_steps + 64;
    println!(
        "=== SpeCache Experiment: {} ({:.1} MiB on disk, host KV={:?}) ===",
        path.file_name().unwrap().to_string_lossy(),
        weights_mib,
        args.kv_dtype
    );

    let instance = load_model(
        path,
        max_ctx,
        &LoadOptions {
            build_quant_cache: true,
            cache_q8: false,
            cache_type: args.kv_dtype,
            ..LoadOptions::default()
        },
    )
    .expect("load model");

    let n_layers = instance.layers.len();
    let n_head = instance.head_count;
    let kv_heads = instance.layers[0].head_kv;
    let head_dim = instance.layers[0].head_dim;
    println!(
        "Architecture: layers={n_layers}, n_head={n_head}, kv_heads={kv_heads} (GQA {n_head}/{kv_heads}), head_dim={head_dim}, sinks={}, recent={}",
        args.sinks, args.recent
    );

    let mut model = Model::new(instance).expect("model");

    for &ctx_len in &args.ctx_lens {
        println!("\n======================================================================");
        println!(
            "Context Length L = {ctx_len} tokens (host KV={:?})",
            args.kv_dtype
        );
        println!("======================================================================");

        let (prompt, needle_pos) =
            build_agentic_prompt(&tokenizer, ctx_len, args.sinks, args.recent);
        println!(
            "Needle token positions (all strictly in middle pool [{}..{})):",
            args.sinks,
            ctx_len - args.recent
        );
        for (name, pos) in &needle_pos {
            println!("  {name:14} -> pos {pos}");
        }

        // Prefill prompt[..L-1] ONCE using the fast batched GEMM prefill path.
        model.disable_specache();
        model.reset();
        let prefill_len = ctx_len - 1;
        let t_pf = Instant::now();
        model
            .prefill(&prompt[..prefill_len])
            .expect("batched prefill");
        println!(
            "Prefill ({prefill_len} toks) finished in {:.2}s (batched={})",
            t_pf.elapsed().as_secs_f64(),
            model.prefill_stats().batched
        );

        // Dense baseline: generate `steps` reference logits + greedy tokens,
        // plus `greedy_steps` total greedy output for needle verification.
        let mut ref_logits: Vec<Vec<f32>> = Vec::with_capacity(args.steps);
        let mut ref_tokens: Vec<i32> = Vec::with_capacity(args.greedy_steps);
        let mut tok = prompt[prefill_len];
        let t_dense = Instant::now();
        for s in 0..args.greedy_steps {
            let logits = model.forward_token(tok).expect("dense step");
            let pred = argmax_i32(&logits);
            if s < args.steps {
                ref_logits.push(logits);
            }
            ref_tokens.push(pred);
            tok = pred;
        }
        let ref_u32: Vec<u32> = ref_tokens.iter().map(|&id| id as u32).collect();
        let dense_decoded = tokenizer
            .decode(&ref_u32)
            .unwrap_or_else(|_| "<decode_err>".into());
        let dense_json = format!("{{{dense_decoded}");
        let dense_needles = count_needles(&dense_json);
        println!(
            "Dense baseline ({} greedy toks, {:.2}s): needles={dense_needles}/4  output={:?}",
            args.greedy_steps,
            t_dense.elapsed().as_secs_f64(),
            dense_json
                .replace('\n', " ")
                .chars()
                .take(120)
                .collect::<String>()
        );

        let mut results: Vec<EvalResult> = Vec::new();

        // Pure 1-bit & 2-bit KV controls (NO exact host fetch).
        for (label, bits) in [
            ("Pure 1-bit KV (no fetch)", ProxyBits::OneBit),
            ("Pure 2-bit KV (no fetch)", ProxyBits::TwoBit),
        ] {
            results.push(evaluate_config(
                &mut model,
                &tokenizer,
                &prompt,
                prefill_len,
                &ref_tokens,
                &ref_logits,
                label,
                SpecacheConfig {
                    mode: SpecacheMode::PureQuant { bits },
                    top_k: 0,
                    sinks: args.sinks,
                    recent: args.recent,
                    calibrate_channels: true,
                    hot_cache_mult: 0,
                    track_exact_metrics: false,
                },
                args.greedy_steps,
                false,
            ));
        }

        // Optional ablation: uncalibrated vs channel-calibrated 1-bit proxy at K=128.
        if args.ablate_uncal {
            results.push(evaluate_config(
                &mut model,
                &tokenizer,
                &prompt,
                prefill_len,
                &ref_tokens,
                &ref_logits,
                "1-bit Proxy UNCAL (live)",
                SpecacheConfig {
                    mode: SpecacheMode::ProxyLive {
                        bits: ProxyBits::OneBit,
                    },
                    top_k: 128,
                    sinks: args.sinks,
                    recent: args.recent,
                    calibrate_channels: false,
                    hot_cache_mult: 2,
                    track_exact_metrics: true,
                },
                args.greedy_steps,
                false,
            ));
        }

        // Group runs by proxy bit-width so `reconfigure` reuses the encoded
        // prefix proxy across all K values and modes of the same bit-width.
        for &k in &args.k_values {
            results.push(evaluate_config(
                &mut model,
                &tokenizer,
                &prompt,
                prefill_len,
                &ref_tokens,
                &ref_logits,
                "Oracle Top-K",
                SpecacheConfig {
                    mode: SpecacheMode::OracleTopK,
                    top_k: k,
                    sinks: args.sinks,
                    recent: args.recent,
                    calibrate_channels: true,
                    hot_cache_mult: 2,
                    track_exact_metrics: true,
                },
                args.greedy_steps,
                false,
            ));
        }

        // 1-bit proxy family (reuses 1-bit prefix proxy across all K & modes).
        for &k in &args.k_values {
            for (label, mode) in [
                (
                    "1-bit Proxy + Exact (live)",
                    SpecacheMode::ProxyLive {
                        bits: ProxyBits::OneBit,
                    },
                ),
                (
                    "1-bit Spec q_{t-1} (0-stall)",
                    SpecacheMode::SpeculativePrevQuery {
                        bits: ProxyBits::OneBit,
                        fetch_misses: false,
                    },
                ),
            ] {
                results.push(evaluate_config(
                    &mut model,
                    &tokenizer,
                    &prompt,
                    prefill_len,
                    &ref_tokens,
                    &ref_logits,
                    label,
                    SpecacheConfig {
                        mode,
                        top_k: k,
                        sinks: args.sinks,
                        recent: args.recent,
                        calibrate_channels: true,
                        hot_cache_mult: 2,
                        track_exact_metrics: true,
                    },
                    args.greedy_steps,
                    false,
                ));
            }
        }

        // 2-bit proxy family (reuses 2-bit prefix proxy across all K & modes).
        for &k in &args.k_values {
            for (label, mode, use_lookup) in [
                (
                    "2-bit Proxy + Exact (live)",
                    SpecacheMode::ProxyLive {
                        bits: ProxyBits::TwoBit,
                    },
                    false,
                ),
                (
                    "2-bit Spec q_{t-1} (0-stall)",
                    SpecacheMode::SpeculativePrevQuery {
                        bits: ProxyBits::TwoBit,
                        fetch_misses: false,
                    },
                    false,
                ),
                (
                    "2-bit Spec Lookup+q_{t-1}",
                    SpecacheMode::SpeculativeDrafted {
                        bits: ProxyBits::TwoBit,
                        fetch_misses: false,
                    },
                    true,
                ),
            ] {
                results.push(evaluate_config(
                    &mut model,
                    &tokenizer,
                    &prompt,
                    prefill_len,
                    &ref_tokens,
                    &ref_logits,
                    label,
                    SpecacheConfig {
                        mode,
                        top_k: k,
                        sinks: args.sinks,
                        recent: args.recent,
                        calibrate_channels: true,
                        hot_cache_mult: 2,
                        track_exact_metrics: true,
                    },
                    args.greedy_steps,
                    use_lookup,
                ));
            }
        }

        // Sort table cleanly: controls (k==0) first, then ascending K with fixed
        // method order inside each K.
        let method_rank = |label: &str| -> usize {
            match label {
                "Pure 1-bit KV (no fetch)" => 0,
                "Pure 2-bit KV (no fetch)" => 1,
                "1-bit Proxy UNCAL (live)" => 2,
                "Oracle Top-K" => 3,
                "1-bit Proxy + Exact (live)" => 4,
                "2-bit Proxy + Exact (live)" => 5,
                "1-bit Spec q_{t-1} (0-stall)" => 6,
                "2-bit Spec q_{t-1} (0-stall)" => 7,
                "2-bit Spec Lookup+q_{t-1}" => 8,
                _ => 9,
            }
        };
        results.sort_by_key(|r| (r.k, method_rank(&r.label)));

        println!(
            "\n| {:<28} | {:>4} | {:>8} | {:>8} | {:>6} | {:>7} | {:>7} | {:>7} | {:>7} | {:>6} | {:>5} |",
            "Method",
            "K",
            "MeanKL",
            "MaxKL",
            "Top1%",
            "Recall%",
            "OracOv%",
            "PrefHit",
            "LRUHit%",
            "Needle",
            "Time"
        );
        println!(
            "|------------------------------|------|----------|----------|--------|---------|---------|---------|---------|--------|-------|"
        );
        println!(
            "| {:<28} | {:>4} | {:>8.5} | {:>8.5} | {:>5.1}% | {:>6.2}% | {:>6.2}% | {:>7} | {:>7} | {:>4}/4 | {:>5} |",
            format!("Dense {:?} baseline", args.kv_dtype),
            ctx_len,
            0.0,
            0.0,
            100.0,
            100.0,
            100.0,
            "-",
            "-",
            dense_needles,
            "-"
        );
        for r in &results {
            let k_str = if r.k == 0 {
                format!("{ctx_len}")
            } else {
                format!("{}", r.k)
            };
            let recall_str = if r.label.starts_with("Pure") {
                "-".to_string()
            } else {
                format!("{:6.2}%", r.mass_recall)
            };
            let orac_str = if r.label.starts_with("Pure") {
                "-".to_string()
            } else {
                format!("{:6.2}%", r.oracle_overlap)
            };
            let pref_str = if r.prefetch_hit > 0.0 {
                format!("{:6.2}%", r.prefetch_hit)
            } else {
                "-".to_string()
            };
            let lru_str = if r.vram_cache_hit > 0.0 {
                format!("{:6.2}%", r.vram_cache_hit)
            } else {
                "-".to_string()
            };
            println!(
                "| {:<28} | {:>4} | {:>8.5} | {:>8.5} | {:>5.1}% | {:>7} | {:>7} | {:>7} | {:>7} | {:>4}/4 | {:>4.1}s |",
                r.label,
                k_str,
                r.mean_kl,
                r.max_kl,
                r.top1_agree,
                recall_str,
                orac_str,
                pref_str,
                lru_str,
                r.needles_found,
                r.elapsed_s
            );
            if let (Some(prop), Some(dh), Some(fh)) =
                (r.lookup_propose_rate, r.drafted_hit, r.fallback_hit)
            {
                let acc = r.lookup_exact_acc.unwrap_or(0.0);
                println!(
                    "    -> Lookup detail (K={}): propose={prop:.1}%, token_acc={acc:.1}%, drafted_prefetch_hit={dh:.2}%, fallback_hit={fh:.2}%",
                    r.k
                );
            }
        }

        // Print greedy outputs for quick qualitative sanity inspection.
        println!("\nGreedy output samples (L={ctx_len}):");
        for r in &results {
            if r.label.starts_with("Pure") || r.k == 128 || r.k == 256 {
                println!(
                    "  [{:<28} K={:>3}] ({}/4) {}",
                    r.label, r.k, r.needles_found, r.greedy_preview
                );
            }
        }

        // Print exact RTX 3050 (4 GB VRAM, PCIe 4.0 x8 = 12 GB/s) hardware budget table.
        // Available KV VRAM = 4096 MiB - weights_mib - 384 MiB runtime/activations overhead.
        let kv_vram_budget = (4096.0 - weights_mib - 384.0).max(256.0);
        println!(
            "\n--- Hardware Budget: RTX 3050 4 GB VRAM ({kv_vram_budget:.0} MiB KV budget after {:.0} MiB weights + 384 MiB runtime), PCIe 4.0 x8 (12 GB/s) ---",
            weights_mib
        );
        println!(
            "| {:<10} | {:>4} | {:>9} | {:>9} | {:>6} | {:>10} | {:>10} | {:>9} | {:>9} | {:>9} | {:>9} |",
            "Proxy",
            "K",
            "DenseMiB",
            "SpecMiB",
            "Ratio",
            "DenseMaxL",
            "SpecMaxL",
            "RawDMA/t",
            "EffDMA/t",
            "PrevMiss",
            "LookMiss"
        );
        println!(
            "|------------|------|-----------|-----------|--------|------------|------------|-----------|-----------|-----------|-----------|"
        );
        for bits in [ProxyBits::OneBit, ProxyBits::TwoBit] {
            for &k in &args.k_values {
                // Pull measured LRU hot-cache hit rate and speculative prefetch hit rates from this run.
                let lru_hit = results
                    .iter()
                    .find(|r| {
                        r.k == k && r.label == format!("{} Proxy + Exact (live)", bits.label())
                    })
                    .map_or(0.0, |r| r.vram_cache_hit / 100.0);
                let pref_hit = results
                    .iter()
                    .find(|r| {
                        r.k == k && r.label == format!("{} Spec q_{{t-1}} (0-stall)", bits.label())
                    })
                    .map_or(0.0, |r| r.prefetch_hit / 100.0);
                let look_hit = results
                    .iter()
                    .find(|r| r.k == k && r.label == "2-bit Spec Lookup+q_{t-1}")
                    .map(|r| r.prefetch_hit / 100.0);
                for &eval_ctx in &[ctx_len, 32768usize] {
                    let b = compute_hardware_budget(
                        n_layers,
                        kv_heads,
                        head_dim,
                        args.kv_dtype,
                        bits,
                        eval_ctx,
                        k,
                        args.sinks,
                        args.recent,
                        2,
                        kv_vram_budget,
                        12.0,
                        lru_hit,
                        pref_hit,
                    );
                    let look_str = match (bits, look_hit) {
                        (ProxyBits::TwoBit, Some(lh)) => {
                            let bl = compute_hardware_budget(
                                n_layers,
                                kv_heads,
                                head_dim,
                                args.kv_dtype,
                                bits,
                                eval_ctx,
                                k,
                                args.sinks,
                                args.recent,
                                2,
                                kv_vram_budget,
                                12.0,
                                lru_hit,
                                lh,
                            );
                            format!("{:>6.2}ms", bl.sync_miss_stall_ms)
                        }
                        _ => "        -".to_string(),
                    };
                    println!(
                        "| {:<10} | {:>4} | {:>7.1}MB | {:>7.1}MB | {:>5.1}x | {:>10} | {:>10} | {:>6.2} MB | {:>6.2}ms | {:>6.2}ms | {:>9} |",
                        format!("{}@{}k", bits.label(), eval_ctx / 1024),
                        k,
                        b.dense_kv_mib,
                        b.specache_vram_mib,
                        b.vram_compression,
                        b.dense_max_ctx,
                        b.specache_max_ctx,
                        b.raw_dma_mb_per_tok,
                        b.effective_dma_ms,
                        b.sync_miss_stall_ms,
                        look_str
                    );
                }
            }
        }
    }
}
