//! `mantle trace`: trace one prompt's prefill to JSON, with a per-tensor
//! summary file beside it.
//!
//! Gemma 4 per-layer input vectors are not captured, so the trace omits them
//! and prints why.
//!
//! `--routing-out` also writes which experts every MoE layer chose for each
//! token, with each layer's expert count and bytes per expert, so expert
//! placement and caching can be judged against real traffic. `--selection-out`
//! writes the KV positions each QSA attention layer selected for each token.
//! `--generate` continues greedily after the prompt so those files cover decode
//! as well.

use std::io::{BufWriter, Write};
use std::path::{Path, PathBuf};

use clap::{ArgMatches, Args};
use mantle_engine::forward::Model as DenseModel;
use mantle_engine::loader::LoadOptions;
use mantle_engine::runner::Runner;
use mantle_engine::runtime::{Instance, MoEExperts, TraceSink};
use mantle_tokenizer::from_mcf::TokenizerPaths;

use crate::config;
use crate::inspect::Exit;
use crate::staged::StagedOutput;
use crate::{BackendRequest, Engine, paths, prepare_model, render_prompt};

/// Arguments for `mantle trace`.
#[derive(Args, Debug)]
#[command(group(clap::ArgGroup::new("model-arg").args(["model_pos", "model"]).required(true)))]
#[command(group(clap::ArgGroup::new("prompt-arg").args(["prompt_pos", "prompt"]).required(true)))]
pub struct TraceArgs {
    /// Path to the .mcf model
    #[arg(index = 1, value_name = "MODEL")]
    model_pos: Option<PathBuf>,

    /// Prompt text to trace
    #[arg(index = 2, value_name = "PROMPT")]
    prompt_pos: Option<String>,

    /// Path to the .mcf model
    #[arg(
        short = 'm',
        long = "model",
        value_name = "PATH",
        help_heading = "Model"
    )]
    model: Option<PathBuf>,

    /// Directory containing .mcf models
    #[arg(
        long = "models-path",
        alias = "path",
        value_name = "DIR",
        env = "MANTLE_MODELS_DIR",
        help_heading = "Model"
    )]
    models_path: Option<String>,

    /// Maximum context in tokens (0 uses model maximum)
    #[arg(
        short = 'c',
        long = "max-context",
        value_name = "TOKENS",
        visible_aliases = ["max-ctx", "ctx"],
        env = "MANTLE_MAX_CONTEXT",
        default_value_t = 4096,
        help_heading = "Model"
    )]
    max_context: usize,

    /// Execution backend (tracing always runs on CPU)
    #[arg(
        long = "backend",
        env = "MANTLE_BACKEND",
        default_value = "auto",
        value_parser = ["auto", "cpu", "cuda", "metal", "vulkan"],
        help_heading = "Model"
    )]
    backend: String,

    /// KV cache precision (also `-ct`; defaults to q8)
    #[arg(
        long = "cache-type",
        value_name = "TYPE",
        default_value = "q8",
        value_parser = ["f32", "f16", "q8", "fp4"],
        help_heading = "Model"
    )]
    cache_type: String,

    /// Override the tokenizer.json path
    #[arg(long = "tokenizer-json", value_name = "PATH", help_heading = "Model")]
    tokenizer_json: Option<PathBuf>,

    /// Override the tiktoken.model rank file path
    #[arg(long = "tiktoken-model", value_name = "PATH", help_heading = "Model")]
    tiktoken_model: Option<PathBuf>,

    /// Override the tekken.json file path
    #[arg(long = "tekken-json", value_name = "PATH", help_heading = "Model")]
    tekken_json: Option<PathBuf>,

    /// Override the tokenizer_config.json path
    #[arg(long = "tokenizer-config", value_name = "PATH", help_heading = "Model")]
    tokenizer_config: Option<PathBuf>,

    /// Chat template text or path to a .jinja file
    #[arg(
        long = "chat-template",
        value_name = "TEMPLATE",
        help_heading = "Model"
    )]
    chat_template: Option<String>,

    /// Prompt text to trace
    #[arg(long = "prompt", value_name = "TEXT", help_heading = "Prompt")]
    prompt: Option<String>,

    /// Optional system prompt
    #[arg(long = "system", value_name = "TEXT", help_heading = "Prompt")]
    system: Option<String>,

    /// Disable chat template rendering
    #[arg(long = "no-template", help_heading = "Prompt")]
    no_template: bool,

    /// Output trace JSON path
    #[arg(
        long = "out",
        value_name = "PATH",
        default_value = "traces/mantle-trace.json",
        help_heading = "Output"
    )]
    out: PathBuf,

    /// Summary JSON path (defaults to `<out>` with `.summary.json` extension)
    #[arg(long = "summary-out", value_name = "PATH", help_heading = "Output")]
    summary_out: Option<PathBuf>,

    /// Write per-token MoE expert selections to this JSON file
    #[arg(long = "routing-out", value_name = "PATH", help_heading = "Output")]
    routing_out: Option<PathBuf>,

    /// Write per-token QSA KV selections to this JSON file
    #[arg(long = "selection-out", value_name = "PATH", help_heading = "Output")]
    selection_out: Option<PathBuf>,

    /// Greedy tokens to generate after the prompt (routing/selections only)
    #[arg(
        long = "generate",
        value_name = "N",
        default_value_t = 0,
        help_heading = "Output"
    )]
    generate: usize,

    /// Write only routing/selection files, omitting activations and summary
    #[arg(long = "no-activations", help_heading = "Output")]
    no_activations: bool,
}

/// Runs `mantle trace`.
pub fn run(mut args: TraceArgs, matches: &ArgMatches) -> Result<(), Box<dyn std::error::Error>> {
    let prompt = crate::required(args.prompt_pos.take(), args.prompt.take());
    let model = crate::required(args.model_pos.take(), args.model.take());
    if prompt.trim().is_empty() {
        return Err(Exit("error: --prompt is required".into()).into());
    }
    if args.no_activations && args.routing_out.is_none() && args.selection_out.is_none() {
        return Err(Exit(
            "error: --no-activations requires --routing-out or --selection-out".into(),
        )
        .into());
    }
    // Tracing reads CPU activations, so use the CPU unless `--backend` was set.
    let backend = if config::was_set(matches, "backend") {
        args.backend.clone()
    } else {
        "cpu".to_string()
    };

    let model_flag = model.to_string_lossy();
    let model = paths::resolve_model_arg(Some(&model_flag), args.models_path.as_deref())?;
    let shown = model.to_string_lossy().into_owned();
    let meta = std::fs::metadata(&model).map_err(|err| Exit(format!("error: {shown}: {err}")))?;
    if meta.is_dir() || !shown.to_lowercase().ends_with(".mcf") {
        return Err(Exit("error: mantle trace only supports .mcf files".into()).into());
    }

    eprintln!("loading MCF model path={shown}");
    let load_opts = LoadOptions {
        build_quant_cache: true,
        cache_q8: false,
        cache_type: crate::kv_dtype(&args.cache_type),
        ..LoadOptions::default()
    };
    let tokenizer_paths = TokenizerPaths {
        tokenizer_json: args.tokenizer_json.clone(),
        tokenizer_config: args.tokenizer_config.clone(),
        tiktoken_model: args.tiktoken_model.clone(),
        tekken_json: args.tekken_json.clone(),
    };
    let crate::Prepared {
        engine,
        tokenizer,
        gen_defaults,
        tok_cfg,
        hf_cfg,
        arch,
        ..
    } = prepare_model(
        BackendRequest {
            model: &model,
            tokenizer_paths: &tokenizer_paths,
            backend: &backend,
            max_context: Some(args.max_context),
            loops: None,
            loops_optional: false,
            loop_exit: None,
            cpu_only: None,
            profile: false,
            mtp: false,
            mtp_steps: None,
            draft_verify_rollback: crate::DraftVerifyRollbackArg::Auto,
            draft_model: None,
            draft_tokens: 0,
            draft_confidence: 0.0,
            draft_codebook_placement: crate::DraftCodebookPlacementArg::Auto,
            specache: None,
            fp4_kv: args.cache_type == "fp4",
        },
        &load_opts,
    )
    .map_err(|err| Exit(format!("error: load mcf model: {err}")))?;

    #[allow(clippy::infallible_destructuring_match)]
    let instance = match engine {
        Engine::Cpu(instance) => instance,
        #[cfg(feature = "cuda")]
        Engine::Cuda(_) => {
            return Err(Exit(format!(
                "error: trace requires CPU SIMD runtime, got {}",
                std::any::type_name::<mantle_cuda::DeviceModel>()
            ))
            .into());
        }
        #[cfg(feature = "metal")]
        Engine::Metal(_) => {
            return Err(Exit(format!(
                "error: trace requires CPU SIMD runtime, got {}",
                std::any::type_name::<mantle_metal::MetalModel>()
            ))
            .into());
        }
        #[cfg(feature = "vulkan")]
        Engine::Vulkan(_) => {
            return Err(Exit(format!(
                "error: trace requires CPU SIMD runtime, got {}",
                std::any::type_name::<mantle_vulkan::VulkanModel>()
            ))
            .into());
        }
    };
    let mut runner = Runner::load(*instance)?;
    let moe_layers = moe_layer_info(runner.instance());
    if args.routing_out.is_some() && moe_layers.is_empty() {
        return Err(Exit("error: --routing-out needs a model with routed experts".into()).into());
    }
    let qsa_layers = qsa_layer_info(runner.instance());
    if args.selection_out.is_some() && qsa_layers.is_empty() {
        return Err(Exit("error: --selection-out needs a model with QSA indexers".into()).into());
    }
    if runner.instance().per_layer_inputs.is_some() {
        eprintln!(
            "trace: this model has per-layer inputs; per_layer_residual_outputs, \
             per_layer_inputs_raw and per_layer_inputs_projected are not captured, \
             so they are omitted"
        );
    }

    let Some(model) = runner.dense_mut() else {
        return Err(Exit(format!("error: trace does not support {arch}")).into());
    };
    let prompt_text = if args.no_template {
        if let Some(warning) = crate::no_template_bos_warning(
            &prompt,
            &tokenizer,
            &tok_cfg,
            &hf_cfg,
            &arch,
            args.chat_template.as_deref(),
        ) {
            eprintln!("warning: {warning}");
        }
        prompt.clone()
    } else {
        render_prompt(
            args.system.as_deref(),
            &prompt,
            &tokenizer,
            &tok_cfg,
            &hf_cfg,
            &arch,
            args.chat_template.as_deref(),
            &mantle_engine::multimodal::MediaInput::default(),
            None,
            false,
        )?
        .text
    };
    let token_ids: Vec<u32> = tokenizer
        .encode(&prompt_text)
        .map_err(|err| Exit(format!("error: encode prompt: {err}")))?;
    let tokens: Vec<i32> = token_ids.iter().map(|&id| id as i32).collect();

    let stop = if args.no_template {
        mantle_app::stops::stop_tokens(&tokenizer, &gen_defaults)
    } else {
        mantle_app::stops::stop_tokens_for_resolved(
            &tokenizer,
            &gen_defaults,
            &tok_cfg,
            &hf_cfg,
            &arch,
            args.chat_template.as_deref(),
        )
    };
    let plan = Collect {
        activations: !args.no_activations,
        generate: args.generate,
        stop: &stop,
    };
    let mut trace = collect(model, &tokens, &plan)
        .map_err(|err| Exit(format!("error: trace prompt: {err}")))?;

    if let Some(path) = &args.routing_out {
        let routing = RoutingJson {
            model: &shown,
            prompt_tokens: token_ids.len(),
            generated_tokens: trace.routes.len() - token_ids.len(),
            layers: &moe_layers,
            tokens: &trace.routes,
        };
        write_json(path, &routing).map_err(|err| Exit(format!("error: write routing: {err}")))?;
        eprintln!(
            "routing saved routing_path={} prompt_tokens={} generated_tokens={} moe_layers={}",
            path.display(),
            routing.prompt_tokens,
            routing.generated_tokens,
            moe_layers.len()
        );
    }
    if let Some(path) = &args.selection_out {
        let selection = SelectionJson {
            model: &shown,
            prompt_tokens: token_ids.len(),
            generated_tokens: trace.selections.len() - token_ids.len(),
            layers: &qsa_layers,
            tokens: &trace.selections,
        };
        write_json(path, &selection)
            .map_err(|err| Exit(format!("error: write selection: {err}")))?;
        eprintln!(
            "selection saved selection_path={} prompt_tokens={} generated_tokens={} qsa_layers={}",
            path.display(),
            selection.prompt_tokens,
            selection.generated_tokens,
            qsa_layers.len()
        );
    }
    if args.no_activations {
        return Ok(());
    }

    trace.prompt = prompt;
    trace.rendered_prompt = prompt_text;
    trace.token_ids = tokens;
    trace.tokens = token_ids
        .iter()
        .map(|&id| tokenizer.token_string(id).to_string())
        .collect();
    if let Ok(next) = tokenizer.decode(&[trace.next_token_id as u32]) {
        trace.next_token = next;
    }

    write_json(&args.out, &TraceJson::new(&trace))
        .map_err(|err| Exit(format!("error: write trace: {err}")))?;
    let summary_path = args
        .summary_out
        .clone()
        .unwrap_or_else(|| args.out.with_extension("summary.json"));
    write_json(&summary_path, &SummaryJson::new(&shown, &trace))
        .map_err(|err| Exit(format!("error: write summary: {err}")))?;

    eprintln!(
        "trace saved trace_path={} summary_path={} prompt_tokens={} next_token_id={} next_token={}",
        args.out.display(),
        summary_path.display(),
        token_ids.len(),
        trace.next_token_id,
        trace.next_token
    );
    Ok(())
}

/// One MoE layer's shape, for sizing a cache from the routing file.
#[derive(serde::Serialize, Debug, PartialEq)]
struct MoeLayerInfo {
    layer: usize,
    experts: usize,
    top_k: usize,
    /// Stored bytes of one routed expert (gate, up and down).
    expert_bytes: usize,
}

/// Every MoE layer's expert count and the stored size of one routed expert.
fn moe_layer_info(instance: &Instance) -> Vec<MoeLayerInfo> {
    instance
        .layers
        .iter()
        .enumerate()
        .filter_map(|(layer, l)| {
            let moe = l.moe.as_ref()?;
            let experts = moe.experts.len();
            let routed = match &moe.experts {
                MoEExperts::Separate(list) => list
                    .iter()
                    .map(|e| e.gate.raw().len() + e.up.raw().len() + e.down.raw().len())
                    .sum::<usize>(),
                MoEExperts::Stacked(stacked) => {
                    stacked.gate_up.raw().len() + stacked.down.raw().len()
                }
            };
            (experts > 0).then(|| MoeLayerInfo {
                layer,
                experts,
                top_k: moe.top_k,
                expert_bytes: routed / experts,
            })
        })
        .collect()
}

/// One token's routing: the experts each MoE layer chose, in layer order.
#[derive(serde::Serialize, Debug, Clone, PartialEq)]
struct TokenRoutes {
    token: i32,
    /// Generated after the prompt rather than part of it.
    decode: bool,
    layers: Vec<LayerRoute>,
}

#[derive(serde::Serialize, Debug, Clone, PartialEq)]
struct LayerRoute {
    layer: usize,
    experts: Vec<usize>,
    weights: Vec<f32>,
}

/// The routing file.
#[derive(serde::Serialize)]
struct RoutingJson<'a> {
    model: &'a str,
    prompt_tokens: usize,
    generated_tokens: usize,
    layers: &'a [MoeLayerInfo],
    tokens: &'a [TokenRoutes],
}

/// One QSA indexer layer's shape, for interpreting per-token selections.
#[derive(serde::Serialize, Debug, PartialEq)]
struct QsaLayerInfo {
    layer: usize,
    heads: usize,
    head_dim: usize,
    budget: usize,
    compress_ratio: usize,
}

/// Every QSA layer's indexer configuration, in layer order.
fn qsa_layer_info(instance: &Instance) -> Vec<QsaLayerInfo> {
    instance
        .layers
        .iter()
        .enumerate()
        .filter_map(|(layer, l)| {
            let indexer = l.qsa_indexer.as_ref()?;
            Some(QsaLayerInfo {
                layer,
                heads: indexer.heads,
                head_dim: indexer.head_dim,
                budget: indexer.budget,
                compress_ratio: indexer.compress_ratio,
            })
        })
        .collect()
}

/// One token's QSA selections: the KV positions each sparse layer attended to.
#[derive(serde::Serialize, Debug, Clone, PartialEq)]
struct TokenSelections {
    token: i32,
    decode: bool,
    layers: Vec<LayerSelection>,
}

#[derive(serde::Serialize, Debug, Clone, PartialEq)]
struct LayerSelection {
    layer: usize,
    positions: Vec<usize>,
}

/// The QSA selection file.
#[derive(serde::Serialize)]
struct SelectionJson<'a> {
    model: &'a str,
    prompt_tokens: usize,
    generated_tokens: usize,
    layers: &'a [QsaLayerInfo],
    tokens: &'a [TokenSelections],
}

/// The fields of a trace JSON, in output order.
///
/// `inputs_embeds` is not stored; it is `hidden_states[0]`.
#[derive(Default)]
struct PromptTrace {
    prompt: String,
    rendered_prompt: String,
    token_ids: Vec<i32>,
    tokens: Vec<String>,
    /// Index `state`, then token, then lane; `state` 0 is the embedding.
    hidden_states: Vec<Vec<Vec<f32>>>,
    attention_outputs: Vec<Vec<Vec<f32>>>,
    ffn_outputs: Vec<Vec<Vec<f32>>>,
    post_ffn_hidden_states: Vec<Vec<Vec<f32>>>,
    last_token_logits: Vec<f32>,
    next_token_id: i32,
    next_token: String,
    /// Prompt tokens, then any generated ones.
    routes: Vec<TokenRoutes>,
    /// QSA attention selections per token (empty on layers attending densely).
    selections: Vec<TokenSelections>,
}

/// One token's captures.
#[derive(Default)]
struct TokenCapture {
    activations: bool,
    /// Index `layer + 1`: `0` is the embedding output.
    hidden: Vec<Vec<f32>>,
    attention: Vec<Vec<f32>>,
    ffn: Vec<Vec<f32>>,
    post_ffn: Vec<Vec<f32>>,
    routes: Vec<LayerRoute>,
    selections: Vec<LayerSelection>,
}

impl TokenCapture {
    fn with_activations(layers: usize) -> Self {
        Self {
            activations: true,
            hidden: vec![Vec::new(); layers + 1],
            attention: vec![Vec::new(); layers],
            ffn: vec![Vec::new(); layers],
            post_ffn: vec![Vec::new(); layers],
            routes: Vec::new(),
            selections: Vec::new(),
        }
    }
}

impl TraceSink for TokenCapture {
    fn hidden_state(&mut self, layer: i32, values: &[f32]) {
        if self.activations {
            self.hidden[(layer + 1) as usize] = values.to_vec();
        }
    }

    fn attention_output(&mut self, layer: usize, values: &[f32]) {
        if self.activations {
            self.attention[layer] = values.to_vec();
        }
    }

    fn ffn_output(&mut self, layer: usize, values: &[f32]) {
        if self.activations {
            self.ffn[layer] = values.to_vec();
        }
    }

    fn post_ffn_hidden(&mut self, layer: usize, values: &[f32]) {
        if self.activations {
            self.post_ffn[layer] = values.to_vec();
        }
    }

    fn attention_selection(&mut self, layer: usize, positions: &[usize]) {
        self.selections.push(LayerSelection {
            layer,
            positions: positions.to_vec(),
        });
    }

    fn router_selection(&mut self, layer: usize, indices: &[usize], weights: &[f32]) {
        self.routes.push(LayerRoute {
            layer,
            experts: indices.to_vec(),
            weights: weights.to_vec(),
        });
    }
}

/// What [`collect`] records beyond the prompt's routing.
struct Collect<'a> {
    /// Capture the prompt's activations for the trace file.
    activations: bool,
    /// Greedy tokens to generate after the prompt.
    generate: usize,
    /// Tokens that end generation early.
    stop: &'a [i32],
}

/// Resets, then runs one token at a time with the trace sink attached.
fn collect(model: &mut DenseModel, tokens: &[i32], plan: &Collect) -> Result<PromptTrace, String> {
    if tokens.is_empty() {
        return Err("no tokens to trace".into());
    }
    let layers = model.instance().layers.len();
    let mut trace = PromptTrace::default();
    let mut capture = TokenCapture::default();
    if plan.activations {
        capture = TokenCapture::with_activations(layers);
        trace.hidden_states = vec![Vec::new(); layers + 1];
        trace.attention_outputs = vec![Vec::new(); layers];
        trace.ffn_outputs = vec![Vec::new(); layers];
        trace.post_ffn_hidden_states = vec![Vec::new(); layers];
    }

    model.reset();
    for (index, &token) in tokens.iter().enumerate() {
        let logits = model
            .forward_token_with_trace(token, &mut capture)
            .map_err(|err| format!("trace token {index}: {err}"))?;
        trace.routes.push(TokenRoutes {
            token,
            decode: false,
            layers: std::mem::take(&mut capture.routes),
        });
        trace.selections.push(TokenSelections {
            token,
            decode: false,
            layers: std::mem::take(&mut capture.selections),
        });
        if index + 1 == tokens.len() {
            trace.next_token_id = argmax(&logits) as i32;
            if plan.activations {
                trace.last_token_logits = logits;
            }
        }
        if !plan.activations {
            continue;
        }
        for (layers, rows) in [
            (&mut trace.hidden_states, &mut capture.hidden),
            (&mut trace.attention_outputs, &mut capture.attention),
            (&mut trace.ffn_outputs, &mut capture.ffn),
            (&mut trace.post_ffn_hidden_states, &mut capture.post_ffn),
        ] {
            for (layer, row) in layers.iter_mut().zip(rows) {
                layer.push(std::mem::take(row));
            }
        }
    }
    let mut next = trace.next_token_id;
    for step in 0..plan.generate {
        if plan.stop.contains(&next) {
            break;
        }
        let mut capture = TokenCapture::default();
        let logits = model
            .forward_token_with_trace(next, &mut capture)
            .map_err(|err| format!("generated token {step}: {err}"))?;
        trace.routes.push(TokenRoutes {
            token: next,
            decode: true,
            layers: capture.routes,
        });
        trace.selections.push(TokenSelections {
            token: next,
            decode: true,
            layers: capture.selections,
        });
        next = argmax(&logits) as i32;
    }
    Ok(trace)
}

/// The first index of the largest value.
fn argmax(values: &[f32]) -> usize {
    let mut best = 0;
    for index in 1..values.len() {
        if values[index] > values[best] {
            best = index;
        }
    }
    best
}

/// One tensor's summary statistics.
#[derive(Clone, Debug, serde::Serialize)]
struct TensorStats {
    shape: Vec<i64>,
    mean: f64,
    std: f64,
    min: f64,
    max: f64,
    l2: f64,
}

/// Statistics over all rows, with a `[rows, columns]` shape.
fn matrix_stats(rows: &[Vec<f32>]) -> TensorStats {
    let columns = rows.first().map_or(0, Vec::len);
    tensor_stats(
        rows.iter().map(Vec::as_slice),
        vec![rows.len() as i64, columns as i64],
    )
}

/// Statistics over a vector.
fn vector_stats(values: &[f32]) -> TensorStats {
    tensor_stats(std::iter::once(values), vec![values.len() as i64])
}

/// Three `f64` passes in a fixed order, so the sums always round the same way.
fn tensor_stats<'a>(rows: impl Iterator<Item = &'a [f32]> + Clone, shape: Vec<i64>) -> TensorStats {
    let mut stats = TensorStats {
        shape,
        mean: 0.0,
        std: 0.0,
        min: 0.0,
        max: 0.0,
        l2: 0.0,
    };
    let Some(&first) = rows.clone().find_map(|row| row.first()) else {
        return stats;
    };
    let mut count = 0usize;
    let mut sum = 0.0f64;
    let mut min_v = f64::from(first);
    let mut max_v = min_v;
    for row in rows.clone() {
        count += row.len();
        for &value in row {
            let value = f64::from(value);
            sum += value;
            min_v = min_v.min(value);
            max_v = max_v.max(value);
        }
    }
    let count = count as f64;
    let mean = sum / count;
    let mut sum_sq = 0.0f64;
    for row in rows.clone() {
        for &value in row {
            let delta = f64::from(value) - mean;
            sum_sq += delta * delta;
        }
    }
    let mut l2 = 0.0f64;
    for row in rows {
        for &value in row {
            let value = f64::from(value);
            l2 += value * value;
        }
    }
    stats.mean = mean;
    stats.std = (sum_sq / count).sqrt();
    stats.min = min_v;
    stats.max = max_v;
    stats.l2 = l2.sqrt();
    stats
}

/// Writes `value` as indented JSON with a trailing newline.
fn write_json(
    path: &Path,
    value: &impl serde::Serialize,
) -> Result<(), Box<dyn std::error::Error>> {
    if path.as_os_str().is_empty() {
        return Err("empty output path".into());
    }
    if let Some(parent) = path.parent().filter(|p| !p.as_os_str().is_empty()) {
        std::fs::create_dir_all(parent)?;
    }
    let (staged, file) = StagedOutput::create(path)?;
    let mut out = BufWriter::new(file);
    serde_json::to_writer_pretty(&mut out, value)?;
    writeln!(out)?;
    out.flush()?;
    drop(out);
    staged.commit()?;
    Ok(())
}

/// The trace file. `inputs_embeds` is `hidden_states[0]`.
#[derive(serde::Serialize)]
struct TraceJson<'a> {
    #[serde(skip_serializing_if = "str::is_empty")]
    prompt: &'a str,
    #[serde(skip_serializing_if = "str::is_empty")]
    rendered_prompt: &'a str,
    token_ids: &'a [i32],
    #[serde(skip_serializing_if = "<[_]>::is_empty")]
    tokens: &'a [String],
    inputs_embeds: &'a [Vec<f32>],
    hidden_states: &'a [Vec<Vec<f32>>],
    #[serde(skip_serializing_if = "<[_]>::is_empty")]
    attention_outputs: &'a [Vec<Vec<f32>>],
    #[serde(skip_serializing_if = "<[_]>::is_empty")]
    ffn_outputs: &'a [Vec<Vec<f32>>],
    #[serde(skip_serializing_if = "<[_]>::is_empty")]
    post_ffn_hidden_states: &'a [Vec<Vec<f32>>],
    last_token_logits: &'a [f32],
    next_token_id: i32,
    #[serde(skip_serializing_if = "str::is_empty")]
    next_token: &'a str,
}

impl<'a> TraceJson<'a> {
    fn new(trace: &'a PromptTrace) -> Self {
        Self {
            prompt: &trace.prompt,
            rendered_prompt: &trace.rendered_prompt,
            token_ids: &trace.token_ids,
            tokens: &trace.tokens,
            inputs_embeds: trace.hidden_states.first().map_or(&[], Vec::as_slice),
            hidden_states: &trace.hidden_states,
            attention_outputs: &trace.attention_outputs,
            ffn_outputs: &trace.ffn_outputs,
            post_ffn_hidden_states: &trace.post_ffn_hidden_states,
            last_token_logits: &trace.last_token_logits,
            next_token_id: trace.next_token_id,
            next_token: &trace.next_token,
        }
    }
}

/// The summary file: statistics in place of the captured values.
#[derive(serde::Serialize)]
struct SummaryJson<'a> {
    model_path: &'a str,
    prompt: &'a str,
    rendered_prompt: &'a str,
    token_ids: &'a [i32],
    tokens: &'a [String],
    next_token_id: i32,
    next_token: &'a str,
    inputs_embeds: TensorStats,
    hidden_states: Vec<TensorStats>,
    #[serde(skip_serializing_if = "Vec::is_empty")]
    attention_outputs: Vec<TensorStats>,
    #[serde(skip_serializing_if = "Vec::is_empty")]
    ffn_outputs: Vec<TensorStats>,
    #[serde(skip_serializing_if = "Vec::is_empty")]
    post_ffn_hidden_states: Vec<TensorStats>,
    last_token_logits: TensorStats,
}

impl<'a> SummaryJson<'a> {
    fn new(model_path: &'a str, trace: &'a PromptTrace) -> Self {
        let per_layer = |layers: &[Vec<Vec<f32>>]| -> Vec<TensorStats> {
            layers.iter().map(|rows| matrix_stats(rows)).collect()
        };
        let hidden_states = per_layer(&trace.hidden_states);
        Self {
            model_path,
            prompt: &trace.prompt,
            rendered_prompt: &trace.rendered_prompt,
            token_ids: &trace.token_ids,
            tokens: &trace.tokens,
            next_token_id: trace.next_token_id,
            next_token: &trace.next_token,
            inputs_embeds: hidden_states
                .first()
                .cloned()
                .unwrap_or_else(|| matrix_stats(&[])),
            hidden_states,
            attention_outputs: per_layer(&trace.attention_outputs),
            ffn_outputs: per_layer(&trace.ffn_outputs),
            post_ffn_hidden_states: per_layer(&trace.post_ffn_hidden_states),
            last_token_logits: vector_stats(&trace.last_token_logits),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// One layer, two tokens, two lanes.
    fn small_trace() -> PromptTrace {
        PromptTrace {
            prompt: "<hi & bye>".to_string(),
            rendered_prompt: "a\u{2028}b\tc".to_string(),
            token_ids: vec![1, 2],
            tokens: vec!["<t>".to_string(), "Ċ".to_string()],
            hidden_states: vec![
                vec![vec![0.5, 1e-7], vec![0.0, 2.0]],
                vec![vec![3.5, -0.25], vec![4.0, 5.0]],
            ],
            attention_outputs: vec![vec![vec![1.5, 2.5], vec![3.5, 4.5]]],
            ffn_outputs: vec![vec![vec![5.5, 6.5], vec![7.5, 8.5]]],
            post_ffn_hidden_states: vec![vec![vec![9.5, 10.5], vec![11.5, 12.5]]],
            last_token_logits: vec![0.25, -1e21],
            next_token_id: 2,
            next_token: "<|end|>".to_string(),
            routes: Vec::new(),
            selections: Vec::new(),
        }
    }

    fn tiny_moe() -> Runner {
        let path = Path::new(env!("CARGO_MANIFEST_DIR"))
            .join("../oracle/minicpm5_moe/tiny-model/tiny.mcf");
        let instance = mantle_engine::loader::load_model(path, 64, &LoadOptions::default())
            .expect("load tiny MoE");
        Runner::load(instance).expect("runner")
    }

    fn routes_of(runner: &mut Runner, tokens: &[i32], plan: &Collect) -> Vec<TokenRoutes> {
        let model = runner.dense_mut().expect("dense");
        collect(model, tokens, plan).expect("collect").routes
    }

    /// Every token carries one route per MoE layer with `top_k` in-range
    /// experts, greedy continuation adds decode tokens, and skipping the
    /// activations leaves the routing as it was.
    #[test]
    fn routing_covers_every_moe_layer_and_the_continuation() {
        let mut runner = tiny_moe();
        let layers = moe_layer_info(runner.instance());
        assert!(!layers.is_empty(), "the fixture has routed experts");
        assert!(
            layers
                .iter()
                .all(|l| l.expert_bytes > 0 && l.top_k <= l.experts)
        );
        let prompt = [5, 9, 14, 3, 22];
        let routing_only = Collect {
            activations: false,
            generate: 4,
            stop: &[],
        };
        let with_activations = Collect {
            activations: true,
            generate: 4,
            stop: &[],
        };

        let trace = collect(runner.dense_mut().unwrap(), &prompt, &routing_only).unwrap();
        assert!(trace.hidden_states.is_empty());
        assert!(trace.attention_outputs.is_empty());
        assert!(trace.ffn_outputs.is_empty());
        assert!(trace.post_ffn_hidden_states.is_empty());
        assert!(trace.last_token_logits.is_empty());
        let routes = trace.routes;
        assert_eq!(routes.len(), prompt.len() + 4);
        assert_eq!(routes.iter().filter(|r| r.decode).count(), 4);
        for token in &routes {
            assert_eq!(token.layers.len(), layers.len());
            for (route, info) in token.layers.iter().zip(&layers) {
                assert_eq!(route.layer, info.layer);
                assert_eq!(route.experts.len(), info.top_k);
                assert!(route.experts.iter().all(|&e| e < info.experts));
            }
        }
        assert_eq!(routes, routes_of(&mut runner, &prompt, &with_activations));
        // Another prompt routes differently, so the comparison above can fail.
        assert_ne!(
            routes,
            routes_of(&mut runner, &[40, 2, 31, 17, 8], &routing_only)
        );
    }

    /// Generation stops before a stop token rather than routing it.
    #[test]
    fn generation_stops_at_a_stop_token() {
        let mut runner = tiny_moe();
        let prompt = [5, 9, 14, 3, 22];
        let free = routes_of(
            &mut runner,
            &prompt,
            &Collect {
                activations: false,
                generate: 3,
                stop: &[],
            },
        );
        let first = free[prompt.len()].token;
        let stopped = routes_of(
            &mut runner,
            &prompt,
            &Collect {
                activations: false,
                generate: 3,
                stop: &[first],
            },
        );
        assert_eq!(stopped.len(), prompt.len());
    }

    /// QSA layers stay silent while dense (`complete <= budget / compress_ratio`)
    /// and emit ascending in-range positions once sparse, across both prompt and
    /// generated continuation tokens.
    #[test]
    fn selection_covers_qsa_layers_past_dense_budget_and_continuation() {
        let path =
            Path::new(env!("CARGO_MANIFEST_DIR")).join("../oracle/qwen4_moe/tiny-model/tiny.mcf");
        let instance = mantle_engine::loader::load_model(path, 64, &LoadOptions::default())
            .expect("load tiny Qwen4");
        let mut runner = Runner::load(instance).expect("runner");
        let qsa = qsa_layer_info(runner.instance());
        assert_eq!(qsa.len(), 2);
        assert_eq!((qsa[0].layer, qsa[1].layer), (3, 7));
        let budget = qsa[0].budget;
        let ratio = qsa[0].compress_ratio;
        let dense_positions = (budget / ratio + 1) * ratio - 1;

        let prompt: Vec<i32> = (0..16).map(|i| 5 + (i * 7) % 30).collect();
        let selection_only = Collect {
            activations: false,
            generate: 3,
            stop: &[],
        };
        let with_activations = Collect {
            activations: true,
            generate: 3,
            stop: &[],
        };
        let trace = collect(runner.dense_mut().unwrap(), &prompt, &selection_only).unwrap();
        assert_eq!(trace.selections.len(), prompt.len() + 3);
        assert_eq!(trace.selections.iter().filter(|s| s.decode).count(), 3);
        for (pos, tok_sel) in trace.selections.iter().enumerate() {
            if pos < dense_positions {
                assert!(
                    tok_sel.layers.is_empty(),
                    "pos {pos} should attend densely without QSA selection"
                );
                continue;
            }
            assert_eq!(tok_sel.layers.len(), qsa.len(), "pos {pos}");
            for (sel, info) in tok_sel.layers.iter().zip(&qsa) {
                assert_eq!(sel.layer, info.layer);
                assert!(!sel.positions.is_empty());
                assert!(sel.positions.len() < info.budget + info.compress_ratio);
                assert!(sel.positions.windows(2).all(|w| w[0] < w[1]));
                assert!(*sel.positions.last().unwrap() <= pos);
            }
        }
        let full = collect(runner.dense_mut().unwrap(), &prompt, &with_activations).unwrap();
        assert_eq!(trace.selections, full.selections);
    }

    /// The trace has every field, with `inputs_embeds` equal to
    /// `hidden_states[0]`, and round-trips through JSON.
    #[test]
    fn trace_json_fields() {
        let trace = small_trace();
        let json = serde_json::to_value(TraceJson::new(&trace)).expect("serialise");
        assert_eq!(json["prompt"], "<hi & bye>");
        assert_eq!(json["inputs_embeds"], json["hidden_states"][0]);
        assert_eq!(json["hidden_states"][1][0], serde_json::json!([3.5, -0.25]));
        assert_eq!(json["last_token_logits"][1], f64::from(-1e21f32));
        assert_eq!(json["next_token_id"], 2);
        assert_eq!(json["next_token"], "<|end|>");
    }

    /// Empty per-layer captures are omitted from the summary, and statistics
    /// are computed per layer.
    #[test]
    fn summary_json_fields() {
        let mut trace = small_trace();
        trace.attention_outputs.clear();
        trace.ffn_outputs.clear();
        trace.post_ffn_hidden_states.clear();
        let json = serde_json::to_value(SummaryJson::new("m.mcf", &trace)).expect("serialise");
        for absent in ["attention_outputs", "ffn_outputs", "post_ffn_hidden_states"] {
            assert!(json.get(absent).is_none(), "{absent}");
        }
        assert_eq!(json["inputs_embeds"], json["hidden_states"][0]);
        let layer = &json["hidden_states"][1];
        assert_eq!(layer["shape"], serde_json::json!([2, 2]));
        assert_eq!(layer["mean"], 3.0625);
        assert_eq!(layer["min"], -0.25);
        assert_eq!(layer["max"], 5.0);
        assert_eq!(json["last_token_logits"]["shape"], serde_json::json!([2]));
    }

    #[test]
    fn matrix_stats_follow_row_order_even_with_empty_rows() {
        let matrix = matrix_stats(&[vec![], vec![1e20, 1.0], vec![], vec![-1e20, 0.25]]);
        let vector = vector_stats(&[1e20, 1.0, -1e20, 0.25]);
        assert_eq!(matrix.shape, [4, 0]);
        assert_eq!(matrix.mean, 0.0625);
        assert_eq!(matrix.std.to_bits(), vector.std.to_bits());
        assert_eq!(matrix.l2.to_bits(), vector.l2.to_bits());
        assert_eq!(matrix.min, vector.min);
        assert_eq!(matrix.max, vector.max);
        assert_eq!(matrix_stats(&[vec![]]).mean, 0.0);
    }

    #[test]
    fn streamed_trace_preserves_pretty_bytes_and_survives_a_failed_rewrite() {
        let (output, file) = StagedOutput::create(Path::new("trace-output.json")).unwrap();
        drop(file);
        let trace = small_trace();
        let value = TraceJson::new(&trace);
        let mut expected = serde_json::to_vec_pretty(&value).unwrap();
        expected.push(b'\n');
        write_json(output.path(), &value).unwrap();
        assert_eq!(std::fs::read(output.path()).unwrap(), expected);
        let invalid = std::collections::BTreeMap::from([(vec![1, 2], 3)]);
        assert!(write_json(output.path(), &invalid).is_err());
        assert_eq!(std::fs::read(output.path()).unwrap(), expected);
    }

    #[test]
    fn the_summary_path_replaces_the_extension() {
        let summary = |path: &str| Path::new(path).with_extension("summary.json");
        assert_eq!(
            summary("traces/mantle-trace.json"),
            PathBuf::from("traces/mantle-trace.summary.json")
        );
        assert_eq!(summary("trace"), PathBuf::from("trace.summary.json"));
        assert_eq!(
            summary("/a.d/trace"),
            PathBuf::from("/a.d/trace.summary.json")
        );
    }
}
