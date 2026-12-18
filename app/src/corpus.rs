//! Built-in multi-domain calibration corpora.
//!
//! Chat samples are rendered through the model's embedded template so
//! calibration sees the same turn boundaries, tool-call blocks and thinking
//! tags as real traffic; plain completion samples keep a fifth of the tokens
//! un-templated.

use std::error::Error;

use mantle_engine::detect_arch;
use mantle_engine::load_hf_config_bytes;
use mantle_tokenizer::Tokenizer;
use mantle_tokenizer::from_mcf::{TokenizerPaths, TokenizerSource, load_tokenizer_source};
use mcf::{File, SectionType};

use mantle_app::template::resolve::prompt_template;
use mantle_app::template::{Engine as TemplateEngine, Message, RenderOptions, Value};

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum CorpusPreset {
    Mixed,
    Code,
    Agent,
    Prose,
}

impl CorpusPreset {
    pub(crate) fn parse(raw: &str) -> Result<Self, String> {
        match raw.trim().to_ascii_lowercase().as_str() {
            "mixed" | "default" => Ok(Self::Mixed),
            "code" | "systems" => Ok(Self::Code),
            "agent" | "agentic" | "tools" => Ok(Self::Agent),
            "prose" | "text" | "natural" => Ok(Self::Prose),
            other => Err(format!(
                "unknown corpus {other:?} (use mixed, code, agent or prose)"
            )),
        }
    }
}

struct Sample {
    messages: &'static str,
    tools: Option<&'static str>,
    disable_thinking: bool,
    plain: Option<&'static str>,
}

const AGENT_TOOLS: &str = r#"[{"type":"function","function":{"name":"read_file","description":"Read a UTF-8 file from the workspace","parameters":{"type":"object","properties":{"path":{"type":"string","description":"Workspace-relative path"},"start_line":{"type":"integer"}},"required":["path"]}}},{"type":"function","function":{"name":"run_tests","description":"Run one test target","parameters":{"type":"object","properties":{"package":{"type":"string"},"filter":{"type":"string"},"release":{"type":"boolean"}},"required":["package"]}}}]"#;

const AGENT_TRACE: &str = r#"[
 {"role":"system","content":"You are a coding agent. Use the provided tools and cite exam files."},
 {"role":"user","content":"Find why config/loader.rs fails on an empty file list and propose a fix."},
 {"role":"assistant","content":"I will inspect the file list validation first.","tool_calls":[{"id":"call_1","type":"function","function":{"name":"read_file","arguments":{"path":"src/config/loader.rs","start_line":40}}}]},
 {"role":"tool","tool_call_id":"call_1","name":"read_file","content":"fn validate(files: &[PathBuf]) -> Result<(), Error> { if files.is_empty() { return Ok(()); } ... }"},
 {"role":"assistant","content":"The guard accepts an empty slice and later indexing panics. I will return a validation error when no files are configured and add a regression test for the empty list.","tool_calls":[{"id":"call_2","type":"function","function":{"name":"run_tests","arguments":{"package":"config","filter":"empty_files","release":false}}}]},
 {"role":"tool","tool_call_id":"call_2","name":"run_tests","content":"running 1 test\ntest config::empty_files ... failed: expected Err, got Ok\ntest result: FAILED. 0 passed; 1 failed"},
 {"role":"assistant","content":"Confirmed: test config::empty_files expects an error but validate returns Ok. The fix is to reject empty input at the boundary and document that --config requires at least one path."}
]"#;

const AGENT_SCHEMA_TRACE: &str = r#"[
 {"role":"system","content":"Answer using exact JSON types and enums."},
 {"role":"user","content":"Return a deployment record for staging with two replicas and a rolling strategy."},
 {"role":"assistant","content":"{\"environment\":\"staging\",\"replicas\":2,\"strategy\":\"rolling\",\"paths\":[\"/srv/app\",\"/var/log/app\"]}"}
]"#;

const CODE_RUST: &str = r#"[
 {"role":"user","content":"Implement a bounded ring buffer in Rust without unsafe, returning a clear error on overflow. Explain the ownership rules."},
 {"role":"assistant","content":"Wrap a VecDeque<T> with a capacity, reject zero capacity in the constructor, and return the displaced element on overflow. Because push returns Option<T>, no borrow of the buffer escapes, and pop_front hands ownership to the caller.\n\npub struct Ring<T> { items: VecDeque<T>, cap: usize }\nimpl<T> Ring<T> {\n    pub fn new(cap: usize) -> Result<Self, &'static str> {\n        if cap == 0 { return Err(\"capacity must be positive\"); }\n        Ok(Self { items: VecDeque::with_capacity(cap), cap })\n    }\n    pub fn push(&mut self, value: T) -> Option<T> {\n        let dropped = if self.items.len() == self.cap { self.items.pop_front() } else { None };\n        self.items.push_back(value);\n        dropped\n    }\n}"}
]"#;

const CODE_CUDA: &str = r#"[
 {"role":"user","content":"Show a tiled shared-memory matrix multiply kernel and explain the synchronization points."},
 {"role":"assistant","content":"Each thread loads one tile element into shared memory, calls __syncthreads(), accumulates the tile product, and calls __syncthreads() again before overwriting the shared tile. The first barrier makes the loaded tile visible to every thread; the second prevents a fast warp from replacing the tile while a slower warp still reads it.\n\n__global__ void matmul(const float* a, const float* b, float* c, int n) {\n  __shared__ float ta[16][16], tb[16][16];\n  int x = threadIdx.x, y = threadIdx.y;\n  float sum = 0.0f;\n  for (int tile = 0; tile < n; tile += 16) {\n    ta[y][x] = a[(blockIdx.y * 16 + y) * n + tile + x];\n    tb[y][x] = b[(tile + y) * n + blockIdx.x * 16 + x];\n    __syncthreads();\n    for (int k = 0; k < 16; ++k) sum += ta[y][k] * tb[k][x];\n    __syncthreads();\n  }\n  c[(blockIdx.y * 16 + y) * n + blockIdx.x * 16 + x] = sum;\n}"}
]"#;

const CODE_GO_SQL: &str = r#"[
 {"role":"user","content":"Write a Go HTTP handler that inserts a job row in SQLite inside a transaction and returns 201 with the new id."},
 {"role":"assistant","content":"Begin a transaction from the writer pool, insert the job with RETURNING id, commit, and map constraint failures to 409. Keep the read pool for queries and the single writer connection for mutations.\n\nfunc (s *Server) createJob(w http.ResponseWriter, r *http.Request) {\n    var req struct { Name string; Priority int }\n    if err := json.NewDecoder(r.Body).Decode(&req); err != nil { http.Error(w, err.Error(), http.StatusBadRequest); return }\n    tx, err := s.db.BeginTx(r.Context(), nil)\n    if err != nil { http.Error(w, err.Error(), http.StatusInternalServerError); return }\n    defer tx.Rollback()\n    var id int64\n    if err := tx.QueryRowContext(r.Context(), \"INSERT INTO jobs(name, priority) VALUES(?, ?) RETURNING id\", req.Name, req.Priority).Scan(&id); err != nil { http.Error(w, err.Error(), http.StatusConflict); return }\n    if err := tx.Commit(); err != nil { http.Error(w, err.Error(), http.StatusInternalServerError); return }\n    w.Header().Set(\"Content-Type\", \"application/json\")\n    w.WriteHeader(http.StatusCreated)\n    json.NewEncoder(w).Encode(map[string]int64{\"id\": id})\n}"}
]"#;

const CODE_DIFF: &str = r#"[
 {"role":"user","content":"Review this SQL query and explain the index it needs."},
 {"role":"assistant","content":"The query filters events by tenant and time range, then orders by created_at descending. A composite index on (tenant_id, created_at DESC) serves both the range predicate and the ordering, avoiding a temporary sort.\n\nSELECT id, kind, created_at FROM events WHERE tenant_id = $1 AND created_at >= $2 AND created_at < $3 ORDER BY created_at DESC LIMIT 100;\n\nAdding a second index on (kind) is unnecessary unless another query filters without tenant_id."}
]"#;

const REASONING_MATH: &str = r#"[
 {"role":"user","content":"A pump fills a tank at 12 litres per minute and a drain empties it at 5 litres per minute. The tank holds 840 litres and starts half full. How long until it is full if both run, and how long if the drain is closed after 20 minutes?"},
 {"role":"assistant","content":"Let us compute step by step. Net inflow with both open is 12 - 5 = 7 litres per minute. The tank starts at 420 litres, leaving 420 litres to fill. At 7 litres per minute that takes exactly 60 minutes. In the first 20 minutes the tank gains 20 * 7 = 140 litres, reaching 560 litres, so 280 litres remain. With the drain closed the rate is 12 litres per minute, and 280 / 12 = 23.3333 minutes, or 23 minutes 20 seconds. Total time in the second scenario is 20 + 23.3333 = 43.3333 minutes."}
]"#;

const REASONING_NO_THINK: &str = r#"[
 {"role":"user","content":"Which is larger, 3^5 times 2^4 or 5^3 times 2^5? Show the arithmetic."}
]"#;

const MULTILINGUAL: &str = r#"[
 {"role":"user","content":"请解释为什么流水线停顿会增加每条指令的周期数，并给出一个简短例子。"},
 {"role":"assistant","content":"流水线停顿发生时，后续指令必须等待前面的指令完成，因此每个时钟周期完成的指令数下降，平均每条指令所需周期数上升。例如一次缓存未命中需要 100 个周期，如果没有可切换的线程，译码阶段只能等待，CPI 就会显著增加。"},
 {"role":"user","content":"Explique brievement en francais pourquoi une boucle chaude qui tient dans le cache L1 est plus rapide qu'une boucle qui depasse le cache L2."},
 {"role":"assistant","content":"Une boucle qui tient dans le cache L1 evite les acces a la memoire principale. Les acces L1 ont une latence de quelques cycles, tandis que les acces L2 ou RAM coutent des dizaines de cycles et limitent le debit d'execution."}
]"#;

const PLAIN_PROSE: &str = r#"Mountain lakes settle into a pale blue in early autumn as the plankton bloom fades and the finer sediments reflect less green light. A hiker following the north ridge can see the thermocline change by watching the colour shift near the shallows, where cold groundwater enters and keeps the water clearer than the deeper basin.

The best time to measure dissolved oxygen is just before sunrise, because photosynthesis has paused while respiration continues through the night. Samples taken at two metre intervals from the surface to the sediment let a limnologist estimate both the compensation depth and the rate at which organic matter settles out of the upper layer."#;

const PLAIN_CODE: &str = r#"The scheduler keeps a min-heap keyed by a deadline. When a task completes, its children inherit the parent's slack budget and are inserted with the earliest usable start time. A worker that finds an expired deadline marks the subtree cancelled and wakes the supervisor through a single channel send. Keeping the cancellation flag in the task header means a late worker can observe it without locking the queue."#;

const SAMPLES_MIXED: &[Sample] = &[
    Sample {
        messages: AGENT_TRACE,
        tools: Some(AGENT_TOOLS),
        disable_thinking: false,
        plain: None,
    },
    Sample {
        messages: REASONING_MATH,
        tools: None,
        disable_thinking: false,
        plain: None,
    },
    Sample {
        messages: CODE_RUST,
        tools: None,
        disable_thinking: false,
        plain: None,
    },
    Sample {
        messages: "[]",
        tools: None,
        disable_thinking: false,
        plain: Some(PLAIN_PROSE),
    },
    Sample {
        messages: MULTILINGUAL,
        tools: None,
        disable_thinking: false,
        plain: None,
    },
    Sample {
        messages: CODE_CUDA,
        tools: None,
        disable_thinking: false,
        plain: None,
    },
    Sample {
        messages: AGENT_SCHEMA_TRACE,
        tools: None,
        disable_thinking: false,
        plain: None,
    },
    Sample {
        messages: REASONING_NO_THINK,
        tools: None,
        disable_thinking: true,
        plain: None,
    },
    Sample {
        messages: "[]",
        tools: None,
        disable_thinking: false,
        plain: Some(PLAIN_CODE),
    },
    Sample {
        messages: CODE_GO_SQL,
        tools: None,
        disable_thinking: false,
        plain: None,
    },
    Sample {
        messages: CODE_DIFF,
        tools: None,
        disable_thinking: false,
        plain: None,
    },
];

const SAMPLES_CODE: &[Sample] = &[
    Sample {
        messages: CODE_RUST,
        tools: None,
        disable_thinking: false,
        plain: None,
    },
    Sample {
        messages: CODE_CUDA,
        tools: None,
        disable_thinking: false,
        plain: None,
    },
    Sample {
        messages: CODE_GO_SQL,
        tools: None,
        disable_thinking: false,
        plain: None,
    },
    Sample {
        messages: CODE_DIFF,
        tools: None,
        disable_thinking: false,
        plain: None,
    },
    Sample {
        messages: "[]",
        tools: None,
        disable_thinking: false,
        plain: Some(PLAIN_CODE),
    },
];

const SAMPLES_AGENT: &[Sample] = &[
    Sample {
        messages: AGENT_TRACE,
        tools: Some(AGENT_TOOLS),
        disable_thinking: false,
        plain: None,
    },
    Sample {
        messages: AGENT_SCHEMA_TRACE,
        tools: None,
        disable_thinking: false,
        plain: None,
    },
    Sample {
        messages: "[]",
        tools: None,
        disable_thinking: false,
        plain: Some(PLAIN_CODE),
    },
];

const SAMPLES_PROSE: &[Sample] = &[
    Sample {
        messages: "[]",
        tools: None,
        disable_thinking: false,
        plain: Some(PLAIN_PROSE),
    },
    Sample {
        messages: MULTILINGUAL,
        tools: None,
        disable_thinking: false,
        plain: None,
    },
    Sample {
        messages: REASONING_MATH,
        tools: None,
        disable_thinking: false,
        plain: None,
    },
    Sample {
        messages: "[]",
        tools: None,
        disable_thinking: false,
        plain: Some(PLAIN_CODE),
    },
];

fn samples(preset: CorpusPreset) -> &'static [Sample] {
    match preset {
        CorpusPreset::Mixed => SAMPLES_MIXED,
        CorpusPreset::Code => SAMPLES_CODE,
        CorpusPreset::Agent => SAMPLES_AGENT,
        CorpusPreset::Prose => SAMPLES_PROSE,
    }
}

fn fallback_text(messages: &[Message]) -> String {
    let mut out = String::new();
    for message in messages {
        out.push_str(&message.role);
        out.push_str(": ");
        if let Some(text) = message.text() {
            out.push_str(text);
        }
        out.push('\n');
    }
    out
}

fn render_sample(
    sample: &Sample,
    arch: &str,
    bos: &str,
    eos: &str,
    add_bos: bool,
    tok_cfg: &[u8],
    hf_cfg: &[u8],
) -> Result<String, Box<dyn Error>> {
    if let Some(plain) = sample.plain {
        return Ok(format!("{plain}\n"));
    }
    let messages: Vec<Message> = serde_json::from_str(sample.messages)?;
    let tools: Vec<Value> = match sample.tools {
        Some(raw) => serde_json::from_str(raw)?,
        None => Vec::new(),
    };
    let resolved = prompt_template(None, tok_cfg, hf_cfg, arch);
    if !resolved.template.trim().is_empty() {
        let rendered = mantle_app::template::render(&RenderOptions {
            template: &resolved.template,
            arch,
            bos_token: bos,
            eos_token: eos,
            add_bos,
            add_generation_prompt: true,
            disable_thinking: sample.disable_thinking,
            messages: &messages,
            tools: &tools,
            today: None,
            reasoning_effort: None,
            engine: TemplateEngine::Auto,
        });
        if let Ok(rendered) = rendered
            && rendered.matched
            && !rendered.output.is_empty()
        {
            let mut out = rendered.output;
            if !out.ends_with('\n') {
                out.push('\n');
            }
            return Ok(out);
        }
    }
    Ok(fallback_text(&messages))
}

fn render_corpus_with_configs(
    tokenizer: &Tokenizer,
    tok_cfg: &[u8],
    hf_cfg: &[u8],
    preset: CorpusPreset,
) -> Result<String, Box<dyn Error>> {
    let arch = match load_hf_config_bytes(hf_cfg) {
        Ok(mut cfg) => match detect_arch(&mut cfg) {
            Ok(spec) => spec.name,
            Err(_) => cfg.model_type,
        },
        Err(_) => serde_json::from_slice::<serde_json::Value>(hf_cfg)
            .ok()
            .and_then(|value| {
                value
                    .get("model_type")
                    .and_then(serde_json::Value::as_str)
                    .map(str::to_string)
            })
            .unwrap_or_default(),
    };
    let bos = tokenizer
        .bos_id()
        .map(|id| tokenizer.token_string(id))
        .unwrap_or_default();
    let eos = tokenizer
        .eos_id()
        .map(|id| tokenizer.token_string(id))
        .unwrap_or_default();
    let mut out = String::new();
    for sample in samples(preset) {
        out.push_str(&render_sample(
            sample,
            &arch,
            bos,
            eos,
            tokenizer.add_bos(),
            tok_cfg,
            hf_cfg,
        )?);
    }
    Ok(out)
}

/// Renders the built-in preset corpus for the container at `model`.
pub(crate) fn render_corpus_for_path(
    model: &std::path::Path,
    paths: &TokenizerPaths,
    preset: CorpusPreset,
) -> Result<String, Box<dyn Error>> {
    let file = File::open(model)?;
    let source = load_tokenizer_source(&file, paths)?;
    let (tokenizer, tok_cfg) = match source {
        TokenizerSource::Hf {
            tokenizer_json,
            tokenizer_config,
        } => (
            Tokenizer::from_slices(&tokenizer_json, &tokenizer_config)?,
            tokenizer_config,
        ),
        TokenizerSource::Tiktoken {
            tiktoken_model,
            tokenizer_config,
        } => (
            Tokenizer::from_tiktoken(&tiktoken_model, &tokenizer_config)?,
            tokenizer_config,
        ),
    };
    let hf_cfg = file
        .read_metadata_section(SectionType::HF_CONFIG_JSON)?
        .unwrap_or_default();
    render_corpus_with_configs(&tokenizer, &tok_cfg, &hf_cfg, preset)
}

/// Renders the built-in preset corpus for the container's chat template,
/// taking tokenizer config overrides from `paths`.
pub(crate) fn render_corpus_for_container(
    file: &File,
    paths: &TokenizerPaths,
    tokenizer: &Tokenizer,
    preset: CorpusPreset,
) -> Result<String, Box<dyn Error>> {
    let hf_cfg = file
        .read_metadata_section(SectionType::HF_CONFIG_JSON)?
        .unwrap_or_default();
    let tok_cfg = match &paths.tokenizer_config {
        Some(path) => std::fs::read(path)?,
        None => file
            .read_metadata_section(SectionType::TOKENIZER_CONFIG_JSON)?
            .unwrap_or_default(),
    };
    render_corpus_with_configs(tokenizer, &tok_cfg, &hf_cfg, preset)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn presets_parse_and_mixed_contains_plain_text() {
        assert_eq!(CorpusPreset::parse("mixed").unwrap(), CorpusPreset::Mixed);
        assert_eq!(CorpusPreset::parse("Code").unwrap(), CorpusPreset::Code);
        assert_eq!(CorpusPreset::parse("agent").unwrap(), CorpusPreset::Agent);
        assert_eq!(CorpusPreset::parse("prose").unwrap(), CorpusPreset::Prose);
        assert!(CorpusPreset::parse("other").is_err());
        let plain = SAMPLES_MIXED.iter().filter(|s| s.plain.is_some()).count();
        assert!(plain >= 1);
        for sample in SAMPLES_MIXED {
            if sample.plain.is_none() {
                let parsed: Vec<Message> =
                    serde_json::from_str(sample.messages).expect("messages json");
                assert!(!parsed.is_empty());
            }
            if let Some(tools) = sample.tools {
                let _: Vec<Value> = serde_json::from_str(tools).expect("tools json");
            }
        }
    }
}
