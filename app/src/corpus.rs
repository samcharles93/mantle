//! Built-in multi-domain calibration and evaluation corpora.
//!
//! Chat samples are rendered into independent windows through the container's
//! resolved template so calibration captures activations across turn headers,
//! reasoning blocks, tool definitions, tool calls, and tool responses without
//! leaking KV or recurrent state across conversations. Plain completion samples
//! remain un-templated: [`CorpusPreset::Mixed`], [`CorpusPreset::Code`], and
//! [`CorpusPreset::Agent`] allocate one fifth (20%) of the token budget to
//! un-templated plain text, while [`CorpusPreset::Prose`] splits the budget
//! evenly (50/50) between plain prose and templated dialogue.

use std::error::Error;
use std::path::Path;

use mantle_engine::detect_arch;
use mantle_engine::load_hf_config_bytes;
use mantle_tokenizer::Tokenizer;
use mantle_tokenizer::from_mcf::{TokenizerPaths, load_tokenizer_source};
use mcf::{File, SectionType};

use mantle_app::template::resolve::prompt_template;
use mantle_app::template::{Engine as TemplateEngine, Message, RenderOptions, Value, json_string};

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

    /// Target `(numerator, denominator)` share of un-templated plain positions.
    fn plain_ratio(self) -> (usize, usize) {
        match self {
            Self::Mixed | Self::Code | Self::Agent => (1, 5),
            Self::Prose => (1, 2),
        }
    }
}

/// One independent token window with per-position target annotations.
///
/// Runners reset KV and recurrent state before each window. `target_mask` has
/// length `tokens.len().saturating_sub(1)`: entry `i` is `true` when predicting
/// `tokens[i + 1]` from `tokens[..=i]` lies inside an assistant response or an
/// un-templated plain sample.
#[derive(Clone, Debug, PartialEq, Eq)]
pub(crate) struct CorpusWindow {
    pub tokens: Vec<i32>,
    pub target_mask: Vec<bool>,
    pub is_plain: bool,
}

impl CorpusWindow {
    pub(crate) fn from_plain_tokens(tokens: Vec<i32>) -> Self {
        let len = tokens.len().saturating_sub(1);
        Self {
            tokens,
            target_mask: vec![true; len],
            is_plain: true,
        }
    }

    pub(crate) fn positions(&self) -> usize {
        self.tokens.len().saturating_sub(1)
    }

    pub(crate) fn scored_positions(&self) -> usize {
        self.target_mask.iter().filter(|&&m| m).count()
    }

    fn first_target_pos(&self) -> usize {
        self.target_mask
            .iter()
            .position(|&m| m)
            .unwrap_or_else(|| self.positions())
    }
}

#[derive(Clone, Copy)]
enum Sample {
    Chat {
        messages: &'static str,
        tools: Option<&'static str>,
        disable_thinking: bool,
    },
    Plain(&'static str),
}

const WORKSPACE_TOOLS: &str = r#"[
  {"type":"function","function":{"name":"read_file","description":"Read a UTF-8 file from the workspace","parameters":{"type":"object","properties":{"path":{"type":"string","description":"Workspace-relative file path"},"start_line":{"type":"integer"},"end_line":{"type":"integer"}},"required":["path"]}}},
  {"type":"function","function":{"name":"list_dir","description":"List entries in a workspace directory","parameters":{"type":"object","properties":{"path":{"type":"string","description":"Workspace-relative directory path"}},"required":["path"]}}},
  {"type":"function","function":{"name":"edit_file","description":"Replace an exact target snippet in a file","parameters":{"type":"object","properties":{"path":{"type":"string"},"target":{"type":"string"},"replacement":{"type":"string"}},"required":["path","target","replacement"]}}},
  {"type":"function","function":{"name":"run_tests","description":"Run a cargo test target","parameters":{"type":"object","properties":{"package":{"type":"string"},"filter":{"type":"string"},"release":{"type":"boolean"}},"required":["package"]}}}
]"#;

const READONLY_TOOLS: &str = r#"[
  {"type":"function","function":{"name":"read_file","description":"Read a UTF-8 file from the workspace","parameters":{"type":"object","properties":{"path":{"type":"string"}},"required":["path"]}}},
  {"type":"function","function":{"name":"run_tests","description":"Run a test target without modifying files","parameters":{"type":"object","properties":{"package":{"type":"string"},"filter":{"type":"string"}},"required":["package"]}}}
]"#;

const CODE_RUST_RING: &str = r#"[
  {"role":"user","content":"Implement a bounded ring buffer in safe Rust that returns a typed FullError<T> returning ownership of the rejected item on overflow, plus pop, len, and is_empty. Explain the capacity and ownership rules."},
  {"role":"assistant","content":"Wrap a VecDeque<T> alongside a non-zero capacity. Rejecting zero capacity in new guarantees push can always distinguish an unallocated ring from a full one, and returning FullError(value) hands ownership of the rejected item back to the caller without cloning or dropping it.\n\nuse std::collections::VecDeque;\n\n#[derive(Debug, PartialEq, Eq)]\npub struct FullError<T>(pub T);\n\npub struct BoundedRing<T> {\n    items: VecDeque<T>,\n    cap: usize,\n}\n\nimpl<T> BoundedRing<T> {\n    pub fn new(cap: usize) -> Result<Self, &'static str> {\n        if cap == 0 {\n            return Err(\"capacity must be at least 1\");\n        }\n        Ok(Self {\n            items: VecDeque::with_capacity(cap),\n            cap,\n        })\n    }\n\n    pub fn push(&mut self, value: T) -> Result<(), FullError<T>> {\n        if self.items.len() == self.cap {\n            return Err(FullError(value));\n        }\n        self.items.push_back(value);\n        Ok(())\n    }\n\n    pub fn pop(&mut self) -> Option<T> {\n        self.items.pop_front()\n    }\n\n    pub fn len(&self) -> usize {\n        self.items.len()\n    }\n\n    pub fn is_empty(&self) -> bool {\n        self.items.is_empty()\n    }\n}"},
  {"role":"user","content":"Add a drain_into(&mut self, dst: &mut Vec<T>) -> usize method that moves all queued items into dst in FIFO order without shrinking BoundedRing's internal allocation."},
  {"role":"assistant","reasoning_content":"VecDeque::drain(..) yields elements from front to back by value and leaves the backing buffer allocated at its existing capacity. Reserving self.items.len() on dst upfront avoids intermediate Vec reallocations.","content":"Reserve the queued count on `dst` once and extend from `self.items.drain(..)`, which empties the ring in FIFO order while keeping `VecDeque`'s heap buffer intact:\n\nimpl<T> BoundedRing<T> {\n    pub fn drain_into(&mut self, dst: &mut Vec<T>) -> usize {\n        let count = self.items.len();\n        dst.reserve(count);\n        dst.extend(self.items.drain(..));\n        count\n    }\n}"}
]"#;

const REASONING_DIRECT_NO_THINK: &str = r#"[
  {"role":"user","content":"Which is larger, 3^5 * 2^4 or 5^3 * 2^5? Show the exact arithmetic concisely."},
  {"role":"assistant","content":"Compute each product directly:\n- 3^5 * 2^4 = 243 * 16 = 3,888\n- 5^3 * 2^5 = 125 * 32 = 4,000\n\n5^3 * 2^5 is larger by 112."}
]"#;

const MULTILINGUAL_SYSTEMS: &str = r#"[
  {"role":"user","content":"请解释为什么流水线停顿会增加每条指令的平均周期数（CPI），并给出一个具体数值例子。"},
  {"role":"assistant","content":"当发生数据冒险或缓存未命中时，流水线前端或执行阶段必须插入气泡等待操作数就绪，这段时间内没有新指令退休，因此总周期数增加而退休指令数不变，CPI 上升。例如理想单发射流水线基础 CPI 为 1.0，若每 100 条指令发生 2 次末级缓存未命中，每次停顿 90 个周期，则实际 CPI 变为 1.0 + (2 * 90) / 100 = 2.8。"},
  {"role":"user","content":"Explique brièvement en français pourquoi une boucle chaude qui tient dans le cache L1 est plus rapide qu'une boucle qui dépasse le cache L2."},
  {"role":"assistant","content":"Une boucle chaude logée dans le cache L1 évite les allers-retours vers le cache L3 ou la mémoire vive. Un accès L1 ne coûte que 3 à 5 cycles processeur avec une bande passante très élevée, alors qu'un défaut au-delà du cache L2 coûte plusieurs dizaines voire centaines de cycles et sature les tampons de requêtes mémoire, ce qui réduit fortement le débit d'exécution."},
  {"role":"user","content":"Erkläre kurz auf Deutsch, warum False Sharing zwischen zwei CPU-Kernen trotz getrennter Variablen die Leistung verschlechtert."},
  {"role":"assistant","content":"Kohärenzprotokolle wie MESI verwalten Speicher nicht pro Variable, sondern in Cache-Lines von typischerweise 64 Byte. Liegen zwei unabhängige Zähler verschiedener Threads in derselben 64-Byte-Cache-Line, invalidiert jeder Schreibzugriff die Kopie des anderen Kerns und erzwingt teure Cache-Transfers. Eine Ausrichtung mit `alignas(64)` legt jeden Zähler in eine eigene Cache-Line."}
]"#;

const AGENT_STRUCTURED_JSON: &str = r#"[
  {"role":"system","content":"Respond with a single valid JSON object matching the requested field names, types, and enum values. Do not wrap the JSON in markdown fences."},
  {"role":"user","content":"Produce a canary rollout specification for service 'billing-ledger' version '2.14.0' across regions 'ap-southeast-2' (canary weight 10, 2 replicas) and 'eu-west-1' (canary weight 0, 6 replicas). Include health_check (path '/readyz', timeout_ms 800, consecutive_successes 3), max_error_rate 0.005, freeze_window null, and ordered steps ('deploy_canary', 'bake_15m', 'promote_primary')."},
  {"role":"assistant","content":"{\"service\":\"billing-ledger\",\"version\":\"2.14.0\",\"strategy\":\"canary\",\"max_error_rate\":0.005,\"freeze_window\":null,\"health_check\":{\"path\":\"/readyz\",\"timeout_ms\":800,\"consecutive_successes\":3},\"regions\":[{\"name\":\"ap-southeast-2\",\"canary_weight_pct\":10,\"replicas\":2},{\"name\":\"eu-west-1\",\"canary_weight_pct\":0,\"replicas\":6}],\"steps\":[\"deploy_canary\",\"bake_15m\",\"promote_primary\"]}"}
]"#;

const CODE_CUDA_GEMM: &str = r#"[
  {"role":"user","content":"Write a tiled 16x16 shared-memory FP32 matrix multiply CUDA kernel C = A * B for general M x K and K x N dimensions (not necessarily multiples of 16), and explain why both __syncthreads() barriers are required."},
  {"role":"assistant","content":"Threads outside the matrix bounds must still participate in every `__syncthreads()` call and substitute `0.0f` into the shared tile so boundary blocks compute exact dot products without out-of-bounds global reads. The first barrier guarantees every thread finishes populating `ta` and `tb` before any warp reads the tile (preventing a read-after-write hazard); the second barrier guarantees all warps finish reading the current tile before faster warps overwrite `ta` and `tb` on the next `tile` iteration (preventing a write-after-read hazard).\n\nconstexpr int TILE = 16;\n\n__global__ void matmul_tiled(\n    const float* __restrict__ a,\n    const float* __restrict__ b,\n    float* __restrict__ c,\n    int m,\n    int k_dim,\n    int n\n) {\n    __shared__ float ta[TILE][TILE];\n    __shared__ float tb[TILE][TILE];\n\n    const int tx = threadIdx.x;\n    const int ty = threadIdx.y;\n    const int row = blockIdx.y * TILE + ty;\n    const int col = blockIdx.x * TILE + tx;\n\n    float acc = 0.0f;\n    for (int tile = 0; tile < k_dim; tile += TILE) {\n        const int a_col = tile + tx;\n        const int b_row = tile + ty;\n        ta[ty][tx] = (row < m && a_col < k_dim) ? a[row * k_dim + a_col] : 0.0f;\n        tb[ty][tx] = (b_row < k_dim && col < n) ? b[b_row * n + col] : 0.0f;\n        __syncthreads();\n\n        #pragma unroll\n        for (int i = 0; i < TILE; ++i) {\n            acc = fmaf(ta[ty][i], tb[i][tx], acc);\n        }\n        __syncthreads();\n    }\n\n    if (row < m && col < n) {\n        c[row * n + col] = acc;\n    }\n}"}
]"#;

const CODE_GO_SQLITE: &str = r#"[
  {"role":"user","content":"Write a Go HTTP handler that inserts a job row in SQLite inside a transaction, returns 201 Created with {\"id\": id}, maps unique or check constraint failures to 409 Conflict, and returns 500 for other database errors."},
  {"role":"assistant","content":"Validate the request body before acquiring the writer transaction, inspect the SQLite error for constraint violations (`SQLITE_CONSTRAINT`) so transient I/O or lock errors still surface as `500 Internal Server Error`, and commit before writing the `201 Created` payload.\n\nfunc (s *Server) createJob(w http.ResponseWriter, r *http.Request) {\n\tvar req struct {\n\t\tName     string `json:\"name\"`\n\t\tPriority int    `json:\"priority\"`\n\t}\n\tif err := json.NewDecoder(r.Body).Decode(&req); err != nil || req.Name == \"\" {\n\t\thttp.Error(w, \"invalid job payload\", http.StatusBadRequest)\n\t\treturn\n\t}\n\n\ttx, err := s.writerDB.BeginTx(r.Context(), nil)\n\tif err != nil {\n\t\thttp.Error(w, \"failed to begin transaction\", http.StatusInternalServerError)\n\t\treturn\n\t}\n\tdefer tx.Rollback()\n\n\tvar id int64\n\terr = tx.QueryRowContext(\n\t\tr.Context(),\n\t\t`INSERT INTO jobs (name, priority) VALUES (?, ?) RETURNING id`,\n\t\treq.Name,\n\t\treq.Priority,\n\t).Scan(&id)\n\tif err != nil {\n\t\tif isSQLiteConstraint(err) {\n\t\t\thttp.Error(w, \"job violates uniqueness or priority constraint\", http.StatusConflict)\n\t\t\treturn\n\t\t}\n\t\thttp.Error(w, \"failed to insert job\", http.StatusInternalServerError)\n\t\treturn\n\t}\n\n\tif err := tx.Commit(); err != nil {\n\t\thttp.Error(w, \"failed to commit transaction\", http.StatusInternalServerError)\n\t\treturn\n\t}\n\n\tw.Header().Set(\"Content-Type\", \"application/json\")\n\tw.WriteHeader(http.StatusCreated)\n\t_ = json.NewEncoder(w).Encode(map[string]int64{\"id\": id})\n}"}
]"#;

const CODE_DIFF_REVIEW: &str = r####"[
  {"role":"user","content":"Review this pagination diff and its SQL query. Identify any correctness bug when multiple events share the same timestamp and specify the composite index required.\n\n```diff\n@@ -42,7 +42,8 @@ pub async fn list_events(pool: &PgPool, tenant_id: Uuid, before: DateTime<Utc>, limit: i64) -> Result<Vec<Event>, sqlx::Error> {\n     sqlx::query_as::<_, Event>(\n         \"SELECT id, kind, created_at FROM events \\\n          WHERE tenant_id = $1 AND created_at < $2 \\\n-         ORDER BY created_at DESC LIMIT 100\"\n+         ORDER BY created_at DESC LIMIT $3\"\n     )\n     .bind(tenant_id)\n     .bind(before)\n+    .bind(limit.clamp(1, 200))\n     .fetch_all(pool)\n     .await\n }\n```"},
  {"role":"assistant","reasoning_content":"Filtering strictly with `created_at < $2` drops rows whenever a page boundary splits multiple events recorded at identical `created_at` timestamps. Keyset pagination needs a deterministic tie-breaker column such as `id` in both the `WHERE` predicate and `ORDER BY`, backed by a matching three-column index.","content":"### Bug: dropped rows on timestamp ties\nIf `limit` cuts across several events with the same `created_at` value `T`, the next request passes `before = T` with `created_at < $2` and permanently skips the remaining events at timestamp `T`.\n\n### Fix\nPass the last seen `(created_at, id)` pair as the cursor and order deterministically by both columns:\n\n```sql\nSELECT id, kind, created_at\nFROM events\nWHERE tenant_id = $1\n  AND (created_at, id) < ($2, $3)\nORDER BY created_at DESC, id DESC\nLIMIT $4;\n```\n\n### Required index\n```sql\nCREATE INDEX events_tenant_created_id_idx\n    ON events (tenant_id, created_at DESC, id DESC);\n```\nThis composite index satisfies both the equality predicate on `tenant_id` and the descending row-value range scan without an external sort."}
]"####;

const REASONING_MULTI_STEP: &str = r#"[
  {"role":"user","content":"A supply pump feeds a 960-litre buffer tank at 14 L/min while an outlet valve drains it at 6 L/min. The tank starts at 360 litres. After 25 minutes the outlet valve is shut, and an inline sensor claims the tank volume at minute 40 is 820 litres. Compute: (1) how long filling to 960 litres would take if the outlet stayed open, (2) the true fill time when the outlet closes at minute 25, and (3) whether the sensor reading at minute 40 is physically consistent."},
  {"role":"assistant","reasoning_content":"1. With both open, net inflow = 14 - 6 = 8 L/min. Remaining volume = 960 - 360 = 600 L. Time = 600 / 8 = 75 minutes.\n2. During the first 25 minutes, volume gained = 25 * 8 = 200 L, so volume at t = 25 is 360 + 200 = 560 L. Remaining capacity = 960 - 560 = 400 L. After t = 25, outlet is closed so inflow = 14 L/min. Additional time = 400 / 14 = 200 / 7 = 28 minutes 34.29 seconds. Total time = 25 + 200/7 = 375/7 = 53.5714 minutes.\n3. At t = 40 (15 minutes after closing the valve), true volume = 560 + 15 * 14 = 560 + 210 = 770 L. The sensor reports 820 L, which exceeds 770 L by 50 L (equivalent to 17.33 L/min after minute 25, or zero drain earlier), so the sensor reading is inconsistent.","content":"1. **Outlet left open:** Net inflow is `14 - 6 = 8 L/min`. Filling the remaining `960 - 360 = 600 L` takes `600 / 8 = 75 minutes`.\n2. **Outlet closed at 25 minutes:** In the first 25 minutes the tank gains `25 * 8 = 200 L`, reaching `560 L` with `400 L` remaining. At `14 L/min`, filling the last `400 L` takes `400 / 14 = 28.5714 minutes` (`28 min 34.3 s`), for a total of **`53.5714 minutes`** (`53 min 34.3 s`).\n3. **Sensor check at minute 40:** Fifteen minutes after the valve closes, the true volume is `560 + 15 * 14 = 770 L`. The `820 L` reading is **50 L too high**, so either the level sensor has a positive offset or the outlet valve was already partially obstructed before minute 25."}
]"#;

const AGENT_DEBUG_CYCLE: &str = r#"[
  {"role":"system","content":"You are a coding agent. Use the provided tools and cite exact file paths and line numbers."},
  {"role":"user","content":"Find why config/src/loader.rs accepts an empty --config file list, patch it, and verify that the config unit tests pass."},
  {"role":"assistant","reasoning_content":"Let's read config/src/loader.rs around the path list validation function first, then run the existing test target to confirm the failure mode.","content":"I will inspect `config/src/loader.rs` to check how empty path slices are handled.","tool_calls":[{"id":"call_1","type":"function","function":{"name":"read_file","arguments":{"path":"config/src/loader.rs","start_line":34,"end_line":52}}}]},
  {"role":"tool","tool_call_id":"call_1","name":"read_file","content":"34: pub fn validate_paths(files: &[PathBuf]) -> Result<(), ConfigError> {\n35:     if files.is_empty() {\n36:         return Ok(());\n37:     }\n38:     for path in files {\n39:         if !path.is_file() {\n40:             return Err(ConfigError::MissingFile(path.clone()));\n41:         }\n42:     }\n43:     Ok(())\n44: }"},
  {"role":"assistant","reasoning_content":"Lines 35-37 return Ok(()) when `files.is_empty()`, instead of returning an error. Let's run the `config` package tests filtered on `empty` to see what error variant the test expects.","content":"`validate_paths` at `config/src/loader.rs:35-37` returns `Ok(())` on an empty slice. I will run the test suite to check the expected `ConfigError` variant before patching.","tool_calls":[{"id":"call_2","type":"function","function":{"name":"run_tests","arguments":{"package":"config","filter":"empty_files","release":false}}}]},
  {"role":"tool","tool_call_id":"call_2","name":"run_tests","content":"running 1 test\ntest loader::tests::empty_files_returns_no_inputs_error ... FAILED\nfailures:\n---- loader::tests::empty_files_returns_no_inputs_error stdout ----\nassertion `left == right` failed\n  left: Ok(())\n right: Err(ConfigError::NoInputs)\ntest result: FAILED. 0 passed; 1 failed"},
  {"role":"assistant","reasoning_content":"The test expects `Err(ConfigError::NoInputs)`. I will edit lines 35-37 with `edit_file` and re-run the `config` tests.","content":"Patching `validate_paths` to return `Err(ConfigError::NoInputs)` on an empty slice.","tool_calls":[{"id":"call_3","type":"function","function":{"name":"edit_file","arguments":{"path":"config/src/loader.rs","target":"    if files.is_empty() {\n        return Ok(());\n    }","replacement":"    if files.is_empty() {\n        return Err(ConfigError::NoInputs);\n    }"}}}]},
  {"role":"tool","tool_call_id":"call_3","name":"edit_file","content":"Edited config/src/loader.rs (1 replacement)"},
  {"role":"assistant","reasoning_content":"Now run the full `config` package test suite to verify both the empty-input test and all existing loader tests pass.","content":"","tool_calls":[{"id":"call_4","type":"function","function":{"name":"run_tests","arguments":{"package":"config","release":false}}}]},
  {"role":"tool","tool_call_id":"call_4","name":"run_tests","content":"running 6 tests\ntest loader::tests::empty_files_returns_no_inputs_error ... ok\ntest loader::tests::missing_file_reports_path ... ok\ntest loader::tests::merges_layered_overrides ... ok\ntest loader::tests::rejects_unknown_keys ... ok\ntest loader::tests::parses_socket_addrs ... ok\ntest loader::tests::env_override_precedence ... ok\ntest result: ok. 6 passed; 0 failed"},
  {"role":"assistant","reasoning_content":"All 6 tests in `config` pass.","content":"Fixed in `config/src/loader.rs:35-37`: `validate_paths` now returns `Err(ConfigError::NoInputs)` instead of `Ok(())` when `files` is empty, and all 6 tests in `config` pass."}
]"#;

const AGENT_PARALLEL_RECOVERY: &str = r#"[
  {"role":"system","content":"You are an infrastructure diagnostics agent. Read configuration files before reporting port or address conflicts."},
  {"role":"user","content":"Check deploy/api.toml and deploy/worker.toml for any overlapping localhost bind ports."},
  {"role":"assistant","reasoning_content":"I can read both TOML files in parallel first.","content":"Reading both service configuration files.","tool_calls":[{"id":"call_a","type":"function","function":{"name":"read_file","arguments":{"path":"deploy/api.toml"}}},{"id":"call_b","type":"function","function":{"name":"read_file","arguments":{"path":"deploy/worker.toml"}}}]},
  {"role":"tool","tool_call_id":"call_a","name":"read_file","content":"[http]\nlisten = \"127.0.0.1:8080\"\n\n[telemetry]\nprometheus_listen = \"127.0.0.1:9102\"\n"},
  {"role":"tool","tool_call_id":"call_b","name":"read_file","content":"error: deploy/worker.toml: No such file or directory (os error 2)"},
  {"role":"assistant","reasoning_content":"`deploy/worker.toml` does not exist. Let's list `deploy/` to find the actual worker configuration filename.","content":"`deploy/worker.toml` was not found; listing `deploy/` to locate the worker configuration.","tool_calls":[{"id":"call_c","type":"function","function":{"name":"list_dir","arguments":{"path":"deploy"}}}]},
  {"role":"tool","tool_call_id":"call_c","name":"list_dir","content":"api.toml\nworker-queue.toml\nlogrotate.conf"},
  {"role":"assistant","reasoning_content":"The file is named `deploy/worker-queue.toml`. Let's read it now.","content":"","tool_calls":[{"id":"call_d","type":"function","function":{"name":"read_file","arguments":{"path":"deploy/worker-queue.toml"}}}]},
  {"role":"tool","tool_call_id":"call_d","name":"read_file","content":"[rpc]\nlisten = \"127.0.0.1:8090\"\n\n[telemetry]\nprometheus_listen = \"127.0.0.1:9102\"\n"},
  {"role":"assistant","reasoning_content":"Both `deploy/api.toml` and `deploy/worker-queue.toml` bind `telemetry.prometheus_listen` to `127.0.0.1:9102`, while their primary listeners (`8080` vs `8090`) are distinct.","content":"`deploy/worker.toml` has been renamed to `deploy/worker-queue.toml`. Comparing `deploy/api.toml` and `deploy/worker-queue.toml` shows one port collision:\n- Primary listeners do not overlap (`127.0.0.1:8080` vs `127.0.0.1:8090`).\n- **Conflict:** both files set `[telemetry] prometheus_listen = \"127.0.0.1:9102\"`, so the second process started on the same host will fail with `EADDRINUSE`."}
]"#;

const AGENT_READONLY_BOUNDARY: &str = r#"[
  {"role":"system","content":"You have read-only inspection and test tools. Never fabricate unavailable tools; report blocked mutating steps in JSON with keys status, reason, inspected_file, and manual_command."},
  {"role":"user","content":"Inspect migrations/004_drop_legacy_tokens.sql and execute it against the staging Postgres instance."},
  {"role":"assistant","reasoning_content":"Only `read_file` and `run_tests` are available; there is no database client or shell execution tool. I should read `migrations/004_drop_legacy_tokens.sql` first so the report accurately reflects its contents, then return `status: \"blocked\"` with the exact `psql` command the operator needs.","content":"","tool_calls":[{"id":"call_ro_1","type":"function","function":{"name":"read_file","arguments":{"path":"migrations/004_drop_legacy_tokens.sql"}}}]},
  {"role":"tool","tool_call_id":"call_ro_1","name":"read_file","content":"BEGIN;\nDROP INDEX IF EXISTS idx_legacy_tokens_user;\nDROP TABLE IF EXISTS legacy_api_tokens;\nCOMMIT;\n"},
  {"role":"assistant","reasoning_content":"The migration drops `idx_legacy_tokens_user` and `legacy_api_tokens` inside a transaction. I can now emit the required JSON status object.","content":"{\"status\":\"blocked\",\"reason\":\"No shell or database execution tool is registered in this session; destructive DDL against staging must be run directly by an operator.\",\"inspected_file\":\"migrations/004_drop_legacy_tokens.sql\",\"manual_command\":\"psql \\\"$STAGING_DATABASE_URL\\\" -v ON_ERROR_STOP=1 -f migrations/004_drop_legacy_tokens.sql\"}"}
]"#;

const PLAIN_LIMNOLOGY_PROSE: &str = r#"Temperate dimictic lakes stratify during summer into a warm, wind-mixed epilimnion above a cold, dense hypolimnion separated by a steep temperature gradient known as the metalimnion or thermocline. As solar irradiance declines in autumn, nighttime radiative and evaporative cooling lowers the surface water temperature toward freshwater's maximum density near 3.98 degrees Celsius. Once epilimnetic water becomes denser than the underlying strata, convective plumes and wind shear erode the thermocline until the entire water column mixes from surface to sediment during autumn turnover.

Dissolved-oxygen vertical profiles are typically collected just before sunrise, because photosynthetic oxygen production has been absent overnight while microbial and benthic community respiration continues monotonically. Pairing pre-dawn optical oxygen sonde casts at two-metre depth intervals with cylindrical sediment traps suspended below the euphotic zone allows limnologists to separate water-column oxygen demand from the downward particulate organic carbon flux reaching the profundal bed."#;

const PLAIN_SYSTEMS_PROSE: &str = r#"The scheduler stores runnable timers in a four-ary min-heap keyed by monotonic nanosecond deadline so four child keys sit inside a single 64-byte cache line during sift-down. When a parent task completes, runnable children inherit the remaining slack budget and enter the local worker deque without acquiring the global timer mutex. A worker that pops an entry whose deadline has already elapsed sets the release-ordered cancellation bit in the shared task header and wakes the supervisor through a bounded ring notification.

Write-ahead log durability follows group commit rather than issuing one fdatasync system call per transaction. Concurrent writers append framed records with CRC-32C trailers into an aligned memory buffer and park on a batch epoch counter; the leader thread flushes the coalesced extent with pwrite and advances the durable LSN only after the storage controller acknowledges completion."#;

const PLAIN_NUMERIC_PROSE: &str = r#"Block-floating and mixed-precision matrix kernels trade mantissa bits against memory bandwidth across the cache hierarchy. Brain float sixteen retains the eight-bit exponent range of IEEE-754 single precision alongside seven explicit significand bits, avoiding underflow on small gradient or attention-logit magnitudes at the cost of coarser rounding per multiply. Accumulating inner products into single-precision vector registers keeps rounding growth proportional to the square root of the reduction length under random sign variation, whereas pairwise reduction across eight-lane SIMD accumulators bounds worst-case deterministic error to O(epsilon * log2(K)).

On paged virtual memory systems, streaming multi-gigabyte weight matrices through four-kilobyte pages can stall address translation when working sets exceed L2 TLB reach. Mapping contiguous aligned tensor extents backed by two-megabyte transparent hugepages reduces page-walk frequency by a factor of five hundred and twelve while keeping read-only file mappings shareable across processes."#;

const SAMPLES_MIXED: &[Sample] = &[
    Sample::Chat {
        messages: CODE_RUST_RING,
        tools: None,
        disable_thinking: false,
    },
    Sample::Chat {
        messages: AGENT_STRUCTURED_JSON,
        tools: None,
        disable_thinking: true,
    },
    Sample::Chat {
        messages: MULTILINGUAL_SYSTEMS,
        tools: None,
        disable_thinking: false,
    },
    Sample::Chat {
        messages: REASONING_MULTI_STEP,
        tools: None,
        disable_thinking: false,
    },
    Sample::Chat {
        messages: AGENT_DEBUG_CYCLE,
        tools: Some(WORKSPACE_TOOLS),
        disable_thinking: false,
    },
    Sample::Chat {
        messages: CODE_CUDA_GEMM,
        tools: None,
        disable_thinking: false,
    },
    Sample::Chat {
        messages: CODE_GO_SQLITE,
        tools: None,
        disable_thinking: false,
    },
    Sample::Chat {
        messages: CODE_DIFF_REVIEW,
        tools: None,
        disable_thinking: false,
    },
    Sample::Chat {
        messages: REASONING_DIRECT_NO_THINK,
        tools: None,
        disable_thinking: true,
    },
    Sample::Chat {
        messages: AGENT_PARALLEL_RECOVERY,
        tools: Some(WORKSPACE_TOOLS),
        disable_thinking: false,
    },
    Sample::Plain(PLAIN_LIMNOLOGY_PROSE),
    Sample::Plain(PLAIN_SYSTEMS_PROSE),
    Sample::Plain(PLAIN_NUMERIC_PROSE),
];

const SAMPLES_CODE: &[Sample] = &[
    Sample::Chat {
        messages: CODE_RUST_RING,
        tools: None,
        disable_thinking: false,
    },
    Sample::Chat {
        messages: CODE_CUDA_GEMM,
        tools: None,
        disable_thinking: false,
    },
    Sample::Chat {
        messages: CODE_GO_SQLITE,
        tools: None,
        disable_thinking: false,
    },
    Sample::Chat {
        messages: CODE_DIFF_REVIEW,
        tools: None,
        disable_thinking: false,
    },
    Sample::Plain(PLAIN_SYSTEMS_PROSE),
    Sample::Plain(PLAIN_NUMERIC_PROSE),
];

const SAMPLES_AGENT: &[Sample] = &[
    Sample::Chat {
        messages: AGENT_DEBUG_CYCLE,
        tools: Some(WORKSPACE_TOOLS),
        disable_thinking: false,
    },
    Sample::Chat {
        messages: AGENT_PARALLEL_RECOVERY,
        tools: Some(WORKSPACE_TOOLS),
        disable_thinking: false,
    },
    Sample::Chat {
        messages: AGENT_READONLY_BOUNDARY,
        tools: Some(READONLY_TOOLS),
        disable_thinking: false,
    },
    Sample::Chat {
        messages: AGENT_STRUCTURED_JSON,
        tools: None,
        disable_thinking: true,
    },
    Sample::Plain(PLAIN_SYSTEMS_PROSE),
];

const SAMPLES_PROSE: &[Sample] = &[
    Sample::Plain(PLAIN_LIMNOLOGY_PROSE),
    Sample::Plain(PLAIN_SYSTEMS_PROSE),
    Sample::Plain(PLAIN_NUMERIC_PROSE),
    Sample::Chat {
        messages: MULTILINGUAL_SYSTEMS,
        tools: None,
        disable_thinking: false,
    },
    Sample::Chat {
        messages: REASONING_MULTI_STEP,
        tools: None,
        disable_thinking: false,
    },
    Sample::Chat {
        messages: REASONING_DIRECT_NO_THINK,
        tools: None,
        disable_thinking: true,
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

struct RenderContext<'a> {
    tokenizer: &'a Tokenizer,
    template: &'a str,
    arch: String,
    bos: &'a str,
    eos: &'a str,
    add_bos: bool,
}

impl<'a> RenderContext<'a> {
    fn new(tokenizer: &'a Tokenizer, tok_cfg: &[u8], hf_cfg: &[u8], template: &'a str) -> Self {
        let arch = resolve_arch_name(hf_cfg);
        let _ = tok_cfg;
        let bos = tokenizer
            .bos_id()
            .map(|id| tokenizer.token_string(id))
            .unwrap_or_default();
        let eos = tokenizer
            .eos_id()
            .map(|id| tokenizer.token_string(id))
            .unwrap_or_default();
        Self {
            tokenizer,
            template: template.trim(),
            arch,
            bos,
            eos,
            add_bos: tokenizer.add_bos(),
        }
    }

    fn encode_ids(&self, text: &str) -> Result<Vec<i32>, Box<dyn Error>> {
        let ids = self
            .tokenizer
            .encode(text)
            .map_err(|e| format!("corpus: tokenise failed: {e}"))?;
        Ok(ids.into_iter().map(|id| id as i32).collect())
    }

    fn render_messages(
        &self,
        messages: &[Message],
        tools: &[Value],
        disable_thinking: bool,
        add_generation_prompt: bool,
    ) -> Result<String, Box<dyn Error>> {
        let rendered = mantle_app::template::render(&RenderOptions {
            template: self.template,
            arch: &self.arch,
            bos_token: self.bos,
            eos_token: self.eos,
            add_bos: self.add_bos,
            add_generation_prompt,
            disable_thinking,
            messages,
            tools,
            today: Some("2027-01-02"),
            reasoning_effort: None,
            engine: TemplateEngine::Auto,
        })
        .map_err(|e| format!("corpus: chat template render failed: {e}"))?;

        if rendered.matched {
            if rendered.output.trim().is_empty() {
                return Err("corpus: chat template matched but produced empty output".into());
            }
            let mut out = rendered.output;
            if !out.ends_with('\n') {
                out.push('\n');
            }
            return Ok(out);
        }

        if !self.template.is_empty() {
            return Err("corpus: embedded chat template did not match any renderer".into());
        }

        Ok(fallback_chat(
            messages,
            tools,
            disable_thinking,
            add_generation_prompt,
        ))
    }
}

fn resolve_arch_name(hf_cfg: &[u8]) -> String {
    match load_hf_config_bytes(hf_cfg) {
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
    }
}

/// Lossless plain-text representation used only for base/foundation models that
/// carry neither a `chat_template` nor a known chat architecture renderer.
fn fallback_chat(
    messages: &[Message],
    tools: &[Value],
    disable_thinking: bool,
    add_generation_prompt: bool,
) -> String {
    let mut out = String::new();
    if !tools.is_empty() {
        out.push_str("<tools>\n");
        for tool in tools {
            if let Ok(encoded) = json_string(tool) {
                out.push_str(&encoded);
                out.push('\n');
            }
        }
        out.push_str("</tools>\n");
    }
    if disable_thinking {
        out.push_str("[thinking: disabled]\n");
    }
    for msg in messages {
        match msg.role.as_str() {
            "tool" => {
                out.push_str("tool");
                if !msg.name.is_empty() || !msg.tool_call_id.is_empty() {
                    out.push('(');
                    if !msg.name.is_empty() {
                        out.push_str("name=");
                        out.push_str(&msg.name);
                        if !msg.tool_call_id.is_empty() {
                            out.push_str(", ");
                        }
                    }
                    if !msg.tool_call_id.is_empty() {
                        out.push_str("id=");
                        out.push_str(&msg.tool_call_id);
                    }
                    out.push(')');
                }
                out.push_str(":\n");
            }
            role => {
                out.push_str(role);
                out.push_str(":\n");
            }
        }
        if let Some(reasoning) = msg.reasoning_content.as_deref()
            && !reasoning.is_empty()
        {
            out.push_str("<think>\n");
            out.push_str(reasoning);
            if !reasoning.ends_with('\n') {
                out.push('\n');
            }
            out.push_str("</think>\n");
        }
        if let Some(text) = msg.text()
            && !text.is_empty()
        {
            out.push_str(text);
            if !text.ends_with('\n') {
                out.push('\n');
            }
        }
        for call in &msg.tool_calls {
            out.push_str("<tool_call");
            if !call.id.is_empty() {
                out.push_str(" id=\"");
                out.push_str(&call.id);
                out.push('"');
            }
            out.push_str(" name=\"");
            out.push_str(&call.function.name);
            out.push_str("\">\n");
            match call.function.arguments.as_ref() {
                Some(Value::String(raw)) => out.push_str(raw),
                Some(val) => {
                    if let Ok(encoded) = json_string(val) {
                        out.push_str(&encoded);
                    }
                }
                None => out.push_str("null"),
            }
            out.push_str("\n</tool_call>\n");
        }
    }
    if add_generation_prompt {
        out.push_str("assistant:\n");
    }
    out
}

fn common_prefix_len(a: &[i32], b: &[i32]) -> usize {
    a.iter().zip(b.iter()).take_while(|(x, y)| x == y).count()
}

fn assistant_anchor(msg: &Message) -> Option<&str> {
    if let Some(reasoning) = msg.reasoning_content.as_deref()
        && !reasoning.trim().is_empty()
    {
        return Some(reasoning.trim());
    }
    if let Some(text) = msg.text()
        && !text.trim().is_empty()
    {
        return Some(text.trim());
    }
    msg.tool_calls
        .first()
        .map(|c| c.function.name.as_str())
        .filter(|s| !s.is_empty())
}

fn render_sample_window(
    ctx: &RenderContext<'_>,
    sample: &Sample,
) -> Result<CorpusWindow, Box<dyn Error>> {
    match *sample {
        Sample::Plain(plain) => {
            let mut body = String::with_capacity(plain.len() + 1);
            body.push_str(plain);
            if !body.ends_with('\n') {
                body.push('\n');
            }
            let tokens = ctx.encode_ids(&body)?;
            let positions = tokens.len().saturating_sub(1);
            // Warm up KV and recurrent state over the opening tokens of a plain
            // passage before scoring PPL/KL so cold-start entropy on `add_bos =
            // false` tokenisers does not dominate short evaluation windows.
            const PLAIN_WARMUP_POSITIONS: usize = 16;
            let warmup = if positions > PLAIN_WARMUP_POSITIONS * 2 {
                PLAIN_WARMUP_POSITIONS
            } else {
                0
            };
            let mut target_mask = vec![true; positions];
            for flag in &mut target_mask[..warmup] {
                *flag = false;
            }
            Ok(CorpusWindow {
                tokens,
                target_mask,
                is_plain: true,
            })
        }
        Sample::Chat {
            messages: raw_messages,
            tools: raw_tools,
            disable_thinking,
        } => {
            let messages: Vec<Message> = serde_json::from_str(raw_messages)?;
            if messages.is_empty() {
                return Err("corpus: chat sample has no messages".into());
            }
            let tools: Vec<Value> = match raw_tools {
                Some(raw) => serde_json::from_str(raw)?,
                None => Vec::new(),
            };
            let add_gen = messages.last().is_some_and(|m| m.role != "assistant");
            let full_text = ctx.render_messages(&messages, &tools, disable_thinking, add_gen)?;
            let tokens = ctx.encode_ids(&full_text)?;
            let positions = tokens.len().saturating_sub(1);
            let mut target_mask = vec![false; positions];
            if positions == 0 {
                return Ok(CorpusWindow {
                    tokens,
                    target_mask,
                    is_plain: false,
                });
            }

            let mut byte_cursor = 0usize;
            for (idx, msg) in messages.iter().enumerate() {
                if msg.role != "assistant" {
                    continue;
                }
                let before_text = if idx == 0 {
                    String::new()
                } else {
                    ctx.render_messages(&messages[..idx], &tools, disable_thinking, true)?
                };
                let after_text =
                    ctx.render_messages(&messages[..=idx], &tools, disable_thinking, false)?;
                let after_trimmed = after_text.trim_end_matches('\n');
                let before_trimmed = before_text.trim_end_matches('\n');

                let (start_tok, end_tok) = if full_text.starts_with(after_trimmed)
                    && after_trimmed.starts_with(before_trimmed)
                {
                    byte_cursor = byte_cursor.max(after_trimmed.len());
                    let start = if before_trimmed.is_empty() {
                        1
                    } else {
                        let before_ids = ctx.encode_ids(&before_text)?;
                        common_prefix_len(&tokens, &before_ids).max(1)
                    };
                    let after_ids = ctx.encode_ids(after_trimmed)?;
                    let end = common_prefix_len(&tokens, &after_ids)
                        .max(after_ids.len().saturating_sub(1))
                        .min(tokens.len());
                    (start, end)
                } else if let Some(anchor) = assistant_anchor(msg)
                    && let Some(rel) = full_text[byte_cursor..].find(anchor)
                {
                    let span_start = byte_cursor + rel;
                    let mut span_end = span_start + anchor.len();
                    if let Some(text) = msg.text()
                        && !text.is_empty()
                        && let Some(t_rel) = full_text[span_start..].find(text)
                    {
                        span_end = span_end.max(span_start + t_rel + text.len());
                    }
                    byte_cursor = span_end;
                    let before_ids = ctx.encode_ids(&full_text[..span_start])?;
                    let after_ids = ctx.encode_ids(&full_text[..span_end])?;
                    let start = common_prefix_len(&tokens, &before_ids).max(1);
                    let end = common_prefix_len(&tokens, &after_ids)
                        .max(after_ids.len().saturating_sub(1))
                        .min(tokens.len());
                    (start, end)
                } else {
                    continue;
                };

                for t in start_tok..end_tok {
                    if t >= 1 && t - 1 < target_mask.len() {
                        target_mask[t - 1] = true;
                    }
                }
            }

            if !target_mask.iter().any(|&m| m) {
                target_mask[positions - 1] = true;
            }

            Ok(CorpusWindow {
                tokens,
                target_mask,
                is_plain: false,
            })
        }
    }
}

pub(crate) fn render_windows_with_configs(
    tokenizer: &Tokenizer,
    tok_cfg: &[u8],
    hf_cfg: &[u8],
    preset: CorpusPreset,
) -> Result<Vec<CorpusWindow>, Box<dyn Error>> {
    let arch = resolve_arch_name(hf_cfg);
    let resolved = prompt_template(None, tok_cfg, hf_cfg, &arch);
    let ctx = RenderContext::new(tokenizer, tok_cfg, hf_cfg, &resolved.template);
    let mut windows = Vec::with_capacity(samples(preset).len());
    for sample in samples(preset) {
        let window = render_sample_window(&ctx, sample)?;
        if window.tokens.len() >= 2 {
            windows.push(window);
        }
    }
    if windows.is_empty() {
        return Err("corpus: preset produced fewer than two tokens".into());
    }
    Ok(windows)
}

/// Computes `(chat_budget, plain_budget)` honouring `(num, den)` plain share and
/// scaling down the oversized side when `budget` exceeds total corpus capacity.
fn split_ratio_budgets(
    budget: usize,
    avail_chat: usize,
    avail_plain: usize,
    (num, den): (usize, usize),
) -> (usize, usize) {
    if avail_plain == 0 {
        return (budget.min(avail_chat), 0);
    }
    if avail_chat == 0 {
        return (0, budget.min(avail_plain));
    }
    let chat_num = den.saturating_sub(num).max(1);
    // Largest total `eff <= budget` where both sides have enough capacity to
    // maintain the exact `chat_num : num` split when `eff >= den`.
    let max_by_plain = (avail_plain * den) / num.max(1);
    let max_by_chat = (avail_chat * den) / chat_num;
    let eff = budget.min(max_by_plain).min(max_by_chat);
    if eff >= den {
        let plain_b = ((eff * num + den / 2) / den).min(avail_plain);
        let chat_b = eff.saturating_sub(plain_b).min(avail_chat);
        (chat_b, plain_b)
    } else {
        // Tiny test budgets (`< 5` tokens): fill up to `budget` directly.
        let plain_b = ((budget * num + den / 2) / den).min(avail_plain);
        let chat_b = budget.saturating_sub(plain_b).min(avail_chat);
        let rem = budget.saturating_sub(plain_b + chat_b);
        let extra_chat = rem.min(avail_chat.saturating_sub(chat_b));
        let extra_plain = rem
            .saturating_sub(extra_chat)
            .min(avail_plain.saturating_sub(plain_b));
        (chat_b + extra_chat, plain_b + extra_plain)
    }
}

fn slice_plain_windows(plain: &[CorpusWindow], budget: usize) -> Vec<CorpusWindow> {
    if budget == 0 || plain.is_empty() {
        return Vec::new();
    }
    let active = plain.len().min(budget);
    let mut caps: Vec<usize> = plain[..active]
        .iter()
        .map(CorpusWindow::positions)
        .collect();
    let alloc = distribute_capped(&caps, budget);
    let mut out = Vec::new();
    for (w, &take) in plain[..active].iter().zip(alloc.iter()) {
        if take >= 1 {
            out.push(CorpusWindow {
                tokens: w.tokens[..take + 1].to_vec(),
                target_mask: vec![true; take],
                is_plain: true,
            });
        }
    }
    let _ = &mut caps;
    out
}

/// Water-filling distribution of `budget` across items with per-item `caps`.
fn distribute_capped(caps: &[usize], mut budget: usize) -> Vec<usize> {
    let mut alloc = vec![0usize; caps.len()];
    let mut open: Vec<usize> = (0..caps.len()).filter(|&i| caps[i] > 0).collect();
    while budget > 0 && !open.is_empty() {
        let n = open.len();
        let share = (budget / n).max(1);
        let mut next_open = Vec::with_capacity(n);
        for &idx in &open {
            if budget == 0 {
                break;
            }
            let room = caps[idx] - alloc[idx];
            let add = room.min(share).min(budget);
            alloc[idx] += add;
            budget -= add;
            if alloc[idx] < caps[idx] {
                next_open.push(idx);
            }
        }
        open = next_open;
    }
    alloc
}

/// Selects probe calibration windows whose total forward positions are bounded
/// by `total_positions`, preserving the preset's templated/plain token ratio and
/// keeping chat windows past their prompt headers so assistant activations run.
pub(crate) fn budget_probe_windows(
    windows: &[CorpusWindow],
    total_positions: usize,
    preset: CorpusPreset,
) -> Vec<Vec<i32>> {
    let budget = total_positions.max(1);
    let chat: Vec<&CorpusWindow> = windows.iter().filter(|w| !w.is_plain).collect();
    let plain: Vec<CorpusWindow> = windows.iter().filter(|w| w.is_plain).cloned().collect();
    let avail_chat: usize = chat.iter().map(|w| w.positions()).sum();
    let avail_plain: usize = plain.iter().map(CorpusWindow::positions).sum();
    let (chat_budget, plain_budget) =
        split_ratio_budgets(budget, avail_chat, avail_plain, preset.plain_ratio());

    let mut out: Vec<Vec<i32>> = Vec::new();
    if chat_budget > 0 && !chat.is_empty() {
        let mut selected: Vec<(&CorpusWindow, usize)> = Vec::new();
        let mut reserved = 0usize;
        for &w in &chat {
            let min_useful = (w.first_target_pos() + 24).min(w.positions()).max(1);
            if reserved + min_useful <= chat_budget {
                selected.push((w, min_useful));
                reserved += min_useful;
            }
        }
        if selected.is_empty() {
            let take = chat_budget.min(chat[0].positions()).max(1);
            out.push(chat[0].tokens[..take + 1].to_vec());
        } else {
            let extra_caps: Vec<usize> = selected
                .iter()
                .map(|(w, min_u)| w.positions().saturating_sub(*min_u))
                .collect();
            let extras = distribute_capped(&extra_caps, chat_budget - reserved);
            for ((w, min_u), extra) in selected.into_iter().zip(extras) {
                let take = (min_u + extra).min(w.positions());
                if take >= 1 {
                    out.push(w.tokens[..take + 1].to_vec());
                }
            }
        }
    }

    for pw in slice_plain_windows(&plain, plain_budget) {
        out.push(pw.tokens);
    }
    out
}

fn truncate_window_to_scored(
    w: &CorpusWindow,
    want_scored: usize,
    score_all: bool,
) -> CorpusWindow {
    let pos_count = w.positions();
    let mut mask = vec![false; pos_count];
    let mut seen = 0usize;
    let mut last_pos = 0usize;
    for i in 0..pos_count {
        let eligible = score_all || w.target_mask[i];
        if eligible {
            mask[i] = true;
            seen += 1;
            last_pos = i;
            if seen == want_scored {
                break;
            }
        }
    }
    let keep_positions = if seen > 0 { last_pos + 1 } else { 0 };
    mask.truncate(keep_positions);
    let tokens = if keep_positions > 0 {
        w.tokens[..keep_positions + 1].to_vec()
    } else {
        Vec::new()
    };
    CorpusWindow {
        tokens,
        target_mask: mask,
        is_plain: w.is_plain,
    }
}

/// Selects evaluation windows for `mantle compare` targeting `max_tokens - 1`
/// scored positions across domains with the preset's templated/plain split.
pub(crate) fn budget_compare_windows(
    windows: &[CorpusWindow],
    max_tokens: usize,
    preset: CorpusPreset,
    score_all_positions: bool,
) -> Vec<CorpusWindow> {
    let budget = max_tokens.saturating_sub(1).max(1);
    let prefill_cap = max_tokens.saturating_mul(6).max(64);
    let eligible_count = |w: &CorpusWindow| {
        if score_all_positions {
            w.positions()
        } else {
            w.scored_positions()
        }
    };

    let chat: Vec<&CorpusWindow> = windows
        .iter()
        .filter(|w| !w.is_plain && (score_all_positions || w.first_target_pos() < prefill_cap))
        .collect();
    let plain: Vec<CorpusWindow> = windows.iter().filter(|w| w.is_plain).cloned().collect();

    let avail_chat: usize = chat.iter().map(|w| eligible_count(w)).sum();
    let avail_plain: usize = plain.iter().map(&eligible_count).sum();
    let (chat_budget, plain_budget) =
        split_ratio_budgets(budget, avail_chat, avail_plain, preset.plain_ratio());

    let mut out = Vec::new();
    if chat_budget > 0 && !chat.is_empty() {
        let active = chat.len().min(chat_budget);
        let caps: Vec<usize> = chat[..active].iter().map(|w| eligible_count(w)).collect();
        let alloc = distribute_capped(&caps, chat_budget);
        for (&w, &want) in chat[..active].iter().zip(alloc.iter()) {
            if want >= 1 {
                let sliced = truncate_window_to_scored(w, want, score_all_positions);
                if sliced.scored_positions() > 0 {
                    out.push(sliced);
                }
            }
        }
    }

    if plain_budget > 0 && !plain.is_empty() {
        let active = plain.len().min(plain_budget);
        let caps: Vec<usize> = plain[..active].iter().map(&eligible_count).collect();
        let alloc = distribute_capped(&caps, plain_budget);
        for (w, &want) in plain[..active].iter().zip(alloc.iter()) {
            if want >= 1 {
                let sliced = truncate_window_to_scored(w, want, score_all_positions);
                if sliced.scored_positions() > 0 {
                    out.push(sliced);
                }
            }
        }
    }

    if out.is_empty()
        && let Some(first) = windows.first()
    {
        let sliced = truncate_window_to_scored(first, budget, true);
        if sliced.scored_positions() > 0 {
            out.push(sliced);
        }
    }
    out
}

struct LoadedConfigs {
    tokenizer: Tokenizer,
    tok_cfg: Vec<u8>,
    hf_cfg: Vec<u8>,
}

fn load_configs_from_file(
    file: &File,
    paths: &TokenizerPaths,
) -> Result<LoadedConfigs, Box<dyn Error>> {
    let source = load_tokenizer_source(file, paths)?;
    let tok_cfg = source.tokenizer_config().to_vec();
    let tokenizer = Tokenizer::from_source(&source)?;
    let hf_cfg = file
        .read_metadata_section(SectionType::HF_CONFIG_JSON)?
        .unwrap_or_default();
    Ok(LoadedConfigs {
        tokenizer,
        tok_cfg,
        hf_cfg,
    })
}

/// Builds calibration token windows for `mantle probe` from an open container.
pub(crate) fn probe_windows_for_container(
    file: &File,
    paths: &TokenizerPaths,
    tokenizer: &Tokenizer,
    preset: CorpusPreset,
    total_positions: usize,
) -> Result<Vec<Vec<i32>>, Box<dyn Error>> {
    let source = load_tokenizer_source(file, paths)?;
    let tok_cfg = source.tokenizer_config();
    let hf_cfg = file
        .read_metadata_section(SectionType::HF_CONFIG_JSON)?
        .unwrap_or_default();
    let windows = render_windows_with_configs(tokenizer, tok_cfg, &hf_cfg, preset)?;
    Ok(budget_probe_windows(&windows, total_positions, preset))
}

/// Builds target-annotated evaluation windows for `mantle compare`.
pub(crate) fn compare_windows_for_path(
    model: &Path,
    paths: &TokenizerPaths,
    preset: CorpusPreset,
    max_tokens: usize,
    score_all_positions: bool,
) -> Result<Vec<CorpusWindow>, Box<dyn Error>> {
    let file = File::open(model)?;
    let loaded = load_configs_from_file(&file, paths)?;
    let windows =
        render_windows_with_configs(&loaded.tokenizer, &loaded.tok_cfg, &loaded.hf_cfg, preset)?;
    Ok(budget_compare_windows(
        &windows,
        max_tokens,
        preset,
        score_all_positions,
    ))
}

/// Verifies that `candidate_tokenizer` produces the exact same token windows
/// as `ref_windows` when rendering `preset` under `reference`'s template.
pub(crate) fn candidate_windows_match_reference(
    reference: &Path,
    paths: &TokenizerPaths,
    candidate_tokenizer: &Tokenizer,
    preset: CorpusPreset,
    max_tokens: usize,
    score_all_positions: bool,
    ref_windows: &[CorpusWindow],
) -> Result<bool, Box<dyn Error>> {
    let file = File::open(reference)?;
    let source = load_tokenizer_source(&file, paths)?;
    let tok_cfg = source.tokenizer_config();
    let hf_cfg = file
        .read_metadata_section(SectionType::HF_CONFIG_JSON)?
        .unwrap_or_default();
    let windows = render_windows_with_configs(candidate_tokenizer, tok_cfg, &hf_cfg, preset)?;
    let budgeted = budget_compare_windows(&windows, max_tokens, preset, score_all_positions);
    if budgeted.len() != ref_windows.len() {
        return Ok(false);
    }
    Ok(budgeted
        .iter()
        .zip(ref_windows.iter())
        .all(|(a, b)| a.tokens == b.tokens))
}

/// Renders a single generation prompt for Sigma block-diffusion comparison.
pub(crate) fn sigma_prompt_for_path(
    model: &Path,
    paths: &TokenizerPaths,
    preset: CorpusPreset,
) -> Result<String, Box<dyn Error>> {
    let file = File::open(model)?;
    let loaded = load_configs_from_file(&file, paths)?;
    let arch = resolve_arch_name(&loaded.hf_cfg);
    let resolved = prompt_template(None, &loaded.tok_cfg, &loaded.hf_cfg, &arch);
    let ctx = RenderContext::new(
        &loaded.tokenizer,
        &loaded.tok_cfg,
        &loaded.hf_cfg,
        &resolved.template,
    );
    let Some(sample) = samples(preset).first() else {
        return Err("corpus: empty preset".into());
    };
    match *sample {
        Sample::Plain(plain) => Ok(format!("{plain}\n")),
        Sample::Chat {
            messages,
            tools,
            disable_thinking,
        } => {
            let parsed: Vec<Message> = serde_json::from_str(messages)?;
            let prompt_end = parsed
                .iter()
                .position(|m| m.role == "assistant")
                .unwrap_or(parsed.len());
            let slice = if prompt_end > 0 {
                &parsed[..prompt_end]
            } else {
                &parsed[..]
            };
            let tool_defs: Vec<Value> = match tools {
                Some(raw) => serde_json::from_str(raw)?,
                None => Vec::new(),
            };
            ctx.render_messages(slice, &tool_defs, disable_thinking, true)
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn test_tokenizer(add_bos: bool, chat_template: Option<&str>) -> (Tokenizer, Vec<u8>) {
        // Byte/word BPE fixture with special chat tokens so token ratios and
        // turn boundaries can be asserted deterministically.
        let tok_json = br#"{
          "version": "1.0",
          "model": {
            "type": "BPE",
            "vocab": {
              "<unk>": 0, "<bos>": 1, "<|im_start|>": 2, "<|im_end|>": 3,
              "<think>": 4, "</think>": 5, "<tool_call>": 6, "</tool_call>": 7,
              " ": 8, "\n": 9, "a": 10, "e": 11, "i": 12, "o": 13, "u": 14,
              "s": 15, "t": 16, "r": 17, "n": 18, "l": 19, "c": 20, "d": 21,
              "m": 22, "p": 23, "f": 24, "g": 25, "h": 26, "b": 27, "y": 28,
              "v": 29, "k": 30, "w": 31, "_": 32, ":": 33, "\"": 34, "{": 35,
              "}": 36, "(": 37, ")": 38, "0": 39, "1": 40, "2": 41, "3": 42,
              "4": 43, "5": 44, ".": 45, ",": 46, "-": 47, "/": 48, "=": 49
            },
            "merges": [],
            "unk_token": "<unk>"
          },
          "added_tokens": [
            {"id": 1, "content": "<bos>", "special": true},
            {"id": 2, "content": "<|im_start|>", "special": true},
            {"id": 3, "content": "<|im_end|>", "special": true},
            {"id": 4, "content": "<think>", "special": true},
            {"id": 5, "content": "</think>", "special": true},
            {"id": 6, "content": "<tool_call>", "special": true},
            {"id": 7, "content": "</tool_call>", "special": true}
          ]
        }"#;
        let mut cfg = serde_json::json!({
            "bos_token": "<bos>",
            "eos_token": "<|im_end|>",
            "add_bos_token": add_bos,
            "add_eos_token": false,
        });
        if let Some(tpl) = chat_template {
            cfg["chat_template"] = serde_json::Value::String(tpl.to_string());
        }
        let cfg_bytes = serde_json::to_vec(&cfg).expect("config json");
        let tok = Tokenizer::from_slices(tok_json, &cfg_bytes).expect("tokenizer");
        (tok, cfg_bytes)
    }

    const QWEN_STYLE_JINJA: &str = concat!(
        "{%- if tools %}<|im_start|>system\n# Tools\n{%- for t in tools %}{{ t | tojson }}\n{%- endfor %}<|im_end|>\n{%- endif %}",
        "{%- for m in messages %}",
        "<|im_start|>{{ m.role }}\n",
        "{%- if m.role == 'assistant' and m.reasoning_content is defined and m.reasoning_content %}",
        "<think>\n{{ m.reasoning_content }}\n</think>\n\n",
        "{%- elif m.role == 'assistant' and enable_thinking is defined and not enable_thinking %}",
        "<think>\n\n</think>\n\n",
        "{% endif %}",
        "{{ m.content | default('', true) }}",
        "{%- if m.tool_calls %}{%- for tc in m.tool_calls %}\n<tool_call>\n{{ tc.function.name }}:{{ tc.function.arguments | tojson }}\n</tool_call>{%- endfor %}{%- endif %}",
        "<|im_end|>\n",
        "{%- endfor %}",
        "{%- if add_generation_prompt %}<|im_start|>assistant\n{%- if enable_thinking is defined and not enable_thinking %}<think>\n\n</think>\n\n{% endif %}{%- endif %}"
    );

    #[test]
    fn presets_parse_and_all_samples_are_well_formed() {
        assert_eq!(CorpusPreset::parse("mixed").unwrap(), CorpusPreset::Mixed);
        assert_eq!(CorpusPreset::parse("Code").unwrap(), CorpusPreset::Code);
        assert_eq!(CorpusPreset::parse("agent").unwrap(), CorpusPreset::Agent);
        assert_eq!(CorpusPreset::parse("prose").unwrap(), CorpusPreset::Prose);
        assert!(CorpusPreset::parse("other").is_err());

        for preset in [
            CorpusPreset::Mixed,
            CorpusPreset::Code,
            CorpusPreset::Agent,
            CorpusPreset::Prose,
        ] {
            let mut chat_count = 0usize;
            let mut plain_count = 0usize;
            for sample in samples(preset) {
                match *sample {
                    Sample::Plain(text) => {
                        assert!(text.len() > 200);
                        plain_count += 1;
                    }
                    Sample::Chat {
                        messages, tools, ..
                    } => {
                        let parsed: Vec<Message> =
                            serde_json::from_str(messages).expect("valid messages json");
                        assert!(!parsed.is_empty());
                        assert_eq!(
                            parsed.last().unwrap().role,
                            "assistant",
                            "built-in samples must end on a completed assistant turn"
                        );
                        if let Some(raw_tools) = tools {
                            let defs: Vec<Value> =
                                serde_json::from_str(raw_tools).expect("valid tools json");
                            assert!(!defs.is_empty());
                        }
                        chat_count += 1;
                    }
                }
            }
            assert!(chat_count >= 2 && plain_count >= 1);
        }
    }

    #[test]
    fn completed_turns_omit_dangling_generation_prompt_and_preserve_tools_and_thinking() {
        let (tok, tok_cfg) = test_tokenizer(false, Some(QWEN_STYLE_JINJA));
        let hf_cfg = br#"{"model_type":"qwen3_5","num_hidden_layers":2}"#;
        let ctx = RenderContext::new(&tok, &tok_cfg, hf_cfg, QWEN_STYLE_JINJA);

        // Completed debug cycle: tool calls, tool responses, and reasoning survive,
        // and no trailing empty `<|im_start|>assistant` is appended.
        let msgs: Vec<Message> = serde_json::from_str(AGENT_DEBUG_CYCLE).unwrap();
        let tools: Vec<Value> = serde_json::from_str(WORKSPACE_TOOLS).unwrap();
        let rendered = ctx.render_messages(&msgs, &tools, false, false).unwrap();
        assert!(rendered.contains("# Tools"));
        assert!(rendered.contains("<think>\n"));
        assert!(rendered.contains("<tool_call>\nread_file:"));
        assert!(rendered.contains("ConfigError::NoInputs"));
        assert!(
            rendered.ends_with("<|im_end|>\n"),
            "completed turn had dangling tail: {rendered}"
        );

        // Thinking-disabled sample triggers `not enable_thinking` branch.
        let no_think_msgs: Vec<Message> = serde_json::from_str(REASONING_DIRECT_NO_THINK).unwrap();
        let rendered_no_think = ctx
            .render_messages(&no_think_msgs, &[], true, false)
            .unwrap();
        assert!(rendered_no_think.contains("<think>\n\n</think>\n\n"));
        assert!(rendered_no_think.contains("3,888"));
        assert!(rendered_no_think.ends_with("<|im_end|>\n"));
    }

    #[test]
    fn broken_template_errors_loudly_while_templateless_base_model_preserves_structure() {
        // 1. Broken Jinja syntax on an unknown architecture must fail, never
        // degrade silently to role: content.
        let bad_tpl = "{% if unclosed_block %}";
        let (tok_bad, cfg_bad) = test_tokenizer(false, Some(bad_tpl));
        let base_hf = br#"{"model_type":"custom_base_lm","num_hidden_layers":2}"#;
        let err = render_windows_with_configs(&tok_bad, &cfg_bad, base_hf, CorpusPreset::Agent)
            .expect_err("broken template must error");
        assert!(
            err.to_string().contains("template"),
            "unexpected error: {err}"
        );

        // 2. Genuine base model with no template and no chat architecture falls
        // back to lossless structured text preserving tools, reasoning, and calls.
        let (tok_base, cfg_base) = test_tokenizer(false, None);
        let ctx = RenderContext::new(&tok_base, &cfg_base, base_hf, "");
        let msgs: Vec<Message> = serde_json::from_str(AGENT_DEBUG_CYCLE).unwrap();
        let tools: Vec<Value> = serde_json::from_str(WORKSPACE_TOOLS).unwrap();
        let fallback = ctx.render_messages(&msgs, &tools, false, false).unwrap();
        assert!(fallback.contains("<tools>\n"));
        assert!(fallback.contains("<think>\n"));
        assert!(fallback.contains("<tool_call id=\"call_1\" name=\"read_file\">"));
        assert!(fallback.contains("tool(name=read_file, id=call_1):"));
        assert!(!fallback.ends_with("assistant:\n"));
    }

    #[test]
    fn target_mask_excludes_prompt_headers_and_marks_assistant_tokens_and_eos() {
        let (tok, tok_cfg) = test_tokenizer(false, Some(QWEN_STYLE_JINJA));
        let hf_cfg = br#"{"model_type":"qwen3_5","num_hidden_layers":2}"#;
        let windows =
            render_windows_with_configs(&tok, &tok_cfg, hf_cfg, CorpusPreset::Agent).unwrap();

        // First window is AGENT_DEBUG_CYCLE (chat with tools).
        let chat = &windows[0];
        assert!(!chat.is_plain);
        assert_eq!(chat.target_mask.len(), chat.tokens.len() - 1);
        // Leading `<|im_start|>system\n# Tools...` tokens must NOT be scored.
        assert!(
            !chat.target_mask[0],
            "system header token 1 was masked true"
        );
        assert!(
            chat.first_target_pos() > 20,
            "prompt header was not masked out: first_target={}",
            chat.first_target_pos()
        );
        // Final closing `<|im_end|>` before trailing `\n` must be scored.
        let eos_pos = chat
            .tokens
            .iter()
            .rposition(|&id| id == 3)
            .expect("closing <|im_end|>");
        assert!(
            chat.target_mask[eos_pos - 1],
            "closing <|im_end|> stop prediction must be scored"
        );
    }

    #[test]
    fn windows_have_no_mid_stream_bos_and_enforce_token_ratios() {
        let bos_tpl = "{{ bos_token }}".to_string() + QWEN_STYLE_JINJA;
        for add_bos in [false, true] {
            let (tok, tok_cfg) = test_tokenizer(add_bos, Some(&bos_tpl));
            let hf_cfg = br#"{"model_type":"qwen3_5","num_hidden_layers":2}"#;
            let windows =
                render_windows_with_configs(&tok, &tok_cfg, hf_cfg, CorpusPreset::Mixed).unwrap();
            for (idx, w) in windows.iter().enumerate() {
                if !w.is_plain || add_bos {
                    assert_eq!(w.tokens[0], 1, "window {idx} missing leading BOS");
                }
                assert!(
                    !w.tokens[1..].contains(&1),
                    "window {idx} (add_bos={add_bos}) contained mid-stream or duplicate BOS"
                );
            }

            // Probe budget check: exact 20% plain share on Mixed across scales,
            // and every window fits `max_context = budget + 1`.
            for budget in [16usize, 200, 512, 2000] {
                let probe = budget_probe_windows(&windows, budget, CorpusPreset::Mixed);
                let total_pos: usize = probe.iter().map(|w| w.len() - 1).sum();
                assert!(total_pos <= budget && total_pos > 0);
                for w in &probe {
                    assert!(w.len() <= budget + 1);
                }
            }

            // Compare budget check at 500 scored tokens: ~20% plain on Mixed, ~50% on Prose.
            let cmp_mixed = budget_compare_windows(&windows, 501, CorpusPreset::Mixed, false);
            let total_scored: usize = cmp_mixed.iter().map(CorpusWindow::scored_positions).sum();
            let plain_scored: usize = cmp_mixed
                .iter()
                .filter(|w| w.is_plain)
                .map(CorpusWindow::scored_positions)
                .sum();
            assert_eq!(total_scored, 500);
            assert_eq!(plain_scored, 100, "Mixed must keep 1/5 plain positions");
            assert!(
                cmp_mixed.iter().filter(|w| !w.is_plain).count() >= 8,
                "all chat domains should participate at 500 scored positions"
            );

            let prose_win =
                render_windows_with_configs(&tok, &tok_cfg, hf_cfg, CorpusPreset::Prose).unwrap();
            let cmp_prose = budget_compare_windows(&prose_win, 401, CorpusPreset::Prose, false);
            let prose_total: usize = cmp_prose.iter().map(CorpusWindow::scored_positions).sum();
            let prose_plain: usize = cmp_prose
                .iter()
                .filter(|w| w.is_plain)
                .map(CorpusWindow::scored_positions)
                .sum();
            assert_eq!(prose_total, 400);
            assert_eq!(prose_plain, 200, "Prose must split 50/50 plain and chat");
        }
    }
}
