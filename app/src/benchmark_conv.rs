//! Conversation corpus loading, presets, and turn-boundary splitting for
//! `mantle benchmark`.

use std::path::Path;

use mantle_app::template::{Message, ToolCall, ToolCallFunction, Value};
use mantle_app::tools::ToolSet;
#[cfg(test)]
use mantle_app::tools::parse::parse_tool_calls;
use serde::Deserialize;

#[derive(Deserialize)]
#[serde(untagged)]
enum ConversationFile {
    Array(Vec<Message>),
    Object { messages: Vec<Message> },
}

fn msg(role: &str, content: &str) -> Message {
    Message {
        role: role.to_string(),
        content: Some(Value::String(content.to_string())),
        ..Default::default()
    }
}

fn tool_call(id: &str, name: &str, arguments: impl Into<Value>) -> ToolCall {
    ToolCall {
        id: id.to_string(),
        call_type: "function".to_string(),
        function: ToolCallFunction {
            name: name.to_string(),
            arguments: Some(arguments.into()),
        },
    }
}

fn assistant_tool_turn(content: Option<&str>, calls: Vec<ToolCall>) -> Message {
    Message {
        role: "assistant".to_string(),
        content: content.map(|s| Value::String(s.to_string())),
        tool_calls: calls,
        ..Default::default()
    }
}

fn tool_result(call_id: &str, name: &str, output: &str) -> Message {
    Message {
        role: "tool".to_string(),
        content: Some(Value::String(output.to_string())),
        name: name.to_string(),
        tool_call_id: call_id.to_string(),
        ..Default::default()
    }
}

/// Validates and returns a multi-turn conversation ending in a `user` message.
pub(crate) fn parse_conversation_json(raw: &str) -> Result<Vec<Message>, String> {
    let parsed: ConversationFile =
        serde_json::from_str(raw).map_err(|e| format!("invalid conversation JSON: {e}"))?;
    let messages = match parsed {
        ConversationFile::Array(list) | ConversationFile::Object { messages: list } => list,
    };
    validate_messages(&messages)?;
    Ok(messages)
}

/// Loads a conversation JSON file from `path`.
pub(crate) fn load_conversation_file(path: &Path) -> Result<Vec<Message>, String> {
    let raw = std::fs::read_to_string(path)
        .map_err(|e| format!("benchmark: read conversation {:?}: {e}", path.display()))?;
    parse_conversation_json(&raw)
}

fn validate_messages(messages: &[Message]) -> Result<(), String> {
    if messages.len() < 2 {
        return Err(
            "benchmark: conversation must contain at least one history message and a final user turn"
                .to_string(),
        );
    }
    let last_role = messages.last().map(|m| m.role.as_str()).unwrap_or_default();
    if !last_role.eq_ignore_ascii_case("user") {
        return Err(format!(
            "benchmark: conversation must end with a 'user' message, got '{last_role}'"
        ));
    }
    Ok(())
}

/// Builds the built-in multi-turn engineering conversation preset (`chat-2k` or
/// `chat-4k`), sized so `chat-2k` crosses sliding-window and QSA thresholds
/// (~2.2k-2.7k history tokens) and `chat-4k` reaches ~4.2k-4.8k history tokens,
/// or the `agent-2k` read-only tool-calling loop preset, sized close to
/// `chat-2k`.
pub(crate) fn preset_messages(name: &str) -> Result<Vec<Message>, String> {
    if name == "agent-2k" {
        return Ok(agent_preset_messages());
    }
    let turns = match name {
        "chat-2k" => &SEED_TURNS[..8],
        "chat-4k" => SEED_TURNS,
        other => return Err(format!("unknown benchmark preset '{other}'")),
    };
    let mut out = Vec::with_capacity(2 + turns.len() * 2);
    out.push(msg("system", SYSTEM_PROMPT));
    for &(user, assistant) in turns {
        out.push(msg("user", user));
        out.push(msg("assistant", assistant));
    }
    out.push(msg("user", FINAL_USER_TURN));
    Ok(out)
}

/// Tool schemas rendered alongside a preset (`agent-2k` carries the built-in
/// read-only workspace tools; conversational presets carry none).
pub(crate) fn preset_tools(name: &str) -> Vec<Value> {
    if name == "agent-2k" {
        ToolSet::read_only().definitions()
    } else {
        Vec::new()
    }
}

/// Counts tool calls in `messages` whose name and arguments appear unchanged
/// in `rendered` when parsed back with the model-output parser. A template that
/// drops or rewrites a call scores below the declared call count.
#[cfg(test)]
pub(crate) fn roundtripped_tool_calls(rendered: &str, messages: &[Message]) -> usize {
    let expected: Vec<&ToolCall> = messages.iter().flat_map(|m| m.tool_calls.iter()).collect();
    let mut next_id = 0;
    let parsed = parse_tool_calls(rendered, &mut next_id);
    parsed
        .calls
        .iter()
        .zip(expected)
        .filter(|(got, want)| {
            got.function.name == want.function.name
                && got.function.arguments == want.function.arguments
        })
        .count()
}

fn agent_preset_messages() -> Vec<Message> {
    let guidance = ToolSet::read_only().system_guidance(Path::new("/workspace"));
    let system = format!("{AGENT_SYSTEM_PROMPT}\n\n{guidance}");
    let mut out = vec![msg("system", &system)];
    out.push(msg("user", AGENT_USER_TASK));
    out.push(assistant_tool_turn(
        Some("I'll start by locating the benchmark module and the preset definitions."),
        vec![
            tool_call(
                "call_1",
                "grep",
                serde_json::json!({"pattern": "preset_messages|SEED_TURNS", "path": "app/src"}),
            ),
            tool_call(
                "call_2",
                "find",
                serde_json::json!({"pattern": "*.rs", "path": "app/src"}),
            ),
        ],
    ));
    out.push(tool_result("call_1", "grep", AGENT_GREP_RESULT));
    out.push(tool_result("call_2", "find", AGENT_FIND_RESULT));
    out.push(assistant_tool_turn(
        None,
        vec![tool_call(
            "call_3",
            "read",
            serde_json::json!({
                "path": "app/src/benchmark_conv.rs",
                "offset": 1,
                "limit": 95
            }),
        )],
    ));
    out.push(tool_result("call_3", "read", AGENT_READ_RESULT));
    out.push(assistant_tool_turn(
        Some("The preset lives in `benchmark_conv.rs`; next I'll inspect the renderer call site."),
        vec![tool_call(
            "call_4",
            "read",
            serde_json::json!({
                "path": "app/src/benchmark.rs",
                "offset": 410,
                "limit": 55
            }),
        )],
    ));
    out.push(tool_result("call_4", "read", AGENT_BENCH_RESULT));
    out.push(assistant_tool_turn(
        None,
        vec![
            tool_call(
                "call_5",
                "grep",
                serde_json::json!({
                    "pattern": "render_messages_prompt\\(",
                    "path": "app/src",
                    "glob": "*.rs"
                }),
            ),
            tool_call(
                "call_6",
                "ls",
                serde_json::json!({"path": "app/src/template"}),
            ),
        ],
    ));
    out.push(tool_result("call_5", "grep", AGENT_GREP_RENDER_RESULT));
    out.push(tool_result("call_6", "ls", AGENT_LS_TEMPLATE_RESULT));
    out.push(msg("user", AGENT_FINAL_USER_TURN));
    out
}

const AGENT_SYSTEM_PROMPT: &str = r#"You are an autonomous coding agent investigating a read-only checkout of a Rust workspace at `/workspace`. Never guess file contents, symbol names, or line numbers: search first, then open the file to confirm the exact text. Prefer one targeted search over broad sweeps, cite paths relative to the workspace root, and keep tool batches small enough that every result is used. Each tool call's JSON arguments must match the tool's schema, and the matching `tool` result repeats the same `id`. If a search returns no matches, say so and try a shorter pattern or a different directory.

Tool notes: `grep` matches a regular expression over file contents and prints `path:line: text` (pass `glob` to narrow by extension); `find` locates files by glob pattern; `ls` lists a directory with a trailing `/` on subdirectories; `read` prints a numbered slice of one file, so use `offset` and `limit` for files longer than a screen. Do not edit files or run shell commands: only these four read-only tools are available."#;

const AGENT_USER_TASK: &str = "Investigate the benchmark conversation presets here. How does `mantle benchmark --preset` select a conversation, where does the preset data live, and how is the final user turn separated from the seeded history for warm runs? Check the benchmark and template code and report the key functions and files.";

const AGENT_GREP_RESULT: &str = r#"app/src/benchmark.rs:20:    load_conversation_file, preset_messages, split_turn_boundary, turn_split_probe_messages,
app/src/benchmark.rs:362:        (_, Some(preset)) => Some(preset_messages(preset)?),
app/src/benchmark.rs:1188:        let p2 = preset_messages("chat-2k").unwrap();
app/src/benchmark.rs:1189:        let p4 = preset_messages("chat-4k").unwrap();
app/src/benchmark_conv.rs:61:pub(crate) fn preset_messages(name: &str) -> Result<Vec<Message>, String> {
app/src/benchmark_conv.rs:63:        "chat-2k" => &SEED_TURNS[..8],
app/src/benchmark_conv.rs:64:        "chat-4k" => SEED_TURNS,
app/src/benchmark_conv.rs:103:const SEED_TURNS: &[(&str, &str)] = &["#;

const AGENT_FIND_RESULT: &str = r#"app/src/agent.rs
app/src/allocate.rs
app/src/benchmark.rs
app/src/benchmark_conv.rs
app/src/catalog.rs
app/src/chat.rs
app/src/compare.rs
app/src/config.rs
app/src/fit.rs
app/src/human.rs
app/src/importance.rs
app/src/inspect.rs
app/src/keys.rs
app/src/lib.rs
app/src/lookup_index.rs
app/src/main.rs
app/src/pack.rs
app/src/paths.rs
app/src/probe.rs
app/src/probe_kl.rs
app/src/prompt.rs
app/src/quantize.rs
app/src/show.rs
app/src/sigma.rs
app/src/staged.rs
app/src/style.rs
app/src/text.rs
app/src/trace.rs
app/src/turn.rs
app/src/verify.rs"#;

const AGENT_READ_RESULT: &str = r#"     1	//! Conversation corpus loading, presets, and turn-boundary splitting for
     2	//! `mantle benchmark`.
     3	
     4	use std::path::Path;
     5	
     6	use mantle_app::template::{Message, Value};
     7	use serde::Deserialize;
     8	
     9	#[derive(Deserialize)]
    10	#[serde(untagged)]
    11	enum ConversationFile {
    12	    Array(Vec<Message>),
    13	    Object { messages: Vec<Message> },
    14	}
    15	
    16	fn msg(role: &str, content: &str) -> Message {
    17	    Message {
    18	        role: role.to_string(),
    19	        content: Some(Value::String(content.to_string())),
    20	        ..Default::default()
    21	    }
    22	}
    23	
    24	/// Validates and returns a multi-turn conversation ending in a `user` message.
    25	pub(crate) fn parse_conversation_json(raw: &str) -> Result<Vec<Message>, String> {
    26	    let parsed: ConversationFile =
    27	        serde_json::from_str(raw).map_err(|e| format!("invalid conversation JSON: {e}"))?;
    28	    let messages = match parsed {
    29	        ConversationFile::Array(list) | ConversationFile::Object { messages: list } => list,
    30	    };
    31	    validate_messages(&messages)?;
    32	    Ok(messages)
    33	}
    34	
    35	/// Loads a conversation JSON file from `path`.
    36	pub(crate) fn load_conversation_file(path: &Path) -> Result<Vec<Message>, String> {
    37	    let raw = std::fs::read_to_string(path)
    38	        .map_err(|e| format!("benchmark: read conversation {:?}: {e}", path.display()))?;
    39	    parse_conversation_json(&raw)
    40	}
    41	
    42	fn validate_messages(messages: &[Message]) -> Result<(), String> {
    43	    if messages.len() < 2 {
    44	        return Err(
    45	            "benchmark: conversation must contain at least one history message and a final user turn"
    46	                .to_string(),
    47	        );
    48	    }
    49	    let last_role = messages.last().map(|m| m.role.as_str()).unwrap_or_default();
    50	    if !last_role.eq_ignore_ascii_case("user") {
    51	        return Err(format!(
    52	            "benchmark: conversation must end with a 'user' message, got '{last_role}'"
    53	        ));
    54	    }
    55	    Ok(())
    56	}"#;

const AGENT_BENCH_RESULT: &str = r#"   410	        let probe_msgs = turn_split_probe_messages(messages);
   411	        let probe_text = render_messages_prompt(
   412	            &probe_msgs,
   415	            fallback,
   422	        )?
   423	        .text;
   424	        let probe_tokens = encode_prompt(&probe_text)?;
   425	        let split = split_turn_boundary(&full_tokens, &probe_tokens);
   426	        if full_tokens.is_empty() || (!args.cold && (split == 0 || split == full_tokens.len())) {
   427	            return Err("benchmark: no distinct conversation prefix and final turn; check the template or pass --cold".into());
   428	        }
   429	        let need = full_tokens
   430	            .len()
   431	            .saturating_add(usize::try_from(args.steps.max(0)).unwrap_or(usize::MAX));
   432	        if effective_max_context > 0 && need > effective_max_context {
   433	            return Err(format!(
   434	                "benchmark: conversation + steps needs {need} tokens, exceeding --max-context {effective_max_context} (pass `-c {}`)",
   435	                need.checked_next_power_of_two().unwrap_or(need)
   436	            )
   437	            .into());
   438	        }
   439	        (full_tokens, Some(split))
   440	    } else {"#;

const AGENT_GREP_RENDER_RESULT: &str = r#"app/src/benchmark.rs:24:    BackendRequest, Engine, TokenizerDecoder, prepare_model, render_messages_prompt, render_prompt,
app/src/benchmark.rs:418:        let full_text = render_messages_prompt(
app/src/benchmark.rs:433:        let probe_text = render_messages_prompt(
app/src/main.rs:1079:    let rendered = render_messages_prompt(
app/src/main.rs:1465:    render_messages_prompt(
app/src/main.rs:1480:pub(crate) fn render_messages_prompt(
app/src/serve/slots.rs:37:use crate::{SamplerOverrides, build_sampler_config, render_messages_prompt};
app/src/serve/slots.rs:310:    render_messages_prompt(
app/src/serve/slots.rs:974:            let rendered = render_messages_prompt(
"#;

const AGENT_LS_TEMPLATE_RESULT: &str = r#"display.rs
error.rs
jinja.rs
json.rs
mod.rs
render.rs
render_chatml.rs
render_gemma.rs
render_mistral3.rs
render_qwen3.rs
resolve.rs
types.rs
value.rs"#;

const AGENT_FINAL_USER_TURN: &str = "Based on those findings, summarise how a new preset should be wired into `mantle benchmark`, name the functions and files involved, and state the one invariant a preset must satisfy for warm runs to split the final turn correctly.";

/// Splits `full_tokens` at the start of the final user turn by rendering the
/// same history followed by a distinct sentinel user turn and taking their
/// longest common token prefix.
pub(crate) fn split_turn_boundary(full_tokens: &[i32], probe_tokens: &[i32]) -> usize {
    full_tokens
        .iter()
        .zip(probe_tokens)
        .take_while(|(a, b)| a == b)
        .count()
}

/// Builds a probe conversation keeping the entire history `messages[..len-1]`
/// and replacing the final user turn with a sentinel string so templates emit
/// identical `<think>` pruning and assistant headers up to the final user text.
pub(crate) fn turn_split_probe_messages(messages: &[Message]) -> Vec<Message> {
    let mut probe = messages[..messages.len().saturating_sub(1)].to_vec();
    probe.push(msg("user", "__MANTLE_BENCH_TURN_SPLIT_SENTINEL__"));
    probe
}

const SYSTEM_PROMPT: &str = "\
You are a systems performance engineer advising on low-latency Rust services, CUDA kernels, Linux I/O, and storage engines. Keep answers concise, quantitative, and grounded in first-principles hardware limits (memory bandwidth, PCIe latency, cache hierarchy, and thread scheduling).";

const FINAL_USER_TURN: &str = "\
Looking across everything we just discussed—the storage WAL trade-offs, bounded async backpressure, pinned host-device transfers, and quantized decode occupancy—what single bottleneck is most likely to hurt tail latency (p99 TTFT and inter-token jitter) when concurrent multi-turn requests arrive at mixed context depths of 2k to 16k tokens, and what concrete metric would you inspect first to verify it?";

const SEED_TURNS: &[(&str, &str)] = &[
    (
        "We are tuning a Go/SQLite metadata service that handles both bulk indexer writes and concurrent user queries. Under bursty writes, p99 read latency jumps from 2 ms to 180 ms even though CPU is below 25%. What should we check first in the SQLite configuration and connection pool?",
        "That signature—low CPU combined with 100 ms+ read stalls during write bursts—usually points to three SQLite serialization bottlenecks rather than disk saturation:\n\
1. **Single shared connection pool:** If your service opens one `database/sql` pool with `MaxOpenConns > 1` in rollback journal mode or shares write and read transactions behind a global Go mutex, readers queue behind `fsync()`. Separate a single-connection writer pool (`SetMaxOpenConns(1)`) from a bounded multi-connection reader pool (`SetMaxOpenConns(runtime.NumCPU())`) using `PRAGMA journal_mode=WAL` and `PRAGMA synchronous=NORMAL`.\n\
2. **WAL checkpoint stalls (`SQLITE_BUSY` / blocking checkpoints):** Once the WAL reaches `wal_autocheckpoint` (default 1000 pages, ~4 MiB), the next committing writer attempts a passive checkpoint; if a long-running analytical read transaction pins an old snapshot, WAL grows unboundedly until an active/truncate checkpoint blocks writers and starves readers. Run `PRAGMA wal_autocheckpoint=4000` with explicit periodic `PASSIVE` checkpoints from a background worker and set `PRAGMA busy_timeout=5000` on every opened connection (`_txlock=immediate` on write txns).\n\
3. **Reader lock contention on `mmap` & page cache:** Enable `PRAGMA temp_store=MEMORY` and `PRAGMA cache_size=-65536` (64 MiB per conn) alongside `PRAGMA mmap_size=268435456` so hot B-tree interior pages stay in kernel page cache without `pread()` syscall overhead.",
    ),
    (
        "Switching to separate reader/writer pools dropped p99 read latency to 6 ms, but during bulk re-indexing we noticed the WAL grows past 600 MiB because one UI reporting endpoint holds a read transaction open for 45 seconds while streaming CSV. How do we prevent a single slow HTTP consumer from blocking WAL reclamation?",
        "A streaming HTTP handler holding an open SQLite snapshot pins the oldest WAL frame mark (`mxFrame` in `-shm`), so checkpoints cannot recycle frames past that mark no matter how fast writers commit.\n\
There are three clean ways to eliminate snapshot pinning without stalling exports:\n\
- **Cursor pagination in small keyset batches:** Instead of one `SELECT ...` held open across a slow TCP socket, fetch pages of 1,000 rows keyed by `(updated_at, id) > (?, ?)` inside short read transactions (`< 5 ms` each) and serialize/flush outside any transaction. Snapshot age drops from 45 seconds to 5 milliseconds, letting `PASSIVE` checkpoints advance continuously.\n\
- **Materialize into an in-memory/temp buffer up front:** If strict point-in-time consistency across a 10k-row report is mandatory, copy rows into a pre-sized slice (`cap` from `COUNT` or estimate) within one sub-50 ms read transaction, commit/rollback immediately, and then stream bytes to the slow HTTP response writer.\n\
- **Bound read transaction duration in middleware:** Wrap every read handler with a short query context deadline (e.g., 500 ms for interactive RPCs) and monitor `sqlite_wal_checkpoint_blocked` counters plus `PRAGMA wal_checkpoint(PASSIVE)` return codes `(busy, log_frames, checkpointed_frames)`—whenever `log_frames - checkpointed_frames` climbs monotonically across two ticks, you have a pinned reader.",
    ),
    (
        "On the GPU inference worker, we added CUDA graph capture for single-token decode, and latency stabilized. However, whenever context length crosses chunk boundaries during long generations, throughput dips briefly and RSS creeps upward over hours. What causes the transient dip and gradual host memory growth?",
        "Both symptoms match the classic lifecycle traps of `cudaStreamBeginCapture` / `cudaGraphInstantiate` caches:\n\
1. **Transient stalls on chunk boundaries:** Split-KV decode kernels change grid dimensions (`n_chunks`) as `pos` crosses thresholds (`16, 32, 64, 128`). Each unseen grid geometry misses the graph cache, runs one eager capture pass (`cudaStreamBeginCapture` + `cudaGraphInstantiate`, typically 1.5–4 ms of driver/MMU setup on the hot stream), and populates a new `cudaGraphExec_t`. If your LRU graph cache capacity (`TOKEN_GRAPH_CAP`) is smaller than the number of distinct active chunk counts (for instance `cap = 4` while decode sweeps `1..128` chunks across 8 powers of two), later runs evict earlier chunk graphs or thrash when switching between sequence lengths.\n\
2. **Slow RSS growth from uncollected graphs or host staging:** Every instantiated `cudaGraphExec_t` retains ~0.5–3 MiB of driver-side kernel node descriptors and pinned command buffers, while repeated captures can pin temporary host slabs if you allocate fresh buffers on capture misses. Ensure your graph cache uses an explicit LRU cap sized for all power-of-two chunk buckets (`cap >= 8`), destroys evicted `cudaGraphExec_t` handles deterministically, and reuses preallocated static device/pinned buffers for `step_meta` (`[token_id, pos]`), `logits`, and quantized scratch so captured graph pointers remain immutable across requests.",
    ),
    (
        "For hybrid models mixing attention layers with Gated DeltaNet or causal short-conv layers, why do server multi-turn chat requests suddenly drop back to prefilling the full conversation history whenever the client sends back the previous assistant turn without its `<think>` block?",
        "Pure attention models store KV vectors append-only by position `0..pos`, so when a chat template strips an earlier `<think>...</think>` span on turn `N+1` and shifts subsequent tokens left, `Generator` finds the longest common token prefix `keep` and rewinds the KV write cursor `pos = keep` for free.\n\
Hybrid models cannot do that with a bare cursor move for three distinct architectural reasons:\n\
- **Recurrent DeltaNet & Mamba state:** The `[n_value_heads, d_k, d_v]` recurrent matrix and conv history ring have folded all tokens `0..self.pos` in-place; stepping `self.pos` backward leaves future tokens mixed into those matrices.\n\
- **Causal short-conv (`short_conv` / `conv_state`):** Depthwise convolutions keep a rolling `[channels, kernel - 1]` window overwritten on each forward step; rewinding discards no future state unless an earlier window snapshot was saved.\n\
- **QSA indexers & sliding-window ring KV:** Compressed QSA tail blocks and modulo-`cache_len` ring KV caches overwrite earlier slots once `pos > cache_len`. Calling `rewind()` refuses on all of these, forcing `Generator` to reset to 0 and re-prefill thousands of unchanged history tokens. Capturing a lightweight host-RAM checkpoint just before the stripped generation header (`all_tokens.len() - tail_margin`, where DeltaNet/conv/QSA-tail/ring-KV total only a few MiB per snapshot) restores `seed_len` in ~2 ms over PCIe instead of waiting seconds to re-prefill the whole conversation.",
    ),
    (
        "How big is a host-RAM checkpoint for a 35B hybrid DeltaNet+MoE model like Qwen4-35B-A3B, and how much time does D2H snapshot capture add if we run it once per conversation turn?",
        "Let's sum the exact mutable bytes across Qwen4-35B-A3B (`40` layers total: `30` DeltaNet `linear_attention` layers and `10` full QSA `indexed_attention` layers):\n\
- **DeltaNet layers (`30`):** Each layer holds a recurrent state (`32` value heads * `128 * 128` floats = `2.0 MiB` per layer, so `60 MiB` across 30 layers) plus a `conv_state` (`~96 KiB/layer` = `2.9 MiB`).\n\
- **N-gram PLE layers:** Only the dilated `conv_state` (`~200 KiB`) plus the tiny host token ring history.\n\
- **QSA indexers (`10`):** Only `qsa_tail` (`16 * 128 * 4 B` = `8 KiB` per layer, `< 100 KiB` total); `qsa_blocks` is append-only so truncating/indexing by `ckpt_pos / compress_ratio` needs zero copy.\n\
- **Full-attention KV caches (`10`):** Zero bytes copied! Linear KV grows append-only up to `max_context` (since `checkpoint` only saves mutable overwriting/recurrent state), so positions `0..ckpt_pos` stay untouched in VRAM.\n\
Total snapshot size is roughly **63 MiB in host RAM** and **0 bytes of extra VRAM**. Queueing async `cudaMemcpyAsync(D2H)` once per turn over PCIe 4.0 x16 (~24 GB/s) takes **~2.6 ms**, and restoring on a thinking-strip rewind takes another **~2.6 ms**—compared to **1,500–4,000+ ms** to re-prefill a 2k–4k conversation!",
    ),
    (
        "What about a distributed/local serving pipeline where one prompt cache serves multiple HTTP endpoints (`/v1/responses`, `/v1/chat/completions`)? Should we also isolate prefill chunking so one 16k prefill doesn't starve an interactive decision request or stream cancellation?",
        "Yes—two controls prevent long prefills from stalling interactive slots or wasting compute after client disconnects:\n\
1. **Chunked prefill with cooperative cancellation checks:** Slice large prompts into 256- or 512-token chunks rather than submitting a single monolithic 16k prefill batch into cuBLAS and attention kernels. Between chunks, poll the request's `AtomicBool` cancel flag so an aborted SSE connection exits within tens of milliseconds instead of holding the GPU busy for seconds, and bound workspace scratch allocations (`GemmScratch` and tiled prefill scores) to `chunk_size` rather than full sequence length.\n\
2. **Strict slot separation for fast `/v1/decisions`:** Keep the dedicated pinned Decide Slot isolated from general chat/tool traffic so batch scoring items (`Evidence:\\n...\\nQuestion:\\n...`) share an invariant common prefix inside their own KV cache while interactive multi-turn conversations maintain theirs cleanly in the Main Slot.",
    ),
    (
        "When we inspect CUDA Nsight or `--profile` tables for quantized decode (`nq4` / `k4` / `nvfp4`) on Ada/Hopper GPUs, what separates a kernel that hits 80% of HBM bandwidth roof from one stuck at 20% even when bytes moved looks right?",
        "At batch size `1` (decode GEMV), arithmetic intensity is ~1–2 FLOP/byte, so wall time should equal `(weight_bytes) / HBM_bandwidth` once launch overhead is hidden. When a kernel only reaches 20% of memory roof, look for four concrete bottlenecks in order:\n\
1. **Uncoalesced or narrow loads per warp lane:** Loading scalar `u8`/`u16` nibbles inside the inner loop forces 32-byte L1 sector amplification and stalls dependency chains on scale/zero fetches. Packing weights along warp-contiguous 128-bit `uint4` loads (so one warp issues 512 contiguous bytes per instruction) saturates memory controllers without L2 thrashing.\n\
2. **Low active warps per SM on thin matrices:** On a 132-SM H200 or 28-SM 3060, an `o_proj` or `down` matrix with `2048` rows and `1` warp per row launches only `512` warps (< 4 warps/SM on Hopper)—far below the latency-hiding occupancy needed to cover 400-cycle HBM latency. Splitting each row across `2–8` warps (`qd_choose_warps_per_row`) with a single shared-memory/shuffle reduction raises SM occupancy above 50%.\n\
3. **Host-side syncs & separate activation-quantize launches:** Quantizing `[1, hidden]` to Q8 (`int8` + per-32 block scale) in a standalone kernel costs 6–15 us of launch + global write/readback every op (`2x` per layer). Fusing `silu(gate)*up -> quantize_q8` and `residual_add + rmsnorm -> quantize_q8` eliminates ~85% of standalone elementwise launches.\n\
4. **Register spills in attention or LUTs:** Placing dynamic nibble/E4M3 lookup tables in `__constant__` or exceeding 255 registers forces serialized local-memory spills or `__constant__` bank conflicts; keeping small decode tables in ALU bitwise ops (`PRMT` / float bit assembly) and capping vectors per lane prevents local spills.",
    ),
    (
        "We also benchmarked `Inkling-2-Mini` (`24` looped MoE layers with `6–17` looped 3x) with `--mtp`. Acceptance averaged ~14% (1.96 tok/step) under temperature 0.8, making MTP slower than single-token CUDA graphs (`25.1` vs `123.6 tok/s`). When does MTP actually pay off?",
        "Speculative decoding pays off strictly when `E[accepted_tokens_per_step] * T_target_1tok > T_draft + T_verify(k+1)`.\n\
- At `123.6 tok/s` standard single-token decode inside a full-token CUDA graph (`~8.1 ms/tok`), a 1-token step is extraordinarily cheap, while 7-step MTP drafting plus ungraphed 8-token verification under `T=0.8` only yields `1.96 tok/step` (`14%` accept rate), so overhead dominates (`~78 ms/step` -> `25.1 tok/s`).\n\
- By contrast, `--mtp` wins decisively whenever **1-token target decode is much slower than batched verification**: (a) **host-offloaded MoE / low-VRAM GPUs** (`helix` 3050 / `carina` 3060) where target decode is ~13–15 tok/s (`~70 ms/tok`) so verifying 8 tokens at once takes almost the same PCIe/expert time as 1 token, turning 1.96 tok/step into ~1.6–2.0x speedup; (b) **greedy (`temp=0`) or low-entropy code/structured-JSON completion** where draft acceptance climbs from 14% to 55–80% (`4–6 tok/step`); and (c) once speculative verify runs under captured CUDA graphs with device-side greedy/rejection sampling (zero D2H logit stalls).",
    ),
    (
        "Now let's talk about hybrid CPU+GPU execution on consumer cards like an RTX 3050 4 GiB or RTX 3060 12 GiB when serving a 35B MoE checkpoint mmap'd from disk. Why is Run 1 after cold model load almost 10x slower at prefill (`8 tok/s` vs `76 tok/s` on Run 2)?",
        "Because `mcf` keeps cold expert weights (`~16–20 GiB`) host-mapped rather than copying them eagerly into GPU memory or touching every page at load:\n\
1. **Major/minor page faults on first forward:** During the first warm prefill pass, touching each selected expert row faults 4 KiB (or 2 MiB THP) pages from NVMe/ext4 into the Linux page cache for the first time. At ~4 GiB/s sequential NVMe or slower random 64 KiB reads across 160 sparse experts per layer, synchronous `major faults` stall CPU rayon workers mid-forward (`~8–10 tok/s`).\n\
2. **Steady-state Run 2 reads hot page cache:** Once those working-set expert pages sit in Linux RAM, Run 2 hits cached DRAM without disk I/O (`~76 tok/s` prefill and `~14 tok/s` decode bounded by DDR4/DDR5 host bandwidth).\n\
3. **Practical mitigations:** Call `madvise(MADV_WILLNEED)` asynchronously on resident/hot expert tables right after `load` only when `MemAvailable` exceeds file size cleanly, keep hot shared experts + top `K` looped layers in VRAM via a hotness-per-byte greedy VRAM planner, and run `--warmup 1` before recording latency benchmarks unless cold-start I/O is explicitly under test.",
    ),
    (
        "In Rust inference servers using Tokio async HTTP handlers talking to a `!Send` CUDA worker thread over channels, where do backpressure bugs usually hide when clients disconnect mid-stream?",
        "Two places account for most silent GPU burn and tail-latency spikes under client aborts:\n\
1. **Unbounded or unmonitored response channels:** If the worker writes every token to `tokio::sync::mpsc::unbounded_channel`, slow readers accumulate buffered events without backpressure; prefer bounded `mpsc::channel(N)` or pair the stream wrapper with an `Arc<AtomicBool>` cancel flag flipped in `Drop` (`CancelOnDrop`). When Axum/Hyper tears down the SSE response body on TCP `FIN`/`RST`, `Drop` sets `cancel = true` immediately even if the client never reads another byte.\n\
2. **Polling cancel only after an entire request completes:** Checking `cancel` only between HTTP requests lets a cancelled 8k-token prefill or 2,048-token generation monopolize the single CUDA stream for seconds. Checking `AtomicBool::load(Ordering::Relaxed)` both between prefill chunks and before each decode step inside `Generator::run_cancellable` aborts abandoned turns within one token time while preserving `self.context` cleanly up to the last committed token.",
    ),
    (
        "What about Q8 KV cache quantization vs F16 KV cache on long contexts? Does per-32-element block quantization hurt perplexity or attention accuracy on retrieval tasks, and how much VRAM/bandwidth does it save?",
        "Symmetric int8 KV quantization with one FP32 scale per 32 contiguous `head_dim` elements (`Q8_0` block layout) cuts KV storage nearly in half vs FP16 (`9 B` per 8 dims vs `16 B`, i.e., `1.125 bytes/elem` vs `2.0 bytes/elem`, or `~44%` reduction in KV footprint and DRAM traffic):\n\
- **Accuracy impact:** Across attention layers with RoPE and Per-Head QK-RMSNorm, post-norm K/V activations per head usually exhibit narrow dynamic range across contiguous dims (aside from static RoPE pair magnitudes), yielding typical KL divergence `< 1e-3` and `> 99.5%` greedy top-1 agreement relative to FP16 KV.\n\
- **Speed trade-off:** At short context (`< 256` tokens), `F16` and `Q8` attention take nearly identical time (launch-bound), while above `4k–32k` context `Q8` improves decode attention bandwidth by ~1.5–1.7x cleanly and lets medium GPUs hold ~1.8x larger context windows before VRAM fills or host spill triggers.",
    ),
    (
        "When sizing the CPU rayon worker pool for host-routed MoE inference on a hybrid P-core / E-core laptop CPU (e.g., 6 Performance cores with SMT + 8 Efficiency cores), why does pinning or running on all 16–20 OS threads often measure slower than capping at physical P-cores?",
        "Three hardware realities invert naive `num_cpus` scaling on hybrid x86 chips during small-expert GEMV:\n\
1. **Barrier skew on E-cores:** Each top-k MoE layer fans out a tight AVX2/AVX-VNNI dot-product slice across rayon threads and synchronizes immediately afterwards. If one E-core runs at 70% clock or lacks simultaneous dual-port FMA throughput, all P-cores wait idly at the join barrier on every single layer.\n\
2. **Memory-channel saturation:** A 2-channel DDR4/DDR5 laptop maxes out around `45–75 GB/s`. Ten P-core threads already saturate every memory controller bank; extra SMT siblings add only scheduler wake overhead and L1/L2 cache line thrashing without adding a single byte of DRAM bandwidth.\n\
3. **Cache-line false sharing on accumulators:** Batching all active top-k experts per token into one multi-expert dispatch with packed activation reuse avoids `K` redundant rayon fork-joins and cuts barrier overhead by ~8x while staying well below the channel saturation knee.",
    ),
    (
        "Suppose we want `/v1/responses` and `/v1/chat/completions` to both report `prompt_tokens_details.cached_tokens` accurately when prefix caching kicks in. Is there any subtle mismatch between client-perceived tokens and engine-rewound tokens?",
        "Yes—one subtle off-by-1..8 discrepancy shows up immediately if you naively report `common_prefix` instead of the actual tokens skipped by the engine:\n\
- When a pure-attention engine matches the entire prior `context` cleanly (`all_tokens.len() > common == context.len()`), `cached_tokens = common`.\n\
- When a prompt matches up to `common == all_tokens.len()` (exact repeat), `Generator` still must run at least 1 final token to produce logits (`keep = all_tokens.len().saturating_sub(1)`), so actual `cached_tokens = all_tokens.len() - prompt_tokens` (`common - 1`).\n\
- Most importantly, when a hybrid/checkpointing engine rewinds across stripped `<think>` tags (`common = 2040`, latest checkpoint `ckpt = 2034`), the engine resumes from `2034` and prefills `delta = all_tokens.len() - 2034` tokens. Computing `cached_tokens = total_input_tokens.saturating_sub(stats.prompt_tokens)` universally matches what the GPU/CPU *actually* avoided recomputing rather than a theoretical prefix string overlap.",
    ),
    (
        "If we later add continuous batching across concurrent requests (`B = 4..16`), how does the workload profile shift compared to single-stream (`B = 1`) serving, and which current optimizations still apply unchanged?",
        "At batch `B = 8..16`:\n\
- **Dense & MoE weight reads amortize:** Each active weight row is loaded once per micro-batch (or per grouped expert) across `B` rows via DP4A/tensor-core GEMM instead of `B` separate GEMVs, shifting projection kernels from pure HBM-bandwidth bound toward compute/tensor-core utilization while KV cache reads scale linearly with `B`.\n\
- **What carries over directly:** Multi-turn prefix checkpointing (per conversation state / request tree), Q8 KV compression, fused QK-prep/RoPE/store, fused DeltaNet register recurrence, and CUDA graph bucketing (`B` + chunk buckets) all pay off even more because KV bandwidth and host launch gaps become the remaining serial bottleneck once projection FLOPs amortize across `B`.",
    ),
    (
        "What about Linux `O_DIRECT` vs normal buffered `mmap` for loading a 35 GiB quantized model file on a desktop workstation with 64 GiB host RAM when parts of the model stay host-offloaded?",
        "On a 64 GiB workstation running a 35 GiB model, **buffered `mmap` (`MAP_PRIVATE` / `MADV_SEQUENTIAL` during weight upload, `MADV_RANDOM` for dynamic MoE tables)** usually beats `O_DIRECT` once warmed, whereas `O_DIRECT` helps only in constrained-RAM scenarios:\n\
1. **Why `mmap` wins when RAM > working set:** Uploading resident dense/trunk layers from `mmap` fills the page cache sequentially at NVMe speed, and keeping host-routed MoE expert slabs inside page cache means steady-state turns hit DRAM directly with zero `read()` syscalls or kernel-to-user buffer copies. By contrast, unbuffered `O_DIRECT` bypasses the page cache—if a layer is not copied into an explicit heap buffer, every forward pass would re-hit storage.\n\
2. **When explicit buffer reads (`File::read_exact_at` / `O_DIRECT`) matter:** When the file approaches or exceeds `MemAvailable` (for example, running a 106 GiB BF16 container or 61 GiB MoE file inside 64 GiB RAM alongside build tools), dirty/anon-heavy workloads under `mmap` trigger aggressive page-cache thrashing or kswapd stalls; streaming quantized shards through a fixed aligned staging buffer keeps RSS strictly deterministic and portable across platforms without mmap.",
    ),
    (
        "Finally, when writing correctness gates and `--profile` instrumentation tests in the runtime, why do numeric tolerance bounds need an explicit wrong-input discrimination check beside the residual check?",
        "Because a bare `residual < tol` assertion passes silently if a kernel or test helper has a no-op bug—such as writing zeros into both outputs, forgetting to update position `pos`, or reading stale cache slots that happen to match near initialization.\n\
Recording `without_rewind` (or `wrong_input_error`) beside `residual` proves two opposite invariants simultaneously: (a) the restored/optimized path stays within floating-point tolerance (`1e-5` F32 / `1e-3` F16-or-Q8) of an independent fresh reference pass, and (b) altering the input or omitting the rewind produces a large error (`> 1e-2`–`6e-1`), verifying the test actually discriminates live computation on every executed layer and kernel.",
    ),
];
