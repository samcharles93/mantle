# Agentic workload optimisations: experiments, measurements and limits

Written 2026-12-17 on helix (i5-12500H, 64 GiB RAM, no usable CUDA device: NVML reports a driver/library mismatch). Covers commits `14bc66a` through `4827d0c` on `main`. Everything here is measured on CPU unless stated; CUDA changes are compile-checked only and their device tests skip without a GPU.

## Novelty and prior art

No external search was used to design these changes, and no upstream source was copied. The mechanisms are adaptations of known inference-engine patterns rather than new research results:

- Prompt-lookup and n-gram drafting (propose tokens copied from earlier text, verify with the target model) is a known zero-weight speculative decoding family. The workspace index and the adaptive draft length reuse the existing `LookupDrafter` behaviour.
- KV prefix caching, sharing prefill work across requests that start with the same tokens, is standard in serving stacks. This implementation keeps one token-keyed entry, seeds it into the existing dense `SequenceState` through `AttnCache::gather`, and refuses models whose state cannot be cut at an arbitrary prefix.
- Bounded parallel tool execution and duplicate-call suppression are ordinary agent-runtime optimisations.
- Workdir confinement is a security fix, not an experiment.

The repo-specific parts worth keeping an eye on are the late-joiner capture (`observe_live` captures the live solo model after `prefill_logits`, so a request that joins mid-generation still reuses the prefix) and the attention-only gate that makes prefix copying safe without recurrent or ring snapshots. The workspace token index is also a small adaptation of the existing drafter to a bounded external document table.

## Summary

| Work | Commits | Mechanism | Main evidence | Open limit |
| --- | --- | --- | --- | --- |
| Shared prefix KV cache | `73f65d4`, `4ccf0f5` | One bounded token-prefix KV entry copied into CPU batch sequences | 4-way concurrent TTFT median 12.27s -> 6.73s, cached tokens 0-1 -> 511, identical outputs | CPU only, attention-only models without sliding windows, single entry |
| Workspace token-index drafting | `d819e87`, `a6a62c7`, `5e5355a`, `4827d0c` | Bounded 2..4-gram index of tokenized workspace files consulted when context has no match | gemma-3-270m-it.k4 48 greedy tokens: 16.53 -> 36.52 tok/s, acceptance 12.5% -> 75.6%, identical outputs | Controlled target-text workspace, no real-repo hit-rate study, 512k token cap |
| Parallel read-only tool calls | `9609270`, `4ccf0f5` | Bounded `std::thread::scope` pool per non-confirm tool round, ordered results | Synthetic 4-call round overlaps and preserves order; bounded-pool and cancellation tests | No wall-clock measurement on real repository greps |
| Duplicate round-call suppression | `49225c5` | Identical name+arguments calls in one round execute once and reuse the result | Unit test counts one execution for duplicate pair, outputs ordered | Exact raw argument equality only; confirm path unchanged |
| CUDA device sequence transfer | `14bc66a` | Solitary CUDA requests stay on the session path; joining request moves state with `DeviceSequenceState::take_from` and graph invalidation | Compiles; device test added but skipped here | Never run on a GPU; MTP models refused |
| Workdir confinement | `ef3fe16`, `4827d0c` | Canonicalise workdir and targets; reject escapes, symlinks and missing outside paths | 11 tool tests including symlinked workdir, escape-and-return and missing outside paths | Canonicalise-then-open TOCTOU race; `rg --no-follow` depends on rg support |
| Agentic benchmark preset | `91e0f5c` | `--preset agent-2k` tool-call conversation with schemas, results and round-trip check | Qwen3-0.6B.k4: 3102 tokens (3051 history + 51 turn), chat-2k 3463; benchmark tests pass | Cold run only; round-trip count is test-only, not a scored metric |

## Shared prefix KV cache (CPU batching)

### Problem

Concurrent batch requests allocated a fresh `SequenceState` and prefilled the full prompt each time, so N agents sharing a system prompt and tool schema paid its prefill N times and reported `cached_tokens == 0`. The single CPU session path reused a prefix through `Generator` rewind, and the CUDA solo path had its own reuse after `14bc66a`, but concurrent batch sequences did not.

### Design

`PrefixCache` in `engine/src/batch_decode.rs` holds one recent token prefix and its per-layer KV caches, bounded by `--prefix-cache-tokens` (default 1024, 0 disables). `seed()` matches exact token ids from position 0, caps reuse at `prompt_len - 1` so the last prompt token still produces logits, and copies rows with `AttnCache::gather`. `observe()` captures after a batch prefill; `observe_live()` captures from the live model after a solo prefill so a joining request can seed from the prefix. The cache keeps its entry until a request misses or presents a longer prefix. Accounting uses the existing `prefilled` count, so `cached_tokens` and `prompt_tps` reflect skipped work without new fields.

Only attention-only models with no sliding window are cached (`!Model::needs_checkpoint()` and `attn_window == 0`). Recurrent layers, QSA indexers and ring caches need state at an exact prefix length; those models stay on full prefill and the serve worker makes the decision per request without allocating checkpoints.

### Measurement

Qwen3-0.6B.k4.mcf on CPU serve with `--backend cpu --cache-type f32 --max-context 1024 --prefix-cache-tokens 1024`, 4 concurrent `/v1/chat/completions` requests sharing a 522-token system prompt, `max_tokens 8`, `temperature 0`, `seed 42`, server restarted per round, warmup request before timing. Two alternating rounds each, base binary built at `14bc66a`, patched binary at `73f65d4`:

| Metric | Base | Prefix cache |
| --- | ---: | ---: |
| TTFT median | 12.267s (min 10.842, max 13.691) | 6.732s (min 4.632, max 8.825) |
| 4-request wall median | 13.265s | 8.743s |
| Input tokens | 522 | 522 |
| cached_tokens | 0-1 | 511 per follower (1 on the cold request) |
| Outputs | identical greedy text and token counts | identical |

`cached_tokens == 511` is the cap at `prompt_len - 1`; every follower after the cold request copies the shared prefix and prefills one token. The save is the prefill term, so the relative win grows with system prompt and tool schema length.

### Tests and limits

`engine/tests/prefix_cache.rs` covers seeded suffix parity against a fresh full prefill for f32 and f16 KV, live capture, cache replacement on a miss, short and mismatched prefixes, disabled cache, refusal for recurrent, indexed and sliding-window models, and a control without the prefix that must disagree. `app/src/serve/slots.rs` tests concurrent first-wave reuse and late-join reuse with a cold-baseline text comparison, with CPU batch env vars scrubbed. Remaining limits:

- CPU batch path only. CUDA batch sequences still prefill from zero; device KV copies and graph invalidation would be needed.
- One entry, no multi-tenant LRU. Alternating tenants thrash the single slot.
- Recurrent, QSA and wrapped-ring models get no sharing until a snapshot at an exact prefix position exists.
- Extra resident memory equals up to `--prefix-cache-tokens` rows per layer of one prompt, allocated lazily in pages.

## Workspace token-index lookup drafting

### Problem

`LookupDrafter` only proposed tokens by matching the current prompt context. Agentic coding loops often emit text that exists in the workspace but not in the prompt: imports, identifiers, boilerplate and previous edits. Those runs got no zero-weight drafts until the text had already appeared in context.

### Design

`LookupIndex` in `engine/src/lookup.rs` holds a bounded set of tokenized documents (default 512 * 1024 tokens) and a deterministic map of 2, 3 and 4-gram keys to (document, position after the n-gram), with later documents overwriting earlier ones and proposals bounded by document ends. `LookupDrafter` still tries the prompt context first and falls back to the index only when the context proposes nothing; adaptive length and floor behaviour are unchanged. `Generator::set_lookup_index` attaches the index to an existing drafter.

`app/src/lookup_index.rs` builds the index at model load: canonical root, sorted walk, skip `.git`, `target` and `node_modules`, refuse symlinks resolving outside the root, skip files over 1 MiB or containing NUL in the first 8 KiB, skip non-UTF8, tokenize with `encode_raw`, stop when full. `--lookup-index <DIR>` requires `--lookup N`; `mantle serve` accepts the same pair and validates the directory before binding.

### Measurement

gemma-3-270m-it.k4.mcf on CPU, `mantle run` greedy (`--temp 0 --seed 42 -n 48 --lookup 4`), prompt asking for a Python `add_numbers` function, with a workspace directory whose single file holds the baseline generated text. This is a controlled upper-bound scenario: the index contains the continuation the model actually emits. Three alternating rounds each between prompt lookup only and lookup plus index:

| Metric | Prompt lookup only | With `--lookup-index` |
| --- | ---: | ---: |
| generate_tps median | 16.531 | 36.524 |
| generate_seconds median | 2.904 | 1.314 |
| total_seconds median | 3.198 | 1.558 |
| spec rounds | 3 | 13 |
| drafted tokens | 8 | 45 |
| accepted tokens | 1 | 34 |
| acceptance rate | 0.125 | 0.756 |
| mean tokens per round | 1.333 | 3.615 |
| output hash vs baseline | match | match |

### Tests and limits

Unit tests in `engine/src/lookup.rs` cover context precedence over the index, document boundaries, later-doc overwrite, corpus cap and adaptation on index hits and misses. `engine/src/generate.rs` has a scripted-model gate where the same text is produced with accepted drafts only when the index is attached. `app/src/lookup_index.rs` tests sorted nested walking, skipped directories and binary files, full-index stop and missing/non-directory errors.

The measurement overstates a normal repository workload because the target file was written from the model's own baseline output. Real hit rates depend on how much of the next tokens already exist in indexed files. Other limits:

- 512k token cap and 1 MiB per-file cap; large repos are partially indexed in walk order and stop when full.
- Index build happens after model preparation in `load_model`; a typo in the run path still surfaces late, while serve validates the directory before binding.
- No weighting by file recency, path relevance or git diff; no index persistence across processes.
- Proposals can only be as long as the indexed document continuation and the drafter's adapted `len`; the n-gram match is 2 to 4 tokens.
- Serving with lookup enabled sets batch capacity to 0, so requests serialise while lookup is on.

## Parallel and duplicate read-only tool calls

### Problem and change

`mantle run --agent` executed tool calls emitted in one assistant message one after another even though `read`, `grep`, `find` and `ls` are read-only and independent. Non-confirm rounds now run through a bounded `std::thread::scope` pool (workers clamped to 1..4 and at most the call count), keep results in call order, and preserve the cancelled-mid-round rollback. Confirm mode stays sequential and prompts per call. Identical name and arguments calls within one round now execute once and clone the first result.

### Evidence and limits

There is no wall-clock measurement on real repository searches. Tests gate the scheduling behaviour: a four-call round with descending 400/300/200/100 ms durations finishes out of call order while results stay in call order; a six-call round over two workers never exceeds the worker bound and finishes faster than the serial sum; a duplicate pair executes once with ordered outputs; cancel and confirm tests are unchanged. Limits:

- Dedupe uses exact raw name and arguments equality, so `@src/main.rs` and `src/main.rs`, or `2` and `"2"`, still run twice.
- Confirm mode does not dedupe, because the user may decline one copy and accept another.
- Cancellation stops new dispatches but waits for in-flight read-only calls to finish; the round is then rolled back.
- Tool progress lines print calls for the round before execution and results in order after it, so a cancel between those points can show calls that were rolled back.

## CUDA device sequence transfer

Solitary CUDA serve requests previously created a fresh `DeviceSequenceState` on every request, so they re-prefilled the prompt and ran single-token decode with CUDA graphs disabled. Solitary requests now use the session path on every backend; when a second request joins, `DeviceSequenceState::take_from` swaps KV and recurrent buffers into the sequence and drops decode, segment and DeltaNet graphs captured against the old addresses (FFN graphs only reference weights and scratch and stay valid). `cuda/tests/sequence_transfer_device.rs` checks attention, short-conv and DeltaNet transfers against a single-sequence run with a control that drops the prompt prefix.

Open limit: this environment has no usable CUDA device, so the device test only compiles and skips at runtime. The CUDA batch path also still has no shared prefix cache, and models with an MTP drafter are refused by `take_from`.

## Workdir confinement

`--workdir` previously did not confine built-in tools: absolute paths, `~` paths and symlinks could leave the root. `exec.rs` now canonicalises the workdir and each target, rejects anything whose canonical path is outside, rejects missing outside paths by checking the nearest existing ancestor, passes `--no-follow` to `rg` and confines the pure-Rust grep fallback. Tool schemas and guidance now say paths outside the root are rejected. Tests cover absolute, `~/`-style, `..`, symlink, missing-path, symlinked-workdir and escape-and-return cases.

Limits: canonicalise-then-open has a TOCTOU window if a symlink is replaced concurrently; the tools remain read-only, so the blast radius is disclosure only; `rg --no-follow` assumes a ripgrep version that supports the flag (confirmed against 16.0.0 here).

## Agentic benchmark preset

`mantle benchmark --preset agent-2k` builds a read-only tool-call conversation: system prompt with tool guidance, user task, four assistant turns with six tool calls across grep, find, read and ls, matching tool results and a final user turn. Preset tool schemas are threaded into both benchmark renders, leaving chat presets unchanged. A test-only helper counts how many declared tool calls survive template rendering and `parse_tool_calls` round-trip, with a deliberately changed call as the negative control.

Measured on Qwen3-0.6B.k4.mcf: `agent-2k` is 3102 tokens (3051 history + 51 final turn) against 3463 total for `chat-2k` (3376 history + 87 turn). Only the cold conversation profile was run. The round-trip count is a test assertion, not yet a benchmark metric emitted in results.

## Open questions

- Does shared prefix caching help real CUDA serving, and what is the device copy cost at 1k to 4k tokens? Needs a GPU host and a device-level prefix seed.
- Can hybrid recurrent, QSA and ring models share prefixes by snapshotting `CpuCheckpoint` and `qsa_blocks` at a chosen prefix length, and does the save exceed snapshot cost on long prompts?
- What is the realistic acceptance rate of workspace lookup drafting on repository edits rather than the controlled target-text workspace? Useful signals: indexed file recency, path relevance to the prompt and git diff contents.
- Does a multi-entry prefix cache earn its memory for multi-tenant serve traffic, or is single-entry replacement enough?
- Can agent tool rounds overlap real repository searches with measurable wall-clock savings, and how much duplicate-call suppression reduces token and latency waste in practice?
- Should the agentic preset emit tool-call validity and round-trip counts as scored metrics alongside tokens per second?

## Reproduction artifacts

Scratch benchmarks, binaries and JSON payloads from the runs live outside the repo under `/work/agent-scratch/prefix-cache/` (prefix cache harness `bench.py`, `bench.json`, email payloads) and `/work/agent-scratch/lookup-index/` (`stats_base.json`, `stats_index.json`, generated outputs). Treat those paths as local evidence, not permanent fixtures.
