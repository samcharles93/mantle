# AGENTS.md

This file is guidance, not law. If a rule gets in the way or conflicts with a request, surface the conflict and propose an alternative. Only the merge gate (`just check`) and MCF format invariants are non-negotiable.

## Scope & Execution Philosophy

- **Execution substrate only:** Mantle is a container-first ML execution system centred on `mcf`. Do not add training, fine-tuning, orchestration, deployment, or conversion features unless explicitly asked.
- **Runtime controls behaviour:** Nothing is inferred from container contents. Keep format and runtime separate so execution strategies can evolve without breaking MCF.
- **Challenge hardware assumptions:** Models or KV caches exceeding VRAM are not reasons to refuse a run. Split weights, hot/cold paths, and KV state across VRAM, pinned host RAM, and storage. Page, tier, compress, prefetch, or recompute, and measure actual bottlenecks rather than assuming offload is too slow.
- **CLI & naming:** Prefer simple subcommand verbs (`run` over `infer`). Keep `mcf` as the format name and extension.

## MCF Format & I/O Invariants

- **Layout & offsets:** Random-access container with deterministic layout, 8-byte default alignment, and absolute file offsets (unless a section spec defines section-relative offsets). Store raw or quantised tensors.
- **Compatibility & parsing:** Bounds-checked, overflow-safe, and deterministic. Readers must tolerate unknown or absent optional versioned sections. Do not invent undocumented sections/flags or introduce silent breaking changes; update `model-container-file.md` alongside any explicit, versioned format change.
- **On-disk encoding:** Use explicit little-endian byte reads/writes. Never use `repr(Rust)` or `repr(C)` structs as an on-disk ABI.
- **Portability:** Never assume `mmap` exists; always provide a random-access reader path (`Read + Seek`, `FileExt::read_at`, or `ReadAt`) with `mmap` as optional acceleration. Keep Direct I/O optional, explicit, and alignment-aware. Gate OS-specific code behind `#[cfg(...)]`.

## Architecture & Code Rules

- **Crate boundaries:** Keep shared crates generic; isolate model-specific logic in that model's module. Extend the shared spec, config, loader, and `Layer` rather than forking them. Derive shapes, head counts, layer types, and epsilons from loaded config/containers; never restate them.
- **Determinism:** Never let hash-map iteration order affect output; sort where relevant.
- **Dependencies:** Prefer `std`. Add external crates when appropriate with a one-sentence justification in the commit or PR.
- **`unsafe` & SIMD:** Localise `unsafe`, validate bounds before building views, and keep lifetimes explicit (especially `mmap` slices). **x86 AVX-VNNI must use `{vex}` inline `asm!`, never EVEX intrinsics** (`_mm256_dpbusd_epi32` / `_mm256_dpwssd_epi32` emit `0x62` and `SIGILL` on Alder Lake; enforced by `quant::tests::vnni_256_instructions_use_vex_encoding`).
- **Comments & docs:** Explain *why* the code is written that way, never project status or migration history. Never cite `*-PLAN.md`; cite ADRs in `DECISIONS.md` where constraining. WIP architecture lives in `oracle/inkling/README.md` and `DECISIONS.md`.

## Testing & Benchmarking

- **Production paths only:** Core kernels require tests; hot kernels need low-allocation benchmarks. Exercise real production paths; no test-only `pub` entry points or reference copies.
- **Signal & coverage:** Prefer full-output checks over piecemeal field checks. Print wrong-input/wrong-form error beside numerical residuals. Add crafted unit tests for active branches left flat by checkpoints (e.g., identity scales, unclipped activations).
- **Environment isolation:** `just` loads `.env`; scrub `MANTLE_*` env vars inside tests (see `app/tests/config_cmd.rs`).
- **Kernel perf diffs:** For decode or prefill kernel changes, run `mantle trace` or `mantle bench` at the parent commit and yours, and diff with `scripts/compare_cuda_traces.sh`.
- **CUDA decode-attention prologues:** keep device-derived position and
  `sparse-QSA` selection-length calculations in sync between
  [`attention_decode_partial_kernel`](cuda/kernels/softmax.cu) and
  [`attention_decode_split_kernel`](cuda/kernels/attn_decode_split.cuh). Both
  graph-replay prologues derive selection length as
  `sel_len_base + (raw_pos + 1) % sel_mod` from the device position. Update both
  when either changes. [`selected_pos_graph_mode_tracks_device_position`](cuda/src/attn.rs#L4550)
  covers `head_dim` 16 with F16 on the partial path, and `head_dim` 64 with F16
  and Q8 on the split path.
- **Turn-end stop tokens:** a chat-template marker that closes both a reasoning
  block and the final content must not become a stop token.
  [`stop_tokens_for_rejects_a_reasoning_boundary_marker`](app/src/stops.rs#L196)
  is the regression test for that case.

## Verification & Merge Gate

Always build and gate in `/work/worktrees/<name>` (`git worktree add /work/worktrees/<name> <commit>`). Nested checkouts like `.claude/worktrees/*` pick up the outer `Cargo.toml` and break `cuda/` builds.

| Command | Covers | Needs |
| :--- | :--- | :--- |
| `just check` | **The merge gate:** `rustfmt` (workspace + `cuda`), workspace `clippy -D warnings`, layering, dupes, default tests | nothing |
| `just wt-check [crate…]` | `fmt`, `clippy`, and tests only for crates changed since `main` | nothing |
| `just check-cuda` | Device tier: `cuda/` tests and `clippy` | GPU |
| `just test-full` | Model-corpus tier (`mantle-engine --features full-parity`) | `/work/models` |

- **Gates before claims:** Never report a pass you did not run and wait to finish. Run full `just check` once when workspace code changes (single-crate `wt-check` misses callers). Skip full workspace re-runs on identical fast-forward trees or isolated non-workspace edits (`cuda/`, `docs/`, `AGENTS.md`); run only matching checks (e.g., `just check-cuda`, `cargo fmt --manifest-path cuda/Cargo.toml --check`, `just check-dupes`).
- **Structural scripts (part of `just check`):**
  - `scripts/check_layering.py`: enforces the crate DAG (`mcf`/`audio`/`model`/`testkit` leaves -> `kernels`/`tokenizer`/`ops` -> `decoding` -> `engine` -> `app` and non-workspace `cuda`; blocks `mantle-gemm`/`mantle-attn` resurrection).
  - `scripts/dupcheck.py`: token-normalised Rust/CUDA/Vulkan duplicate body check; record intentional copies with a reason in `scripts/dupcheck-allow.txt`.
- **CUDA host check:** If `nvcc` is available and a change touches `cuda/`, `#[cfg(feature = "cuda")]` code in `app/`, or public APIs in `engine`/`kernels`/`mcf` consumed by `mantle-cuda` (skip for docs, CI, tooling, and non-CUDA `app/` edits), run with `PATH=/usr/local/cuda-13.2/bin:$PATH` and `LIBRARY_PATH=/usr/local/cuda-13.2/lib64`:
  - `cargo clippy --all-targets --features full-parity --manifest-path cuda/Cargo.toml -- -D warnings`
  - `cargo clippy --all-targets --features cuda -p mantle-app -- -D warnings`
