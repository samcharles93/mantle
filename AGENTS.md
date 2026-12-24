# AGENTS.md

This file is guidance, not law. If a rule is getting in the way more than it's
helping, say so and propose a change. The one thing that is non-negotiable on
merge is the gate below.

## What Mantle is

- a machine learning execution system
- a container-first execution environment centred on `mcf`
- explicitly controlled by the runtime and caller, not implied by container
  contents

## Rethinking what fits

Don't import textbook assumptions about what hardware a model or context window
needs. A model larger than VRAM, or a long context window on a small card, isn't
a reason to give up or refuse the run.

- Treat "the whole model and KV cache must sit in VRAM" as a default to
  challenge, not a law. Split weights, hot vs cold paths, and KV state across
  VRAM, pinned host RAM, and storage; measure what actually bottlenecks instead
  of assuming host offload or streaming is too slow.
- Question static allocations and uniform precision. Page, tier, compress,
  prefetch, or recompute when that unlocks larger models or full context windows
  at usable speed.
- Experiment freely with new placement and execution strategies. Keep format and
  runtime separate so the runtime can try new ideas without breaking MCF or
  making behaviour implicit.

## What MCF is

- a random-access container for machine learning model data
- explicit in structure and layout, with absolute offsets and deterministic
  design
- efficient with memory and storage
- able to store tensor data in raw or quantised form
- forward-compatible via versioned, optional sections (readers tolerate unknown
  sections and tolerate absence of optional ones)

## Format invariants

These are the ones that bite you in six months if you get them wrong:

- References inside the container are absolute file offsets unless a section
  explicitly defines section-relative offsets.
- No runtime behaviour may be inferred from container contents. The runtime
  decides behaviour, always.
- Preserve alignment rules (default 8-byte alignment) unless the spec/version
  explicitly changes them.
- Parsing must be bounds-checked, overflow-safe, deterministic, and tolerant of
  unknown optional sections.

## Portability and I/O

- Never assume mmap exists. Readers must support a correct random-access path
  (`Read + Seek`, `FileExt::read_at`, or a `ReadAt`-style trait) with mmap as an
  optional acceleration.
- Treat direct I/O as optional and platform-specific. If implemented, it must be
  explicit and handle alignment constraints correctly.
- OS-specific implementations belong behind `#[cfg(...)]`.

## On-disk encoding

- Don't rely on Rust struct layout as an on-disk ABI: `repr(Rust)` is
  unspecified and `repr(C)` carries padding. Prefer explicit byte-level
  encoding/decoding (manual little-endian reads/writes) for on-disk headers and
  records, unless the format explicitly mandates a layout.
- `unsafe` is allowed when it materially improves correctness or performance.
  When you reach for it: keep it localised, validate bounds before constructing
  unsafe views, and be explicit about lifetimes (especially mmap-backed
  slices/strings).

## Dependencies

Prefer the standard library. Add a dependency when it's the right tool for the
job — one sentence in the commit (or PR description) saying why is enough. Don't
agonize over it; the cost of a small dependency is a code-review note, not a
design review.

## Architecture and package layout

- Put reusable, architecture-agnostic code in central/shared crates. Avoid
  duplicating utilities across model implementations.
- Keep model-architecture-specific code clearly separated from generic
  runtime/container code.
- Determinism matters: don't let hash-map iteration order affect output. Sort
  where relevant.

## Kernels, tests, benchmarks

- Core library kernels must have tests.
- Performance-critical kernels should have benchmarks.
- Prefer correctness tests that validate full outputs over piecemeal field
  checks.
- Benchmarks should measure realistic hot paths and avoid unnecessary
  allocations in the benchmark harness.
- **x86 AVX-VNNI must use VEX encoding (`{vex}` inline `asm!`), never EVEX intrinsics.**
  Rust's `_mm256_dpbusd_epi32` / `_mm256_dpwssd_epi32` lower to EVEX (`0x62`),
  which raises `SIGILL` on CPUs with AVX-VNNI and no AVX-512 (Alder Lake). Keep
  all 128/256-bit `vpdpbusd` / `vpdpwssd` behind the `{vex}` `asm!` wrappers
  (verified automatically by `quant::tests::vnni_256_instructions_use_vex_encoding`).

## Scope

- Stick to the execution substrate. Don't add training, fine-tuning,
  orchestration, deployment, or conversion features unless explicitly asked.
- Don't invent new sections, flags, fields, or semantics not present in the
  repo's spec/code.
- Don't silently introduce breaking on-disk changes. Any format change must be
  explicit, versioned, and justified.

If a request conflicts with this file, surface the conflict and propose an
alternative. This file can be wrong.

## The gate

One command, and it is what "done" means on merge:

| command                  | covers                                                                                                                                                   | needs          |
| ------------------------ | -------------------------------------------------------------------------------------------------------------------------------------------------------- | -------------- |
| `just check`             | rustfmt (workspace + cuda crate), clippy `-D warnings` on the workspace, the crate-layering check, the duplicate check, the TODO check, and the default test tier | nothing        |
| `just check-cuda`        | the device tier: `cuda/` tests and clippy                                                                                                                | a GPU          |
| `just test-full`         | the model-corpus tier (`mantle-engine` `--features full-parity`)                                                                                         | `/work/models` |
| `just wt-check [crate…]` | fmt, clippy and tests for only the crates changed since `main`                                                                                           | nothing        |

`just check` is the gate; the rest are tiers it deliberately does not cover.

Never report a gate result you did not produce. Run the full `just check` once
when workspace code changes (in the worktree before a fast-forward merge, or on
`main` after a non-fast-forward merge that changes the tree), because a single
crate's `wt-check` does not cover crates that call it. Do not re-run the full
workspace test suite on an identical fast-forward tree or after a follow-up
touching only isolated/non-workspace paths (`cuda/`, `docs/`, `AGENTS.md`):
re-run only the checks covering what changed (for example `just check-cuda`,
`cargo fmt --manifest-path cuda/Cargo.toml --check`, `just check-dupes`, and
`just check-todos` for a `cuda/`-only change).

Build and gate in `/work/worktrees/<name>`. In a checkout nested inside the main
repo (such as `.claude/worktrees/*`), cargo's workspace search finds the outer
`Cargo.toml` and refuses to build the `cuda/` crate.

Three checks in it are structural, not stylistic:

- **`scripts/check_layering.py`** reads `cargo metadata` and holds the crate
  dependency direction to its `ALLOWED` table:
  `mcf` / `mantle-audio` / `mantle-model` / `mantle-testkit` (leaves),
  `mantle-kernels` -> `mcf`, `mantle-tokenizer` -> `mcf`, `mantle-ops` -> `mantle-model`,
  `mantle-decoding` -> `mantle-ops`, `mantle-engine` -> all seven library crates,
  `mantle-app` -> `engine`, `kernels`, `decoding`, `mcf`, `tokenizer` (+ `cuda` behind `--features cuda`),
  and `mantle-cuda` (excluded from workspace) -> `engine`, `kernels`, `mcf`.
  A new edge, a crate leaving the workspace, or `mantle-gemm`/`mantle-attn` reappearing fails it.
- **`scripts/dupcheck.py`** finds duplicated function bodies across the Rust and
  CUDA sources, token-normalised, so a renamed copy still matches.
  `cargo clippy` cannot do this and works one crate at a time. Deliberate copies
  go in `scripts/dupcheck-allow.txt` with a reason.
- **`scripts/check_todos.py`** rejects TODO/FIXME/HACK markers in source,
  because tracked work belongs in the issue tracker. `shortcut:` comments are
  exempt: they record a limit and its exit condition, which is the opposite of a
  placeholder.

Tests must not depend on the ambient environment: `just` loads `.env`, so a test
that reads `MANTLE_*` variables passes or fails depending on the caller's shell.
Scrub them in the test (see `app/tests/config_cmd.rs`).

If you change anything about MCF structure, section semantics, alignment, or
compatibility rules, update `model-container-file.md` (and any relevant docs) in
the same change.

If you change kernel code on a decode or prefill path, run `mantle trace` (or
`mantle bench`) on a model that reaches it, at the parent commit and at yours,
and report both. `scripts/compare_cuda_traces.sh` diffs two runs.

## Engineering rules

- **Gates before claims.** Run the suites, then report the numbers. Never report
  "clippy clean" or "tests pass" before the command has finished.
- **Measure at the commit, in a worktree.** `git worktree add
  /work/worktrees/<name> <commit>`.
- **A gate must show its own discrimination.** Print wrong-input or wrong-form
  error beside the residual when gating numerical outputs.
- **State what a fixture cannot see.** Cover active branches that a checkpoint
  leaves flat (identity scales, unclipped activations) with crafted unit tests.
- **Derive, do not restate.** Shapes, layer types, head counts, extents and
  epsilons come from the loaded config or container.
- **Generic crates get only generic code.** Parameterise explicitly or keep
  model-specific logic in that model's module.
- **A gate exercises the production path.** Don't add test-only `pub` entry points
  or reference copies beside production code.
- **Extend the shared spec, config, loader and `Layer`; do not fork them.**
- **CUDA compile check on shared changes.** Whenever `nvcc` is available on the
  host, commits touching shared code (`loader.rs`, `runtime.rs`, `model/`, `app/`)
  also run `cargo clippy --all-targets --features full-parity --manifest-path cuda/Cargo.toml -- -D warnings`
  and `cargo clippy --all-targets --features cuda -p mantle-app -- -D warnings`
  (with `PATH=/usr/local/cuda-13.2/bin:$PATH` and `LIBRARY_PATH=/usr/local/cuda-13.2/lib64`).
- **Code says why, never where the work stands.** Comments, errors, logs and test
  names explain why the code is the way it is. They never cite plan documents
  (`*-PLAN.md`), migration history or what comes next; cite an ADR in
  `DECISIONS.md` only where it constrains the code.

Architecture work in progress has its own ground truth in
`oracle/inkling/README.md` and `DECISIONS.md`.

## CLI naming

- Prefer simple verbs for subcommands. `run` is preferred over `infer`.
- Treat MCF as the format name. Don't rename the file extension casually.

## Merging

A PR must pass `just check` on the merged tree and must not violate the format
invariants above. Everything else is judgement — review the diff, not a
checklist.
