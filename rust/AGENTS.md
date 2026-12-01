# Rust workspace working contract

Applies to everything under `rust/`. The repo-root `AGENTS.md` still applies.

Architecture work in progress has its own ground truth. Read these before
writing code in their area, and treat them as authority over anything remembered
from an earlier session:

- `rust/INKLING-PLAN.md`: workstreams, the trap list, "How a forward unit is
  gated and reported", and the forward progress list.
- `rust/oracle/inkling/README.md`: what each oracle capture contains and how to
  reconstruct a gate's input.
- `rust/HANDOFF.md`: open residuals from finished work.
- `rust/DECISIONS.md`: accepted ADRs.

## Rules earned from review

1. **Gates before claims.** Run the suites, then report the numbers. Never write
   "clippy clean" or "tests pass" before the command has finished.
2. **Measure at the commit, in a worktree.** `git worktree add
   /work/worktrees/<name> <commit>`. More than one agent commits here and the
   counts move under you, so a number from the shared tree is unattributable.
3. **A gate must show its own discrimination.** Print the wrong-input or
   wrong-form error beside the residual: `max|diff| 1.2e-7, raw input 4.9e-4`.
   A tolerance without a demonstrated separation proves nothing.
4. **State what a fixture cannot see.** No-op branches pass whatever you write.
   In the Inkling tiny checkpoint every norm weight and clip scale is all ones,
   no vector reaches a clip threshold, and the log scale is the identity for
   short prompts. Say which branch a fixture leaves untested, and cover the
   active branch with a crafted unit test.
5. **Derive, do not restate.** Shapes, layer types, head counts, extents and
   epsilons come from the loaded config or the container. A literal that
   happens to be right today is a bug waiting for a checkpoint with a different
   value.
6. **Anything that must survive a session goes in the repo in the same commit.**
   New trap, new caveat, new "this fixture cannot see X": add it to the plan or
   the oracle README. Guidance left in chat is treated as lost.
7. **No speculative API and no near-duplicates.** A helper nothing calls gets
   deleted, not kept for later. Test-side helpers go in `mantle_testkit` or
   `engine/tests/common`; a second copy of a function that already exists in
   the crate needs a reason.
8. **Do not break the other architectures, and do it cheaply.**
   - Every commit that touches shared code (`loader.rs`, `runtime.rs`,
     `forward.rs`, `prefill.rs`, the `model` crate, `ops`, or the app) runs
     `cargo clippy --all-targets --features full-parity -p mantle-engine -p mantle-app -- -D warnings`.
     It takes seconds and is the only cheap gate that compiles the `full-parity`
     test files, which the default tier builds to nothing.
   - `rust/Cargo.toml` sets `exclude = ["cuda"]`, so workspace `cargo test`,
     `cargo clippy --all-targets --features full-parity`, and the Go-parity tier
     never compile `rust/cuda` or `mantle-app --features cuda`. Whenever `nvcc`
     is available on the host, every commit that touches shared code
     (`loader.rs`, `runtime.rs`, the `model` crate, or `app`) also runs the
     CUDA compile/lint gate from `rust/` with the local toolkit on `PATH` and
     `LIBRARY_PATH` (e.g. `PATH=/usr/local/cuda-13.2/bin:$PATH` and
     `LIBRARY_PATH=/usr/local/cuda-13.2/lib64`; see `HANDOFF.md` and `justfile`
     for `lint`, `build-cuda`, `test-cuda`, and `test-cuda-full`). If `nvcc` is
     absent on the host, state explicitly in the report that the CUDA compile
     gate did not run; never assume a green workspace tier covers CUDA.
     - `cargo clippy --all-targets --features full-parity --manifest-path cuda/Cargo.toml -- -D warnings`
     - `cargo clippy --all-targets --features cuda -p mantle-app -- -D warnings`
   - The Go-parity tier runs **once per finished unit**, at its last commit, not
     per commit and never as a before/after pair: it compares against fixed Go
     fixtures, so one green run at the head decides. If it fails, bisect then.
     Two finished units merged back to back may share one run at the later head.
     A unit is never merged into `main` with its tier deferred to work still in
     progress: `main` gets a green tier before anything new lands on it, and is
     pushed once that tier is green.
     Command: `MANTLE_STRICT_FIXTURES=1 cargo test --release -p mantle-engine -p mantle-app --features full-parity`.
     Always `--release` (debug is more than ten times slower).
   - One parity tier on the machine at a time. Check `ps` first; if another
     agent's tier is running, wait for it or reuse its result at the same commit.
     Stop any earlier run in that worktree before launching, and give each run its
     own log file: appending a second run to the same log makes two green results
     indistinguishable from one and the pass count a sum that belongs to neither.
   - In a fresh worktree the fixture directories are missing (gitignored) and the
     Go comparisons self-skip, so symlink them first:
     `ln -s /work/apps/mantle/rust/engine/fixtures <worktree>/rust/engine/fixtures`,
     and when running CUDA tests (`just test-cuda` / `just test-cuda-full`),
     `ln -s /work/apps/mantle/rust/cuda/fixtures <worktree>/rust/cuda/fixtures`.
     `MANTLE_STRICT_FIXTURES=1` turns a missing fixture into a failure.
9. **Stop and ask on structural decisions.** A change that rewrites public
   structure (a new model type, a new container section, a new dependency) gets
   raised before it is built, not after.
10. **A review is not a stop signal.** Reviews arrive asynchronously. Unless a
    review names a blocking defect, close its items (docs in a `docs:` commit,
    code in the next unit) and continue with the next unit in the plan. Idling
    for a review costs a round trip and produces nothing.
11. **Generic crates get only generic code.** If a function hard-codes one
    checkpoint's layout, activation or constant, it is model-specific whatever its
    doc comment says. Parameterise it explicitly or keep it in that model's code.
    Mechanism names are generic; model names are not.
12. **A gate exercises the production path.** A reference copy kept beside the real
    code is not a gate, and a `pub` entry point that exists only for a test is not a
    production path. If the gate cannot reach the real code, change the code's own
    tests rather than widening its surface.
13. **Extend the shared spec, config, loader and `Layer`; do not fork them.** A
    parallel stack built beside the shared one gets rejected, and the cost is paid
    again by the next architecture. When something cannot be expressed, say what is
    missing and propose the extension.
14. **Report in this shape**: commit hash per unit; the three gate numbers;
    a per-mechanism table of `max|diff|`, tolerance and wrong-input error; the
    assumptions you corrected, including any of your own earlier claims; the
    trap lines you added; and an explicit list of what you did not run.
15. **Code says why, never where the work stands.** Comments, errors, logs and
    test names explain why the code is the way it is, in natural technical
    English with conventional terms. They never cite plan documents
    (`*-PLAN.md`, `HANDOFF.md`, `CUTOVER.md`), unit or phase names, migration
    history or what comes next: those documents change, and the code must stand
    alone. Cite an ADR only where it records a decision that constrains the
    code. An error states what is true now: `dtype NVFP4 is not supported by
    this build`, not "awaits the expert-format route".
