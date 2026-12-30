# Configuration reference

Mantle resolves settings from explicit CLI flags, then environment variables,
then `config.yaml` (where a key exists), then compiled defaults.

## Config file (`config.yaml`)

Manage the user config file (`$XDG_CONFIG_HOME/mantle/config.yaml`, falling back
to `~/.config/mantle/config.yaml`) with `mantle config init`, `mantle config get`,
and `mantle config set`. Pass `--config <PATH>` (or set `MANTLE_CONFIG`) on
`mantle run` or `mantle serve` to load a specific file; an explicit path that
does not exist or contains invalid YAML fails immediately.

| Key | Default | Description |
| --- | --- | --- |
| `models_dir` | `~/models/mcf` | Default directory searched for `.mcf` models, including subdirectories up to three levels deep. |
| `default_model` | `null` | Container-derived model name `mantle run` uses when none is specified. |
| `temperature` | `null` | Sampling temperature (falls back to the model's defaults when `null`). |
| `top_k` | `null` | Top-k sampling limit (`null` uses model default). |
| `top_p` | `null` | Nucleus sampling threshold (`null` uses model default). |
| `min_p` | `null` | Minimum probability filter (`null` disables it). |
| `repeat_penalty` | `null` | Repetition penalty (`null` uses model default). |
| `max_context` | `null` | Context length cap (`0` or `null` fits to model maximum / VRAM). |
| `steps` | `-1` | Maximum generated tokens (`-1` runs until stop token or context end). |
| `seed` | `null` | Sampling seed (`null` picks a random seed). |
| `backend` | `auto` | Execution backend: `auto`, `cpu`, `cuda`, or `vulkan`. |

### Per-model profiles (`models:`)

Add a `models:` map in `config.yaml` to set defaults for a discovered `.mcf`
stem (matched case-insensitively, with or without `.mcf`) or define a named
alias by setting `model`. Unknown keys inside a profile are rejected.

```yaml
models:
  qwen4-fast:
    model: Qwen4-35B-A3B.nq4-32
    backend: cuda
    cache_type: q8
    draft_model: drafters/Qwen4-35B-A3B-DSpine2-b8.nq4-32.mcf
    draft_verify_rollback: replay
    max_context: 16384
    specache:
      top_k: 256
      hot_cache_slots: 2048
      bits: 1
```

| Key | Description |
| --- | --- |
| `model` | Target `.mcf` name or path, turning the profile key into an alias. |
| `backend` | `auto`, `cpu`, `cuda`, or `vulkan`. If omitted, an inherited top-level `backend` that conflicts with the profile's drafter kind defers to the drafter's required backend with a startup notice; an explicit incompatible `models.<name>.backend` fails startup. |
| `cache_type` | KV cache precision: `f32`, `f16`, `q8`, or `fp4`. |
| `max_context` | Context length cap in tokens. |
| `loops` | Recurrent loop passes (`>= 1`). |
| `mtp` / `mtp_steps` | Enable integrated MTP and optional draft steps per round (`>= 1`). Cannot be combined with `draft_model` or `lookup`. |
| `draft_model` | External DSpark (CPU or CUDA) or sidecar DFlash2/DSpine2 (CUDA) `.mcf`. Relative paths resolve under `models_dir`, then the config file's directory. Validated at `mantle serve` startup even under `backend: auto`. |
| `draft_tokens` / `draft_confidence` | Draft block length (`0` uses the drafter default) and CPU DSpark confidence threshold (`[0, 1]`). On CUDA, DSpark currently runs greedy, fixed-length, non-adaptive drafting. |
| `draft_verify_rollback` | Hybrid CUDA verify-block rollback mode: `auto`, `snapshot`, or `replay`. |
| `lookup` / `lookup_index` | Prompt-lookup draft width (`0` disables) and optional workspace directory to index. Cannot be combined with `mtp` or `draft_model`. |
| `specache` | `true`/`false`, or a map `{ enabled, top_k, hot_cache_slots, bits }` (`bits` is `1` or `2`). |
| `temperature`, `top_k`, `top_p`, `min_p`, `repeat_penalty`, `seed` | Per-model sampling defaults layered over top-level config values. |

## Environment variables

### Paths, backend, and verification

| Variable | CLI flag | Default | Description |
| --- | --- | --- | --- |
| `MANTLE_CONFIG` | `--config` | `~/.config/mantle/config.yaml` | Explicit YAML config file path for `mantle run` and `mantle serve`. |
| `MANTLE_MODELS_DIR` | `--models-path` | config `models_dir` | Directory containing `.mcf` containers. |
| `MANTLE_PACK_OUT_DIR` | `-o` / `--output` | `./out` | Default output directory for `mantle pack`. |
| `MANTLE_BACKEND` | `--backend` | `auto` | Backend selection (`auto`, `cpu`, `cuda`, `vulkan`). |
| `MANTLE_MAX_CONTEXT` | `-c` / `--max-context` | model max / fit | Context length cap in tokens. |
| `MANTLE_LOOPS` | `--loops` | model default | Recurrent loop passes for `mantle serve` on variable-loop models such as Dory2.0 (ignored on non-looped and fixed-depth models, clamped to each model's max). |
| `MANTLE_VERIFY` | `--verify` | `off` | Integrity verification mode on load. |
| `MANTLE_VERIFY_KEY` | `--verify-key` | unset | Public key path for mandatory signature verification. |
| `MANTLE_DRAFT_MODEL` | `--draft-model` | unset | External DSpark (CPU or CUDA) or sidecar DFlash2/DSpine2 (CUDA) draft `.mcf` for speculative decoding. |
| `MANTLE_MTP` | `--mtp` | off | Opt-in to integrated MTP drafter weights (never inferred from container). |
| `MANTLE_MTP_STEPS` | `--mtp-steps` | drafter config | MTP draft tokens proposed per round. |
| `MANTLE_SPECACHE` | `--specache` | off | Enable SpeCache tiered KV offloading on CUDA. |
| `MANTLE_PROFILE` | `--profile` | `0` | Enable runtime phase timing report (`1` / non-empty). |
| `MANTLE_HOST_MOE_PROFILE` | — | `0` | Print host-routed MoE profiling details. |
| `XDG_CACHE_HOME` | — | `~/.cache` | Base directory for persisted workspace lookup indexes (`$XDG_CACHE_HOME/mantle/lookup`). |

### CPU engine tuning

| Variable | Default | Description |
| --- | --- | --- |
| `MANTLE_CPU_BATCHED_PREFILL` | `1` (enabled) | Set to `0`, `false`, `off`, `no`, `f`, or `n` to disable batched CPU prefill. |
| `MANTLE_CPU_MAX_BATCH` | `256` | Prompt chunk size for CPU batched prefill, clamped to `[1, 4096]`. |
| `MANTLE_PREFILL_TILE` | `MAX_TILE_ROWS` | Rows per CPU prefill attention tile (clamped to `[1, MAX_TILE_ROWS]`). |
| `MANTLE_PREFILL_KV_SPLIT` | `1` (enabled) | Set to `0`/`false`/`off`/`no` to disable KV-head splitting during CPU prefill attention. |
| `MANTLE_ENGRAM_PREFETCH` | `1` (enabled) | Prefetch mapped n-gram rows for CPU and CUDA host gathers using `madvise` on Unix or `PrefetchVirtualMemory` on Windows. Set to `0`, `false`, `off`, `no`, `f`, or `n` to read on demand. |
| `MANTLE_ATTN_MIN_WINDOW` | `32` | Minimum context window before CPU decode attention splits heads across the thread pool. |
| `MANTLE_TILE_M` | `32` | Dense f32/BF16 GEMM M tile override (`[1, 64]`). |
| `MANTLE_TILE_N` | `32` | Dense f32/BF16 GEMM N tile override (`[1, 64]`). |
| `MANTLE_TILE_K` | `16` (or `24`/`32`) | Dense f32/BF16 GEMM K tile override (`[1, 64]`). `select_gemm_config` raises `tile_k` to `24` for `k >= 96` and `32` for `k >= 192`. |
| `MANTLE_MOE_SPIN_US` | library default | Spin-wait microseconds for custom CPU MoE worker pool. |
| `MANTLE_MOE_USE_RAYON` | unset | When set, routes CPU MoE work through Rayon instead of the custom spin pool. |

### CUDA engine tuning

| Variable | Default | Description |
| --- | --- | --- |
| `MANTLE_CUDA_GRAPHS` | `1` (enabled) | Set to `0`/`false` to disable CUDA graph capture and replay. (Automatically suppressed when `--profile` or `MANTLE_PROFILE` is active.) |
| `MANTLE_CUDA_MMA` | `1` (enabled) | Set to `0` to disable Tensor Core MMA prefill kernels. |
| `MANTLE_CUDA_MMA_TERMS` | default | Set to `2` to select `MmaTerms::Two` accumulation terms. |
| `MANTLE_CUDA_HEAD_SCREEN` | `1` (enabled) | Set to `0`/`false` to disable CUDA head screening optimisation. |
| `MANTLE_HOST_EXPERTS` | unset | Force MoE routed experts onto host RAM when set to a truthy value. |
| `MANTLE_COLD_EXPERTS` | `cpu` | Where cold MoE expert misses execute: `cpu` (default) or `gpu` (`gpu`/`1`/`true`). |
| `MANTLE_AUTO_QSA_SPECACHE` | `1` (enabled) | Set to `0`/`false` to disable automatic SpeCache tiering for long-context QSA KV. |
| `MANTLE_ENGRAM_VRAM_MB` | auto | VRAM budget in MiB for n-gram PLE row caching (`0`/`false`/`off` disables). When unset, auto-sizes up to 64 MiB leaving 512 MiB free (8 MiB compact tier at 192–512 MiB free, 4 MiB minimal tier at 96–192 MiB free). |

### Build-time variables (`app/build.rs`, `cuda/build.rs`)

| Variable | Default | Description |
| --- | --- | --- |
| `MANTLE_VERSION` | `v<commit-count>` (`dev` if shallow/untagged) | Overrides the version string embedded by `app/build.rs` (shown by `mantle --version`, `mantle version`, `mantle compare`, and MCF provenance). |
| `MANTLE_COMMIT` | short git SHA | Optional commit hash override shown by `mantle version` and `mantle compare`. |
| `MANTLE_BUILD_TIME` | unset | Optional build timestamp shown by `mantle version`. |
| `MANTLE_CUDA_ARCH` | detected / default | Target SM architecture(s) or `all` for multi-architecture fatbins. |
| `MANTLE_CUDA_HOST_COMPILER` | auto | Explicit host C++ compiler (`g++-N`) passed to `nvcc`. |

### Test corpus variables

| Variable | Default | Description |
| --- | --- | --- |
| `MANTLE_MCF_DIR` | `/work/models/mcf` | Model corpus directory used by `full-parity` and `real_models` tests. |
| `MANTLE_QWEN4_DIR` / `MANTLE_INKLING_DIR` | unset | Optional raw HF checkpoint directories for inventory tests. |

## Built-in runtime defaults

These behaviours are currently configured in code rather than by env vars:

### Sigma diffusion and self-speculation (`app/src/sigma.rs`, `engine/src/diffusion.rs`)

- **`CPU_SPEC_DRAFT_WIDTH = 8`**: In self-speculative mode (`--mode spec`) on CPU, the default draft width is capped at **8** instead of the checkpoint's 32. On CPU, verify cost scales linearly with rows while accepted length stays near 2–3 tokens/round, so width 8 runs **3.0x faster** than 32 on `Nemotron-Labs-Sigma-distill-spec-3B.mcf` (3.16 vs 1.05 gen TPS).
  - Pass `--block-length <N>` to override on CPU.
  - CUDA keeps the checkpoint's native `draft_width` (typically 32).
- **CPU KV cache (`--cache-type`)**: CPU Sigma accepts `f32` (default), `f16`, and `q8` (`fp4` is CUDA-only).
- **Persistent BF16 GEMM panels (`sigma_should_pack_bf16`)**: On Linux, `Sigma::load` pre-packs BF16 layer projections and `diffusion_head.weight` into contiguous `f32` column panels when `MemAvailable` covers `2 * container_size + 2 GiB`.

### Sidecar drafters (`cuda/src/device/generate.rs`, `dflash2.rs`, `dspine2.rs`)

- **`HOST_MOE_DEFAULT_SIDECAR_DRAFT_TOKENS = 3`**: When the target has host-offloaded routed MoE layers and `--draft-tokens` is unset, auto sidecar draft tokens are capped at `min(3, max_draft)` so verify-batch host-MoE work does not spend time verifying low-probability tail tokens. All-GPU targets use `max_draft`, and an explicit `--draft-tokens` overrides the cap.
- **`DFLASH2_AUTO_CODEBOOK_HEADROOM = 512 MiB`**: Under `--draft-codebook-placement auto`, both BF16 `[vocab, rank]` selector codebooks are uploaded to VRAM only when `free_vram >= codebook_bf16_bytes + 512 MiB`; otherwise they stay on the host.
- **KV cache compatibility (`fp4` and SpeCache)**: `DSpine2`'s QSA reader supports only `f16` or `q8` target KV caches, so `--cache-type fp4` and `--specache` return an unsupported error on `DSpine2`. `DFlash2`'s draft KV also supports only `f16` and `q8` (it maps `fp4` target KV to `q8` for its own draft KV).

### Prefix cache and workspace lookup index

- **`PREFIX_CACHE_MIN_TOKENS = 8`** (`engine/src/batch_decode.rs`): Minimum shared prefix length before `PrefixCache` copies KV rows or snapshots recurrent/QSA/ring state.
  - Attention-only non-windowed models match any common prefix length.
  - Recurrent, QSA-indexed, and sliding-window models match exact snapshot boundaries (`CpuCheckpoint` + `qsa_blocks` + wrapped ring KV).
  - Eviction is LRU under the configured `max_tokens` total budget.
- **Workspace `LookupIndex`** (`engine/src/lookup.rs`, `app/src/lookup_index.rs`):
  - `DEFAULT_MAX_TOKENS = 2 * 1024 * 1024` (2M tokens per index).
  - Indexed n-gram range: `2..=6` tokens.
  - Per-file cap: `MAX_FILE_BYTES = 1 MiB`; files with NUL bytes in the first 8 KiB are skipped as binary.
  - Files are indexed oldest-first by modification time so recently edited files overwrite earlier n-gram ties.
  - Persisted snapshots (`MLKX` v1) are stored under `$XDG_CACHE_HOME/mantle/lookup/` (or `~/.cache/mantle/lookup/`) and validated against the directory's `(file_count, max_mtime)` stamp.
