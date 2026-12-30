# Qwen4's engram: a 20.5B lookup table that lives on the SSD

Everything here was read from the released files, not from summaries: the HF
config, the GGUF metadata of the Q4 backbone, the GGUF header of the standalone
engram shard, and llama.cpp master at `fac2b156`. Sources are listed at the
end. Where a source disagrees with itself, the disagreement is noted.

Three seams a Mantle implementation has to settle are answered here: the dtype
matrix, the file list, and what transfers to other architectures. The Mantle
claims below were each checked against this tree at `662e150`; a review pass
corrected four of them, and the corrected form is what is written down.

## What the tensor is

`per_layer_token_embd.weight`, one PLE layer (GGUF `qwen4exp.ple.layers = [1]`,
0-based, so "layer 2" in the docs), injected into the second decoder layer.

| property | value |
| --- | --- |
| tensor shape | `[128, 160003584]` (`ne[0] = 128` contiguous per row) |
| rows used | 160003086, then 498 unused rows of slack |
| heads | 16 = `(ngram_size - 1) * heads_per_ngram` = `(3 - 1) * 8` |
| head width | 128, straight from `embedding_length_per_layer_input` (`embedding_length` 2048 is 16 x 128 and is also the flattened width) |
| n-gram orders | 8 heads for n=2 (bigram), 8 heads for n=3 (trigram) |
| head ranges | 16 prime-sized vocabularies, ~10M each, offsets are prefix sums |
| rows per token | 16, one per head |

The 16 head vocabularies are primes just above 10,000,000:

```
10000019 10000079 10000103 10000121 10000139 10000141 10000169 10000189
10000223 10000229 10000247 10000253 10000261 10000271 10000303 10000339
```

Each head gets its own modulus so that one colliding pair does not collide in
all 16 heads at once. Offsets are the prefix sums of those sizes, so a head's
rows are contiguous and the whole table is one flat row space. Nothing in the
format is uniform: leave sizes, offsets and the row count to the file.

### The hash

Host-side, per token. Multipliers
`[23703573157769, 20109073645365, 8052911324071]`.

Those three numbers are int64 checkpoint tensors
(`ple_embedding.layer_multipliers`, `...ngram_heads_offsets`,
`...ngram_heads_vocab_sizes`) copied into the container metadata precisely
because an f32 cast would round 45-bit values (`conversion/qwen4exp.py:107-120,
143-158, 174-184`). `config.json` supplies only `ngram_size`,
`heads_per_ngram`, `ple_layer_ids` and `ple_conv_kernel_size`. **The constants
come from container metadata, never from an HF config parse.** That is also why
Mantle's `HFConfig` is the wrong home for them.

```
ctx[0] = t                       # the current token
ctx[s] = token s positions back  # read from the KV cells, not t - s
                                 # a missing predecessor reads as EOS
                                 # EOS in the window resets that slot and every older one
                                 # an EOS as the current token does not cut its own window
for n in 2 ..= ngram_size:
    mixed = XOR over j in 0..n of (u64)ctx[j] * multiplier[j]
    for g in 0 .. heads_per_ngram:
        head   = (n - 2) * heads_per_ngram + g
        row[h] = mixed % vocab_size[head] + offset[head]
```

Two consequences worth keeping:

- All 8 heads of one n-gram order share the same `mixed` and differ only by
  modulus and offset. That is why a re-laid-out table could answer one token
  with 2 reads instead of 16 (see "the one idea worth gating").
- The window is fed from tokens, not embeddings. An image arrives as an
  embedding batch with no token id, and llama.cpp substitutes
  `ple.image_token_id` (248056) for the hash.

### Sizes and what one token reads

| table | file | bytes/row (128 wide) | bytes/token (16 rows) |
| --- | --- | --- | --- |
| BF16 | 40.96 GB | 256 | 4096 |
| FP8 (checkpoint) | 20.48 GB | 128 | 2048 |
| Q8_0 | 21.76 GB | 136 | 2176 |
| Q5_1 | 15.36 GB | 96 | 1536 |
| IQ4_NL | 11.52 GB | 72 | 1152 |

At 170 tok/s decode that is 196 KB/s to 700 KB/s. Bandwidth is not the problem.
Latency is: 16 random rows from an 11.5-41 GB file, and even a 72-byte row
touches a whole 4 KiB page.

## How llama.cpp feeds it

The mechanism is small and worth copying exactly.

1. **The table is a mapped tensor, not a loaded one.** `create_tensor(..,
   TENSOR_READ_LAZY)` records the tensor's file range. The tensor is allocated
   *at its offset inside the mmap* (`ggml_backend_tensor_alloc(buf_mmap, cur,
   data)`), so there is no copy anywhere. `use_mmap || lazy.any()` guarantees a
   mapping even when `--load-mode` is not `mmap`.
2. **The OS is told not to read it.** `llama_mmap` takes the lazy byte ranges
   and (a) skips `MAP_POPULATE` and `MADV_WILLNEED` on them, (b) issues
   `POSIX_MADV_RANDOM` for them, (c) skips `mlock` for them (`if (lmlocks &&
   !lazy.has(cur))`, `llama-model-loader.cpp:1909-1912`). The mlock guard is
   per tensor but locking grows from the mapping base, so a resident tensor at
   a higher offset in the *same* file locks the table's pages too. One table
   per file is what makes the guard real.
3. **The rows are prefetched, then gathered.** Before the graph runs,
   `llama_prefetch_rows(table, rows, 16*n_tokens)` turns each row into a byte
   range and merges contiguous page ranges. On Windows that goes to one
   `PrefetchVirtualMemory` call. **On POSIX it is a sequential loop of one
   `madvise(MADV_WILLNEED)` per merged range** (`llama-mmap.cpp:1088-1135`, with
   a TODO in the source saying as much), so 16 scattered rows are up to 16
   syscalls and there is no concurrency guarantee. Merging only helps adjacent
   pages. Prefetch is enabled only when the tensor really is lazy
   (`model.can_prefetch`).
4. **Modes.** `--lazy-mode on|auto|off`; `auto` (the default) enables it only
   for tensors above 4 GiB, which this table always is
   (`llama-model-loader.cpp:1190-1193`). So three parts of the published
   command are redundant: `--lazy-mode on` (auto already triggers),
   `--load-mode mmap` (a lazy range forces a mapping, `:1592-1593`), and
   `-ot per_layer_token_embd=CPU` (a lazy tensor short-circuits to the plain CPU
   buffer before the override scan, `:1362-1367` against `:1388-1400`). Per-tensor
   placement is therefore **not** on the engram's requirement list.
5. **The table is swappable.** `--ple` is an alias for `--shard`. A GGUF holding
   only `per_layer_token_embd.weight` replaces the backbone's table
   (`llama-model-loader.cpp:706, 722-732`). A backbone split holding only that
   tensor may be missing from disk, but only when a PLE-only extra shard is
   supplied as well: the skip is gated on `skip_shard_order_validation` and the
   load then requires exactly one skipped split and a tensor count that matches
   (`:650-673, 741-747`). `convert_hf_to_gguf.py --no-ple` / `--ple-only` split
   them, each with its own `--outtype`.

The standalone engram GGUF carries no architecture metadata at all, only
`split.no`, `split.count` and `split.tensors.count`. Every hash constant lives
in the backbone, so the loader must range-check the table against the backbone's
head ranges (llama.cpp does: `rows >= max(offset + vocab)`).

## What it costs, measured

Published numbers, not mine. The 780M rows are a third-party quantiser's own card,
the 5060 laptop rows are a third-party calculator repo, and the 5090 row is from
secondary write-ups rather than the Unsloth page (whose 5090 figures are MTP
decode, not cold-engram prefill):

| setup | result |
| --- | --- |
| 8 GB RTX 5060 laptop, 14 GiB RAM, PCIe4 NVMe, IQ2_XXS + IQ4_NL engram | 36.5 tok/s at 32K, 851 tok/s prefill, 6.1 GiB VRAM / 9.5 GiB RSS |
| same, all routed experts on CPU, 128K | 19.4 tok/s |
| Radeon 780M iGPU, 22.4 GiB resident + Q8_0 engram on disk | prefill 799 cold / 935 warm tok/s, decode 22 tok/s, PLE overlap leaves a 0.40-0.57 ms wall-vs-GPU gap |
| RTX 5090, first prompt cold vs cached engram | ~750 vs ~8300 tok/s prompt processing |

The last row is the number that matters for any SSD-tiered design: the first
prompt after load pays the table, later ones don't. A warm-up prompt after load
is the whole mitigation.

Quality, since a cheaper table is the point: at `UD-Q4_K_XL`, swapping the
IQ4_NL engram for Q8_0 drops mean KLD by about 6%, and BF16 buys nothing over
Q8_0.

### Where the page is loose

`3-bit GGUFs run on 18GB RAM, with 20GB engram on SSD` is not self-contradictory
(the two clauses are different tiers), but **20 GB matches no shipped table**:
IQ4_NL is 11.52, Q5_1 15.36, Q8_0 21.76, BF16 40.96, and the FP8 checkpoint is
20.48. Every 3-bit quant ships the 11.52 GB IQ4_NL table. So 17.2 + 11.52 =
28.72 GB of files with 11.52 on disk and about 17.2 resident, and the 18 GB
claim holds only with a short context.

## Dtype matrix: what a row gather can use

This is the seam that decides whether parity is reachable, and the first answer
was wrong. Reviewing the layouts corrected it twice.

**Layout decision:** Keep Structure-of-Arrays (SoA) as Mantle's universal MCF
weight layout. Don't add plain row-AoS or format-wide AoSoA dtypes. Leave linear,
MoE and lookup weights SoA. Plain row-AoS either drops 64-byte alignment on row
starts or inflates narrow lookup tables when padded. `RowByteLayout` in
`engine/src/model.rs` exposes the resulting SoA planes directly.

**Mantle's K and UQ families are not a problem at 128 wide.** The superblock is
indexed per row rather than flattened over the matrix: `super_blocks_per_row =
blocks_per_row.div_ceil(8)` (`mcf/src/quant_payload.rs:101`,
`kernels/src/gemm/layout.rs:153,208`, `mcf/src/quant_encode.rs:372,443`,
`kernels/src/quant.rs:166`, `mcf/src/uq.rs:62`). At 128 columns that is 4 blocks
and one super slot per row, half empty, so no dtype straddles a row. ggml would
straddle here; MCF does not.

**Every block family row is 2 or 3 disjoint byte ranges, not one.** Payloads are
structure-of-arrays: a scales (and super-scale, and codebook) plane followed by
the codes (`mcf/src/quant_payload.rs:88-110`, `mcf/src/gq.rs:98-104`,
`mcf/src/uq.rs:82-93`, `mcf/src/native_experts.rs:120-135`). So the cost model
is 32 page faults per token for q8/gq (2 ranges x 16 rows) or 48 for k*/uq (3
ranges), not the 16 the earlier draft assumed. Dense dtypes are genuinely one
range, because `Mat` is row-major with `stride == cols`
(`engine/src/model.rs:228,387-389`).

**No existing row decoder accepts a row-anchored window.** All of them take the
whole payload and index absolutely, and re-validate the total length, so a
row-sized slice fails with a size mismatch: `dequantize_row`
(`kernels/src/gemm/quant.rs:1099-1127`, length check at `layout.rs:83-86`,
`116-119`), `decode_k6_row` (`kernels/src/quant.rs:161`), `decode_gq_row`
(`mcf/src/gq.rs:208`, short-slice reject at `215`), `decode_uq_row`
(`mcf/src/uq.rs:214`), `NativeExpertMat::expert_slices`
(`engine/src/model.rs:451`). A gather works today only because `mat.raw()` is
the whole mapping. Plane-relative addressing is new code.

| dtype | block geometry | 128 = whole blocks | ranges/row | bytes/row | table | row-decodable now |
| --- | --- | --- | --- | --- | --- | --- |
| f32 | 1 (`mcf/src/dtype.rs:62-73`) | n/a | 1 | 512 | 81.9 GB | yes, `embed_row` (`engine/src/forward/mod.rs:5200`) |
| f16 / bf16 | 1 | n/a | 1 | 256 | 40.96 GB | yes (`forward/mod.rs:5186-5199`) |
| f64, i8..u64 | 1 | n/a | 1 | 1024 / 128+ | large | `load_mat` dense arm is `F32|BF16|F16` only (`loader.rs:3484-3505`) |
| q8 | 32 (`quant_payload.rs:7`) | 4 blocks | 2 | 136 | 21.76 GB | `dequantize_row` |
| q4 | 32 | 4 | 2 | 72 | 11.52 GB | yes, read-only (retired, `quantize.rs:301-307`) |
| k2 / k3 / k4 / k6 | 32 + 8/row super | 4 blocks, 1 super | 3 | 38 / 54 / 70 / 102 | 6.1-16.3 GB | `dequantize_row`, `decode_k6_row` |
| uq2..uq8 | 32 + codebook/row | 4 blocks, 1 super | 3 | 48 / 72 / 104 / 648 | 7.7-104 GB | `decode_uq_row` exists, unreachable: `quant_layout` rejects UQ (`layout.rs:78-79`) |
| gq{b}-128 | group = 128 | 1 group | 2 | 34 / 66 / 98 / 130 | 5.4-20.8 GB | `dequantize_row` G family (`layout.rs:225-238`) |
| gq{b}-64 / -32 | 64 / 32 | 2 / 4 | 2 | as above +1 | | same |
| NVFP4 | 16 (`experts.rs:31-36`) | 8 | 3 | 72 (+4 B/expert) | 11.5 GB | rank-3 only (`native_experts.rs:143-148`) |
| MXFP8 | 32 | 4 | 3 | 132 | 21.1 GB | rank-3 only |
| int8 / int4 | none | n/a | n/a | n/a | n/a | no payload, no writer, no decoder |

**Legal today**, cheapest first for `[160003584, 128]`:

1. `gq4-128`: 66 B/row, 10.56 GB, 2 ranges. Cheapest 4-bit by bytes and by
   faults.
2. `gq8-128`: 130 B/row, 20.8 GB, 2 ranges. Strictly better than a q8
   transplant, which is 136 B because ggml inlines the f16 scale per 34-byte
   block while MCF splits it into a 1.28 GB scale plane.
3. `q8`: 136 B/row, 21.76 GB, 2 ranges. The shape the plan started from.
4. `k4`: 70 B/row, 11.2 GB, but 3 ranges, so 48 faults/token, and no byte
   advantage over gq4-128.
5. `bf16`: 256 B/row, 40.96 GB, 1 range, 16 faults. The only dtype where "one
   range starting at the row" is literally true.

**Refused, cheapest first:** int4/int8 (no payload or decoder exists,
`mcf/src/validate.rs:176-182`, `model-container-file.md:137-138`); nvfp4/mxfp8
(rank-3 only, and gq4-128 beats nvfp4 on bytes anyway); uq* (a codebook per row
costs 104 B at uq4 and 648 B at uq8 against gq4-128's 66 B, and the engine can't
decode it); q4 (read-only and dominated); f64 and the integer widths (loader
won't load them).

So the recommendation changes: **gq4-128 is the default engram precision to
aim at, not the Q8_0 transplant.** It is 10.56 GB, 66 B/row, 2 ranges.

Two operational notes: `--verify full` would hash the whole table at load, so
keep the default (`VerifyPolicy::Auto` maps to `Fast`, which skips `TensorData`
chunk hashing: `app/src/verify.rs:25-30,201-205`, `mcf/src/integrity.rs:96-107`).
And `dequantize_row` allocates `vec![0.0; blocks]` per call
(`kernels/src/gemm/quant.rs:1104`), which is fine 16 times a token and not fine
in a tighter loop.

Good news for gating: the f16-vs-f32 scale fold is already bit-identical
(`kernels/src/quant.rs:763-786`), so a mapped-table path can be held to
`greedy_dump compare` rather than a logit-delta contract.

## Files that must change, and files that must not

Checked file by file, with the line that forces each entry.

| file | what changes |
| --- | --- |
| `engine/src/runtime.rs` | the table as an `Option` beside `gemma4_per_layer` (`:937`), struct beside `Gemma4PerLayerInputs` (`:711-733`) |
| `engine/src/loader.rs` | thread a second `ModelFile` through `load_model_with_spec` (`:467-474`); the per-layer load shape at `:908-979` with `allow_repack=false` as at `:939`; a per-tensor quant-cache switch beside `allow_repack` (`:3461`); the optional name in the presence check (`:367-371`) |
| `engine/src/model.rs` | plane-relative row addressing over `Mat`; a prefetch accessor, since `backing`/`range` are private (`:133-134`) |
| `engine/src/forward/mod.rs` | `gather_rows` beside `embed_row` (`:5157-5212`); the per-token call (`:761`); history trim in `set_position` (`:409`) and `reset` (`:444`) |
| `engine/src/prefill.rs` | `:433` refuses batched prefill for any per-layer model, which is the wrong trade for a 20B-row table |
| `cuda/src/device.rs` | keep it host-side, precedent `DevicePerLayerInputs` (`:763-776`, `:1560-1612`), and out of `planned_weight_bytes` (`:3835-3894`); replace the two `vocab`-typed row checks (`:1841`, `:3611-3613`) with a row-space check |
| `model/src/arch.rs` | `vocab_size_per_layer_input` (`:368`) is parsed and dead: it has no reader. It is the config field for a row space that isn't the token vocabulary |
| `engine/src/qwen4.rs` | new: the hash, the moduli and the head offsets, following `engine/src/inkling.rs`, which imports `embed_row` rather than copying it |
| `engine/tests/` + a fixture | fixtures are checked-in MCFs (`loader.rs:4110`), so a two-file tiny case needs a new one |
| `app/src/main.rs` | only if the path is CLI-supplied; `--draft-model` (`:349-350`) is the precedent |

Must not change: `mcf/src/*` (a second MCF holding one ordinary tensor needs no
format change; `modelinfo.rs` is encode-only), `mcf/src/reader.rs` (already
gathers arbitrary ranges), `kernels/src/gemm/{layout,quant}.rs` (row addressing
is already `data_off + row * blocks * width`), `app/src/{pack,quantize}.rs`
(per-tensor precision already exists as `--assignments` and `--extra-weights`),
`scripts/*`, `justfile`, `model-container-file.md`, `testkit/`.

Six corrections to what an earlier draft of this note claimed:

1. **`ModelFile` has no file-backed mode.** `from_mcf` requires
   `file.mapped()` and errors `Missing("mapped container bytes")`
   (`engine/src/model.rs:485-487`), and `MatBacking` is `Mapped(Arc<Mmap>) |
   Owned(Arc<Vec<u8>>)` (`:105-113`). The `Handle` path exists in `mcf::File`
   (`mcf/src/reader.rs:46-56`, `read_range_into` `:292-331`) and no engine code
   reads it. So mmap is required for weights, and a portable `Read+Seek` gather
   is new engine work, not an existing one. AGENTS.md's portability rule still
   wants it: `MatBacking::Handle` is the deliberate way to satisfy it.
2. **A separate file is not a format decision, and not needed for precision.**
   ADR-013 already puts auxiliary weights in the tensor index under a reserved
   prefix, packed with `--extra-weights` (`DECISIONS.md:286-292`,
   `app/src/pack.rs:77-80`), and `quantize --assignments` already sets
   per-tensor methods (`app/src/quantize.rs:181-182`). The surviving reasons for
   a second file are swapping a table without rewriting the backbone and placing
   one tensor on CPU, both runtime-flag concerns.
3. **Mantle already has a second-container precedent.** `SharedTensors`
   (`engine/src/loader.rs:409-414`) lets a donor container supply `embeddings`
   and `output` (`:806-808`, `:900-903`), and the donor is a second
   `ModelFile::map` (`engine/src/dspark.rs:1113-1130`). It is typed for the
   DSpark draft today, so generalising it is work, but the shape of `--ple`
   already exists.
4. **Gemma 3n is not loadable.** `ensure_supported_arch` rejects it
   (`engine/src/loader.rs:1048-1057`) and a test pins `gemma3n_text` as the
   unsupported example (`:3947-3958`). Only `gemma4` reaches the PLE path, and
   it reaches it through two different gates: the table load is
   arch-unconditional (`:854`) while the consumer is inside
   `if spec.name == "gemma4"` (`:2266`, `:2283`).
5. **The hash constants are container metadata, not config.** They are int64
   checkpoint tensors and an f32 cast would round them
   (`conversion/qwen4exp.py:107-120, 143-158, 174-184`), so they travel in the
   GGUF KV. Mantle's nearest equivalent that is both encoded and parsed is
   `AuxData` (`mcf/src/aux_data.rs:69`, `:182`), which `mcf` already reads
   (`sign.rs:224`, `integrity.rs:266`) and `engine/` never does. That is the
   right home; `model/src/arch.rs`'s `HFConfig` is not, and a Qwen4 arch spec is
   not required to carry them.
6. **Per-tensor placement is not an engram requirement.** A lazy tensor
   short-circuits to the plain CPU buffer before `-ot` is consulted
   (`llama-model-loader.cpp:1362-1367` against `:1388-1400`), so `-ot` on the
   table does nothing. Placement still matters for routed experts; it does not
   matter here, and Mantle's missing `-ot` is not what blocks this.

## What transfers, and what must stay model-specific

The method is architecture-independent at the gather and mapping layer, and that
is where the work should land:

- **Mapped table, no resident copy.** `Mat` over `Arc<Mmap>` plus
  `Weight::QuantRaw` is already the shape. The CUDA path already keeps a whole
  per-layer table host-side and decodes one row per token
  (`cuda/src/device.rs:1557-1559`, `:1834-1847`), and its budget planner counts
  only the projection (`:3884-3886`). "A huge table stays in the mapping" is an
  existing gemma4 behaviour to generalise, not a Qwen4 idea.
- **The gather.** Widen the existing primitive rather than add a table type:
  `gather_rows(&Weight, rows: &[usize], out: &mut [f32])`, with gemma4 passing
  `[tok]`. Exposing it from `mantle-engine` also removes the duplicate
  `host_embedding_row` in `cuda/src/device.rs:1834`, which shadows `embed_row`
  today (`mantle-cuda` may call `mantle-engine`, per
  `scripts/check_layering.py`).
- **Prefetch.** A mapping-layer concern, not a table one. `memmap2` 0.9.12 is
  already a dependency (`mcf/Cargo.toml:14`) and exposes
  `advise`/`advise_range` with `Advice::Random` and `Advice::WillNeed`, so the
  advice needs no new crate. The batching does: `WILLNEED` on a mapping is a
  syscall per range, so the concurrency has to come from the caller (one
  `readv`/`io_uring` batch on the portable path, or one thread per a small pool),
  not from an advice API. `mcf` currently maps with default flags and no advice
  (`mcf/src/reader.rs:146-153`).
- **Row space.** One contract serves both architectures: validate
  `rows == vocab_size_per_layer_input` when that config field is set and
  `rows == vocab_size` when it is not. Today only `cols` is checked
  (`engine/src/loader.rs:938`) and CUDA hard-codes the vocabulary (`:3611-3613`).

Must stay Qwen4-specific, in a model module: the hash and its multipliers, the
16 prime moduli, the prefix-sum head offsets, `(order, head) -> row`, the EOS
window reset, and the 2-token history. There is no home for the history today:
`AttnCache` is K/V only (`engine/src/kv.rs:54-97`) and nothing in `engine/src`
keeps token ids, so a small token ring on the runtime is generic while the
window semantics are not.

Drift risk worth naming: the hack shape is a branch, not a copy. `dupcheck.py`
compares function bodies and does not look inside control flow, so
`if spec.name == "qwen4"` beside `loader.rs:2266` reports clean, and the
duplicate that already exists (`host_embedding_row` against `embed_row`) is
already silent because their bodies differ. Keeping the branch count constant by
sharing `embed_row`/`Mat`/the `Instance` field is the gate here, not tooling.

## The one idea worth gating

The 8 heads of one n-gram order share one `mixed` value. Re-lay the table as
`order x mixed x head` and a token becomes 2 contiguous reads of 8x128 values
(576 B at IQ4_NL) instead of 16 scattered 72-byte reads, and 2 ranges instead of
32. It costs the per-head prime moduli: interleaving forces one shared modulus
per order, which changes which pairs collide. That is a numerics change, so it
needs a KLD gate against the shipped layout, and the shipped layout has to stay
the default. Worth one experiment, not a redesign.

## Gates

1. **Bit-exact.** Resident table against mapped table, `greedy_dump compare`,
   ids match and bit-identical. The scale fold is already bit-identical
   (`kernels/src/quant.rs:763-786`), so nothing weaker is justified.
2. **Memory.** `engine/tests/memory.rs` measures `RssAnon` growth against file
   size in a child process (`:19-33`, `:52-70`). It is the only gate that catches
   the failure mode below.
3. **No resident copy.** A q8 per-layer or engram table loaded through the CUDA
   backend builds an int8 cache that nothing reads: `LoadOptions.cache_q8` is
   `true` for every CUDA load (`cuda/src/device.rs:1204`) and the consumers pass
   `cache: None` (`engine/src/forward/mod.rs:5102`,
   `cuda/src/device.rs:4949`). For gemma4 E2B that is already ~2.35 GB; for the
   engram it is 20.5 GB and the load fails before the first gather. A per-tensor
   switch is required, and `greedy_dump` cannot see it because the cache is
   unused either way, so memory gate 2 is what proves it.
4. **Batching preserved.** `can_batch` (`engine/src/prefill.rs:625-639`) must
   stay true for a model with no table, and a model whose table is absent must
   either batch or fail with a typed reason rather than silently fall back to
   token-by-token through `prefill.rs:433`.
5. **The negative.** No test today asserts `gemma4_per_layer.is_none()` for a
   config without the key, or that a stray table tensor is refused rather than
   silently ignored. The loader's contract is to name a missing tensor in the
   error (`engine/src/loader.rs:3464-3466`, `runtime.rs:24-25`), so "absence
   allowed" has to be an explicit config-driven gate.

Also unbuilt and worth stating: `mantle pack` reads safetensors
(`app/src/pack.rs:309`), so getting the released GGUF engram into an MCF needs a
converter that isn't in this tree.

## Sources

- `https://unsloth.ai/docs/models/qwen4` (page and `.md`), run guide, engram
  swap table, MTP and quant tables.
- `https://huggingface.co/Qwen/Qwen4-35B-A3B/raw/main/config.json`, the hash and
  table constants.
- GGUF metadata, first split of `unsloth/Qwen4-35B-A3B-GGUF` `UD-Q4_K_XL`:
  `qwen4exp.ple.*`, `embedding_length_per_layer_input = 128`,
  `block_count = 41`, `nextn_predict_layers = 1`.
- GGUF header, `engram/Qwen4-35B-A3B-engram-Q8_0.gguf_file`: one tensor
  `[128, 160003584]`, type Q8_0, three KV keys.
- llama.cpp master `fac2b156`: `src/llama-model-loader.{h,cpp}` (`lazy_read`,
  `TENSOR_READ_LAZY`), `src/llama-mmap.cpp` (`llama_prefetch`, lazy ranges),
  `src/llama-impl.cpp` (`llama_prefetch_rows`), `src/models/qwen4exp.cpp`
  (`llm_graph_input_qwen4exp_ple::set_input`, `build_ple`), `common/arg.cpp`
  (`--load-mode`, `--lazy-mode`, `--ple`), `docs/models.md`, PRs #31185 (PLE
  shard) and #33626 (qwen4).
- `https://huggingface.co/blog/qwen4`, 16 rows per token and the layer pattern.
- `https://unsloth.ai/docs/models/mtp.md` and
  `https://unsloth.ai/docs/models/qwen3.8-next.md` (125B, 102.4 GB BF16 engram).
- `github.com/OdeenChang/qwen4-local-fit` README: per-quant tensor split, real
  8 GB laptop numbers, KV accounting.
