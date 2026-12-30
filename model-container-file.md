# Model Container Format (MCF)

This document describes the purpose, structure, and long-term design principles of the Model Container File (MCF) format.

MCF is a single-file, random-access container for machine learning models, designed for predictable performance, long-term
stability, and explicit runtime control. Memory mapping is an optional acceleration; it must not be required.

## Core Principles

1. All references in the container use absolute file offsets. No in-memory pointers or relocations are implied.
2. All multi-byte numeric fields are encoded in little-endian byte order.
3. No section is implicitly required. Consumers must explicitly declare which sections are dependent and tolerate absence
   of others.
4. The container describes data and structure only; runtime behavior must remain explicit. Runtimes may consult explicit
   configuration fields (for example HF `config.json`) but should gate behavior on clearly defined keys.
5. Performance-critical data must be stored contiguously and separately from descriptive or infrequently accessed metadata.

## Non-Goals

- MCF does not define inference behavior.
- MCF does not mandate tokenization strategy.
- MCF does not guarantee model compatibility across runtimes.

## Compatibility

Readers must reject unsupported major versions and any file whose header minor version is newer than the highest minor they implement. Within a supported minor, readers tolerate unknown optional section types as specified for each section.

## File Layout

    [ Fixed Header ]
    [ Section Directory ]

    [ Section 1 ]
    [ Section 2 ]
    [ Section N ]

## Section Types (current)

- 0x0001: ModelInfo
- 0x0002: QuantInfo
- 0x0003: TensorIndex
- 0x0004: TensorData
- 0x0005: SplitManifest (v1.7; optional, present only in split container sets)

- 0x0100: HF config.json
- 0x0101: HF generation_config.json
- 0x0102: tokenizer.json
- 0x0103: tokenizer_config.json
- 0x0104: vocab.json
- 0x0105: merges.txt
- 0x0106: processor_config.json (optional; multimodal models only — image/video
  preprocessing parameters and, for audio models, the feature_extractor block.
  Absent for text-only models; readers MUST tolerate its absence)
- 0x0107: audio tokenizer codec directory (optional; audio models only, e.g.
  LFM3-Omni's `audio_tokenizer/`). Absent for models without a speech codec;
  readers MUST tolerate its absence and MUST reject unknown payload versions.
- 0x0108: AuxData (optional; deterministic named auxiliary blobs such as
  `integrity.v1`, `provenance.v1`, and `signature.v1`). Readers MUST tolerate
  its absence and MUST ignore unknown entry names.
- 0x0109: tiktoken.model rank file (optional; embedded when a checkpoint ships
  a tiktoken `.model` file instead of `tokenizer.json`).
- 0x010A: tekken.json tokenizer file (v1.8; optional; embedded for Mistral
  Tekken checkpoints such as Mistral 5 / NemoChonk).

### 0x0001 ModelInfo standard extras (version 1)

`ModelInfo` is the authoritative source for a container's identity and role.
Runtimes MUST NOT infer family, quantisation, or drafter status from the file
name when the corresponding metadata is present.

Standard extras keys:

- `mantle.role` (string): `target` for a standalone model, `drafter` for a
  speculative draft model. Absent in containers written before typed roles.
- `mantle.drafter_arch` (string): `dspark`, `dflash2`, or `dspine2`. Present
  when `mantle.role` is `drafter`; readers MUST reject a drafter that omits it
  rather than guessing from architecture strings.

`model_name` identifies the model family. `base_model` may name the target a
drafter was trained against. Quantisation comes from `QuantInfo` and
`provenance.v1`, not from a filename suffix.

### Structural Security Invariants (v1)

Readers MUST enforce the following invariants before trusting any section payload:

- Header size for major version 1 MUST be 40 bytes (`HEADER_SIZE`).
- Section types MUST be unique (no duplicate `SectionType` entries in the directory).
- Non-empty sections MUST NOT overlap the header, the section directory, or one another.
- `TensorIndex` sub-tables (`entries`, `dims`, `strings`) MUST start at or after offset 48 and MUST NOT overlap one another; tensor names MUST be non-empty and unique; `TENSOR_INDEX_FLAG_SORTED_BY_NAME` MUST be verified in strict ascending byte order; when `TENSOR_INDEX_FLAG_SHARDED` (bit 2, v1.7) is clear, entry bytes `20..24` are reserved and MUST be zero; when bit 2 is set, bytes `20..24` hold `u32 shard_index` indexing `SplitManifest` and `data_off` is an absolute file offset within that shard.
- Tensor payloads MUST lie strictly within their shard's `TensorData` and MUST NOT partially overlap within a shard (exact identical `(shard_index, offset, size)` pairs are permitted for deduplicated tensors).
- `QuantInfo`, `AudioTokenizer`, and `SplitManifest` sections MUST have no trailing bytes past their declared payload length.

### 0x0108 AuxData payload (version 1)

All numeric fields are little-endian; parsing must be bounds-checked and overflow-safe:

```
AuxDataHeader (8 bytes)
- u32 Version    = 1
- u32 EntryCount

AuxEntry (repeated EntryCount times, strictly ascending by Name UTF-8 bytes)
- u32 NameLen    (1..=256)
- u8  Kind       (1 = JSON, 2 = raw bytes; other values are reserved)
- u8[3] Reserved (must be zero)
- u64 PayloadLen
- u8[NameLen]    Name (UTF-8)
- u8[PayloadLen] Payload
- u8[pad]        Zero padding to next 8-byte boundary (verified zero on read)
```

Readers MUST NOT reject the section for an unrecognised `Kind`: they still apply every structural check above to
that entry and skip it. Writers MUST only emit the kinds defined here. A standard entry whose `Kind` differs from
the one listed below is an error for that entry.

Standard entry names:

- `integrity.v1` (Kind = JSON): BLAKE3 integrity manifest containing `header_binding` (binding major, minor, header size, flags, and sorted non-AuxData section directory), per-section digests for all non-`TensorData` sections, a 16 MiB chunked BLAKE3 digest list + root for `TensorData`, and a canonical `root_digest`.
- `provenance.v1` (Kind = JSON): optional build/upstream provenance (`source_repo`, pinned `source_revision`, `tool`, `operation`, `quant_method`, `chat_template_sha256`).
- `signature.v1` (Kind = JSON): optional embedded Ed25519 signature bundle over `root_digest` (detached `.mcf.sig.json` bundles are preferred on registries so signing does not alter the file's LFS/Xet SHA-256).

Verification policy (fast metadata check, full weight check, or required signature) is ALWAYS chosen by the runtime/caller and never inferred from the presence or absence of `0x0108`.

### 0x0005 SplitManifest payload and split containers (v1.7)

Split containers (introduced in **v1.7**, header minor version 7) allow large models to be partitioned across
multiple files `<stem>-00001-of-0000N.mcf` .. `<stem>-0000N-of-0000N.mcf`. Single-file containers stay at their
minimal required minor version and carry no `SplitManifest`. Split containers require `minor >= 7` in every shard's
header.

Every shard is a complete, valid MCF file:

- **Shard 0 (primary, `-00001-of-0000N.mcf`)**: holds all metadata (`ModelInfo`, `QuantInfo`, `TensorIndex`, HF configs,
  tokenizer, `AuxData`), the primary `SplitManifest`, and optionally `TensorData`.
- **Shards 1..N-1 (secondary)**: hold `TensorData` and a compact `SplitManifest` identifying `set_id`, `shard_index`,
  and `shard_count`. Tensors NEVER straddle shards.

All numeric fields are little-endian; parsing must be bounds-checked and overflow-safe:

```
SplitManifestHeader (52 bytes)
- u32 Version    = 1
- u32 Flags      (bit 0 = PRIMARY; all other bits must be zero)
- u8[32] SetID   (deterministic 32-byte identifier shared by every shard in the set)
- u32 ShardIndex (0-based index of this shard; 0 when PRIMARY)
- u32 ShardCount (>= 2, <= 99999)
- u32 EntryCount (ShardCount when PRIMARY, 0 on secondary shards)

SplitShardEntry (repeated EntryCount times in 0..ShardCount order; PRIMARY only)
- u32 ShardIndex (must equal entry position)
- u32 NameLen    (1..=256)
- u64 FileSize   (0 for shard 0; exact byte length for shards 1..N-1)
- u8[32] Sha256  (all-zero for shard 0; whole-file SHA-256 for shards 1..N-1)
- u8[NameLen]    Name (UTF-8 basename only; no '/', '\', NUL, '.', or '..')
- u8[pad]        Zero padding to next 8-byte boundary (verified zero on read)
```

Security and integrity rules for split sets:

- Opening a secondary shard directly as a model root is rejected with a clear error pointing to shard 1.
- Secondary shard filenames MUST be plain basenames in the same directory as shard 0; path separators and traversal
  components are rejected.
- Every secondary shard's `file_size`, `set_id`, `shard_index`, and `shard_count` are verified against shard 0's
  `SplitManifest` before reading tensor payloads.
- Because `integrity.v1` on shard 0 hashes `SplitManifest`, its `root_digest` (and any Ed25519 signature over it)
  transitively binds every secondary shard's exact size and SHA-256. Full verification hashes secondary shards in
  parallel and checks their SHA-256 digests against `SplitManifest`.

### 0x0107 Audio Tokenizer payload (version 1)

The payload packs the codec's `config.json` and `model.safetensors` (the two
files of the HF `audio_tokenizer/` subfolder) into one blob. All numeric fields
are little-endian; parsing must be bounds-checked and overflow-safe:

```
AudioTokenizerHeader (24 bytes)
- u32 Magic          = 0x314B5441 ("ATK1")
- u32 Version        = 1
- u64 ConfigSize     (bytes of config.json)
- u64 SafetensorsSize (bytes of model.safetensors)

Body
- ConfigSize bytes: audio_tokenizer/config.json
- SafetensorsSize bytes: audio_tokenizer/model.safetensors (raw safetensors file)
```

The section's directory `Version` field equals the payload version (currently 1).
Readers that only understand version 1 MUST reject any other payload version
while continuing to read the rest of the container.

## Header Flags

- FlagTensorDataAligned64 (bit 0): indicates quantized tensor payloads follow the 64-byte internal sub-region alignment
  rules defined in this spec. Files that contain DTypeInt*, DTypeQ*, DTypeK*, DTypeUQ*, DTypeGQ*, DTypeNVFP4, DTypeMXFP8, DTypeMXFP4, DTypeNQ4, DTypeTQ, DTypeTC, DTypeAQ4 or DTypeAQ4M tensors MUST set this flag.

All other bits are undefined, and v1 readers ignore them. A reader therefore cannot tell an advisory flag from one
that changes how bytes are laid out. A future flag that changes layout or meaning MUST come with a header major or
minor version bump that readers reject under the Compatibility rule, or with a reader-side rule (defined in the same
change) that rejects files carrying flags it does not understand. It MUST NOT rely on older readers noticing it.

## Quantization (v1.0)

MCF v1.0 quantization is a performance-focused format that cleanly separates hot-path data (payload) from cold-path
metadata (QuantInfo). The payload stores precomputed values required for SIMD dequantization. The QuantInfo section stores
the clipping bounds used to derive those parameters for reproducibility and debugging.

### 1) Method Registry and Taxonomy

These unique identifiers bind `TensorDType` (for fast dispatch) to the QuantInfo method definition.

| ID (hex) | TensorDType | Family | Config | Role |
| --- | --- | --- | --- | --- |
| 0x10 | DTypeInt8 | Raw | 8-bit, tensor scale | Activations (asymmetric). |
| 0x11 | DTypeInt4 | Raw | 4-bit, tensor scale | Activations (low precision). |
| 0x20 | DTypeQ8 | Block | 8-bit, block 32 | High precision weights. |
| 0x21 | DTypeQ4 | Block | 4-bit, block 32 | Standard weights. |
| 0x30 | DTypeK6 | Super | 6-bit, block 32, super 256 | Efficient high-precision weights. |
| 0x31 | DTypeK4 | Super | 4-bit, block 32, super 256 | Workhorse weights. |
| 0x32 | DTypeK3 | Super | 3-bit, block 32, super 256 | Compressed weights. |
| 0x33 | DTypeK2 | Super | 2-bit, block 32, super 256 | Extreme compression. |
| 0x40 | DTypeUQ2 | UQ-Super (v1.1) | 2-bit indices + f16 codebook, block 32, super 256 | Non-uniform codebook weights (SLQ). |
| 0x41 | DTypeUQ3 | UQ-Super (v1.1) | 3-bit indices + f16 codebook, block 32, super 256 | Non-uniform codebook weights. |
| 0x42 | DTypeUQ4 | UQ-Super (v1.1) | 4-bit indices + f16 codebook, block 32, super 256 | Non-uniform codebook weights. |
| 0x43 | DTypeUQ5 | UQ-Super (v1.1) | 5-bit indices + f16 codebook, block 32, super 256 | Non-uniform codebook weights. |
| 0x44 | DTypeUQ6 | UQ-Super (v1.1) | 6-bit indices + f16 codebook, block 32, super 256 | Non-uniform codebook weights. |
| 0x45 | DTypeUQ7 | UQ-Super (v1.1) | 7-bit indices + f16 codebook, block 32, super 256 | Non-uniform codebook weights. |
| 0x46 | DTypeUQ8 | UQ-Super (v1.1) | 8-bit indices + f16 codebook, block 32, super 256 | Non-uniform codebook weights. |
| 0x50-0x56 | DTypeGQ (b=2..8, G=32) | Group (v1.2) | b-bit codes, bf16 scale per 32 columns | Symmetric group weights (GSQ, compressed-tensors). |
| 0x80 | DTypeNVFP4 | Native block (v1.3) | E2M1 codes, E4M3 scale per 16, per-expert f32 factor, rank 3 | Published NVFP4 expert weights (Inkling-2-Mini). |
| 0x81 | DTypeMXFP8 | Native block (v1.3) | E4M3 values, E8M0 scale per 32, rank 3 | Published MXFP8 expert weights. |
| 0x82 | DTypeMXFP4 | Native block (v1.8) | E2M1 codes, E8M0 scale per 32, rank 3 | Published MXFP4 expert weights (Mistral 5 / NemoChonk). |
| 0x60-0x66 | DTypeGQ (b=2..8, G=64) | Group (v1.2) | b-bit codes, bf16 scale per 64 columns | Symmetric group weights. |
| 0x70-0x76 | DTypeGQ (b=2..8, G=128) | Group (v1.2) | b-bit codes, bf16 scale per 128 columns | Symmetric group weights. |
| 0x90-0x92 | DTypeNQ4 (G=32, 64, 128) | Table (v1.4) | 4-bit indices into a fixed 16-level int8 table, bf16 scale per G columns | Non-uniform 4-bit weights without a stored codebook. |
| 0xA0-0xA2 | DTypeTQ (G=64, 128, 256) | Ternary (v1.4) | codes in {-1, 0, 1}, five per byte, bf16 scale per G columns | Sub-2-bit weights (1.6875 to 1.875 bits per weight). |
| 0xB0-0xB3 | DTypeTC (`tc2-64`, `tc2-128`, `tc3-64`, `tc3-128`) | Trellis (v1.5) | cyclic 10-bit shift-register trellis (2 or 3 bpw) over block-64 FWHT coordinates + fixed 2 KiB i8 pair LUT, bf16 scale per G columns | 2–3 bpw weights (2.125 to 3.25 bits per weight). |
| 0xC0 | DTypeAQ4 (`aq4-256`) | Asymmetric (v1.6) | unsigned 4-bit codes, f16 scale and f16 fractional offset per 256 columns, `w = (q + offset) * scale` | Asymmetric group-256 INT4 weights (Muse Glimmer 1.5 `fractional_q4`). |
| 0xC1 | DTypeAQ4M (`aq4m-32`) | Asymmetric (v1.6) | unsigned 4-bit codes, f16 scale and f16 minimum per 32 columns, `w = q * scale + min` | Affine 4-bit weights, bit-exact with GGUF Q4_1 (Muse Glimmer 1.5 vision `int4_affine`). |

Within each gq* range the ID is `base + (b - 2)`, so 0x52 is 4-bit codes with group 32 and 0x72 is 4-bit codes with
group 128. Method names are `gq<b>-<G>`.

Excluded methods: q2, q3, q6, k8.

The `uq*` family (0x40-0x46) is introduced in **v1.1**. Readers whose highest supported minor is 0 reject files
using it at the header; no v1.0 file changes meaning.
uq5-uq8 are deprecated for writers: their per-super-block codebook costs 2^b f16 values per 256 weights (uq8 is
24.5 bits per weight, more than bf16). Readers keep decoding them.

The `gq*` family is introduced in **v1.2** (header minor version 2). Readers that support only earlier minors
reject files using it at the header; no earlier file changes meaning.

The `nvfp4` and `mxfp8` dtypes (0x80, 0x81) are introduced in **v1.3** (header minor version 3). Both are rank-3
`[experts, rows, cols]` compound payloads carrying a checkpoint's published expert bytes unchanged; each region is
64-byte aligned and files using them set the 64-byte aligned flag. Readers that support only earlier minors reject
files using them at the header; no earlier file changes meaning. A writer sets header minor 3 only for files that
use them, so a container without these dtypes stays byte-identical to a v1.2 writer.

The `nq4` (0x90-0x92) and `tq` (0xA0-0xA2) families are introduced in **v1.4** (header minor version 4). The ID is
the family base plus the group's position in its list, so 0x90 is `nq4-32`, 0x92 is `nq4-128` and 0xA1 is `tq-128`.
Readers that support only earlier minors reject files using them at the header; no earlier file changes meaning. A
writer sets header minor 4 only for files that use them; in general a writer sets the header minor to the highest
version that introduced a dtype it writes, kept tensors included.

The `tc*` family (`0xB0` `tc2-64`, `0xB1` `tc2-128`, `0xB2` `tc3-64`, `0xB3` `tc3-128`) is introduced in **v1.5**
(header minor version 5). Each 64-weight block is stored in block-64 Randomized Walsh-Hadamard
(`H_64 * D`, with `H_64 = H_2^{\otimes 6}/8` and fixed Rademacher sign bitmask `TC_RHT_SIGNS = 0x96A5C35A693CA569`)
coordinates as a self-contained cyclic 10-bit shift-register trellis (`16` bytes/block for `tc2`, `24` bytes/block for
`tc3`, `32` steps × 2 weights per step) indexing the fixed 1024-entry `i8` pair table `TC_LUT_I8`. Regions appear as
`bf16` group scales at offset 0 followed at `align64(scale_bytes)` by row-major 64-weight trellis blocks.
`QuantRecord.BlockSize` is the group size (`64` or `128`) and `SuperSize` is `64`. Readers that support only earlier
minors reject files using them at the header; files without `tc*` tensors remain unchanged.

The `aq` family (`0xC0` `aq4-256`, `0xC1` `aq4m-32`) is introduced in **v1.6** (header minor version 6). Both
methods store unsigned 4-bit codes `q` in `[0, 15]`, packed two per byte (even column in the low nibble, 16 bytes per
32-column block, zero past `cols`), and two IEEE binary16 values per group of `G` columns: a `scale` and a `bias`. The
methods differ only in how the bias applies, with `g = col / G`:

- `aq4-256` (`G = 256`): `w = (q + offset[r, g]) * scale[r, g]`. The offset is a fractional zero point, matching Muse
  Glimmer 1.5's `fractional_q4`; a published checkpoint imports without re-rounding.
- `aq4m-32` (`G = 32`): `w = q * scale[r, g] + min[r, g]`, bit-exact with GGUF `Q4_1`.

Sub-regions appear in order as `GroupScales` (`f16 * rows * ceil(cols/G)`) at offset 0, `GroupBias`
(`f16 * rows * ceil(cols/G)`) at `align64(scale_bytes)`, and `PackedCodes` (`rows * ceil(cols/32) * 16` bytes) at
`align64(bias_off + bias_bytes)`. `QuantRecord.Domain` is `DomainWeights` (0), `BlockSize` is `G`, and `SuperSize` is
`0`. Readers that support only earlier minors reject files using them at the header.

#### NVFP4 (0x80), MXFP8 (0x81), and MXFP4 (0x82) payload layout

`cols` must be a multiple of 16 for NVFP4 and 32 for MXFP8/MXFP4. Regions appear in this order:

```
NVFP4
  ExpertFactor   f32 x experts                    offset 0
  BlockScales    E4M3 x experts*rows*cols/16      offset align64(4 * experts)
  Codes          E2M1 pairs, even element in the low nibble, row major,
                 experts*rows*cols/2 bytes        offset align64(scales end)
MXFP8
  BlockScales    E8M0 x experts*rows*cols/32      offset 0, scale value 2^(s - 127)
  Codes          E4M3 x experts*rows*cols         offset align64(scales end)
MXFP4 (v1.8)
  BlockScales    E8M0 x experts*rows*cols/32      offset 0, scale value 2^(s - 127)
  Codes          E2M1 pairs, even element in the low nibble, row major,
                 experts*rows*cols/2 bytes        offset align64(scales end)
```

Packing folds `amax / outer_scale_denominator` into `ExpertFactor` for NVFP4, so the per-expert factor is stored once and
the dequantised value is `E2M1[code] * E4M3[scale] * factor[expert]`. MXFP4 (0x82, v1.8) stores no per-expert factor; its
dequantised value is `E2M1[code] * 2^(scale - 127)`. `QuantRecord.BlockSize` is 16 for NVFP4 or 32 for MXFP8/MXFP4, and
`SuperSize` is 0. The payload ends after the codes region; there is no trailing padding region. Readers that support only
earlier minors reject files carrying `DTypeMXFP4` at the header.

### 2) Domain Logic and Rules

QuantInfo records carry a domain flag that selects reconstruction logic:

- DomainWeights (0): symmetric. Z is 0. Range is [-max, max] with the most-negative code unused.
- DomainActivations (1): asymmetric. Z is derived from MinClip/MaxClip and stored in the payload where applicable.

Constraints:

- q*, k*, uq*, gq*, nq4, tq and tc* are restricted to DomainWeights.
- int* supports DomainWeights and DomainActivations.

### 3) QuantInfo Section Payload (v1)

The QuantInfo section payload is little-endian and contains a small header followed by a fixed-size record array.
Records map 1:1 to TensorIndex entries by index.

```
QuantInfoHeader (8 bytes)
- u32 Version     (currently 1)
- u32 RecordCount

QuantRecord (24 bytes, fixed)
- u32 TensorIndex
- u8  Method
- u8  Domain
- u16 BlockSize
- u16 SuperSize
- u8[6] Reserved (must be zero)
- f32 MinClip
- f32 MaxClip
```

QuantRecord layout (byte offsets):

```
0  : u32 TensorIndex
4  : u8  Method
5  : u8  Domain
6  : u16 BlockSize
8  : u16 SuperSize
10 : u8[6] Reserved (padding/future use)
16 : f32 MinClip
20 : f32 MaxClip
```

Forward compatibility: readers MUST validate the header (`Version == 1`, no trailing bytes), all structural record fields
(reserved bytes `10..16` zero, unique `TensorIndex`, `Domain` in `{0, 1}`, finite `MinClip`/`MaxClip`, `TensorIndex` in
range, and `TensorIndexEntry.DType == QuantRecord.Method`), and full method geometry (`Domain`, `BlockSize`, `SuperSize`)
for every known quantization method. Readers MUST reject known non-quantized dtypes (`0x00`–`0x0C`) in `Method`. Within a
supported header minor, readers MUST NOT reject `QuantInfo` for an unrecognised `Method` ID; they validate all structural
fields and defer rejection until a tensor with that unknown `TensorDType` must be materialised. Writers MUST bump the
header minor for a new method and only emit known quantization methods with valid geometry.

### 4) Payload Layouts (Structure of Arrays)

Global alignment rule: every sub-region within a quantized tensor payload MUST start on a 64-byte boundary. Writers must
insert zero padding between regions when required. Offsets are derived at runtime using this rule:

```
align64(x) = (x + 63) & ^uint64(63)
```

Let rows = shape[0] and cols = shape[1]. Blocks are taken along the last dimension (cols). Define:

- blocksPerRow = ceil(cols / 32)
- superBlocksPerRow = ceil(blocksPerRow / 8)
- totalBlocks = rows * blocksPerRow
- totalSuper = rows * superBlocksPerRow

Padding applies per row: values beyond cols in the final block of each row are treated as zero.

#### Family int* (Raw)

Used for activations or generic integer storage. `QuantRecord.BlockSize` is `0` and `SuperSize` is `0`.

```
[ Region 1: Scale ] (float32, 1 value, offset 0)
-> align64 (offset 64)
[ Region 2: Zero ] (float32, 1 value, offset 64) present only if Domain=Activations
-> align64 (offset 128 if Domain=Activations, offset 64 if Domain=Weights)
[ Region 3: Data ] (int8/int4 array, tightly packed across all elements)
```

Because `int*` is unblocked (`BlockSize = 0`), `Data` has no 32-element row padding: for `elements = product(shape)`,
`Data` is `elements` bytes for `DTypeInt8` and `ceil(elements / 2)` bytes for `DTypeInt4` (low nibble = even element,
high nibble = odd element; when `elements` is odd, the high nibble of the last byte is zero). Files containing
`DTypeInt*` tensors MUST align each payload to 64 bytes and set `FlagTensorDataAligned64`. When `QuantInfo` contains a
record for an `int*` tensor, readers validate the exact payload size for that record's `Domain` (`64 + data_bytes` for
`DomainWeights`, `128 + data_bytes` for `DomainActivations`); when no `QuantInfo` record is present for the tensor,
readers accept either valid domain size.

#### Family q* (Block)

Standard block-wise quantization.

```
[ Region 1: BlockScales ] (float16 array, Count = totalBlocks)
-> align64
[ Region 2: QuantData ] (packed)
```

#### Family k* (Super-Block)

Hierarchical quantization: super-block 256 containing sub-blocks of 32.

```
[ Region 1: SuperScales ] (float16 array, Count = totalSuper)
-> align64
[ Region 2: SubScales ] (uint8 array, Count = totalBlocks)
  - each byte stores one 6-bit value in bits 0-5, top 2 bits zero
-> align64
[ Region 3: QuantData ] (packed)
```

k* is restricted to DomainWeights, so it has no minimum term. (Earlier revisions listed a SuperMins region for the
activations domain, which k* cannot use; no writer ever produced it.)

#### Family uq* (UQ-Super-Block, v1.1)

Non-uniform codebook quantization (e.g. SLQ learned codebooks). Super-block 256 = 8 blocks of 32;
each super-block carries an explicit codebook of `2^b` float16 levels. Indices are **unsigned**
b-bit (LSB-first packing, same as k*); the codebook itself expresses any asymmetry, so there is
no sign bit and no zero point.

```
[ Region 1: Codebooks ] (float16 array, Count = totalSuper * 2^b)
-> align64
[ Region 2: BlockScales ] (float16 array, Count = totalBlocks)
-> align64
[ Region 3: Indices ] (packed unsigned b-bit, totalBlocks * (32*b/8) bytes)
```

Reconstruction: `w = BlockScale * Codebook[idx]` (codebook selected by the element's super-block).
Files containing `DTypeUQ*` MUST set `FlagTensorDataAligned64`, like q*/k*.

#### Family gq* (Group, v1.2)

Symmetric scalar quantization with one scale per group of G columns (G = 32, 64 or 128) and b-bit codes
(b = 2..8). It stores GSQ output and compressed-tensors "pack-quantized" symmetric checkpoints without
re-quantizing.

Let groupsPerRow = ceil(cols / G).

```
[ Region 1: GroupScales ] (bfloat16 array, Count = rows * groupsPerRow)
-> align64
[ Region 2: QuantData ] (packed; per row, blocksPerRow blocks of 32 codes, 4*b bytes each)
```

Codes are b-bit two's complement over the full range [-2^(b-1), 2^(b-1)-1], packed LSB first within each block of
32 (same packing as k*). Codes past cols in a row's final block are zero.

Reconstruction: `w = GroupScale[row, col / G] * code`.

The QuantRecord for a gq* tensor has BlockSize = G and SuperSize = 0. Files containing `DTypeGQ*` MUST set
`FlagTensorDataAligned64`.

#### Family nq4 (Table, v1.4)

Non-uniform 4-bit quantization: each weight is an unsigned 4-bit index into the fixed table `NQ4Levels`, times one
bf16 scale per group of G columns (G = 32, 64 or 128). The table is part of the format and never stored:

```
NQ4Levels = [-127, -104, -83, -65, -49, -35, -22, -10, 1, 13, 25, 38, 53, 69, 89, 113]
```

These are the levels of llama.cpp's IQ4_NL type. The region layout is gq4's:

```
[ Region 1: GroupScales ] (bfloat16 array, Count = rows * groupsPerRow)
-> align64
[ Region 2: Indices ] (per row, blocksPerRow blocks of 32 indices, 16 bytes each)
```

Index `2i` of a block is the low nibble of byte `i`, index `2i + 1` the high nibble. Indices past cols select the
level nearest zero (index 8). Group scales may be negative, which mirrors the asymmetric table.

Reconstruction: `w = GroupScale[row, col / G] * NQ4Levels[index]`.

The QuantRecord for an nq4 tensor has BlockSize = G and SuperSize = 0.

#### Family tq (Ternary, v1.4)

Ternary quantization: each weight is -1, 0 or +1 times one bf16 scale per group of G columns (G = 64, 128 or 256).
Codes are packed five to a byte in base 3 inside super-blocks of 256 columns.

Let groupsPerRow = ceil(cols / G) and superBlocksPerRow = ceil(cols / 256).

```
[ Region 1: GroupScales ] (bfloat16 array, Count = rows * groupsPerRow)
-> align64
[ Region 2: SuperBlocks ] (per row, superBlocksPerRow super-blocks of 52 bytes each)
```

Element `e` (0..255) of a super-block is base-3 digit `e % 5` of byte `e / 5`, stored as `code + 1`, so its code is
`((byte / 3^(e % 5)) % 3) - 1`. Bytes 0..50 hold five codes each and byte 51 holds element 255 alone. Writers emit
bytes no greater than 242 and write code 0 for elements past cols; readers apply the digit formula to any byte, so
decoding is total and deterministic.

Reconstruction: `w = GroupScale[row, col / G] * code`.

The QuantRecord for a tq tensor has BlockSize = G and SuperSize = 256.

### 5) Bit Packing

General rules:

- Byte order: little-endian.
- Fill order: LSB first (bit 0 filled before bit 7).

Packing by bit width:

- k2 (2-bit): 4 items per byte.
  - [ item3 (bits 6-7) | item2 (4-5) | item1 (2-3) | item0 (0-1) ]
- k3 (3-bit): tight stream, 32 items in 12 bytes. Pack contiguous 3-bit chunks.
- k4 / q4 / int4 (4-bit): 2 items per byte.
  - item0 = low nibble (bits 0-3), item1 = high nibble (bits 4-7)
- k6 (6-bit): tight stream, 4 items in 3 bytes (24 bits total).
- uq* (b-bit): tight stream, unsigned, LSB first (e.g. uq4: 2 indices per byte, item0 = low nibble).
- nq4 (4-bit): 2 unsigned indices per byte, item0 = low nibble.
- tq (ternary): five base-3 digits per byte inside 52-byte super-blocks, as defined in the tq family above.

For symmetric weights (q* and k*), quantized values are two's-complement signed integers within the bit width, and Z is
always 0. Readers MUST decode the full range, including the most-negative code (for example, 4-bit codes span [-8, 7]).
Writers may use the most-negative code for widths below 8 bits; 8-bit writers keep codes in [-127, 127]. Block scales in
q* may be negative. Files written before this clarification never used the most-negative code, so they decode unchanged.
uq* indices are unsigned codebook indices, not signed values.

### 6) Reconstruction Formulas

Symmetric weights (q*, k*):

```
w = S_block * q_val
```

For k*:

```
S_block = S_super * (u6_subscale / 32.0)
w = S_block * q_val
```

For uq* (v1.1): `w = S_block * codebook_super[idx]`, where `codebook_super` is the f16 codebook of
the element's super-block and `idx` is the unsigned b-bit index.

For gq* (v1.2): `w = S_group * q_val`, where `S_group` is the bf16 scale of the element's group of G columns.

For nq4 (v1.4): `w = S_group * NQ4Levels[idx]`, with `idx` the unsigned 4-bit index.

For tq (v1.4): `w = S_group * code`, with `code` in {-1, 0, 1}.

For aq4 (v1.6): `w = (q + O_group) * S_group`; for aq4m (v1.6): `w = q * S_group + M_group`. `q` is the unsigned
4-bit code and `S`, `O`, `M` are the f16 scale, fractional offset and minimum of the element's group.

Asymmetric activations (int*):

```
x = S_global * (q_val - Z_global)
```

### 7) Invariants

1. For each row, if cols is not a multiple of 32, QuantData is padded with zeros to the next block boundary within that row,
   except where a family defines its own padding value (nq4 pads with index 8, tq with code 0).
2. Offsets are derived at runtime using 64-byte alignment:
   OffsetN = (OffsetN-1 + SizeN-1 + 63) & ^63
3. If DomainWeights and method is int*, the Zero field is omitted from the payload (Z is assumed 0).
4. QuantRecord reserved bytes must be zero.
