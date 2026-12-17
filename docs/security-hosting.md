# Hosting MCF Containers Safely on Hugging Face and External Registries

MCF is a pure-data container format (no pickle, no executable bytecode, no
implicit runtime hooks). When publishing or consuming `.mcf` files through
untrusted registries (Hugging Face Hub, OCI registries, S3 mirrors, or
community quant repositories), follow this workflow to prevent tampering,
supply-chain substitution, and template/metadata poisoning.

## 1. Publishing Workflow (Hugging Face Hub & External Registries)

1. **Pack with upstream provenance pinned to a commit SHA** (never floating `main`):

   ```bash
   mantle pack ./Qwen3-8B ./out/Qwen3-8B.mcf \
     --source-repo Qwen/Qwen3-8B \
     --source-rev <40-char-hf-commit-sha>
   ```

   `mantle pack` and `mantle quantize` automatically embed a deterministic,
   unsigned `0x0108 AuxData` section containing `integrity.v1` (BLAKE3 header
   binding, per-section digests, and 16 MiB chunked `TensorData` digests) and
   `provenance.v1` (including `chat_template_sha256`).

2. **Generate a publisher key with OpenSSL once and sign detached**:

   ```bash
   openssl genpkey -algorithm ED25519 -out ~/.config/mantle/publisher.pem
   chmod 600 ~/.config/mantle/publisher.pem
   openssl pkey -in ~/.config/mantle/publisher.pem -pubout -out ~/.config/mantle/publisher.pub.pem
   mantle sign ./out/Qwen3-8B.k4.mcf --key ~/.config/mantle/publisher.pem
   ```

   This writes `./out/Qwen3-8B.k4.mcf.sig.json` binding the publisher's Ed25519
   key to both:
   - `root_digest` (`blake3:...` from `integrity.v1`), and
   - `file_sha256` (matching Hugging Face Git-LFS / Xet OIDs and `sha256sum`).

   Because the signature is detached, re-signing or adding third-party
   attestations never mutates the `.mcf` blob or invalidates LFS/Xet deduplication.

3. **Upload alongside the container**:
   - **Hugging Face Hub**: upload `<model>.mcf`, `<model>.mcf.sig.json`, and
     publish your `publisher.pub.pem` key (or key hex) in your org README / security
     policy. For keyless OIDC provenance, also attach an OpenSSF Model Signing
     (OMS) / Sigstore bundle over the same `file_sha256`.
   - **OCI Registries (ORAS / GHCR / Harbor)**: push `.mcf` as an OCI artifact
     (`application/vnd.mantle.mcf.v1+binary`) pinned by `sha256:<digest>` and
     attach `.mcf.sig.json` or Cosign/Sigstore referrers to that digest.

## 2. Consuming & Verifying Untrusted Containers

- **Full offline verification before first use**:

  ```bash
  mantle verify ./Qwen3-8B.k4.mcf --sha256 --audit-template --key ./publisher.pub.pem
  ```

  Machine-readable CI / registry scanner mode:

  ```bash
  mantle verify ./Qwen3-8B.k4.mcf --require-integrity --key ./publisher.pub.pem --json
  ```

- **Zero-inference-overhead checks during `mantle run`**:
  - Default (`--verify auto`): checks structural invariants, header binding,
    and every metadata section (`config.json`, `tokenizer.json`,
    `tokenizer_config.json` / `chat_template`, `TensorIndex`, `QuantInfo`) in
    under 2 ms before loading weights. Zero cost in inference kernels.
  - Full weight verification (`--verify full`): additionally verifies every
    16 MiB `TensorData` chunk in parallel across CPU cores via BLAKE3 SIMD
    before inference starts.
  - Signature enforcement (`--verify-key <pub>`): requires full integrity
    verification plus a valid Ed25519 signature matching the trusted public key.

## 3. Hub Scanner / Range-Request Validation

External registries (such as a Hugging Face Hub scanner) can validate `.mcf`
structural safety without downloading gigabytes of weights:

1. Range-read bytes `0..40` (fixed header; verify magic `MCF\0`, `major == 1`,
   `header_size == 40`, `file_size == Content-Length`, `section_count <= 4096`).
2. Range-read `[section_dir_offset, section_dir_offset + 24 * section_count)`
   and verify unique section types, 8-byte alignment, and non-overlapping spans.
3. Range-read metadata sections (`HF_CONFIG_JSON`, `TOKENIZER_CONFIG_JSON`,
   `TENSOR_INDEX`, `QUANT_INFO`, `AUX_DATA`) with size caps to audit the
   `chat_template`, tensor bounds, and `integrity.v1` / `provenance.v1`.

## 4. Security Contract for Future `mantle pull` (ADR-014)

When implementing `mantle pull` via `curl`:
- Enforce `--proto '=https' --tlsv1.2`.
- Never forward `HF_TOKEN` across cross-origin redirects (never use `--location-trusted`).
- Always pin or print the resolved 40-char commit SHA.
- Download into a `0700` staging directory, verify LFS/Xet SHA-256 and run
  `verify_container(..., VerifyMode::Full)` before atomically renaming into
  `models_dir` (preventing concurrent `mmap` readers from seeing half-written files).
