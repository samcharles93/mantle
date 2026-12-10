#!/usr/bin/env python3
"""Add Qwen4's prediction block (`mtp.*`) to the tiny reference checkpoint.

The block shares the target's token tables, so it carries no embedding and no
output projection: what it adds is the two norms and two projections that mix
the next token's embedding with the trunk's residual, one full-attention QSA
block, and the mixer that reduces the block's streams before the shared head.

The values do not need to predict anything: this fixture exists to pin the
names, the shapes and the load path. The block's own arithmetic is gated
against the reference graph, not against this directory.

Run from the repository root, then repack:

    python3 oracle/qwen4_moe/gen_mtp.py
    mantle pack oracle/qwen4_moe/tiny-model -o oracle/qwen4_moe/tiny-model/tiny.mcf
"""

import json
import struct
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
MODEL = HERE / "tiny-model"
SEED = 4321

# Suffixes the block shares with a decoder layer, copied verbatim so the
# generator stays independent of the geometry.
BLOCK_SUFFIXES = [
    "attn_hyper_connection.block_inject_weight.weight",
    "attn_hyper_connection.hc_norm.weight",
    "attn_hyper_connection.input_mix_weight_down.weight",
    "attn_hyper_connection.input_mix_weight_up.weight",
    "mlp.experts.down_proj",
    "mlp.experts.gate_up_proj",
    "mlp.gate.weight",
    "mlp.shared_expert.down_proj.weight",
    "mlp.shared_expert.gate_proj.weight",
    "mlp.shared_expert.up_proj.weight",
    "mlp.shared_expert_gate.weight",
    "mlp_hyper_connection.block_inject_weight.weight",
    "mlp_hyper_connection.hc_norm.weight",
    "mlp_hyper_connection.input_mix_weight_down.weight",
    "mlp_hyper_connection.input_mix_weight_up.weight",
    "self_attn.indexer.index_qk_proj.weight",
    "self_attn.indexer.k_layernorm.weight",
    "self_attn.indexer.q_layernorm.weight",
    "self_attn.k_norm.weight",
    "self_attn.k_proj.weight",
    "self_attn.o_proj.weight",
    "self_attn.q_norm.weight",
    "self_attn.q_proj.weight",
    "self_attn.v_proj.weight",
]
HEAD_SUFFIXES = ["hc_norm.weight", "input_mix_weight_down.weight", "input_mix_weight_up.weight"]


def read_safetensors(path):
    with open(path, "rb") as handle:
        header_len = struct.unpack("<Q", handle.read(8))[0]
        header = json.loads(handle.read(header_len))
        blob = handle.read()
    tensors = {}
    metadata = header.pop("__metadata__", {"format": "pt"})
    for name, info in header.items():
        start, end = info["data_offsets"]
        dtype = np.float32 if info["dtype"] == "F32" else np.int64
        tensors[name] = np.frombuffer(blob[start:end], dtype=dtype).reshape(info["shape"]).copy()
    return tensors, metadata


def write_safetensors(path, tensors, metadata):
    dtypes = {np.dtype(np.float32): "F32", np.dtype(np.int64): "I64"}
    header = {"__metadata__": metadata}
    offset = 0
    payload = []
    for name in sorted(tensors):
        array = tensors[name]
        if array.dtype not in dtypes:
            raise SystemExit(f"{name} is {array.dtype}, which this writer does not encode")
        raw = array.tobytes()
        header[name] = {
            "dtype": dtypes[array.dtype],
            "shape": list(array.shape),
            "data_offsets": [offset, offset + len(raw)],
        }
        offset += len(raw)
        payload.append(raw)
    encoded = json.dumps(header, separators=(",", ":")).encode()
    with open(path, "wb") as handle:
        handle.write(struct.pack("<Q", len(encoded)))
        handle.write(encoded)
        for raw in payload:
            handle.write(raw)


def main():
    config = json.loads((MODEL / "config.json").read_text())
    text = config.setdefault("text_config", {})
    # The published checkpoint spells the count `mtp_num_hidden_layers` inside
    # the text config and names the block's type `full_attention`; the loader
    # aliases the first and normalises the second.
    text["mtp_num_hidden_layers"] = 1
    text["num_mtp_layers"] = 1
    text["mtp_use_dedicated_embeddings"] = False
    text["mtp"] = {
        "hybrid": True,
        "layer_types": ["full_attention"],
        "num_hidden_layers": 1,
        "mtp_use_hidden_state_from_layer": None,
        "rope_theta": 10_000_000,
    }
    (MODEL / "config.json").write_text(json.dumps(config, indent=2) + "\n")

    tensors, metadata = read_safetensors(MODEL / "model.safetensors")
    hidden = text["hidden_size"]
    streams = text["hc_count"]
    source = f"model.language_model.layers.{len(text['layer_types']) - 1}."

    for suffix in BLOCK_SUFFIXES:
        tensors[f"mtp.layers.0.{suffix}"] = tensors[source + suffix].copy()
    for suffix in HEAD_SUFFIXES:
        tensors[f"mtp.hyper_connection_mixer.{suffix}"] = tensors[
            f"model.language_model.hyper_connection_mixer.{suffix}"
        ].copy()

    rng = np.random.default_rng(SEED)
    tensors["mtp.pre_fc_norm_embedding.weight"] = np.zeros(hidden, dtype=np.float32)
    tensors["mtp.pre_fc_norm_hidden.weight"] = np.zeros(streams * hidden, dtype=np.float32)
    scale = np.float32(1.0 / np.sqrt(hidden))
    tensors["mtp.fc_embedding.weight"] = (
        rng.standard_normal((hidden, hidden), dtype=np.float32) * scale
    )
    tensors["mtp.fc_hidden.weight"] = (
        rng.standard_normal((hidden, hidden), dtype=np.float32) * scale
    )

    write_safetensors(MODEL / "model.safetensors", tensors, metadata)
    print(f"wrote {len(tensors)} tensors to {MODEL / 'model.safetensors'}")


if __name__ == "__main__":
    main()
