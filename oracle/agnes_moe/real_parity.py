#!/usr/bin/env python3
"""Layer-major float32 reference driver for Agnes-3.1-Flash (`agnes_moe`).

Materialises one decoder layer at a time in `torch.float32` on CPU from the
HF checkpoint's safetensors shards, keeping the 41 GiB sharded PLE n-gram table
behind mmap-ed safetensors slices so the 127 GB BF16 model runs on a 64 GiB host.

Uses the checkpoint's own `configuration_agnes_moe.py` and `modeling_agnes_moe.py`.

Prove the driver against `tiny.json` first:

    /work/models/ref-venv-qwen35/bin/python oracle/agnes_moe/real_parity.py --tiny

Generate the published checkpoint reference:

    /work/models/ref-venv-qwen35/bin/python oracle/agnes_moe/real_parity.py
"""

from __future__ import annotations

import argparse
import gc
import importlib.util
import json
import os
import sys
import types
from pathlib import Path

import torch
import torch.nn as nn
import transformers
from safetensors import safe_open

MODEL_DIR = Path("/work/models/hf_repos/Agnes-3.1-Flash")
TINY_DIR = Path(__file__).with_name("tiny-model")
TINY_JSON = Path(__file__).with_name("tiny.json")
OUT_JSON = (
    Path(os.environ.get("MANTLE_MCF_DIR", "/work/models/mcf"))
    / "Agnes-3.1-Flash.real_greedy.json"
)

# "The capital of France is" (exact Agnes-3.1-Flash BPE ids).
DEFAULT_IDS = [760, 6511, 314, 9338, 369]
TOP_LOGITS = 16
TINY_TOL = 1e-6


def load_agnes_modules(repo_dir: Path):
    pkg_name = "_agnes_moe_real_ref"
    if pkg_name in sys.modules:
        return (
            sys.modules[f"{pkg_name}.configuration_agnes_moe"],
            sys.modules[f"{pkg_name}.modeling_agnes_moe"],
        )
    pkg = types.ModuleType(pkg_name)
    pkg.__path__ = [str(repo_dir)]
    sys.modules[pkg_name] = pkg

    cfg_spec = importlib.util.spec_from_file_location(
        f"{pkg_name}.configuration_agnes_moe", repo_dir / "configuration_agnes_moe.py"
    )
    cfg_mod = importlib.util.module_from_spec(cfg_spec)
    sys.modules[cfg_spec.name] = cfg_mod
    cfg_spec.loader.exec_module(cfg_mod)

    mod_spec = importlib.util.spec_from_file_location(
        f"{pkg_name}.modeling_agnes_moe", repo_dir / "modeling_agnes_moe.py"
    )
    mod = importlib.util.module_from_spec(mod_spec)
    sys.modules[mod_spec.name] = mod
    mod_spec.loader.exec_module(mod)
    return cfg_mod, mod


class ShardStore:
    def __init__(self, model_dir: Path):
        self.model_dir = model_dir
        index_path = model_dir / "model.safetensors.index.json"
        if index_path.exists():
            index = json.loads(index_path.read_text(encoding="utf-8"))
            self.weight_map: dict[str, str] = index["weight_map"]
            files = sorted(set(self.weight_map.values()))
        else:
            single = "model.safetensors"
            with safe_open(model_dir / single, framework="pt", device="cpu") as f:
                self.weight_map = {k: single for k in f.keys()}
            files = [single]
        self.handles = {
            fname: safe_open(model_dir / fname, framework="pt", device="cpu")
            for fname in files
        }

    def load_tensor(self, key: str) -> torch.Tensor:
        tensor = self.handles[self.weight_map[key]].get_tensor(key)
        return tensor.to(torch.float32) if tensor.is_floating_point() else tensor

    def get_slice(self, key: str):
        return self.handles[self.weight_map[key]].get_slice(key)


class ShardedMmapEmbedding(nn.Module):
    def __init__(self, store: ShardStore, prefix: str, split_parts: int, head_dim: int):
        super().__init__()
        self.slices = [
            store.get_slice(f"{prefix}shard_{idx}.weight") for idx in range(split_parts)
        ]
        self.shard_rows = self.slices[0].get_shape()[0]
        self.head_dim = head_dim
        self.weight = nn.Parameter(torch.empty(0, dtype=torch.float32), requires_grad=False)

    def forward(self, ids: torch.Tensor) -> torch.Tensor:
        flat = ids.reshape(-1).tolist()
        rows = [
            self.slices[row_id // self.shard_rows][row_id % self.shard_rows].to(torch.float32)
            for row_id in flat
        ]
        return torch.stack(rows, dim=0).view(*ids.shape, self.head_dim)


def assign_tensor(root: nn.Module, path: str, tensor: torch.Tensor) -> None:
    parts = path.split(".")
    mod = root
    for part in parts[:-1]:
        mod = getattr(mod, part)
    leaf = parts[-1]
    if leaf in mod._parameters:
        mod._parameters[leaf] = nn.Parameter(tensor, requires_grad=False)
    elif leaf in mod._buffers:
        mod._buffers[leaf] = tensor
    else:
        raise KeyError(f"unexpected leaf {path}")


def materialize_prefix(root: nn.Module, store: ShardStore, prefix: str) -> None:
    for key in store.weight_map:
        if key == prefix or key.startswith(prefix + "."):
            assign_tensor(root, key, store.load_tensor(key))


def materialize_layer(root: nn.Module, layer: nn.Module, layer_idx: int, store: ShardStore, split_parts: int) -> None:
    layer_prefix = f"model.language_model.layers.{layer_idx}."
    ngram_prefix = f"{layer_prefix}ple.ple_embedding.ngram_embedding."
    for key in store.weight_map:
        if key.startswith(layer_prefix) and not key.startswith(ngram_prefix):
            assign_tensor(root, key, store.load_tensor(key))
    if layer.ple is not None:
        head_dim = layer.ple.ple_embedding.ngram_embedding.embedding_dim
        layer.ple.ple_embedding.ngram_embedding = ShardedMmapEmbedding(
            store, ngram_prefix, split_parts, head_dim
        )


def run_layer_major(model_dir: Path, code_dir: Path, token_ids: list[int], verbose: bool = True) -> dict:
    cfg_mod, mod = load_agnes_modules(code_dir)
    torch.set_grad_enabled(False)
    torch.use_deterministic_algorithms(True)

    cfg = cfg_mod.AgnesMoeConfig.from_pretrained(model_dir)
    cfg._attn_implementation = "eager"
    text_cfg = cfg.text_config
    store = ShardStore(model_dir)

    with torch.device("meta"):
        model = mod.AgnesMoeForConditionalGeneration(cfg)
    model.eval()
    text = model.model.language_model

    input_ids = torch.tensor([token_ids], dtype=torch.long)
    seq_len = input_ids.shape[1]

    materialize_prefix(model, store, "model.language_model.embed_tokens")
    inputs_embeds = text.embed_tokens(input_ids)
    text.embed_tokens.to("meta")
    gc.collect()

    position_ids = torch.arange(seq_len, dtype=torch.long).view(1, 1, -1).expand(3, 1, -1)
    rotary_emb = mod.AgnesMoeTextRotaryEmbedding(config=text_cfg).to(torch.float32)
    position_embeddings = rotary_emb(inputs_embeds, position_ids)

    mask_kwargs = {
        "config": text_cfg,
        "inputs_embeds": inputs_embeds,
        "attention_mask": None,
        "cache": None,
    }
    causal_mask_mapping = {
        "indexed_attention": mod.create_compression_mask(**mask_kwargs),
        "linear_attention": mod.create_recurrent_attention_mask(**mask_kwargs),
    }
    conv_mask = causal_mask_mapping.get("linear_attention")
    ple_input_ids = input_ids
    if text_cfg.ple_layer_ids and conv_mask is not None:
        eos_token_id = text_cfg.eos_token_id
        eos_token_id = eos_token_id[0] if isinstance(eos_token_id, list) else eos_token_id
        ple_input_ids = torch.where(conv_mask.bool(), ple_input_ids, eos_token_id)

    hidden_states = inputs_embeds.repeat(1, 1, text_cfg.hc_count)
    del inputs_embeds

    layer_outputs: list[list[float]] = []
    router_captures: list[dict] = []

    for layer_idx, decoder_layer in enumerate(text.layers):
        materialize_layer(model, decoder_layer, layer_idx, store, text_cfg.split_ngram_parts)
        router_state: dict = {}

        def router_hook(module, args, output):
            router_logits, router_weights, router_indices = output
            probs = torch.softmax(router_logits[-1].to(torch.float32), dim=-1)
            sorted_probs, _ = torch.sort(probs, descending=True)
            top_k = module.top_k
            gap = float((sorted_probs[top_k - 1] - sorted_probs[top_k]).item())
            router_state["indices"] = [int(x) for x in router_indices[-1].tolist()]
            router_state["weights"] = [float(x) for x in router_weights[-1].tolist()]
            router_state["gap"] = gap

        handle = decoder_layer.mlp.gate.register_forward_hook(router_hook)
        hidden_states = decoder_layer(
            hidden_states,
            position_embeddings=position_embeddings,
            attention_mask=causal_mask_mapping["indexed_attention"],
            conv_mask=conv_mask,
            cache=None,
            ple_input_ids=ple_input_ids,
        )
        handle.remove()

        layer_outputs.append(hidden_states[0, -1].to(torch.float32).tolist())
        router_captures.append(router_state)

        decoder_layer.to("meta")
        if decoder_layer.ple is not None:
            decoder_layer.ple.ple_embedding.ngram_embedding = None
        gc.collect()
        if verbose:
            print(
                f"layer {layer_idx:2d}/{len(text.layers)}: "
                f"l2={hidden_states[0, -1].norm().item():.4f}, "
                f"router top1={router_state['indices'][0]} gap={router_state['gap']:.3e}",
                file=sys.stderr,
                flush=True,
            )

    materialize_prefix(model, store, "model.language_model.hyper_connection_mixer")
    mixed = text.hyper_connection_mixer(hidden_states)
    text.hyper_connection_mixer.to("meta")
    del hidden_states
    gc.collect()

    materialize_prefix(model, store, "lm_head")
    logits = model.lm_head(mixed)[0].to(torch.float32)
    model.lm_head.to("meta")
    del mixed
    gc.collect()

    k = min(TOP_LOGITS, logits.shape[-1])
    positions = []
    for pos in range(seq_len):
        values, indices = torch.topk(logits[pos], k)
        positions.append(
            {
                "argmax": int(indices[0].item()),
                "top_indices": [int(x) for x in indices.tolist()],
                "top_logits": [float(x) for x in values.tolist()],
                "margin": float((values[0] - values[1]).item()),
            }
        )

    return {
        "model": model_dir.name,
        "dtype": "float32",
        "transformers": transformers.__version__,
        "torch": torch.__version__,
        "prompt_ids": list(token_ids),
        "layers": layer_outputs,
        "routers": router_captures,
        "positions": positions,
        "_full_logits": logits,
    }


def verify_tiny() -> None:
    tiny = json.loads(TINY_JSON.read_text(encoding="utf-8"))
    ids = tiny["input_ids"]
    got = run_layer_major(TINY_DIR, MODEL_DIR, ids, verbose=False)

    num_layers = len(tiny["layers"])
    stream_width = len(tiny["layers"][0]) // len(ids)

    worst_layer = 0.0
    for idx in range(num_layers):
        want_last = torch.tensor(tiny["layers"][idx][-stream_width:], dtype=torch.float32)
        got_last = torch.tensor(got["layers"][idx], dtype=torch.float32)
        diff = float((got_last - want_last).abs().max().item())
        worst_layer = max(worst_layer, diff)
        if diff > TINY_TOL:
            raise SystemExit(f"tiny layer {idx} max diff {diff:.3e} > {TINY_TOL}")

    vocab = tiny["config"]["vocab_size"]
    want_logits = torch.tensor(tiny["logits"], dtype=torch.float32).view(len(ids), vocab)
    got_logits = got["_full_logits"]
    logit_diff = float((got_logits - want_logits).abs().max().item())
    if logit_diff > TINY_TOL:
        raise SystemExit(f"tiny logits max diff {logit_diff:.3e} > {TINY_TOL}")

    print(
        f"PASS tiny layer-major proof: max layer diff {worst_layer:.3e}, "
        f"max logits diff {logit_diff:.3e} (tol {TINY_TOL:.1e})"
    )


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--tiny", action="store_true", help="prove driver on tiny-model vs tiny.json")
    parser.add_argument("--ids", type=str, default="", help="comma-separated token ids")
    parser.add_argument("--out", type=Path, default=OUT_JSON, help="output JSON path")
    args = parser.parse_args()

    if args.tiny:
        verify_tiny()
        return

    ids = [int(x) for x in args.ids.split(",") if x.strip()] if args.ids else DEFAULT_IDS
    result = run_layer_major(MODEL_DIR, MODEL_DIR, ids, verbose=True)
    result.pop("_full_logits", None)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    print(f"wrote {args.out} ({args.out.stat().st_size} bytes)", file=sys.stderr)


if __name__ == "__main__":
    main()
