"""Deterministic F32 fixtures; full-sequence reference, no recurrent cache."""

import argparse
import json
import math
from pathlib import Path
import random
import struct
import subprocess


ROOT = Path(__file__).parent
TOKENS = [3, 11, 4, 1, 3, 5, 10]
H, INNER, HEADS, GROUPS, STATE, KERNEL = 8, 16, 4, 2, 3, 3
CHANNELS = INNER + 2 * GROUPS * STATE
VOCAB, FF, SHARED, EXPERTS = 17, 6, 10, 3
EPS = 1e-5


def tensors(falcon):
    rng = random.Random(1771)
    weights = {}

    def add(name, *shape, center=0, scale=0.35):
        data = [center + rng.uniform(-scale, scale) for _ in range(math.prod(shape))]
        raw = struct.pack(f"<{len(data)}f", *data)
        weights[name] = (shape, struct.unpack(f"<{len(data)}f", raw))

    add("model.embed_tokens.weight", VOCAB, H)
    add("lm_head.weight", VOCAB, H)
    add("model." + ("final_layernorm" if falcon else "norm") + ".weight", H, center=1)
    for i in range(2 if falcon else 3):
        p = f"model.layers.{i}."
        add(p + "input_layernorm.weight", H, center=1)
        add(p + ("pre_ff_layernorm" if falcon else "post_attention_layernorm") + ".weight", H, center=1)
        if falcon or i != 1:
            m = p + "mamba."
            add(m + "in_proj.weight", INNER + CHANNELS + HEADS, H)
            add(m + "out_proj.weight", H, INNER)
            add(m + "conv1d.weight", CHANNELS, 1, KERNEL, scale=0.75)
            add(m + "conv1d.bias", CHANNELS)
            add(m + "A_log", HEADS)
            add(m + "D", HEADS, center=0.6)
            add(m + "dt_bias", HEADS, center=-0.3)
            add(m + "norm.weight", INNER, center=1)
        if falcon or i == 1:
            for proj in "qkvo":
                add(p + f"self_attn.{proj}_proj.weight", H if proj in "qo" else H // 2, H)
        if falcon:
            for proj in ("gate", "up"):
                add(p + f"feed_forward.{proj}_proj.weight", FF, H)
            add(p + "feed_forward.down_proj.weight", H, FF)
        else:
            add(p + "shared_mlp.input_linear.weight", 2 * SHARED, H)
            add(p + "shared_mlp.output_linear.weight", H, SHARED)
            add(p + "block_sparse_moe.router.layer.weight", EXPERTS, H)
            add(p + "block_sparse_moe.input_linear.weight", EXPERTS, 2 * FF, H)
            add(p + "block_sparse_moe.output_linear.weight", EXPERTS, H, FF)
    return weights


def dot(a, b):
    return sum(x * y for x, y in zip(a, b, strict=True))


def add(a, b, scale=1):
    return [x + scale * y for x, y in zip(a, b, strict=True)]


def mul(a, scale):
    return [x * scale for x in a]


def silu(x):
    return x / (1 + math.exp(-x))


def softmax(a):
    exps = [math.exp(x - max(a)) for x in a]
    return mul(exps, 1 / sum(exps))


def mixer(x, cfg, vec, linear):
    """Expand SSD as a causal lower-triangular matrix, not a state update."""
    mult = cfg.get("ssm_multipliers", [1] * 5)
    proj = [linear("in_proj", mul(row, cfg.get("ssm_in_multiplier", 1))) for row in x]
    xbc = [row[INNER:-HEADS] for row in proj]
    conv = vec("conv1d.weight")
    bias = vec("conv1d.bias")
    scales = [mult[1]] * INNER + [mult[2]] * (GROUPS * STATE) + [mult[3]] * (GROUPS * STATE)
    activated = [[silu(bias[c] + scales[c] * sum(
        xbc[t - j][c] * conv[(c + 1) * KERNEL - 1 - j] for j in range(min(t + 1, KERNEL))
    )) for c in range(CHANNELS)] for t in range(len(x))]
    dt = [[math.log1p(math.exp(row[-HEADS + h] * mult[4] + vec("dt_bias")[h]))
           for h in range(HEADS)] for row in proj]
    y = []
    for t, row in enumerate(activated):
        out = []
        for h in range(HEADS):
            b = INNER + h * GROUPS // HEADS * STATE
            c = b + GROUPS * STATE
            kernel = [dt[s][h] * dot(activated[s][b:b + STATE], row[c:c + STATE]) *
                      math.exp(-math.exp(vec("A_log")[h]) * sum(step[h] for step in dt[s + 1:t + 1]))
                      for s in range(t + 1)]
            for d in range(h * INNER // HEADS, (h + 1) * INNER // HEADS):
                out.append(row[d] * vec("D")[h] + dot(kernel, [r[d] for r in activated[:t + 1]]))
        gates = [silu(z * mult[0]) for z in proj[t][:INNER]]
        if not cfg.get("mamba_norm_before_gate"):
            out = [a * g for a, g in zip(out, gates)]
        if cfg.get("mamba_rms_norm", True):
            width = INNER // GROUPS if cfg["model_type"] == "falcon_h1" else INNER
            out = [v for j in range(0, INNER, width)
                   for v in rms(out[j:j + width], vec("norm.weight")[j:j + width])]
        if cfg.get("mamba_norm_before_gate"):
            out = [a * g for a, g in zip(out, gates)]
        y.append(mul(linear("out_proj", out), cfg.get("ssm_out_multiplier", 1)))
    return y


def rms(x, w):
    return mul([a * b for a, b in zip(x, w)], (dot(x, x) / len(x) + EPS) ** -0.5)


def attention(x, cfg, linear):
    def rotate(row, t):
        if cfg["model_type"] != "falcon_h1":
            return row
        rotated = row.copy()
        for i in range(0, len(row), 4):
            for j in range(2):
                angle = t / (cfg["rope_theta"] ** (j / 2))
                c, s = math.cos(angle), math.sin(angle)
                a, b = row[i + j], row[i + j + 2]
                rotated[i + j], rotated[i + j + 2] = a * c - b * s, a * s + b * c
        return rotated

    qkv = []
    for t, row in enumerate(x):
        row = mul(row, cfg.get("attention_in_multiplier", 1))
        q, k, v = [linear(p + "_proj", row) for p in "qkv"]
        qkv.append((rotate(q, t), rotate(mul(k, cfg.get("key_multiplier", 1)), t), v))
    results = []
    for t, (q, _, _) in enumerate(qkv):
        past = qkv[:t + 1]
        out = []
        for head in (q[:4], q[4:]):
            scores = softmax([dot(head, k) * cfg.get("attention_multiplier", 0.5) for _, k, _ in past])
            out.extend(dot(scores, column) for column in zip(*(v for _, _, v in past)))
        results.append(mul(linear("o_proj", out), cfg.get("attention_out_multiplier", 1)))
    return results


def reference(cfg, weights):
    falcon = cfg["model_type"] == "falcon_h1"
    prefix = ""

    def vec(name):
        return weights[prefix + name][1]

    def linear(name, x, expert=0):
        shape, data = weights[prefix + name + ".weight"]
        rows, cols = shape[-2:]
        base = expert * rows * cols
        return [dot(data[i:i + cols], x) for i in range(base, base + rows * cols, cols)]

    def ffn(x):
        if falcon:
            gate, down = cfg["mlp_multipliers"]
            a, b = linear("feed_forward.gate_proj", x), linear("feed_forward.up_proj", x)
            return mul(linear("feed_forward.down_proj", [silu(v * gate) * u for v, u in zip(a, b)]), down)

        def expert(name, i):
            ab = linear(name + ".input_linear", x, i)
            n = len(ab) // 2
            return linear(name + ".output_linear", [silu(a) * b for a, b in zip(ab[:n], ab[n:])], i)

        out = expert("shared_mlp", 0)
        if cfg["num_local_experts"]:
            scores = linear("block_sparse_moe.router.layer", x)
            top = sorted(range(EXPERTS), key=scores.__getitem__, reverse=True)[:cfg["num_experts_per_tok"]]
            for i, prob in zip(top, softmax([scores[i] for i in top])):
                out = add(out, expert("block_sparse_moe", i), prob)
        return out

    emb = vec("model.embed_tokens.weight")
    x = [mul(emb[t * H:(t + 1) * H], cfg["embedding_multiplier"]) for t in TOKENS]
    hidden = []
    for i in range(cfg["num_hidden_layers"]):
        p = f"model.layers.{i}."
        prefix = p
        norm = [rms(row, vec("input_layernorm.weight")) for row in x]
        branches = []
        if falcon or cfg["layer_types"][i] == "mamba":
            prefix = p + "mamba."
            branches.append(mixer(norm, cfg, vec, linear))
        if falcon or cfg["layer_types"][i] == "attention":
            prefix = p + "self_attn."
            branches.append(attention(norm, cfg, linear))
        prefix = p
        scale = cfg.get("residual_multiplier", 1)
        for branch in branches:
            x = [add(a, b, scale) for a, b in zip(x, branch)]
        norm = vec(("pre_ff_layernorm" if falcon else "post_attention_layernorm") + ".weight")
        x = [add(row, ffn(rms(row, norm)), scale) for row in x]
        hidden.append(x)
    prefix = ""
    norm = vec("model." + ("final_layernorm" if falcon else "norm") + ".weight")
    scale = cfg.get("lm_head_multiplier", 1) / cfg.get("logits_scaling", 1)
    return dict(tokens=TOKENS, hidden=hidden, logits=[mul(linear("lm_head", rms(row, norm)), scale) for row in x])


def generate(mantle, falcon):
    arch = "falcon_h1" if falcon else "granitemoehybrid"
    cfg = dict(model_type=arch, vocab_size=VOCAB, hidden_size=H, num_attention_heads=2,
               num_key_value_heads=1, num_hidden_layers=2 if falcon else 3, intermediate_size=FF,
               max_position_embeddings=64, rms_norm_eps=EPS, hidden_act="silu", tie_word_embeddings=False,
               mamba_n_heads=HEADS, mamba_d_head=INNER // HEADS, mamba_n_groups=GROUPS,
               mamba_d_state=STATE, mamba_d_conv=KERNEL, mamba_expand=2, mamba_conv_bias=True,
               mamba_chunk_size=8, embedding_multiplier=1.3)
    if falcon:
        cfg.update(mamba_rms_norm=True, mamba_norm_before_gate=True, mamba_d_ssm=INNER,
                   rope_theta=20000.0, key_multiplier=0.7, attention_in_multiplier=1.1,
                   attention_out_multiplier=0.9, ssm_in_multiplier=1.2, ssm_out_multiplier=0.8,
                   ssm_multipliers=[0.7, 1.4, 1.2, 0.85, 1.5], mlp_multipliers=[1.7, 0.6],
                   lm_head_multiplier=1.25)
    else:
        cfg.update(layer_types=["mamba", "attention", "mamba"], num_local_experts=EXPERTS,
                   num_experts_per_tok=2, shared_intermediate_size=SHARED, attention_multiplier=0.4,
                   residual_multiplier=0.75, logits_scaling=1.5, position_embedding_type=None)
    weights = tensors(falcon)
    expected = reference(cfg, weights)
    variant = dict(mamba_rms_norm=False) if falcon else dict(num_local_experts=0)
    expected["variant_logits"] = reference({**cfg, **variant}, weights)["logits"]
    (ROOT / f"{arch}.json").write_text(json.dumps(expected, indent=2) + "\n", encoding="utf-8")

    header = {}
    data = bytearray()
    for name, (shape, values) in weights.items():
        start = len(data)
        data.extend(struct.pack(f"<{len(values)}f", *values))
        header[name] = dict(dtype="F32", shape=shape, data_offsets=[start, len(data)])
    raw = json.dumps(header).encode()
    raw += b" " * (-len(raw) % 8)
    source = ROOT / f"{arch}-source"
    source.mkdir()
    config_path, model_path = source / "config.json", source / "model.safetensors"
    try:
        config_path.write_text(json.dumps(cfg), encoding="utf-8")
        model_path.write_bytes(struct.pack("<Q", len(raw)) + raw + data)
        subprocess.run([mantle, "pack", "--input", source, "--output", ROOT / f"{arch}.mcf"], check=True)
    finally:
        config_path.unlink(missing_ok=True)
        model_path.unlink(missing_ok=True)
        source.rmdir()


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--mantle", default="mantle")
    args = parser.parse_args()
    for parallel in (True, False):
        generate(args.mantle, parallel)
