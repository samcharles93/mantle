#!/usr/bin/env python3
"""Generate a tiny deterministic Muse Glimmer 1.5 oracle fixture (tiny.mcf + tiny.json)."""

import json
import pathlib
import subprocess
import tempfile

import torch
from safetensors.torch import save_file
from transformers import MuseGlimmerConfig, MuseGlimmerForConditionalGeneration, MuseGlimmerTextConfig, MuseGlimmerVisionConfig

OUT_DIR = pathlib.Path(__file__).resolve().parent
REPO_ROOT = OUT_DIR.parent.parent


def main() -> None:
    torch.manual_seed(42)

    text_cfg = MuseGlimmerTextConfig(
        vocab_size=64,
        hidden_size=64,
        intermediate_size=288,
        num_hidden_layers=4,
        num_attention_heads=4,
        num_key_value_heads=2,
        head_dim=32,
        hidden_activation="silu",
        max_position_embeddings=256,
        rms_norm_eps=1e-5,
        post_norm_eps=1e-8,
        qk_scale_factor=3.87,
        output_multiplier=0.19611613513818404,
        final_logit_softcapping=20.0,
        tie_word_embeddings=False,
        attention_bias=False,
        sliding_window=4,
        layer_types=[
            "sliding_attention",
            "sliding_attention",
            "sliding_attention",
            "full_attention",
        ],
        rope_parameters={"rope_theta": 500000.0, "rope_type": "default"},
        layer_rope_theta=[500000.0, 500000.0, 500000.0, 0],
        bos_token_id=1,
        eos_token_id=2,
        pad_token_id=0,
    )
    vision_cfg = MuseGlimmerVisionConfig(
        hidden_size=64,
        intermediate_size=128,
        num_hidden_layers=1,
        num_attention_heads=2,
        pos_emb_height=4,
        pos_emb_width=4,
        max_position_embeddings=16,
    )
    cfg = MuseGlimmerConfig(text_config=text_cfg, vision_config=vision_cfg)

    model = MuseGlimmerForConditionalGeneration(cfg).to(torch.float32).eval()
    with torch.no_grad():
        for name, param in model.named_parameters():
            if not name.startswith("model.language_model.") and name != "lm_head.weight":
                continue
            if "layernorm.weight" in name:
                param.normal_(mean=0.05, std=0.15)
            elif name == "model.language_model.norm.weight":
                param.normal_(mean=1.25, std=0.25)
            else:
                param.normal_(mean=0.0, std=0.04)

    prompt = [3, 17, 42, 7, 55, 15, 61]
    input_ids = torch.tensor([prompt], dtype=torch.long)
    with torch.no_grad():
        out = model.model.language_model(input_ids=input_ids, use_cache=False)
        logits = model.lm_head(out.last_hidden_state)
        mult = cfg.text_config.output_multiplier
        cap = cfg.text_config.final_logit_softcapping
        logits = torch.tanh((logits * mult) / cap) * cap
        logits_list = logits[0].tolist()
        greedy_tokens = [int(torch.argmax(logits[0, i]).item()) for i in range(len(prompt))]

    # Save only LM + lm_head weights so tiny.mcf stays compact.
    lm_state = {
        k: v.detach().cpu().contiguous()
        for k, v in model.state_dict().items()
        if k.startswith("model.language_model.") or k == "lm_head.weight"
    }

    with tempfile.TemporaryDirectory() as tmp:
        tmp_dir = pathlib.Path(tmp)
        save_file(lm_state, tmp_dir / "model.safetensors")
        cfg_dict = cfg.to_dict()
        cfg_dict.pop("vision_config", None)
        (tmp_dir / "config.json").write_text(json.dumps(cfg_dict, indent=2), encoding="utf-8")

        mantle_bin = REPO_ROOT / "target" / "release" / "mantle"
        if not mantle_bin.exists():
            mantle_bin = REPO_ROOT / "target" / "debug" / "mantle"
        subprocess.run(
            [
                str(mantle_bin),
                "pack",
                "--no-integrity",
                str(tmp_dir),
                str(OUT_DIR / "tiny.mcf"),
            ],
            check=True,
        )

    oracle = {
        "prompt": prompt,
        "logits": logits_list,
        "greedy_tokens": greedy_tokens,
    }
    (OUT_DIR / "tiny.json").write_text(json.dumps(oracle, indent=2), encoding="utf-8")
    print(f"wrote {OUT_DIR / 'tiny.mcf'} and {OUT_DIR / 'tiny.json'}")


if __name__ == "__main__":
    main()
