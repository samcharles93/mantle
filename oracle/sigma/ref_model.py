"""Loads the reference `NemotronLabsSigmaModel` from a published checkpoint.

The checkpoints ship their own `configuration_nemotron_labs_sigma.py` and
`modeling_nemotron_labs_sigma.py` (`auto_map`), and transformers has no native
port of the class, so the files are imported as a package named `sigma_ref`.
The reference is the code that ships with the weights, never a reimplementation
of it.
"""

from __future__ import annotations

import importlib.util
import sys
import types
from pathlib import Path

import torch
from safetensors.torch import load_file

REPO_ROOT = Path("/work/models/hf_repos")
PACKAGE = "sigma_ref"


def reference_modules(repo: Path):
    """Imports a repo's configuration and modeling files as one package."""
    if PACKAGE in sys.modules and getattr(sys.modules[PACKAGE], "_repo", None) == repo:
        pkg = sys.modules[PACKAGE]
        return pkg.configuration, pkg.modeling
    pkg = types.ModuleType(PACKAGE)
    pkg.__path__ = [str(repo)]
    pkg._repo = repo
    sys.modules[PACKAGE] = pkg

    def load(name: str):
        full = f"{PACKAGE}.{name}"
        spec = importlib.util.spec_from_file_location(full, repo / f"{name}.py")
        module = importlib.util.module_from_spec(spec)
        sys.modules[full] = module
        spec.loader.exec_module(module)
        return module

    pkg.configuration = load("configuration_nemotron_labs_sigma")
    pkg.modeling = load("modeling_nemotron_labs_sigma")
    return pkg.configuration, pkg.modeling


def load_checkpoint(
    name: str, dtype: torch.dtype = torch.float32, overrides: dict | None = None
):
    """Loads a published checkpoint with every weight in `dtype`.

    The safetensors shards are read directly and loaded into the reference
    class, so no `from_pretrained` conversion sits between the file and the
    reference forward. `overrides` patches config keys before the class is
    built; the instruct and base configs omit `schedule_parameterization`, so
    the reference class defaults to the legacy MLP schedule and would ignore the
    Bernstein tensors the checkpoint actually stores.
    """
    repo = REPO_ROOT / name
    cfg_mod, mod = reference_modules(repo)
    raw = __import__("json").loads((repo / "config.json").read_text())
    raw.update(overrides or {})
    config = cfg_mod.NemotronLabsSigmaConfig(**raw)
    model = mod.NemotronLabsSigmaModel(config)
    index = __import__("json").loads((repo / "model.safetensors.index.json").read_text())
    state = {}
    for shard in sorted(set(index["weight_map"].values())):
        state.update(load_file(repo / shard))
    missing, unexpected = model.load_state_dict(state, strict=False)
    allowed = set(model._keys_to_ignore_on_load_unexpected or [])
    unexpected = [k for k in unexpected if not any(__import__("re").match(p, k) for p in allowed)]
    if missing or unexpected:
        raise SystemExit(f"{name}: missing={missing[:4]} unexpected={unexpected[:4]}")
    model = model.to(dtype).eval()
    return config, model
