"""Tier 3: cached per-layer features of frozen backbones.

Every real-data extraction script (scripts/extract_*.py) writes ONE file with the same layout,
and every adapter experiment reads it, so the GPU-heavy step runs once per backbone:

    <out>.npz
        layer_0 ... layer_{L-1}   float16/float32 arrays (N, D_l)
        target_<task>             (N,) or (N, k) arrays
        split                     (N,) int: 0 train, 1 val, 2 test
    <out>.json
        {"tasks": [{"name":..., "kind": "class"|"regress"|"circular", "out_dim": int}, ...],
         "backbone": "...", "layers": [...], "notes": "..."}
"""
from __future__ import annotations

import json
from pathlib import Path
from typing import Dict, List, Sequence

import numpy as np
import torch

from ..losses import TaskSpec


def save_features(path: str, layers: Sequence[np.ndarray], targets: Dict[str, np.ndarray], split: np.ndarray,
                  tasks: Sequence[TaskSpec], meta: Dict = None, standardize_regression: bool = True):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    arrs = {f"layer_{i}": np.asarray(x, dtype=np.float32) for i, x in enumerate(layers)}
    for t in tasks:
        y = np.asarray(targets[t.name])
        if t.kind == "regress" and standardize_regression:
            tr = split == 0
            y = (y - y[tr].mean(0)) / (y[tr].std(0) + 1e-8)
        arrs[f"target_{t.name}"] = y
    arrs["split"] = np.asarray(split, dtype=np.int64)
    np.savez_compressed(path.with_suffix(".npz"), **arrs)
    info = {"tasks": [t.__dict__ for t in tasks], **(meta or {})}
    path.with_suffix(".json").write_text(json.dumps(info, indent=2))


def load_features(path: str, layers: Sequence[int] = None):
    path = Path(path)
    z = np.load(path.with_suffix(".npz"))
    info = json.loads(path.with_suffix(".json").read_text())
    n_layers = len([k for k in z.files if k.startswith("layer_")])
    use = list(range(n_layers)) if layers is None else list(layers)
    feats = [torch.tensor(z[f"layer_{i}"], dtype=torch.float32) for i in use]
    tasks = [TaskSpec(**t) for t in info["tasks"]]
    Y = {}
    for t in tasks:
        y = z[f"target_{t.name}"]
        Y[t.name] = torch.tensor(y, dtype=torch.long if t.kind == "class" else torch.float32)
    split = z["split"]
    return feats, Y, tasks, split, info


def split_indices(split: np.ndarray):
    return np.where(split == 0)[0], np.where(split == 1)[0], np.where(split == 2)[0]


def subset(feats: List[torch.Tensor], Y: Dict[str, torch.Tensor], idx):
    idx = torch.as_tensor(idx)
    return [f[idx] for f in feats], {k: v[idx] for k, v in Y.items()}
