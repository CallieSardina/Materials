"""Shared helpers for the experiment scripts."""
from __future__ import annotations

import json
import os
import time
from pathlib import Path
from typing import Dict

import numpy as np
import torch

RESULTS = Path(os.environ.get("TALQ_RESULTS", Path(__file__).resolve().parents[1] / "results"))
RESULTS.mkdir(parents=True, exist_ok=True)


def setup(threads: int = None, seed: int = 0):
    if threads:
        torch.set_num_threads(threads)
    torch.manual_seed(seed)
    np.random.seed(seed)


def device() -> str:
    return "cuda" if torch.cuda.is_available() else "cpu"


def _jsonable(o):
    if isinstance(o, dict):
        return {str(k): _jsonable(v) for k, v in o.items()}
    if isinstance(o, (list, tuple)):
        return [_jsonable(v) for v in o]
    if isinstance(o, (frozenset, set)):
        return sorted(_jsonable(v) for v in o)
    if isinstance(o, (np.integer,)):
        return int(o)
    if isinstance(o, (np.floating,)):
        return float(o)
    if isinstance(o, np.ndarray):
        return o.tolist()
    if isinstance(o, torch.Tensor):
        return o.tolist()
    return o


def save(name: str, obj: Dict):
    path = RESULTS / f"{name}.json"
    path.write_text(json.dumps(_jsonable(obj), indent=2))
    print(f"saved {path}")


def load(name: str) -> Dict:
    return json.loads((RESULTS / f"{name}.json").read_text())


class Timer:
    def __enter__(self):
        self.t0 = time.time()
        return self

    def __exit__(self, *a):
        self.dt = time.time() - self.t0


def s4_cyclic_tasks(G):
    """Four non-normal cyclic stabilizers in S4; K22 = <(02)(13)> is contained in K4 = <(0123)>,
    so the pair (K22, K4) has a nontrivial joint stabilizer."""
    from talq.data.finite_group import GroupTask
    idx = lambda p: G.index[p]
    Ks = {"K2": G.closure([idx((1, 0, 2, 3))]),        # <(01)>
          "K22": G.closure([idx((2, 3, 0, 1))]),       # <(02)(13)>
          "K3": G.closure([idx((1, 2, 0, 3))]),        # <(012)>
          "K4": G.closure([idx((1, 2, 3, 0))])}        # <(0123)>
    return [GroupTask(n, "coset", K) for n, K in Ks.items()]
