"""Post-hoc mode: discover per-layer, per-task invariance generators of a FROZEN trained
model (the GLIDE factual criterion, without counterfactual generators).

For depth l and task t we learn a generator A on whitened z_l that (i) leaves the frozen
downstream computation for t unchanged, (ii) preserves the layer's data distribution, and
(iii) moves as much variance as possible.  The quotient of z_l by A is then the part of the
layer task t actually uses.
"""
from __future__ import annotations

from typing import Callable, Dict, List

import numpy as np
import torch

from ..generators.param import make_generator
from ..layers.whitening import RunningWhitening
from ..losses import TaskSpec, dist_loss, model_invariance_loss, orbit_fraction


def discover_invariance_generator(Z: torch.Tensor, tail: Callable, spec: TaskSpec, gen_kind: str = "toral",
                                  gen_kw=None, steps: int = 600, lr: float = 1e-2, beta: float = 2.0,
                                  lam_dist: float = 1.0, lam_model: float = 10.0, batch_size: int = 256,
                                  seed: int = 0, log: bool = False) -> Dict:
    torch.manual_seed(seed)
    white = RunningWhitening(Z.shape[1])
    white.fit(Z)
    Zt = white(Z)
    gen = make_generator(gen_kind, Z.shape[1], **(gen_kw or {}))
    opt = torch.optim.Adam(gen.parameters(), lr=lr)
    rng = np.random.default_rng(seed)
    hist = []
    for step in range(steps):
        idx = torch.as_tensor(rng.integers(0, Zt.shape[0], size=min(batch_size, Zt.shape[0])))
        zt = Zt[idx]
        inv = model_invariance_loss(tail, gen, zt, white.inverse, spec)
        dl = dist_loss(gen, zt, "swd")
        of = orbit_fraction(gen, zt, white.Winv)
        loss = lam_model * inv + lam_dist * dl - beta * of
        opt.zero_grad()
        loss.backward()
        opt.step()
        if (step + 1) % max(1, steps // 5) == 0:
            hist.append({"step": step + 1, "invariance": float(inv), "dist": float(dl), "orbit": float(of)})
            if log:
                print(hist[-1])
    return {"generator": gen, "whitening": white, "history": hist}
