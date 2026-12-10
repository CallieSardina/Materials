"""Trainer implementing the schedule of the design doc.

Phases (fractions of total steps):
  warm-up     [0, warmup)            task loss only
  discovery   [warmup, discovery)    + generator terms; beta annealed 0 -> beta
  selection   [discovery, 1]         + view-selection penalty; depth-gate temperature annealed
"""
from __future__ import annotations

import json
import math
import time
from dataclasses import asdict, dataclass, field
from typing import Dict, List, Optional, Sequence, Union

import numpy as np
import torch

from .losses import TaskSpec, dist_loss, orbit_fraction, task_loss, task_metric

Inputs = Union[torch.Tensor, List[torch.Tensor]]


@dataclass
class TrainConfig:
    steps: int = 2000
    batch_size: int = 256
    lr: float = 2e-3
    weight_decay: float = 1e-4
    warmup_frac: float = 0.15
    discovery_frac: float = 0.6
    beta: float = 2.0          # orbit (nontriviality / compression) weight
    lam_dist: float = 1.0      # distributional symmetry weight
    dist_kind: str = "swd"     # swd | chamfer | mmd
    lam_reg: float = 1.0       # generator-specific regularizers (e.g. finite-order penalty)
    lam_sel: float = 1e-3      # view selection (L1 on w, v, residual gate)
    lam_entropy: float = 1e-2  # depth-gate entropy
    tau_start: float = 1.0
    tau_end: float = 0.05
    generator_losses: bool = True
    eval_every: int = 250
    seed: int = 0
    device: str = "cpu"
    grad_clip: float = 5.0
    log: bool = True


def _take(X: Inputs, idx):
    if isinstance(X, (list, tuple)):
        return [x[idx] for x in X]
    return X[idx]


def _len(X: Inputs) -> int:
    return X[0].shape[0] if isinstance(X, (list, tuple)) else X.shape[0]


def _to(X: Inputs, device):
    if isinstance(X, (list, tuple)):
        return [x.to(device) for x in X]
    return X.to(device)


@torch.no_grad()
def predict(model, X: Inputs, batch_size: int = 1024, device="cpu") -> Dict[str, torch.Tensor]:
    model.eval()
    outs: Dict[str, list] = {}
    n = _len(X)
    for s in range(0, n, batch_size):
        xb = _to(_take(X, slice(s, s + batch_size)), device)
        o = model(xb)["outputs"]
        for k, v in o.items():
            outs.setdefault(k, []).append(v.cpu())
    return {k: torch.cat(v) for k, v in outs.items()}


@torch.no_grad()
def evaluate(model, X: Inputs, Y: Dict[str, torch.Tensor], tasks: Sequence[TaskSpec], device="cpu") -> Dict[str, float]:
    preds = predict(model, X, device=device)
    return {t.name: task_metric(preds[t.name], Y[t.name], t) for t in tasks}


def generator_terms(model, out, dist_kind: str = "swd") -> Dict[str, torch.Tensor]:
    """Sum of distributional and orbit terms over all views with a generator, all depths."""
    if not hasattr(model, "depth_banks") or "depth_outs" not in out:
        return {}
    dist, orb, reg, n = 0.0, 0.0, 0.0, 0
    for bank, dout in zip(model.depth_banks(), out["depth_outs"]):
        zt = dout["zt"]
        for view in bank.views:
            if view.gen is None:
                continue
            dist = dist + dist_loss(view.gen, zt, dist_kind)
            orb = orb + orbit_fraction(view.gen, zt, bank.whiten.Winv if bank.whiten.enabled else None)
            if hasattr(view.gen, "regularizer"):
                reg = reg + view.gen.regularizer()
            n += 1
    if n == 0:
        return {}
    return {"dist": dist / n, "orbit": orb / n, "reg": reg / n}


def train(model, X: Inputs, Y: Dict[str, torch.Tensor], tasks: Sequence[TaskSpec], cfg: TrainConfig,
          X_val: Optional[Inputs] = None, Y_val=None, train_idx: Optional[np.ndarray] = None) -> Dict:
    torch.manual_seed(cfg.seed)
    rng = np.random.default_rng(cfg.seed)
    dev = torch.device(cfg.device)
    model.to(dev)
    opt = torch.optim.AdamW(model.parameters(), lr=cfg.lr, weight_decay=cfg.weight_decay)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=cfg.lr, total_steps=cfg.steps, pct_start=0.05)
    n = _len(X) if train_idx is None else len(train_idx)
    pool = np.arange(_len(X)) if train_idx is None else np.asarray(train_idx)
    heads = list(model.heads.values()) if hasattr(model, "heads") else []
    w_end, d_end = int(cfg.warmup_frac * cfg.steps), int(cfg.discovery_frac * cfg.steps)
    history, t0 = [], time.time()
    for step in range(cfg.steps):
        model.train()
        idx = pool[rng.integers(0, len(pool), size=min(cfg.batch_size, len(pool)))]
        xb = _to(_take(X, idx), dev)
        if step >= d_end:  # anneal depth-gate temperature before the forward pass
            frac = (step - d_end) / max(1, cfg.steps - d_end)
            tau = cfg.tau_start * (cfg.tau_end / cfg.tau_start) ** frac
            for h in heads:
                h.tau.fill_(tau)
        out = model(xb)
        loss = 0.0
        logs = {}
        for t in tasks:
            lt = task_loss(out["outputs"][t.name], Y[t.name][idx].to(dev), t)
            loss = loss + lt
            logs[f"loss/{t.name}"] = float(lt.detach())
        # generator terms
        if cfg.generator_losses and step >= w_end:
            ramp = min(1.0, (step - w_end + 1) / max(1, d_end - w_end))
            g = generator_terms(model, out, cfg.dist_kind)
            if g:
                loss = loss + cfg.lam_dist * g["dist"] - cfg.beta * ramp * g["orbit"] + cfg.lam_reg * g["reg"]
                logs["dist"], logs["orbit"] = float(g["dist"].detach()), float(g["orbit"].detach())
        # selection phase
        if step >= d_end:
            if hasattr(model, "selection_penalty"):
                loss = loss + cfg.lam_sel * model.selection_penalty()
            if heads:
                loss = loss + cfg.lam_entropy * sum(h.entropy() for h in heads) / len(heads)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), cfg.grad_clip)
        opt.step()
        sched.step()
        if cfg.eval_every and ((step + 1) % cfg.eval_every == 0 or step == cfg.steps - 1):
            rec = {"step": step + 1, "loss": float(loss.detach()), "time": round(time.time() - t0, 1), **logs}
            if X_val is not None:
                rec["val"] = evaluate(model, X_val, Y_val, tasks, device=dev)
            if heads:
                rec["depths"] = {k: h.selected_depth() for k, h in model.heads.items()}
            history.append(rec)
            if cfg.log:
                msg = f"[{step + 1:5d}] loss {float(loss.detach()):.3f}"
                if "orbit" in logs:
                    msg += f" orbit {logs['orbit']:.3f} dist {logs['dist']:.4f}"
                if "val" in rec:
                    msg += " | " + " ".join(f"{k}:{v:.3f}" for k, v in rec["val"].items())
                print(msg, flush=True)
    for h in heads:
        h.hard = True
    return {"history": history, "config": asdict(cfg)}
