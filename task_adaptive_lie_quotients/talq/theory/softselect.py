"""Trainable subgroup selection: each task head holds logits over the subgroup lattice and one
linear head per candidate quotient.  The objective is the exact expectation

    J = sum_H pi_H [ L_task(head_H(phi_H(x))) - lam * log|H| / log|G| ]   (+ annealed entropy)

so gradient descent performs the note's 'loss + complexity' selection; as the temperature
anneals, pi concentrates on one subgroup and the head reads an exact quotient."""
from __future__ import annotations

from typing import Dict, List, Sequence

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F


class SoftSubgroupHead(nn.Module):
    def __init__(self, n_candidates: int, in_dim: int, out_dim: int, log_sizes: Sequence[float]):
        super().__init__()
        self.logits = nn.Parameter(torch.zeros(n_candidates))
        self.heads = nn.ModuleList([nn.Linear(in_dim, out_dim) for _ in range(n_candidates)])
        self.register_buffer("log_sizes", torch.tensor(log_sizes, dtype=torch.float32))
        self.tau = 1.0

    def pi(self):
        return torch.softmax(self.logits / self.tau, 0)

    def objective(self, feats: torch.Tensor, y: torch.Tensor, lam: float, kind: str = "class"):
        """feats: (N, n_candidates, in_dim) quotient features of each candidate."""
        losses = []
        for c, head in enumerate(self.heads):
            out = head(feats[:, c])
            losses.append(F.cross_entropy(out, y) if kind == "class" else F.mse_loss(out.squeeze(-1), y))
        L = torch.stack(losses)
        pi = self.pi()
        # heads are trained on their own losses; the selection sees loss + complexity
        return L.sum() + (pi * (L.detach() - lam * self.log_sizes)).sum(), L.detach()


def train_soft_selection(feats: np.ndarray, y: np.ndarray, log_sizes: Sequence[float], n_classes: int,
                         lam: float = 0.2, steps: int = 1500, lr: float = 5e-2, tau_end: float = 0.02,
                         seed: int = 0) -> Dict:
    torch.manual_seed(seed)
    X = torch.tensor(feats, dtype=torch.float32)
    X = (X - X.mean(0)) / (X.std(0) + 1e-6)
    Y = torch.tensor(y, dtype=torch.long)
    m = SoftSubgroupHead(X.shape[1], X.shape[2], n_classes, log_sizes)
    opt = torch.optim.Adam(m.parameters(), lr=lr)
    hist = []
    for s in range(steps):
        m.tau = float(tau_end ** (s / max(1, steps - 1)))
        idx = torch.randint(0, X.shape[0], (512,))
        loss, L = m.objective(X[idx], Y[idx], lam)
        opt.zero_grad()
        loss.backward()
        opt.step()
        if (s + 1) % max(1, steps // 5) == 0:
            hist.append({"step": s + 1, "argmax": int(m.logits.argmax()), "pi_max": float(m.pi().max())})
    return {"choice": int(m.logits.argmax()), "pi": m.pi().detach().numpy(), "history": hist}
