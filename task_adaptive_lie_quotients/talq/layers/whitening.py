"""Running ZCA whitening with shrinkage.  Statistics are buffers (no gradient), so the
whitened z~ = (z - mu) W is a fixed linear map of z at each step and gradients flow
through z only.  Orthogonal generators are then defined relative to the data metric."""
from __future__ import annotations

import torch
import torch.nn as nn


class RunningWhitening(nn.Module):
    def __init__(self, d: int, momentum: float = 0.05, shrinkage: float = 0.1, eps: float = 1e-4,
                 update_every: int = 1, enabled: bool = True):
        super().__init__()
        self.d, self.momentum, self.shrinkage, self.eps = d, momentum, shrinkage, eps
        self.update_every, self.enabled = update_every, enabled
        self.register_buffer("mean", torch.zeros(d))
        self.register_buffer("cov", torch.eye(d))
        self.register_buffer("W", torch.eye(d))
        self.register_buffer("Winv", torch.eye(d))
        self.register_buffer("n_updates", torch.zeros((), dtype=torch.long))
        self.frozen = False

    @torch.no_grad()
    def _recompute(self):
        tr = torch.trace(self.cov) / self.d
        C = (1 - self.shrinkage) * self.cov + self.shrinkage * tr * torch.eye(self.d, device=self.cov.device)
        w, V = torch.linalg.eigh(C)
        w = w.clamp_min(self.eps * max(tr.item(), 1e-8))
        self.W.copy_(V @ torch.diag(w.rsqrt()) @ V.T)
        self.Winv.copy_(V @ torch.diag(w.sqrt()) @ V.T)

    @torch.no_grad()
    def update(self, z: torch.Tensor):
        z = z.detach().reshape(-1, self.d)
        if z.shape[0] < 2:
            return
        m = z.mean(0)
        c = torch.cov(z.T)
        if self.n_updates.item() == 0:
            self.mean.copy_(m)
            self.cov.copy_(c)
        else:
            self.mean.lerp_(m, self.momentum)
            self.cov.lerp_(c, self.momentum)
        self.n_updates += 1
        if self.n_updates.item() % self.update_every == 0 or self.n_updates.item() == 1:
            self._recompute()

    @torch.no_grad()
    def fit(self, z: torch.Tensor):
        """Exact statistics from a full pass (used for frozen backbones)."""
        z = z.detach().reshape(-1, self.d)
        self.mean.copy_(z.mean(0))
        self.cov.copy_(torch.cov(z.T))
        self.n_updates.fill_(1)
        self._recompute()
        self.frozen = True

    def forward(self, z):
        if not self.enabled:
            return z
        if self.training and not self.frozen:
            self.update(z)
        return (z - self.mean) @ self.W

    def inverse(self, zt):
        if not self.enabled:
            return zt
        return zt @ self.Winv + self.mean
