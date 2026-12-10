"""Task heads that read a task's quotient features at every depth through a depth gate."""
from __future__ import annotations

from typing import List, Optional, Sequence

import torch
import torch.nn as nn


class DepthGatedHead(nn.Module):
    """y = sum_l softmax(alpha / tau)_l * head_l(phi_l).  With ``fixed_depth`` set, only that
    depth is read.  ``hidden > 0`` gives MLP heads (default: linear)."""

    def __init__(self, in_dims: Sequence[int], out_dim: int, hidden: int = 0, fixed_depth: Optional[int] = None):
        super().__init__()

        def mk(i):
            if hidden > 0:
                return nn.Sequential(nn.Linear(i, hidden), nn.GELU(), nn.Linear(hidden, out_dim))
            return nn.Linear(i, out_dim)

        self.heads = nn.ModuleList([mk(i) for i in in_dims])
        self.alpha = nn.Parameter(torch.zeros(len(in_dims)))
        self.register_buffer("tau", torch.tensor(1.0))
        self.fixed_depth = fixed_depth
        self.hard = False

    def gate(self):
        if self.fixed_depth is not None:
            g = torch.zeros_like(self.alpha)
            g[self.fixed_depth] = 1.0
            return g
        if self.hard:
            g = torch.zeros_like(self.alpha)
            g[self.alpha.argmax()] = 1.0
            return g
        return torch.softmax(self.alpha / self.tau, 0)

    def forward(self, feats: List[torch.Tensor]):
        g = self.gate()
        out = 0
        for l, (h, f) in enumerate(zip(self.heads, feats)):
            if g[l] > 0 or self.training:
                out = out + g[l] * h(f)
        return out

    def entropy(self):
        g = torch.softmax(self.alpha / self.tau, 0)
        return -(g * (g + 1e-12).log()).sum()

    def selected_depth(self) -> int:
        return int(self.fixed_depth if self.fixed_depth is not None else self.alpha.argmax())
