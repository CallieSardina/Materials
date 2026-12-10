"""Input stems mapping raw inputs to z_0, and the plain MLP trunk used as a baseline."""
from __future__ import annotations

from typing import List, Optional, Sequence

import torch
import torch.nn as nn

from ..layers.heads import DepthGatedHead


class MLPStem(nn.Module):
    def __init__(self, in_dim: int, d: int, hidden: int = 128):
        super().__init__()
        self.net = nn.Sequential(nn.Flatten(), nn.Linear(in_dim, hidden), nn.GELU(), nn.Linear(hidden, d), nn.LayerNorm(d))

    def forward(self, x):
        return self.net(x)


class CNNStem(nn.Module):
    """32x32 images -> d."""

    def __init__(self, in_ch: int, d: int, width: int = 32):
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv2d(in_ch, width, 3, 2, 1), nn.GELU(),
            nn.Conv2d(width, 2 * width, 3, 2, 1), nn.GELU(),
            nn.Conv2d(2 * width, 2 * width, 3, 2, 1), nn.GELU(),
            nn.Flatten(), nn.Linear(2 * width * 16, d), nn.LayerNorm(d))

    def forward(self, x):
        return self.net(x)


def make_stem(kind: str, in_shape, d: int, **kw) -> nn.Module:
    if kind == "mlp":
        n = 1
        for s in in_shape:
            n *= s
        return MLPStem(n, d, kw.get("hidden", 128))
    if kind == "cnn":
        return CNNStem(in_shape[0], d, kw.get("width", 32))
    raise ValueError(kind)


class MLPNet(nn.Module):
    """Hard-sharing baseline: stem + L residual MLP blocks, linear heads (depth-gated or fixed)."""

    def __init__(self, stem: nn.Module, d: int, n_layers: int, tasks, head_hidden: int = 0,
                 fixed_depth: Optional[int] = None):
        super().__init__()
        self.stem, self.d, self.L = stem, d, n_layers
        self.layers = nn.ModuleList([nn.Sequential(nn.Linear(d, d), nn.LayerNorm(d), nn.GELU()) for _ in range(n_layers)])
        self.tasks = list(tasks)
        fd = n_layers if fixed_depth == "last" else fixed_depth
        self.heads = nn.ModuleDict({t.name: DepthGatedHead([d] * (n_layers + 1), t.out_dim, head_hidden, fd) for t in self.tasks})

    def features(self, x) -> List[torch.Tensor]:
        zs = [self.stem(x)]
        for layer in self.layers:
            zs.append(layer(zs[-1]))
        return zs

    def forward(self, x):
        zs = self.features(x)
        return {"outputs": {t.name: self.heads[t.name](zs) for t in self.tasks}, "zs": zs}

    def tail(self, z: torch.Tensor, depth: int, task: str) -> torch.Tensor:
        """Downstream computation from z_depth to head `task` (reads the head's selected depth)."""
        head = self.heads[task]
        target = head.selected_depth()
        assert target >= depth, "tail undefined for a head reading an earlier depth"
        for l in range(depth, target):
            z = self.layers[l](z)
        return head.heads[target](z)
