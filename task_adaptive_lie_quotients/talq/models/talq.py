"""TALQ models.

TALQNet      end-to-end: stem -> L QSL blocks -> final view bank; one task view per head per
             depth (plus free views inside the QSLs); depth-gated heads read each task's
             quotient at every depth.
TALQAdapter  frozen backbone: one view bank (task views only) per hooked layer of cached
             features, depth-gated heads.  With gen="identity" it is the matched probe baseline.
"""
from __future__ import annotations

import copy
from typing import Dict, List, Optional, Sequence

import torch
import torch.nn as nn

from ..layers.heads import DepthGatedHead
from ..layers.qsl import QSL, ViewBank, ViewSpec
from ..losses import TaskSpec


def _task_specs(tasks: Sequence[TaskSpec], view: ViewSpec, per_task: Optional[Dict[str, ViewSpec]] = None) -> List[ViewSpec]:
    out = []
    for t in tasks:
        s = copy.deepcopy((per_task or {}).get(t.name, view))
        s.name = t.name
        out.append(s)
    return out


class TALQNet(nn.Module):
    def __init__(self, stem: nn.Module, d: int, n_layers: int, tasks: Sequence[TaskSpec], task_view: ViewSpec,
                 n_free: int = 1, free_view: Optional[ViewSpec] = None, view_dim: int = 32,
                 interaction_rank: int = 8, interactions: bool = True, residual: bool = True,
                 residual_dim: int = 32, head_hidden: int = 0, fixed_depth=None,
                 per_task_view: Optional[Dict[str, ViewSpec]] = None, activation: str = "gelu", whiten: bool = True):
        super().__init__()
        self.stem, self.d, self.L, self.tasks = stem, d, n_layers, list(tasks)
        self.T = len(self.tasks)
        free_view = free_view or ViewSpec("free", "toral", {"k": 2})
        free_specs = []
        for i in range(n_free):
            s = copy.deepcopy(free_view)
            s.name = f"free{i}"
            free_specs.append(s)
        self.blocks = nn.ModuleList()
        for _ in range(n_layers):
            specs = _task_specs(self.tasks, task_view, per_task_view) + copy.deepcopy(free_specs)
            self.blocks.append(QSL(d, d, specs, view_dim, interaction_rank, interactions, residual_dim, residual, activation,
                                   whiten))
        self.final = ViewBank(d, _task_specs(self.tasks, task_view, per_task_view), view_dim, whiten)
        fd = n_layers if fixed_depth == "last" else fixed_depth
        self.heads = nn.ModuleDict({t.name: DepthGatedHead([view_dim] * (n_layers + 1), t.out_dim, head_hidden, fd)
                                    for t in self.tasks})

    def depth_banks(self) -> List[ViewBank]:
        return [b.bank for b in self.blocks] + [self.final]

    def task_generators(self, task: str):
        i = [t.name for t in self.tasks].index(task)
        return [bank.views[i].gen for bank in self.depth_banks()]

    @torch.no_grad()
    def set_oracle_involution(self, task: str, M, depth: int = 0):
        """Fix a task's involution generator to a known order-2 orthogonal action M (oracle control)."""
        gen = self.task_generators(task)[depth]
        w, V = torch.linalg.eigh(torch.as_tensor((M + M.T) / 2, dtype=torch.float32))
        W = V[:, w < 0]
        assert W.shape[1] == gen.k, f"generator k={gen.k} but the action has a {W.shape[1]}-dim -1 eigenspace"
        gen.M.copy_(W)
        gen.M.requires_grad_(False)

    def forward(self, x):
        z = self.stem(x)
        zs, depth_outs = [z], []
        for blk in self.blocks:
            out = blk(z)
            depth_outs.append(out)
            z = out["z_next"]
            zs.append(z)
        depth_outs.append(self.final(z))
        task_phis = {t.name: [o["phis"][i] for o in depth_outs] for i, t in enumerate(self.tasks)}
        outputs = {t.name: self.heads[t.name](task_phis[t.name]) for t in self.tasks}
        return {"outputs": outputs, "zs": zs, "depth_outs": depth_outs, "task_phis": task_phis}

    def selection_penalty(self):
        return sum(b.selection_penalty() for b in self.blocks)


class TALQAdapter(nn.Module):
    def __init__(self, depth_dims: Sequence[int], tasks: Sequence[TaskSpec], task_view: ViewSpec,
                 view_dim: int = 64, head_hidden: int = 0, fixed_depth: Optional[int] = None,
                 per_task_view: Optional[Dict[str, ViewSpec]] = None, depth_proj: Optional[int] = None):
        """depth_proj: optionally reduce each layer's features to this width with a learned
        linear map before whitening (for wide backbones, e.g. 4096-d LLM states)."""
        super().__init__()
        self.tasks = list(tasks)
        self.depth_dims = list(depth_dims)
        self.proj = nn.ModuleList([nn.Linear(d, depth_proj) if depth_proj else nn.Identity() for d in depth_dims])
        dd = [depth_proj or d for d in depth_dims]
        self.banks = nn.ModuleList([ViewBank(d, _task_specs(self.tasks, task_view, per_task_view), view_dim) for d in dd])
        self.heads = nn.ModuleDict({t.name: DepthGatedHead([view_dim] * len(dd), t.out_dim, head_hidden, fixed_depth)
                                    for t in self.tasks})

    @torch.no_grad()
    def fit_whitening(self, feats: List[torch.Tensor]):
        for proj, bank, f in zip(self.proj, self.banks, feats):
            if isinstance(proj, nn.Identity):
                bank.whiten.fit(f)

    def depth_banks(self):
        return list(self.banks)

    def task_generators(self, task: str):
        i = [t.name for t in self.tasks].index(task)
        return [bank.views[i].gen for bank in self.banks]

    def forward(self, feats: List[torch.Tensor]):
        depth_outs = [bank(p(f)) for bank, p, f in zip(self.banks, self.proj, feats)]
        task_phis = {t.name: [o["phis"][i] for o in depth_outs] for i, t in enumerate(self.tasks)}
        outputs = {t.name: self.heads[t.name](task_phis[t.name]) for t in self.tasks}
        return {"outputs": outputs, "depth_outs": depth_outs, "task_phis": task_phis}

    def selection_penalty(self):
        return torch.zeros(())
