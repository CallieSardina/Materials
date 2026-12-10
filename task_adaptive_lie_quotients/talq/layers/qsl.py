"""Views, view banks and the Quotient Superposition Layer (QSL).

A *view* = one generator + its quotient map + a projection to view_dim.  A QSL realizes the
note's candidate layer kernel as an explicit feature map:

    k_{l+1} = sum_i w_i k^Q_i + sum_{i<j} v_ij k^Q_i k^Q_j + k^res
    Phi(z)  = [ (+)_i sqrt(w_i) phi_i  (+)_{i<j} sqrt(v_ij) (P_ij phi_i * Q_ij phi_j)  (+) sqrt(w_res) rho(z) ]
    z_{l+1} = act(Norm(W Phi(z)))
"""
from __future__ import annotations

from dataclasses import dataclass, field
from itertools import combinations
from typing import Dict, List, Optional, Sequence

import torch
import torch.nn as nn
import torch.nn.functional as F

from ..generators.param import make_generator
from ..generators.quotient import make_quotient
from .whitening import RunningWhitening


@dataclass
class ViewSpec:
    name: str
    gen: str = "toral"                 # toral | torus | cyclic | involution | dense | identity
    gen_kw: Dict = field(default_factory=dict)
    quotient: str = "auto"             # auto | polynomial | reynolds | canonical
    quotient_kw: Dict = field(default_factory=dict)


class IdentityView(nn.Module):
    """No quotient (baseline / ablation): phi = z."""

    def __init__(self, d):
        super().__init__()
        self.out_dim = d
        self.gen = None

    def forward(self, z):
        return z


class View(nn.Module):
    def __init__(self, d: int, spec: ViewSpec, view_dim: int):
        super().__init__()
        self.spec = spec
        if spec.gen == "identity":
            self.gen = None
            self.quot = IdentityView(d)
        else:
            self.gen = make_generator(spec.gen, d, **spec.gen_kw)
            self.quot = make_quotient(spec.quotient, self.gen, **spec.quotient_kw)
        self.proj = nn.Linear(self.quot.out_dim, view_dim)
        self.norm = nn.LayerNorm(view_dim)

    def invariants(self, zt):
        return self.quot(zt)

    def forward(self, zt):
        return self.norm(self.proj(self.quot(zt)))


class ViewBank(nn.Module):
    """Whitening + a list of views on one representation (no mixing)."""

    def __init__(self, d: int, specs: Sequence[ViewSpec], view_dim: int, whiten: bool = True, whiten_kw=None):
        super().__init__()
        self.d = d
        self.whiten = RunningWhitening(d, enabled=whiten, **(whiten_kw or {}))
        self.views = nn.ModuleList([View(d, s, view_dim) for s in specs])
        self.names = [s.name for s in specs]

    def forward(self, z):
        zt = self.whiten(z)
        phis = [v(zt) for v in self.views]
        return {"zt": zt, "phis": phis}

    def generators(self):
        return [v.gen for v in self.views]


class QSL(nn.Module):
    def __init__(self, d_in: int, d_out: int, specs: Sequence[ViewSpec], view_dim: int = 32,
                 interaction_rank: int = 8, interactions: bool = True, residual_dim: int = 32,
                 residual: bool = True, activation: str = "gelu", whiten: bool = True):
        super().__init__()
        self.bank = ViewBank(d_in, specs, view_dim, whiten)
        n = len(specs)
        self.n_views = n
        self.w_raw = nn.Parameter(torch.zeros(n))
        self.pairs = list(combinations(range(n), 2)) if interactions else []
        self.v_raw = nn.Parameter(torch.full((len(self.pairs),), -1.0))
        self.P = nn.ModuleList([nn.Linear(view_dim, interaction_rank, bias=False) for _ in self.pairs])
        self.Q = nn.ModuleList([nn.Linear(view_dim, interaction_rank, bias=False) for _ in self.pairs])
        self.use_residual = residual
        if residual:
            self.res = nn.Sequential(nn.Linear(d_in, residual_dim), nn.GELU())
            self.w_res_raw = nn.Parameter(torch.tensor(-1.0))
        total = n * view_dim + len(self.pairs) * interaction_rank + (residual_dim if residual else 0)
        self.mix = nn.Linear(total, d_out)
        self.out_norm = nn.LayerNorm(d_out)
        self.act = {"gelu": nn.GELU(), "none": nn.Identity(), "tanh": nn.Tanh()}[activation]

    def weights(self):
        w = F.softplus(self.w_raw)
        v = F.softplus(self.v_raw) if self.pairs else self.w_raw.new_zeros(0)
        wr = F.softplus(self.w_res_raw) if self.use_residual else self.w_raw.new_zeros(())
        return w, v, wr

    def forward(self, z):
        out = self.bank(z)
        phis = out["phis"]
        w, v, wr = self.weights()
        parts = [w[i].sqrt() * phis[i] for i in range(self.n_views)]
        inter = []
        for p, (i, j) in enumerate(self.pairs):
            inter.append(v[p].sqrt() * self.P[p](phis[i]) * self.Q[p](phis[j]))
        parts += inter
        res = None
        if self.use_residual:
            res = wr.sqrt() * self.res(z)
            parts.append(res)
        Phi = torch.cat(parts, dim=1)
        out.update(z_next=self.act(self.out_norm(self.mix(Phi))), Phi=Phi, residual=res, interactions=inter)
        return out

    def selection_penalty(self):
        w, v, wr = self.weights()
        return w.sum() + v.sum() + wr

    @torch.no_grad()
    def residual_share(self, out) -> float:
        if out.get("residual") is None:
            return 0.0
        return float(out["residual"].pow(2).sum() / out["Phi"].pow(2).sum().clamp_min(1e-12))
