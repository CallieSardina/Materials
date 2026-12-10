"""Tier 1: finite-group datasets with exact ground truth.

x = E([vec(rho(g)) ; r (cos theta, sin theta)] + noise),  E a fixed random 2-layer network.
theta is a continuous SO(2) nuisance so the data are not a finite point cloud.

Task kinds
    coset        label of the right coset g K           (invariant under g -> g k, k in K)
    handedness   det(o2(g)) for dihedral groups         (note, D4 example)
    composition  label of (g a) K                       (note, section 4)
    sign         sign of the permutation g
    nuisance     theta (circular regression)
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, List, Optional, Sequence

import numpy as np
import torch

from ..groups.finite import FiniteGroup
from ..losses import TaskSpec


@dataclass
class GroupTask:
    name: str
    kind: str
    subgroup: Optional[frozenset] = None
    a: Optional[int] = None

    def labels_on_G(self, G: FiniteGroup) -> Optional[np.ndarray]:
        if self.kind == "coset":
            return G.right_coset_labels(self.subgroup)
        if self.kind == "composition":
            return G.right_coset_labels(self.subgroup)[G.mul[:, self.a]]
        if self.kind == "handedness":
            return (np.linalg.det(G.reps["o2"]) < 0).astype(np.int64)
        if self.kind == "sign":
            return np.array([(1 - G.sign(g)) // 2 for g in range(G.order)], dtype=np.int64)
        return None

    def invariance_group(self, G: FiniteGroup) -> Optional[frozenset]:
        """The largest right-translation symmetry of the label (ground-truth stabilizer)."""
        lab = self.labels_on_G(G)
        return None if lab is None else G.partition_stabilizer(lab)

    def spec(self, G: FiniteGroup) -> TaskSpec:
        if self.kind == "nuisance":
            return TaskSpec.make(self.name, "circular")
        return TaskSpec.make(self.name, "class", int(self.labels_on_G(G).max() + 1))


class FiniteGroupData:
    def __init__(self, G: FiniteGroup, tasks: Sequence[GroupTask], rep: str = "perm", embed_dim: int = 64,
                 hidden: int = 128, nuisance_scale: float = 1.0, noise: float = 0.05, seed: int = 0,
                 linear: bool = False):
        """linear=True: x = [vec(rho(g)) ; nuisance] with no random network, so right
        multiplication acts on x by a known orthogonal matrix (see oracle_right_action)."""
        self.G, self.tasks, self.rep, self.linear = G, list(tasks), rep, linear
        self.noise, self.nuisance_scale = noise, nuisance_scale
        R = G.reps[rep]
        self.feat = R.reshape(G.order, -1)
        if not linear:
            self.feat = (self.feat - self.feat.mean(0)) / (self.feat.std() + 1e-8)
        rng = np.random.default_rng(seed + 12345)
        m = self.feat.shape[1] + 2
        self.W1 = rng.normal(size=(m, hidden)) / np.sqrt(m)
        self.b1 = rng.normal(size=hidden) * 0.3
        self.W2 = rng.normal(size=(hidden, embed_dim)) / np.sqrt(hidden)
        self.embed_dim = self.feat.shape[1] + 2 if linear else embed_dim
        self.task_specs = [t.spec(G) for t in self.tasks]
        self.labels_G = {t.name: t.labels_on_G(G) for t in self.tasks}

    def embed(self, g: np.ndarray, theta: np.ndarray, rng=None, noise: Optional[float] = None) -> np.ndarray:
        noise = self.noise if noise is None else noise
        base = np.concatenate([self.feat[g], self.nuisance_scale * np.stack([np.cos(theta), np.sin(theta)], 1)], 1)
        if noise > 0:
            base = base + noise * (rng or np.random.default_rng()).normal(size=base.shape)
        if self.linear:
            return base
        return np.tanh(base @ self.W1 + self.b1) @ self.W2

    def oracle_right_action(self, k: int) -> np.ndarray:
        """Orthogonal M with x(g k) = M x(g) on the linear embedding: vec_r(A B) = (I (x) B^T) vec_r(A)."""
        assert self.linear
        Rk = self.G.reps[self.rep][k]
        m = Rk.shape[0]
        M = np.eye(self.embed_dim)
        M[: m * m, : m * m] = np.kron(np.eye(m), Rk.T)
        return M

    def sample(self, n: int, seed: int = 0):
        rng = np.random.default_rng(seed)
        g = rng.integers(0, self.G.order, size=n)
        theta = rng.uniform(0, 2 * np.pi, size=n)
        X = torch.tensor(self.embed(g, theta, rng), dtype=torch.float32)
        Y = {}
        for t in self.tasks:
            if t.kind == "nuisance":
                Y[t.name] = torch.tensor(theta, dtype=torch.float32)
            else:
                Y[t.name] = torch.tensor(self.labels_G[t.name][g])
        return X, Y, {"g": g, "theta": theta}

    def grid(self, n_theta: int = 16):
        """All (g, theta_j) on a phase grid, noise-free: for functions on G averaged over theta."""
        g = np.repeat(np.arange(self.G.order), n_theta)
        theta = np.tile(np.linspace(0, 2 * np.pi, n_theta, endpoint=False), self.G.order)
        return torch.tensor(self.embed(g, theta, noise=0.0), dtype=torch.float32), g, theta


def pick_subgroups(G: FiniteGroup, orders: Sequence[int], non_normal_first: bool = True, seed: int = 0) -> List[frozenset]:
    """One subgroup of each requested order, preferring non-normal ones."""
    subs = G.all_subgroups()
    rng = np.random.default_rng(seed)
    out = []
    for o in orders:
        cands = [s for s in subs if len(s) == o and s not in out]
        if non_normal_first:
            nn_ = [s for s in cands if not G.is_normal(s)]
            cands = nn_ or cands
        out.append(cands[int(rng.integers(0, len(cands)))])
    return out
