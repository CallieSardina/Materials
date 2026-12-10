"""Theory-exact TALQ: the setting of the Symmetry Evolution note, implemented literally.

* A finite group G acts on the INPUTS by a known action T_h (right translation g -> g h).
* Every representation z_l is a function of the input, so each sample is stored with its whole
  right orbit:  Z_l[n, g] = z_l(T_g x_n),  shape (N, |G|, d_l).
* The quotient view of z_l by a subgroup H is the exact orbit average (note, section 2)
      phi_H(T_g x) = |H|^-1 sum_{h in H} z_l(T_{g h} x)            ->  a function on G/H.
  It is invariant under right translation by H by construction, at every depth, whether or
  not the layer carries a linear action (the induced action is only a diagnostic, E_l(G)).
* Each task head SELECTS its subgroup from the subgroup lattice of G: the largest H whose
  quotient still solves the task (loss + log|H| complexity, note's Omega_l).  The selected
  subgroup, given by a generating set, is the head's "generator".
* Layer l+1 is the note's hypothesis class:  [ (+)_i sqrt(w_i) phi_i, (+)_{i<j} sqrt(v_ij) phi_i (x) phi_j,
  sqrt(w_res) z_l ], optionally followed by an elementwise activation of a random linear map.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from itertools import combinations
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np

from ..groups.finite import FiniteGroup, generating_set


# ------------------------------------------------------------------------------- inputs
class GroupInputs:
    """x(g, theta, eps) = [ s * Q e(g) + eps ; nuisance * (cos theta, sin theta) ]

    rep = "regular": e(g) = one-hot of g (rotated by a random orthogonal Q).  Right and left
          translations act by permutation matrices, and the averaged one-hot of a coset is an
          injective quotient feature for EVERY subgroup (the hypothesis of Prop. 1).
    rep = a key of G.reps (e.g. "o2" for the note's D4 example): e(g) = vec(rho(g)).
    The right action on x is the known linear map T_h; noise is carried along, so T_h can be
    applied to any observed input without knowing g."""

    def __init__(self, G: FiniteGroup, rep: str = "regular", scale: float = 1.0, noise: float = 0.2,
                 nuisance: float = 1.0, seed: int = 0):
        self.G, self.rep, self.scale, self.noise, self.nuisance = G, rep, scale, noise, nuisance
        rng = np.random.default_rng(seed + 777)
        if rep == "regular":
            self.m = G.order
            self.Q = np.linalg.qr(rng.normal(size=(self.m, self.m)))[0]
            E = np.eye(G.order)
            self.code = E @ self.Q.T                      # code[g] = Q e_g
            R = np.zeros((G.order, self.m, self.m))
            L = np.zeros((G.order, self.m, self.m))
            for h in range(G.order):
                P = np.zeros((G.order, G.order))
                P[G.mul[:, h], np.arange(G.order)] = 1.0  # e_g -> e_{g h}
                R[h] = self.Q @ P @ self.Q.T
                P = np.zeros((G.order, G.order))
                P[G.mul[h, :], np.arange(G.order)] = 1.0  # e_g -> e_{h g}
                L[h] = self.Q @ P @ self.Q.T
        else:
            rho = np.round(G.reps[rep], 12)  # cos(pi/2) = 6e-17 would otherwise leak through exact quotients
            k = rho.shape[1]
            self.m = k * k
            self.code = rho.reshape(G.order, -1)
            R = np.stack([np.kron(np.eye(k), rho[h].T) for h in range(G.order)])  # vec_r(A B) = (I (x) B^T) vec_r(A)
            L = np.stack([np.kron(rho[h], np.eye(k)) for h in range(G.order)])    # vec_r(B A) = (B (x) I) vec_r(A)
        self.d = self.m + (2 if nuisance > 0 else 0)
        self.right = np.stack([self._block(R[h]) for h in range(G.order)])
        self.left = np.stack([self._block(L[h]) for h in range(G.order)])
        assert np.allclose(self.code[G.mul[:, 3 % G.order]], self.code @ R[3 % G.order].T)

    def _block(self, M):
        out = np.eye(self.d)
        out[: self.m, : self.m] = M
        return out

    def make(self, g, theta, eps=None):
        x = self.scale * self.code[g]
        if eps is not None:
            x = x + eps
        if self.nuisance > 0:
            x = np.concatenate([x, self.nuisance * np.stack([np.cos(theta), np.sin(theta)], 1)], 1)
        return x

    def sample(self, n: int, seed: int = 0):
        rng = np.random.default_rng(seed)
        g = rng.integers(0, self.G.order, n)
        theta = rng.uniform(0, 2 * np.pi, n)
        eps = self.noise * rng.normal(size=(n, self.m))
        return self.make(g, theta, eps), g, theta

    def right_orbit(self, X: np.ndarray) -> np.ndarray:
        """Z0[n, h] = T_h x_n  (shape N, |G|, d)."""
        return np.einsum("hij,nj->nhi", self.right, X)

    def grid(self, n_theta: int = 8):
        """Noise-free function table: Z0[j, g] = x(g, theta_j) = T_g x(e, theta_j)."""
        theta = np.linspace(0, 2 * np.pi, n_theta, endpoint=False)
        X = self.make(np.full(n_theta, self.G.identity), theta)
        return self.right_orbit(X)


# ------------------------------------------------------------------------------- views
def quotient_view(G: FiniteGroup, Z: np.ndarray, H) -> np.ndarray:
    """phi_H on a right-orbit table: V[n, g] = mean_{h in H} Z[n, g h]."""
    H = sorted(H)
    out = np.zeros_like(Z)
    for h in H:  # accumulate instead of stacking |H| copies (memory)
        out += Z[:, G.mul[:, h]]
    return out / len(H)


def features_at_identity(Z: np.ndarray) -> np.ndarray:
    """The representation of the observed inputs themselves (column g = e)."""
    return Z[:, 0]


# ------------------------------------------------------------------------------- selection
@dataclass
class Selection:
    task: str
    subgroup: frozenset
    generators: List[int]
    order: int
    scores: Dict[int, float]          # candidate index -> validation score
    best_score: float
    candidates: List[frozenset] = field(repr=False, default_factory=list)


def drop_constant_columns(F: np.ndarray, rel: float = 1e-8) -> np.ndarray:
    """Columns whose spread is at floating-point level relative to the data scale.  Standardizing
    them would amplify round-off (which can carry group information) into unit-variance features."""
    sd = F.std(0)
    scale = max(np.abs(F).max(), 1e-12)
    return np.where(sd > rel * scale)[0]


def _fit_score(Ftr, ytr, Fva, yva, kind: str, alpha: float = 1.0) -> float:
    from sklearn.linear_model import Ridge, RidgeClassifier
    from sklearn.preprocessing import StandardScaler
    keep = drop_constant_columns(Ftr)
    Ftr, Fva = Ftr[:, keep], Fva[:, keep]
    if Ftr.shape[1] == 0:  # the quotient removed everything: predict the majority class / the mean
        if kind == "class":
            return float(np.mean(yva == np.bincount(ytr).argmax()))
        return 0.0
    sc = StandardScaler().fit(Ftr)
    A, B = sc.transform(Ftr), sc.transform(Fva)
    if kind == "class":
        return float(RidgeClassifier(alpha=alpha).fit(A, ytr).score(B, yva))
    if kind == "circular":
        Y = np.stack([np.cos(ytr), np.sin(ytr)], 1)
        P = Ridge(alpha=alpha).fit(A, Y).predict(B)
        T = np.stack([np.cos(yva), np.sin(yva)], 1)
        return float(1 - ((P - T) ** 2).sum() / ((T - T.mean(0)) ** 2).sum())
    return float(Ridge(alpha=alpha).fit(A, ytr).score(B, yva))


def select_subgroup(G: FiniteGroup, Ztr, ytr, Zva, yva, kind: str, candidates: Sequence[frozenset],
                    tol: float = 0.02, task: str = "") -> Selection:
    """Largest subgroup whose quotient view solves the task within `tol` of the best candidate
    (loss + log|H| complexity with a tolerance, the note's selection by Omega_l)."""
    scores = {}
    for i, H in enumerate(candidates):
        scores[i] = _fit_score(features_at_identity(quotient_view(G, Ztr, H)), ytr,
                               features_at_identity(quotient_view(G, Zva, H)), yva, kind)
    best = max(scores.values())
    ok = [i for i, s in scores.items() if s >= best - tol]
    pick = max(ok, key=lambda i: (len(candidates[i]), scores[i]))
    H = candidates[pick]
    return Selection(task, H, generating_set(G, H), len(H), scores, best, list(candidates))


# ------------------------------------------------------------------------------- layers
@dataclass
class LayerSpec:
    subgroups: List[frozenset]                  # one per view (selected per task)
    interactions: bool = False                  # phi_i (x) phi_j for all pairs
    residual: bool = False                      # carry z_l itself (the note's k^res)
    activation: Optional[str] = None            # None | "tanh" | "relu" | "square" | "gelu" | "linear"
    width: int = 64                             # random-feature width when activation is set
    seed: int = 0


def _act(name, U):
    if name == "tanh":
        return np.tanh(U)
    if name == "relu":
        return np.maximum(U, 0)
    if name == "square":
        return U ** 2
    if name == "gelu":
        from scipy.special import erf
        return 0.5 * U * (1 + erf(U / np.sqrt(2)))
    return U


def build_layer(G: FiniteGroup, Z: np.ndarray, spec: LayerSpec) -> Tuple[np.ndarray, Dict]:
    """Z_{l+1} from Z_l (both right-orbit tables).  Every block is a function of the views, so
    the construction commutes with the bookkeeping of right orbits."""
    views = [quotient_view(G, Z, H) for H in spec.subgroups]
    parts, blocks = [], []
    for i, V in enumerate(views):
        parts.append(V)
        blocks.append(("view", i))
    if spec.interactions:
        for i, j in combinations(range(len(views)), 2):
            P = np.einsum("ngi,ngj->ngij", views[i], views[j]).reshape(Z.shape[0], Z.shape[1], -1)
            parts.append(P)
            blocks.append(("interaction", (i, j)))
    if spec.residual:
        parts.append(Z)
        blocks.append(("residual", None))
    Zn = np.concatenate(parts, axis=2)
    if spec.activation:
        rng = np.random.default_rng(spec.seed + 99)
        W = rng.normal(size=(Zn.shape[2], spec.width)) / np.sqrt(Zn.shape[2])
        Zn = _act(spec.activation, Zn @ W)   # no bias: keeps the parity argument exact
        blocks = [("activation", spec.activation)]
    return Zn, {"blocks": blocks, "dims": [p.shape[2] for p in parts], "views": views}
