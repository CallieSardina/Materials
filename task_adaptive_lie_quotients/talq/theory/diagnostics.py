"""Exact diagnostics on noise-free function tables (Zgrid[j, g] = z(x(g, theta_j)))."""
from __future__ import annotations

from typing import Dict, Iterable, List

import numpy as np

from ..eval.defect import equivariance_defect
from ..groups import harmonic as hm
from ..groups.finite import FiniteGroup, normalizer


def on_G(Zgrid: np.ndarray) -> np.ndarray:
    """Average over the nuisance grid: (n_theta, |G|, d) -> (|G|, d)."""
    return Zgrid.mean(0)


def readout_rank(Fg: np.ndarray, tol: float = 1e-6) -> int:
    """Dimension of the affine readout space of a feature map, as functions on G."""
    return hm.function_space_basis(Fg, include_constants=True, tol=tol).shape[1]


def readout_projector(Fg: np.ndarray, tol: float = 1e-6) -> np.ndarray:
    B = hm.function_space_basis(Fg, include_constants=True, tol=tol)
    return B @ B.T


def defects(G: FiniteGroup, Zgrid: np.ndarray, side: str) -> np.ndarray:
    """Per-element normalized defect of the right (or left) translation at this layer."""
    Z = np.transpose(Zgrid, (1, 0, 2))  # (|G|, n_theta, d)
    out = np.zeros(G.order)
    for a in range(G.order):
        out[a] = equivariance_defect(G, Z, [a], side=side)["defect"] if a != G.identity else 0.0
    return out


def predicted_right_symmetries(G: FiniteGroup, subgroups: Iterable) -> frozenset:
    """Right translations that act linearly (zero defect) on a layer built from equally weighted
    quotient views of the given subgroups: the elements a whose conjugation permutes the
    configuration, {a H_i a^-1}_i = {H_i}_i as a multiset.  It contains the common normalizer
    ∩_i N_G(H_i) and adds elements that swap views of conjugate subgroups."""
    from collections import Counter
    Hs = [frozenset(H) for H in subgroups]
    base = Counter(Hs)
    return frozenset(a for a in range(G.order) if Counter(G.conjugate(H, a) for H in Hs) == base)


def common_normalizer(G: FiniteGroup, subgroups: Iterable) -> frozenset:
    S = frozenset(range(G.order))
    for H in subgroups:
        S &= normalizer(G, H)
    return S


def isotypic_dims(Fg: np.ndarray, comps, tol: float = 1e-6) -> Dict[str, float]:
    B = hm.function_space_basis(Fg, include_constants=True, tol=tol)
    return {k: round(v, 4) for k, v in hm.isotypic_profile(B, comps).items()}
