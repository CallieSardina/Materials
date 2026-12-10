"""Spectral diagnostics of learned quotient views (note, section 2 and Lemma 2)."""
from __future__ import annotations

from itertools import combinations
from typing import Dict, List, Sequence

import numpy as np
import torch

from ..groups import harmonic as hm
from ..groups.lie import normalized_commutator


def readout_projector(Fg: np.ndarray, rank_tol: float = 1e-3) -> np.ndarray:
    """Projector onto the affine readout space of a view, as functions on G."""
    B = hm.function_space_basis(Fg, include_constants=True, tol=rank_tol)
    return B @ B.T


def composite_spectrum(projectors: Sequence[np.ndarray], weights=None) -> np.ndarray:
    return np.sort(np.linalg.eigvalsh(hm.composite_operator(projectors, weights)))[::-1]


def view_principal_angles(P1: np.ndarray, P2: np.ndarray) -> np.ndarray:
    return np.degrees(hm.principal_angles(hm.range_basis(P1), hm.range_basis(P2)))


def projector_distance(P: np.ndarray, Q: np.ndarray) -> float:
    """||P - Q||_F^2 / (rank P + rank Q): 0 iff equal, 1 iff orthogonal ranges."""
    return float(((P - Q) ** 2).sum() / (np.trace(P) + np.trace(Q)))


@torch.no_grad()
def commutator_map(gens: Sequence) -> np.ndarray:
    n = len(gens)
    M = np.zeros((n, n))
    mats = [g.matrix() if g is not None else None for g in gens]
    for i, j in combinations(range(n), 2):
        if mats[i] is not None and mats[j] is not None:
            M[i, j] = M[j, i] = float(normalized_commutator(mats[i], mats[j]))
    return M
