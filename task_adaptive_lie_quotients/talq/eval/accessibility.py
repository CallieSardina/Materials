"""Layerwise accessibility: isotypic profiles of readout spaces, accessibility degrees,
and linear probes (note, section 3 and test (iii))."""
from __future__ import annotations

from typing import Dict, Optional, Sequence

import numpy as np
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.preprocessing import StandardScaler

from ..groups import harmonic as hm


def readout_profile(Fg: np.ndarray, comps, rank_tol: float = 1e-3) -> Dict[str, float]:
    """Dimension of the layer's (affine) readout space in each isotypic type."""
    B = hm.function_space_basis(Fg, include_constants=True, tol=rank_tol)
    return hm.isotypic_profile(B, comps)


def readout_accessibility(Fg: np.ndarray, comps, max_degree: int = 3, rank_tol: float = 1e-3):
    B = hm.function_space_basis(Fg, include_constants=False, tol=rank_tol)
    return hm.accessibility_degrees(B, comps, max_degree)


def linear_probe(F_train, y_train, F_test, y_test, kind: str = "class", C: float = 1.0) -> float:
    sc = StandardScaler().fit(F_train)
    A, B = sc.transform(F_train), sc.transform(F_test)
    if kind == "class":
        clf = LogisticRegression(C=C, max_iter=2000).fit(A, y_train)
        return float(clf.score(B, y_test))
    reg = Ridge(alpha=1.0).fit(A, y_train)
    return float(reg.score(B, y_test))


def target_energy(Fg: np.ndarray, target: np.ndarray, rank_tol: float = 1e-3) -> float:
    """Fraction of a (centered) target function on G captured by the affine readout space."""
    B = hm.function_space_basis(Fg, include_constants=True, tol=rank_tol)
    t = target - target.mean()
    return float(np.sum((B.T @ t) ** 2) / max(np.sum(t ** 2), 1e-12))
