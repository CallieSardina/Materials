"""Equivariance defect E_l(G), normalized displacement and group-law residuals (note, sec. 3).

Given latents Z[g, j] for every group element g and nuisance index j, and a candidate action
on inputs (right translation g -> g a, or left translation g -> a g):
    rho(a)      = argmin_{orthogonal R} sum ||Z[g a, j] - R Z[g, j]||^2   (Procrustes)
    defect      = E ||z(T_a x) - rho(a) z(x)||^2 / Var(z)
    displacement= E ||z(T_a x) - z(x)||^2 / Var(z)          (a trivial action has zero defect)
    law residual= mean_{a,b} ||rho(a) rho(b) - rho(ab)||_F^2 / d
"""
from __future__ import annotations

from typing import Dict, Iterable, Sequence

import numpy as np

from ..groups.finite import FiniteGroup


def procrustes(A: np.ndarray, B: np.ndarray) -> np.ndarray:
    """Orthogonal R minimizing ||B - A R^T||_F (rows are samples)."""
    U, _, Vt = np.linalg.svd(B.T @ A)
    return U @ Vt


def equivariance_defect(G: FiniteGroup, Z: np.ndarray, elements: Iterable[int], side: str = "right") -> Dict[str, float]:
    """Z: (|G|, n_nuisance, d)."""
    Zc = Z - Z.reshape(-1, Z.shape[-1]).mean(0)
    var = (Zc ** 2).sum(-1).mean()
    elements = list(elements)
    rhos, defects, disps = {}, [], []
    for a in elements:
        tgt = G.mul[:, a] if side == "right" else G.mul[a, :]
        A = Zc.reshape(-1, Z.shape[-1])
        B = Zc[tgt].reshape(-1, Z.shape[-1])
        R = procrustes(A, B)
        rhos[a] = R
        defects.append(((B - A @ R.T) ** 2).sum(1).mean() / var)
        disps.append(((B - A) ** 2).sum(1).mean() / var)
    law = []
    for a in elements:
        for b in elements:
            ab = int(G.mul[b, a]) if side == "right" else int(G.mul[a, b])
            if ab in rhos:
                # right action: (g b) a = g (b a), so rho(ba) should equal rho(a) rho(b)
                lhs = rhos[a] @ rhos[b]
                law.append(((lhs - rhos[ab]) ** 2).sum() / Z.shape[-1])
    nontriv = [x for a, x in zip(elements, defects) if a != G.identity]
    nontriv_disp = [x for a, x in zip(elements, disps) if a != G.identity]
    return {"defect": float(np.mean(nontriv)) if nontriv else 0.0,
            "displacement": float(np.mean(nontriv_disp)) if nontriv_disp else 0.0,
            "law_residual": float(np.mean(law)) if law else 0.0}
