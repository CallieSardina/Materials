"""Harmonic analysis on L^2(G) for a finite group G (uniform measure).

Implements the objects of the Symmetry Evolution note:
  * quotient projectors P_H f(g) = |H|^{-1} sum_h f(g h)           (section 2)
  * composite operators T = sum_i w_i P_i and their spectra          (eq. 2)
  * isotypic (Peter-Weyl) decomposition of L^2(G)                    (section 3)
    computed WITHOUT character tables: class sums are central, so a random real
    combination of (C_k + C_k^T) acts as a scalar on each real isotypic component.
  * accessibility degree of each isotypic type under polynomial lifts (Prop. 3)
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List, Optional, Sequence

import numpy as np
from scipy.linalg import orth, subspace_angles

from .finite import FiniteGroup


# ---------------------------------------------------------------- operators
def right_translation(G: FiniteGroup, h: int) -> np.ndarray:
    """(R_h f)(g) = f(g h)."""
    n = G.order
    R = np.zeros((n, n))
    R[np.arange(n), G.mul[:, h]] = 1.0
    return R


def left_translation(G: FiniteGroup, a: int) -> np.ndarray:
    """(L_a f)(g) = f(a^{-1} g)."""
    n = G.order
    L = np.zeros((n, n))
    L[np.arange(n), G.mul[G.inv[a], :]] = 1.0
    return L


def quotient_projector(G: FiniteGroup, H: Sequence[int]) -> np.ndarray:
    """Orthogonal projector onto right-H-invariant functions (functions on G/H)."""
    n = G.order
    P = np.zeros((n, n))
    for h in H:
        P[np.arange(n), G.mul[:, h]] += 1.0 / len(H)
    return P


def composite_operator(projectors: Sequence[np.ndarray], weights: Optional[Sequence[float]] = None) -> np.ndarray:
    weights = np.ones(len(projectors)) if weights is None else np.asarray(weights, float)
    return sum(w * P for w, P in zip(weights, projectors))


def eq2_eigenvalues(w1: float, w2: float, theta: float):
    """Eigenvalues of w1 P1 + w2 P2 on a principal-angle plane (note, eq. 2)."""
    disc = np.sqrt((w1 - w2) ** 2 + 4 * w1 * w2 * np.cos(theta) ** 2)
    return (w1 + w2 + disc) / 2, (w1 + w2 - disc) / 2


def projectors_commute(P1: np.ndarray, P2: np.ndarray, tol: float = 1e-9) -> bool:
    return np.abs(P1 @ P2 - P2 @ P1).max() < tol


def range_basis(P: np.ndarray) -> np.ndarray:
    """Orthonormal basis of the range of an orthogonal projector."""
    w, V = np.linalg.eigh((P + P.T) / 2)
    return V[:, w > 0.5]


def principal_angles(A: np.ndarray, B: np.ndarray) -> np.ndarray:
    """Principal angles (radians, ascending) between column spans of A and B."""
    return np.sort(subspace_angles(A, B))


# ---------------------------------------------------------------- isotypic
@dataclass
class IsotypicComponent:
    basis: np.ndarray          # |G| x m orthonormal
    dim: int                   # m (= d_rho^2, or 2 d_rho^2 for a merged complex pair)
    eigenvalue: float
    character: np.ndarray      # normalized trace of left translation per element, tr(L_g|V)/m
    label: str

    @property
    def projector(self) -> np.ndarray:
        return self.basis @ self.basis.T


def class_sum_operator(G: FiniteGroup, cls: Sequence[int]) -> np.ndarray:
    n = G.order
    C = np.zeros((n, n))
    for c in cls:
        C[np.arange(n), G.mul[:, c]] += 1.0
    return C


def isotypic_decomposition(G: FiniteGroup, seed: int = 0, tol: float = 1e-6) -> List[IsotypicComponent]:
    rng = np.random.default_rng(seed)
    classes = G.conjugacy_classes()
    M = np.zeros((G.order, G.order))
    for cls in classes:
        C = class_sum_operator(G, cls)
        M += rng.normal() * (C + C.T)
    w, V = np.linalg.eigh(M)
    order = np.argsort(w)
    w, V = w[order], V[:, order]
    groups, start = [], 0
    scale = max(1.0, np.abs(w).max())
    for i in range(1, len(w) + 1):
        if i == len(w) or abs(w[i] - w[start]) > tol * scale:
            groups.append((start, i))
            start = i
    comps = []
    lefts = [left_translation(G, a) for a in range(G.order)]
    for s, e in groups:
        B = V[:, s:e]
        m = e - s
        chi = np.array([np.trace(B.T @ L @ B) for L in lefts]) / m
        is_trivial = np.allclose(B @ (B.T @ np.ones(G.order)), np.ones(G.order), atol=1e-6)
        if is_trivial:
            label = "trivial"
        elif m == 1:
            label = "1d:" + "".join("+" if c > 0 else "-" for c in np.round(chi[G.gen_indices]))
        else:
            label = f"dim{m}"
        comps.append(IsotypicComponent(B, m, float(w[s]), chi, label))
    comps.sort(key=lambda c: (c.label != "trivial", c.dim, c.label))
    seen: Dict[str, int] = {}
    for c in comps:  # distinct types with the same signature get distinct labels
        seen[c.label] = seen.get(c.label, 0) + 1
        if seen[c.label] > 1:
            c.label = f"{c.label}#{seen[c.label]}"
    return comps


def function_space_basis(F: np.ndarray, include_constants: bool = True, tol: float = 1e-8) -> np.ndarray:
    """Orthonormal basis of span(columns of F) (+ constants for affine readouts)."""
    F = np.asarray(F, float)
    if F.ndim == 1:
        F = F[:, None]
    if include_constants:
        F = np.concatenate([np.ones((F.shape[0], 1)), F], axis=1)
    U, s, _ = np.linalg.svd(F, full_matrices=False)
    if s.size == 0 or s[0] == 0:
        return np.zeros((F.shape[0], 0))
    return U[:, s > tol * s[0]]


def isotypic_profile(B: np.ndarray, comps: Sequence[IsotypicComponent]) -> Dict[str, float]:
    """Dimension of the function space span(B) carried by each isotypic component
    (tr(P_V P_i)); the values sum to dim V."""
    out: Dict[str, float] = {}
    for c in comps:
        out[c.label] = out.get(c.label, 0.0) + float(np.sum((c.basis.T @ B) ** 2))
    return out


def product_space(B: np.ndarray, degree: int, tol: float = 1e-8) -> np.ndarray:
    """Basis of span{f_1...f_q : f_i in span(B), 0 <= q <= degree} (Prop. 3)."""
    n = B.shape[0]
    S = np.ones((n, 1)) / np.sqrt(n)
    current = S
    for _ in range(degree):
        prods = (current[:, :, None] * B[:, None, :]).reshape(n, -1)
        current = function_space_basis(np.concatenate([current, prods], axis=1), include_constants=False, tol=tol)
    return current


def accessibility_degrees(B: np.ndarray, comps: Sequence[IsotypicComponent], max_degree: int = 4,
                          tol: float = 1e-6) -> Dict[str, Optional[int]]:
    """Least q at which each isotypic type occurs in degree-<=q products of span(B)."""
    degs: Dict[str, Optional[int]] = {c.label: None for c in comps}
    for q in range(0, max_degree + 1):
        S = product_space(B, q)
        prof = isotypic_profile(S, comps)
        for lab, e in prof.items():
            if degs[lab] is None and e > tol:
                degs[lab] = q
    return degs


# ---------------------------------------------------------------- kernels on G
def kernel_operator_eigenvalue(K: np.ndarray, f: np.ndarray) -> float:
    """Rayleigh quotient of the uniform-measure kernel operator (1/|G|) K on f."""
    Kf = K @ f / K.shape[0]
    return float(f @ Kf / (f @ f))


def polynomial_lift(K: np.ndarray, coeffs: Sequence[float]) -> np.ndarray:
    """k~ = sum_q a_q k^q (elementwise powers)."""
    return sum(a * K ** q for q, a in enumerate(coeffs))
