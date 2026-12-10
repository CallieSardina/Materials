"""Recovery metrics: does a task's learned quotient match the true symmetry?

Tier 1 (finite groups): features are turned into functions on G by averaging over the
nuisance grid.  Fibers of the quotient are compared with the true coset partition.
Tier 2 (continuous factors): sensitivity of each task's quotient to each generative factor.
"""
from __future__ import annotations

from typing import Callable, Dict, List, Optional, Sequence

import numpy as np
import torch
from sklearn.cluster import AgglomerativeClustering
from sklearn.metrics import adjusted_rand_score

from ..groups.finite import FiniteGroup


@torch.no_grad()
def collect_task_features(model, X: torch.Tensor, batch_size: int = 2048):
    """Returns {task: [depth -> (N, view_dim) array]} and per-depth whitened latents zt."""
    model.eval()
    feats: Dict[str, List[list]] = {}
    zts: List[list] = []
    for s in range(0, X.shape[0] if not isinstance(X, list) else X[0].shape[0], batch_size):
        xb = X[s:s + batch_size] if not isinstance(X, list) else [x[s:s + batch_size] for x in X]
        out = model(xb)
        for t, phis in out["task_phis"].items():
            feats.setdefault(t, [[] for _ in phis])
            for l, p in enumerate(phis):
                feats[t][l].append(p.numpy())
        if not zts:
            zts = [[] for _ in out["depth_outs"]]
        for l, d in enumerate(out["depth_outs"]):
            zts[l].append(d["zt"].numpy())
    feats = {t: [np.concatenate(v) for v in layers] for t, layers in feats.items()}
    return feats, [np.concatenate(v) for v in zts]


@torch.no_grad()
def collect_invariants(model, X: torch.Tensor) -> Dict[str, List[np.ndarray]]:
    """Raw quotient invariants (before projection) per task and depth."""
    model.eval()
    out = model(X)
    res = {}
    for i, t in enumerate(model.tasks):
        res[t.name] = []
        for bank, d in zip(model.depth_banks(), out["depth_outs"]):
            res[t.name].append(bank.views[i].invariants(d["zt"]).numpy())
    return res


def to_functions_on_G(F: np.ndarray, g: np.ndarray, order: int) -> np.ndarray:
    """Average rows with the same group element: (N, m) -> (|G|, m)."""
    out = np.zeros((order, F.shape[1]))
    np.add.at(out, g, F)
    cnt = np.bincount(g, minlength=order)[:, None]
    return out / np.maximum(cnt, 1)


def _standardize(F):
    F = F - F.mean(0)
    s = np.sqrt((F ** 2).sum(1).mean())
    return F / (s + 1e-12)


def fiber_ari(Fg: np.ndarray, coset_labels: np.ndarray) -> float:
    """ARI between a clustering of the per-element features into [G:K] clusters and the cosets."""
    k = int(coset_labels.max() + 1)
    if k == 1:
        return 1.0
    if k == len(coset_labels):  # trivial K: every element its own fiber
        return 1.0 if np.unique(np.round(Fg, 6), axis=0).shape[0] == k else 0.0
    cl = AgglomerativeClustering(n_clusters=k, linkage="average").fit_predict(_standardize(Fg))
    return float(adjusted_rand_score(coset_labels, cl))


def fiber_ratio(Fg: np.ndarray, coset_labels: np.ndarray) -> float:
    """Within-coset variance / total variance (0 = features constant on cosets)."""
    F = _standardize(Fg)
    within = 0.0
    for c in np.unique(coset_labels):
        Fc = F[coset_labels == c]
        within += ((Fc - Fc.mean(0)) ** 2).sum()
    return float(within / ((F - F.mean(0)) ** 2).sum().clip(1e-12))


def recovered_stabilizer(G: FiniteGroup, Fg: np.ndarray, tol: float = 0.05) -> frozenset:
    """{h : mean_g ||F(g h) - F(g)||^2 <= tol * mean pairwise distance^2}."""
    F = _standardize(Fg)
    scale = 2 * (F ** 2).sum(1).mean()
    return frozenset(h for h in range(G.order) if ((F[G.mul[:, h]] - F) ** 2).sum(1).mean() <= tol * scale)


def stabilizer_profile(G: FiniteGroup, Fg: np.ndarray) -> np.ndarray:
    """Normalized right-translation displacement for every h (0 = exact symmetry of the code)."""
    F = _standardize(Fg)
    scale = 2 * (F ** 2).sum(1).mean()
    return np.array([((F[G.mul[:, h]] - F) ** 2).sum(1).mean() / scale for h in range(G.order)])


def jaccard(a: frozenset, b: frozenset) -> float:
    return len(a & b) / max(1, len(a | b))


@torch.no_grad()
def factor_sensitivity(feature_fn: Callable[[torch.Tensor], np.ndarray], X: torch.Tensor,
                       X_perturbed: Dict[str, torch.Tensor]) -> Dict[str, float]:
    """S_f = E||phi(x_f) - phi(x)||^2 / E||phi(x) - phi(x')||^2 (x' an independent sample)."""
    base = feature_fn(X)
    perm = np.random.default_rng(0).permutation(base.shape[0])
    denom = ((base - base[perm]) ** 2).sum(1).mean() + 1e-12
    return {f: float(((feature_fn(Xp) - base) ** 2).sum(1).mean() / denom) for f, Xp in X_perturbed.items()}


@torch.no_grad()
def match_group_elements(gen, Zt: np.ndarray, G: FiniteGroup, side: str = "right", nuisance_shifts: bool = True) -> Dict:
    """Which transformations does a FINITE generator implement on the latent?

    Zt: whitened latents (|G|, n_theta, d) on a uniform nuisance-phase grid.  For every element
    R_j of the generated group we find the (h, s) minimising
        E || R_j z(g, theta_i) - z(g h, theta_{i+s}) ||^2 / Var
    over group elements h and nuisance shifts s (s = 0 only if nuisance_shifts is False).
    A generator implementing right multiplication by K matches h in K with s = 0; one that
    rotates the nuisance circle matches h = e with s != 0."""
    Z = torch.tensor(Zt, dtype=torch.float32)
    nth = Z.shape[1]
    flat = Z.reshape(-1, Z.shape[-1])
    var = float(((flat - flat.mean(0)) ** 2).sum(1).mean())
    orb = gen.orbit(flat, training=False).reshape(-1, *Z.shape)  # (n_elem, |G|, n_theta, d)
    shifts = range(nth) if nuisance_shifts else [0]
    matched, mshift, residuals, res_K_only = [], [], [], []
    for j in range(orb.shape[0]):
        best, best_s, best_r = None, 0, np.inf
        best_noshift = np.inf
        for h in range(G.order):
            tgt = Z[G.mul[:, h]] if side == "right" else Z[G.mul[h, :]]
            for sft in shifts:
                r = float(((orb[j] - torch.roll(tgt, -sft, dims=1)) ** 2).sum(-1).mean()) / var
                if r < best_r:
                    best, best_s, best_r = h, sft, r
                if sft == 0:
                    best_noshift = min(best_noshift, r)
        matched.append(best)
        mshift.append(best_s)
        residuals.append(best_r)
    S = frozenset(matched)
    return {"elements": matched, "shifts": mshift, "residuals": residuals, "set": S, "is_subgroup": G.is_subgroup(S),
            "implements_nuisance_rotation": bool(all(h == G.identity for h in matched) and any(mshift))}


@torch.no_grad()
def tangent_alignment(gen, zt: torch.Tensor, tangents: torch.Tensor) -> float:
    """Mean squared cosine between a factor's tangent vectors and the generator's orbit tangent
    space at the same points (span{A_k z} over the generator's planes).  1 = the generator moves
    points exactly along the factor; ~(planes / d) = chance."""
    if not hasattr(gen, "frame"):
        A = gen.matrix()
        basis = (zt @ A.T)[:, :, None]  # (N, d, 1)
    else:
        U, V = gen.frame()
        a, b = zt @ U, zt @ V
        # tangent of plane k at z: -b_k u_k + a_k v_k ; for u1 all planes move together
        per_plane = -b[:, None, :] * U[None] + a[:, None, :] * V[None]  # (N, d, k)
        basis = per_plane.sum(-1, keepdim=True) if getattr(gen, "mode", "u1") == "u1" else per_plane
    Q, _ = torch.linalg.qr(basis)
    proj = torch.einsum("ndk,nd->nk", Q, tangents)
    num = proj.pow(2).sum(-1)
    den = tangents.pow(2).sum(-1).clamp_min(1e-12)
    return float((num / den).mean())
