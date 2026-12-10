"""
qcore: shared building blocks for the quotient-representation pipeline (stages 1-5).

Generalizes quotient_encoder.py from Ag-Sn-Se to any elements:
  * neighbour densities are weighted by a few fixed element-property channels
    (constant, electronegativity, radius, group) instead of one-hot species, so the
    feature size does not grow with the number of elements;
  * several invariant "views" can be combined (Proposition 1: joint information):
      power   - power spectrum, degree 2, O(3)-invariant
      pseudo  - triple products and v.ax([Q,Q]), degree 3, pseudoscalar (SO(3) keeps sign)
      bispec  - v.Q.v and tr(QQQ), degree 3, O(3)-invariant
      pdd     - sorted distances to the k nearest neighbours (pointwise distance distribution row)
  * per-atom features can be computed for a subset of atoms (orbit representatives),
    which is what the asymmetric-unit computation in stage 3 uses.
"""
from __future__ import annotations

import itertools
import warnings
from dataclasses import dataclass, field

import numpy as np
try:
    from scipy.special import sph_harm  # legacy SciPy API
except ImportError:
    sph_harm = None  # SciPy >= 1.15 may expose only sph_harm_y

from quotient_encoder import axial_pairs  # real-SH generator construction for l = 3 pseudoscalars

warnings.filterwarnings("ignore")


# --------------------------------------------------------------------------
# Element channels
# --------------------------------------------------------------------------
_ELEMENT_TABLE = None


def _element_table():
    """Standardized (electronegativity, radius, group) for Z = 1..86, plus a constant channel."""
    global _ELEMENT_TABLE
    if _ELEMENT_TABLE is None:
        from pymatgen.core import Element
        rows = {}
        for z in range(1, 87):
            el = Element.from_Z(z)
            x = el.X if el.X and not np.isnan(el.X) else np.nan
            r = el.atomic_radius or el.atomic_radius_calculated
            rows[el.symbol] = [x, float(r) if r else np.nan, float(el.group)]
        M = np.array(list(rows.values()), dtype=float)
        mu, sd = np.nanmean(M, 0), np.nanstd(M, 0)
        M = np.where(np.isnan(M), mu, M)
        M = (M - mu) / sd
        _ELEMENT_TABLE = {s: np.concatenate([[1.0], M[i]]) for i, s in enumerate(rows)}
    return _ELEMENT_TABLE


def element_channels(symbol: str) -> np.ndarray:
    return _element_table()[symbol]


N_CHEM = 4  # constant, electronegativity, radius, group


# --------------------------------------------------------------------------
# Configuration
# --------------------------------------------------------------------------
@dataclass
class FeatureConfig:
    cutoff: float = 6.0
    n_radial: int = 6
    l_max: int = 3
    views: tuple = ("power",)
    group: str = "O3"            # "SO3": pseudoscalars keep their sign; "O3": squared
    pdd_k: int = 24
    bispec_total_only: bool = True  # degree-3 scalars from the constant channel only (small)

    @property
    def n_channels(self):
        return N_CHEM * self.n_radial


def radial_basis(r, n_radial, cutoff, r_min=1.0):
    centers = np.linspace(r_min, cutoff, n_radial)
    width = (cutoff - r_min) / max(n_radial - 1, 1)
    fc = 0.5 * (np.cos(np.pi * np.clip(r / cutoff, 0, 1)) + 1.0)
    return np.exp(-((r[:, None] - centers[None, :]) / width) ** 2) * fc[:, None]


def real_sph_harm(l, unit):
    """Real orthonormal spherical harmonics for Cartesian direction vectors.

    Current SciPy uses sph_harm_y(n, m, theta_polar, phi_azimuth).
    The legacy sph_harm(m, n, theta_azimuth, phi_polar) API is supported too.
    """
    unit = np.asarray(unit, dtype=np.float64)
    if unit.ndim != 2 or unit.shape[1] != 3:
        raise ValueError(f"Expected direction array with shape (N, 3), got {unit.shape}")
    if not np.isfinite(unit).all():
        raise ValueError("Spherical-harmonic input directions contain NaN/Inf")
    norms = np.linalg.norm(unit, axis=1)
    if np.any(norms <= 1e-14):
        raise ValueError("Spherical-harmonic input contains a zero-length direction")
    unit = unit / norms[:, None]

    theta = np.arccos(np.clip(unit[:, 2], -1.0, 1.0))  # polar angle
    phi = np.arctan2(unit[:, 1], unit[:, 0])           # azimuth
    out = np.empty((len(unit), 2 * l + 1), dtype=np.float64)
    try:
        from scipy.special import sph_harm_y
    except ImportError:
        sph_harm_y = None

    for m in range(-l, l + 1):
        if sph_harm_y is not None:
            y = sph_harm_y(l, abs(m), theta, phi)
        else:
            y = sph_harm(abs(m), l, phi, theta)
        if m < 0:
            out[:, m + l] = np.sqrt(2.0) * (-1) ** m * y.imag
        elif m == 0:
            out[:, l] = y.real
        else:
            out[:, m + l] = np.sqrt(2.0) * (-1) ** m * y.real

    if not np.isfinite(out).all():
        raise FloatingPointError(f"Non-finite real spherical harmonics for l={l}")
    return out


def neighbour_list(structure, cutoff):
    ci, ni, images, dist = structure.get_neighbor_list(r=cutoff)
    frac = structure.frac_coords
    vec = (frac[ni] + images - frac[ci]) @ structure.lattice.matrix
    keep = dist > 1e-8
    return ci[keep], ni[keep], vec[keep], dist[keep]


def signed_log(x):
    return np.sign(x) * np.log1p(np.abs(x))


# --------------------------------------------------------------------------
# Per-atom invariant features
# --------------------------------------------------------------------------
def atom_invariants(structure, cfg: FeatureConfig, centers=None, nb=None):
    """Invariant features for the atoms in `centers` (default: all).

    Returns dict with
      X       (n_centers, D) invariant features (signed-log compressed)
      Z       (n_centers,) atomic numbers of the centres
      graph   (ci_local, ni_global, dist) edges from centres to all neighbours
      v       (n_centers, K, 3) l = 1 vectors (equivariant, for symmetry checks)
    """
    ci, ni, vec, dist = nb if nb is not None else neighbour_list(structure, cfg.cutoff)
    n = len(structure)
    centers = np.arange(n) if centers is None else np.asarray(centers)
    local = -np.ones(n, dtype=int); local[centers] = np.arange(len(centers))
    m = local[ci] >= 0
    ci_l, ni_g, vec, dist = local[ci[m]], ni[m], vec[m], dist[m]
    nc = len(centers)

    W = np.array([element_channels(sp.symbol) for sp in structure.species])     # (n, C)
    g = radial_basis(dist, cfg.n_radial, cfg.cutoff)                              # (E, N)
    wg = (W[ni_g][:, :, None] * g[:, None, :]).reshape(len(dist), -1)            # (E, K)
    unit = vec / dist[:, None]
    K = wg.shape[1]

    feats = []
    A = []
    for l in range(cfg.l_max + 1):
        Y = real_sph_harm(l, unit)
        a = np.zeros((nc, K, 2 * l + 1))
        np.add.at(a, ci_l, wg[:, :, None] * Y[:, None, :])
        A.append(a)
    v = np.stack([A[1][..., 2], A[1][..., 0], A[1][..., 1]], axis=-1)            # (nc, K, 3), x,y,z
    outer = unit[:, :, None] * unit[:, None, :] - np.eye(3) / 3.0
    Q = np.zeros((nc, K, 3, 3))
    np.add.at(Q, ci_l, wg[:, :, None, None] * outer[:, None])

    iu = np.triu_indices(K)
    if "power" in cfg.views:
        ps = [np.einsum("ikm,ijm->ikj", a, a)[:, iu[0], iu[1]] / np.sqrt(2 * l + 1) for l, a in enumerate(A)]
        feats.append(np.concatenate(ps, axis=1))
    if "pseudo" in cfg.views:
        t = np.array(list(itertools.combinations(range(K), 3)))
        trip = np.linalg.det(np.stack([v[:, t[:, 0]], v[:, t[:, 1]], v[:, t[:, 2]]], -1))
        pr = np.array(list(itertools.combinations(range(K), 2)))
        comm = np.einsum("ipab,ipbc->ipac", Q[:, pr[:, 0]], Q[:, pr[:, 1]])
        comm = comm - np.swapaxes(comm, -1, -2)
        ax = np.stack([comm[..., 1, 2], comm[..., 2, 0], comm[..., 0, 1]], -1)
        mixed = np.einsum("iak,ipk->iap", v, ax).reshape(nc, -1)
        mixed3 = np.einsum("iak,ipk->iap", v, axial_pairs(A[3], pr, 3)).reshape(nc, -1) if cfg.l_max >= 3 else np.zeros((nc, 0))
        ps_ = np.concatenate([trip, mixed, mixed3], 1)
        feats.append(ps_ if cfg.group == "SO3" else ps_ ** 2)
    if "bispec" in cfg.views:
        sel = np.arange(cfg.n_radial) if cfg.bispec_total_only else np.arange(K)  # constant channel first
        vs, Qs = v[:, sel], Q[:, sel]
        k = len(sel)
        vqv = np.einsum("iak,ibkl,icl->iabc", vs, Qs, vs)
        ia, ic = np.triu_indices(k)
        b1 = np.moveaxis(vqv[:, ia, :, ic], 0, 1).reshape(nc, -1)
        tri = np.array([c for c in itertools.combinations_with_replacement(range(k), 3)])
        b2 = np.einsum("iab,ibc,ica->i", Qs[:, tri[:, 0]].reshape(-1, 3, 3), Qs[:, tri[:, 1]].reshape(-1, 3, 3),
                       Qs[:, tri[:, 2]].reshape(-1, 3, 3)).reshape(nc, -1)
        feats.append(np.concatenate([b1, b2], 1))
    if "pdd" in cfg.views:
        rows = np.full((nc, cfg.pdd_k), cfg.cutoff)
        for i in range(nc):
            d = np.sort(dist[ci_l == i])[:cfg.pdd_k]
            rows[i, :len(d)] = d
        feats.append(rows)
    X = signed_log(np.concatenate(feats, axis=1))
    Z = np.array([structure.species[i].Z for i in centers])
    scale = float(np.abs(wg).sum() / max(nc, 1))  # typical per-atom density magnitude (for residuals)
    return {"X": X, "Z": Z, "graph": (ci_l, ni_g, dist), "v": v, "centers": centers, "scale": scale}


# --------------------------------------------------------------------------
# Pooling (structure-level, invariant to atom order and supercells)
# --------------------------------------------------------------------------
def pool(X, structure_or_species, weights=None, mode="meanstd"):
    """Pool per-atom rows. `weights` are orbit multiplicities in the asymmetric-unit case.
    Element-channel-weighted means keep which element has which environment."""
    species = structure_or_species.species if hasattr(structure_or_species, "species") else structure_or_species
    Wc = np.array([element_channels(getattr(s, "symbol", s)) for s in species])
    w = np.ones(len(X)) if weights is None else np.asarray(weights, float)
    w = w / w.sum()
    mean = w @ X
    blocks = [mean, np.sqrt(np.maximum(w @ (X - mean) ** 2, 0))]
    blocks += [(w * Wc[:, c]) @ X for c in range(1, Wc.shape[1])]
    if mode in ("moments", "quantiles"):
        sd = blocks[1]
        ok = sd > 1e-3 * (np.abs(mean) + 1.0)          # skip near-constant features (rounding noise)
        zc = np.where(ok, (X - mean) / np.where(ok, sd, 1.0), 0.0)
        blocks += [w @ zc ** 3, w @ zc ** 4]
    if mode == "quantiles":
        order = np.argsort(X, axis=0)
        cw = np.cumsum(w[order], axis=0)
        for q in (0.1, 0.5, 0.9):
            idx = np.argmax(cw >= q - 1e-9, axis=0)   # tolerance keeps supercells (duplicated atoms) identical
            blocks.append(X[order[idx, np.arange(X.shape[1])], np.arange(X.shape[1])])
    return np.concatenate(blocks)


# --------------------------------------------------------------------------
# Random-weight quotient network (numpy): used for faithfulness tests (stage 2/3)
# --------------------------------------------------------------------------
class RandomQuotientNet:
    def __init__(self, cfg: FeatureConfig, width=96, n_mp=1, pooling="meanstd", seed=0, mp_cutoff=None):
        self.cfg, self.width, self.n_mp, self.pooling, self.seed = cfg, width, n_mp, pooling, seed
        self.mp_cutoff = mp_cutoff or cfg.cutoff
        self._W = None

    def _init(self, d_in):
        rng = np.random.default_rng(self.seed)
        w = self.width
        self._W = {"in": rng.normal(0, 1 / np.sqrt(d_in), (d_in, w)),
                   "r": rng.normal(0, 1 / np.sqrt(self.cfg.n_radial), (self.cfg.n_radial, w)),
                   "msg": [rng.normal(0, 1 / np.sqrt(w), (w, w)) for _ in range(self.n_mp)],
                   "upd": [rng.normal(0, 1 / np.sqrt(2 * w), (2 * w, w)) for _ in range(self.n_mp)]}

    def node_features(self, structure, orbit=None):
        """orbit: output of orbit_graph(); if given, compute only on orbit representatives."""
        centers = None if orbit is None else orbit["reps"]
        f = atom_invariants(structure, self.cfg, centers=centers)
        X = f["X"]
        if self._W is None:
            self._init(X.shape[1])
        h = np.tanh(X @ self._W["in"])
        ci_l, ni_g, dist = f["graph"]
        keep = dist <= self.mp_cutoff
        ci_l, ni_g, dist = ci_l[keep], ni_g[keep], dist[keep]
        # neighbour features: in full mode index atoms directly; in orbit mode map atoms -> representative row
        nb_row = ni_g if orbit is None else orbit["atom_to_rep_row"][ni_g]
        phi = radial_basis(dist, self.cfg.n_radial, self.mp_cutoff) @ self._W["r"]
        for t in range(self.n_mp):
            msg = np.zeros_like(h)
            np.add.at(msg, ci_l, phi * (h[nb_row] @ self._W["msg"][t]))
            h = np.tanh(np.concatenate([h, msg / 10.0], 1) @ self._W["upd"][t])
        return h, f

    def embed(self, structure, orbit=None, return_nodes=False):
        h, f = self.node_features(structure, orbit)
        species = [structure.species[i] for i in f["centers"]]
        weights = None if orbit is None else orbit["multiplicity"]
        z = pool(h, species, weights=weights, mode=self.pooling)
        return (z, h) if return_nodes else z


# --------------------------------------------------------------------------
# Orbit (asymmetric-unit) graph
# --------------------------------------------------------------------------
def orbit_graph(structure, symprec=1e-3, proper_only=False):
    """Orbit representatives, multiplicities and atom -> representative-row map.
    proper_only=True uses only the proper-rotation part of the space group (SO(3) quotient)."""
    from pymatgen.symmetry.analyzer import SpacegroupAnalyzer
    ds = SpacegroupAnalyzer(structure, symprec=symprec).get_symmetry_dataset()
    if not proper_only:
        eq = np.asarray(ds.equivalent_atoms)
    else:
        frac = structure.frac_coords % 1.0
        parent = list(range(len(structure)))

        def find(i):
            while parent[i] != i:
                parent[i] = parent[parent[i]]; i = parent[i]
            return i
        for R, t in zip(ds.rotations, ds.translations):
            if np.linalg.det(R) < 0:
                continue
            img = (frac @ R.T + t) % 1.0
            for i, x in enumerate(img):
                d = np.abs(frac - x); d = np.minimum(d, 1 - d)
                j = int(np.argmin(np.linalg.norm(d @ structure.lattice.matrix, axis=1)))
                parent[find(i)] = find(j)
        eq = np.array([find(i) for i in range(len(structure))])
    reps = np.unique(eq)
    row = {r: k for k, r in enumerate(reps)}
    atom_to_rep_row = np.array([row[e] for e in eq])
    mult = np.bincount(atom_to_rep_row, minlength=len(reps))
    return {"reps": reps, "atom_to_rep_row": atom_to_rep_row, "multiplicity": mult, "dataset": ds}


def site_symmetry_ops_cart(structure, rep, ds):
    """Cartesian rotations of the site-symmetry group of atom `rep`."""
    L = structure.lattice.matrix
    f = structure.frac_coords[rep] % 1.0
    ops = []
    for R, t in zip(ds.rotations, ds.translations):
        x = (R @ f + t) % 1.0
        d = np.abs(x - f); d = np.minimum(d, 1 - d)
        if np.linalg.norm(d @ L) < 1e-3:
            ops.append(L.T @ R @ np.linalg.inv(L.T))
    return np.array(ops)
