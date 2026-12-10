#!/usr/bin/env python3
"""
Quotient crystal encoder for Ag-Sn-Se (and any other chemical system).

Idea (following "Deep Learning as Symmetry Evolution"):
  * A crystal FILE is a description x. Many descriptions name the same crystal:
    rotations, translations (origin shift), atom reordering, a different unit-cell
    basis, or a supercell. These "description symmetries" form the nuisance group.
  * The encoder should output the QUOTIENT: one point per crystal, so all
    descriptions share a representation (invariance), while staying INJECTIVE on
    the quotient so no physical information is lost (Proposition 1: the joint code
    of several views is faithful when the intersection of their stabilizers is
    exactly the nuisance group, no larger).
  * Which group to quotient by is a modelling choice. Quotienting by O(3) merges a
    chiral crystal with its mirror image; quotienting by SO(3) keeps handedness.
    Handedness only becomes visible through an odd, degree-3 interaction of
    vector features (a triple product), the crystal analogue of the paper's D4
    handedness example.
  * The crystal's own space group S is the stabilizer: S-related atoms are the
    same "point" of the quotient, so node features must be constant on Wyckoff
    orbits (and distinct across orbits). Equivariant outputs (vectors, tensors)
    automatically lie in the subspace fixed by the point group P: Neumann's
    principle, i.e. the paper's statement that a quotient only admits irreducible
    types with a nonzero fixed subspace.

Architecture (numpy, untrained; every invariance below holds by construction):
  1. Equivariant layer: species-resolved neighbour densities expanded in real
     spherical harmonics, A[i, s, n, l, m] = sum_j g_n(r_ij) Y_lm(r_ij_hat), l <= 3.
  2. Invariant views from tensor-product interactions:
       power spectrum   p[i, s, t, n, k, l] = sum_m A[i,s,n,l,m] A[i,t,k,l,m]
                        (degree 2, O(3)-invariant: radial + angular information)
       pseudoscalars    det[v_a, v_b, v_c] of l = 1 channels, and
                        v_a . axial([Q_b, Q_c]) coupling l = 1 with two l = 2 channels, and
                        v_a . (A3_b^T J A3_c) coupling l = 1 with two l = 3 channels
                        (degree 3, SO(3)-invariant, flip sign under a mirror). The
                        second family is needed at sites on a 2-fold axis, where all
                        l = 1 vectors are parallel and every triple product vanishes; the
                        third at sites on a 3-fold axis, where the first two both vanish.
  3. One invariant message-passing layer (nonlinear lift, Proposition 3).
  4. Readout: per-species mean and standard deviation over atoms, plus
     composition. Means and spreads over atoms are unchanged by reordering and by
     supercells, so the output is a function of the crystal, not the file.

Run:  python quotient_encoder.py --cif-dir path/to/relaxed_cifs --out results/
"""
from __future__ import annotations

import argparse
import itertools
import json
import warnings
from pathlib import Path

import numpy as np
try:
    from scipy.special import sph_harm  # legacy SciPy API
except ImportError:
    sph_harm = None  # SciPy >= 1.15 may expose only sph_harm_y

warnings.filterwarnings("ignore")

SPECIES = ("Ag", "Sn", "Se")
L_MAX = 3
N_RADIAL = 8
CUTOFF = 6.0


# --------------------------------------------------------------------------
# Equivariant building blocks
# --------------------------------------------------------------------------
def real_sph_harm(l: int, unit: np.ndarray) -> np.ndarray:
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


_GENERATORS = {}


def so3_generators(l: int) -> np.ndarray:
    """Antisymmetric generators J_k (k = x, y, z) of the real spin-l representation:
    Y_l(R_k(eps) x) = (I + eps J_k) Y_l(x) + O(eps^2). Computed once by least squares."""
    if l not in _GENERATORS:
        rng = np.random.default_rng(0)
        X = rng.normal(size=(400, 3)); X /= np.linalg.norm(X, axis=1, keepdims=True)
        Y0 = real_sph_harm(l, X)
        if not np.isfinite(Y0).all():
            raise FloatingPointError(f'Non-finite spherical-harmonic design matrix for l={l}')
        eps, J = 1e-5, []
        for axis in range(3):
            def rot(t):
                c, s = np.cos(t), np.sin(t)
                i, j = [(1, 2), (2, 0), (0, 1)][axis]
                R = np.eye(3); R[i, i] = c; R[j, j] = c; R[i, j] = -s; R[j, i] = s
                return R
            Yp = real_sph_harm(l, X @ rot(eps).T)
            Ym = real_sph_harm(l, X @ rot(-eps).T)
            if not np.isfinite(Yp).all() or not np.isfinite(Ym).all():
                raise FloatingPointError(f'Non-finite rotated harmonics for l={l}, axis={axis}')
            try:
                Dp = np.linalg.lstsq(Y0, Yp, rcond=None)[0].T
                Dm = np.linalg.lstsq(Y0, Ym, rcond=None)[0].T
            except np.linalg.LinAlgError as exc:
                raise np.linalg.LinAlgError(
                    f'SO(3) generator construction failed for l={l}, axis={axis}'
                ) from exc
            G = (Dp - Dm) / (2 * eps)
            J.append(0.5 * (G - G.T))
        _GENERATORS[l] = np.array(J)
    return _GENERATORS[l]


def axial_pairs(a: np.ndarray, pairs: np.ndarray, l: int) -> np.ndarray:
    """Axial vectors w_bc,k = a_b^T J_k a_c for channel pairs (b, c); a: (atoms, K, 2l+1)."""
    J = so3_generators(l)
    return np.einsum("ipm,kmn,ipn->ipk", a[:, pairs[:, 0]], J, a[:, pairs[:, 1]])


def radial_basis(r: np.ndarray) -> np.ndarray:
    """Gaussians on [1, CUTOFF] times a smooth cosine cutoff: (N, N_RADIAL)."""
    centers = np.linspace(1.0, CUTOFF, N_RADIAL)
    width = (CUTOFF - 1.0) / (N_RADIAL - 1)
    fc = 0.5 * (np.cos(np.pi * np.clip(r / CUTOFF, 0, 1)) + 1.0)
    return np.exp(-((r[:, None] - centers[None, :]) / width) ** 2) * fc[:, None]


def neighbours(structure):
    """Periodic neighbour list: centre index, neighbour index, Cartesian vector, distance."""
    ci, ni, images, dist = structure.get_neighbor_list(r=CUTOFF)
    frac = structure.frac_coords
    vec = (frac[ni] + images - frac[ci]) @ structure.lattice.matrix
    return ci, ni, vec, dist


def equivariant_densities(structure, nb=None):
    """A[i, s, n, l, m] for l = 0..L_MAX, stored as a list over l of arrays (n_atoms, S, N, 2l+1)."""
    ci, ni, vec, dist = nb if nb is not None else neighbours(structure)
    n_atoms = len(structure)
    species_idx = np.array([SPECIES.index(sp.symbol) for sp in structure.species])
    g = radial_basis(dist)
    unit = vec / dist[:, None]
    A = []
    for l in range(L_MAX + 1):
        Y = real_sph_harm(l, unit)
        a = np.zeros((n_atoms, len(SPECIES), N_RADIAL, 2 * l + 1))
        np.add.at(a, (ci, species_idx[ni]), g[:, :, None] * Y[:, None, :])
        A.append(a)
    # Cartesian l = 2 moments (symmetric traceless matrices), species and radially resolved
    outer = unit[:, :, None] * unit[:, None, :] - np.eye(3) / 3.0
    Q = np.zeros((n_atoms, len(SPECIES), N_RADIAL, 3, 3))
    np.add.at(Q, (ci, species_idx[ni]), g[:, :, None, None] * outer[:, None, :, :])
    A.append(Q)  # stored after the spherical-harmonic blocks
    return A, species_idx, (ci, ni, vec, dist)


def l1_to_cartesian(a1: np.ndarray) -> np.ndarray:
    """Real Y_1m order is (y, z, x) up to a constant; return (..., 3) in (x, y, z) order."""
    return np.stack([a1[..., 2], a1[..., 0], a1[..., 1]], axis=-1)


# --------------------------------------------------------------------------
# Invariant encoder
# --------------------------------------------------------------------------
class QuotientEncoder:
    """Maps a pymatgen Structure to an embedding that depends only on the crystal.

    group = "SO3": invariant to proper rotations, keeps handedness (pseudoscalars kept).
    group = "O3" : also invariant to mirrors (pseudoscalars enter only squared).
    """

    def __init__(self, group: str = "SO3", width: int = 96, seed: int = 0):
        assert group in ("SO3", "O3")
        self.group = group
        rng = np.random.default_rng(seed)
        S, N = len(SPECIES), N_RADIAL
        n_channels = S * N
        # every triple of (species, radial) channels, so one-element crystals keep handedness too
        self.triples = np.array(list(itertools.combinations(range(n_channels), 3)))
        self.pairs = np.array(list(itertools.combinations(range(n_channels), 2)))
        d_ps = S * S * N * N * (L_MAX + 1)
        d_in = d_ps + len(self.triples) + 2 * n_channels * len(self.pairs)
        self.W1 = rng.normal(0, 1 / np.sqrt(d_in), (d_in, width))
        self.Wr = rng.normal(0, 1 / np.sqrt(N), (N, width))
        self.W2 = rng.normal(0, 1 / np.sqrt(width), (width, width))
        self.W3 = rng.normal(0, 1 / np.sqrt(2 * width), (2 * width, width))
        self.width = width

    # views -------------------------------------------------------------
    @staticmethod
    def power_spectrum(A):
        parts = [np.einsum("isnm,itkm->istnk", a, a) / np.sqrt(2 * l + 1) for l, a in enumerate(A[:L_MAX + 1])]
        return np.stack(parts, axis=-1).reshape(A[0].shape[0], -1)

    def pseudoscalars(self, A):
        n_atoms = A[1].shape[0]
        v = l1_to_cartesian(A[1]).reshape(n_atoms, -1, 3)        # (atoms, C, 3), polar vectors
        Q = A[-1].reshape(n_atoms, -1, 3, 3)                       # (atoms, C, 3, 3), l = 2
        t = self.triples
        triple = np.linalg.det(np.stack([v[:, t[:, 0]], v[:, t[:, 1]], v[:, t[:, 2]]], axis=-1))
        b, c = self.pairs[:, 0], self.pairs[:, 1]
        comm = np.einsum("pab,pbc->pac", Q[:, b].reshape(-1, 3, 3), Q[:, c].reshape(-1, 3, 3))
        comm = (comm - comm.transpose(0, 2, 1)).reshape(n_atoms, len(b), 3, 3)
        axial = np.stack([comm[..., 1, 2], comm[..., 2, 0], comm[..., 0, 1]], axis=-1)  # axial vectors
        mixed = np.einsum("iak,ipk->iap", v, axial).reshape(n_atoms, -1)
        # l = 3 family: needed at sites on a 3-fold axis, where v are parallel and all
        # symmetry-allowed l = 2 tensors commute, so both families above vanish
        w3 = axial_pairs(A[3].reshape(n_atoms, -1, 7), self.pairs, 3)
        mixed3 = np.einsum("iak,ipk->iap", v, w3).reshape(n_atoms, -1)
        return np.concatenate([triple, mixed, mixed3], axis=1)

    # forward -----------------------------------------------------------
    def node_features(self, structure):
        A, species_idx, (ci, ni, vec, dist) = equivariant_densities(structure)
        p = self.power_spectrum(A)
        c = self.pseudoscalars(A)
        if self.group == "O3":
            c = c ** 2
        x = np.concatenate([np.sign(p) * np.log1p(np.abs(p)), np.sign(c) * np.log1p(np.abs(c))], axis=1)
        h1 = np.tanh(x @ self.W1)
        msg = np.zeros_like(h1)
        np.add.at(msg, ci, (radial_basis(dist) @ self.Wr) * (h1[ni] @ self.W2))
        h2 = np.tanh(np.concatenate([h1, msg / 10.0], axis=1) @ self.W3)
        self.last_layers = {"invariant views": x, "node layer": h1, "message passing": h2}
        return h2, c, species_idx, A

    def embed(self, structure, return_nodes: bool = False):
        h, c, species_idx, A = self.node_features(structure)
        blocks = []
        for s in range(len(SPECIES)):
            mask = species_idx == s
            if mask.any():
                blocks += [h[mask].mean(0), h[mask].std(0)]
            else:
                blocks += [np.zeros(self.width), np.zeros(self.width)]
        frac = np.bincount(species_idx, minlength=len(SPECIES)) / len(species_idx)
        pooled_c = c.mean(0)  # pseudoscalar in SO3 mode, even in O3 mode
        z = np.concatenate(blocks + [frac, np.sign(pooled_c) * np.log1p(np.abs(pooled_c))])
        return (z, h) if return_nodes else z

    def polar_vectors(self, structure):
        """Equivariant l = 1 readout: mean over centre species a of sum_{j in b} g_0(r) r_hat.
        Rotates with the crystal; must vanish for non-polar point groups."""
        A, species_idx, _ = equivariant_densities(structure)
        v = l1_to_cartesian(A[1])  # (atoms, S, N, 3)
        out = {}
        for a, b in itertools.permutations(range(len(SPECIES)), 2):
            mask = species_idx == a
            if mask.any() and (species_idx == b).any():
                out[f"{SPECIES[a]}->{SPECIES[b]}"] = v[mask, b].mean(0).sum(0)  # sum radial channels
        return out


# --------------------------------------------------------------------------
# Baselines
# --------------------------------------------------------------------------
def description_features(structure):
    """What a file-reading model sees first: cell parameters, atom count, CIF length."""
    from pymatgen.io.cif import CifWriter
    lat = structure.lattice
    return np.array([*lat.abc, *lat.angles, len(structure), len(str(CifWriter(structure)))], dtype=float)


def composition_features(structure):
    idx = [SPECIES.index(sp.symbol) for sp in structure.species]
    return np.bincount(idx, minlength=len(SPECIES)) / len(idx)


# --------------------------------------------------------------------------
# Description changes (the nuisance group) and a mirror (a real physical change for chiral crystals)
# --------------------------------------------------------------------------
def random_rotation(rng):
    q = rng.normal(size=4); q /= np.linalg.norm(q)
    w, x, y, z = q
    return np.array([[1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
                     [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
                     [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)]])


def describe(structure, kind: str, rng):
    from pymatgen.core import Lattice, Structure
    s = structure.copy()
    if kind == "rotation":
        R = random_rotation(rng)
        return Structure(Lattice(s.lattice.matrix @ R.T), s.species, s.frac_coords)
    if kind == "origin shift":
        return Structure(s.lattice, s.species, (s.frac_coords + rng.random(3)) % 1.0)
    if kind == "atom order":
        p = rng.permutation(len(s))
        return Structure(s.lattice, [s.species[i] for i in p], s.frac_coords[p])
    if kind == "cell basis":
        s.make_supercell([[1, 1, 0], [0, 1, 0], [0, 0, 1]])
        return s
    if kind == "supercell":
        s.make_supercell([2, 1, 1])
        return s
    if kind == "all combined":
        for k in ("cell basis", "supercell", "atom order", "origin shift", "rotation"):
            s = describe(s, k, rng)
        return s
    if kind == "mirror":
        # Inversion image (an improper operation, equivalent to a mirror up to a rotation).
        # Negating fractional coordinates keeps a right-handed cell, so the change is
        # also visible in a CIF file, which stores only cell lengths and angles.
        return Structure(s.lattice, s.species, (-s.frac_coords) % 1.0)
    raise ValueError(kind)


DESCRIPTION_CHANGES = ["rotation", "origin shift", "atom order", "cell basis", "supercell", "all combined"]


# --------------------------------------------------------------------------
# Symmetry utilities
# --------------------------------------------------------------------------
SOHNCKE = {1, 3, 4, 5, 16, 17, 18, 19, 20, 21, 22, 23, 24, 75, 76, 77, 78, 79, 80, 89, 90, 91, 92, 93,
           94, 95, 96, 97, 98, 143, 144, 145, 146, 149, 150, 151, 152, 153, 154, 155, 168, 169, 170, 171,
           172, 173, 177, 178, 179, 180, 181, 182, 195, 196, 197, 198, 199, 207, 208, 209, 210, 211,
           212, 213, 214}
POLAR_POINT_GROUPS = {"1", "2", "m", "mm2", "4", "4mm", "3", "3m", "6", "6mm"}


def cartesian_point_group(structure, symprec=0.1):
    from pymatgen.symmetry.analyzer import SpacegroupAnalyzer
    sga = SpacegroupAnalyzer(structure, symprec=symprec)
    ops = sga.get_point_group_operations(cartesian=True)
    return sga, np.array([op.rotation_matrix for op in ops])


def allowed_tensor_components(rotations):
    """Dimension of the subspace fixed by the point group (Reynolds projector rank) for
    polar vectors (pyroelectricity), symmetric rank-2 tensors (dielectric, conductivity)
    and rank-3 tensors symmetric in the last two indices (piezoelectricity)."""
    def basis_sym2():
        B = []
        for i in range(3):
            for j in range(i, 3):
                T = np.zeros((3, 3)); T[i, j] = T[j, i] = 1; B.append(T)
        return B

    def basis_piezo():
        B = []
        for i in range(3):
            for j in range(3):
                for k in range(j, 3):
                    T = np.zeros((3, 3, 3)); T[i, j, k] = T[i, k, j] = 1; B.append(T)
        return B

    def rank(basis, act):
        P = np.zeros((len(basis), len(basis)))
        flat = np.array([b.ravel() for b in basis])
        pinv = np.linalg.pinv(flat.T)
        for R in rotations:
            P += np.array([pinv @ act(R, b).ravel() for b in basis]).T
        P /= len(rotations)
        return int(np.linalg.matrix_rank(P, tol=1e-6))

    vec = rank([np.eye(3)[i] for i in range(3)], lambda R, v: R @ v)
    sym2 = rank(basis_sym2(), lambda R, T: R @ T @ R.T)
    piezo = rank(basis_piezo(), lambda R, T: np.einsum("ia,jb,kc,abc->ijk", R, R, R, T))
    return {"polar vector": vec, "symmetric rank-2": sym2, "piezoelectric": piezo}


def orbit_count(structure, proper_only=False, symprec=1e-3):
    """Number of atom orbits under the space group, or under its proper-rotation subgroup."""
    from pymatgen.symmetry.analyzer import SpacegroupAnalyzer
    ds = SpacegroupAnalyzer(structure, symprec=symprec).get_symmetry_dataset()
    frac = structure.frac_coords % 1.0
    species = [sp.symbol for sp in structure.species]
    parent = list(range(len(structure)))

    def find(i):
        while parent[i] != i:
            parent[i] = parent[parent[i]]; i = parent[i]
        return i
    for R, t in zip(ds.rotations, ds.translations):
        if proper_only and np.linalg.det(R) < 0:
            continue
        img = (frac @ R.T + t) % 1.0
        for i, x in enumerate(img):
            d = np.abs(frac - x); d = np.minimum(d, 1 - d)
            j = int(np.argmin(np.linalg.norm(d @ structure.lattice.matrix, axis=1)))
            if species[j] == species[i]:
                parent[find(i)] = find(j)
    return len({find(i) for i in range(len(structure))})


def count_distinct_rows(X, rel_tol=1e-6):
    scale = np.abs(X).max() + 1e-12
    reps = []
    for row in X:
        if not any(np.abs(row - r).max() <= rel_tol * scale for r in reps):
            reps.append(row)
    return len(reps)


# --------------------------------------------------------------------------
# Experiments
# --------------------------------------------------------------------------
def load_structures(cif_dir: Path):
    from pymatgen.core import Structure
    out = {}
    for f in sorted(cif_dir.glob("*.cif")):
        s = Structure.from_file(f)
        if set(el.symbol for el in s.composition.elements) <= set(SPECIES):
            out[f.stem.replace("MP_competitors_", "").replace("substitution_candidates_", "cand:")] = s
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--cif-dir", required=True)
    ap.add_argument("--out", default="quotient_results")
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()

    import pandas as pd
    from pymatgen.analysis.structure_matcher import StructureMatcher
    from pymatgen.symmetry.analyzer import SpacegroupAnalyzer

    out = Path(args.out); out.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(args.seed)
    structs = load_structures(Path(args.cif_dir))
    names = list(structs)
    print(f"{len(structs)} structures")

    enc = QuotientEncoder("SO3", seed=args.seed)
    enc_o3 = QuotientEncoder("O3", seed=args.seed)
    Z = {k: enc.embed(s) for k, s in structs.items()}
    Zarr = np.array([Z[k] for k in names])
    D_desc = np.array([description_features(structs[k]) for k in names])

    def median_pairwise(M):
        d = np.linalg.norm(M[:, None] - M[None], axis=-1)
        return np.median(d[np.triu_indices(len(M), 1)])

    scale_q, scale_d = median_pairwise(Zarr), median_pairwise(D_desc)

    # 1. Invariance to description changes --------------------------------
    rows, desc_cloud = [], []
    for k in names:
        s = structs[k]
        for kind in DESCRIPTION_CHANGES:
            s2 = describe(s, kind, rng)
            zq = enc.embed(s2)
            rows.append({"structure": k, "change": kind,
                         "quotient_error": np.linalg.norm(zq - Z[k]) / scale_q,
                         "description_error": np.linalg.norm(description_features(s2) - D_desc[names.index(k)]) / scale_d})
            desc_cloud.append({"structure": k, "change": kind, "z": zq, "d": description_features(s2)})
    inv = pd.DataFrame(rows)
    inv.to_csv(out / "invariance.csv", index=False)
    print("\n[1] Change in representation under description changes (relative to median distance between crystals)")
    print(inv.groupby("change")[["quotient_error", "description_error"]].max().to_string(float_format=lambda v: f"{v:.2e}"))

    # 2. Information retained: same crystal vs different crystals ----------
    sm = StructureMatcher(ltol=0.2, stol=0.3, angle_tol=5)
    pair_rows = []
    for a, b in itertools.combinations(names, 2):
        sa, sb = structs[a], structs[b]
        same_formula = sa.composition.reduced_formula == sb.composition.reduced_formula
        match = bool(same_formula and sm.fit(sa, sb))
        pair_rows.append({"a": a, "b": b, "same_formula": same_formula, "structure_match": match,
                          "quotient_distance": np.linalg.norm(Z[a] - Z[b]) / scale_q,
                          "composition_distance": np.linalg.norm(composition_features(sa) - composition_features(sb))})
    pairs = pd.DataFrame(pair_rows)
    pairs.to_csv(out / "pairwise.csv", index=False)
    diff = pairs[~pairs.structure_match]
    print("\n[2] Information retained")
    print(f"  pairs that are different crystals: {len(diff)}; smallest quotient distance {diff.quotient_distance.min():.3f}")
    print(f"  composition-only embedding merges {int((diff.composition_distance < 1e-9).sum())} of those pairs (lossy quotient)")
    print("  pairs StructureMatcher calls the same crystal:")
    print(pairs[pairs.structure_match][["a", "b", "quotient_distance"]].to_string(index=False, float_format=lambda v: f"{v:.3f}"))

    # 3. Chirality: which group to quotient by -----------------------------
    chir = []
    for k in names:
        sga = SpacegroupAnalyzer(structs[k], symprec=0.1)
        s = sga.get_refined_structure()  # exact symmetry, so achiral really means achiral
        sg = sga.get_space_group_number()
        m = describe(s, "mirror", rng)
        chir.append({"structure": k, "formula": s.composition.reduced_formula, "sg": sg,
                     "spacegroup": sga.get_space_group_symbol(), "chiral": sg in SOHNCKE,
                     "SO3_mirror_change": np.linalg.norm(enc.embed(m) - enc.embed(s)) / scale_q,
                     "O3_mirror_change": np.linalg.norm(enc_o3.embed(m) - enc_o3.embed(s)) / scale_q})
    chir = pd.DataFrame(chir)
    chir.to_csv(out / "chirality.csv", index=False)
    print("\n[3] Mirror image: change in SO(3) vs O(3) quotient")
    print(chir.groupby("chiral")[["SO3_mirror_change", "O3_mirror_change"]].agg(["min", "max"]).to_string(float_format=lambda v: f"{v:.2e}"))

    # 4. Quotient by the crystal's own space group: node features on Wyckoff orbits
    orb = []
    for k in names:
        sga = SpacegroupAnalyzer(structs[k], symprec=0.1)
        ref = sga.get_refined_structure()  # exact symmetry
        _, h_so3 = enc.embed(ref, return_nodes=True)
        _, h_o3 = enc_o3.embed(ref, return_nodes=True)
        orb.append({"structure": k, "spacegroup": sga.get_space_group_symbol(), "atoms": len(ref),
                    "orbits_full_group": orbit_count(ref), "orbits_proper_subgroup": orbit_count(ref, proper_only=True),
                    "distinct_nodes_O3": count_distinct_rows(h_o3), "distinct_nodes_SO3": count_distinct_rows(h_so3)})
    orb = pd.DataFrame(orb)
    orb.to_csv(out / "orbits.csv", index=False)
    a_o3 = (orb.orbits_full_group == orb.distinct_nodes_O3).mean()
    a_so3 = (orb.orbits_proper_subgroup == orb.distinct_nodes_SO3).mean()
    print(f"\n[4] O(3) encoder: distinct node embeddings = orbits of the full space group in {a_o3:.0%} of structures")
    print(f"    SO(3) encoder: distinct node embeddings = orbits of its proper-rotation subgroup in {a_so3:.0%}")

    # 5. Equivariant outputs live in the point-group-fixed subspace (Neumann's principle)
    neu = []
    for k in names:
        s = SpacegroupAnalyzer(structs[k], symprec=0.1).get_refined_structure()  # exact symmetry
        sga, rots = cartesian_point_group(s, symprec=1e-3)
        pg = sga.get_point_group_symbol()
        pv = enc.polar_vectors(s)
        norm = max((np.linalg.norm(v) for v in pv.values()), default=0.0)
        neu.append({"structure": k, "formula": s.composition.reduced_formula, "point_group": pg,
                    "polar_point_group": pg in POLAR_POINT_GROUPS, "max_polar_vector_norm": norm,
                    **allowed_tensor_components(rots)})
    neu = pd.DataFrame(neu)
    neu.to_csv(out / "neumann.csv", index=False)
    print("\n[5] Largest equivariant polar-vector output by point-group type")
    print(neu.groupby("polar_point_group")["max_polar_vector_norm"].agg(["min", "max"]).to_string(float_format=lambda v: f"{v:.2e}"))

    np.save(out / "embeddings.npy", Zarr)
    pd.DataFrame({"name": names}).to_csv(out / "embedding_index.csv", index=False)
    import pickle
    with open(out / "description_cloud.pkl", "wb") as f:
        pickle.dump(desc_cloud, f)
    print(f"\nResults written to {out}")


if __name__ == "__main__":
    main()
