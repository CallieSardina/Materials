#!/usr/bin/env python3
"""
Stage 2: strengthen faithfulness (does the code distinguish everything except the
description group?).

For each encoder configuration (views x pooling x cutoff x message-passing depth):
  A  invariance      max relative change under the six description changes
  B  separation      smallest distance between distinct crystals (StructureMatcher ground
                     truth) and number of near-collisions (distance < --collision-tol)
  C  local injectivity  rank of the Jacobian of the embedding with respect to atomic
                     positions, at randomly rattled (generic, P1) copies of small structures.
                     A faithful code has rank 3n - 3 (only the 3 rigid translations are
                     invisible); a deficit means a deformation the code cannot see.
                     (Rattling avoids the trivial rank loss at symmetric configurations,
                     where symmetry-breaking displacements enter only at second order.)
  D  homometric pair two periodic Se chains with identical pair-distance (Patterson)
                     statistics: Z_8 sets {0,1,2,5} and {0,1,3,4}. Any purely two-body,
                     global descriptor maps them to the same point; per-atom views need not.
  E  orbits          node features vs orbits of the space group (O(3)) or its proper part (SO(3));
                     includes the Sn clathrate that failed at cutoff 6 A with one message step.

Run:
  python stage2_faithfulness.py --cif-dir Ag_Sn_Se_Analysis/Discovery_Experiments/relaxed_cifs --out stage2
  python stage2_faithfulness.py ... --configs base,pseudo,all_views,moments,quantiles,cutoff8_mp2
"""
from __future__ import annotations

import argparse
import itertools
import json
import time
from pathlib import Path

import numpy as np
import pandas as pd

from qcore import FeatureConfig, RandomQuotientNet, orbit_graph
from quotient_encoder import DESCRIPTION_CHANGES, SOHNCKE, count_distinct_rows, describe

CONFIGS = {
    "base":        dict(views=("power",), group="O3", pooling="meanstd", cutoff=6.0, n_mp=1),
    "pseudo":      dict(views=("power", "pseudo"), group="SO3", pooling="meanstd", cutoff=6.0, n_mp=1),
    "bispec":      dict(views=("power", "bispec"), group="O3", pooling="meanstd", cutoff=6.0, n_mp=1),
    "pdd":         dict(views=("power", "pdd"), group="O3", pooling="meanstd", cutoff=6.0, n_mp=1),
    "all_views":   dict(views=("power", "pseudo", "bispec", "pdd"), group="SO3", pooling="meanstd", cutoff=6.0, n_mp=1),
    "moments":     dict(views=("power",), group="O3", pooling="moments", cutoff=6.0, n_mp=1),
    "quantiles":   dict(views=("power",), group="O3", pooling="quantiles", cutoff=6.0, n_mp=1),
    "cutoff8":     dict(views=("power", "pseudo"), group="SO3", pooling="meanstd", cutoff=8.0, n_mp=1),
    "mp2":         dict(views=("power", "pseudo"), group="SO3", pooling="meanstd", cutoff=6.0, n_mp=2),
    "cutoff8_mp2": dict(views=("power", "pseudo"), group="SO3", pooling="meanstd", cutoff=8.0, n_mp=2),
}


def make_net(c, seed=0):
    cfg = FeatureConfig(views=tuple(c["views"]), group=c["group"], cutoff=c["cutoff"])
    return RandomQuotientNet(cfg, n_mp=c["n_mp"], pooling=c["pooling"], seed=seed)


def homometric_pair(spacing=2.4, lateral=10.0):
    """Two periodic chains with identical Patterson functions but different arrangements."""
    from pymatgen.core import Lattice, Structure
    L = Lattice.from_parameters(lateral, lateral, 8 * spacing, 90, 90, 90)
    mk = lambda pos: Structure(L, ["Se"] * 4, [[0.5, 0.5, p / 8] for p in pos])
    return mk([0, 1, 2, 5]), mk([0, 1, 3, 4])


def two_body_gap(a, b, cutoff=12.0):
    """Difference between the sorted pair-distance lists (per atom) of two structures:
    0 means every purely two-body, global descriptor (RDF, distance histogram) is identical."""
    da = np.sort(a.get_neighbor_list(r=cutoff)[3]); db = np.sort(b.get_neighbor_list(r=cutoff)[3])
    if len(da) != len(db) or len(a) != len(b):
        return float("inf")
    return float(np.abs(da - db).max())


def jacobian_rank(net, s, h=1e-4, rel_tol=1e-6, label="structure"):
    """Return (rank, expected_rank, min_rel_sv, status).

    Invalid finite-difference embeddings are explicitly marked as failed rather
    than being silently interpreted as a rank-deficient Jacobian.
    """
    from pymatgen.core import Structure

    base = np.asarray(s.cart_coords, dtype=np.float64)
    n = len(s)
    expected = 3 * n - 3
    if n < 2:
        return None, expected, None, "fewer than two atoms"
    if not np.isfinite(base).all():
        return None, expected, None, "input coordinates contain NaN/Inf"

    try:
        z0 = np.asarray(net.embed(s), dtype=np.float64).reshape(-1)
    except Exception as exc:
        return None, expected, None, f"base embedding failed: {type(exc).__name__}: {exc}"
    if not np.isfinite(z0).all():
        return None, expected, None, "base embedding contains NaN/Inf"

    cols = []
    for k in range(3 * n):
        atom, axis = divmod(k, 3)
        pair = []
        for sign in (+1, -1):
            coords = base.copy()
            coords[atom, axis] += sign * h
            try:
                z = np.asarray(
                    net.embed(Structure(s.lattice, s.species, coords, coords_are_cartesian=True)),
                    dtype=np.float64
                ).reshape(-1)
            except Exception as exc:
                return None, expected, None, (
                    f"embedding failed at atom {atom}, axis {axis}, sign {sign:+d}: "
                    f"{type(exc).__name__}: {exc}"
                )
            if z.shape != z0.shape:
                return None, expected, None, f"embedding dimension changed at atom {atom}, axis {axis}"
            if not np.isfinite(z).all():
                return None, expected, None, (
                    f"perturbed embedding contains {int((~np.isfinite(z)).sum())} NaN/Inf "
                    f"values at atom {atom}, axis {axis}, sign {sign:+d}"
                )
            pair.append(z)
        col = (pair[0] - pair[1]) / (2.0 * h)
        if not np.isfinite(col).all():
            return None, expected, None, f"non-finite finite-difference column {k}"
        cols.append(col)

    J = np.asarray(cols, dtype=np.float64).T
    if not np.isfinite(J).all():
        return None, expected, None, f"Jacobian contains {int((~np.isfinite(J)).sum())} NaN/Inf values"

    # Orthonormal complement of the three rigid-translation directions.
    T = np.zeros((3 * n, 3), dtype=np.float64)
    for axis in range(3):
        T[axis::3, axis] = 1.0 / np.sqrt(n)
    try:
        U, _, _ = np.linalg.svd(T, full_matrices=True)
        basis = U[:, 3:]
        A = J @ basis
        if not np.isfinite(A).all():
            return None, expected, None, "translation-projected Jacobian is non-finite"
        amax = float(np.max(np.abs(A))) if A.size else 0.0
        if amax == 0.0:
            return 0, expected, 0.0, "zero projected Jacobian"
        sv = np.linalg.svd(A / amax, compute_uv=False)
    except np.linalg.LinAlgError as exc:
        return None, expected, None, f"SVD did not converge: {exc}"

    if not np.isfinite(sv).all():
        return None, expected, None, "SVD returned non-finite singular values"
    if len(sv) == 0 or sv[0] <= 0:
        return 0, expected, 0.0, "zero singular spectrum"
    rank = int((sv > rel_tol * sv[0]).sum())
    return rank, expected, float(sv[-1] / sv[0]), "ok"


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--cif-dir", required=True)
    ap.add_argument("--out", default="stage2")
    ap.add_argument("--configs", default=",".join(CONFIGS))
    ap.add_argument("--n-jacobian", type=int, default=6, help="small structures used for test C")
    ap.add_argument("--max-atoms-jacobian", type=int, default=12)
    ap.add_argument("--collision-tol", type=float, default=1e-3)
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()

    from pymatgen.analysis.structure_matcher import StructureMatcher
    from pymatgen.core import Structure
    from pymatgen.symmetry.analyzer import SpacegroupAnalyzer
    out = Path(args.out); out.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(args.seed)
    structs = {f.stem: Structure.from_file(f) for f in sorted(Path(args.cif_dir).expanduser().glob("*.cif"))}
    if not structs:
        raise SystemExit(f"No CIFs in {args.cif_dir}")
    names = list(structs)
    print(f"{len(structs)} structures")

    sm = StructureMatcher(ltol=0.2, stol=0.3, angle_tol=5)
    same = {frozenset((a, b)) for a, b in itertools.combinations(names, 2)
            if structs[a].composition.reduced_formula == structs[b].composition.reduced_formula and sm.fit(structs[a], structs[b])}
    variants = {k: {c: describe(s, c, rng) for c in DESCRIPTION_CHANGES} for k, s in structs.items()}
    refined, orbits = {}, {}
    for k, s in structs.items():
        sga = SpacegroupAnalyzer(s, symprec=0.1)
        refined[k] = sga.get_refined_structure()
        orbits[k] = {"O3": len(orbit_graph(refined[k])["reps"]),
                     "SO3": len(orbit_graph(refined[k], proper_only=True)["reps"]), "sg": sga.get_space_group_number()}
    small = [k for k in names if 2 <= len(structs[k]) <= args.max_atoms_jacobian][:args.n_jacobian]
    rattled = {}
    for k in small:
        s = structs[k].copy(); s.perturb(0.05); rattled[k] = s
    homA, homB = homometric_pair()
    rdf_gap = two_body_gap(homA, homB)

    rows = []
    for cname in [c.strip() for c in args.configs.split(",") if c.strip()]:
        c = CONFIGS[cname]; net = make_net(c, args.seed)
        t0 = time.time()
        Z = {k: net.embed(s) for k, s in structs.items()}
        M = np.array([Z[k] for k in names])
        D = np.linalg.norm(M[:, None] - M[None], axis=-1)
        scale = np.median(D[np.triu_indices(len(names), 1)])
        inv = max(np.linalg.norm(net.embed(variants[k][ch]) - Z[k]) for k in names for ch in DESCRIPTION_CHANGES) / scale
        idx = {k: i for i, k in enumerate(names)}
        dist = np.array([D[idx[a], idx[b]] / scale for a, b in itertools.combinations(names, 2) if frozenset((a, b)) not in same])
        jac = [jacobian_rank(net, rattled[k], label=k) for k in small]
        jac_valid = [item for item in jac if item[0] is not None]
        jac_failed = [item for item in jac if item[0] is None]
        for k, item in zip(small, jac):
            if item[0] is None:
                print(f"  [jacobian skipped] {k}: {item[3]}")
        hom = float(np.linalg.norm(net.embed(homA) - net.embed(homB)) / scale)
        # orbit agreement on refined structures
        key = "SO3" if c["group"] == "SO3" else "O3"
        orb_ok = []
        for k in names:
            _, h = net.embed(refined[k], return_nodes=True)
            orb_ok.append(count_distinct_rows(h, rel_tol=1e-6) == orbits[k][key])
        clathrate = [k for k in names if orbits[k]["sg"] == 223 and structs[k].composition.reduced_formula == "Sn"]
        row = {"config": cname, **{k: (",".join(v) if isinstance(v, tuple) else v) for k, v in c.items()},
               "invariance_max_rel": inv, "min_distinct_distance": float(dist.min()),
               "near_collisions": int((dist < args.collision_tol).sum()), "distinct_pairs": int(len(dist)),
               "jacobian_rank_deficit_max": (
                   int(max(d - r for r, d, _, _ in jac_valid)) if jac_valid else None
               ),
               "jacobian_min_rel_singular_value": (
                   float(min(m for _, _, m, _ in jac_valid)) if jac_valid else None
               ),
               "jacobian_structures": len(jac_valid),
               "jacobian_failed_structures": len(jac_failed),
               "homometric_distance": hom, "homometric_rdf_gap": rdf_gap,
               "orbit_match_fraction": float(np.mean(orb_ok)),
               "clathrate_orbits_match": (bool(orb_ok[names.index(clathrate[0])]) if clathrate else None),
               "seconds": round(time.time() - t0, 1)}
        rows.append(row)
        jac_sv = row["jacobian_min_rel_singular_value"]
        jac_sv_text = f"{jac_sv:.0e}" if jac_sv is not None else "n/a"
        print(f"{cname:12s} inv {inv:.1e}  min-distinct {row['min_distinct_distance']:.4f}  collisions {row['near_collisions']}  "
              f"jac-deficit {row['jacobian_rank_deficit_max']} (min sv {jac_sv_text}; "
              f"valid {len(jac_valid)}/{len(jac)})  homometric {hom:.3f}  orbits {row['orbit_match_fraction']:.0%}  "
              f"clathrate {row['clathrate_orbits_match']}")
    res = pd.DataFrame(rows)
    res.to_csv(out / "faithfulness.csv", index=False)
    (out / "notes.json").write_text(json.dumps({
        "homometric_pair_global_rdf_gap": rdf_gap,
        "interpretation": {
            "invariance_max_rel": "should be ~1e-10 or smaller",
            "jacobian_rank_deficit_max": "0 = locally injective at generic configurations",
            "homometric_distance": "> 0 means the encoder separates a pair that every global two-body descriptor merges",
            "orbit_match_fraction": "1.0 = node features take one value per orbit of the relevant group"}}, indent=2))
    print(f"\nHomometric pair: largest difference in sorted pair distances = {rdf_gap:.1e} A "
          "(0 means all two-body statistics are identical)")
    print(f"Saved to {out / 'faithfulness.csv'}")


if __name__ == "__main__":
    main()
