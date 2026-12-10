#!/usr/bin/env python3
"""
Stage 3: compute on the asymmetric unit (one node per symmetry orbit).

Because node features of an invariant network are constant on orbits (Proposition 1(i)
of the manuscript), message passing only needs one representative per orbit:
  * per-atom invariants are computed for representatives only;
  * a message from neighbour j is read from the row of j's representative;
  * pooling weights each representative by its orbit size.
The orbits must match the quotient group: full space group for O(3) features, its
proper-rotation part for SO(3) features (mirror-related atoms differ there).

Checks
  3.2a exactness: orbit-based embedding equals the full-cell embedding (relative difference)
  3.2b speed: wall time and number of nodes, full cell vs asymmetric unit
  3.2c site symmetry: equivariant l = 1 vectors at each representative lie in the subspace
       fixed by its site-symmetry group (residual of the projection; 0 = exact)

Run:
  python stage3_asymmetric_unit.py --cif-dir Ag_Sn_Se_Analysis/Discovery_Experiments/relaxed_cifs --out stage3
For training on the asymmetric unit, use stage1_train.py --asymmetric-unit.
"""
from __future__ import annotations

import argparse
import time
from pathlib import Path

import numpy as np
import pandas as pd

from qcore import FeatureConfig, RandomQuotientNet, atom_invariants, orbit_graph, site_symmetry_ops_cart


def timed(fn, repeats=3):
    best = np.inf
    for _ in range(repeats):
        t = time.perf_counter(); out = fn(); best = min(best, time.perf_counter() - t)
    return out, best


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--cif-dir", required=True)
    ap.add_argument("--out", default="stage3")
    ap.add_argument("--group", choices=["O3", "SO3"], default="SO3")
    ap.add_argument("--n-mp", type=int, default=2)
    ap.add_argument("--symprec", type=float, default=0.1, help="for symmetrizing relaxed structures")
    args = ap.parse_args()

    from pymatgen.core import Structure
    from pymatgen.symmetry.analyzer import SpacegroupAnalyzer
    out = Path(args.out); out.mkdir(parents=True, exist_ok=True)
    views = ("power", "pseudo") if args.group == "SO3" else ("power",)
    net = RandomQuotientNet(FeatureConfig(views=views, group=args.group), n_mp=args.n_mp)
    rows = []
    files = sorted(Path(args.cif_dir).expanduser().glob("*.cif"))
    if not files:
        raise SystemExit(f"No CIFs in {args.cif_dir}")
    for f in files:
        sga = SpacegroupAnalyzer(Structure.from_file(f), symprec=args.symprec)
        s = sga.get_refined_structure()                     # exact symmetry
        og = orbit_graph(s, proper_only=(args.group == "SO3"))
        z_full, t_full = timed(lambda: net.embed(s))
        z_orb, t_orb = timed(lambda: net.embed(s, orbit=og))
        # site-symmetry check on equivariant l = 1 vectors of the representatives
        fi = atom_invariants(s, net.cfg, centers=og["reps"])
        v, scale = fi["v"], fi["scale"]                                    # (reps, K, 3)
        resid = 0.0
        for r_row, rep in enumerate(og["reps"]):
            ops = site_symmetry_ops_cart(s, rep, og["dataset"])
            if args.group == "SO3":
                ops = ops[np.linalg.det(ops) > 0] if len(ops) else ops
            if len(ops):
                P = ops.mean(0)                                            # projector onto fixed subspace
                vv = v[r_row]
                resid = max(resid, float(np.linalg.norm(vv - vv @ P.T) / scale))
        rows.append({"structure": f.stem, "spacegroup": sga.get_space_group_symbol(), "atoms": len(s),
                     "nodes_asymmetric_unit": len(og["reps"]),
                     "rel_diff_embedding": float(np.linalg.norm(z_full - z_orb) / np.linalg.norm(z_full)),
                     "time_full_s": t_full, "time_orbit_s": t_orb, "speedup": t_full / t_orb,
                     "site_symmetry_residual": resid})
    df = pd.DataFrame(rows)
    df.to_csv(out / "asymmetric_unit.csv", index=False)
    print(f"{len(df)} structures ({args.group} orbits, {args.n_mp} message-passing steps)")
    print(f"  max relative embedding difference, orbit vs full cell: {df.rel_diff_embedding.max():.1e}")
    print(f"  nodes: {df.atoms.sum()} atoms -> {df.nodes_asymmetric_unit.sum()} orbit representatives "
          f"({df.atoms.sum() / df.nodes_asymmetric_unit.sum():.1f}x fewer)")
    print(f"  median speedup {df.speedup.median():.1f}x; largest structures:")
    print(df.sort_values("atoms", ascending=False).head(5)[["structure", "spacegroup", "atoms", "nodes_asymmetric_unit", "speedup"]]
          .to_string(index=False, float_format=lambda v: f"{v:.1f}"))
    print(f"  max site-symmetry residual of l = 1 vectors: {df.site_symmetry_residual.max():.1e}")


if __name__ == "__main__":
    main()
