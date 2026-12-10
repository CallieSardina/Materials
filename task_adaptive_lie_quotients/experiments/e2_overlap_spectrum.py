"""E2 (P2): overlap spectrum of learned quotient views.

S3, views for <(01)> and <(02)> cosets: non-permuting stabilizers, so the readout spaces meet
at principal angles {0, 60, 60} degrees and P1 + P2 has spectrum {2, 3/2, 3/2, 1/2, 1/2, 0}.
D4, views for Stab(e1) and Stab(e2): permuting stabilizers, so angles are only 0 or 90 degrees.
Learned readout spaces are compared with these exact predictions.
"""
from __future__ import annotations

import argparse

import numpy as np

from common import device, save, setup
from talq.data.finite_group import FiniteGroupData, GroupTask
from talq.eval.recovery import collect_task_features, to_functions_on_G
from talq.eval.spectral import composite_spectrum, projector_distance, view_principal_angles
from talq.groups import harmonic as hm
from talq.groups.catalog import dihedral, symmetric
from talq.layers.qsl import ViewSpec
from talq.models.talq import TALQNet
from talq.models.trunk import MLPStem
from talq.train import TrainConfig, evaluate, train


def effective_projector(Fg, tol=0.05):
    B = hm.function_space_basis(Fg, include_constants=True, tol=tol)
    return B @ B.T, B.shape[1]


def setting(name):
    if name == "S3":
        G = symmetric(3)
        H1, H2 = G.closure([G.index[(1, 0, 2)]]), G.closure([G.index[(2, 1, 0)]])
        rep = "perm"
    else:
        G = dihedral(4)
        o2 = G.reps["o2"]
        stab = lambda v: frozenset(g for g in range(8) if np.allclose(o2[g] @ v, v))
        H1, H2 = stab(np.array([1.0, 0])), stab(np.array([0, 1.0]))
        rep = "o2"
    return G, [GroupTask("view1", "coset", H1), GroupTask("view2", "coset", H2)], rep


def run(name, seed, steps, oracle=False):
    G, tasks, rep = setting(name)
    data = FiniteGroupData(G, tasks, rep=rep, seed=seed, linear=oracle)
    X, Y, _ = data.sample(12000, seed=seed)
    Xv, Yv, _ = data.sample(3000, seed=seed + 100)
    if oracle:
        import torch.nn as nn
        ks = []
        for t in tasks:
            k = [h for h in t.subgroup if h != G.identity][0]
            M = data.oracle_right_action(k)
            ks.append((t.name, M, int((np.linalg.eigvalsh((M + M.T) / 2) < 0).sum())))
        per = {nm: ViewSpec(nm, "involution", {"k": kk}, "polynomial") for nm, _, kk in ks}
        model = TALQNet(nn.Identity(), data.embed_dim, 1, data.task_specs, ViewSpec("t", "involution"), n_free=0,
                        view_dim=16, fixed_depth=0, whiten=False, per_task_view=per)
        for nm, M, _ in ks:
            model.set_oracle_involution(nm, M)
    else:
        model = TALQNet(MLPStem(data.embed_dim, 48), 48, 1, data.task_specs,
                        ViewSpec("t", "involution", {"k": 2}, "polynomial"), n_free=0, view_dim=16)
    train(model, X, Y, data.task_specs, TrainConfig(steps=steps, eval_every=steps // 2, seed=seed, device=device()), Xv, Yv)
    model.cpu()
    Xg, g, _ = data.grid(16)
    feats, _ = collect_task_features(model, Xg)
    P, ranks, dist_true = [], [], []
    for t in tasks:
        d = model.heads[t.name].selected_depth()
        Pt, r = effective_projector(to_functions_on_G(feats[t.name][d], g, G.order))
        P.append(Pt)
        ranks.append(r)
        dist_true.append(projector_distance(Pt, hm.quotient_projector(G, t.subgroup)))
    P_true = [hm.quotient_projector(G, t.subgroup) for t in tasks]
    return {
        "acc": evaluate(model, Xv, Yv, data.task_specs),
        "effective_ranks": ranks, "expected_ranks": [G.order // len(t.subgroup) for t in tasks],
        "projector_distance_to_true": dist_true,
        "angles_learned_deg": view_principal_angles(P[0], P[1]).tolist(),
        "angles_true_deg": view_principal_angles(P_true[0], P_true[1]).tolist(),
        "spectrum_learned": composite_spectrum(P).tolist(),
        "spectrum_true": composite_spectrum(P_true).tolist(),
        "views_commute_true": bool(hm.projectors_commute(P_true[0], P_true[1])),
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--steps", type=int, default=600)
    ap.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2])
    ap.add_argument("--oracle", action="store_true", help="linear embedding + generators fixed to the true action")
    args = ap.parse_args()
    setup(threads=2)
    out = {}
    for name in ("S3", "D4"):
        out[name] = [run(name, s, args.steps, args.oracle) for s in args.seeds]
        save("e2_overlap_spectrum_oracle" if args.oracle else "e2_overlap_spectrum", out)


if __name__ == "__main__":
    main()
