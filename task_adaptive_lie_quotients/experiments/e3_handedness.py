"""E3 (P3): handedness is invisible to additive readouts of two quotient views and becomes
linearly readable through an interaction (D4 example of the note).

Train on the two view tasks u = g e1 and v = g e2 only (handedness is NOT a training task).
Probe h = det(g) linearly from:
    views       phi_u (+) phi_v                      -> chance expected (h is orthogonal to both)
    products    explicit degree-2 products of views  -> readable (accessibility degree 2)
    interaction the QSL's bilinear interaction       -> readable when interactions are on
    z1          next-layer representation            -> readable iff the layer has an even-degree
                                                        term: interactions, or GELU (not tanh)
    z0          stem output (information control)
"""
from __future__ import annotations

import argparse

import numpy as np
import torch

from common import device, save, setup
from talq.data.finite_group import FiniteGroupData, GroupTask
from talq.eval.accessibility import linear_probe, target_energy
from talq.eval.recovery import to_functions_on_G
from talq.groups.catalog import dihedral
from talq.layers.qsl import ViewSpec
from talq.models.talq import TALQNet
from talq.models.trunk import MLPStem
from talq.train import TrainConfig, evaluate, train

VARIANTS = {
    "interactions": dict(interactions=True, activation="none"),
    "no_interactions_linear": dict(interactions=False, activation="none"),
    "no_interactions_tanh": dict(interactions=False, activation="tanh"),
    "no_interactions_gelu": dict(interactions=False, activation="gelu"),
}


@torch.no_grad()
def features(model, X):
    model.eval()
    z0 = model.stem(X).float()
    out = model.blocks[0](z0)
    phis = out["phis"]
    inter = torch.cat(out["interactions"], 1).numpy() if out["interactions"] else None
    prod = (phis[0][:, :, None] * phis[1][:, None, :]).reshape(X.shape[0], -1).numpy()
    return {"views": torch.cat(phis, 1).numpy(), "products": prod, "interaction": inter,
            "z1": out["z_next"].numpy(), "z0": z0.numpy()}


def run(variant, seed, steps, oracle=False):
    G = dihedral(4)
    o2 = G.reps["o2"]
    stab = lambda v: frozenset(g for g in range(8) if np.allclose(o2[g] @ v, v))
    tasks = [GroupTask("u", "coset", stab(np.array([1.0, 0]))), GroupTask("v", "coset", stab(np.array([0, 1.0])))]
    data = FiniteGroupData(G, tasks, rep="o2", seed=seed, linear=oracle)
    X, Y, meta = data.sample(12000, seed=seed)
    Xv, Yv, metav = data.sample(4000, seed=seed + 100)
    if oracle:  # identity stem, no whitening, generators fixed to the true right action of each stabilizer
        import torch.nn as nn
        model = TALQNet(nn.Identity(), data.embed_dim, 1, data.task_specs, ViewSpec("t", "involution", {"k": 2}, "polynomial"),
                        n_free=0, view_dim=16, residual=False, fixed_depth=0, whiten=False, **VARIANTS[variant])
        for t in tasks:
            k = [h for h in t.subgroup if h != G.identity][0]
            model.set_oracle_involution(t.name, data.oracle_right_action(k))
    else:
        model = TALQNet(MLPStem(data.embed_dim, 48), 48, 1, data.task_specs, ViewSpec("t", "involution", {"k": 2}, "polynomial"),
                        n_free=0, view_dim=16, residual=False, fixed_depth=0, **VARIANTS[variant])
    train(model, X, Y, data.task_specs, TrainConfig(steps=steps, eval_every=steps // 2, seed=seed, device=device()), Xv, Yv)
    model.cpu()
    h_of_g = (np.linalg.det(o2) < 0).astype(int)
    htr, hte = h_of_g[meta["g"]], h_of_g[metav["g"]]
    ftr, fte = features(model, X[:6000]), features(model, Xv)
    Xg, g, _ = data.grid(16)
    fg = features(model, Xg)
    res = {"acc": evaluate(model, Xv, Yv, data.task_specs), "probe_acc": {}, "energy_on_G": {}}
    for k in ftr:
        if ftr[k] is None:
            continue
        res["probe_acc"][k] = linear_probe(ftr[k], htr[:6000], fte[k], hte)
        res["energy_on_G"][k] = target_energy(to_functions_on_G(fg[k], g, 8), h_of_g.astype(float) * 2 - 1, rank_tol=1e-2)
    return res


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--steps", type=int, default=600)
    ap.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2])
    ap.add_argument("--oracle", action="store_true", help="linear embedding + generators fixed to the true action")
    args = ap.parse_args()
    setup(threads=2)
    out = {}
    name = "e3_handedness_oracle" if args.oracle else "e3_handedness"
    for v in VARIANTS:
        out[v] = [run(v, s, args.steps, args.oracle) for s in args.seeds]
        save(name, out)


if __name__ == "__main__":
    main()
