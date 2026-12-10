"""E5 (P6 and test (i)/(ii) of the note): layerwise evolution of symmetry and accessibility.

S4 with the four coset tasks plus the permutation sign.  For a hard-sharing MLP (4 layers) and
a TALQ net (3 QSLs) we measure at every depth l:
  * equivariance defect, displacement and group-law residual of the right action of each K_t
  * isotypic profile of the readout space (functions on G) and accessibility degrees
  * linear-probe accuracy of every task
  * (TALQ) orbit fraction of each task generator
"""
from __future__ import annotations

import argparse

import numpy as np
import torch

from common import device, s4_cyclic_tasks, save, setup
from talq.data.finite_group import FiniteGroupData, GroupTask
from talq.eval.accessibility import linear_probe, readout_accessibility, readout_profile
from talq.eval.defect import equivariance_defect
from talq.eval.recovery import to_functions_on_G
from talq.groups import harmonic as hm
from talq.groups.catalog import get_group
from talq.layers.qsl import ViewSpec
from talq.losses import orbit_fraction
from talq.models.talq import TALQNet
from talq.models.trunk import MLPNet, MLPStem
from talq.train import TrainConfig, evaluate, train


@torch.no_grad()
def latents(model, X):
    model.eval()
    if isinstance(model, MLPNet):
        return [z.numpy() for z in model.features(X)], None
    out = model(X)
    return [z.numpy() for z in out["zs"]], out


def run(kind, seed, steps):
    G = get_group("S4")
    tasks = s4_cyclic_tasks(G) + [GroupTask("sign", "sign")]
    data = FiniteGroupData(G, tasks, seed=seed)
    X, Y, meta = data.sample(20000, seed=seed)
    Xv, Yv, metav = data.sample(4000, seed=seed + 100)
    stem = MLPStem(data.embed_dim, 64)
    if kind == "mlp":
        model = MLPNet(stem, 64, 4, data.task_specs, fixed_depth="last")
    else:
        per = {t.name: ViewSpec(t.name, "cyclic", {"k": 4, "n": len(t.subgroup)}, "reynolds") for t in tasks if t.subgroup}
        per["sign"] = ViewSpec("sign", "toral", {"k": 4}, "polynomial")
        model = TALQNet(stem, 64, 3, data.task_specs, ViewSpec("t", "toral"), n_free=1, per_task_view=per)
    train(model, X, Y, data.task_specs, TrainConfig(steps=steps, eval_every=steps // 2, seed=seed, device=device()), Xv, Yv)
    model.cpu()
    comps = hm.isotypic_decomposition(G)
    Xg, g, _ = data.grid(16)
    Zg, outg = latents(model, Xg)
    Ztr, _ = latents(model, X[:8000])
    Zte, _ = latents(model, Xv)
    depths = []
    for l in range(len(Zg)):
        Z = Zg[l].reshape(G.order, 16, -1)
        Fg = Z.mean(1)
        entry = {"depth": l, "defect": {}, "probe": {}}
        for t in tasks:
            if t.subgroup is not None:
                entry["defect"][t.name] = equivariance_defect(G, Z, sorted(t.subgroup), side="right")
            ytr = data.labels_G[t.name][meta["g"][:8000]]
            yte = data.labels_G[t.name][metav["g"]]
            entry["probe"][t.name] = linear_probe(Ztr[l], ytr, Zte[l], yte)
        entry["isotypic_profile"] = readout_profile(Fg, comps, rank_tol=1e-2)
        entry["accessibility_degree"] = readout_accessibility(Fg, comps, max_degree=3, rank_tol=1e-2)
        depths.append(entry)
    res = {"acc": evaluate(model, Xv, Yv, data.task_specs), "depths": depths,
           "isotypic_dims": {c.label: c.dim for c in comps}}
    if kind == "talq":
        orb = {}
        with torch.no_grad():
            for i, t in enumerate(tasks):
                orb[t.name] = [float(orbit_fraction(bank.views[i].gen, d["zt"], bank.whiten.Winv)) for bank, d in
                               zip(model.depth_banks(), outg["depth_outs"])]
        res["orbit_fraction"] = orb
        res["selected_depths"] = {t.name: model.heads[t.name].selected_depth() for t in tasks}
    return res


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--steps", type=int, default=800)
    ap.add_argument("--seeds", type=int, nargs="+", default=[0])
    args = ap.parse_args()
    setup(threads=2)
    out = {}
    for kind in ("mlp", "talq"):
        out[kind] = [run(kind, s, args.steps) for s in args.seeds]
        save("e5_layerwise", out)


if __name__ == "__main__":
    main()
