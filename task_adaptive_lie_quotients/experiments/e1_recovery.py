"""E1 (P1): do task quotients recover the true coset structure G/K_t, and does the joint
code recover H_eff = ∩ K?

S4 with four coset tasks whose stabilizers are non-normal cyclic subgroups (orders 2, 2, 3, 4).
Methods: TALQ with oracle-order cyclic generators, continuous U(1) generators, involutions,
no generator losses; identity views (no quotient); hard-sharing MLP.
"""
from __future__ import annotations

import argparse
from itertools import combinations

import numpy as np
import torch

from common import Timer, device, s4_cyclic_tasks, save, setup
from talq.data.finite_group import FiniteGroupData
from talq.eval.recovery import (collect_task_features, fiber_ari, fiber_ratio, jaccard, match_group_elements,
                                recovered_stabilizer, tangent_alignment, to_functions_on_G)
from talq.groups.catalog import get_group
from talq.layers.qsl import ViewSpec
from talq.models.talq import TALQNet
from talq.models.trunk import MLPNet, MLPStem
from talq.train import TrainConfig, evaluate, train


def build(method, data, tasks, d=64, L=2):
    stem = MLPStem(data.embed_dim, d)
    if method == "mlp":
        return MLPNet(stem, d, L, data.task_specs)
    if method == "identity":
        return TALQNet(stem, d, L, data.task_specs, ViewSpec("t", "identity"), n_free=0)
    if method in ("cyclic", "cyclic_noorbit"):
        per = {t.name: ViewSpec(t.name, "cyclic", {"k": 4, "n": len(t.subgroup)}, "reynolds", {"n_samples": 8}) for t in tasks}
        return TALQNet(stem, d, L, data.task_specs, ViewSpec("t", "toral"), n_free=1, per_task_view=per)
    if method in ("finite", "finite_noorbit"):
        per = {t.name: ViewSpec(t.name, "finite", {"n": len(t.subgroup)}, "reynolds", {"n_samples": 8}) for t in tasks}
        return TALQNet(stem, d, L, data.task_specs, ViewSpec("t", "toral"), n_free=1, per_task_view=per)
    if method == "u1":
        return TALQNet(stem, d, L, data.task_specs, ViewSpec("t", "toral", {"k": 4}, "polynomial"), n_free=1)
    if method == "involution":
        return TALQNet(stem, d, L, data.task_specs, ViewSpec("t", "involution", {"k": 4}, "polynomial"), n_free=1)
    raise ValueError(method)


def task_features(model, Xg):
    if isinstance(model, MLPNet):
        model.eval()
        with torch.no_grad():
            zs = [z.numpy() for z in model.features(Xg)]
        return {t.name: zs for t in model.tasks}, None
    return collect_task_features(model, Xg)


def run(method, seed, steps, G, tasks, nuisance=1.0):
    data = FiniteGroupData(G, tasks, seed=seed, nuisance_scale=nuisance)
    X, Y, _ = data.sample(20000, seed=seed)
    Xv, Yv, _ = data.sample(4000, seed=seed + 100)
    model = build(method, data, tasks)
    cfg = TrainConfig(steps=steps, eval_every=steps // 4, seed=seed, device=device(),
                      generator_losses=not method.endswith("_noorbit"))
    with Timer() as tm:
        train(model, X, Y, data.task_specs, cfg, Xv, Yv)
    model.cpu()
    acc = evaluate(model, Xv, Yv, data.task_specs)
    Xg, g, _ = data.grid(48)
    feats, zts = task_features(model, Xg)
    res = {"acc": acc, "time": tm.dt, "tasks": {}}
    sel = {}
    for t in tasks:
        lab = data.labels_G[t.name]
        depth = model.heads[t.name].selected_depth()
        per_depth = []
        for l, F in enumerate(feats[t.name]):
            Fg = to_functions_on_G(F, g, G.order)
            stab = recovered_stabilizer(G, Fg)
            per_depth.append({"ari": fiber_ari(Fg, lab), "fiber_ratio": fiber_ratio(Fg, lab),
                              "stab_jaccard": jaccard(stab, t.subgroup), "stab_size": len(stab)})
        sel[t.name] = to_functions_on_G(feats[t.name][depth], g, G.order)
        entry = {"depth": depth, "per_depth": per_depth, **per_depth[depth]}
        # does the generator implement right multiplication by K?
        if hasattr(model, "task_generators"):
            gen = model.task_generators(t.name)[depth]
            if gen is not None and not gen.finite and data.nuisance_scale > 0:
                Z = torch.tensor(zts[depth]).reshape(G.order, 48, -1)
                T = (torch.roll(Z, -1, 1) - torch.roll(Z, 1, 1)).reshape(-1, Z.shape[-1])
                entry["nuisance_alignment"] = tangent_alignment(gen, Z.reshape(-1, Z.shape[-1]), T)
                entry["alignment_chance"] = 1.0 / Z.shape[-1]
            if gen is not None and gen.finite:
                Zt = zts[depth].reshape(G.order, -1, zts[depth].shape[-1])
                m = match_group_elements(gen, Zt, G)
                entry["generator_match"] = {"jaccard": jaccard(m["set"], t.subgroup), "is_subgroup": m["is_subgroup"],
                                            "elements": m["elements"], "nuisance_shifts": m["shifts"],
                                            "implements_nuisance_rotation": m["implements_nuisance_rotation"],
                                            "mean_residual": float(np.mean(m["residuals"][1:]))}
        res["tasks"][t.name] = entry
    # joint stabilizers of pairs vs K_i ∩ K_j  (Prop. 1)
    joint = {}
    for a, b in combinations(tasks, 2):
        Fj = np.concatenate([sel[a.name], sel[b.name]], 1)
        joint[f"{a.name}+{b.name}"] = {"recovered": sorted(recovered_stabilizer(G, Fj)),
                                       "true": sorted(a.subgroup & b.subgroup),
                                       "jaccard": jaccard(recovered_stabilizer(G, Fj), a.subgroup & b.subgroup)}
    res["joint"] = joint
    return res


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--steps", type=int, default=600)
    ap.add_argument("--seeds", type=int, nargs="+", default=[0, 1])
    ap.add_argument("--methods", nargs="+", default=["finite", "cyclic", "u1", "identity", "mlp"])
    ap.add_argument("--nuisance", type=float, default=1.0, help="scale of the SO(2) nuisance (0 = none)")
    ap.add_argument("--name", default="e1_recovery")
    args = ap.parse_args()
    setup(threads=2)
    G = get_group("S4")
    tasks = s4_cyclic_tasks(G)
    out = {"group": "S4", "nuisance": args.nuisance, "subgroups": {t.name: sorted(t.subgroup) for t in tasks}, "runs": {}}
    for m in args.methods:
        out["runs"][m] = []
        for s in args.seeds:
            print(f"=== {m} seed {s}")
            out["runs"][m].append(run(m, s, args.steps, G, tasks, args.nuisance))
            save(args.name, out)


if __name__ == "__main__":
    main()
