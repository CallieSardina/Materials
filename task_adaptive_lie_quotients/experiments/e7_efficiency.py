"""E7 (P5): label efficiency of quotient adapters on a frozen backbone.

1. Pretrain a backbone (CNN stem + 3 MLP layers) on Shapes2D source tasks {shape, angle}.
2. Freeze it and cache per-layer features (the same pipeline the real-data scripts use).
3. Adapt to held-out tasks {scale, x, y, hue} with n labels, comparing
     talq_u1 / talq_torus  quotient adapters (one generator per task per layer, depth-gated)
     probe                 identical adapter with identity views (no quotient)
     mlp_probe             identity views + MLP heads
     linear_best_layer     ridge probe on the best layer chosen ON THE TEST SET (favours the baseline)
"""
from __future__ import annotations

import argparse

import numpy as np
import torch
from sklearn.linear_model import Ridge
from sklearn.preprocessing import StandardScaler

from common import RESULTS, device, save, setup
from talq.data.external import save_features
from talq.data.shapes2d import Shapes2D
from talq.eval.efficiency import area_under_curve
from talq.layers.qsl import ViewSpec
from talq.losses import TaskSpec, task_metric
from talq.models.talq import TALQAdapter
from talq.models.trunk import CNNStem, MLPNet
from talq.train import TrainConfig, evaluate, train

SOURCE, TARGET = ["shape", "angle"], ["scale", "x", "y", "hue"]


def pretrain_backbone(seed, steps):
    tr, va = Shapes2D(16000, seed=seed), Shapes2D(3000, seed=seed + 100)
    va.stats = tr.stats
    tasks = [TaskSpec.make(k, *Shapes2D.task_kinds[k]) for k in SOURCE]
    Ytr, Yva = tr.targets(), va.targets()
    net = MLPNet(CNNStem(3, 64), 64, 3, tasks, fixed_depth="last")
    train(net, tr.X, {k: Ytr[k] for k in SOURCE}, tasks, TrainConfig(steps=steps, eval_every=steps // 2, seed=seed,
                                                                         device=device()), va.X, {k: Yva[k] for k in SOURCE})
    net.cpu().eval()
    with torch.no_grad():
        ftr = [torch.cat(z) for z in zip(*[net.features(tr.X[s:s + 2048]) for s in range(0, len(tr.X), 2048)])]
        fte = [torch.cat(z) for z in zip(*[net.features(va.X[s:s + 2048]) for s in range(0, len(va.X), 2048)])]
    return ftr, fte, Ytr, Yva


def adapter(method, dims, tasks):
    if method == "talq_u1":
        return TALQAdapter(dims, tasks, ViewSpec("t", "toral", {"k": 4}, "polynomial"), view_dim=32)
    if method == "talq_torus":
        return TALQAdapter(dims, tasks, ViewSpec("t", "torus", {"k": 4}, "polynomial"), view_dim=32)
    if method == "probe":
        return TALQAdapter(dims, tasks, ViewSpec("t", "identity"), view_dim=32)
    if method == "mlp_probe":
        return TALQAdapter(dims, tasks, ViewSpec("t", "identity"), view_dim=32, head_hidden=64)
    raise ValueError(method)


def linear_best_layer(ftr, Ytr, fte, Yte, idx, tasks):
    out = {}
    for t in tasks:
        best = -np.inf
        for A, B in zip(ftr, fte):
            sc = StandardScaler().fit(A[idx])
            y = Ytr[t.name][idx].numpy()
            yy = np.stack([np.cos(y), np.sin(y)], 1) if t.kind == "circular" else y
            pred = Ridge(alpha=1.0).fit(sc.transform(A[idx]), yy).predict(sc.transform(B))
            best = max(best, task_metric(torch.tensor(pred, dtype=torch.float32), Yte[t.name], t))
        out[t.name] = best
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ns", type=int, nargs="+", default=[64, 128, 256, 512, 1024, 4096])
    ap.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2])
    ap.add_argument("--steps", type=int, default=400)
    ap.add_argument("--backbone_steps", type=int, default=1000)
    ap.add_argument("--methods", nargs="+", default=["talq_u1", "talq_torus", "probe", "mlp_probe", "linear_best_layer"])
    args = ap.parse_args()
    setup(threads=2)
    ftr, fte, Ytr, Yte = pretrain_backbone(0, args.backbone_steps)
    tasks = [TaskSpec.make(k, *Shapes2D.task_kinds[k]) for k in TARGET]
    Ytr = {k: Ytr[k] for k in TARGET}
    Yte = {k: Yte[k] for k in TARGET}
    # cache in the standard real-data format (exercises the same loader the GPU scripts use)
    split = np.r_[np.zeros(len(ftr[0]), int), np.full(len(fte[0]), 2)]
    save_features(str(RESULTS / "cache" / "shapes_backbone"), [torch.cat([a, b]).numpy() for a, b in zip(ftr, fte)],
                  {k: torch.cat([Ytr[k], Yte[k]]).numpy() for k in TARGET}, split, tasks,
                  {"backbone": "MLPNet(CNNStem) pretrained on shape+angle"}, standardize_regression=False)
    dims = [f.shape[1] for f in ftr]
    curves = {m: {t.name: {"n": args.ns, "mean": [], "std": []} for t in tasks} for m in args.methods}
    for n in args.ns:
        for m in args.methods:
            per_seed = []
            for s in args.seeds:
                idx = np.random.default_rng(1000 + s).choice(len(ftr[0]), size=n, replace=False)
                if m == "linear_best_layer":
                    per_seed.append(linear_best_layer(ftr, Ytr, fte, Yte, idx, tasks))
                    continue
                model = adapter(m, dims, tasks)
                model.fit_whitening(ftr)  # unlabeled statistics
                cfg = TrainConfig(steps=args.steps, batch_size=min(256, n), eval_every=0, seed=s, device=device(),
                                  weight_decay=1e-3, log=False)
                train(model, ftr, Ytr, tasks, cfg, train_idx=idx)
                per_seed.append(evaluate(model.cpu(), fte, Yte, tasks))
            for t in tasks:
                vals = [r[t.name] for r in per_seed]
                curves[m][t.name]["mean"].append(float(np.mean(vals)))
                curves[m][t.name]["std"].append(float(np.std(vals)))
            print(n, m, {t.name: round(curves[m][t.name]["mean"][-1], 3) for t in tasks}, flush=True)
        save("e7_efficiency", {"curves": curves})
    auc = {m: {t: area_under_curve(c["n"], c["mean"]) for t, c in curves[m].items()} for m in curves}
    save("e7_efficiency", {"curves": curves, "auc": auc})


if __name__ == "__main__":
    main()
