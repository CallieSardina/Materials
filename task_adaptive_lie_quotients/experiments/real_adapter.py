"""Train and evaluate TALQ quotient adapters on cached real-backbone features (GPU).

Input: a features file written by scripts/extract_*.py or scripts/pack_features.py.
For each label budget n and seed, every method is trained on n labelled training rows and
evaluated on the test split.  Baselines use the identical adapter with identity views, so the
only difference is the quotient.

    python experiments/real_adapter.py --features features/qm9_molformer --ns 100 1000 10000 all \
        --methods talq_u1 talq_torus probe mlp_probe linear_val --out qm9_molformer

Outputs results/real_<out>.json with per-task scores, label-efficiency AUCs, the depth each head
selected, and generator diagnostics (orbit fraction and cross-task commutators).
"""
from __future__ import annotations

import argparse
import json
from itertools import combinations

import numpy as np
import torch
from sklearn.linear_model import Ridge, RidgeClassifier
from sklearn.preprocessing import StandardScaler

from common import device, save, setup
from talq.data.external import load_features, split_indices
from talq.eval.efficiency import area_under_curve
from talq.eval.spectral import commutator_map
from talq.layers.qsl import ViewSpec
from talq.losses import orbit_fraction, task_metric
from talq.models.talq import TALQAdapter
from talq.train import TrainConfig, evaluate, train


def build(method, dims, tasks, k, view_dim, depth_proj):
    kw = dict(view_dim=view_dim, depth_proj=depth_proj)
    if method == "talq_u1":
        return TALQAdapter(dims, tasks, ViewSpec("t", "toral", {"k": k}, "polynomial"), **kw)
    if method == "talq_torus":
        return TALQAdapter(dims, tasks, ViewSpec("t", "torus", {"k": k}, "polynomial"), **kw)
    if method == "talq_involution":
        return TALQAdapter(dims, tasks, ViewSpec("t", "involution", {"k": k}, "polynomial"), **kw)
    if method == "probe":
        return TALQAdapter(dims, tasks, ViewSpec("t", "identity"), **kw)
    if method == "mlp_probe":
        return TALQAdapter(dims, tasks, ViewSpec("t", "identity"), head_hidden=4 * view_dim, **kw)
    raise ValueError(method)


def linear_val(feats, Y, tasks, tr, va, te):
    """Ridge probe per layer; layer chosen on the validation split (standard protocol)."""
    out = {}
    for t in tasks:
        best_val, best_test = -np.inf, None
        for F in feats:
            F = F.numpy()
            sc = StandardScaler().fit(F[tr])
            A, V, T = sc.transform(F[tr]), sc.transform(F[va]), sc.transform(F[te])
            y = Y[t.name].numpy()
            if t.kind == "class":
                clf = RidgeClassifier(alpha=1.0).fit(A, y[tr])
                sv, st = clf.score(V, y[va]), clf.score(T, y[te])
            else:
                yy = np.stack([np.cos(y), np.sin(y)], 1) if t.kind == "circular" else y
                reg = Ridge(alpha=1.0).fit(A, yy[tr])
                sv = task_metric(torch.tensor(reg.predict(V), dtype=torch.float32), Y[t.name][va], t)
                st = task_metric(torch.tensor(reg.predict(T), dtype=torch.float32), Y[t.name][te], t)
            if sv > best_val:
                best_val, best_test = sv, st
        out[t.name] = float(best_test)
    return out


@torch.no_grad()
def diagnostics(model, feats, tasks, idx):
    model.eval()
    xb = [f[idx[:2048]].to(next(model.parameters()).device) for f in feats]
    out = model(xb)
    diag = {"depth": {t.name: model.heads[t.name].selected_depth() for t in tasks}, "orbit_fraction": {}, "commutators": {}}
    for i, t in enumerate(tasks):
        diag["orbit_fraction"][t.name] = [float(orbit_fraction(b.views[i].gen, d["zt"], b.whiten.Winv)) if b.views[i].gen else 0.0
                                          for b, d in zip(model.banks, out["depth_outs"])]
    for l, bank in enumerate(model.banks):
        gens = [v.gen for v in bank.views]
        if all(g is not None for g in gens) and len(gens) > 1:
            M = commutator_map([g.cpu() for g in gens])
            diag["commutators"][l] = {f"{a.name}|{b.name}": float(M[i, j])
                                      for (i, a), (j, b) in combinations(list(enumerate(tasks)), 2)}
            for g in gens:
                g.to(next(model.parameters()).device)
    return diag


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--features", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--ns", nargs="+", default=["100", "1000", "all"])
    ap.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2])
    ap.add_argument("--methods", nargs="+", default=["talq_u1", "talq_torus", "probe", "mlp_probe", "linear_val"])
    ap.add_argument("--tasks", nargs="+", default=None, help="subset of task names")
    ap.add_argument("--layers", type=int, nargs="+", default=None, help="subset of cached layers")
    ap.add_argument("--steps", type=int, default=2000)
    ap.add_argument("--batch_size", type=int, default=256)
    ap.add_argument("--lr", type=float, default=2e-3)
    ap.add_argument("--k", type=int, default=4, help="planes per generator")
    ap.add_argument("--view_dim", type=int, default=64)
    ap.add_argument("--depth_proj", type=int, default=0, help="learned projection width for wide layers (0 = none)")
    ap.add_argument("--beta", type=float, default=2.0)
    ap.add_argument("--lam_dist", type=float, default=1.0)
    ap.add_argument("--dist_kind", default="swd", choices=["swd", "chamfer", "mmd"])
    args = ap.parse_args()
    setup()
    feats, Y, tasks, split, info = load_features(args.features, args.layers)
    if args.tasks:
        tasks = [t for t in tasks if t.name in args.tasks]
        Y = {t.name: Y[t.name] for t in tasks}
    tr, va, te = split_indices(split)
    dims = [f.shape[1] for f in feats]
    print(f"{info.get('backbone')} | {len(dims)} layers, dims {sorted(set(dims))} | {len(tasks)} tasks | "
          f"train {len(tr)} val {len(va)} test {len(te)} | device {device()}")
    Xte = [f[te] for f in feats]
    Yte = {k: v[te] for k, v in Y.items()}
    results = {"info": info, "args": vars(args), "scores": {}, "diagnostics": {}}
    for n_str in args.ns:
        n = len(tr) if n_str == "all" else min(int(n_str), len(tr))
        for m in args.methods:
            runs = []
            for s in args.seeds:
                idx = np.random.default_rng(1000 + s).choice(tr, size=n, replace=False)
                if m == "linear_val":
                    runs.append(linear_val(feats, Y, tasks, idx, va, te))
                    continue
                model = build(m, dims, tasks, args.k, args.view_dim, args.depth_proj or None)
                if not args.depth_proj:
                    model.fit_whitening([f[tr] for f in feats])
                cfg = TrainConfig(steps=args.steps, batch_size=min(args.batch_size, n), lr=args.lr, eval_every=0,
                                  seed=s, device=device(), beta=args.beta, lam_dist=args.lam_dist, dist_kind=args.dist_kind, log=False)
                train(model, feats, Y, tasks, cfg, train_idx=idx)
                runs.append(evaluate(model, Xte, Yte, tasks, device=device()))
                if s == args.seeds[0] and m.startswith("talq"):
                    results["diagnostics"][f"{m}@{n}"] = diagnostics(model, feats, tasks, idx)
            results["scores"].setdefault(m, {})[n] = {t.name: [r[t.name] for r in runs] for t in tasks}
            mean = np.mean([np.mean(v) for v in results["scores"][m][n].values()])
            print(f"n={n:6d} {m:16s} mean over tasks {mean:.4f}", flush=True)
            save(f"real_{args.out}", results)
    # label-efficiency AUC per method (mean over tasks and seeds)
    auc = {}
    for m, by_n in results["scores"].items():
        ns = sorted(by_n)
        means = [np.mean([np.mean(v) for v in by_n[n].values()]) for n in ns]
        auc[m] = area_under_curve(ns, means)
    results["auc"] = auc
    save(f"real_{args.out}", results)


if __name__ == "__main__":
    main()
