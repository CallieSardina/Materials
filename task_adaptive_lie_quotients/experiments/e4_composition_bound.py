"""E4 (P4): right-composition queries are answerable from a quotient code exactly up to the
note's bound |H_eff ∩ aKa^{-1}| / |H_eff|.

Train TALQ on a single coset task for H (so the task view has effective stabilizer H), freeze
it, then fit MLP probes on the view for queries "which coset of K contains g a?".
"""
from __future__ import annotations

import argparse

import numpy as np
from sklearn.neural_network import MLPClassifier
from sklearn.preprocessing import StandardScaler

from common import device, save, setup
from talq.data.finite_group import FiniteGroupData, GroupTask
from talq.eval.bounds import composition_bound, composition_targets
from talq.eval.recovery import collect_task_features
from talq.groups.catalog import get_group
from talq.layers.qsl import ViewSpec
from talq.models.talq import TALQNet
from talq.models.trunk import MLPStem
from talq.train import TrainConfig, train


def choose_queries(G, H, n=10, seed=0):
    rng = np.random.default_rng(seed)
    subs = [s for s in G.all_subgroups() if 1 < len(s) < G.order]
    by_bound = {}
    for _ in range(4000):
        K = subs[rng.integers(0, len(subs))]
        a = int(rng.integers(0, G.order))
        b = round(composition_bound(G, H, a, K), 3)
        lst = by_bound.setdefault(b, [])
        if (a, K) not in lst:
            lst.append((a, K))
    keys = sorted(by_bound)
    per = max(1, n // len(keys))
    return [(a, K, b) for b in keys for (a, K) in by_bound[b][:per]]


def probe(Ftr, ytr, Fte, yte, seed):
    sc = StandardScaler().fit(Ftr)
    clf = MLPClassifier((128, 128), max_iter=400, random_state=seed, early_stopping=True)
    clf.fit(sc.transform(Ftr), ytr)
    return float(clf.score(sc.transform(Fte), yte))


def run(H_name, H, G, seed, steps):
    task = GroupTask("H", "coset", H)
    data = FiniteGroupData(G, [task], seed=seed)
    X, Y, meta = data.sample(16000, seed=seed)
    Xt, Yt, metat = data.sample(4000, seed=seed + 100)
    view = ViewSpec("H", "cyclic", {"k": 4, "n": len(H)}, "reynolds", {"n_samples": 8})
    model = TALQNet(MLPStem(data.embed_dim, 64), 64, 2, data.task_specs, view, n_free=1)
    train(model, X, Y, data.task_specs, TrainConfig(steps=steps, eval_every=steps // 2, seed=seed, device=device()), Xt, Yt)
    model.cpu()
    d = model.heads["H"].selected_depth()
    Ftr = collect_task_features(model, X)[0]["H"][d]
    Fte = collect_task_features(model, Xt)[0]["H"][d]
    import torch
    with torch.no_grad():
        Z0tr, Z0te = model.stem(X).numpy(), model.stem(Xt).numpy()
    rows = []
    for a, K, b in choose_queries(G, H, seed=seed):
        tgt = composition_targets(G, a, K)
        rows.append({"a": a, "K_order": len(K), "bound": b,
                     "acc_quotient": probe(Ftr, tgt[meta["g"]], Fte, tgt[metat["g"]], seed),
                     "acc_z0": probe(Z0tr, tgt[meta["g"]], Z0te, tgt[metat["g"]], seed)})
        print(H_name, rows[-1], flush=True)
    return {"H": sorted(H), "depth": d, "queries": rows}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--steps", type=int, default=600)
    ap.add_argument("--seeds", type=int, nargs="+", default=[0])
    args = ap.parse_args()
    setup(threads=2)
    G = get_group("S4")
    Hs = {"<(01)>": G.closure([G.index[(1, 0, 2, 3)]]), "<(0123)>": G.closure([G.index[(1, 2, 3, 0)]])}
    out = {}
    for name, H in Hs.items():
        out[name] = [run(name, H, G, s, args.steps) for s in args.seeds]
        save("e4_composition_bound", out)


if __name__ == "__main__":
    main()
