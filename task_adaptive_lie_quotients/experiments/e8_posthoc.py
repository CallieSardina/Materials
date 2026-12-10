"""E8: post-hoc discovery of invariance generators in a frozen hard-sharing network.

Train a plain MLP on the S4 coset tasks.  For every task and depth, learn a finite-order
generator on the frozen latent that leaves that task's downstream computation unchanged
(GLIDE's factual criterion), then ask which group elements it implements.  Recovery means the
matched set equals K_t; an untrained generator is the control.
"""
from __future__ import annotations

import argparse

import numpy as np
import torch

from common import device, s4_cyclic_tasks, save, setup
from talq.data.finite_group import FiniteGroupData
from talq.eval.recovery import jaccard, match_group_elements
from talq.generators.param import make_generator
from talq.groups.catalog import get_group
from talq.models.posthoc import discover_invariance_generator
from talq.models.trunk import MLPNet, MLPStem
from talq.train import TrainConfig, evaluate, train


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--steps", type=int, default=800)
    ap.add_argument("--disc_steps", type=int, default=500)
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()
    setup(threads=2)
    G = get_group("S4")
    tasks = s4_cyclic_tasks(G)
    data = FiniteGroupData(G, tasks, seed=args.seed)
    X, Y, _ = data.sample(20000, seed=args.seed)
    Xv, Yv, _ = data.sample(4000, seed=args.seed + 100)
    net = MLPNet(MLPStem(data.embed_dim, 64), 64, 2, data.task_specs, fixed_depth="last")
    train(net, X, Y, data.task_specs, TrainConfig(steps=args.steps, eval_every=args.steps // 2, device=device()), Xv, Yv)
    net.cpu().eval()
    for p in net.parameters():
        p.requires_grad_(False)
    Xg, g, _ = data.grid(16)
    with torch.no_grad():
        Ztr = net.features(X[:8000])
        Zg = net.features(Xg)
    out = {"acc": evaluate(net, Xv, Yv, data.task_specs), "tasks": {}}
    for t in tasks:
        rows = []
        for depth in range(net.L + 1):
            tail = lambda z, d=depth, name=t.name: net.tail(z, d, name)
            disc = discover_invariance_generator(Ztr[depth], tail, data.task_specs[tasks.index(t)], "cyclic",
                                                 {"k": 4, "n": len(t.subgroup)}, steps=args.disc_steps, seed=args.seed)
            gen, white = disc["generator"], disc["whitening"]
            with torch.no_grad():
                Zt = white(Zg[depth]).numpy().reshape(G.order, 16, -1)
            m = match_group_elements(gen, Zt, G)
            ctrl = match_group_elements(make_generator("cyclic", Zt.shape[-1], k=4, n=len(t.subgroup)), Zt, G)
            rows.append({"depth": depth, "jaccard": jaccard(m["set"], t.subgroup), "is_subgroup": m["is_subgroup"],
                         "residual": float(np.mean(m["residuals"][1:])), "final": disc["history"][-1],
                         "control_jaccard": jaccard(ctrl["set"], t.subgroup),
                         "control_residual": float(np.mean(ctrl["residuals"][1:]))})
            print(t.name, rows[-1], flush=True)
        out["tasks"][t.name] = rows
        save("e8_posthoc", out)


if __name__ == "__main__":
    main()
