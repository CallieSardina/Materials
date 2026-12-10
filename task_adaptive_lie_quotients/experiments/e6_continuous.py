"""E6 (P1 for continuous groups): task quotients on procedural data with known factors.

Shapes2D (CNN stem): six tasks (shape, angle, scale, x, y, hue).  Each task's quotient should
be insensitive to the other factors.  Point clouds (MLP stem): chirality, shape, rg, axis;
perturbations rotation / mirror / scale each change exactly one ground-truth quantity.

Metric: factor-sensitivity matrix S[t, f] = E||phi_t(x_f) - phi_t(x)||^2 / E||phi_t(x) - phi_t(x')||^2
of each task's features at its selected depth, and selectivity = S[t, own] / mean S[t, others].
"""
from __future__ import annotations

import argparse

import numpy as np
import torch

from common import device, save, setup
from talq.data.pointcloud import ChiralPointClouds
from talq.data.shapes2d import FACTORS, Shapes2D, render
from talq.eval.accessibility import linear_probe
from talq.eval.recovery import factor_sensitivity, tangent_alignment
from talq.layers.qsl import ViewSpec
from talq.losses import TaskSpec
from talq.models.talq import TALQNet
from talq.models.trunk import CNNStem, MLPNet, MLPStem
from talq.train import TrainConfig, evaluate, train


def build(method, stem, d, tasks, L=2):
    if method == "mlp":
        return MLPNet(stem, d, L, tasks)
    if method == "identity":
        return TALQNet(stem, d, L, tasks, ViewSpec("t", "identity"), n_free=0)
    gen = {"u1": ("toral", {"k": 4}), "torus": ("torus", {"k": 4})}[method]
    return TALQNet(stem, d, L, tasks, ViewSpec("t", gen[0], gen[1], "polynomial"), n_free=1)


@torch.no_grad()
def feature_fn(model, task):
    def f(X):
        model.eval()
        outs = []
        for s in range(0, X.shape[0], 1024):
            xb = X[s:s + 1024]
            if isinstance(model, MLPNet):
                zs = model.features(xb)
                outs.append(zs[model.heads[task].selected_depth()].numpy())
            else:
                o = model(xb)
                outs.append(o["task_phis"][task][model.heads[task].selected_depth()].numpy())
        return np.concatenate(outs)
    return f


def sensitivity_block(model, tasks, X, perturbed, own):
    S, sel = {}, {}
    for t in tasks:
        S[t.name] = factor_sensitivity(feature_fn(model, t.name), X, perturbed)
        if own.get(t.name):
            o = S[t.name][own[t.name]]
            others = [v for k, v in S[t.name].items() if k != own[t.name]]
            sel[t.name] = float(o / (np.mean(others) + 1e-12))
    return S, sel


@torch.no_grad()
def generator_alignment(model, tasks, X, X_small_moves):
    """Alignment of each task generator (at its selected depth) with each factor's latent tangent.
    A task's quotient should absorb NUISANCE factors, so alignment with other factors is the
    signal; alignment with the task's own factor would mean it quotients what it needs."""
    if isinstance(model, MLPNet) or not hasattr(model, "task_generators"):
        return None
    model.eval()
    base = model(X)["depth_outs"]
    moved = {f: model(Xf)["depth_outs"] for f, Xf in X_small_moves.items()}
    out = {}
    for t in tasks:
        d = model.heads[t.name].selected_depth()
        gen = model.task_generators(t.name)[d]
        if gen is None:
            continue
        zt = base[d]["zt"]
        out[t.name] = {f: tangent_alignment(gen, zt, moved[f][d]["zt"] - zt) for f in X_small_moves}
    return out


def run_shapes(method, seed, steps, n_train):
    tr, va = Shapes2D(n_train, seed=seed), Shapes2D(3000, seed=seed + 100)
    tasks = [TaskSpec.make(k, kind, n) for k, (kind, n) in Shapes2D.task_kinds.items()]
    Ytr, Yva = tr.targets(), va.targets()
    va.stats = tr.stats
    Yva = va.targets()
    model = build(method, CNNStem(3, 64), 64, tasks)
    train(model, tr.X, Ytr, tasks, TrainConfig(steps=steps, eval_every=steps // 4, seed=seed, device=device()), va.X, Yva)
    model.cpu()
    sub = {k: v[:1000] for k, v in va.f.items()}
    Xs = torch.tensor(render(sub))
    pert = {f: torch.tensor(render(Shapes2D.perturb(sub, f, 0.15))) for f in FACTORS}
    S, sel = sensitivity_block(model, tasks, Xs, pert, {t.name: t.name for t in tasks})
    small = {f: torch.tensor(render(Shapes2D.perturb(sub, f, 0.02))) for f in FACTORS if f != "shape"}
    align = generator_alignment(model, tasks, Xs, small)
    return {"score": evaluate(model, va.X, Yva, tasks), "sensitivity": S, "selectivity": sel, "alignment": align,
            "depths": {t.name: model.heads[t.name].selected_depth() for t in tasks}}


def run_points(method, seed, steps, n_train):
    tr, va = ChiralPointClouds(n_train, seed=seed), ChiralPointClouds(3000, seed=seed + 100)
    tasks = [TaskSpec.make(k, kind, n) for k, (kind, n) in ChiralPointClouds.task_kinds.items()]
    model = build(method, MLPStem(24, 64), 64, tasks, L=3)
    train(model, tr.X, tr.Y, tasks, TrainConfig(steps=steps, eval_every=steps // 4, seed=seed, device=device()), va.X, va.Y)
    model.cpu()
    pert = {k: va.perturbed(k, seed=seed) for k in ("rotation", "mirror", "scale")}
    own = {"chirality": "mirror", "rg": "scale", "axis": "rotation"}
    S, sel = sensitivity_block(model, tasks, va.X, pert, own)
    align = generator_alignment(model, tasks, va.X, {k: va.perturbed(k, 0.03, seed=seed) for k in ("rotation", "scale")})
    # chirality accessibility across depth (linear probe on the trunk latents)
    with torch.no_grad():
        model.eval()
        ztr = model(tr.X[:6000])["zs"] if not isinstance(model, MLPNet) else model.features(tr.X[:6000])
        zva = model(va.X)["zs"] if not isinstance(model, MLPNet) else model.features(va.X)
    chir = [linear_probe(a.numpy(), tr.Y["chirality"][:6000].numpy(), b.numpy(), va.Y["chirality"].numpy())
            for a, b in zip(ztr, zva)]
    return {"score": evaluate(model, va.X, va.Y, tasks), "sensitivity": S, "selectivity": sel, "alignment": align,
            "chirality_probe_by_depth": chir, "depths": {t.name: model.heads[t.name].selected_depth() for t in tasks}}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--steps", type=int, default=1200)
    ap.add_argument("--n_train", type=int, default=16000)
    ap.add_argument("--seeds", type=int, nargs="+", default=[0])
    ap.add_argument("--which", nargs="+", default=["shapes", "points"])
    args = ap.parse_args()
    setup(threads=2)
    out = {}
    if "shapes" in args.which:
        out["shapes"] = {m: [run_shapes(m, s, args.steps, args.n_train) for s in args.seeds] for m in ("u1", "identity", "mlp")}
        save("e6_continuous", out)
    if "points" in args.which:
        out["points"] = {m: [run_points(m, s, args.steps, args.n_train) for s in args.seeds]
                         for m in ("torus", "u1", "identity", "mlp")}
        save("e6_continuous", out)


if __name__ == "__main__":
    main()
