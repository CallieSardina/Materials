"""Figures for every experiment whose results exist (results/*.json -> results/figures/*.png).
Palette: the validated categorical order from the dataviz reference (fixed order, light mode)."""
from __future__ import annotations

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from common import RESULTS

SERIES = ["#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac", "#008a17", "#6a4ce2", "#ec4647"]
INK, INK2, GRID = "#191919", "#666666", "#e6e6e6"
FIG = RESULTS / "figures"
FIG.mkdir(parents=True, exist_ok=True)
plt.rcParams.update({"font.size": 10, "axes.edgecolor": INK2, "axes.labelcolor": INK, "xtick.color": INK2,
                     "ytick.color": INK2, "axes.spines.top": False, "axes.spines.right": False,
                     "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.8, "axes.axisbelow": True,
                     "legend.frameon": False, "figure.dpi": 130})


def load(name):
    p = RESULTS / f"{name}.json"
    return json.loads(p.read_text()) if p.exists() else None


def finish(fig, name, title):
    fig.suptitle(title, x=0.01, ha="left", fontsize=12, fontweight="semibold", color=INK)
    fig.tight_layout()
    fig.savefig(FIG / f"{name}.png", bbox_inches="tight")
    plt.close(fig)
    print("wrote", FIG / f"{name}.png")


def e1():
    r = load("e1_recovery")
    if not r:
        return
    methods = list(r["runs"])
    fig, axes = plt.subplots(1, 2, figsize=(10, 3.4))
    ratio = [[np.mean([t["fiber_ratio"] for t in run["tasks"].values()]) for run in r["runs"][m]] for m in methods]
    axes[0].bar(methods, [np.mean(v) for v in ratio], yerr=[np.std(v) for v in ratio], color=SERIES[0], width=0.6)
    axes[0].set_ylabel("within-coset / total variance")
    axes[0].set_title("Fibers match cosets for every method (lower = tighter)", fontsize=10, color=INK2, loc="left")
    gm = {m: [np.mean([t["generator_match"]["jaccard"] for t in run["tasks"].values() if "generator_match" in t])
              for run in r["runs"][m]] for m in methods
          if any("generator_match" in t for t in r["runs"][m][0]["tasks"].values())}
    al = {m: [np.mean([t["nuisance_alignment"] for t in run["tasks"].values() if "nuisance_alignment" in t])
              for run in r["runs"][m]] for m in methods
          if any("nuisance_alignment" in t for t in r["runs"][m][0]["tasks"].values())}
    names = [f"{m}\n(match K)" for m in gm] + [f"{m}\n(align θ)" for m in al]
    vals = [np.mean(v) for v in gm.values()] + [np.mean(v) for v in al.values()]
    axes[1].bar(names, vals, color=SERIES[1], width=0.6)
    chance = [np.mean([1 / len(s) for s in r["subgroups"].values()])] * len(gm)
    axes[1].plot(range(len(gm)), chance, "_", ms=30, color=INK, mew=2, label="identity-only match")
    if al:
        axes[1].plot(range(len(gm), len(names)), [1 / 64] * len(al), "_", ms=30, color=INK2, mew=2, label="chance alignment")
    axes[1].set_ylim(0, 1)
    axes[1].set_title("Do generators implement the true symmetry?", fontsize=10, color=INK2, loc="left")
    axes[1].legend(fontsize=8, loc="upper right")
    finish(fig, "e1_recovery", "E1 · S4 coset tasks: fibers recovered, symmetries not identified")


def e2():
    learned, oracle = load("e2_overlap_spectrum"), load("e2_overlap_spectrum_oracle")
    if not learned and not oracle:
        return
    fig, axes = plt.subplots(1, 2, figsize=(10, 3.3))
    for ax, name in zip(axes, ("S3", "D4")):
        src = oracle or learned
        true = src[name][0]["spectrum_true"]
        ax.plot(range(len(true)), true, "o", ms=10, mfc="none", mec=INK, mew=1.5, label="exact (note)")
        for i, (lab, r) in enumerate((("oracle generators", oracle), ("learned generators", learned))):
            if not r:
                continue
            for k, run in enumerate(r[name]):
                sp = run["spectrum_learned"]
                ax.plot(np.arange(len(sp)) + 0.15 * (i + 1), sp, "o", ms=5, color=SERIES[i], label=lab if k == 0 else None)
        ax.set_title(f"{name}: two coset views, P1 + P2", fontsize=10, color=INK2, loc="left")
        ax.set_xlabel("eigenvalue index")
        ax.set_ylabel("eigenvalue")
        ax.legend(fontsize=8)
    finish(fig, "e2_overlap_spectrum", "E2 · Spectrum of two task views: exact with the true generator, full-rank when learned")


def e3():
    feats = ["views", "products", "interaction", "z1", "z0"]
    labels = ["φ_u ⊕ φ_v", "products φ_u⊗φ_v", "QSL interaction", "next layer z1", "input/stem z0"]
    panels = [(n, load(n)) for n in ("e3_handedness_oracle", "e3_handedness") if load(n)]
    if not panels:
        return
    fig, axes = plt.subplots(len(panels), 1, figsize=(10, 3.1 * len(panels)), sharex=True)
    for ax, (n, r) in zip(np.atleast_1d(axes), panels):
        variants = list(r)
        w = 0.8 / len(variants)
        for i, v in enumerate(variants):
            means = [np.mean([run["probe_acc"].get(f, np.nan) for run in r[v]]) for f in feats]
            ax.bar(np.arange(len(feats)) + i * w - 0.4 + w / 2, means, w * 0.9, color=SERIES[i], label=v.replace("_", " "))
        ax.axhline(0.5, color=INK2, lw=1, ls="--")
        ax.set_ylim(0.4, 1.02)
        ax.set_ylabel("probe acc. for det(g)")
        ax.set_title("oracle generators (true right action)" if "oracle" in n else "learned generators",
                     fontsize=10, color=INK2, loc="left")
    np.atleast_1d(axes)[0].legend(fontsize=8, ncol=4, loc="lower left", bbox_to_anchor=(0, 1.08))
    np.atleast_1d(axes)[-1].set_xticks(range(len(feats)))
    np.atleast_1d(axes)[-1].set_xticklabels(labels)
    finish(fig, "e3_handedness", "E3 · Handedness: chance from the views, exact after an interaction (dashed = chance)")


def e5():
    r = load("e5_layerwise")
    if not r:
        return
    fig, axes = plt.subplots(1, len(r), figsize=(5 * len(r), 3.2), sharey=True)
    axes = np.atleast_1d(axes)
    for ax, (kind, runs) in zip(axes, r.items()):
        depths = runs[0]["depths"]
        tasks = list(depths[0]["probe"])
        for i, t in enumerate(tasks):
            ax.plot([d["depth"] for d in depths], [d["probe"][t] for d in depths], "-o", color=SERIES[i], lw=2, ms=5, label=t)
        ax.set_title(kind, fontsize=10, color=INK2, loc="left")
        ax.set_xlabel("depth")
    axes[0].set_ylabel("linear-probe accuracy on z_ℓ")
    axes[-1].legend(fontsize=8)
    finish(fig, "e5_layerwise", "E5 · Linear accessibility of each task across depth")


def e6():
    r = load("e6_continuous")
    if not r:
        return
    for dom in ("shapes", "points"):
        if dom not in r:
            continue
        methods = list(r[dom])
        fig, axes = plt.subplots(1, len(methods), figsize=(3.4 * len(methods), 3.2))
        for ax, m in zip(np.atleast_1d(axes), methods):
            S = r[dom][m][0]["sensitivity"]
            tasks, facs = list(S), list(next(iter(S.values())))
            M = np.array([[S[t][f] for f in facs] for t in tasks])
            ax.imshow(M, cmap="Blues", vmin=0, vmax=max(1.0, M.max()))
            ax.set_xticks(range(len(facs)))
            ax.set_xticklabels(facs, rotation=45, ha="right", fontsize=8)
            ax.set_yticks(range(len(tasks)))
            ax.set_yticklabels(tasks, fontsize=8)
            ax.grid(False)
            for i in range(len(tasks)):
                for j in range(len(facs)):
                    ax.text(j, i, f"{M[i, j]:.2f}", ha="center", va="center", fontsize=7,
                            color="#ffffff" if M[i, j] > 0.6 * max(1.0, M.max()) else INK)
            ax.set_title(m, fontsize=10, color=INK2, loc="left")
        finish(fig, f"e6_{dom}_sensitivity", f"E6 · {dom}: sensitivity of each task's features (rows) to each factor (columns)")


def e7():
    r = load("e7_efficiency")
    if not r:
        return
    curves = r["curves"]
    methods = list(curves)
    tasks = list(curves[methods[0]])
    fig, axes = plt.subplots(1, len(tasks), figsize=(3.3 * len(tasks), 3.2), sharey=False)
    for ax, t in zip(np.atleast_1d(axes), tasks):
        for i, m in enumerate(methods):
            c = curves[m][t]
            n = c["n"][: len(c["mean"])]
            ax.plot(n, c["mean"], "-o", color=SERIES[i], lw=2, ms=4, label=m)
            ax.fill_between(n, np.array(c["mean"]) - c["std"], np.array(c["mean"]) + c["std"], color=SERIES[i], alpha=0.12, lw=0)
        ax.set_xscale("log", base=2)
        ax.set_ylim(bottom=max(ax.get_ylim()[0], -1.0))  # R² below -1 is clipped
        ax.set_title(t, fontsize=10, color=INK2, loc="left")
        ax.set_xlabel("labelled examples")
    np.atleast_1d(axes)[0].set_ylabel("test R²")
    np.atleast_1d(axes)[1].legend(fontsize=7, loc="lower right")
    finish(fig, "e7_efficiency", "E7 · Label efficiency on a frozen backbone: closed-form ridge beats every trained adapter")


if __name__ == "__main__":
    for f in (e1, e2, e3, e5, e6, e7):
        try:
            f()
        except Exception as ex:  # a missing or partial result should not stop the others
            print(f"skipped {f.__name__}: {ex}")


def theory():
    t3, t5, t6 = load("theory_T3"), load("theory_T5"), load("theory_T6")
    if t3:
        keys = ["views", "linear", "tanh", "interaction", "square", "relu", "gelu"]
        labels = ["φ_u ⊕ φ_v", "linear", "tanh (odd)", "φ_u ⊗ φ_v", "x²", "ReLU", "GELU"]
        fig, ax = plt.subplots(figsize=(9, 3.2))
        vals = [t3[k]["acc_mean"] for k in keys]
        cols = [SERIES[0] if t3[k]["energy_on_G"] < 1e-6 else SERIES[1] for k in keys]
        ax.bar(labels, vals, color=cols, width=0.6)
        ax.axhline(0.5, color=INK2, lw=1, ls="--")
        for i, k in enumerate(keys):
            ax.text(i, vals[i] + 0.01, f"energy {t3[k]['energy_on_G']:.2f}", ha="center", fontsize=8, color=INK2)
        ax.set_ylim(0.4, 1.08)
        ax.set_ylabel("probe accuracy for det(g)")
        ax.set_title("blue: no even-degree term (prediction: chance)   orange: even-degree term (prediction: readable)",
                     fontsize=9, color=INK2, loc="left")
        finish(fig, "theory_T3_handedness", "T3 · D4 handedness with selected views: exactly as the note predicts")
    if t5:
        fig, ax = plt.subplots(figsize=(6, 3))
        d = [s["depth"] for s in t5]
        ax.plot(d, [s["n_right_symmetries"] for s in t5], "-o", color=SERIES[0], lw=2, ms=7, label="measured (zero defect)")
        ax.plot(d, [len(s.get("predicted", range(24))) for s in t5], "o", ms=13, mfc="none", mec=INK, mew=1.5, label="predicted")
        for s in t5[1:]:
            ax.text(s["depth"], s["n_right_symmetries"] + 1.5, ", ".join(f"{k}: |H|={v['order']}" for k, v in s["selected"].items()),
                    ha="center", fontsize=8, color=INK2)
        ax.set_xticks(d)
        ax.set_xlabel("depth")
        ax.set_ylabel("# right translations acting linearly")
        ax.set_ylim(0, 28)
        ax.legend(fontsize=8, loc="lower right")
        finish(fig, "theory_T5_symmetry_evolution", "T5 · Symmetry evolution on S4: 24 → 2 → 24")
    if t6:
        names = list(t6)
        fig, axes = plt.subplots(1, len(names), figsize=(3.2 * len(names), 3.1), sharey=True)
        for ax, nm in zip(np.atleast_1d(axes), names):
            c = t6[nm]
            for i, (k, lab) in enumerate((("selected_view", "selected quotient"), ("true_view", "true quotient"), ("raw", "raw input"))):
                ax.plot(c["n"], c[k], "-o", color=SERIES[i], lw=2, ms=4, label=lab)
            ax.set_xscale("log", base=2)
            ax.set_title(f"K = {nm}", fontsize=10, color=INK2, loc="left")
            ax.set_xlabel("labelled examples")
        np.atleast_1d(axes)[0].set_ylabel("test accuracy")
        np.atleast_1d(axes)[0].legend(fontsize=8)
        finish(fig, "theory_T6_efficiency", "T6 · Label efficiency: selected quotient views against raw inputs (S4, noise 0.4)")


if __name__ == "__main__":
    theory()
