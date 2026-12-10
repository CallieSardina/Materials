"""Acceptance tests for the theory-exact mode (known group action on inputs).

T1  selection: every task head selects exactly its task's stabilizer from the subgroup lattice
T2  overlap spectrum and principal angles of the selected views (note, section 2, eq. 2)
T3  handedness (note's D4 example): invisible to the views and to odd activations of them,
    exposed by interactions and by activations with even-degree terms
T4  right-composition queries reach exactly |H ∩ aKa^-1| / |H|
T5  symmetry evolution across layers: which right translations survive at each depth
    (prediction: the conjugation stabilizer of the selected subgroups), left action preserved
T6  label efficiency of selected quotient views against raw inputs (selection uses the same labels)
T7  trainable (gradient) subgroup selection agrees with the closed-form selection

    python experiments/theory_suite.py            # all, ~10 min on CPU
    python experiments/theory_suite.py --only T1 T5
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import save, setup  # noqa: E402

from talq.data.finite_group import GroupTask
from talq.eval.bounds import composition_bound, composition_targets
from talq.groups import harmonic as hm
from talq.groups.catalog import dihedral, get_group, symmetric
from talq.groups.finite import generating_set
from talq.theory.core import (GroupInputs, LayerSpec, _fit_score, build_layer, drop_constant_columns,
                              features_at_identity, quotient_view, select_subgroup)
from talq.theory.diagnostics import (common_normalizer, defects, isotypic_dims, on_G, predicted_right_symmetries,
                                     readout_projector, readout_rank)
from talq.theory.softselect import train_soft_selection


def describe(G, H):
    return {"order": len(H), "normal": G.is_normal(H), "generators": [G.words[x] for x in generating_set(G, H)]}


def s4_tasks(G):
    """One coset task per kind of subgroup, a composition task, the sign and the nuisance."""
    subs = G.all_subgroups()
    pick = {}
    for H in subs:
        key = (len(H), G.is_normal(H), len(G.closure(generating_set(G, H)[:1])) == len(H))  # order, normal, cyclic
        pick.setdefault(key, H)
    tasks = [GroupTask(f"coset_o{len(H)}{'n' if G.is_normal(H) else ''}{'c' if c else ''}", "coset", H)
             for (o, nrm, c), H in sorted(pick.items()) if 1 <= o < G.order]
    K = pick[(4, False, True)]
    tasks.append(GroupTask("composition", "composition", K, a=G.index[(1, 0, 2, 3)]))
    tasks.append(GroupTask("sign", "sign"))
    tasks.append(GroupTask("nuisance", "nuisance"))
    return tasks


def labels(task, G, g, theta):
    if task.kind == "nuisance":
        return theta, "circular", frozenset(range(G.order))
    lab = task.labels_on_G(G)
    return lab[g], "class", G.partition_stabilizer(lab)


# --------------------------------------------------------------------------------- T1 + T7
def T1(seeds=(0, 1, 2), ns=(500, 3000), noises=(0.3, 0.8), soft=True):
    G = get_group("S4")
    subs = G.all_subgroups()
    tasks = s4_tasks(G)
    rows = []
    for noise in noises:
        for n in ns:
            for seed in seeds:
                inp = GroupInputs(G, noise=noise, seed=seed)
                X, g, th = inp.sample(n, seed=seed)
                Xv, gv, thv = inp.sample(1500, seed=seed + 50)
                Z, Zv = inp.right_orbit(X), inp.right_orbit(Xv)
                for t in tasks:
                    y, kind, true = labels(t, G, g, th)
                    yv, _, _ = labels(t, G, gv, thv)
                    sel = select_subgroup(G, Z, y, Zv, yv, kind, subs, task=t.name)
                    row = {"noise": noise, "n": n, "seed": seed, "task": t.name, "true_order": len(true),
                           "selected_order": sel.order, "correct": sel.subgroup == true,
                           "score": sel.best_score, "selected": describe(G, sel.subgroup)}
                    if soft and kind == "class" and n == max(ns) and noise == min(noises):
                        feats = np.stack([features_at_identity(quotient_view(G, Z, H)) for H in subs], 1)
                        r = train_soft_selection(feats, y, [np.log(len(H)) / np.log(G.order) for H in subs],
                                                 int(y.max() + 1), seed=seed)
                        row["soft_correct"] = subs[r["choice"]] == true
                        row["soft_agrees"] = subs[r["choice"]] == sel.subgroup
                        row["soft_pi_max"] = float(r["pi"].max())
                    rows.append(row)
                print(f"T1 noise {noise} n {n} seed {seed}: "
                      f"{sum(r['correct'] for r in rows if r['noise'] == noise and r['n'] == n and r['seed'] == seed)}/{len(tasks)} correct",
                      flush=True)
    return {"tasks": [{"name": t.name, **(describe(G, labels(t, G, np.zeros(1, int), np.zeros(1))[2]))} for t in tasks],
            "rows": rows}


# --------------------------------------------------------------------------------- T2
def T2(seed=0):
    out = {}
    for name in ("S3", "D4"):
        G = symmetric(3) if name == "S3" else dihedral(4)
        if name == "S3":
            H1, H2 = G.closure([G.index[(1, 0, 2)]]), G.closure([G.index[(2, 1, 0)]])
        else:
            o2 = G.reps["o2"]
            stab = lambda v: frozenset(x for x in range(8) if np.allclose(o2[x] @ v, v))
            H1, H2 = stab(np.array([1.0, 0])), stab(np.array([0, 1.0]))
        tasks = [GroupTask("view1", "coset", H1), GroupTask("view2", "coset", H2)]
        inp = GroupInputs(G, noise=0.3, seed=seed)
        X, g, th = inp.sample(2000, seed=seed)
        Xv, gv, thv = inp.sample(1000, seed=seed + 50)
        Z, Zv = inp.right_orbit(X), inp.right_orbit(Xv)
        sels = [select_subgroup(G, Z, t.labels_on_G(G)[g], Zv, t.labels_on_G(G)[gv], "class", G.all_subgroups())
                for t in tasks]
        Zg = inp.grid(4)
        P = [readout_projector(on_G(quotient_view(G, Zg, s.subgroup))) for s in sels]
        Pt = [hm.quotient_projector(G, t.subgroup) for t in tasks]
        out[name] = {"selected_correct": [s.subgroup == t.subgroup for s, t in zip(sels, tasks)],
                     "ranks": [int(round(np.trace(p))) for p in P], "expected_ranks": [G.order // len(t.subgroup) for t in tasks],
                     "angles_deg": np.degrees(hm.principal_angles(hm.range_basis(P[0]), hm.range_basis(P[1]))).round(4).tolist(),
                     "angles_true_deg": np.degrees(hm.principal_angles(hm.range_basis(Pt[0]), hm.range_basis(Pt[1]))).round(4).tolist(),
                     "spectrum": np.sort(np.linalg.eigvalsh(P[0] + P[1]))[::-1].round(6).tolist(),
                     "spectrum_true": np.sort(np.linalg.eigvalsh(Pt[0] + Pt[1]))[::-1].round(6).tolist(),
                     "max_projector_error": float(max(np.abs(p - q).max() for p, q in zip(P, Pt)))}
        print("T2", name, out[name]["angles_deg"], out[name]["spectrum"], flush=True)
    return out


# --------------------------------------------------------------------------------- T3
def T3(seeds=(0, 1, 2)):
    from sklearn.linear_model import LogisticRegression
    from sklearn.preprocessing import StandardScaler
    G = dihedral(4)
    o2 = G.reps["o2"]
    stab = lambda v: frozenset(x for x in range(8) if np.allclose(o2[x] @ v, v))
    tasks = [GroupTask("u", "coset", stab(np.array([1.0, 0]))), GroupTask("v", "coset", stab(np.array([0, 1.0])))]
    h_of_g = (np.linalg.det(o2) < 0).astype(int)
    variants = {"views": None, "interaction": None, "linear": "linear", "tanh": "tanh", "relu": "relu", "gelu": "gelu",
                "square": "square"}
    out = {k: [] for k in variants}
    energy = {}
    for seed in seeds:
        inp = GroupInputs(G, rep="o2", noise=0.3, nuisance=0.0, seed=seed)  # the note's literal setup: x = vec(g)
        X, g, _ = inp.sample(4000, seed=seed)
        Xv, gv, _ = inp.sample(2000, seed=seed + 50)
        Z, Zv = inp.right_orbit(X), inp.right_orbit(Xv)
        sels = [select_subgroup(G, Z, t.labels_on_G(G)[g], Zv, t.labels_on_G(G)[gv], "class", G.all_subgroups())
                for t in tasks]
        Hs = [s.subgroup for s in sels]
        Zg = inp.grid(1)
        for k, act in variants.items():
            spec = LayerSpec(Hs, interactions=(k == "interaction"), activation=act, width=64, seed=seed)
            Z1, info = build_layer(G, Z, spec)
            Z1v, _ = build_layer(G, Zv, spec)
            if k == "interaction":  # probe the interaction block alone
                d0 = sum(info["dims"][:2])
                Z1, Z1v = Z1[:, :, d0:], Z1v[:, :, d0:]
            A, B = features_at_identity(Z1), features_at_identity(Z1v)
            keep = drop_constant_columns(A)
            A, B = A[:, keep], B[:, keep]
            sc = StandardScaler().fit(A)
            acc = LogisticRegression(max_iter=3000).fit(sc.transform(A), h_of_g[g]).score(sc.transform(B), h_of_g[gv])
            out[k].append(float(acc))
            if seed == seeds[0]:
                Zg1, info_g = build_layer(G, Zg, spec)
                if k == "interaction":
                    Zg1 = Zg1[:, :, sum(info_g["dims"][:2]):]
                B_ = hm.function_space_basis(on_G(Zg1), include_constants=True, tol=1e-8)
                hc = (2 * h_of_g - 1.0)
                energy[k] = float(np.sum((B_.T @ hc) ** 2) / np.sum(hc ** 2))
        if seed == seeds[0]:
            sel_ok = [s.subgroup == t.subgroup for s, t in zip(sels, tasks)]
    res = {k: {"acc_mean": float(np.mean(v)), "acc_all": v, "energy_on_G": energy[k]} for k, v in out.items()}
    res["selected_correct"] = sel_ok
    print("T3", {k: (round(v["acc_mean"], 3), round(v["energy_on_G"], 3)) for k, v in res.items() if k != "selected_correct"}, flush=True)
    return res


# --------------------------------------------------------------------------------- T4
def T4(seed=0, noise=0.1):
    from sklearn.neural_network import MLPClassifier
    from sklearn.preprocessing import StandardScaler
    G = get_group("S4")
    subs = G.all_subgroups()
    rng = np.random.default_rng(seed)
    out = []
    for Hname, H in {"<(01)>": G.closure([G.index[(1, 0, 2, 3)]]), "<(0123)>": G.closure([G.index[(1, 2, 3, 0)]]),
                     "S3": G.closure([G.index[(1, 0, 2, 3)], G.index[(1, 2, 0, 3)]])}.items():
        inp = GroupInputs(G, noise=noise, seed=seed)
        X, g, th = inp.sample(6000, seed=seed)
        Xv, gv, _ = inp.sample(3000, seed=seed + 50)
        Z, Zv = inp.right_orbit(X), inp.right_orbit(Xv)
        lab = G.right_coset_labels(H)
        sel = select_subgroup(G, Z, lab[g], Zv, lab[gv], "class", subs)
        F, Fv = features_at_identity(quotient_view(G, Z, sel.subgroup)), features_at_identity(quotient_view(G, Zv, sel.subgroup))
        keep = drop_constant_columns(F)
        F, Fv = F[:, keep], Fv[:, keep]
        sc = StandardScaler().fit(F)
        seen = set()
        for _ in range(400):
            K = subs[rng.integers(1, len(subs) - 1)]
            a = int(rng.integers(0, G.order))
            b = round(composition_bound(G, sel.subgroup, a, K), 4)
            if (Hname, b) in seen:
                continue
            seen.add((Hname, b))
            tgt = composition_targets(G, a, K)
            clf = MLPClassifier((128, 128), max_iter=500, random_state=seed, early_stopping=True)
            acc = clf.fit(sc.transform(F), tgt[g]).score(sc.transform(Fv), tgt[gv])
            out.append({"H": Hname, "selected_correct": sel.subgroup == H, "K_order": len(K), "bound": b, "acc": float(acc)})
            print("T4", out[-1], flush=True)
    return out


# --------------------------------------------------------------------------------- T5
def T5(seed=0):
    """Three layers on S4.  Layer-1 heads: cosets of <(01)> and <(012)>; layer-2 head: the sign."""
    G = get_group("S4")
    subs = G.all_subgroups()
    comps = hm.isotypic_decomposition(G)
    inp = GroupInputs(G, noise=0.3, seed=seed)
    X, g, th = inp.sample(1500, seed=seed)
    Xv, gv, _ = inp.sample(800, seed=seed + 50)
    Z, Zv, Zg = inp.right_orbit(X), inp.right_orbit(Xv), inp.grid(6)
    schedule = [[GroupTask("K2", "coset", G.closure([G.index[(1, 0, 2, 3)]])),
                 GroupTask("K3", "coset", G.closure([G.index[(1, 2, 0, 3)]]))],
                [GroupTask("sign", "sign")]]
    layers = []

    def snapshot(depth, Zg_, sel_subgroups):
        right = defects(G, Zg_, "right")
        left = defects(G, Zg_, "left")
        sym = frozenset(int(a) for a in np.where(right < 1e-8)[0])
        snap = {"depth": depth, "right_symmetries": sorted(sym), "n_right_symmetries": len(sym),
                "left_defect_max": float(left.max()), "readout_rank": readout_rank(on_G(Zg_)),
                "isotypic": isotypic_dims(on_G(Zg_), comps)}
        if sel_subgroups is not None:
            pred = predicted_right_symmetries(G, sel_subgroups)
            snap.update(predicted=sorted(pred), prediction_holds=(pred == sym),
                        common_normalizer=sorted(common_normalizer(G, sel_subgroups)))
        return snap

    layers.append(snapshot(0, Zg, None))
    for depth, tasks in enumerate(schedule, start=1):
        sels = [select_subgroup(G, Z, t.labels_on_G(G)[g], Zv, t.labels_on_G(G)[gv], "class", subs) for t in tasks]
        Hs = [s.subgroup for s in sels]
        spec = LayerSpec(Hs, interactions=len(Hs) > 1)
        Z, _ = build_layer(G, Z, spec)
        Zv, _ = build_layer(G, Zv, spec)
        Zg, _ = build_layer(G, Zg, spec)
        snap = snapshot(depth, Zg, Hs)
        snap["selected"] = {t.name: describe(G, s.subgroup) for t, s in zip(tasks, sels)}
        snap["selected_correct"] = {t.name: s.subgroup == G.partition_stabilizer(t.labels_on_G(G)) for t, s in zip(tasks, sels)}
        layers.append(snap)
        print("T5 depth", depth, snap["n_right_symmetries"], snap["prediction_holds"], snap["left_defect_max"], flush=True)
    return layers


# --------------------------------------------------------------------------------- T6
def T6(seeds=(0, 1, 2, 3, 4), ns=(16, 32, 64, 128, 256, 512, 1024), noise=0.4):
    G = get_group("S4")
    subs = G.all_subgroups()
    named = {"<(01)>": [(1, 0, 2, 3)], "<(012)>": [(1, 2, 0, 3)], "<(0123)>": [(1, 2, 3, 0)], "S3": [(1, 0, 2, 3), (1, 2, 0, 3)]}
    res = {}
    for name, gens in named.items():
        K = G.closure([G.index[p] for p in gens])
        lab = G.right_coset_labels(K)
        curves = {"selected_view": [], "true_view": [], "raw": [], "selection_correct": []}
        for n in ns:
            vals = {k: [] for k in curves}
            for seed in seeds:
                inp = GroupInputs(G, noise=noise, seed=seed)
                X, g, _ = inp.sample(n, seed=seed)
                Xt, gt, _ = inp.sample(4000, seed=seed + 500)
                Z, Zt = inp.right_orbit(X), inp.right_orbit(Xt)
                half = n // 2
                if len(np.unique(lab[g[:half]])) > 1 and len(np.unique(lab[g[half:]])) > 1:
                    H = select_subgroup(G, Z[:half], lab[g[:half]], Z[half:], lab[g[half:]], "class", subs).subgroup
                else:
                    H = frozenset([G.identity])
                vals["selection_correct"].append(float(H == K))
                vals.setdefault("selected_order", []).append(len(H))
                for key, Hq in (("selected_view", H), ("true_view", K), ("raw", frozenset([G.identity]))):
                    F, Ft = features_at_identity(quotient_view(G, Z, Hq)), features_at_identity(quotient_view(G, Zt, Hq))
                    vals[key].append(_fit_score(F, lab[g], Ft, lab[gt], "class") if len(np.unique(lab[g])) > 1 else 1 / len(np.unique(lab)))
            for k in ("selected_view", "true_view", "raw", "selection_correct"):
                curves[k].append(float(np.mean(vals[k])))
            curves.setdefault("selected_order_mean", []).append(float(np.mean(vals["selected_order"])))
        res[name] = {"n": list(ns), **curves}
        print("T6", name, {k: [round(x, 2) for x in v] for k, v in curves.items()}, flush=True)
    return res


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--only", nargs="+", default=["T1", "T2", "T3", "T4", "T5", "T6"])
    args = ap.parse_args()
    setup(threads=2)
    out = {}
    for name in args.only:
        out[name] = globals()[name]()
        save(f"theory_{name}", out[name])


if __name__ == "__main__":
    main()
