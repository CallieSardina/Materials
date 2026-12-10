#!/usr/bin/env python3
"""
Stage 4: inverse design in the quotient space.

Subcommands
  directions  4.1  property directions in a trained quotient space (from stage 1):
                   linear vs nonlinear probes, consistency of local directions, and
                   geodesic/Euclidean path ratio (is a straight direction enough?)
  strata      4.2  which symmetry a target property requires: for each crystal, the
                   allowed tensor components under its point group and, when the property
                   is forbidden, the largest point subgroups that allow it
  generate    4.3  decoding in quotient coordinates: random symmetric crystals for a
                   composition and chosen space groups (Wyckoff sites, via pyxtal), scored
                   by the stage-1 model and optionally steered along a property direction;
                   optional ML relaxation of the top candidates against an ML-consistent hull
  benchmark   4.4  blind recall test across chemical systems: hide each system's known
                   ternaries, propose candidates (substitution, Wyckoff sampling, model-guided
                   Wyckoff sampling, optional external CIFs such as CrystaLLM samples), relax,
                   and count how many known ternaries are recovered

Examples
  python stage4_inverse_design.py directions --stage1 stage1 --model quotientnet   # held-out crystals by default
  python stage4_inverse_design.py strata --cif-dir relaxed_cifs --property piezoelectric
  python stage4_inverse_design.py generate --stage1 stage1 --composition Ag4Sn3Se8 \
      --spacegroups 212,213,198,215,217 --n-per-group 40 --top 10 --relax mattersim
  python stage4_inverse_design.py benchmark --stage1 stage1 --systems Ag-Sn-Se,Cu-Sn-Se \
      --methods substitution,wyckoff,guided,guided-raw --relaxer mattersim --out stage4_benchmark

Defaults changed after the first stage-4 run
  directions  fits on held-out crystals only (--fit-on all restores the old behaviour) and adds a
              half-split noise check per region
  generate /  ranking clips predicted E_hull at 0 and adds a feasibility penalty for candidates far
  guided      from the training crystals (--feasibility-weight 0 --no-clip restores the old ranking;
              the benchmark method 'guided-raw' runs the old ranking side by side)
"""
from __future__ import annotations

import argparse
import hashlib
import itertools
import json
import pickle
from pathlib import Path

import numpy as np
import pandas as pd

from qcore import FeatureConfig, atom_invariants, pool
from qtools import e_above_hull, mp_download, norm_sys, pdentry

GROUPS = {"I": ("Ag", "Cu"), "IV": ("Ge", "Sn", "Pb"), "VI": ("S", "Se", "Te")}


# --------------------------------------------------------------------------
# Stage-1 model loading and scoring
# --------------------------------------------------------------------------
class Stage1Scorer:
    """Predicts (formation energy, E_hull) and the embedding for new structures with a
    stage-1 model: 'pooled-ridge' / 'pooled-mlp' (scikit-learn) or 'quotientnet' (PyTorch)."""

    def __init__(self, stage1: Path, model="pooled-ridge"):
        import joblib
        self.model, self.dir = model, Path(stage1)
        self.cfg = FeatureConfig(views=("power",), group="O3")
        if model.startswith("pooled"):
            self.reg = [joblib.load(self.dir / f"{model}_{t}.joblib") for t in ("formation_energy_per_atom", "energy_above_hull")]
            self.scaler = joblib.load(self.dir / "pooled_embedding_scaler.joblib")
        else:
            import torch
            from stage1_train import build_quotientnet
            ck = torch.load(self.dir / "quotientnet.pt", map_location="cpu", weights_only=False)
            c = ck["cfg"]
            self.net = build_quotientnet(c["d_in"], c["n_targets"], c["width"], c["n_mp"], c["n_rbf"], c["mp_cutoff"])
            self.net.load_state_dict(ck["state_dict"]); self.net.eval()
            self.ck, self.torch = ck, torch

    def __call__(self, structures):
        if self.model.startswith("pooled"):
            M = np.array([pool(atom_invariants(s, self.cfg)["X"], s) for s in structures])
            P = np.stack([r.predict(M) for r in self.reg], 1)
            return P, self.scaler.transform(M)
        from stage1_train import _featurize_one, collate
        feats = [_featurize_one(s, self.cfg, self.ck["cfg"]["mp_cutoff"], False) for s in structures]
        with self.torch.no_grad():
            p, g = self.net(collate(feats, range(len(feats)), self.ck["xmu"], self.ck["xsd"], "cpu"))
        return p.numpy() * self.ck["ysd"] + self.ck["ymu"], g.numpy()


def load_embeddings(stage1: Path, model: str):
    d = np.load(Path(stage1) / "embeddings.npz", allow_pickle=True)
    return d[f"emb_{model}"], d["Y"], d["formulas"], d["ids"], d["split"]


class Feasibility:
    """How far a candidate's embedding lies from the crystals the model was trained on.

    d(x)   = mean distance from x to its k nearest reference (training) embeddings
    d_ref  = the q-th percentile of the same quantity for the training crystals themselves
             (each one measured against the others)
    ratio  = d(x) / d_ref: about 1 or below means 'looks like training data'; 2 means twice as
             far out as nearly all training crystals, where the surrogate's predictions are
             not trustworthy (the stage-4 generation failure)."""

    def __init__(self, stage1, model, ref="train", k=5, q=95):
        E, _, _, _, split = load_embeddings(stage1, model)
        self.R = E[split == "train"] if ref == "train" else E
        self.k = min(k, len(self.R) - 1)
        D = np.linalg.norm(self.R[:, None] - self.R[None], axis=-1)
        np.fill_diagonal(D, np.inf)
        self.d_ref = float(np.percentile(np.sort(D, 1)[:, :self.k].mean(1), q))

    def __call__(self, e):
        return float(np.sort(np.linalg.norm(self.R - e, axis=1))[:self.k].mean() / self.d_ref)


# --------------------------------------------------------------------------
# 4.1 directions
# --------------------------------------------------------------------------
def _unit(v):
    return v / (np.linalg.norm(v) + 1e-30)


def _ridge_dir(X, y):
    from sklearn.linear_model import RidgeCV
    return _unit(RidgeCV(alphas=np.logspace(-3, 4, 22)).fit(X, y).coef_)


def cmd_directions(a):
    from scipy.sparse.csgraph import shortest_path
    from sklearn.cluster import KMeans
    from sklearn.kernel_ridge import KernelRidge
    from sklearn.linear_model import RidgeCV
    from sklearn.model_selection import GroupKFold, cross_val_predict
    from sklearn.neighbors import KNeighborsRegressor, kneighbors_graph
    E, Y, formulas, ids, split = load_embeddings(a.stage1, a.model)
    t = 0 if a.target == "formation_energy_per_atom" else 1
    # Held-out by default: a trained encoder (quotientnet) has already been shaped to make the
    # target easy to read off its training crystals, so directions fitted there look cleaner than
    # they are. Use only crystals the model never trained on (validation + test).
    use = (split != "train") if a.fit_on == "heldout" else np.ones(len(E), bool)
    ok = use & ~np.isnan(Y[:, t])
    E, y, groups, ids_used = E[ok], Y[ok, t], formulas[ok], ids[ok]
    n = len(E)
    print(f"fitting directions on {n} crystals ({a.fit_on}; {len(set(groups))} compositions)")
    if n < 60:
        print("warning: fewer than 60 crystals; region-level results will be noisy")
    cv = GroupKFold(n_splits=min(5, len(set(groups))))
    r2 = lambda p: float(1 - ((p - y) ** 2).sum() / ((y - y.mean()) ** 2).sum())
    sub = E[:min(n, 300)]
    med = np.median(np.linalg.norm(sub[:, None] - sub[None], axis=-1))
    probes = {"linear (ridge)": RidgeCV(alphas=np.logspace(-3, 4, 22)),
              "kNN (k=5)": KNeighborsRegressor(5, weights="distance"),
              "RBF kernel ridge": KernelRidge(kernel="rbf", gamma=1.0 / (med ** 2 + 1e-12), alpha=1e-2)}
    res = {k: r2(cross_val_predict(m, E, y, cv=cv, groups=groups)) for k, m in probes.items()}
    w_unit = _ridge_dir(E, y)

    # Local directions per region, each with a noise check: fit the region twice on random
    # halves (each half has half the data, so this check is conservative). If half-vs-half agreement is much higher than local-vs-global agreement, the
    # region has its own stable direction; if both are low, the region is just too small/noisy.
    k = a.regions or max(2, min(8, n // 30))
    lab = KMeans(k, n_init=10, random_state=0).fit_predict(E)
    rng = np.random.default_rng(a.seed)
    regions = []
    for c in range(k):
        m = np.flatnonzero(lab == c)
        if len(m) < a.min_region or np.std(y[m]) == 0:
            regions.append({"region": c, "n": int(len(m)), "skipped": "too small or constant target"}); continue
        wc = _ridge_dir(E[m], y[m])
        halves = []
        for _ in range(a.half_repeats):
            p = rng.permutation(m); h1, h2 = p[:len(p) // 2], p[len(p) // 2:]
            if np.std(y[h1]) > 0 and np.std(y[h2]) > 0:
                halves.append(float(_ridge_dir(E[h1], y[h1]) @ _ridge_dir(E[h2], y[h2])))
        lo, hi = (np.percentile(halves, [5, 95]) if halves else (np.nan, np.nan))
        # compare with a global direction fitted WITHOUT this region, so the two share no data
        # (otherwise the region's own points pull the global fit toward it)
        rest = np.setdiff1d(np.arange(n), m)
        cos_g = float(wc @ _ridge_dir(E[rest], y[rest]))
        regions.append({"region": c, "n": int(len(m)), "local_vs_global_cosine": cos_g,
                        "half_vs_half_cosine_mean": float(np.mean(halves)) if halves else None,
                        "half_vs_half_cosine_5_95": [float(lo), float(hi)],
                        "own_direction": bool(halves and lo > cos_g)})
    fitted = [r for r in regions if "skipped" not in r]

    G = kneighbors_graph(E, n_neighbors=min(8, n - 1), mode="distance")
    G = G.maximum(G.T)
    pairs = rng.integers(0, n, (min(500, n * 3), 2))
    D = shortest_path(G, directed=False, indices=np.unique(pairs[:, 0]))
    row = {v: i for i, v in enumerate(np.unique(pairs[:, 0]))}
    ratios = [D[row[i], j] / np.linalg.norm(E[i] - E[j]) for i, j in pairs if i != j and np.isfinite(D[row[i], j])]
    out = {"target": a.target, "model": a.model, "fit_on": a.fit_on, "n_crystals": int(n),
           "cv_R2": res,
           "nonlinear_minus_linear_R2": max(res["kNN (k=5)"], res["RBF kernel ridge"]) - res["linear (ridge)"],
           "regions": regions,
           "mean_local_cosine": float(np.mean([r["local_vs_global_cosine"] for r in fitted])) if fitted else None,
           "regions_with_own_direction": f"{sum(r['own_direction'] for r in fitted)} of {len(fitted)}",
           "geodesic_over_euclidean_median": float(np.median(ratios)) if ratios else None,
           "reading": ("cv_R2 is leakage-free when fit_on='heldout'. A small nonlinear-minus-linear gap, local "
                       "cosines near 1 and a path ratio near 1 mean one straight direction suffices. A region "
                       "has its own direction when its half-vs-half cosine (5th percentile) exceeds its "
                       "local-vs-global cosine; many such regions mean steering must follow a curved path.")}
    Path(a.out).mkdir(parents=True, exist_ok=True)
    np.savez(Path(a.out) / f"direction_{a.model}_{a.target}.npz", global_unit=w_unit, labels=lab,
             ids=ids_used, fit_on=a.fit_on)
    (Path(a.out) / f"directions_{a.model}_{a.target}.json").write_text(json.dumps(out, indent=2))
    print(json.dumps(out, indent=2))


# --------------------------------------------------------------------------
# 4.2 strata
# --------------------------------------------------------------------------
def closure(gens):
    elems = {tuple(np.eye(3, dtype=int).ravel())}
    frontier = [np.eye(3, dtype=int)]
    gens = [np.asarray(g, int) for g in gens]
    while frontier:
        new = []
        for x in frontier:
            for g in gens:
                y = g @ x
                key = tuple(y.ravel())
                if key not in elems:
                    elems.add(key); new.append(y)
        frontier = new
    return frozenset(elems)


def point_subgroups(rotations):
    """All subgroups (generated by at most two elements; enough for crystallographic point groups)."""
    rots = {tuple(r.ravel()): r for r in rotations}
    R = list(rots.values())
    subs = {closure([])}
    for r in R:
        subs.add(closure([r]))
    for r1, r2 in itertools.combinations(R, 2):
        subs.add(closure([r1, r2]))
    return [np.array([np.array(k).reshape(3, 3) for k in s]) for s in subs]


def cmd_strata(a):
    import spglib
    from pymatgen.core import Structure
    from pymatgen.symmetry.analyzer import SpacegroupAnalyzer
    from quotient_encoder import allowed_tensor_components
    prop = {"polar": "polar vector", "piezoelectric": "piezoelectric", "rank2": "symmetric rank-2"}[a.property]
    rows = []
    for f in sorted(Path(a.cif_dir).expanduser().glob("*.cif")):
        s = Structure.from_file(f)
        sga = SpacegroupAnalyzer(s, symprec=0.1)
        ref = sga.get_refined_structure()
        ds = SpacegroupAnalyzer(ref, symprec=1e-3).get_symmetry_dataset()
        L = ref.lattice.matrix
        frac_rots = np.unique(np.asarray(ds.rotations), axis=0)
        to_cart = lambda Rs: np.array([L.T @ R @ np.linalg.inv(L.T) for R in Rs])
        dims = allowed_tensor_components(to_cart(frac_rots))
        row = {"structure": f.stem, "formula": s.composition.reduced_formula,
               "spacegroup": sga.get_space_group_symbol(), "point_group": sga.get_point_group_symbol(),
               "allowed_components": dims[prop]}
        if dims[prop] == 0:
            best = {}
            for H in point_subgroups(frac_rots):
                d = allowed_tensor_components(to_cart(H))[prop]
                if d > 0:
                    sym = spglib.get_pointgroup(H.astype("intc"))[0].strip()
                    if sym not in best or best[sym][1] < d:
                        best[sym] = (len(H), d)
            top = sorted(best.items(), key=lambda kv: -kv[1][0])
            max_order = top[0][1][0] if top else 0
            row["largest_subgroups_allowing"] = ", ".join(f"{k} (order {o}, {d} comps)" for k, (o, d) in top if o == max_order)
            row["symmetry_to_break"] = f"order {len(frac_rots)} -> {max_order}" if top else "none"
        rows.append(row)
    df = pd.DataFrame(rows)
    Path(a.out).mkdir(parents=True, exist_ok=True)
    df.to_csv(Path(a.out) / f"strata_{a.property}.csv", index=False)
    pd.set_option("display.width", 220); pd.set_option("display.max_colwidth", 70)
    print(df.to_string(index=False))


# --------------------------------------------------------------------------
# 4.3 generate (Wyckoff decoding)
# --------------------------------------------------------------------------
def wyckoff_samples(composition, spacegroups, n_per_group, z_values=(1, 2, 4), seed=0, max_tries=6):
    from pymatgen.core import Composition
    from pyxtal import pyxtal
    comp = Composition(composition).reduced_composition
    species = [el.symbol for el in comp.elements]
    base = [int(comp[e]) for e in species]
    rng = np.random.default_rng(seed)
    out = []
    for sg in spacegroups:
        made = 0
        for _ in range(n_per_group * max_tries):
            if made >= n_per_group:
                break
            z = int(rng.choice(z_values))
            c = pyxtal()
            try:
                c.from_random(3, int(sg), species, [b * z for b in base])
            except Exception:
                continue
            if c.valid:
                s = c.to_pymatgen()
                out.append({"structure": s, "spacegroup": int(sg), "Z": z, "source": f"wyckoff:{sg}"})
                made += 1
    return out


def dedupe(cands):
    from pymatgen.analysis.structure_matcher import StructureMatcher
    sm = StructureMatcher(ltol=0.2, stol=0.3, angle_tol=5)
    kept = []
    for c in cands:
        if not any(c["structure"].composition.reduced_formula == k["structure"].composition.reduced_formula
                   and sm.fit(c["structure"], k["structure"]) for k in kept):
            kept.append(c)
    return kept


def score(cands, scorer, direction=None, steer_weight=0.0, feas=None, feas_weight=0.0, clip=True):
    """Rank candidates (lower score = better).

    score = E_hull_pred (clipped at 0) - steer_weight * projection
            + feas_weight * max(0, off_manifold_ratio - 1)

    Clipping: energy above hull cannot be negative, so a prediction below zero is an
    extrapolation artefact; clipping stops the search from rewarding it.
    Feasibility: candidates farther from the training crystals than nearly all training crystals
    are from each other pay a penalty that grows with the distance (see Feasibility)."""
    P, E = scorer([c["structure"] for c in cands])
    for c, p, e in zip(cands, P, E):
        c["pred_formation_energy"], c["pred_e_hull"] = float(p[0]), float(p[1])
        c["impossible_prediction"] = bool(p[1] < -0.02)
        c["projection"] = float(e @ direction) if direction is not None else 0.0
        c["off_manifold_ratio"] = feas(e) if feas is not None else np.nan
        pen = feas_weight * max(0.0, c["off_manifold_ratio"] - 1.0) if feas is not None else 0.0
        c["score"] = (max(c["pred_e_hull"], 0.0) if clip else c["pred_e_hull"]) - steer_weight * c["projection"] + pen
    return sorted(cands, key=lambda c: (c["score"], c["pred_formation_energy"]))


class RelaxCache:
    def __init__(self, path, relaxer, device):
        self.path, self.relaxer, self.device = Path(path), relaxer, device
        self.data = pickle.load(open(self.path, "rb")) if self.path.exists() else {}
        self.calc = None

    def __call__(self, s):
        key = hashlib.md5((self.relaxer + s.to(fmt="poscar")).encode()).hexdigest()
        if key not in self.data:
            if self.calc is None:
                from qtools import load_calculator
                self.calc = load_calculator(self.relaxer, self.device)
            from qtools import relax
            self.data[key] = relax(s, self.calc)[:2]
            pickle.dump(self.data, open(self.path, "wb"))
        return self.data[key]


def references(chemsys, relaxer_fn, out, max_ehull=0.2):
    """ML-consistent references: MP elements and binaries of the system, relaxed with the same model."""
    els = chemsys.split("-")
    systems = ["-".join(sorted(c)) for k in (1, 2) for c in itertools.combinations(els, k)]
    recs = mp_download(systems, Path(out) / "mp_cache.pkl", max_ehull=max_ehull)
    refs = []
    for r in recs:
        s, e = relaxer_fn(r["structure"])
        refs.append(pdentry(s, e, r["material_id"]))
    return refs


def cmd_generate(a):
    scorer = Stage1Scorer(a.stage1, a.model)
    sgs = [int(x) for x in a.spacegroups.split(",")]
    cands = dedupe(wyckoff_samples(a.composition, sgs, a.n_per_group, seed=a.seed))
    print(f"{len(cands)} unique symmetric candidates for {a.composition}")
    direction = np.load(a.direction)["global_unit"] if a.direction else None
    feas = Feasibility(a.stage1, a.model, a.feasibility_ref) if a.feasibility_weight > 0 else None
    if feas is None:
        print("warning: feasibility penalty is off; the surrogate will favour crystals unlike its training data")
    ranked = score(cands, scorer, direction, a.steer_weight, feas, a.feasibility_weight, clip=not a.no_clip)[:a.top]
    out = Path(a.out); (out / "cifs").mkdir(parents=True, exist_ok=True)
    if a.relax != "none":
        relax_fn = RelaxCache(out / "relax_cache.pkl", a.relax, a.device)
        refs = references("-".join(sorted({el.symbol for el in ranked[0]["structure"].composition.elements})), relax_fn, out)
        entries = []
        for c in ranked:
            c["relaxed"], c["e_ml"] = relax_fn(c["structure"])
            entries.append(pdentry(c["relaxed"], c["e_ml"], id(c)))
        eh = e_above_hull(refs + entries, entries)
        for c, e in zip(ranked, eh):
            c["ml_e_above_hull_vs_binaries"] = float(e)
    rows = []
    for i, c in enumerate(ranked):
        name = f"{a.composition}_{i:02d}_sg{c['spacegroup']}"
        (c.get("relaxed") or c["structure"]).to(filename=str(out / "cifs" / f"{name}.cif"))
        rows.append({"name": name, **{k: v for k, v in c.items() if k not in ("structure", "relaxed")}})
    pd.DataFrame(rows).to_csv(out / "generated.csv", index=False)
    print(pd.DataFrame(rows).drop(columns=["source"]).to_string(index=False, float_format=lambda v: f"{v:.3f}"))


# --------------------------------------------------------------------------
# 4.4 benchmark
# --------------------------------------------------------------------------
def element_map(src_els, tgt_els):
    gof = lambda e: next(g for g, m in GROUPS.items() if e in m)
    try:
        src = {gof(e): e for e in src_els}; tgt = {gof(e): e for e in tgt_els}
    except StopIteration:
        return None
    if set(src) != set(tgt) or len(src) != len(src_els):
        return None
    return {src[g]: tgt[g] for g in src}


def cmd_benchmark(a):
    from pymatgen.analysis.structure_matcher import StructureMatcher
    sm = StructureMatcher(ltol=0.2, stol=0.3, angle_tol=5)
    out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
    systems = [norm_sys(x) for x in a.systems.split(",")]
    source_systems = sorted(set(systems) | {norm_sys(x) for x in (a.source_systems.split(",") if a.source_systems else [])})
    recs = mp_download(source_systems, out / "mp_cache.pkl", max_ehull=a.max_ehull)
    ternary = [r for r in recs if r["nelements"] == 3]
    methods = a.methods.split(",")
    guided_any = any(m in ("guided", "guided-raw") for m in methods)
    scorer = Stage1Scorer(a.stage1, a.model) if guided_any or a.relaxer == "surrogate" else None
    feas = Feasibility(a.stage1, a.model, a.feasibility_ref) if "guided" in methods and a.feasibility_weight > 0 else None
    if a.relaxer == "surrogate":
        energy_fn = lambda s: (s, float(scorer([s])[0][0, 0]))   # predicted formation energy, no relaxation
    else:
        energy_fn = RelaxCache(out / "relax_cache.pkl", a.relaxer, a.device)
    rows, cost = [], []
    for T in systems:
        tgt_els = T.split("-")
        known = [r for r in ternary if r["chemsys"] == T and (a.known == "all" or r["theoretical"] is False
                                                                or (a.known == "stable" and (r["energy_above_hull"] or 0) <= 1e-3))]
        if not known:
            print(f"{T}: no known ternaries of type '{a.known}', skipped"); continue
        sources = [r for r in ternary if r["chemsys"] != T]
        cand = {m: [] for m in methods}
        for r in sources:
            mp_ = element_map(r["chemsys"].split("-"), tgt_els)
            if mp_ is None:
                continue
            s = r["structure"].copy(); s.replace_species(mp_)
            if "substitution" in cand:
                cand["substitution"].append({"structure": s, "source": f"subst:{r['material_id']}"})
        comps = sorted({c["structure"].composition.reduced_formula for c in cand.get("substitution", [])} or
                       {r["formula"] for r in sources})
        sgs = sorted({r["spacegroup"] for r in sources if r.get("spacegroup")} or {1, 2, 9, 12, 14})
        if "wyckoff" in cand or guided_any:
            pool_ = []
            for comp in comps:
                try:
                    pool_ += wyckoff_samples(comp, sgs, a.n_per_group, seed=a.seed)
                except Exception:
                    pass
            if "wyckoff" in cand:
                rng = np.random.default_rng(a.seed)
                cand["wyckoff"] = [pool_[i] for i in rng.permutation(len(pool_))[:a.budget]]
            if "guided" in cand:      # with clipping + feasibility penalty (default)
                cand["guided"] = score([dict(c) for c in pool_], scorer, feas=feas,
                                       feas_weight=a.feasibility_weight, clip=not a.no_clip)[:a.budget]
            if "guided-raw" in cand:  # the original ranking, kept for comparison
                cand["guided-raw"] = score([dict(c) for c in pool_], scorer, clip=False)[:a.budget]
        if a.external_dir:
            from pymatgen.core import Structure
            cand["external"] = [{"structure": Structure.from_file(f), "source": f"external:{f.name}"}
                                for f in sorted(Path(a.external_dir).glob(f"{T}*.cif"))]
        if "substitution" in cand:
            cand["substitution"] = cand["substitution"][:a.budget]
        # ML-consistent blind hull: elements + binaries + all candidates (known ternaries hidden)
        if a.relaxer == "surrogate":
            els_sys = ["-".join(sorted(c)) for k in (1, 2) for c in itertools.combinations(tgt_els, k)]
            refs = [pdentry(r["structure"], energy_fn(r["structure"])[1], r["material_id"])
                    for r in mp_download(els_sys, out / "mp_cache.pkl", max_ehull=0.2)]
        else:
            refs = references(T, energy_fn, out)
        known_relaxed = [(r, *energy_fn(r["structure"])) for r in known]
        for method, cs in cand.items():
            entries = []
            for c in cs:
                s_rel, e = energy_fn(c["structure"])
                c["relaxed"], c["e"] = s_rel, e
                entries.append(pdentry(s_rel, e, c["source"]))
            cost.append({"system": T, "method": method, "relaxations": len(cs)})
            eh = e_above_hull(refs + entries, entries) if entries else []
            for c, x in zip(cs, eh):
                c["eh"] = float(x)
            for r, ks, ke in known_relaxed:
                same_comp = [c for c in cs if c["relaxed"].composition.reduced_formula == ks.composition.reduced_formula]
                near = [c for c in same_comp if c["eh"] <= a.tolerance]
                match = [c for c in near if sm.fit(c["relaxed"], ks)]
                rows.append({"system": T, "known": r["material_id"], "formula": r["formula"], "method": method,
                             "candidates": len(cs), "composition_found": bool(near),
                             "structure_recovered": bool(match),
                             "best_e_hull_at_composition": min((c["eh"] for c in same_comp), default=np.nan)})
        print(f"{T}: {len(known)} known ternaries, candidates per method: { {m: len(c) for m, c in cand.items()} }")
    df = pd.DataFrame(rows)
    df.to_csv(out / "recall_details.csv", index=False)
    summ = df.groupby("method").agg(known=("known", "count"), composition_recall=("composition_found", "mean"),
                                    structure_recall=("structure_recovered", "mean"))
    summ["relaxations"] = pd.DataFrame(cost).groupby("method").relaxations.sum()
    summ["structures_recovered_per_100_relaxations"] = 100 * df.groupby("method").structure_recovered.sum() / summ.relaxations
    summ.to_csv(out / "recall_summary.csv")
    print("\nRecall summary"); print(summ.to_string(float_format=lambda v: f"{v:.2f}"))


# --------------------------------------------------------------------------
def _feas_args(p):
    p.add_argument("--feasibility-weight", type=float, default=0.5,
                   help="eV/atom added per unit of off-manifold ratio above 1 (default 0.5; 0 turns it off)")
    p.add_argument("--feasibility-ref", default="train", choices=["train", "all"],
                   help="reference crystals for the off-manifold distance (default: the training split)")
    p.add_argument("--no-clip", action="store_true", help="do not clip predicted E_hull at 0 when ranking")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    d = sub.add_parser("directions"); d.add_argument("--stage1", required=True); d.add_argument("--model", default="pooled-ridge")
    d.add_argument("--target", default="formation_energy_per_atom", choices=["formation_energy_per_atom", "energy_above_hull"])
    d.add_argument("--fit-on", default="heldout", choices=["heldout", "all"],
                   help="heldout (default): only validation+test crystals, so the directions are not shaped by training")
    d.add_argument("--regions", type=int, default=0, help="number of k-means regions (0 = automatic)")
    d.add_argument("--min-region", type=int, default=20, help="smallest region that gets its own direction")
    d.add_argument("--half-repeats", type=int, default=50, help="random half-splits per region for the noise check")
    d.add_argument("--seed", type=int, default=0); d.add_argument("--out", default="stage4")
    s = sub.add_parser("strata"); s.add_argument("--cif-dir", required=True)
    s.add_argument("--property", default="piezoelectric", choices=["piezoelectric", "polar", "rank2"]); s.add_argument("--out", default="stage4")
    g = sub.add_parser("generate"); g.add_argument("--stage1", required=True); g.add_argument("--model", default="pooled-ridge")
    g.add_argument("--composition", required=True); g.add_argument("--spacegroups", required=True)
    g.add_argument("--n-per-group", type=int, default=30); g.add_argument("--top", type=int, default=10)
    g.add_argument("--direction", default=None, help="npz from the directions step")
    g.add_argument("--steer-weight", type=float, default=0.0)
    _feas_args(g)
    g.add_argument("--relax", default="none", choices=["none", "mattersim", "chgnet"]); g.add_argument("--device", default="auto")
    g.add_argument("--seed", type=int, default=0); g.add_argument("--out", default="stage4_generate")
    b = sub.add_parser("benchmark"); b.add_argument("--stage1", required=True); b.add_argument("--model", default="pooled-ridge")
    b.add_argument("--systems", required=True, help="target systems, e.g. Ag-Sn-Se,Cu-Sn-Se")
    b.add_argument("--source-systems", default=None, help="extra systems to draw substitution sources from")
    b.add_argument("--methods", default="substitution,wyckoff,guided",
                   help="any of substitution, wyckoff, guided (clipped + feasibility penalty), guided-raw (original ranking)")
    _feas_args(b)
    b.add_argument("--known", default="experimental", choices=["experimental", "stable", "all"])
    b.add_argument("--relaxer", default="mattersim", choices=["mattersim", "chgnet", "surrogate"])
    b.add_argument("--budget", type=int, default=60, help="candidates relaxed per method and system")
    b.add_argument("--n-per-group", type=int, default=6); b.add_argument("--tolerance", type=float, default=0.05)
    b.add_argument("--max-ehull", type=float, default=1.0); b.add_argument("--external-dir", default=None)
    b.add_argument("--device", default="auto"); b.add_argument("--seed", type=int, default=0); b.add_argument("--out", default="stage4_benchmark")
    a = ap.parse_args()
    {"directions": cmd_directions, "strata": cmd_strata, "generate": cmd_generate, "benchmark": cmd_benchmark}[a.cmd](a)


if __name__ == "__main__":
    main()
