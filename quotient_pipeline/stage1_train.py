#!/usr/bin/env python3
"""
Stage 1: make the quotient encoder learn.

1.1 Data: all Materials Project structures in the chemical systems spanned by the
    12 focus ternaries ((Ag, Cu) + (Ge, Sn, Pb) + (Se, Te)), or any element set
    (--elements). Test compositions are held out entirely (GroupShuffleSplit on the
    reduced formula), or whole chemical systems with --holdout-systems.
1.2 Models (all invariant by construction; O(3) features, since mirror images share energies):
      pooled-ridge  invariant per-atom views, pooled, ridge regression   (fast)
      pooled-mlp    same features, scikit-learn MLP
      quotientnet   end-to-end PyTorch message passing on invariant edges, mean pooling
    Baselines: composition, CHGNet atom features (mean), MatterSim atom features (mean).
1.3 Checks: (a) predictions and embeddings unchanged under the six description changes;
    (b) do embedding distances track property differences (all pairs and polymorph pairs)?

Outputs (in --out): results.json, metrics.csv, predictions.csv, embeddings.npz (used by
stage 4), and model files (sklearn .joblib, quotientnet .pt + config).

Examples
  export MP_API_KEY=...
  python stage1_train.py --out stage1 --models pooled-ridge,pooled-mlp,quotientnet \
      --baselines composition,chgnet,mattersim --device cuda
  python stage1_train.py --out stage1_wide --elements Ag,Cu,Ge,Sn,Pb,S,Se,Te
  # offline: CIF folder + CSV with columns id,formation_energy_per_atom,energy_above_hull
  python stage1_train.py --cif-dir my_cifs --targets-csv my_targets.csv --out stage1_local
"""
from __future__ import annotations

import argparse
import json
import math
import pickle
import time
from pathlib import Path

import numpy as np
import pandas as pd

from qcore import FeatureConfig, atom_invariants, element_channels, orbit_graph, pool
from qtools import chemical_systems, mp_download
from quotient_encoder import DESCRIPTION_CHANGES, describe

TARGETS = ("formation_energy_per_atom", "energy_above_hull")


# --------------------------------------------------------------------------
# Data
# --------------------------------------------------------------------------
def load_data(args):
    if args.cif_dir:
        from pymatgen.core import Structure
        t = pd.read_csv(args.targets_csv).set_index("id")
        recs = []
        for f in sorted(Path(args.cif_dir).glob("*.cif")):
            if f.stem in t.index:
                s = Structure.from_file(f)
                recs.append({"material_id": f.stem, "structure": s, "formula": s.composition.reduced_formula,
                             "chemsys": "-".join(sorted(el.symbol for el in s.composition.elements)),
                             **{k: t.loc[f.stem].get(k, np.nan) for k in TARGETS}})
        return recs
    systems = chemical_systems(elements=args.elements.split(",") if args.elements else None)
    print(f"{len(systems)} chemical systems")
    return mp_download(systems, Path(args.out) / "mp_cache.pkl", max_ehull=args.max_ehull)


def featurize(recs, cfg, mp_cutoff, asym, cache: Path):
    if cache.exists():
        with open(cache, "rb") as f:
            return pickle.load(f)
    feats = []
    t0 = time.time()
    for i, r in enumerate(recs):
        feats.append(_featurize_one(r["structure"], cfg, mp_cutoff, asym))
        if (i + 1) % 200 == 0:
            print(f"  featurized {i + 1}/{len(recs)} ({time.time() - t0:.0f}s)")
    with open(cache, "wb") as f:
        pickle.dump(feats, f)
    return feats


def split(recs, args):
    from sklearn.model_selection import GroupShuffleSplit
    idx = np.arange(len(recs))
    if args.holdout_systems:
        hold = set(args.holdout_systems.split(","))
        test = np.array([i for i in idx if recs[i]["chemsys"] in hold])
        rest = np.array([i for i in idx if recs[i]["chemsys"] not in hold])
    else:
        groups = np.array([r["formula"] for r in recs])
        tr, te = next(GroupShuffleSplit(1, test_size=0.2, random_state=args.seed).split(idx, groups=groups))
        rest, test = idx[tr], idx[te]
    groups = np.array([recs[i]["formula"] for i in rest])
    tr, va = next(GroupShuffleSplit(1, test_size=0.125, random_state=args.seed).split(rest, groups=groups))
    return rest[tr], rest[va], test


# --------------------------------------------------------------------------
# Feature sets for sklearn models
# --------------------------------------------------------------------------
def pooled_matrix(feats):
    return np.array([pool(f["X"].astype(float), f["species"], weights=f["w"]) for f in feats])


def composition_matrix(recs):
    els = sorted({el.symbol for r in recs for el in r["structure"].composition.elements})
    rows = []
    for r in recs:
        c = r["structure"].composition.fractional_composition
        frac = np.array([c[e] for e in els])
        W = np.array([element_channels(e) for e in els])[:, 1:]
        mean = frac @ W
        rows.append(np.concatenate([frac, mean, np.sqrt(np.maximum(frac @ (W - mean) ** 2, 0)),
                                    np.where(frac[:, None] > 0, W, np.inf).min(0),
                                    np.where(frac[:, None] > 0, W, -np.inf).max(0)]))
    return np.array(rows)


def pretrained_matrix(recs, which, device, cache: Path):
    if cache.exists():
        return np.load(cache)
    import model_symmetry_tests as mst
    model = mst.CHGNetModel(device) if which == "chgnet" else mst.MatterSimModel(device=device)
    rows = []
    for r in recs:
        try:
            _, nodes = model.run(r["structure"])
            rows.append(np.asarray(nodes).mean(0))
        except Exception:
            rows.append(None)
    d = max(len(x) for x in rows if x is not None)
    M = np.array([x if x is not None else np.full(d, np.nan) for x in rows])
    np.save(cache, M)
    return M


def fit_sklearn(kind, Xtr, ytr):
    from sklearn.linear_model import RidgeCV
    from sklearn.neural_network import MLPRegressor
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler
    if kind == "ridge":
        m = make_pipeline(StandardScaler(), RidgeCV(alphas=np.logspace(-3, 4, 22)))
    else:
        m = make_pipeline(StandardScaler(), MLPRegressor(hidden_layer_sizes=(256, 128), alpha=1e-3,
                                                         early_stopping=True, max_iter=800, random_state=0))
    return m.fit(Xtr, ytr)


def prepare_feature_matrix(M, fit_idx, predict_idx=None):
    """Train-only median imputation; discard columns entirely missing in train."""
    M = np.asarray(M, dtype=float)
    fit_idx = np.asarray(fit_idx, dtype=int)
    if predict_idx is None:
        predict_idx = np.arange(len(M))
    predict_idx = np.asarray(predict_idx, dtype=int)
    if M.ndim != 2:
        raise ValueError(f"Expected a 2-D feature matrix, got {M.shape}")
    if len(fit_idx) == 0:
        raise ValueError("No training rows have finite targets and usable features.")

    Xfit_raw = M[fit_idx].copy()
    Xfit_raw[~np.isfinite(Xfit_raw)] = np.nan
    keep_cols = np.isfinite(Xfit_raw).any(axis=0)
    if not keep_cols.any():
        counts = np.isfinite(Xfit_raw).sum(axis=1)
        raise ValueError(
            "All feature columns are non-finite on the training split. "
            f"Training rows={len(fit_idx)}, matrix={M.shape}, "
            f"finite features/row min={counts.min()}, max={counts.max()}. "
            "Inspect the feature cache and feature-generation code."
        )

    medians = np.nanmedian(Xfit_raw[:, keep_cols], axis=0)
    medians = np.where(np.isfinite(medians), medians, 0.0)

    def transform(indices):
        X = M[indices][:, keep_cols].copy()
        X[~np.isfinite(X)] = np.nan
        has_data = np.isfinite(X).any(axis=1)
        rr, cc = np.where(~np.isfinite(X))
        if len(rr):
            X[rr, cc] = medians[cc]
        return X, has_data

    Xfit, fit_has_data = transform(fit_idx)
    if not fit_has_data.all():
        raise ValueError("A selected training row has no finite values in retained features.")
    Xpred, pred_has_data = transform(predict_idx)
    return Xfit, Xpred, pred_has_data, {"columns": keep_cols, "medians": medians}


def predict_with_preprocessing(bundle, X):
    X = np.asarray(X, dtype=float)[:, bundle["columns"]].copy()
    X[~np.isfinite(X)] = np.nan
    has_data = np.isfinite(X).any(axis=1)
    rr, cc = np.where(~np.isfinite(X))
    if len(rr):
        X[rr, cc] = bundle["medians"][cc]
    pred = np.full(len(X), np.nan)
    if has_data.any():
        pred[has_data] = bundle["model"].predict(X[has_data])
    return pred


# --------------------------------------------------------------------------
# QuotientNet (PyTorch)
# --------------------------------------------------------------------------
def build_quotientnet(d_in, n_targets, width=128, n_mp=2, n_rbf=16, mp_cutoff=5.0):
    import torch
    import torch.nn as nn

    class QuotientNet(nn.Module):
        """Invariant inputs (per-atom views + element embedding), message passing on
        distances only, weighted mean pooling: invariant to every description change."""

        def __init__(self):
            super().__init__()
            self.cfg = dict(d_in=d_in, n_targets=n_targets, width=width, n_mp=n_mp, n_rbf=n_rbf, mp_cutoff=mp_cutoff)
            self.emb = nn.Embedding(100, 32)
            self.inp = nn.Sequential(nn.Linear(d_in + 32, width), nn.SiLU(), nn.Linear(width, width))
            self.filt = nn.ModuleList([nn.Sequential(nn.Linear(n_rbf, width), nn.SiLU(), nn.Linear(width, width)) for _ in range(n_mp)])
            self.msg = nn.ModuleList([nn.Linear(width, width) for _ in range(n_mp)])
            self.upd = nn.ModuleList([nn.Sequential(nn.Linear(2 * width, width), nn.SiLU(), nn.Linear(width, width)) for _ in range(n_mp)])
            self.head = nn.Sequential(nn.Linear(width, width), nn.SiLU(), nn.Linear(width, n_targets))
            self.register_buffer("centers", torch.linspace(0.0, mp_cutoff, n_rbf))

        def forward(self, b):
            h = self.inp(torch.cat([b["x"], self.emb(b["z"])], 1))
            d = b["dist"]
            rbf = torch.exp(-((d[:, None] - self.centers) / (self.cfg["mp_cutoff"] / self.cfg["n_rbf"])) ** 2)
            rbf = rbf * (0.5 * (torch.cos(math.pi * d / self.cfg["mp_cutoff"]) + 1.0))[:, None]
            for t in range(len(self.msg)):
                m = torch.zeros_like(h).index_add_(0, b["dst"], self.filt[t](rbf) * self.msg[t](h[b["src"]]))
                h = h + self.upd[t](torch.cat([h, m / 20.0], 1))
            w = b["w"]
            den = torch.zeros(b["n"], device=h.device).index_add_(0, b["g"], w)
            g = torch.zeros(b["n"], h.shape[1], device=h.device).index_add_(0, b["g"], h * w[:, None]) / den[:, None]
            return self.head(g), g

    return QuotientNet()


def fit_atom_feature_preprocessor(feats, train_idx):
    """
    Fit atom-feature imputation and standardization on TRAINING STRUCTURES ONLY.

    Non-finite feature entries are replaced by per-feature training medians.
    Features that are entirely non-finite in the training split are disabled
    (set to zero for every split), so validation/test information cannot leak
    into preprocessing.
    """
    train_idx = np.asarray(train_idx, dtype=int)
    if len(train_idx) == 0:
        raise ValueError("Cannot fit atom-feature preprocessing on an empty training split.")

    parts = [np.asarray(feats[i]["X"], dtype=np.float64) for i in train_idx]
    if not parts:
        raise ValueError("No atom feature matrices were found for training.")
    d = parts[0].shape[1]
    if any(x.ndim != 2 or x.shape[1] != d for x in parts):
        raise ValueError("Inconsistent atom-feature dimensions across training structures.")

    X = np.concatenate(parts, axis=0)
    finite = np.isfinite(X)
    counts = finite.sum(axis=0)
    keep = counts > 0

    # Median for each feature, computed only from finite training-atom values.
    medians = np.zeros(d, dtype=np.float64)
    for j in np.flatnonzero(keep):
        medians[j] = np.median(X[finite[:, j], j])

    Ximp = X.copy()
    rr, cc = np.where(~finite)
    if len(rr):
        Ximp[rr, cc] = medians[cc]
    # No training observations => do not allow a validation/test-only signal.
    Ximp[:, ~keep] = 0.0

    xmu = Ximp.mean(axis=0)
    xsd = Ximp.std(axis=0)
    xsd = np.where(np.isfinite(xsd) & (xsd > 1e-6), xsd, 1.0)
    xmu[~keep] = 0.0
    xsd[~keep] = 1.0

    total_bad = int((~finite).sum())
    total_values = int(X.size)
    all_missing_cols = int((~keep).sum())
    print("\\nQuotientNet atom-feature preprocessing:")
    print(f"  training atom-feature matrix: {X.shape}")
    print(f"  non-finite training values: {total_bad:,}/{total_values:,} "
          f"({100.0 * total_bad / max(total_values, 1):.2f}%)")
    print(f"  retained feature dimensions: {int(keep.sum())}/{d}")
    print(f"  dimensions entirely missing in training (zeroed): {all_missing_cols}")
    return xmu, xsd, medians, keep


def collate(feats, idx, xmu, xsd, xmed, xkeep, device, Y=None):
    import torch
    xs, zs, src, dst, dist, g, w = [], [], [], [], [], [], []
    off = 0
    for k, i in enumerate(idx):
        f = feats[i]
        n = len(f["Z"])
        X = np.asarray(f["X"], dtype=np.float64).copy()
        # Apply the training-fitted preprocessing to train/validation/test alike.
        X[~np.isfinite(X)] = np.broadcast_to(xmed, X.shape)[~np.isfinite(X)]
        X[:, ~xkeep] = 0.0
        X = (X - xmu) / xsd
        if not np.isfinite(X).all():
            raise FloatingPointError(
                f"Non-finite atom features remain after preprocessing for structure index {i}."
            )
        xs.append(X.astype(np.float32)); zs.append(f["Z"])
        src.append(f["src"] + off); dst.append(f["dst"] + off); dist.append(f["dist"])
        g.append(np.full(n, k)); w.append(f["w"]); off += n
    T = lambda a, dt: torch.as_tensor(np.concatenate(a), dtype=dt, device=device)
    b = {"x": T(xs, torch.float32), "z": T(zs, torch.long), "src": T(src, torch.long), "dst": T(dst, torch.long),
         "dist": T(dist, torch.float32), "g": T(g, torch.long), "w": T(w, torch.float32), "n": len(idx)}
    if Y is not None:
        b["y"] = torch.as_tensor(Y[idx], dtype=torch.float32, device=device)
    return b


def train_quotientnet(feats, Y, tr, va, args, out):
    import torch

    torch.manual_seed(args.seed)
    dev = args.device if args.device != "auto" else ("cuda" if torch.cuda.is_available() else "cpu")
    tr = np.asarray(tr, dtype=int)
    va = np.asarray(va, dtype=int)

    if len(tr) == 0:
        raise ValueError("QuotientNet received an empty training split.")
    if len(va) == 0:
        raise ValueError("QuotientNet received an empty validation split.")

    # Verify that each target has training observations and compute statistics
    # using training structures only.
    y_train = np.asarray(Y[tr], dtype=float)
    ymu = np.zeros(Y.shape[1], dtype=float)
    ysd = np.ones(Y.shape[1], dtype=float)
    for j in range(Y.shape[1]):
        vals = y_train[:, j][np.isfinite(y_train[:, j])]
        if len(vals) == 0:
            raise ValueError(
                f"QuotientNet target {TARGETS[j]} has no finite training labels."
            )
        ymu[j] = vals.mean()
        sd = vals.std()
        ysd[j] = sd if np.isfinite(sd) and sd > 1e-9 else 1.0

    # Fit robust atom-feature imputation/scaling on training structures only.
    # The same fitted transform is then applied to validation and test structures.
    xmu, xsd, xmed, xkeep = fit_atom_feature_preprocessor(feats, tr)
    d_in = len(xmu)

    # Check validation target availability before starting optimization.
    val_mask_np = np.isfinite(Y[va, 0])
    if not val_mask_np.any():
        raise ValueError(
            f"QuotientNet validation split has no finite {TARGETS[0]} labels; "
            "cannot select a checkpoint."
        )

    Yn = (np.asarray(Y, dtype=float) - ymu) / ysd
    Yn[~np.isfinite(Yn)] = np.nan

    model = build_quotientnet(
        d_in, Y.shape[1], width=args.width, n_mp=args.n_mp,
        mp_cutoff=args.mp_cutoff
    ).to(dev)
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.ReduceLROnPlateau(opt, factor=0.5, patience=15)
    rng = np.random.default_rng(args.seed)

    # Keep a valid initial checkpoint so best_state can never remain None.
    best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
    best = np.inf
    wait = 0
    got_finite_validation = False

    for epoch in range(args.epochs):
        model.train()
        perm = rng.permutation(tr)
        epoch_losses = []

        for start in range(0, len(tr), args.batch_size):
            bi = perm[start:start + args.batch_size]
            b = collate(feats, bi, xmu, xsd, xmed, xkeep, dev, Yn)
            pred, _ = model(b)

            # Mask both NaN and +/-Inf labels. Do not take a mean over an
            # empty target mask.
            mask = torch.isfinite(b["y"])
            if not mask.any():
                continue
            loss = ((pred - torch.nan_to_num(b["y"])) ** 2)[mask].mean()
            if not torch.isfinite(loss):
                raise FloatingPointError(
                    f"QuotientNet produced a non-finite training loss at epoch {epoch}. "
                    "Check atom features, graph distances, and target scaling."
                )

            opt.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=10.0)
            opt.step()
            epoch_losses.append(float(loss.detach().cpu()))

        if not epoch_losses:
            raise ValueError(
                "QuotientNet did not find any finite training labels in its batches."
            )

        model.eval()
        with torch.no_grad():
            val_predictions = []
            for s in range(0, len(va), 256):
                vb = collate(feats, va[s:s + 256], xmu, xsd, xmed, xkeep, dev)
                vp = model(vb)[0].cpu().numpy()
                val_predictions.append(vp)
            pv_norm = np.concatenate(val_predictions, axis=0)
            pv = pv_norm * ysd + ymu

        val_truth = np.asarray(Y[va, 0], dtype=float)
        valid_val = np.isfinite(val_truth) & np.isfinite(pv[:, 0])
        if not valid_val.any():
            val = np.inf
        else:
            val = float(np.mean(np.abs(pv[valid_val, 0] - val_truth[valid_val])))

        if np.isfinite(val):
            sched.step(val)
            if val < best - 1e-5:
                best = val
                wait = 0
                best_state = {
                    k: v.detach().cpu().clone()
                    for k, v in model.state_dict().items()
                }
                got_finite_validation = True
            else:
                wait += 1
        else:
            wait += 1

        if epoch % 10 == 0:
            val_display = f"{val:.6f}" if np.isfinite(val) else "NON-FINITE"
            best_display = f"{best:.6f}" if np.isfinite(best) else "N/A"
            print(
                f"  epoch {epoch:4d}  train MSE {np.mean(epoch_losses):.6f}  "
                f"val MAE {val_display} eV/atom (best {best_display})"
            )

        if wait >= args.patience:
            break

    if not got_finite_validation:
        raise RuntimeError(
            "QuotientNet completed training but never obtained a finite validation MAE. "
            "The initial checkpoint was retained for safety, but it is not being "
            "silently reported as a trained/best model. Check validation labels, "
            "feature finiteness, and prediction magnitudes."
        )

    model.load_state_dict(best_state)
    torch.save({
        "state_dict": best_state, "cfg": model.cfg,
        "xmu": xmu, "xsd": xsd, "xmed": xmed, "xkeep": xkeep,
        "ymu": ymu, "ysd": ysd,
        "targets": list(TARGETS), "feature_config": vars(args.feature_cfg)
    }, out / "quotientnet.pt")

    def predict(idx_or_feats):
        # Accept either:
        #   (1) structure indices, e.g. [0, 1, 2] or range(...), or
        #   (2) an explicit list of feature dictionaries, e.g. [feature_dict].
        # A plain list is not enough to distinguish these cases: the previous
        # implementation treated list(range(...)) as feature dictionaries.
        if isinstance(idx_or_feats, (list, tuple)) and (
            len(idx_or_feats) == 0 or isinstance(idx_or_feats[0], dict)
        ):
            fl = list(idx_or_feats)
        else:
            fl = [feats[int(i)] for i in idx_or_feats]

        if len(fl) == 0:
            return (
                np.empty((0, len(ymu)), dtype=float),
                np.empty((0, 0), dtype=float),
            )

        P, G = [], []
        model.eval()
        with torch.no_grad():
            for s in range(0, len(fl), 256):
                p, g = model(collate(fl, range(s, min(s + 256, len(fl))), xmu, xsd, xmed, xkeep, dev))
                P.append(p.cpu().numpy())
                G.append(g.cpu().numpy())
        return np.concatenate(P) * ysd + ymu, np.concatenate(G)

    return predict


# --------------------------------------------------------------------------
# Checks
# --------------------------------------------------------------------------
def metrics(y, p):
    m = ~np.isnan(y) & ~np.isnan(p)
    if m.sum() < 2:
        return {}
    e = p[m] - y[m]
    return {"MAE": float(np.abs(e).mean()), "RMSE": float(np.sqrt((e ** 2).mean())),
            "R2": float(1 - (e ** 2).sum() / ((y[m] - y[m].mean()) ** 2).sum()), "n": int(m.sum())}


def distance_property(E, y, formulas, rng, n_pairs=20000):
    from scipy.stats import spearmanr
    n = len(E)
    i, j = rng.integers(0, n, n_pairs), rng.integers(0, n, n_pairs)
    ok = (i != j) & ~np.isnan(y[i]) & ~np.isnan(y[j])
    d = np.linalg.norm(E[i] - E[j], axis=1); dy = np.abs(y[i] - y[j])
    res = {"all_pairs_spearman": float(spearmanr(d[ok], dy[ok])[0])}
    poly = [(a, b) for a in range(n) for b in range(a + 1, n) if formulas[a] == formulas[b]]
    if len(poly) >= 10:
        a, b = np.array(poly).T
        ok = ~np.isnan(y[a]) & ~np.isnan(y[b])
        res["polymorph_pairs_spearman"] = float(spearmanr(np.linalg.norm(E[a] - E[b], axis=1)[ok], np.abs(y[a] - y[b])[ok])[0])
        res["n_polymorph_pairs"] = int(ok.sum())
    return res


# --------------------------------------------------------------------------
def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", default="stage1")
    ap.add_argument("--elements", default=None, help="comma list; default = systems of the 12 focus ternaries")
    ap.add_argument("--cif-dir", default=None); ap.add_argument("--targets-csv", default=None)
    ap.add_argument("--max-ehull", type=float, default=1.0, help="drop broken MP entries above this E_hull")
    ap.add_argument("--holdout-systems", default=None, help="e.g. Ag-Sn-Se,Cu-Pb-Te (else hold out formulas)")
    ap.add_argument("--models", default="pooled-ridge,pooled-mlp,quotientnet")
    ap.add_argument("--baselines", default="composition")
    ap.add_argument("--asymmetric-unit", action="store_true", help="compute on orbit representatives (stage 3)")
    ap.add_argument("--device", default="auto")
    ap.add_argument("--epochs", type=int, default=400); ap.add_argument("--patience", type=int, default=40)
    ap.add_argument("--batch-size", type=int, default=32); ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--width", type=int, default=128); ap.add_argument("--n-mp", type=int, default=2)
    ap.add_argument("--mp-cutoff", type=float, default=5.0)
    ap.add_argument("--n-invariance", type=int, default=40, help="test structures used in check 1.3a")
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()
    out = Path(args.out); out.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(args.seed)
    cfg = FeatureConfig(views=("power",), group="O3")
    args.feature_cfg = cfg

    recs = load_data(args)
    recs = [r for r in recs if not all(pd.isna(r.get(k)) for k in TARGETS)]
    print(f"{len(recs)} structures, {len({r['formula'] for r in recs})} compositions")
    Y = np.array([[np.nan if r.get(k) is None else float(r[k]) for k in TARGETS] for r in recs], dtype=float)
    feats = featurize(recs, cfg, args.mp_cutoff, args.asymmetric_unit,
                      out / f"features{'_asym' if args.asymmetric_unit else ''}.pkl")
    tr, va, te = split(recs, args)
    print(f"split: {len(tr)} train / {len(va)} val / {len(te)} test (compositions disjoint)")
    formulas = np.array([r["formula"] for r in recs])

    results, preds, emb = {"splits": {"train": len(tr), "val": len(va), "test": len(te)}}, {}, {}
    models = [m.strip() for m in args.models.split(",") if m.strip()]
    baselines = [b.strip() for b in args.baselines.split(",") if b.strip()]

    # sklearn models on pooled invariant features / baselines ------------------
    matrices = {}
    if any(m.startswith("pooled") for m in models):
        matrices["pooled"] = pooled_matrix(feats)
    if "composition" in baselines:
        matrices["composition"] = composition_matrix(recs)
    for b in ("chgnet", "mattersim"):
        if b in baselines:
            try:
                matrices[b] = pretrained_matrix(recs, b, args.device if args.device != "auto" else "cpu", out / f"{b}_features.npy")
            except Exception as exc:
                print(f"  baseline {b} skipped: {exc}")
    jobs = [(m, "pooled", m.split("-")[1]) for m in models if m.startswith("pooled")]
    jobs += [(f"baseline-{b}", b, "ridge") for b in baselines if b in matrices]
    import joblib
    for name, mat, kind in jobs:
        M = np.asarray(matrices[mat], dtype=float)
        if M.ndim != 2 or M.shape[0] != len(recs):
            raise ValueError(
                f"{name}: expected feature matrix with {len(recs)} rows; got {M.shape}"
            )

        finite_counts = np.isfinite(M).sum(axis=1)
        print(f"\\n{name}: feature diagnostics")
        print(f"  matrix shape: {M.shape}")
        print(f"  finite feature values: {np.isfinite(M).sum():,}/{M.size:,}")
        print(f"  rows with at least one finite feature: {(finite_counts > 0).sum()}/{len(M)}")
        print(f"  finite features per row (min/median/max): "
              f"{finite_counts.min()}/{np.median(finite_counts):.0f}/{finite_counts.max()}")

        P = np.full_like(Y, np.nan, dtype=float)
        saved_bundles = {}
        for t, tname in enumerate(TARGETS):
            trm = tr[np.isfinite(Y[tr, t]) & (finite_counts[tr] > 0)]
            # print("\\n========== TRAINING DIAGNOSTICS ==========")
            # print("Model:", kind)
            # print("M shape:", M.shape)
            # print("Y shape:", Y.shape)
            # print("Original train split:", len(tr))
            # print("Training samples with finite target/features:", len(trm))
            # print("Target index:", t)
            # print("Valid target samples:", np.isfinite(Y[:, t]).sum())
            # print("Rows with no finite features:", (finite_counts == 0).sum())
            # print("NaN targets:", np.isnan(Y[:, t]).sum())
            # print("Inf targets:", np.isinf(Y[:, t]).sum())
            # print("==========================================\\n")

            if len(trm) < 2:
                raise ValueError(
                    f"{name}/{tname}: only {len(trm)} usable training rows "
                    f"out of {len(tr)}. Inspect feature generation/cache."
                )

            Xtr, Xall, predict_has_data, prep = prepare_feature_matrix(
                M, trm, np.arange(len(M))
            )
            model = fit_sklearn(kind, Xtr, Y[trm, t])
            bundle = {"model": model, **prep}
            saved_bundles[tname] = bundle
            P[predict_has_data, t] = model.predict(Xall[predict_has_data])
            joblib.dump(bundle, out / f"{name}_{tname}.joblib")

        preds[name] = P
        results[name] = {t: metrics(Y[te, k], P[te, k]) for k, t in enumerate(TARGETS)}
        if mat == "pooled":
            from sklearn.preprocessing import StandardScaler
            # Stage-4 embeddings use train-fitted feature selection/imputation/scaling.
            bundle = saved_bundles[TARGETS[0]]
            cols, medians = bundle["columns"], bundle["medians"]
            Xemb = M[:, cols].copy()
            Xemb[~np.isfinite(Xemb)] = np.nan
            row_has_data = np.isfinite(Xemb).any(axis=1)
            rr, cc = np.where(~np.isfinite(Xemb))
            if len(rr):
                Xemb[rr, cc] = medians[cc]
            emb_train = tr[np.isfinite(Y[tr, 0]) & (finite_counts[tr] > 0)]
            scaler = StandardScaler().fit(Xemb[emb_train])
            E = scaler.transform(Xemb)
            E[~row_has_data] = np.nan
            emb[name] = E
            joblib.dump(
                {"scaler": scaler, "columns": cols, "medians": medians},
                out / "pooled_embedding_scaler.joblib"
            )
        print(f"{name:22s} test MAE  E_form {results[name][TARGETS[0]].get('MAE', np.nan):.4f}  "
              f"E_hull {results[name][TARGETS[1]].get('MAE', np.nan):.4f} eV/atom")

    # QuotientNet ----------------------------------------------------------------
    qn_predict = None
    if "quotientnet" in models:
        try:
            qn_predict = train_quotientnet(feats, Y, tr, va, args, out)
            P, G = qn_predict(list(range(len(recs))))
            preds["quotientnet"], emb["quotientnet"] = P, G
            results["quotientnet"] = {t: metrics(Y[te, k], P[te, k]) for k, t in enumerate(TARGETS)}
            print(f"{'quotientnet':22s} test MAE  E_form {results['quotientnet'][TARGETS[0]].get('MAE', np.nan):.4f}  "
                  f"E_hull {results['quotientnet'][TARGETS[1]].get('MAE', np.nan):.4f} eV/atom")
        except ImportError as exc:
            print(f"quotientnet skipped (PyTorch not available: {exc})")

    # 1.3a invariance after training ------------------------------------------------
    inv_rows = []
    probe = rng.choice(te, min(args.n_invariance, len(te)), replace=False)
    pooled_models = {n: [joblib.load(out / f"{n}_{t}.joblib") for t in TARGETS] for n, _, k in jobs if n.startswith("pooled")}
    for i in probe:
        s = recs[i]["structure"]
        for c in DESCRIPTION_CHANGES:
            s2 = describe(s, c, rng)
            if len(s2) > 400:
                continue
            f2 = _featurize_one(s2, cfg, args.mp_cutoff, args.asymmetric_unit)
            row = {"structure": recs[i]["material_id"], "change": c}
            if pooled_models:
                x2 = pool(f2["X"].astype(float), f2["species"], weights=f2["w"])[None]
                for n, ms in pooled_models.items():
                    row[f"{n}_max_abs_pred_change"] = float(max(
                        abs(predict_with_preprocessing(bundle, x2)[0] - preds[n][i, k])
                        for k, bundle in enumerate(ms)
                    ))
            if qn_predict is not None:
                p2, _ = qn_predict([f2])
                row["quotientnet_max_abs_pred_change"] = float(np.nanmax(np.abs(p2[0] - preds["quotientnet"][i])))
            inv_rows.append(row)
    inv = pd.DataFrame(inv_rows)
    inv.to_csv(out / "invariance_after_training.csv", index=False)
    results["invariance_max_abs_prediction_change_eV_per_atom"] = {
        c: float(inv[c].max()) for c in inv.columns if c.endswith("pred_change")}
    print("1.3a max |prediction change| under description changes (eV/atom):",
          json.dumps(results["invariance_max_abs_prediction_change_eV_per_atom"]))

    # 1.3b distances vs property differences ----------------------------------------
    results["distance_vs_property"] = {n: distance_property(E[te], Y[te, 0], formulas[te], rng) for n, E in emb.items()}
    print("1.3b Spearman(distance, |dE_form|) on test:", json.dumps(results["distance_vs_property"]))

    # save -------------------------------------------------------------------------------
    rows = []
    for n, r in results.items():
        if isinstance(r, dict) and TARGETS[0] in r:
            for t in TARGETS:
                rows.append({"model": n, "target": t, **r[t]})
    pd.DataFrame(rows).to_csv(out / "metrics.csv", index=False)
    pr = pd.DataFrame({"material_id": [r["material_id"] for r in recs], "formula": formulas,
                       "split": np.where(np.isin(np.arange(len(recs)), te), "test", np.where(np.isin(np.arange(len(recs)), va), "val", "train")),
                       **{f"true_{t}": Y[:, k] for k, t in enumerate(TARGETS)}})
    for n, P in preds.items():
        for k, t in enumerate(TARGETS):
            pr[f"{n}_{t}"] = P[:, k]
    pr.to_csv(out / "predictions.csv", index=False)
    np.savez_compressed(out / "embeddings.npz", ids=np.array([r["material_id"] for r in recs]), formulas=formulas,
                        Y=Y, targets=np.array(TARGETS), split=pr["split"].values, **{f"emb_{n}": E for n, E in emb.items()})
    with open(out / "structures.pkl", "wb") as f:
        pickle.dump({r["material_id"]: r["structure"] for r in recs}, f)
    (out / "results.json").write_text(json.dumps(results, indent=2))
    print(f"\nSaved to {out}")


def _featurize_one(s, cfg, mp_cutoff, asym):
    og = orbit_graph(s, symprec=1e-3) if asym else None
    f = atom_invariants(s, cfg, centers=None if og is None else og["reps"])
    ci, ni, d = f["graph"]
    keep = d <= mp_cutoff
    return {"X": f["X"].astype(np.float32), "Z": f["Z"], "dst": ci[keep],
            "src": ni[keep] if og is None else og["atom_to_rep_row"][ni[keep]],
            "dist": d[keep].astype(np.float32), "w": np.ones(len(f["Z"])) if og is None else og["multiplicity"].astype(float),
            "species": [s.species[j].symbol for j in f["centers"]]}


if __name__ == "__main__":
    main()
