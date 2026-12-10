"""Materials (or any other) domain: pack embeddings you already have into the standard format.

Layers can be separate .npy files (N, D_l) or keys of one .npz.  Targets come from a CSV with
one row per sample, in the same order.  Typical materials use: structural, composition and
CHGNet embeddings as three 'layers', with property columns as tasks.

    python scripts/pack_features.py \
        --layers emb/structural.npy emb/composition.npy emb/chgnet.npy \
        --targets props.csv --tasks band_gap:regress formation_energy:regress is_metal:class:2 \
        --split_column split --out features/materials_agsnse
    python scripts/pack_features.py --smoke --out features/smoke_materials
"""
from __future__ import annotations

import argparse

import numpy as np

from hf_utils import random_split
from talq.data.external import save_features
from talq.losses import TaskSpec


def parse_task(s: str) -> TaskSpec:
    parts = s.split(":")
    return TaskSpec.make(parts[0], parts[1], int(parts[2]) if len(parts) > 2 else None)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--layers", nargs="+", help=".npy files, or one .npz (all arrays used in key order)")
    ap.add_argument("--targets", help="CSV with one row per sample")
    ap.add_argument("--tasks", nargs="+", help="name:kind[:out_dim], kind in class|regress|circular")
    ap.add_argument("--split_column", default=None, help="CSV column with train/val/test or 0/1/2")
    ap.add_argument("--out", required=True)
    ap.add_argument("--smoke", action="store_true")
    args = ap.parse_args()
    if args.smoke:
        rng = np.random.default_rng(0)
        n = 800
        layers = [rng.normal(size=(n, d)).astype(np.float32) for d in (24, 40, 64)]
        tasks = [TaskSpec.make("band_gap", "regress"), TaskSpec.make("is_metal", "class", 2)]
        Y = {"band_gap": layers[2][:, 0] + 0.1 * rng.normal(size=n), "is_metal": (layers[1][:, 0] > 0).astype(int)}
        split = random_split(n)
    else:
        import pandas as pd
        if len(args.layers) == 1 and args.layers[0].endswith(".npz"):
            z = np.load(args.layers[0])
            layers = [z[k] for k in z.files]
        else:
            layers = [np.load(p) for p in args.layers]
        df = pd.read_csv(args.targets)
        assert all(len(x) == len(df) for x in layers), "every layer needs one row per CSV row"
        tasks = [parse_task(t) for t in args.tasks]
        Y = {t.name: df[t.name].to_numpy() for t in tasks}
        if args.split_column:
            col = df[args.split_column]
            split = col.map({"train": 0, "val": 1, "valid": 1, "test": 2}).fillna(col).astype(int).to_numpy()
        else:
            split = random_split(len(df))
    save_features(args.out, layers, Y, split, tasks, {"domain": "materials", "sources": args.layers or ["smoke"]})
    print("wrote", args.out, [x.shape for x in layers])


if __name__ == "__main__":
    main()
