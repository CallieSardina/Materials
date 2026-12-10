"""Molecular domain: per-layer features of a frozen chemical language model on QM9 SMILES,
with the 12 standard QM9 regression targets as tasks.

    # QM9 from PyTorch Geometric (downloads ~ 40 MB), MoLFormer backbone
    python scripts/extract_qm9.py --model ibm/MoLFormer-XL-both-10pct --trust_remote_code --out features/qm9_molformer
    # any CSV with a 'smiles' column and numeric target columns
    python scripts/extract_qm9.py --csv my_mols.csv --targets logp,tpsa --model seyonec/ChemBERTa-zinc-base-v1 --out features/mine
    python scripts/extract_qm9.py --smoke --out features/smoke_qm9
"""
from __future__ import annotations

import argparse

import numpy as np

from hf_utils import load_text_backbone, random_split, text_hidden_states
from talq.data.external import save_features
from talq.losses import TaskSpec

QM9_TARGETS = ["mu", "alpha", "homo", "lumo", "gap", "r2", "zpve", "U0", "U", "H", "G", "Cv"]


def load_qm9(root: str, max_mols: int):
    from torch_geometric.datasets import QM9
    ds = QM9(root)
    data = ds._data if hasattr(ds, "_data") else ds.data
    smiles = list(data.smiles) if hasattr(data, "smiles") and data.smiles is not None else [d.smiles for d in ds]
    y = data.y[:, :12].numpy()
    n = min(max_mols, len(smiles)) if max_mols else len(smiles)
    idx = np.random.default_rng(0).permutation(len(smiles))[:n]
    return [smiles[i] for i in idx], {k: y[idx, j] for j, k in enumerate(QM9_TARGETS)}


def load_csv(path: str, targets, max_mols: int):
    import pandas as pd
    df = pd.read_csv(path)
    if max_mols:
        df = df.sample(n=min(max_mols, len(df)), random_state=0)
    return df["smiles"].tolist(), {t: df[t].to_numpy(np.float32) for t in targets}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="ibm/MoLFormer-XL-both-10pct")
    ap.add_argument("--trust_remote_code", action="store_true")
    ap.add_argument("--root", default="data/qm9")
    ap.add_argument("--csv", default=None)
    ap.add_argument("--targets", default=None, help="comma-separated target columns for --csv")
    ap.add_argument("--max_mols", type=int, default=0)
    ap.add_argument("--layer_stride", type=int, default=1)
    ap.add_argument("--batch_size", type=int, default=128)
    ap.add_argument("--dtype", default="fp32")
    ap.add_argument("--out", required=True)
    ap.add_argument("--smoke", action="store_true")
    args = ap.parse_args()
    if args.smoke:
        rng = np.random.default_rng(0)
        smiles = ["".join(rng.choice(list("CCCNOc1=()"), size=rng.integers(5, 20))) for _ in range(500)]
        Y = {k: rng.normal(size=500).astype(np.float32) for k in QM9_TARGETS}
    elif args.csv:
        smiles, Y = load_csv(args.csv, args.targets.split(","), args.max_mols)
    else:
        smiles, Y = load_qm9(args.root, args.max_mols)
    model, tok = load_text_backbone(args.model, args.smoke, args.dtype, args.trust_remote_code)
    n_layers = model.config.num_hidden_layers + 1
    layers = list(range(0, n_layers, args.layer_stride))
    if layers[-1] != n_layers - 1:
        layers.append(n_layers - 1)
    feats = text_hidden_states(model, tok, smiles, args.batch_size, "mean", layers)
    tasks = [TaskSpec.make(k, "regress") for k in Y]
    save_features(args.out, feats, Y, random_split(len(smiles)), tasks,
                  {"backbone": "smoke-random-gpt2" if args.smoke else args.model, "layers": layers, "domain": "molecules"})
    print("wrote", args.out, [f.shape for f in feats])


if __name__ == "__main__":
    main()
