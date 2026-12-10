"""Language domain: per-layer hidden states of a causal LM on templated sentences whose
attributes include cyclic concepts (day of week, month).

A cyclic concept's circle is a candidate U(1) orbit: TALQ's quotient for a task that does NOT
need the day should remove the day circle, and the day task's own generator should not.

    python scripts/extract_llm.py --model meta-llama/Llama-3.2-1B --n 20000 --out features/llm_llama1b
    python scripts/extract_llm.py --smoke --out features/smoke_llm
"""
from __future__ import annotations

import argparse

import numpy as np

from hf_utils import load_text_backbone, random_split, text_hidden_states
from talq.data.external import save_features
from talq.losses import TaskSpec

DAYS = ["Monday", "Tuesday", "Wednesday", "Thursday", "Friday", "Saturday", "Sunday"]
MONTHS = ["January", "February", "March", "April", "May", "June", "July", "August", "September", "October",
          "November", "December"]
PLACES = ["library", "park", "museum", "beach", "hospital", "airport", "school", "market", "stadium", "theater"]
NAMES = ["Alice", "Bob", "Carmen", "Deepak", "Elena", "Farid", "Grace", "Hiro", "Ines", "Jamal", "Kofi", "Lena",
         "Mateo", "Nadia", "Omar", "Priya", "Quinn", "Rosa", "Sven", "Tara"]
TEMPLATES = [
    "On {day}, {month} {date}, {name} went to the {place}.",
    "{name} visited the {place} on {day}, the {date} of {month}.",
    "It was {month} {date}, a {day}, when {name} arrived at the {place}.",
    "Every {day} in {month}, {name} walks to the {place}; this time it was the {date}.",
]


def make_corpus(n: int, seed: int = 0):
    rng = np.random.default_rng(seed)
    d, m, p = rng.integers(0, 7, n), rng.integers(0, 12, n), rng.integers(0, 10, n)
    date, who, tpl = rng.integers(1, 29, n), rng.integers(0, len(NAMES), n), rng.integers(0, len(TEMPLATES), n)
    texts = [TEMPLATES[tpl[i]].format(day=DAYS[d[i]], month=MONTHS[m[i]], date=date[i], name=NAMES[who[i]],
                                      place=PLACES[p[i]]) for i in range(n)]
    targets = {"day": d, "month": m, "place": p, "date": date.astype(np.float32),
               "day_angle": (2 * np.pi * d / 7).astype(np.float32), "month_angle": (2 * np.pi * m / 12).astype(np.float32),
               "template": tpl}
    tasks = [TaskSpec.make("day", "class", 7), TaskSpec.make("month", "class", 12), TaskSpec.make("place", "class", 10),
             TaskSpec.make("date", "regress"), TaskSpec.make("day_angle", "circular"),
             TaskSpec.make("month_angle", "circular"), TaskSpec.make("template", "class", len(TEMPLATES))]
    return texts, targets, tasks


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="meta-llama/Llama-3.2-1B")
    ap.add_argument("--n", type=int, default=20000)
    ap.add_argument("--pool", default="mean", choices=["mean", "last"])
    ap.add_argument("--layer_stride", type=int, default=1, help="keep every k-th hidden layer (embeddings = layer 0)")
    ap.add_argument("--batch_size", type=int, default=64)
    ap.add_argument("--dtype", default="bf16")
    ap.add_argument("--out", required=True)
    ap.add_argument("--smoke", action="store_true")
    args = ap.parse_args()
    if args.smoke:
        args.n = min(args.n, 600)
    model, tok = load_text_backbone(args.model, args.smoke, args.dtype)
    texts, targets, tasks = make_corpus(args.n)
    n_layers = model.config.num_hidden_layers + 1
    layers = list(range(0, n_layers, args.layer_stride))
    if layers[-1] != n_layers - 1:
        layers.append(n_layers - 1)
    feats = text_hidden_states(model, tok, texts, args.batch_size, args.pool, layers)
    save_features(args.out, feats, targets, random_split(args.n), tasks,
                  {"backbone": "smoke-random-gpt2" if args.smoke else args.model, "layers": layers, "pool": args.pool,
                   "domain": "language"})
    print("wrote", args.out, [f.shape for f in feats])


if __name__ == "__main__":
    main()
