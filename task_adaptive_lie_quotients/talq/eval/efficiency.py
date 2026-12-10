"""Label-efficiency curves: score as a function of the number of labelled examples."""
from __future__ import annotations

from typing import Callable, Dict, List, Sequence

import numpy as np


def area_under_curve(ns: Sequence[int], scores: Sequence[float]) -> float:
    """Trapezoidal AUC on a log2 label axis, normalized to [0, 1] per unit of score."""
    x = np.log2(np.asarray(ns, float))
    y = np.asarray(scores, float)
    return float(np.trapezoid(y, x) / (x[-1] - x[0])) if len(x) > 1 else float(y[0])


def labels_to_reach(ns: Sequence[int], scores: Sequence[float], target: float):
    for n, s in zip(ns, scores):
        if s >= target:
            return int(n)
    return None


def learning_curve(fit_eval: Callable[[np.ndarray, int], float], pool: np.ndarray, ns: Sequence[int],
                   seeds: Sequence[int] = (0, 1, 2)) -> Dict[str, List[float]]:
    """fit_eval(train_idx, seed) -> score.  Returns mean and std per n."""
    means, stds = [], []
    for n in ns:
        vals = []
        for s in seeds:
            idx = np.random.default_rng(1000 + s).choice(pool, size=min(n, len(pool)), replace=False)
            vals.append(fit_eval(idx, s))
        means.append(float(np.mean(vals)))
        stds.append(float(np.std(vals)))
    return {"n": list(ns), "mean": means, "std": stds}
