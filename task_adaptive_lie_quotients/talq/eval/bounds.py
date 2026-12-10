"""Identifiability bound for right-composition queries (note, section 4).

A code with effective stabilizer H_eff has fibers g H_eff.  A query asks for the right
coset (g a) K.  Within a fiber the targets are (g h a) K for h in H_eff; they agree exactly
when h lies in a K a^{-1}, and the distinct targets are equally frequent, so the optimal
accuracy is |H_eff ∩ aKa^{-1}| / |H_eff|.
"""
from __future__ import annotations

from typing import Iterable

import numpy as np

from ..groups.finite import FiniteGroup


def composition_bound(G: FiniteGroup, H_eff: Iterable[int], a: int, K: Iterable[int]) -> float:
    H_eff = frozenset(H_eff)
    aKa = G.conjugate(K, a)
    return len(H_eff & aKa) / len(H_eff)


def bayes_optimal_accuracy(G: FiniteGroup, code_labels: np.ndarray, target_labels: np.ndarray) -> float:
    """Accuracy of the best predictor of target from the code, under uniform g."""
    correct = 0
    for c in np.unique(code_labels):
        t = target_labels[code_labels == c]
        correct += np.bincount(t).max()
    return correct / len(code_labels)


def composition_targets(G: FiniteGroup, a: int, K: Iterable[int]) -> np.ndarray:
    """label[g] = right coset of (g a) in G/K."""
    coset = G.right_coset_labels(K)
    return coset[G.mul[:, a]]
