"""Tier 2: procedural multi-factor 2D shapes (no downloads).

Factors: shape (4 asymmetric polygons), angle in [0, 2pi), scale in [0.55, 1], x, y in
[-0.3, 0.3], hue in [0, 1).  Images are 3 x 32 x 32, rendered with 2x supersampling.
Each task predicts one factor; its true stabilizer is the action of the other factors.
"""
from __future__ import annotations

import colorsys
from typing import Dict

import numpy as np
import torch
from matplotlib.path import Path

SHAPES = {
    "arrow": [(0, 0.6), (0.35, 0.1), (0.12, 0.1), (0.12, -0.6), (-0.12, -0.6), (-0.12, 0.1), (-0.35, 0.1)],
    "L": [(-0.4, -0.5), (0.4, -0.5), (0.4, -0.25), (-0.15, -0.25), (-0.15, 0.55), (-0.4, 0.55)],
    "T": [(-0.5, 0.5), (0.5, 0.5), (0.5, 0.25), (0.13, 0.25), (0.13, -0.55), (-0.13, -0.55), (-0.13, 0.25), (-0.5, 0.25)],
    "kite": [(0, 0.6), (0.45, -0.2), (0.1, -0.5), (-0.4, -0.3)],
}
SHAPE_NAMES = list(SHAPES)
FACTORS = ["shape", "angle", "scale", "x", "y", "hue"]
RES, SS = 32, 2
_g = (np.arange(RES * SS) + 0.5) / (RES * SS) * 2 - 1
_GX, _GY = np.meshgrid(_g, -_g)
_PTS = np.stack([_GX.ravel(), _GY.ravel()], 1)


def sample_factors(n: int, seed: int = 0) -> Dict[str, np.ndarray]:
    rng = np.random.default_rng(seed)
    return {"shape": rng.integers(0, len(SHAPES), n), "angle": rng.uniform(0, 2 * np.pi, n),
            "scale": rng.uniform(0.55, 1.0, n), "x": rng.uniform(-0.3, 0.3, n), "y": rng.uniform(-0.3, 0.3, n),
            "hue": rng.uniform(0, 1, n)}


def render(f: Dict[str, np.ndarray]) -> np.ndarray:
    n = len(f["shape"])
    out = np.zeros((n, 3, RES, RES), dtype=np.float32)
    for i in range(n):
        poly = np.array(SHAPES[SHAPE_NAMES[int(f["shape"][i])]]) * f["scale"][i]
        c, s = np.cos(f["angle"][i]), np.sin(f["angle"][i])
        poly = poly @ np.array([[c, s], [-s, c]]) + np.array([f["x"][i], f["y"][i]])
        mask = Path(poly).contains_points(_PTS).reshape(RES * SS, RES * SS).astype(np.float32)
        mask = mask.reshape(RES, SS, RES, SS).mean((1, 3))
        rgb = colorsys.hsv_to_rgb(float(f["hue"][i]), 0.85, 0.95)
        out[i] = mask[None] * np.array(rgb, dtype=np.float32)[:, None, None]
    return out


class Shapes2D:
    task_kinds = {"shape": ("class", 4), "angle": ("circular", None), "scale": ("regress", None),
                  "x": ("regress", None), "y": ("regress", None), "hue": ("circular", None)}

    def __init__(self, n: int, seed: int = 0):
        self.f = sample_factors(n, seed)
        self.X = torch.tensor(render(self.f))
        self.stats = {k: (self.f[k].mean(), self.f[k].std()) for k in ("scale", "x", "y")}

    def targets(self, f=None) -> Dict[str, torch.Tensor]:
        f = f or self.f
        Y = {}
        for k, (kind, _) in self.task_kinds.items():
            v = f[k]
            if k == "hue":
                v = 2 * np.pi * v
            if kind == "regress":
                m, s = self.stats[k]
                v = (v - m) / s
            Y[k] = torch.tensor(v, dtype=torch.long if kind == "class" else torch.float32)
        return Y

    @staticmethod
    def perturb(f: Dict[str, np.ndarray], factor: str, delta: float) -> Dict[str, np.ndarray]:
        g = {k: v.copy() for k, v in f.items()}
        if factor == "shape":
            g["shape"] = (g["shape"] + 1) % len(SHAPES)
        elif factor == "hue":
            g["hue"] = (g["hue"] + delta) % 1.0
        elif factor == "angle":
            g["angle"] = g["angle"] + delta * 2 * np.pi
        elif factor == "scale":
            g["scale"] = np.clip(g["scale"] + delta * 0.45, 0.55, 1.0)
        else:
            g[factor] = np.clip(g[factor] + delta * 0.6, -0.3, 0.3)
        return g
