"""Tier 2: chiral 3D point clouds (no downloads).

Two classes of 8-point chains, both chiral: a helix and a twisted zig-zag.  A mirror
(x -> -x) flips the handedness.  Each sample gets a random rotation R in SO(3), a scale and
noise.  Tasks:
    chirality  handedness (the O(3)/SO(3) sign; a degree-3 triple-product feature)
    shape      helix vs zig-zag
    rg         radius of gyration (O(3)-invariant)
    axis       R e_z, the chain direction (SO(3)-equivariant)
"""
from __future__ import annotations

from typing import Dict

import numpy as np
import torch

N_PTS = 8


def _random_rotations(n, rng):
    A = rng.normal(size=(n, 3, 3))
    Q, R = np.linalg.qr(A)
    Q = Q * np.sign(np.diagonal(R, axis1=1, axis2=2))[:, None, :]
    det = np.linalg.det(Q)
    Q[det < 0, :, 0] *= -1
    return Q


def _helix(pitch, rng):
    t = np.linspace(0, 1.5 * 2 * np.pi, N_PTS)
    return np.stack([np.cos(t), np.sin(t), pitch * t / (2 * np.pi)], 1)


def _zigzag(twist, rng):
    i = np.arange(N_PTS)
    base = np.stack([(-1.0) ** i * 0.9, np.zeros(N_PTS), 0.45 * i], 1)
    ang = twist * i
    c, s = np.cos(ang), np.sin(ang)
    return np.stack([c * base[:, 0] - s * base[:, 1], s * base[:, 0] + c * base[:, 1], base[:, 2]], 1)


class ChiralPointClouds:
    task_kinds = {"chirality": ("class", 2), "shape": ("class", 2), "rg": ("regress", None), "axis": ("regress", 3)}

    def __init__(self, n: int, noise: float = 0.03, seed: int = 0):
        rng = np.random.default_rng(seed)
        shape = rng.integers(0, 2, n)
        hand = rng.choice([-1.0, 1.0], n)
        scale = rng.uniform(0.7, 1.3, n)
        R = _random_rotations(n, rng)
        body = np.zeros((n, N_PTS, 3))
        for k in range(n):
            p = _helix(rng.uniform(0.6, 1.2), rng) if shape[k] == 0 else _zigzag(rng.uniform(0.3, 0.6), rng)
            p = p - p.mean(0)
            p[:, 0] *= hand[k]
            body[k] = scale[k] * p
        self.body, self.noise_arr = body, noise * rng.normal(size=body.shape)
        pts = np.einsum("nij,npj->npi", R, body) + self.noise_arr
        self.points = pts
        self.X = torch.tensor(pts.reshape(n, -1), dtype=torch.float32)
        rg = np.sqrt(((pts - pts.mean(1, keepdims=True)) ** 2).sum(-1).mean(1))
        self.rg_stats = (rg.mean(), rg.std())
        self.Y: Dict[str, torch.Tensor] = {
            "chirality": torch.tensor((hand > 0).astype(np.int64)),
            "shape": torch.tensor(shape.astype(np.int64)),
            "rg": torch.tensor((rg - rg.mean()) / rg.std(), dtype=torch.float32),
            "axis": torch.tensor(R[:, :, 2], dtype=torch.float32),
        }
        self.R, self.hand = R, hand

    def perturbed(self, kind: str, amount: float = 0.3, seed: int = 0) -> torch.Tensor:
        """Inputs after changing one generative factor:
        rotation  extra rotation about a random body axis by `amount` rad (changes only axis)
        mirror    body-frame x -> -x (flips only chirality)
        scale     scale by (1 + amount) (changes only rg)"""
        rng = np.random.default_rng(seed)
        body, R = self.body.copy(), self.R.copy()
        if kind == "rotation":
            ax = rng.normal(size=(len(R), 3))
            ax /= np.linalg.norm(ax, axis=1, keepdims=True)
            K = np.zeros((len(R), 3, 3))
            K[:, 0, 1], K[:, 0, 2], K[:, 1, 2] = -ax[:, 2], ax[:, 1], -ax[:, 0]
            K = K - K.transpose(0, 2, 1)
            Rs = np.eye(3) + np.sin(amount) * K + (1 - np.cos(amount)) * K @ K
            R = R @ Rs
        elif kind == "mirror":
            body[:, :, 0] *= -1
        elif kind == "scale":
            body = body * (1 + amount)
        pts = np.einsum("nij,npj->npi", R, body) + self.noise_arr
        return torch.tensor(pts.reshape(len(R), -1), dtype=torch.float32)

    @staticmethod
    def triple_product_feature(pts: np.ndarray) -> np.ndarray:
        """Hand-crafted degree-3 chirality feature, for reference probes."""
        d = np.diff(pts, axis=1)
        return np.einsum("nij,nij->n", np.cross(d[:, :-2], d[:, 1:-1]), d[:, 2:])
