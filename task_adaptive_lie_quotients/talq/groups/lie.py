"""Lie-algebra utilities on so(d) (torch)."""
from __future__ import annotations

import torch


def skew(M: torch.Tensor) -> torch.Tensor:
    return 0.5 * (M - M.transpose(-1, -2))


def commutator(A: torch.Tensor, B: torch.Tensor) -> torch.Tensor:
    return A @ B - B @ A


def normalized_commutator(A: torch.Tensor, B: torch.Tensor, eps: float = 1e-12) -> torch.Tensor:
    """||[A,B]||_F / (||A||_F ||B||_F): 0 iff A, B commute."""
    return commutator(A, B).norm() / (A.norm() * B.norm() + eps)


def toral_generator(U: torch.Tensor, V: torch.Tensor, omega: torch.Tensor) -> torch.Tensor:
    """A = sum_k omega_k (v_k u_k^T - u_k v_k^T): exp(sA) rotates u_k toward v_k by omega_k s."""
    return (V * omega) @ U.T - (U * omega) @ V.T


def closure_residual(gens: torch.Tensor) -> torch.Tensor:
    """For generators (r, d, d): squared norm of the part of all commutators [A_a, A_b]
    outside span{A_c}, normalized. Zero iff the span is a Lie subalgebra."""
    r = gens.shape[0]
    if r < 2:
        return gens.new_zeros(())
    flat = gens.reshape(r, -1)
    Q, _ = torch.linalg.qr(flat.T)  # (d*d, r)
    res, cnt = gens.new_zeros(()), 0
    for a in range(r):
        for b in range(a + 1, r):
            c = commutator(gens[a], gens[b]).reshape(-1)
            out = c - Q @ (Q.T @ c)
            res = res + out.pow(2).sum() / (c.pow(2).sum() + 1e-12)
            cnt += 1
    return res / cnt
