"""Loss terms (design doc, Objectives)."""
from __future__ import annotations

from dataclasses import dataclass
from typing import Callable, Dict, Optional

import torch
import torch.nn.functional as F


@dataclass
class TaskSpec:
    name: str
    kind: str        # "class" | "regress" | "circular"
    out_dim: int     # n_classes, n_targets, or 2 for circular

    @staticmethod
    def make(name, kind, n=None):
        if kind == "class":
            return TaskSpec(name, kind, int(n))
        if kind == "circular":
            return TaskSpec(name, kind, 2)
        return TaskSpec(name, kind, int(n or 1))


def task_loss(pred: torch.Tensor, y: torch.Tensor, spec: TaskSpec) -> torch.Tensor:
    if spec.kind == "class":
        return F.cross_entropy(pred, y.long())
    if spec.kind == "circular":  # y = angle in radians
        tgt = torch.stack([torch.cos(y), torch.sin(y)], -1)
        return F.mse_loss(pred, tgt)
    return F.mse_loss(pred, y.float().reshape(pred.shape))


@torch.no_grad()
def task_metric(pred: torch.Tensor, y: torch.Tensor, spec: TaskSpec) -> float:
    """Accuracy for class tasks; R^2 for regression; R^2 on (cos, sin) for circular."""
    if spec.kind == "class":
        return float((pred.argmax(-1) == y.long()).float().mean())
    if spec.kind == "circular":
        tgt = torch.stack([torch.cos(y), torch.sin(y)], -1)
    else:
        tgt = y.float().reshape(pred.shape)
    ss_res = (pred - tgt).pow(2).sum()
    ss_tot = (tgt - tgt.mean(0)).pow(2).sum().clamp_min(1e-12)
    return float(1 - ss_res / ss_tot)


def _pdist2(x, y):
    return (x.pow(2).sum(-1)[:, None] + y.pow(2).sum(-1)[None] - 2 * x @ y.T).clamp_min(0)


def mmd2(x: torch.Tensor, y: torch.Tensor, scales=(0.5, 1.0, 2.0), max_n: int = 256) -> torch.Tensor:
    """Multi-scale RBF MMD^2 (biased V-statistic), bandwidth from the median heuristic on x."""
    if x.shape[0] > max_n:
        idx = torch.randperm(x.shape[0], device=x.device)[:max_n]
        x, y = x[idx], y[idx]
    dxx, dyy, dxy = _pdist2(x, x), _pdist2(y, y), _pdist2(x, y)
    with torch.no_grad():
        med = dxx[dxx > 0].median() if (dxx > 0).any() else torch.tensor(1.0, device=x.device)
    out = 0
    for s in scales:
        bw = med * s
        out = out + torch.exp(-dxx / bw).mean() + torch.exp(-dyy / bw).mean() - 2 * torch.exp(-dxy / bw).mean()
    return out / len(scales)


def relative_chamfer(z: torch.Tensor, hz: torch.Tensor, max_n: int = 512) -> torch.Tensor:
    """E min_{z' in data} ||h z - z'||^2  /  E ||h z - z||^2.

    The data themselves are the reference set (z included), so the value is <= 1, equals ~1 for
    any transformation that is not a symmetry of the point cloud (however small), and approaches
    0 only when h maps data points onto other data points.  Normalizing by the displacement
    follows the note: a defect is only meaningful relative to how far the action moves points."""
    ref = z
    if ref.shape[0] > max_n:
        ref = ref[torch.randperm(ref.shape[0], device=ref.device)[:max_n]]
    nn_d = _pdist2(hz, ref).min(1).values
    disp = (hz - z).pow(2).sum(-1)
    return nn_d.mean() / disp.mean().clamp_min(1e-8)


def sliced_w2(x: torch.Tensor, y: torch.Tensor, n_proj: int = 64) -> torch.Tensor:
    """Sliced 2-Wasserstein^2 between two equal-size samples (random unit directions)."""
    P = torch.randn(x.shape[1], n_proj, device=x.device)
    P = P / P.norm(dim=0, keepdim=True)
    xp, _ = torch.sort(x @ P, dim=0)
    yp, _ = torch.sort(y @ P, dim=0)
    return (xp - yp).pow(2).mean()


def relative_swd(z: torch.Tensor, hz: torch.Tensor, n_proj: int = 64) -> torch.Tensor:
    """Sliced-Wasserstein distance between data and transformed data, relative to the mean
    squared displacement along a random direction.  ~0 for an exact symmetry, O(1) otherwise."""
    disp = (hz - z).pow(2).sum(-1).mean() / z.shape[1]
    return sliced_w2(z, hz, n_proj) / disp.clamp_min(1e-8)


def dist_loss(gen, zt: torch.Tensor, kind: str = "swd") -> torch.Tensor:
    """Distributional symmetry: the group should map the layer's data to itself.
    'chamfer': relative Chamfer defect (strong, local, scale-free; see relative_chamfer);
    'mmd': match the two distributions globally (weak in high dimension).
    z is detached so only the generator receives gradient."""
    z = zt.detach()
    hz = gen.apply_random(z)
    if kind == "mmd":
        return mmd2(z, hz)
    if kind == "swd":
        return relative_swd(z, hz)
    return relative_chamfer(z, hz)


def orbit_fraction(gen, zt: torch.Tensor, Winv: torch.Tensor = None) -> torch.Tensor:
    """Share of variance moved by the group, E||h z - z||^2 / (2 E||z||^2), in [0, 1].
    The trainer maximizes it (nontriviality / compression).

    With Winv (the inverse whitening matrix) the displacement is measured in the ORIGINAL
    metric.  This matters: in whitened coordinates every 2k-plane carries exactly 2k/d of the
    variance, so the whitened fraction is constant and gives no signal."""
    z = zt.detach()
    if Winv is None:
        return gen.displacement(z).mean() / (2 * z.pow(2).sum(-1).mean().clamp_min(1e-12))
    hz = gen.apply_random(z)
    num = ((hz - z) @ Winv).pow(2).sum(-1).mean()
    den = 2 * (z @ Winv).pow(2).sum(-1).mean().clamp_min(1e-12)
    # unbiased for uniform phases (E cos = 0): a single random element per row estimates it
    return num / den


def model_invariance_loss(tail: Callable, gen, zt: torch.Tensor, unwhiten: Callable, spec: TaskSpec) -> torch.Tensor:
    """Post-hoc (GLIDE factual) criterion: the frozen downstream computation for a task is
    unchanged by the generator.  tail maps an un-whitened latent to the task output."""
    z = zt.detach()
    base = tail(unwhiten(z)).detach()
    moved = tail(unwhiten(gen.apply_random(z)))
    if spec.kind == "class":
        return F.kl_div(F.log_softmax(moved, -1), F.softmax(base, -1), reduction="batchmean")
    return F.mse_loss(moved, base)


def struct_loss(z_of_tx: torch.Tensor, z_of_x: torch.Tensor, rho: torch.Tensor) -> torch.Tensor:
    """Structural symmetry (only when an input action T_g is known): ||z(T_g x) - rho(g) z(x)||^2."""
    return (z_of_tx - torch.einsum("nij,nj->ni", rho, z_of_x)).pow(2).sum(-1).mean()
