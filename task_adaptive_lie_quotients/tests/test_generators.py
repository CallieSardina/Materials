"""Invariance, group-law and gradient checks for generators, quotients and layers."""
import math

import pytest
import torch

from talq.generators.param import make_generator
from talq.generators.quotient import make_quotient
from talq.layers.qsl import QSL, ViewSpec
from talq.layers.whitening import RunningWhitening
from talq.losses import TaskSpec, mmd2
from talq.models.talq import TALQNet, TALQAdapter
from talq.models.trunk import MLPStem
from talq.train import TrainConfig, train

torch.manual_seed(0)
D = 12


@pytest.mark.parametrize("kind,quot", [("toral", "polynomial"), ("torus", "polynomial"), ("involution", "polynomial"),
                                       ("cyclic", "reynolds"), ("involution", "reynolds"), ("toral", "reynolds")])
def test_quotient_invariance(kind, quot):
    gen = make_generator(kind, D, k=2, n=4)
    q = make_quotient(quot, gen, n_samples=16).eval()
    z = torch.randn(64, D)
    for _ in range(3):
        hz = gen.apply_random(z)
        if kind == "toral" and quot == "reynolds":
            # Monte Carlo average over a fixed phase grid is invariant only for grid-aligned elements
            th = torch.full((64, 1), 2 * math.pi * 3 / 16)
            hz = gen.act(z, th)
        assert torch.allclose(q(hz), q(z), atol=1e-4)


@pytest.mark.parametrize("kind", ["toral", "torus", "cyclic", "involution", "dense"])
def test_orthogonal_and_displacement(kind):
    gen = make_generator(kind, D, k=2, n=3)
    z = torch.randn(256, D)
    hz = gen.apply_random(z)
    assert torch.allclose(hz.norm(dim=1), z.norm(dim=1), atol=1e-4)  # orthogonal action
    # closed-form displacement matches Monte Carlo
    mc = torch.stack([(gen.apply_random(z) - z).pow(2).sum(-1) for _ in range(400)]).mean(0)
    assert torch.allclose(gen.displacement(z).mean(), mc.mean(), rtol=0.08)


def test_toral_matrix_matches_action():
    gen = make_generator("toral", D, k=3)
    z = torch.randn(5, D)
    s = 0.7
    A = gen.matrix()
    assert torch.allclose(A, -A.T, atol=1e-6)
    exp = torch.linalg.matrix_exp(s * A)
    assert torch.allclose(z @ exp.T, gen.act(z, torch.full((5, 1), s)), atol=1e-5)


def test_cyclic_order():
    gen = make_generator("cyclic", D, k=2, n=5)
    z = torch.randn(4, D)
    orb = gen.orbit(z)
    assert orb.shape[0] == 5
    step = torch.full((4, 1), 2 * math.pi / 5)
    w = z
    for _ in range(5):
        w = gen.act(w, step)
    assert torch.allclose(w, z, atol=1e-5)


def test_u1_invariants_complete_on_orbits():
    """Two points with equal u1 invariants lie on the same orbit."""
    gen = make_generator("toral", D, k=2)
    z = torch.randn(1, D)
    th = torch.tensor([[1.234]])
    z2 = gen.act(z, th)
    assert torch.allclose(gen.invariants(z), gen.invariants(z2), atol=1e-5)
    z3 = z.clone()
    U, V = gen.frame()
    z3 = z3 + 0.5 * U[:, 0]  # move off the orbit
    assert not torch.allclose(gen.invariants(z), gen.invariants(z3), atol=1e-3)


def test_gradients_flow():
    specs = [ViewSpec("a", "toral", {"k": 2}), ViewSpec("b", "involution", {"k": 2}), ViewSpec("c", "cyclic", {"k": 2, "n": 3})]
    qsl = QSL(D, D, specs, view_dim=8)
    z = torch.randn(32, D, requires_grad=True)
    out = qsl(z)
    out["z_next"].sum().backward()
    for v in qsl.bank.views:
        assert v.gen.M.grad is not None and v.gen.M.grad.abs().sum() > 0
    assert z.grad.abs().sum() > 0


def test_whitening():
    w = RunningWhitening(D, momentum=1.0)
    A = torch.randn(D, D)
    z = torch.randn(4000, D) @ A + 3
    w.shrinkage = 0.0
    w.fit(z)
    zt = w(z)
    assert torch.allclose(torch.cov(zt.T), torch.eye(D), atol=0.05)
    assert torch.allclose(w.inverse(zt), z, atol=1e-3)


def test_mmd_detects_shift():
    x = torch.randn(256, 4)
    assert mmd2(x, x + 2) > 10 * mmd2(x, torch.randn(256, 4))


def test_end_to_end_smoke():
    tasks = [TaskSpec.make("c", "class", 3), TaskSpec.make("r", "regress")]
    X = torch.randn(512, 10)
    Y = {"c": (X[:, 0] > 0).long() + (X[:, 1] > 0).long(), "r": X[:, 2:3].sum(1)}
    model = TALQNet(MLPStem(10, 16), 16, 2, tasks, ViewSpec("t", "toral", {"k": 2}), n_free=1, view_dim=8)
    res = train(model, X, Y, tasks, TrainConfig(steps=60, eval_every=30, log=False), X, Y)
    assert res["history"][-1]["val"]["c"] > 0.5
    ad = TALQAdapter([10, 10], tasks, ViewSpec("t", "involution", {"k": 2}), view_dim=8)
    ad.fit_whitening([X, X])
    res = train(ad, [X, X], Y, tasks, TrainConfig(steps=60, eval_every=30, log=False), [X, X], Y)
    assert res["history"][-1]["val"]["c"] > 0.5


def test_finite_order_generator():
    gen = make_generator("finite", D, n=4)
    # drive it to an exact order-4 rotation and check the Reynolds quotient is invariant
    with torch.no_grad():
        Q, _ = torch.linalg.qr(torch.randn(D, D))
        J = torch.zeros(D, D)
        for i in range(0, 8, 2):
            J[i, i + 1], J[i + 1, i] = -math.pi / 2, math.pi / 2
        gen.M.copy_(Q @ J @ Q.T)
    assert gen.regularizer() < 1e-8
    q = make_quotient("reynolds", gen).eval()
    z = torch.randn(32, D)
    assert torch.allclose(q(gen.apply_random(z)), q(z), atol=1e-4)
