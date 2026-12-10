"""Exactness checks for the theory-exact mode."""
import numpy as np
import pytest

from talq.data.finite_group import GroupTask
from talq.groups.catalog import dihedral, get_group
from talq.groups.finite import normalizer
from talq.theory.core import GroupInputs, LayerSpec, build_layer, features_at_identity, quotient_view, select_subgroup
from talq.theory.diagnostics import defects, on_G, predicted_right_symmetries, readout_rank


@pytest.mark.parametrize("rep", ["regular", "perm"])
def test_known_action_and_orbit_table(rep):
    G = get_group("S4")
    inp = GroupInputs(G, rep=rep, noise=0.1)
    X, g, th = inp.sample(50)
    Z = inp.right_orbit(X)
    clean = inp.make(G.mul[g, 5], th)                       # x(g h) without noise
    noise_moved = Z[:, 5] - clean
    assert np.allclose(np.linalg.norm(noise_moved[:, : inp.m], axis=1),
                       np.linalg.norm(X[:, : inp.m] - inp.make(g, th)[:, : inp.m], axis=1))


def test_views_exactly_invariant_and_injective():
    G = get_group("S4")
    inp = GroupInputs(G, noise=0.3)
    Z = inp.right_orbit(inp.sample(40)[0])
    for H in G.all_subgroups():
        V = quotient_view(G, Z, H)
        for h in H:
            assert np.allclose(V[:, G.mul[:, h]], V)           # right-H invariant
    Zg = inp.grid(4)
    for H in G.all_subgroups():
        assert readout_rank(on_G(quotient_view(G, Zg, H))) == G.order // len(H)   # exactly G/H


def test_left_action_preserved_and_right_symmetry_is_normalizer():
    G = get_group("S4")
    inp = GroupInputs(G, noise=0.0)
    Zg = inp.grid(6)
    subs = G.all_subgroups()
    rng = np.random.default_rng(0)
    for _ in range(6):
        Hs = [subs[i] for i in rng.integers(1, len(subs) - 1, size=2)]
        Z1, _ = build_layer(G, Zg, LayerSpec(Hs, interactions=True))
        left = defects(G, Z1, "left")
        right = defects(G, Z1, "right")
        assert left.max() < 1e-8
        pred = predicted_right_symmetries(G, Hs)
        for a in range(G.order):
            assert (right[a] < 1e-8) == (a in pred), (a, right[a])


def test_selection_recovers_stabilizer():
    G = get_group("S4")
    inp = GroupInputs(G, noise=0.2)
    X, g, _ = inp.sample(3000, seed=0)
    Xv, gv, _ = inp.sample(1000, seed=1)
    Z, Zv = inp.right_orbit(X), inp.right_orbit(Xv)
    subs = G.all_subgroups()
    for K in [subs[3], subs[12], subs[20]]:
        t = GroupTask("t", "coset", K)
        lab = t.labels_on_G(G)
        sel = select_subgroup(G, Z, lab[g], Zv, lab[gv], "class", subs)
        assert sel.subgroup == K
