"""Analytic checks: every closed-form claim of the Symmetry Evolution note that the
evaluation code relies on is reproduced here before anything learned is measured."""
import numpy as np
import pytest

from talq.groups.catalog import get_group, dihedral, symmetric
from talq.groups import harmonic as hm
from talq.eval.bounds import composition_bound, bayes_optimal_accuracy, composition_targets


@pytest.mark.parametrize("name,order", [("Z6", 6), ("D4", 8), ("D6", 12), ("S3", 6), ("S4", 24), ("A4", 12),
                                        ("Q8", 8), ("Z2xZ4", 8)])
def test_orders_and_reps(name, order):
    G = get_group(name)
    assert G.order == order
    for key, R in G.reps.items():  # homomorphism check
        for a in range(order):
            for b in range(order):
                assert np.allclose(R[a] @ R[b], R[G.mul[a, b]])


def test_subgroup_counts():
    assert len(get_group("S3").all_subgroups()) == 6
    assert len(get_group("D4").all_subgroups()) == 10
    assert len(get_group("S4").all_subgroups()) == 30
    assert len(get_group("Q8").all_subgroups()) == 6


def _s3_reflections():
    G = symmetric(3)
    t01 = G.index[(1, 0, 2)]
    t02 = G.index[(2, 1, 0)]
    return G, G.closure([t01]), G.closure([t02])


def test_s3_overlap_spectrum():
    """P1 + P2 for <(12)>, <(13)> has spectrum {2, 3/2, 3/2, 1/2, 1/2, 0} (note, section 2)."""
    G, H1, H2 = _s3_reflections()
    T = hm.quotient_projector(G, H1) + hm.quotient_projector(G, H2)
    ev = np.sort(np.linalg.eigvalsh(T))[::-1]
    assert np.allclose(ev, [2, 1.5, 1.5, 0.5, 0.5, 0], atol=1e-10)
    # eq. (2) with cos(theta) = 1/2 gives the same pair
    lp, lm = hm.eq2_eigenvalues(1, 1, np.pi / 3)
    assert np.isclose(lp, 1.5) and np.isclose(lm, 0.5)
    # principal angles between the invariant spaces: 0 (constants) and 60 degrees
    ang = hm.principal_angles(hm.range_basis(hm.quotient_projector(G, H1)), hm.range_basis(hm.quotient_projector(G, H2)))
    assert np.allclose(np.degrees(ang), [0, 60, 60], atol=1e-6)
    # zero eigenvalue lives on the sign representation
    comps = hm.isotypic_decomposition(G)
    sign = [c for c in comps if c.dim == 1 and c.label != "trivial"][0]
    assert np.allclose(T @ sign.basis, 0, atol=1e-10)


def test_lemma2_commuting_projectors_S4():
    """P1 P2 = P2 P1 iff H1 H2 is a subgroup; then principal angles are 0 or pi/2."""
    G = get_group("S4")
    subs = G.all_subgroups()
    rng = np.random.default_rng(0)
    pairs = [(subs[i], subs[j]) for i, j in rng.integers(0, len(subs), size=(120, 2))]
    for H1, H2 in pairs:
        P1, P2 = hm.quotient_projector(G, H1), hm.quotient_projector(G, H2)
        comm = hm.projectors_commute(P1, P2)
        prod = G.product_set(H1, H2)
        assert comm == G.is_subgroup(prod)
        if comm:
            assert np.allclose(P1 @ P2, hm.quotient_projector(G, prod))
            ang = hm.principal_angles(hm.range_basis(P1), hm.range_basis(P2))
            assert np.all(np.isclose(ang, 0, atol=1e-6) | np.isclose(ang, np.pi / 2, atol=1e-6))


def test_d4_views_permute():
    """The two D4 view stabilizers permute (H1 H2 = {e, s, sr^2, r^2})."""
    G = dihedral(4)
    o2 = G.reps["o2"]
    e1, e2 = np.array([1.0, 0]), np.array([0, 1.0])
    stab = lambda v: frozenset(g for g in range(8) if np.allclose(o2[g] @ v, v))
    H1, H2 = stab(e1), stab(e2)
    assert len(H1) == 2 and len(H2) == 2 and len(H1 & H2) == 1
    assert G.is_subgroup(G.product_set(H1, H2)) and len(G.product_set(H1, H2)) == 4


def test_d4_handedness_eigenvalue():
    """h = det(g) has eigenvalue 0 under k and k^q (q odd or 0) and 1/4 under k^q, q even >= 2."""
    G = dihedral(4)
    o2 = G.reps["o2"]
    u, v = o2[:, :, 0], o2[:, :, 1]               # g e1, g e2
    k = 0.5 * (u @ u.T + v @ v.T)
    assert np.allclose(np.diag(k), 1)
    h = np.array([np.linalg.det(o2[g]) for g in range(8)])
    for q in range(0, 7):
        lam = hm.kernel_operator_eigenvalue(k ** q, h)
        Kq = k ** q
        assert np.allclose(Kq @ h / 8, lam * h, atol=1e-10)   # h is an eigenfunction
        expected = 0.25 if (q >= 2 and q % 2 == 0) else 0.0
        assert np.isclose(lam, expected, atol=1e-10), (q, lam)
    # lifted kernel: eigenvalue (1/4) sum_{q even >= 2} a_q
    a = [0.3, 0.5, 0.2, 0.1, 0.05]
    lam = hm.kernel_operator_eigenvalue(hm.polynomial_lift(k, a), h)
    assert np.isclose(lam, 0.25 * (a[2] + a[4]))


def test_d4_handedness_accessibility_degree():
    """Handedness is orthogonal to functions of either view and has accessibility degree 2."""
    G = dihedral(4)
    o2 = G.reps["o2"]
    u, v = o2[:, :, 0], o2[:, :, 1]
    h = np.array([np.linalg.det(o2[g]) for g in range(8)])
    comps = hm.isotypic_decomposition(G)
    # functions of u alone (u takes 4 values): one-hot of the value
    for view in (u, v):
        vals = np.unique(np.round(view, 6), axis=0)
        onehot = np.array([[np.allclose(view[g], val) for val in vals] for g in range(8)], float)
        B = hm.function_space_basis(onehot)
        assert np.allclose(B.T @ h, 0, atol=1e-10)
    B = hm.function_space_basis(np.concatenate([u, v], 1))
    degs = hm.accessibility_degrees(B, comps)
    hb = h / np.linalg.norm(h)
    h_comp = max(comps, key=lambda c: np.sum((c.basis.T @ hb) ** 2))
    assert degs[h_comp.label] == 2
    # degree 2 saturates L^2(G)
    assert hm.product_space(B, 2).shape[1] == 8


def test_isotypic_dims_sum_of_squares():
    for name in ["S3", "D4", "S4", "A4", "Q8"]:
        G = get_group(name)
        comps = hm.isotypic_decomposition(G)
        assert sum(c.dim for c in comps) == G.order
        assert comps[0].label == "trivial"


def test_prop1_joint_information():
    """Joint code of injective quotient features distinguishes exactly G / (∩ H_i)."""
    G = get_group("S4")
    subs = G.all_subgroups()
    rng = np.random.default_rng(1)
    for _ in range(40):
        Hs = [subs[i] for i in rng.integers(1, len(subs), size=3)]
        codes = np.stack([G.right_coset_labels(H) for H in Hs], 1)
        H_eff = frozenset.intersection(*Hs)
        for g in range(G.order):
            for g2 in range(G.order):
                same = np.array_equal(codes[g], codes[g2])
                assert same == (int(G.mul[G.inv[g], g2]) in H_eff)


def test_composition_bound():
    G = get_group("S4")
    subs = G.all_subgroups()
    rng = np.random.default_rng(2)
    for _ in range(60):
        H_eff = subs[rng.integers(0, len(subs))]
        K = subs[rng.integers(0, len(subs))]
        a = int(rng.integers(0, G.order))
        code = G.right_coset_labels(H_eff)
        tgt = composition_targets(G, a, K)
        assert np.isclose(bayes_optimal_accuracy(G, code, tgt), composition_bound(G, H_eff, a, K))
