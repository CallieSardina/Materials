"""Small finite groups used in the experiments."""
from __future__ import annotations

import numpy as np

from .finite import FiniteGroup, from_generators


def _rot2(theta: float) -> np.ndarray:
    c, s = np.cos(theta), np.sin(theta)
    return np.array([[c, -s], [s, c]])


def cyclic(n: int) -> FiniteGroup:
    r = tuple((i + 1) % n for i in range(n))
    return from_generators(f"Z{n}", [r], {"o2": [_rot2(2 * np.pi / n)]}, ["r"])


def dihedral(n: int) -> FiniteGroup:
    """D_n of order 2n acting on the vertices of a regular n-gon.  Carries the 2D
    orthogonal representation ``"o2"`` (r = rotation by 2pi/n, s = reflection in the x-axis),
    so that ``det(o2[g])`` is the handedness of the note's D4 example."""
    r = tuple((i + 1) % n for i in range(n))
    s = tuple((-i) % n for i in range(n))
    return from_generators(f"D{n}", [r, s], {"o2": [_rot2(2 * np.pi / n), np.diag([1.0, -1.0])]}, ["r", "s"])


def symmetric(n: int) -> FiniteGroup:
    t = tuple([1, 0] + list(range(2, n)))
    c = tuple((i + 1) % n for i in range(n))
    return from_generators(f"S{n}", [t, c], None, ["t", "c"])


def alternating(n: int) -> FiniteGroup:
    assert n >= 3
    gens = []
    for k in range(n - 2):  # 3-cycles (k, k+1, k+2) generate A_n
        p = list(range(n))
        p[k], p[k + 1], p[k + 2] = k + 1, k + 2, k
        gens.append(tuple(p))
    return from_generators(f"A{n}", gens, None, [f"a{k}" for k in range(len(gens))])


def quaternion() -> FiniteGroup:
    """Q8 via its left-regular permutation representation, built from quaternion products."""
    def qmul(a, b):
        a0, a1, a2, a3 = a
        b0, b1, b2, b3 = b
        return (a0 * b0 - a1 * b1 - a2 * b2 - a3 * b3, a0 * b1 + a1 * b0 + a2 * b3 - a3 * b2,
                a0 * b2 - a1 * b3 + a2 * b0 + a3 * b1, a0 * b3 + a1 * b2 - a2 * b1 + a3 * b0)
    units = []
    for k in range(4):
        for s in (1, -1):
            v = [0, 0, 0, 0]
            v[k] = s
            units.append(tuple(v))
    idx = {u: n for n, u in enumerate(units)}
    qi, qj = (0, 1, 0, 0), (0, 0, 1, 0)
    pi = tuple(idx[qmul(qi, u)] for u in units)
    pj = tuple(idx[qmul(qj, u)] for u in units)
    G = from_generators("Q8", [pi, pj], None, ["i", "j"])
    assert G.order == 8
    return G


def _cyc_to_perm(cycles, n):
    p = list(range(n))
    for c in cycles:
        for a, b in zip(c, c[1:] + c[:1]):
            p[a] = b
    return tuple(p)


def direct_product(G: FiniteGroup, H: FiniteGroup) -> FiniteGroup:
    n, m = len(G.elements[0]), len(H.elements[0])
    gens = []
    for gi in G.gen_indices:
        gens.append(tuple(G.elements[gi]) + tuple(range(n, n + m)))
    for hi in H.gen_indices:
        gens.append(tuple(range(n)) + tuple(x + n for x in H.elements[hi]))
    return from_generators(f"{G.name}x{H.name}", gens, None, [f"g{k}" for k in range(len(gens))])


def get_group(name: str) -> FiniteGroup:
    """Parse names like 'D4', 'S3', 'S4', 'A4', 'Z6', 'Q8', 'Z2xZ4'."""
    if "x" in name:
        a, b = name.split("x", 1)
        return direct_product(get_group(a), get_group(b))
    kind, n = name[0], name[1:]
    if name == "Q8":
        return quaternion()
    n = int(n)
    return {"Z": cyclic, "D": dihedral, "S": symmetric, "A": alternating}[kind](n)
