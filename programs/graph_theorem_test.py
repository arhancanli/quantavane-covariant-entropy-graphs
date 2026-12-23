# Test in integers of the graph statement behind Theorem 1 (Sections 3.4 and 3.5 of the paper).
# The current is a finite sum of atoms: geodesics of the surface with whole numbers as weights. All masses are then whole numbers.
# Side 1: for every set J of boundary regions, the least mass crossed by a multicurve that bounds a region with J (enumeration of curves).
# Side 2: the minimum cut for J in the graph of cells of the minimising curves of all J together.
# The two numbers must agree for every J. Surfaces: disc, annulus, sphere with three holes, torus with one hole.
# Two controls with a wrong graph. 'order': the cells along each atom come in a random order. It must give wrong cuts in some
# configurations, counted over all surfaces (on the sphere with three holes it does so only seldom). 'jump': each atom goes directly
# from its first cell to its last one. It must give wrong cuts in some configurations on every surface.
# Usage: python3 graph_theorem_test.py [number of configurations for each surface]
import math
import sys
from collections import defaultdict

import numpy as np
from curves import Surface, Curves, Cells, act, hits, kp, best, min_cut, PI


def ang(x):
    return math.atan2(1.0, x) % PI            # the real number x as a line spanned by (x,1)


def schottky(kind, rng):
    """Random fundamental domain with 0, 2 or 4 sides; the pairing decides the topology."""
    k = {'disc': 0, 'annulus': 2, 'three holes': 4, 'torus': 4}[kind]
    x, d = 0.0, []
    for _ in range(k):
        r = rng.uniform(0.6, 1.6)
        x += r + rng.uniform(0.25, 0.9)
        d.append((x, r))
        x += r
    pairing = {0: [], 2: [(0, 1)], 4: [(0, 1), (2, 3)] if kind == 'three holes' else [(0, 2), (1, 3)]}[k]
    pairs = []
    for i, j in pairing:
        (c1, r1), (c2, r2) = d[i], d[j]
        g = np.array([[c2, -c1 * c2 - r1 * r2], [1.0, -c1]]) / math.sqrt(r1 * r2)
        # increasing x is decreasing angle, so the arc of the disc runs from its right end to its left end
        pairs.append(((ang(c1 + r1), ang(c1 - r1)), (ang(c2 + r2), ang(c2 - r2)), g))
    S = Surface(pairs)
    if k == 0:
        return S, []
    m = S.move
    if k == 2:
        return S, [m[0]]
    a, b, A, B = m[0], m[2], m[1], m[3]
    if kind == 'three holes':
        return S, [a, b, a @ b, a @ B]
    curves = [a @ b @ A @ B]                              # parallel to the boundary
    for p, q in ((1, 0), (0, 1), (1, 1), (2, 1), (1, 2), (3, 1), (1, 3), (3, 2), (2, 3), (4, 1), (1, 4)):
        for y in ((b, B) if p and q else (b,)):           # one simple closed curve for every slope p/q
            m = np.eye(2)
            for k in range(p + q):
                m = m @ (a if (k * q) % (p + q) < p else y)
            curves.append(m)
    return S, curves


def free_point(S, rng):
    while True:
        x = rng.uniform(0, PI)
        if S.arc_of(x) is None:
            return x


def trial(kind, npts, natoms, rng, control=None):
    """One random configuration. Returns (wrong cuts, sets J, crossing pairs, sets with a closed curve), or None if it cannot be used."""
    S, closed = schottky(kind, rng)
    pts = sorted(free_point(S, rng) for _ in range(npts))
    reg, nb = S.regions(pts)
    if len(reg) < 2 or len(reg) > 6:
        return None
    C = Curves(S, pts, closed, 6 if kind == 'annulus' else 4)
    W = S.words(2)
    atoms = []
    for _ in range(natoms):
        u, v = free_point(S, rng), act(W[rng.integers(len(W))][1], free_point(S, rng))
        if abs(math.sin(u - v)) > 1e-4:
            atoms.append((S.trace(u, v), int(rng.integers(1, 5))))
    cost = np.zeros(len(C.items), int)
    for lifts, w in atoms:                    # number of crossings of the atom with every candidate curve, inside the domain
        for s, t, i, o, _, _ in lifts:
            np.add.at(cost, C.own, w * hits(S, s, t, i, o, C.s, C.t)[0])
    P = C.parities(reg)
    R = len(reg)
    Js = [frozenset(r for r in range(1, R) if mask >> (r - 1) & 1) for mask in range(1, 1 << (R - 1))]
    sol = {J: best(C, P, cost, nb, J, R) for J in Js}
    if any(sol[J][1] is None for J in Js):
        return None
    chosen = sorted({k for J in Js for k in sol[J][1]})
    G = Cells(C, chosen, reg)
    edges = defaultdict(float)
    for lifts, w in atoms:
        path = []
        for s, t, i, o, _, _ in lifts:
            ok, par, a, b = hits(S, s, t, i, o, G.s, G.t)
            ev = np.concatenate([[a], np.sort(par[ok]), [b]])
            path += [G.find(G.name(kp(s) + (x + y) / 2 * (kp(t) - kp(s)))) for x, y in zip(ev[:-1], ev[1:])]
        if control == 'order' and len(path) > 3:
            path = [path[0]] + [path[1 + k] for k in rng.permutation(len(path) - 2)] + [path[-1]]
        elif control == 'jump':
            path = [path[0], path[-1]]
        for x, y in zip(path[:-1], path[1:]):
            if x != y:
                edges[tuple(sorted((x, y)))] += w
    term = [G.find(x) for x in G.term]
    bad = 0
    for J in Js:
        cut = min_cut(edges, {term[r] for r in J}, {term[r] for r in range(R) if r not in J})
        bad += int(round(cut)) != int(sol[J][0])
    cross = sum(bool(C.meets[a, b]) for a in chosen for b in chosen if a < b)
    loops = sum(any(C.items[k][0] == 'closed' for k in sol[J][1]) for J in Js)
    return bad, len(Js), cross, loops


def main():
    rng, rng_jump = np.random.default_rng(20261223), np.random.default_rng(20261224)
    plan = [('disc', (4, 5, 6)), ('annulus', (2, 3, 4)), ('three holes', (2, 3, 4, 5)), ('torus', (2, 3, 4, 5))]
    per = int(sys.argv[1]) if len(sys.argv) > 1 else 20
    good, order_total = True, 0
    for kind, sizes in plan:
        tests = sets = bad = cross = loops = 0
        while tests < per:
            r = trial(kind, int(rng.choice(sizes)), int(rng.integers(6, 20)), rng)
            if r is None:
                continue
            tests += 1
            bad += r[0]
            sets += r[1]
            cross += r[2]
            loops += r[3]
        wrong = {}
        for control, g in (('order', rng), ('jump', rng_jump)):
            wrong[control] = done = 0
            while done < per // 2:
                r = trial(kind, int(g.choice(sizes)), int(g.integers(6, 20)), g, control)
                if r is not None:
                    done += 1
                    wrong[control] += r[0] > 0
        print(f'{kind:12s} configurations {tests:3d}, sets J {sets:4d}, disagreements {bad}; crossing pairs of minimisers {cross:4d}, '
              f'sets with a closed curve in the minimiser {loops:3d}; controls wrong: '
              f'order {wrong["order"]} of {per // 2}, jump {wrong["jump"]} of {per // 2}', flush=True)
        good &= bad == 0 and wrong['jump'] > 0
        order_total += wrong['order']
    print('RESULT ALL CHECKS PASSED' if good and order_total > 0 else 'RESULT a check FAILED')


if __name__ == '__main__':
    main()
