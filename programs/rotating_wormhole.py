# The worked example of Section 4 of the paper: a rotating wormhole with three boundaries, given by explicit matrices.
# Regions: two intervals A, B on boundary 1, the whole boundaries 2 and 3 (C and D), and the rest O of boundary 1.
# The program computes the 15 entropies with Lemma 5, the graph of Section 3.4 with weights from the mean current (numerical
# integration), and the minimum cuts, and compares them. Units 4G = 1.
import math
import sys
from collections import defaultdict
import numpy as np
from curves import Surface, Curves, Cells, act, hits, inside, inv, kp, best, min_cut, PI

T = [-0.44, -0.16, 0.03, 0.33]                  # end points of A = (T0,T1) and B = (T2,T3): positions on boundary 1, circumference 1
DEL = 0.02                                      # half width of the small intervals around the end points
A = [np.array([[3, -1], [1, 0.]]), np.array([[5, -1], [1, 0.]])]              # left, right
B = [np.array([[0, -2], [1 / 2, 4]]), np.array([[0, -3], [1 / 3, 3]])]


def fix(m):
    """Fixed points at infinity (larger eigenvalue in modulus first) with eigenvectors."""
    tr, d = m[0][0] + m[1][1], m[0][0] * m[1][1] - m[0][1] * m[1][0]
    r = math.sqrt(tr * tr - 4 * d)
    out = []
    for ev in ((tr + r) / 2, (tr - r) / 2):
        v = np.array([m[0][1], ev - m[0][0]]) if abs(m[0][1]) > 1e-9 else np.array([ev - m[1][1], m[1][0]])
        out.append((abs(ev), v))
    out.sort(key=lambda e: -e[0])
    return [e[1] for e in out]


def angle(v):
    return math.atan2(v[1], v[0]) % PI


def length(m):
    return 2 * math.acosh(abs(m[0][0] + m[1][1]) / 2)


class Side:
    """One of the two surfaces: reflections in the three seams, their arcs, and the three boundary circles."""

    def __init__(self, a, b):
        c = a @ b - b @ a
        s2 = c / math.sqrt(-np.linalg.det(c))
        self.s = [a @ s2, s2, s2 @ b]                          # A = s1 s2, B = s2 s3, AB = s1 s3
        ends = [sorted(angle(v) for v in fix(m)) for m in self.s]
        self.J = []
        for k in range(3):                                     # the arc cut off by a seam that does not contain the other seams
            lo, hi = ends[k]
            other = ends[(k + 1) % 3][0]
            self.J.append((hi, lo) if inside(other, lo, hi) else (lo, hi))
        # boundary circles: between seams 2 and 1 (class A), 2 and 3 (class B), 3 and 1 (class AB)
        self.circ = [self.frame(a, 1, 0), self.frame(b, 1, 2), self.frame(a @ b, 2, 0)]

    def frame(self, g, i, j):
        """Vector v(t) on the line of the boundary point with position t; seam i is at 0, seam j at 1/2 or -1/2; v(t)^v(t') = (2/l) sinh(l(t'-t)/2)."""
        l, (p, m) = length(g), fix(g)
        for e in self.J[i]:
            for p, m in ((p, m), (m, p)):                      # direction in which the position grows
                al, be = np.linalg.solve(np.column_stack([p, m]), np.array([math.cos(e), math.sin(e)]))
                u = lambda t: angle(al * math.exp(l * t / 2) * p + be * math.exp(-l * t / 2) * m)
                if min(abs(math.sin(u(0.5) - f)) for f in self.J[j]) < 1e-9 and not any(inside(u(0.25), *J) for J in self.J):
                    n = 1 / math.sqrt(abs(al * be * (p[0] * m[1] - p[1] * m[0])) * l)
                    return l, al * n * p, be * n * m, inside(u(0.25), u(0), u(0.5))
        raise RuntimeError('seams do not fit')

    def point(self, c, t):
        l, p, m, _ = self.circ[c]
        return np.exp(np.multiply.outer(t, 1) * l / 2)[..., None] * p + np.exp(-np.multiply.outer(t, 1) * l / 2)[..., None] * m


L, R = Side(A[0], B[0]), Side(A[1], B[1])


def phi(x):
    """The boundary slice: equivariant homeomorphism from the left to the right circle, linear in the position on each boundary."""
    x = np.array(x, float) % PI
    shape, x = x.shape, x.ravel()
    log = []
    for _ in range(80):
        w = np.full(len(x), -1)
        for k in range(3):
            w[inside(x, *L.J[k])] = k
        if (w < 0).all():
            break
        for k in range(3):
            x = np.where(w == k, act(L.s[k], x), x)
        log.append(w)
    y = np.empty(len(x))
    for c in range(3):
        l, p, m, _ = L.circ[c]
        a0, a1 = angle(L.point(c, 0.0)), angle(L.point(c, 0.5))
        here = inside(x, a0, a1) if L.circ[c][3] else inside(x, a1, a0)
        v = np.stack([np.cos(x[here]), np.sin(x[here])])
        co = np.linalg.solve(np.column_stack([p, m]), v)
        t = np.log(np.abs(co[0] / co[1])) / l
        q = R.point(c, t)
        y[here] = np.arctan2(q[:, 1], q[:, 0]) % PI
    for w in reversed(log):
        for k in range(3):
            y = np.where(w == k, act(R.s[k], y), y)
    return y.reshape(shape)


def box(a, b, c, d):
    """Mean current of [a,b] x [c,d], formula (9) of the paper; a, b, c, d in cyclic order; arrays."""
    f = [np.stack(z) for z in ((a, phi(a)), (b, phi(b)), (c, phi(c)), (d, phi(d)))]
    lg = lambda u, v: np.log(np.abs(np.sin(u - v)))
    return 0.5 * (lg(f[0], f[2]) + lg(f[1], f[3]) - lg(f[1], f[2]) - lg(f[0], f[3])).sum(axis=0)


def weight(s, t, p1, p2, ext, n):
    """Mass of the pairs that cross the geodesic (s,t) between the points with chord parameters p1 < p2 (None = up to the end;
    then the small pairs at that end are left out). ext = (s-, s+, t-, t+)."""
    D = (t - s) % PI
    if ext and not inside(ext[1], s, t):                       # orientation: s, s+, t-, t, t+, s- in cyclic order
        ext = (ext[1], ext[0], ext[3], ext[2])
    ratio = lambda r: (s + np.arctan2(r * math.sin(D), 1 + r * math.cos(D)))
    sig = lambda u: math.log(abs(math.sin(u - s) / math.sin(t - u)))
    z1 = None if p1 is None else 0.5 * math.log(p1 / (1 - p1))
    z2 = None if p2 is None else 0.5 * math.log(p2 / (1 - p2))
    a = sig(ext[1]) if z1 is None else z1
    b = sig(ext[2]) if z2 is None else z2
    grid = np.linspace(a - 14, b + 14, n)
    if z1 is None:
        grid = np.sort(np.append(grid, a))
    if z2 is None:
        grid = np.sort(np.append(grid, b))
    u = np.concatenate([[s], ratio(np.exp(grid)), [t]])
    mid = np.concatenate([[grid[0] - 1], (grid[1:] + grid[:-1]) / 2, [grid[-1] + 1]])
    c = ratio(-np.exp(2 * z2 - mid)) if z2 is not None else np.where(mid > b, ext[3], t)
    d = ratio(-np.exp(2 * z1 - mid)) if z1 is not None else np.where(mid < a, ext[0], s)
    return float(box(u[:-1], u[1:], c, d).sum())


def main():
    n = int(sys.argv[1]) if len(sys.argv) > 1 else 1500
    good = True
    lens = [[length(m) for m in (A[k], B[k], A[k] @ B[k])] for k in (0, 1)]
    print('traces of A, B, AB   left', [round(float(np.trace(m)), 4) for m in (A[0], B[0], A[0] @ B[0])],
          ' right', [round(float(np.trace(m)), 4) for m in (A[1], B[1], A[1] @ B[1])])
    print('left lengths', np.round(lens[0], 4), 'right lengths', np.round(lens[1], 4), 'horizon entropies', np.round(np.mean(lens, axis=0), 4))
    # same marking and orientation: the ends of the axes of conjugates of A, B, AB have the same cyclic order on both sides
    W = [np.eye(2)] * 2, [A[0], A[1]], [B[0], B[1]], [inv(A[0]), inv(A[1])], [inv(B[0]), inv(B[1])]
    F = [[], []]
    for w in W:
        for k in (0, 1):
            for m in (A[k], B[k], A[k] @ B[k], B[k] @ A[k]):
                F[k] += [angle(w[k] @ v) for v in fix(m)]
    o = np.argsort(F[0])
    y = np.array(F[1])[o]
    y = y[np.concatenate([[True], np.diff(np.array(F[0])[o]) > 1e-9])]
    turns = int((np.diff(np.append(y, y[0])) < 0).sum())
    print('distinct axis ends compared', len(y), ', cyclic order the same on both sides:', turns == 1)
    good &= turns == 1
    x = np.sort(np.random.default_rng(1).uniform(0, PI, 4000))
    y = phi(x)
    good &= int((np.diff(np.append(y, y[0])) < 0).sum()) == 1
    # surface, points, regions
    s2 = L.s[1]
    J1, J3 = L.J[0], L.J[2]
    ref = lambda J: (float(act(s2, J[1])), float(act(s2, J[0])))
    S = Surface([(ref(J1), J1, A[0]), (ref(J3), J3, inv(B[0]))])
    v = [L.point(0, t) for t in T]
    yv = [R.point(0, t) for t in T]
    pts = [angle(q) for q in v]
    small = [(angle(L.point(0, t - DEL)), angle(L.point(0, t + DEL))) for t in T]
    reg, nb = S.regions(pts)
    closed = [A[0], B[0], A[0] @ B[0]]
    C = Curves(S, pts, closed, 4, small)
    # lengths of all candidate curves; the right matrix of an arc is found from the same word
    W = S.words(4)
    gen = [A[1], inv(A[1]), inv(B[1]), B[1]]
    right = {}
    for w, m in W:
        r = np.eye(2)
        for k in w:
            r = r @ gen[k]
        right[m.tobytes()] = r
    wedge = lambda a, b: abs(a[0] * b[1] - a[1] * b[0])
    sh = lambda l, t: 2 / l * math.sinh(l * t / 2)
    l1 = (lens[0][0], lens[1][0])
    e = 0.5 * sum(math.log(sh(l, 2 * DEL)) - 2 * math.log(sh(l, DEL)) for l in l1)
    cost, word, q = [], {m.tobytes(): ''.join('AabB'[k] for k in w) or '1' for w, m in W}, 0
    for kind, i, j, m, _ in C.items:
        if kind == 'arc':
            cost.append(math.log(wedge(v[i], m @ v[j])) + math.log(wedge(yv[i], right[m.tobytes()] @ yv[j])))
        else:
            cost.append(sum(lens[k][q] for k in (0, 1)) / 2)
            q += 1
    name = [f'({it[1] + 1},{it[2] + 1};{word[it[3].tobytes()]})' if it[0] == 'arc' else 'boundary %d' % (1 + sum(x[0] == 'closed' for x in C.items[:k])) for k, it in enumerate(C.items)]
    # names of the regions
    def region(c, t):
        for a in (angle(L.point(c, t)), angle(L.point(c, -t))):  # on boundaries 2 and 3 there are no end points: either half will do
            for r, ps in enumerate(reg):
                if any(inside(a, *p) for p in ps):
                    return r
    who = {'A': {region(0, (T[0] + T[1]) / 2)}, 'B': {region(0, (T[2] + T[3]) / 2)}, 'C': {region(1, 0.2)}, 'D': {region(2, 0.2)},
           'O': {region(0, (T[1] + T[2]) / 2), region(0, 0.49)}}
    assert sorted(x for s in who.values() for x in s) == list(range(len(reg)))
    P = C.parities(reg)
    Js = [''.join(p for k, p in enumerate('ABCD') if mask >> k & 1) for mask in range(1, 16)]
    sol = {J: best(C, P, cost, nb, set().union(*[who[p] for p in J]), len(reg)) for J in Js}
    chosen = sorted({k for J in Js for k in sol[J][1]})
    print('entangling points at', T, ' e(p) =', round(e, 4), ' curves used:', len(chosen), ', crossing pairs:',
          sum(bool(C.meets[a, b]) for a in chosen for b in chosen if a < b))
    G = Cells(C, chosen, reg)
    for p in who:                                              # one party, one vertex
        r = sorted(who[p])
        for x in r[1:]:
            G.join(G.term[r[0]], G.term[x])
    vertex = {}
    for p in 'ABCDO':
        vertex[G.find(G.term[min(who[p])])] = p
    label = lambda c: vertex.setdefault(G.find(c), 'v%d' % (1 + sum(x[0] == 'v' for x in vertex.values())))
    edges, wrong, worst = defaultdict(float), defaultdict(float), 0.0
    for k in chosen:
        seg = []
        lifts = C.items[k][4]
        for s, t, i, o, ext, _ in lifts:
            ok, par, a, b = hits(S, s, t, i, o, G.s, G.t)
            ev = [None if i is None else a] + sorted(par[ok]) + [None if o is None else b]
            own = np.nonzero(np.minimum(np.abs(np.sin(G.s - s)) + np.abs(np.sin(G.t - t)), np.abs(np.sin(G.s - t)) + np.abs(np.sin(G.t - s))) < 1e-8)[0]
            for a, b in zip(ev[:-1], ev[1:]):
                z = kp(s) + ((a or 0) + (1 if b is None else b)) / 2 * (kp(t) - kp(s))
                x, y = label(G.name(z, own, True)), label(G.name(z, own, False))
                seg.append((tuple(sorted((x, y))), weight(s, t, a, b, ext, n)))
        total = cost[k] + (2 * e if C.items[k][0] == 'arc' else 0)
        worst = max(worst, abs(sum(w for _, w in seg) - total))
        for key, w in seg:
            edges[key] += w
        # neighbouring pieces with the same two cells were cut only by a side of the fundamental domain; together they are one segment
        whole = [key for h, (key, _) in enumerate(seg) if h == 0 or key != seg[h - 1][0]]
        if C.items[k][0] == 'closed' and len(whole) > 1 and whole[0] == whole[-1]:
            whole.pop()
        for key in whole:
            wrong[key] += total / len(whole)
    print('largest error of (sum of the weights along a curve) - (length + cutoff terms): %.1e' % worst)
    good &= worst < 2e-3
    big = wbig = 0.0
    print('  J     S_J     minimum cut minus cutoff terms   minimiser')
    for J in Js:
        jset = set().union(*[who[p] for p in J])
        d = sum((nb[i][0] in jset) != (nb[i][1] in jset) for i in range(4))
        rest = [p for p in 'ABCDO' if p not in J]
        cut, cw = min_cut(edges, set(J), rest) - d * e, min_cut(wrong, set(J), rest) - d * e
        big, wbig = max(big, abs(cut - sol[J][0])), max(wbig, abs(cw - sol[J][0]))
        print(f'  {J:5s}{sol[J][0]:8.4f}{cut:10.4f}      ', ' + '.join(name[k] for k in sol[J][1]))
    s = lambda J: sol[J][0]
    print('monogamy S_AB+S_AC+S_BC-S_A-S_B-S_C-S_ABC = %.4f' % (s('AB') + s('AC') + s('BC') - s('A') - s('B') - s('C') - s('ABC')))
    print('graph: vertices', len({x for k in edges for x in k}), ' edges', len(edges))
    print('  '.join(f'{a}-{b}:{w:.4f}' for (a, b), w in sorted(edges.items())))
    print('largest difference between cut and entropy: %.1e ;  control (mass spread evenly over the segments of each curve): %.3f' % (big, wbig))
    good &= big < 2e-3 and wbig > 0.05
    print('RESULT ALL CHECKS PASSED' if good else 'RESULT a check FAILED')


if __name__ == '__main__':
    main()
