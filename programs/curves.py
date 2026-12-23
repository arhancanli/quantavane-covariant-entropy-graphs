# Curves on a hyperbolic surface with boundary, given by a fundamental domain with paired sides (a Schottky domain).
# A point at infinity of the hyperbolic plane is an angle a in [0, pi) and stands for the line spanned by (cos a, sin a).
# Points of the plane are taken in the projective (Klein) disc: a at infinity is (cos 2a, sin 2a), geodesics are straight chords.
# Used by graph_theorem_test.py and rotating_wormhole.py.
import math
from collections import defaultdict, deque
import numpy as np

PI = math.pi


def act(m, a):
    """Action of a 2x2 matrix on points at infinity."""
    c, s = np.cos(a), np.sin(a)
    return np.arctan2(m[1][0] * c + m[1][1] * s, m[0][0] * c + m[0][1] * s) % PI


def klein_act(m, z):
    """Action of a 2x2 matrix on a point of the Klein disc."""
    q = np.array([[1 + z[0], z[1]], [z[1], 1 - z[0]]])
    m = np.asarray(m)
    r = m @ q @ m.T
    t = r[0, 0] + r[1, 1]
    return np.array([(r[0, 0] - r[1, 1]) / t, 2 * r[0, 1] / t])


def inv(m):
    return np.array([[m[1][1], -m[0][1]], [-m[1][0], m[0][0]]])


def inside(x, lo, hi):
    """Is x in the arc that runs from lo to hi in the positive direction?"""
    return ((x - lo) % PI) < ((hi - lo) % PI)


def linked(s, t, u, v):
    """Do the pairs (s,t) and (u,v) separate each other? (Then the two geodesics cross.)"""
    return inside(u, s, t) != inside(v, s, t)


def crosses(s, t, u, v):
    """The same, but pairs with a common point never cross (they differ only by rounding errors there)."""
    common = (np.abs(np.sin(s - u)) < 1e-10) | (np.abs(np.sin(s - v)) < 1e-10) | (np.abs(np.sin(t - u)) < 1e-10) | (np.abs(np.sin(t - v)) < 1e-10)
    return linked(s, t, u, v) & ~common


def kp(a):
    return np.array([np.cos(2 * a), np.sin(2 * a)])


def side(z, s, t):
    """Side (True/False) of the chords s,t (arrays) on which the point z of the closed disc lies."""
    S, T = kp(s), kp(t)
    return ((T[0] - S[0]) * (z[1] - S[1]) - (T[1] - S[1]) * (z[0] - S[0])) > 0


def crossing(s, t, u, v):
    """Parameter in (0,1), along the chord from s to t, of the crossing with the chords (u,v)."""
    S, T, U, V = kp(s), kp(t), kp(u), kp(v)
    n = np.array([-(V[1] - U[1]), V[0] - U[0]])
    a = n[0] * (S[0] - U[0]) + n[1] * (S[1] - U[1])
    b = n[0] * (T[0] - U[0]) + n[1] * (T[1] - U[1])
    return a / (a - b)


def hits(S, s, t, i, o, us, vs):
    """Which chords (us,vs) cross the chord (s,t) inside the fundamental domain; parameters; entry and exit parameter."""
    a = 0.0 if i is None else float(crossing(s, t, *S.sides[i]))
    b = 1.0 if o is None else float(crossing(s, t, *S.sides[o]))
    ok = crosses(s, t, us, vs)
    with np.errstate(all='ignore'):
        par = crossing(s, t, us, vs)
    return ok & (par > a) & (par < b), par, a, b


class Surface:
    """pairs = list of (D1, D2, g): D1, D2 arcs (lo, hi); g maps the outside of D1 onto the inside of D2."""

    def __init__(self, pairs):
        self.sides, self.move, self.partner = [], [], []
        for d1, d2, g in pairs:
            g = np.asarray(g, float)
            k = len(self.sides)
            self.sides += [d1, d2]
            self.move += [g, inv(g)]          # applied to a point inside the arc, brings it back
            self.partner += [k + 1, k]

    def arc_of(self, x):
        for k, (lo, hi) in enumerate(self.sides):
            if inside(x, lo, hi):
                return k
        return None

    def trace(self, s, t, closed=False, extra=()):
        """All lifts of the curve with ends (s,t) that meet the fundamental domain, in order along the curve.
        The first lift must meet the domain. Returns (s, t, entry side, exit side, moved extra points, moved matrix)."""
        out, first, m = [], None, np.eye(2)
        extra = list(extra)
        for _ in range(200):
            i, o = self.arc_of(s), self.arc_of(t)
            if closed:
                if first is None:
                    first = (s, t)
                elif abs(math.sin(s - first[0])) < 1e-9 and abs(math.sin(t - first[1])) < 1e-9:
                    return out
            out.append((s, t, i, o, tuple(extra), m))
            if o is None:
                return out
            g = self.move[o]
            s, t, extra, m = act(g, s), act(g, t), [act(g, x) for x in extra], g @ m
        raise RuntimeError('trace does not end')

    def words(self, n):
        """Reduced words up to length n in the side pairings, as (letters, matrix)."""
        level, out = [((), np.eye(2))], [((), np.eye(2))]
        for _ in range(n):
            nxt = []
            for w, m in level:
                for k in range(len(self.move)):
                    if w and self.partner[k] == w[-1]:
                        continue
                    nxt.append((w + (k,), m @ self.move[k]))
            out += nxt
            level = nxt
        return out

    def regions(self, pts):
        """The arcs and circles into which the points cut the boundary: list of lists of pieces (lo, hi) in the domain,
        and for every point the pair (region before it, region after it)."""
        ends = sorted([(lo % PI, 'in', k) for k, (lo, hi) in enumerate(self.sides)] +
                      [(hi % PI, 'out', k) for k, (lo, hi) in enumerate(self.sides)] + [(p % PI, 'p', i) for i, p in enumerate(pts)])
        pieces, starts, stops = [], {}, {}
        n = len(ends)
        if n == 0:
            return [[(0.0, PI)]], []
        for j in range(n):
            a, b = ends[j], ends[(j + 1) % n]
            if a[1] == 'in':
                continue
            pieces.append((a[0], b[0] if b[0] > a[0] else b[0] + PI))
            starts[a[1:]], stops[b[1:]] = len(pieces) - 1, len(pieces) - 1
        par = list(range(len(pieces)))

        def find(x):
            while par[x] != x:
                x = par[x]
            return x
        for k in range(len(self.sides)):       # lo of an arc is glued to hi of the partner arc
            par[find(stops[('in', k)])] = find(starts[('out', self.partner[k])])
        roots = sorted({find(x) for x in range(len(pieces))})
        reg = [[pieces[x] for x in range(len(pieces)) if find(x) == r] for r in roots]
        nb = [(roots.index(find(stops[('p', i)])), roots.index(find(starts[('p', i)]))) for i in range(len(pts))]
        return reg, nb


class Curves:
    """Candidate simple curves: arcs between the points and the given closed curves (cyclically reduced matrices)."""

    def __init__(self, surf, pts, closed, wordlength, extra=None):
        self.S, self.pts = surf, pts
        self.items = []                         # (kind, i, j, matrix, lifts)
        W = surf.words(wordlength)
        for i in range(len(pts)):
            for j in range(i + 1, len(pts)):
                for w, m in W:
                    ex = [] if extra is None else [extra[i][0], extra[i][1], act(m, extra[j][0]), act(m, extra[j][1])]
                    self._add('arc', i, j, m, surf.trace(pts[i], act(m, pts[j]), False, ex))
        for m in closed:
            tr = m[0][0] + m[1][1]
            r = math.sqrt(tr * tr - 4)
            f = []
            for ev in ((tr + r) / 2, (tr - r) / 2):   # attracting and repelling fixed point
                a, b = (m[0][1], ev - m[0][0]) if abs(m[0][1]) > 1e-12 else (ev - m[1][1], m[1][0])
                f.append((abs(ev), math.atan2(b, a) % PI))
            f.sort()
            self._add('closed', None, None, m, surf.trace(f[0][1], f[1][1], True))
        n = len(self.items)
        self.own = np.concatenate([[k] * len(it[4]) for k, it in enumerate(self.items)]).astype(int)
        self.s = np.array([l[0] for it in self.items for l in it[4]])
        self.t = np.array([l[1] for it in self.items for l in it[4]])
        X = crosses(self.s[:, None], self.t[:, None], self.s[None, :], self.t[None, :])
        first = np.searchsorted(self.own, np.arange(n))
        X = np.logical_or.reduceat(np.logical_or.reduceat(X, first, axis=0), first, axis=1)
        self.meets = X | X.T

    def _add(self, *it):
        lifts = it[4]                           # keep simple curves only: no two lifts cross
        s, t = np.array([l[0] for l in lifts]), np.array([l[1] for l in lifts])
        if not crosses(s[:, None], t[:, None], s[None, :], t[None, :]).any():
            self.items.append(it)

    def parities(self, reg):
        """For each curve: how often (mod 2) it separates region 0 from the other regions, and its intersection with the loops."""
        rep = [(p[0][0] + p[0][1]) / 2 for p in reg]
        paths = [[(rep[0], x)] for x in rep[1:]]
        for k in range(0, len(self.S.sides), 2):
            paths.append([(rep[0], self.S.sides[k][0]), (self.S.sides[k + 1][1], rep[0])])
        P = np.zeros((len(self.items), len(paths)), int)
        for q, path in enumerate(paths):
            for a, b in path:
                hit = linked(a, b, self.s, self.t) if abs(math.sin(a - b)) > 1e-12 else np.zeros(len(self.s), bool)
                np.add.at(P[:, q], self.own, hit.astype(int))
        return P % 2


def best(C, P, cost, nb, J, nreg):
    """Cheapest multicurve that bounds a region with the regions in J (Lemma 5). Returns (cost, list of curves)."""
    n = len(C.pts)
    D = frozenset(i for i in range(n) if (nb[i][0] in J) != (nb[i][1] in J))
    target = np.array([(r in J) != (0 in J) for r in range(1, nreg)] + [False] * (P.shape[1] - nreg + 1), int)
    arcs, closed = defaultdict(list), [k for k, it in enumerate(C.items) if it[0] == 'closed']
    for k, it in enumerate(C.items):
        if it[0] == 'arc' and it[1] in D and it[2] in D:
            arcs[it[1]].append(k)
    for i in arcs:
        arcs[i].sort(key=lambda k: cost[k])
    low = min([0] + [cost[k] for i in arcs for k in arcs[i]])
    res = [float('inf'), None]

    def close(pos, cur, c, par):
        if c < res[0] and (par == target).all():
            res[0], res[1] = c, list(cur)
        for q in range(pos, len(closed)):
            k = closed[q]
            if c + cost[k] < res[0] and not any(C.meets[k, h] for h in cur):
                close(q + 1, cur + [k], c + cost[k], (par + P[k]) % 2)

    def rec(left, cur, c, par):
        if not left:
            close(0, cur, c, par)
            return
        i = min(left)
        for k in arcs[i]:
            if c + cost[k] + low * (len(left) // 2 - 1) >= res[0]:
                break
            j = C.items[k][2]
            if j in left and not any(C.meets[k, h] for h in cur):
                rec(left - {i, j}, cur + [k], c + cost[k], (par + P[k]) % 2)
    if len(D) % 2 == 0:
        rec(D, [], 0, np.zeros(P.shape[1], int))
    return res


class Cells:
    """Cells of the surface cut along the chosen curves."""

    def __init__(self, C, chosen, reg):
        self.S, self.par = C.S, {}
        keep = np.isin(C.own, chosen)
        self.s, self.t, self.own = C.s[keep], C.t[keep], C.own[keep]
        for k in range(0, len(self.S.sides), 2):          # glue along the sides of the fundamental domain
            lo, hi = self.S.sides[k]
            hit = linked(lo, hi, self.s, self.t)
            ev = np.sort(np.concatenate([[0.0], crossing(lo, hi, self.s[hit], self.t[hit]) if hit.any() else [], [1.0]]))
            for a, b in zip(ev[:-1], ev[1:]):
                z = kp(lo) + (a + b) / 2 * (kp(hi) - kp(lo))
                self.join(self.name(z), self.name(klein_act(self.S.move[k], z)))
        self.term = []
        for pieces in reg:                                # the cell that touches a boundary arc or circle
            c = [self.name(kp((a + b) / 2)) for a, b in pieces]
            for x in c[1:]:
                self.join(c[0], x)
            self.term.append(c[0])

    def name(self, z, own=None, value=None):
        v = side(z, self.s, self.t)
        if own is not None:
            v = v.copy()
            v[own] = value
        return v.tobytes()

    def find(self, a):
        self.par.setdefault(a, a)
        while self.par[a] != a:
            a = self.par[a]
        return a

    def join(self, a, b):
        self.par[self.find(a)] = self.find(b)


def min_cut(edges, S, T):
    """Minimum cut between the vertex sets S and T (augmenting paths)."""
    cap = defaultdict(lambda: defaultdict(float))
    for (u, v), w in edges.items():
        if u != v:
            cap[u][v] += w
            cap[v][u] += w
    flow = 0
    for x in S:
        cap['source'][x] = 1e9
    for x in T:
        cap[x]['sink'] = 1e9
    while True:
        prev, dq = {'source': None}, deque(['source'])
        while dq and 'sink' not in prev:
            u = dq.popleft()
            for v, c in cap[u].items():
                if c > 1e-9 and v not in prev:
                    prev[v] = u
                    dq.append(v)
        if 'sink' not in prev:
            return flow
        b, v = 1e18, 'sink'
        while prev[v] is not None:
            b, v = min(b, cap[prev[v]][v]), prev[v]
        v = 'sink'
        while prev[v] is not None:
            cap[prev[v]][v] -= b
            cap[v][prev[v]] += b
            v = prev[v]
        flow += b
