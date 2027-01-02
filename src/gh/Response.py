"""Tools for a tabulated emission response W_t(y), linear between the loads in `grid`.
The response may be nonconvex, as it is in a dispatch model where a cleaner unit can be
at the margin at high load.

isotonic_curve   nondecreasing marginal curve that SHADE can publish for W
best_plan        cheapest schedule for W, with a proven gap (mixed-integer program)
undercut         how far feasible plans fall below a lower bound, zero if the bound is right
"""
import numpy as np
from scipy.sparse import csr_matrix

from . import Milp
from .Curves import Curve


def isotonic(v, w):
    """Weighted least-squares nondecreasing fit (pool adjacent violators)."""
    out = []
    for x, q in zip(v, w):
        out.append([float(x), float(q), 1])
        while len(out) > 1 and out[-2][0] > out[-1][0]:
            x1, q1, n1 = out.pop()
            x0, q0, n0 = out.pop()
            out.append([(x0 * q0 + x1 * q1) / (q0 + q1), q0 + q1, n0 + n1])
    return np.concatenate([np.full(n, x) for x, _, n in out])


def isotonic_curve(grid, W, top):
    """Nondecreasing curve for SHADE: the isotonic fit of the segment slopes of W_t over
    the loads that can occur, 0 to top_t, one knot per segment midpoint."""
    Y, V = [], []
    for t, row in enumerate(W):
        x = np.r_[grid[grid < top[t] - 1e-9], top[t]]
        w = np.diff(x)
        v = isotonic(np.diff(np.interp(x, grid, row)) / w, w)
        Y.append(np.r_[0.0, 0.5 * (x[1:] + x[:-1])])
        V.append(np.r_[v[0], v])
    return Curve(Y, V)


def value(grid, W, y):
    """sum_t W_t(y_t)."""
    return float(sum(np.interp(y[t], grid, W[t]) for t in range(len(W))))


def undercut(bound, costs):
    """Relative distance by which the cheapest of some feasible plans lies below `bound`.
    Anything but zero would show that the solver behind the bound is wrong."""
    return float(max(0.0, bound - min(costs)) / max(abs(bound), 1.0))


def best_plan(grid, W, g, gap=1e-3, limit=20.0):
    """(schedule, cost, proven lower bound) for min sum_t W_t(y_t) + penalties.

    Each segment of W_t is a variable.  Where W_t is convex the segments fill in order
    by themselves.  Where a later segment is cheaper, a variable per segment enforces the
    order: it is 1 when the segment is full, and only then the next one may start.  It has
    to be integer only where the slope drops, since between two drops filling out of order
    never pays.  `limit` is in seconds of processor time."""
    n, T = g.n, g.T
    U = np.minimum(g.U.sum(0), g.E.sum())
    seg = []                                         # hour, length, slope
    for t in range(T):
        k = np.flatnonzero(grid < U[t] - 1e-9)
        x = np.r_[grid[k], U[t]]
        v = np.interp(x, grid, W[t])
        for j in range(len(x) - 1):
            seg.append((t, x[j + 1] - x[j], (v[j + 1] - v[j]) / (x[j + 1] - x[j])))
    ns = len(seg)
    need, whole = [], []                             # j is full before those in k start
    for t in range(T):
        idx = [j for j in range(ns) if seg[j][0] == t]
        last = max([q for q in range(len(idx) - 1)
                    if min(seg[r][2] for r in idx[q + 1:]) < seg[idx[q]][2] - 1e-9],
                   default=-1)
        for q in range(last + 1):
            need.append((idx[q], idx[q + 1:q + 2] if q < last else idx[q + 1:]))
            whole.append(q == last or seg[idx[q + 1]][2] < seg[idx[q]][2] - 1e-9)
    nb = len(need)
    N = n * T + ns + nb
    r, c, v, lo, hi = [], [], [], [], []
    m = 0

    def row(cols, vals, a, b):
        nonlocal m
        r.extend([m] * len(cols))
        c.extend(cols)
        v.extend(vals)
        lo.append(a)
        hi.append(b)
        m += 1

    for t in range(T):
        js = [n * T + j for j in range(ns) if seg[j][0] == t]
        row([i * T + t for i in range(n)] + js, [1.0] * n + [-1.0] * len(js), 0, 0)
    for i in range(n):
        row([i * T + t for t in range(T)], [1.0] * T, g.E[i], g.E[i])
        for t in range(T - 1):
            if g.R[i, t] > (g.R[i, t - 1] if t else 0.0) + 1e-12:
                row([i * T + s for s in range(t + 1)], [1.0] * (t + 1), g.R[i, t], np.inf)
    for q, (j, k) in enumerate(need):
        z = n * T + ns + q
        row([n * T + j, z], [1.0, -seg[j][1]], 0, np.inf)
        row([n * T + h for h in k] + [z], [1.0] * len(k) + [-sum(seg[h][1] for h in k)],
            -np.inf, 0)
    cost = np.r_[g.pen.ravel(), [s[2] for s in seg], np.zeros(nb)]
    ub = np.r_[g.U.ravel(), [s[1] for s in seg], np.ones(nb)]
    res = Milp.solve(cost, csr_matrix((v, (r, c)), shape=(m, N)), lo, hi, np.zeros(N), ub,
                     np.r_[np.zeros(n * T + ns), whole], gap, limit)
    if res.x is None:
        raise RuntimeError(res.message)
    x = np.clip(res.x[:n * T].reshape(n, T), 0.0, None)
    return x, value(grid, W, x.sum(0)) + float(np.sum(g.pen * x)), float(res.bound)
