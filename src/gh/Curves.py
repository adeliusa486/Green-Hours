"""SHADE on any published marginal curve.

The clearinghouse publishes, for every hour t, a nondecreasing piecewise-linear
function v_t(y): the marginal emission factor when flexible load is y.  The quadratic
model of the paper is the case v_t(y) = MEF_t + 2 beta_t y.  An operator charges itself
for what its own load adds,

    sum_t [ V_t(y_-i,t + x_it) - V_t(y_-i,t) ] + P_i(x_i),      V_t' = v_t,

so sum_t V_t(y_t) + sum_i P_i(x_i) is an exact potential, whatever the shape of the
curves, as long as they do not decrease.

Curve           knots, values, integral and inverse of the marginal curves
block_batch     exact local problems of many operators
shade           Algorithm 1 on curves (gh.Fast.shade is the quadratic special case)
certificate     bound on the distance to the optimum, valid for every convex V
"""
import numpy as np
from numba import njit

from .Fast import lp_batch, qp_batch


class Curve:
    """Marginal curves v_t, linear between knots, with slope `tail` after the last."""

    def __init__(self, Y, V, tail=None):
        Y = [np.asarray(r, float) for r in Y]
        V = [np.asarray(r, float) for r in V]
        self.T = len(Y)
        K = max(map(len, Y))
        self.nk = np.array([len(r) for r in Y])
        self.Y = np.full((self.T, K), np.inf)
        self.V = np.full((self.T, K), np.inf)
        self.I = np.zeros((self.T, K))               # integral of v_t up to each knot
        for t in range(self.T):
            y, v = Y[t], V[t]
            if y[0] != 0 or np.any(np.diff(y) <= 0):
                raise ValueError("knots must start at zero and increase")
            if np.any(np.diff(v) < -1e-9 * max(1.0, np.abs(v).max())):
                raise ValueError("a published curve must not decrease")
            self.Y[t, :len(y)], self.V[t, :len(y)] = y, np.maximum.accumulate(v)
            self.I[t, 1:len(y)] = np.cumsum(0.5 * (v[1:] + v[:-1]) * np.diff(y))
        self.tail = np.zeros(self.T) if tail is None else np.broadcast_to(
            np.asarray(tail, float), (self.T,)).copy()

    @classmethod
    def quadratic(cls, m, b):
        """v_t(y) = m_t + 2 b_t y."""
        m, b = np.asarray(m, float), np.asarray(b, float)
        return cls(np.zeros((m.size, 1)), m[:, None], 2.0 * b)

    @classmethod
    def of_curtailment(cls, cl):
        """The expected marginal response of a gh.measured_cliff.MixtureCliff."""
        Y = [r[np.isfinite(r)] for r in cl.pts]
        V = [cl.marginal(y, np.full(y.size, t)) for t, y in enumerate(Y)]
        return cls(Y, V, [cl.ga[t, len(y) - 1] for t, y in enumerate(Y)])

    def shift(self, s):
        """The curves v_t(s_t + .), seen by the others when load s is already there."""
        Y, V = [], []
        for t in range(self.T):
            y = np.unique(np.r_[0.0, np.maximum(self.Y[t, :self.nk[t]] - s[t], 0.0)])
            Y.append(y)
            V.append([_v1(self.Y[t], self.V[t], self.nk[t], self.tail[t], q + s[t])
                      for q in y])
        return Curve(Y, V, self.tail)

    def marginal(self, y):
        return _marg(self.Y, self.V, self.nk, self.tail, np.asarray(y, float))

    def value(self, y):
        return _val(self.Y, self.V, self.I, self.nk, self.tail, np.asarray(y, float))

    def cost(self, y):
        return float(self.value(y).sum())

    def packed(self):
        return self.Y, self.V, self.nk, self.tail


@njit(cache=True)
def _find(row, n, y):
    """Last knot <= y."""
    a, b = 0, n
    while b - a > 1:
        m = (a + b) // 2
        if row[m] <= y:
            a = m
        else:
            b = m
    return a


@njit(cache=True)
def _v1(Y, V, n, tail, y):
    k = _find(Y, n, y)
    if k == n - 1:
        return V[k] + tail * (y - Y[k])
    return V[k] + (V[k + 1] - V[k]) * (y - Y[k]) / (Y[k + 1] - Y[k])


@njit(cache=True)
def _marg(Y, V, nk, tail, y):
    out = np.empty(y.size)
    for t in range(y.size):
        out[t] = _v1(Y[t], V[t], nk[t], tail[t], max(y[t], 0.0))
    return out


@njit(cache=True)
def _val(Y, V, I, nk, tail, y):
    out = np.empty(y.size)
    for t in range(y.size):
        z = max(y[t], 0.0)
        k = _find(Y[t], nk[t], z)
        out[t] = I[t, k] + 0.5 * (V[t, k] + _v1(Y[t], V[t], nk[t], tail[t], z)) \
            * (z - Y[t, k])
    return out


@njit(cache=True)
def _inv(Y, V, n, tail, nu, upper):
    """The largest (upper) or smallest y with v(y) = nu.  Below the curve it is 0."""
    if upper:
        if nu < V[0]:
            return 0.0
        k = _find(V, n, nu)                          # last knot with V <= nu
        if k == n - 1:
            return Y[k] + (nu - V[k]) / tail if tail > 0 else np.inf
        return Y[k] + (nu - V[k]) * (Y[k + 1] - Y[k]) / (V[k + 1] - V[k])
    if nu <= V[0]:
        return 0.0
    a, b = 0, n                                      # last knot with V < nu
    while b - a > 1:
        m = (a + b) // 2
        if V[m] < nu:
            a = m
        else:
            b = m
    if a == n - 1:
        return Y[a] + (nu - V[a]) / tail if tail > 0 else np.inf
    return Y[a] + (nu - V[a]) * (Y[a + 1] - Y[a]) / (V[a + 1] - V[a])


@njit(cache=True)
def _fill(Y, V, nk, tail, o, p, u, lo, hi, nu, upper, x):
    s = 0.0
    for t in range(lo, hi):
        y = _inv(Y[t], V[t], nk[t], tail[t], nu - p[t], upper)
        x[t] = min(max(y - o[t], 0.0), u[t])
        s += x[t]
    return s


@njit(cache=True)
def _level(Y, V, nk, tail, o, p, u, lo, hi, E, floor):
    """Bracket (a, b) of the water level on slots lo..hi-1 at total E: the fill at b
    reaches E and the fill at a does not.  `floor` is a known lower bound."""
    a, b, tot = np.inf, -np.inf, 0.0
    for t in range(lo, hi):
        tot += u[t]
        a = min(a, _v1(Y[t], V[t], nk[t], tail[t], o[t]) + p[t])
        b = max(b, _v1(Y[t], V[t], nk[t], tail[t], o[t] + u[t]) + p[t])
    a, b = a - 1e-9 * max(1.0, abs(a)), b + 1e-9 * max(1.0, abs(b))
    if E >= tot:
        return b, b
    a = max(a, floor)
    w = np.empty(u.size)
    for _ in range(200):
        mid = 0.5 * (a + b)
        if not (a < mid < b) or b - a <= 1e-15 * max(1.0, abs(b)):
            break
        if _fill(Y, V, nk, tail, o, p, u, lo, hi, mid, True, w) < E:
            a = mid
        else:
            b = mid
    return a, b


@njit(cache=True)
def _share(Y, V, nk, tail, o, p, u, lo, hi, a, b, E, x, w):
    """Fill lo..hi-1 to total E at the level (a, b).  Hours that are flat at the level
    can take any amount: the earliest go first, which suits the deadlines best."""
    r = E - _fill(Y, V, nk, tail, o, p, u, lo, hi, a, False, x)
    _fill(Y, V, nk, tail, o, p, u, lo, hi, b, True, w)
    for t in range(lo, hi):
        d = min(max(w[t] - x[t], 0.0), max(r, 0.0))
        x[t] += d
        r -= d
    if r < 0:                                        # rounding only
        for t in range(hi - 1, lo - 1, -1):
            d = min(x[t], -r)
            x[t] -= d
            r += d
            if r >= 0:
                break


@njit(cache=True)
def _block(Y, V, nk, tail, o, p, E, u, R, x):
    """argmin of sum_t V_t(o_t + x_t) + p_t x_t over one operator's set.

    Water-filling as in gh.core.solve_sep_qp: if the common level breaks a deadline, the
    prefix that needs the highest level is filled first and fixed.  With flat pieces
    several prefixes can need the same level.  The one that is furthest behind the
    fill just below the level is then taken, since its leftover load serves the
    others too."""
    T = u.size
    tolE = 1e-11 * max(1.0, E)
    w = np.empty(T)
    lo, carried = 0, 0.0
    while lo < T:
        a, b = _level(Y, V, nk, tail, o, p, u, lo, T, E - carried, -np.inf)
        _share(Y, V, nk, tail, o, p, u, lo, T, a, b, E - carried, x, w)
        # highest level that any violated prefix needs
        s, top, found = 0.0, 0.0, False
        best_a, best_b = 0.0, -np.inf
        for k in range(lo, T - 1):
            s += x[k]
            if found:
                top += w[k]                          # fill of the prefix at best_b
            need = max(R[k], 0.0) - carried
            if s < need - tolE and (not found or top < need):
                best_a, best_b = _level(Y, V, nk, tail, o, p, u, lo, k + 1, need,
                                        best_b)
                found = True
                _fill(Y, V, nk, tail, o, p, u, lo, T, best_b, True, w)
                top = 0.0
                for j in range(lo, k + 1):
                    top += w[j]
        if not found:
            return
        _fill(Y, V, nk, tail, o, p, u, lo, T, best_a, False, w)
        s, short, best_k = 0.0, -np.inf, -1
        for k in range(lo, T - 1):
            s += w[k]
            need = max(R[k], 0.0) - carried
            if need > tolE and need - s >= short - tolE:
                short, best_k = max(short, need - s), k
        _share(Y, V, nk, tail, o, p, u, lo, best_k + 1, best_a, best_b,
               max(R[best_k], 0.0) - carried, x, w)
        carried = max(R[best_k], 0.0)
        lo = best_k + 1


@njit(cache=True)
def _blocks(Y, V, nk, tail, O, P, E, U, R):
    X = np.empty_like(O)
    for i in range(O.shape[0]):
        _block(Y, V, nk, tail, O[i], P[i], E[i], U[i], R[i], X[i])
    return X


def block_batch(cv: Curve, O, P, E, U, R):
    return _blocks(*cv.packed(), np.maximum(np.ascontiguousarray(O), 0.0),
                   np.ascontiguousarray(P), E, U, R)


def cost(cv: Curve, g, x):
    return cv.cost(x.sum(0)) + float(np.sum(g.pen * x))


def certificate(cv: Curve, g, x):
    """Upper bound on cost(x) - optimum, by convexity."""
    grad = cv.marginal(x.sum(0)) + g.pen
    s = lp_batch(np.ascontiguousarray(grad), g.E, g.U, g.R)
    return max(float(np.sum(grad * (x - s))), 0.0)


def _line(cv, y, D, p):
    f = lambda s: float(cv.marginal(y + s * D) @ D) + p
    if f(0.0) >= 0:
        return 0.0
    if f(1.0) <= 0:
        return 1.0
    a, b = 0.0, 1.0
    for _ in range(60):
        m = 0.5 * (a + b)
        if f(m) < 0:
            a = m
        else:
            b = m
    return b


def shade(cv: Curve, g, tol=1e-6, K=5000, step="line", present=1.0, rng=None, x0=None,
          vertex=False, full=False):
    """Algorithm 1 for operators g (a gh.Fast.Game) on the curves cv.

    `vertex` adds a move toward the certificate's cheapest plans after every round.  It
    is not part of the protocol and only speeds up reference solutions on curves with
    steep pieces."""
    x = g.start() if x0 is None else x0.copy()
    n, trace, cert = g.n, [cost(cv, g, x)], np.inf
    small = 1e-6 * abs(trace[0]) + 1e-300            # the optimum itself can cost nothing
    for k in range(1, K + 1):
        S = np.arange(n) if present >= 1 else np.sort(
            rng.choice(n, max(1, int(round(present * n))), replace=False))
        y = x.sum(0)
        z = block_batch(cv, y - x[S], g.pen[S], g.E[S], g.U[S], g.R[S])
        d = z - x[S]
        s = 1.0 / len(S) if step != "line" else _line(cv, y, d.sum(0),
                                                      float(np.sum(g.pen[S] * d)))
        x[S] += s * d
        if vertex:
            y = x.sum(0)
            grad = np.ascontiguousarray(cv.marginal(y) + g.pen)
            d = lp_batch(grad, g.E, g.U, g.R) - x
            x = x + _line(cv, y, d.sum(0), float(np.sum(g.pen * d))) * d
        c = cost(cv, g, x)
        if full:
            trace.append(c)
        cert = certificate(cv, g, x)
        if cert <= tol * max(abs(c), small):
            break
    return x, dict(rounds=k, certificate=cert / max(abs(c), small), trace=trace,
                   capped=k >= K)
