"""Compiled versions of the local solvers, and SHADE as printed in the paper.

qp_batch and lp_batch solve the operators' problems of gh.core (solve_sep_qp and the
greedy LP) for all operators at once.  tests/TestFastSolvers.py compares them with the
reference versions.  On top of them:

  shade(...)      Algorithm 1: plan damping, any set of operators may answer a round,
                  and the run stops on a certificate of the optimality gap
  equilibrium()   the equilibrium of the uncorrected game for any per-operator signal
  fixed_signal()  every operator minimizes a fixed hourly signal
"""
import numpy as np
from numba import njit, prange

from .core import Instance


@njit(cache=True)
def _level(q, c, u, lo, hi, E, x):
    """Water-filling on slots lo..hi-1: writes x, returns the level.  See
    gh.core._waterfill_level for the argument."""
    m = hi - lo
    tot = 0.0
    for t in range(lo, hi):
        tot += u[t]
    E = min(max(E, 0.0), tot)
    if E >= tot - 1e-15:
        top = -np.inf
        for t in range(lo, hi):
            x[t] = u[t]
            top = max(top, q[t] + 2.0 * c[t] * u[t])
        return top
    if E <= 1e-15:
        for t in range(lo, hi):
            x[t] = 0.0
        return -np.inf
    nu = np.empty(2 * m)
    dA = np.empty(2 * m)
    dB = np.empty(2 * m)
    big = 0.0
    for j in range(m):
        t = lo + j
        inv = 1.0 / (2.0 * c[t])
        big = max(big, inv)
        nu[j], dA[j], dB[j] = q[t], inv, -q[t] * inv
        nu[m + j], dA[m + j], dB[m + j] = q[t] + 2.0 * c[t] * u[t], -inv, \
            q[t] * inv + u[t]
    order = np.argsort(nu, kind="mergesort")
    A = B = 0.0
    aj, bj = 0.0, 0.0
    have = False
    for k in range(2 * m):
        o = order[k]
        A += dA[o]
        B += dB[o]
        if A > 1e-10 * big:
            aj, bj, have = A, B, True
        nxt = nu[order[k + 1]] if k + 1 < 2 * m else nu[o]
        if A * nxt + B >= E:
            break
    if not have:
        aj, bj = A, B
    level = (E - bj) / aj

    def _fill(level):
        s = 0.0
        for t in range(lo, hi):
            x[t] = min(max((level - q[t]) / (2.0 * c[t]), 0.0), u[t])
            s += x[t]
        return s

    s = _fill(level)
    if abs(E - s) > 1e-9 * max(1.0, E):
        a, b = np.inf, -np.inf
        for t in range(lo, hi):
            a = min(a, q[t])
            b = max(b, q[t] + 2.0 * c[t] * u[t])
        for _ in range(400):
            mid = 0.5 * (a + b)
            if not (a < mid < b):
                break
            if _fill(mid) < E:
                a = mid
            else:
                b = mid
        level = b
        s = _fill(level)
    r = E - s
    if abs(r) > 1e-14 * max(1.0, E):
        mc = np.empty(m)
        for j in range(m):
            mc[j] = q[lo + j] + 2.0 * c[lo + j] * x[lo + j]
        if r > 0:
            for j in np.argsort(mc, kind="mergesort"):
                a = min(u[lo + j] - x[lo + j], r)
                if a > 0:
                    x[lo + j] += a
                    r -= a
                if r <= 0:
                    break
        else:
            for j in np.argsort(-mc, kind="mergesort"):
                a = min(x[lo + j], -r)
                if a > 0:
                    x[lo + j] -= a
                    r += a
                if r >= 0:
                    break
    return level


@njit(cache=True)
def _qp(q, c, E, u, R, x):
    T = q.size
    tolE = 1e-11 * max(1.0, E)
    tmp = np.empty(T)
    best = np.empty(T)
    lo, carried = 0, 0.0
    top = 0.0
    for t in range(T):
        top = max(top, R[t])
    while lo < T:
        _level(q, c, u, lo, T, E - carried, x)
        if lo >= T - 1 or top <= 1e-12:
            return
        s = 0.0
        best_k, best_nu = -1, -np.inf
        for k in range(lo, T - 1):
            s += x[k]
            need = max(R[k], 0.0) - carried
            if s < need - tolE:
                nu = _level(q, c, u, lo, k + 1, need, tmp)
                if best_k < 0 or nu >= best_nu:
                    best_k, best_nu = k, nu
                    best[lo:k + 1] = tmp[lo:k + 1]
        if best_k < 0:
            return
        x[lo:best_k + 1] = best[lo:best_k + 1]
        carried = max(R[best_k], 0.0)
        lo = best_k + 1


@njit(cache=True)
def _lp(q, E, u, R, x):
    T = q.size
    used = np.zeros(T)
    for t in np.argsort(q, kind="mergesort"):
        room = u[t]
        for j in range(t + 1):
            cap = E if j == 0 else E - max(R[j - 1], 0.0)
            room = min(room, cap - used[j])
        room = max(room, 0.0)
        x[t] = room
        for j in range(t + 1):
            used[j] += room


@njit(cache=True, parallel=False)
def qp_batch(Q, c, E, U, R):
    X = np.empty_like(Q)
    for i in range(Q.shape[0]):
        _qp(Q[i], c, E[i], U[i], R[i], X[i])
    return X


@njit(cache=True, parallel=False)
def lp_batch(Q, E, U, R):
    X = np.empty_like(Q)
    for i in range(Q.shape[0]):
        _lp(Q[i], E[i], U[i], R[i], X[i])
    return X


class Game:
    """An Instance as arrays.  `pen` holds lambda_i psi_it."""

    def __init__(self, inst: Instance = None, **kw):
        if inst is not None:
            n, T = inst.n, inst.T
            kw = dict(a=inst.a, m=inst.m, b=inst.b,
                      E=np.array([X.E for X in inst.X], float),
                      U=np.array([X.u for X in inst.X], float),
                      R=np.array([np.zeros(T) if X.R is None else X.R
                                  for X in inst.X], float),
                      pen=inst.lam[:, None] * inst.psi, arrival=inst.arrival)
        self.__dict__.update(kw)
        for k in ("a", "m", "b"):
            setattr(self, k, np.asarray(getattr(self, k), float))
        self.n, self.T = self.E.size, self.a.size

    def but(self, **kw):
        """A copy with some fields replaced."""
        d = {k: v for k, v in self.__dict__.items() if k not in ("n", "T")}
        d.update(kw)
        return Game(None, **d)

    def only(self, idx):
        idx = np.asarray(idx)
        return self.but(E=self.E[idx], U=self.U[idx], R=self.R[idx],
                        pen=self.pen[idx],
                        arrival=None if self.arrival is None else self.arrival[idx])

    def cost(self, x):
        """The planner's cost C(x)."""
        y = x.sum(0)
        return float(np.sum(self.m * y + self.b * y * y) + np.sum(self.pen * x))

    def emissions(self, x):
        y = x.sum(0)
        return float(np.sum(self.m * y + self.b * y * y))

    def start(self):
        """Every operator spreads its energy as evenly as its limits allow."""
        return qp_batch(np.zeros((self.n, self.T)), np.ones(self.T), self.E, self.U,
                        self.R)


def certificate(g: Game, x):
    """Upper bound on C(x) - C*.  Every operator compares its plan with the cheapest
    one at the current marginal costs; the bound is the sum of the differences."""
    grad = g.m + 2.0 * g.b * x.sum(0) + g.pen
    s = lp_batch(grad, g.E, g.U, g.R)
    return max(float(np.sum(grad * (x - s))), 0.0)


def shade(g: Game, tol=1e-6, K=5000, step="line", present=1.0, rng=None, x0=None,
          target=None, every=1, noise=0.0, delay=0, full=False):
    """Algorithm 1.

    present   share of the operators that answer a round, drawn uniformly at random.
              The others keep their plans.
    step      "line": minimizer of C along the summed answer.  "fixed": one over the
              number of answers.
    tol       stop when the certificate is below tol times the cost
    target    optional (C*, eps): also record the first round with C/C* - 1 <= eps
    noise     standard deviation of the error added to every broadcast sum
    delay     answers refer to the broadcast of `delay` rounds ago

    Returns (x, info)."""
    n = g.n
    x = g.start() if x0 is None else x0.copy()
    y = x.sum(0)
    hist = [y.copy()]
    hit, trace = None, [g.cost(x)]
    cert = np.inf
    for k in range(1, K + 1):
        if present >= 1.0:
            S = np.arange(n)
        else:
            S = rng.choice(n, max(1, int(round(present * n))), replace=False)
        yb = hist[max(0, len(hist) - 1 - delay)]
        if noise:
            yb = yb + noise * rng.standard_normal(g.T)
        # adder pi_i = (m - a) + b (y - x_i), local cost a + b (y - x_i + z) + pi_i
        others = yb - x[S]
        pi = (g.m - g.a) + g.b * others
        z = qp_batch(g.a + g.b * others + pi + g.pen[S], g.b, g.E[S], g.U[S], g.R[S])
        d = z - x[S]
        D = d.sum(0)
        if step == "line":
            slope = float((g.m + 2.0 * g.b * yb) @ D + np.sum(g.pen[S] * d))
            curv = 2.0 * float(np.sum(g.b * D * D))
            s = min(1.0, max(0.0, -slope / curv)) if curv > 0 else float(slope < 0)
        else:
            s = 1.0 / len(S)
        x[S] += s * d
        y = x.sum(0)
        hist.append(y.copy())
        if len(hist) > delay + 2:
            hist.pop(0)
        C = g.cost(x)
        if full:
            trace.append(C)
        if target is not None and hit is None and C / target[0] - 1.0 <= target[1]:
            hit = k
            if tol is None:
                break
        if tol is not None and k % every == 0:
            cert = certificate(g, x)
            if cert <= tol * abs(C):
                break
    return x, dict(rounds=k, certificate=cert / abs(g.cost(x)), hit=hit, trace=trace,
                   capped=k >= K)


def optimum(g: Game, tol=1e-11, K=20000):
    """(x*, C*) with a certificate below tol times the cost."""
    x, info = shade(g, tol=tol, K=K)
    return x, g.cost(x), info["certificate"]


def equilibrium(g: Game, signal=None, slope=None, K=20000, gtol=1e-11):
    """Nash equilibrium when operator i is charged signal_i + slope_t y_t per unit
    (default: the average factor and the slope of the game).  Damped simultaneous best
    responses with an exact line search on the potential."""
    s0 = np.broadcast_to(g.a if signal is None else signal, (g.n, g.T)) + g.pen
    b = g.b if slope is None else np.asarray(slope, float)
    x = g.start()
    y = x.sum(0)
    for k in range(1, K + 1):
        z = qp_batch(s0 + b * (y - x), b, g.E, g.U, g.R)
        d = z - x
        if np.max(np.abs(d)) <= gtol * np.max(np.abs(x)):
            break
        D = d.sum(0)
        num = float(np.sum(s0 * d) + np.sum(b * (y * D + (x * d).sum(0))))
        den = float(np.sum(b * (D * D + (d * d).sum(0))))
        s = min(1.0, max(0.0, -num / den)) if den > 0 else 0.0
        if s == 0.0:
            break
        x = x + s * d
        y = x.sum(0)
    return x


def equilibrium_gain(g: Game, x, signal=None, slope=None):
    """Largest relative cost cut that one operator can get by deviating from x."""
    s0 = np.broadcast_to(g.a if signal is None else signal, (g.n, g.T)) + g.pen
    b = g.b if slope is None else np.asarray(slope, float)
    o = x.sum(0) - x
    z = qp_batch(s0 + b * o, b, g.E, g.U, g.R)
    J = lambda v: np.sum((s0 + b * o) * v + b * v * v, axis=1)
    return float(np.max((J(x) - J(z)) / np.maximum(np.abs(J(x)), 1e-300)))


def fixed_signal(g: Game, signal):
    """Every operator minimizes a fixed signal; ties go to the earlier hour."""
    return lp_batch(np.broadcast_to(signal, (g.n, g.T)) + g.pen, g.E, g.U, g.R)
