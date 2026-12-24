"""The curtailment cliff with measured headroom: expected emissions over the
observed days, its exact block minimiser, and a certified planner.

Provenance: written with AI assistance for the IJCAI-27 revision.

Model.  On day d, in slot t, the first H_dt MWh of added load is served by
wind or solar output that would otherwise be curtailed, so it adds (almost)
nothing.  Past the headroom the grid responds as in the paper's smooth model,
with marginal factor m_hi_t and curvature b_hi_t.  The marginal emission
response of day d is

    g(y) = m_lo + 2 b_lo y                         y <  H - w/2
           linear from g(H - w/2) up to m_hi       H - w/2 <= y < H + w/2
           m_hi + 2 b_hi (y - H - w/2)             y >= H + w/2

with w = min(ramp, H), and g(y) = m_hi + 2 b_hi y on days with H_dt = 0.  The
ramp replaces the jump at H by a steep linear piece centred on H.  Centring
keeps the zero-carbon energy at H (the ramp gives back above H what it takes
below), and w <= H keeps g continuous in H as H falls to zero.  The ramp makes
the cost differentiable, which the planner's certificate needs.

The schedule is fixed before the day's curtailment is known, so the social
cost is the mean over the observed days,

    C(y) = sum_t V_t(y_t),    V_t(y) = (1/D) sum_d int_0^y g_dt,

kg CO2 per day when y is in MWh per hour and the factors are in kg/MWh, as in
gh.core.Instance.social.  Each G_t = V_t' is continuous, piecewise linear and
strictly increasing (b_lo, b_hi > 0 and every ramp slope is positive), so
G_t and its inverse are evaluated exactly from a table of breakpoints.

The agents' side of the game is untouched: operators are still charged the
attributed factor a_t + b_t y_t of the Instance, so the Nash equilibrium of
gh.core and the baselines are unchanged.  Only the yardstick changes.

Planner.  With no deferral penalty C depends on x only through y, but the
planner must still be solved over the product of the operators' feasible
sets: the set with summed parameters is a strict relaxation
(gh.baselines.planner_aggregate explains why).  `planner` runs Gauss-Seidel
sweeps on this cost: each operator in turn moves to its exact best response
argmin_{x_i in X_i} C(y_-i + x_i) (`block_min`), so C falls at every step.
(The commitment-damped Jacobi iteration of gh.shade_jacobi is available as
method="jacobi"; it also descends but is far slower here.)  The result is
accepted with the Frank-Wolfe gap sum_i G(y).(x_i - s_i),
s_i = argmin_{X_i} G(y).s, which bounds C(x) - C* from above because C is
convex and differentiable.
"""
from __future__ import annotations

import numpy as np

from .core import Feasible, solve_sep_lp


class MixtureCliff:
    """Expected piecewise-quadratic emissions response over D observed days.

    H: (D, T) headroom in MWh per hour.  m_hi, b_hi: (T,) response past the
    headroom.  m_lo: marginal factor inside the headroom (default 0).  b_lo:
    curvature inside it (default 1e-3 of the median b_hi, the floor
    E3_main.conform uses).  ramp: width of the ramp at the kink, MWh/h.
    """

    def __init__(self, H, m_hi, b_hi, m_lo=0.0, b_lo=None, ramp=1.0):
        H = np.atleast_2d(np.asarray(H, float))
        D, T = H.shape
        m_hi = np.broadcast_to(np.asarray(m_hi, float), (T,)).astype(float)
        b_hi = np.broadcast_to(np.asarray(b_hi, float), (T,)).astype(float)
        m_lo = np.broadcast_to(np.asarray(m_lo, float), (T,)).astype(float)
        if b_lo is None:
            b_lo = 1e-3 * float(np.median(b_hi))
        b_lo = np.broadcast_to(np.asarray(b_lo, float), (T,)).astype(float)
        if np.any(b_hi <= 0) or np.any(b_lo <= 0) or ramp <= 0:
            raise ValueError("curvatures and the ramp must be positive")
        H = np.maximum(H, 0.0)
        if np.any((H > 0) & (m_lo + 2.0 * b_lo * H > m_hi[None, :])):
            raise ValueError("the marginal inside the headroom exceeds m_hi")
        self.D, self.T, self.ramp = D, T, float(ramp)
        self.H, self.m_hi, self.b_hi, self.m_lo, self.b_lo = (
            H, m_hi, b_hi, m_lo, b_lo)
        tabs = [self._table(t) for t in range(T)]
        K = max(len(p) for p, *_ in tabs)
        self.pts = np.full((T, K), np.inf)
        self.al = np.zeros((T, K))
        self.ga = np.ones((T, K))
        self.cumV = np.zeros((T, K))
        self.Gbp = np.full((T, K), np.inf)
        for t, (p, a, g, cv) in enumerate(tabs):
            k = len(p)
            self.pts[t, :k], self.al[t, :k], self.ga[t, :k] = p, a, g
            self.cumV[t, :k] = cv
            self.Gbp[t, :k] = a + g * p
        self._rows = np.arange(T)

    # ---- the table of one slot ------------------------------------------
    def _day_pieces(self, t, z):
        """Intercept and slope of g_dt at points z (K,), for every day: (K, D)."""
        h = self.H[:, t][None, :]
        z = np.asarray(z, float)[:, None]
        mlo, blo, mhi, bhi = (self.m_lo[t], self.b_lo[t], self.m_hi[t],
                              self.b_hi[t])
        w = np.minimum(self.ramp, h)
        left, right = h - 0.5 * w, h + 0.5 * w
        gL = mlo + 2.0 * blo * left
        with np.errstate(divide="ignore", invalid="ignore"):
            sr = np.where(w > 0, (mhi - gL) / np.where(w > 0, w, 1.0), 0.0)
        none = h <= 0.0
        lo = (~none) & (z < left)
        rp = (~none) & (z >= left) & (z < right)
        icpt = np.where(none, mhi,
                        np.where(lo, mlo,
                                 np.where(rp, gL - sr * left,
                                          mhi - 2.0 * bhi * right)))
        slope = np.where(none, 2.0 * bhi,
                         np.where(lo, 2.0 * blo,
                                  np.where(rp, sr, 2.0 * bhi)))
        return icpt, slope

    def _table(self, t):
        h = self.H[:, t]
        hp = h[h > 0]
        w = np.minimum(self.ramp, hp)
        pts = np.unique(np.concatenate([[0.0], hp - 0.5 * w, hp + 0.5 * w]))
        pts = pts[pts >= 0.0]
        mids = np.append(0.5 * (pts[:-1] + pts[1:]), pts[-1] + 1.0)
        icpt, slope = self._day_pieces(t, mids)
        al, ga = icpt.mean(axis=1), slope.mean(axis=1)
        cv = np.zeros(len(pts))
        for k in range(len(pts) - 1):
            a, b = pts[k], pts[k + 1]
            cv[k + 1] = cv[k] + al[k] * (b - a) + 0.5 * ga[k] * (b * b - a * a)
        return pts, al, ga, cv

    # ---- evaluation ------------------------------------------------------
    def _seg(self, y, rows):
        k = (self.pts[rows] <= y[:, None]).sum(axis=1) - 1
        return np.maximum(k, 0)

    def value(self, y, rows=None):
        """V_t(y_t) for every slot (or for the slots in `rows`)."""
        rows = self._rows if rows is None else rows
        y = np.maximum(np.asarray(y, float), 0.0)
        k = self._seg(y, rows)
        p = self.pts[rows, k]
        a, g = self.al[rows, k], self.ga[rows, k]
        return self.cumV[rows, k] + a * (y - p) + 0.5 * g * (y * y - p * p)

    def marginal(self, y, rows=None):
        rows = self._rows if rows is None else rows
        y = np.maximum(np.asarray(y, float), 0.0)
        k = self._seg(y, rows)
        return self.al[rows, k] + self.ga[rows, k] * y

    def marginal_inv(self, nu, rows=None):
        """The y >= 0 with G_t(y) = nu, or 0 when nu <= G_t(0)."""
        rows = self._rows if rows is None else rows
        nu = np.broadcast_to(np.asarray(nu, float), (len(rows),))
        k = (self.Gbp[rows] <= nu[:, None]).sum(axis=1) - 1
        below = k < 0
        k = np.maximum(k, 0)
        y = (nu - self.al[rows, k]) / self.ga[rows, k]
        return np.where(below, 0.0, np.maximum(y, 0.0))

    def cost(self, y):
        """C(y), kg CO2 per day."""
        return float(self.value(y).sum())


# --------------------------------------------------------------------------
# exact block minimiser: min sum_t V_t(s_t + x_t) over a Feasible set
# --------------------------------------------------------------------------

def _fill_level(cl, rows, s, E, u, iters=200):
    """(nu, x) for min sum V_t(s_t + x_t), sum x = E, 0 <= x <= u, slots rows.

    x_t(nu) = clip(G_t^-1(nu) - s_t, 0, u_t) is continuous and non-decreasing
    in nu, and piecewise linear.  Bisection brackets the level, and the last
    step interpolates between the bracket ends, which is exact once no
    breakpoint lies inside the bracket."""
    u = np.asarray(u, float)
    if E <= 1e-15 * max(1.0, u.sum()):
        return -np.inf, np.zeros(len(rows))
    if E >= u.sum() * (1.0 - 1e-15):
        return float(cl.marginal(s + u, rows).max()), u.copy()

    def X(nu):
        return np.clip(cl.marginal_inv(nu, rows) - s, 0.0, u)

    lo = float(cl.marginal(s, rows).min()) - 1.0
    hi = float(cl.marginal(s + u, rows).max()) + 1.0
    xl, xh = X(lo), X(hi)
    for _ in range(iters):
        mid = 0.5 * (lo + hi)
        xm = X(mid)
        if xm.sum() < E:
            lo, xl = mid, xm
        else:
            hi, xh = mid, xm
        if hi - lo <= 1e-15 * max(1.0, abs(hi)):
            break
    Sl, Sh = xl.sum(), xh.sum()
    th = 0.0 if Sh - Sl <= 0 else (E - Sl) / (Sh - Sl)
    x = xl + th * (xh - xl)
    return lo + th * (hi - lo), x


def block_min(cl: MixtureCliff, X: Feasible, s, tol=1e-11):
    """argmin_{x in X} sum_t V_t(s_t + x_t), exactly.

    The staircase is handled by the decomposition of gh.core.solve_sep_qp
    (fill the violated prefix that needs the highest level at that level, fix
    it, repeat on the rest).  Its KKT argument only uses that the objective is
    separable with continuous, strictly increasing marginals, which holds
    here."""
    s = np.asarray(s, float)
    T, u, E = X.T, np.asarray(X.u, float), float(X.E)
    rows = np.arange(T)
    R = X.R
    if R is not None:
        R = np.maximum(R, 0.0)
        if R.max() <= 1e-12:
            R = None
    if R is None:
        return _fill_level(cl, rows, s, E, u)[1]
    tolE = tol * max(1.0, E)
    x = np.empty(T)
    lo, carried = 0, 0.0
    while lo < T:
        xs = _fill_level(cl, rows[lo:], s[lo:], E - carried, u[lo:])[1]
        if lo >= T - 1:
            x[lo:] = xs
            break
        Rs = R[lo:T - 1] - carried
        viol = np.flatnonzero(np.cumsum(xs)[:-1] < Rs - tolE)
        if viol.size == 0:
            x[lo:] = xs
            break
        best_k, best_nu, best_x = -1, -np.inf, None
        for k in viol:
            hi = lo + int(k) + 1
            nu_k, xk = _fill_level(cl, rows[lo:hi], s[lo:hi], float(Rs[k]),
                                   u[lo:hi])
            if best_x is None or nu_k >= best_nu:
                best_k, best_nu, best_x = int(k), nu_k, xk
        hi = lo + best_k + 1
        x[lo:hi] = best_x
        carried = float(R[hi - 1])
        lo = hi
    return x


# --------------------------------------------------------------------------
# certified planner (and the coordination dynamics that reach it)
# --------------------------------------------------------------------------

def fw_gap(cl: MixtureCliff, Xs, x):
    """sum_i G(y).(x_i - s_i) >= C(x) - C*, s_i = argmin_{X_i} G(y).s."""
    g = cl.marginal(x.sum(axis=0))
    return float(sum(g @ (x[i] - solve_sep_lp(g, X)) for i, X in
                     enumerate(Xs)))


def _line(cl, y, d):
    """argmin_{0 <= g <= 1} C(y + g d) by bisection on the derivative."""
    def dphi(g):
        return float(cl.marginal(y + g * d) @ d)
    if dphi(0.0) >= 0.0:
        return 0.0
    if dphi(1.0) <= 0.0:
        return 1.0
    lo, hi = 0.0, 1.0
    for _ in range(80):
        mid = 0.5 * (lo + hi)
        if dphi(mid) < 0.0:
            lo = mid
        else:
            hi = mid
    return 0.5 * (lo + hi)


def planner(cl: MixtureCliff, Xs, x0, method="gs", K=3000, tol=1e-12,
            cert_tol=1e-9, patience=3, fw_step=True):
    """Minimise C over the product of the feasible sets, from feasible x0.

    method="gs" (default): Gauss-Seidel sweeps; each operator in turn moves
    to its exact best response argmin_{x_i in X_i} C(y_-i + x_i).
    method="jacobi": the commitment-damped Jacobi iteration of
    gh.shade_jacobi, every operator moving the same exact line-search step
    toward its best response to the others' committed schedules.

    Both lower C every round.  With fw_step (default), each Gauss-Seidel
    sweep is followed by a Frank-Wolfe step with exact line search: every
    operator moves toward its linear best response to the current marginal
    G(y).  The cost depends on the schedules only through y = sum_i x_i, so
    a block's minimiser is not unique and one-operator-at-a-time moves can
    stall short of the optimum when an improvement needs two operators to
    move together (seen on the System+Local headroom at a 0.38% share:
    certificate 1.5e-5 after the sweeps stopped improving).  The
    Frank-Wolfe step lowers C whenever the certificate is positive, so the
    combined iteration cannot stall at a non-optimal point.  The run stops
    once the Frank-Wolfe certificate is at most cert_tol of the cost, or once
    the relative decrease has stayed below tol for `patience` rounds.  Jacobi needs far more rounds on this
    cost (the ramps make it ill-conditioned): on a CAISO instance two
    Gauss-Seidel sweeps reach a certificate of 1e-16.  Returns dict(x, cost,
    rounds, cert, hist), cert = Frank-Wolfe gap / cost."""
    x = np.array(x0, float)
    n = len(Xs)
    y = x.sum(axis=0)
    c = cl.cost(y)
    quiet = 0
    hist = [c]
    k = 0
    cert = np.inf
    for k in range(1, K + 1):
        if method == "gs":
            for i, X in enumerate(Xs):
                s_ = y - x[i]
                xi = block_min(cl, X, s_)
                # Safeguard: with a ramp far steeper than the rest of the
                # cost (1e-6 of the headroom, say) the block solve can lose
                # accuracy.  Keep the old block if the new one is not lower;
                # the certificate decides whether the result is accepted.
                if cl.cost(s_ + xi) <= cl.cost(y):
                    x[i] = xi
                    y = s_ + xi
            if fw_step:
                g_ = cl.marginal(y)
                sv = np.array([solve_sep_lp(g_, X) for X in Xs])
                gam = _line(cl, y, sv.sum(axis=0) - y)
                if gam > 0.0:
                    xn = x + gam * (sv - x)
                    if cl.cost(xn.sum(axis=0)) <= cl.cost(y):
                        x = xn
                        y = x.sum(axis=0)
        else:
            br = np.empty_like(x)
            for i, X in enumerate(Xs):
                br[i] = block_min(cl, X, y - x[i])
            d = br.sum(axis=0) - y
            g = _line(cl, y, d)
            x = x + g * (br - x)
            y = x.sum(axis=0)
        c_new = cl.cost(y)
        if c_new > c * (1.0 + 1e-12) + 1e-12:
            raise RuntimeError(f"cost rose from {c!r} to {c_new!r}")
        quiet = quiet + 1 if (c - c_new) <= tol * max(abs(c), 1e-300) else 0
        c = c_new
        hist.append(c)
        cert = fw_gap(cl, Xs, x) / max(abs(c), 1e-300)
        if cert <= cert_tol or quiet >= patience:
            break
    return dict(x=x, cost=c, rounds=k, cert=cert, hist=hist)
