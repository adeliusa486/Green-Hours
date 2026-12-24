"""Tests for gh.measured_cliff (the curtailment cliff with measured headroom).

Provenance: written with AI assistance for the IJCAI-27 revision.

  1. The breakpoint table reproduces the per-day definition: the marginal at
     random points equals the mean of the per-day marginals, and the value
     equals a fine numerical integral of it.
  2. block_min is optimal: its first-order (Frank-Wolfe) gap is zero to
     rounding, and no SciPy SLSQP run from random starts finds a lower cost.
  3. planner reaches the optimum over the product of the feasible sets: its
     certificate is small and SLSQP on the full n*T problem finds nothing
     lower.  The summed-parameter relaxation is a lower bound and is strictly
     loose on these heterogeneous instances.

Run:  python -m pytest tests/test_measured_cliff.py -q
"""
import os
import sys

import numpy as np
from scipy.optimize import minimize

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)),
                                "..", "src"))

from gh.core import Feasible, solve_sep_lp                   # noqa: E402
from gh.measured_cliff import (MixtureCliff, block_min, planner,  # noqa: E402
                               fw_gap)


def per_day_marginal(cl, t, y):
    """g_dt(y) straight from the definition, averaged over days."""
    out = 0.0
    for d in range(cl.D):
        h = cl.H[d, t]
        mlo, blo, mhi, bhi = cl.m_lo[t], cl.b_lo[t], cl.m_hi[t], cl.b_hi[t]
        if h <= 0:
            out += mhi + 2 * bhi * y
            continue
        w = min(cl.ramp, h)
        L, Rr = h - w / 2, h + w / 2
        if y < L:
            out += mlo + 2 * blo * y
        elif y < Rr:
            gL = mlo + 2 * blo * L
            out += gL + (mhi - gL) * (y - L) / w
        else:
            out += mhi + 2 * bhi * (y - Rr)
    return out / cl.D


def random_cliff(rng, D=12, T=6):
    H = rng.uniform(0, 30, (D, T)) * (rng.random((D, T)) < 0.5)
    m_hi = rng.uniform(300, 500, T)
    b_hi = rng.uniform(1e-3, 1e-2, T)
    return MixtureCliff(H, m_hi, b_hi, ramp=float(rng.uniform(0.5, 4.0)))


def random_feasible(rng, T, E=None):
    E = float(rng.uniform(5, 60)) if E is None else E
    cap = rng.uniform(0.15, 0.9)
    u = np.full(T, E * cap)
    while u.sum() < 1.05 * E:
        u *= 1.2
    sl = rng.uniform(1.5, T)
    done = np.clip(np.arange(T) / sl, 0, 1)
    R = np.maximum.accumulate(np.minimum(0.85 * E * done ** 1.7,
                                         np.cumsum(u) * 0.9))
    return Feasible(E=E, u=u, R=R)


def test_table_matches_definition():
    rng = np.random.default_rng(0)
    for _ in range(20):
        cl = random_cliff(rng)
        for t in range(cl.T):
            ys = rng.uniform(0, 60, 15)
            got = cl.marginal(ys, rows=np.full(15, t))
            want = np.array([per_day_marginal(cl, t, y) for y in ys])
            assert np.max(np.abs(got - want)) <= 1e-9 * np.max(np.abs(want))
            y = float(rng.uniform(1, 60))
            grid = np.linspace(0, y, 20001)
            gv = cl.marginal(grid, rows=np.full(len(grid), t))
            integral = float(np.trapz(gv, grid))
            v = float(cl.value(np.array([y]), rows=np.array([t]))[0])
            assert abs(v - integral) <= 1e-6 * max(1.0, abs(integral))


def test_block_min_is_optimal():
    rng = np.random.default_rng(1)
    for _ in range(40):
        T = int(rng.integers(4, 9))
        cl = random_cliff(rng, T=T)
        X = random_feasible(rng, T)
        s = rng.uniform(0, 25, T)
        x = block_min(cl, X, s)
        assert X.check(x, tol=1e-9)
        g = cl.marginal(s + x)
        lp = solve_sep_lp(g, X)
        gap = float(g @ (x - lp))
        f = float(cl.value(s + x).sum())
        assert gap <= 1e-9 * max(1.0, abs(f)), gap
        cons = [{"type": "eq", "fun": lambda z: z.sum() - X.E}]
        cons += [{"type": "ineq", "fun": (lambda z, k=k: np.cumsum(z)[k]
                                          - X.R[k])} for k in range(T)]
        for trial in range(2):
            z0 = np.full(T, X.E / T) if trial == 0 else lp
            r = minimize(lambda z: float(cl.value(s + z).sum()), z0,
                         jac=lambda z: cl.marginal(s + z), method="SLSQP",
                         bounds=[(0, ui) for ui in X.u], constraints=cons,
                         options=dict(ftol=1e-14, maxiter=500))
            if r.success and X.check(r.x, tol=1e-7):
                assert float(cl.value(s + r.x).sum()) >= f - 1e-7 * abs(f)


def test_planner_is_certified_and_beats_slsqp():
    rng = np.random.default_rng(2)
    loose = 0
    for _ in range(6):
        T, n = 6, 3
        cl = random_cliff(rng, D=8, T=T)
        Xs = [random_feasible(rng, T) for _ in range(n)]
        x0 = np.array([solve_sep_lp(np.arange(T, dtype=float), X) for X in Xs])
        r = planner(cl, Xs, x0, tol=1e-14, cert_tol=1e-10, patience=5,
                    K=5000)
        assert r["cert"] <= 1e-8, r["cert"]
        rj = planner(cl, Xs, x0, method="jacobi", tol=1e-15, cert_tol=1e-9,
                     patience=10, K=20000)
        assert abs(rj["cost"] - r["cost"]) <= 1e-7 * r["cost"]
        assert all(X.check(r["x"][i], tol=1e-9) for i, X in enumerate(Xs))
        assert abs(fw_gap(cl, Xs, r["x"]) / r["cost"] - r["cert"]) < 1e-15
        # full n*T SLSQP
        def f(z):
            return cl.cost(z.reshape(n, T).sum(0))

        def jac(z):
            return np.tile(cl.marginal(z.reshape(n, T).sum(0)), n)
        cons, bnds = [], []
        for i, X in enumerate(Xs):
            sl = slice(i * T, (i + 1) * T)
            cons.append({"type": "eq", "fun": (lambda z, sl=sl, E=X.E:
                                               z[sl].sum() - E)})
            for k in range(T):
                cons.append({"type": "ineq",
                             "fun": (lambda z, sl=sl, k=k, R=X.R:
                                     np.cumsum(z[sl])[k] - R[k])})
            bnds += [(0, ui) for ui in X.u]
        rs = minimize(f, x0.ravel(), jac=jac, method="SLSQP", bounds=bnds,
                      constraints=cons, options=dict(ftol=1e-15, maxiter=2000))
        if rs.success:
            assert f(rs.x) >= r["cost"] * (1 - 1e-8)
        # the summed-parameter relaxation is a lower bound
        agg = Feasible(E=sum(X.E for X in Xs), u=sum(X.u for X in Xs),
                       R=sum(X.R for X in Xs))
        ya = block_min(cl, agg, np.zeros(T))
        lb = cl.cost(ya)
        assert lb <= r["cost"] * (1 + 1e-9)
        loose += lb < r["cost"] * (1 - 1e-6)
    assert loose >= 1
