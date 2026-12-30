"""Throwaway probe: does solve_sep_qp stay exact when the power envelope is
NON-UNIFORM across slots?  Every instance in tests/test_solver.py and every
synthetic instance in E3 uses a flat envelope; the trace-derived sets of E11 do
not, and E11 produced a cost ratio below one, which is impossible unless a
solve is wrong.  Not part of any reported result."""
import os
import sys

import numpy as np
from scipy.optimize import minimize

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "src"))

from gh.core import Feasible, solve_sep_qp


def slsqp(q, c, X, x0):
    f = lambda z: float(q @ z + c @ (z * z))            # noqa: E731
    g = lambda z: q + 2 * c * z                          # noqa: E731
    cons = [{"type": "eq", "fun": lambda z: z.sum() - X.E,
             "jac": lambda z: np.ones_like(z)}]
    if X.R is not None and X.R.max() > 0:
        cons.append({"type": "ineq", "fun": lambda z: np.cumsum(z) - X.R,
                     "jac": lambda z: np.tril(np.ones((len(z), len(z))))})
    best = None
    for start in (x0, np.full(len(q), X.E / len(q))):
        r = minimize(f, np.clip(start, 0, X.u), jac=g,
                     bounds=[(0.0, float(u)) for u in X.u], constraints=cons,
                     method="SLSQP", options=dict(maxiter=4000, ftol=1e-16))
        v = f(np.clip(r.x, 0, X.u))
        ok = (abs(r.x.sum() - X.E) < 1e-7 * max(1, X.E)
              and (X.R is None or np.all(np.cumsum(r.x) >= X.R - 1e-7)))
        if ok and (best is None or v < best):
            best = v
    return best


def run(T=24, n=400, uniform_u=True, staircase=True, seed=0):
    rng = np.random.default_rng(seed)
    worst, n_bad, n_cmp = 0.0, 0, 0
    for _ in range(n):
        E = float(rng.uniform(1.0, 10.0))
        if uniform_u:
            u = np.full(T, E * rng.uniform(0.2, 0.6))
        else:
            u = E * rng.uniform(0.05, 0.9, T)
        if u.sum() < E * 1.05:
            u = u * (E * 1.2 / u.sum())
        if staircase:
            done = np.clip(np.arange(T) / rng.uniform(2.0, 24.0), 0, 1)
            R = np.maximum.accumulate(
                np.minimum(0.85 * E * done ** 1.7, np.cumsum(u) * 0.9))
        else:
            R = None
        X = Feasible(E=E, u=u, R=R)
        q = rng.normal(0, 100, T)
        c = rng.uniform(0.01, 2.0, T)
        x = solve_sep_qp(q, c, X)
        if not X.check(x, tol=1e-7):
            n_bad += 1
            continue
        mine = float(q @ x + c @ (x * x))
        ref = slsqp(q, c, X, x)
        if ref is None:
            continue
        n_cmp += 1
        rel = (mine - ref) / max(abs(ref), 1.0)
        worst = max(worst, rel)
    return worst, n_bad, n_cmp


if __name__ == "__main__":
    print(f"{'envelope':>12s} {'staircase':>10s} {'worst rel excess':>17s} "
          f"{'infeasible':>11s} {'compared':>9s}")
    for uu in (True, False):
        for st in (True, False):
            w, nb, nc = run(uniform_u=uu, staircase=st, seed=1)
            print(f"{'uniform' if uu else 'varying':>12s} "
                  f"{str(st):>10s} {w:17.3e} {nb:11d} {nc:9d}")
