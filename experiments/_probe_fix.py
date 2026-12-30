"""Throwaway: validate the repaired solve_sep_qp against scipy trust-constr.

Checks the instance E11 exposed, plus four random families, one of which
(varying envelope, spiky staircase) is the family the failure came from.
Not part of any reported result; the permanent version is in
tests/test_solver.py.
"""
import os
import sys
import warnings

import numpy as np
from scipy.optimize import Bounds, LinearConstraint, minimize

warnings.filterwarnings("ignore")
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "src"))

from gh.core import Feasible, solve_sep_qp


def reference(q, c, u, E, R, x0):
    T = len(q)
    f = lambda z: float(q @ z + c @ (z * z))            # noqa: E731
    cons = [LinearConstraint(np.ones((1, T)), E, E)]
    if R is not None and R.max() > 0:
        cons.append(LinearConstraint(np.tril(np.ones((T, T))), R, np.inf))
    best = None
    for s in (x0, np.clip(np.full(T, E / T), 0, u)):
        r = minimize(f, np.clip(s, 0, u), jac=lambda z: q + 2 * c * z,
                     bounds=Bounds(np.zeros(T), u), constraints=cons,
                     method="trust-constr",
                     options=dict(maxiter=3000, gtol=1e-12, xtol=1e-14))
        z = np.clip(r.x, 0, u)
        ok = (abs(z.sum() - E) < 1e-6 * max(1, E)
              and (R is None or np.all(np.cumsum(z) >= R - 1e-6 * max(1, E))))
        if ok and (best is None or f(z) < best):
            best = f(z)
    return best


def gen(rng, spiky, uniform):
    T = int(rng.integers(8, 25))
    E = float(rng.uniform(1, 10))
    u = (np.full(T, E * rng.uniform(0.2, 0.6)) if uniform
         else E * rng.uniform(0.05, 0.9, T))
    if u.sum() < E * 1.05:
        u = u * (E * 1.2 / u.sum())
    if spiky:
        R = np.zeros(T)
        j = int(rng.integers(1, T))
        R[j:] = rng.uniform(0.5, 0.98) * E
        for _ in range(int(rng.integers(0, 4))):
            i0 = int(rng.integers(0, T))
            R[i0:] = np.maximum(R[i0:], rng.uniform(0, 0.4) * E)
    else:
        done = np.clip(np.arange(T) / rng.uniform(2.0, T), 0, 1)
        R = 0.85 * E * done ** 1.7
    R = np.maximum.accumulate(np.minimum(R, np.cumsum(u) * 0.95))
    R = np.minimum(R, E)
    # curvature spanning three orders of magnitude, as the measured beta does
    c = 10.0 ** rng.uniform(-2, 1, T)
    q = rng.normal(0, 100, T)
    return q, c, u, E, R


def main():
    p = os.path.join(HERE, "_bad_block.npz")
    if os.path.exists(p):
        d = np.load(p)
        q, c, E, u, R = d["q"], d["c"], float(d["E"]), d["u"], d["R"]
        x = solve_sep_qp(q, c, Feasible(E=E, u=u, R=R))
        mine = float(q @ x + c @ (x * x))
        ref = reference(q, c, u, E, R, x)
        print("the block E11 exposed:")
        print(f"  repaired solve_sep_qp {mine:16.6f}")
        print(f"  trust-constr          {ref:16.6f}")
        print(f"  relative excess       {(mine-ref)/abs(ref):16.3e}   "
              f"feasible={Feasible(E=E, u=u, R=R).check(x, 1e-7)}")
        print()

    print("random families, 250 instances each:")
    print(f"{'family':>28s} {'worst rel excess':>17s} {'infeasible':>11s} "
          f"{'compared':>9s}")
    for uniform in (True, False):
        for spiky in (False, True):
            rng = np.random.default_rng(5)
            worst, nbad, ncmp = 0.0, 0, 0
            for _ in range(250):
                q, c, u, E, R = gen(rng, spiky, uniform)
                try:
                    X = Feasible(E=E, u=u, R=R)
                    x = solve_sep_qp(q, c, X)
                except ValueError:
                    continue
                if not X.check(x, 1e-7):
                    nbad += 1
                    continue
                ref = reference(q, c, u, E, R, x)
                if ref is None:
                    continue
                ncmp += 1
                worst = max(worst, (float(q @ x + c @ (x * x)) - ref)
                            / max(abs(ref), 1.0))
            name = (f"{'uniform' if uniform else 'varying'} u, "
                    f"{'spiky' if spiky else 'smooth'} R")
            print(f"{name:>28s} {worst:17.3e} {nbad:11d} {ncmp:9d}")


if __name__ == "__main__":
    main()
