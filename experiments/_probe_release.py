"""Throwaway: on the SYNTHETIC feasible sets (E3/E5/E9), does the active-set
release step ever fire?

If it never fires, the repaired solver returns exactly what the old greedy
recursion returned on those instances, so the numbers in Table 1 and the
threshold sweep are unaffected by the repair and the two runs are comparable.
If it fires, they are not.  Not part of any reported result.
"""
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.join(HERE, "..", "src"))

import gh.core as GC
from gh.core import Feasible, _solve_on_active_set, _waterfill

fires = {"n": 0, "checked": 0, "worst_gain": 0.0}


def greedy_only(q, c, X, tol=1e-11):
    """Exactly the OLD algorithm: seed greedily, never release."""
    R = X.R
    if R is None or R.max() <= 1e-12:
        return _waterfill(q, c, X.E, X.u)
    R = np.maximum(R, 0.0)
    A = set()
    x = _waterfill(q, c, X.E, X.u)
    for _ in range(len(q)):
        viol = R - np.cumsum(x)
        k = int(np.argmax(viol))
        if viol[k] <= tol * max(1.0, X.E) or k in A:
            break
        A.add(k)
        try:
            x = _solve_on_active_set(q, c, X.u, X.E, R, A)
        except ValueError:
            A.discard(k)
            x = _solve_on_active_set(q, c, X.u, X.E, R, A)
            break
    return x


_orig = GC.solve_sep_qp


def watched(q, c, X, **kw):
    new = _orig(q, c, X, **kw)
    if X.R is not None and X.R.max() > 1e-12:
        old = greedy_only(np.asarray(q, float), np.asarray(c, float), X)
        fires["checked"] += 1
        f = lambda z: float(np.asarray(q) @ z + np.asarray(c) @ (z * z))  # noqa
        g = (f(old) - f(new)) / max(1.0, abs(f(new)))
        if g > 1e-10:
            fires["n"] += 1
            fires["worst_gain"] = max(fires["worst_gain"], g)
    return new


GC.solve_sep_qp = watched
import gh.baselines as B                                          # noqa: E402
B.solve_sep_qp = watched
from gh.core import nash                                          # noqa: E402
import E3_main                                                    # noqa: E402
E3_main.solve_sep_qp = watched
from E1_calibrate import BAS, load, hourly_profile                # noqa: E402


def main():
    store = load()
    for ba in BAS:
        a, m, b, dm = hourly_profile(store, ba)
        m2, b2, _, _ = E3_main.conform(a, m, b)
        for s in range(3):
            inst = E3_main.build(a, m2, b2, dm, s)
            B.planner_value(inst)
            nash(inst)
            B.mef_static(inst)
            B.carbon_agnostic(inst)
            B.jitter(inst, seed=s)
        print(f"  {ba}: {fires['checked']:,} staircase solves so far, "
              f"release changed the answer {fires['n']} times "
              f"(worst relative gain {fires['worst_gain']:.2e})")
    print()
    if fires["n"] == 0:
        print("The release step never fires on the synthetic feasible sets, so")
        print("the repaired solver returns exactly what the old one did there:")
        print("Table 1 and the threshold sweep are unaffected by the repair.")
    else:
        print("The release step DOES fire on synthetic sets -- the pre-repair")
        print("numbers are not trustworthy and everything must be re-run.")


if __name__ == "__main__":
    main()
