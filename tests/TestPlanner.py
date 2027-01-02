"""The mixed-integer planner for nonconvex responses (gh.Response.best_plan).

Run:  python -m pytest tests/TestPlanner.py -q
"""
import itertools
import os
import sys

import numpy as np
import pytest

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "src"))
from gh import Curves as curves, Fast as fast                             # noqa: E402
from gh.Response import best_plan, isotonic_curve, undercut, value        # noqa: E402


def test_plan_on_which_an_old_solver_failed():
    """HiGHS as contained in SciPy 1.11 calls a plan optimal here that SHADE beats by
    0.2%.  `old` holds the cost and the bound that it returned, in kg/MWh.  The optimum
    was confirmed with SCIP."""
    d = np.load(os.path.join(HERE, "PlannerRegression.npz"))
    g = fast.Game(**{k: d[k] for k in ("a", "m", "b", "E", "U", "R", "pen")}, arrival=None)
    grid, W, E = d["grid"], d["W"], d["E"].sum()
    top = np.minimum(g.U.sum(0), E)
    x, cost, bound = best_plan(grid, W, g, gap=1e-5, limit=120.0)
    rule = value(grid, W, curves.shade(isotonic_curve(grid, W, top), g, tol=1e-5)[0].sum(0))
    assert undercut(bound, [cost, rule]) == 0.0 and d["old"][1] > 1.002 * rule / E
    assert abs(cost / E - 410.874993) < 1e-3 and cost <= rule
    assert np.abs(x.sum(1) - d["E"]).max() < 1e-6 * E


@pytest.mark.parametrize("seed", range(12))
def test_against_enumeration(seed):
    """One agent without deadlines.  Some cheapest plan leaves at most one hour between
    two breakpoints of the cost, so all candidates can be listed."""
    rng = np.random.default_rng(seed)
    T, K = 4, 7
    grid = np.r_[0.0, np.sort(rng.uniform(0.05, 1.0, K - 2)), 1.0]
    W = np.c_[np.zeros(T), np.cumsum(rng.uniform(0.0, 3.0, (T, K - 1))
                                     * np.diff(grid), axis=1)]
    E = rng.uniform(1.2, 3.2)
    one = np.ones((1, T))
    g = fast.Game(a=one[0], m=one[0], b=one[0], E=np.array([E]), U=one, R=0 * one,
                  pen=0 * one, arrival=None)
    best = np.inf
    for t in range(T):
        rest = [s for s in range(T) if s != t]
        for k in itertools.product(range(K), repeat=T - 1):
            left = E - grid[list(k)].sum()
            if -1e-12 <= left <= 1.0 + 1e-12:
                best = min(best, sum(W[s, j] for s, j in zip(rest, k))
                           + np.interp(left, grid, W[t]))
    x, cost, bound = best_plan(grid, W, g, gap=1e-7, limit=60.0)
    assert abs(cost - best) < 1e-6 and bound <= best + 1e-6
    assert abs(value(grid, W, x.sum(0)) - cost) < 1e-9
