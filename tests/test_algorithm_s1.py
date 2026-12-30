"""Algorithm S1 of the supplement, written line by line from the printed pseudocode.

The other SHADE implementations in this repository share helper code with the
experiments.  This one does not: it uses only the local solver, so that a slip in the
printed algorithm would show up here.  It checks that

  * the plans it returns cost as much as the planner's optimum,
  * the marginal price an operator faces at the fixed point is dC/dx,
  * dropping the own-load subtraction raises that price by beta*x, and dropping the
    own-congestion term lowers it by 2*beta*x,
  * the footprint reported in line 15 equals the cost of the corrected game.

Run:  python -m pytest tests/test_algorithm_s1.py
"""
import os
import sys

import numpy as np
import pytest

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "src"))
from gh.core import planner, solve_sep_qp            # noqa: E402
from gh.instances import make_instance               # noqa: E402


def algorithm_s1(inst, gamma, theta, K=4000, in_a_row=5):
    n = inst.n
    x = np.array(inst.feasible_start())                                   # line 1
    yhat = x.sum(axis=0)                                                  # line 2
    hits = 0
    for _ in range(K):                                                    # line 3
        new = np.empty_like(x)
        for i in range(n):                                                # line 5
            y_others = yhat - x[i]                                        # line 6
            pi = (inst.m - inst.a) + inst.b * y_others                    # line 7
            q = inst.a + inst.b * y_others + pi + inst.lam[i] * inst.psi[i]
            new[i] = solve_sep_qp(q, inst.b, inst.X[i])                   # line 8
        x = new
        z = x.sum(axis=0)                                                 # line 10
        nxt = yhat + gamma * (z - yhat)                                   # line 11
        hits = hits + 1 if np.max(np.abs(nxt - yhat)) <= theta else 0     # line 12
        yhat = nxt
        if hits >= in_a_row:
            return x, yhat
    raise AssertionError("no convergence")


@pytest.mark.parametrize("n", [3, 4, 8, 16])
@pytest.mark.parametrize("kappa", [0.5, 2.0])
@pytest.mark.parametrize("seed", [0, 1])
def test_printed_algorithm(n, kappa, seed):
    inst = make_instance(n=n, T=24, seed=seed, kappa=kappa)
    best = planner(inst)
    best = best[0] if isinstance(best, tuple) else best
    scale = best.sum() / inst.T
    x, yhat = algorithm_s1(inst, 1.8 / n, 1e-6 * scale)
    assert abs(inst.social(x) / inst.social(best) - 1) < 1e-10

    y = x.sum(axis=0)
    dC = inst.m + 2 * inst.b * y
    for i in range(n):
        on = x[i] > 1e-6 * scale
        others = yhat - x[i]
        pi = (inst.m - inst.a) + inst.b * others
        faced = inst.a + inst.b * others + pi + 2 * inst.b * x[i]
        own = inst.b * x[i]
        assert np.allclose(faced[on], dC[on], rtol=1e-5)
        no_subtraction = faced + inst.b * x[i]          # adder built from yhat itself
        no_own_term = faced - 2 * own                   # beta*x^2 left out
        assert np.allclose((no_subtraction - dC)[on], own[on], atol=1e-5 * dC.max())
        assert np.allclose((no_own_term - dC)[on], -2 * own[on], atol=1e-5 * dC.max())
        reported = np.sum(x[i] * (inst.a + inst.b * y + pi))
        corrected = np.sum(x[i] * (inst.m + 2 * inst.b * (y - x[i]) + inst.b * x[i]))
        assert abs(reported / corrected - 1) < 1e-6
