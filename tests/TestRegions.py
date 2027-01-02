"""The game over (hour, grid) of experiments/N17Regions.py.

Without mobile agents it has to fall apart into the three separate games.  With them,
plans have to respect every limit when the constraints are written down again from the
separate games, and the cheapest plans have to match an independent linear solver.
"""
import os
import sys

import numpy as np
import pytest
from scipy.optimize import linprog

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path[:0] = [os.path.join(HERE, "..", "src"), os.path.join(HERE, "..", "experiments")]

import N17Regions as N                                      # noqa: E402
from N5Rules import agnostic, capped                        # noqa: E402
from gh import Fast as fast                                 # noqa: E402

SHIFT = [N.BEHIND[b] for b in N.BAS]


def constraints(w, i):
    """Upper limits per slot and the deadline inequalities A x <= -need of agent i."""
    j, k = divmod(i, 32)
    g = w.games[j]
    mobile = w.L[i] == N.S
    top = np.zeros((N.H, N.G))
    A = np.zeros((N.H, N.S))
    for l in range(N.H):                       # hour l of the agent's own day
        h = (l + SHIFT[j]) % N.H
        for r in range(N.G):
            if mobile or r == j:
                top[h, r] = g.U[k, l]
            A[l:, N.G * h + r] = -1.0
    return top.ravel(), A, -g.R[k], g.E[k]


@pytest.mark.parametrize("share,seed", [(N.TODAY, 0), (0.01, 5)])
def test_without_mobile_agents_the_grids_fall_apart(share, seed):
    w = N.Regions(share, seed, 0.0)
    alone = lambda f: sum(g.cost(f(g)) for g in w.games)
    assert w.cost(w.equilibrium()) == pytest.approx(alone(fast.equilibrium), rel=1e-9)
    assert w.cost(w.settle(w.m, 2.0)[0]) == pytest.approx(
        alone(lambda g: fast.optimum(g, tol=1e-10)[0]), rel=1e-9)
    assert w.cost(w.cheapest(w.m)) == pytest.approx(
        alone(lambda g: fast.fixed_signal(g, g.m)), rel=1e-12)
    assert w.cost(w.capped(0.13)) == pytest.approx(
        alone(lambda g: fast.fixed_signal(capped(g, 0.13), g.m)), rel=1e-12)
    assert w.cost(w.arrival) == pytest.approx(alone(agnostic), rel=1e-12)


@pytest.mark.parametrize("mobile", [0.5, 1.0])
def test_plans_are_feasible_and_the_answers_are_best(mobile):
    w = N.Regions(0.01, 3, mobile)
    assert np.sum(w.L == N.S) == round(96 * mobile)
    best, _ = w.settle(w.m, 2.0)
    nash = w.equilibrium()
    grad = w.m + 2 * w.b * nash.sum(0)
    X = [best, nash, w.cheapest(w.m), w.cheapest(grad), w.arrival]
    rng = np.random.default_rng(0)
    for i in range(w.n):
        top, A, need, E = constraints(w, i)
        for x in X:
            assert np.all(x[i] >= -1e-9 * E) and np.all(x[i] <= top + 1e-9 * E)
            assert np.all(A @ x[i] <= need + 1e-9 * E)
            assert x[i].sum() == pytest.approx(E, rel=1e-9)
        if i in rng.permutation(w.n)[:12] or i < 4:
            for s, x in ((w.m, X[2]), (grad, X[3])):
                r = linprog(s, A_ub=A, b_ub=need, A_eq=np.ones((1, N.S)), b_eq=[E],
                            bounds=np.stack([np.zeros(N.S), top], 1), method="highs")
                assert r.status == 0 and s @ x[i] == pytest.approx(r.fun, rel=1e-8)
    # the optimum by its certificate, the equilibrium by the best deviation
    assert w.certificate(best) <= 1e-10 * w.cost(best)
    assert w.gain(nash) <= 1e-9
    # moving can only help the planner
    assert w.cost(best) < w.cost(N.Regions(0.01, 3, 0.0).settle(w.m, 2.0)[0])


def test_shade_reaches_the_optimum_here_too():
    w = N.Regions(N.TODAY, 2, 0.5)
    best, _ = w.settle(w.m, 2.0)
    x, rounds, gap = w.shade(w.equilibrium())
    assert gap <= 1e-5 and w.cost(x) / w.cost(best) - 1 <= gap + 1e-10 and rounds <= 200
