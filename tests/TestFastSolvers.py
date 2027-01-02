"""The compiled solvers of gh.Fast agree with the reference solvers of gh.core, and
Algorithm 1 as printed in the paper reaches the certified optimum."""
import os
import sys

import numpy as np
import pytest

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path[:0] = [os.path.join(HERE, "..", "src"), os.path.join(HERE, "..", "experiments")]

from gh import Fast as fast                                                    # noqa: E402
from gh.baselines import planner_value                                 # noqa: E402
from gh.core import Feasible, _lp_greedy, solve_sep_qp                 # noqa: E402
from gh.instances import make_instance                                 # noqa: E402
from gh.shade_jacobi import fw_gap, potential_jacobi                   # noqa: E402


def _random_block(rng, T, kind):
    u = rng.uniform(0.2, 2.0, T)
    if kind == "zeros":
        u[rng.random(T) < 0.3] = 0.0
        u[-1] = 1.0
    E = float(rng.uniform(0.05, 0.95) * u.sum())
    R = np.zeros(T)
    if kind != "free":
        need, room = 0.0, 0.0
        for t in range(T):
            room += u[t]
            need = max(need, min(rng.uniform(0, 1.0) * E * (t + 1) / T, room))
            R[t] = need if rng.random() < 0.5 else (R[t - 1] if t else 0.0)
        R = np.minimum(np.maximum.accumulate(R), E)
    q = rng.normal(400, 120, T)
    if kind == "ties":
        q = np.round(q / 100) * 100
    c = 10.0 ** rng.uniform(-6, 1, T)
    if kind == "equal":
        c[:] = 0.01
    return q, c, Feasible(E, u, R)


@pytest.mark.parametrize("kind", ["free", "stairs", "ties", "zeros", "equal"])
def test_qp_and_lp_match_reference(kind):
    rng = np.random.default_rng(7)
    for _ in range(250):
        T = int(rng.integers(2, 60))
        q, c, X = _random_block(rng, T, kind)
        x0 = solve_sep_qp(q, c, X)
        x1 = fast.qp_batch(q[None], c, np.array([X.E]), X.u[None], X.R[None])[0]
        assert X.check(x1, tol=1e-7)
        f = lambda v: float(q @ v + c @ (v * v))
        assert abs(f(x1) - f(x0)) <= 1e-9 * max(1.0, abs(f(x0)))
        assert np.max(np.abs(x1 - x0)) <= 1e-6 * max(1.0, X.E)
        l0 = _lp_greedy(q, X)
        l1 = fast.lp_batch(q[None], np.array([X.E]), X.u[None], X.R[None])[0]
        assert X.check(l1, tol=1e-7)
        assert abs(float(q @ l1) - float(q @ l0)) <= 1e-9 * abs(float(q @ l0))


def test_algorithm_1_matches_reference_planner():
    for seed in range(4):
        inst = make_instance(n=12, T=48, seed=seed)
        g = fast.Game(inst)
        x, info = fast.shade(g, tol=1e-9)
        C = planner_value(inst)
        assert info["certificate"] <= 1e-9
        assert abs(g.cost(x) / C - 1.0) < 1e-7
        assert abs(fast.certificate(g, x) - fw_gap(inst, x)) <= 1e-7 * C
        assert abs(g.cost(x) - inst.social(x)) <= 1e-12 * C


def test_dropouts_reach_the_same_optimum_and_cost_never_rises():
    rng = np.random.default_rng(3)
    g = fast.Game(make_instance(n=16, T=48, seed=1))
    best = fast.shade(g, tol=1e-9)[0]
    for step in ("line", "fixed"):
        for present in (1.0, 0.5, 0.2, 1 / 16):
            x, info = fast.shade(g, tol=1e-7, step=step, present=present, rng=rng,
                                 K=60000, full=True)
            t = np.array(info["trace"])
            assert np.all(np.diff(t) <= 1e-12 * t[0])
            assert info["certificate"] <= 1e-7
            assert abs(g.cost(x) / g.cost(best) - 1.0) < 1.1e-7


def test_equilibrium_matches_reference():
    for seed in range(3):
        inst = make_instance(n=10, T=48, seed=seed)
        g = fast.Game(inst)
        x = fast.equilibrium(g)
        assert fast.equilibrium_gain(g, x) < 1e-8
        x0 = potential_jacobi(inst)[0]
        assert abs(g.cost(x) / g.cost(x0) - 1.0) < 1e-6
