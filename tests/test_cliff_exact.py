"""Tests for experiments/cliff_exact.py (exact minimiser of a cliff cost).

Provenance: written with AI assistance for the IJCAI-27 revision.

  1. level_point hits the target total on a one-day cliff whose headroom
     slope is as flat as R15's (2 b_lo about 1e-8).  Inverting the marginal by
     division (cl.marginal_inv) misses the total by up to 8e-7 of it on these
     instances, and by 1.6e-3 MWh on R15's 2024-07-03; the version built from
     the nodes misses by 2.5e-12.
  2. On random small instances (T = 6, rank table by LP over all 64 hour
     sets) the decomposition's point splits into feasible schedules, R11's
     certificate on them is zero to rounding, and R11's planner run to its own
     certificate finds no lower cost.

Run:  python -m pytest tests/test_cliff_exact.py -q
"""
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "src"))
sys.path.insert(0, os.path.join(HERE, "..", "experiments"))
sys.path.insert(0, HERE)

from gh.core import solve_sep_lp                              # noqa: E402
from gh.measured_cliff import MixtureCliff, planner, fw_gap   # noqa: E402
from cliff_exact import level_point, decompose, split, exact_point  # noqa
from test_measured_cliff import random_cliff, random_feasible  # noqa: E402


def rank_table(Xs, T):
    """F(S) = sum_i max_{x in X_i} x(S) for every S, by LP."""
    F = np.zeros(1 << T)
    for S in range(1, 1 << T):
        c = -np.array([(S >> t) & 1 for t in range(T)], float)
        F[S] = sum(-c @ solve_sep_lp(c, X) for X in Xs)
    return F


def test_level_point_on_flat_headroom():
    rng = np.random.default_rng(3)
    T = 24
    for _ in range(20):
        H = rng.uniform(0, 1000, (1, T)) * (rng.random((1, T)) < 0.6)
        b_hi = rng.uniform(2e-6, 8e-6, T)
        cl = MixtureCliff(H, rng.uniform(300, 450, T), b_hi, ramp=1.0)
        rows = np.flatnonzero(rng.random(T) < 0.6)
        if rows.size == 0:
            continue
        for K in rng.uniform(0, 1.5 * H[0, rows].sum() + 50, 10):
            y = level_point(cl, rows, K)
            assert y.min() >= 0.0
            assert abs(y.sum() - K) <= 1e-9 * max(K, 1.0)


def test_decomposition_is_optimal():
    rng = np.random.default_rng(11)
    T = 6
    for trial in range(12):
        cl = (random_cliff(rng, D=1, T=T) if trial % 2 else
              random_cliff(rng, D=8, T=T))
        Xs = [random_feasible(rng, T) for _ in range(4)]
        F = rank_table(Xs, T)
        y, _ = decompose(cl, F)
        x = split(Xs, y)
        for xi, X in zip(x, Xs):
            assert X.check(xi, tol=1e-7)
        c = cl.cost(x.sum(axis=0))
        assert fw_gap(cl, Xs, x) <= 1e-9 * c
        r = exact_point(cl, F, Xs)
        assert r["cert"] <= 1e-9
        # any planner point is feasible, so its cost bounds C* from above
        x0 = np.array([solve_sep_lp(rng.uniform(0, 1, T), X) for X in Xs])
        ref = planner(cl, Xs, x0, K=200, tol=1e-15, cert_tol=1e-11,
                      patience=5)
        assert c <= ref["cost"] * (1.0 + 1e-9)
