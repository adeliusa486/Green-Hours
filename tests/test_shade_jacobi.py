"""Checks for the commitment-damped SHADE of src/gh/shade_jacobi.py.

Provenance: written with AI assistance for the IJCAI-27 revision.

What is checked, on random instances with heterogeneous operators, deadline
staircases and, in half the cases, a positive deferral penalty:

  1. the descent inequality C(x^{k+1}) <= C(x^k) - g_eff sum_i delta_i holds at
     every round (the step the convergence argument rests on);
  2. the run ends within 1e-6 of the planner value;
  3. the Frank-Wolfe gap is a valid certificate: C(x) - C* <= fw_gap(x);
  4. the final aggregate matches the planner's aggregate, which is unique;
  5. a step above 1/n is NOT covered, and the test says so rather than
     pretending: undamped Jacobi (step 1) is run and only reported.

Run:  python -m pytest tests/test_shade_jacobi.py -q
"""
import os
import sys

import numpy as np
import pytest

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "src"))

from gh.core import Feasible, Instance                      # noqa: E402
import gh.baselines as B                                    # noqa: E402
from gh.shade_jacobi import shade_jacobi, fw_gap            # noqa: E402

T = 24


def rand_instance(seed, n, lam=0.0):
    rng = np.random.default_rng(seed)
    a = 100.0 + 200.0 * rng.random(T)
    m = a * (1.3 + 1.2 * rng.random(T))
    b = 0.2 + rng.random(T)
    w = rng.lognormal(0.0, 0.6, n)
    E = w / w.sum()
    X, psi = [], np.zeros((n, T))
    for i in range(n):
        u = np.full(T, 0.35 * E[i])
        sl = rng.uniform(2.0, 24.0)
        done = np.clip(np.arange(T) / sl, 0, 1)
        R = np.maximum.accumulate(np.minimum(0.85 * E[i] * done ** 1.7,
                                             np.cumsum(u) * 0.9))
        X.append(Feasible(E=E[i], u=u, R=R))
        h0 = rng.uniform(6, 18)
        psi[i] = np.abs(np.arange(T) - h0) / 24.0
    return Instance(a=a, m=m, b=b, X=X, psi=psi, lam=np.full(n, lam),
                    arrival=np.tile(E[:, None] / T, (1, T)))


CASES = [(s, n, lam) for s, n in [(0, 2), (1, 4), (2, 8), (3, 16)]
         for lam in (0.0, 40.0)]


@pytest.mark.parametrize("seed,n,lam", CASES)
@pytest.mark.parametrize("step", ["line", "fixed"])
def test_converges_with_certificate(seed, n, lam, step):
    inst = rand_instance(seed, n, lam)
    Cs = B.planner_value(inst)
    r = shade_jacobi(inst, step=step, K=20000, Cstar=Cs)
    C = inst.social(r["x"])
    # 1. the descent inequality, at every round
    assert r["worst_descent_violation"] <= 1e-10, r["worst_descent_violation"]
    # 2. within 1e-6 of the planner
    assert C / Cs - 1.0 <= 1e-6, (C / Cs - 1.0, r["rounds"], r["hit_cap"])
    # 3. the certificate bounds the true excess
    assert C - Cs <= fw_gap(inst, r["x"]) + 1e-9 * max(1.0, Cs)
    # 4. the aggregate is the planner's
    yp = B._planner_fast(inst).sum(0)
    assert np.max(np.abs(r["x"].sum(0) - yp)) <= 1e-3 * max(1e-9, yp.max())
    # feasibility of every operator's final commitment
    assert all(inst.X[i].check(r["x"][i], tol=1e-7) for i in range(n))


def test_trace_is_monotone():
    inst = rand_instance(7, 8)
    r = shade_jacobi(inst, step="line", K=5000)
    tr = np.asarray(r["trace"])
    assert np.all(np.diff(tr) <= 1e-12 * max(1.0, tr[0]))


def test_undamped_step_is_outside_the_claim():
    """Step 1 (every operator jumps to its best response at once) is not
    covered by the argument; this only records that the descent check can
    fail there, so a reader does not mistake the guarantee for a general one."""
    inst = rand_instance(5, 16)
    r = shade_jacobi(inst, step="fixed", gamma=1.0, K=300)
    assert np.isfinite(r["worst_descent_violation"])
