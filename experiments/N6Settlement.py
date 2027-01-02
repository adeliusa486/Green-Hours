"""N6: what operators report under SHADE, what a lie can gain, and the pivotal settlement.

Settlements of operator i, with V the emissions that a total load causes:
  average   sum_t x_it (AEF_t + beta_t y_t)
  SHADE     V(y) - V(y - x_i), the reported rate plus the adder
  pivotal   V(y) + P(others) - (optimal cost of the others without i)
  toll      sum_t x_it MEF_t(y_t), the marginal factor at the realized load
Theory: SHADE <= pivotal <= toll, and pivotal - SHADE <= sum_t beta_t x_it^2.

calibrated  the three regions at 0.38% and 5% of demand
attack      synthetic games with strong congestion.  Operator 0 declares a false
            plan, the others settle on it, operator 0 then runs its best plan.  Sixty
            plans are tried: packed ones, made against the load of the others, and
            random ones.

Run:  python experiments/N6Settlement.py [WORKERS]    -> results/N6.json
"""
import os
import sys
import time
from multiprocessing import Pool

import numpy as np

from rev_common import BAS, TODAY, prof, regions, save
from E9_threshold import build
from gh import Fast as fast
from gh.instances import make_instance

NS = (2, 3, 4, 8, 16, 32)
TRIES = 60
TOL = 1e-7                          # of the total cost, for the others' answer to a lie


def V(g, y):
    return float(np.sum(g.m * y + g.b * y * y))


def without(g, i):
    return g.only([j for j in range(g.n) if j != i])


def pivotal(g, x, i, tol=1e-9):
    o = without(g, i)
    z = fast.shade(o, tol=tol, K=20000, x0=np.delete(x, i, 0))[0]
    c = o.cost(z)
    y, P = x.sum(0), np.sum(g.pen * x, axis=1)
    return V(g, y) + P.sum() - P[i] - c


def calibrated(job):
    ba, share, seed = job
    a, m, b, dm = prof(regions(), ba)
    g = fast.Game(build(a, m, b, dm, share, seed))
    x = fast.optimum(g, tol=1e-10)[0]
    y = x.sum(0)
    inc = np.array([V(g, y) - V(g, y - x[i]) for i in range(g.n)])
    toll = x @ (g.m + 2 * g.b * y)
    avg = x @ (g.a + g.b * y)
    F = np.array([pivotal(g, x, i) for i in range(g.n)])
    cap = np.sum(g.b * x ** 2, axis=1)
    eps = 1e-7 * inc.sum()
    assert np.all(F >= inc - eps) and np.all(F <= toll + eps)
    assert np.all(F - inc <= cap + eps)
    # largest gain that any declared plan inside the operator's limits could bring
    lie = np.array([_worst_lie(g.b, g.E[i], g.U[i]) for i in range(g.n)])
    return job, dict(premium_mean=float((F - inc).sum() / inc.sum()),
                     premium_max=float(np.max((F - inc) / inc)),
                     lie_bound_max=float(np.max(lie / inc)),
                     reported_over_average=float(inc.sum() / avg.sum()),
                     reported_over_caused=float(inc.sum() / V(g, y)),
                     pivotal_over_caused=float(F.sum() / V(g, y)))


def _worst_lie(b, E, u):
    """max sum_t b_t r_t^2 over plans r with total E below the envelope: fill the
    steepest hours."""
    out, left = 0.0, E
    for t in np.argsort(-b):
        r = min(u[t], left)
        out += b[t] * r * r
        left -= r
        if left <= 0:
            break
    return out


def attack(job):
    n, seed = job
    g = fast.Game(make_instance(n=n, T=32, seed=seed, kappa=1.0))
    g = g.but(m=np.maximum(g.m, g.a))
    rng = np.random.default_rng(seed)
    x = fast.optimum(g, tol=1e-9)[0]
    y, P = x.sum(0), np.sum(g.pen * x, axis=1)
    solo = V(g, y) + P.sum() - P[0] - pivotal(g, x, 0)
    honest = V(g, y) - V(g, y - x[0]) + P[0]
    honest_piv = V(g, y) + P.sum() - solo
    o = without(g, 0)
    me = lambda q, c: fast.qp_batch(q[None], c, g.E[:1], g.U[:1], g.R[:1])[0]
    best, best_piv, co2, xo = -np.inf, -np.inf, 0.0, np.delete(x, 0, 0)
    slack = 2 * TOL * g.cost(x)
    r = fast.lp_batch((g.m + g.pen[0])[None], g.E[:1], g.U[:1], g.R[:1])[0]
    for k in range(TRIES):
        if k >= TRIES // 2:
            r = me(rng.normal(0, 1, g.T) * rng.choice([0.1, 1, 10]) * g.E[0],
                   np.ones(g.T))
        shifted = o.but(m=g.m + 2 * g.b * r)          # the others settle on load r
        xo = fast.shade(shifted, tol=TOL, K=20000, x0=xo)[0]
        s = xo.sum(0)
        run = me(g.m + 2 * g.b * s + g.pen[0], g.b)
        own = V(g, s + run) - V(g, s) + g.pen[0] @ run
        bound = float(np.sum(g.b * r * r))
        assert honest - own <= bound + slack
        piv = V(g, s + run) + np.sum(o.pen * xo) - solo + g.pen[0] @ run
        assert piv >= honest_piv - slack
        if honest - own > best:
            best = honest - own
            co2 = (V(g, s + run)) / V(g, y) - 1
        best_piv = max(best_piv, honest_piv - piv)
        if k < TRIES // 2 - 1:                        # pack against the current load
            r = fast.lp_batch((g.m + 2 * g.b * s * rng.uniform(0.5, 1.5) + g.pen[0]
                               + rng.normal(0, 5, g.T))[None], g.E[:1], g.U[:1],
                              g.R[:1])[0]
    return job, dict(gain=float(best / honest), gain_pivotal=float(best_piv / honest_piv),
                     emissions=float(co2))


def main():
    w = int(sys.argv[1]) if len(sys.argv) > 1 else max(1, (os.cpu_count() or 2) - 4)
    t0 = time.time()
    with Pool(w) as p:
        A = p.map_async(calibrated, [(ba, s, k) for s in (0.05, TODAY) for ba in BAS
                                     for k in range(6)], chunksize=1)
        B = p.map(attack, [(n, k) for n in NS[::-1] for k in range(8)], chunksize=1)
        A = A.get()
    out = dict(calibrated={}, attack={})
    for s in (TODAY, 0.05):
        for ba in BAS:
            R = [r for j, r in A if j[0] == ba and j[1] == s]
            e = {k: float((np.max if k.endswith("max") else np.mean)([r[k] for r in R]))
                 for k in R[0]}
            out["calibrated"][f"{ba}|{s}"] = e
            print(ba, s, {k: f"{v:.5f}" for k, v in e.items()})
    for n in NS:
        R = [r for j, r in B if j[0] == n]
        e = {k: dict(mean=float(np.mean([r[k] for r in R])),
                     max=float(np.max([r[k] for r in R]))) for k in R[0]}
        out["attack"][str(n)] = e
        print("attack n =", n, {k: (round(100 * v["mean"], 2), round(100 * v["max"], 2))
                                for k, v in e.items()})
    save("N6.json", out)
    print(f"{time.time() - t0:.0f} s")


if __name__ == "__main__":
    main()
