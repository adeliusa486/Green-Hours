"""N13: an adversary moves the published marginal factor by at most a share eps per hour.

fixed   Agents that follow a fixed signal only see the order of the hours.  An order pi is
        within reach when MEF_pi(k) (1 - eps) <= MEF_pi(j) (1 + eps) for all k < j.  Hill
        climbing over these orders maximizes emissions.
shade   The same adversary against SHADE: errors of +eps or -eps per hour, again found by
        hill climbing.  The mechanism settles on the optimum of the wrong response.
Both searches give a lower bound on the possible damage, hence "worst found".  For
comparison: independent uniform errors within the same limits, and the bound
E (max e_t - min e_t) for SHADE.

Run:  python experiments/N13TamperedSignal.py [WORKERS]    -> results/N13.json
"""
import os
import sys
import time
from multiprocessing import Pool

import numpy as np

from rev_common import BAS, TODAY, prof, regions, save
from E9_threshold import build
from gh import Fast as fast

SHARES = (TODAY, 0.02)
EPS = (0.01, 0.02, 0.03, 0.05)
SEEDS = 6
STARTS = 6
T = 24
_R = {}


def reachable(order, lo, hi):
    """Is there a signal with lo <= s <= hi that ranks the hours in this order?"""
    return np.all(np.maximum.accumulate(lo[order]) <= hi[order] + 1e-12)


def worst_order(g, eps, rng):
    lo, hi = g.m * (1 - eps), g.m * (1 + eps)

    def cost(order):
        s = np.empty(T)
        s[order] = np.arange(T)
        return g.cost(fast.fixed_signal(g, s))

    best, arg = -np.inf, None
    for k in range(STARTS):
        s = g.m if k == 0 else rng.uniform(lo, hi)
        order = np.argsort(s, kind="stable")
        c, moved = cost(order), True
        while moved:
            moved = False
            for i in rng.permutation(T):             # move one hour elsewhere
                h, rest = order[i], np.delete(order, i)
                for j in range(T):
                    o = np.insert(rest, j, h)
                    if reachable(o, lo, hi):
                        v = cost(o)
                        if v > c * (1 + 1e-12):
                            c, order, moved = v, o, True
                            break
                if moved:
                    break
        if c > best:
            best, arg = c, order
    return best


def worst_error(g, eps, rng):
    """Emissions when SHADE settles with factors MEF (1 + eps z), z in {-1, 1}^T."""
    def cost(z):
        x = fast.shade(g.but(m=g.m * (1 + eps * z)), tol=1e-7, K=20000)[0]
        return g.cost(x)

    best, bound = -np.inf, 0.0
    price = g.m + 2 * g.b * fast.optimum(g, tol=1e-9)[0].sum(0)
    for k in range(3):
        z = np.where(price > np.median(price), -1.0, 1.0) if k == 0 \
            else rng.choice([-1.0, 1.0], T)
        c, moved = cost(z), True
        while moved:
            moved = False
            for t in rng.permutation(T):
                z[t] = -z[t]
                v = cost(z)
                if v > c * (1 + 1e-10):
                    c, moved = v, True
                else:
                    z[t] = -z[t]
        if c > best:
            best, bound = c, float(np.ptp(eps * z * g.m) * g.E.sum())
    return best, bound


def one(job):
    ba, share, seed, eps = job
    if not _R:
        _R.update(regions())
    a, m, b, dm = prof(_R, ba)
    g = fast.Game(build(a, m, b, dm, share, seed))
    rng = np.random.default_rng(40 + seed)
    best = fast.optimum(g, tol=1e-9)[1]
    nash = g.cost(fast.equilibrium(g))
    f = lambda c: (nash - c) / (nash - best)
    noise = [1 + eps * rng.uniform(-1, 1, T) for _ in range(20)]
    w, bound = worst_error(g, eps, rng)
    assert w - best <= bound + 1e-6 * best
    return dict(job=job, fixed=f(worst_order(g, eps, rng)), shade=f(w),
                shade_bound=f(best + bound),
                fixed_exact=f(g.cost(fast.fixed_signal(g, g.m))),
                fixed_random=float(np.mean([f(g.cost(fast.fixed_signal(g, g.m * z)))
                                            for z in noise])),
                shade_random=float(np.mean([f(g.cost(fast.shade(
                    g.but(m=g.m * z), tol=1e-6)[0])) for z in noise])))


def main():
    w = int(sys.argv[1]) if len(sys.argv) > 1 else max(1, (os.cpu_count() or 2) - 4)
    t0 = time.time()
    jobs = [(ba, s, k, e) for s in SHARES for ba in BAS for e in EPS for k in range(SEEDS)]
    with Pool(w) as p:
        res = p.map(one, jobs, chunksize=1)
    out = dict(config=dict(seeds=SEEDS, eps=EPS), results={})
    for ba in BAS:
        for s in SHARES:
            for e in EPS:
                R = [r for r in res if r["job"][0] == ba and r["job"][1] == s
                     and r["job"][3] == e]
                q = {k: float(np.mean([r[k] for r in R])) for k in R[0] if k != "job"}
                out["results"][f"{ba}|{s}|{e}"] = q
                print(ba, s, e, {k: round(100 * v, 1) for k, v in q.items()})
    save("N13.json", out)
    print(f"{time.time() - t0:.0f} s")


if __name__ == "__main__":
    main()
