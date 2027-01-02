"""N3: cost and robustness of running SHADE (Algorithm 1).

scale    rounds to a certified gap of 1e-2, 1e-4 and 1e-6 for 8 to 2048 operators that
         share the same total load, and time of one local problem
gradient the same games with the update of decentralized vehicle charging (Gan et al.
         2013): the clearinghouse broadcasts the marginal cost, and every operator takes
         a projected gradient step of size 1/(n L), L the largest slope 2 beta_t
dropout  a random part of the operators answers each round
faults   answers that refer to an older broadcast, noise on every broadcast sum
Flexible load is 5% of demand, where the slopes matter; the reference share is in
`scale` as well.  Rounds are medians over seeds and regions with the worst case.

Run:  python experiments/N3Protocol.py [WORKERS]      -> results/N3.json
"""
import os
import sys
import time
from multiprocessing import Pool

import numpy as np

from rev_common import BAS, TODAY, prof, regions, save
from E9_threshold import build
from gh import Fast as fast

SIZES = (8, 32, 128, 512, 2048)
LEVELS = (1e-2, 1e-4, 1e-6)
PRESENT = (1.0, 0.5, 0.2, 0.1)
SEEDS = 4


def game(ba, share, seed, n=32):
    a, m, b, dm = prof(regions(), ba)
    return fast.Game(build(a, m, b, dm, share, seed, n=n))


def certified_rounds(g, step="line", present=1.0, rng=None, K=20000):
    """First round after which the certificate is below each level of the cost."""
    n = g.n
    x, out, k = g.start(), [None] * len(LEVELS), 0
    calls = 0
    while None in out and k < K:
        k += 1
        x, _ = fast.shade(g, tol=None, K=1, x0=x, step=step, present=present, rng=rng)
        calls += max(1, round(present * n))
        c = fast.certificate(g, x) / g.cost(x)
        for j, level in enumerate(LEVELS):
            if out[j] is None and c <= level:
                out[j] = (k, calls)
    return out


def gradient_rounds(g, K=50000):
    """Projected gradient steps until the certificate is below each level."""
    c = np.full(g.T, g.n * g.b.max())                # 1 / (2 step), step = 1/(n 2 b_max)
    x, out = g.start(), [None] * len(LEVELS)
    for k in range(1, K + 1):
        grad = g.m + 2 * g.b * x.sum(0) + g.pen
        x = fast.qp_batch(grad - 2 * c * x, c, g.E, g.U, g.R)
        if k <= 50 or k % 10 == 0:
            gap = fast.certificate(g, x) / g.cost(x)
            for j, level in enumerate(LEVELS):
                if out[j] is None and gap <= level:
                    out[j] = k
            if None not in out:
                break
    return [v if v is not None else K for v in out]


def one(job):
    kind, ba, share, seed, par = job
    rng = np.random.default_rng(seed)
    if kind == "scale":
        g = game(ba, share, seed, n=par)
        r = certified_rounds(g)
        # time of the local problems of one round, one core
        x = g.start()
        o = x.sum(0) - x
        q = g.m + 2 * g.b * o
        fast.qp_batch(q[:1], g.b, g.E[:1], g.U[:1], g.R[:1])
        t = time.perf_counter()
        reps = max(1, 4096 // g.n)
        for _ in range(reps):
            fast.qp_batch(q, g.b, g.E, g.U, g.R)
        ms = 1e3 * (time.perf_counter() - t) / (reps * g.n)
        return job, dict(rounds=[v and v[0] for v in r], ms=ms)
    if kind == "gradient":
        return job, dict(rounds=gradient_rounds(game(ba, share, seed, n=par)))
    if kind == "dropout":
        g = game(ba, share, seed)
        step, present = par
        r = certified_rounds(g, step=step, present=present, rng=rng)
        return job, dict(rounds=[v and v[0] for v in r], answers=[v and v[1] for v in r])
    g = game(ba, share, seed)
    best = fast.optimum(g, tol=1e-10)[1]
    nash = g.cost(fast.equilibrium(g))
    mean = g.E.sum() / g.T
    delay, noise = par
    x, late = g.start(), []
    hist = [x.sum(0)] * (delay + 1)
    for k in range(400):                             # damped steps, no line search
        y = hist[-1 - delay] + noise * mean * rng.standard_normal(g.T)
        o = np.maximum(y - x, 0.0)
        z = fast.qp_batch(g.m + 2 * g.b * o + g.pen, g.b, g.E, g.U, g.R)
        x = x + (z - x) / g.n
        hist = (hist + [x.sum(0)])[-(delay + 1):]
        if k >= 300:
            late.append(g.cost(x) / best - 1)
    out = dict(excess=float(np.mean(late)), nash=nash / best - 1)
    return job, out


def main():
    w = int(sys.argv[1]) if len(sys.argv) > 1 else max(1, (os.cpu_count() or 2) - 4)
    t0 = time.time()
    jobs = [("scale", ba, s, k, n) for n in SIZES[::-1] for s in (TODAY, 0.05)
            for ba in BAS for k in range(SEEDS if n < 2048 else 2)]
    jobs += [("gradient", ba, s, k, n) for n in (8, 32, 128) for s in (TODAY, 0.05)
             for ba in BAS for k in range(SEEDS)]
    jobs += [("dropout", ba, 0.05, k, (step, p)) for p in PRESENT
             for step in ("line", "fixed") for ba in BAS for k in range(SEEDS)]
    jobs += [("faults", ba, 0.05, k, (d, e)) for d, e in
             ((0, 0.0), (1, 0.0), (3, 0.0), (0, 0.01), (0, 0.05), (0, 0.2))
             for ba in BAS for k in range(SEEDS)]
    with Pool(w) as p:
        res = p.map(one, jobs, chunksize=1)
    kinds = ("scale", "gradient", "dropout", "faults")
    out = dict(config=dict(levels=LEVELS, seeds=SEEDS), **{k: {} for k in kinds})
    for kind in kinds:
        keys = list(dict.fromkeys((j[2], j[4]) for j, _ in res if j[0] == kind))
        for share, par in keys:
            R = [r for j, r in res if j[0] == kind and j[2] == share and j[4] == par]
            e = {}
            for f in R[0]:
                v = np.array([r[f] for r in R], float)
                e[f] = dict(median=np.median(v, 0).tolist(), max=np.max(v, 0).tolist())
            if kind == "faults":
                e["share_of_gap"] = float(np.sum([r["excess"] for r in R])
                                          / np.sum([r["nash"] for r in R]))
            out[kind][f"{share}|{par}"] = e
            print(kind, share, par, {k: v["median"] if isinstance(v, dict) else v
                                     for k, v in e.items()},
                  "worst", {k: v["max"] for k, v in e.items() if isinstance(v, dict)})
    save("N3.json", out)
    print(f"{time.time() - t0:.0f} s")


if __name__ == "__main__":
    main()
