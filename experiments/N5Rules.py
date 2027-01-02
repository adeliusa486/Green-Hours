"""N5: the main comparison (Table 1), with the same rules on every workload.

generated  the workload generator of the paper, flexible load from 0.38% to 20% of demand
trace      sizes, arrivals and envelopes from the Azure trace (E11's games: 24 alignments
           of the clocks, three selections of 32 agents), 0.38%
delay      agents differ in how much they mind delay: lambda_i is log-normal (log-sd 1)
           with a mean of 10% or 30% of the average factor.  Reported are the full cost,
           delay included, and emissions alone.

Rules besides those of the older experiments (E3, E11):
  cap f      each agent may place at most a fraction f of its load in one hour, or what
             its deadlines need if that is more, and follows the marginal factor.  The
             best f is chosen per column with the results in hand.
  groups G   the agents answer in G groups, one after the other, each on the marginal
             factor at the load placed so far (staggered signals)

Run:  python experiments/N5Rules.py [WORKERS]         -> results/N5.json
"""
import json
import os
import sys
import time
from multiprocessing import Pool

import numpy as np

from rev_common import BAS, TODAY, prof, regions, save
from E9_threshold import build
from gh import Fast as fast

SHARES = (TODAY, 0.01, 0.02, 0.05, 0.10, 0.20)
CAPS = (0.30, 0.25, 0.20, 0.16, 0.13, 0.10, 0.08, 0.06)
GROUPS = (2, 4, 8, 32)
SEEDS = 20
PICKS = (None, 11, 12)              # E11's three selections of operators
_S = {}


def instance(kind, ba, share, seed):
    if not _S:
        _S["reg"] = regions()
    a, m, b, dm = prof(_S["reg"], ba)
    if kind != "trace":
        return build(a, m, b, dm, share, seed)
    if "ops" not in _S:
        from E11_trace_workload import DERIVED
        _S["ops"] = json.load(open(DERIVED))["operators"]
    from E11_trace_workload import build_trace
    return build_trace(a, m, b, dm, _S["ops"], share=share, phase=seed // 3,
                       jitter_seed=PICKS[seed % 3])


def threshold(g, pct=35.0):
    return fast.fixed_signal(g, np.maximum(g.a - np.percentile(g.a, pct), 0)
                             + 1e-6 * np.arange(g.T))


def jitter(g, seed, sigma=0.10):
    rng = np.random.default_rng(seed)
    s = np.maximum(g.a * (1 + sigma * rng.standard_normal((g.n, g.T))), 1e-6)
    return fast.equilibrium(g, signal=s)


def agnostic(g):
    return fast.qp_batch(-2.0 * g.arrival, np.ones(g.T), g.E, g.U, g.R)


def capped(g, f):
    need = np.max(g.R / np.arange(1, g.T + 1), axis=1)
    top = np.maximum(f * g.E, 1.0001 * need)
    return g.but(U=np.minimum(g.U, top[:, None]))


def grouped(g, G):
    x, y = np.zeros((g.n, g.T)), np.zeros(g.T)
    for k in range(G):
        i = np.arange(k, g.n, G)
        x[i] = fast.fixed_signal(g.only(i), g.m + 2 * g.b * y)
        y = x.sum(0)
    return x


def one(job):
    kind, ba, share, seed, par = job
    inst = instance(kind, ba, share, seed)
    g = fast.Game(inst)
    if kind == "delay":
        w = np.random.default_rng(5000 + seed).lognormal(-0.5, 1.0, g.n)
        g = g.but(pen=(par * g.a.mean() * w)[:, None] * inst.psi)
    X = dict(agnostic=agnostic(g), naive=fast.fixed_signal(g, g.a),
             nash=fast.equilibrium(g), threshold=threshold(g), jitter=jitter(g, seed))
    for f in CAPS:
        # an envelope that follows the trace may leave no room for a tighter cap
        h = capped(g, f)
        if np.all(np.cumsum(h.U, 1) >= h.R - 1e-9) and np.all(h.U.sum(1) >= h.E):
            X[f"cap {f}"] = fast.fixed_signal(h, g.m)
    for G in GROUPS:
        X[f"groups {G}"] = grouped(g, G)
    X["static"] = fast.fixed_signal(g, g.m)
    X["shade"] = fast.shade(g, tol=1e-6)[0]
    best, _, cert = fast.optimum(g, tol=1e-9)
    return job, dict(cost={k: g.cost(x) / g.cost(best) for k, x in X.items()},
                     emissions={k: g.emissions(x) / g.emissions(best)
                                for k, x in X.items()}, certificate=cert)


def main():
    w = int(sys.argv[1]) if len(sys.argv) > 1 else max(1, (os.cpu_count() or 2) - 4)
    t0 = time.time()
    cols = [("generated", s, 0) for s in SHARES] + [("trace", TODAY, 0)]
    cols += [("delay", s, f) for f in (0.1, 0.3) for s in (TODAY, 0.05)]
    jobs = [(kind, ba, s, k, par) for kind, s, par in cols[::-1] for ba in BAS
            for k in range(24 * len(PICKS) if kind == "trace" else SEEDS)]
    with Pool(w) as p:
        res = p.map(one, jobs, chunksize=2)
    out = dict(config=dict(seeds=SEEDS, trace_games=24 * len(PICKS), caps=CAPS,
                           groups=GROUPS), table={})
    for kind, s, par in cols:
        for ba in BAS:
            R = [r for j, r in res if (j[0], j[1], j[2], j[4]) == (kind, ba, s, par)]
            e = {}
            for q in ("cost", "emissions"):
                keys = [k for k in R[0][q] if all(k in r[q] for r in R)]
                e[q] = {k: dict(mean=float(np.mean([r[q][k] for r in R])),
                                sd=float(np.std([r[q][k] for r in R], ddof=1)))
                        for k in keys}
                f = min((k for k in keys if k.startswith("cap")),
                        key=lambda k: e[q][k]["mean"])
                e[q]["best cap"] = dict(e[q][f], fraction=float(f.split()[1]))
            e["certificate"] = max(r["certificate"] for r in R)
            # how often running jobs on arrival beats the carbon-aware equilibrium
            e["agnostic_beats_nash"] = [sum(r["cost"]["agnostic"] < r["cost"]["nash"]
                                            for r in R), len(R)]
            out["table"][f"{kind}|{par}|{s}|{ba}"] = e
            print(kind, par, s, ba, {k: round(100 * (v["mean"] - 1), 2)
                                     for k, v in e["cost"].items()
                                     if not k.startswith("cap")},
                  "cap", e["cost"]["best cap"]["fraction"], "%.0e" % e["certificate"])
    save("N5.json", out)
    print(f"{time.time() - t0:.0f} s")


if __name__ == "__main__":
    main()
