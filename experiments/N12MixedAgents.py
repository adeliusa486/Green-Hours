"""N12: the game with agents other than datacenters.

Four kinds of flexible load share the grid.  All of them fit the plan sets of the paper
(energy, hourly envelope, cumulative deadlines), so nothing else changes:

  datacenter      as in the main table
  electrolyzer    a twelfth of its daily energy per hour, no deadline within the day
  vehicle depot   a fifth of its energy per hour, plugged in from 18:00 to 07:00, half of
                  the energy due by 07:00
  cold storage    15% of its energy per hour, 20, 40 and 60% due by 06:00, 12:00, 18:00

The total flexible energy is fixed.  Datacenters hold 100, 75, 50, 25 or 0% of it, the
other three kinds share the rest equally.  The parameters are scenarios.  On/off
decisions and minimum run times are not covered.

Run:  python experiments/N12MixedAgents.py [WORKERS]    -> results/N12.json
"""
import os
import sys
import time
from multiprocessing import Pool

import numpy as np

from rev_common import BAS, TODAY, prof, regions, save
from E9_threshold import build
from gh import Fast as fast

SHARES = (TODAY, 5 * TODAY)
PARTS = (1.0, 0.75, 0.5, 0.25, 0.0)
SEEDS = 10
T = 24
_R = {}


def kind_sets(kind, E):
    """Envelope and cumulative deadlines of one agent with energy E."""
    h, R = np.arange(T), np.zeros(T)
    if kind == "electrolyzer":
        return np.full(T, E / 12), R
    if kind == "depot":
        R[6:] = 0.5 * E
        return np.where((h < 7) | (h >= 18), 0.2 * E, 0.0), R
    for q in (1, 2, 3):
        R[6 * q - 1:] = 0.2 * q * E
    return np.full(T, 0.15 * E), R


def mix(ba, share, seed, part):
    if not _R:
        _R.update(regions())
    a, m, b, dm = prof(_R, ba)
    g = fast.Game(build(a, m, b, dm, share, seed))
    others = ("electrolyzer", "depot", "cold storage")
    k = int(round(part * g.n))
    kinds = ["datacenter"] * k + [others[j % 3] for j in range(g.n - k)]
    E, U, R = g.E.copy(), g.U.copy(), g.R.copy()
    total = g.E.sum()
    for name in ("datacenter", *others):
        I = np.array([i for i, v in enumerate(kinds) if v == name], int)
        if I.size == 0:
            continue
        want = total * (part if name == "datacenter" else (1 - part) / 3)
        f = want / g.E[I].sum()
        E[I], U[I], R[I] = g.E[I] * f, g.U[I] * f, g.R[I] * f
        if name != "datacenter":
            for i in I:
                U[i], R[i] = kind_sets(name, E[i])
    return g.but(E=E, U=U, R=R)


def one(job):
    ba, share, seed, part = job
    g = mix(ba, share, seed, part)
    best = fast.optimum(g, tol=1e-9)[1]
    X = dict(nash=fast.equilibrium(g), naive=fast.fixed_signal(g, g.a),
             static=fast.fixed_signal(g, g.m), shade=fast.shade(g, tol=1e-6)[0])
    xe = fast.equilibrium(g, signal=g.m)             # right level, own congestion only
    return dict(job=job, level=g.cost(xe) / best - 1,
                **{k: g.cost(x) / best - 1 for k, x in X.items()})


def main():
    w = int(sys.argv[1]) if len(sys.argv) > 1 else max(1, (os.cpu_count() or 2) - 4)
    t0 = time.time()
    jobs = [(ba, s, k, p) for s in SHARES[::-1] for ba in BAS for p in PARTS
            for k in range(SEEDS)]
    with Pool(w) as p:
        res = p.map(one, jobs, chunksize=1)
    out = dict(config=dict(seeds=SEEDS, parts=PARTS), results={})
    for ba in BAS:
        for s in SHARES:
            for part in PARTS:
                R = [r for r in res if r["job"][0] == ba and r["job"][1] == s
                     and r["job"][3] == part]
                gap = sum(r["nash"] for r in R)
                e = dict(nash=float(np.mean([r["nash"] for r in R])),
                         naive=float(np.mean([r["naive"] for r in R])),
                         static_closed=float(1 - sum(r["static"] for r in R) / gap),
                         shade_closed=float(1 - sum(r["shade"] for r in R) / gap),
                         congestion_share=float(sum(r["level"] for r in R) / gap))
                out["results"][f"{ba}|{s}|{part}"] = e
                print(ba, round(100 * s, 2), "datacenters %3.0f%%" % (100 * part),
                      {k: round(100 * v, 2) for k, v in e.items()})
    save("N12.json", out)
    print(f"{time.time() - t0:.0f} s")


if __name__ == "__main__":
    main()
