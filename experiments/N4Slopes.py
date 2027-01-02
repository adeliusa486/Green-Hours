"""N4: how much depends on the slope, the quantity that the data identify worst.

floor    negative slope estimates replaced by 0, 1e-3, 1e-2, 0.1 or 1 times the median
         positive slope of the region (the paper uses 1e-3)
drop     hours with a negative estimate removed from the day: closure at the reference
         share and the two thresholds.  The load has to fit into the other hours, so the
         hourly envelopes grow in proportion.
signed   negative estimates kept.  A falling marginal factor makes the cost concave in
         those hours.  The optimum is then an integer program (gh.Response.best_plan),
         reported with its proven bound.
wrong    SHADE on slopes that are off by a constant factor, or taken from the other
         estimates of the same region, while the preferred slopes are the truth

Run:  python experiments/N4Slopes.py [WORKERS]        -> results/N4.json
"""
import os
import sys
import time
from multiprocessing import Pool

import numpy as np

from rev_common import BAS, E9_SPECS, TODAY, prof, regions, save
from E3_main import CAP_FRAC, FLEX_SHARE, LAM, N, T, conform
from E9_threshold import SHARES as GRID_SHARES, build, crossing
from gh import Fast as fast
from gh.core import Feasible, Instance
from gh.Response import best_plan, undercut, value

SEEDS = 6
FLOORS = (0.0, 1e-3, 1e-2, 0.1, 1.0)
FACTORS = (0.0, 0.25, 0.5, 2.0, 4.0)
HIGH = (TODAY, 0.02, 0.05, 0.10)
_R = {}


def raw(ba):
    if not _R:
        _R.update(regions())
    a, m, b, dm = prof(_R, ba)
    q = _R[ba]["primary_E1"]
    return a, m, b, dm, np.array(q["m_raw"]), np.array(q["b_raw"])


def rules(g, extra=()):
    """Costs of the equilibrium, the static factor, congestion alone and the optimum."""
    out = dict(best=fast.optimum(g, tol=1e-9)[1], nash=g.cost(fast.equilibrium(g)),
               static=g.cost(fast.fixed_signal(g, g.m)))
    if "level" in extra:                             # right level, own congestion only
        out["level"] = g.cost(fast.equilibrium(g, signal=g.m))
    return out


def tiny(b):
    """Slopes of exactly zero are solved with a slope a million times smaller than the
    others; the cost is evaluated with the zero."""
    return np.where(b > 0, b, 1e-6 * np.median(b[b > 0]))


def build_on(aef, mef, beta, daily_MWh, seed, keep):
    """E3's generator, restricted to the hours in `keep`.

    An operator's envelope is zero outside `keep` and scaled up inside it, and
    its deadline staircase is accumulated over the remaining hours, so that the
    feasible set is not empty.  Total energy is unchanged.
    """
    rng = np.random.default_rng(seed)
    w = rng.lognormal(0.0, 0.6, N)
    w /= w.sum()
    E = w * FLEX_SHARE * daily_MWh
    nkeep = int(keep.sum())
    X, psi = [], np.zeros((N, T))
    for i in range(N):
        # spread the same energy over the surviving hours
        u = np.where(keep, CAP_FRAC * E[i] * (T / max(nkeep, 1)), 0.0)
        if u.sum() < E[i]:                      # keep the box feasible
            u = np.where(keep, E[i] / max(nkeep, 1) * 1.05, 0.0)
        slack = rng.uniform(2.0, 24.0)
        done = np.clip(np.arange(T) / slack, 0, 1)
        R = np.maximum.accumulate(np.minimum(0.85 * E[i] * done ** 1.7,
                                             np.cumsum(u) * 0.9))
        X.append(Feasible(E=E[i], u=u, R=R))
        h0 = rng.uniform(6, 18)
        psi[i] = np.abs(np.arange(T) - h0) / 24.0
    lam = np.full(N, LAM)
    return Instance(a=aef, m=mef, b=beta, X=X, psi=psi, lam=lam)


def dropped(ba, share, seed, keep):
    a, m, b, dm, _, _ = raw(ba)
    g = fast.Game(build_on(a, m, b, dm * share / TODAY, seed, keep))
    return g


def one(job):
    kind, ba, share, seed, par = job
    a, m, b, dm, m0, b0 = raw(ba)
    if kind == "floor":
        pos = np.median(b0[b0 > 0])
        bf = np.where(b0 < 0, par * pos, b0)
        inst = build(a, m, tiny(bf), dm, share, seed)
        g = fast.Game(inst)
        r = rules(g)
        true = g.but(b=bf)
        xs, xn = fast.fixed_signal(g, m), fast.equilibrium(g)
        x = fast.optimum(g, tol=1e-9)[0]
        r = dict(best=true.cost(x), nash=true.cost(xn), static=true.cost(xs))
        return job, r
    if kind == "drop":
        return job, rules(dropped(ba, share, seed, b0 >= 0), ("level",))
    if kind == "signed":
        g0 = fast.Game(build(a, m, b, dm, share, seed))
        U = np.minimum(g0.U.sum(0), g0.E.sum())
        grid = np.r_[0.0, np.geomspace(1e-3, 1.0, 40)] * U.max()
        W = m[:, None] * grid + b0[:, None] * grid ** 2
        x, c, lb = best_plan(grid, W, g0, gap=1e-4, limit=300.0)
        cost = lambda z: float(m @ z.sum(0) + b0 @ z.sum(0) ** 2)
        xsh = fast.shade(g0, tol=1e-8)[0]
        xn, xs = fast.equilibrium(g0), fast.fixed_signal(g0, m)
        return job, dict(best=min(cost(x), cost(xsh)), bound=lb, nash=cost(xn),
                         static=cost(xs), shade=cost(xsh),
                         undercut=undercut(lb, [value(grid, W, z.sum(0))
                                                for z in (x, xsh, xn, xs)]))
    g = fast.Game(build(a, m, b, dm, share, seed))
    r = rules(g)
    if isinstance(par, float):
        bp = par * b if par else 1e-6 * b
    else:
        q = _R[ba][par]
        bp = conform(np.array(q["a"]), np.array(q["m_raw"]), np.array(q["b_raw"]))[1]
    x = fast.shade(g.but(b=bp), tol=1e-7)[0]
    U = np.minimum(g.U.sum(0), g.E.sum())
    d = 2 * (b - bp) * U                             # error at full load, 0 at no load
    r.update(shade=g.cost(x), bound=(max(d.max(), 0) - min(d.min(), 0)) * g.E.sum())
    return job, r


def closed(rows, k):
    return float(sum(r["nash"] - r[k] for r in rows)
                 / sum(r["nash"] - r["best"] for r in rows))


def main():
    w = int(sys.argv[1]) if len(sys.argv) > 1 else max(1, (os.cpu_count() or 2) - 4)
    t0 = time.time()
    reg = regions()
    grid = [float(s) for s in GRID_SHARES]
    specs = {ba: [k for k in E9_SPECS[1:] if k in reg[ba]] for ba in BAS}
    seeds = range(SEEDS)
    jobs = [("floor", ba, s, k, f) for f in FLOORS for s in (TODAY, 0.05) for ba in BAS
            for k in seeds]
    jobs += [("drop", ba, s, k, 0) for s in grid for ba in ("CISO", "ERCO")
             for k in seeds]
    jobs += [("signed", ba, s, k, 0) for s in (TODAY, 0.02) for ba in ("CISO", "ERCO")
             for k in seeds]
    jobs += [("wrong", ba, s, k, f) for s in HIGH for ba in BAS for k in seeds
             for f in (*FACTORS, *specs[ba])]
    with Pool(w) as p:
        res = p.map(one, jobs, chunksize=4)
    pick = lambda kind, ba, s, par: [r for j, r in res if j[0] == kind and j[1] == ba
                                     and j[2] == s and j[4] == par]
    out = dict(config=dict(seeds=SEEDS), floor={}, drop={}, signed={}, wrong={})
    for f in FLOORS:
        for s in (TODAY, 0.05):
            e = {}
            for ba in BAS:
                R = pick("floor", ba, s, f)
                e[ba] = dict(nash_excess=float(np.mean([r["nash"] / r["best"] - 1
                                                        for r in R])),
                             static_closed=closed(R, "static"))
            out["floor"][f"{f}|{s}"] = e
            print("floor", f, s, {k: (round(100 * v["nash_excess"], 3),
                                      round(100 * v["static_closed"], 2))
                                  for k, v in e.items()})
    for ba in ("CISO", "ERCO"):
        R = pick("drop", ba, TODAY, 0)
        e = dict(hours=int((raw(ba)[5] >= 0).sum()),
                 nash_excess=float(np.mean([r["nash"] / r["best"] - 1 for r in R])),
                 static_closed=closed(R, "static"), deployment=[], strategic=[],
                 strategic_peak=[])
        for k in seeds:
            row = [r for j, r in res if j[0] == "drop" and j[1] == ba and j[3] == k]
            left = [(r["static"] - r["best"]) / (r["nash"] - r["best"]) for r in row]
            strat = [(r["level"] - r["best"]) / (r["nash"] - r["best"]) for r in row]
            e["deployment"].append(crossing(grid, left, 0.05))
            e["strategic"].append(crossing(grid, strat, 0.25))
            e["strategic_peak"].append(float(np.max(strat)))
        out["drop"][ba] = e
        print("drop", ba, {k: v if not isinstance(v, float) else round(v, 4)
                           for k, v in e.items()})
        for s in (TODAY, 0.02):
            R = pick("signed", ba, s, 0)
            e = dict(nash_excess=float(np.mean([r["nash"] / r["best"] - 1 for r in R])),
                     static_closed=closed(R, "static"), shade_closed=closed(R, "shade"),
                     proven_gap=float(max(1 - r["bound"] / r["best"] for r in R)),
                     undercut=max(r["undercut"] for r in R))
            out["signed"][f"{ba}|{s}"] = e
            print("signed", ba, s, {k: round(100 * v, 3) for k, v in e.items()})
    for ba in BAS:
        for s in HIGH:
            e = {"static_closed": closed(pick("wrong", ba, s, FACTORS[1]), "static")}
            for f in (*FACTORS, *specs[ba]):
                R = pick("wrong", ba, s, f)
                e[str(f)] = dict(closed=closed(R, "shade"), loss=float(np.mean(
                    [r["shade"] / r["best"] - 1 for r in R])), bound=float(np.mean(
                        [r["bound"] / r["best"] for r in R])))
                assert all(r["shade"] - r["best"] <= r["bound"] * (1 + 1e-6)
                           + 1e-6 * r["best"] for r in R)
            out["wrong"][f"{ba}|{s}"] = e
            print("wrong", ba, s, "static %.1f" % (100 * e["static_closed"]),
                  {k: round(100 * v["closed"], 1) for k, v in e.items()
                   if isinstance(v, dict)})
    save("N4.json", out)
    print(f"{time.time() - t0:.0f} s")


if __name__ == "__main__":
    main()
