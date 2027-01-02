"""N14: the games of Table 1 when EPA's record of fossil plants is the truth.

The cost curves of the main experiments come from our own regressions.  Here they come
from AVERT, EPA's model of avoided emissions, which is built from the hourly output and
emissions of every fossil unit (data/AvertCurves.json, scripts/DeriveAvertCurves.py).
Everything is of July to December 2023, the last year that EPA has published: its curves
and fossil load, the average factor that the agents follow, and demand.  V_t(y) is the
mean over the 184 days of the emissions that y MW cause on top of the fossil load of
hour t.

EPA estimates its load bins by simulation, so the slope between two bins is noisy.  The
main version smooths them.
  cubic, quadratic, quartic   polynomial in the fossil load, one per season, continued
                              linearly after the last bin
  raw                         EPA's bins as they are, linear in between

Rules: those of N5, and
  fixed        marginal factor of the true curve at zero flexible load
  fixed 2022   the same from EPA's file of the year before
  fixed ours   E1's regression on the same months of 2023
  shade        SHADE on the nondecreasing fit of the true curve
  shade 2022   SHADE on the curve of the year before
  shade ours   SHADE on our estimates, slopes cut off at a small positive number
own     the reverse: our estimates for the same months are the truth and EPA's marginal
        factor is published

added   largest load that a rule adds in one hour, over the mean fossil load of the hour
beyond  part of the added load that lies above the highest fossil load of EPA's curve

Run:  python experiments/N14EpaCurves.py [WORKERS]   -> results/N14.json  (some minutes)
"""
import functools
import json
import os
import sys
import time
from multiprocessing import Pool

import numpy as np

from rev_common import BAS, RES, TODAY, prof, regions, save
from E9_threshold import build
from N5Rules import CAPS, agnostic, capped, jitter, threshold
from N8DispatchRules import groups, settlement_slope, top
from gh import Curves as curves, Fast as fast
from gh.Response import best_plan, isotonic_curve, undercut, value

SHARES = (TODAY, 0.01, 0.02, 0.05)
DEGREE = dict(cubic=3, quadratic=2, quartic=4, raw=0)
SEEDS = 20
GAP = 1e-5
LIMIT = 120.0                                   # processor seconds for the best plan
T = 24
KG = 907.18474                                  # per short ton
SUMMER = 92                                     # days of July to September
EPA = json.load(open(os.path.join(RES, "..", "data", "AvertCurves.json")))


def emissions(r, season, degree):
    """CO2 in kg per hour as a function of the fossil load."""
    load, e = np.array(r["load"]), KG * np.array(r["co2_" + season])
    c, w = load.mean(), load.std()
    if degree:
        p = np.polyfit((load - c) / w, e, degree)
        f = lambda x: np.polyval(p, (x - c) / w)
        after = np.polyval(np.polyder(p), (load[-1] - c) / w) / w
    else:
        f = lambda x: np.interp(x, load, e)
        k = load >= np.quantile(load, 0.75)
        after = np.polyfit(load[k], e[k], 1)[0]
    return lambda x: f(np.minimum(x, load[-1])) + after * np.maximum(x - load[-1], 0)


@functools.lru_cache(maxsize=None)
def response(ba, year, peak, degree):
    """(grid, V): V_t in kg at the loads in `grid`, from 0 to `peak` MW."""
    grid = np.r_[0.0, np.linspace(0, 1, 41)[1:] ** 1.3 * peak]
    r = EPA[ba][str(year)]
    L = np.array(r["hourly"], float)
    V = np.zeros((T, grid.size))
    for season, days in (("summer", L[:SUMMER]), ("winter", L[SUMMER:])):
        f = emissions(r, season, degree)
        V += (f(days[:, :, None] + grid) - f(days)[:, :, None]).sum(0)
    return grid, V / len(L)


def marginal(ba, year, degree=3):
    """EPA's marginal factor at zero flexible load, by hour."""
    grid, V = response(ba, year, 40.0, degree)
    return V[:, -1] / grid[-1]


def cutoff(b):
    """The floor of the main experiments for slopes that are estimated negative."""
    return np.maximum(b, 1e-3 * np.median(b[b > 0]))


def ours(ba):
    r = EPA[ba]
    return np.array(r["aef"]), np.array(r["mef"]), cutoff(np.array(r["beta"]))


def one(job):
    ba, share, seed, kind = job
    a, m, b = ours(ba)
    demand = np.array(EPA[ba]["demand"])
    true = marginal(ba, 2023, DEGREE[kind])
    g = fast.Game(build(a, true, settlement_slope(a, true, demand), demand.sum(), share,
                        seed))
    peak = round(float(top(g).max()), 6)
    grid, V = response(ba, 2023, peak, DEGREE[kind])
    X = dict(agnostic=agnostic(g), naive=fast.fixed_signal(g, a),
             nash=fast.equilibrium(g), threshold=threshold(g), jitter=jitter(g, seed),
             groups=groups(g, V, grid, 8))
    for f in CAPS:
        X[f"cap {f}"] = fast.fixed_signal(capped(g, f), true)
    for name, year in (("", 2023), (" 2022", 2022)):
        X["fixed" + name] = fast.fixed_signal(g, marginal(ba, year, DEGREE[kind]))
        curve = isotonic_curve(grid, response(ba, year, peak, DEGREE[kind])[1], top(g))
        X["shade" + name] = curves.shade(curve, g, tol=1e-6, K=2000)[0]
    X["fixed ours"] = fast.fixed_signal(g, m)
    X["shade ours"] = fast.shade(g.but(m=m, b=b), tol=1e-6)[0]
    X["planner"], _, bound = best_plan(grid, V, g, gap=GAP, limit=LIMIT)
    v = np.diff(V, axis=1) / np.diff(grid)
    fossil = np.array(EPA[ba]["2023"]["hourly"], float)
    top_load = np.maximum(fossil, EPA[ba]["2023"]["load"][-1])
    over = lambda y: np.maximum(fossil + y - top_load, 0).mean(0).sum() / y.sum()
    cost = {k: value(grid, V, x.sum(0)) / bound for k, x in X.items()}
    return job, dict(cost=cost, undercut=undercut(1.0, cost.values()),
                     added={k: float(np.max(x.sum(0) / fossil.mean(0)))
                            for k, x in X.items()},
                     beyond={k: float(over(x.sum(0))) for k, x in X.items()},
                     fall=float(np.max(np.maximum.accumulate(v, 1) - v)))


def own(job):
    ba, share, seed = job
    a, m, b = ours(ba)
    g = fast.Game(build(a, m, b, float(np.sum(EPA[ba]["demand"])), share, seed))
    best = fast.optimum(g, tol=1e-9)[1]
    X = dict(nash=fast.equilibrium(g), fixed=fast.fixed_signal(g, m),
             epa=fast.fixed_signal(g, marginal(ba, 2023)))
    return job, {k: g.cost(x) / best for k, x in X.items()}


def level(ba):
    """Our factors and EPA's: level, and pattern over the day."""
    r = EPA[ba]
    epa, last = marginal(ba, 2023), marginal(ba, 2022)
    m23, m24 = np.array(r["mef"]), prof(regions(), ba)[1]
    c = lambda u, v: float(np.corrcoef(u, v)[0, 1])
    q = r["yearly"]
    return dict(epa=epa.tolist(), epa_2022=last.tolist(), ours=m23.tolist(),
                aef=r["aef"], mean=dict(epa=float(epa.mean()), ours=float(m23.mean()),
                                        ours_2024=float(m24.mean())),
                yearly=q, rebuilt=r["rebuilt"],
                corr=dict(ours=c(epa, m23), ours_2024=c(epa, m24), aef=c(epa, r["aef"]),
                          ours_aef=c(m23, r["aef"]), last_year=c(epa, last),
                          load=c(epa, np.mean(r["2023"]["hourly"], 0))),
                span=float(np.ptp(epa)), span_ours=float(np.ptp(m23)),
                ratio=float(np.max(epa / np.array(r["aef"]))))


def summary(R):
    """Mean cost over the workloads and the share of the gap that a rule closes."""
    keys = list(R[0])
    e = {k: float(np.mean([r[k] for r in R])) for k in keys}
    if "cap 0.3" in e:
        f = min((k for k in keys if k.startswith("cap")), key=e.get)
        e["best cap"] = e[f]
    return dict(cost=e, sd=max(float(np.std([r[k] for r in R], ddof=1)) for k in keys),
                closed={k: (e["nash"] - v) / (e["nash"] - 1) for k, v in e.items()})


def main():
    w = int(sys.argv[1]) if len(sys.argv) > 1 else max(1, (os.cpu_count() or 2) - 4)
    t0 = time.time()
    jobs = [(ba, s, k, f) for f in reversed(DEGREE) for s in SHARES[::-1] for ba in BAS
            for k in range(SEEDS)]
    back = [(ba, s, k) for s in SHARES for ba in BAS for k in range(SEEDS)]
    with Pool(w) as p:
        res = p.map(one, jobs, chunksize=2)
        rev = p.map(own, back, chunksize=4)
    out = dict(config=dict(shares=SHARES, seeds=SEEDS, gap=GAP, limit=LIMIT),
               level={ba: level(ba) for ba in BAS}, table={}, own={})
    show = ("fixed", "fixed 2022", "fixed ours", "groups", "shade", "shade 2022",
            "shade ours")
    for kind in DEGREE:
        for s in SHARES:
            for ba in BAS:
                R = [r for j, r in res if (j[0], j[1], j[3]) == (ba, s, kind)]
                e = out["table"][f"{kind}|{s}|{ba}"] = dict(
                    summary([r["cost"] for r in R]), fall=max(r["fall"] for r in R),
                    undercut=max(r["undercut"] for r in R),
                    **{q: {k: max(r[q][k] for r in R) for k in R[0][q]}
                       for q in ("added", "beyond")})
                print(kind, s, ba, "nash %.3f" % (100 * (e["cost"]["nash"] - 1)),
                      "closed", {k: round(100 * e["closed"][k], 1) for k in show})
    for s in SHARES:
        for ba in BAS:
            e = out["own"][f"{s}|{ba}"] = summary(
                [r for j, r in rev if j[0] == ba and j[1] == s])
            print("own", s, ba, {k: round(100 * (v - 1), 2) for k, v in e["cost"].items()},
                  {k: round(100 * v, 1) for k, v in e["closed"].items()})
    save("N14.json", out)
    print(f"{time.time() - t0:.0f} s")


if __name__ == "__main__":
    main()
