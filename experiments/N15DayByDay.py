"""N15: the three real grids day by day.

Table 1 and N14 play one average day.  Here every day is a game of its own.  The agents
follow the average factor that the grid had in each hour of that day, and their load
meets the cost curve of that day.

epa      EPA's curve of the fossil plants (N14) at the fossil load of the day, 2023
ours 23  E1's regression on the same months: the marginal factor of the hour, shifted by
         the slope times the distance of the day's net load from its mean
ours 24  the same for July to December 2024, the months of Table 1

Every day has the same flexible energy, a share of mean daily demand, and a workload of
its own.  Days with a missing hour are left out.  Costs are totals over the days.

Rules
  agnostic, nash    as in the main comparison, on the average factor of the day
  fixed             exact marginal factor of the day at zero flexible load
  shade             SHADE on the nondecreasing fit of the day's curve
  fixed mean        one marginal factor per clock hour for the whole half-year
  shade mean        SHADE on the mean curve of the half-year
  planner           cheapest plan, with a proven lower bound

Run:  python experiments/N15DayByDay.py [WORKERS]   -> results/N15.json  (some minutes)
"""
import functools
import os
import sys
import time
from multiprocessing import Pool

import numpy as np

from rev_common import BAS, TODAY, prof, regions, save
import E1_calibrate as E1
from E9_threshold import build
from N5Rules import agnostic
from N8DispatchRules import settlement_slope, top
from N14EpaCurves import DEGREE, EPA, SUMMER, cutoff, emissions
from gh import Curves as curves, Fast as fast
from gh.Response import best_plan, isotonic_curve, undercut, value

SHARES = (TODAY, 0.01, 0.02, 0.05)
GAP = 1e-5
LIMIT = 120.0                                   # processor seconds for the best plan
T = 24
_D = {}


def start(days24):
    _D["ours 24"] = days24


@functools.lru_cache(maxsize=None)
def days(truth, ba):
    if truth == "ours 24":
        return _D[truth][ba]
    return {k: np.array(v, float) for k, v in EPA[ba]["days"].items()}


@functools.lru_cache(maxsize=None)
def fossil(ba, degree):
    """Fossil load by day and hour and EPA's two emission curves."""
    r = EPA[ba]["2023"]
    return (np.array(r["hourly"], float),
            {s: emissions(r, s, degree) for s in ("summer", "winter")})


@functools.lru_cache(maxsize=None)
def quadratic(truth, ba):
    """Our marginal factor and slope by clock hour."""
    if truth == "ours 24":
        return prof(regions(), ba)[1:3]
    return np.array(EPA[ba]["mef"]), cutoff(np.array(EPA[ba]["beta"]))


def true_cost(truth, ba, grid):
    """V[d, t, k]: emissions in kg that grid[k] MW cause in hour t of day d."""
    if truth.startswith("epa"):
        L, f = fossil(ba, DEGREE[truth.split()[1]])
        return np.concatenate([
            f[s](q[:, :, None] + grid) - f[s](q)[:, :, None]
            for s, q in (("summer", L[:SUMMER]), ("winter", L[SUMMER:]))])
    m, b = quadratic(truth, ba)
    net = days(truth, ba)["net"]
    m = m + 2 * b * (net - np.nanmean(net, 0))
    return m[:, :, None] * grid + b[None, :, None] * grid ** 2


def one(job):
    truth, share, ba, d = job
    a, demand = days(truth, ba)["aef"], days(truth, ba)["demand"]
    if not np.isfinite(a[d]).all():
        return job, None
    good = np.isfinite(a).all(1)
    m = true_cost(truth, ba, np.array([0.0, 40.0]))[d, :, 1] / 40.0
    slope = (settlement_slope(a[d], m, demand[d]) if truth.startswith("epa")
             else quadratic(truth, ba)[1])
    unit = np.ones(T)                           # the marginal factor may be the lower one
    g = fast.Game(build(unit, unit, unit, float(np.nanmean(demand, 0).sum()), share, d))
    g = g.but(a=a[d], m=m, b=slope)
    grid = np.r_[0.0, np.linspace(0, 1, 41)[1:] ** 1.3 * float(top(g).max())]
    V = true_cost(truth, ba, grid)
    mean, V = V[good].mean(0), V[d]
    slopes = lambda W: isotonic_curve(grid, W, top(g))
    X = dict(agnostic=agnostic(g), nash=fast.equilibrium(g), fixed=fast.fixed_signal(g, m),
             shade=curves.shade(slopes(V), g, tol=1e-5, K=2000)[0])
    X["fixed mean"] = fast.fixed_signal(g, mean[:, 1] / grid[1])
    X["shade mean"] = curves.shade(slopes(mean), g, tol=1e-5, K=2000)[0]
    X["planner"], _, bound = best_plan(grid, V, g, gap=GAP, limit=LIMIT)
    E = g.E.sum()
    cost = {k: value(grid, V, x.sum(0)) / E for k, x in X.items()}
    return job, dict(cost, bound=bound / E, undercut=undercut(bound / E, cost.values()),
                     corr=float(np.corrcoef(a[d], m)[0, 1]), span=float(np.ptp(a[d])),
                     span_mef=float(np.ptp(m)), lowest=float(m.min()),
                     below=float(np.mean(m < a[d])))


def interval(R, draws=2000):
    """95% interval of the equilibrium's excess when blocks of seven days are resampled."""
    rng = np.random.default_rng(0)
    q = np.array([[r["nash"], r["bound"]] for r in R])
    n = len(q)
    s = rng.integers(0, n, (draws, -(-n // 7)))
    k = ((s[:, :, None] + np.arange(7)) % n).reshape(draws, -1)[:, :n]
    e = q[k].sum(1)
    return np.percentile(e[:, 0] / e[:, 1] - 1, [2.5, 97.5]).tolist()


def main():
    w = int(sys.argv[1]) if len(sys.argv) > 1 else max(1, (os.cpu_count() or 2) - 4)
    t0 = time.time()
    store = E1.load()
    days24 = {ba: E1.daily(store, ba, 2024) for ba in BAS}
    kinds = [(f"epa {k}", SHARES if k == "cubic" else SHARES[:1]) for k in DEGREE]
    kinds += [("ours 23", SHARES), ("ours 24", SHARES)]
    cells = [(k, s, ba) for k, shares in kinds for s in shares for ba in BAS]
    jobs = [c + (d,) for c in cells for d in range(184)]
    with Pool(w, start, (days24,)) as p:
        res = dict(p.imap_unordered(one, jobs[::-1], chunksize=4))
    out = dict(config=dict(shares=SHARES, gap=GAP, limit=LIMIT), table={})
    for c in cells:
        R = [r for d in range(184) if (r := res[c + (d,)])]
        e = {k: float(np.mean([r[k] for r in R])) for k in R[0]}
        facts = ("bound", "undercut", "corr", "span", "span_mef", "lowest", "below")
        rules = [k for k in e if k not in facts]
        gap = e["nash"] - e["bound"]
        out["table"]["|".join(map(str, c))] = q = dict(
            days=len(R), mean=e, lowest=min(r["lowest"] for r in R),
            undercut=max(r["undercut"] for r in R),
            cost={k: e[k] / e["bound"] for k in rules},
            closed={k: (e["nash"] - e[k]) / gap for k in rules}, interval=interval(R),
            worse=float(np.mean([r["nash"] > r["agnostic"] for r in R])))
        print(*c, len(R), "days, excess",
              {k: round(100 * (v - 1), 3) for k, v in q["cost"].items()},
              "closed", {k: round(100 * q["closed"][k], 1) for k in rules
                         if k.startswith(("fixed", "shade"))},
              "interval", np.round(100 * np.array(q["interval"]), 2).tolist())
    save("N15.json", out)
    print(f"{time.time() - t0:.0f} s")


if __name__ == "__main__":
    main()
