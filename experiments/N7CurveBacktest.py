"""N7: a curtailment curve that is published before the week it is used (CAISO).

The response of a week is that of R11 and R14: flexible load first takes the energy that
CAISO recorded as System curtailment, then pays the marginal response estimated on
hours without curtailment.  Here nothing about the week itself is known in advance.  The
published curve is the mean marginal response over the preceding days (28 by default),
and it is scored on the next seven days.  The 39 weeks run from 29 July to 29 December
2024 and from 29 January to 27 May 2025.  A curve of 56 days exists only for the weeks
that have so much history behind them, so it is stored but not summarized.  Factors above the surplus, and the average factor, are
those of the same half-year, so the test isolates how well past curtailment predicts the
next week.

Rules: equilibrium on the average factor, static marginal factor of the smooth model,
static factor at zero load from the past curve, SHADE on the smooth slopes, SHADE on the
past curve, and the optimum for the week, which knows its curtailment distribution.

Run:  python experiments/N7CurveBacktest.py [WORKERS]   -> results/N7.json
"""
import datetime
import os
import sys
import time
from multiprocessing import Pool

import numpy as np

from rev_common import TODAY, prof, regions, save
import R11_measured_cliff as R11
import R14_cliff_2025 as R14
from E3_main import conform
from E9_threshold import build
from gh import Curves as curves, Fast as fast
from gh.measured_cliff import MixtureCliff

SHARES = (TODAY, 5 * TODAY, 0.05)
PAST = (7, 14, 28, 56)
SEEDS = 3
_S = {}


def setup():
    if _S:
        return _S
    reg = regions()
    meta, cur = R11.curtailment()
    cal = R11.calibrate_uncurtailed(cur)
    a, m, b, dm = prof(reg, "CISO")
    mh, bh, _, _ = conform(a, cal["mef_nc"], cal["beta_nc"])
    _S["2024"] = dict(cur=cur, p=(a, m, b, dm), hi=(mh, bh), first="2024-07-01",
                      last="2024-12-31")
    _, cur = R14.curtailment_2025()
    store = R14.load_2025()
    cal = R14.calibrate_uncurtailed_2025(cur, store)
    a, m, b, dm = R14.E1.hourly_profile(store, "CISO")
    a = np.asarray(a, float)
    m1, b1, _, _ = conform(a, np.asarray(m, float), np.asarray(b, float))
    mh, bh, _, _ = conform(a, R14.fill(cal["mef_nc"])[0], R14.fill(cal["beta_nc"])[0])
    _S["2025"] = dict(cur=cur, p=(a, m1, b1, float(dm)), hi=(mh, bh),
                      first="2025-01-01", last="2025-05-31")
    return _S


def surplus(cur, start, days):
    d0 = datetime.date.fromisoformat(start)
    names = [(d0 + datetime.timedelta(k)).isoformat() for k in range(days)]
    return R11.headroom(cur, names, "system")


def weeks():
    out = []
    for y, s in setup().items():
        d = datetime.date.fromisoformat(s["first"]) + datetime.timedelta(28)
        while d + datetime.timedelta(6) <= datetime.date.fromisoformat(s["last"]):
            out.append((y, d.isoformat()))
            d += datetime.timedelta(7)
    return out


def one(job):
    (year, start), share, seed = job
    s = setup()[year]
    a, m, b, dm = s["p"]
    g = fast.Game(build(a, m, b, dm, share, seed))
    curve = lambda H: curves.Curve.of_curtailment(MixtureCliff(H, *s["hi"], ramp=1.0))
    week = curve(surplus(s["cur"], start, 7))
    X = dict(nash=fast.equilibrium(g), static=fast.fixed_signal(g, m),
             shade_smooth=fast.shade(g, tol=1e-6)[0])
    first = datetime.date.fromisoformat(s["first"])
    for n in PAST:
        d0 = datetime.date.fromisoformat(start) - datetime.timedelta(n)
        if d0 < first:
            continue
        cv = curve(surplus(s["cur"], d0.isoformat(), n))
        X[f"shade_past_{n}"] = curves.shade(cv, g, tol=1e-4, K=1500)[0]
        if n == 28:
            X["static_past"] = fast.fixed_signal(g, cv.marginal(np.zeros(24)))
    x, info = curves.shade(week, g, tol=1e-5, K=4000, vertex=True)
    best = week.cost(x.sum(0))
    return dict(week=start, year=year, share=share, seed=seed, best=best,
                proven_gap=info["certificate"], energy=float(g.E.sum()),
                surplus=float(surplus(s["cur"], start, 7).sum()),
                cost={k: week.cost(v.sum(0)) for k, v in X.items()})


def main():
    w = int(sys.argv[1]) if len(sys.argv) > 1 else max(1, (os.cpu_count() or 2) - 4)
    t0 = time.time()
    jobs = [(q, s, k) for s in SHARES for q in weeks() for k in range(SEEDS)]
    with Pool(w) as p:
        rows = p.map(one, jobs, chunksize=2)
    out = dict(config=dict(shares=SHARES, seeds=SEEDS, past=PAST,
                           weeks=[list(q) for q in weeks()]), rows=rows, summary={})
    print(len(weeks()), "weeks, largest proven gap",
          max(r["proven_gap"] for r in rows))
    for s in SHARES:
        for y in ("2024", "2025", "all"):
            R = [r for r in rows if r["share"] == s and y in (r["year"], "all")]
            best = sum(r["best"] for r in R)
            keys = [k for k in R[0]["cost"] if all(k in r["cost"] for r in R)]
            tot = {k: sum(r["cost"][k] for r in R) for k in keys}
            e = {k: dict(excess=tot[k] / best - 1,
                         closed=(tot["nash"] - tot[k]) / (tot["nash"] - best))
                 for k in keys}
            wk = sorted({r["week"] for r in R})
            per = {q: [sum(r["cost"][k] for r in R if r["week"] == q)
                       for k in ("nash", "static", "shade_past_28")] for q in wk}
            e["weeks"] = len(wk)
            e["weeks_shade_past_beats_static"] = sum(v[2] < v[1] for v in per.values())
            e["weeks_shade_past_beats_nash"] = sum(v[2] < v[0] for v in per.values())
            out["summary"][f"{s}|{y}"] = e
            print(s, y, {k: f"{100 * v['excess']:.1f}% ({100 * v['closed']:.0f})"
                         for k, v in e.items() if isinstance(v, dict)},
                  e["weeks_shade_past_beats_static"], "of", e["weeks"])
    save("N7.json", out)
    print(f"{time.time() - t0:.0f} s")


if __name__ == "__main__":
    main()
