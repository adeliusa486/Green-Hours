"""N8 (rules): every rule on a grid whose emission response is known (RTS-GMLC).

The true response comes from unit commitment and network-constrained dispatch
(N8DispatchTable.py).  Emissions are those the flexible load causes, in kg per
flexible MWh: system emissions with it minus system emissions without it.

day     The grid operator computes the response of the next day from its forecasts.
        Every rule gets what that calculation contains: the average factor, the
        marginal factor, or the whole curve.  Schedules are scored on the forecast day
        (ahead) and on the real-time dispatch of the same day (real).
season  Hourly factors are estimated from metered data exactly as for the EIA regions
        (day-over-day regression on net load) and compared with the true response of
        the same half-year and of the other one.

Rules
  agnostic, naive, nash   as in the main comparison, on the average factor
  static q                marginal factor averaged over the first q MW of extra load
  groups G                the operators answer in G groups, one after the other, each on
                          the marginal factor at the load placed so far
  shade                   SHADE on the nondecreasing fit of the curve, fitted over the
                          loads that the operators can place in the hour
  planner                 cheapest schedule, mixed-integer program with a proven bound

Run:  python experiments/N8DispatchRules.py day FIRST STEP [WORKERS]   one part
      python experiments/N8DispatchRules.py season [WORKERS]
      python experiments/N8DispatchRules.py merge       -> results/N8.json
"""
import glob
import json
import os
import sys
import time
from multiprocessing import Pool

import numpy as np

from rev_common import RES, TODAY, save
from E9_threshold import build
from gh import Curves as curves, Fast as fast
from gh.Response import best_plan, isotonic_curve, undercut, value

SHARES = (TODAY, 0.01, 0.02, 0.05)
STATIC = (5, 50, 100, 200, 400)
GROUPS = (4, 8)
GAP = 2e-3
T = 24
_D = {}


def data():
    if not _D:
        for k, f in (("ahead", "N8DispatchTable.npz"),
                     ("real", "N8DispatchRealtime.npz")):
            z = np.load(os.path.join(RES, f))
            E = z["E"].astype(float) * 1000.0                 # kg per hour
            _D[k] = dict(E=E, W=E - E[:, :, :1], D=z["demand"].astype(float),
                         vre=z["vre"].astype(float),
                         curtailed=z["curtailed"].astype(float),
                         shed=z["shed"].astype(float))
            _D["grid"] = z["grid"]
        _D["month"] = np.load(os.path.join(RES, "N8DispatchTable.npz"))["month"]
    return _D


def workload(share, seed):
    """The operators of the main experiments, without any emission factor."""
    dm = data()["ahead"]["D"].mean(0).sum()
    one = np.ones(T)
    return fast.Game(build(one, one, one, dm, share, seed))


def top(g):
    """Largest load that the operators can place in each hour."""
    return np.minimum(g.U.sum(0), g.E.sum())


def settlement_slope(a, m, D):
    """Slope of the reported rate E(D+y)/(D+y) at y = 0."""
    return np.maximum((m - a) / D, 1e-9)


def groups(g, W, grid, G):
    """Cascaded groups: each sees the marginal factor at the load placed before it."""
    x = np.zeros((g.n, T))
    y = np.zeros(T)
    for k in range(G):
        i = np.arange(k, g.n, G)
        s = np.array([np.interp(y[t] + 25.0, grid, W[t]) - np.interp(y[t], grid, W[t])
                      for t in range(T)]) / 25.0
        x[i] = fast.fixed_signal(g.only(i), s)
        y = x.sum(0)
    return x


def schedules(g, a, W, D, grid, curve, tol=1e-3):
    at = lambda q: np.array([np.interp(q, grid, W[t]) for t in range(T)]) / q
    out = {"agnostic": fast.qp_batch(-2 * g.arrival, np.ones(T), g.E, g.U, g.R),
           "naive": fast.fixed_signal(g, a),
           "nash": fast.equilibrium(g, signal=a, slope=settlement_slope(a, at(5), D))}
    for q in STATIC:
        out[f"static {q}"] = fast.fixed_signal(g, at(q))
    for G in GROUPS:
        out[f"groups {G}"] = groups(g, W, grid, G)
    x, info = curves.shade(curve, g, tol=tol, K=400)
    out["shade"] = x
    return out, info["rounds"]


def one_day(arg):
    day, share = arg
    d = data()
    A, R, grid = d["ahead"], d["real"], d["grid"]
    g = workload(share, day)
    W, a = A["W"][day], A["E"][day][:, 0] / A["D"][day]
    X, rounds = schedules(g, a, W, A["D"][day], grid, isotonic_curve(grid, W, top(g)))
    X["planner"], c, lb = best_plan(grid, W, g, gap=GAP, limit=60.0)
    E = g.E.sum()
    return dict(day=day, share=share, energy=E, rounds=rounds, bound=lb / E,
                peak=float(max(x.sum(0).max() for x in X.values())),
                ahead={k: value(grid, W, x.sum(0)) / E for k, x in X.items()},
                real={k: value(grid, R["W"][day], x.sum(0)) / E for k, x in X.items()})


# ---------------------------------------------------------------- estimated factors
def regress(days):
    """E1's estimator on metered demand, wind and solar output and emissions."""
    A = data()["ahead"]
    a, m, b = np.zeros(T), np.zeros(T), np.zeros(T)
    for h in range(T):
        e, D = A["E"][days, h, 0], A["D"][days, h]
        L = D - np.maximum(A["vre"][days, h] - A["curtailed"][days, h, 0], 0)
        a[h] = np.mean(e / D)
        de, dL, Lm = np.diff(e), np.diff(L), 0.5 * (L[1:] + L[:-1])
        m[h] = dL @ de / (dL @ dL)
        b[h] = 0.5 * np.linalg.lstsq(np.c_[dL, dL * (Lm - Lm.mean())], de,
                                     rcond=None)[0][1]
    return a, m, b


def halves():
    m = data()["month"]
    return {"Jan-Jun": np.flatnonzero(m <= 6), "Jul-Dec": np.flatnonzero(m >= 7)}


def season_point(arg):
    """One half-year with one fixed daily schedule, scored on the mean response."""
    name, share, seed = arg
    d, H = data(), halves()
    grid, A = d["grid"], d["ahead"]
    W = A["W"][H[name]].mean(0)
    other = A["W"][H["Jul-Dec" if name == "Jan-Jun" else "Jan-Jun"]].mean(0)
    a, m, _ = regress(H[name])
    g = workload(share, seed)
    X, _ = schedules(g, a, W, A["D"][H[name]].mean(0), grid,
                     isotonic_curve(grid, W, top(g)))
    X["static estimated"] = fast.fixed_signal(g, m)
    X["shade other half"] = curves.shade(isotonic_curve(grid, other, top(g)), g,
                                         tol=1e-4, K=400)[0]
    X["planner"], _, lb = best_plan(grid, W, g, gap=GAP, limit=60.0)
    E = g.E.sum()
    return arg, {k: value(grid, W, x.sum(0)) / E for k, x in X.items()} | {"bound": lb / E}


def season(workers):
    d = data()
    grid, A = d["grid"], d["ahead"]
    with Pool(workers) as p:
        res = p.map(season_point, [(n, s, k) for s in SHARES[::-1] for n in halves()
                                   for k in range(6)], chunksize=1)
    out = {}
    for name, days in halves().items():
        W = A["W"][days].mean(0)
        a, m, b = regress(days)
        true = np.array([np.interp(100, grid, W[t]) for t in range(T)]) / 100
        r = dict(aef=a.tolist(), mef_estimated=m.tolist(), slope_estimated=b.tolist(),
                 mef_true=true.tolist(),
                 rms_error=float(np.sqrt(np.mean((m - true) ** 2)) / true.mean()),
                 corr_estimated=float(np.corrcoef(m, true)[0, 1]),
                 corr_average=float(np.corrcoef(a, true)[0, 1]), shares={})
        for s in SHARES:
            rows = [q for (n, z, _), q in res if n == name and z == s]
            r["shares"][str(s)] = {k: float(np.mean([q[k] for q in rows]))
                                   for k in rows[0]}
            assert max(undercut(q["bound"], q.values()) for q in rows) < 1e-6
            print(name, s, {k: round(v) for k, v in r["shares"][str(s)].items()})
        print(name, "error %.1f%%" % (100 * r["rms_error"]), "corr",
              round(r["corr_estimated"], 2), round(r["corr_average"], 2))
        out[name] = r
    save("N8Season.json", out)


def merge():
    rows = []
    for f in sorted(glob.glob(os.path.join(RES, "N8Parts", "*.json"))):
        rows += json.load(open(f))
    rows.sort(key=lambda r: (r["share"], r["day"]))
    out = dict(config=dict(shares=SHARES, gap=GAP, days=len({r["day"] for r in rows})),
               season=json.load(open(os.path.join(RES, "N8Season.json"))), day={})
    month = data()["month"]
    for s in SHARES:
        R = [r for r in rows if r["share"] == s]
        assert len({r["day"] for r in R}) == len(R) == 366
        e = {"n": len(R), "bound": float(np.mean([r["bound"] for r in R])),
             "rounds": float(np.median([r["rounds"] for r in R])),
             "peak_MW": float(max(r["peak"] for r in R)),
             "undercut": max(undercut(r["bound"], r["ahead"].values()) for r in R)}
        for stage in ("ahead", "real"):
            keys = list(R[0][stage])
            V = {k: np.array([r[stage][k] for r in R]) for k in keys}
            e[stage] = {k: float(v.mean()) for k, v in V.items()}
            # share of the gap between equilibrium and planner, weeks resampled together
            rng = np.random.default_rng(0)
            wk = np.arange(len(R)) // 7
            idx = [np.flatnonzero(wk == w) for w in range(wk.max() + 1)]
            draws = [np.concatenate([idx[j] for j in rng.integers(0, len(idx), len(idx))])
                     for _ in range(2000)]
            low = V["planner"] if stage == "real" else np.array([r["bound"] for r in R])
            cl = {}
            for k in keys:
                c = lambda i: (V["nash"][i].mean() - V[k][i].mean()) / (
                    V["nash"][i].mean() - low[i].mean())
                q = np.percentile([c(i) for i in draws], [2.5, 97.5])
                cl[k] = [float(c(np.arange(len(R)))), float(q[0]), float(q[1])]
            e[stage + "_closed"] = cl
            e[stage + "_days_shade_beats_best_static"] = float(np.mean(
                V["shade"] < np.min([V[f"static {q}"] for q in STATIC], axis=0) - 1e-9))
        e["by_month"] = {k: [float(np.mean([r["ahead"][k] for r in R
                                            if month[r["day"]] == m]))
                             for m in range(1, 13)]
                         for k in ("nash", "static 50", "shade", "planner")}
        out["day"][str(s)] = e
        print(s, "ahead", {k: round(v) for k, v in e["ahead"].items()}, "bound",
              round(e["bound"]))
        print("   real ", {k: round(v) for k, v in e["real"].items()})
        print("   closed ahead", {k: round(100 * v[0]) for k, v in
                                  e["ahead_closed"].items()})
    save("N8.json", out)


def main():
    if sys.argv[1] == "merge":
        return merge()
    k = 2 if sys.argv[1] == "season" else 4
    w = int(sys.argv[k]) if len(sys.argv) > k else max(1, (os.cpu_count() or 2) - 4)
    if sys.argv[1] == "season":
        return season(w)
    first, step = int(sys.argv[2]), int(sys.argv[3])
    t0 = time.time()
    jobs = [(d, s) for d in range(first, 366, step) for s in SHARES]
    with Pool(w) as p:
        rows = p.map(one_day, jobs, chunksize=1)
    os.makedirs(os.path.join(RES, "N8Parts"), exist_ok=True)
    save(os.path.join("N8Parts", f"Day{first}Of{step}.json"), rows)
    print(f"{len(rows)} problems in {time.time() - t0:.0f} s")


if __name__ == "__main__":
    main()
