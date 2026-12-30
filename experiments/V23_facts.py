"""V23: facts about the inputs, and certificates for the main comparison.

Numbers that the text uses and no other result file holds.

  facts         CAISO's import share, the mean emission factors of the day, the
                standard error of the hourly marginal factors (from the bootstrap
                intervals in E1.json) and the curtailment totals.
  certificates  For each of the 60 instances of the main comparison (E3): the
                Frank-Wolfe gap of the planner's profile, which bounds C(x) - C*
                without knowing C*, and the largest gain any operator still has at
                the reported equilibrium.  Both relative to cost.  Also the shares
                of the equilibrium's and of the planner's load in hours with a
                negative slope estimate.

  fit_range     The flexible load in its busiest hour at a share of 4%, as a
                multiple of the 95th percentile of the day-over-day changes in
                net load that the regression of that hour was fitted on.
  timing        Milliseconds for one operator's local problem (n = 32, T = 24).
  privacy       Excess of the equilibrium on the three instances of V7.
  arrival       Share of an operator's energy that is due before its own mean
                arrival hour in the generated workloads, whose deadlines count
                from midnight.

Run from the artifact folder (each part can be run alone):
    python experiments/V23_facts.py [--facts] [--certificates] [--fit-range]
                                    [--timing] [--privacy] [--arrival]
`--facts` and `--fit-range` need the EIA-930 file, the rest only E1.json.
"""
import json
import os
import sys
import time
from concurrent.futures import ProcessPoolExecutor

for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_v, "1")

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.join(HERE, "..", "src"))

import numpy as np

from E1_calibrate import BAS, load, series
from E3_main import SEEDS, build, conform
import E9_threshold as E9
from gh.core import nash, max_gain, solve_sep_qp
from gh.instances import make_instance
from gh.shade_jacobi import fw_gap
import gh.baselines as B

RES = os.path.join(HERE, "..", "results")
DATA = os.path.join(HERE, "..", "data")


def facts(store):
    out = {"provenance": "Descriptive facts from EIA-930, E1.json and the "
                         "curtailment files."}
    d = store["ba"]["CISO"]
    own = d["gen"].sum(axis=1)
    ok = np.isfinite(d["dem"]) & (d["dem"] > 0) & (own > 0)
    dem, ni = d["dem"][ok], d["dem"][ok] - own[ok]
    out["caiso_net_import_share"] = float(ni.sum() / dem.sum())
    out["caiso_net_import_share_hourly_mean"] = float((ni / dem).mean())
    out["caiso_net_import_share_max_hour"] = float((ni / dem).max())
    e1 = json.load(open(os.path.join(RES, "E1.json"), encoding="utf-8"))
    out["regions"] = {}
    for b in BAS:
        r = e1["regions"][b]
        m, a = np.array(r["mef_h"]), np.array(r["aef_h"])
        se = (np.array(r["mef_hi_h"]) - np.array(r["mef_lo_h"])) / (2 * 1.96) / m
        out["regions"][b] = dict(
            mef_mean=float(m.mean()), aef_mean=float(a.mean()),
            mef_rel_se_median=float(np.median(se)),
            mef_rel_se_max=float(se.max()),
            aef_spread=float(a.max() / a.min()),
            mef_spread=float(m.max() / m.min()),
            min_mef_lower_minus_aef=float((np.array(r["mef_lo_h"]) - a).min()))
    for y, fn in (("2024", "caiso_curtailment_hourly.json"),
                  ("2025_jan_may", "caiso_curtailment_hourly_2025.json")):
        out[f"curtailment_TWh_{y}"] = json.load(
            open(os.path.join(DATA, fn), encoding="utf-8"))["total_TWh"]
    return out


def certify(args):
    b, s, prof, neg = args
    a, m, be, dm = (*map(np.asarray, prof[:3]), prof[3])
    inst = build(a, m, be, dm, s)
    xs = B._planner_fast(inst)
    Cs = inst.social(xs)
    xn = nash(inst)[0]
    cost = float(np.sum(xn.sum(0) * (inst.a + inst.b * xn.sum(0))))
    gain = max_gain(inst, xn, lambda i, rest: inst.a + inst.b * rest
                    + inst.lam[i] * inst.psi[i])
    share = lambda x: float(x.sum(0)[np.asarray(neg)].sum() / x.sum())
    return dict(region=b, seed=s, planner_gap=float(fw_gap(inst, xs) / Cs),
                load_in_negative_slope_hours=share(xn),
                planner_load_in_negative_slope_hours=share(xs),
                nash_gain=float(gain / cost),
                nash_ratio=float(inst.social(xn) / Cs))


def profile(b):
    """The profile E3 builds for region b, read from E1.json."""
    r = json.load(open(os.path.join(RES, "E1.json"), encoding="utf-8"))["regions"][b]
    a, dm = np.array(r["aef_h"]), r["load_GWh_d"] * 1e3
    m, be, _, _ = conform(a, np.array(r["mef_h"]), np.array(r["beta_h"]))
    return (a, m, be, dm), (np.array(r["beta_h"]) < 0).tolist()


def busiest_hour(args):
    b, share, seed, q95 = args
    inst = E9.build(*profile(b)[0], share, seed)
    return (b, float((nash(inst, tol=1e-6)[0].sum(0) / q95).max()),
            float((B._planner_fast(inst).sum(0) / q95).max()))


def fit_range(store, ex, share=0.04, seeds=3):
    jobs = []
    for b in BAS:
        h, dem, _, vre = series(store, b)
        q95 = np.full(24, np.nan)
        for k in range(24):              # series() numbers the hours 1 to 24
            q95[k] = np.quantile(np.abs(np.diff((dem - vre)[h == k + 1])), 0.95)
        jobs += [(b, share, s, q95) for s in range(seeds)]
    rows = list(ex.map(busiest_hour, jobs))
    return dict(share=share, seeds=seeds, **{
        b: dict(equilibrium=float(np.mean([r[1] for r in rows if r[0] == b])),
                planner=float(np.mean([r[2] for r in rows if r[0] == b])))
        for b in BAS})


def timing(reps=20):
    out = {}
    for b in BAS:
        inst = build(*profile(b)[0], 0)
        x = B._planner_fast(inst)
        ms = []
        for _ in range(reps):
            for i in range(inst.n):
                q = inst.m + 2 * inst.b * (x.sum(0) - x[i])
                t0 = time.perf_counter()
                solve_sep_qp(q, inst.b, inst.X[i])
                ms.append(1e3 * (time.perf_counter() - t0))
        out[b] = dict(median=float(np.median(ms)),
                      p99=float(np.quantile(ms, 0.99)), n=len(ms))
    return out


def privacy_instance(n):
    inst = make_instance(n=n, T=32, seed=3, kappa=1.0, lam=0.0)
    return float(100 * (inst.social(nash(inst)[0]) / B.planner_value(inst) - 1))


def arrival():
    due, energy = [], []
    for b in BAS:                     # same workloads everywhere, another check
        prof = profile(b)[0]
        for s in range(SEEDS):
            inst = build(*prof, s)
            total = sum(X.E for X in inst.X)
            for X, psi in zip(inst.X, inst.psi):
                h0 = 24 * psi[0]      # psi[t] = |t - h0| / 24
                due.append(X.R[int(h0) - 1] / X.E)
                energy.append(X.E / total)
    due, energy = np.array(due), np.array(energy)
    per = due.reshape(len(BAS), -1).mean(1)
    assert np.ptp(per) < 1e-12
    return dict(operators=len(due) // len(BAS), mean=float(due.mean()),
                energy_weighted=float(due @ energy / energy.sum()))


def main():
    p = os.path.join(RES, "V23.json")
    out = json.load(open(p, encoding="utf-8")) if os.path.exists(p) else {}
    parts = [x for x in sys.argv[1:] if x.startswith("--")]
    want = lambda name: not parts or name in parts
    store = load() if want("--facts") or want("--fit-range") else None
    if want("--timing"):              # before the pool starts, on an idle machine
        out["local_problem_ms"] = timing()
    if want("--arrival"):
        out["due_before_arrival"] = arrival()
    if want("--facts"):
        out.update(facts(store))
    with ProcessPoolExecutor(max(1, min(12, (os.cpu_count() or 2) - 2))) as ex:
        if want("--privacy"):
            ns = (8, 16, 32)
            out["privacy_nash_excess_pct"] = dict(
                zip(map(str, ns), ex.map(privacy_instance, ns)))
        if want("--fit-range"):
            out["fit_range"] = fit_range(store, ex)
        if want("--certificates"):
            jobs = []
            for b in BAS:
                (a, m, be, dm), neg = profile(b)
                jobs += [(b, s, (a.tolist(), m.tolist(), be.tolist(), dm), neg)
                         for s in range(SEEDS)]
            rows = list(ex.map(certify, jobs))
            out["certificates"] = dict(
                n=len(rows),
                planner_gap_max=max(r["planner_gap"] for r in rows),
                nash_gain_max=max(r["nash_gain"] for r in rows),
                **{k: {b: float(np.mean([r[k] for r in rows if r["region"] == b]))
                       for b in BAS}
                   for k in ("load_in_negative_slope_hours",
                             "planner_load_in_negative_slope_hours")},
                rows=rows)
    json.dump(out, open(p, "w", encoding="utf-8"), indent=1)
    print(json.dumps({k: v for k, v in out.items() if k != "certificates"}, indent=1))
    if "certificates" in out:
        c = out["certificates"]
        print({k: v for k, v in c.items() if k != "rows"})


if __name__ == "__main__":
    main()
