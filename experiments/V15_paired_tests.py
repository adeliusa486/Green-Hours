"""V15: paired tests for the main comparison.

Every method of the main comparison sees the same twenty workloads on the same
three grids, so methods can be compared pair by pair.  The script runs E3's
methods on E3's seeds, keeps the ratio of every run, and reports for each method
against the equilibrium

  * the mean paired difference and its 95% interval over seeds and regions
  * a two-sided Wilcoxon signed-rank test on the 60 pairs
  * Cohen's d_z for paired samples, the size of the difference in units of its
    standard deviation

and the same for the 20 pairs of each region.  All per-run ratios are stored.

Run:  python experiments/V15_paired_tests.py      -> results/V15.json
"""
import json
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import numpy as np
from scipy import stats

import gh.baselines as B
from E1_calibrate import BAS, load, hourly_profile
from E3_main import (METHODS, NICE, SEEDS, build, conform, _ne)

OUT = os.path.join(os.path.dirname(__file__), "..", "results", "V15.json")
REF = "Independent greedy"          # the equilibrium


def paired(diff):
    """Summarize a vector of paired differences (method - equilibrium)."""
    d = np.asarray(diff, float)
    n = len(d)
    mean = float(d.mean())
    sd = float(d.std(ddof=1))
    se = sd / np.sqrt(n)
    try:
        w, p = stats.wilcoxon(d, zero_method="wilcox", alternative="two-sided")
        w, p = float(w), float(p)
    except ValueError:                       # all differences identically zero
        w, p = float("nan"), 1.0
    return {
        "n_pairs": n,
        "mean_diff": mean,
        "ci95": [mean - 1.96 * se, mean + 1.96 * se],
        "wilcoxon_W": w,
        "p_value": p,
        "cohens_dz": (mean / sd) if sd > 0 else float("inf"),
        "significant_at_05": bool(p < 0.05),
    }


if __name__ == "__main__":
    print("loading EIA-930 ...")
    store = load()
    prof = {}
    for b in BAS:
        a, m, be, dm = hourly_profile(store, b)
        m2, b2, _, _ = conform(a, m, be)
        prof[b] = (a, m2, b2, dm)

    # per-seed, per-region ratio for every method: exactly E3's inner loop
    per = {name: [] for name, _ in METHODS}
    for b in BAS:
        a, m, be, dm = prof[b]
        for s in range(SEEDS):
            inst = build(a, m, be, dm, s)
            Cs = B.planner_value(inst)
            for name, fn in METHODS:
                try:
                    x = fn(inst, s)
                except Exception:
                    per[name].append(np.nan)
                    continue
                if x is None or any(not Xi.check(x[i], tol=1e-6)
                                    for i, Xi in enumerate(inst.X)):
                    per[name].append(np.nan)
                    continue
                per[name].append(float(inst.social(x) / Cs))
        print(f"  {NICE[b]} done")

    ref = np.asarray(per[REF], float)
    out = {"provenance": {"seeds": SEEDS, "regions": list(BAS),
                          "reference": REF,
                          "what": "paired Wilcoxon of each method against the "
                                  "equilibrium, pooled and per region"},
           "tests": {}, "by_region": {}, "per_seed": {}}

    # The regions differ in kind, so each is also tested on its own.  The
    # ratios are stored region by region, SEEDS at a time.
    for k, b in enumerate(BAS):
        sl = slice(k * SEEDS, (k + 1) * SEEDS)
        rb = np.asarray(per[REF], float)[sl]
        out["by_region"][b] = {}
        for name, _ in METHODS:
            if name == REF:
                continue
            v = np.asarray(per[name], float)[sl]
            ok = np.isfinite(v) & np.isfinite(rb)
            if ok.sum() < 5:
                continue
            out["by_region"][b][name] = paired(v[ok] - rb[ok])
    out["per_seed"] = {n: [None if not np.isfinite(x) else float(x)
                           for x in per[n]] for n, _ in METHODS}
    print(f"\npaired against '{REF}' ({len(ref)} pairs = "
          f"{SEEDS} seeds x {len(BAS)} regions)\n")
    print(f"{'method':28s} {'mean diff':>11s} {'p':>10s} {'d_z':>8s}  verdict")
    for name, _ in METHODS:
        v = np.asarray(per[name], float)
        ok = np.isfinite(v) & np.isfinite(ref)
        if name == REF or ok.sum() < 5:
            continue
        r = paired(v[ok] - ref[ok])
        out["tests"][name] = r
        verdict = ("worse than equilibrium" if r["mean_diff"] > 0
                   else "better than equilibrium")
        if not r["significant_at_05"]:
            verdict = "no significant difference"
        print(f"{name:28s} {r['mean_diff']:+11.5f} {r['p_value']:10.2e} "
              f"{r['cohens_dz']:8.2f}  {verdict}")

    print("\nper region (20 pairs each)")
    for b in BAS:
        row = out["by_region"].get(b, {})
        ca = row.get("Carbon-agnostic")
        sh = row.get("SHADE (ours)")
        if ca and sh:
            print(f"  {NICE[b]:6s} carbon-agnostic p={ca['p_value']:.3f} "
                  f"(d_z {ca['cohens_dz']:+.2f})   "
                  f"SHADE p={sh['p_value']:.2e} (d_z {sh['cohens_dz']:+.2f})")

    json.dump(out, open(OUT, "w"), indent=2)
    print(f"\nwrote {OUT}")
