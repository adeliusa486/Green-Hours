"""Shared helpers for the R-series experiments added for the IJCAI-27 revision.

Provenance: written with AI assistance for the IJCAI-27 revision.

Everything here is glue: it loads the profiles R0_profiles.py wrote, builds
instances with E9's generator (identical to E3's at the default arguments),
and wraps the existing solvers.  No model logic lives here.
"""
import json
import math
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.join(HERE, "..", "src"))

from gh.core import Instance, solve_sep_lp                  # noqa: E402

RES = os.path.join(HERE, "..", "results")
BAS = ["CISO", "ERCO", "PJM"]
NICE = {"CISO": "CAISO", "ERCO": "ERCOT", "PJM": "PJM"}
TODAY = 0.0038
T = 24
PRIMARY = "consumption|netload|ols|full"
# the six specifications E9 propagates through the thresholds
E9_SPECS = ["consumption|netload|ols|full",
            "production|netload|ols|full",
            "consumption_gas|netload|ols|full",
            "consumption|decomposed|ols|full",
            "consumption|netload|binlocal|full",
            "consumption|netload|ols|summer"]


def regions():
    p = os.path.join(RES, "R0_profiles.json")
    if not os.path.exists(p):
        raise SystemExit("results/R0_profiles.json missing: "
                         "run experiments/R0_profiles.py first")
    return json.load(open(p))["regions"]


def prof(reg, ba, key="primary_E1"):
    """(a, m, b, daily_MWh) for one region and specification, conformed."""
    r = reg[ba][key]
    return (np.array(r["a"]), np.array(r["m"]), np.array(r["b"]),
            float(r["daily_MWh"]))


def hourly_demand(reg, ba, key="primary_E1"):
    return np.array(reg[ba][key]["D"])


def spec_keys(reg, ba):
    return [k for k in reg[ba] if k != "primary_E1"]


def signal_static(inst: Instance, signal):
    """Every operator minimises sum_t signal_t x_t over its own feasible set,
    with the same deterministic tie-break and deferral term as
    baselines.mef_static.  `signal` may differ from inst.m: that is how a
    mis-estimated published marginal factor is injected."""
    x = np.zeros((inst.n, inst.T))
    tie = 1e-9 * np.arange(inst.T)
    for i in range(inst.n):
        x[i] = solve_sep_lp(np.asarray(signal, float) + tie
                            + inst.lam[i] * inst.psi[i], inst.X[i])
    return x


def planner_certified(inst: Instance, tol=1e-7):
    """(x, C*, certificate / C*, method) for one instance.

    Runs the commitment-damped line-search iteration of gh.shade_jacobi and
    certifies the result by its Frank-Wolfe gap, which bounds C(x) - C* from
    above without knowing C*.  The gap is a first-order bound, so it sits
    around 1e-10 to 1e-9 of the cost even when the cost itself is optimal to
    1e-13; tol = 1e-7 is far below the four decimals any table prints.  If the
    certificate fails, falls back to the cyclic planner of gh.baselines, which
    is exact but can take many minutes per instance."""
    from gh.shade_jacobi import shade_jacobi, fw_gap
    import gh.baselines as B
    r = shade_jacobi(inst, step="line", K=5000, check_descent=False)
    x = r["x"]
    C = inst.social(x)
    cert = fw_gap(inst, x) / max(abs(C), 1e-300)
    if cert <= tol:
        return x, C, cert, "line_search_certified"
    xb = B._planner_fast(inst)
    Cb = inst.social(xb)
    return xb, Cb, fw_gap(inst, xb) / max(abs(Cb), 1e-300), "planner_bcd"


def mean_ci(v):
    """Mean and a t-based 95% half-width."""
    v = np.asarray([u for u in v if u is not None and np.isfinite(u)], float)
    if v.size == 0:
        return None, None
    if v.size == 1:
        return float(v[0]), float("nan")
    from scipy import stats
    h = stats.t.ppf(0.975, v.size - 1) * v.std(ddof=1) / math.sqrt(v.size)
    return float(v.mean()), float(h)


def sign_test(diffs):
    """Two-sided exact sign test on paired differences (zeros dropped)."""
    d = [x for x in diffs if x is not None and np.isfinite(x) and x != 0.0]
    if not d:
        return dict(n=0, pos=0, neg=0, p=1.0)
    from scipy.stats import binomtest
    pos = sum(1 for x in d if x > 0)
    return dict(n=len(d), pos=pos, neg=len(d) - pos,
                p=float(binomtest(pos, len(d), 0.5).pvalue))


def save(name, obj):
    os.makedirs(RES, exist_ok=True)
    p = os.path.join(RES, name)
    json.dump(obj, open(p, "w"), indent=1, default=float)
    print(f"wrote {os.path.relpath(p)}", flush=True)
