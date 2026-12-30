"""E10: when does SHADE with a damped broadcast converge?

A fixed point of SHADE minimizes the social cost (Theorem 5.1), but that alone
does not say that the rounds reach it.  This script studies the variant that
damps the published total, yhat <- (1 - gamma) yhat + gamma y.

1.  Local analysis
------------------
Fix the active set and let every operator respond in the interior of its
feasible set.  The adder is carried over from the last round, so operator i solves

    min_{x_i in X_i} sum_t [ (m_t + 2 b_t (yhat_t - x_it^{k-1})) x_it
                             + b_t x_it^2 ],

with the first-order condition

    x_it^{k} = x_it^{k-1} - yhat_t + (nu_i - m_t)/(2 b_t) .           (E10-1)

Summing over i and adding the damping step gives, per slot,

    [ y    ]  <--  [ 1      -n           ] [ y    ]  + const,
    [ yhat ]       [ gamma  1-gamma(1+n) ] [ yhat ]

with trace 2 - gamma(1+n) and determinant 1 - gamma.  Both roots lie inside the
unit disc exactly when

    0 < gamma < 4/(n+2) ,                                             (E10-2)

which gamma = 1.8/n satisfies for every n >= 2.  Complex roots have modulus
sqrt(1-gamma).

2.  What the runs measure
-------------------------
  A   gamma swept past both 2/n and 4/(n+2), n = 2 to 64 (63 runs): status,
      rounds, the observed contraction rate against |1 - gamma| and against the
      rate that (E10-2)'s matrix predicts, and the share of (operator, slot)
      pairs strictly between their bounds at the fixed point.  Pairs at a bound
      do not react to a small change of yhat, so the interior analysis need not
      describe the iteration.
  B   rounds against gamma for n = 8 and 32 (16 runs).
  C   69 instances built to break the method at gamma = 1.8/n: n from 1 to 128,
      slopes over thirteen orders of magnitude, capacity at the feasibility
      edge, one-hour deadlines, identical and very unequal operators.
  C2  twelve random feasible starts on one instance.

Status of a run
    DIVERGED      the iterate leaves every bounded set, or the cost is not finite
    SLOW          still moving at the round cap, bounded, and not yet within
                  1e-6 of the planner
    CAP_NEAR_OPT  at the round cap with the cost within 1e-6 of the planner:
                  the value has converged, the broadcast has not stopped
    CONVERGED     the stopping rule fired (the social cost and the published
                  total are both still) and the profile is feasible and within
                  1e-6 of the planner

Run:  python experiments/E10_convergence.py                 everything, serial
      python experiments/E10_convergence.py list            the 149 jobs
      python experiments/E10_convergence.py part JOB...     one job (A n gamma#,
                                                            B n gamma#, C case# seed
                                                            or C2)
      python experiments/E10_convergence.py merge           parts -> results/E10.json
The jobs are independent, so they can run side by side.
"""
import json
import math
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.join(HERE, "..", "src"))

from gh.core import Feasible, Instance, solve_sep_qp, max_gain
import gh.baselines as B
from rev_common import planner_certified

RES = os.path.join(HERE, "..", "results")
OUT = os.path.join(RES, "E10.json")
PARTS = os.path.join(RES, "E10_parts")
T = 24
K_CAP = 4000
K_CAP_C = 6000

A_NS = (2, 4, 8, 16, 32, 64)
B_NS = (8, 32)
SEEDS_C = (0, 1, 2)
CASES = [(f"n = {n}", dict(n=n)) for n in (1, 2, 3, 4, 8, 16, 32, 64, 128)]
CASES += [(f"beta scale {bs:g}", dict(beta_scale=bs))
          for bs in (1e-9, 1e-6, 1e-3, 1.0, 1e2, 1e4)]
CASES += [
    ("identical agents", dict(het=1e-6)),
    ("extreme heterogeneity (sd 2.5)", dict(het=2.5)),
    ("capacity tight (cap 0.05)", dict(cap=0.05)),
    ("capacity at the feasibility edge", dict(cap=1.0 / T + 1e-6)),
    ("capacity loose (cap 1.0)", dict(cap=1.0)),
    ("deadlines tight (1-2 h)", dict(slack=(1.0, 2.0))),
    ("deadlines very loose (23-24 h)", dict(slack=(23.0, 24.0))),
    ("flat beta", dict(flat_beta=True)),
]


def shade_trace(inst, gamma, K=K_CAP, x0=None, ftol=1e-13, ytol=1e-11,
                patience=5):
    """One SHADE run, keeping the trajectory and never truncating a divergence."""
    n = inst.n
    x = inst.feasible_start() if x0 is None else np.asarray(x0, float).copy()
    yhat = x.sum(0).copy()
    prev = yhat.copy()
    prevC = inst.social(x)
    scale = max(1.0, float(np.sum([Xi.E for Xi in inst.X])))
    hist = [float(np.max(np.abs(yhat))) / scale]
    flat = 0
    rounds = K
    diverged = False
    for k in range(1, K + 1):
        for i in range(n):
            ymi = yhat - x[i]
            q = inst.m + 2.0 * inst.b * ymi + inst.lam[i] * inst.psi[i]
            x[i] = solve_sep_qp(q, inst.b, inst.X[i])
        y = x.sum(0)
        yhat = np.maximum(prev + gamma * (y - prev), 0.0)
        dy = float(np.max(np.abs(yhat - prev))) / scale
        prev = yhat
        cur = inst.social(x)
        hist.append(float(np.max(np.abs(yhat))) / scale)
        if not np.isfinite(cur) or hist[-1] > 1e6:
            diverged, rounds = True, k
            break
        dC = abs(prevC - cur) / max(1.0, abs(prevC))
        prevC = cur
        if dC <= ftol and dy <= ytol:
            flat += 1
            if flat >= patience:
                rounds = k
                break
        else:
            flat = 0
    return dict(x=x, rounds=rounds, diverged=diverged, hist=hist,
                hit_cap=(rounds >= K and not diverged))


def classify(inst, res, Cs):
    """DIVERGED / SLOW / CONVERGED, plus the numbers behind the label."""
    if res["diverged"]:
        return "DIVERGED", None, False
    feas = all(inst.X[i].check(res["x"][i], tol=1e-6) for i in range(inst.n))
    ratio = inst.social(res["x"]) / Cs
    if not feas:
        return "INFEASIBLE", ratio, False
    if ratio <= 1.0 + 1e-6:
        return ("CAP_NEAR_OPT" if res["hit_cap"] else "CONVERGED"), ratio, True
    return ("SLOW" if res["hit_cap"] else "STALLED"), ratio, False


def rand_instance(rng, n=8, T=T, beta_scale=1.0, het=0.6, cap=0.35,
                  slack=(2.0, 24.0), Etot=1.0, flat_beta=False):
    a = 100.0 + 200.0 * rng.random(T)
    m = a * (1.3 + 1.2 * rng.random(T))
    b = (np.full(T, 1.0) if flat_beta else (0.2 + rng.random(T))) * beta_scale
    w = rng.lognormal(0.0, het, n)
    w /= w.sum()
    E = w * Etot
    X, psi = [], np.zeros((n, T))
    for i in range(n):
        u = np.full(T, cap * E[i])
        sl = rng.uniform(*slack)
        done = np.clip(np.arange(T) / sl, 0, 1)
        R = np.maximum.accumulate(np.minimum(0.85 * E[i] * done ** 1.7,
                                             np.cumsum(u) * 0.9))
        X.append(Feasible(E=E[i], u=u, R=R))
    return Instance(a=a, m=m, b=b, X=X, psi=psi, lam=np.zeros(n),
                    arrival=np.tile(E[:, None] / T, (1, T)))


def gamma_star(n):
    return 4.0 / (n + 2.0)


def rate_pred_interior(gamma, n):
    tr, det = 2.0 - gamma * (1.0 + n), 1.0 - gamma
    disc = tr * tr - 4.0 * det
    if disc < 0:
        return math.sqrt(max(det, 0.0))
    r = math.sqrt(disc)
    return max(abs((tr + r) / 2.0), abs((tr - r) / 2.0))


def observed_rate(hist, tail=40):
    h = np.asarray(hist, float)
    d = np.abs(np.diff(h))[-tail:]
    d = d[d > 1e-15]
    if len(d) < 6:
        return None
    k = np.arange(len(d))
    c, *_ = np.linalg.lstsq(np.column_stack([k, np.ones(len(k))]),
                            np.log(d), rcond=None)
    return float(np.exp(c[0]))


def interior_fraction(inst, x):
    f = 0
    for i, Xi in enumerate(inst.X):
        f += int(np.sum((x[i] > 1e-9) & (x[i] < Xi.u - 1e-9)))
    return f / x.size


def planner(inst):
    """(C*, method, certificate).  The cyclic planner up to 32 operators, the
    certified line-search iteration above, where the cyclic one takes hours."""
    if inst.n <= 32:
        return B.planner_value(inst), "planner_bcd", None
    _, Cs, cert, method = planner_certified(inst, tol=1e-9)
    return Cs, method, cert


def gammas_a(n):
    g = (0.05, 2.0 / n, gamma_star(n), 0.5, 0.9, 1.0, 1.3, 1.7, 1.95, 2.05, 2.5)
    return list(dict.fromkeys(float(v) for v in g))     # some coincide for n <= 4


def gammas_b(n):
    return [float(g) for g in (0.1 / n, 0.5 / n, 1.0 / n, 1.8 / n,
                               0.25, 0.5, 0.9, 1.0)]


def run_a(n, k):
    g = gammas_a(n)[k]
    inst = rand_instance(np.random.default_rng(100 + n), n=n)
    Cs, method, cert = planner(inst)
    base = shade_trace(inst, min(1.8 / n, 0.9))
    r = shade_trace(inst, g)
    st, ratio, _ = classify(inst, r, Cs)
    return dict(n=n, gamma=g, status=st, rounds=r["rounds"], ratio=ratio,
                rate_obs=observed_rate(r["hist"]),
                rate_one_minus_gamma=abs(1.0 - g),
                rate_interior_pred=rate_pred_interior(g, n),
                interior_fraction=interior_fraction(inst, base["x"]),
                planner=method, planner_certificate=cert)


def run_b(n, k):
    g = gammas_b(n)[k]
    inst = rand_instance(np.random.default_rng(7), n=n)
    Cs, method, cert = planner(inst)
    r = shade_trace(inst, g)
    st, ratio, _ = classify(inst, r, Cs)
    return dict(n=n, gamma=g, status=st, rounds=r["rounds"], ratio=ratio,
                rate_obs=observed_rate(r["hist"]), planner=method,
                planner_certificate=cert)


def run_c(case, seed):
    lab, kw = CASES[case]
    gamma = 1.8 / kw.get("n", 8)
    inst = rand_instance(np.random.default_rng(1000 + seed), **kw)
    Cs, method, cert = planner(inst)
    r = shade_trace(inst, gamma, K=K_CAP_C)
    st, ratio, ok = classify(inst, r, Cs)
    mg = max_gain(inst, r["x"],
                  lambda i, sv: inst.m + 2.0 * inst.b * sv
                  + inst.lam[i] * inst.psi[i])
    return dict(case=lab, n=inst.n, gamma=gamma, seed=seed, status=st,
                rounds=r["rounds"], ratio=ratio,
                max_gain_rel=float(mg / max(abs(Cs), 1e-300)), ok=bool(ok),
                planner=method, planner_certificate=cert)


def run_starts(starts=12):
    """Does the limit depend on where the iteration starts?"""
    inst = rand_instance(np.random.default_rng(42), n=8)
    Cs = B.planner_value(inst)
    ys, ratios = [], []
    for s in range(starts):
        rg = np.random.default_rng(500 + s)
        x0 = np.array([solve_sep_qp(rg.random(T), np.ones(T), Xi)
                       for Xi in inst.X])
        r = shade_trace(inst, 1.8 / inst.n, x0=x0, K=K_CAP_C)
        ys.append(r["x"].sum(0))
        ratios.append(inst.social(r["x"]) / Cs)
    Y = np.array(ys)
    spread = float(np.max(np.abs(Y - Y.mean(axis=0)))
                   / max(1e-300, float(np.max(np.abs(Y)))))
    return dict(n_starts=len(ys), aggregate_spread_rel=spread,
                ratio_min=float(np.min(ratios)),
                ratio_max=float(np.max(ratios)))


def jobs():
    out = [("A", n, k) for n in A_NS for k in range(len(gammas_a(n)))]
    out += [("B", n, k) for n in B_NS for k in range(len(gammas_b(n)))]
    out += [("C", c, s) for c in range(len(CASES)) for s in SEEDS_C]
    return out + [("C2",)]


def run_job(job):
    kind, args = job[0], [int(a) for a in job[1:]]
    rec = {"A": run_a, "B": run_b, "C": run_c, "C2": run_starts}[kind](*args)
    print(" ".join(str(a) for a in job) + ": " + ", ".join(
        f"{k} {rec[k]}" for k in ("status", "rounds", "ratio",
                                  "aggregate_spread_rel") if k in rec),
          flush=True)
    return rec


def part_file(job):
    return os.path.join(PARTS, "_".join(str(a) for a in job) + ".json")


def write(records):
    """records: {job: record} for every job."""
    sec = {k: [records[j] for j in jobs() if j[0] == k] for k in "ABC"}
    top = {}
    for r in sec["A"]:
        if r["status"] != "DIVERGED":
            top[str(r["n"])] = max(top.get(str(r["n"]), 0.0), r["gamma"])
    bad = ("DIVERGED", "INFEASIBLE")
    by_case = [[r for r in sec["C"] if r["case"] == lab] for lab, _ in CASES]
    out = dict(
        provenance="SIM.  Controlled instances; no grid data.",
        caps=dict(A=K_CAP, B=K_CAP, C=K_CAP_C), **sec, C_init=records[("C2",)],
        max_gamma_without_divergence=top,
        summary=dict(
            n_adversarial_cases=len(CASES),
            n_divergences=sum(any(r["status"] in bad for r in c)
                              for c in by_case),
            n_not_converged=sum(any(not r["ok"] for r in c) for c in by_case),
            interior_fraction_median=float(np.median(
                [r["interior_fraction"] for r in sec["A"]]))))
    with open(OUT, "w") as f:
        json.dump(out, f, indent=2, default=float)
    print(f"wrote {os.path.relpath(OUT)}")


def main():
    cmd = sys.argv[1] if len(sys.argv) > 1 else "all"
    if cmd == "all":
        write({j: run_job(j) for j in jobs()})
    elif cmd == "list":
        print("\n".join(" ".join(str(a) for a in j) for j in jobs()))
    elif cmd == "part":
        job = tuple([sys.argv[2]] + [int(a) for a in sys.argv[3:]])
        rec = run_job(job)
        os.makedirs(PARTS, exist_ok=True)
        with open(part_file(job), "w") as f:
            json.dump(rec, f, indent=1, default=float)
    elif cmd == "merge":
        missing = [j for j in jobs() if not os.path.exists(part_file(j))]
        if missing:
            raise SystemExit(f"{len(missing)} parts missing: {missing[:5]} ...")
        write({j: json.load(open(part_file(j))) for j in jobs()})
    else:
        raise SystemExit(__doc__)


if __name__ == "__main__":
    main()
