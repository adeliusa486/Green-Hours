"""N10: agents that learn from day to day (Section 6).

smooth   The calibrated games of the main table, 32 agents, 730 days, starting from an
         even spread.  Three settlements (average factor, fixed marginal factor, SHADE)
         and three learning rules (gh.Learning).  Reported: excess emissions of the day's
         plans, days until 90% of the gap is closed, both sides of the theorem, and the
         distance of the day's load to the equilibrium load.
switch   The agents start at the equilibrium of the average factor, and from day 1 on
         they are settled by SHADE.
days     CAISO with recorded curtailment.  Every round is one real day of July to
         December 2024 in random order.  After the day the agents are charged the
         marginal factor that the day turned out to have.  Nobody knows the surplus or
         the slope.  The factor can carry fresh noise every day, or one error that never
         changes.  Four passes over the 183 days make 732 rounds.  Plans are scored on
         the mean over all days, like every other rule in that experiment.

Run:  python experiments/N10LearningAgents.py [WORKERS]    -> results/N10.json
"""
import json
import os
import sys
import time
from multiprocessing import Pool

import numpy as np

from rev_common import BAS, RES, TODAY, prof, regions, save
import R11_measured_cliff as R11
import R13_static_limit as R13
from E9_threshold import build
from gh import Curves as curves, Fast as fast
from gh.Learning import Learner, Regret, own_gradient
from gh.measured_cliff import MixtureCliff

SHARES = (TODAY, 0.02, 0.05)
DAYS = 730
SEEDS = 20
MARKS = (1, 7, 14, 30, 90, 365, 730)
PLOT = sorted({int(round(v)) for v in np.geomspace(1, DAYS, 70)} | set(MARKS))
CHARGES = ("average", "fixed", "shade")
RULES = ("gradient", "leader", "perturbed")
CYCLES = 4
CLIFF_SEEDS = 6
CLIFF_MARKS = (30, 61, 91, 183, 366, 732)
ERRORS = (("exact", 0.0), ("daily", 0.05), ("daily", 0.20), ("constant", 0.05),
          ("constant", 0.20))
_S = {}


def settled(closed, level=0.9):
    """First day from which on the closed share of the gap stays above the level."""
    below = np.flatnonzero(np.asarray(closed) < level)
    k = 0 if below.size == 0 else int(below[-1]) + 1
    return k + 1 if k < len(closed) else None


def smooth(job):
    ba, share, seed = job
    if "reg" not in _S:
        _S["reg"] = regions()
    a, m, b, dm = prof(_S["reg"], ba)
    g = fast.Game(build(a, m, b, dm, share, seed))
    _, best, cert = fast.optimum(g, tol=1e-10)
    xe = fast.equilibrium(g)
    ye, nash = xe.sum(0), g.cost(xe)
    static = g.cost(fast.fixed_signal(g, g.m))
    out = dict(job=job, nash=nash / best - 1, fixed=static / best - 1,
               even=g.cost(g.start()) / best - 1, certificate=cert, runs={})
    todo = [(c, r, None) for c in CHARGES for r in RULES] + [("shade", "gradient", xe)]
    for charge, rule, x0 in todo:
        L = Learner(g, rule, np.random.default_rng(1000 + seed), x0)
        reg = Regret(g)
        cost, dist, far, side = np.empty(DAYS), np.empty(DAYS), np.empty(DAYS), {}
        for d in range(DAYS):
            x = L.x
            grad = own_gradient(g, x, charge)
            reg.add(x, grad)
            y = x.sum(0)
            cost[d] = g.cost(x)
            dist[d] = np.sum(g.b * (y - ye) ** 2)
            far[d] = 0.5 * np.abs(y - ye).sum() / g.E.sum()
            L.update(grad)
            if d + 1 in MARKS:
                R = reg.ordinary() if charge == "average" else reg.gradient()
                left = dist[:d + 1].mean() if charge == "average" \
                    else cost[:d + 1].mean() - best
                side[d + 1] = (left / best, R / (d + 1) / best,
                               L.regret_bound() / (d + 1) / best)
        closed = (nash - cost) / (nash - best)
        name = f"{charge}|{rule}" + ("" if x0 is None else "|switch")
        out["runs"][name] = dict(
            excess=[float(cost[d - 1] / best - 1) for d in PLOT],
            mean_excess=[float(cost[:d].mean() / best - 1) for d in PLOT],
            far=[float(far[d - 1]) for d in MARKS],
            days90=settled(closed), sides=[side[d] for d in MARKS])
    return out


def cliff(job):
    share, seed, (kind, size), rule = job
    if "cl" not in _S:
        p, cl, m_hi = R13.setup("system")
        lone = [MixtureCliff(cl.H[d:d + 1], cl.m_hi, cl.b_hi, b_lo=cl.b_lo, ramp=cl.ramp)
                for d in range(cl.D)]
        _S.update(p=p, cl=cl, lone=[curves.Curve.of_curtailment(c) for c in lone],
                  mean=curves.Curve.of_curtailment(cl))
    a, m, b, dm = _S["p"]
    cv, lone = _S["mean"], _S["lone"]
    g = fast.Game(build(a, m, b, dm, share, seed))
    x, info = curves.shade(cv, g, tol=1e-6, K=6000, vertex=True)
    best = cv.cost(x.sum(0))
    nash = cv.cost(fast.equilibrium(g).sum(0))
    cl_ = lambda y: (nash - cv.cost(y)) / (nash - best)
    rng = np.random.default_rng(7000 + seed)
    order = np.concatenate([rng.permutation(len(lone)) for _ in range(CYCLES)])
    keep = rng.standard_normal(24)
    L = Learner(g, rule, rng)
    closed, paid, total, side = [], [], np.zeros(24), {}
    reg = Regret(g)
    for k, d in enumerate(order, 1):
        x = L.x
        y = x.sum(0)
        total += y
        closed.append(cl_(y))
        paid.append(lone[d].cost(y))
        v = lone[d].marginal(y)
        if kind == "daily":
            v = v * (1 + size * rng.standard_normal(24))
        elif kind == "constant":
            v = v * (1 + size * keep)
        grad = np.broadcast_to(v, x.shape) + g.pen
        reg.add(x, grad)
        L.update(grad)
        if k in CLIFF_MARKS:
            side[k] = dict(closed=float(np.mean(closed[-30:])), plan=float(cl_(total / k)),
                           excess=float((nash - np.mean(closed[-30:]) * (nash - best))
                                        / best - 1),
                           paid=float(np.mean(paid)), regret=reg.gradient() / k)
    whole = side[len(order)]
    if kind == "exact":                              # part (iii) over full passes
        assert whole["paid"] - best <= whole["regret"] + 1e-6 * best
    return dict(job=job, nash=nash / best - 1, best=best, certificate=info["certificate"],
                marks={str(k): v for k, v in side.items()},
                days90=settled(closed, 0.8),
                static=float(cl_(fast.fixed_signal(g, m).sum(0))),
                smooth=float(cl_(fast.shade(g, tol=1e-6)[0].sum(0))))


def work(job):
    return smooth(job[1:]) if job[0] == "smooth" else cliff(job[1:])


def main():
    w = int(sys.argv[1]) if len(sys.argv) > 1 else max(1, (os.cpu_count() or 2) - 4)
    t0 = time.time()
    jobs = [("days", s, k, e, "gradient") for s in R11.SHARES for e in ERRORS
            for k in range(CLIFF_SEEDS)]
    jobs += [("days", s, k, ERRORS[0], r) for s in R11.SHARES for r in RULES[1:]
             for k in range(CLIFF_SEEDS)]
    jobs += [("smooth", ba, s, k) for s in SHARES for ba in BAS for k in range(SEEDS)]
    with Pool(w) as p:
        res = p.map(work, jobs, chunksize=1)
    A = [r for j, r in zip(jobs, res) if j[0] == "smooth"]
    B = [r for j, r in zip(jobs, res) if j[0] == "days"]
    out = dict(config=dict(days=DAYS, seeds=SEEDS, marks=MARKS, plot=PLOT, n=32,
                           cliff_seeds=CLIFF_SEEDS, cliff_marks=CLIFF_MARKS,
                           cliff_days=183), smooth={}, days={})
    ms = lambda v: dict(mean=float(np.mean(v)), lo=float(np.min(v)), hi=float(np.max(v)))
    at = [PLOT.index(d) for d in MARKS]
    for ba in BAS:
        for s in SHARES:
            R = [r for r in A if r["job"][:2] == (ba, s)]
            e = {k: ms([r[k] for r in R]) for k in ("nash", "fixed", "even")}
            e["certificate"] = max(r["certificate"] for r in R)
            e["runs"] = {}
            for name in R[0]["runs"]:
                q = [r["runs"][name] for r in R]
                X = np.array([v["excess"] for v in q])
                S = np.array([v["sides"] for v in q])
                if not name.startswith("fixed"):                    # the theorem
                    assert np.all(S[:, :, 0] <= S[:, :, 1] + 1e-9)
                if name.split("|")[1] == "gradient":
                    assert np.all(S[:, :, 1] <= S[:, :, 2] + 1e-9)  # the rule's own bound
                gap = np.array([r["nash"] for r in R])[:, None]
                d9 = [v["days90"] for v in q]
                e["runs"][name] = dict(
                    curve=X.mean(0).tolist(), lo=X.min(0).tolist(), hi=X.max(0).tolist(),
                    excess=X[:, at].mean(0).tolist(),
                    closed=(1 - X[:, at].sum(0) / gap.sum()).tolist(),
                    mean_excess=np.mean([v["mean_excess"] for v in q], 0)[at].tolist(),
                    far=np.mean([v["far"] for v in q], 0).tolist(),
                    days90=dict(median=None if None in d9 else float(np.median(d9)),
                                max=None if None in d9 else int(max(d9)),
                                never=sum(v is None for v in d9)),
                    left=S[:, :, 0].mean(0).tolist(), regret=S[:, :, 1].mean(0).tolist(),
                    bound=S[:, :, 2].mean(0).tolist())
            out["smooth"][f"{ba}|{s}"] = e
            pc = lambda v: " ".join(f"{100 * u:.3f}" for u in v)
            print(ba, s, "Nash %.3f fixed %.3f even %.3f" % tuple(
                100 * e[k]["mean"] for k in ("nash", "fixed", "even")))
            for name, v in e["runs"].items():
                print(f"   {name:26s} {pc(v['excess'])} | 90%: {v['days90']} | far "
                      f"{pc(v['far'][-1:])} | sides {pc(v['left'][-1:])} "
                      f"{pc(v['regret'][-1:])} {pc(v['bound'][-1:])}")
    old = json.load(open(os.path.join(RES, "R13b_exact_static.json")))["shares"]
    for s in R11.SHARES:
        ref = [q for q in old if abs(q["share"] - s) < 1e-12][0]["rows"]
        e = dict(best_fixed=ms([r["best_closes"] / 100 for r in ref]), runs={})
        for j in dict.fromkeys(r["job"][2:] for r in B if r["job"][0] == s):
            R = [r for r in B if r["job"][0] == s and r["job"][2:] == j]
            for r in R:                              # same games as in R13b
                q = [v for v in ref if v["seed"] == r["job"][1]][0]
                assert abs(q["C_star"] / r["best"] - 1) < 2e-5
            e.update({k: ms([r[k] for r in R]) for k in ("nash", "static", "smooth")})
            e["certificate"] = max(r["certificate"] for r in R)
            (kind, size), rule = j
            e["runs"][f"{rule}|{kind}|{size}"] = {
                q: {k: ms([r["marks"][k][q] for r in R]) for k in R[0]["marks"]}
                for q in ("closed", "plan", "excess")}
            print(s, j, {k: round(100 * v["mean"], 1) for k, v in
                         e["runs"][f"{rule}|{kind}|{size}"]["closed"].items()},
                  "average plan", {k: round(100 * v["mean"], 1) for k, v in
                                   e["runs"][f"{rule}|{kind}|{size}"]["plan"].items()})
        out["days"][str(s)] = e
        print(s, {k: round(100 * e[k]["mean"], 1) for k in
                  ("nash", "static", "smooth", "best_fixed")}, e["certificate"])
    save("N10.json", out)
    print(f"{time.time() - t0:.0f} s")


if __name__ == "__main__":
    main()
