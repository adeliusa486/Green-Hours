"""R13 -- what any load-independent signal can do under measured curtailment.

Provenance: written with AI assistance for the IJCAI-27 revision (plan item
T3).  The argument is in docs/R13_static_limit.md.  Check it before it goes
into the paper, and label it as AI-assisted there.

Each operator's feasible set (energy, envelope, deadline staircase) is the
base polytope of a polymatroid: the staircase bounds suffix sums, and suffix
sets plus singletons form a laminar family.  An LP over such a set is solved
by the greedy rule, so under a load-independent signal s each operator's
schedule depends only on the ORDER of s across hours, and every operator
ranks the hours the same way.  The aggregate is then the greedy vertex of the
Minkowski sum of the operators' sets for that order: static signals can only
reach vertices of the aggregate feasible set.  At most T! outcomes exist, and
the best of them bounds what any static signal achieves.

This script measures that bound on R11's instances (CAISO, System
curtailment, July-December 2024):
  * support: the planner's schedule is a best response to the oracle signal
    G(y*), i.e. sum_i [<G, x*_i> - min_{X_i} <G, x>] is at most the planner's
    certificate.  The oracle signal does not fail for lack of information;
  * tie-breaking: the oracle signal with the common tie-break (R11's rule),
    the reverse one, and independent random tie-breaks per operator;
  * search: hill climbing over hour orders (insertion moves, which include
    adjacent swaps; first improvement) from five starts (smooth MEF, G(0),
    G(y*), m_hi, and the order of y* itself), plus random restarts.  The
    best order found is a lower bound on the best static closure (a static
    signal that reaches it exists); the maximum over all 24! orders is not
    computed.

Run:  python experiments/R13_static_limit.py [share_index ...]
"""
import os
import sys
import time

import numpy as np

import R11_measured_cliff as R11
from rev_common import regions, prof, planner_certified, save, mean_ci
import E9_threshold as E9
from gh.core import solve_sep_lp
from gh.measured_cliff import MixtureCliff, planner
from gh.shade_jacobi import potential_jacobi

T = 24
SEEDS = 6
RESTARTS = 40
BUDGET = 60_000                 # order evaluations per start
RNG_SEED = 13_000


def setup(var="system"):
    meta, cur = R11.curtailment()
    cal = R11.calibrate_uncurtailed(cur)
    days = [d for d in cal["days"] if "2024-07-01" <= d <= "2024-12-31"]
    a, m, b, dm = prof(regions(), R11.BA)
    m_nc, b_nc = np.array(cal["mef_nc"]), np.array(cal["beta_nc"])
    for v in (m_nc, b_nc):
        bad = ~np.isfinite(v)
        if bad.any():
            v[bad] = np.interp(np.flatnonzero(bad), np.flatnonzero(~bad),
                               v[~bad], period=T)
    m_hi, b_hi = R11.conform(a, m_nc, b_nc)[:2]
    cl = MixtureCliff(R11.headroom(cur, days, var), m_hi, b_hi, ramp=R11.RAMP)
    return (a, m, b, dm), cl, m_hi


def outcome(inst, s, tie=None):
    """Aggregate of every operator's LP on signal s (tie: (n, T) or (T,))."""
    if tie is None:
        tie = 1e-9 * np.arange(T)            # R11's common tie-break
    tie = np.broadcast_to(tie, (inst.n, T))
    return np.sum([solve_sep_lp(np.asarray(s, float) + tie[i], X)
                   for i, X in enumerate(inst.X)], axis=0)


def greedy_outcome(inst, order):
    """Aggregate of the operators' greedy vertices for an hour order.

    Operator i's schedule for order pi is x_pi(k) = f_i(S_k) - f_i(S_{k-1}),
    S_k the first k hours of pi, with the rank function
        f_i(S) = E_i - max(0, E_i - u_i(S), max_t [R_it - u_i(S & {<= t})]),
    the most energy X_i can place in S.  `check_greedy` compares it with the
    LP solver on random orders before any search runs."""
    order = np.asarray(order)
    M = np.zeros((T + 1, T))
    for k in range(1, T + 1):
        M[k] = M[k - 1]
        M[k, order[k - 1]] = 1.0
    u, E, Rr = GREEDY_DATA[id(inst)]
    mu = M[None, :, :] * u[:, None, :]
    US = mu.sum(2)
    deficit = np.maximum.reduce([np.zeros_like(US), E[:, None] - US,
                                 (Rr[:, None, :] - np.cumsum(mu, axis=2)).max(2)])
    f = E[:, None] - deficit
    x = np.zeros((inst.n, T))
    x[:, order] = np.diff(f, axis=1)
    return x.sum(0)


GREEDY_DATA = {}


def prepare(inst):
    GREEDY_DATA[id(inst)] = (
        np.array([X.u for X in inst.X]), np.array([X.E for X in inst.X]),
        np.array([X.R if X.R is not None else np.zeros(T) for X in inst.X]))


def check_greedy(inst, rng, k=50):
    """Largest relative difference between greedy and LP aggregates."""
    worst = 0.0
    for _ in range(k):
        o = rng.permutation(T)
        y_lp = outcome(inst, order_signal(o))
        worst = max(worst, float(np.abs(greedy_outcome(inst, o) - y_lp).max()
                                 / max(np.abs(y_lp).max(), 1e-12)))
    return worst


def order_signal(order):
    """A signal whose order across hours is `order` (best hour first)."""
    s = np.empty(T)
    s[np.asarray(order)] = np.arange(T, dtype=float)
    return s


def climb(inst, cl, order, budget):
    """First-improvement hill climbing over orders; returns (cost, order)."""
    order = list(order)
    best = cl.cost(greedy_outcome(inst, order))
    evals, improved = 0, True
    while improved and evals < budget:
        improved = False
        for i in range(T):
            for j in range(T):
                if i == j:
                    continue
                cand = order.copy()
                h = cand.pop(i)
                cand.insert(j, h)                   # insertion move
                c = cl.cost(greedy_outcome(inst, cand))
                evals += 1
                if c < best - 1e-12 * abs(best):
                    best, order, improved = c, cand, True
                    break
            if improved or evals >= budget:
                break
    return best, order, evals


def run_seed(p, cl, m_hi, share, seed, rng):
    a, m, b, dm = p
    inst = E9.build(a, m, b, dm, share, seed)
    prepare(inst)
    greedy_err = check_greedy(inst, rng)
    if greedy_err > 1e-9:
        raise RuntimeError(f"greedy vertex differs from the LP by {greedy_err:.1e}")
    xp0 = planner_certified(inst)[0]
    r = planner(cl, inst.X, xp0, K=200, tol=1e-14, cert_tol=1e-10, patience=3)
    if r["cert"] > R11.CERT_TOL:
        raise RuntimeError(f"cliff planner certificate {r['cert']:.1e}")
    xs, Cs = r["x"], r["cost"]
    ys = xs.sum(0)
    Cne = cl.cost(potential_jacobi(inst)[0].sum(0))
    gap = Cne - Cs

    def closes(y):
        return (Cne - cl.cost(y)) / gap

    G = cl.marginal(ys)
    support = sum(float(G @ xs[i] - G @ solve_sep_lp(G, X))
                  for i, X in enumerate(inst.X)) / Cs
    out = dict(seed=seed, Cstar=Cs, gap_rel=gap / Cs, cert=r["cert"],
               support_gap_rel=support, greedy_vs_lp=greedy_err)
    out["oracle_common"] = closes(outcome(inst, G))
    out["oracle_reverse"] = closes(outcome(inst, G, tie=-1e-9 * np.arange(T)))
    scale = 1e-6 * float(np.mean(np.abs(G)))
    out["oracle_random"] = float(np.mean([
        closes(outcome(inst, G, tie=scale * rng.random((inst.n, T))))
        for _ in range(10)]))
    starts = dict(smooth_mef=np.argsort(m, kind="stable"),
                  g0=np.argsort(cl.marginal(np.zeros(T)), kind="stable"),
                  oracle=np.argsort(G + 1e-9 * np.arange(T), kind="stable"),
                  m_hi=np.argsort(m_hi, kind="stable"),
                  ystar=np.argsort(-ys, kind="stable"))
    for k in range(RESTARTS):
        starts[f"random{k}"] = rng.permutation(T)
    best, best_from, total = np.inf, None, 0
    for name, o in starts.items():
        c, o2, ev = climb(inst, cl, o, budget=BUDGET)
        total += ev
        out[f"start_{name}"] = dict(
            closes_start=closes(greedy_outcome(inst, o)),
            closes_climbed=(Cne - c) / gap)
        if c < best:
            best, best_from, best_order = c, name, o2
    out["best_static_closes"] = (Cne - best) / gap
    out["best_from"] = best_from
    out["best_order"] = [int(h) for h in best_order]
    out["evaluations"] = total
    return out


def main():
    idx = [int(v) for v in sys.argv[1:]] or [0]
    p, cl, m_hi = setup("system")
    res = {}
    for k in idx:
        share = R11.SHARES[k]
        rng = np.random.default_rng(RNG_SEED + k)
        rows, t0 = [], time.time()
        for sd in range(SEEDS):
            row = run_seed(p, cl, m_hi, share, sd, rng)
            rows.append(row)
            print(f"  share {100*share:.2f}% seed {sd}: support "
                  f"{row['support_gap_rel']:.1e} | oracle common "
                  f"{100*row['oracle_common']:6.1f}% reverse "
                  f"{100*row['oracle_reverse']:6.1f}% random "
                  f"{100*row['oracle_random']:6.1f}% | best static "
                  f"{100*row['best_static_closes']:6.1f}% (from "
                  f"{row['best_from']}, {row['evaluations']} evals, "
                  f"{time.time()-t0:.0f}s)", flush=True)
        f = ("oracle_common", "oracle_reverse", "oracle_random",
             "best_static_closes")
        res[f"system@{share:.4f}"] = dict(
            rows=rows, summary={k2: mean_ci([r[k2] for r in rows]) for k2 in f},
            best_static_max=max(r["best_static_closes"] for r in rows),
            support_gap_max=max(r["support_gap_rel"] for r in rows))
    os.makedirs(os.path.join(R11.RES, "R13_parts"), exist_ok=True)
    save(os.path.join("R13_parts", "R13_" + "_".join(map(str, idx)) + ".json"),
         dict(provenance="REPLAY-GRID (EIA-930, CAISO curtailment) / "
                         "SIM-WORKLOAD; search, not a proof of the maximum",
              seeds=SEEDS, restarts=RESTARTS, results=res))


if __name__ == "__main__":
    main()
