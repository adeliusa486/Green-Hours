"""R10 -- do adaptive operators end up at the equilibrium the paper analyses?

Provenance: written with AI assistance for the IJCAI-27 revision.

The paper's benchmark is the Nash equilibrium of a one-shot game.  Deployed
schedulers are not one-shot optimisers: they re-plan every day against what
the grid did yesterday.  Whether the equilibrium is the right benchmark for
them depends on whether day-to-day adaptation converges to it.  R10 runs four
standard adaptation rules for DAYS days on the calibrated instance (primary
specification, today's share, n = 32, seed 0) and tracks the social cost
against the planner and the distance to the equilibrium:

  simultaneous   every operator best-responds to yesterday's aggregate of the
                 others (Cournot adjustment), all at once;
  inertia_1/n    each operator re-plans with probability 1/n per day and
                 otherwise repeats yesterday (asynchronous best response);
  inertia_0.25   the same with probability 0.25;
  fictitious     every operator best-responds to the running average of the
                 others' past aggregates (fictitious play).

The game is an exact potential game with a strictly convex potential, so the
theory predicts convergence of fictitious play and of asynchronous best
response, and allows simultaneous best response to oscillate.  The numbers
below say which of these happens at the calibrated parameters, and how far
from the equilibrium each rule sits after DAYS days.

Run:  python experiments/R10_learning_dynamics.py [CISO|ERCO|PJM ...]
"""
import sys
import time

import numpy as np

from rev_common import BAS, NICE, TODAY, regions, prof, save
import E9_threshold as E9
import gh.baselines as B
from gh.core import solve_sep_qp
from gh.shade_jacobi import potential_jacobi

DAYS = 150
RULES = ["simultaneous", "inertia_1/n", "inertia_0.25", "fictitious"]


def br(inst, i, s):
    return solve_sep_qp(inst.a + inst.b * s + inst.lam[i] * inst.psi[i],
                        inst.b, inst.X[i])


def run_rule(inst, rule, xne, Cs, seed=0):
    rng = np.random.default_rng(seed)
    n = inst.n
    x = inst.feasible_start()
    ysum_hist = np.zeros(inst.T)          # running sum of past aggregates
    xsum_hist = np.zeros_like(x)          # running sum of past own profiles
    ratio, dist = [], []
    yne = xne.sum(0)
    for d in range(1, DAYS + 1):
        y = x.sum(0)
        ysum_hist += y
        xsum_hist += x
        xn = x.copy()
        for i in range(n):
            if rule == "simultaneous":
                xn[i] = br(inst, i, y - x[i])
            elif rule.startswith("inertia"):
                p = 1.0 / n if rule == "inertia_1/n" else 0.25
                if rng.random() < p:
                    xn[i] = br(inst, i, y - x[i])
            elif rule == "fictitious":
                xn[i] = br(inst, i, (ysum_hist - xsum_hist[i]) / d)
        x = xn
        ratio.append(inst.social(x) / Cs)
        dist.append(float(np.linalg.norm(x.sum(0) - yne)
                          / max(1e-12, np.linalg.norm(yne))))
    tail = np.asarray(ratio[-30:])
    return dict(ratio=ratio, dist_to_ne_aggregate=dist,
                final_ratio=ratio[-1], tail_mean=float(tail.mean()),
                tail_range=float(tail.max() - tail.min()),
                final_dist=dist[-1])


def run_region(reg, ba):
    t0 = time.time()
    a, m, b, dm = prof(reg, ba)
    inst = E9.build(a, m, b, dm, TODAY, 0)
    Cs = B.planner_value(inst)
    xne = potential_jacobi(inst)[0]
    out = dict(nash_ratio=inst.social(xne) / Cs,
               naive_ratio=inst.social(B.naive(inst)) / Cs, rules={})
    for rule in RULES:
        r = run_rule(inst, rule, xne, Cs)
        out["rules"][rule] = r
        print(f"  {NICE[ba]} {rule:14s} final C/C* {r['final_ratio']:.5f} "
              f"(NE {out['nash_ratio']:.5f}); last-30-day range "
              f"{r['tail_range']:.2e}; distance to NE aggregate "
              f"{r['final_dist']:.2e} | {time.time()-t0:.0f}s", flush=True)
    return out


def main():
    reg = regions()
    want = [b for b in sys.argv[1:] if b in BAS] or BAS
    for ba in want:
        save(f"R10_learning_dynamics_{ba}.json",
             {"provenance": "REPLAY-GRID / SIM-WORKLOAD", "region": ba,
              "days": DAYS, "results": run_region(reg, ba)})


if __name__ == "__main__":
    main()
