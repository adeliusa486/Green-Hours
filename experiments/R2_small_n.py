"""R2 -- a handful of large operators instead of 32.

Provenance: written with AI assistance for the IJCAI-27 revision.

Table 1 uses n = 32 operators.  In each of the three regions the flexible load
that matters is concentrated in a few hyperscale operators, so a reviewer will
ask whether anything changes at n = 2-8.  Two things can: each operator
internalises a larger share of its own congestion, which shrinks the
strategic part of the gap, and the secure-aggregation argument weakens (at
n = 2 the published aggregate minus one's own commitment IS the other
operator's commitment, so SHADE's privacy guarantee is void there).

For n in N_LIST, at today's flexible share, R2 reports the Table 1 rows that
matter (carbon-agnostic, naive, static MEF, Nash, the wedge-fixed regime,
commitment-damped SHADE, planner) and the deployment threshold, i.e. the
flexible share at which a correct static signal stops closing 95% of the gap,
computed per seed on a coarse log grid as in E9.

Run:  python experiments/R2_small_n.py [CISO|ERCO|PJM ...]
"""
import sys
import time

import numpy as np

from rev_common import (BAS, NICE, TODAY, regions, prof, signal_static,
                        mean_ci, save)
import E9_threshold as E9
import gh.baselines as B
from gh.shade_jacobi import potential_jacobi, shade_jacobi

N_LIST = [2, 3, 4, 5, 8]
SEEDS = 8
GRID = np.geomspace(0.002, 0.08, 8)
GRID_SEEDS = 3


def table_point(p, n, seed, with_shade):
    a, m, b, dm = p
    inst = E9.build(a, m, b, dm, TODAY, seed, n=n)
    Cs = B.planner_value(inst)
    r = {"agnostic": inst.social(B.carbon_agnostic(inst)) / Cs,
         "naive": inst.social(signal_static(inst, a)) / Cs,
         "static": inst.social(signal_static(inst, m)) / Cs}
    xn, k, cap, res = potential_jacobi(inst)
    r["nash"] = inst.social(xn) / Cs
    r["nash_cap"] = bool(cap)
    xw = potential_jacobi(inst, base=m)[0]
    r["wedge_fixed"] = inst.social(xw) / Cs
    if with_shade:
        s = shade_jacobi(inst, step="line", K=2000, Cstar=Cs,
                         check_descent=False)
        r["shade"] = inst.social(s["x"]) / Cs
        r["shade_rounds"] = s["rounds"]
    g = r["nash"] - 1.0
    r["static_leaves"] = (r["static"] - 1.0) / g if g > 1e-12 else float("nan")
    r["strategic_share"] = ((r["wedge_fixed"] - 1.0) / g if g > 1e-12
                            else float("nan"))
    return r


def leaves(p, n, share, seed):
    a, m, b, dm = p
    inst = E9.build(a, m, b, dm, share, seed, n=n)
    Cs = B.planner_value(inst)
    Cne = inst.social(potential_jacobi(inst)[0])
    Cst = inst.social(signal_static(inst, m))
    g = Cne - Cs
    return (Cst - Cs) / g if g > 1e-12 * Cs else float("nan")


def run_region(reg, ba):
    t0 = time.time()
    p = prof(reg, ba)
    out = {}
    for n in N_LIST:
        rows = [table_point(p, n, sd, with_shade=(sd == 0))
                for sd in range(SEEDS)]
        summ = {k: mean_ci([r[k] for r in rows])
                for k in ("agnostic", "naive", "static", "nash",
                          "wedge_fixed", "static_leaves", "strategic_share")}
        summ["shade_seed0"] = rows[0].get("shade")
        summ["nash_caps"] = int(sum(r["nash_cap"] for r in rows))
        th = []
        for sd in range(GRID_SEEDS):
            v = [leaves(p, n, sh, sd) for sh in GRID]
            th.append(E9.crossing(GRID, v, 0.05))
        out[str(n)] = dict(rows=rows, summary=summ, grid=GRID.tolist(),
                           threshold_static05_by_seed=th)
        thv = [t for t in th if t is not None]
        print(f"  {NICE[ba]} n={n}: NE {summ['nash'][0]:.4f} agn "
              f"{summ['agnostic'][0]:.4f} naive {summ['naive'][0]:.4f} static "
              f"{summ['static'][0]:.6f} strategic share "
              f"{100*summ['strategic_share'][0]:.2f}% | static threshold "
              f"{'beyond grid' if not thv else f'{100*np.median(thv):.2f}%'}"
              f" | {time.time()-t0:.0f}s", flush=True)
    return out


def main():
    reg = regions()
    want = [b for b in sys.argv[1:] if b in BAS] or BAS
    for ba in want:
        save(f"R2_small_n_{ba}.json",
             {"provenance": "REPLAY-GRID / SIM-WORKLOAD", "region": ba,
              "note": "At n = 2 the published aggregate reveals the other "
                      "operator's commitment exactly; SHADE's secure-"
                      "aggregation privacy argument needs n >= 3.",
              "results": run_region(reg, ba)})


if __name__ == "__main__":
    main()
