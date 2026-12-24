"""R7 -- what a deferral penalty does to the ranking (lambda > 0).

Provenance: written with AI assistance for the IJCAI-27 revision.

Table 1 sets lambda = 0: operators are indifferent to WHEN work runs inside
its deadline.  Real operators pay for delay.  The model already carries a
penalty lambda_i psi_it x_it with psi_it = |t - h0_i| / 24 (E3_main.build),
and the social cost includes it, so R7 sweeps lambda as a fraction of the
mean published average factor and reruns the methods that respond to it:
naive forecast-taking and static MEF signalling (their linear programme adds
lambda psi, as baselines.naive and baselines.mef_static do), the Nash
equilibrium, and the planner (SHADE's fixed point).  Carbon-agnostic
scheduling ignores lambda by definition.

Besides C/C*, R7 reports the carbon part of each method's cost on its own
(sum_t m_t y_t + b_t y_t^2), so the carbon-versus-delay trade-off is visible.

Tie-breaking, for the record: with lambda = 0 the linear-programme baselines
have exact ties between slots of equal published factor; baselines.naive and
mef_static break them deterministically toward earlier slots (1e-9 t), and
threshold deferral toward earlier slots (1e-6 t).  The equilibrium is unique
(the potential is strictly convex in x).  The planner's aggregate is unique;
its profile is not when lambda = 0.  A positive lambda removes most ties.

The planner: C* comes from the commitment-damped line-search iteration
(gh.shade_jacobi), certified on every instance by its Frank-Wolfe gap, which
bounds C(x) - C* from above without knowing C*.  If the certificate exceeds
1e-7 of the cost, the run falls back to the cyclic planner of baselines
(rev_common.planner_certified).  The cyclic
planner used elsewhere took about 17 minutes per ERCOT instance once
lambda > 0, against seconds for the certified iteration.  Because SHADE's
outcome IS this iteration's fixed point, R7 reports no separate SHADE column:
the certificate is the check.

Run:  python experiments/R7_deferral_penalty.py [CISO|ERCO|PJM ...]
"""
import sys
import time

import numpy as np

from rev_common import (BAS, NICE, TODAY, regions, prof, signal_static,
                        mean_ci, save, planner_certified)
import E9_threshold as E9
import gh.baselines as B
from gh.shade_jacobi import potential_jacobi, shade_jacobi, fw_gap

LAM_FRACS = [0.0, 0.01, 0.03, 0.10, 0.30]
SEEDS = 5


def carbon(inst, x):
    y = x.sum(0)
    return float(np.sum(inst.m * y + inst.b * y ** 2))


def run_region(reg, ba):
    t0 = time.time()
    a, m, b, dm = prof(reg, ba)
    out = {}
    for f in LAM_FRACS:
        lam = f * float(np.mean(a))
        rows = []
        for seed in range(SEEDS):
            inst = E9.build(a, m, b, dm, TODAY, seed)
            inst.lam = np.full(inst.n, lam)
            xp, Cs, cert, how = planner_certified(inst)
            xs = dict(agnostic=B.carbon_agnostic(inst),
                      naive=signal_static(inst, a),
                      static=signal_static(inst, m),
                      nash=potential_jacobi(inst)[0],
                      planner=xp)
            r = {k: dict(ratio=inst.social(x) / Cs,
                         carbon_ratio=carbon(inst, x) / carbon(inst, xp),
                         delay_share=inst.pen(x) / max(inst.social(x), 1e-12))
                 for k, x in xs.items()}
            r["planner_certificate_rel"] = cert
            r["planner_method"] = how
            rows.append(r)
        meths = [k for k in rows[0] if isinstance(rows[0][k], dict)]
        summ = {k: dict(ratio=mean_ci([r[k]["ratio"] for r in rows if k in r]),
                        carbon_ratio=mean_ci([r[k]["carbon_ratio"]
                                              for r in rows if k in r]),
                        delay_share=mean_ci([r[k]["delay_share"]
                                             for r in rows if k in r]))
                for k in meths}
        g = [r["nash"]["ratio"] - 1.0 for r in rows]
        summ["planner_certificate_rel_max"] = float(
            max(r["planner_certificate_rel"] for r in rows))
        summ["planner_methods"] = sorted({r["planner_method"] for r in rows})
        summ["static_closes"] = mean_ci(
            [(r["nash"]["ratio"] - r["static"]["ratio"]) / gg
             for r, gg in zip(rows, g) if gg > 1e-12])
        out[f"{f:g}"] = dict(lam=lam, rows=rows, summary=summ)
        print(f"  {NICE[ba]} lambda = {f:g} x mean AEF ({lam:.1f}): "
              f"NE {summ['nash']['ratio'][0]:.4f} static "
              f"{summ['static']['ratio'][0]:.5f} naive "
              f"{summ['naive']['ratio'][0]:.4f} agnostic "
              f"{summ['agnostic']['ratio'][0]:.4f} | planner certificate "
              f"<= {summ['planner_certificate_rel_max']:.1e} "
              f"({', '.join(summ['planner_methods'])})"
              f" | static closes {100*summ['static_closes'][0]:.2f}%"
              f" | {time.time()-t0:.0f}s", flush=True)
    return out


def main():
    reg = regions()
    want = [b for b in sys.argv[1:] if b in BAS] or BAS
    for ba in want:
        save(f"R7_deferral_penalty_{ba}.json",
             {"provenance": "REPLAY-GRID / SIM-WORKLOAD", "region": ba,
              "lam_fracs": LAM_FRACS, "results": run_region(reg, ba)})


if __name__ == "__main__":
    main()
