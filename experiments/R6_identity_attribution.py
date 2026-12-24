"""R6 -- agents charged the realised average factor, as the accounting identity says.

Provenance: written with AI assistance for the IJCAI-27 revision.

In the paper's game, operator i is charged x_it (a_t + b_t y_t) with b_t the
curvature of grid emissions.  Location-based accounting at the REALISED
average factor charges x_it AEF_t(D_t + y_t) instead, and the identity
AEF = E / D gives, to first order,

    AEF_t(D_t + y_t) ~ a_t + btilde_t y_t,   btilde_t = (m_t - a_t) / D_t ,

because d AEF / dD = (MEF - AEF) / D.  So an identity-consistent model keeps
the social cost (curvature b_t = beta_t) and changes only the slope agents
perceive, from beta_t to btilde_t.  btilde_t is set by the wedge and the size
of the grid rather than by the curvature, so the two can differ by orders of
magnitude.

R6 recomputes the equilibrium with agents perceiving btilde_t and evaluates it
with the true social cost.  Static signalling, naive forecast-taking and
carbon-agnostic scheduling do not depend on the perceived slope and are
unchanged; the planner is unchanged.  Hours where m_t = a_t after conforming
would give btilde_t = 0 and a degenerate quadratic; btilde is floored at 1e-3
of its median positive value, the rule E3_main.conform uses for beta.

Run:  python experiments/R6_identity_attribution.py [CISO|ERCO|PJM ...]
"""
import sys
import time

import numpy as np

from rev_common import (BAS, NICE, TODAY, regions, prof, hourly_demand,
                        signal_static, mean_ci, save)
import E9_threshold as E9
import gh.baselines as B
from gh.core import Instance, max_gain
from gh.shade_jacobi import potential_jacobi

SEEDS = 8
SHARES = [TODAY, 5 * TODAY]


def btilde(a, m, D):
    bt = (m - a) / D
    pos = bt[bt > 0]
    floor = 1e-3 * float(np.median(pos)) if pos.size else 1e-12
    return np.maximum(bt, floor)


def run_region(reg, ba):
    t0 = time.time()
    a, m, b, dm = prof(reg, ba)
    D = hourly_demand(reg, ba)
    bt = btilde(a, m, D)
    out = dict(btilde=bt.tolist(), beta=b.tolist(),
               ratio_btilde_over_beta_median=float(np.median(bt / b)),
               ratio_btilde_over_beta_min=float(np.min(bt / b)),
               ratio_btilde_over_beta_max=float(np.max(bt / b)),
               shares={})
    for share in SHARES:
        rows = []
        for seed in range(SEEDS):
            inst = E9.build(a, m, b, dm, share, seed)
            agent = Instance(a=a, m=m, b=bt, X=inst.X, psi=inst.psi,
                             lam=inst.lam, arrival=inst.arrival)
            Cs = B.planner_value(inst)
            xp, kp, capp, _ = potential_jacobi(inst)
            xi, ki, capi, _ = potential_jacobi(agent, K=5000)
            lin = (lambda i, s: a + bt * s + agent.lam[i] * agent.psi[i])
            gain = max_gain(agent, xi, lin) / max(1.0, Cs)
            r = dict(nash_paper=inst.social(xp) / Cs,
                     nash_identity=inst.social(xi) / Cs,
                     identity_rounds=ki, identity_cap=bool(capi),
                     identity_max_gain_rel=float(gain),
                     static=inst.social(signal_static(inst, m)) / Cs,
                     naive=inst.social(signal_static(inst, a)) / Cs,
                     agnostic=inst.social(B.carbon_agnostic(inst)) / Cs)
            for k in ("paper", "identity"):
                g = r[f"nash_{k}"] - 1.0
                r[f"static_closes_{k}"] = ((r[f"nash_{k}"] - r["static"]) / g
                                           if g > 1e-12 else float("nan"))
            rows.append(r)
        summ = {k: mean_ci([r[k] for r in rows])
                for k in ("nash_paper", "nash_identity", "static", "naive",
                          "agnostic", "static_closes_paper",
                          "static_closes_identity")}
        summ["identity_caps"] = int(sum(r["identity_cap"] for r in rows))
        summ["identity_max_gain_rel_worst"] = float(
            max(r["identity_max_gain_rel"] for r in rows))
        out["shares"][f"{share:.4f}"] = dict(rows=rows, summary=summ)
        print(f"  {NICE[ba]} share {100*share:.2f}%: Nash paper "
              f"{summ['nash_paper'][0]:.4f}, identity-consistent "
              f"{summ['nash_identity'][0]:.4f}; naive {summ['naive'][0]:.4f}, "
              f"agnostic {summ['agnostic'][0]:.4f}; static closes "
              f"{100*summ['static_closes_paper'][0]:.2f}% / "
              f"{100*summ['static_closes_identity'][0]:.2f}% "
              f"| btilde/beta median {out['ratio_btilde_over_beta_median']:.2g}"
              f" | {time.time()-t0:.0f}s", flush=True)
    return out


def main():
    reg = regions()
    want = [b for b in sys.argv[1:] if b in BAS] or BAS
    for ba in want:
        save(f"R6_identity_attribution_{ba}.json",
             {"provenance": "REPLAY-GRID / SIM-WORKLOAD", "region": ba,
              "results": run_region(reg, ba)})


if __name__ == "__main__":
    main()
