"""R3 -- Table 1 under every specification E9 propagates, in tonnes as well as ratios.

Provenance: written with AI assistance for the IJCAI-27 revision.

Three questions a reviewer asks of Table 1, answered from one run:

  1. Does the ranking survive the estimator?  Table 1 is computed on one
     specification.  Here every method is run on each of E9's six
     specifications (primary plus five alternatives) for every region.  The
     claims checked are "carbon-agnostic scheduling does at least as well as
     the equilibrium", "naive forecast-taking is worse than carbon-agnostic"
     and "a correct static marginal signal closes almost all of the gap", each
     by a paired sign test across workload seeds.

  2. How big is the gap in absolute terms?  The social cost C is in kg CO2 per
     day (a, m in kg/MWh, y in MWh per hour), so (C/C* - 1) C* is the excess
     emission of a method over the planner, per day.  Reported per day and per
     year, at today's share and at 2x and 5x today on the primary
     specification.

  3. What does today's accounting REPORT?  Location-based reporting multiplies
     the load profile by the published average factor, sum_t a_t y_t.  For
     each method R3 stores both that reported number and the modelled true
     emission increase C, so the reported and the true saving of naive
     forecast-taking against carbon-agnostic scheduling can be set side by
     side.  This is the paper's accounting-error claim in tonnes.

Methods: carbon-agnostic, naive forecast-taking, static MEF signalling,
the Nash equilibrium (potential_jacobi, certified), threshold deferral,
randomised jitter, SHADE with commitment damping and line search (provably
convergent; shade_jacobi), and the planner.

Run:  python experiments/R3_table1_specs.py [CISO|ERCO|PJM ...]
"""
import sys
import time

import numpy as np

from rev_common import (BAS, NICE, TODAY, E9_SPECS, PRIMARY, regions, prof,
                        signal_static, mean_ci, sign_test, save)
import E9_threshold as E9
import gh.baselines as B
from gh.shade_jacobi import potential_jacobi, shade_jacobi

SEEDS = 6
SHARES_PRIMARY = [TODAY, 2 * TODAY, 5 * TODAY]
SHADE_SEEDS = 2            # SHADE is provably exact; run it as a check only
DAYS_PER_YEAR = 365.0


def jitter_eq(inst, seed, sigma=0.10):
    """baselines.jitter, with the certified solver: per-operator perceived
    signal a (1 + sigma e), equilibrium of the resulting game."""
    rng = np.random.default_rng(seed)
    S = inst.a[None, :] * (1.0 + sigma * rng.standard_normal((inst.n, inst.T)))
    S = np.maximum(S, 1e-6)
    return potential_jacobi(inst, base=S)[0]


def point(p, share, seed, with_shade):
    a, m, b, dm = p
    inst = E9.build(a, m, b, dm, share, seed)
    Cs = B.planner_value(inst)
    xs = {}
    xs["agnostic"] = B.carbon_agnostic(inst)
    xs["naive"] = signal_static(inst, a)
    xs["static"] = signal_static(inst, m)
    xn, k, cap, res = potential_jacobi(inst)
    xs["nash"] = xn
    xs["threshold"] = B.threshold(inst)
    xs["jitter"] = jitter_eq(inst, seed)
    row = {"Cstar_kg_per_day": Cs,
           "flex_MWh_per_day": float(sum(X.E for X in inst.X)),
           "nash_certificate": dict(rounds=k, cap=cap, residual=res)}
    if with_shade:
        r = shade_jacobi(inst, step="line", K=2000, Cstar=Cs,
                         check_descent=False)
        xs["shade"] = r["x"]
        row["shade_rounds"] = r["rounds"]
        row["shade_rounds_to_1e-6"] = r["rounds_to"].get(1e-6)
    for k_, x in xs.items():
        y = x.sum(0)
        row[k_] = dict(ratio=inst.social(x) / Cs,
                       true_kg=inst.social(x),
                       reported_kg=float(np.sum(a * y)))
    return row


def summarise(rows):
    meths = [k for k in rows[0] if isinstance(rows[0][k], dict)
             and "ratio" in rows[0][k]]
    s = {}
    for k in meths:
        mu, h = mean_ci([r[k]["ratio"] for r in rows if k in r])
        s[k] = dict(mean=mu, ci95=h)
    s["tests"] = {
        "agnostic_minus_nash":
            sign_test([r["agnostic"]["ratio"] - r["nash"]["ratio"]
                       for r in rows]),
        "naive_minus_agnostic":
            sign_test([r["naive"]["ratio"] - r["agnostic"]["ratio"]
                       for r in rows]),
        "static_gap_closed_mean":
            mean_ci([(r["nash"]["ratio"] - r["static"]["ratio"])
                     / max(r["nash"]["ratio"] - 1.0, 1e-15) for r in rows]),
    }
    # absolute and reported-versus-true
    Cs = np.array([r["Cstar_kg_per_day"] for r in rows])
    s["Cstar_t_per_day"] = mean_ci(Cs / 1e3)
    for k in ("nash", "naive", "agnostic", "static"):
        ex = np.array([(r[k]["ratio"] - 1.0) * r["Cstar_kg_per_day"]
                       for r in rows]) / 1e3
        s[f"excess_t_per_day_{k}"] = mean_ci(ex)
        s[f"excess_t_per_year_{k}"] = mean_ci(ex * DAYS_PER_YEAR)
    rep = np.array([r["agnostic"]["reported_kg"] - r["naive"]["reported_kg"]
                    for r in rows]) / 1e3
    tru = np.array([r["agnostic"]["true_kg"] - r["naive"]["true_kg"]
                    for r in rows]) / 1e3
    s["naive_vs_agnostic_saving_t_per_day"] = dict(
        reported=mean_ci(rep), true=mean_ci(tru),
        reported_pct_of_agnostic_reported=mean_ci(
            [100 * (r["agnostic"]["reported_kg"] - r["naive"]["reported_kg"])
             / r["agnostic"]["reported_kg"] for r in rows]),
        true_pct_of_agnostic_true=mean_ci(
            [100 * (r["agnostic"]["true_kg"] - r["naive"]["true_kg"])
             / r["agnostic"]["true_kg"] for r in rows]))
    rep_n = np.array([r["agnostic"]["reported_kg"] - r["nash"]["reported_kg"]
                      for r in rows]) / 1e3
    tru_n = np.array([r["agnostic"]["true_kg"] - r["nash"]["true_kg"]
                      for r in rows]) / 1e3
    s["nash_vs_agnostic_saving_t_per_day"] = dict(reported=mean_ci(rep_n),
                                                  true=mean_ci(tru_n))
    return s


def run_region(reg, ba):
    t0 = time.time()
    out = {}
    combos = [(PRIMARY, sh) for sh in SHARES_PRIMARY] + \
             [(k, TODAY) for k in E9_SPECS[1:] if k in reg[ba]]
    for spec, share in combos:
        p = prof(reg, ba) if spec == PRIMARY else prof(reg, ba, spec)
        rows = [point(p, share, sd, with_shade=(sd < SHADE_SEEDS))
                for sd in range(SEEDS)]
        key = f"{spec}@{share:.4f}"
        out[key] = dict(spec=spec, share=share, rows=rows,
                        summary=summarise(rows))
        s = out[key]["summary"]
        print(f"  {NICE[ba]} {key:44s} NE {s['nash']['mean']:.4f} "
              f"agn {s['agnostic']['mean']:.4f} naive {s['naive']['mean']:.4f} "
              f"static {s['static']['mean']:.6f} "
              f"| agn-NE sign test p={s['tests']['agnostic_minus_nash']['p']:.3f}"
              f" ({s['tests']['agnostic_minus_nash']['neg']}/"
              f"{s['tests']['agnostic_minus_nash']['n']} agn better) "
              f"| {time.time()-t0:.0f}s", flush=True)
        nv = s["naive_vs_agnostic_saving_t_per_day"]
        print(f"      naive vs agnostic: reported saving "
              f"{nv['reported'][0]:.1f} t/day, true saving {nv['true'][0]:.1f}"
              f" t/day; NE excess {s['excess_t_per_day_nash'][0]:.1f} t/day "
              f"({s['excess_t_per_year_nash'][0]:.0f} t/yr)", flush=True)
    return out


def main():
    reg = regions()
    want = [b for b in sys.argv[1:] if b in BAS] or BAS
    for ba in want:
        save(f"R3_table1_specs_{ba}.json",
             {"provenance": "REPLAY-GRID / SIM-WORKLOAD", "seeds": SEEDS,
              "region": ba, "results": run_region(reg, ba)})


if __name__ == "__main__":
    main()
