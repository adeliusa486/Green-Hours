"""R15 -- does day-ahead knowledge of curtailment rescue a static signal?

Provenance: written with AI assistance for the IJCAI-27 revision.

R11 publishes one static signal for the whole half-year, scored against the
mixture of its 183 days.  One objection: a clearinghouse would know each day's
curtailment a day ahead, and could publish that day's zero-load marginal
G_d(0) instead.  This script gives the signal that knowledge.

For each sampled day d the headroom H_d is known exactly (a one-day cliff,
gh.measured_cliff.MixtureCliff on that day alone).  Per day:
  * the optimum for that day, computed exactly by cliff_exact (decomposition
    over the polymatroid Y = sum_i X_i, then R11's planner started there must
    certify it with its Frank-Wolfe certificate).  R11's planner alone stalls
    on these one-day cliffs: in the first run it stopped on 2024-07-02 at its
    400-round cap with certificates 7e-4 to 1.2e-3 on all six seeds;
  * day-ahead static signalling with G_d(0), the exact marginal at zero
    flexible load for that day: 0 where the day curtails, m_hi elsewhere;
  * day-ahead static signalling with the oracle G_d(y*_d), the true marginal
    at that day's optimum.  This one is fragile: inside the headroom the
    marginal is nearly flat (slope 2 b_lo, about 1e-8), so the hour order it
    induces rests on differences of about 1e-10.  On 2024-07-03 (seed 0) the
    planner's point, certified to 5e-8, gave 2.07 x C*; the exact optimum
    gives 2.66 x C*.  Nash, E1 and G_d(0) agree to four decimals;
  * R11's static signal with E1's smooth MEF, and the Nash equilibrium of the
    smooth game (neither depends on the day).
Costs are summed over the sampled days; closure = (C_Nash - C_rule) /
(C_Nash - C*) on those sums.

Days: a fixed random sample of DAYS days from July-December 2024 (all days,
curtailed or not, so the sample stands for the window), the same for every
seed.  System curtailment, today's share and twice it.

Run:  python experiments/R15_dayahead.py <share index> <seed>   (one part)
      python experiments/R15_dayahead.py merge
"""
import json
import os
import sys
import time

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.join(HERE, "..", "src"))

import R11_measured_cliff as R11                               # noqa: E402
import E9_threshold as E9                                      # noqa: E402
from E3_main import conform                                    # noqa: E402
from rev_common import (regions, prof, signal_static,          # noqa: E402
                        save, mean_ci, RES)
from gh.shade_jacobi import potential_jacobi                   # noqa: E402
from gh.measured_cliff import MixtureCliff                     # noqa: E402
from R13b_exact_static import ranks_all                        # noqa: E402
from cliff_exact import exact_point                            # noqa: E402

T = R11.T
DAYS = 40
DAY_SEED = 15_000
VAR = "system"
SHARES = R11.SHARES[:2]
CERT_TOL = R11.CERT_TOL


def setup():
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
    m_hi, b_hi = conform(a, m_nc, b_nc)[:2]
    H = R11.headroom(cur, days, VAR)
    pick = np.sort(np.random.default_rng(DAY_SEED).choice(
        len(days), size=DAYS, replace=False))
    return (a, m, b, dm), days, H, m_hi, b_hi, pick


def part(share, seed):
    p, days, H, m_hi, b_hi, pick = setup()
    a, m, b, dm = p
    b_lo = 1e-3 * float(np.median(b_hi))       # the mixture's floor, per day
    inst = E9.build(a, m, b, dm, share, seed)
    yn = potential_jacobi(inst)[0].sum(0)
    ye = signal_static(inst, m).sum(0)
    F = ranks_all(inst)
    rows, t0 = [], time.time()
    for d in pick:
        cl = MixtureCliff(H[d:d + 1], m_hi, b_hi, b_lo=b_lo, ramp=R11.RAMP)
        r = exact_point(cl, F, inst.X)
        yp = r["x"].sum(0)
        yz = signal_static(inst, cl.marginal(np.zeros(T))).sum(0)
        yo = signal_static(inst, cl.marginal(yp)).sum(0)
        rows.append(dict(day=days[d], H_MWh=float(H[d].sum()),
                         Cstar=r["cost"], cert=r["cert"], rounds=r["rounds"],
                         splits=r["splits"],
                         C_decomposition=r["cost_decomposition"],
                         nash=cl.cost(yn), static_E1=cl.cost(ye),
                         dayahead_zero=cl.cost(yz),
                         dayahead_oracle=cl.cost(yo)))
        q = rows[-1]
        print(f"  {days[d]} H {q['H_MWh']:7.0f} cert {q['cert']:.1e} rounds "
              f"{q['rounds']:3d} | nash {q['nash']/q['Cstar']:.4f} E1 "
              f"{q['static_E1']/q['Cstar']:.4f} G_d(0) "
              f"{q['dayahead_zero']/q['Cstar']:.4f} G_d(y*) "
              f"{q['dayahead_oracle']/q['Cstar']:.4f} | {time.time()-t0:.0f}s",
              flush=True)
    S = {k: sum(r[k] for r in rows) for k in
         ("Cstar", "nash", "static_E1", "dayahead_zero", "dayahead_oracle")}
    g = S["nash"] - S["Cstar"]
    out = dict(share=share, seed=seed, variant=VAR, days=len(rows),
               uncertified=[r["day"] for r in rows if r["cert"] > CERT_TOL],
               cert_max=max(r["cert"] for r in rows), sums=S,
               nash_ratio=S["nash"] / S["Cstar"],
               closes={k: (S["nash"] - S[k]) / g for k in
                       ("static_E1", "dayahead_zero", "dayahead_oracle")},
               rows=rows)
    os.makedirs(os.path.join(RES, "R15_parts"), exist_ok=True)
    save(os.path.join("R15_parts", f"dayahead_{share:.4f}_s{seed}.json"), out)
    print(f"{VAR}@{share:.4f} seed {seed}: NE {out['nash_ratio']:.4f} closes "
          f"E1 {100*out['closes']['static_E1']:.1f}% G_d(0) "
          f"{100*out['closes']['dayahead_zero']:.1f}% G_d(y*) "
          f"{100*out['closes']['dayahead_oracle']:.1f}% | cert max "
          f"{out['cert_max']:.1e} | {time.time()-t0:.0f}s", flush=True)


def merge():
    import glob
    res = {}
    for f in sorted(glob.glob(os.path.join(RES, "R15_parts", "*.json"))):
        d = json.load(open(f))
        res.setdefault(f"{d['variant']}@{d['share']:.4f}", []).append(d)
    out = dict(provenance="REPLAY-GRID (EIA-930, CAISO curtailment) / "
                          "SIM-WORKLOAD", days_per_seed=DAYS,
               day_seed=DAY_SEED, results={})
    for k, parts in res.items():
        parts.sort(key=lambda d: d["seed"])
        out["results"][k] = dict(
            seeds=[d["seed"] for d in parts],
            nash_ratio=mean_ci([d["nash_ratio"] for d in parts]),
            closes={c: mean_ci([d["closes"][c] for d in parts]) for c in
                    ("static_E1", "dayahead_zero", "dayahead_oracle")},
            cert_max=max(d["cert_max"] for d in parts),
            uncertified=sum(len(d["uncertified"]) for d in parts),
            parts=[{kk: v for kk, v in d.items() if kk != "rows"}
                   for d in parts])
    save("R15_dayahead.json", out)
    for k, v in out["results"].items():
        print(k, {c: round(100 * v["closes"][c][0], 1) for c in v["closes"]},
              "cert max", f"{v['cert_max']:.1e}")


if __name__ == "__main__":
    if len(sys.argv) >= 2 and sys.argv[1] == "merge":
        merge()
    elif len(sys.argv) >= 3:
        part(SHARES[int(sys.argv[1])], int(sys.argv[2]))
    else:
        sys.exit(__doc__)
