"""R1 -- does a static marginal signal still close the gap when it is wrong?

Provenance: written with AI assistance for the IJCAI-27 revision.

Table 1's "static MEF signalling closes 99.9% of the gap" assumes the published
marginal factor equals the one in the social cost.  E8 shows the estimate
moves with the specification, so the claim a reviewer will test is the one
where operators schedule against an ESTIMATED marginal factor and the grid
responds with the true one.  Three versions:

  A. truth = the primary specification; the published signal is the marginal
     factor of each of E8's other 19 specifications (cross-specification);
  B. the reverse: truth = each of E9's five alternative specifications; the
     published signal is the primary estimate;
  C. synthetic error on the primary: a level distortion
     m_pub = a + s (m - a) for s in S_LEVEL (s = 0 is the average factor, i.e.
     naive practice; s = 1 is the truth), and hourly multiplicative noise
     m_pub = m (1 + sigma e_t), e_t ~ N(0, 1), for sigma in SIGMAS.

Every operator schedules against the published signal exactly as
baselines.mef_static does (a linear programme, same tie-break); the social cost
is always evaluated with the true (a, m, b).  Reported: C/C* and the share of
the equilibrium gap the signal closes, (C_NE - C_sig) / (C_NE - C*).

The equilibrium is computed by gh.shade_jacobi.potential_jacobi, which carries
a best-response residual certificate; R1 records the residual.

Run:  python experiments/R1_static_misspecified.py [CISO|ERCO|PJM ...]
      (one process per region in parallel is fine; each writes its own file,
       and running with no argument does all three and writes R1.json)
"""
import os
import sys
import time

import numpy as np

from rev_common import (BAS, NICE, TODAY, E9_SPECS, PRIMARY, regions, prof,
                        spec_keys, signal_static, mean_ci, save, RES)
import E9_threshold as E9
import gh.baselines as B
from gh.shade_jacobi import potential_jacobi

SEEDS = 6
S_LEVEL = [0.0, 0.25, 0.5, 0.75, 1.25, 1.5, 2.0]
SIGMAS = [0.05, 0.10, 0.20, 0.30]
NOISE_DRAWS = 5


def truth_point(prof_true, seed):
    a, m, b, dm = prof_true
    inst = E9.build(a, m, b, dm, TODAY, seed)
    Cs = B.planner_value(inst)
    xn, k, cap, res = potential_jacobi(inst)
    return inst, Cs, inst.social(xn), dict(rounds=k, cap=cap, residual=res)


def closed(Cne, Csig, Cs):
    g = Cne - Cs
    return (Cne - Csig) / g if g > 1e-12 * Cs else float("nan")


def run_region(reg, ba):
    t0 = time.time()
    keys = [k for k in spec_keys(reg, ba) if k != PRIMARY]
    a, m, b, dm = prof(reg, ba)
    A = {k: [] for k in keys}
    Cn = {f"level_{s}": [] for s in S_LEVEL}
    Cn.update({f"noise_{s}": [] for s in SIGMAS})
    base = dict(nash=[], static_true=[], naive=[], certificate=[])
    for seed in range(SEEDS):
        inst, Cs, Cne, cert = truth_point((a, m, b, dm), seed)
        base["certificate"].append(cert)
        base["nash"].append(Cne / Cs)
        Cst = inst.social(signal_static(inst, m))
        base["static_true"].append(dict(ratio=Cst / Cs,
                                        closed=closed(Cne, Cst, Cs)))
        Cnv = inst.social(signal_static(inst, a))
        base["naive"].append(dict(ratio=Cnv / Cs, closed=closed(Cne, Cnv, Cs)))
        # A. cross-specification published signals
        for k in keys:
            mp = np.array(reg[ba][k]["m"])
            C = inst.social(signal_static(inst, mp))
            A[k].append(dict(ratio=C / Cs, closed=closed(Cne, C, Cs)))
        # C. synthetic distortions of the primary
        for s in S_LEVEL:
            C = inst.social(signal_static(inst, a + s * (m - a)))
            Cn[f"level_{s}"].append(dict(ratio=C / Cs,
                                         closed=closed(Cne, C, Cs)))
        rng = np.random.default_rng(10_000 + seed)
        for sg in SIGMAS:
            for _ in range(NOISE_DRAWS):
                mp = m * (1.0 + sg * rng.standard_normal(m.size))
                C = inst.social(signal_static(inst, mp))
                Cn[f"noise_{sg}"].append(dict(ratio=C / Cs,
                                              closed=closed(Cne, C, Cs)))
        print(f"  {NICE[ba]} seed {seed} done ({time.time()-t0:.0f}s)",
              flush=True)
    # B. reverse: truth from the alternatives, published = primary
    Brev = {}
    for k in E9_SPECS[1:]:
        if k not in reg[ba]:
            continue
        pt = prof(reg, ba, k)
        rows = []
        for seed in range(SEEDS):
            inst, Cs, Cne, cert = truth_point(pt, seed)
            C = inst.social(signal_static(inst, m))       # primary published
            Ct = inst.social(signal_static(inst, pt[1]))  # its own truth
            rows.append(dict(ratio=C / Cs, closed=closed(Cne, C, Cs),
                             ratio_if_correct=Ct / Cs,
                             closed_if_correct=closed(Cne, Ct, Cs),
                             nash=Cne / Cs, certificate=cert))
        Brev[k] = rows
        print(f"  {NICE[ba]} reverse {k} done ({time.time()-t0:.0f}s)",
              flush=True)

    def summ(rows, f="closed"):
        mu, h = mean_ci([r[f] for r in rows])
        return dict(mean=mu, ci95=h,
                    min=float(np.nanmin([r[f] for r in rows])),
                    max=float(np.nanmax([r[f] for r in rows])))

    out = dict(
        seeds=SEEDS, share=TODAY,
        nash=mean_ci(base["nash"]),
        static_true=dict(ratio=summ(base["static_true"], "ratio"),
                         closed=summ(base["static_true"])),
        naive=dict(ratio=summ(base["naive"], "ratio"),
                   closed=summ(base["naive"])),
        certificates=base["certificate"],
        A_cross_spec={k: dict(ratio=summ(v, "ratio"), closed=summ(v),
                              eta_all=reg[ba][k]["eta_max_all_hours"])
                      for k, v in A.items()},
        B_reverse={k: dict(ratio=summ(v, "ratio"), closed=summ(v),
                           closed_if_correct=summ(v, "closed_if_correct"),
                           nash=mean_ci([r["nash"] for r in v]))
                   for k, v in Brev.items()},
        C_synthetic={k: dict(ratio=summ(v, "ratio"), closed=summ(v))
                     for k, v in Cn.items()},
        seconds=time.time() - t0)
    worst = min(out["A_cross_spec"].items(),
                key=lambda kv: kv[1]["closed"]["mean"])
    print(f"\n  {NICE[ba]}: correct static signal closes "
          f"{100*out['static_true']['closed']['mean']:.2f}% of the gap; "
          f"across 19 mis-specified signals the mean closure ranges "
          f"{100*min(v['closed']['mean'] for v in out['A_cross_spec'].values()):.2f}"
          f"-{100*max(v['closed']['mean'] for v in out['A_cross_spec'].values()):.2f}% "
          f"(worst: {worst[0]})", flush=True)
    for k, v in out["C_synthetic"].items():
        print(f"    {k:>12s}: closes {100*v['closed']['mean']:7.2f}%  "
              f"(C/C* {v['ratio']['mean']:.5f})", flush=True)
    return out


def main():
    reg = regions()
    want = [b for b in sys.argv[1:] if b in BAS] or BAS
    res = {}
    for ba in want:
        res[ba] = run_region(reg, ba)
        save(f"R1_static_misspecified_{ba}.json", res[ba])
    if set(want) == set(BAS):
        save("R1_static_misspecified.json",
             {"provenance": "REPLAY-GRID / SIM-WORKLOAD, today's share",
              "regions": res})


if __name__ == "__main__":
    main()
