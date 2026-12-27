"""R12 -- the spread bound: the gap depends on how the wedge VARIES across hours.

Provenance: written with AI assistance for the IJCAI-27 revision (plan items
T1 and T2).  The derivation is in docs/R12_spread_bound.md.  Check it before
it goes into the paper, and label it as AI-assisted there.

Lemma.  Let x^ be any profile that satisfies the variational inequality of a
game whose agents perceive the gradient grad C(x^) - Delta(x^), and let x* be
a planner solution.  Since C is convex in x,

    C(x^) - C(x*) <= sum_{i,t} Delta_it(x^) (x^_it - x*_it).            (L)

Two cases matter here.
  Nash (agents read AEF):  Delta_it = w_t + b_t (y_t - x_it), w = MEF - AEF.
  Static rule (each operator solves an LP on a published signal m + e, no
  congestion term):         Delta_it = -e_t + 2 b_t y_t.
Every operator serves fixed energy, so sum_t (y^_t - y*_t) = 0 and a constant
added to w (or e) drops out of (L).  Hence, with A the hours that carry
flexible load in either profile and D = |y^ - y*|_1 / 2 the displaced energy,

    Nash:    G  = C(NE) - C*  <= osc_A(w) D + sum_t b_t (y_t^2 - sum_i x_it^2)
    Static:  C(static) - C*   <= osc_A(e) D + 2 sum_t b_t y_t (y_t - y*_t)

and D <= E_tot, osc_A <= osc over all T hours, C* >= min_t MEF_t E_tot give
versions that need no planner solution.  A wedge that is the same in every
hour, however large, costs nothing.  The classical bound 3 / (2 (1 - eta))
sees only the wedge's size.

This script checks (L) and both corollaries on E3's instances (today's share,
20 seeds per region), and replays R1b's noise draws (same generator and seed,
so the measured closures must equal R1b's) to set the static-rule bound
against the measured closure.

Run:  python experiments/R12_spread_bound.py [CISO|ERCO|PJM ...]
"""
import sys
import time

import numpy as np

from rev_common import (BAS, NICE, TODAY, regions, prof, signal_static, save,
                        planner_certified)
import E9_threshold as E9
from gh.shade_jacobi import potential_jacobi

SEEDS_NE = 20
SEEDS_NOISE = 6                     # R1b's seeds
SIGMAS = [0.01, 0.02, 0.03, 0.05, 0.10, 0.20]   # R1b's order: same draws
NOISE_DRAWS = 5
TOL = 1e-9                          # an hour 'carries load' above TOL * E_tot


def osc(v, mask=None):
    v = np.asarray(v, float)
    if mask is not None:
        v = v[mask]
    return float(v.max() - v.min()) if v.size else 0.0


def nash_terms(inst, xne, xs):
    """Every quantity of the Nash bound for one instance."""
    w = inst.m - inst.a
    yne, ys = xne.sum(0), xs.sum(0)
    Etot = float(yne.sum())
    Cne, Cs = inst.social(xne), inst.social(xs)
    G = Cne - Cs
    lemma = float(np.sum(w * (yne - ys))
                  + np.sum(inst.b * (yne - xne) * (xne - xs)))
    A = (yne > TOL * Etot) | (ys > TOL * Etot)
    D = 0.5 * float(np.abs(yne - ys).sum())
    Q = float(np.sum(inst.b * (yne ** 2 - (xne ** 2).sum(0))))
    inst_bound = osc(w, A) * D + Q
    noplanner = osc(w) * Etot + Q            # needs the equilibrium only
    U = np.minimum(np.sum([X.u for X in inst.X], axis=0), Etot)
    exante = osc(w) * Etot + (1 - 1 / inst.n) * float(np.sum(inst.b * U ** 2))
    Clow = float(inst.m.min()) * Etot        # C* >= min MEF * E_tot (lam = 0)
    return dict(
        excess=G / Cs, lemma_rhs=lemma / Cs, lemma_holds=bool(G <= lemma + 1e-9 * Cs),
        D_over_E=D / Etot, osc_w_A=osc(w, A), osc_w_T=osc(w),
        Q_over_C=Q / Cs,
        bound_instance=inst_bound / Cs, bound_instance_holds=bool(G <= inst_bound + 1e-9 * Cs),
        bound_noplanner=noplanner / Cs,
        bound_exante=exante / Clow,
        classical=float(inst.poa_bound()) - 1.0,
        gap_per_MWh=G / Etot)


def static_terms(inst, xs_pl, Cne, e):
    """Measured closure of the static rule on m + e, and its bounds."""
    xst = signal_static(inst, inst.m + e)
    yst, ys = xst.sum(0), xs_pl.sum(0)
    Etot = float(ys.sum())
    Cs = inst.social(xs_pl)
    Cst = inst.social(xst)
    G = Cne - Cs
    lemma = float(-np.sum(e * (yst - ys)) + 2 * np.sum(inst.b * yst * (yst - ys)))
    A = (yst > TOL * Etot) | (ys > TOL * Etot)
    D = 0.5 * float(np.abs(yst - ys).sum())
    cong = 2 * float(np.sum(inst.b * yst * (yst - ys)))
    b_inst = osc(e, A) * D + cong
    b_exante = osc(e) * Etot + 2 * float(np.sum(inst.b * yst ** 2))
    return dict(closed=(Cne - Cst) / G,
                lemma_holds=bool(Cst - Cs <= lemma + 1e-9 * Cs),
                closed_lb_lemma=1 - lemma / G,
                closed_lb_instance=1 - b_inst / G,
                closed_lb_exante=1 - b_exante / G,
                osc_e=osc(e), D_over_E=D / Etot)


def summ(rows, f):
    v = np.array([r[f] for r in rows], float)
    return dict(mean=float(v.mean()), min=float(v.min()), max=float(v.max()))


def run_region(reg, ba):
    t0 = time.time()
    a, m, b, dm = prof(reg, ba)
    w = m - a
    nash, noise = [], {s: [] for s in SIGMAS}
    for seed in range(max(SEEDS_NE, SEEDS_NOISE)):
        inst = E9.build(a, m, b, dm, TODAY, seed)
        xs, Cs, cert, how = planner_certified(inst)
        xne = potential_jacobi(inst)[0]
        Cne = inst.social(xne)
        if seed < SEEDS_NE:
            nash.append(nash_terms(inst, xne, xs))
        if seed < SEEDS_NOISE:
            rng = np.random.default_rng(20_000 + seed)     # R1b's draws
            for sg in SIGMAS:
                for _ in range(NOISE_DRAWS):
                    e = m * sg * rng.standard_normal(m.size)
                    noise[sg].append(static_terms(inst, xs, Cne, e))
        print(f"  {NICE[ba]} seed {seed} ({time.time()-t0:.0f}s)", flush=True)
    out = dict(
        profile=dict(osc_w_all_hours=osc(w), w_min=float(w.min()),
                     w_max=float(w.max()), mef_min=float(m.min()),
                     mef_max=float(m.max()),
                     exante_wedge_term=osc(w) / float(m.min())),
        nash={f: summ(nash, f) for f in nash[0] if f not in
              ("lemma_holds", "bound_instance_holds")},
        nash_lemma_holds=all(r["lemma_holds"] for r in nash),
        nash_instance_bound_holds=all(r["bound_instance_holds"] for r in nash),
        static_noise={str(s): {f: summ(rows, f) for f in rows[0]
                               if f != "lemma_holds"}
                      for s, rows in noise.items()},
        static_lemma_holds=all(r["lemma_holds"] for rows in noise.values()
                               for r in rows))
    N = out["nash"]
    print(f"\n  {NICE[ba]}: realised excess {100*N['excess']['mean']:.2f}% | "
          f"spread bound (instance) {100*N['bound_instance']['mean']:.1f}% | "
          f"no planner {100*N['bound_noplanner']['mean']:.1f}% | ex ante "
          f"{100*N['bound_exante']['mean']:.1f}% | classical "
          f"{100*N['classical']['mean']:.0f}% | lemma holds "
          f"{out['nash_lemma_holds']} | D/E {N['D_over_E']['mean']:.2f}",
          flush=True)
    for s in SIGMAS:
        S = out["static_noise"][str(s)]
        print(f"    noise {100*s:4.0f}%: closed {100*S['closed']['mean']:7.1f}% "
              f"| lower bounds: lemma {100*S['closed_lb_lemma']['mean']:7.1f}% "
              f"instance {100*S['closed_lb_instance']['mean']:8.1f}% "
              f"ex ante {100*S['closed_lb_exante']['mean']:9.1f}%", flush=True)
    return out


def main():
    reg = regions()
    want = [x for x in sys.argv[1:] if x in BAS] or BAS
    res = {}
    for ba in want:
        res[ba] = run_region(reg, ba)
    save("R12_spread_bound.json",
         {"provenance": "THM (derivation, AI-assisted) checked on "
                        "REPLAY-GRID / SIM-WORKLOAD instances, today's share",
          "share": TODAY, "seeds_nash": SEEDS_NE, "seeds_noise": SEEDS_NOISE,
          "sigmas": SIGMAS, "noise_draws": NOISE_DRAWS, "results": res})


if __name__ == "__main__":
    main()
