"""R5 -- SHADE's convergence: the published variant against the provable one.

Provenance: written with AI assistance for the IJCAI-27 revision.

The published SHADE damps the broadcast aggregate (E3_main.shade, E10).  Its
stability condition is local.  With E10's corrected labels and the fixed QP
solver (all of E10 recomputed, see scripts/rerun_E10_section_C.py), at the
paper's gamma = 1.8/n all 69 adversarial runs of E10 section C converge, but
only after about 11n rounds, and above gamma = 2/n 19 of 57 runs in sections
A and B do not converge.
gh.shade_jacobi moves the damping
onto the operators' commitments, which makes the iteration a descent method on
the social cost with a global convergence guarantee (see that module).

R5 measures, on the same instances:
  * lagged SHADE, gamma = 1.8/n (E3's default)               [published]
  * commitment-damped SHADE with exact line search            [new, provable]
  * commitment-damped SHADE with the fixed step 1/n           [new, provable]
  * sequential (Gauss-Seidel) SHADE                           [comparison
    only: it reveals each operator's move, and costs n aggregation rounds
    per sweep]
on two families: E10's random instances (the generator and seeds of E10's
section A, so the lagged rows can be compared with results/E10.json) and the
calibrated instances of Table 1.  Reported: rounds to reach C/C* - 1 below
1e-4, 1e-6 and 1e-8, whether the cap was hit, the final ratio, the
Frank-Wolfe certificate, and the worst violation of the descent inequality the
proof rests on (it must be <= 0 up to rounding).

A last block adds Gaussian noise to the broadcast (the differential-privacy
variant) and reports how close the line-search variant gets: the guarantee
does not cover noise, and the numbers say what happens instead.

A further block rebuilds E10 section C's 69 adversarial instances and runs
the line-search variant on each, paired with E10's stored lagged result.
scripts/rerun_E10_section_C.py recomputes all of them with the fixed QP
solver, and scripts/rerun_R5_blocks.py the random and calibrated blocks, one
instance per process.

Run:  python experiments/R5_convergence.py [random|calibrated|noise|adversarial ...]
"""
import sys
import time

import numpy as np

from rev_common import BAS, NICE, TODAY, regions, prof, save
import E3_main
import E9_threshold as E9
import E10_convergence as E10
import gh.baselines as B
from gh.shade_jacobi import shade_jacobi, shade_gauss_seidel, fw_gap

TARGETS = (1e-4, 1e-6, 1e-8)
K_LAGGED = 4000
K_LINE = 2000
K_FIXED = 4000
K_GS = 2000
NOISE_K_LINE = 300
NOISE_K_FIXED = 600
NOISE_TAIL = 100


def lagged(inst, Cs, gamma, K):
    """E3_main.shade, instrumented for rounds-to-target."""
    n = inst.n
    x = inst.feasible_start()
    yhat = x.sum(0).copy()
    prev = yhat.copy()
    prevC = inst.social(x)
    hit = {t: None for t in TARGETS}
    flat, rounds, capped = 0, K, True
    from gh.core import solve_sep_qp
    for k in range(1, K + 1):
        for i in range(n):
            ymi = yhat - x[i]
            q = inst.m + 2.0 * inst.b * ymi + inst.lam[i] * inst.psi[i]
            x[i] = solve_sep_qp(q, inst.b, inst.X[i])
        y = x.sum(0)
        yhat = np.maximum(prev + gamma * (y - prev), 0.0)
        dy = float(np.max(np.abs(yhat - prev))) / max(1.0, float(np.max(yhat)))
        prev = yhat
        cur = inst.social(x)
        for t in hit:
            if hit[t] is None and cur / Cs - 1.0 <= t:
                hit[t] = k
        dC = abs(prevC - cur) / max(1.0, abs(prevC))
        prevC = cur
        if dC <= 1e-12 and dy <= 1e-9:
            flat += 1
            if flat >= 5:
                rounds, capped = k, False
                break
        else:
            flat = 0
    return dict(x=x, rounds=rounds, hit_cap=capped, rounds_to=hit)


def run_all(inst, Cs, label, with_lagged=True):
    rec = {"label": label, "n": inst.n}
    variants = []
    if with_lagged:
        variants.append(("lagged_1.8/n",
                         lambda: lagged(inst, Cs, 1.8 / inst.n, K_LAGGED)))
    variants += [
        ("jacobi_line", lambda: shade_jacobi(inst, step="line", K=K_LINE,
                                             Cstar=Cs, targets=TARGETS)),
        ("jacobi_fixed_1/n", lambda: shade_jacobi(inst, step="fixed",
                                                  K=K_FIXED, Cstar=Cs,
                                                  targets=TARGETS)),
        ("gauss_seidel", lambda: shade_gauss_seidel(inst, K=K_GS, Cstar=Cs,
                                                    targets=TARGETS)),
    ]
    for name, f in variants:
        t = time.time()
        r = f()
        x = r["x"]
        rec[name] = dict(
            rounds=r["rounds"], hit_cap=r["hit_cap"],
            rounds_to={str(k): v for k, v in r["rounds_to"].items()},
            ratio=inst.social(x) / Cs,
            fw_gap_rel=fw_gap(inst, x) / Cs,
            worst_descent_violation=r.get("worst_descent_violation"),
            aggregation_rounds=(r["rounds"] * inst.n if name == "gauss_seidel"
                                else 2 * r["rounds"] if name == "jacobi_line"
                                else r["rounds"]),
            seconds=time.time() - t)
        print(f"    {label:28s} {name:18s} rounds {r['rounds']:5d} "
              f"cap {str(r['hit_cap']):5s} to1e-6 "
              f"{str(r['rounds_to'].get(1e-6)):>5s} ratio-1 "
              f"{inst.social(x)/Cs-1:9.2e} fw {rec[name]['fw_gap_rel']:8.1e}"
              f" viol {rec[name]['worst_descent_violation']}", flush=True)
    return rec


def block_random():
    out = []
    print("=== random instances (E10 section A generator and seeds) ===")
    for n in (2, 4, 8, 16, 32, 64):
        inst = E10.rand_instance(np.random.default_rng(100 + n), n=n)
        Cs = B.planner_value(inst)
        out.append(run_all(inst, Cs, f"random n={n}"))
    return out


def block_calibrated(reg):
    out = []
    print("=== calibrated instances (Table 1 generator, today's share) ===")
    for ba in BAS:
        a, m, b, dm = prof(reg, ba)
        for n in (8, 32, 64):
            inst = E9.build(a, m, b, dm, TODAY, 0, n=n)
            Cs = B.planner_value(inst)
            out.append(dict(region=ba, **run_all(
                inst, Cs, f"{NICE[ba]} n={n}", with_lagged=(n <= 32))))
    return out


def block_noise(reg):
    """Noisy broadcast: not covered by the guarantee.

    Every published aggregate carries Gaussian noise with standard deviation
    rho * max_t y*_t, the line search's aggregates included.  The runs take a
    fixed number of rounds (no early stop, see shade_jacobi) and report the
    excess over the planner over the last NOISE_TAIL rounds."""
    out = []
    print("=== noisy broadcast (not covered by the guarantee) ===")
    for ba in BAS:
        a, m, b, dm = prof(reg, ba)
        inst = E9.build(a, m, b, dm, TODAY, 0)
        Cs = B.planner_value(inst)
        ystar = B._planner_fast(inst).sum(0)
        scale = float(np.max(ystar))
        for step, K in (("line", NOISE_K_LINE), ("fixed", NOISE_K_FIXED)):
            for rho in (1e-3, 1e-2, 1e-1):
                rng = np.random.default_rng(7)
                r = shade_jacobi(inst, step=step, K=K, noise=rho * scale,
                                 rng=rng, check_descent=False)
                tr = np.asarray(r["trace"]) / Cs - 1.0
                tail = tr[-NOISE_TAIL:]
                rec = dict(region=ba, step=step, rho=rho,
                           noise_sd_MWh=rho * scale, rounds=len(tr) - 1,
                           final_excess=float(tr[-1]),
                           mean_excess_tail=float(np.mean(tail)),
                           median_excess_tail=float(np.median(tail)),
                           max_excess_tail=float(np.max(tail)),
                           tail_rounds=NOISE_TAIL,
                           fw_gap_rel_final=float(fw_gap(inst, r["x"]) / Cs))
                out.append(rec)
                print(f"    {NICE[ba]} {step:5s} noise sd = {rho:g} x max y*: "
                      f"excess over planner, last {NOISE_TAIL} of {K} rounds: "
                      f"mean {rec['mean_excess_tail']:.2e}, max "
                      f"{rec['max_excess_tail']:.2e}", flush=True)
    return out


def block_adversarial(only=None):
    """E10 section C's adversarial regimes, rebuilt exactly (same generator,
    cases, seeds 1000-1002), with the line-search variant run on each.

    The lagged variant's result for the same instance is read from
    results/E10_relabelled.json (E10 ran it at gamma = 1.8/n with a 6000-round
    cap), so each record pairs the two on one instance.  The case list mirrors
    E10_convergence.py, section C.  `only`, a list of case labels, restricts
    the run to those cases."""
    import json
    import os
    T = E10.T
    cases = [(f"n = {n}", dict(n=n)) for n in (1, 2, 3, 4, 8, 16, 32, 64, 128)]
    cases += [(f"beta scale {bs:g}", dict(beta_scale=bs))
              for bs in (1e-9, 1e-6, 1e-3, 1.0, 1e2, 1e4)]
    cases += [
        ("identical agents", dict(het=1e-6)),
        ("extreme heterogeneity (sd 2.5)", dict(het=2.5)),
        ("capacity tight (cap 0.05)", dict(cap=0.05)),
        ("capacity at the feasibility edge", dict(cap=1.0 / T + 1e-6)),
        ("capacity loose (cap 1.0)", dict(cap=1.0)),
        ("deadlines tight (1-2 h)", dict(slack=(1.0, 2.0))),
        ("deadlines very loose (23-24 h)", dict(slack=(23.0, 24.0))),
        ("flat beta", dict(flat_beta=True)),
    ]
    rel = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..",
                       "results", "E10_relabelled.json")
    lag = {}
    if os.path.exists(rel):
        with open(rel, encoding="utf-8") as f:
            for r in json.load(f)["sections"]["C"]["records"]:
                lag[(r["case"], r["seed"])] = r
    out = []
    print("=== E10 section C instances: line search against the stored "
          "lagged runs ===")
    for lab, kw in cases:
        if only is not None and lab not in only:
            continue
        for s in range(3):
            inst = E10.rand_instance(np.random.default_rng(1000 + s), **kw)
            Cs = B.planner_value(inst)
            t = time.time()
            r = shade_jacobi(inst, step="line", K=K_LINE, Cstar=Cs,
                             targets=TARGETS)
            lg = lag.get((lab, s), {})
            rec = dict(case=lab, seed=s, n=inst.n,
                       line=dict(rounds=r["rounds"], hit_cap=r["hit_cap"],
                                 rounds_to={str(k): v for k, v in
                                            r["rounds_to"].items()},
                                 ratio=inst.social(r["x"]) / Cs,
                                 fw_gap_rel=fw_gap(inst, r["x"]) / max(abs(Cs),
                                                                     1e-300),
                                 worst_descent_violation=r[
                                     "worst_descent_violation"],
                                 seconds=time.time() - t),
                       lagged_E10=dict(status=lg.get("status_corrected"),
                                       rounds=lg.get("rounds"),
                                       ratio=lg.get("ratio")))
            out.append(rec)
            print(f"    {lab:34s} s{s} n={inst.n:3d} line: rounds "
                  f"{r['rounds']:4d} cap {str(r['hit_cap']):5s} to1e-6 "
                  f"{str(r['rounds_to'].get(1e-6)):>5s} ratio-1 "
                  f"{rec['line']['ratio']-1:9.2e} | lagged (E10): "
                  f"{lg.get('status_corrected')} {lg.get('rounds')}",
                  flush=True)
    return out


def main():
    want = sys.argv[1:] or ["random", "calibrated", "noise", "adversarial"]
    reg = regions()
    for w in want:
        t0 = time.time()
        if w == "random":
            res = block_random()
        elif w == "calibrated":
            res = block_calibrated(reg)
        elif w == "noise":
            res = block_noise(reg)
        elif w == "adversarial":
            res = block_adversarial()
        else:
            continue
        save(f"R5_convergence_{w}.json",
             {"provenance": "SIM (random) / REPLAY-GRID (calibrated, noise)",
              "targets": TARGETS, "caps": dict(lagged=K_LAGGED, line=K_LINE,
                                               fixed=K_FIXED, gs=K_GS,
                                               noise_line=NOISE_K_LINE,
                                               noise_fixed=NOISE_K_FIXED,
                                               noise_tail=NOISE_TAIL),
              "seconds": time.time() - t0, "records": res})


if __name__ == "__main__":
    main()
