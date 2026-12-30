"""R5: rounds that each SHADE variant needs, on the same instances.

Variants
  lagged_1.8/n      the published total is damped, gamma = 1.8/n (E3's default)
  jacobi_line       the plans are damped, step by exact line search
  jacobi_fixed_1/n  the plans are damped, fixed step 1/n
  gauss_seidel      operators move one after another.  For comparison only: it
                    reveals each operator's move, and a sweep costs n
                    aggregation rounds
The two plan-damped variants are descent methods on the social cost with a
convergence guarantee (Proposition S2.2, gh.shade_jacobi).

Instances
  random       E10's random instances, n = 2 to 64
  calibrated   the instances of the main comparison, n = 8, 32, 64 per region
  adversarial  E10's 69 adversarial instances, line search only.  E10 has the
               lagged variant on them.
  noise        the calibrated instances with Gaussian noise on every published
               total, which the guarantee does not cover

Recorded per run: rounds until the iteration stops, rounds until C/C* - 1 is
below 1e-4, 1e-6 and 1e-8, whether the cap was hit, the final ratio, the
Frank-Wolfe certificate, and the worst violation of the descent inequality that
the proof rests on (at most 0 up to rounding).

Run:  python experiments/R5_convergence.py BLOCK [BLOCK ...]     serial
      python experiments/R5_convergence.py list BLOCK [...]      its jobs
      python experiments/R5_convergence.py part JOB...           one job
      python experiments/R5_convergence.py merge BLOCK [...]     parts -> result
with BLOCK one of random, calibrated, noise, adversarial.  Each block writes
results/R5_convergence_<block>.json.  The jobs are independent, so they can run
side by side.
"""
import json
import os
import sys
import time

import numpy as np

from rev_common import BAS, NICE, RES, TODAY, regions, prof, save
import E9_threshold as E9
import E10_convergence as E10
import gh.baselines as B
from gh.core import solve_sep_qp
from gh.shade_jacobi import shade_jacobi, shade_gauss_seidel, fw_gap

PARTS = os.path.join(RES, "R5_parts")
BLOCKS = ("random", "calibrated", "noise", "adversarial")
RANDOM_N = (2, 4, 8, 16, 32, 64)
CALIBRATED_N = (8, 32, 64)
NOISE_RHO = (1e-3, 1e-2, 1e-1)
TARGETS = (1e-4, 1e-6, 1e-8)
K_LAGGED = 4000
K_LINE = 2000
K_FIXED = 4000
K_GS = 2000
NOISE_K_LINE = 300
NOISE_K_FIXED = 600
NOISE_TAIL = 100


def lagged(inst, Cs, gamma, K):
    """E3_main.shade, with the round at which each target is reached."""
    n = inst.n
    x = inst.feasible_start()
    yhat = x.sum(0).copy()
    prev = yhat.copy()
    prevC = inst.social(x)
    hit = {t: None for t in TARGETS}
    flat, rounds, capped = 0, K, True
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


def run_random(n):
    inst = E10.rand_instance(np.random.default_rng(100 + n), n=n)
    return run_all(inst, B.planner_value(inst), f"random n={n}")


def run_calibrated(ba, n):
    a, m, b, dm = prof(regions(), ba)
    inst = E9.build(a, m, b, dm, TODAY, 0, n=n)
    return dict(region=ba, **run_all(inst, B.planner_value(inst),
                                     f"{NICE[ba]} n={n}",
                                     with_lagged=(n <= 32)))


def run_noise(ba, step, rho):
    """Every published total carries Gaussian noise with standard deviation
    rho * max_t y*_t, the line search's totals included.  The run takes a fixed
    number of rounds (no early stop, see shade_jacobi) and reports the excess
    over the planner over the last NOISE_TAIL rounds."""
    a, m, b, dm = prof(regions(), ba)
    inst = E9.build(a, m, b, dm, TODAY, 0)
    Cs = B.planner_value(inst)
    scale = float(np.max(B._planner_fast(inst).sum(0)))
    r = shade_jacobi(inst, step=step,
                     K=NOISE_K_LINE if step == "line" else NOISE_K_FIXED,
                     noise=rho * scale, rng=np.random.default_rng(7),
                     check_descent=False)
    tr = np.asarray(r["trace"]) / Cs - 1.0
    tail = tr[-NOISE_TAIL:]
    return dict(region=ba, step=step, rho=rho, noise_sd_MWh=rho * scale,
                rounds=len(tr) - 1, final_excess=float(tr[-1]),
                mean_excess_tail=float(np.mean(tail)),
                median_excess_tail=float(np.median(tail)),
                max_excess_tail=float(np.max(tail)), tail_rounds=NOISE_TAIL,
                fw_gap_rel_final=float(fw_gap(inst, r["x"]) / Cs))


def run_adversarial(case, seed):
    """The line-search variant on one of E10's adversarial instances."""
    lab, kw = E10.CASES[case]
    inst = E10.rand_instance(np.random.default_rng(1000 + seed), **kw)
    Cs, method, _ = E10.planner(inst)
    t = time.time()
    r = shade_jacobi(inst, step="line", K=K_LINE, Cstar=Cs, targets=TARGETS)
    return dict(case=lab, seed=seed, n=inst.n,
                line=dict(rounds=r["rounds"], hit_cap=r["hit_cap"],
                          rounds_to={str(k): v for k, v in
                                     r["rounds_to"].items()},
                          ratio=inst.social(r["x"]) / Cs,
                          fw_gap_rel=fw_gap(inst, r["x"]) / max(abs(Cs),
                                                                1e-300),
                          worst_descent_violation=r["worst_descent_violation"],
                          seconds=time.time() - t),
                planner=method)


def jobs(block):
    if block == "random":
        return [(block, n) for n in RANDOM_N]
    if block == "calibrated":
        return [(block, ba, n) for ba in BAS for n in CALIBRATED_N]
    if block == "noise":
        return [(block, ba, step, rho) for ba in BAS
                for step in ("line", "fixed") for rho in NOISE_RHO]
    return [(block, c, s) for c in range(len(E10.CASES)) for s in E10.SEEDS_C]


def run_job(job):
    f = {"random": run_random, "calibrated": run_calibrated,
         "noise": run_noise, "adversarial": run_adversarial}[job[0]]
    t = time.time()
    rec = f(*job[1:])
    print(" ".join(str(a) for a in job) + f": {time.time() - t:.0f}s",
          flush=True)
    return rec


def part_file(job):
    return os.path.join(PARTS, "_".join(str(a) for a in job) + ".json")


def write(block, records):
    save(f"R5_convergence_{block}.json",
         {"provenance": ("SIM" if block in ("random", "adversarial")
                         else "REPLAY-GRID / SIM-WORKLOAD"),
          "targets": TARGETS,
          "caps": dict(lagged=K_LAGGED, line=K_LINE, fixed=K_FIXED, gs=K_GS,
                       noise_line=NOISE_K_LINE, noise_fixed=NOISE_K_FIXED,
                       noise_tail=NOISE_TAIL),
          "records": records})


def main():
    args = sys.argv[1:]
    cmd = args[0] if args else ""
    if cmd == "list":
        for block in args[1:] or BLOCKS:
            for j in jobs(block):
                print(" ".join(str(a) for a in j))
    elif cmd == "part":
        job = next(j for j in jobs(args[1])
                   if [str(a) for a in j] == args[1:])
        rec = run_job(job)
        os.makedirs(PARTS, exist_ok=True)
        with open(part_file(job), "w") as f:
            json.dump(rec, f, indent=1, default=float)
    elif cmd == "merge":
        for block in args[1:] or BLOCKS:
            missing = [j for j in jobs(block)
                       if not os.path.exists(part_file(j))]
            if missing:
                raise SystemExit(f"{block}: {len(missing)} parts missing")
            write(block, [json.load(open(part_file(j))) for j in jobs(block)])
    elif cmd in BLOCKS:
        for block in args:
            write(block, [run_job(j) for j in jobs(block)])
    else:
        raise SystemExit(__doc__)


if __name__ == "__main__":
    main()
