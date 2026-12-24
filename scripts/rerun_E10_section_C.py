"""Recompute E10 sections A, B and C, and R5's adversarial records, with the fixed QP solver.

Usage:
    python scripts/rerun_E10_section_C.py list            # the 69 C jobs
    python scripts/rerun_E10_section_C.py part CASE SEED  # one C job
    python scripts/rerun_E10_section_C.py listAB          # the 82 A and B jobs
    python scripts/rerun_E10_section_C.py partA N_IDX G_IDX
    python scripts/rerun_E10_section_C.py partB N_IDX G_IDX
    python scripts/rerun_E10_section_C.py merge           # parts -> results

Sections A (gamma swept past 2/n, n = 2 to 64, cap 4,000 rounds) and B
(rounds against gamma, n = 8 and 32) are recomputed the same way, one
(n, gamma) per job, with the code of E10_convergence.main().  Their planner
value follows the same rule as section C.

`part` takes the case index (0-22, in E10's order) and the seed (0-2) and
writes results/E10_C_parts/C<case>_s<seed>.json.  The jobs are independent,
so they can run in parallel.  `merge` puts every recomputed record into
results/E10.json and results/R5_convergence_adversarial.json, runs
scripts/relabel_E10.py, and refreshes R5's pairing with the lagged runs.

Why all of section C.  scripts/rerun_E10_cases.py recomputed only the cases
the replay probe flagged.  Its last case, beta scale 1e-3, showed that the
probe's sample misses changes that matter: seed 0 was not flagged at all, yet
it stopped at the 6,000-round cap with the old solver and converges in 94
rounds with the fixed one.  E10's stop rule (cost change below 1e-13 and
aggregate change below 1e-11 for five rounds) reacts to rounding-level
errors in the best responses, so any section C cap stop could be the old
solver's doing.

What is the same as E10_convergence.main(), section C: the instances
(rand_instance with seed 1000 + s), gamma = 1.8/n, K = 6000, shade_trace,
classify and the max-gain check.  And as R5_convergence.block_adversarial:
shade_jacobi with line search, K_LINE and TARGETS.  What differs: the
planner value for n >= 64 comes from rev_common.planner_certified (accepted
at a Frank-Wolfe certificate of 1e-9 of the cost) instead of the cyclic
planner, which takes hours at n = 128.  The planner value enters only the
"within 1e-6" judgement and the reported ratio, never the stop round.  Each
record says which planner it used.

Provenance: written with AI assistance for the IJCAI-27 revision.
"""
import datetime
import glob
import json
import os
import shutil
import subprocess
import sys
import time

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
RES = os.path.join(HERE, "..", "results")
PARTS = os.path.join(RES, "E10_C_parts")
sys.path.insert(0, os.path.join(HERE, "..", "src"))
sys.path.insert(0, os.path.join(HERE, "..", "experiments"))

import E10_convergence as E10                                    # noqa: E402
import R5_convergence as R5                                      # noqa: E402
import gh.baselines as B                                         # noqa: E402
from gh.shade_jacobi import shade_jacobi, fw_gap                 # noqa: E402
from rev_common import planner_certified                         # noqa: E402

T = E10.T
CASES = [(f"n = {n}", dict(n=n)) for n in (1, 2, 3, 4, 8, 16, 32, 64, 128)]
CASES += [(f"beta scale {bs:g}", dict(beta_scale=bs))
          for bs in (1e-9, 1e-6, 1e-3, 1.0, 1e2, 1e4)]
CASES += [
    ("identical agents", dict(het=1e-6)),
    ("extreme heterogeneity (sd 2.5)", dict(het=2.5)),
    ("capacity tight (cap 0.05)", dict(cap=0.05)),
    ("capacity at the feasibility edge", dict(cap=1.0 / T + 1e-6)),
    ("capacity loose (cap 1.0)", dict(cap=1.0)),
    ("deadlines tight (1-2 h)", dict(slack=(1.0, 2.0))),
    ("deadlines very loose (23-24 h)", dict(slack=(23.0, 24.0))),
    ("flat beta", dict(flat_beta=True)),
]
BAD = ("DIVERGED", "ERROR", "INFEASIBLE")
ORDER = {"DIVERGED": 0, "ERROR": 1, "INFEASIBLE": 2, "STALLED": 3,
         "SLOW": 4, "CAP_NEAR_OPT": 5, "CONVERGED": 6}


def part(ci, s):
    lab, kw = CASES[ci]
    n = kw.get("n", 8)
    gamma = 1.8 / n
    inst = E10.rand_instance(np.random.default_rng(1000 + s), **kw)
    t0 = time.time()
    if inst.n <= 32:
        Cs, pm, pc = B.planner_value(inst), "planner_bcd", None
    else:
        _, Cs, pc, pm = planner_certified(inst, tol=1e-9)
    r = E10.shade_trace(inst, gamma, K=6000)
    st, ratio, ok = E10.classify(inst, r, Cs)
    mg = E10.max_gain(inst, r["x"],
                      lambda i, sv: inst.m + 2.0 * inst.b * sv
                      + inst.lam[i] * inst.psi[i])
    e10 = dict(case=lab, n=inst.n, gamma=gamma, seed=s, status=st,
               rounds=r["rounds"], ratio=ratio,
               max_gain_rel=float(mg / max(abs(Cs), 1e-300)), ok=bool(ok),
               planner=pm, planner_certificate=pc)
    t1 = time.time()
    rl = shade_jacobi(inst, step="line", K=R5.K_LINE, Cstar=Cs,
                      targets=R5.TARGETS)
    r5 = dict(case=lab, seed=s, n=inst.n,
              line=dict(rounds=rl["rounds"], hit_cap=rl["hit_cap"],
                        rounds_to={str(k): v for k, v in
                                   rl["rounds_to"].items()},
                        ratio=inst.social(rl["x"]) / Cs,
                        fw_gap_rel=fw_gap(inst, rl["x"]) / max(abs(Cs),
                                                               1e-300),
                        worst_descent_violation=rl["worst_descent_violation"],
                        seconds=time.time() - t1),
              planner=pm)
    os.makedirs(PARTS, exist_ok=True)
    json.dump(dict(E10=e10, R5=r5, seconds=time.time() - t0),
              open(os.path.join(PARTS, f"C{ci:02d}_s{s}.json"), "w"),
              indent=1, default=float)
    print(f"{lab:34s} s{s} n={inst.n:3d}: lagged {st:>12s} {r['rounds']:5d} "
          f"ratio-1 {ratio - 1:9.2e} | line {rl['rounds']:4d} rounds | "
          f"{time.time() - t0:.0f}s", flush=True)


A_NS = (2, 4, 8, 16, 32, 64)
B_NS = (8, 32)


def _a_gammas(n):
    gs = (0.05, 2.0 / n, E10.gamma_star(n), 0.5, 0.9, 1.0, 1.3, 1.7,
          1.95, 2.05, 2.5)
    return [g for g in gs if 0 < g <= 3.0]


def _b_gammas(n):
    return [0.1 / n, 0.5 / n, 1.0 / n, 1.8 / n, 0.25, 0.5, 0.9, 1.0]


def _planner(inst):
    if inst.n <= 32:
        return B.planner_value(inst), "planner_bcd", None
    _, Cs, pc, pm = planner_certified(inst, tol=1e-9)
    return Cs, pm, pc


def part_a(ni, gi):
    n = A_NS[ni]
    g = float(_a_gammas(n)[gi])
    inst = E10.rand_instance(np.random.default_rng(100 + n), n=n)
    t0 = time.time()
    Cs, pm, pc = _planner(inst)
    base = E10.shade_trace(inst, min(1.8 / n, 0.9))
    ifrac = E10.interior_fraction(inst, base["x"])
    r = E10.shade_trace(inst, g)
    st, ratio, ok = E10.classify(inst, r, Cs)
    rec = dict(n=n, gamma=g, status=st, rounds=r["rounds"], ratio=ratio,
               rate_obs=E10.observed_rate(r["hist"]),
               rate_one_minus_gamma=abs(1.0 - g),
               rate_interior_pred=E10.rate_pred_interior(g, n),
               interior_fraction=ifrac, planner=pm, planner_certificate=pc)
    os.makedirs(PARTS, exist_ok=True)
    json.dump(dict(A=rec, order=(ni, gi)),
              open(os.path.join(PARTS, f"A{ni}_{gi:02d}.json"), "w"),
              indent=1, default=float)
    print(f"A n={n:3d} gamma={g:.4f}: {st:>12s} {r['rounds']:5d} | "
          f"{time.time() - t0:.0f}s", flush=True)


def part_b(ni, gi):
    n = B_NS[ni]
    g = float(_b_gammas(n)[gi])
    inst = E10.rand_instance(np.random.default_rng(7), n=n)
    t0 = time.time()
    Cs, pm, pc = _planner(inst)
    r = E10.shade_trace(inst, g)
    st, ratio, ok = E10.classify(inst, r, Cs)
    rec = dict(n=n, gamma=g, status=st, rounds=r["rounds"], ratio=ratio,
               rate_obs=E10.observed_rate(r["hist"]), planner=pm,
               planner_certificate=pc)
    os.makedirs(PARTS, exist_ok=True)
    json.dump(dict(B=rec, order=(ni, gi)),
              open(os.path.join(PARTS, f"B{ni}_{gi:02d}.json"), "w"),
              indent=1, default=float)
    print(f"B n={n:3d} gamma={g:.4f}: {st:>12s} {r['rounds']:5d} | "
          f"{time.time() - t0:.0f}s", flush=True)


def _merge_ab(d, prev):
    """Replace sections A and B by the recomputed records, if all are there.
    Returns a list of change descriptions (empty when not recomputed)."""
    fa = sorted(glob.glob(os.path.join(PARTS, "A*_*.json")))
    fb = sorted(glob.glob(os.path.join(PARTS, "B*_*.json")))
    na = sum(len(_a_gammas(n)) for n in A_NS)
    nb = sum(len(_b_gammas(n)) for n in B_NS)
    if not fa and not fb:
        return []
    if len(fa) != na or len(fb) != nb:
        raise SystemExit(f"A/B parts incomplete: {len(fa)}/{na}, "
                         f"{len(fb)}/{nb}")
    changed = []
    for sec, files in (("A", fa), ("B", fb)):
        new = [json.load(open(f)) for f in files]
        new.sort(key=lambda x: tuple(x["order"]))
        new = [x[sec] for x in new]
        old = prev[sec]
        if len(old) != len(new):
            raise SystemExit(f"section {sec}: {len(old)} old records, "
                             f"{len(new)} new")
        for o, nrec in zip(old, new):
            if o["n"] != nrec["n"] or abs(o["gamma"] - nrec["gamma"]) > 1e-12:
                raise SystemExit(f"section {sec}: record order differs")
            if (o["status"], o["rounds"]) != (nrec["status"],
                                              nrec["rounds"]):
                changed.append(f"{sec} n={o['n']} gamma={o['gamma']:.4f}: "
                               f"{o['status']} {o['rounds']} -> "
                               f"{nrec['status']} {nrec['rounds']}")
        d[sec] = new
    ms = {}
    for r in d["A"]:
        if r["status"] != "DIVERGED":
            ms[str(r["n"])] = max(ms.get(str(r["n"]), 0.0), r["gamma"])
    d["max_gamma_without_divergence"] = ms
    return changed



def merge():
    parts = {}
    for f in glob.glob(os.path.join(PARTS, "C*_s*.json")):
        d = json.load(open(f))
        parts[(d["E10"]["case"], d["E10"]["seed"])] = d
    want = [(lab, s) for lab, _ in CASES for s in range(3)]
    missing = [k for k in want if k not in parts]
    if missing:
        raise SystemExit(f"missing parts: {missing}")

    path = os.path.join(RES, "E10.json")
    keep = os.path.join(RES, "logs", "E10_before_solver_fix.json")
    if not os.path.exists(keep):
        shutil.copyfile(path, keep)
    d = json.load(open(path))
    prev = json.load(open(keep))          # the file before any solver fix
    prevC = {(r["case"], r["seed"]): r for r in prev["C"]}
    changed = []
    for i, r in enumerate(d["C"]):
        new = parts[(r["case"], r["seed"])]["E10"]
        o = prevC[(r["case"], r["seed"])]
        if (o.get("status"), o.get("rounds")) != (new["status"],
                                                   new["rounds"]):
            changed.append(f"{r['case']} s{r['seed']}: {o.get('status')} "
                           f"{o.get('rounds')} -> {new['status']} "
                           f"{new['rounds']}")
        d["C"][i] = new
    by_case = {}
    for r in d["C"]:
        by_case.setdefault(r["case"], []).append(r)
    d["summary"]["n_divergences"] = sum(
        any(r["status"] in BAD for r in rs) for rs in by_case.values())
    d["summary"]["n_not_converged"] = sum(
        not min(rs, key=lambda r: ORDER.get(r["status"], 9)).get("ok", False)
        for rs in by_case.values())
    changed_ab = _merge_ab(d, prev)
    d["recomputed"] = dict(
        date=datetime.date.today().isoformat(),
        cases=("all of section C (23 cases, 69 runs)"
               + (", and sections A (66 runs) and B (16 runs)"
                  if glob.glob(os.path.join(PARTS, "A*_*.json")) else "")),
        reason=("gh.core.solve_sep_qp fixed (breakpoint ties, staircase "
                "decomposition); E10's stop rule reacts to rounding-level "
                "best-response errors, so every section C run was "
                "recomputed"),
        planner=("cyclic planner for n <= 32, rev_common.planner_certified "
                 "(Frank-Wolfe certificate <= 1e-9) for n >= 64"),
        script="scripts/rerun_E10_section_C.py",
        previous="results/logs/E10_before_solver_fix.json",
        changed_vs_previous_file=changed + changed_ab)
    json.dump(d, open(path, "w"), indent=2)
    print(f"E10.json: {len(changed)} section C and {len(changed_ab)} "
          f"section A/B records changed status or rounds")
    for c in changed + changed_ab:
        print("  ", c)

    subprocess.run([sys.executable, os.path.join(HERE, "relabel_E10.py")],
                   check=True)

    p5 = os.path.join(RES, "R5_convergence_adversarial.json")
    keep5 = os.path.join(RES, "logs",
                         "R5_convergence_adversarial_before_solver_fix.json")
    if not os.path.exists(keep5):
        shutil.copyfile(p5, keep5)
    d5 = json.load(open(p5))
    rel = json.load(open(os.path.join(RES, "E10_relabelled.json")))
    lag = {(r["case"], r["seed"]): r
           for r in rel["sections"]["C"]["records"]}
    for i, r in enumerate(d5["records"]):
        new = dict(parts[(r["case"], r["seed"])]["R5"])
        lg = lag[(r["case"], r["seed"])]
        new["lagged_E10"] = dict(status=lg.get("status_corrected"),
                                 rounds=lg.get("rounds"),
                                 ratio=lg.get("ratio"))
        d5["records"][i] = new
    d5["recomputed"] = dict(
        date=datetime.date.today().isoformat(),
        cases="all 69 records", script="scripts/rerun_E10_section_C.py",
        reason="gh.core.solve_sep_qp fixed; lagged pairing refreshed",
        previous="results/logs/R5_convergence_adversarial_before_solver_fix"
                 ".json")
    json.dump(d5, open(p5, "w"), indent=2)
    caps = sum(r["line"]["hit_cap"] for r in d5["records"])
    lagcap = sum(r["lagged_E10"]["status"] != "CONVERGED"
                 for r in d5["records"])
    print(f"R5 adversarial: line search cap stops {caps}/69, lagged cap "
          f"stops {lagcap}/69")


def main():
    if len(sys.argv) >= 2 and sys.argv[1] == "list":
        for ci in range(len(CASES)):
            for s in range(3):
                print(ci, s)
    elif len(sys.argv) >= 4 and sys.argv[1] == "part":
        part(int(sys.argv[2]), int(sys.argv[3]))
    elif len(sys.argv) >= 2 and sys.argv[1] == "listAB":
        for ni, n in enumerate(A_NS):
            for gi in range(len(_a_gammas(n))):
                print("A", ni, gi)
        for ni, n in enumerate(B_NS):
            for gi in range(len(_b_gammas(n))):
                print("B", ni, gi)
    elif len(sys.argv) >= 4 and sys.argv[1] == "partA":
        part_a(int(sys.argv[2]), int(sys.argv[3]))
    elif len(sys.argv) >= 4 and sys.argv[1] == "partB":
        part_b(int(sys.argv[2]), int(sys.argv[3]))
    elif len(sys.argv) >= 2 and sys.argv[1] == "merge":
        merge()
    else:
        raise SystemExit(__doc__)


if __name__ == "__main__":
    main()
