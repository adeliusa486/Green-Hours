"""Recompute the E10 section C runs that the old QP solver got wrong.

Usage:  python scripts/rerun_E10_cases.py        then  python scripts/relabel_E10.py

gh.core.solve_sep_qp had two faults (see its docstring and
_waterfill_level's): a wrong segment at breakpoint ties, and a staircase
routine that could stop short of the optimum.  experiments/_probe_qp_fix.py
replays a sample of up to 3,000 best-response calls per E10 instance through
the old and the fixed solver.  It flagged 12 of the 93 instances, all in
section C, and none in sections A, B, C2 or D:

    beta scale 1e-09, beta scale 1e-06    near-linear costs (6 runs)
    capacity tight (cap 0.05), seeds 1-2  20 full slots carry exactly E
    capacity loose (cap 1.0)              one slot can carry all of E (3 runs)
    beta scale 0.001, seed 2              19 calls differ by at most 1.2e-9
                                          of E, with the same cost

This script reruns those five cases, 3 seeds each (n = 8), with the code of
E10_convergence.main(), section C.  That covers capacity tight seed 0 too:
the probe's sample showed no difference there, yet its recomputed stop round
moved from 119 to 87.  So the probe can miss a rare difference, and the stop
round of a lagged run reacts to them.  The script replaces the records in
results/E10.json, recomputes the section C counts in its summary, and notes
what it changed under "recomputed".  The file as it was is kept once, in
results/logs/E10_before_solver_fix.json.  The other section C records were
not recomputed: a full rerun takes hours (the n = 128 planner values) and
could move some stop rounds, though not values, by small amounts.

Provenance: written with AI assistance for the IJCAI-27 revision.
"""
import datetime
import json
import os
import shutil
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
RES = os.path.join(HERE, "..", "results")
sys.path.insert(0, os.path.join(HERE, "..", "src"))
sys.path.insert(0, os.path.join(HERE, "..", "experiments"))

import E10_convergence as E10                                    # noqa: E402
import gh.baselines as B                                         # noqa: E402

T = E10.T
CASES = [("beta scale 1e-09", dict(beta_scale=1e-9)),
         ("beta scale 1e-06", dict(beta_scale=1e-6)),
         ("capacity tight (cap 0.05)", dict(cap=0.05)),
         ("capacity loose (cap 1.0)", dict(cap=1.0)),
         ("beta scale 0.001", dict(beta_scale=1e-3))]
BAD = ("DIVERGED", "ERROR", "INFEASIBLE")
ORDER = {"DIVERGED": 0, "ERROR": 1, "INFEASIBLE": 2, "STALLED": 3,
         "SLOW": 4, "CAP_NEAR_OPT": 5, "CONVERGED": 6}


def run_case(lab, kw):
    """Section C of E10_convergence.main(), for one case."""
    n = kw.get("n", 8)
    gamma = 1.8 / n
    recs = []
    for s in range(3):
        inst = E10.rand_instance(np.random.default_rng(1000 + s), **kw)
        Cs = B.planner_value(inst)
        r = E10.shade_trace(inst, gamma, K=6000)
        st, ratio, ok = E10.classify(inst, r, Cs)
        mg = E10.max_gain(inst, r["x"],
                          lambda i, sv: inst.m + 2.0 * inst.b * sv
                          + inst.lam[i] * inst.psi[i])
        recs.append(dict(case=lab, n=inst.n, gamma=gamma, seed=s,
                         status=st, rounds=r["rounds"], ratio=ratio,
                         max_gain_rel=float(mg / max(abs(Cs), 1e-300)),
                         ok=bool(ok)))
    return recs


def main():
    path = os.path.join(RES, "E10.json")
    keep = os.path.join(RES, "logs", "E10_before_solver_fix.json")
    if not os.path.exists(keep):
        os.makedirs(os.path.dirname(keep), exist_ok=True)
        shutil.copyfile(path, keep)
    d = json.load(open(path))
    for lab, kw in CASES:
        new = run_case(lab, kw)
        for rec in new:
            idx = [i for i, r in enumerate(d["C"])
                   if r["case"] == lab and r["seed"] == rec["seed"]]
            assert len(idx) == 1, (lab, rec["seed"])
            old = d["C"][idx[0]]
            d["C"][idx[0]] = rec
            print(f"{lab:28s} s{rec['seed']}: {old['status']:>12s} "
                  f"{old['rounds']:5d} {old['ratio']:.12f}  ->  "
                  f"{rec['status']:>12s} {rec['rounds']:5d} "
                  f"{rec['ratio']:.12f}", flush=True)
    by_case = {}
    for r in d["C"]:
        by_case.setdefault(r["case"], []).append(r)
    d["summary"]["n_divergences"] = sum(
        any(r["status"] in BAD for r in rs) for rs in by_case.values())
    d["summary"]["n_not_converged"] = sum(
        not min(rs, key=lambda r: ORDER.get(r["status"], 9)).get("ok", False)
        for rs in by_case.values())
    d["recomputed"] = dict(
        date=datetime.date.today().isoformat(),
        cases=[lab for lab, _ in CASES],
        reason=("gh.core.solve_sep_qp fixed (breakpoint ties, staircase "
                "decomposition); the replay probe flagged these section C "
                "cases and no others"),
        script="scripts/rerun_E10_cases.py",
        previous="results/logs/E10_before_solver_fix.json")
    json.dump(d, open(path, "w"), indent=2)
    print("summary:", {k: d["summary"][k]
                       for k in ("n_divergences", "n_not_converged")})
    print("wrote results/E10.json")


if __name__ == "__main__":
    main()
