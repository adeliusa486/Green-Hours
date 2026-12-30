"""R17: does it pay to submit a false plan under SHADE?

With s the others' load, m and a the marginal and average factor, b the slope, r the
plan that operator 0 submitted, x the energy it ran, and pi = m - a + b s, its
footprint is

  settled     sum_t x_t (a_t + b_t (s_t + x_t) + pi_t), the adder applied to the
              energy that was run.  This is the corrected cost, Eq. (12)
  unsettled   sum_t x_t (a_t + b_t (s_t + x_t)) + sum_t r_t pi_t, the adder applied to
              the submitted plan only
  average     sum_t x_t (a_t + b_t (s_t + x_t)), without the adder, for reference

Lie.  Operator 0 submits a plan packed into the slots that it finds cheapest, so that
the others move away, and then runs its best response.
Adder trick (unsettled only).  At the honest fixed point, operator 0 submits the
feasible plan with the smallest total adder and runs the honest one.

Bound (Proposition S2.3).  With x* the honest fixed point and
|v|_b = sqrt(sum_t b_t v_t^2), the settled gain is at most
2 |r|_b |r - x*_0|_b <= 2 sqrt(2) max_t b_t E_0^2.  Every run is checked against it.

Synthetic instances, T = 32, kappa_0 = 1 (gh.instances).

Run:  python experiments/R17_misreport.py <n>      one operator count, writes
                                                   results/R17_parts/n<n>.json
      python experiments/R17_misreport.py merge    joins the parts
The parts are independent, so they can run at the same time.
"""
import json
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "src"))

from gh.core import solve_sep_qp
from gh.instances import make_instance

NS = [2, 3, 4, 8, 16, 32]
T, SEEDS, KAPPA, KMAX, TOL = 32, 8, 1.0, 4000, 1e-9
RES = os.path.join(HERE, "..", "results")
PARTS = os.path.join(RES, "R17_parts")


def run(inst, manip=None):
    """SHADE with a damped broadcast, gamma = 1.8/n.  Returns schedules,
    submitted plans, broadcast, rounds, converged."""
    n = inst.n
    g = 1.8 / n
    x = inst.feasible_start()
    rep = x.copy()
    prev = rep.sum(0).copy()
    for k in range(1, KMAX + 1):
        for i in range(n):
            s = prev - rep[i]
            q = inst.m + 2.0 * inst.b * s + inst.lam[i] * inst.psi[i]
            x[i] = solve_sep_qp(q, inst.b, inst.X[i])
            if i == manip:
                w = inst.m + 2.0 * inst.b * s
                rep[i] = solve_sep_qp(w * 1e3, np.full(inst.T, 1e-3), inst.X[i])
            else:
                rep[i] = x[i]
        new = prev + g * (rep.sum(0) - prev)
        step = float(np.max(np.abs(new - prev)))
        prev = new
        if step <= TOL * inst.X[0].E:
            return x, rep, prev, k, True
    return x, rep, prev, KMAX, False


def footprints(inst, x, r):
    """Operator 0's footprint under each rule; r is the plan it submitted."""
    s = x.sum(0) - x[0]
    pi = inst.m - inst.a + inst.b * s
    base = float(x[0] @ (inst.a + inst.b * (s + x[0])))
    return dict(average=base, settled=base + float(x[0] @ pi),
                unsettled=base + float(r @ pi))


def one(n, seed):
    inst = make_instance(n=n, T=T, seed=seed, kappa=KAPPA, lam=0.0)
    xt, _, _, kt, ct = run(inst)
    xm, rm, _, km, cm = run(inst, manip=0)
    truth, lie = footprints(inst, xt, xt[0]), footprints(inst, xm, rm[0])
    pi = inst.m - inst.a + inst.b * (xt.sum(0) - xt[0])
    cheap = solve_sep_qp(pi * 1e3, np.full(inst.T, 1e-3), inst.X[0])
    nb = lambda v: float(np.sqrt(np.sum(inst.b * v * v)))
    row = dict(n=n, seed=seed, share=inst.X[0].E / sum(X.E for X in inst.X),
               rounds=[kt, km], converged=bool(ct and cm),
               deviation=float(np.abs(xm[0] - rm[0]).sum() / inst.X[0].E),
               social_change_pct=100.0 * (inst.social(xm) / inst.social(xt) - 1.0),
               bound_pct=100.0 * 2.0 * nb(rm[0]) * nb(rm[0] - xt[0])
               / truth["settled"],
               gain_adder_attack_unsettled_pct=100.0 * float((xt[0] - cheap) @ pi)
               / truth["unsettled"])
    for k in truth:
        row[f"gain_{k}_pct"] = 100.0 * (truth[k] - lie[k]) / truth[k]
    return row


def main():
    if len(sys.argv) != 2:
        raise SystemExit(__doc__)
    if sys.argv[1] != "merge":
        n = int(sys.argv[1])
        rows = [one(n, s) for s in range(SEEDS)]
        os.makedirs(PARTS, exist_ok=True)
        with open(os.path.join(PARTS, f"n{n}.json"), "w") as f:
            json.dump(rows, f, indent=1)
        print(n, "done", flush=True)
        return
    rows, summary = [], []
    for n in NS:
        part = json.load(open(os.path.join(PARTS, f"n{n}.json")))
        rows += part
        keys = [k for k in part[0] if k.endswith("_pct")] + ["share", "deviation"]
        s = {k: float(np.mean([r[k] for r in part])) for k in keys}
        s.update(n=n, max_gain_settled_pct=max(r["gain_settled_pct"] for r in part),
                 max_social_change_pct=max(r["social_change_pct"] for r in part))
        summary.append(s)
    out = dict(provenance="SYNTHETIC", T=T, seeds=SEEDS, kappa=KAPPA,
               all_converged=all(r["converged"] for r in rows),
               bound_violations=sum(r["gain_settled_pct"] > r["bound_pct"] + 1e-9
                                    for r in rows),
               summary=summary, rows=rows)
    with open(os.path.join(RES, "R17_misreport.json"), "w") as f:
        json.dump(out, f, indent=1)
    print("converged", out["all_converged"], "violations", out["bound_violations"])
    for s in summary:
        print(s["n"], {k: round(v, 3) for k, v in s.items() if k != "n"})


if __name__ == "__main__":
    main()
