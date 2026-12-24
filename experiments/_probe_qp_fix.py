"""Which results could the QP fix change?  A replay of best-response calls.

Run:  python experiments/_probe_qp_fix.py          (about 15 minutes)

gh.core.solve_sep_qp was fixed (see its docstring).  This probe runs real
code paths with the FIXED routine, records every best-response problem it
solves, and replays each one through the routine as it was before the fix
(experiments/_qp_before_fix.py).  Two counts per call: the old routine's
block cost is above the fixed one's by more than 1e-9 of max|gradient| x E
(cost changed), or the two schedules differ by more than 1e-9 x E in some
slot (schedule changed).  The second matters because a schedule can move
while the cost barely does, and a moved schedule can shift a stopping
round.

  calibrated   R7 at lambda = 0, seeds 0 and 1, all three regions: the
               planner, Nash, static, naive and agnostic rows, recomputed
               and compared with the stored R7 rows as well.
  E10          every instance of E10's sections A, B, C, C2 and D: 300
               rounds of lagged SHADE at gamma = 1.8/n plus a line-search
               run, up to 3000 sampled calls per instance.

Result on 23 December 2026: no calibrated call changed (15,168 replayed,
worst 7.4e-11) and the recomputed R7 rows match the stored ones to 9.4e-10.
In E10, exactly 11 instances changed, all in section C (beta scaled by 1e-9
and 1e-6, capacity 0.05 seeds 1 and 2, capacity 1.0).  scripts/
rerun_E10_cases.py and scripts/rerun_R5_adversarial_cases.py recompute those
cases (all three seeds of each).  Writes results/probe_qp_fix.json.

Provenance: written with AI assistance for the IJCAI-27 revision.
"""
import json
import os
import sys
import time

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "src"))
sys.path.insert(0, HERE)

import gh.core as core                                           # noqa: E402
import _qp_before_fix as OLD                                     # noqa: E402

NEW = core.solve_sep_qp
REC = []


def _recording(q, c, X, *a, **k):
    x = NEW(q, c, X, *a, **k)
    REC.append((np.array(q, float), np.array(c, float), X, x))
    return x


core.solve_sep_qp = _recording
import E10_convergence as E10                                    # noqa: E402
import R7_deferral_penalty as R7                                 # noqa: E402
import gh.baselines as B                                         # noqa: E402
import gh.shade_jacobi as SJ                                     # noqa: E402
import rev_common as RC                                          # noqa: E402

for _m in list(sys.modules.values()):
    if _m is not None and getattr(_m, "solve_sep_qp", None) is NEW:
        setattr(_m, "solve_sep_qp", _recording)


def replay(calls):
    """Calls replayed, cost changed, schedule changed, worst relative cost
    excess of the old routine, worst schedule difference / E."""
    cost, sched, worst, worst_x = 0, 0, 0.0, 0.0
    for q, c, X, xn in calls:
        try:
            xo = OLD.solve_sep_qp(q, c, X)
        except ValueError:
            cost, sched, worst, worst_x = cost + 1, sched + 1, np.inf, np.inf
            continue
        rel = ((float(q @ xo + c @ (xo * xo)) - float(q @ xn + c @ (xn * xn)))
               / max(1e-300, float(np.abs(q + 2 * c * xn).max() * X.E)))
        dx = float(np.max(np.abs(xo - xn))) / max(1e-300, X.E)
        cost += rel > 1e-9
        sched += dx > 1e-9
        worst, worst_x = max(worst, rel), max(worst_x, dx)
    return dict(calls=len(calls), cost_changed=int(cost),
                schedule_changed=int(sched), worst_cost=float(worst),
                worst_schedule=float(worst_x))


def calibrated():
    reg = RC.regions()
    out = []
    for ba in RC.BAS:
        stored = json.load(open(os.path.join(
            HERE, "..", "results", f"R7_deferral_penalty_{ba}.json")))
        stored = stored["results"]["0"]["rows"]
        a, m, b, dm = RC.prof(reg, ba)
        for seed in (0, 1):
            REC.clear()
            inst = R7.E9.build(a, m, b, dm, R7.TODAY, seed)
            inst.lam = np.zeros(inst.n)
            xp, Cs, _, _ = RC.planner_certified(inst)
            xs = dict(agnostic=B.carbon_agnostic(inst),
                      naive=RC.signal_static(inst, a),
                      static=RC.signal_static(inst, m),
                      nash=SJ.potential_jacobi(inst)[0], planner=xp)
            drift = max(abs(inst.social(x) / Cs - stored[seed][k]["ratio"])
                        for k, x in xs.items())
            r = replay(REC)
            out.append(dict(region=ba, seed=seed,
                            max_change_vs_stored_row=drift, **r))
            print(f"  {ba} seed {seed}: {r['calls']} calls, cost changed "
                  f"{r['cost_changed']}, schedule changed "
                  f"{r['schedule_changed']} (worst {r['worst_schedule']:.1e}"
                  f" of E); rows vs stored R7: {drift:.1e}", flush=True)
    return out


def e10():
    T = E10.T
    insts = [(f"A n={n}", E10.rand_instance(np.random.default_rng(100 + n),
                                            n=n)) for n in (2, 4, 8, 16, 32, 64)]
    insts += [(f"B n={n}", E10.rand_instance(np.random.default_rng(7), n=n))
              for n in (8, 32)]
    cases = [(f"n = {n}", dict(n=n)) for n in (1, 2, 3, 4, 8, 16, 32, 64, 128)]
    cases += [(f"beta scale {bs:g}", dict(beta_scale=bs))
              for bs in (1e-9, 1e-6, 1e-3, 1.0, 1e2, 1e4)]
    cases += [("identical agents", dict(het=1e-6)),
              ("extreme heterogeneity (sd 2.5)", dict(het=2.5)),
              ("capacity tight (cap 0.05)", dict(cap=0.05)),
              ("capacity at the feasibility edge", dict(cap=1.0 / T + 1e-6)),
              ("capacity loose (cap 1.0)", dict(cap=1.0)),
              ("deadlines tight (1-2 h)", dict(slack=(1.0, 2.0))),
              ("deadlines very loose (23-24 h)", dict(slack=(23.0, 24.0))),
              ("flat beta", dict(flat_beta=True))]
    insts += [(f"C {lab} s{s}",
               E10.rand_instance(np.random.default_rng(1000 + s), **kw))
              for lab, kw in cases for s in range(3)]
    insts += [("C2 n=8", E10.rand_instance(np.random.default_rng(42), n=8))]
    insts += [(f"D n={n} s{s}",
               E10.rand_instance(np.random.default_rng(2000 + s), n=n))
              for n in (2, 4, 8, 16, 32) for s in range(3)]
    rng = np.random.default_rng(0)
    out = []
    for lab, inst in insts:
        REC.clear()
        E10.shade_trace(inst, 1.8 / inst.n, K=300)
        SJ.shade_jacobi(inst, step="line", K=200, check_descent=False)
        calls = REC if len(REC) <= 3000 else [
            REC[i] for i in rng.choice(len(REC), 3000, replace=False)]
        r = replay(calls)
        out.append(dict(instance=lab, **r))
        if r["cost_changed"] or r["schedule_changed"]:
            print(f"  {lab:40s} of {r['calls']}: cost changed "
                  f"{r['cost_changed']}, schedule changed "
                  f"{r['schedule_changed']} (worst {r['worst_schedule']:.1e}"
                  f" of E)", flush=True)
    return out


def main():
    t0 = time.time()
    print("calibrated (R7, lambda = 0):")
    cal = calibrated()
    print("E10 instances (only those with a change are listed):")
    ten = e10()
    res = dict(provenance="SIM (E10) / REPLAY-GRID (R7)",
               threshold="old block cost above fixed by > 1e-9 of "
                         "max|gradient| x E",
               calibrated=cal, E10=ten,
               E10_changed=[r["instance"] for r in ten
                            if r["cost_changed"] or r["schedule_changed"]],
               seconds=time.time() - t0)
    json.dump(res, open(os.path.join(HERE, "..", "results",
                                     "probe_qp_fix.json"), "w"), indent=2)
    print(f"calibrated calls with a changed schedule: "
          f"{sum(r['schedule_changed'] for r in cal)} of "
          f"{sum(r['calls'] for r in cal)}; E10 instances with a change: "
          f"{len(res['E10_changed'])} of {len(ten)}")
    print("wrote results/probe_qp_fix.json")


if __name__ == "__main__":
    main()
