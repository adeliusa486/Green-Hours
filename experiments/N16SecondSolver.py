"""N16: a second solver for the programs behind the lower bounds.

Where the true marginal cost falls somewhere, the best plan and its bound come from a
mixed-integer program (gh.Response.best_plan, solved by HiGHS).  An old version of HiGHS
returned wrong bounds for some of them, see gh/Milp.py.  This script draws games of N4
(signed slopes), N8, N14 and N15 at random and solves their programs once more with SCIP,
to the same gap.

cross      largest relative distance by which a bound of one solver lies above the plan
           that the other one found.  It has to be zero.
distance   relative difference between the two plans' costs, at most the gap asked for

Needs SCIP, which nothing else here uses:  pip install pyscipopt==6.4.0
Run:  python experiments/N16SecondSolver.py [WORKERS]   -> results/N16.json  (some minutes)
"""
import os
import sys
import time
from multiprocessing import Pool

import numpy as np
from scipy.sparse import csr_matrix

from rev_common import BAS, TODAY, save
import N4Slopes as N4
import N8DispatchRules as N8
import N14EpaCurves as N14
import N15DayByDay as N15
from gh import Milp

PER = 10                                        # games drawn from each experiment
LIMIT = 300.0                                   # seconds for SCIP
GAMES = dict(N4=N4.one, N8=N8.one_day, N14=N14.one, N15=N15.one)


def games():
    rough = ("quartic", "raw")
    every = dict(
        N4=[("signed", ba, s, k, 0) for s in (TODAY, 0.02) for ba in ("CISO", "ERCO")
            for k in range(N4.SEEDS)],
        N8=[(d, s) for d in range(366) for s in N8.SHARES],
        N14=[(ba, s, k, f) for ba in BAS for s in N14.SHARES for k in range(N14.SEEDS)
             for f in rough],
        N15=[(f"epa {f}", TODAY, ba, d) for f in rough for ba in BAS for d in range(184)])
    rng = np.random.default_rng(0)
    return [(name, q[i]) for name, q in every.items()
            for i in rng.choice(len(q), PER, replace=False)]


def scip(c, A, row_lo, row_hi, lo, hi, integrality, gap):
    """(cost, bound, status) of the same program."""
    from pyscipopt import Model, quicksum
    M, A = Model(), csr_matrix(A)
    M.hideOutput()
    M.setParam("limits/gap", gap)
    M.setParam("limits/time", LIMIT)
    x = [M.addVar(lb=float(a), ub=float(b), obj=float(q), vtype="B" if i else "C")
         for a, b, q, i in zip(lo, hi, c, integrality)]
    for r in range(A.shape[0]):
        k = slice(A.indptr[r], A.indptr[r + 1])
        e = quicksum(float(v) * x[j] for j, v in zip(A.indices[k], A.data[k]))
        if row_lo[r] == row_hi[r]:
            M.addCons(e == float(row_lo[r]))
            continue
        if np.isfinite(row_lo[r]):
            M.addCons(e >= float(row_lo[r]))
        if np.isfinite(row_hi[r]):
            M.addCons(e <= float(row_hi[r]))
    M.optimize()
    return M.getObjVal(), M.getDualbound(), M.getStatus()


def both(job):
    name, game = job
    seen, highs = [], Milp.solve

    def solve(*program, gap=None, limit=None):
        *program, gap, limit = program if gap is None else (*program, gap, limit)
        seen.append((program, gap, highs(*program, gap, limit)))
        return seen[-1][2]

    Milp.solve = solve
    try:
        GAMES[name](game)
    finally:
        Milp.solve = highs
    (program, gap, first), = seen
    t0 = time.time()
    cost, bound, status = scip(*program, gap)
    top = max(abs(first.fun), abs(cost))
    return dict(experiment=name, game=list(game), gap=gap,
                integers=int(np.sum(np.asarray(program[-1]) != 0)),
                highs=[first.fun, first.bound], scip=[cost, bound], status=status,
                seconds=round(time.time() - t0, 1),
                cross=max(0.0, first.bound - cost, bound - first.fun) / top,
                distance=abs(first.fun - cost) / top)


def main():
    w = int(sys.argv[1]) if len(sys.argv) > 1 else max(1, (os.cpu_count() or 2) - 4)
    t0 = time.time()
    with Pool(w) as p:
        rows = p.map(both, games(), chunksize=1)
    for r in rows:
        print(r["experiment"], *r["game"], "integers", r["integers"], r["status"],
              "%.0f s" % r["seconds"], "cross %.1e" % r["cross"],
              "distance %.1e" % r["distance"])
    save("N16.json", dict(config=dict(per=PER, limit=LIMIT), rows=rows,
                          cross=max(r["cross"] for r in rows),
                          distance=max(r["distance"] for r in rows)))
    print("largest cross %.1e, largest distance %.1e, %.0f s" % (
        max(r["cross"] for r in rows), max(r["distance"] for r in rows), time.time() - t0))


if __name__ == "__main__":
    main()
