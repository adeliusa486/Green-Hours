"""N11: some agents are settled by SHADE, the others by the average factor (Section 7.5).

For any set A of adopters the game has the convex weighted potential

    Phi_A(x) = sum_t [ sum_A MEF/2 x + sum_notA AEF x + beta/2 y^2
                       + beta/2 sum_notA x^2 ] + sum_A P/2 + sum_notA P,

so an equilibrium exists for every mix, and damped simultaneous best responses with a
line search on Phi_A find it.  Adopters join in a random order (several orders per
seed), largest first or smallest first.  Reported: share of the gap closed, and
footprints per MWh of adopters and others, once at the settled average factor (what
today's reports use) and once at the marginal factor (what the load causes).

`alone`: from the equilibrium of the average factor, one agent moves to the plan that is
best under SHADE while the others stay.  Recorded are the change of the footprint in its
own report and the change of true emissions, both relative to the agent's footprint.

Run:  python experiments/N11PartialAdoption.py [WORKERS]    -> results/N11.json
"""
import os
import sys
import time
from multiprocessing import Pool

import numpy as np

from rev_common import BAS, TODAY, prof, regions, save
from E9_threshold import build
from gh import Fast as fast

SHARES = (TODAY, 0.02, 0.05)
FRACTIONS = (0.0, 0.125, 0.25, 0.5, 0.75, 1.0)
SEEDS = 10
ORDERS = 5
_R = {}


def mixed(g, adopt, K=20000, gtol=1e-10):
    """Equilibrium when the agents in `adopt` are settled by SHADE."""
    A = np.asarray(adopt, bool)[:, None]
    level = np.where(A, 0.5 * (g.m + g.pen), g.a + g.pen)
    own = np.where(A, 0.0, 1.0)
    x = g.start()
    for _ in range(K):
        y = x.sum(0)
        o = y - x
        q = np.where(A, g.m + 2.0 * g.b * o, g.a + g.b * o) + g.pen
        d = fast.qp_batch(np.ascontiguousarray(q), g.b, g.E, g.U, g.R) - x
        if np.max(np.abs(d)) <= gtol * np.max(np.abs(x)):
            break
        D = d.sum(0)
        num = np.sum(level * d) + np.sum(g.b * (y * D + (own * x * d).sum(0)))
        den = np.sum(g.b * (D * D + (own * d * d).sum(0)))
        s = min(1.0, max(0.0, -num / den)) if den > 0 else 0.0
        if s == 0.0:
            break
        x = x + s * d
    return x


def regret(g, adopt, x):
    """Largest relative cost cut that one agent could still get by itself."""
    A, o = np.asarray(adopt, bool)[:, None], x.sum(0) - x
    q = np.where(A, g.m + 2.0 * g.b * o, g.a + g.b * o) + g.pen
    z = fast.qp_batch(np.ascontiguousarray(q), g.b, g.E, g.U, g.R)
    J = lambda v: np.sum((q + g.b * v) * v, 1)
    return float(np.max((J(x) - J(z)) / J(x)))


def one(job):
    ba, share, seed = job
    if not _R:
        _R.update(regions())
    a, m, b, dm = prof(_R, ba)
    g = fast.Game(build(a, m, b, dm, share, seed))
    best = fast.optimum(g, tol=1e-10)[1]
    nash = g.cost(fast.equilibrium(g))
    rng = np.random.default_rng(300 + seed)
    orders = [("random", rng.permutation(g.n)) for _ in range(ORDERS)]
    orders += [("largest first", np.argsort(-g.E)), ("smallest first", np.argsort(g.E))]
    rows = []
    for kind, order in orders:
        for f in FRACTIONS:
            if f in (0.0, 1.0) and order is not orders[0][1]:
                continue                             # the order does not matter
            A = np.zeros(g.n, bool)
            A[order[:int(round(f * g.n))]] = True
            x = mixed(g, A)
            y = x.sum(0)
            assert regret(g, A, x) < 1e-6
            book = x @ (g.a + g.b * y)
            true = x @ (g.m + 2 * g.b * y)
            per = lambda v, S: float(v[S].sum() / g.E[S].sum()) if S.any() else None
            rows.append(dict(order=kind, fraction=f, excess=g.cost(x) / best - 1,
                             closed=(nash - g.cost(x)) / (nash - best),
                             energy=float(g.E[A].sum() / g.E.sum()),
                             book_in=per(book, A), book_out=per(book, ~A),
                             true_in=per(true, A), true_out=per(true, ~A),
                             book=float(book.sum() / g.E.sum()),
                             true=g.emissions(x) / float(g.E.sum())))
    x = fast.equilibrium(g)
    o = x.sum(0) - x
    z = fast.qp_batch(g.m + 2 * g.b * o + g.pen, g.b, g.E, g.U, g.R)
    book = lambda v: np.sum((g.a + g.b * (o + v)) * v, 1)
    caused = lambda v: np.sum((g.m + g.b * (2 * o + v)) * v, 1)
    moved = 0.5 * np.abs(z - x).sum(1)
    alone = dict(book_change=float((book(z) - book(x)).sum() / book(x).sum()),
                 book_change_min=float(np.min(book(z) / book(x) - 1)),
                 true_change=float((caused(z) - caused(x)).sum() / caused(x).sum()),
                 true_change_max=float(np.max(caused(z) / caused(x) - 1)),
                 moved=float(moved.sum() / g.E.sum()))
    return dict(job=job, nash=nash / best - 1, rows=rows, alone=alone)


def main():
    w = int(sys.argv[1]) if len(sys.argv) > 1 else max(1, (os.cpu_count() or 2) - 4)
    t0 = time.time()
    jobs = [(ba, s, k) for s in SHARES[::-1] for ba in BAS for k in range(SEEDS)]
    with Pool(w) as p:
        res = p.map(one, jobs, chunksize=1)
    out = dict(config=dict(seeds=SEEDS, orders=ORDERS, fractions=FRACTIONS), results={})
    for ba in BAS:
        for s in SHARES:
            R = [r for r in res if r["job"][:2] == (ba, s)]
            gap = np.array([r["nash"] for r in R])
            e = dict(nash_excess=float(gap.mean()), mixes={})
            for kind in ("random", "largest first", "smallest first"):
                for f in FRACTIONS:
                    Q = [[q for q in r["rows"] if q["fraction"] == f
                          and (f in (0.0, 1.0) or q["order"] == kind)] for r in R]
                    left = np.array([np.mean([q["excess"] for q in v]) for v in Q])
                    flat = [q for v in Q for q in v]
                    row = dict(closed=float(1 - left.sum() / gap.sum()),
                               worst=float(min(q["closed"] for q in flat)),
                               best=float(max(q["closed"] for q in flat)))
                    for k in ("energy", "book_in", "book_out", "true_in", "true_out",
                              "book", "true"):
                        row[k] = None if flat[0][k] is None else float(
                            np.mean([q[k] for q in flat]))
                    e["mixes"][f"{kind}|{f}"] = row
            # does one more step of adopters ever raise emissions?
            steps = 0
            for r in R:
                for kind in ("random", "largest first", "smallest first"):
                    c = [np.mean([q["excess"] for q in r["rows"] if q["fraction"] == f
                                  and (f in (0.0, 1.0) or q["order"] == kind)])
                         for f in FRACTIONS]
                    steps += int(np.sum(np.diff(c) > 1e-9))
            e["steps_that_raise_emissions"] = steps
            e["alone"] = {k: float((np.min if k.endswith("min") else np.max
                                    if k.endswith("max") else np.mean)(
                [r["alone"][k] for r in R])) for k in R[0]["alone"]}
            out["results"][f"{ba}|{s}"] = e
            print(ba, s, "Nash %.2f%%" % (100 * gap.mean()), "raising steps", steps,
                  {k: f"{100 * v:.2f}%" for k, v in e["alone"].items()})
            for k, v in e["mixes"].items():
                print("   %-22s closes %6.1f [%.1f, %.1f]  energy %5.1f | booked in/out %s %s"
                      " all %.1f | caused %.1f" % (
                          k, 100 * v["closed"], 100 * v["worst"], 100 * v["best"],
                          100 * v["energy"], *("%.1f" % v[q] if v[q] else "-" for q in
                                               ("book_in", "book_out")), v["book"],
                          v["true"]))
    save("N11.json", out)
    print(f"{time.time() - t0:.0f} s")


if __name__ == "__main__":
    main()
