"""R13b -- the exact best static signal, by dynamic programming over hour sets.

Provenance: written with AI assistance for the IJCAI-27 revision.

R13 shows that with a shared tie-break every static signal sends the fleet to
the greedy vertex y_pi of the hour order pi it induces,
    y_pi(pi_k) = f(S_k) - f(S_{k-1}),   S_k = {pi_1, ..., pi_k},
f = sum_i f_i the rank function of Y = sum_i X_i.  Its search over orders gives
only a LOWER bound on the best static closure.  This script computes the best
order exactly.

The measured cost is separable, C(y) = sum_t V_t(y_t), and the greedy values
on the hours of S_k depend only on the order inside S_k.  So
    B(S) = min over orders of S of sum_{t in S} V_t(y_t)
satisfies
    B(empty) = 0,   B(S) = min_{t in S} B(S - t) + V_t(f(S) - f(S - t)),
and min_pi C(y_pi) = B(V).  With T = 24 this is 2^24 sets: f is computed for
all of them per operator by bit doubling, B layer by layer in set size.  The
order attaining B(V) is read back from the stored last hours and its cost is
recomputed with R13.greedy_outcome and cl.cost as a check.

Same instances, planner and Nash point as R13 (setup "system", R11.SHARES,
seeds 0-5).  Output: results/R13b_parts/R13b_<share idx>_s<seed>.json, merged by
`merge` into results/R13b_exact_static.json.

Run:  python experiments/R13b_exact_static.py <share idx> <seed> [<seed> ...]
      python experiments/R13b_exact_static.py merge
"""
import glob
import json
import os
import sys
import time

import numpy as np

import R11_measured_cliff as R11
import R13_static_limit as R13
from rev_common import planner_certified, save, mean_ci
import E9_threshold as E9
from gh.measured_cliff import planner
from gh.shade_jacobi import potential_jacobi

T = R13.T
N = 1 << T
HERE = os.path.dirname(os.path.abspath(__file__))
PARTS = os.path.join(HERE, "..", "results", "R13b_parts")


def ranks_all(inst):
    """f(S) for every S (bit t of the index = hour t), summed over operators.

    f_i(S) = E_i - max(0, E_i - u_i(S), max_t [R_it - u_i(S & {0..t})]);
    S & {0..t} is the index modulo 2^(t+1), so the max over t is a broadcast
    over a reshaped view, with no gather."""
    f = np.zeros(N)
    uS = np.empty(N)
    d = np.empty(N)
    for X in inst.X:
        u = np.asarray(X.u, float)
        E = float(X.E)
        R = np.zeros(T) if X.R is None else np.asarray(X.R, float)
        uS[0] = 0.0
        for t in range(T):
            h = 1 << t
            np.add(uS[:h], u[t], out=uS[h:2 * h])
        np.subtract(E, uS, out=d)
        np.maximum(d, 0.0, out=d)
        for t in range(T):
            if R[t] <= 0.0:
                continue
            w = 1 << (t + 1)
            dv = d.reshape(-1, w)
            np.maximum(dv, R[t] - uS[:w][None, :], out=dv)
        f += E
        f -= d
    return f


def value_t(cl, t, z):
    """V_t(z) for many z in one slot t (cl.value with a sorted lookup)."""
    z = np.maximum(z, 0.0)
    k = np.maximum(np.searchsorted(cl.pts[t], z, side="right") - 1, 0)
    p = cl.pts[t, k]
    return cl.cumV[t, k] + cl.al[t, k] * (z - p) + 0.5 * cl.ga[t, k] * (z * z - p * p)


def best_order(cl, f):
    """B(V) and an order attaining it."""
    pc = np.zeros(N, np.uint8)
    for t in range(T):
        h = 1 << t
        np.add(pc[:h], 1, out=pc[h:2 * h])
    by_size = np.argsort(pc, kind="stable").astype(np.int64)
    starts = np.concatenate([[0], np.cumsum(np.bincount(pc, minlength=T + 1))])
    del pc
    B = np.full(N, np.inf)
    B[0] = 0.0
    last = np.zeros(N, np.uint8)
    for k in range(1, T + 1):
        idx = by_size[starts[k]:starts[k + 1]]
        for t in range(T):
            sel = idx[((idx >> t) & 1).astype(bool)]
            prev = sel ^ (1 << t)
            cand = B[prev] + value_t(cl, t, f[sel] - f[prev])
            better = cand < B[sel]
            B[sel[better]] = cand[better]
            last[sel[better]] = t
    order, S = [], N - 1
    while S:
        t = int(last[S])
        order.append(t)
        S ^= 1 << t
    return float(B[N - 1]), order[::-1]


def run(p, cl, share_idx, seed):
    a, m, b, dm = p
    share = R11.SHARES[share_idx]
    inst = E9.build(a, m, b, dm, share, seed)
    R13.prepare(inst)
    t0 = time.time()
    xp0 = planner_certified(inst)[0]
    r = planner(cl, inst.X, xp0, K=200, tol=1e-14, cert_tol=1e-10, patience=3)
    if r["cert"] > R11.CERT_TOL:
        raise RuntimeError(f"cliff planner certificate {r['cert']:.1e}")
    Cs = r["cost"]
    Cne = cl.cost(potential_jacobi(inst)[0].sum(0))
    t1 = time.time()
    f = ranks_all(inst)
    # check f against R13's per-operator greedy on a few orders
    rng = np.random.default_rng(seed)
    worst = 0.0
    for _ in range(5):
        o = rng.permutation(T)
        masks = np.cumsum(1 << o)
        y = np.empty(T)
        y[o] = np.diff(np.concatenate([[0.0], f[masks]]))
        y_ref = R13.greedy_outcome(inst, o)
        worst = max(worst, float(np.abs(y - y_ref).max() / np.abs(y_ref).max()))
    if worst > 1e-9:
        raise RuntimeError(f"rank table differs from the greedy vertex by {worst:.1e}")
    t2 = time.time()
    Bv, order = best_order(cl, f)
    del f
    t3 = time.time()
    C_check = cl.cost(R13.greedy_outcome(inst, order))
    if abs(C_check - Bv) > 1e-9 * abs(Bv):
        raise RuntimeError(f"DP value {Bv} vs greedy cost {C_check}")
    gap = Cne - Cs
    # the smooth-MEF order, R13's first start, for reference
    o_mef = np.argsort(m, kind="stable")
    C_mef = cl.cost(R13.greedy_outcome(inst, o_mef))
    res = dict(share=share, share_idx=share_idx, seed=seed, C_star=Cs,
               C_nash=Cne, gap=gap, C_best_static=C_check,
               best_closes=100.0 * (Cne - C_check) / gap,
               excess_over_planner=100.0 * (C_check / Cs - 1.0),
               best_order=order, mef_order_closes=100.0 * (Cne - C_mef) / gap,
               planner_cert=r["cert"], rank_check=worst,
               seconds=dict(planner=t1 - t0, ranks=t2 - t1, dp=t3 - t2))
    print(f"share {100*share:.2f}% seed {seed}: best static closes "
          f"{res['best_closes']:.3f}% (excess over planner "
          f"{res['excess_over_planner']:.4f}%) | smooth-MEF order "
          f"{res['mef_order_closes']:.2f}% | rank check {worst:.1e} | "
          f"planner {t1-t0:.0f}s ranks {t2-t1:.0f}s dp {t3-t2:.0f}s", flush=True)
    return res


def merge():
    rows = [json.load(open(fn)) for fn in sorted(glob.glob(
        os.path.join(PARTS, "R13b_*.json")))]
    search = {}
    for fn in glob.glob(os.path.join(HERE, "..", "results", "R13_parts", "R13_*.json")):
        for key, v in json.load(open(fn))["results"].items():
            for r in v["rows"]:
                search[(key, r["seed"])] = r
    out = []
    for share in sorted({r["share"] for r in rows}):
        rs = sorted([r for r in rows if r["share"] == share], key=lambda r: r["seed"])
        for r in rs:
            s = search.get((f"system@{share:.4f}", r["seed"]))
            if s is not None:
                r["search_best_closes"] = 100.0 * s["best_static_closes"]
                if r["search_best_closes"] > r["best_closes"] + 1e-6:
                    raise RuntimeError("the search beat the exact optimum")
        out.append(dict(share=share, seeds=[r["seed"] for r in rs],
                        best_closes=mean_ci([r["best_closes"] for r in rs]),
                        best_closes_min=min(r["best_closes"] for r in rs),
                        best_closes_max=max(r["best_closes"] for r in rs),
                        rows=rs))
    save("R13b_exact_static.json", dict(
        description=("exact minimum of the measured cost over all 24! hour "
                     "orders (every static signal with a shared tie-break), "
                     "by dynamic programming over hour sets"),
        shares=out))


def main():
    if sys.argv[1] == "merge":
        merge()
        return
    share_idx = int(sys.argv[1])
    seeds = [int(s) for s in sys.argv[2:]] or list(range(R13.SEEDS))
    os.makedirs(PARTS, exist_ok=True)
    p, cl, _ = R13.setup("system")
    for seed in seeds:
        res = run(p, cl, share_idx, seed)
        json.dump(res, open(os.path.join(
            PARTS, f"R13b_{share_idx}_s{seed}.json"), "w"), indent=1)


if __name__ == "__main__":
    main()
