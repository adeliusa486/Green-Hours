"""Throwaway: which pivot rule makes the staircase decomposition exact?

`solve_sep_qp` handles the cumulative deadline staircase by solving the
box+equality relaxation, forcing the MOST-VIOLATED prefix to be tight, and
recursing.  E11 found an instance where that returns a point 1.5% above the
block optimum, so the pivot rule is wrong on some sets.  This compares
candidate rules against an exhaustive branch (try every prefix as the pivot and
keep the cheapest), which is exact by the argument that at least one prefix
constraint is active at the optimum.

Not part of any reported result.
"""
import os
import sys
import itertools

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "src"))

from gh.core import Feasible, _waterfill, solve_sep_qp


def solve_rule(q, c, u, E, R, rule):
    """The existing recursion, with the pivot chosen by `rule`."""
    def rec(lo, hi, E, R):
        n = hi - lo
        if n == 0:
            return np.zeros(0)
        x = _waterfill(q[lo:hi], c[lo:hi], E, u[lo:hi])
        if R is None:
            return x
        viol = R - np.cumsum(x)
        tol = 1e-11 * max(1.0, E)
        cand = np.flatnonzero(viol > tol)
        if cand.size == 0:
            return x
        if rule == "argmax":
            k = int(cand[np.argmax(viol[cand])])
        elif rule == "last_max":
            mx = viol[cand].max()
            k = int(cand[np.flatnonzero(viol[cand] >= mx - 1e-15)][-1])
        elif rule == "first":
            k = int(cand[0])
        elif rule == "last":
            k = int(cand[-1])
        else:
            raise ValueError(rule)
        left = rec(lo, lo + k + 1, R[k], R[:k + 1] if k > 0 else None)
        right = rec(lo + k + 1, hi, E - R[k],
                    (R[k + 1:] - R[k]) if k + 1 < n else None)
        return np.concatenate([left, right])
    RR = None if R is None else np.maximum(R, 0.0)
    if RR is not None and RR.max() <= 1e-12:
        RR = None
    return rec(0, len(q), E, RR)


def solve_exhaustive(q, c, u, E, R, depth=0):
    """Try EVERY violated prefix as the pivot, recurse, keep the cheapest."""
    n = len(q)
    if n == 0:
        return np.zeros(0)
    x = _waterfill(q, c, E, u)
    if R is None:
        return x
    viol = R - np.cumsum(x)
    tol = 1e-11 * max(1.0, E)
    cand = np.flatnonzero(viol > tol)
    if cand.size == 0:
        return x
    best, bestv = None, np.inf
    for k in cand:
        k = int(k)
        try:
            left = solve_exhaustive(q[:k + 1], c[:k + 1], u[:k + 1], R[k],
                                    R[:k + 1] if k > 0 else None, depth + 1)
            right = solve_exhaustive(q[k + 1:], c[k + 1:], u[k + 1:], E - R[k],
                                     (R[k + 1:] - R[k]) if k + 1 < n else None,
                                     depth + 1)
        except ValueError:
            continue
        z = np.concatenate([left, right])
        v = float(q @ z + c @ (z * z))
        if v < bestv:
            best, bestv = z, v
    return best if best is not None else x


def obj(q, c, x):
    return float(q @ x + c @ (x * x))


def feasible(x, u, E, R, tol=1e-7):
    if x.min() < -tol or np.any(x > u + tol):
        return False
    if abs(x.sum() - E) > tol * max(1.0, E):
        return False
    return R is None or np.all(np.cumsum(x) >= R - tol * max(1.0, E))


def main():
    rules = ["argmax", "last_max", "first", "last"]

    # ---- the instance E11 found ----
    p = os.path.join(HERE, "_bad_block.npz")
    if os.path.exists(p):
        d = np.load(p)
        q, c, E, u, R = d["q"], d["c"], float(d["E"]), d["u"], d["R"]
        ref = solve_exhaustive(q, c, u, E, R)
        print("the block E11 found:")
        print(f"  exhaustive          {obj(q, c, ref):16.6f}  "
              f"feasible={feasible(ref, u, E, R)}")
        for r in rules:
            try:
                z = solve_rule(q, c, u, E, R, r)
            except ValueError:
                print(f"  pivot={r:<10s}  infeasible subproblem")
                continue
            print(f"  pivot={r:<10s}  {obj(q, c, z):16.6f}  "
                  f"excess {obj(q,c,z)-obj(q,c,ref):12.6f}  "
                  f"feasible={feasible(z, u, E, R)}")
        z = solve_sep_qp(q, c, Feasible(E=E, u=u, R=R))
        print(f"  shipped solver      {obj(q, c, z):16.6f}  "
              f"excess {obj(q,c,z)-obj(q,c,ref):12.6f}")
        print()

    # ---- random search for more failures ----
    print("random search, 400 instances per family "
          "(excess relative to the exhaustive solve):")
    print("  cell shows: worst relative excess / number of failed solves")
    print(f"{'family':>26s} " + " ".join(f"{r:>12s}" for r in rules))
    fams = [
        ("uniform u, smooth R", dict(uniform=True, spiky=False)),
        ("varying u, smooth R", dict(uniform=False, spiky=False)),
        ("uniform u, spiky R", dict(uniform=True, spiky=True)),
        ("varying u, spiky R", dict(uniform=False, spiky=True)),
    ]
    for name, kw in fams:
        rng = np.random.default_rng(3)
        worst = {r: 0.0 for r in rules}
        nfail = {r: 0 for r in rules}
        for _ in range(400):
            T = int(rng.integers(6, 25))
            E = float(rng.uniform(1, 10))
            u = (np.full(T, E * rng.uniform(0.2, 0.6)) if kw["uniform"]
                 else E * rng.uniform(0.05, 0.9, T))
            if u.sum() < E * 1.05:
                u = u * (E * 1.2 / u.sum())
            if kw["spiky"]:
                # a staircase with a large late jump, as a short deferral
                # horizon against a bursty arrival profile produces
                R = np.zeros(T)
                j = int(rng.integers(1, T))
                R[j:] = rng.uniform(0.5, 0.98) * E
                for _ in range(int(rng.integers(0, 4))):
                    i0 = int(rng.integers(0, T))
                    R[i0:] = np.maximum(R[i0:], rng.uniform(0, 0.3) * E)
                R = np.maximum.accumulate(np.minimum(R, np.cumsum(u) * 0.95))
            else:
                done = np.clip(np.arange(T) / rng.uniform(2.0, T), 0, 1)
                R = np.maximum.accumulate(
                    np.minimum(0.85 * E * done ** 1.7, np.cumsum(u) * 0.9))
            R = np.minimum(R, E)
            q = rng.normal(0, 100, T)
            c = rng.uniform(0.01, 2.0, T)
            try:
                ref = solve_exhaustive(q, c, u, E, R)
            except ValueError:
                continue
            if ref is None or not feasible(ref, u, E, R):
                continue
            vref = obj(q, c, ref)
            for r in rules:
                try:
                    z = solve_rule(q, c, u, E, R, r)
                except ValueError:
                    nfail[r] += 1
                    continue
                if not feasible(z, u, E, R):
                    nfail[r] += 1
                    continue
                rel = (obj(q, c, z) - vref) / max(abs(vref), 1.0)
                worst[r] = max(worst[r], rel)
        print(f"{name:>26s} " +
              " ".join(f"{worst[r]:8.1e}/{nfail[r]:<3d}" for r in rules))


if __name__ == "__main__":
    main()
