"""N17: load that can also move between the three grids.

A slot is a pair of clock hour and grid, 72 in all.  Every grid keeps its own average
factor, marginal factor and slope, shifted to a common clock.  32 agents have their home
in each grid.  A mobile agent may run in all three grids, with its power limit in each;
its deadlines count the work it has done anywhere.  The others stay at home.  This is
the game of the paper with more slots.  Only the order in which an agent passes them
depends on its home, because the local days start at different clock hours.

  main    share of flexible load x share of mobile agents, 20 seeds
  specs   all agents mobile, the six specifications of the factors that E9 uses, 5 seeds

The rules are those of Table 1 (N5): on arrival, equilibrium, exact marginal factor of
every grid and hour as a fixed number, the same with the best cap per slot, and SHADE.

Run:  python experiments/N17Regions.py [WORKERS]      -> results/N17.json
"""
import os
import sys
import time
from multiprocessing import Pool

import numpy as np
from numba import njit

from rev_common import BAS, E9_SPECS, TODAY, hourly_demand, prof, regions, save
from E9_threshold import build
from N5Rules import CAPS, agnostic
from gh import Fast as fast

SHARES = (0.001, TODAY, 0.01)
MOBILE = (0.0, 0.25, 0.5, 1.0)
SEEDS, SPEC_SEEDS = 20, 5
BEHIND = {"CISO": 3, "ERCO": 1, "PJM": 0}      # hours behind the Eastern clock
H, G = 24, len(BAS)
S = H * G                                      # slot = G * clock hour + grid
_REG = {}


@njit(cache=True)
def _sweeps(s0, k, b, E, U, R, O, L, x, K, tol):
    """Agents answer one after the other the charge s0 + k b (load of the others),
    besides their own b x, until no entry moves by more than tol times the largest."""
    n, S = x.shape
    y = np.zeros(S)
    for i in range(n):
        y += x[i]
    q, c, z = np.empty(S), np.empty(S), np.empty(S)
    for r in range(1, K + 1):
        move = top = 0.0
        for i in range(n):
            l = L[i]
            for p in range(l):
                t = O[i, p]
                c[p] = b[t]
                q[p] = s0[t] + k * b[t] * (y[t] - x[i, t])
            fast._qp(q[:l], c[:l], E[i], U[i, :l], R[i, :l], z[:l])
            for p in range(l):
                t = O[i, p]
                d = z[p] - x[i, t]
                y[t] += d
                x[i, t] = z[p]
                move, top = max(move, abs(d)), max(top, z[p])
        if move <= tol * top:
            return r
    return K


@njit(cache=True)
def _joint(s0, k, b, E, U, R, O, L, x):
    """All answers to the same total load, k = 0 with b = 0: the cheapest plans at s0."""
    n, S = x.shape
    y = np.zeros(S)
    for i in range(n):
        y += x[i]
    q, c, z, X = np.empty(S), np.empty(S), np.empty(S), np.zeros((n, S))
    linear = not np.any(b > 0)
    for i in range(n):
        l = L[i]
        for p in range(l):
            t = O[i, p]
            c[p] = b[t]
            q[p] = s0[t] + k * b[t] * (y[t] - x[i, t])
        if linear:
            fast._lp(q[:l], E[i], U[i, :l], R[i, :l], z[:l])
        else:
            fast._qp(q[:l], c[:l], E[i], U[i, :l], R[i, :l], z[:l])
        for p in range(l):
            X[i, O[i, p]] = z[p]
    return X


class Regions:
    """The game over (hour, grid).  Agent i can use L[i] slots.  O[i, p] is the one that it
    passes as number p, U[i, p] its limit there, and R[i, p] the work due after it."""

    def __init__(self, share, seed, mobile, key="primary_E1"):
        if not _REG:
            _REG.update(regions())
        P = [prof(_REG, ba, key) for ba in BAS]
        clock = [(np.arange(H) - BEHIND[ba]) % H for ba in BAS]
        self.a, self.m, self.b = (np.stack([P[j][k][clock[j]] for j in range(G)], 1)
                                  .ravel() for k in range(3))
        self.demand = np.stack([hourly_demand(_REG, ba, key)[clock[j]]
                                for j, ba in enumerate(BAS)], 1).ravel()
        rng = np.random.default_rng(1000 + seed)
        E, U, R, O, L, arrival, self.games = [], [], [], [], [], [], []
        for j, ba in enumerate(BAS):
            # a different one of the same 20 workloads in every grid
            g = fast.Game(build(*P[j], share, (seed + 7 * j) % SEEDS))
            self.games.append(g)
            plan = agnostic(g)                     # at home, on arrival
            free = np.zeros(g.n, bool)
            free[rng.permutation(g.n)[:int(round(mobile * g.n))]] = True
            o = G * ((np.arange(H) + BEHIND[ba]) % H)[:, None] + np.arange(G)
            for i in range(g.n):
                use = np.arange(G) if free[i] else np.array([j])
                l, u, r, s = H * use.size, np.zeros(S), np.zeros(S), np.zeros(S, int)
                u[:l] = np.repeat(g.U[i], use.size)
                r[use.size - 1:l:use.size] = g.R[i]      # due by the end of the hour
                s[:l] = o[:, use].ravel()
                v = np.zeros(S)
                v[o[:, j]] = plan[i]
                for q, w in zip((E, U, R, O, L, arrival), (g.E[i], u, r, s, l, v)):
                    q.append(w)
        self.E, self.U, self.R, self.O, self.L, self.arrival = map(
            np.array, (E, U, R, O, L, arrival))
        self.n = len(L)
        self.due = np.concatenate([np.max(g.R / np.arange(1, H + 1), axis=1)
                                   for g in self.games])

    def cost(self, x):
        y = x.sum(0)
        return float(np.sum(self.m * y + self.b * y * y))

    def cheapest(self, s, U=None):
        return _joint(s, 0.0, np.zeros(S), self.E, self.U if U is None else U, self.R,
                      self.O, self.L, np.zeros((self.n, S)))

    def settle(self, s0, k, tol=1e-9, K=20000):
        x = self.cheapest(s0)
        rounds = _sweeps(s0, k, self.b, self.E, self.U, self.R, self.O, self.L, x, K, tol)
        return x, rounds

    def equilibrium(self):
        return self.settle(self.a, 1.0)[0]

    def certificate(self, x):
        """Upper bound on C(x) - C*, as in gh.Fast."""
        grad = self.m + 2 * self.b * x.sum(0)
        return max(float(np.sum(grad * (x - self.cheapest(grad)).sum(0))), 0.0)

    def gain(self, x):
        """Largest relative saving of one agent that leaves the equilibrium alone."""
        o = x.sum(0) - x
        z = _joint(self.a, 1.0, self.b, self.E, self.U, self.R, self.O, self.L, x)
        J = lambda v: np.sum((self.a + self.b * (o + v)) * v, 1)
        return float(np.max((J(x) - J(z)) / J(x)))

    def capped(self, f):
        """The fixed factor when no slot may take more than a fraction f of a plan."""
        top = np.maximum(f * self.E, 1.0001 * self.due)
        return self.cheapest(self.m, np.minimum(self.U, top[:, None]))

    def shade(self, x, tol=1e-5, K=20000):
        """Algorithm 1 with every agent present, from the plans x.  Returns the plans and
        the number of rounds to a proven gap of 1e-4 of the cost."""
        hit = None
        for k in range(1, K + 1):
            d = _joint(self.m, 2.0, self.b, self.E, self.U, self.R, self.O, self.L, x) - x
            y, D = x.sum(0), d.sum(0)
            curv = 2.0 * float(np.sum(self.b * D * D))
            slope = float((self.m + 2.0 * self.b * y) @ D)
            x = x + (min(1.0, max(0.0, -slope / curv)) if curv > 0 else 1.0) * d
            gap = self.certificate(x) / self.cost(x)
            if hit is None and gap <= 1e-4:
                hit = k
            if gap <= tol:
                break
        return x, hit, gap


def one(job):
    part, key, share, mobile, seed = job
    w = Regions(share, seed, mobile, key)
    best, rounds = w.settle(w.m, 2.0)
    c = w.cost(best)
    nash = w.equilibrium()
    x, hit, gap = w.shade(nash)
    X = dict(arrival=w.arrival, nash=nash, fixed=w.cheapest(w.m), shade=x)
    for f in CAPS:
        X[f"cap {f}"] = w.capped(f)
    X["planner"] = best
    grid = lambda x: [float(v) for v in x.sum(0).reshape(H, G).sum(0) / x.sum()]
    return job, dict(
        cost={k: w.cost(v) / c for k, v in X.items()}, best=c, rounds=hit, shade_gap=gap,
        certificate=w.certificate(best) / c, gain=w.gain(X["nash"]), sweeps=rounds,
        load={k: grid(X[k]) for k in ("arrival", "nash", "fixed", "planner")},
        peak={k: float(np.max(X[k].sum(0) / w.demand)) for k in ("nash", "fixed", "planner")})


def main():
    w = int(sys.argv[1]) if len(sys.argv) > 1 else max(1, (os.cpu_count() or 2) - 4)
    t0 = time.time()
    jobs = [("main", "primary_E1", s, q, k) for s in SHARES for q in MOBILE
            for k in range(SEEDS)]
    jobs += [("specs", key, s, 1.0, k) for key in E9_SPECS for s in (TODAY, 0.01)
             for k in range(SPEC_SEEDS)]
    jobs.sort(key=lambda j: -j[2] * (1 + j[3]))
    with Pool(w) as p:
        res = p.map(one, jobs, chunksize=1)
    out = dict(config=dict(seeds=SEEDS, spec_seeds=SPEC_SEEDS, caps=CAPS), main={}, specs={})
    for cell in dict.fromkeys(sorted((j[:4] for j in jobs), key=str)):
        R = [r for j, r in res if j[:4] == cell]
        cost = {k: float(np.mean([r["cost"][k] for r in R])) for k in R[0]["cost"]}
        sd = {k: float(np.std([r["cost"][k] for r in R], ddof=1)) for k in cost}
        f = min((k for k in cost if k.startswith("cap")), key=cost.get)
        cost["best cap"], sd["best cap"] = cost[f], sd[f]
        closed = {k: (cost["nash"] - v) / (cost["nash"] - 1) for k, v in cost.items()}
        e = dict(cost=cost, sd=sd, closed=closed, cap=float(f.split()[1]),
                 rounds=[int(np.median([r["rounds"] for r in R])),
                         max(r["rounds"] for r in R)],
                 load={k: np.mean([r["load"][k] for r in R], 0).tolist()
                       for k in R[0]["load"]},
                 peak={k: float(np.mean([r["peak"][k] for r in R])) for k in R[0]["peak"]},
                 worst={k: max(r[k] for r in R)
                        for k in ("certificate", "gain", "shade_gap", "sweeps")})
        out[cell[0]]["|".join(map(str, cell[2:] if cell[0] == "main" else cell[1:3]))] = e
        print(*cell, {k: round(100 * (cost[k] - 1), 2) for k in ("arrival", "nash")},
              "closed", {k: round(100 * closed[k], 1) for k in ("fixed", "best cap", "shade")},
              e["cap"], "rounds", e["rounds"], "California",
              {k: round(100 * v[0]) for k, v in e["load"].items()}, "peak",
              {k: round(100 * v, 1) for k, v in e["peak"].items()},
              "%.0e %.0e %d" % tuple(e["worst"][k] for k in ("certificate", "gain", "sweeps")))
    save("N17.json", out)
    print(f"{time.time() - t0:.0f} s")


if __name__ == "__main__":
    main()
