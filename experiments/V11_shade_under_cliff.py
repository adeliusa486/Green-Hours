"""V11: SHADE when the grid's response has a kink.

V10's instances, scored with the piecewise social cost against its planner:

  nash           the uncorrected equilibrium (operators charged a_t + b_t y_t)
  shade_smooth   SHADE with the adder built from the smooth slope b_t, that is,
                 with a curvature the grid does not have
  shade_cliff    SHADE with the adder built from the piecewise marginal at the
                 published total, which needs the headroom

The difference between the last two is the price of the wrong slope.  For each
variant the best result over a grid of damping steps is kept (GAMMA_NS), because
the steeper slope above the headroom needs a smaller step.

Synthetic instances (gh.instances, `kappa` is kappa_0 in the supplement).

Run:  python experiments/V11_shade_under_cliff.py      -> results/V11.json
"""
import sys, os, json
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))
import numpy as np
from gh.instances import make_instance
from gh.core import nash, solve_sep_qp
from gh.cliff import cliff_from_instance, social_cliff, planner_cliff

N, T, SEEDS = 16, 24, 4
KAPPAS = [1.0, 2.0]
JUMPS = [3.0, 6.0, 12.0]


def _ne(inst):
    r = nash(inst)
    return r[0] if isinstance(r, tuple) else r


def shade_run(inst, cl=None, K=60, gamma=None, tol=1e-9):
    """SHADE with a damped broadcast.  The adder uses the piecewise marginal if
    `cl` is given and the smooth slope b_t otherwise.  It is held fixed at the
    last published total, as in Algorithm S1."""
    n, Tt = inst.n, inst.T
    gamma = gamma or 1.8 / n
    x = inst.feasible_start()
    yhat = x.sum(axis=0).copy()
    prev = yhat.copy()
    for _ in range(K):
        for i in range(n):
            y_mi = yhat - x[i]
            # The local step minimizes sum_t (q_t x + b_t x^2), so operator i
            # sees the marginal q_t + 2 b_t x_it with q = a + b y_{-i} + pi
            # + lam psi.  At y = y_{-i} + x_i the adder therefore has to be
            #     pi = (social marginal at y) - a - b y - b x_i .
            # For the smooth response the social marginal is m + 2 b y, and
            # pi = (m - a) + b y_{-i}, the adder of Eq. (10).
            if cl is None:
                pi = (inst.m - inst.a) + inst.b * y_mi
            else:
                pi = cl.marginal(yhat) - inst.a - inst.b * yhat - inst.b * x[i]
            q = inst.a + inst.b * y_mi + pi + inst.lam[i] * inst.psi[i]
            x[i] = solve_sep_qp(q, inst.b, inst.X[i])
        y = x.sum(axis=0)
        yhat = np.maximum(prev + gamma * (y - prev), 0.0)
        if np.max(np.abs(yhat - prev)) <= tol * max(1.0, float(np.max(yhat))):
            break
        prev = yhat
    return x


GAMMA_NS = [1.8, 0.9, 0.5, 0.25, 0.1]   # gamma * n


def best_over_gamma(inst, cl, use_cliff, Cs):
    """Lowest ratio over the damping grid, and the gamma*n that attains it.
    Above the headroom the slope is `jump` times larger, so a step that is safe
    for the smooth response can be too large."""
    best, best_g = np.inf, None
    for gn in GAMMA_NS:
        x = shade_run(inst, cl if use_cliff else None, gamma=gn / inst.n)
        v = social_cliff(inst, cl, x) / Cs
        if np.isfinite(v) and v < best:
            best, best_g = v, gn
    return best, best_g


print(f"{'kap':>4s} {'jump':>5s} | {'nash':>8s} | {'shade-sm':>9s} {'g*n':>5s} "
      f"{'rm':>7s} | {'shade-cl':>9s} {'g*n':>5s} {'rm':>7s}")
print("-" * 78)
rows = []
for kap in KAPPAS:
    for jump in JUMPS:
        nv_, sv_, cv_, sg_, cg_ = [], [], [], [], []
        for s in range(SEEDS):
            inst = make_instance(n=N, T=T, seed=s, kappa=kap, lam=0.0)
            cl = cliff_from_instance(inst, headroom_frac=0.6, jump=jump)
            Cs = planner_cliff(inst, cl)
            nv_.append(social_cliff(inst, cl, _ne(inst)) / Cs)
            v, g = best_over_gamma(inst, cl, False, Cs); sv_.append(v); sg_.append(g)
            v, g = best_over_gamma(inst, cl, True, Cs);  cv_.append(v); cg_.append(g)
        nv, sv, cv = np.mean(nv_), np.mean(sv_), np.mean(cv_)
        rm_s = (nv - sv) / (nv - 1.0) if nv > 1.0 else float("nan")
        rm_c = (nv - cv) / (nv - 1.0) if nv > 1.0 else float("nan")
        print(f"{kap:4.1f} {jump:5.1f} | {nv:8.4f} | {sv:9.4f} "
              f"{np.median(sg_):5.2f} {100*rm_s:6.1f}% | {cv:9.4f} "
              f"{np.median(cg_):5.2f} {100*rm_c:6.1f}%")
        rows.append(dict(kappa=kap, jump=jump, nash=nv,
                         shade_smooth=sv, gamma_n_smooth=float(np.median(sg_)),
                         shade_cliff=cv, gamma_n_cliff=float(np.median(cg_)),
                         removed_smooth=rm_s, removed_cliff=rm_c))

print()
rs = [r["removed_smooth"] for r in rows]
rc = [r["removed_cliff"] for r in rows]
print(f"gap removed, adder built from the smooth slope               : "
      f"{100*np.nanmin(rs):.1f}%-{100*np.nanmax(rs):.1f}%")
print(f"gap removed, adder built from the true piecewise marginal   : "
      f"{100*np.nanmin(rc):.1f}%-{100*np.nanmax(rc):.1f}%")
print("g*n: the damping step (times n) at which each variant did best")

out = os.path.join(os.path.dirname(__file__), "..", "results", "V11.json")
json.dump({"n": N, "T": T, "seeds": SEEDS, "rows": rows,
           "note": "SYNTHETIC; SHADE evaluated against the piecewise response"},
          open(out, "w"), indent=2)
print(f"wrote {os.path.relpath(out)}")
