"""Commitment-damped simultaneous SHADE, with a global convergence guarantee.

Provenance: this module, and the convergence argument written out below, were
drafted with AI assistance for the IJCAI-27 revision.  The authors must check
the argument before the paper relies on it, and the paper's Use of AI
statement must cover it.

Why this exists
---------------
SHADE as published damps the BROADCAST AGGREGATE and lets every operator
respond in full to it.  Its stability condition (gamma < 2/n) is derived on a
fixed active set, and E10 shows what that leaves open.  With the corrected
labels of scripts/relabel_E10.py and the fixed QP solver (all of E10
recomputed, scripts/rerun_E10_section_C.py), lagged SHADE at the paper's
gamma = 1.8/n converges in all 69 adversarial runs of E10 section C, but
needs about 11n rounds to stop (up to 1,462 at n = 128).  Within
gamma <= 2/n, sections A and B converge in 24 of 25 runs (the exception,
n = 32 at gamma = 0.1/n, ends at the 4,000-round cap within 1e-6 of the
planner).  Above 2/n, 19 of 57 runs do not converge: 10 stop at the cap
within 1e-6 and 9 (all at n = 64) are SLOW.

This module changes one thing.  The damping moves from the broadcast to the
operators' own commitments, and the broadcast is the exact aggregate.

Round k
-------
  1. Secure aggregation publishes y^k = sum_i x_i^k.
  2. Operator i computes its best response to its SHADE-corrected cost,

        z_i = argmin_{x in X_i}  sum_t (m_t + 2 b_t (y^k_t - x^k_it)
                                        + lam_i psi_it) x_t  +  b_t x_t^2 ,

     which is block i of the social cost C with the other operators held at
     x^k.  (Own cost a + b y plus the adder (m - a) + b (y - x_i) gives exactly
     this linear coefficient; see mech.py.)
  3. Operator i commits x_i^{k+1} = x_i^k + g_k (z_i - x_i^k).

Step rules
----------
  "fixed"  g_k = g with 0 < g <= 1/n.
  "line"   g_k minimises C along the joint direction d = z - x^k over [0, 1].
           Along a line C is a convex quadratic in g, so the minimiser is
           closed form.  It needs only aggregates: D = sum_i d_i, which one
           extra secure-aggregation round provides, and, when lam != 0, the
           scalar sum_i lam_i psi_i . d_i, which can ride in the same round.

Claim (global convergence)
--------------------------
Assume b_t >= b_min > 0 for every t.  Under either step rule,

    C(x^{k+1}) <= C(x^k) - g_eff * sum_i delta_i^k ,
    delta_i^k  := C(x^k) - C(x^k with block i replaced by z_i)
               >= b_min * ||z_i - x_i^k||^2 ,

with g_eff = g for the fixed rule and g_eff = 1/n for the line search.
Consequently C(x^k) decreases monotonically to C* = min C, every limit point of
x^k minimises C over prod_i X_i, and the aggregate y^k converges to the unique
optimal aggregate y*.

Proof
-----
Write z^(i) for x^k with block i replaced by z_i.  Because the blocks are
disjoint, x^k + g d = (1 - n g) x^k + g sum_i z^(i).  For 0 < g <= 1/n this is
a convex combination, so by convexity of C,

    C(x^k + g d) <= (1 - n g) C(x^k) + g sum_i C(z^(i))
                 =  C(x^k) - g sum_i delta_i .

The line-search step is no worse than g = 1/n, because 1/n lies in [0, 1] and
every point x^k + g d with g in [0, 1] is feasible (block i is a convex
combination of x_i^k and z_i, both in the convex set X_i).

Block i's objective has Hessian 2 diag(b), so it is (2 b_min)-strongly convex.
z_i is its minimiser over X_i, so the first-order condition at z_i and strong
convexity give delta_i >= b_min ||x_i^k - z_i||^2.

Summing the per-round decreases, sum_k sum_i ||z_i^k - x_i^k||^2
<= (C(x^0) - C*) / (g_eff b_min) < infinity, so the residual z^k - x^k -> 0.
The best response is a continuous function of x^k: it is the unique minimiser
of a strictly convex quadratic whose linear term is affine in x^k, over a fixed
compact convex set (Berge's maximum theorem).  Hence every limit point xbar of
the bounded sequence x^k satisfies z_i(xbar) = xbar_i for every i, that is,
grad_i C(xbar) . (x_i - xbar_i) >= 0 for all x_i in X_i.  Summing over i gives
the first-order condition of C over the product set, and C is convex, so xbar
is a global minimiser.  Monotonicity and continuity give C(x^k) -> C*.
Finally C is strictly convex in y (b > 0) plus a term linear in x, so every
minimiser has the same aggregate y*: if two minimisers had different
aggregates, their midpoint would have a strictly smaller cost.  A subsequence
of y^k bounded away from y* would have a limit point that is a minimiser with
a different aggregate, which is impossible, so y^k -> y*.

What is NOT claimed
-------------------
  * A rate.  The guaranteed decrease per round is (1/n) sum_i delta_i, which
    weakens with n.  R5_convergence.py reports measured rounds instead.
  * Anything under a noisy broadcast.  With differential-privacy noise on y^k
    and on the line search's aggregates, the descent inequality fails and the
    iterate only reaches a neighbourhood of y*; R5 measures how close.
  * Anything about the lagged-broadcast SHADE of mech.py and E3_main.py, which
    remains covered only by E10's local analysis.

Relation to known algorithms: this is a parallel (Jacobi) best-response scheme
with a convex-combination step, in the family analysed by Bertsekas and
Tsitsiklis (1989) for convex combinations and by Scutari et al. (2014) and
Facchinei, Scutari and Sagratella (2015) for step-size rules.  The
contribution here is only that SHADE's adder turns every operator's private
problem into a block of the social cost, so the guarantee applies.
"""
from __future__ import annotations

import numpy as np

from .core import Instance, solve_sep_qp, solve_sep_lp


def best_responses(inst: Instance, x, y_pub):
    """Every operator's SHADE best response to a published aggregate."""
    z = np.empty_like(x)
    for i in range(inst.n):
        s = y_pub - x[i]
        q = inst.m + 2.0 * inst.b * s + inst.lam[i] * inst.psi[i]
        z[i] = solve_sep_qp(q, inst.b, inst.X[i])
    return z


def block_gains(inst: Instance, x, z):
    """delta_i = C(x) - C(x with block i replaced by z_i), for every i."""
    y = x.sum(axis=0)
    out = np.empty(inst.n)
    for i in range(inst.n):
        s = y - x[i]
        q = inst.m + 2.0 * inst.b * s + inst.lam[i] * inst.psi[i]
        f_x = float(np.sum(q * x[i] + inst.b * x[i] ** 2))
        f_z = float(np.sum(q * z[i] + inst.b * z[i] ** 2))
        out[i] = f_x - f_z
    return out


def fw_gap(inst: Instance, x):
    """Frank-Wolfe certificate: C(x) - C* <= fw_gap(x).

    For convex C over the product set, C(x) - C* <= grad C(x) . (x - s) where s
    minimises the linearisation; the minimisation splits into one LP per
    operator.  This bounds the distance to the optimum without knowing C*.
    """
    y = x.sum(axis=0)
    g = 0.0
    for i in range(inst.n):
        grad = inst.m + 2.0 * inst.b * y + inst.lam[i] * inst.psi[i]
        s = solve_sep_lp(grad, inst.X[i])
        g += float(grad @ (x[i] - s))
    return max(g, 0.0)


def shade_jacobi(inst: Instance, step="line", gamma=None, K=20000,
                 x0=None, Cstar=None, targets=(1e-4, 1e-6, 1e-8),
                 rtol=1e-13, patience=5, noise=0.0, rng=None,
                 check_descent=True):
    """Run commitment-damped simultaneous SHADE.

    step      "line" (exact line search over [0, 1]) or "fixed" (gamma).
    gamma     fixed step; defaults to 1/n, the largest the claim covers.
    Cstar     optional planner value, used only to record the round at which
              C/C* - 1 first falls below each entry of `targets`.
    noise     standard deviation of Gaussian noise added to every published
              aggregate (the DP variant); the claim does not cover noise > 0.

    Stops when the relative decrease of C stays below `rtol` for `patience`
    consecutive rounds, or at K rounds.  With noise > 0 every aggregate the
    operators exchange is published with noise, the line search included, and
    the run always takes all K rounds: a noisy round can leave C unchanged or
    raise it, so a flat stretch says nothing about convergence.
    Returns a dict with the profile, the
    round count, whether the cap was hit, the rounds-to-target record, the
    largest observed violation of the descent inequality (which must be <= 0
    up to rounding when noise == 0), and the cost trace.
    """
    n = inst.n
    g_fix = (1.0 / n) if gamma is None else float(gamma)
    x = inst.feasible_start() if x0 is None else np.asarray(x0, float).copy()
    y = x.sum(axis=0)
    C = inst.social(x)
    trace = [C]
    hit = {float(t): None for t in targets}
    worst_violation = -np.inf
    flat, rounds, capped = 0, K, True
    steps = []
    for k in range(1, K + 1):
        y_pub = y if noise == 0.0 else np.maximum(
            y + noise * rng.standard_normal(inst.T), 0.0)
        z = best_responses(inst, x, y_pub)
        d = z - x
        if step == "line":
            D = d.sum(axis=0)
            if noise == 0.0:
                y_ls, D_ls = y, D
            else:
                y_ls = y_pub
                D_ls = D + noise * rng.standard_normal(inst.T)
            num = (float(np.sum((inst.m + 2.0 * inst.b * y_ls) * D_ls))
                   + inst.pen(d))
            den = 2.0 * float(np.sum(inst.b * D_ls * D_ls))
            if den > 0.0:
                g = min(1.0, max(0.0, -num / den))
            else:
                g = 1.0 if num < 0.0 else 0.0
            g_eff = 1.0 / n
        elif step == "fixed":
            g = g_fix
            g_eff = g_fix
        else:
            raise ValueError(step)
        if check_descent and noise == 0.0:
            gains = block_gains(inst, x, z)
        x = x + g * d
        y = x.sum(axis=0)
        Cn = inst.social(x)
        if check_descent and noise == 0.0:
            # the claim: C(x^{k+1}) <= C(x^k) - g_eff * sum_i delta_i
            v = (Cn - (C - g_eff * float(np.sum(gains)))) / max(1.0, abs(C))
            worst_violation = max(worst_violation, v)
        steps.append(g)
        rel = (C - Cn) / max(1.0, abs(C))
        C = Cn
        trace.append(C)
        if Cstar is not None:
            ex = C / Cstar - 1.0
            for t in hit:
                if hit[t] is None and ex <= t:
                    hit[t] = k
        if noise == 0.0 and abs(rel) <= rtol:
            flat += 1
            if flat >= patience:
                rounds, capped = k, False
                break
        else:
            flat = 0
    return dict(x=x, rounds=rounds, hit_cap=capped, rounds_to=hit,
                worst_descent_violation=float(worst_violation),
                step_median=float(np.median(steps)) if steps else None,
                step_min=float(np.min(steps)) if steps else None,
                trace=trace)


def potential_jacobi(inst: Instance, base=None, K=20000, x0=None,
                     rtol=1e-14, patience=5, gtol=1e-12):
    """Equilibrium of the uncorrected game by the same parallel scheme.

    The game in which operator i is charged base_i . x_i + sum_t b_t y_t x_it
    (base = a gives the paper's Nash equilibrium, base = m gives wedge_fixed,
    a per-operator (n, T) base gives the jitter baseline) is an exact potential
    game with potential

        Phi(x) = sum_i base_i . x_i + sum_t (b_t / 2) (y_t^2 + sum_i x_it^2)
                 + penalty(x),

    convex in x, with block i's objective (2 b_min)-strongly convex.  The
    argument in the module docstring therefore applies verbatim with Phi in
    place of C: parallel best responses with an exact line search over [0, 1]
    decrease Phi by at least (1/n) sum_i delta_i per round, and the iterate
    converges to the unique equilibrium.

    Stopping: when the largest single-operator best-response residual,
    max_i ||z_i - x_i||_inf, falls below gtol times the largest commitment, or
    when Phi stops decreasing for `patience` rounds.  The residual test is an
    equilibrium certificate, unlike a test on Phi alone.

    Returns (x, rounds, hit_cap, final_residual).
    """
    n = inst.n
    Bm = (np.broadcast_to(inst.a, (n, inst.T)) if base is None
          else np.broadcast_to(np.asarray(base, float), (n, inst.T)))
    x = inst.feasible_start() if x0 is None else np.asarray(x0, float).copy()
    y = x.sum(axis=0)

    def phi(xx, yy):
        return (float(np.sum(Bm * xx))
                + 0.5 * float(np.sum(inst.b * (yy ** 2 + (xx ** 2).sum(0))))
                + inst.pen(xx))

    P = phi(x, y)
    flat, res = 0, np.inf
    for k in range(1, K + 1):
        z = np.empty_like(x)
        for i in range(n):
            s = y - x[i]
            z[i] = solve_sep_qp(Bm[i] + inst.b * s + inst.lam[i] * inst.psi[i],
                                inst.b, inst.X[i])
        d = z - x
        res = float(np.max(np.abs(d)))
        if res <= gtol * max(1e-300, float(np.max(np.abs(x)))):
            return x, k, False, res
        D = d.sum(axis=0)
        slope = (float(np.sum(Bm * d))
                 + float(np.sum(inst.b * (y * D + (x * d).sum(0))))
                 + inst.pen(d))
        curv = float(np.sum(inst.b * (D * D + (d * d).sum(0))))
        g = min(1.0, max(0.0, -slope / curv)) if curv > 0 else 0.0
        x = x + g * d
        y = x.sum(axis=0)
        Pn = phi(x, y)
        if (P - Pn) <= rtol * max(1.0, abs(P)):
            flat += 1
            if flat >= patience:
                return x, k, False, res
        else:
            flat = 0
        P = Pn
    return x, K, True, res


def shade_gauss_seidel(inst: Instance, K=20000, x0=None, Cstar=None,
                       targets=(1e-4, 1e-6, 1e-8), rtol=1e-13, patience=5):
    """Sequential SHADE: operators respond one at a time to the EXACT current
    aggregate.  This is cyclic block descent on C, the same iteration
    baselines._planner_bcd uses to compute the planner, so it converges in
    value to C*.  It is reported for comparison only: publishing the aggregate
    after every single operator's move reveals that operator's change to
    everyone, so it does not keep SHADE's privacy property, and one sweep costs
    n aggregation rounds.
    """
    x = inst.feasible_start() if x0 is None else np.asarray(x0, float).copy()
    y = x.sum(axis=0)
    C = inst.social(x)
    hit = {float(t): None for t in targets}
    flat, rounds, capped = 0, K, True
    for k in range(1, K + 1):
        for i in range(inst.n):
            s = y - x[i]
            q = inst.m + 2.0 * inst.b * s + inst.lam[i] * inst.psi[i]
            x[i] = solve_sep_qp(q, inst.b, inst.X[i])
            y = s + x[i]
        Cn = inst.social(x)
        rel = (C - Cn) / max(1.0, abs(C))
        C = Cn
        if Cstar is not None:
            ex = C / Cstar - 1.0
            for t in hit:
                if hit[t] is None and ex <= t:
                    hit[t] = k
        if abs(rel) <= rtol:
            flat += 1
            if flat >= patience:
                rounds, capped = k, False
                break
        else:
            flat = 0
    return dict(x=x, rounds=rounds, hit_cap=capped, rounds_to=hit)
