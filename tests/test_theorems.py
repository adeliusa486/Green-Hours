"""Numerical audit of the theorems in the paper and the supplement.

The checks do not reuse the derivations.  Each one starts from the definitions
of the model and tries to break the statement on random instances.

  T1  Proposition 4.1   Phi is an exact potential.
  T2  Lemma 4.2         dC/dx_it - dJ_i/dx_it = (MEF-AEF) + beta*(y - x_i),
                        as an identity in x and not only at an optimum.
  T3  Theorem 4.3       PoA <= max(3/2, max MEF/AEF), maximum over active slots.
  T4  Supplement        the bound for a general convex response,
                        PoA <= (3/2) * max(rho,1) / min(sigma,1).
  T5  Supplement        independent signal noise at an interior equilibrium:
                        no first-order effect on E[C], a rise of order sigma^2.
  T6  Supplement        the two-slot thresholds, and that the window between
                        them is empty exactly for n <= 3.
  T7  Theorem 5.1       every fixed point of SHADE minimizes C, and the
                        aggregate is unique.
  T8  not in the text   an eps-Nash profile of the corrected game satisfies
                        C - C* <= n*max(2 eps, 2 sqrt(2) E sqrt(beta eps)).
                        The simpler C - C* <= n*eps is false, and T8 keeps a
                        counterexample that shows it.
  T9  Supplement        the rank function f_i(S): the greedy plan it gives for
                        an order of the hours solves the linear program for
                        every signal with that order.
  T10 Supplement        settled plans under a wrong broadcast form an eps-Nash
                        equilibrium with eps <= E_i osc(2 beta (yhat - y)).
  T11 not in the text   a false plan lowers the liar's cost by at most
                        2 sqrt(2) beta E_i^2.  The supplement has a sharper bound.

TestShadeTheorems.py and TestAgentTheorems.py hold the checks of the other theorems
and propositions.

Run:  python test_theorems.py   (the checks run side by side, one process each)
"""
import contextlib
import io
import os
import sys
from concurrent.futures import ProcessPoolExecutor

for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_v, "1")

import numpy as np
from scipy.optimize import linprog

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)),
                                "..", "src"))

from gh.core import (Feasible, Instance, nash, planner, solve_sep_qp,  # noqa: E402
                     nash_two_slot)
from gh.baselines import planner_value                                # noqa: E402

FAIL = []


def check(name, ok, detail=""):
    print(f"  [{'PASS' if ok else 'FAIL'}] {name}  {detail}")
    if not ok:
        FAIL.append(name)


def rand_instance(rng, n=None, T=None, lam=0.0, cap=None):
    T = T or int(rng.integers(5, 14))
    n = n or int(rng.integers(2, 7))
    a = rng.uniform(60.0, 380.0, T)
    m = a * rng.uniform(1.02, 3.2, T)
    b = rng.uniform(1e-3, 8e-2, T)
    X = []
    for _ in range(n):
        E = float(rng.uniform(2.0, 15.0))
        u = np.full(T, E * (cap if cap else rng.uniform(0.25, 1.0)))
        while u.sum() < E * 1.05:
            u = u * 1.4
        X.append(Feasible(E=E, u=u, R=None))
    psi = rng.uniform(0.0, 1.0, (n, T))
    return Instance(a=a, m=m, b=b, X=X, psi=psi, lam=np.full(n, float(lam)))


# ---------------------------------------------------------------- T1, T2
def t1_t2():
    rng = np.random.default_rng(11)
    worst_pot, worst_lem = 0.0, 0.0
    for _ in range(200):
        inst = rand_instance(rng, lam=float(rng.uniform(0, 40)))
        x = inst.feasible_start()
        i = int(rng.integers(0, inst.n))
        xi2 = solve_sep_qp(rng.uniform(-5, 5, inst.T), np.ones(inst.T), inst.X[i])
        x2 = x.copy(); x2[i] = xi2
        dJ = inst.agent_cost(x2, i) - inst.agent_cost(x, i)
        dP = inst.potential(x2) - inst.potential(x)
        worst_pot = max(worst_pot, abs(dJ - dP) / max(1.0, abs(dJ)))

        # Lemma 4.2 as an identity in x, by finite differences
        y = x.sum(0); h = 1e-5
        t = int(rng.integers(0, inst.T))
        e = np.zeros_like(x); e[i, t] = h
        dC = (inst.social(x + e) - inst.social(x - e)) / (2 * h)
        dJi = (inst.agent_cost(x + e, i) - inst.agent_cost(x - e, i)) / (2 * h)
        pred = (inst.m[t] - inst.a[t]) + inst.b[t] * (y[t] - x[i, t])
        worst_lem = max(worst_lem, abs((dC - dJi) - pred) / max(1.0, abs(pred)))
    check("T1 Phi is an exact potential", worst_pot < 1e-9, f"worst {worst_pot:.2e}")
    check("T2 Lemma 4.2 holds as an identity in x", worst_lem < 1e-5,
          f"worst {worst_lem:.2e}")


# ---------------------------------------------------------------- T3
def t3():
    rng = np.random.default_rng(12)
    worst = 0.0
    viol = 0
    for _ in range(250):
        inst = rand_instance(rng, lam=float(rng.choice([0.0, 20.0])))
        xn = nash(inst, tol=1e-11)[0]
        Cs = planner_value(inst)
        xp = planner(inst, tol=1e-11)[0]
        A = (xn.sum(0) > 1e-9) | (xp.sum(0) > 1e-9)
        eta = float(np.max(1.0 - inst.a[A] / inst.m[A]))
        poa = inst.social(xn) / Cs
        bound = max(1.5, 1.0 / (1.0 - eta))
        if poa > bound + 1e-9:
            viol += 1
        worst = max(worst, poa / bound)
    check("T3 PoA bound never violated", viol == 0,
          f"{viol}/250 violations, worst ratio to bound {100*worst:.1f}%")


# ---------------------------------------------------------------- T4
def t4():
    """A convex response with a kink in place of the quadratic one."""
    rng = np.random.default_rng(13)
    viol_raw = viol_clip = 0
    for _ in range(150):
        lam = float(rng.choice([0.0, 25.0]))
        inst = rand_instance(rng, lam=lam)
        T = inst.T
        Etot = sum(Xi.E for Xi in inst.X)
        H = rng.uniform(0.1, 0.6, T) * Etot          # headroom per slot
        jump = float(rng.uniform(2.0, 8.0))

        def true_inc(y):                              # E_t(D+y) - E_t(D)
            lo = np.minimum(y, H)
            hi = np.maximum(y - H, 0.0)
            return (inst.m * lo + inst.b * lo ** 2
                    + jump * inst.m * hi + jump * inst.b * hi ** 2
                    + 2.0 * jump * inst.b * lo * hi)

        def C_true(x):
            return float(np.sum(true_inc(x.sum(0)))) + inst.pen(x)

        # rho / sigma over the reachable range, per slot
        ymax = np.minimum(sum(Xi.u for Xi in inst.X), Etot)
        rho = np.zeros(T); sig = np.zeros(T)
        for t in range(T):
            yy = np.linspace(max(ymax[t], 1e-9) / 2000, max(ymax[t], 1e-9), 2000)
            lo = np.minimum(yy, H[t]); hi = np.maximum(yy - H[t], 0.0)
            tr = (inst.m[t] * lo + inst.b[t] * lo ** 2
                  + jump * inst.m[t] * hi + jump * inst.b[t] * hi ** 2
                  + 2.0 * jump * inst.b[t] * lo * hi)
            per = yy * (inst.a[t] + inst.b[t] * yy)
            r = tr / per
            rho[t] = r.max(); sig[t] = r.min()

        xn = nash(inst, tol=1e-11)[0]
        # planner for the TRUE response, by block descent on C_true
        xp = xn.copy()
        for _ in range(300):
            moved = 0.0
            for i in range(inst.n):
                s = xp.sum(0) - xp[i]
                g = 1e-4
                # local quadratic surrogate: minimizing C_true(s + x_i) exactly by
                # a fine 1-D search is too slow, so use a gradient step with the
                # exact derivative and project
                y = s + xp[i]
                lo = np.minimum(y, H); hi = np.maximum(y - H, 0.0)
                grad = np.where(y <= H, inst.m + 2 * inst.b * y,
                                jump * (inst.m + 2 * inst.b * (y - H))
                                + inst.m + 2 * inst.b * H)
                grad = grad + inst.lam[i] * inst.psi[i]
                new = solve_sep_qp(grad - 2.0 * g * xp[i], np.full(inst.T, g),
                                   inst.X[i])
                moved = max(moved, float(np.max(np.abs(new - xp[i]))))
                xp[i] = new
            if moved < 1e-10:
                break
        poa = C_true(xn) / C_true(xp)
        braw = 1.5 * rho.max() / sig.min()
        bclip = 1.5 * max(rho.max(), 1.0) / min(sig.min(), 1.0)
        if poa > braw + 1e-9:
            viol_raw += 1
        if poa > bclip + 1e-9:
            viol_clip += 1
    check("T4 generalized bound, with the clip at 1", viol_clip == 0,
          f"{viol_clip}/150 violations")
    print(f"       (without the clip: {viol_raw}/150 violations.  The proof needs "
          f"the clip to absorb the delay penalty, these instances do not.)")


# ---------------------------------------------------------------- T5
def t5():
    """Interior equilibrium: E[C(sigma)] - C(0) has no first-order term in the
    size of independent signal noise and rises at order sigma^2.

    A best response has slope 1/(2*beta) in the perceived signal, so noise of
    size sigma*AEF moves a slot's load by about sigma*AEF/(2*beta).  Unless that
    is small against the load itself, a non-negativity constraint binds and the
    equilibrium is not interior.  The check therefore starts from a flat signal,
    whose equilibrium is the uniform profile, takes beta large enough for the
    active set to stay as it is, and verifies that it did.

    At the slopes measured on EIA-930 this window is narrow, below roughly one
    percent of the mean intensity.  Real forecasts are noisier than that."""
    n, T, E = 5, 5, 10.0
    sigmas = [0.0005, 0.001, 0.002, 0.004, 0.008]
    ok_pos = ok_quad = ok_intact = 0
    trials = 0
    for beta in (50.0, 200.0, 500.0):
        a = np.full(T, 300.0)
        inst = Instance(a=a, m=a * 1.5, b=np.full(T, beta),
                        X=[Feasible(E=E, u=np.full(T, E), R=None)
                           for _ in range(n)],
                        psi=np.zeros((n, T)), lam=np.zeros(n))
        c0 = inst.social(nash(inst, ftol=1e-13)[0])
        d = []
        intact = True
        for sg in sigmas:
            acc = []
            for s in range(400):
                r = np.random.default_rng(9000 + s)
                S = a[None, :] + 300.0 * sg * r.standard_normal((n, T))
                xs = nash(inst, signal=S, ftol=1e-13)[0]
                if xs.min() < 1e-9 or xs.max() > E - 1e-9:
                    intact = False
                acc.append(inst.social(xs))
            d.append(np.mean(acc) - c0)
        trials += 1
        d = np.array(d)
        if intact:
            ok_intact += 1
        if np.all(d > 0):
            ok_pos += 1
        p = np.polyfit(np.log(sigmas), np.log(d), 1)[0]
        if 1.9 < p < 2.1:
            ok_quad += 1
    check("T5 the tested equilibria really are interior", ok_intact == trials,
          f"{ok_intact}/{trials} with an unchanged active set")
    check("T5 interior: cost rises with signal noise", ok_pos == trials,
          f"{ok_pos}/{trials}")
    check("T5 interior: the rise is quadratic, no first-order term",
          ok_quad == trials, f"{ok_quad}/{trials} with exponent in (1.9,2.1)")


# ---------------------------------------------------------------- T6
def t6():
    """All load sits in the cheap slot iff Delta >= beta*D*(1+1/n), spreading
    helps iff Delta < 2*beta*D*(1-1/n), and both can hold iff n >= 4."""
    beta, D = 0.5, 200.0
    bad = 0
    for n in (2, 3, 4, 8, 32):
        lo = beta * D * (1 + 1.0 / n)
        hi = 2 * beta * D * (1 - 1.0 / n)
        for delta in np.linspace(0.2 * lo, 1.6 * max(lo, hi), 40):
            inst = _two_slot(n, D, delta, beta)
            x, _ = nash_two_slot(inst)
            corner = x[:, 0].sum() > D - 1e-7
            if corner != (delta >= lo - 1e-9):
                bad += 1
        empty = lo >= hi - 1e-12
        if empty != (n <= 3):
            bad += 1
    check("T6 two-slot thresholds and the n>=4 window", bad == 0,
          f"{bad} mismatches over 5 values of n")


def _two_slot(n, D, delta, beta):
    Ei = D / n
    a = np.array([0.0, float(delta)])
    return Instance(a=a, m=a.copy(), b=np.array([beta, beta]),
                    X=[Feasible(E=Ei, u=np.full(2, Ei), R=None) for _ in range(n)],
                    psi=np.zeros((n, 2)), lam=np.zeros(n))


# ---------------------------------------------------------------- T7
def t7():
    """SHADE's fixed point minimizes C, and its aggregate is unique."""
    rng = np.random.default_rng(15)
    worst_gap = 0.0
    worst_y = 0.0
    for _ in range(60):
        inst = rand_instance(rng, lam=0.0)
        Cs = planner_value(inst)
        n = inst.n
        x = inst.feasible_start(); yhat = x.sum(0).copy(); prev = yhat.copy()
        for _ in range(4000):
            for i in range(n):
                ymi = yhat - x[i]
                q = inst.a + inst.b * ymi + ((inst.m - inst.a) + inst.b * ymi)
                x[i] = solve_sep_qp(q, inst.b, inst.X[i])
            y = x.sum(0)
            yhat = np.maximum(prev + (1.8 / n) * (y - prev), 0.0)
            if np.max(np.abs(yhat - prev)) <= 1e-13 * max(1.0, float(np.max(yhat))):
                break
            prev = yhat
        worst_gap = max(worst_gap, inst.social(x) / Cs - 1.0)
        yp = planner(inst, tol=1e-12)[0].sum(0)
        worst_y = max(worst_y, float(np.max(np.abs(x.sum(0) - yp)))
                      / max(1.0, float(np.max(yp))))
    check("T7 SHADE fixed point attains the planner cost", worst_gap < 1e-7,
          f"worst excess {worst_gap:.2e}")
    check("T7 SHADE reaches the planner's total load", worst_y < 1e-5,
          f"worst relative |y - y*| {worst_y:.2e}")


# ---------------------------------------------------------------- T8
def unilateral_gain(inst, x):
    """Largest reduction of C that one operator can reach alone.  C is the exact
    potential of the corrected game, so this is the eps of an eps-Nash profile."""
    eps = 0.0
    for i in range(inst.n):
        s = x.sum(0) - x[i]
        xa = x.copy()
        xa[i] = solve_sep_qp(inst.m + 2.0 * inst.b * s + inst.lam[i] * inst.psi[i],
                             inst.b, inst.X[i])
        eps = max(eps, inst.social(x) - inst.social(xa))
    return eps


def random_plan(rng, X):
    return solve_sep_qp(rng.uniform(-5, 5, X.T), np.full(X.T, rng.uniform(1e-2, 1)), X)


def t8():
    """Small unilateral gains against the distance from the optimum."""
    X = [Feasible(E=1.0, u=np.array([1.0, 1.0])) for _ in range(2)]
    ce = Instance(a=np.array([100.0, 100.0]), m=np.array([100.0, 100.0]),
                  b=np.array([100.0, 100.0]), X=X,
                  psi=np.array([[1.0, 0.0], [0.0, 1.0]]),
                  lam=np.array([1.0, 1.0]))
    x = np.array([[1.0, 0.0], [0.0, 1.0]])
    eps = unilateral_gain(ce, x)
    gap = ce.social(x) - planner_value(ce)
    bound = ce.n * max(2 * eps, 2 * np.sqrt(2) * np.sqrt(100.0 * eps))
    check("T8 the two-slot example attains the bound",
          abs(gap - 2.0) < 1e-9 and abs(eps - 1 / 800) < 1e-12
          and abs(bound - 2.0) < 1e-9,
          f"C - C* = {gap:.6f}, bound {bound:.6f}, n*eps = {ce.n * eps:.6f}")

    rng = np.random.default_rng(16)
    bad, tight, over = 0, 0.0, 0
    for k in range(300):
        inst = rand_instance(rng, lam=float(rng.choice([0.0, 5.0, 40.0])))
        Cs = planner_value(inst)
        if k % 3 == 0:            # any profile at all
            x = np.array([random_plan(rng, Xi) for Xi in inst.X])
        else:                     # close to the optimum
            x = planner(inst, tol=1e-12)[0]
            z = np.array([random_plan(rng, Xi) for Xi in inst.X])
            g = 10.0 ** rng.uniform(-4, -0.5)
            x = (1 - g) * x + g * z
        eps = unilateral_gain(inst, x)
        gap = inst.social(x) - Cs
        E = max(Xi.E for Xi in inst.X)
        bound = inst.n * max(2 * eps, 2 * np.sqrt(2) * E * np.sqrt(inst.b.max() * eps))
        bad += gap > bound + 1e-9 * max(1.0, Cs)
        over += gap > inst.n * eps + 1e-9 * max(1.0, Cs)
        tight = max(tight, gap / max(bound, 1e-300) if gap > 1e-9 * Cs else 0.0)
    check("T8 C - C* <= n max(2 eps, 2 sqrt2 E sqrt(beta eps))", bad == 0,
          f"{bad}/300 violations, largest gap/bound {tight:.3f} "
          f"(n*eps itself is exceeded on {over})")


# ---------------------------------------------------------------- T9
def rank(X, S):
    """f_i(S) as the supplement writes it, for a boolean mask S of hours."""
    R = X.R if X.R is not None else np.zeros(X.T)
    late = max(R[t] - X.u[:t + 1][S[:t + 1]].sum() for t in range(X.T))
    return X.E - max(0.0, X.E - X.u[S].sum(), late)


def t9(sets=24, orders=50):
    """Greedy plan from the rank function against scipy's linear program."""
    rng = np.random.default_rng(17)
    worst_x, worst_c = 0.0, 0.0
    for _ in range(sets):
        T = int(rng.integers(6, 25))
        u = rng.uniform(0.2, 1.0, T) * (rng.random(T) > 0.15)
        E = float(rng.uniform(0.3, 0.9) * u.sum())
        z = solve_sep_qp(rng.uniform(-1, 1, T), np.ones(T), Feasible(E=E, u=u))
        R = np.cumsum(z) * np.sort(rng.uniform(0.0, 1.0, T))   # met by z
        X = Feasible(E=E, u=u, R=np.maximum.accumulate(R))
        A = -np.tril(np.ones((T, T)))
        for _ in range(orders):
            order = rng.permutation(T)
            s = np.empty(T)
            s[order] = np.cumsum(rng.uniform(0.1, 1.0, T))
            x, S, f = np.zeros(T), np.zeros(T, bool), 0.0
            for t in order:
                S[t] = True
                g = rank(X, S)
                x[t], f = g - f, g
            lp = linprog(s, A_ub=A, b_ub=-X.R, A_eq=np.ones((1, T)), b_eq=[E],
                         bounds=list(zip(np.zeros(T), u)), method="highs")
            assert lp.status == 0 and X.check(x)
            worst_c = max(worst_c, abs(s @ x - lp.fun) / abs(lp.fun))
            worst_x = max(worst_x, float(np.abs(x - lp.x).max()) / E)
    check(f"T9 the rank function on {sets * orders:,} random orders",
          worst_x < 1e-9 and worst_c < 1e-9,
          f"worst plan {worst_x:.1e}, worst cost {worst_c:.1e} (relative)")


# ---------------------------------------------------------------- T10, T11
def congested_instance(rng, spread):
    """Few operators, wide envelopes, a steep slope and marginal factors that
    differ by little (`spread`): the setting in which plans react most."""
    T, n = int(rng.integers(2, 6)), int(rng.integers(2, 5))
    m = 300.0 + spread * rng.uniform(0.0, 1.0, T)
    X = []
    for _ in range(n):
        E = float(rng.uniform(0.5, 5.0))
        X.append(Feasible(E=E, u=np.full(T, E * rng.uniform(0.8, 1.0)), R=None))
    return Instance(a=0.6 * m, m=m, b=np.full(T, float(rng.uniform(0.5, 5.0))),
                    X=X, psi=rng.uniform(0.0, 1.0, (n, T)),
                    lam=np.full(n, float(rng.choice([0.0, spread]))))


def settle(inst, error=None, fixed=None, iters=2000):
    """Plans at the fixed point of SHADE when the broadcast is y + error.
    `fixed` = (i, plan) keeps the submission of operator i at `plan`."""
    n = inst.n
    e = np.zeros(inst.T) if error is None else error
    x = inst.feasible_start()
    if fixed is not None:
        x[fixed[0]] = fixed[1]
    yhat = x.sum(0) + e
    for _ in range(iters):
        old = x.copy()
        x = np.array([old[i] if fixed is not None and i == fixed[0] else
                      solve_sep_qp(inst.m + 2 * inst.b * (yhat - old[i])
                                   + inst.lam[i] * inst.psi[i], inst.b, inst.X[i])
                      for i in range(n)])
        new = yhat + (1.8 / n) * (x.sum(0) + e - yhat)
        done = (max(np.abs(new - yhat).max(), np.abs(x - old).max())
                < 1e-12 * max(1.0, float(np.abs(new).max())))
        yhat = new
        if done:
            break
    return x, yhat


def t10():
    rng = np.random.default_rng(18)
    bad, tight = 0, 0.0
    for k in range(240):
        inst = (rand_instance(rng, lam=float(rng.choice([0.0, 20.0]))) if k % 2
                else congested_instance(rng, spread=0.1))
        scale = 10.0 ** rng.uniform(-3, 2) * sum(X.E for X in inst.X) / inst.T
        x, yhat = settle(inst, error=scale * rng.uniform(-1, 1, inst.T))
        d = 2 * inst.b * (yhat - x.sum(0))
        for i in range(inst.n):
            s = x.sum(0) - x[i]
            xa = x.copy()
            xa[i] = solve_sep_qp(inst.m + 2 * inst.b * s
                                 + inst.lam[i] * inst.psi[i], inst.b, inst.X[i])
            gain = inst.social(x) - inst.social(xa)
            bound = inst.X[i].E * (d.max() - d.min())
            bad += gain > bound + 1e-9 * max(1.0, inst.social(x))
            tight = max(tight, gain / bound)
    check("T10 gain after a wrong broadcast <= E_i osc(2 beta (yhat - y))",
          bad == 0, f"{bad} violations on 240 instances, largest gain/bound "
          f"{tight:.3f}")


def own_cost(inst, i, x):
    """J_i^c: C(x) minus the cost that the others would cause on their own."""
    r = x.sum(0) - x[i]
    return float(np.sum(x[i] * (inst.m + 2 * inst.b * r + inst.b * x[i]))
                 + inst.lam[i] * inst.psi[i] @ x[i])


def t11():
    rng = np.random.default_rng(19)
    bad, tight, pays = 0, 0.0, 0
    for k in range(240):
        inst = (rand_instance(rng, lam=float(rng.choice([0.0, 20.0]))) if k % 2
                else congested_instance(rng, spread=10.0 ** rng.uniform(-2, 1)))
        honest, _ = settle(inst)
        i = int(rng.integers(0, inst.n))
        E = inst.X[i].E
        lie = np.zeros(inst.T)               # any plan with the right total
        if rng.random() < 0.5:
            lie[int(np.argmin(inst.m))] = E
        else:
            lie = E * rng.dirichlet(np.full(inst.T, 0.3))
        x, _ = settle(inst, fixed=(i, lie))
        r = x.sum(0) - lie
        x[i] = solve_sep_qp(inst.m + 2 * inst.b * r + inst.lam[i] * inst.psi[i],
                            inst.b, inst.X[i])
        gain = own_cost(inst, i, honest) - own_cost(inst, i, x)
        bound = 2 * np.sqrt(2) * inst.b.max() * E ** 2
        bad += gain > bound + 1e-9 * max(1.0, own_cost(inst, i, honest))
        pays += gain > 1e-9
        tight = max(tight, gain / bound)
    check("T11 gain from a false plan <= 2 sqrt2 beta E_i^2", bad == 0,
          f"{bad}/240 violations, the lie pays in {pays}, "
          f"largest gain/bound {tight:.3f}")


ALL = (t1_t2, t3, t4, t5, t6, t7, t8, t9, t10, t11)


def run(f):
    """One check in its own process: (printed lines, failures)."""
    FAIL.clear()
    out = io.StringIO()
    with contextlib.redirect_stdout(out):
        f()
    return out.getvalue(), list(FAIL)


def run_all():
    failures = []
    with ProcessPoolExecutor(min(len(ALL), max(1, (os.cpu_count() or 2) - 2))) as ex:
        for text, fails in ex.map(run, ALL):
            print(text, end="", flush=True)
            failures += fails
    return failures


def test_all():
    """Entry point for pytest, which collects only functions named test_*."""
    failures = run_all()
    assert not failures, "failures: " + ", ".join(failures)


if __name__ == "__main__":
    print("test_theorems: numerical audit of the theorems\n")
    failures = run_all()
    print("\n" + ("ALL PASS" if not failures else "FAILURES: " + ", ".join(failures)))
    sys.exit(1 if failures else 0)
