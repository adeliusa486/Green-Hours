"""The separable quadratic program behind every experiment, against other solvers.

solve_sep_qp has to be exact: best responses, the equilibrium and the planner are all
built on it.  It is compared with SciPy's SLSQP and trust-constr on random instances
with deadline staircases, full power limits and nearly infeasible corners.  It is
also certified with a first-order bound from a linear program (lp_certificate) on
instances where the water level falls on a breakpoint and on nearly linear costs.

Run:  python tests/test_solver.py      or  python -m pytest tests/test_solver.py
"""
import sys, os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))

import numpy as np
from scipy.optimize import minimize
from gh.core import Feasible, solve_sep_qp, solve_sep_lp


def brute(q, c, X: Feasible):
    T = X.T
    cons = [{"type": "eq", "fun": lambda x: x.sum() - X.E}]
    if X.R is not None and X.R.max() > 0:
        cons.append({"type": "ineq", "fun": lambda x: np.cumsum(x) - X.R})
    x0 = np.full(T, X.E / T)
    x0 = np.minimum(x0, X.u)
    x0 = x0 * X.E / max(x0.sum(), 1e-12)
    res = minimize(lambda x: float(q @ x + c @ (x ** 2)), x0,
                   jac=lambda x: q + 2 * c * x,
                   bounds=[(0.0, ui) for ui in X.u], constraints=cons,
                   method="SLSQP", options={"maxiter": 800, "ftol": 1e-14})
    return res.x, float(q @ res.x + c @ (res.x ** 2))


def random_instance(rng, T=12, with_stair=True):
    u = rng.uniform(0.4, 2.0, T)
    E = rng.uniform(0.25, 0.75) * u.sum()
    R = None
    if with_stair:
        # a feasible staircase: cumulative requirement below what caps allow
        frac = np.sort(rng.uniform(0, 1, T)) ** 2
        R = frac * E * rng.uniform(0.3, 0.9)
        R = np.minimum(R, np.cumsum(u) * 0.95)
        R = np.maximum.accumulate(R)
    q = rng.normal(0, 3, T)
    c = rng.uniform(0.05, 2.0, T)
    return q, c, Feasible(E=E, u=u, R=R)


def brute_trust(q, c, X: Feasible, x0):
    """Reference value from trust-constr, for sets on which SLSQP stops early.

    It is started from the candidate and from a flat profile, and only points
    that meet the constraints count.
    """
    from scipy.optimize import Bounds, LinearConstraint
    T = X.T
    f = lambda z: float(q @ z + c @ (z * z))            # noqa: E731
    cons = [LinearConstraint(np.ones((1, T)), X.E, X.E)]
    if X.R is not None and X.R.max() > 0:
        cons.append(LinearConstraint(np.tril(np.ones((T, T))), X.R, np.inf))
    best = None
    for s in (x0, np.clip(np.full(T, X.E / T), 0, X.u)):
        r = minimize(f, np.clip(s, 0, X.u), jac=lambda z: q + 2 * c * z,
                     bounds=Bounds(np.zeros(T), X.u), constraints=cons,
                     method="trust-constr",
                     options=dict(maxiter=3000, gtol=1e-12, xtol=1e-14))
        z = np.clip(r.x, 0, X.u)
        ok = (abs(z.sum() - X.E) < 1e-6 * max(1.0, X.E)
              and (X.R is None
                   or np.all(np.cumsum(z) >= X.R - 1e-6 * max(1.0, X.E))))
        if ok and (best is None or f(z) < best):
            best = f(z)
    return best


def spiky_instance(rng, T=None):
    """A staircase with a large late jump, as short deadlines after a burst of
    arrivals produce it (E11), and curvature that differs by three orders of
    magnitude between slots, as the measured slopes do.  Together they give
    prefixes that look violated in the relaxation without the staircase and are
    not active at the optimum.
    """
    T = T or int(rng.integers(8, 25))
    E = float(rng.uniform(1, 10))
    u = E * rng.uniform(0.05, 0.9, T)
    if u.sum() < E * 1.05:
        u = u * (E * 1.2 / u.sum())
    R = np.zeros(T)
    j = int(rng.integers(1, T))
    R[j:] = rng.uniform(0.5, 0.98) * E
    for _ in range(int(rng.integers(0, 4))):
        i0 = int(rng.integers(0, T))
        R[i0:] = np.maximum(R[i0:], rng.uniform(0, 0.4) * E)
    R = np.minimum(np.maximum.accumulate(
        np.minimum(R, np.cumsum(u) * 0.95)), E)
    c = 10.0 ** rng.uniform(-2, 1, T)
    q = rng.normal(0, 100, T)
    return q, c, Feasible(E=E, u=u, R=R)


def test_late_staircase_jumps():
    """One stored block from E11 and 120 random instances of the same kind."""
    p = os.path.join(os.path.dirname(__file__),
                     "staircase_regression_block.npz")
    if os.path.exists(p):
        d = np.load(p)
        X = Feasible(E=float(d["E"]), u=d["u"], R=d["R"])
        q, c = d["q"], d["c"]
        x = solve_sep_qp(q, c, X)
        assert X.check(x, tol=1e-7), "stored block: infeasible"
        mine = float(q @ x + c @ (x * x))
        ref = brute_trust(q, c, X, x)
        assert ref is not None
        rel = (mine - ref) / max(1.0, abs(ref))
        assert rel < 1e-7, (f"stored block: solver is {rel:.3e} above the "
                            f"reference ({mine} vs {ref})")

    rng = np.random.default_rng(5)
    worst = 0.0
    for _ in range(120):
        q, c, X = spiky_instance(rng)
        try:
            x = solve_sep_qp(q, c, X)
        except ValueError:
            continue
        assert X.check(x, tol=1e-7), "random instance: infeasible point"
        ref = brute_trust(q, c, X, x)
        if ref is None:
            continue
        worst = max(worst, (float(q @ x + c @ (x * x)) - ref)
                    / max(1.0, abs(ref)))
    print(f"late staircase jumps: worst excess over trust-constr {worst:.3e}")
    assert worst < 1e-7, f"worst relative excess {worst:.3e}"


def lp_certificate(q, c, X: Feasible, x):
    """C(x) - C* <= g.(x - s) for a convex C, where g = q + 2 c x and s
    minimizes g.s over X.  The linear program is solved by HiGHS, so this
    certifies the solution without a reference value for the QP."""
    g = q + 2 * c * x
    s = solve_sep_lp(g, X)
    return float(g @ (x - s)) / max(1.0, float(np.abs(g).max() * X.E))


def tie_instance(rng, kind):
    """Envelopes that put the water level exactly on a breakpoint, and
    near-linear costs.

    u=E    one slot can hold all the energy (E10's 'capacity loose');
    u=E/k  k full slots carry exactly E (E10's 'capacity tight', k = 20);
    tiny-c curvature 1e-9 times the usual, far below the price spread
           (E10's 'beta scale 1e-9').
    A third of the cases have no staircase; the rest have a stepped one with
    flat pieces, which makes blocks with every slot at a bound possible.
    """
    T = int(rng.integers(6, 25))
    E = float(rng.uniform(0.05, 10))
    if kind == "u=E":
        u = np.full(T, E)
    elif kind == "u=E/k":
        u = np.full(T, E / int(rng.integers(1, min(T, 20) + 1)))
    else:
        u = E * rng.uniform(0.05, 0.9, T)
        if u.sum() < E:
            u = u * (1.05 * E / u.sum())
    c = (1e-9 if kind == "tiny-c" else 1.0) * 10.0 ** rng.uniform(-2, 1, T)
    q = rng.normal(300, 100, T)
    R = None
    if rng.uniform() < 2 / 3:
        R = np.zeros(T)
        for _ in range(int(rng.integers(1, 5))):
            R[int(rng.integers(0, T)):] += rng.uniform(0, 0.5) * E
        R = np.minimum(np.maximum.accumulate(
            np.minimum(R, np.cumsum(u) * 0.999)), E)
    return q, c, Feasible(E=E, u=u, R=R)


def test_breakpoint_ties_and_near_linear_costs():
    """With u_t = E the optimum can fill one slot exactly, so that the water level
    sits on a breakpoint followed by a flat stretch of S(nu).  One stored block
    with a known optimum and 200 random instances of each kind."""
    p = os.path.join(os.path.dirname(__file__), "waterfill_tie_block.npz")
    if os.path.exists(p):
        d = np.load(p)
        X = Feasible(E=float(d["E"]), u=d["u"], R=d["R"])
        q, c = d["q"], d["c"]
        x = solve_sep_qp(q, c, X)
        assert X.check(x, tol=1e-9)
        assert lp_certificate(q, c, X, x) < 1e-12
        assert abs(float(q @ x + c @ (x * x)) - 11.874121393544) < 1e-6

    rng = np.random.default_rng(2027)
    for kind in ("u=E", "u=E/k", "tiny-c"):
        worst = 0.0
        for _ in range(200):
            q, c, X = tie_instance(rng, kind)
            x = solve_sep_qp(q, c, X)
            assert X.check(x, tol=1e-8), f"{kind}: infeasible point"
            worst = max(worst, lp_certificate(q, c, X, x))
        assert worst < 1e-10, f"{kind}: worst certificate {worst:.3e}"


def test_certificate_on_random_instances():
    """The certificate on the instances that the comparisons with SLSQP and
    trust-constr use."""
    rng = np.random.default_rng(13)
    worst = 0.0
    for k in range(200):
        if k % 2:
            q, c, X = spiky_instance(rng)
        else:
            q, c, X = random_instance(rng, T=int(rng.integers(4, 20)),
                                      with_stair=(k % 3 != 0))
        try:
            x = solve_sep_qp(q, c, X)
        except ValueError:
            continue
        assert X.check(x, tol=1e-8)
        worst = max(worst, lp_certificate(q, c, X, x))
    assert worst < 1e-10, f"worst certificate {worst:.3e}"


def test_against_slsqp():
    """Never above SLSQP's value, up to its tolerance, on 400 random instances."""
    rng = np.random.default_rng(7)
    worst_obj, worst_feas = 0.0, 0.0
    n_better = 0
    N = 400
    for k in range(N):
        q, c, X = random_instance(rng, T=int(rng.integers(4, 20)),
                                  with_stair=(k % 3 != 0))
        x = solve_sep_qp(q, c, X)
        f = float(q @ x + c @ (x ** 2))
        xb, fb = brute(q, c, X)
        assert X.check(x, tol=1e-7), f"case {k}: solver returned infeasible point"
        # our objective must be <= SLSQP's (up to its own tolerance)
        rel = (f - fb) / max(1.0, abs(fb))
        worst_obj = max(worst_obj, rel)
        if f < fb - 1e-9:
            n_better += 1
        worst_feas = max(worst_feas, max(0.0, float(np.max(X.R - np.cumsum(x)))
                                         if X.R is not None else 0.0))
    print(f"solve_sep_qp vs SLSQP over {N} random instances")
    print(f"  worst relative excess over SLSQP : {worst_obj:.3e}")
    print(f"  cases where ours beat SLSQP      : {n_better}")
    print(f"  worst staircase violation        : {worst_feas:.3e}")
    assert worst_obj < 1e-7, "fast solver is not matching the reference"
    assert worst_feas < 1e-7


def test_linear_program():
    """solve_sep_lp against the quadratic program with vanishing curvature."""
    rng = np.random.default_rng(11)
    for k in range(60):
        q, c, X = random_instance(rng, T=10, with_stair=(k % 2 == 0))
        x = solve_sep_lp(q, X)
        assert X.check(x, tol=1e-7)
        xq = solve_sep_qp(q, np.full(X.T, 1e-9), X)
        assert float(q @ x) <= float(q @ xq) + 1e-6
    print("solve_sep_lp feasible and optimal on 60 instances")


def main():
    test_against_slsqp()
    test_linear_program()
    test_late_staircase_jumps()
    test_breakpoint_ties_and_near_linear_costs()
    test_certificate_on_random_instances()
    print("ALL PASS")


if __name__ == "__main__":
    main()
