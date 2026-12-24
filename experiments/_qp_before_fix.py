"""The QP routine as it was before the fix, kept only for _probe_qp_fix.py.

Do not use it for results.  gh.core._waterfill_level and gh.core.solve_sep_qp
document the two faults: a wrong segment when the water level sits on a
breakpoint followed by a flat stretch (an envelope equal to E, or one that
divides E), and a staircase routine that releases a forced prefix only when
the release alone stays feasible.  The code below is verbatim.

Provenance: copied from the earlier gh/core.py for the IJCAI-27 revision.
"""
import numpy as np

from gh.core import Feasible                                     # noqa: F401


def _waterfill(q, c, E, u):
    """min sum_t (q_t x_t + c_t x_t^2)  s.t.  sum x = E, 0 <= x_t <= u_t.

    c_t > 0 strictly.  Exact and non-iterative.

    Stationarity gives x_t(nu) = clip((nu - q_t)/(2 c_t), 0, u_t), so
    S(nu) = sum_t x_t(nu) is a non-decreasing piecewise-linear function of the
    equality multiplier nu, with breakpoints where a slot leaves zero
    (nu = q_t) or reaches its envelope (nu = q_t + 2 c_t u_t).  We sort the 2T
    breakpoints, accumulate the slope and intercept of S across them, locate
    the segment containing E, and solve one linear equation.  O(T log T), and
    exact to machine precision rather than to a bisection tolerance.
    """
    q = np.asarray(q, float)
    c = np.asarray(c, float)
    u = np.asarray(u, float)

    tot_u = u.sum()
    if E < -1e-9 or E > tot_u + 1e-9:
        raise ValueError(f"infeasible: E={E}, capacity={tot_u}")
    E = min(max(E, 0.0), tot_u)
    if E >= tot_u - 1e-15:
        return u.copy()
    if E <= 1e-15:
        return np.zeros_like(u)

    inv = 1.0 / (2.0 * c)
    enter = q                      # x_t leaves 0
    leave = q + 2.0 * c * u        # x_t reaches u_t

    # event stream: (nu, dA, dB)
    nu = np.concatenate([enter, leave])
    dA = np.concatenate([inv, -inv])
    dB = np.concatenate([-q * inv, q * inv + u])
    order = np.argsort(nu, kind="stable")
    nu, dA, dB = nu[order], dA[order], dB[order]

    A = np.cumsum(dA)              # slope of S on segment ending at nu[k+1]
    B = np.cumsum(dB)              # intercept
    # S evaluated at the right end of each segment
    nxt = np.append(nu[1:], nu[-1])
    S_right = A * nxt + B
    k = int(np.searchsorted(S_right, E, side="left"))
    k = min(k, len(A) - 1)
    Ak, Bk = A[k], B[k]
    if Ak <= 1e-300:                        # flat segment: fall back one step
        j = int(np.max(np.nonzero(A > 1e-300)[0])) if np.any(A > 1e-300) else k
        Ak, Bk = A[j], B[j]
    nu_star = (E - Bk) / Ak
    x = np.clip((nu_star - q) * inv, 0.0, u)

    resid = E - x.sum()
    if abs(resid) > 1e-12 * max(1.0, E):     # only at exact breakpoint ties
        room = (u - x) if resid > 0 else x.copy()
        tot = room.sum()
        if tot > 1e-15:
            x = x + np.sign(resid) * room * (abs(resid) / tot)
    return x


def _solve_on_active_set(q, c, u, E, R, A):
    """Minimise over the box, the total-energy equality, AND the prefix
    constraints in `A` forced to EQUALITY.  The forced equalities cut the
    horizon into independent segments, each a plain water-filling problem.

    Raises ValueError if a segment cannot carry the energy the equalities
    demand of it, which is how an infeasible guess at the active set is
    detected.
    """
    idx = sorted(A)
    x = np.empty(len(q))
    lo, carried = 0, 0.0
    for k in idx:
        hi = k + 1
        seg_E = R[k] - carried
        x[lo:hi] = _waterfill(q[lo:hi], c[lo:hi], seg_E, u[lo:hi])
        carried = R[k]
        lo = hi
    if lo < len(q):
        x[lo:] = _waterfill(q[lo:], c[lo:], E - carried, u[lo:])
    return x


def solve_sep_qp(q, c, X: Feasible, _tol=1e-11):
    """min sum_t (q_t x_t + c_t x_t^2) over X, exactly.

    The deadline staircase is handled by a primal ACTIVE-SET method over the
    prefix constraints.  Starting from none of them forced, we repeatedly force
    the most-violated prefix to equality; when the iterate is feasible we test
    each forced constraint for release and drop any whose removal both keeps
    feasibility and lowers the objective.  The forced equalities partition the
    horizon, so every subproblem is one water-filling call.

    The release step is the part that matters, and it is here because leaving
    it out is wrong.  An earlier version forced the most-violated prefix and
    recursed without ever reconsidering, on the reasoning that a constraint
    violated by the relaxation must be active at the optimum.  That is true of
    a single constraint and false of a chain of them: forcing prefix k to carry
    EXACTLY R_k also forbids it from carrying more, and when a shorter prefix
    is separately forced, or when the curvature c_t varies enough across slots
    to move where the relaxation puts its mass, the optimum wants more than
    R_k there.  E11's trace-derived feasible sets -- envelopes read off
    measured peak concurrency, staircases from a short deferral horizon
    against a bursty arrival profile -- hit exactly that case, and the old
    routine returned a point 1.5% above the block optimum, which showed up as a
    social cost BELOW the planner's, an impossibility that is what exposed it.
    Random instances with a flat envelope and a smooth staircase, which is what
    the synthetic generator produces and what tests/test_solver.py sampled,
    never triggered it.  `tests/test_solver.py` now carries that instance and
    samples the family it came from.
    """
    q = np.asarray(q, float)
    c = np.asarray(c, float)
    if np.any(c <= 0):
        raise ValueError("solve_sep_qp needs strictly positive curvature; "
                         "use solve_sep_lp for linear objectives")
    R = X.R
    if R is not None:
        R = np.maximum(R, 0.0)
        if R.max() <= 1e-12:
            R = None
    if R is None:
        return _waterfill(q, c, X.E, X.u)

    u, E = X.u, X.E
    obj = lambda z: float(q @ z + c @ (z * z))          # noqa: E731
    # Seed with the greedy set the old recursion would have chosen.  It is
    # usually the right active set and always a feasible one, so the loop below
    # normally has only release steps left to do; seeding cuts the number of
    # water-filling calls by about half against starting from the empty set.
    A = set()
    x = _waterfill(q, c, E, u)
    for _ in range(len(q)):
        viol = R - np.cumsum(x)
        k = int(np.argmax(viol))
        if viol[k] <= _tol * max(1.0, E) or k in A:
            break
        A.add(k)
        try:
            x = _solve_on_active_set(q, c, u, E, R, A)
        except ValueError:
            A.discard(k)
            x = _solve_on_active_set(q, c, u, E, R, A)
            break
    for _ in range(4 * len(q) + 8):
        viol = R - np.cumsum(x)
        k = int(np.argmax(viol))
        if viol[k] > _tol * max(1.0, E):
            if k in A:                                   # cannot make progress
                break
            A.add(k)
            try:
                x = _solve_on_active_set(q, c, u, E, R, A)
            except ValueError:
                A.discard(k)
                break
            continue
        # feasible: try to release each forced constraint
        improved = False
        for k in sorted(A):
            try:
                z = _solve_on_active_set(q, c, u, E, R, A - {k})
            except ValueError:
                continue
            if np.all(np.cumsum(z) >= R - _tol * max(1.0, E)) \
                    and obj(z) < obj(x) - 1e-13 * max(1.0, abs(obj(x))):
                A.discard(k)
                x = z
                improved = True
                break
        if not improved:
            return x
    return x
