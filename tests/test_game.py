"""Properties of the game that can be checked against known answers.

The accounting wedge m - a and the slope b are independent.  Equilibrium and planner
therefore have to coincide in two cases: without wedge and congestion, and for a
single operator without a wedge.

The two tests that need many equilibria spread them over worker processes.

Run:  python tests/test_game.py      or  python -m pytest tests/test_game.py
"""
import os
import sys
from concurrent.futures import ProcessPoolExecutor

for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_v, "1")
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "src"))

import numpy as np
from gh.core import nash, planner, Instance, Feasible, solve_sep_qp
from gh.instances import make_instance, two_slot

WORKERS = max(1, min(13, (os.cpu_count() or 2) - 2))


def check(name, cond, detail=""):
    print(f"  [{'PASS' if cond else 'FAIL'}] {name}" + (f"  {detail}" if detail else ""))
    assert cond, f"{name}  {detail}"


def test_no_wedge_no_congestion():
    """m = a and b -> 0: agent and planner objectives coincide exactly."""
    inst = make_instance(n=8, T=32, seed=1, kappa=1e-6, lam=0.3)
    inst.m = inst.a.copy()
    xn, _ = nash(inst)
    xp, _ = planner(inst)
    r = inst.social(xn) / inst.social(xp)
    check("m=a, b~0  =>  Nash == planner", abs(r - 1) < 1e-8, f"ratio={r:.12f}")


def test_n1_internalizes_congestion():
    """A single operator takes all its congestion into account, so any
    remaining gap comes from the accounting wedge."""
    inst = make_instance(n=1, T=32, seed=2, kappa=1.5)
    inst.m = inst.a.copy()                       # no wedge
    xn, _ = nash(inst)
    xp, _ = planner(inst)
    r = inst.social(xn) / inst.social(xp)
    check("n=1, m=a  =>  Nash == planner", abs(r - 1) < 1e-7, f"ratio={r:.10f}")

    inst2 = make_instance(n=1, T=32, seed=2, kappa=1.5)   # wedge restored
    xn2, _ = nash(inst2)
    xp2, _ = planner(inst2)
    r2 = inst2.social(xn2) / inst2.social(xp2)
    check("n=1, m>a  =>  gap is pure accounting", r2 > 1 + 1e-6, f"ratio={r2:.5f}")


def test_potential_is_exact():
    """Phi is an exact potential: a unilateral change moves J_i and Phi by the
    same amount."""
    rng = np.random.default_rng(3)
    inst = make_instance(n=6, T=24, seed=3, kappa=1.2, lam=0.4)
    x = inst.feasible_start()
    worst = 0.0
    for _ in range(60):
        i = rng.integers(inst.n)
        xi_new = solve_sep_qp(rng.normal(0, 50, inst.T), inst.b, inst.X[i])
        x2 = x.copy(); x2[i] = xi_new
        dJ = inst.agent_cost(x2, i) - inst.agent_cost(x, i)
        dPhi = inst.potential(x2) - inst.potential(x)
        worst = max(worst, abs(dJ - dPhi) / max(1.0, abs(dJ)))
    check("Phi is an exact potential", worst < 1e-9, f"worst rel dev={worst:.2e}")


def test_nash_is_an_equilibrium():
    """Direct incentive check: at the computed profile no operator can improve
    by any unilateral deviation (its best response is its current action)."""
    inst = make_instance(n=10, T=48, seed=4, kappa=1.4, lam=0.2)
    x, _ = nash(inst)
    y = x.sum(axis=0)
    worst = 0.0
    for i in range(inst.n):
        s = y - x[i]
        br = solve_sep_qp(inst.a + inst.b * s + inst.lam[i] * inst.psi[i],
                          inst.b, inst.X[i])
        xb = x.copy(); xb[i] = br
        gain = inst.agent_cost(x, i) - inst.agent_cost(xb, i)
        worst = max(worst, gain / max(1.0, abs(inst.agent_cost(x, i))))
    check("no profitable unilateral deviation at Nash", worst < 1e-9,
          f"max relative gain={worst:.2e}")


def _from_random_start(k):
    """Equilibrium reached from the k-th random feasible start."""
    rng = np.random.default_rng([5, k])
    inst = make_instance(n=8, T=32, seed=5, kappa=1.3, lam=0.25)
    x0 = np.stack([solve_sep_qp(rng.normal(0, 100, inst.T), inst.b, X)
                   for X in inst.X])
    return nash(inst, x0=x0, order="random", rng=rng, ftol=1e-15, patience=6)[0]


def test_uniqueness_from_random_starts():
    """Proposition 4.1: Phi is strictly convex, so the equilibrium is unique.  Best
    responses from many random feasible starts must end at the same profile.

    The check runs at a tighter tolerance than the default (ftol = 1e-11), where
    the profiles still differ by about 2e-5 on this instance.  That is a residual
    of the iteration and not a second equilibrium: the largest gain from a
    unilateral deviation is 3e-11 relative there."""
    with ProcessPoolExecutor(WORKERS) as ex:
        xs = list(ex.map(_from_random_start, range(20)))
    ref = xs[0]
    worst = max(float(np.max(np.abs(x - ref))) for x in xs) / max(1.0, float(ref.max()))
    check("20 random starts -> same equilibrium", worst < 1e-6,
          f"max relative spread={worst:.2e}")


def _nash_minus_planner(s):
    inst = make_instance(n=16, T=48, seed=100 + s, kappa=1.0 + 0.1 * s, lam=0.2)
    return inst.social(nash(inst)[0]) - inst.social(planner(inst)[0])


def test_planner_beats_nash():
    """The planner minimizes C, so C(nash) >= C(planner)."""
    with ProcessPoolExecutor(WORKERS) as ex:
        d = list(ex.map(_nash_minus_planner, range(25)))
    bad = sum(v < -1e-8 for v in d)
    check("C(Nash) >= C(planner) on 25 instances", bad == 0, f"violations={bad}")


def test_two_slot_corner_window():
    """Proposition S3.2.  Without noise all load sits in the cheap slot iff
    Delta >= b*D*(1+1/n).  Noise that spreads the load helps iff
    Delta < 2*b*D*(1-1/n).  Both hold together only for n >= 4."""
    D, beta = 100.0, 1.0
    for n in (2, 3, 4, 8, 32):
        lo = beta * D * (1 + 1 / n)          # corner threshold
        hi = 2 * beta * D * (1 - 1 / n)      # spreading-helps threshold
        nonempty = lo < hi - 1e-9 * hi       # n = 3 gives lo = hi
        if nonempty:
            delta = 0.5 * (lo + hi)
            inst = two_slot(n, D, delta, beta)
            x, _ = nash(inst)
            frac_slot1 = x[:, 0].sum() / D
            check(f"n={n}: window nonempty and equilibrium at corner",
                  frac_slot1 > 1 - 1e-6,
                  f"[{lo:.1f},{hi:.1f}) share in cheap slot={frac_slot1:.6f}")
        else:
            check(f"n={n}: window correctly empty", n < 4,
                  f"lo={lo:.1f} >= hi={hi:.1f}")


if __name__ == "__main__":
    print("Properties of the scheduling game\n")
    for f in (test_no_wedge_no_congestion, test_n1_internalizes_congestion,
              test_potential_is_exact, test_nash_is_an_equilibrium,
              test_uniqueness_from_random_starts, test_planner_beats_nash,
              test_two_slot_corner_window):
        print(f.__doc__.strip().split("\n")[0])
        f()
        print()
    print("ALL PASS")
