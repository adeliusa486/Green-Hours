"""Numerical checks of the results on self-interested agents: the price of anarchy, the
limit of a common fixed signal, learning agents under both settlements, and the game in
which only some agents are settled by SHADE."""
import itertools
import os
import sys

import numpy as np
import pytest

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path[:0] = [os.path.join(HERE, "..", "src"), os.path.join(HERE, "..", "experiments"),
                HERE]

from TestShadeTheorems import feasible_point, random_curve, random_game   # noqa: E402
from N11PartialAdoption import mixed                                      # noqa: E402
from gh import Curves as curves, Fast as fast                             # noqa: E402
from gh.Learning import Learner, Regret, diameter, own_gradient           # noqa: E402


def poa(g):
    """Ratio of the equilibrium's cost to the optimum, and the bound of the theorem."""
    xe = fast.equilibrium(g)
    assert fast.equilibrium_gain(g, xe) < 1e-7
    xs, best, cert = fast.optimum(g, tol=1e-9)
    used = (xe.sum(0) + xs.sum(0)) > 1e-9 * g.E.sum()
    r = (g.m / g.a)[used]
    return g.cost(xe) / best, max(1.5, r.max()) / min(1.0, r.min()), cert


@pytest.mark.parametrize("seed", range(3))
def test_price_of_anarchy(seed):
    """C(x_ne) / C* <= max(3/2, max MEF/AEF), over min(1, min MEF/AEF) if a marginal
    factor lies below the average one."""
    rng = np.random.default_rng(seed)
    for k in range(40):
        g = random_game(rng, int(rng.integers(1, 7)), zero_slopes=bool(k % 2))
        g = g.but(b=np.maximum(g.b, 1e-7))           # nearly flat hours
        ratio, bound, cert = poa(g)
        assert ratio <= bound * (1 + 1e-7) + cert


@pytest.mark.parametrize("rho", [1.5, 2.0, 5.0])
def test_price_of_anarchy_is_tight(rho):
    """Two slots without a slope: everyone runs in the slot with the hidden cost."""
    e = 1e-6
    g = fast.Game(a=np.array([1.0, 1 + e]), m=np.array([rho, 1 + e]), b=np.zeros(2) + 1e-12,
                  E=np.ones(3), U=np.ones((3, 2)), R=np.zeros((3, 2)), pen=np.zeros((3, 2)),
                  arrival=None)
    ratio, bound, _ = poa(g)
    assert bound == pytest.approx(rho) and ratio == pytest.approx(rho, rel=1e-5)


@pytest.mark.parametrize("seed", range(3))
def test_price_of_anarchy_for_any_slope_of_the_charge(seed):
    """Agents pay a_t + g_t y_t, the cost has slope beta_t: C(x) / C* is at most
    max (MEF + beta U) / AEF times 1 + max g U / (2 MEF)."""
    rng = np.random.default_rng(100 + seed)
    for k in range(40):
        g = random_game(rng, int(rng.integers(1, 7)), zero_slopes=bool(k % 2))
        g = g.but(b=np.maximum(g.b, 1e-7))           # nearly flat hours
        a = g.m * rng.uniform(0.2, 1, g.T)
        slope = np.maximum(g.b, 1e-3) * 10.0 ** rng.uniform(-3, 3, g.T)
        U = np.minimum(g.U.sum(0), g.E.sum())
        charged = g.but(a=a, b=slope)
        x = fast.equilibrium(charged)
        assert fast.equilibrium_gain(charged, x) < 1e-7
        _, best, cert = fast.optimum(g, tol=1e-9)
        bound = np.max((g.m + g.b * U) / a) * (1 + np.max(slope * U / (2 * g.m)))
        assert g.cost(x) / best <= bound * (1 + 1e-7) + cert


@pytest.mark.parametrize("seed", range(3))
def test_limit_of_fixed_signals(seed):
    """Brute force over all orders of five hours: the loss of the best fixed signal lies
    between the distances of the optimum to the vertices of Y and of its face F."""
    rng = np.random.default_rng(seed)
    T = 5
    for _ in range(25):
        g = random_game(rng, int(rng.integers(1, 6)))
        E, U = g.E, np.minimum(g.U[:, :T] * 2.0, g.E[:, None])
        U *= np.maximum(1.0, 1.1 * E / U.sum(1))[:, None]
        R = np.maximum.accumulate(np.minimum(g.R[:, :T], 0.9 * np.cumsum(U, 1)), 1)
        g = g.but(a=g.a[:T], m=g.m[:T], b=g.b[:T], U=U, R=R, pen=np.zeros((g.n, T)))
        xs, best, cert = fast.optimum(g, tol=1e-12)
        ys = xs.sum(0)
        price = g.m + 2 * g.b * ys
        loss, near, face = np.inf, np.inf, np.inf
        for order in itertools.permutations(range(T)):
            s = np.empty(T)
            s[list(order)] = np.arange(T)
            x = fast.fixed_signal(g, s)
            y = x.sum(0)
            d = float(np.sum(g.b * (y - ys) ** 2))
            loss, near = min(loss, g.cost(x) - best), min(near, d)
            if price @ (y - ys) <= 1e-7 * abs(price @ ys):
                face = min(face, d)
        tol = 1e-6 * best
        assert near - tol <= loss <= face + tol
        assert np.isfinite(face)


def test_fixed_signal_depends_on_the_order_only():
    rng = np.random.default_rng(0)
    for _ in range(20):
        g = random_game(rng, 4).but(pen=np.zeros((4, 12)))
        s = rng.uniform(1, 9, 12)
        assert np.allclose(fast.fixed_signal(g, s), fast.fixed_signal(g, np.exp(3 * s)))


def test_fixed_signals_have_no_constant_factor():
    """Two hours with surplus H each and load 2H: every order fills one hour."""
    H, dirty = 10.0, 400.0
    cv = curves.Curve([[0.0, H, H + 1e-6]] * 2, [[0.0, 0.0, dirty]] * 2)
    g = fast.Game(a=np.ones(2), m=np.ones(2), b=np.zeros(2) + 1e-9, E=np.full(4, H / 2),
                  U=np.full((4, 2), H / 2), R=np.zeros((4, 2)), pen=np.zeros((4, 2)),
                  arrival=None)
    x, _ = curves.shade(cv, g, tol=1e-9)
    assert curves.cost(cv, g, x) <= 1e-3
    for s in ([0.0, 1.0], [1.0, 0.0]):
        y = fast.fixed_signal(g, np.array(s))
        assert curves.cost(cv, g, y) == pytest.approx(dirty * H, rel=1e-5)


def toll_from_the_optimum(g, total, steps=20000, tol=1e-9):
    """Multipliers of sum_i x_it = total_t in the program that minimizes
    sum_it [(a_t + b_t total_t) x_it + b_t x_it^2 / 2], by accelerated steps on the dual."""
    tau = z = np.zeros(g.T)
    q = 1.0
    for _ in range(steps):
        x = fast.qp_batch(np.tile(g.a + g.b * total + z, (g.n, 1)), g.b / 2, g.E, g.U, g.R)
        r = x.sum(0) - total
        if np.abs(r).max() <= tol * g.E.sum():
            return z
        new = z + g.b / g.n * r
        q = 1.0 if (new - tau) @ r < 0 else q
        p = (1 + np.sqrt(1 + 4 * q * q)) / 2
        z, tau, q = new + (q - 1) / p * (new - tau), new, p
    raise AssertionError("the dual steps did not settle")


@pytest.mark.parametrize("seed", range(3))
def test_fixed_toll_on_a_reacting_charge(seed):
    """A fixed number alone leaves the total at a vertex.  A fixed toll on top of the
    charge AEF_t + beta_t y_t supports the optimum, if it is computed from the optimum."""
    rng = np.random.default_rng(seed)
    for _ in range(8):
        g = random_game(rng, int(rng.integers(1, 7)))
        g = g.but(pen=np.zeros((g.n, g.T)))
        xs, best, _ = fast.optimum(g, tol=1e-12)
        toll = toll_from_the_optimum(g, xs.sum(0))
        x = fast.equilibrium(g, signal=g.a + toll)
        assert g.cost(x) <= best * (1 + 1e-10)
        assert np.allclose(x.sum(0), xs.sum(0), atol=1e-6 * g.E.sum())
        assert g.cost(fast.equilibrium(g)) > best * (1 + 1e-6)


def sequences(rng, g, days):
    """Arbitrary plans, not only learned ones."""
    yield [feasible_point(rng, g) for _ in range(days)]
    x = fast.equilibrium(g)
    yield [x if d % 2 else feasible_point(rng, g) for d in range(days)]


@pytest.mark.parametrize("seed", range(3))
def test_learning_theorem_for_arbitrary_plans(seed):
    """Parts (i) and (ii) for any sequence of plans, part (iii) for days with different
    convex responses and a wrong factor."""
    rng = np.random.default_rng(seed)
    for _ in range(6):
        g = random_game(rng, int(rng.integers(2, 6)))
        ye = fast.equilibrium(g).sum(0)
        best = fast.optimum(g, tol=1e-10)[1]
        cv = [random_curve(rng, g.U.sum(0)) for _ in range(9)]
        for X in sequences(rng, g, 9):
            avg, sh, var = Regret(g), Regret(g), Regret(g)
            e = rng.normal(0, 30, (9, g.T))
            paid = 0.0
            for d, x in enumerate(X):
                avg.add(x, own_gradient(g, x, "average"))
                sh.add(x, own_gradient(g, x, "shade"))
                var.add(x, cv[d].marginal(x.sum(0)) + e[d] + g.pen)
                paid += curves.cost(cv[d], g, x)
            dist = sum(np.sum(g.b * (x.sum(0) - ye) ** 2) for x in X)
            assert dist <= avg.ordinary() * (1 + 1e-6) + 1e-6 * best
            assert avg.ordinary() <= avg.gradient() + 1e-6 * best
            assert sum(g.cost(x) for x in X) - 9 * best <= sh.gradient() + 1e-6 * best
            z = feasible_point(rng, g)                       # any fixed joint schedule
            fixed = sum(curves.cost(c, g, z) for c in cv)
            wrong = g.E.sum() * float(np.sum(e.max(1) - e.min(1)))
            assert paid - fixed <= var.gradient() + wrong + 1e-6 * abs(fixed)


@pytest.mark.parametrize("charge", ["average", "shade"])
def test_learning_agents(charge):
    """The projected gradient rule keeps its regret bound, and the theorem then sends the
    agents to the equilibrium or to the optimum."""
    rng = np.random.default_rng(3)
    g = random_game(rng, 8)
    ye = fast.equilibrium(g).sum(0)
    best = fast.optimum(g, tol=1e-10)[1]
    nash = g.cost(fast.equilibrium(g))
    for rule in ("gradient", "leader", "perturbed"):
        L, reg, cost, dist = Learner(g, rule, np.random.default_rng(0)), Regret(g), [], []
        for d in range(1500):
            x = L.x
            grad = own_gradient(g, x, charge)
            reg.add(x, grad)
            cost.append(g.cost(x))
            dist.append(np.sum(g.b * (x.sum(0) - ye) ** 2))
            L.update(grad)
        if rule == "gradient":
            assert reg.gradient() <= L.regret_bound() * (1 + 1e-9)
        if charge == "average":
            assert np.mean(dist) <= reg.ordinary() / 1500 + 1e-9 * best
            assert abs(np.mean(cost[-50:]) - nash) <= 0.1 * (nash - best)
        else:
            assert np.mean(cost) - best <= reg.gradient() / 1500 + 1e-9 * best
            assert np.mean(cost[-50:]) - best <= 0.1 * (nash - best)


def test_diameter():
    rng = np.random.default_rng(5)
    for _ in range(30):
        g = random_game(rng, 5)
        x, z = feasible_point(rng, g), feasible_point(rng, g)
        assert np.all(np.linalg.norm(x - z, axis=1) <= diameter(g) + 1e-9)


def test_partial_adoption_has_a_weighted_potential():
    """Phi_A changes by half of an adopter's change in cost and by the full change of
    every other agent.  Its minimizer is an equilibrium of the mixed game."""
    rng = np.random.default_rng(1)
    for _ in range(12):
        g = random_game(rng, 6)
        A = rng.random(6) < 0.5
        P = lambda x: np.sum(g.pen * x, 1)

        def phi(x):
            y = x.sum(0)
            return float(np.sum(np.where(A[:, None], g.m / 2, g.a) * x)
                         + 0.5 * np.sum(g.b * y * y) + 0.5 * np.sum(g.b * x[~A] ** 2)
                         + np.sum(np.where(A, 0.5, 1.0) * P(x)))

        def own(x, i):
            o = x.sum(0) - x[i]
            if A[i]:
                return float(np.sum((g.m + g.b * (2 * o + x[i])) * x[i]) + P(x)[i])
            return float(np.sum((g.a + g.b * (o + x[i])) * x[i]) + P(x)[i])

        x, z = feasible_point(rng, g), feasible_point(rng, g)
        for i in range(6):
            w = x.copy()
            w[i] = z[i]
            want = (0.5 if A[i] else 1.0) * (own(w, i) - own(x, i))
            assert phi(w) - phi(x) == pytest.approx(want, rel=1e-7, abs=1e-6)
        x = mixed(g, A)
        o = x.sum(0) - x
        q = np.where(A[:, None], g.m + 2 * g.b * o, g.a + g.b * o) + g.pen
        z = fast.qp_batch(np.ascontiguousarray(q), g.b, g.E, g.U, g.R)
        for i in range(6):
            w = x.copy()
            w[i] = z[i]
            assert own(w, i) >= own(x, i) * (1 - 1e-6)
    assert np.allclose(mixed(g, np.zeros(6, bool)).sum(0), fast.equilibrium(g).sum(0),
                       atol=1e-5 * g.E.sum())
    assert g.cost(mixed(g, np.ones(6, bool))) <= fast.optimum(g, tol=1e-9)[1] * (1 + 1e-6)
