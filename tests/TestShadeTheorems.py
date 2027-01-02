"""Numerical checks of the guarantees for SHADE on published curves: exactness, the
convergence bounds with random participation, the loss from a wrong curve and its lower
bound, the gain from lying and the settlement that removes it."""
import itertools
import os
import sys

import numpy as np
import pytest

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path[:0] = [os.path.join(HERE, "..", "src"), os.path.join(HERE, "..", "experiments")]

from gh import Curves as curves, Fast as fast                                            # noqa: E402

T = 12


def random_game(rng, n, zero_slopes=False):
    """Small game with deadlines and delay penalties."""
    E = rng.lognormal(0, 0.6, n)
    U = E[:, None] * rng.uniform(0.15, 0.6, (n, T))
    R = np.zeros((n, T))
    for i in range(n):
        done = np.clip(np.arange(T) / rng.uniform(2, 14), 0, 1) ** 1.7
        R[i] = np.maximum.accumulate(np.minimum(0.8 * E[i] * done, 0.9 * np.cumsum(U[i])))
    a = rng.uniform(100, 300, T)
    m = a + rng.uniform(-50, 300, T)
    b = 10.0 ** rng.uniform(-0.5, 1.5, T)
    if zero_slopes:
        b[rng.random(T) < 0.4] = 0.0
    pen = rng.uniform(0, 40, (n, 1)) * np.abs(np.arange(T) - rng.uniform(0, T, (n, 1)))
    return fast.Game(a=a, m=m, b=b, E=E, U=U, R=R, pen=pen, arrival=None)


def random_curve(rng, U):
    """Nondecreasing marginal curves with flat and steep pieces."""
    Y, V = [], []
    for t in range(T):
        k = int(rng.integers(1, 6))
        Y.append(np.r_[0, np.sort(rng.uniform(0.02, 1, k)) * U[t]])
        V.append(rng.uniform(100, 300) + np.r_[0, np.cumsum(
            np.where(rng.random(k) < 0.4, 0.0, rng.uniform(0, 120, k)))])
    return curves.Curve(Y, V, rng.uniform(0, 5, T))


def feasible_point(rng, g):
    return fast.qp_batch(rng.normal(0, 1, (g.n, T)) * rng.choice([0.1, 5]),
                         10.0 ** rng.uniform(-3, 1, T), g.E, g.U, g.R)


@pytest.mark.parametrize("seed", range(4))
def test_fixed_points_are_the_optima(seed):
    """At the optimum no operator changes its cost by answering, and SHADE started
    anywhere reaches the same cost and, where the curve rises, the same total."""
    rng = np.random.default_rng(seed)
    g = random_game(rng, 4, zero_slopes=True)
    for cv in (curves.Curve.quadratic(g.m, g.b), random_curve(rng, g.U.sum(0))):
        x, info = curves.shade(cv, g, tol=1e-8, K=20000, vertex=True)
        assert info["certificate"] <= 1e-8
        best = curves.cost(cv, g, x)
        z = curves.block_batch(cv, x.sum(0) - x, g.pen, g.E, g.U, g.R)
        for i in range(g.n):
            w = x.copy()
            w[i] = z[i]
            assert curves.cost(cv, g, w) >= best * (1 - 1.1e-8)
        for _ in range(3):
            x2, i2 = curves.shade(cv, g, tol=1e-7, K=20000, x0=feasible_point(rng, g))
            assert i2["certificate"] <= 1e-7
            assert abs(curves.cost(cv, g, x2) / best - 1) <= 1.2e-7
    # sum_t beta_t (y_t - y*_t)^2 <= C - C*, so equal costs mean equal totals
    cv = curves.Curve.quadratic(g.m, g.b)
    runs = [curves.shade(cv, g, tol=1e-8, K=20000, vertex=True, x0=x0)
            for x0 in (None, feasible_point(rng, g))]
    c = sum(np.sqrt(i["certificate"] * curves.cost(cv, g, x)) for x, i in runs)
    d = np.abs(runs[0][0].sum(0) - runs[1][0].sum(0))
    assert np.all(np.sqrt(g.b) * d <= c + 1e-9)


@pytest.mark.parametrize("step", ["fixed", "line"])
@pytest.mark.parametrize("share", [1.0, 0.5, 0.2])
def test_convergence_bound_with_random_participation(step, share):
    rng = np.random.default_rng(11)
    g = random_game(rng, 10)
    cv = curves.Curve.quadratic(g.m, g.b)
    best = curves.cost(cv, g, curves.shade(cv, g, tol=1e-10, K=20000, vertex=True)[0])
    x0 = feasible_point(rng, g)
    runs = []
    for _ in range(40):
        _, info = curves.shade(cv, g, tol=-1.0, K=150, step=step, present=share, rng=rng,
                               x0=x0, full=True)
        t = np.array(info["trace"])
        assert np.all(np.diff(t) <= 1e-9 * abs(t[0]))        # never rises, any run
        runs.append(t - best)
    h = np.mean(runs, axis=0)
    n, k, S2 = g.n, np.arange(h.size), g.b.max() * np.sum(g.E ** 2)
    assert np.all(h <= 2 * n / (k + 2 * n) * (h[0] + 4 * S2) * (1 + 1e-9))
    if step == "line":
        m = round(share * n)
        assert np.all(h <= 2 * n / (m * k + 2 * n) * (h[0] + 12 * m * S2) * (1 + 1e-9))


def _steepest(cv):
    """Largest slope of the marginal curves, the 2 beta-bar of the theorem."""
    top = cv.tail.max()
    for Y, V, k in zip(cv.Y, cv.V, cv.nk):
        if k > 1:
            top = max(top, np.max(np.diff(V[:k]) / np.diff(Y[:k])))
    return float(top)


def _dearest_start(cv, g):
    """Everybody crowds into the slots that cost most."""
    grad = np.tile(-cv.marginal(np.zeros(g.T)), (g.n, 1)) - g.pen
    return fast.lp_batch(np.ascontiguousarray(grad), g.E, g.U, g.R)


def _round(cv, g, x, S):
    """Algorithm 1, one round in which the agents S answer."""
    y = x.sum(0)
    d = curves.block_batch(cv, y - x[S], g.pen[S], g.E[S], g.U[S], g.R[S]) - x[S]
    step = curves._line(cv, y, d.sum(0), float(np.sum(g.pen[S] * d)))
    out = x.copy()
    out[S] += step * d
    return out, step, d


@pytest.mark.parametrize("seed", range(12))
def test_one_round_of_the_rate(seed):
    """E[h+] <= (1-s) h + 6 beta-bar n sum E_i^2 s^2 for s in [0, m/n], with the
    expectation taken over all sets of m agents."""
    rng = np.random.default_rng(seed)
    n = 2 + seed % 5
    g = random_game(rng, n, zero_slopes=bool(seed % 2))
    cv = curves.Curve.quadratic(g.m, g.b) if seed % 3 == 0 else random_curve(rng, g.U.sum(0))
    best = curves.cost(cv, g, curves.shade(cv, g, tol=1e-10, K=20000, vertex=True)[0])
    c = 3 * n * _steepest(cv) * np.sum(g.E ** 2)
    x = _dearest_start(cv, g) if seed % 4 else feasible_point(rng, g)
    for _ in range(4):
        h = curves.cost(cv, g, x) - best
        for m in range(1, n + 1):
            after = np.mean([curves.cost(cv, g, _round(cv, g, x, np.array(S))[0])
                             for S in itertools.combinations(range(n), m)]) - best
            s = min(m / n, h / (2 * c)) if c > 0 else m / n
            assert after <= (1 - s) * h + c * s * s + 1e-8 * abs(best)
        z = curves.block_batch(cv, x.sum(0) - x, g.pen, g.E, g.U, g.R)
        x = x + rng.uniform(0.1, 1) / n * (z - x)


def test_line_search_takes_the_number_of_agents_out_of_the_rate():
    """From 8 to 256 agents of the same total load the line search needs no more than a
    few rounds more.  The fixed step 1/n needs rounds in proportion to n and breaks the
    bound that holds for the line search."""
    first, broken = {}, False
    for n in (8, 64, 256):
        g = random_game(np.random.default_rng(100), n)
        g = fast.Game(a=g.a, m=g.m, b=g.b * 12 / n, E=g.E, U=g.U, R=g.R, pen=g.pen, arrival=None)
        cv = curves.Curve.quadratic(g.m, g.b)
        best = curves.cost(cv, g, curves.shade(cv, g, tol=1e-9, K=20000, vertex=True)[0])
        x0, S2 = _dearest_start(cv, g), g.b.max() * np.sum(g.E ** 2)
        for step in ("line", "fixed"):
            h = np.array(curves.shade(cv, g, tol=-1.0, K=60 if step == "line" else 3 * n + 40,
                                      x0=x0, step=step, full=True)[1]["trace"]) - best
            bound = 2 / (np.arange(h.size) + 2) * (h[0] + 12 * n * S2)
            if step == "line":
                assert np.all(h <= bound * (1 + 1e-9) + 1e-8 * best)
            else:
                broken |= bool(np.any(h > bound * 1.01))
            first[step, n] = int(np.argmax(h <= 0.05 * h[0]))
    assert max(first["line", n] for n in (8, 64, 256)) <= 5
    assert first["fixed", 256] > 3 * first["fixed", 64] > 9 * first["fixed", 8] / 2
    assert broken


def test_steps_shrink_near_the_optimum():
    """Between a gap of 1e-4 and 1e-6 the answers of 128 agents point the same way, and
    the line search chooses steps of the order of 1/n.  Before, its steps are larger."""
    from N3Protocol import game
    g = game("CISO", 0.05, 0, n=128)
    cv, x, rows = curves.Curve.quadratic(g.m, g.b), g.start(), []
    for _ in range(600):
        x, step, d = _round(cv, g, x, np.arange(g.n))
        D = d.sum(0)
        alike = np.sum(g.b * D * D) / (g.n * np.sum(g.b * np.sum(d * d, axis=0)))
        gap = curves.certificate(cv, g, x) / g.cost(x)
        rows.append((gap, step * g.n, alike))
        if gap < 1e-6:
            break
    r = np.array(rows)
    early, late = r[r[:, 0] > 1e-4], r[r[:, 0] <= 1e-4]
    assert np.median(late[:, 2]) > 0.95 and 1 <= np.median(late[:, 1]) < 3
    assert np.median(early[:, 1]) > np.median(late[:, 1])


def _true_response(rng, cv, U, wiggle):
    """A nonconvex response whose slope differs from the curve by at most wiggle."""
    amp, freq, phase = (rng.uniform(0, wiggle, T), rng.uniform(1, 12, T),
                        rng.uniform(0, 6.3, T))
    shift = rng.uniform(-wiggle, wiggle, T)
    err = lambda t, y: shift[t] + amp[t] * np.sin(freq[t] * y / U[t] + phase[t])
    prim = lambda t, y: shift[t] * y - amp[t] * U[t] / freq[t] * (
        np.cos(freq[t] * y / U[t] + phase[t]) - np.cos(phase[t]))
    lo = hi = None
    for t in range(T):
        v = err(t, np.linspace(0, U[t], 4001))
        lo = v.min() if lo is None else min(lo, v.min())
        hi = v.max() if hi is None else max(hi, v.max())
    return (lambda y: cv.cost(y) + sum(prim(t, y[t]) for t in range(T))), hi - lo


@pytest.mark.parametrize("seed", range(8))
def test_loss_from_a_wrong_curve(seed):
    """The loss is at most omega times the energy moved, whatever the truth's shape."""
    rng = np.random.default_rng(100 + seed)
    g = random_game(rng, 4)
    U = np.minimum(g.U.sum(0), g.E.sum())
    cv = random_curve(rng, U)
    true, omega = _true_response(rng, cv, U, rng.choice([1.0, 30.0, 200.0]))
    x, info = curves.shade(cv, g, tol=1e-8, K=20000, vertex=True)
    J = lambda z: true(z.sum(0)) + float(np.sum(g.pen * z))
    here = J(x)
    theta = info["certificate"] * abs(curves.cost(cv, g, x))
    pool = [feasible_point(rng, g) for _ in range(300)]
    pool += [fast.fixed_signal(g, rng.uniform(0, 400, T)) for _ in range(300)]
    pool.sort(key=J)
    for z in pool[:5]:                               # improve the best by random moves
        for _ in range(200):
            w = z + rng.uniform(0, 1) * (pool[int(rng.integers(len(pool)))] - z)
            z = w if J(w) < J(z) else z
        moved = 0.5 * np.abs(z.sum(0) - x.sum(0)).sum()
        assert here - J(z) <= omega * moved + theta + 1e-9 * abs(here)
        assert moved <= g.E.sum() * (1 + 1e-12)


def test_no_rule_can_promise_much_less_than_that_bound():
    """T hours with one published number.  In world j every hour but j costs omega more.  Any
    split of the load, here random ones, loses at least (1 - 1/T) omega E in some world."""
    omega, E, a, rng = 7.0, 3.0, 5.0, np.random.default_rng(5)
    for slots in (2, 5, 24):
        for _ in range(200):
            y = E * rng.dirichlet(np.full(slots, 10.0 ** rng.uniform(-2, 1)))
            cost = np.array([np.sum((a + omega * (np.arange(slots) != j)) * y)
                             for j in range(slots)])
            loss = cost - a * E                      # the best plan runs in hour j only
            assert loss.max() >= (1 - 1 / slots) * omega * E - 1e-9
            assert loss.mean() == pytest.approx((1 - 1 / slots) * omega * E)


def _settle(cv, g, x):
    """Per operator: SHADE's settlement and the marginal-cost toll."""
    y = x.sum(0)
    inc = np.array([cv.cost(y) - cv.cost(y - x[i]) for i in range(g.n)])
    return inc, x @ cv.marginal(y)


@pytest.mark.parametrize("seed", range(6))
def test_pivot_settlement(seed):
    rng = np.random.default_rng(200 + seed)
    g = random_game(rng, 4)
    if seed % 2:
        cv = curves.Curve.quadratic(g.m, g.b)
        slope = 2 * g.b
    else:
        cv = random_curve(rng, g.U.sum(0))
        slope = np.array([max(cv.tail[t], np.max(
            np.diff(cv.V[t, :cv.nk[t]]) / np.diff(cv.Y[t, :cv.nk[t]]))) for t in range(T)])
    x, _ = curves.shade(cv, g, tol=1e-9, K=20000, vertex=True)
    P = np.sum(g.pen * x, axis=1)
    C = curves.cost(cv, g, x)
    inc, toll = _settle(cv, g, x)
    F, solo = np.zeros(g.n), []
    for i in range(g.n):
        o = g.only([j for j in range(g.n) if j != i])
        xo, _ = curves.shade(cv, o, tol=1e-9, K=20000, vertex=True)
        solo.append(curves.cost(cv, o, xo))
        F[i] = cv.cost(x.sum(0)) + P.sum() - P[i] - solo[i]
    eps = 2e-8 * abs(C)
    assert np.all(F >= inc - eps) and np.all(F <= toll + eps)
    assert np.all(F - inc <= 0.5 * np.sum(slope * x ** 2, axis=1) + eps)
    assert F.sum() >= cv.cost(x.sum(0)) - eps
    # whatever plan i declares and whatever it runs, F_i + P_i does not fall
    for i in range(g.n):
        others = [j for j in range(g.n) if j != i]
        o = g.only(others)
        honest = F[i] + P[i]
        for _ in range(12):
            lie = feasible_point(rng, g)[i]
            xo, _ = curves.shade(cv.shift(lie), o, tol=1e-9, K=20000, vertex=True)
            yo = xo.sum(0)
            run = curves.block_batch(cv, yo[None], g.pen[[i]], g.E[[i]], g.U[[i]],
                                     g.R[[i]])[0]
            total = cv.cost(yo + run) + np.sum(o.pen * xo) - solo[i] + g.pen[i] @ run
            assert total >= honest - eps
            # under SHADE's own settlement a lie gains at most sum_t beta_t lie_t^2
            gain = (inc[i] + P[i]) - (cv.cost(yo + run) - cv.cost(yo) + g.pen[i] @ run)
            assert gain <= 0.5 * np.sum(slope * lie ** 2) + eps


def test_noise_in_every_round():
    """With the fixed step the expected loss settles below 2 sqrt(w D)."""
    rng = np.random.default_rng(5)
    g = random_game(rng, 8)
    cv = curves.Curve.quadratic(g.m, g.b)
    best = curves.cost(cv, g, curves.shade(cv, g, tol=1e-10, K=20000, vertex=True)[0])
    D = 2 * g.b.max() * np.sum(g.E ** 2)
    sd = 0.02 * g.E.sum()
    x, late, w = g.start(), [], []
    for k in range(3000):
        noise = sd * rng.standard_normal(T)
        w.append(np.ptp(2 * g.b * noise) * g.E.sum())
        z = fast.qp_batch(g.m + 2 * g.b * (x.sum(0) + noise - x) + g.pen, g.b, g.E, g.U,
                          g.R)
        x = x + (z - x) / g.n
        if k >= 1500:
            late.append(g.cost(x) - best)
    if np.mean(w) <= D:
        assert np.mean(late) <= 2 * np.sqrt(np.mean(w) * D)
