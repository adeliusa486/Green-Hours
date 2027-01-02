"""Agents that learn from day to day, and their regret.

On day d every agent i commits a plan x_i^d.  Afterwards it learns the total y^d and what
a unit of load in each hour would have cost it.  Three settlements:

  average   J_i = sum_t x_it (a_t + b_t y_t) + P_i, today's average-factor footprint
  fixed     a published number per hour that does not react to load
  shade     sum_t [V_t(y_t) - V_t(y_t - x_it)] + P_i, whose gradient is the marginal
            factor at the realized load

Three learning rules, all fed with the gradient g_i^d of the agent's own cost.  The mean
over the hours is subtracted first, which changes nothing because all plans of an agent
have the same total:

  gradient   x^{d+1} = Proj(x^d - eta_d g^d)
  leader     x^{d+1} = Proj(x^1 - eta_d sum_{s<=d} g^s)
  perturbed  x^{d+1} = argmin over plans of (sum_{s<=d} g^s - noise) . x, which needs
             nothing but a scheduler that ranks hours

with eta_d = B_i / sqrt(2 sum_{s<=d} |g_i^s|^2) and B_i a bound on the diameter of the
agent's set.  The first rule then has regret at most sqrt(2) B_i sqrt(sum_d |g_i^d|^2).
"""
import numpy as np

from .Fast import lp_batch, qp_batch


def diameter(g):
    """Upper bound on the largest distance between two plans of each agent: plans are
    nonnegative, so |x - z|^2 <= |x|^2 + |z|^2 <= 2 E max_t u_t."""
    return np.sqrt(2.0 * g.E * np.minimum(g.U.max(1), g.E))


def project(g, Z):
    """The plan closest to Z for every agent."""
    return qp_batch(np.ascontiguousarray(-2.0 * Z), np.ones(g.T), g.E, g.U, g.R)


class Learner:
    """All agents of a game, each running the same rule on its own gradient."""

    def __init__(self, g, rule="gradient", rng=None, x0=None):
        self.g, self.rule, self.rng = g, rule, rng
        self.x = g.start() if x0 is None else x0.copy()
        self.x1 = self.x.copy()
        self.B = diameter(g)[:, None]
        self.S = np.zeros((g.n, 1))
        self.G = np.zeros((g.n, g.T))

    def update(self, grad):
        g = self.g
        v = grad - grad.mean(1, keepdims=True)
        self.S += np.sum(v * v, 1, keepdims=True)
        self.G += v
        eta = self.B / np.sqrt(2.0 * np.maximum(self.S, 1e-300))
        if self.rule == "gradient":
            self.x = project(g, self.x - eta * v)
        elif self.rule == "leader":
            self.x = project(g, self.x1 - eta * self.G)
        elif self.rule == "perturbed":
            scale = np.sqrt(self.S / (g.T * np.log(g.T)))
            self.x = lp_batch(np.ascontiguousarray(
                self.G - scale * self.rng.gumbel(size=self.G.shape)), g.E, g.U, g.R)
        else:
            raise ValueError(self.rule)
        return self.x

    def regret_bound(self):
        """What the first rule guarantees for the days seen so far, summed over agents."""
        return float(np.sum(np.sqrt(2.0) * self.B * np.sqrt(self.S)))


class Regret:
    """Regret of a sequence of plans, summed over the agents.

    gradient regret  max_z sum_d g_i^d . (x_i^d - z)
    ordinary regret  sum_d J_i(x^d) - min_z sum_d J_i(z, x_-i^d), for the average factor
    """

    def __init__(self, g):
        self.g, self.days = g, 0
        self.GS = np.zeros((g.n, g.T))
        self.lin = np.zeros(g.n)
        self.J = np.zeros(g.n)
        self.O = np.zeros((g.n, g.T))

    def add(self, x, grad):
        g, y = self.g, x.sum(0)
        self.days += 1
        self.GS += grad
        self.lin += np.sum(grad * x, 1)
        self.J += np.sum((g.a + g.b * y + g.pen) * x, 1)
        self.O += y - x

    def gradient(self):
        z = lp_batch(np.ascontiguousarray(self.GS), self.g.E, self.g.U, self.g.R)
        return float(np.sum(self.lin - np.sum(self.GS * z, 1)))

    def ordinary(self):
        g, D = self.g, self.days
        q = D * (g.a + g.pen) + g.b * self.O
        z = qp_batch(np.ascontiguousarray(q), D * g.b, g.E, g.U, g.R)
        return float(np.sum(self.J - np.sum((q + D * g.b * z) * z, 1)))


def own_gradient(g, x, charge, fixed=None):
    """Gradient of every agent's cost at the plans x under a settlement."""
    y = x.sum(0)
    if charge == "average":
        return g.a + g.b * y + g.b * x + g.pen
    if charge == "shade":
        return g.m + 2.0 * g.b * y + g.pen
    if charge == "fixed":
        return np.broadcast_to(g.m if fixed is None else fixed, x.shape) + g.pen
    raise ValueError(charge)
