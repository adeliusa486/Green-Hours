"""Exact minimiser of a separable cliff cost over the fleet's feasible set.

Provenance: written with AI assistance for the IJCAI-27 revision.

R11's planner (Gauss-Seidel sweeps plus a Frank-Wolfe step) stalls on some
one-day cliffs.  On 2024-07-02 (headroom 1063 MWh, R15's first run) it stopped
at its 400-round cap with certificates 7e-4 to 1.2e-3 on all six seeds.  This
module solves the same problem exactly from its structure.

Each X_i is the base polytope of the polymatroid with rank f_i (R13, checked
there against the LP on random orders), so Y = sum_i X_i is the base polytope
B(F) with F = sum_i f_i.  min_{y in B(F)} sum_t V_t(y_t), with V_t convex and
its marginal G_t continuous and strictly increasing, is solved by the
decomposition algorithm (Fujishige 1980, "Lexicographically optimal base of a
polymatroid with respect to a weight vector"; Groenevelt 1991, "Two algorithms
for maximizing a separable concave function over a polymatroid feasible
region"):
  1. on ground set U with rank g, take the y with y(U) = g(U) at one level
     lambda: y_t = G_t^{-1}(lambda), or 0 where G_t(0) >= lambda;
  2. if g(A) - y(A) >= 0 for every A in U, y is optimal on U;
  3. otherwise take the maximal minimiser A* of g(A) - y(A).  Some optimum is
     tight on A*, and the problem splits into g restricted to A* and g
     contracted by A*.
Every subproblem is a pair (C, U) of disjoint hour sets with rank
g(A) = F(C | A) - F(C).  F is tabulated for all 2^T hour sets
(R13b.ranks_all), so step 2 is one pass over a table.

The answer does not rest on the theory above.  An LP splits y into schedules
x_i in X_i, and R11's planner, started from them, must certify the point with
its own Frank-Wolfe certificate (gh.measured_cliff.fw_gap).
"""
import numpy as np
from scipy import sparse
from scipy.optimize import linprog

from gh.measured_cliff import planner


def _inverse(cl, rows):
    """G_t^{-1} on each slot as a function of the level, built from the nodes.

    Inside the headroom G_t has slope 2 b_lo (about 1e-8), so
    cl.marginal_inv, which divides by the slope, turns a rounding error of
    1e-10 in a breakpoint into a jump of about 0.01 MWh in y.  Interpolating
    through the nodes (G_t(p_k), p_k) is continuous by construction and never
    divides by that slope.  Past the last node the slope is 2 b_hi."""
    nodes = []
    for t in rows:
        k = int(np.isfinite(cl.pts[t]).sum())
        nodes.append((cl.Gbp[t, :k], cl.pts[t, :k], cl.ga[t, k - 1]))

    def y(lam):
        out = np.empty(len(nodes))
        for i, (g, p, s) in enumerate(nodes):
            out[i] = (p[-1] + (lam - g[-1]) / s if lam >= g[-1]
                      else np.interp(lam, g, p))
        return out
    return y


def level_point(cl, rows, K):
    """y on the slots `rows` with sum y = K at one level of the marginals.

    sum_t G_t^{-1}(lam) is continuous, non-decreasing and linear between the
    marginals' breakpoints, so the level is found exactly by locating K among
    the sums at the breakpoints and interpolating."""
    rows = np.asarray(rows, int)
    if K <= 0.0:
        return np.zeros(len(rows))
    inv = _inverse(cl, rows)
    g = cl.Gbp[rows]
    bp = np.unique(g[np.isfinite(g)])
    bp = np.append(bp, bp[-1] + max(1.0, abs(bp[-1])))   # linear past here
    S = np.array([inv(l).sum() for l in bp])
    j = int(np.searchsorted(S, K))
    if j == 0:
        lam = bp[0]
    elif j < len(bp):
        lam = bp[j - 1] + (K - S[j - 1]) * (bp[j] - bp[j - 1]) / (S[j] - S[j - 1])
    else:
        lam = bp[-1] + (K - S[-1]) * (bp[-1] - bp[-2]) / (S[-1] - S[-2])
    return inv(lam)


def decompose(cl, F, tol=1e-10):
    """argmin_{y in B(F)} sum_t V_t(y_t); F has 2^T entries, bit t = hour t.

    Returns (y, number of splits)."""
    T = cl.T
    full = (1 << T) - 1
    if len(F) != full + 1:
        raise ValueError("F must have 2^T entries")
    scale = max(float(F[full]), 1.0)
    y = np.zeros(T)
    stack, splits = [(0, full)], 0
    while stack:
        C, U = stack.pop()
        hrs = [t for t in range(T) if (U >> t) & 1]
        yU = level_point(cl, hrs, float(F[C | U] - F[C]))
        # every A in U by doubling: index C | A and y(A)
        idx = np.empty(1 << len(hrs), np.int64)
        yA = np.empty(1 << len(hrs))
        idx[0], yA[0] = C, 0.0
        for j, t in enumerate(hrs):
            h = 1 << j
            np.bitwise_or(idx[:h], 1 << t, out=idx[h:2 * h])
            np.add(yA[:h], yU[j], out=yA[h:2 * h])
        gap = F[idx] - F[C] - yA
        mn = float(gap.min())
        if not np.isfinite(mn):
            raise RuntimeError("non-finite value in the decomposition")
        if mn >= -tol * scale:
            y[hrs] = yU
            continue
        near = idx[gap <= mn + tol * scale]
        A = int(np.bitwise_or.reduce(near)) & U
        if A == U:                     # rounding: fall back to one minimiser
            A = int(idx[int(np.argmin(gap))]) & U
        if A in (0, U):
            # gap(empty) = 0 and gap(U) = g(U) - y(U) = 0 up to rounding, so
            # a minimiser below -tol is neither; reaching here means y(U)
            # missed g(U) by more than tol.
            raise RuntimeError(f"decomposition made no progress: y(U) - g(U)"
                               f" = {-float(gap[-1]):.3e}")
        stack.append((C, A))
        stack.append((C | A, U & ~A))
        splits += 1
    return y, splits


def split(Xs, y):
    """Schedules x_i in X_i with sum_i x_i = y (an LP with zero objective)."""
    n, T = len(Xs), len(y)
    nv = n * T
    A_eq = sparse.vstack([
        sparse.kron(sparse.identity(n), np.ones((1, T))),   # sum_t x_it = E_i
        sparse.kron(np.ones((1, n)), sparse.identity(T)),   # sum_i x_it = y_t
    ]).tocsr()
    b_eq = np.concatenate([[float(X.E) for X in Xs], y])
    tri = sparse.csr_matrix(-np.tril(np.ones((T, T))))
    blocks, b_ub = [], []
    for X in Xs:
        if X.R is not None and np.max(X.R) > 0:
            blocks.append(tri)
            b_ub.append(-np.asarray(X.R, float))
        else:
            blocks.append(sparse.csr_matrix((0, T)))
    A_ub = sparse.block_diag(blocks).tocsr() if b_ub else None
    b_ub = np.concatenate(b_ub) if b_ub else None
    bounds = [(0.0, float(u)) for X in Xs for u in X.u]
    res = linprog(np.zeros(nv), A_ub=A_ub, b_ub=b_ub, A_eq=A_eq, b_eq=b_eq,
                  bounds=bounds, method="highs")
    if not res.success:
        raise RuntimeError(f"split LP failed: {res.message}")
    return np.clip(res.x.reshape(n, T), 0.0, np.array([X.u for X in Xs]))


def exact_point(cl, F, Xs, cert_tol=1e-10, polish=20):
    """Decompose, split, and let R11's planner certify (and polish) the point.

    Returns the planner's dict (x, cost, rounds, cert, hist) plus the
    decomposition's own cost and number of splits."""
    y, splits = decompose(cl, F)
    x = split(Xs, y)
    r = planner(cl, Xs, x, K=polish, tol=0.0, cert_tol=cert_tol,
                patience=10 ** 9)
    r.update(cost_decomposition=cl.cost(y), splits=splits,
             split_residual=float(np.abs(x.sum(axis=0) - y).max()))
    return r
