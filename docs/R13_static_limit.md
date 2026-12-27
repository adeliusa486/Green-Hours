# R13: what a load-independent signal can do (plan item T3)

Provenance: derived with AI assistance for the IJCAI-27 revision on 24 December
2026, and checked numerically by `experiments/R13_static_limit.py`. The
authors must check every step before any of it enters the paper, and label it
as AI-assisted there and in the Use of AI statement.

## Setting

Social cost C(y) = sum_t V_t(y_t), with each V_t convex and differentiable
and G_t = V_t' increasing. This covers the smooth model, where
V_t(y) = MEF_t y + beta_t y^2, and R11's measured cliff, where G_t is the
expected marginal over the observed days of curtailment
(`gh.measured_cliff.MixtureCliff`). Operator i's feasible set is

    X_i = { x >= 0 : sum_t x_t = E_i, x_t <= u_it, sum_{tau<=t} x_tau >= R_it }.

A static rule publishes a load-independent signal s in R^T. Every operator
solves min <s, x> over X_i, with ties broken by one rule that all operators
share (R11 and R1b use s_t + 1e-9 t).

## Step 1. Each X_i is a polymatroid base polytope

The prefix constraint sum_{tau<=t} x_tau >= R_it is the suffix bound
x({t+1..T}) <= E_i - R_it. The suffixes and the singletons form a laminar
family, and upper bounds on a laminar family define a polymatroid. Its
truncation at E_i is again a polymatroid, and X_i is the base polytope of the
truncation. Its rank function, the most energy X_i can put in a set S, is

    f_i(S) = E_i - max( 0, E_i - u_i(S), max_t [R_it - u_i(S and {1..t})] ).

Check: the greedy vertices built from this f_i equal the LP solver's
schedules to within 4e-16, over 1,200 random orders on R11's instances
(`check_greedy`, run on every seed).

## Step 2. Static outcomes are vertices of the aggregate set

Edmonds' greedy theorem says: for a cost vector s, sort the hours by s,
breaking ties by the shared rule, into an order pi. The vertex
x_pi(k) = f_i(S_k) - f_i(S_{k-1}), with S_k the first k hours of pi, then
minimises <s, x> over X_i. So:

(a) A static rule's schedule depends on s only through the order pi(s), and
    every operator uses the same order.
(b) Sums of polymatroids are polymatroids with summed ranks, and greedy
    vertices add. The static aggregate is therefore y(s) = g_pi(F), the greedy
    vertex of Y = sum_i X_i for F = sum_i f_i. Every vertex of Y arises from
    some order. So the outcomes static signals can produce are exactly the
    vertices of the aggregate feasible set, at most T! of them.

## Step 3. Consequences

Proposition. Let y* = argmin_{y in Y} C(y), unique when the G_t are strictly
increasing.

(i) Support. The oracle signal s* = G(y*) supports the optimum. By the KKT
    conditions, every x*_i minimises <s*, x> over X_i. The planner's
    schedule is one best response to s*.
(ii) Selection. If y* is not a vertex of Y, no load-independent signal with
    a shared tie-break reaches C*. The best any such signal can do is
    Gamma = min over vertices v of Y of C(v) - C*, and Gamma > 0. The oracle
    signal fails at selection, not at information. Its ties are exactly the
    hours where operators are fractional at y*, and a shared tie-break sends
    every operator to the same end of each tie.
(iii) A load-responsive charge does reach C*. If operator i faces
    G(y_-i + x_i), its best response is the block minimiser of C. The planner
    is a fixed point, which R11's certified Gauss-Seidel planner computes.
    SHADE's adder with G in place of the smooth marginal is the same charge.

When is y* far from every vertex? When marginal cost rises steeply with load
on the range flexible load spans, the optimum spreads load to equalise G_t
across many hours. In the smooth model, beta is tiny at today's share, G is
nearly flat in y, and the optimum sits at or near a vertex. That is why the
static MEF rule closes 99.3% there. Measured curtailment puts a steep step
into G_t, between about 0 and m_hi, inside the range of flexible load, and
pulls y* inside Y.

## What is proved and what is measured

Steps 1 and 2 and the proposition are proofs, modulo the laminar-polymatroid
fact (standard) and the closed-form rank function (checked numerically to
1e-16, and to be proved line by line by the authors). The search in R13 is
hill climbing over hour orders from five structured starts (smooth MEF, G(0),
G(y*), m_hi, the order of y*) and 40 random ones. The best order it finds is
a lower bound on the best static closure: some static signal reaches it.
Equivalently, its excess is an upper bound on Gamma.

## Step 4. Gamma exactly (R13b)

The measured cost is separable, C(y) = sum_t V_t(y_t). For the greedy vertex
of an order pi, the values on the first k hours S_k depend only on the order
inside S_k, since y(pi_j) = f(S_j) - f(S_{j-1}) for j <= k. So the best cost
of the hours in a set S, over all orders that put S first,

    B(empty) = 0,    B(S) = min_{t in S} [ B(S - t) + V_t(f(S) - f(S - t)) ],

and min over all 24! orders of C(y_pi) = B(V). This is the Held-Karp
recursion over 2^24 = 16,777,216 hour sets. `experiments/R13b_exact_static.py`
computes f on every set for every operator (bit doubling: u_i(S + t) =
u_i(S) + u_it, and S & {0..t} is the set index modulo 2^(t+1), so the deadline
term is a broadcast with no gather), then B layer by layer in |S|. It
checks the rank table against R13's per-operator greedy vertex on random
orders (agreement to 1e-15), reads the minimising order back from the stored
last hours, and recomputes its cost with R13.greedy_outcome and cl.cost
(agreement to 1e-9 relative). One instance takes about 8 minutes and 1 GB.

So Gamma is computed, not bounded: the best static closure in the table is
the maximum over every load-independent signal with a shared tie-break.

## Results (results/R13_parts/*.json, results/R13b_exact_static.json)

CAISO, System curtailment, July-December 2024, R11's instances, six seeds per share. Cells are % of the Nash-to-planner gap closed.

| | 0.38% | 0.76% | 1.90% |
|---|---|---|---|
| Oracle G(y*), shared tie-break | 49.0 (15.2 to 86.7) | 77.3 (71.7 to 81.8) | 74.9 (71.1 to 79.9) |
| Oracle G(y*), reversed tie-break | 44.0 (15.2 to 86.7) | 77.3 (71.7 to 81.8) | 74.9 (71.1 to 79.9) |
| Oracle G(y*), independent ties (10 draws) | 64.9 (49.4 to 86.2) | 86.5 (82.7 to 92.5) | 87.7 (83.4 to 92.2) |
| Best order found by search | 94.9 (94.2 to 95.7) | 96.2 (95.6 to 96.9) | 96.1 (95.2 to 96.9) |
| Best static signal, exact (R13b) | 94.9 (94.2 to 95.7) | 96.2 (95.6 to 96.9) | 96.1 (95.2 to 96.9) |
| Support gap of G(y*), worst seed | 3.3e-10 | 5.7e-17 | 1.5e-09 |

Mean over seeds, range over seeds in brackets.

- The exact optimum over all 24! orders equals the search's best order on all 18 instances, to three decimals. The search starts from the smooth-MEF order and found the optimum from that start every time.
- So the best any load-independent signal with a shared tie-break can do is 94.2% to 96.9% of the gap. Gamma > 0 on every instance: no static signal reaches the planner. The best order is not publishable: finding it took about 250,000 trial outcomes on the operators' private constraints.
- The oracle signal supports the planner (gap at most 1.5e-9 of the cost) and still closes only 15% to 87% per seed with the shared tie-break.
- The oracle's closure is fragile. G(y*) is equal across the hours where operators are fractional at y*, and the shared tie-break (1e-9 t) decides the order among them. Inside the curtailment headroom the marginal cost is almost flat (curvature 1e-3 of the median), so two near-optimal planner runs (certificate 1e-10) can differ in y* on those hours and so in which hours tie. A likely result: R11's stored oracle runs and R13's reruns of the same instances agree on 15 of 18 seeds and differ on three (0.38% seed 4: 67.1% against 86.7%; 1.9% seeds 1 and 2: 73.0% and 72.7% against 71.5% and 74.1%). Quote the oracle as a range over seeds and tie-breaks, not as one mean.
- A load-responsive charge G(y_-i + x_i) closes 100% (R11's certified planner is its fixed point).
