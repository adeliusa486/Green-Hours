# R12: the spread bound (plan items T1 and T2)

Provenance: derived with AI assistance for the IJCAI-27 revision on 24 December
2026, and checked numerically by `experiments/R12_spread_bound.py`. The
authors must check every step before any of it enters the paper, and label it
as AI-assisted there and in the Use of AI statement.

## Setting

The paper's model, Eqs. (1) to (4) of the AAMAS version. Operator i serves
fixed energy E_i over T slots. x_i ranges over the polytope X_i, y = sum_i x_i,
and E_tot = sum_i E_i. The social cost is
C(x) = sum_t (MEF_t y_t + beta_t y_t^2) + penalty, convex in x because
beta_t >= 0 after the floor. w_t = MEF_t - AEF_t is the accounting wedge.
x* is any planner solution.

## Lemma (first-order gap identity)

Let x^ satisfy the variational inequality of a game in which operator i
perceives the gradient g_i(x^) = grad_i C(x^) - Delta_i(x^). That is,
<g_i(x^), x_i - x^_i> >= 0 for every x_i in X_i and every i. Then

    C(x^) - C(x*) <= sum_{i,t} Delta_it(x^) (x^_it - x*_it).            (L)

Proof. C is convex, so C(x*) >= C(x^) + <grad C(x^), x* - x^>. Write
grad_i C = g_i + Delta_i. The variational inequality at x_i = x*_i gives
<g_i(x^), x^_i - x*_i> <= 0. Summing over i leaves (L).

Both games of the paper fit this form.

* Nash equilibrium (agents read AEF, Eq. (3)). Here g_it = AEF_t + beta_t y_t
  + beta_t x_it + lambda_i psi_it and grad_it C = MEF_t + 2 beta_t y_t +
  lambda_i psi_it, so Delta_it = w_t + beta_t (y_t - x_it). This is Lemma 4.2's
  internalization gap. Each J_i is convex in x_i, so the equilibrium
  satisfies the variational inequality.
* Static rule on a published signal s = MEF + e. Every operator solves the LP
  min <s, x_i> over X_i, with no congestion term (`rev_common.signal_static`).
  Here g_it = MEF_t + e_t, so Delta_it = -e_t + 2 beta_t y_t.

## Theorem (spread bound)

Let A be the slots that carry flexible load in x^ or x*, and let
D = |y^ - y*|_1 / 2 be the displaced energy, with D <= E_tot.

(a) Nash. G = C(x^ne) - C(x*) satisfies

    G <= osc_A(w) D + sum_t beta_t (y_t^2 - sum_i x_it^2)
      <= osc(w) E_tot + (1 - 1/n) sum_t beta_t U_t^2,

where osc is max minus min, y and x are taken at the equilibrium, and
U_t = min(sum_i xbar_it, E_tot) caps y_t. With lambda = 0,
C(x*) >= min_t MEF_t E_tot, so

    PoA <= 1 + osc(MEF - AEF) / min_t MEF_t
             + (1 - 1/n) sum_t beta_t U_t^2 / (min_t MEF_t E_tot).

The last term is the congestion share. It falls linearly with the flexible
share, so at small shares the bound is about 1 + osc(w)/min MEF. The
classical bound 3/(2(1 - eta)) does not shrink. Take the smaller of the two.

(b) Static rule with hourly error e.

    C(x^s) - C(x*) <= osc_A(e) D + 2 sum_t beta_t y_t (y_t - y*_t)
                   <= osc(e) E_tot + 2 sum_t beta_t y_t^2,

with y now the static aggregate. The static rule closes at least
1 - [osc(e) E_tot + 2 sum_t beta_t y_t^2] / G of the gap. So a sufficient
accuracy condition for closing a fraction 1 - eps is

    osc(e) <= eps G / E_tot - 2 sum_t beta_t y_t^2 / E_tot.

G / E_tot is the gap per MWh of flexible energy. The error that matters is
the hour-to-hour spread of the published factor's error, measured against
the gap per MWh. Its level does not matter.

Proof of (a). Expand (L) with Delta_it = w_t + beta_t (y_t - x_it). First term:
sum_t w_t (y_t - y*_t). Both profiles serve E_tot, so sum_t (y_t - y*_t) = 0
and any constant c can be subtracted from w. The positive parts of y - y*
sum to D and the negative parts to -D, and both vanish outside A, so the term
is at most D max_A w - D min_A w = osc_A(w) D. Second term:
beta_t (y_t - x_it)(x_it - x*_it) <= beta_t (y_t - x_it) x_it, because
y_t - x_it >= 0 and x*_it >= 0. Summing over i gives
beta_t (y_t^2 - sum_i x_it^2) <= (1 - 1/n) beta_t y_t^2 by Cauchy-Schwarz.
Then use y_t <= U_t, D <= E_tot and osc_A <= osc.

Proof of (b). The same steps with Delta_it = -e_t + 2 beta_t y_t. The second
term is 2 sum_t beta_t y_t (y_t - y*_t) <= 2 sum_t beta_t y_t^2.

## What it says that the classical bound does not

1. A wedge that is the same in every hour costs nothing, however large. Every
   operator's energy is fixed, so a constant added to every slot's price
   changes no schedule. Only the wedge's variation across hours distorts.
   eta, and so 3/(2(1 - eta)), measures the wedge's size relative to MEF and
   cannot see this.
2. The bound holds at n = 1 as well. The accounting part survives without
   any competitor, which is Lemma 4.2's point, now with a number.
3. For signal error, (b) turns "accuracy matters" into a threshold. A static
   signal is guaranteed to close 90% of the gap only if its error's spread
   across hours stays below a tenth of the gap per MWh. The numbers are in
   the results below.

## Results (results/R12_spread_bound.json, 24 December 2026)

E3's instances at today's share (0.38%), 20 seeds per region. Inequality (L)
holds on all 60 Nash instances and on all 540 noisy static runs.

Nash gap as excess over the planner, 100 (C/C* - 1), mean over seeds:

| | CAISO | ERCOT | PJM |
|---|---|---|---|
| Realised | 1.38% | 4.23% | 6.96% |
| (L) with x* (instance, needs the planner) | 2.85% | 10.16% | 8.12% |
| Spread bound, osc_A(w) D + Q (needs the planner) | 17.9% | 24.8% | 16.9% |
| Spread bound, equilibrium only (D <= E_tot) | 32.4% | 31.7% | 26.8% |
| Spread bound, ex ante (published factors and envelopes) | 40.2% | 36.3% | 39.2% |
| Classical 3/(2(1 - eta)) - 1 | 356% | 195% | 163% |

The ex-ante spread bound is 4 to 9 times tighter than the classical one. (L)
evaluated at x* sits within a factor of 1.2 to 2.4 of the realised gap. Inputs:
osc over 24 hours of w = MEF - AEF is 129.5 (CAISO), 165.2 (ERCOT) and 133.8
(PJM) kg/MWh, and min MEF is 356.8, 484.3 and 465.2 kg/MWh. The displaced
energy D is 67%, 82% and 70% of E_tot.

Static rule with hourly noise e = MEF sigma xi (R1b's draws, so the measured
column equals R1b's table): share of the gap closed, measured, and the lower
bound 1 - (L)/G.

| sigma | CAISO measured / bound | ERCOT | PJM |
|---|---|---|---|
| 1% | 80.0% / 52.7% | 94.9% / 89.2% | 98.9% / 98.2% |
| 2% | 48.0% / -28.5% | 80.2% / 55.7% | 93.2% / 87.6% |
| 3% | 21.9% / -122% | 74.7% / 28.6% | 86.5% / 74.2% |

The gap per MWh of flexible energy, G/E_tot, is 5.6 (CAISO), 22.2 (ERCOT) and
35.4 (PJM) kg/MWh. The regions' fragility under signal error follows the same
order (closure at 1% noise: 80.0%, 94.9%, 98.9%). The sufficient condition of
(b) for 90% closure asks for an hour-to-hour error spread below about
0.56, 2.2 and 3.5 kg/MWh, that is 0.1% to 0.8% of MEF. E8 puts the sampling
error of the primary estimator alone at 1.9% to 3.1% at the argmax hour. The
ex-ante form of (b) (D <= E_tot) is vacuous at these noise levels except for
PJM and ERCOT at 1% (27.6% and 7.0%): it guarantees, it does not predict.
