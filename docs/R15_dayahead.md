# R15: a static signal with day-ahead knowledge of curtailment

Provenance: run with AI assistance for the IJCAI-27 revision on 27 December
2026 (`experiments/R15_dayahead.py`, `experiments/cliff_exact.py`). Facts
only. The authors write any text that enters the paper.

## Question

R11 publishes one static signal for the whole half-year. A clearinghouse
would know each day's curtailment a day ahead. Does a static signal computed
from that day's cliff do better?

## Design

CAISO, System curtailment, today's share (0.38%) and twice it (0.76%), seeds
0 to 5. Forty days drawn once from July to December 2024 (seed 15000), the
same for every seed, curtailed or not. Each day is its own one-day cliff
(`MixtureCliff` on that day alone). Per day:

- C*_d, the optimum for that day;
- day-ahead G_d(0): the exact marginal at zero flexible load (0 where the day
  curtails, the past-headroom factor elsewhere);
- day-ahead oracle G_d(y*_d): the true marginal at that day's optimum;
- E1's smooth static signal and the Nash equilibrium of the smooth game,
  which do not depend on the day.

Costs are summed over the 40 days, and closure = (C_Nash - C_rule) /
(C_Nash - C*) is taken on the sums.

## Solver

R11's planner stalls on these one-day cliffs. In the first run it stopped on
2024-07-02 at its 400-round cap with certificates 7e-4 to 1.2e-3 on all six
seeds, after about 90 minutes on that day. That run was stopped (logs kept as
`results/logs/R15_dayahead_0_s*.planner_run.log`).

The rerun uses `experiments/cliff_exact.py`. Each X_i is a polymatroid base
polytope (R13, Step 1), so the fleet's set is the base polytope of
F = sum_i f_i, and a separable convex cost over it is minimised exactly by
the decomposition algorithm (Fujishige 1980; Groenevelt 1991), with F
tabulated for all 2^24 hour sets. An LP then splits the point into schedules
x_i in X_i, and R11's planner, started there, must certify it with its own
Frank-Wolfe certificate.

- 480 day solves (40 days, 6 seeds, 2 shares), all certified: largest
  certificate 1.9e-10 of the cost. The planner needed one round on 474 of
  them, two on four, and stopped at its cap of 20 rounds on two (share
  0.38%, seed 5, 2024-08-05 and 2024-08-06, certificates 1.9e-10 and
  1.7e-10, below the 1e-7 threshold).
- The decomposition's cost and the certified cost agree to 7.8e-12.
- At most 13 splits per day. A part (40 days, including the rank table)
  took 800 to 1,120 seconds with 12 parts running at once.
- `tests/test_cliff_exact.py` checks the solver on random small instances
  against R11's planner and on headroom as flat as R15's.

## Results

Mean over seeds with 95% half-width (t, 5 degrees of freedom); per-seed range
in brackets.

| | 0.38% | 0.76% |
|---|---|---|
| Nash excess over C*, summed over the 40 days | 6.99% ± 0.26 | 4.77% ± 0.13 |
| Gap closed by E1's smooth static signal (one profile) | 46.0% ± 1.5 [44.1, 48.1] | 63.1% ± 0.6 [62.4, 63.7] |
| Gap closed by day-ahead G_d(0) | -43.8% ± 5.4 [-48.6, -35.3] | -55.1% ± 7.7 [-65.1, -42.4] |
| Gap closed by day-ahead oracle G_d(y*_d) | 21.1% ± 5.7 [15.8, 31.2] | 48.3% ± 6.2 [37.4, 53.3] |

- Day-ahead G_d(0) costs more than Nash. On seed 0, 36 of the 40 days have
  curtailment (median headroom 44.8 MWh over the day). G_d(0) costs more
  than Nash on 24 of the 40 days at 0.38% and on 26 at 0.76%. It beats E1's
  signal on 6 of the 40 days at either share.
- The day-ahead oracle closes less than E1's single profile at both shares.
  On seed 0 it costs more than E1 on 24 of the 40 days at either share.
- E1's closures here (46.0%, 63.1%) are on a different yardstick from R11's
  (the 40-day sum of one-day cliffs, not the half-year mixture).

## The oracle row is fragile

Inside the headroom the marginal has slope 2 b_lo, about 1e-8, so it is
nearly flat, and the hour order G_d(y*_d) induces rests on differences of
about 1e-10. The day-ahead oracle is therefore ill-conditioned, as R13 found
for the half-year oracle. Seed 0, today's share:

| Day | Optimum used | Certificate | Nash / C* | E1 / C* | G_d(0) / C* | G_d(y*) / C* |
|---|---|---|---|---|---|---|
| 2024-07-03 | planner, first run | 5.2e-8 | 2.6896 | 2.3630 | 2.6557 | 2.0740 |
| 2024-07-03 | exact | -2.4e-12 | 2.6896 | 2.3630 | 2.6557 | 2.6557 |
| 2024-07-02 | planner, first run (stalled) | 1.2e-3 | 1.3300 | 1.2945 | 1.6069 | 1.1220 |
| 2024-07-02 | exact | -7.7e-15 | 1.3305 | 1.2950 | 1.6074 | 1.6101 |

Nash, E1 and G_d(0) move by at most 0.0005. The oracle moves by 0.58 C*
on 2024-07-03 between two points whose costs agree to the certificate. The table
reports the oracle at the exact optimum, the only point that is well defined.

## Files

- `results/R15_dayahead.json` (merged), `results/R15_parts/` (per seed, with
  every day's row).
- `paper/tables/dayahead.tex` (from `scripts/make_tables.py`).
- `tests/test_claims_ijcai.py::test_dayahead_runs_are_certified`.
