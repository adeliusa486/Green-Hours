# Paper → repository traceability

Every quantitative claim in the paper, and the path from the input file to the
sentence. If a row has no script, the paper does not make the claim as a number.

`tests/test_claims.py` mechanically checks the values in the last column
against the JSON in the third, so this table cannot drift silently: it is a
pytest file, not a document.

Results are named, not numbered, because the numbering depends on the version
of the paper.

## Theory

| Paper claim | Establishes it | Independent test | Result |
|---|---|---|---|
| Exact potential Φ | derivation in the paper; `src/gh/core.py:Instance.potential` | `tests/test_theorems.py` T1 — re-derives Φ from the primitives and differences it against ∂J/∂x | residual 3.3e-13 |
| Unique pure Nash equilibrium | strict convexity of Φ | `tests/test_game.py` — 20 random starts | spread 8.3e-9 at ftol 1e-15 |
| Internalisation-gap lemma | algebra | `tests/test_theorems.py` T2 — checks it as an identity in x, not only at an optimum | 1.5e-8 |
| PoA ≤ 3/(2(1−η)) | proof in the supplement | `tests/test_theorems.py` T3 — 250 random instances; `experiments/V20_tightness.py` — 400 random instances | 0 violations; worst 55.1% (T3) and 66.6% (V20) of the bound |
| PoA bound computable ex ante (η over all 24 hours) | definition of η | `experiments/R8_exante_bound.py` | equals the target-hour bound for the primary specification in all three regions |
| Generalised bound | proof in the supplement | `tests/test_theorems.py` T4 — 150 piecewise instances | 0 violations |
| Signal precision, interior case | proof in the supplement | `tests/test_theorems.py` T5 — fits the exponent of E[C(σ)]−C(0) | 2.000 |
| Two-slot thresholds, n ≥ 4 | closed form in the supplement | `tests/test_theorems.py` T6 | 0 mismatches |
| SHADE fixed point = planner | proof in the paper | `tests/test_theorems.py` T7 | excess 1.8e-13 |
| ε-Nash ⟹ C−C\* ≤ nε | **false in general, struck from the paper** (the old proof used convexity the wrong way round) | `tests/test_theorems.py` T8 — a two-operator counterexample, and under-converged SHADE iterates with λ = 0; `E10_convergence.py` §D checks the ε bound itself | counterexample: C−C\* = 2 against nε = 0.0025; 0/80 violations on the λ = 0 iterates; 0/15 for the ε bound |
| Lagged SHADE: local convergence region, γ < 2/n sufficient | linearisation in the paper | `E10_convergence.py` §A–C, labels corrected by `scripts/relabel_E10.py` | no divergence over n ∈ [1,128] and β over 13 orders. Recomputed with the fixed QP solver: §C converges in 69 of 69 runs at γ = 1.8/n; §A–B in 24 of 25 runs with γ ≤ 2/n (one cap stop within 1e-6, n = 32 at γ = 0.1/n); above 2/n, 19 of 57 do not converge (10 cap stops within 1e-6, 9 SLOW at n = 64) |
| Every best response and planner value is exact (the QP primitive) | KKT argument in the docstring of `src/gh/core.py:solve_sep_qp` (AI-assisted) | `tests/test_solver.py` — LP first-order certificate on 800 instances, trust-constr and SLSQP comparisons, two pinned blocks; `experiments/_probe_qp_fix.py` — which results the fix of 24 December could change | certificate below 1e-10; no calibrated result changed; affected E10 section C runs recomputed |
| Commitment-damped SHADE converges globally to the planner (AI-assisted proof) | docstring of `src/gh/shade_jacobi.py` | `tests/test_shade_jacobi.py` — descent inequality, planner value, Frank–Wolfe certificate on 16 random instances; `experiments/R5_convergence.py` | 18 tests pass |
| Misreporting bounded by market share | proof in the supplement | `V8_misreport.py` | sign as predicted; gain only at n = 2 |

## Empirical

| Paper claim | Script | Input | Output | Test |
|---|---|---|---|---|
| η = 0.671 / 0.492 / 0.429, bound 4.56 / 2.95 / 2.63 | `E1_calibrate.py` | `data/EIA930_BALANCE_2024_Jul_Dec.csv` | `results/E1.json` | `test_claims.py` |
| MEF weakly identified in CAISO/ERCOT, moderately in PJM; not causal | `E8_mef_identification.py` | same | `results/E8.json` | `test_claims.py` |
| η robust to the accounting boundary (0.630–0.671 in CAISO) | `E8_mef_identification.py` | same | `results/E8.json` | — |
| Placebos collapse (permuted 3–5%, lead 2–19%) | `E8_mef_identification.py` | same | `results/E8.json` | `test_claims.py` |
| Net-load restriction rejected in 17/24 CAISO bins | `E8_mef_identification.py` | same | `results/E8.json` | — |
| Main table (all methods, 3 regions, 20 seeds) | `E3_main.py` | E1 profiles + generator | `results/E3.json` | `test_claims.py` |
| Operational metrics, peak/mean, congestion term | `E4_E7_ablation.py` | same | `results/E4_E7.json` | `test_claims.py` |
| Ablation: no adder → 1.0419; 3 h coarsening → 1.0212 | `E4_E7_ablation.py` | same | `results/E4_E7.json` | `test_claims.py` |
| Deployment threshold (static signal stops sufficing) | `E9_threshold.py` (dense) and `E5_when_mechanism_matters.py` (coarse, superseded) | same | `results/E9.json` | — |
| Threshold sensitivity to n, heterogeneity, deadlines, envelope, β | `E9_threshold.py` §B | same | `results/E9.json` | — |
| Threshold under alternative MEF specifications | `E9_threshold.py` §C | E8 profiles | `results/E9.json` | — |
| β clipped in 14/3/0 bins, 8/3/0 of them inside 𝒜; η unchanged across arms; striking those hours shrinks the gap 1.38→0.63% (CAISO), 4.23→3.95% (ERCOT) | `V14_beta_clip_sensitivity.py` | EIA-930 | `results/V14.json` | `test_claims.py` |
| Paired tests against the equilibrium for every main-table row | `V15_paired_tests.py` | E3 instances | `results/V15.json` | — |
| Trace-derived workload: sizes, ρ̄ = 4.5%, envelopes, arrival shape | `derive_azure_workload.py` | `data/azure2019/vmtable.csv.gz` | `data/azure2019/derived_workload.json` | parse check vs Microsoft's published CDF, in the JSON |
| Main-table methods on the trace workload; 24 diurnal alignments | `E11_trace_workload.py` | above + E1 profiles | `results/E11.json` | — |
| Convergence rate \|1−γ\|, interior fraction ≈ 6–16% | `E10_convergence.py` | generated | `results/E10.json` | `test_claims.py` |
| DP is unaffordable: 1.11–1.14 of the planner at every ε | `V7_privacy.py` | generated | `results/V7.json` | — |
| Curtailment cliff: strategic share 4.7% → 38.8% | `V10_cliff.py`, `V11_shade_under_cliff.py` | generated | `results/V10.json`, `V11.json` | `test_cliff_solver.py` |
| 28-configuration robustness, SHADE removes 95.2–100% | `V12_robustness.py` | generated | `results/V12.json` | — |

## Robustness series (R0–R16)

Written with AI assistance for this version. Each script runs on its own from
`experiments/` and writes one JSON per region to `results/`. `scripts/make_tables.py`
turns them into the LaTeX tables.

| Question | Script | Output |
|---|---|---|
| Hourly profiles for all 20 E8 specifications per region | `R0_profiles.py` | `results/R0_profiles.json` |
| Static MEF signalling when the published MEF is wrong (other specifications, scaled wedge, hourly noise) | `R1_static_misspecified.py` | `results/R1_static_misspecified_<BA>.json` |
| The same wrong signals fed to SHADE | `R1b_signal_error_shade.py` | `results/R1b_signal_error_shade_<BA>.json` |
| Main-table rows and thresholds for n = 2, 3, 4, 5, 8 | `R2_small_n.py` | `results/R2_small_n_<BA>.json` |
| Main table across six specifications, tonnes per day, reported versus true savings | `R3_table1_specs.py` | `results/R3_table1_specs_<BA>.json` |
| Lagged against commitment-damped SHADE, rounds to 1e-4/1e-6/1e-8, noisy broadcast | `R5_convergence.py` | `results/R5_convergence_{random,calibrated,noise,adversarial}.json` |
| Agents charged the realised average factor (slope (MEF − AEF)/D) | `R6_identity_attribution.py` | `results/R6_identity_attribution_<BA>.json` |
| Deferral penalty λ > 0 | `R7_deferral_penalty.py` | `results/R7_deferral_penalty_<BA>.json` |
| PoA bound with η over all 24 hours | `R8_exante_bound.py` | `results/R8_exante_bound.json` |
| Day-to-day adaptation (simultaneous, inertia, fictitious play) | `R10_learning_dynamics.py` | `results/R10_learning_dynamics_<BA>.json` |
| Curtailment cliff at measured strength (CAISO 2024 curtailment as headroom) | `R11_measured_cliff.py` | `results/R11_measured_cliff.json` |
| Spread bound: first-order inequality, Nash and static corollaries, ex-ante PoA bound | `R12_spread_bound.py` (derivation in `docs/R12_spread_bound.md`) | `results/R12_spread_bound.json` |
| What load-independent signals reach under measured curtailment: oracle support, tie-breaks, search over hour orders | `R13_static_limit.py` (derivation in `docs/R13_static_limit.md`) | `results/R13_parts/*.json` |
| The best static signal exactly: minimum over all 24! hour orders by dynamic programming over hour sets | `R13b_exact_static.py` (method in `docs/R13_static_limit.md`, Step 4) | `results/R13b_exact_static.json` |
| The measured cliff out of sample: CAISO January-May 2025, 2024 game and refitted game | `R14_cliff_2025.py` | `results/R14_cliff_2025.json` |
| Day-ahead knowledge: one static signal per day, computed with that day's curtailment (facts: `docs/R15_dayahead.md`) | `R15_dayahead.py` | `results/R15_dayahead.json` |
| Exact cliff optimum where the planner stalls (decomposition over the polymatroid, certified by R11's planner) | `cliff_exact.py` (used by R15 and `R11.cliff_optimum`) | `tests/test_cliff_exact.py` |
| A public modelled marginal rate (Cambium 2024) as the published factor: agreement with E1, static and SHADE closure | `R16_cambium.py`, data from `scripts/derive_cambium.py` | `results/R16_cambium.json` |

ERCOT is islanded in E1, so its production boundary and both import-pricing
boundaries give the same profile as the primary one. R1 and R3 therefore have
16 and 4 distinct ERCOT alternatives, and `make_tables.py` counts distinct
profiles only.

## Not claimed as a number

| Thing | Status |
|---|---|
| Cooperative MARL baseline | Not run (GPU training). Reported absent. |
| Great Britain, Germany | Not calibrated: the NESO feed gives no absolute demand. `data/gb_2024H2.json` is kept and unused. |
| A tight PoA instance | Open. The best found reaches 66.6% of the bound (V20, 400 random instances). |
| Global convergence of the lagged SHADE iteration | Open. Local, with the region stated. The commitment-damped variant has a global guarantee (see Theory). |
| Causal marginal emission rates | Not claimed. No instrument is used. |
| Deadlines from a production trace | Not available in any public trace. Swept. |
| The diurnal phase of the Azure arrival curve | Not recoverable from the trace. All 24 rotations reported. |
