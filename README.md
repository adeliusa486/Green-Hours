<h1 align="center">Green Hours</h1>

<p align="center"><em>What happens when many agents follow the same wrong signal,<br>and a mechanism that corrects it.</em></p>

<p align="center">
  <img alt="Python 3.11" src="https://img.shields.io/badge/python-3.11-blue">
  <img alt="License: MIT" src="https://img.shields.io/badge/license-MIT-green">
  <img alt="Dependencies: numpy, scipy, numba, HiGHS" src="https://img.shields.io/badge/deps-numpy%20%7C%20scipy%20%7C%20numba%20%7C%20HiGHS-lightgrey">
  <img alt="CPU only" src="https://img.shields.io/badge/hardware-CPU%20only-informational">
</p>

<p align="center"><img src="figures/FigShade.png" width="100%" alt="One round of SHADE: public cost curves reach a clearinghouse, agents plan privately with an adder, and only masked sums are returned"></p>

Carbon-aware schedulers move flexible jobs into hours with a low published emission
factor. When many agents read the same number, they crowd into the same hours, and the
number itself does not show what extra load really causes. This repository models that as a
game, calibrates it on hourly data from three U.S. grids (CAISO, ERCOT, PJM), and measures
how much is lost and which fix works. It holds the simulator, the solvers, every experiment
and all stored results.

## Contents

- [Main findings](#main-findings)
- [How it works](#how-it-works)
- [Installation](#installation)
- [Quick start](#quick-start)
- [Reproducing the results](#reproducing-the-results)
- [Which experiment makes which result](#which-experiment-makes-which-result)
- [Repository structure](#repository-structure)
- [Tests](#tests)
- [Limitations](#limitations)
- [License](#license)

## Main findings

*Flexible share* is the flexible load as a part of regional demand. 0.38% is today's
estimate. *Gap* means the extra emissions of the equilibrium compared with a central planner.

| Question | CAISO | ERCOT | PJM | Source |
|---|---:|---:|---:|---|
| Extra emissions of the equilibrium, share 0.38% | 1.38% | 4.23% | 6.96% | `results/N5.json` |
| Extra emissions left by an exact fixed marginal factor, 0.38% | 0.01% | 0.00% | 0.00% | `results/N5.json` |
| The same at a share of 5% | 1.13% | 0.32% | 2.21% | `results/N5.json` |
| Extra emissions left by SHADE, both shares | 0.00% | 0.00% | 0.00% | `results/N5.json` |
| Gap closed at 5% with estimated factors: fixed factor (median) | 19% | 81% | 5% | `results/N2.json` |
| Gap closed at 5% with estimated factors: SHADE (median) | 85% | 91% | 89% | `results/N2.json` |
| Share at which an exact fixed factor closes less than 95% | 1.16% | 3.68% | 1.87% | `results/E9.json` |

- **At today's share, a correct number is usually enough.** Feeds publish the average
  emission factor, while extra load is served by the marginal generator. An exact marginal
  factor removes almost the whole gap at 0.38%.
- **A fixed number stops working as load grows.** SHADE, which charges every agent for the
  cost that it causes to the others, does not have this limit.
- **The same holds on a test system with known marginal costs.** In RTS-GMLC in real time at
  a share of 5%, the equilibrium emits 25% more than the optimum. SHADE closes 93% of that
  gap, the best of five fixed factors 57% (`results/N8.json`).
- **The limit comes sooner if load can also move between grids.** If all agents may run in
  all three grids, an exact fixed factor closes 92% of the gap at 0.38% and 64% at 1%. SHADE
  closes all of it (`results/N17.json`).

<p align="center"><img src="figures/FigRegions.png" width="95%" alt="Average and marginal emission factors and the slope of the marginal factor by hour of day for CAISO, ERCOT and PJM"></p>
<p align="center"><sub>Emission factors by hour of day, and the slope of the marginal factor, in the three grids.</sub></p>

<p align="center"><img src="figures/FigLearning.png" width="70%" alt="Excess emissions of agents that learn from day to day, with the average factor, a fixed marginal factor and SHADE"></p>
<p align="center"><sub>Agents that learn from day to day. On the average factor (thin) they end at the inefficient equilibrium. Settled by SHADE (thick) they approach the optimum.</sub></p>

<p align="center"><img src="figures/FigThresholds.png" width="70%" alt="Share of the gap that a fixed factor leaves open against the flexible share of demand, and share closed when only some agents use SHADE"></p>
<p align="center"><sub>(a) What an exact fixed factor leaves open as flexible load grows. (b) The part of the gap that is closed when only some agents use SHADE.</sub></p>

## How it works

- **Game.** Each agent spreads a fixed amount of energy over the day, within a power limit
  and deadlines, and minimizes the footprint it reports. The planner minimizes the emissions
  that the load causes.
- **Two sources of loss.** The signal error is the difference between the marginal and the
  published average factor. The congestion externality is the effect on the other agents.
- **SHADE.** Each agent adds the missing cost to its own objective. It needs the public cost
  curves and *sums* over all plans, which secure aggregation provides. No plan is disclosed
  and no money moves. The fixed points are the planner's optima.

## Installation

Python 3.11 and a CPU are enough. The versions in `requirements.txt` are those that the
stored results were computed with.

Linux and macOS:

```bash
git clone https://github.com/adeliusa486/Green-Hours.git
cd Green-Hours
python3.11 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
```

Windows (PowerShell):

```powershell
git clone https://github.com/adeliusa486/Green-Hours.git
cd Green-Hours
py -3.11 -m venv .venv
.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
```

## Quick start

Save this as `demo.py` in the repository folder and run `python demo.py`. It builds a
synthetic day with eight operators and strong congestion, and needs no download.

```python
import sys
sys.path.insert(0, "src")

from gh.baselines import mef_static
from gh.core import nash, planner
from gh.instances import make_instance
from gh.shade_jacobi import shade_jacobi

inst = make_instance(n=8, T=24, seed=0, kappa=1.0)
best = inst.social(planner(inst)[0])

for name, plan in [("equilibrium", nash(inst)[0]),
                   ("fixed marginal factor", mef_static(inst)),
                   ("SHADE", shade_jacobi(inst)["x"])]:
    print(f"{name:22s} {inst.social(plan) / best:.4f}")
```

```text
equilibrium            1.0693
fixed marginal factor  1.0685
SHADE                  1.0000
```

The numbers are emissions relative to the planner, so 1 is the optimum. `shade_jacobi` is
the variant that damps the plans and converges globally.

## Reproducing the results

There are two levels. The first needs only this repository.

**1. From the stored results (seconds)**

```bash
python tests/test_claims.py            # recompute every number quoted in the text
python scripts/make_tables.py          # rebuild the generated tables in results/tables/
python figsrc/make_plots.py            # rewrite the plot code from results/
python figsrc/build_figures.py         # figures/*.pdf, needs pdflatex
```

**2. Run an experiment again (minutes to hours per script)**

```bash
python experiments/N5Rules.py 8        # main comparison, 8 worker processes
python experiments/N17Regions.py 8     # load that can also change the grid
```

Scripts that start from the raw grid data need the EIA-930 files first:

```bash
curl -o data/EIA930_BALANCE_2024_Jul_Dec.csv \
  https://www.eia.gov/electricity/gridmonitor/sixMonthFiles/EIA930_BALANCE_2024_Jul_Dec.csv
python experiments/E1_calibrate.py     # emission factors, about 10 s
```

> [!NOTE]
> A script overwrites its own file in `results/`. `git diff results/` then shows what
> changed, and `git checkout results/` restores the stored version.

- These scripts read the raw EIA-930 files: all E scripts except E10, further N2, N7, N15,
  one part of N10, R0, R11, R13, R13b, R14, R15, V14, V15, V18, V20, V22 and two parts of V23.
  The others run on the files included here.
- `data/README.md` lists every source with address, size and SHA-256 checksum. EIA revises
  past hours, so a new download can move the estimates slightly.
- The scripts whose name starts with N take the number of worker processes as last argument.
- N8 has three steps: `N8DispatchTable.py`, `N8DispatchTable.py realtime`, and then
  `N8DispatchRules.py`, whose header lists the parts.
- N16 checks the mixed-integer programs with a second solver. It is the only script that
  needs SCIP, see its header.
- `E9_threshold.py` takes about 6.6 hours on one laptop core.
- Several scripts take a region (`CISO`, `ERCO`, `PJM`) or a part as argument, so pieces can
  run side by side. Their headers list the options.
- Random numbers are seeded. With the pinned versions a rerun gives the stored values up to
  rounding.

## Which experiment makes which result

| Main text | Content | Experiment |
|---|---|---|
| Figure 1 | hourly emission factors | E1 |
| Figure 2 | one round of SHADE | drawn by hand |
| Figure 3 | agents that learn from day to day | N10 |
| Figure 4 | thresholds, partial adoption | E9, R11, N11 |
| Table 1 | main comparison | N5 |
| Table 2 | uncertain factors | N2 |
| Table 3 | test system with known marginal cost | N8 |

| Supplement | Content | Experiment |
|---|---|---|
| Table S1 | what the bounds allow | R12 |
| Table S2 | noise bound for a fixed factor | R12 |
| Table S3 | rounds of SHADE, missing agents, old and noisy broadcasts | N3 |
| Tables S4 and S5 | settlement, false plans | N6 |
| Table S6 | differential privacy | V7 |
| Tables S7 and S8 | learning agents | N10 |
| Table S9 | partial adoption | N11 |
| Table S10 | four kinds of agents | N12 |
| Figure S1 | noise with two slots | V2 |
| Table S11, Figure S2 | calibration | E1, R12 |
| Table S12 | specifications | E8 |
| Table S13 | identification checks | E8, V17, V18, V22 |
| Table S14 | wrong slopes | N4 |
| Table S15 | estimates from another period | N2 |
| Table S16 | tampered signal | N13 |
| Table S17 | Cambium factors | R16 |
| Figure S3, Table S18 | EPA's plant records as the truth | N14 |
| Table S19 | one game per day on the real grids | N15 |
| Table S25 | load that can also change the grid | N17 |
| Table S20 | delay costs that differ between agents | N5 |
| Tables S21 and S22 | test system, all rules | N8 |
| Table S23 | shares up to 20% | N5 |
| Figure S4, Table S24 | thresholds per specification | E9, E11 |
| Table S26 | tonnes per day | R3 |
| Table S27 | robustness | R0, R2, R3, R6, R7 |
| Table S28 | ablation and shape of the load | E4_E7 |
| Table S29 | sweep around a synthetic instance | V12 |
| Table S30 | response with a kink | V10, V11 |
| Tables S31 and S32 | curtailment, best fixed signal | R11, R13, R13b |
| Table S33 | curtailment in 2025 | R14 |
| Table S34 | curve from past curtailment | N7 |
| Table S35 | one signal per day | R15 |

Numbers in the text only: R5 and E10 (convergence of the solvers), V5 (number of agents),
V13 (general responses), V15 and V16 (paired and equivalence tests), V20 (tightness of the
bound), V23 (facts about the inputs, certificates), N16 (a second solver for the
mixed-integer programs, the only script that needs SCIP). E3 is an earlier run of the main
comparison whose instance generator the other scripts use. R16 takes its rules from R1b. The scripts R1b, R10, R17 and V14
belong to earlier runs and are kept with their results.

## Repository structure

```text
src/gh/        the game, its solvers, SHADE and the baselines
experiments/   one script per experiment, each writes to results/
results/       stored results, and results/tables/ with the generated tables
scripts/       tables from results, and the data conversions
tests/         solver, theorem, algorithm and number checks
data/          small derived inputs, the RTS-GMLC test system, and README.md for the large downloads
figsrc/        sources of the figures
figures/       the figures as PDF and PNG
```

Names in the code: `a`, `m` and `b` are the average factor, the marginal factor and the slope
of an hour. `CISO`, `ERCO` and `PJM` are EIA's codes of the regions.

## Tests

```bash
python -m pytest -q tests
```

The suite takes some minutes. It compares the solvers with SciPy and HiGHS, tries to break
the theorems on random instances, and checks the quoted numbers against `results/`. For a
check in seconds:

```bash
python tests/test_claims.py
python -m pytest -q tests/test_results.py
```

## Limitations

- Workloads are generated or derived from the Azure 2019 trace, so all savings are simulated.
- Emission factors and slopes are estimates from measured grid data, not causal effects. With
  EPA's plant records as the truth, less is at stake, and our own estimated factors do harm in
  most of these cases.
- On the test system, a regression on its own dispatch data misses the true marginal cost.
  The results there use the known cost.
- Measured curtailment was studied in CAISO only.
- SHADE is not strategy-proof, and it works only where the reporting rule asks for the adder.

## License

MIT, see [LICENSE](LICENSE). The Azure trace files are CC BY 4.0. The RTS-GMLC files carry
their own notice in `data/RtsGmlc/DataUseNotice.md`. `data/README.md` names the source of
every data file.
