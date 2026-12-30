<h1 align="center">Green Hours</h1>

<p align="center"><em>What happens when competing datacenter operators all chase the same low-carbon hour,<br>and what it takes to fix it.</em></p>

<p align="center">
  <img alt="Python 3.11" src="https://img.shields.io/badge/python-3.11-blue">
  <img alt="License: MIT" src="https://img.shields.io/badge/license-MIT-green">
  <img alt="Dependencies: numpy, scipy" src="https://img.shields.io/badge/deps-numpy%20%2B%20scipy-lightgrey">
  <img alt="CPU only" src="https://img.shields.io/badge/hardware-CPU%20only-informational">
</p>

<p align="center"><img src="figures/fig_shade.png" width="100%" alt="One round of SHADE: public factors reach a clearinghouse, operators plan privately with a price adder, and only a masked sum is returned"></p>

Carbon-aware schedulers move flexible jobs into hours with a low published emission
factor. When several operators read the same number, they pile into the same hours. This
repository models that as a game, calibrates it on hourly data from three U.S. grids
(CAISO, ERCOT, PJM), and measures how much is lost and which fix works. It holds the
simulator, the solvers, every experiment and all stored results.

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

Flexible load is simulated at 0.38% of regional demand unless stated otherwise. *Gap* means
the extra emissions of the equilibrium compared with a central planner.

| Question | CAISO | ERCOT | PJM | Source |
|---|---:|---:|---:|---|
| Extra emissions of the equilibrium | 1.4% | 4.2% | 7.0% | `results/E3.json` |
| Gap closed by an exact marginal factor | 99.3% | 100% | 100% | `results/R1b_*.json` |
| The same with a 1% hourly error | 80.0% | 94.9% | 98.9% | `results/R1b_*.json` |
| The same with a 5% hourly error | -5.5% | 61.4% | 68.5% | `results/R1b_*.json` |
| Gap closed by SHADE with exact inputs | 100% | 100% | 100% | `results/E3.json` |
| Flexible share at which an exact fixed factor closes less than 95% | 1.16% | 3.68% | 1.87% | `results/E9.json` |

- **The wrong number does most of the damage.** Feeds publish the average emission factor,
  while extra load is served by the marginal generator. At today's scale this matters far
  more than rivalry between operators.
- **The simple fix is fragile.** A marginal factor with a 5% hourly error does worse in
  CAISO than the average factor it replaces. SHADE inherits the same errors.
- **A fixed signal has a ceiling.** With CAISO's measured curtailment, the best possible
  fixed signal closes 94.9 to 96.2% of the gap (`results/R13b_exact_static.json`).

<p align="center"><img src="figures/fig_regions.png" width="95%" alt="Average and marginal emission factors and the slope of the marginal factor by hour of day for CAISO, ERCOT and PJM"></p>
<p align="center"><sub>Average (solid) and marginal (dashed) emission factors by hour of day, and the slope of the marginal factor. Hollow bars are negative estimates.</sub></p>

<p align="center"><img src="figures/fig_thresholds.png" width="70%" alt="Share of the gap that a fixed factor leaves open, and share caused by congestion, against the flexible share of demand"></p>
<p align="center"><sub>(a) What an exact fixed factor leaves open as flexible load grows. (b) The part of the gap caused by congestion between operators.</sub></p>

## How it works

- **Game.** Each operator spreads a fixed amount of energy over the day, within a power
  limit and deadlines, and minimizes the footprint it reports. The planner minimizes the
  emissions that the load causes.
- **Two sources of loss.** The accounting wedge is the difference between marginal and
  average factor. The congestion externality is the effect on the other operators.
- **SHADE.** Each operator adds the missing cost to its own objective. It needs the public
  factors and the *sum* of all plans, which secure aggregation provides. No plan is
  disclosed and no money moves. The fixed points are the planner's optima.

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

**2. From the raw data (minutes to hours per script)**

```bash
curl -o data/EIA930_BALANCE_2024_Jul_Dec.csv \
  https://www.eia.gov/electricity/gridmonitor/sixMonthFiles/EIA930_BALANCE_2024_Jul_Dec.csv
python experiments/E1_calibrate.py     # emission factors, about 10 s
python experiments/E3_main.py          # main comparison, about 1 h on one core
```

> [!NOTE]
> A script overwrites its own file in `results/`. `git diff results/` then shows what
> changed, and `git checkout results/` restores the stored version.

- These scripts read the raw EIA-930 files: all E scripts except E10, further R0, R11, R13,
  R13b, R14, R15, V14, V15, V18, V20, V22 and two parts of V23. The others run on the files
  included here.
- `data/README.md` lists every source with address, size and SHA-256 checksum. EIA revises
  past hours, so a new download can move the estimates slightly.
- `E9_threshold.py` is the longest, at about 6.6 hours on one laptop core.
- Several scripts take a region (`CISO`, `ERCO`, `PJM`) or a part as argument, so pieces can
  run side by side. Their headers list the options.
- Random numbers are seeded. With the pinned versions a rerun gives the stored values up to
  rounding.

## Which experiment makes which result

| Main text | Content | Experiment |
|---|---|---|
| Figure 1 | hourly emission factors | E1 |
| Figure 2 | one round of SHADE | drawn by hand |
| Figure 3 | thresholds | E9, R11 |
| Table 1 | what the bounds allow | R12 |
| Table 2 | main comparison | E3 |
| Table 3 | wrong signals | R1b, R16 |
| Table 4 | measured curtailment | R11, R13b |

| Supplement | Content | Experiment |
|---|---|---|
| Table S1 | noise bound | R12 |
| Table S2 | observed contraction rates | E10 |
| Table S3 | rounds per variant | R5, E10 |
| Table S4 | false plans | R17 |
| Table S5 | privacy | V7 |
| Table S6, Figure S2 | calibration | E1, R12 |
| Table S7 | specifications | E8 |
| Table S8 | identification checks | E8, V17, V18, V22 |
| Table S9 | workload from the Azure trace | E11 |
| Table S10 | tonnes per day | R3 |
| Table S11 | robustness | R0, R2, R3, R6, R7, R10 |
| Table S12 | ablation and operational metrics | E4_E7 |
| Table S13 | thresholds per specification | E9, E11 |
| Table S14 | Cambium factors | R16 |
| Table S15 | sweep around a synthetic instance | V12 |
| Table S16 | response with a kink | V10, V11 |
| Tables S17 and S18 | curtailment, best static signal | R11, R13, R13b |
| Table S19 | curtailment in 2025 | R14 |
| Table S20 | one signal per day | R15 |
| Figure S1 | noise with two slots | V2 |

Numbers in the text only: V5 (number of operators), V13 (general responses), V14 (hours
with a negative slope), V15 and V16 (paired and equivalence tests), V20 (tightness of the
bound), V23 (facts about the inputs, certificates of the main comparison).

## Repository structure

```text
src/gh/        the game, its solvers, SHADE and the baselines
experiments/   one script per experiment, each writes to results/
results/       stored results, and results/tables/ with the generated tables
scripts/       tables from results, and the data conversions
tests/         solver, theorem, algorithm and number checks
data/          small derived inputs, and README.md for the large downloads
figsrc/        sources of the figures
figures/       the figures as PDF and PNG
```

Names in the code: `a`, `m` and `b` are the average factor, the marginal factor and the slope
of an hour. `CISO`, `ERCO` and `PJM` are EIA's codes of the regions.

## Tests

```bash
python -m pytest -q tests
```

The suite takes some minutes. It compares the solvers with SciPy, tries to break the
theorems on random instances, runs the protocol from a line-by-line version of the
pseudocode (`tests/test_algorithm_s1.py`), and checks the quoted numbers against `results/`.

## Limitations

- Emission factors are estimated from measured grid data. Workloads are synthetic or derived
  from the Azure 2019 trace, so all savings are simulated.
- The slope of the marginal factor is a regression coefficient and not a causal estimate. It
  changes sign between periods in ERCOT, and it decides when coordination is needed.
- The quadratic grid response suits small flexible shares. Measured curtailment was studied in
  CAISO only.
- SHADE is not strategy-proof, and it works only where the reporting rule asks for the adder.

## License

MIT, see [LICENSE](LICENSE). The Azure trace files are CC BY 4.0. `data/README.md` names the
source of every data file.
