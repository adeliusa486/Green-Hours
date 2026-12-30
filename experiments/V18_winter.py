"""V18: the calibration on January-June 2025.

The model is calibrated on EIA-930 data of July-December 2024.  V18 applies the
preferred specification to the next half-year, on three windows:

  winter   January-February 2025
  spring   April-June 2025
  full     January-June 2025

and sets eta, the bound, beta and kappa next to the 2024 values.  Boundary, regressor,
estimator, hour-of-day bins and the rule for the target hours are those of E1.

Run:  python experiments/V18_winter.py      -> results/V18.json
"""
import json
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import numpy as np

from E8_mef_identification import estimate, summarise

HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(HERE, "..", "results", "V18.json")
E8J = os.path.join(HERE, "..", "results", "E8.json")
CSV_2025 = os.path.join(HERE, "..", "data", "EIA930_BALANCE_2025_Jan_Jun.csv")

BAS = ["CISO", "ERCO", "PJM"]
NICE = {"CISO": "CAISO", "ERCO": "ERCOT", "PJM": "PJM"}

# the preferred specification, unchanged
BOUNDARY, REGRESSOR, ESTIMATOR = "consumption", "netload", "ols"
WINDOWS_2025 = ["full", "winter", "spring"]
# the 2024 H2 windows to line up against, read from E8.json
WINDOWS_2024 = ["full", "summer", "autumn"]

KEEP = ("aef_target", "mef_target", "beta_target", "eta_max", "eta_max_lo",
        "eta_max_hi", "bound_max", "kappa", "r2_median", "n_bins_estimated",
        "n_mef_below_aef", "n_beta_negative", "target_hours")


if __name__ == "__main__":
    if not os.path.exists(CSV_2025):
        sys.exit(f"missing {CSV_2025}\n"
                 "  curl -o data/EIA930_BALANCE_2025_Jan_Jun.csv \\\n"
                 "    https://www.eia.gov/electricity/gridmonitor/"
                 "sixMonthFiles/EIA930_BALANCE_2025_Jan_Jun.csv")

    from E1_calibrate import load
    print(f"loading {os.path.basename(CSV_2025)} ...", flush=True)
    store = load(CSV_2025)
    print(f"  {len(store['month'])} rows, months "
          f"{store['month'].min()}-{store['month'].max()}, "
          f"year {sorted(set(store['year'].tolist()))}", flush=True)

    with open(E8J) as f:
        e8 = json.load(f)

    out = {"provenance": "REPLAY.  EIA-930 BALANCE Jan-Jun 2025.  Preferred "
                         "specification only (consumption boundary, net-load "
                         "regressor, OLS).",
           "source": "EIA930_BALANCE_2025_Jan_Jun.csv",
           "spec": f"{BOUNDARY}|{REGRESSOR}|{ESTIMATOR}",
           "y2025": {}, "y2024": {}, "comparison": {}}

    print(f"\n{'region':<7s} {'window':<8s} {'AEF*':>7s} {'MEF*':>7s} "
          f"{'eta':>7s} {'bound':>7s} {'beta':>9s} {'kappa':>7s} {'R2':>6s}")
    print("-" * 72)
    for ba in BAS:
        out["y2025"][ba] = {}
        for w in WINDOWS_2025:
            res = estimate(store, ba, BOUNDARY, REGRESSOR, ESTIMATOR, w)
            s = summarise(res)
            out["y2025"][ba][w] = {k: s[k] for k in KEEP if k in s}
            print(f"{NICE[ba]:<7s} {w:<8s} {s['aef_target']:>7.1f} "
                  f"{s['mef_target']:>7.1f} {s['eta_max']:>7.4f} "
                  f"{s['bound_max']:>7.2f} {s['beta_target']:>9.5f} "
                  f"{s['kappa']:>7.4f} {s['r2_median']:>6.3f}", flush=True)
        # the 2024 H2 counterparts, straight from E8
        out["y2024"][ba] = {}
        for w in WINDOWS_2024:
            c = e8["cells"].get(f"{ba}|{BOUNDARY}|{REGRESSOR}|{ESTIMATOR}|{w}")
            if c:
                out["y2024"][ba][w] = {k: c[k] for k in KEEP if k in c}
        print("-" * 72)

    # ---- eta across years and seasons, then the slope --------------------
    comp = {}
    for ba in BAS:
        a = out["y2025"][ba]
        b = out["y2024"][ba]
        eta25_full = a["full"]["eta_max"]
        eta24_full = b["full"]["eta_max"]
        # season: low-solar vs high-solar window, within each half-year
        seasons = [a["winter"]["eta_max"], a["spring"]["eta_max"],
                   b["summer"]["eta_max"], b["autumn"]["eta_max"]]
        comp[ba] = {
            "eta_2024H2": eta24_full,
            "eta_2025H1": eta25_full,
            "eta_out_of_sample_rel_change": (eta25_full - eta24_full) / eta24_full,
            "eta_winter_2025": a["winter"]["eta_max"],
            "eta_summer_2024": b["summer"]["eta_max"],
            "eta_winter_vs_summer_rel": (a["winter"]["eta_max"]
                                         - b["summer"]["eta_max"])
                                        / b["summer"]["eta_max"],
            "eta_season_min": float(min(seasons)),
            "eta_season_max": float(max(seasons)),
            "eta_season_rel_range": float((max(seasons) - min(seasons))
                                          / np.median(seasons)),
            "bound_2024H2": b["full"]["bound_max"],
            "bound_2025H1": a["full"]["bound_max"],
            "beta_2024H2": b["full"]["beta_target"],
            "beta_2025H1": a["full"]["beta_target"],
            "kappa_2024H2": b["full"]["kappa"],
            "kappa_2025H1": a["full"]["kappa"],
        }
    out["comparison"] = comp

    print("\nout-of-sample and seasonal stability of eta")
    print(f"{'region':<7s} {'2024H2':>8s} {'2025H1':>8s} {'change':>8s}   "
          f"{'winter25':>9s} {'summer24':>9s} {'w-vs-s':>8s}   "
          f"{'season range':>12s}")
    for ba in BAS:
        c = comp[ba]
        print(f"{NICE[ba]:<7s} {c['eta_2024H2']:>8.4f} {c['eta_2025H1']:>8.4f} "
              f"{c['eta_out_of_sample_rel_change']:>+7.1%}   "
              f"{c['eta_winter_2025']:>9.4f} {c['eta_summer_2024']:>9.4f} "
              f"{c['eta_winter_vs_summer_rel']:>+7.1%}   "
              f"{c['eta_season_rel_range']:>11.1%}")

    print("\nbeta and kappa")
    print(f"{'region':<7s} {'beta 24':>9s} {'beta 25':>9s}   "
          f"{'kappa 24':>9s} {'kappa 25':>9s}")
    for ba in BAS:
        c = comp[ba]
        print(f"{NICE[ba]:<7s} {c['beta_2024H2']:>9.5f} {c['beta_2025H1']:>9.5f}   "
              f"{c['kappa_2024H2']:>9.4f} {c['kappa_2025H1']:>9.4f}")

    with open(OUT, "w") as f:
        json.dump(out, f, indent=1)
    print(f"\nwrote {OUT}")
