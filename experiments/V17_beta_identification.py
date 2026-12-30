"""V17: how much the slope and kappa vary across specifications.

Reads the estimates stored in results/E8.json and summarizes eta, beta and kappa over
two groups of cells per region:

  spec    the twelve combinations of boundary, regressor and estimator on the full
          window.  Same sample, different modeling choice
  window  the eight subsamples at the preferred specification

rel_range is the largest minus the smallest value, divided by the median.  Nothing is
estimated again.

Run:  python experiments/V17_beta_identification.py      -> results/V17.json
"""
import json
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
E8 = os.path.join(HERE, "..", "results", "E8.json")
OUT = os.path.join(HERE, "..", "results", "V17.json")

BAS = ["CISO", "ERCO", "PJM"]
NICE = {"CISO": "CAISO", "ERCO": "ERCOT", "PJM": "PJM"}
PREFERRED = "consumption|netload|ols|full"


def spread(vals):
    """Summary of several estimates of one quantity."""
    v = np.asarray([x for x in vals if x is not None and np.isfinite(x)], float)
    if v.size == 0:
        return None
    med = float(np.median(v))
    lo, hi = float(v.min()), float(v.max())
    return {
        "n": int(v.size), "min": lo, "max": hi, "median": med,
        "rel_range": float((hi - lo) / abs(med)) if med != 0 else None,
        # ratio of largest to smallest, defined only when the sign is constant
        "ratio": float(hi / lo) if lo > 0 else None,
        "sign_changes": bool(lo < 0 < hi) or bool(lo < 0),
    }


if __name__ == "__main__":
    with open(E8) as f:
        e8 = json.load(f)
    cells = e8["cells"]

    out = {"provenance": "Derived from results/E8.json; no re-estimation.",
           "preferred": PREFERRED, "regions": BAS, "by_region": {}}

    print(f"{'region':<7s} {'group':<8s} {'quantity':<7s} {'n':>3s} "
          f"{'min':>10s} {'max':>10s} {'median':>10s} {'rel range':>10s} "
          f"{'ratio':>7s}")
    print("-" * 80)
    for ba in BAS:
        full = [k for k in cells if k.startswith(ba + "|") and k.endswith("|full")]
        wins = [k for k in cells if k.startswith(ba + "|") and not k.endswith("|full")]
        row = {"preferred": {q: cells[f"{ba}|{PREFERRED}"][f"{q}_target"
                                                           if q == "beta" else q]
                             for q in ("beta", "kappa")}}
        row["preferred"]["eta"] = cells[f"{ba}|{PREFERRED}"]["eta_max"]
        for grp, keys in (("spec", full), ("window", wins)):
            row[grp] = {
                "cells": sorted(k.split("|", 1)[1] for k in keys),
                "eta": spread([cells[k]["eta_max"] for k in keys]),
                "beta": spread([cells[k]["beta_target"] for k in keys]),
                "kappa": spread([cells[k]["kappa"] for k in keys]),
            }
            for q in ("eta", "beta", "kappa"):
                s = row[grp][q]
                if s is None:
                    continue
                ratio = "--" if s["ratio"] is None else f"{s['ratio']:.1f}"
                print(f"{NICE[ba]:<7s} {grp:<8s} {q:<7s} {s['n']:>3d} "
                      f"{s['min']:>10.5f} {s['max']:>10.5f} {s['median']:>10.5f} "
                      f"{s['rel_range']:>9.1%} {ratio:>7s}")
        out["by_region"][ba] = row
        print("-" * 80)

    # eta, beta and kappa side by side over the twelve specifications
    head = {}
    for ba in BAS:
        s = out["by_region"][ba]["spec"]
        head[ba] = {
            "eta_rel_range": s["eta"]["rel_range"],
            "beta_rel_range": s["beta"]["rel_range"],
            "kappa_rel_range": s["kappa"]["rel_range"],
            "beta_ratio": s["beta"]["ratio"],
            "kappa_ratio": s["kappa"]["ratio"],
        }
    out["headline"] = head
    print("\nspecification sensitivity, full window, relative range about the median")
    print(f"{'region':<7s} {'eta':>8s} {'beta':>8s} {'kappa':>8s}   "
          f"{'beta x':>7s} {'kappa x':>8s}")
    for ba in BAS:
        h = head[ba]
        print(f"{NICE[ba]:<7s} {h['eta_rel_range']:>7.1%} "
              f"{h['beta_rel_range']:>7.1%} {h['kappa_rel_range']:>7.1%}   "
              f"{h['beta_ratio']:>7.1f} {h['kappa_ratio']:>8.1f}")

    with open(OUT, "w") as f:
        json.dump(out, f, indent=1)
    print(f"\nwrote {OUT}")
