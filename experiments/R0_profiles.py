"""R0 -- hourly grid profiles under every specification, computed once.

Provenance: written with AI assistance for the IJCAI-27 revision.

The R-series experiments (R1-R8) all need the same inputs: for each region and
each estimator specification of E8, the 24 hourly values of the average factor
a_t, the marginal factor m_t and the curvature b_t, the daily load, and the
mean hourly demand D_t.  Parsing the 48 MB EIA file and re-running the
regressions inside every experiment would cost minutes each time, so this
script does it once and writes results/R0_profiles.json.

Specifications are E8's one-axis-at-a-time grid around the primary
(consumption boundary, net-load regressor, OLS, full window): 20 cells per
region.  Missing hour-of-day bins are filled by periodic interpolation, the
same rule E1 and E9 use.  Both the raw and the conformed (MEF >= AEF, beta
floored, E3_main.conform) vectors are stored, with the number of clipped bins.

The primary profile is stored twice: once from E1.hourly_profile, which is
exactly what E3 builds its instances from, and once from E8.estimate.  R-series
experiments use the E1 copy for the primary, so their primary-specification
numbers are comparable with Table 1.

Run:  python experiments/R0_profiles.py          (minutes; reads data/)
"""
import json
import os
import sys
import time

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.join(HERE, "..", "src"))

from E1_calibrate import BAS, load, hourly_profile          # noqa: E402
from E3_main import conform                                 # noqa: E402
import E8_mef_identification as E8                          # noqa: E402

OUT = os.path.join(HERE, "..", "results", "R0_profiles.json")
T = 24
PRIMARY = ("consumption", "netload", "ols", "full")


def grid_cells():
    cells = [PRIMARY]
    cells += [(b, "netload", "ols", "full") for b in E8.BOUNDARIES[1:]]
    cells += [("consumption", r, "ols", "full") for r in E8.REGRESSORS[1:]]
    cells += [("consumption", "netload", e, "full") for e in E8.ESTIMATORS[1:]]
    cells += [("consumption", "netload", "ols", w) for w in E8.WINDOWS[1:]]
    return [c for c in cells
            if not (c[2] == "theilsen" and c[1] in
                    ("decomposed", "netload_lag", "netload_interchange"))]


def fill(v):
    v = np.asarray(v, float).copy()
    bad = ~np.isfinite(v)
    if bad.all():
        return None
    if bad.any():
        v[bad] = np.interp(np.flatnonzero(bad), np.flatnonzero(~bad),
                           v[~bad], period=T)
    return v


def pack(a, m, b, dm, D):
    m2, b2, n_mef, n_beta = conform(a, m, b)
    return dict(a=a.tolist(), m_raw=m.tolist(), b_raw=b.tolist(),
                m=m2.tolist(), b=b2.tolist(), n_mef_clipped=int(n_mef),
                n_beta_clipped=int(n_beta), daily_MWh=float(dm),
                D=D.tolist(),
                eta_max_all_hours=float(np.max(1.0 - a / m2)),
                argmax_hour=int(np.argmax(1.0 - a / m2)))


def main():
    t0 = time.time()
    print("loading EIA-930 ...", flush=True)
    store = load()
    print(f"  loaded in {time.time()-t0:.0f}s", flush=True)
    out = {"provenance": "REPLAY-GRID.  EIA-930 BALANCE Jul-Dec 2024, "
                         "E8 estimators; conformed with E3_main.conform.",
           "primary": "|".join(PRIMARY), "regions": {}}
    for ba in BAS:
        reg = {}
        # primary as E3 sees it
        a, m, b, dm = hourly_profile(store, ba)
        e = E8.estimate(store, ba, *PRIMARY)
        hr, dem = e["hr"], e["dem"]
        D = np.array([np.nanmean(dem[hr == h]) for h in range(1, T + 1)])
        reg["primary_E1"] = pack(np.asarray(a, float), np.asarray(m, float),
                                 np.asarray(b, float), dm, D)
        for cell in grid_cells():
            key = "|".join(cell)
            e = E8.estimate(store, ba, *cell)
            a, m, b = fill(e["aef"]), fill(e["mef"]), fill(e["beta"])
            if a is None or m is None or b is None:
                print(f"  {ba} {key}: not estimable", flush=True)
                continue
            hr, dem = e["hr"], e["dem"]
            D = np.array([np.nanmean(dem[hr == h]) for h in range(1, T + 1)])
            dm = float(np.nanmean(dem) * T)
            reg[key] = pack(a, m, b, dm, D)
            s = E8.summarise(e)
            if s is not None:
                reg[key]["eta_max_target"] = float(s["eta_max"])
                reg[key]["mef_target"] = float(s["mef_target"])
            print(f"  {ba} {key:48s} eta_all={reg[key]['eta_max_all_hours']:.3f}"
                  f"  clipped mef/beta={reg[key]['n_mef_clipped']}/"
                  f"{reg[key]['n_beta_clipped']}", flush=True)
        out["regions"][ba] = reg
    os.makedirs(os.path.dirname(OUT), exist_ok=True)
    json.dump(out, open(OUT, "w"), indent=1)
    print(f"wrote {os.path.relpath(OUT)} ({time.time()-t0:.0f}s)", flush=True)


if __name__ == "__main__":
    main()
