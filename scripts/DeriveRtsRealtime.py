"""Hourly means of the five-minute real-time series of RTS-GMLC.

Input:  RTS_Data/timeseries_data_files of https://github.com/GridMod/RTS-GMLC (commit
        3ece0d3725c844056132393ee252b3083dd4eab4).  The files REAL_TIME_regional_Load.csv,
        REAL_TIME_wind.csv, REAL_TIME_pv.csv, REAL_TIME_rtpv.csv and REAL_TIME_hydro.csv
        may lie in FOLDER or below it.
Output: RealTime*.csv with one row per hour, in MW, to 0.01 MW.

Run:  python scripts/DeriveRtsRealtime.py FOLDER [OUT_FOLDER]      (default data/RtsGmlc)
"""
import csv
import glob
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(HERE, "..", "data", "RtsGmlc")


def main(folder, dst=OUT):
    for name, out in (("regional_Load", "Load"), ("wind", "Wind"), ("pv", "Pv"),
                      ("rtpv", "RooftopPv"), ("hydro", "Hydro")):
        found = glob.glob(os.path.join(folder, "**", f"REAL_TIME_{name}.csv"),
                          recursive=True)
        if len(found) != 1:
            raise SystemExit(f"REAL_TIME_{name}.csv: found {len(found)} files, need one")
        with open(found[0], newline="") as fh:
            rows = list(csv.reader(fh))
        head, v = rows[0], np.array(rows[1:], float)
        if len(v) % 12 or not np.array_equal(v[:, 3], np.tile(np.arange(1, 289),
                                                              len(v) // 288)):
            raise ValueError(f"{name}: unexpected periods")
        h = v[:, 4:].reshape(-1, 12, v.shape[1] - 4).mean(1)
        day = v[::12, :3].astype(int)
        with open(os.path.join(dst, f"RealTime{out}.csv"), "w", newline="") as fh:
            w = csv.writer(fh, lineterminator="\n")
            w.writerow(head)
            for k in range(len(h)):
                w.writerow([*day[k], k % 24 + 1, *(f"{x:.2f}".rstrip("0").rstrip(".")
                                                  for x in h[k])])
        print(name, h.shape, f"mean {h.sum(1).mean():.1f} MW")


if __name__ == "__main__":
    main(*sys.argv[1:3])
