"""N8: hourly emission response of the RTS-GMLC test system, day by day.

For each of the 366 days it finds the least-cost commitment (gh/Dispatch.py) for the
day-ahead forecasts and then dispatches every hour with 0 to 1700 MW of extra load at
the datacenter sites.  This is what a grid operator can compute the day before.  The
second table repeats the dispatch with real-time load, wind, sun and water under the
same commitment.  This is what happens on the day.

Run:  python experiments/N8DispatchTable.py [WORKERS]
      -> results/N8DispatchTable.npz      day-ahead forecasts (ten minutes)
      python experiments/N8DispatchTable.py realtime [WORKERS]
      -> results/N8DispatchRealtime.npz   real-time values, needs the first file
"""
import os
import sys
import time
from multiprocessing import Pool

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "src"))
from gh.Dispatch import RTS, Hour, T                       # noqa: E402

DATA = os.path.join(HERE, "..", "data", "RtsGmlc")
OUT = os.path.join(HERE, "..", "results", "N8DispatchTable.npz")
OUT_RT = os.path.join(HERE, "..", "results", "N8DispatchRealtime.npz")
GRID = np.r_[0, 5, 10, 20, 35, 50, 75, 100:400:50, 400:1701:100].astype(float)
_S = None


def one_day(day):
    global _S
    if _S is None:
        _S = RTS(DATA)
    s = _S
    lines = s.commit(day, relax=True)["lines"]
    r = s.commit(day, lines=lines, limit=300.0)
    return (day, *hours(s, day, r["u"]), s.net[day].sum(1), s.vre[day].sum(1),
            s.avail[day].sum(1), r["u"].astype(np.int8), r["gap"])


def hours(s, day, u):
    """Emissions, curtailment and shed load of every hour and every extra load."""
    E, curt, shed = (np.zeros((T, GRID.size)) for _ in range(3))
    for t in range(T):
        h = Hour(s, day, t, u[:, t])
        for k, y in enumerate(GRID):
            E[t, k], curt[t, k], shed[t, k] = h.solve(y)
    return E, curt, shed


def one_day_rt(arg):
    global _S
    if _S is None:
        _S = RTS(DATA, "RealTime")
    day, u = arg
    return (day, *hours(_S, day, u), _S.net[day].sum(1), _S.vre[day].sum(1),
            _S.avail[day].sum(1))


def realtime(w):
    t0 = time.time()
    u = np.load(OUT)["u"]
    with Pool(w) as p:
        rows = sorted(p.imap_unordered(one_day_rt, list(enumerate(u)), chunksize=2),
                      key=lambda r: r[0])
    f = lambda k: np.array([r[k] for r in rows], np.float32)
    np.savez_compressed(OUT_RT, grid=GRID, E=f(1), curtailed=f(2), shed=f(3),
                        demand=f(4), vre=f(5), zero_carbon=f(6))
    print(f"wrote {os.path.relpath(OUT_RT)} in {time.time() - t0:.0f} s, "
          f"shed load {f(3).sum():.1f} MWh, without flexible load "
          f"{f(3)[:, :, 0].sum():.1f} MWh")


def main():
    t0 = time.time()
    arg = [a for a in sys.argv[1:] if a != "realtime"]
    w = int(arg[0]) if arg else max(1, (os.cpu_count() or 2) - 4)
    if "realtime" in sys.argv:
        return realtime(w)
    days = range(RTS(DATA).days)
    with Pool(w) as p:
        rows = sorted(p.imap_unordered(one_day, days, chunksize=2), key=lambda r: r[0])
    s = RTS(DATA)
    np.savez_compressed(
        OUT, grid=GRID, month=s.month, E=np.array([r[1] for r in rows], np.float32),
        curtailed=np.array([r[2] for r in rows], np.float32),
        shed=np.array([r[3] for r in rows], np.float32),
        demand=np.array([r[4] for r in rows]), vre=np.array([r[5] for r in rows]),
        zero_carbon=np.array([r[6] for r in rows]),
        u=np.array([r[7] for r in rows]), gap=np.array([r[8] for r in rows]))
    print(f"wrote {os.path.relpath(OUT)} in {time.time() - t0:.0f} s, "
          f"largest optimality gap {max(r[8] for r in rows):.1e}, "
          f"shed load {sum(r[3].sum() for r in rows):.1f} MWh")


if __name__ == "__main__":
    main()
