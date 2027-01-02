"""N2: what sampling error and time do to the published factors.

boot     The EIA-930 estimates are drawn again from resampled data: blocks of seven
         days, all 24 hours of a day together, so errors stay correlated over the day.
         The point estimate plays the truth and each draw plays the published number.
         Output: share of the Nash-to-planner gap that the static marginal factor and
         SHADE close, per draw.
truth    The same draws, but each one is the truth and the published number at once.
         Output: how uncertain the excess of the equilibrium itself is.
holdout  Factors estimated on one period predict the other: (i) day-to-day changes in
         emissions, compared with what was observed, (ii) schedules made with the old
         factors, scored with the new ones.  Periods: July-December 2024 and
         January-June 2025, and odd and even weeks of 2024.

Run:  python experiments/N2Uncertainty.py [WORKERS]   -> results/N2.json
      (a quarter of an hour with 16 processes)
"""
import datetime
import os
import sys
import time
from multiprocessing import Pool

import numpy as np

from rev_common import BAS, HERE, TODAY, regions, prof, save
import E1_calibrate as E1
from E3_main import conform
from E9_threshold import build
from N5Rules import agnostic
from gh import Fast as fast

CSV25 = os.path.join(HERE, "..", "data", "EIA930_BALANCE_2025_Jan_Jun.csv")
DRAWS, SEEDS, BLOCK = 200, 6, 7
SHARES = (TODAY, 0.02, 0.05)
T = 24


class Period:
    """Hourly observations of one region, kept by day so that days can be resampled."""

    def __init__(self, store, ba):
        hr, dem, E, vre = E1.series(store, ba)
        d = store["ba"][ba]
        ok = np.isfinite(d["dem"]) & (d["dem"] > 0) & (d["gen"].sum(1) > 0)
        assert np.array_equal(store["hod"][ok], hr) and np.array_equal(d["dem"][ok], dem)
        dates = np.array([f"{y:04d}-{m:02d}-{k:02d}" for y, m, k in
                          zip(store["year"], store["month"], store["day"])])[ok]
        self.days = sorted(set(dates.tolist()))
        ix = {d: k for k, d in enumerate(self.days)}
        day = np.array([ix[d] for d in dates])
        self.week = np.array([datetime.date.fromisoformat(d).isocalendar()[1]
                              for d in self.days])
        self.daily = float(dem.mean() * T)
        L = dem - vre
        self.aef, self.pair = [], []
        for h in range(1, T + 1):
            M = np.flatnonzero(hr == h)
            self.aef.append((day[M], E[M] / dem[M]))
            dL, de = np.diff(L[M]), np.diff(E[M])
            ok = np.abs(dL) > 1e-6
            self.pair.append((day[M][1:][ok], dL[ok], de[ok],
                              (0.5 * (L[M][1:] + L[M][:-1]))[ok]))

    def fit(self, w=None):
        """AEF, MEF and slope per hour with day weights w (default: every day once).
        The estimator of E1_calibrate.calibrate."""
        w = np.ones(len(self.days)) if w is None else w
        a, m, b, level = (np.zeros(T) for _ in range(4))
        for h in range(T):
            d, v = self.aef[h]
            a[h] = np.sum(w[d] * v) / np.sum(w[d])
            d, dL, de, Lm = self.pair[h]
            q = w[d]
            m[h] = np.sum(q * dL * de) / np.sum(q * dL * dL)
            level[h] = np.sum(q * Lm) / np.sum(q)
            Z = np.c_[dL, dL * (Lm - level[h])]
            b[h] = 0.5 * np.linalg.solve(Z.T @ (q[:, None] * Z), Z.T @ (q * de))[1]
        return a, m, b, level

    def r2(self, fit, w=None):
        """Share of the variance of day-to-day emission changes that a fit explains:
        average factor, marginal factor, marginal factor with its slope."""
        a, m, b, level = fit
        w = np.ones(len(self.days)) if w is None else w
        num, den = np.zeros(3), 0.0
        for h in range(T):
            d, dL, de, Lm = self.pair[h]
            q = w[d]
            for k, s in enumerate((a[h], m[h], m[h] + 2 * b[h] * (Lm - level[h]))):
                num[k] += np.sum(q * (de - s * dL) ** 2)
            den += np.sum(q * de ** 2)
        return (1.0 - num / den).tolist()


def games(a, m, b, daily, share):
    """Instance, its optimum and its average-factor equilibrium for every seed."""
    out = []
    for seed in range(SEEDS):
        g = fast.Game(build(a, m, b, daily, share, seed))
        out.append((g, fast.optimum(g, tol=1e-9)[1], g.cost(fast.equilibrium(g))))
    return out


def closures(gs, a, m, b):
    """Mean share of the gap closed by the static factor and by SHADE when (a, m, b)
    is published and the games gs hold the truth."""
    st = sh = gap = 0.0
    for g, best, nash in gs:
        p = g.but(a=a, m=m, b=b)
        st += nash - g.cost(fast.fixed_signal(p, m))
        sh += nash - g.cost(fast.shade(p, tol=1e-7)[0])
        gap += nash - best
    return st / gap, sh / gap


def as_truth(gs):
    """When the games gs hold the truth: excess of the equilibrium and of running on
    arrival, mean over the seeds, and the share of the gap that the exact factor closes."""
    ex = np.mean([[nash / best - 1, g.cost(agnostic(g)) / best - 1]
                  for g, best, nash in gs], axis=0)
    left = sum(g.cost(fast.fixed_signal(g, g.m)) - best for g, best, _ in gs)
    return (*ex, 1 - left / sum(nash - best for _, best, nash in gs))


_P, _G = {}, {}


def period(ba, year):
    if (ba, year) not in _P:
        s = E1.load() if year == 2024 else E1.load(CSV25)
        for x in BAS:
            _P[x, year] = Period(s, x)
    return _P[ba, year]


def boot(arg):
    ba, share, first, count = arg
    p = period(ba, 2024)
    a, m0, b0, dm = *p.fit()[:3], p.daily
    m, b, _, _ = conform(a, m0, b0)
    if (ba, share) not in _G:
        _G[ba, share] = games(a, m, b, dm, share)
    nd, rows = len(p.days), []
    for j in range(first, first + count):
        rng = np.random.default_rng(1000 + j)
        w = np.zeros(nd)
        for s in rng.integers(0, nd - BLOCK + 1, int(np.ceil(nd / BLOCK))):
            w[s:s + BLOCK] += 1
        aj, mj, bj, _ = p.fit(w)
        mj, bj, _, _ = conform(aj, mj, bj)
        e = mj / m - 1
        rows.append((*closures(_G[ba, share], aj, mj, bj), float(np.std(e)),
                     float(np.sqrt(np.mean(e ** 2))),
                     *as_truth(games(aj, mj, bj, dm, share))))
    return ba, share, rows


def holdout(ba):
    out = {}
    p24, p25 = period(ba, 2024), period(ba, 2025)
    odd = (p24.week % 2).astype(float)
    cases = {"2024H2 -> 2025H1": (p24, None, p25, None),
             "2025H1 -> 2024H2": (p25, None, p24, None),
             "odd -> even weeks": (p24, odd, p24, 1 - odd),
             "even -> odd weeks": (p24, 1 - odd, p24, odd)}
    for k, (p, w, q, v) in cases.items():
        f, t = p.fit(w), q.fit(v)
        mt, bt, _, _ = conform(t[0], t[1], t[2])
        mp, bp, _, _ = conform(f[0], f[1], f[2])
        r = dict(r2=q.r2(f, v), r2_same_period=q.r2(t, v),
                 mef_rms_change=float(np.sqrt(np.mean((f[1] / t[1] - 1) ** 2))),
                 aef_rms_change=float(np.sqrt(np.mean((f[0] / t[0] - 1) ** 2))),
                 slopes_with_same_sign=int(np.sum(np.sign(f[2]) == np.sign(t[2]))),
                 closure={})
        for share in SHARES:
            r["closure"][str(share)] = closures(games(t[0], mt, bt, q.daily, share),
                                                f[0], mp, bp)
        out[k] = r
    return ba, out


def main():
    t0 = time.time()
    w = int(sys.argv[1]) if len(sys.argv) > 1 else max(1, (os.cpu_count() or 2) - 4)
    reg = regions()
    for ba in BAS:                                   # same numbers as the calibration
        f = period(ba, 2024).fit()
        r = reg[ba]["primary_E1"]
        assert np.allclose(f[0], r["a"]) and np.allclose(f[1], r["m_raw"])
        assert np.allclose(f[2], r["b_raw"], atol=1e-12)
        assert np.isclose(period(ba, 2024).daily, prof(reg, ba)[3])
    jobs = [(ba, s, k, 10) for s in SHARES[::-1] for ba in BAS
            for k in range(0, DRAWS, 10)]
    with Pool(w) as pool:
        hold = pool.map_async(holdout, BAS, chunksize=1)
        parts = pool.map(boot, jobs, chunksize=1)
        hold = dict(hold.get())
    res = {ba: {} for ba in BAS}
    for ba in BAS:
        for s in SHARES:
            R = np.array([r for x, y, rows in parts if x == ba and y == s
                          for r in rows])
            q = lambda v: [float(z) for z in np.percentile(v, [5, 50, 95])]
            res[ba][str(s)] = dict(
                static=dict(q=q(R[:, 0]), mean=float(R[:, 0].mean()),
                            worse_than_nash=float(np.mean(R[:, 0] < 0))),
                shade=dict(q=q(R[:, 1]), mean=float(R[:, 1].mean()),
                           worse_than_nash=float(np.mean(R[:, 1] < 0))),
                shade_beats_static=float(np.mean(R[:, 1] > R[:, 0] + 1e-9)),
                hourly_error_spread=q(R[:, 2]), hourly_error_rms=q(R[:, 3]),
                truth=dict(zip(("nash", "agnostic", "fixed_closes"),
                               np.percentile(R[:, 4:], [2.5, 50, 97.5], axis=0).T.tolist()),
                           nash_beats_agnostic=float(np.mean(R[:, 4] < R[:, 5]))))
            r = res[ba][str(s)]
            print(ba, s, "static", np.round(100 * np.array(r["static"]["q"]), 1),
                  "shade", np.round(100 * np.array(r["shade"]["q"]), 1),
                  "P(shade>static) %.2f" % r["shade_beats_static"],
                  "error %.2f%%" % (100 * r["hourly_error_spread"][1]))
        for k, r in hold[ba].items():
            print("  ", k, "R2", np.round(r["r2"], 3), "same", np.round(
                r["r2_same_period"], 3), "dMEF %.1f%%" % (100 * r["mef_rms_change"]),
                "signs", r["slopes_with_same_sign"],
                {s: np.round(100 * np.array(c), 1).tolist()
                 for s, c in r["closure"].items()})
    save("N2.json", dict(config=dict(draws=DRAWS, seeds=SEEDS, block_days=BLOCK,
                                     shares=SHARES), boot=res, holdout=hold,
                         seconds=round(time.time() - t0)))


if __name__ == "__main__":
    main()
