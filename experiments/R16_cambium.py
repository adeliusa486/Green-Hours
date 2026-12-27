"""R16 -- a public modelled marginal rate (NREL/NLR Cambium 2024) as the signal.

Provenance: written with AI assistance for the IJCAI-27 revision.

R1/R1b feed the game synthetic errors in the published marginal factor.  A
scheduler that does not estimate its own factor would download one; Cambium's
short-run marginal emission rate (srmer_co2_c) is the standard public choice
in the United States.  This script asks two questions.

1.  How far is Cambium's 2025 Mid-case rate from the factor we measure from
    EIA-930 (E1, July-December 2024), in level, in shape (Pearson and rank
    correlation over the 24 hours) and in the de-meaned hourly deviation, the
    part that changes a schedule?  Cambium month-hour means are averaged over
    July-December, weighted by days.  Cambium reports hours 0-23 in local
    STANDARD time (column tz); EIA-930's hour number is hour ending in local
    clock time, so E1 index h is clock hour [h, h+1).  During daylight time
    (July-October, most of November is standard time) clock hour h is standard
    hour h-1.  "dst" aligns for this, "raw" does not; both are reported.
    PJM is the busbar-load-weighted mean of Cambium's PJM_East (ET) and
    PJM_West (CT) regions, PJM_West shifted one hour to Eastern time.
2.  What does the game do when Cambium is the published factor?  As in R1b:
    a static schedule on m_pub (rev_common.signal_static) and SHADE's limit,
    the planner of the published model (R1b.shade_outcome), both scored with
    the true (E1) social cost at today's share, six seeds.  Signals: the truth,
    Cambium SRMER (dst and raw), Cambium LRMER (dst), Cambium's average rate
    aer_load_co2_c (dst), and a flat signal (no information) as the floor.

Run:  python experiments/R16_cambium.py [CISO|ERCO|PJM ...]
      python experiments/R16_cambium.py merge
"""
import glob
import json
import os
import sys
import time

import numpy as np

from rev_common import (BAS, NICE, TODAY, regions, prof, signal_static,
                        mean_ci, save, planner_certified)
import E9_threshold as E9
import R1b_signal_error_shade as R1b
from gh.shade_jacobi import potential_jacobi

HERE = os.path.dirname(os.path.abspath(__file__))
CAMBIUM = os.path.join(HERE, "..", "data", "cambium2024_2025_monthhour.json")
SCENARIO = "MidCase"
MONTHS = [7, 8, 9, 10, 11, 12]
DAYS_IN = {7: 31, 8: 31, 9: 30, 10: 31, 11: 30, 12: 31}
DST_MONTHS = {7, 8, 9, 10}             # daylight time all month (2024 and 2025)
SEEDS = 6
GEA = {"CISO": ["CAISO"], "ERCO": ["ERCOT"], "PJM": ["PJM_East", "PJM_West"]}
TZ_SHIFT = {"CAISO": 0, "ERCOT": 0, "PJM_East": 0, "PJM_West": 1}  # to the BA's E1 clock


def cambium_profile(cam, ba, field, dst):
    """24-hour July-December profile of one Cambium field on E1's hour index."""
    gs = GEA[ba]
    num, den = np.zeros(24), np.zeros(24)
    for g in gs:
        d = cam["data"][SCENARIO][g]
        for mo in MONTHS:
            v = np.array(d[field][mo - 1], float)
            w = np.array(d["busbar_load"][mo - 1], float)
            sh = TZ_SHIFT[g] + (1 if (dst and mo in DST_MONTHS) else 0)
            v, w = np.roll(v, sh), np.roll(w, sh)   # index h <- hour h - sh
            num += DAYS_IN[mo] * w * v
            den += DAYS_IN[mo] * w
    return num / den


def rank_corr(x, y):
    rx = np.argsort(np.argsort(x))
    ry = np.argsort(np.argsort(y))
    return float(np.corrcoef(rx, ry)[0, 1])


def compare(m, c):
    dev = (c - c.mean()) - (m - m.mean())
    return dict(level_true=float(m.mean()), level_cambium=float(c.mean()),
                pearson=float(np.corrcoef(m, c)[0, 1]),
                spearman=rank_corr(m, c),
                demeaned_dev_rms=float(np.sqrt(np.mean(dev ** 2))),
                demeaned_dev_rel=float(np.sqrt(np.mean(dev ** 2)) / m.mean()),
                spread_true=float(m.max() - m.min()),
                spread_cambium=float(c.max() - c.min()),
                cleanest_hour_true=int(np.argmin(m)),
                cleanest_hour_cambium=int(np.argmin(c)),
                cleanest4_overlap=len(set(np.argsort(m)[:4]) & set(np.argsort(c)[:4])))


def run_region(reg, cam, ba):
    t0 = time.time()
    a, m, b, dm = prof(reg, ba)
    sig = {"truth": m,
           "srmer_dst": cambium_profile(cam, ba, "srmer_co2_c", True),
           "srmer_raw": cambium_profile(cam, ba, "srmer_co2_c", False),
           "lrmer_dst": cambium_profile(cam, ba, "lrmer_co2_c", True),
           "aer_dst": cambium_profile(cam, ba, "aer_load_co2_c", True),
           "flat": np.full(24, float(m.mean()))}
    stats = {k: compare(m, v) for k, v in sig.items() if k not in ("truth", "flat")}
    stats["aef_E1_vs_aer"] = compare(a, sig["aer_dst"])
    rows = {k: [] for k in sig}
    for seed in range(SEEDS):
        inst = E9.build(a, m, b, dm, TODAY, seed)
        _, Cs, cert, how = planner_certified(inst)
        R1b.CERTS.append((cert, how))
        Cne = inst.social(potential_jacobi(inst)[0])
        gap = Cne - Cs
        for k, mp in sig.items():
            Cst = inst.social(signal_static(inst, mp))
            Csh = inst.social(R1b.shade_outcome(inst, np.asarray(mp, float)))
            rows[k].append(dict(static_closed=(Cne - Cst) / gap,
                                shade_closed=(Cne - Csh) / gap,
                                static_ratio=Cst / Cs, shade_ratio=Csh / Cs,
                                nash_ratio=Cne / Cs))
        print(f"  {NICE[ba]} seed {seed} done ({time.time()-t0:.0f}s)", flush=True)
    game = {k: {f: dict(zip(("mean", "ci95"), mean_ci([r[f] for r in v])))
                for f in ("static_closed", "shade_closed", "static_ratio",
                          "shade_ratio", "nash_ratio")} for k, v in rows.items()}
    for k in rows:
        game[k]["per_seed"] = rows[k]
    print(f"\n  {NICE[ba]}: Cambium vs E1 MEF", flush=True)
    for k, s in stats.items():
        print(f"    {k:>14s}: level {s['level_true']:.0f} vs {s['level_cambium']:.0f}"
              f"  pearson {s['pearson']:+.2f} spearman {s['spearman']:+.2f}"
              f"  de-meaned rms {s['demeaned_dev_rms']:.1f} kg/MWh "
              f"({100*s['demeaned_dev_rel']:.1f}% of the mean)", flush=True)
    print(f"  {NICE[ba]}: share of the equilibrium gap closed (static | SHADE)",
          flush=True)
    for k, g in game.items():
        print(f"    {k:>10s}: {100*g['static_closed']['mean']:8.2f}% | "
              f"{100*g['shade_closed']['mean']:8.2f}%", flush=True)
    return dict(signals={k: [float(x) for x in v] for k, v in sig.items()},
                comparison=stats, game=game)


def merge():
    out = {}
    for fn in sorted(glob.glob(os.path.join(HERE, "..", "results", "R16_cambium_*.json"))):
        d = json.load(open(fn))
        out[d["region"]] = d
    cam = json.load(open(CAMBIUM))
    save("R16_cambium.json", dict(
        provenance=("REPLAY-GRID (EIA-930 Jul-Dec 2024) / MODELLED (Cambium 2024 "
                    "Mid-case, year 2025, month-hour) / SIM-WORKLOAD, today's share"),
        cambium_source=cam["source"], cambium_sha256=cam["source_sha256"],
        regions=out))


def main():
    if len(sys.argv) > 1 and sys.argv[1] == "merge":
        merge()
        return
    reg = regions()
    cam = json.load(open(CAMBIUM))
    want = [b for b in sys.argv[1:] if b in BAS] or BAS
    for ba in want:
        res = run_region(reg, cam, ba)
        save(f"R16_cambium_{ba}.json", dict(
            region=ba, scenario=SCENARIO, months=MONTHS, seeds=SEEDS,
            share=TODAY, results=res,
            planner_certificate_rel_max=max(c for c, _ in R1b.CERTS),
            planner_methods=sorted({h for _, h in R1b.CERTS})))


if __name__ == "__main__":
    main()
