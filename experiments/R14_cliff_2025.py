"""R14 -- the measured cliff out of sample: CAISO, January-May 2025.

Provenance: written with AI assistance for the IJCAI-27 revision.

R11 measures the curtailment cliff on July-December 2024, the half-year every
other number in the paper is calibrated on.  This script reruns R11's code,
unchanged, on months it has never seen:

  * CAISO "Production and Curtailments Data - 2025", 1 January - 31 May 2025
    (all the workbook held when it was downloaded on 24 December 2026), summed
    to hourly MWh by scripts/derive_caiso_curtailment.py into
    data/caiso_curtailment_hourly_2025.json.  System 0.55 TWh and Local
    2.19 TWh in five months, against 0.27 and 3.15 TWh in all of 2024: spring
    is when CAISO curtails, so the cliff is stronger here than in R11.
  * EIA-930 BALANCE January-June 2025 (V18's file), cut to the same five
    months, for the response past the headroom.

Two games, each scored against the 2025 cliff:
  fixed   operators charged R0's 2024 primary profile, as in R11.  Nash and
          the baselines are R11's schedules (checked at run time against the
          stored R11 part, through the smooth-model ratios); only the
          yardstick moves.  This is a clearinghouse that calibrated last year.
  refit   the operators' profile (a, m, b, daily load) re-estimated on the
          five months with E1.hourly_profile and conformed as R0 conforms it,
          so the game and the yardstick come from the same months.

The response past the headroom is conformed against the 2025 average factor in
both games, because it describes the 2025 grid.  Everything else is R11's:
the estimator (day pairs with no System curtailment in either hour), the two
headroom variants, the ramp, shares, seeds and methods, the cliff planner and
its Frank-Wolfe certificate (R11.point is called as it is), and the oracle
check with G(y*), computed here from the same cliff optimum that R11.point
computes rather than from a second one (R11.cliff_optimum, which falls back
to the exact solver of experiments/cliff_exact.py where the planner stalls).

Run:  python experiments/R14_cliff_2025.py <fixed|refit> <variant> <share idx>
          one part, written to results/R14_parts/
      python experiments/R14_cliff_2025.py merge
      Split by seed: append `seed <k>` (k = 0..5, one row to
      results/R14_parts/seeds/), then `join` to build the part from the rows.
"""
import json
import os
import sys
import time

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.join(HERE, "..", "src"))

import R11_measured_cliff as R11                              # noqa: E402
import E1_calibrate as E1                                     # noqa: E402
import E9_threshold as E9                                     # noqa: E402
from E3_main import conform                                   # noqa: E402
from rev_common import (regions, prof, signal_static, save,   # noqa: E402
                        mean_ci, RES)
from gh.measured_cliff import MixtureCliff                    # noqa: E402

CURT25 = os.path.join(HERE, "..", "data", "caiso_curtailment_hourly_2025.json")
CSV25 = os.path.join(HERE, "..", "data", "EIA930_BALANCE_2025_Jan_Jun.csv")
FIRST, LAST = "2025-01-01", "2025-05-31"
GAMES = ("fixed", "refit")
T = R11.T
PARTS = os.path.join(RES, "R14_parts")


# --------------------------------------------------------------------------
# data
# --------------------------------------------------------------------------

def curtailment_2025():
    d = json.load(open(CURT25))
    cur = {(r["date"], int(r["hour"])): (r["system_MWh"], r["local_MWh"])
           for r in d["records"]}
    dates = sorted({k[0] for k in cur})
    if dates[0] < FIRST or dates[-1] > LAST:
        raise RuntimeError(f"curtailment file spans {dates[0]}..{dates[-1]}, "
                           f"outside {FIRST}..{LAST}")
    return d, cur


def subset(store, keep):
    """The store restricted to the hours where keep is True, order kept."""
    out = dict(store)
    for k in ("hod", "month", "day", "year", "dow", "dayno"):
        out[k] = store[k][keep]
    out["ba"] = {ba: {k: v[keep] for k, v in d.items()}
                 for ba, d in store["ba"].items()}
    out["inter"] = {k: v[keep] for k, v in store["inter"].items()}
    out["n_hours"] = int(keep.sum())
    return out


def load_2025():
    store = E1.load(CSV25)
    dates = np.array([f"{y:04d}-{m:02d}-{dd:02d}" for y, m, dd in
                      zip(store["year"], store["month"], store["day"])])
    return subset(store, (dates >= FIRST) & (dates <= LAST))


def calibrate_uncurtailed_2025(cur, store):
    """R11.calibrate_uncurtailed on the 2025 store.  R11 calls E1.load()
    inside; it is pointed at the 2025 store for the duration of the call, so
    the estimator, the pair rule and R11's run-time check against
    E1.calibrate are the same code."""
    orig = E1.load
    E1.load = lambda path=None: store
    try:
        return R11.calibrate_uncurtailed(cur)
    finally:
        E1.load = orig


def fill(v):
    v = np.array(v, float)
    bad = ~np.isfinite(v)
    if bad.any():
        v[bad] = np.interp(np.flatnonzero(bad), np.flatnonzero(~bad),
                           v[~bad], period=T)
    return v, int(bad.sum())


def setup(game):
    meta, cur = curtailment_2025()
    store = load_2025()
    cal = calibrate_uncurtailed_2025(cur, store)
    days = [d for d in cal["days"] if FIRST <= d <= LAST]
    a25, m25, b25, dm25 = E1.hourly_profile(store, R11.BA)
    if game == "fixed":
        p = prof(regions(), R11.BA)
    else:
        m_c, b_c = conform(np.asarray(a25, float), np.asarray(m25, float),
                           np.asarray(b25, float))[:2]
        p = (np.asarray(a25, float), m_c, b_c, float(dm25))
    m_nc, n_fill_m = fill(cal["mef_nc"])
    b_nc, n_fill_b = fill(cal["beta_nc"])
    m_hi, b_hi, n_mef_clip, n_beta_neg = conform(np.asarray(a25, float),
                                                 m_nc, b_nc)
    info = dict(curtailment_source=meta["source"],
                curtailment_sha256=meta["source_sha256"],
                eia_file=os.path.basename(CSV25), window=[FIRST, LAST],
                days=len(days),
                calibration={k: (np.asarray(v).tolist()
                                 if not isinstance(v, list) else v)
                             for k, v in cal.items() if k != "days"},
                aef_2025=np.asarray(a25, float).tolist(),
                mef_2025_all_pairs=np.asarray(m25, float).tolist(),
                beta_2025_all_pairs=np.asarray(b25, float).tolist(),
                daily_MWh_2025=float(dm25),
                game=dict(a=p[0].tolist(), m=p[1].tolist(), b=p[2].tolist(),
                          daily_MWh=p[3]),
                m_hi=m_hi.tolist(), b_hi=b_hi.tolist(),
                n_bins_filled_mef=n_fill_m, n_bins_filled_beta=n_fill_b,
                n_mef_clipped_to_aef=int(n_mef_clip),
                n_beta_negative_uncurtailed=int(n_beta_neg),
                n_beta_negative_all=int(np.sum(np.asarray(cal["beta_all"])
                                               < 0)))
    return p, cur, days, m_hi, b_hi, info


# --------------------------------------------------------------------------
# one instance: R11.point, plus the oracle signal from the same optimum
# --------------------------------------------------------------------------

def point(p, cl, share, seed):
    R11.LAST_CLIFF.clear()
    row = R11.point(p, cl, share, seed)
    r = R11.LAST_CLIFF["r"]
    a, m, b, dm = p
    inst = E9.build(a, m, b, dm, share, seed)
    sig = cl.marginal(r["x"].sum(0))
    y = signal_static(inst, sig).sum(0)
    row["static_oracle"] = dict(
        ratio=cl.cost(y) / row["Cstar_kg_per_day"], true_kg=cl.cost(y),
        peak_MWh_h=float(y.max()),
        share_days_over_H=float(np.mean(y[None, :] > cl.H)))
    return row


def check_fixed_against_R11(rows, var, share):
    """In the fixed game the smooth-model ratios do not depend on the cliff,
    so they must equal the ones R11 stored for the same share and seed."""
    f = os.path.join(RES, "R11_parts", f"{var}_{share:.4f}.json")
    if not os.path.exists(f):
        return None
    ref = json.load(open(f))["results"][f"{var}@{share:.4f}"]["rows"]
    worst = 0.0
    for r, q in zip(rows, ref):
        for k in ("nash", "static_E1"):
            worst = max(worst, abs(r["smooth"][k] - q["smooth"][k]))
    if worst > 1e-9:
        raise RuntimeError(f"fixed game differs from R11 by {worst:.1e}")
    return worst


def seed_file(game, var, share, sd):
    """Row of one seed, for runs split by seed (`seed k`, then `join`)."""
    return os.path.join("R14_parts", "seeds", f"{game}_{var}_{share:.4f}_s{sd}.json")


def part(game, var, share, seed_only=None, join=False):
    """One part.  seed_only: compute that seed alone and store its row.
    join: read the six stored rows instead of computing them."""
    p, cur, days, m_hi, b_hi, info = setup(game)
    print(f"{game}: {info['days']} days, uncurtailed bins filled "
          f"{info['n_bins_filled_mef']}/{info['n_bins_filled_beta']} "
          f"(MEF/beta), beta < 0 in {info['n_beta_negative_uncurtailed']} "
          f"of 24, MEF clipped to AEF in {info['n_mef_clipped_to_aef']}",
          flush=True)
    for h in range(T):
        c = info["calibration"]
        print(f"  HE{h+1:02d} sys {c['share_hours_system_curtailed'][h]:4.2f}"
              f" any {c['share_hours_any_curtailed'][h]:4.2f}"
              f"  MEF all {c['mef_all'][h]:6.1f} unc {c['mef_nc'][h]:6.1f}"
              f"  m_hi {m_hi[h]:6.1f}  pairs {c['pairs_all'][h]}/"
              f"{c['pairs_nc'][h]}", flush=True)
    H = R11.headroom(cur, days, var)
    cl = MixtureCliff(H, m_hi, b_hi, ramp=R11.RAMP)
    t0 = time.time()
    rows = []
    for sd in ([seed_only] if seed_only is not None else range(R11.SEEDS)):
        if join:
            rows.append(json.load(open(os.path.join(
                RES, seed_file(game, var, share, sd)))))
        else:
            rows.append(point(p, cl, share, sd))
        r = rows[-1]
        g = r["nash"]["ratio"] - 1.0
        print(f"  seed {sd}: NE {r['nash']['ratio']:.4f} "
              f"static(E1) {r['static_E1']['ratio']:.4f} "
              f"static(cliff) {r['static_cliff']['ratio']:.4f} "
              f"oracle {r['static_oracle']['ratio']:.4f} "
              f"strategic {100*(r['static_cliff']['ratio']-1)/max(g,1e-15):6.1f}%"
              f" | cert {r['cliff_cert']:.1e} | {time.time()-t0:.0f}s",
              flush=True)
    if seed_only is not None:
        os.makedirs(os.path.join(PARTS, "seeds"), exist_ok=True)
        save(seed_file(game, var, share, seed_only), rows[0])
        return
    s = R11.summarise(rows)
    chk = check_fixed_against_R11(rows, var, share) if game == "fixed" \
        else None
    key = f"{game}|{var}@{share:.4f}"
    out = dict(provenance="REPLAY-GRID (EIA-930 2025, CAISO curtailment "
                          "2025) / SIM-WORKLOAD",
               key=key, game=game, variant=var, share=share,
               ramp=R11.RAMP, seeds=R11.SEEDS, info=info,
               headroom=dict(mean_MWh_h=H.mean(axis=0).tolist(),
                             share_days_positive=(H > 0).mean(axis=0).tolist(),
                             p90_MWh_h=np.percentile(H, 90, axis=0).tolist(),
                             static_signal=cl.marginal(np.zeros(T)).tolist()),
               fixed_game_matches_R11=chk, rows=rows, summary=s)
    os.makedirs(PARTS, exist_ok=True)
    save(os.path.join("R14_parts", f"{game}_{var}_{share:.4f}.json"), out)
    print(f"{key:30s} NE {s['nash']['ratio'][0]:.4f} "
          f"static(E1) closes {100*s['closes']['static_E1'][0]:6.1f}% "
          f"static(cliff) {100*s['closes']['static_cliff'][0]:6.1f}% "
          f"oracle {100*s['closes']['static_oracle'][0]:6.1f}% "
          f"strategic {100*s['strategic_share'][0]:5.1f}% "
          f"| cert {s['cliff_cert_max']:.1e} | {time.time()-t0:.0f}s",
          flush=True)


def merge():
    import glob
    files = sorted(glob.glob(os.path.join(PARTS, "*.json")))
    res = {}
    info = {}
    for f in files:
        d = json.load(open(f))
        res[d["key"]] = dict(game=d["game"], variant=d["variant"],
                             share=d["share"], headroom=d["headroom"],
                             fixed_game_matches_R11=d[
                                 "fixed_game_matches_R11"],
                             rows=d["rows"], summary=d["summary"])
        info.setdefault(d["game"], d["info"])
    order = [f"{g}|{v}@{s:.4f}" for g in GAMES for v in R11.VARIANTS
             for s in R11.SHARES]
    out = dict(provenance="REPLAY-GRID (EIA-930 2025, CAISO curtailment "
                          "2025) / SIM-WORKLOAD",
               window=[FIRST, LAST], info=info,
               results={k: res[k] for k in order if k in res},
               missing=[k for k in order if k not in res])
    save("R14_cliff_2025.json", out)
    print(f"merged {len(files)} parts; missing: {out['missing'] or 'none'}")


if __name__ == "__main__":
    if len(sys.argv) >= 2 and sys.argv[1] == "merge":
        merge()
    elif len(sys.argv) >= 4 and sys.argv[1] in GAMES:
        part(sys.argv[1], sys.argv[2], R11.SHARES[int(sys.argv[3])],
             seed_only=(int(sys.argv[5]) if len(sys.argv) >= 6
                        and sys.argv[4] == "seed" else None),
             join=len(sys.argv) >= 5 and sys.argv[4] == "join")
    else:
        sys.exit(__doc__)
