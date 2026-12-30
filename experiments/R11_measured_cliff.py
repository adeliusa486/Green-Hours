"""R11: the curtailment cliff at measured strength (CAISO, July-December 2024).

V10 and V11 use a synthetic headroom (60% of the planner's load) and synthetic
jumps.  Here the headroom is the curtailment that CAISO recorded, and the
response above it is estimated from the EIA-930 data of the main calibration.

Data
  * CAISO "Production and Curtailments Data - 2024": five-minute wind and solar
    curtailment with CAISO's reason code, summed to hourly MWh by
    scripts/derive_caiso_curtailment.py (data/caiso_curtailment_hourly.json).
    July to December 2024 is E1's window.  183 days have data, because
    EIA-930 has none for CISO on 2 November.
  * EIA-930 BALANCE file July-December 2024, balancing authority CISO.

Calibration
  1. Headroom H_dt = curtailed MWh in hour t of day d.  "system" counts CAISO's
     System reason only, oversupply that any load in the balancing authority can
     absorb.  "system+local" adds the Local reason, curtailment behind
     transmission constraints that only load inside the constrained area can
     absorb.
  2. Response above the headroom: E1's estimator on the day pairs in which
     neither day had System curtailment in that hour.  Local curtailment occurs
     in 89-97% of the hours HE09 to HE16, so excluding it too leaves too few
     pairs.  Without the restriction the estimator reproduces E1, which is
     checked at run time.  The profile then goes through E3_main.conform.
  3. Inside the headroom the marginal factor is 0 and the curvature is the floor.
     A ramp of 1 MWh/h smooths the kink (gh.measured_cliff).

What stays the same.  The workload generator (E9.build, n = 32) and the charge
a_t + b_t y_t of the primary profile.  The Nash equilibrium and the baseline
schedules are therefore those of the main comparison, and only the cost that
scores them changes: expected emissions under the cliff, averaged over the 183
days, against the planner for that cost.

Methods.  Nash, carbon-agnostic, naive forecast-taking, static signalling with
E1's marginal factor (static_E1), static signalling with the expected marginal
factor at zero load under the cliff, G_t(0) (static_cliff), the planner of the
smooth model, where SHADE rests when it uses E1's slopes (smooth_planner), and
the planner for the cliff cost, certified by its Frank-Wolfe gap.

strategic_share = (C(static_cliff) - C*) / (C(Nash) - C*).

oracle.  The static rule applied to G_t(y*_t), the expected marginal factor at
the cliff planner's own total, which nobody knows in advance.  R13b computes the
best fixed signal exactly.

Run:  python experiments/R11_measured_cliff.py            everything, serial
      python experiments/R11_measured_cliff.py system 0   one variant and share
            index, written to results/R11_parts/
      python experiments/R11_measured_cliff.py oracle system 0
            the oracle rule for one variant and share index, written to
            results/R11_parts/oracle_<variant>_<share>.json
      python experiments/R11_measured_cliff.py merge      parts -> one file
      Both part commands can be split by seed: append `seed <k>` (k = 0..5),
            then run once more with `join` in place of `seed <k>`.
"""
import collections
import datetime
import json
import os
import sys
import time

import numpy as np

from rev_common import (TODAY, PRIMARY, regions, prof, signal_static, mean_ci,
                        planner_certified, save, RES)
import E1_calibrate as E1
import E9_threshold as E9
from E3_main import conform
import gh.baselines as B
from gh.shade_jacobi import potential_jacobi
from gh.measured_cliff import MixtureCliff, planner

HERE = os.path.dirname(os.path.abspath(__file__))
CURT = os.path.join(HERE, "..", "data", "caiso_curtailment_hourly.json")
BA = "CISO"
T = 24
SHARES = [TODAY, 2 * TODAY, 5 * TODAY]
SEEDS = 6
RAMP = 1.0
CERT_TOL = 1e-7
VARIANTS = ("system", "system+local")


# --------------------------------------------------------------------------
# data
# --------------------------------------------------------------------------

def curtailment():
    d = json.load(open(CURT))
    cur = {}
    for r in d["records"]:
        cur[(r["date"], int(r["hour"]))] = (r["system_MWh"], r["local_MWh"])
    return d, cur


def series_dated(store, ba):
    """E1.series for the default specification, plus the date of each hour.  The
    assertion below checks that the arrays equal E1.series' output."""
    hr, dem, E, vre = E1.series(store, ba)
    d = store["ba"][ba]
    F = E1.factors(E1.EF_GAS_DEFAULT)
    ef = np.array([F[k] for k in store["fuels"]])
    own_g = d["gen"].sum(axis=1)
    own_e = d["gen"] @ ef
    key = "WECC" if ba in E1.WECC else "EAST"
    ext = store["inter"][key] - d["gen"]
    ext_g = ext.sum(axis=1)
    with np.errstate(invalid="ignore", divide="ignore"):
        ci = np.where(ext_g > 0, (ext @ ef) / np.maximum(ext_g, 1e-9), np.nan)
    ci = np.where(np.isfinite(ci), ci, np.nanmean(ci[np.isfinite(ci)]))
    ni = d["dem"] - own_g
    with np.errstate(invalid="ignore", divide="ignore"):
        Ef = np.where(ni > 0.0, own_e + ni * ci,
                      own_e * d["dem"] / np.maximum(own_g, 1e-9))
    ok = (np.isfinite(d["dem"]) & (d["dem"] > 0) & (own_g > 0)
          & np.isfinite(Ef))
    dates = np.array([f"{y:04d}-{m:02d}-{dd:02d}" for y, m, dd in
                      zip(store["year"], store["month"], store["day"])])[ok]
    assert np.array_equal(store["hod"][ok], hr) and np.allclose(Ef[ok], E)
    return hr, dem, E, vre, dates


def estimate(hr, dem, E, vre, keep_obs=None):
    """E1.calibrate's MEF and beta per hour-of-day bin, on the day pairs whose
    two observations both have keep_obs True (all pairs when None)."""
    load = dem - vre
    mef, beta = np.full(T, np.nan), np.full(T, np.nan)
    n_pairs = np.zeros(T, int)
    for h in range(1, T + 1):
        M = np.flatnonzero(hr == h)
        if M.size < 40:
            continue
        e_, L_ = E[M], load[M]
        de, dL = np.diff(e_), np.diff(L_)
        Lm = 0.5 * (L_[:-1] + L_[1:])
        keep = np.abs(dL) > 1e-6
        if keep_obs is not None:
            k = keep_obs[M]
            keep &= k[:-1] & k[1:]
        de, dL, Lm = de[keep], dL[keep], Lm[keep]
        if len(de) < 30:
            continue
        mef[h - 1] = float(dL @ de / (dL @ dL))
        X = np.column_stack([dL, dL * (Lm - Lm.mean())])
        c, *_ = np.linalg.lstsq(X, de, rcond=None)
        beta[h - 1] = 0.5 * float(c[1])
        n_pairs[h - 1] = len(de)
    return mef, beta, n_pairs


def calibrate_uncurtailed(cur):
    store = E1.load()
    hr, dem, E, vre, dates = series_dated(store, BA)
    sysc = np.array([cur.get((d, int(h)), (0.0, 0.0))[0]
                     for d, h in zip(dates, hr)])
    anyc = np.array([sum(cur.get((d, int(h)), (0.0, 0.0)))
                     for d, h in zip(dates, hr)])
    m_all, b_all, n_all = estimate(hr, dem, E, vre)
    c1 = E1.calibrate(store, BA, nboot=1)
    assert np.allclose(m_all, c1["mef_h"], rtol=1e-12, equal_nan=True)
    assert np.allclose(b_all, c1["beta_h"], rtol=1e-10, equal_nan=True)
    # m_nc: no System curtailment in either hour of the pair.  m_na: no
    # curtailment of any kind, kept for comparison (too few pairs in HE09-HE16).
    m_nc, b_nc, n_nc = estimate(hr, dem, E, vre, keep_obs=sysc <= 0.0)
    m_na, b_na, n_na = estimate(hr, dem, E, vre, keep_obs=anyc <= 0.0)

    def share(v):
        return np.array([float(np.mean(v[hr == h] > 0.0))
                         for h in range(1, T + 1)])
    return dict(mef_all=m_all, beta_all=b_all, pairs_all=n_all,
                mef_nc=m_nc, beta_nc=b_nc, pairs_nc=n_nc,
                mef_no_curtailment_at_all=m_na,
                beta_no_curtailment_at_all=b_na,
                pairs_no_curtailment_at_all=n_na,
                share_hours_system_curtailed=share(sysc),
                share_hours_any_curtailed=share(anyc),
                days=sorted(set(dates.tolist())))


def headroom(cur, days, variant):
    H = np.zeros((len(days), T))
    for i, d in enumerate(days):
        for h in range(1, T + 1):
            s, l = cur.get((d, h), (0.0, 0.0))
            H[i, h - 1] = s if variant == "system" else s + l
    return H


# --------------------------------------------------------------------------
# one instance
# --------------------------------------------------------------------------

LAST_CLIFF = {}    # the optimum that cliff_optimum returned last, read by R14


def cliff_optimum(cl, inst, x0):
    """The cliff optimum: the sweeping planner from x0, or the exact solver.

    The sweeps stall above the required certificate on some headrooms (the 2025
    headroom at a 1.9% share, System+Local at 0.38%).  There the optimum comes
    from the polymatroid structure (cliff_exact.py), and the planner, started at
    that point, has to certify it."""
    r = planner(cl, inst.X, x0, K=200, tol=1e-14, cert_tol=1e-10,
                patience=3)
    r["exact"] = False
    if r["cert"] > CERT_TOL:
        from R13b_exact_static import ranks_all
        from cliff_exact import exact_point
        first = r["rounds"]
        r = exact_point(cl, ranks_all(inst), inst.X)
        r["rounds"] += first
        r["exact"] = True
    if r["cert"] > CERT_TOL:
        raise RuntimeError(f"cliff planner certificate {r['cert']:.1e}")
    LAST_CLIFF["r"] = r
    return r


def point(p, cl, share, seed):
    a, m, b, dm = p
    inst = E9.build(a, m, b, dm, share, seed)
    xs = {}
    xs["nash"] = potential_jacobi(inst)[0]
    xs["agnostic"] = B.carbon_agnostic(inst)
    xs["naive"] = signal_static(inst, a)
    xs["static_E1"] = signal_static(inst, m)
    xs["static_cliff"] = signal_static(inst, cl.marginal(np.zeros(T)))
    xp, Cs_smooth, cert_s, _ = planner_certified(inst)
    xs["smooth_planner"] = xp
    t0 = time.time()
    r = cliff_optimum(cl, inst, xp)
    Cs = r["cost"]
    row = dict(Cstar_kg_per_day=Cs, cliff_cert=r["cert"],
               cliff_rounds=r["rounds"], cliff_seconds=time.time() - t0,
               cliff_exact=r["exact"],
               smooth=dict(Cstar=Cs_smooth, cert=cert_s,
                           nash=inst.social(xs["nash"]) / Cs_smooth,
                           static_E1=inst.social(xs["static_E1"]) / Cs_smooth),
               flex_MWh_per_day=float(sum(X.E for X in inst.X)))
    for k, x in xs.items():
        y = x.sum(0)
        row[k] = dict(ratio=cl.cost(y) / Cs, true_kg=cl.cost(y),
                      peak_MWh_h=float(y.max()),
                      share_days_over_H=float(np.mean(y[None, :] > cl.H)))
    yp = r["x"].sum(0)
    row["cliff_planner"] = dict(peak_MWh_h=float(yp.max()),
                                share_days_over_H=float(
                                    np.mean(yp[None, :] > cl.H)))
    return row


def summarise(rows):
    s = {}
    meths = [k for k in rows[0] if isinstance(rows[0][k], dict)
             and "ratio" in rows[0][k]]
    for k in meths:
        s[k] = dict(ratio=mean_ci([r[k]["ratio"] for r in rows]),
                    excess_t_per_day=mean_ci([(r[k]["ratio"] - 1.0)
                                              * r["Cstar_kg_per_day"] / 1e3
                                              for r in rows]),
                    share_days_over_H=mean_ci([r[k]["share_days_over_H"]
                                               for r in rows]))

    def closure(k):
        return mean_ci([(r["nash"]["ratio"] - r[k]["ratio"])
                        / max(r["nash"]["ratio"] - 1.0, 1e-15) for r in rows])
    s["closes"] = {k: closure(k) for k in meths if k != "nash"}
    s["strategic_share"] = mean_ci(
        [(r["static_cliff"]["ratio"] - 1.0)
         / max(r["nash"]["ratio"] - 1.0, 1e-15) for r in rows])
    s["smooth_reference"] = dict(
        nash=mean_ci([r["smooth"]["nash"] for r in rows]),
        static_E1_closes=mean_ci(
            [(r["smooth"]["nash"] - r["smooth"]["static_E1"])
             / max(r["smooth"]["nash"] - 1.0, 1e-15) for r in rows]))
    s["cliff_cert_max"] = max(r["cliff_cert"] for r in rows)
    s["cliff_rounds_max"] = max(r["cliff_rounds"] for r in rows)
    return s


def oracle_point(p, cl, share, seed):
    """The static rule with the signal G(y*), for one seed."""
    a, m, b, dm = p
    inst = E9.build(a, m, b, dm, share, seed)
    xp = planner_certified(inst)[0]
    r = cliff_optimum(cl, inst, xp)
    Cs = r["cost"]
    yp = r["x"].sum(0)
    sig = cl.marginal(yp)
    y = signal_static(inst, sig).sum(0)
    return dict(seed=seed, Cstar_kg_per_day=Cs, cliff_cert=r["cert"],
                ratio=cl.cost(y) / Cs, peak_MWh_h=float(y.max()),
                planner_peak_MWh_h=float(yp.max()), signal=sig.tolist())


def seed_file(kind, var, share, sd):
    """Row of one seed, for runs split by seed (`seed k`, then `join`)."""
    return os.path.join("R11_parts", "seeds", f"{kind}{var}_{share:.4f}_s{sd}.json")


def oracle(var, share, seed_only=None, join=False):
    """Run the oracle rule and pair it with the stored part's Nash rows.

    seed_only: compute that seed alone and store its row.  join: read the
    stored rows instead of computing them, then check and summarize."""
    meta, cur = curtailment()
    cal = calibrate_uncurtailed(cur)
    days = [d for d in cal["days"] if "2024-07-01" <= d <= "2024-12-31"]
    a, m, b, dm = prof(regions(), BA)
    m_nc, b_nc = np.array(cal["mef_nc"]), np.array(cal["beta_nc"])
    for v in (m_nc, b_nc):
        bad = ~np.isfinite(v)
        if bad.any():
            v[bad] = np.interp(np.flatnonzero(bad), np.flatnonzero(~bad),
                               v[~bad], period=T)
    m_hi, b_hi = conform(a, m_nc, b_nc)[:2]
    cl = MixtureCliff(headroom(cur, days, var), m_hi, b_hi, ramp=RAMP)
    key = f"{var}@{share:.4f}"
    if seed_only is not None:
        os.makedirs(os.path.join(RES, "R11_parts", "seeds"), exist_ok=True)
        save(seed_file("oracle_", var, share, seed_only),
             oracle_point((a, m, b, dm), cl, share, seed_only))
        return
    stored = json.load(open(os.path.join(
        RES, "R11_parts", f"{var}_{share:.4f}.json")))["results"][key]["rows"]
    rows = []
    for sd in range(SEEDS):
        if join:
            r = json.load(open(os.path.join(
                RES, seed_file("oracle_", var, share, sd))))
        else:
            r = oracle_point((a, m, b, dm), cl, share, sd)
        ref = stored[sd]
        rel = abs(r["Cstar_kg_per_day"] - ref["Cstar_kg_per_day"]) \
            / ref["Cstar_kg_per_day"]
        if rel > 1e-8:
            raise RuntimeError(f"seed {sd}: planner cost differs from the "
                               f"stored part by {rel:.1e}")
        g = ref["nash"]["ratio"] - 1.0
        r["closes"] = (ref["nash"]["ratio"] - r["ratio"]) / max(g, 1e-15)
        r["static_E1_closes"] = (ref["nash"]["ratio"]
                                 - ref["static_E1"]["ratio"]) / max(g, 1e-15)
        rows.append(r)
        print(f"  {key} seed {sd}: oracle static ratio {r['ratio']:.4f} "
              f"closes {100*r['closes']:6.1f}% (static E1 "
              f"{100*r['static_E1_closes']:6.1f}%)", flush=True)
    summ = dict(ratio=mean_ci([r["ratio"] for r in rows]),
                closes=mean_ci([r["closes"] for r in rows]),
                cliff_cert_max=max(r["cliff_cert"] for r in rows))
    os.makedirs(os.path.join(RES, "R11_parts"), exist_ok=True)
    save(os.path.join("R11_parts", f"oracle_{var}_{share:.4f}.json"),
         dict(key=key, rows=rows, summary=summ))
    print(f"{key:24s} oracle static closes {100*summ['closes'][0]:6.1f}%",
          flush=True)


def main():
    meta, cur = curtailment()
    cal = calibrate_uncurtailed(cur)
    days = [d for d in cal["days"] if "2024-07-01" <= d <= "2024-12-31"]
    reg = regions()
    a, m, b, dm = prof(reg, BA)
    m_nc = np.array(cal["mef_nc"])
    b_nc = np.array(cal["beta_nc"])
    for v in (m_nc, b_nc):
        bad = ~np.isfinite(v)
        if bad.any():
            v[bad] = np.interp(np.flatnonzero(bad), np.flatnonzero(~bad),
                               v[~bad], period=T)
    m_hi, b_hi, n_mef_clip, n_beta_neg = conform(a, m_nc, b_nc)
    print(f"uncurtailed estimate: beta < 0 in {n_beta_neg} of 24 bins "
          f"(all pairs: {int(np.sum(cal['beta_all'] < 0))}); MEF clipped to "
          f"AEF in {n_mef_clip}", flush=True)
    for h in range(T):
        print(f"  HE{h+1:02d} sys {cal['share_hours_system_curtailed'][h]:4.2f}"
              f" any {cal['share_hours_any_curtailed'][h]:4.2f}"
              f"  MEF all {cal['mef_all'][h]:6.1f} unc {cal['mef_nc'][h]:6.1f}"
              f"  beta all {cal['beta_all'][h]: .2e} unc {cal['beta_nc'][h]: .2e}"
              f"  pairs {cal['pairs_all'][h]}/{cal['pairs_nc'][h]}", flush=True)
    out = dict(provenance="REPLAY-GRID (EIA-930, CAISO curtailment) / "
                          "SIM-WORKLOAD",
               curtailment_source=meta["source"],
               curtailment_sha256=meta["source_sha256"],
               days=len(days), ramp=RAMP, seeds=SEEDS,
               calibration={k: (np.asarray(v).tolist()
                                if not isinstance(v, list) else v)
                            for k, v in cal.items() if k != "days"},
               m_hi=m_hi.tolist(), b_hi=b_hi.tolist(),
               n_beta_negative_uncurtailed=n_beta_neg,
               n_beta_negative_all=int(np.sum(cal["beta_all"] < 0)),
               results={})
    p = (a, m, b, dm)
    t0 = time.time()
    only = None
    if len(sys.argv) >= 3:
        only = (sys.argv[1], SHARES[int(sys.argv[2])])
    # `<var> <share idx> seed <k>` computes one seed and stores its row;
    # `<var> <share idx> join` builds the part from the six stored rows.
    seed_only = (int(sys.argv[4]) if len(sys.argv) >= 5
                 and sys.argv[3] == "seed" else None)
    join = len(sys.argv) >= 4 and sys.argv[3] == "join"
    for var in VARIANTS:
        if only and var != only[0]:
            continue
        H = headroom(cur, days, var)
        cl = MixtureCliff(H, m_hi, b_hi, ramp=RAMP)
        out.setdefault("headroom", {})[var] = dict(
            mean_MWh_h=H.mean(axis=0).tolist(),
            share_days_positive=(H > 0).mean(axis=0).tolist(),
            p90_MWh_h=np.percentile(H, 90, axis=0).tolist(),
            static_signal=cl.marginal(np.zeros(T)).tolist())
        for share in SHARES:
            if only and share != only[1]:
                continue
            if seed_only is not None:
                os.makedirs(os.path.join(RES, "R11_parts", "seeds"),
                            exist_ok=True)
                row = point(p, cl, share, seed_only)
                save(seed_file("", var, share, seed_only), row)
                print(f"  seed {seed_only}: NE {row['nash']['ratio']:.4f} "
                      f"| cert {row['cliff_cert']:.1e} "
                      f"| {time.time()-t0:.0f}s", flush=True)
                return
            if join:
                rows = [json.load(open(os.path.join(
                    RES, seed_file("", var, share, sd)))) for sd in range(SEEDS)]
            else:
                rows = [point(p, cl, share, sd) for sd in range(SEEDS)]
            key = f"{var}@{share:.4f}"
            s = summarise(rows)
            out["results"][key] = dict(variant=var, share=share, rows=rows,
                                       summary=s)
            print(f"{key:24s} NE {s['nash']['ratio'][0]:.4f} "
                  f"static(E1) closes {100*s['closes']['static_E1'][0]:6.1f}% "
                  f"static(cliff) {100*s['closes']['static_cliff'][0]:6.1f}% "
                  f"smooth SHADE {100*s['closes']['smooth_planner'][0]:6.1f}% "
                  f"strategic {100*s['strategic_share'][0]:5.1f}% | smooth "
                  f"model: NE {s['smooth_reference']['nash'][0]:.4f} static "
                  f"{100*s['smooth_reference']['static_E1_closes'][0]:.1f}% "
                  f"| cert {s['cliff_cert_max']:.1e} "
                  f"| {time.time()-t0:.0f}s", flush=True)
            if only:
                os.makedirs(os.path.join(RES, "R11_parts"), exist_ok=True)
                save(os.path.join("R11_parts", f"{var}_{share:.4f}.json"), out)
            else:
                save("R11_measured_cliff.json", out)


def merge():
    """Combine results/R11_parts/*.json into results/R11_measured_cliff.json."""
    import glob
    allp = sorted(glob.glob(os.path.join(RES, "R11_parts", "*.json")))
    parts = [f for f in allp if not os.path.basename(f).startswith("oracle_")]
    orac = [f for f in allp if os.path.basename(f).startswith("oracle_")]
    out = None
    for f in parts:
        d = json.load(open(f))
        if out is None:
            out = d
            continue
        out["results"].update(d["results"])
        out.setdefault("headroom", {}).update(d.get("headroom", {}))
    order = [f"{v}@{s:.4f}" for v in VARIANTS for s in SHARES]
    out["results"] = {k: out["results"][k] for k in order
                      if k in out["results"]}
    for f in orac:
        o = json.load(open(f))
        if o["key"] in out["results"]:
            out["results"][o["key"]]["oracle_static"] = dict(
                rows=o["rows"], summary=o["summary"])
    missing = [k for k in order if k not in out["results"]]
    out["missing"] = missing
    save("R11_measured_cliff.json", out)
    print(f"merged {len(parts)} parts; missing: {missing or 'none'}")


if __name__ == "__main__":
    if len(sys.argv) >= 2 and sys.argv[1] == "merge":
        merge()
    elif len(sys.argv) >= 4 and sys.argv[1] == "oracle":
        oracle(sys.argv[2], SHARES[int(sys.argv[3])],
               seed_only=(int(sys.argv[5]) if len(sys.argv) >= 6
                          and sys.argv[4] == "seed" else None),
               join=len(sys.argv) >= 5 and sys.argv[4] == "join")
    else:
        main()
