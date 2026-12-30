"""V20: how much of the price-of-anarchy bound can be reached?

Theorem 4.3 gives PoA <= (3/2) / (1 - eta), a product of a strategic and an
accounting factor.

  A. random       400 random instances with b_t >= 0 and MEF_t >= AEF_t
  B. adversarial  360 two-slot instances with a wedge on the slot that looks cheaper
  C. calibrated   the instances of the main comparison (20 seeds per region), as they
                  are and with the slope scaled down by 1e-6 for operators and planner
                  alike, which leaves only the accounting part

For each instance the realized ratio is set against the bound with the largest eta
over the slots that carry load in the equilibrium or in the planner's solution.

Run:  python experiments/V20_tightness.py      -> results/V20.json
"""
import json
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import numpy as np

import gh.baselines as B
from gh.core import Feasible, Instance
from E3_main import _ne

OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)),
                   "..", "results", "V20.json")


def poa_of(inst):
    """Realized ratio and the bound of Theorem 4.3 over the slots in use."""
    xn = _ne(inst)
    Cs = B.planner_value(inst)
    xs, _sweeps = B._planner_bcd(inst)     # returns (profile, sweeps)
    yn, ys = xn.sum(axis=0), xs.sum(axis=0)
    active = (yn > 1e-12) | (ys > 1e-12)
    if not active.any():
        return None
    return {"poa": float(inst.social(xn) / Cs),
            "bound": float(inst.poa_bound(active)),
            "eta_active": float(np.max(inst.eta[active])),
            "n_active": int(active.sum())}


def random_instance(rng):
    """A random instance that meets the assumptions of Theorem 4.3."""
    T = int(rng.integers(2, 6))
    n = int(rng.integers(2, 9))
    a = rng.uniform(10, 400, T)
    eta = rng.uniform(0.0, 0.85, T)
    m = a / (1.0 - eta)
    b = rng.uniform(0, 1, T) * 10 ** rng.uniform(-4, 1)
    # energy and caps: keep the instance feasible, vary how binding the caps are
    E = rng.uniform(1, 100, n)
    slack = rng.uniform(1.05, 6.0)
    X = [Feasible(E=float(E[i]), u=np.full(T, float(E[i]) * slack / T), R=None)
         for i in range(n)]
    return Instance(a=a, m=m, b=b, X=X, psi=np.zeros((n, T)),
                    lam=np.zeros(n), label="random")


def adversarial(delta_eta, beta, n, cap_frac):
    """Two slots.  Slot 0 has the lower average factor and carries the wedge, slot
    1 has none.  Caps below 1 force part of the load into slot 1."""
    a = np.array([100.0, 100.0 * (1.0 + delta_eta)])
    m = np.array([a[0] / (1.0 - 0.85), a[1]])       # wedge on the cheap slot
    b = np.array([beta, beta])
    Ei = 10.0
    X = [Feasible(E=Ei, u=np.full(2, Ei * cap_frac), R=None) for _ in range(n)]
    return Instance(a=a, m=m, b=b, X=X, psi=np.zeros((n, 2)),
                    lam=np.zeros(n), label="adversarial")


if __name__ == "__main__":
    out = {"provenance": "SYNTHETIC (random, adversarial) and REPLAY-GRID / "
                         "SIM-WORKLOAD (calibrated).  Realized ratio against "
                         "the bound of Theorem 4.3.",
           "random": {}, "adversarial": {}, "calibrated": {}}

    # ---- A. random search ------------------------------------------------
    rng = np.random.default_rng(0)
    rows, best = [], None
    for k in range(400):
        inst = random_instance(rng)
        try:
            r = poa_of(inst)
        except Exception:
            continue
        if r is None or not np.isfinite(r["bound"]):
            continue
        r["frac"] = r["poa"] / r["bound"]
        rows.append(r)
        if best is None or r["frac"] > best["frac"]:
            best = dict(r)
    fr = np.array([r["frac"] for r in rows])
    pa = np.array([r["poa"] for r in rows])
    out["random"] = {"n": len(rows),
                     "frac_of_bound_max": float(fr.max()),
                     "frac_of_bound_median": float(np.median(fr)),
                     "poa_max": float(pa.max()),
                     "violations": int(np.sum(pa > np.array(
                         [r["bound"] for r in rows]) + 1e-9)),
                     "worst_case": best}
    print(f"A. random instances: {len(rows)}")
    print(f"   worst realized PoA {pa.max():.4f}, "
          f"largest fraction of its own bound {fr.max():.3f}, "
          f"median {np.median(fr):.3f}, violations {out['random']['violations']}")

    # ---- B. adversarial construction -------------------------------------
    adv, badv = [], None
    for delta_eta in (0.0, 0.02, 0.05, 0.1, 0.2):
        for beta in (0.01, 0.1, 1.0, 5.0, 20.0, 100.0):
            for n in (2, 4, 8, 32):
                for cap_frac in (0.55, 0.75, 1.0):
                    inst = adversarial(delta_eta, beta, n, cap_frac)
                    try:
                        r = poa_of(inst)
                    except Exception:
                        continue
                    if r is None or not np.isfinite(r["bound"]):
                        continue
                    r.update(delta_eta=delta_eta, beta=beta, n=n,
                             cap_frac=cap_frac,
                             frac=r["poa"] / r["bound"])
                    adv.append(r)
                    if badv is None or r["frac"] > badv["frac"]:
                        badv = dict(r)
    out["adversarial"] = {"n": len(adv), "best": badv,
                          "frac_max": max(r["frac"] for r in adv),
                          "poa_max": max(r["poa"] for r in adv)}
    print(f"B. adversarial: {len(adv)} constructions, "
          f"best PoA {out['adversarial']['poa_max']:.4f} at "
          f"{out['adversarial']['frac_max']:.3f} of its bound")
    print(f"   {badv}")

    # ---- C. the calibrated instances, over E3's twenty seeds -------------
    from E1_calibrate import BAS, load, hourly_profile
    from E3_main import build, conform, SEEDS
    print(f"C. calibrated instances, mean over {SEEDS} seeds ...", flush=True)
    store = load()
    for ba in BAS:
        a, m, be, dm = hourly_profile(store, ba)
        m2, b2, _, _ = conform(a, m, be)
        poas, poas0, bounds, etas = [], [], [], []
        for s in range(SEEDS):
            inst = build(a, m2, b2, dm, s)
            r = poa_of(inst)
            # The same instance almost without congestion.  The solver needs a
            # positive slope, so it is scaled by 1e-6 and not set to zero.
            flat = Instance(a=inst.a, m=inst.m, b=inst.b * 1e-6, X=inst.X,
                            psi=inst.psi, lam=inst.lam, arrival=inst.arrival)
            r0 = poa_of(flat)
            poas.append(r["poa"])
            poas0.append(r0["poa"])
            bounds.append(r["bound"])
            etas.append(r["eta_active"])
        poa = float(np.mean(poas))
        poa0 = float(np.mean(poas0))
        bound = float(np.mean(bounds))
        eta = float(np.mean(etas))
        out["calibrated"][ba] = {
            "seeds": SEEDS,
            "poa": poa, "poa_sd": float(np.std(poas, ddof=1)),
            "bound": bound, "eta_active": eta,
            "frac_of_bound": poa / bound,
            "poa_accounting_only": poa0,
            "poa_accounting_only_sd": float(np.std(poas0, ddof=1)),
            "accounting_factor_bound": 1.0 / (1.0 - eta),
            "strategic_factor_realised": poa / poa0,
            # True when the gap grows once congestion is removed
            "congestion_is_corrective": bool(poa < poa0),
        }
        c = out["calibrated"][ba]
        print(f"   {ba}: PoA {c['poa']:.4f}  bound {c['bound']:.2f}  "
              f"({100*c['frac_of_bound']:.1f}% of it); accounting-only PoA "
              f"{c['poa_accounting_only']:.4f}, accounting factor alone "
              f"{c['accounting_factor_bound']:.2f}, strategic factor realized "
              f"{c['strategic_factor_realised']:.5f}"
              f"{'  [congestion CORRECTIVE]' if c['congestion_is_corrective'] else ''}",
              flush=True)

    with open(OUT, "w") as f:
        json.dump(out, f, indent=1)
    print(f"\nwrote {OUT}")
