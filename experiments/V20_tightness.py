"""V20: how much of the price-of-anarchy bound can be reached?

Theorem 4.3 gives C(NE) / C* <= max(3/2, max_t MEF_t / AEF_t), where t runs over the
slots that carry load in the equilibrium or in the optimum.

  A. random       400 random instances with b_t >= 0 and MEF_t >= AEF_t
  B. adversarial  360 two-slot instances with a signal error on the slot that looks
                  cheaper, among them nearly flat ones that approach the bound
  C. calibrated   the instances of the main comparison (20 seeds per region), as they
                  are and with the slope scaled down by 1e-6 for agents and planner
                  alike, which leaves only the signal error

Run:  python experiments/V20_tightness.py [WORKERS]      -> results/V20.json
"""
import json
import os
import sys
from multiprocessing import Pool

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
    r = {"poa": float(inst.social(xn) / Cs), "bound": float(inst.poa_bound(active)),
         "ratio_active": float(np.max(inst.m[active] / inst.a[active])),
         "n_active": int(active.sum())}
    r["frac"] = r["poa"] / r["bound"]
    return r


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


def adversarial(delta, beta, n, cap_frac):
    """Two slots.  Slot 0 has the lower average factor and carries the signal error,
    slot 1 has none.  Caps below 1 force part of the load into slot 1."""
    a = np.array([100.0, 100.0 * (1.0 + delta)])
    m = np.array([a[0] / (1.0 - 0.85), a[1]])       # error on the cheap slot
    b = np.array([beta, beta])
    Ei = 10.0
    X = [Feasible(E=Ei, u=np.full(2, Ei * cap_frac), R=None) for _ in range(n)]
    return Instance(a=a, m=m, b=b, X=X, psi=np.zeros((n, 2)),
                    lam=np.zeros(n), label="adversarial")


def one(job):
    kind, par = job
    if kind == "random":
        return kind, poa_of(random_instance(np.random.default_rng([20, par])))
    if kind == "adversarial":
        return kind, dict(poa_of(adversarial(*par)),
                          **dict(zip(("delta", "beta", "n", "cap_frac"), par)))
    from E1_calibrate import hourly_profile, load
    from E3_main import build, conform
    ba, seed = par
    a, m, be, dm = hourly_profile(load(), ba)
    m2, b2, _, _ = conform(a, m, be)
    inst = build(a, m2, b2, dm, seed)
    # The same instance almost without congestion.  The solver needs a positive slope,
    # so it is scaled by 1e-6 and not set to zero.
    flat = Instance(a=inst.a, m=inst.m, b=inst.b * 1e-6, X=inst.X,
                    psi=inst.psi, lam=inst.lam, arrival=inst.arrival)
    return kind, dict(poa_of(inst), ba=ba, poa_signal_only=poa_of(flat)["poa"])


def main():
    from E1_calibrate import BAS
    from E3_main import SEEDS
    w = int(sys.argv[1]) if len(sys.argv) > 1 else max(1, (os.cpu_count() or 2) - 4)
    jobs = [("calibrated", (ba, s)) for ba in BAS for s in range(SEEDS)]
    jobs += [("random", k) for k in range(400)]
    jobs += [("adversarial", (d, b, n, c)) for d in (0.0001, 0.02, 0.05, 0.1, 0.2)
             for b in (0.0001, 0.01, 0.1, 1.0, 5.0, 20.0) for n in (2, 4, 8, 32)
             for c in (0.55, 0.75, 1.0)]
    with Pool(w) as p:
        res = p.map(one, jobs, chunksize=4)
    out = {"provenance": "SYNTHETIC (random, adversarial) and REPLAY-GRID / "
                         "SIM-WORKLOAD (calibrated).  Realized ratio against the "
                         "bound of Theorem 4.3."}
    for kind in ("random", "adversarial"):
        R = [r for k, r in res if k == kind]
        fr = np.array([r["frac"] for r in R])
        out[kind] = {"n": len(R), "frac_max": float(fr.max()),
                     "frac_median": float(np.median(fr)),
                     "poa_max": max(r["poa"] for r in R),
                     "violations": int(np.sum(fr > 1 + 1e-9)),
                     "best": R[int(np.argmax(fr))]}
        print(kind, {k: v for k, v in out[kind].items()})
    out["calibrated"] = {}
    for ba in BAS:
        R = [r for k, r in res if k == "calibrated" and r["ba"] == ba]
        f = lambda k: float(np.mean([r[k] for r in R]))
        out["calibrated"][ba] = {
            "seeds": SEEDS, "poa": f("poa"), "bound": f("bound"),
            "frac_of_bound": f("poa") / f("bound"),
            "poa_signal_only": f("poa_signal_only"),
            # the gap without congestion against the gap with it, minus one
            "gap_change": (f("poa_signal_only") - 1) / (f("poa") - 1) - 1}
        print(ba, out["calibrated"][ba])
    with open(OUT, "w") as f:
        json.dump(out, f, indent=1)
    print(f"wrote {OUT}")


if __name__ == "__main__":
    main()
