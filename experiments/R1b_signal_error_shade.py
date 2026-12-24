"""R1b -- the same mis-estimated marginal factor, fed to SHADE as well.

Provenance: written with AI assistance for the IJCAI-27 revision.

R1 shows that a static marginal signal closes far less of the equilibrium gap
once the published marginal factor carries estimation error.  SHADE's adder
uses the same estimate, so the fair question is whether SHADE does any better
under the same error.  SHADE converges to the minimiser of the social cost
AS THE MECHANISM SEES IT, i.e. with the published m in place of the true one
(gh.shade_jacobi), so its outcome under a published m_pub is the planner of
the published model, evaluated here with the true social cost.

Signals, all paired with a static schedule on the same published m_pub:
  * each of E8's 19 alternative specifications (truth = primary);
  * level distortions m_pub = a + s (m - a);
  * hourly multiplicative noise m_pub = m (1 + sigma e_t) for sigma in SIGMAS,
    NOISE_DRAWS draws per seed.  The smallest sigmas match the sampling error
    E8 reports for the primary estimator at its argmax hour (relative HAC
    standard error 1.9-3.1%); the specification spread E8 reports for the
    target-hour level is 25-43%.

The planner (for C* and for SHADE's outcome) is rev_common.planner_certified:
the line-search iteration with a Frank-Wolfe certificate of at most 1e-7 of
the cost on every solve, falling back to the exact cyclic planner otherwise.
The JSON records the worst certificate and the methods used.

Run:  python experiments/R1b_signal_error_shade.py [CISO|ERCO|PJM ...]
"""
import sys
import time

import numpy as np

from rev_common import (BAS, NICE, TODAY, PRIMARY, regions, prof, spec_keys,
                        signal_static, mean_ci, save, planner_certified)
import E9_threshold as E9
import gh.baselines as B
from gh.core import Instance
from gh.shade_jacobi import potential_jacobi

CERTS = []      # (Frank-Wolfe certificate / C*, method) of every planner solve

SEEDS = 6
S_LEVEL = [0.0, 0.5, 0.75, 0.9, 1.1, 1.25, 1.5]
SIGMAS = [0.01, 0.02, 0.03, 0.05, 0.10, 0.20]
NOISE_DRAWS = 5


def shade_outcome(inst, m_pub):
    """SHADE's limit under a published marginal factor m_pub: the planner of
    the published model.  `a` does not enter the planner; it is clipped only
    so the Instance constructor's MEF >= AEF check passes."""
    pub = Instance(a=np.minimum(inst.a, m_pub), m=m_pub, b=inst.b, X=inst.X,
                   psi=inst.psi, lam=inst.lam, arrival=inst.arrival)
    x, _, cert, how = planner_certified(pub)
    CERTS.append((cert, how))
    return x


def run_region(reg, ba):
    t0 = time.time()
    a, m, b, dm = prof(reg, ba)
    keys = [k for k in spec_keys(reg, ba) if k != PRIMARY]
    rec = {}

    def add(name, row):
        rec.setdefault(name, []).append(row)

    for seed in range(SEEDS):
        inst = E9.build(a, m, b, dm, TODAY, seed)
        _, Cs, cert, how = planner_certified(inst)
        CERTS.append((cert, how))
        Cne = inst.social(potential_jacobi(inst)[0])
        gap = Cne - Cs

        def both(m_pub):
            Cst = inst.social(signal_static(inst, m_pub))
            Csh = inst.social(shade_outcome(inst, np.asarray(m_pub, float)))
            return dict(static_ratio=Cst / Cs, shade_ratio=Csh / Cs,
                        static_closed=(Cne - Cst) / gap,
                        shade_closed=(Cne - Csh) / gap)

        add("truth", both(m))
        for k in keys:
            add(f"spec:{k}", both(np.array(reg[ba][k]["m"])))
        for s in S_LEVEL:
            add(f"level:{s}", both(a + s * (m - a)))
        rng = np.random.default_rng(20_000 + seed)
        for sg in SIGMAS:
            for _ in range(NOISE_DRAWS):
                add(f"noise:{sg}", both(m * (1.0 + sg * rng.standard_normal(m.size))))
        print(f"  {NICE[ba]} seed {seed} done ({time.time()-t0:.0f}s)",
              flush=True)

    out = {}
    for name, rows in rec.items():
        out[name] = {f: dict(zip(("mean", "ci95"),
                                 mean_ci([r[f] for r in rows])))
                     for f in ("static_ratio", "shade_ratio", "static_closed",
                               "shade_closed")}
        out[name]["n"] = len(rows)
    print(f"\n  {NICE[ba]}  share of the equilibrium gap closed "
          f"(static | SHADE), mean over seeds and draws:", flush=True)
    for name in ["truth"] + [f"level:{s}" for s in S_LEVEL] + \
            [f"noise:{s}" for s in SIGMAS]:
        o = out[name]
        print(f"    {name:>12s}: {100*o['static_closed']['mean']:7.2f}% | "
              f"{100*o['shade_closed']['mean']:7.2f}%", flush=True)
    sp = [(k, out[k]) for k in out if k.startswith("spec:")]
    lo = min(sp, key=lambda kv: kv[1]["static_closed"]["mean"])
    print(f"    19 alternative specifications: static "
          f"{100*min(v['static_closed']['mean'] for _, v in sp):.1f}-"
          f"{100*max(v['static_closed']['mean'] for _, v in sp):.1f}%, SHADE "
          f"{100*min(v['shade_closed']['mean'] for _, v in sp):.1f}-"
          f"{100*max(v['shade_closed']['mean'] for _, v in sp):.1f}% "
          f"(worst static: {lo[0]})", flush=True)
    return out


def main():
    reg = regions()
    want = [b for b in sys.argv[1:] if b in BAS] or BAS
    for ba in want:
        save(f"R1b_signal_error_shade_{ba}.json",
             {"provenance": "REPLAY-GRID / SIM-WORKLOAD, today's share",
              "region": ba, "seeds": SEEDS, "sigmas": SIGMAS,
              "levels": S_LEVEL, "results": run_region(reg, ba),
              "planner_certificate_rel_max": max(c for c, _ in CERTS),
              "planner_methods": sorted({h for _, h in CERTS}),
              "planner_solves": len(CERTS)})
        CERTS.clear()


if __name__ == "__main__":
    main()
