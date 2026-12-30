"""V10: a kink in the grid's response raises the strategic share of the gap.

The smooth model spreads the curvature evenly over the load.  Here emissions
rise slowly up to a headroom of 60% of the planner's load in each slot and
`jump` times as fast above it.  Operators are still charged a_t + b_t y_t, so
the equilibrium is the same in both cases, and only the social cost and its
planner change:

    smooth   C(y) = sum_t m_t y_t + b_t y_t^2
    cliff    piecewise, with the kink at the headroom (gh.cliff)

The gap is split in two.  The accounting part disappears when operators are
charged the right marginal level m_t without their effect on others.  The
strategic part is what remains then.

Synthetic instances (gh.instances, `kappa` is kappa_0 in the supplement).

Run:  python experiments/V10_cliff.py      -> results/V10.json
"""
import sys, os, json
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))
import numpy as np
from gh.instances import make_instance
from gh.core import nash
from gh.baselines import planner_value
from gh.cliff import cliff_from_instance, social_cliff, planner_cliff

N, T, SEEDS = 16, 24, 4
KAPPAS = [0.5, 1.0, 2.0, 4.0]
JUMPS = [3.0, 6.0, 12.0]


def _ne(inst):
    r = nash(inst)
    return r[0] if isinstance(r, tuple) else r


def split_smooth(inst):
    Cs = planner_value(inst)
    total = inst.social(_ne(inst)) / Cs - 1.0
    a_save = inst.a.copy()
    try:
        inst.a = inst.m.copy()              # wedge removed, congestion left
        strat = inst.social(_ne(inst)) / Cs - 1.0
    finally:
        inst.a = a_save
    return total, total - strat, strat


def split_cliff(inst, cl):
    Cs = planner_cliff(inst, cl)
    total = social_cliff(inst, cl, _ne(inst)) / Cs - 1.0
    a_save = inst.a.copy()
    try:
        inst.a = inst.m.copy()
        strat = social_cliff(inst, cl, _ne(inst)) / Cs - 1.0
    finally:
        inst.a = a_save
    return total, total - strat, strat


print(f"{'kappa':>6s} {'jump':>6s} | {'model':>7s} {'total':>8s} "
      f"{'account':>9s} {'strategic':>10s} {'share':>8s}")
print("-" * 67)
rows = []
for kap in KAPPAS:
    # smooth reference
    ts, as_, ss = [], [], []
    for s in range(SEEDS):
        inst = make_instance(n=N, T=T, seed=s, kappa=kap, lam=0.0)
        t, a, st = split_smooth(inst)
        ts.append(t); as_.append(a); ss.append(st)
    t, a, st = np.mean(ts), np.mean(as_), np.mean(ss)
    sh = st / t if abs(t) > 1e-12 else float("nan")
    print(f"{kap:6.1f} {'--':>6s} | {'smooth':>7s} {100*t:7.2f}% {100*a:8.2f}% "
          f"{100*st:9.2f}% {100*sh:7.1f}%")
    rows.append(dict(kappa=kap, jump=None, model="smooth",
                     total=t, accounting=a, strategic=st, share=sh))

    for jump in JUMPS:
        ts, as_, ss = [], [], []
        for s in range(SEEDS):
            inst = make_instance(n=N, T=T, seed=s, kappa=kap, lam=0.0)
            cl = cliff_from_instance(inst, headroom_frac=0.6, jump=jump)
            t2, a2, st2 = split_cliff(inst, cl)
            ts.append(t2); as_.append(a2); ss.append(st2)
        t2, a2, st2 = np.mean(ts), np.mean(as_), np.mean(ss)
        sh2 = st2 / t2 if abs(t2) > 1e-12 else float("nan")
        print(f"{kap:6.1f} {jump:6.1f} | {'cliff':>7s} {100*t2:7.2f}% "
              f"{100*a2:8.2f}% {100*st2:9.2f}% {100*sh2:7.1f}%")
        rows.append(dict(kappa=kap, jump=jump, model="cliff",
                         total=t2, accounting=a2, strategic=st2, share=sh2))
    print()

sm = [r["share"] for r in rows if r["model"] == "smooth"]
cf = [r["share"] for r in rows if r["model"] == "cliff"]
print(f"strategic share, smooth: {100*np.nanmin(sm):.1f}%-{100*np.nanmax(sm):.1f}%")
print(f"strategic share, cliff : {100*np.nanmin(cf):.1f}%-{100*np.nanmax(cf):.1f}%")

out = os.path.join(os.path.dirname(__file__), "..", "results", "V10.json")
json.dump({"n": N, "T": T, "seeds": SEEDS, "rows": rows,
           "note": "SYNTHETIC; smooth against piecewise response"},
          open(out, "w"), indent=2)
print(f"wrote {os.path.relpath(out)}")
