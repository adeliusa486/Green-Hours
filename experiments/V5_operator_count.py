"""V5: how the strategic part of the gap grows with the number of operators.

The excess of the Nash equilibrium over the planner has two parts.  The accounting
part disappears when operators are charged the right marginal level without their
effect on others (gh.core.wedge_fixed).  The strategic part is what remains then.  By
Lemma 4.2 the congestion that operator i leaves out is b_t (y_t - x_it), so this part
should grow with n and level off.

Means over four synthetic instances per n, T = 24, kappa_0 = 2 (gh.instances).

Run:  python experiments/V5_operator_count.py      -> results/V5.json
"""
from common import Result, banner
import numpy as np
from gh.core import nash, wedge_fixed
from gh.instances import make_instance
from gh.baselines import planner_value

NS = (2, 4, 8, 16, 32, 64, 128)
SEEDS, KAPPA0 = 4, 2.0


def split(n, seed):
    """(total, accounting, strategic) excess of one instance."""
    inst = make_instance(n=n, T=24, seed=seed, kappa=KAPPA0, lam=0.0)
    cstar = planner_value(inst)
    rn = inst.social(nash(inst, tol=1e-8)[0]) / cstar
    rw = inst.social(wedge_fixed(inst, tol=1e-8)[0]) / cstar
    return rn - 1, rn - rw, rw - 1


def main():
    banner("V5", "Strategic share against the number of operators")
    res = Result("V5", "Strategic share against the number of operators",
                 {"ns": list(NS), "seeds": SEEDS, "kappa_0": KAPPA0, "T": 24})
    print(f"{'n':>5s} {'total':>9s} {'accounting':>11s} {'strategic':>10s} "
          f"{'share':>7s}")
    for n in NS:
        t, a, st = np.mean([split(n, s) for s in range(SEEDS)], axis=0)
        print(f"{n:5d} {100*t:8.2f}% {100*a:10.2f}% {100*st:9.2f}% "
              f"{100*st/t:6.1f}%", flush=True)
        res.row(part="scaling_n", n=n, total=t, accounting=a, strategic=st)
    res.write()


if __name__ == "__main__":
    main()
