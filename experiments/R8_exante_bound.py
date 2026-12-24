"""R8 -- is the price-of-anarchy bound an ex ante number?

Provenance: written with AI assistance for the IJCAI-27 revision.

The bound PoA <= 3/(2(1 - eta)) needs eta = max_t (1 - a_t/m_t) over the slots
the flexible load can occupy.  E1 and E8 report eta on the "target hours" (bins
over-represented in the cleanest decile), which is a choice made after seeing
where load goes.  A reviewer can ask for the bound with the max taken over
EVERY hour of the day, which needs no knowledge of the equilibrium.  This
script reports both, for every one of E8's 20 specifications per region, and
sets the realised ratio from E3 beside them.

Run:  python experiments/R8_exante_bound.py     (seconds; needs R0)
"""
import json
import os

import numpy as np

from rev_common import BAS, NICE, RES, regions, save


def main():
    reg = regions()
    e3 = json.load(open(os.path.join(RES, "E3.json")))
    out = {"provenance": "REPLAY-GRID, derived from results/R0_profiles.json",
           "regions": {}}
    print(f"{'region':>6s} {'spec':>44s} {'eta(all h)':>10s} {'bound':>7s} "
          f"{'eta(target)':>11s} {'bound':>7s}")
    for ba in BAS:
        rows = {}
        for key, r in reg[ba].items():
            if key == "primary_E1":
                continue
            ea = r["eta_max_all_hours"]
            et = r.get("eta_max_target")
            rows[key] = dict(eta_all=ea, bound_all=1.5 / (1.0 - ea),
                             eta_target=et,
                             bound_target=(1.5 / (1.0 - et)
                                           if et is not None else None),
                             argmax_hour=r["argmax_hour"])
            print(f"{NICE[ba]:>6s} {key:>44s} {ea:10.3f} {1.5/(1-ea):7.2f} "
                  f"{(et if et is not None else float('nan')):11.3f} "
                  f"{(1.5/(1-et) if et is not None else float('nan')):7.2f}")
        b_all = np.array([v["bound_all"] for v in rows.values()])
        prim = reg[ba]["primary_E1"]
        realised = None
        try:
            realised = float(e3["table"]["Independent greedy"]["per"]
                             [e3["regions"].index(ba)])
        except (KeyError, TypeError, ValueError, IndexError):
            pass
        out["regions"][ba] = dict(
            specs=rows,
            primary_eta_all=prim["eta_max_all_hours"],
            primary_bound_all=1.5 / (1.0 - prim["eta_max_all_hours"]),
            bound_all_min=float(b_all.min()),
            bound_all_median=float(np.median(b_all)),
            bound_all_max=float(b_all.max()),
            realised_nash_ratio=realised)
        print(f"   {NICE[ba]}: ex ante bound, primary "
              f"{1.5/(1-prim['eta_max_all_hours']):.2f}; over {len(rows)} "
              f"specifications {b_all.min():.2f}-{b_all.max():.2f} "
              f"(median {np.median(b_all):.2f}); realised Nash/planner "
              f"{realised if realised is None else round(realised, 4)}\n")
    save("R8_exante_bound.json", out)


if __name__ == "__main__":
    main()
