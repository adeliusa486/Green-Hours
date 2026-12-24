"""Recompute the R5 adversarial records that the old QP solver got wrong.

Usage:  python scripts/rerun_R5_adversarial_cases.py
        (after scripts/rerun_E10_cases.py and scripts/relabel_E10.py)

Same five E10 section C cases as scripts/rerun_E10_cases.py, for the same
reason (see its docstring).  The script reruns them with
R5_convergence.block_adversarial, replaces their records in
results/R5_convergence_adversarial.json, and refreshes the lagged-variant
pairing of every record from the current results/E10_relabelled.json.  The
file as it was is kept once, in
results/logs/R5_convergence_adversarial_before_solver_fix.json.

Provenance: written with AI assistance for the IJCAI-27 revision.
"""
import datetime
import json
import os
import shutil
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
RES = os.path.join(HERE, "..", "results")
sys.path.insert(0, os.path.join(HERE, "..", "src"))
sys.path.insert(0, os.path.join(HERE, "..", "experiments"))

import R5_convergence as R5                                      # noqa: E402

CASES = ["beta scale 1e-09", "beta scale 1e-06",
         "capacity tight (cap 0.05)", "capacity loose (cap 1.0)",
         "beta scale 0.001"]


def main():
    path = os.path.join(RES, "R5_convergence_adversarial.json")
    keep = os.path.join(RES, "logs",
                        "R5_convergence_adversarial_before_solver_fix.json")
    if not os.path.exists(keep):
        shutil.copyfile(path, keep)
    d = json.load(open(path))
    new = R5.block_adversarial(only=CASES)
    for rec in new:
        idx = [i for i, r in enumerate(d["records"])
               if r["case"] == rec["case"] and r["seed"] == rec["seed"]]
        assert len(idx) == 1, (rec["case"], rec["seed"])
        d["records"][idx[0]] = rec
    rel = json.load(open(os.path.join(RES, "E10_relabelled.json")))
    lag = {(r["case"], r["seed"]): r
           for r in rel["sections"]["C"]["records"]}
    for r in d["records"]:
        lg = lag[(r["case"], r["seed"])]
        r["lagged_E10"] = dict(status=lg.get("status_corrected"),
                               rounds=lg.get("rounds"), ratio=lg.get("ratio"))
    d["recomputed"] = dict(
        date=datetime.date.today().isoformat(), cases=CASES,
        reason=("gh.core.solve_sep_qp fixed; lagged pairing refreshed from "
                "results/E10_relabelled.json for every record"),
        script="scripts/rerun_R5_adversarial_cases.py",
        previous="results/logs/R5_convergence_adversarial_before_solver_fix"
                 ".json")
    json.dump(d, open(path, "w"), indent=2)
    print("wrote results/R5_convergence_adversarial.json")


if __name__ == "__main__":
    main()
