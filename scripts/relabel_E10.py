"""Apply E10's corrected convergence labels to a stored results/E10.json.

Usage:  python scripts/relabel_E10.py

E10 used to label a run CONVERGED whenever its cost was within 1e-6 of the
planner, including runs that stopped only because they hit the round cap.
The label now requires the stopping rule to have fired, and a capped run that
is already within 1e-6 is CAP_NEAR_OPT (value converged, iterate still moving).

A label depends only on the stored `status`, `rounds` and `ratio`, so this
script reproduces what a re-run of the corrected E10 would print, without the
hours of compute.  It writes results/E10_relabelled.json and prints the counts.

Provenance: written with AI assistance for the IJCAI-27 revision.
"""
import collections
import json
import os

HERE = os.path.dirname(os.path.abspath(__file__))
RES = os.path.join(HERE, "..", "results")
CAP = {"A": 4000, "B": 4000, "C": 6000}     # round caps used in each section


def relabel(rec, cap):
    st = rec.get("status")
    if st == "CONVERGED" and rec.get("rounds", 0) >= cap:
        return "CAP_NEAR_OPT"
    return st


def main():
    d = json.load(open(os.path.join(RES, "E10.json")))
    out = {"source": "results/E10.json", "caps": CAP, "sections": {}}
    for sec, cap in CAP.items():
        recs = d.get(sec, [])
        before = collections.Counter(r.get("status") for r in recs)
        for r in recs:
            r["status_corrected"] = relabel(r, cap)
        after = collections.Counter(r["status_corrected"] for r in recs)
        out["sections"][sec] = dict(n=len(recs), before=dict(before),
                                    after=dict(after), records=recs)
        print(f"section {sec}: {len(recs)} runs")
        print(f"   before: {dict(before)}")
        print(f"   after:  {dict(after)}")
    a = out["sections"]["A"]["records"]
    by_n = collections.defaultdict(collections.Counter)
    for r in a:
        by_n[r["n"]][r["status_corrected"]] += 1
    print("section A by n:")
    for n in sorted(by_n):
        print(f"   n={n:3d}  {dict(by_n[n])}")
    out["A_by_n"] = {str(n): dict(c) for n, c in sorted(by_n.items())}
    json.dump(out, open(os.path.join(RES, "E10_relabelled.json"), "w"),
              indent=2)
    print("wrote results/E10_relabelled.json")


if __name__ == "__main__":
    main()
