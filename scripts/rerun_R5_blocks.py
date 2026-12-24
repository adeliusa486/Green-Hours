"""Recompute R5's random and calibrated blocks with the fixed QP solver, in parallel.

Provenance: written with AI assistance for the IJCAI-27 revision.

Usage:
    python scripts/rerun_R5_blocks.py list               # the 15 jobs
    python scripts/rerun_R5_blocks.py part random N      # one random instance
    python scripts/rerun_R5_blocks.py part calibrated BA N
    python scripts/rerun_R5_blocks.py merge              # parts -> results

Why.  R5's stop rules (cost change below 1e-12, aggregate change below 1e-9,
five rounds in a row) react to rounding-level errors in the best responses.
The stop rounds stored in results/R5_convergence_random.json and
results/R5_convergence_calibrated.json were computed with the QP solver that
had those errors (see notes/CHANGELOG.md, "QP solver").  The values (ratios,
certificates) are not affected at the precision reported; the rounds can be.

What is the same as experiments/R5_convergence.py: the instances, the planner
value (gh.baselines.planner_value), run_all, the caps and the targets.  Each
job runs one instance of block_random or block_calibrated, so the 15 jobs
can run side by side.  `merge` writes the two result files in R5's format, in
R5's order, keeps a copy of the previous files under results/logs/, and
records which stop rounds changed.
"""
import json
import os
import shutil
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
ART = os.path.dirname(HERE)
sys.path.insert(0, os.path.join(ART, "experiments"))
sys.path.insert(0, os.path.join(ART, "src"))

import numpy as np  # noqa: E402

PARTS = os.path.join(ART, "results", "R5_parts")
RES = os.path.join(ART, "results")
RANDOM_N = (2, 4, 8, 16, 32, 64)
CAL_N = (8, 32, 64)
VARIANTS = ("lagged_1.8/n", "jacobi_line", "jacobi_fixed_1/n", "gauss_seidel")


def jobs():
    from rev_common import BAS
    out = [("random", str(n)) for n in RANDOM_N]
    out += [("calibrated", ba, str(n)) for ba in BAS for n in CAL_N]
    return out


def part(args):
    import R5_convergence as R5
    import E9_threshold as E9
    import E10_convergence as E10
    import gh.baselines as B
    from rev_common import NICE, TODAY, regions, prof
    os.makedirs(PARTS, exist_ok=True)
    t0 = time.time()
    if args[0] == "random":
        n = int(args[1])
        inst = E10.rand_instance(np.random.default_rng(100 + n), n=n)
        Cs = B.planner_value(inst)
        rec = R5.run_all(inst, Cs, f"random n={n}")
        name = f"random_{n:03d}.json"
    elif args[0] == "calibrated":
        ba, n = args[1], int(args[2])
        a, m, b, dm = prof(regions(), ba)
        inst = E9.build(a, m, b, dm, TODAY, 0, n=n)
        Cs = B.planner_value(inst)
        rec = dict(region=ba, **R5.run_all(inst, Cs, f"{NICE[ba]} n={n}",
                                           with_lagged=(n <= 32)))
        name = f"calibrated_{ba}_{n:03d}.json"
    else:
        raise SystemExit(f"unknown block {args[0]}")
    rec["job_seconds"] = time.time() - t0
    json.dump(rec, open(os.path.join(PARTS, name), "w"), indent=1,
              default=float)
    print(f"wrote {name} in {rec['job_seconds']:.0f}s", flush=True)


def _rounds(rec):
    return {k: (rec[k]["rounds"], rec[k]["hit_cap"]) for k in VARIANTS
            if k in rec}


def merge():
    import R5_convergence as R5
    from rev_common import BAS, save
    blocks = {
        "random": [f"random_{n:03d}.json" for n in RANDOM_N],
        "calibrated": [f"calibrated_{ba}_{n:03d}.json"
                       for ba in BAS for n in CAL_N],
    }
    os.makedirs(os.path.join(RES, "logs"), exist_ok=True)
    for blk, names in blocks.items():
        missing = [f for f in names
                   if not os.path.exists(os.path.join(PARTS, f))]
        if missing:
            print(f"{blk}: {len(missing)} parts missing, not merged: "
                  f"{missing}")
            continue
        recs = [json.load(open(os.path.join(PARTS, f))) for f in names]
        cur = os.path.join(RES, f"R5_convergence_{blk}.json")
        backup = os.path.join(RES, "logs",
                              f"R5_convergence_{blk}_before_solver_fix.json")
        if not os.path.exists(backup):
            shutil.copyfile(cur, backup)
        prev = {r["label"]: r for r in json.load(open(backup))["records"]}
        changed = []
        for r in recs:
            p = prev.get(r["label"])
            if p is None:
                continue
            a, b = _rounds(p), _rounds(r)
            for k in b:
                if a.get(k) != b[k]:
                    changed.append(dict(label=r["label"], variant=k,
                                        before=a.get(k), after=b[k]))
        secs = sum(r.pop("job_seconds", 0.0) for r in recs)
        save(f"R5_convergence_{blk}.json",
             {"provenance": "SIM (random) / REPLAY-GRID (calibrated, noise)",
              "targets": R5.TARGETS,
              "caps": dict(lagged=R5.K_LAGGED, line=R5.K_LINE,
                           fixed=R5.K_FIXED, gs=R5.K_GS,
                           noise_line=R5.NOISE_K_LINE,
                           noise_fixed=R5.NOISE_K_FIXED,
                           noise_tail=R5.NOISE_TAIL),
              "seconds": secs, "records": recs,
              "recomputed": dict(
                  by="scripts/rerun_R5_blocks.py",
                  reason="stop rounds recomputed with the fixed QP solver",
                  previous_file=os.path.relpath(backup, ART),
                  changed_vs_previous_file=changed)})
        print(f"{blk}: {len(changed)} stop rounds changed")
        for c in changed:
            print(f"  {c['label']:16s} {c['variant']:18s} "
                  f"{c['before']} -> {c['after']}")


def main():
    cmd = sys.argv[1] if len(sys.argv) > 1 else "list"
    if cmd == "list":
        for j in jobs():
            print(" ".join(j))
    elif cmd == "part":
        part(sys.argv[2:])
    elif cmd == "merge":
        merge()
    else:
        raise SystemExit(__doc__)


if __name__ == "__main__":
    main()
