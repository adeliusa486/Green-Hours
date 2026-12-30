"""Shared plumbing for the synthetic experiments V2, V5 and V7.

Each results file names the experiment, the hash of its configuration and
whether its inputs were MEASURED or SYNTHETIC.
"""
from __future__ import annotations
import hashlib, json, os, sys, time
import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RESULTS = os.path.join(ROOT, "results")
sys.path.insert(0, os.path.join(ROOT, "src"))
os.makedirs(RESULTS, exist_ok=True)


def cfg_hash(cfg: dict) -> str:
    return hashlib.sha256(json.dumps(cfg, sort_keys=True, default=str)
                          .encode()).hexdigest()[:12]


class Result:
    def __init__(self, eid, title, cfg, provenance="SYNTHETIC"):
        self.eid, self.title, self.cfg = eid, title, cfg
        self.provenance = provenance
        self.rows, self.scalars, self.t0 = [], {}, time.time()

    def scalar(self, key, value):
        self.scalars[key] = value
        return value

    def row(self, **kw):
        self.rows.append(kw)

    def write(self):
        payload = {"eid": self.eid, "title": self.title,
                   "provenance": self.provenance,
                   "config": self.cfg, "cfg_hash": cfg_hash(self.cfg),
                   "scalars": {k: (float(v) if isinstance(v, (int, float, np.floating))
                                   else v) for k, v in self.scalars.items()},
                   "rows": self.rows,
                   "runtime_s": round(time.time() - self.t0, 1)}
        with open(os.path.join(RESULTS, f"{self.eid}.json"), "w") as f:
            json.dump(payload, f, indent=2, default=float)
        print(f"\n-> results/{self.eid}.json")


def banner(eid, title):
    print("=" * 74)
    print(f"{eid}  {title}")
    print("=" * 74)
