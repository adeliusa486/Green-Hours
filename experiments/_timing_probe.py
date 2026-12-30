"""Throwaway: how long does one calibrated instance cost, method by method?
Used only to size the E9 sweep.  Not part of any reported result."""
import os
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.join(HERE, "..", "src"))

import numpy as np
from gh.core import nash
import gh.baselines as B
import E3_main
from E1_calibrate import load, hourly_profile

store = load()
a, m, b, dm = hourly_profile(store, "CISO")
m, b, _, _ = E3_main.conform(a, m, b)

for share in (0.0038, 0.04):
    E3_main.FLEX_SHARE = share
    t0 = time.time()
    inst = E3_main.build(a, m, b, dm, 0)
    t_build = time.time() - t0
    out = {}
    for name, fn in [("planner_value", B.planner_value),
                     ("nash", lambda I: nash(I)[0]),
                     ("mef_static", B.mef_static),
                     ("shade", E3_main.shade),
                     ("carbon_agnostic", B.carbon_agnostic)]:
        t0 = time.time()
        fn(inst)
        out[name] = time.time() - t0
    print(f"share {100*share:5.2f}%  build {t_build:.2f}s  " +
          "  ".join(f"{k} {v:6.2f}s" for k, v in out.items()))
