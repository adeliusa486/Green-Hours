"""V2: does noise in the operators' signals lower the expected cost?

Theorem S3.1 and Proposition S3.2 on two slots with n = 16 equal operators.
Operator i reads a_t + sigma xi_it with independent standard normal xi_it.

Interior equilibrium.  Best responses are linear in the signal and

    y_1 = E/2 + (sum_i dA_i) / (2 b (n+1)) ,   dA_i = A_i2 - A_i1 ,

so the noise leaves E[y_1] unchanged and adds variance, Var[sum_i dA_i] =
2 n sigma^2.  Hence E[C](sigma) - C(0) = n sigma^2 / (b (n+1)^2) > 0, which is
Theorem S3.1 for two slots with equal slopes.

Equilibrium with all load in slot 1.  Noise can only move load one way, so a
first-order term appears, and it can be negative.  Four settings of the price gap
Delta cover the interior case, the lower edge of the window of Proposition S3.2,
its middle, and a gap above it.

For each setting the script averages the cost over DRAWS common draws and fits
c1 sigma + c2 sigma^2 to the small values of sigma.  Figure S1 plots the rows.

Run:  python experiments/V2_precision.py      -> results/V2.json
"""
from common import Result, banner
import numpy as np
from gh.core import nash_two_slot
from gh.instances import two_slot

banner("V2", "Noise in the signal, two slots")

D, beta, n = 100.0, 1.0, 16
DRAWS = 20000

lo = beta * D * (1 + 1 / n)         # all load in slot 1 from here on
hi = 2 * beta * D * (1 - 1 / n)     # below this, spreading load saves emissions
print(f"n = {n},  E = {D},  beta = {beta}")
print(f"window of Proposition S3.2: [{lo:.2f}, {hi:.2f})\n")

# Each setting has its own noise scale: for the interior case the energy of one
# operator times beta, otherwise the distance to the point of indifference.
Emed = D / n
REGIMES = [
    # label,            Delta,                 s-grid
    ("A interior",      0.0,                   Emed * np.array([0, .05, .1, .15, .2, .3, .4, .6])),
    ("B corner (marginal)", lo,                Emed * np.array([0, .05, .1, .15, .2, .3, .4, .6])),
    ("C corner (mid-window)", 0.5 * (lo + hi), np.array([0, 4, 8, 12, 16, 24, 32, 48.])),
    ("D corner (gap too wide)", 1.45 * hi,     np.array([0, 4, 8, 12, 16, 24, 32, 48.])),
]

res = Result("V2", "Expected cost against the noise in the signal, two slots",
             {"D": D, "beta": beta, "n": n, "draws": DRAWS,
              "regimes": {lab: {"delta": float(d), "s_grid": g.tolist()}
                          for lab, d, g in REGIMES}})

rng = np.random.default_rng(20260831)
XI = rng.standard_normal((DRAWS, n, 2))           # common random numbers

print(f"{'regime':24s} {'Delta':>7s} {'corner':>7s} {'clip%':>6s} | "
      + "  E[C](s) - C(0) across its own s-grid")
print("-" * 118)

fits = {}
for label, delta, S_GRID in REGIMES:
    inst = two_slot(n, D, delta, beta)
    E = np.array([X.E for X in inst.X])
    x0, _ = nash_two_slot(inst)
    at_corner = x0[:, 0].sum() / D > 1 - 1e-9
    curve, clipped = [], 0.0
    for s in S_GRID:
        tot, nclip = 0.0, 0
        reps = DRAWS if s > 0 else 1
        for k in range(reps):
            sig = inst.a[None, :] + s * XI[k]
            x, _ = nash_two_slot(inst, signal=sig)
            tot += inst.social(x)
            nclip += float(np.mean((x[:, 0] <= 1e-12) | (x[:, 0] >= E - 1e-12)))
        curve.append(tot / reps)
        clipped = max(clipped, 100.0 * nclip / reps)
    curve = np.array(curve)
    d = curve - curve[0]
    # fit c1*s + c2*s^2 on the small-s part
    k = 5
    Amat = np.stack([S_GRID[1:k + 1], S_GRID[1:k + 1] ** 2], axis=1)
    c1, c2 = np.linalg.lstsq(Amat, d[1:k + 1], rcond=None)[0]
    fits[label] = (c1, c2, curve, S_GRID)
    print(f"{label:24s} {delta:7.1f} {str(at_corner):>7s} {clipped:5.1f}% | "
          + " ".join(f"{v:+8.3f}" for v in d))
    for s, c in zip(S_GRID, curve):
        res.row(regime=label, delta=delta, at_corner=bool(at_corner),
                sigma=float(s), cost=float(c), delta_cost=float(c - curve[0]))

print("\nFit  E[C](s) - C(0) = c1*s + c2*s^2  on the small-s range")
print(f"{'regime':24s} {'c1':>12s} {'c2':>12s}")
print("-" * 50)
for label, (c1, c2, _, _g) in fits.items():
    print(f"{label:24s} {c1:12.5f} {c2:12.5f}")

# the interior case has a closed form
c1_i, c2_i, curve_i, S_GRID_I = fits["A interior"]
pred = n / (beta * (n + 1) ** 2)
print(f"\nInterior: predicted coefficient n/(b (n+1)^2) = {pred:.6f}, fitted "
      f"{c2_i:.6f}, relative error {abs(c2_i-pred)/pred:.2e}")
for s in S_GRID_I[1:]:
    got = curve_i[list(S_GRID_I).index(s)] - curve_i[0]
    print(f"    s={s:>5.2f}: measured {got:9.4f}   closed form {pred*s*s:9.4f}"
          f"   rel err {abs(got-pred*s*s)/(pred*s*s):.2e}")

for label, (_, _, curve, _g) in fits.items():
    d = curve[1:] - curve[0]
    print(f"{label:24s} cost above C(0) at {int(np.sum(d > 0))} of {len(d)} "
          f"noise levels")

res.scalar("InteriorC1", c1_i)
res.scalar("InteriorC2", c2_i)
res.scalar("InteriorC2Pred", pred)
res.scalar("InteriorC2RelErr", abs(c2_i - pred) / pred)
res.scalar("CornerC1", fits["B corner (marginal)"][0])
res.write()
