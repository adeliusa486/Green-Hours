"""V7: SHADE with differentially private sums.

The number of rounds K has to be fixed before the protocol starts, because a
stopping rule that looks at the data would itself reveal something.  The script
runs the noiseless protocol for each n until the broadcast moves by less than 1% of
the mean load per slot, takes that number of rounds as K, and then runs the
protocol for K rounds with noise for several privacy budgets.

Two ways to compose the K releases:
  laplace    basic composition, noise scale proportional to K / epsilon
  gaussian   zero-concentrated composition, proportional to sqrt(K) / epsilon,
             delta = 1e-5

Rows of the output: `rounds` (K for each n), `composition` (noise per coordinate
against K) and `sweep` (cost over the planner's), which is Table S6.

Synthetic instances, T = 32, kappa_0 = 1 (gh.instances).

Run:  python experiments/V7_privacy.py      -> results/V7.json
"""
from common import Result, banner
import numpy as np
from gh.instances import make_instance
from gh.mech import shade, noise_scale, zcdp_rho
from gh.baselines import planner_value

banner("V7", "Differentially private sums")

T, TOL_FRAC, SEEDS = 32, 0.01, 10
NS = [8, 16, 32]
EPS = [0.5, 1.0, 2.0, 4.0, 8.0, None]

res = Result("V7", "Privacy sweep", {"T": T, "tol_frac": TOL_FRAC,
                                     "seeds": SEEDS, "ns": NS,
                                     "eps": [e if e else "inf" for e in EPS]})

# ---- 1. K for each n, from the noiseless problem ---------------------------
print(f"1. Rounds of the noiseless protocol (tolerance {100*TOL_FRAC:g}% of the "
      f"mean load per slot)\n")
print(f"{'n':>4s} {'gamma':>7s} {'K':>6s}")
print("-" * 20)
KS = {}
for n in NS:
    inst = make_instance(n=n, T=T, seed=3, kappa=1.0, lam=0.0)
    Ytot = sum(X.E for X in inst.X)
    theta = TOL_FRAC * Ytot / T
    g = 2.0 / (n + 1)
    _, k = shade(inst, eps=None, dp="none", K=4000, gamma=g, theta=theta,
                 variant="corrected")
    KS[n] = k
    print(f"{n:4d} {g:7.3f} {k:6d}")
    res.row(part="rounds", n=n, gamma=g, K=k)

# ---- 2. Laplace against zCDP -----------------------------------------------
print("\n2. Noise per coordinate (sd), Ebar = 1, eps = 2\n")
print(f"{'K':>6s} {'Laplace sd':>12s} {'Gaussian sd':>13s} {'smaller':>10s}")
print("-" * 46)
for K in (7, 13, 25, 50, KS[32], 200):
    sl, _ = noise_scale("laplace", 1.0, 2.0, K)
    sg, _ = noise_scale("gaussian", 1.0, 2.0, K)
    print(f"{K:6d} {sl:12.3f} {sg:13.3f} {'Laplace' if sl < sg else 'Gaussian':>10s}")
    res.row(part="composition", K=K, laplace_sd=sl, gaussian_sd=sg)

# ---- 3. the sweep -----------------------------------------------------------
print(f"\n3. Cost over the planner's, {SEEDS} draws\n")
hdr = "  ".join(f"eps={e}" if e else "exact" for e in EPS)
print(f"{'n':>4s} {'K':>5s} {'dp':>9s} | {hdr}")
print("-" * 92)
for n in NS:
    inst = make_instance(n=n, T=T, seed=3, kappa=1.0, lam=0.0)
    cstar = planner_value(inst)
    Ytot = sum(X.E for X in inst.X)
    theta = TOL_FRAC * Ytot / T
    g, K = 2.0 / (n + 1), KS[n]
    for dp in ("laplace", "gaussian"):
        row = []
        for e in EPS:
            vals = []
            for s in range(SEEDS if e else 1):
                x, _ = shade(inst, eps=e, dp=(dp if e else "none"), K=K,
                             gamma=g, theta=theta, seed=s, variant="corrected")
                vals.append(inst.social(x) / cstar)
            row.append(float(np.mean(vals)))
            res.row(part="sweep", n=n, dp=dp, eps=(e if e else "inf"),
                    K=K, ratio=float(np.mean(vals)),
                    sd=float(np.std(vals)) if e else 0.0)
        print(f"{n:4d} {K:5d} {dp:>9s} | "
              + "  ".join(f"{v:7.4f}" for v in row))

sweep = [r for r in res.rows if r.get("part") == "sweep"]
lap32 = {r["eps"]: r["ratio"] for r in sweep if r["n"] == 32 and r["dp"] == "laplace"}
gau32 = {r["eps"]: r["ratio"] for r in sweep if r["n"] == 32 and r["dp"] == "gaussian"}
print(f"\nn = 32: without noise {lap32['inf']:.4f}, eps = 2 with Laplace noise "
      f"{lap32[2.0]:.4f}, with Gaussian noise {gau32[2.0]:.4f}")

res.scalar("KAtN32", KS[32])
res.scalar("ExactRatio", lap32["inf"])
res.scalar("LaplaceEps2", lap32[2.0])
res.scalar("GaussianEps2", gau32[2.0])
res.write()
