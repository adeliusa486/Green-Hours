"""Synthetic instances.

make_instance builds a stylized day.  The average factor dips at midday and peaks
in the evening, and eta_t rises from eta_min at night to eta_max in the dip.  The
shapes are plausible, the numbers are not measured.  Everything computed from
these instances is marked SYNTHETIC in the result files.  The calibrated
instances of the paper come from E1_calibrate and E3_main instead.

`kappa` scales the slopes.  It is kappa_0 of the supplement (Section S6.7): in the
slot with the largest eta_t, b_t times the load of a slot when all flexible energy
falls into the cleanest tenth of the day equals kappa_0 times the mean wedge.
Averaged over those cleanest slots, as the paper defines kappa for the measured
regions, this gives about 0.54 kappa_0.

two_slot builds the instance of Proposition S3.2.
"""

from __future__ import annotations
import numpy as np
from .core import Feasible, Instance


def diurnal_aef(T, trough_depth=0.52, peak_hour=19.5, trough_hour=13.0,
                base=340.0):
    """A day of published average carbon intensity with a midday solar trough
    and an evening ramp.  Shape only; magnitudes in gCO2/kWh."""
    h = np.arange(T) * 24.0 / T
    trough = np.exp(-0.5 * ((h - trough_hour) / 2.6) ** 2)
    evening = np.exp(-0.5 * ((h - peak_hour) / 2.9) ** 2)
    night = 0.35 * np.exp(-0.5 * ((h - 3.0) / 3.5) ** 2)
    a = base * (1.0 - trough_depth * trough + 0.30 * evening + 0.10 * night)
    return a


def eta_profile(T, eta_max=0.62, eta_min=0.14, trough_hour=13.0):
    """Unpriced share eta_t = 1 - AEF/MEF.  Peaks in the solar trough,
    where a low average sits on a thermal margin."""
    h = np.arange(T) * 24.0 / T
    w = np.exp(-0.5 * ((h - trough_hour) / 3.4) ** 2)
    return eta_min + (eta_max - eta_min) * w


def make_instance(n=32, T=96, seed=0, kappa=1.0, eta_max=0.62, eta_min=0.14,
                  flex_scale=1.0, cap_frac=0.35, slack_hours=(2.0, 24.0),
                  lam=0.0, split="lognormal", stair=True, label=""):
    """Build one synthetic (region, day) instance.

    n          operators
    T          slots (96 = 15 minutes)
    kappa      congestion strength, kappa_0 in the supplement (see above)
    flex_scale multiplier on aggregate flexible energy (the 1x..16x sweep)
    cap_frac   per-slot envelope as a fraction of an operator's daily energy
    lam        deferral penalty weight (0 = pure carbon objective)
    split      'equal' | 'lognormal' | 'heavytail' -- operator size distribution
    """
    rng = np.random.default_rng(seed)
    a = diurnal_aef(T)
    eta = eta_profile(T, eta_max=eta_max, eta_min=eta_min)
    m = a / (1.0 - eta)

    # operator sizes
    if split == "equal":
        w = np.ones(n)
    elif split == "lognormal":
        w = rng.lognormal(0.0, 0.6, n)
    elif split == "heavytail":
        w = rng.pareto(1.6, n) + 0.3
    else:
        raise ValueError(split)
    w = w / w.sum()

    # aggregate flexible energy, in MWh over the horizon.  The absolute scale is
    # arbitrary and cancels in every ratio we report; flex_scale is what varies.
    Y_total = 1000.0 * flex_scale
    E = w * Y_total

    # Slopes: fixed at the reference energy of 1000 MWh, not at the scaled one.
    # Otherwise b would shrink with 1/flex_scale and a sweep over the flexible
    # energy would leave b*y unchanged.
    k_concentrate = max(1, int(0.10 * T))
    y_peak = 1000.0 / k_concentrate
    wedge = m - a
    shape = 0.5 + 0.5 * (eta / eta.max())          # steeper where eta is high
    b = kappa * np.mean(wedge) / y_peak * shape

    X, psi, arrival = [], np.zeros((n, T)), np.zeros((n, T))
    for i in range(n):
        u = np.full(T, cap_frac * E[i])
        R = None
        if stair:
            # deadline slack sampled per operator; the staircase requires a
            # fraction of the work done by progressively later slots
            slack = rng.uniform(*slack_hours)
            done_by = np.clip((np.arange(T) * 24.0 / T) / slack, 0, 1)
            R = 0.85 * E[i] * done_by ** 1.7
            R = np.minimum(R, np.cumsum(u) * 0.9)
            R = np.maximum.accumulate(R)
        X.append(Feasible(E=E[i], u=u, R=R))

        # deferral penalty: grows with distance from the operator's arrival peak
        h = np.arange(T) * 24.0 / T
        h0 = rng.uniform(6.0, 18.0)
        psi[i] = np.abs(h - h0) / 24.0
        arr = np.exp(-0.5 * ((h - h0) / 2.0) ** 2)
        arrival[i] = E[i] * arr / arr.sum()

    return Instance(a=a, m=m, b=b, X=X, psi=psi,
                    lam=np.full(n, float(lam)), arrival=arrival,
                    label=label or f"synthetic n={n} kappa={kappa} x{flex_scale}")


def two_slot(n, D, delta, beta, cap=None):
    """The two-slot instance of the thresholds in Proposition S3.2.

    Two slots with a_1 = 0, a_2 = delta (so the gap is delta), common curvature
    beta, aggregate deferrable energy D split equally over n operators, and no
    deferral penalty.  With cap set to D/n every operator must place all of its
    energy in one slot, which is the corner the proposition is about.
    """
    a = np.array([0.0, float(delta)])
    m = a.copy()                      # no accounting wedge: isolate congestion
    b = np.array([float(beta), float(beta)])
    Ei = D / n
    X = [Feasible(E=Ei, u=np.full(2, Ei if cap is None else cap), R=None)
         for _ in range(n)]
    return Instance(a=a, m=m, b=b, X=X, psi=np.zeros((n, 2)),
                    lam=np.zeros(n), label=f"two-slot n={n}")
