"""Every number that is quoted in the text, recomputed from the stored results.

CLAIMS holds triples (document, numbers, values).  Every number under test stands in
[[...]], as it is printed.  `values` lists one function per number.  The printed number
must equal the recomputed one at the printed precision.  Where the text rounds more
coarsely than its digits show, the function returns (value, tolerance).  An entry without
[[...]] is a statement in words, and its function must be true.  M is the main text, S the
supplement.  The documents themselves are not in this repository.

The tables are not listed here, because scripts/make_tables.py writes them from the
same files.

Run:  python tests/test_claims.py        prints one line per failed number
      python -m pytest tests/test_claims.py
"""
import csv
import functools
import glob
import json
import os
import re
import statistics
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "src"))
from gh import Curves as curves, Fast as fast                  # noqa: E402
from gh.instances import eta_profile, make_instance            # noqa: E402
from gh.Response import isotonic_curve, value                  # noqa: E402

RES = os.path.join(HERE, "..", "results")
DATA = os.path.join(HERE, "..", "data")

R = ("CISO", "ERCO", "PJM")
REF = "0.0038"
PREF = "consumption|netload|ols|full"
WORDS = {w: i for i, w in enumerate(
    "zero one two three four five six seven eight nine ten eleven twelve thirteen "
    "fourteen fifteen sixteen seventeen eighteen nineteen twenty".split())}
WORDS["thirty-two"] = 32


@functools.lru_cache(maxsize=None)
def L(name):
    with open(os.path.join(RES, name + ".json"), encoding="utf-8") as f:
        return json.load(f)


# ------------------------------------------------------------------ shorthands
def e1(b):
    return L("E1")["regions"][b]


def exc(ratio):
    return 100.0 * (ratio - 1.0)


def each(f, *lists):
    """One function per combination, for passages that list regions or shares."""
    out = [()]
    for q in lists:
        out = [p + (x,) for p in out for x in q]
    return [functools.partial(f, *p) for p in out]


def c(x):
    return lambda: x


# --- the experiments N2 to N13
def n5(rule, b, kind="generated", par="0", share=REF, what="cost"):
    """Mean excess over the optimum in percent (Table 1 and its extensions)."""
    return exc(L("N5")["table"][f"{kind}|{par}|{share}|{b}"][what][rule]["mean"])


def fixed_closes(b, **kw):
    return 100 * (1 - n5("static", b, **kw) / n5("nash", b, **kw))


AVERAGE = ("agnostic", "naive", "nash", "threshold", "jitter")
MARGINAL = ("static", "best cap", "groups 2", "groups 4", "groups 8", "groups 32", "shade")
DELAYS = [dict(kind="delay", par=m, share=s) for m in ("0.1", "0.3") for s in (REF, "0.05")]


def cap(b, share):
    return 100 * L("N5")["table"][f"generated|0|{share}|{b}"]["cost"]["best cap"]["fraction"]


def boot(rule, share, b, i=1):
    return 100 * L("N2")["boot"][b][share][rule]["q"][i]


def shade_wins(share, b):
    return 100 * L("N2")["boot"][b][share]["shade_beats_static"]


def hold(b, share, i, key="2024H2 -> 2025H1"):
    """Closure with factors from another period; i = 0 fixed factor, 1 SHADE."""
    return 100 * L("N2")["holdout"][b][key]["closure"][share][i]


def all_r2():
    return [v["r2"] for b in R for v in L("N2")["holdout"][b].values()]


def rounds(kind, key, which, i, share="0.05"):
    return L("N3")[kind][f"{share}|{key}"]["rounds"][which][i]


def accounting_bound(b, share=0.0038):
    """Price-of-anarchy bound over all hours if agents are charged at the slope that average
    accounting implies, (MEF - AEF) / D."""
    sys.path.append(os.path.join(HERE, "..", "experiments"))
    from rev_common import hourly_demand, prof, regions
    a, m, slope, day = prof(regions(), b)
    U = 0.35 * share * day                                  # hourly envelopes add up to 35%
    g = (m - a) / hourly_demand(regions(), b)
    return float(np.max((m + slope * U) / a) * (1 + np.max(g * U / (2 * m))))


SIZES = (8, 32, 128, 512, 2048)


@functools.lru_cache(maxsize=None)
def allowed_rounds(n=32):
    """Rounds that the convergence theorem allows until a gap of 1e-4 of the cost, if all
    agents answer: the games of N3 at a share of 5%, one per grid."""
    sys.path.append(os.path.join(HERE, "..", "experiments"))
    from N3Protocol import game as protocol_game
    out = []
    for b in R:
        g = protocol_game(b, 0.05, 0, n=n)
        best = fast.optimum(g, tol=1e-8)[1]
        start = g.cost(g.start()) - best + 12 * g.b.max() * n * float(np.sum(g.E ** 2))
        out.append(2 * start / (1e-4 * best) - 2)
    return out


def game(b, share=REF):
    return L("N10")["smooth"][f"{b}|{share}"]


def learn(b, run, share=REF):
    return game(b, share)["runs"][run]


def days90(run, b, share=REF):
    return learn(b, run, share)["days90"]["median"]


def gradient_end(key):
    """A final value of the gradient learners under SHADE in all games, in percent."""
    return [100 * v["runs"]["shade|gradient"][key][-1] for v in L("N10")["smooth"].values()]


def real(run, mark, share):
    return 100 * L("N10")["days"][share]["runs"][run]["closed"][mark]["mean"]


def reference(key, share):
    return 100 * L("N10")["days"][share][key]["mean"]


REAL = (REF, "0.0076", "0.019")


def n11(b, share=REF):
    return L("N11")["results"][f"{b}|{share}"]


def half(key, b, share=REF):
    return n11(b, share)["mixes"]["random|0.5"][key]


def lag(b, share):
    """Closed share of the gap minus the adopters' share of the load, in points."""
    return [100 * (v["closed"] - v["energy"]) for v in n11(b, share)["mixes"].values()]


PARTS = ("1.0", "0.75", "0.5", "0.25", "0.0")


def kinds(b, share, part, key="static_closed"):
    return 100 * L("N12")["results"][f"{b}|{share}|{part}"][key]


RTS = (REF, "0.01", "0.02", "0.05")


def rts(rule, share, when="ahead", i=0):
    """Closed share of the gap on RTS-GMLC, or its interval (i = 1, 2)."""
    return 100 * L("N8")["day"][share][when + "_closed"][rule][i]


def rts_best(share, when="ahead"):
    """Closed share of the best of the five fixed factors."""
    q = L("N8")["day"][share]
    k = min((k for k in q[when] if k.startswith("static")), key=lambda k: q[when][k])
    return 100 * q[when + "_closed"][k][0]


def rts_excess(share, when):
    """Emissions of the equilibrium over those of the optimal plan on RTS-GMLC."""
    q = L("N8")["day"][share][when]
    return exc(q["nash"] / q["planner"])


def rts_wins(share, when):
    return 100 * L("N8")["day"][share][when + "_days_shade_beats_best_static"]


@functools.lru_cache(maxsize=None)
def plant(name):
    z = np.load(os.path.join(RES, name + ".npz"))
    return {k: z[k].astype(float) for k in z.files}


def ahead(k):
    return plant("N8DispatchTable")[k]


def realtime(k):
    return plant("N8DispatchRealtime")[k]


def rows(name):
    with open(os.path.join(DATA, "RtsGmlc", name), encoding="utf-8-sig") as f:
        return list(csv.DictReader(f))


def rms(x):
    return float(np.sqrt(np.mean(x ** 2)))


def highest_level_without_shedding(z):
    ok = [g for g, s in zip(z["grid"], np.moveaxis(z["shed"], 2, 0)) if s.max() < 1e-3]
    return max(ok)


HALVES = ("Jan-Jun", "Jul-Dec")


def season(h, key):
    return L("N8Season")[h][key]


def season_excess(h, share=REF):
    v = L("N8Season")[h]["shares"][share]
    return exc(v["nash"] / v["planner"])


def season_kg(h, share, rule):
    return L("N8Season")[h]["shares"][share][rule]


def v20(b, key):
    return L("V20")["calibrated"][b][key]


ALTERNATIVES = ("production|netload|ols|full", "consumption_gas|netload|ols|full",
                "consumption|decomposed|ols|full", "consumption|netload|binlocal|full",
                "consumption|netload|ols|summer")


def slope4(b, share, key):
    """Closure of SHADE on wrong slopes, or of the exact fixed factor (N4)."""
    v = L("N4")["wrong"][f"{b}|{share}"]
    return 100 * (v["static_closed"] if key == "fixed" else v[key]["closed"])


def worst_other(b, share):
    return min(slope4(b, share, k) for k in ALTERNATIVES)


def floor4(b, f, share=REF):
    return 100 * L("N4")["floor"][f"{f}|{share}"][b]["static_closed"]


def drop4(b, key="deployment"):
    v = L("N4")["drop"][b][key]
    return 100 * (statistics.median(v) if isinstance(v, list) else v)


def signed4(b, share, key):
    return 100 * L("N4")["signed"][f"{b}|{share}"][key]


def week(rule, share=REF, year="all"):
    """Closed share of the gap on curves from past curtailment (N7)."""
    return 100 * L("N7")["summary"][f"{share}|{year}"][rule]["closed"]


SHARES7 = (REF, "0.019", "0.05")


def surplus(year):
    """Curtailed energy per flexible MWh in the weeks of a year."""
    return statistics.mean(r["surplus"] / r["energy"] for r in L("N7")["rows"]
                           if r["year"] == year and r["share"] == 0.0038)


def report(b, key, share=REF):
    return L("N6")["calibrated"][f"{b}|{share}"][key]


def lies(key, stat):
    return [100 * v[key][stat] for v in L("N6")["attack"].values()]


def tamper(b, eps, key, share=REF):
    return 100 * L("N13")["results"][f"{b}|{share}|{eps}"][key]


SMOOTHINGS = ("cubic", "quadratic", "quartic", "raw")


def epa(rule, b, share=REF, kind="cubic"):
    """Closed share of the gap when EPA's plant records are the truth (N14)."""
    return 100 * L("N14")["table"][f"{kind}|{share}|{b}"]["closed"][rule]


def epa_excess(rule, b, share=REF, kind="cubic"):
    return exc(L("N14")["table"][f"{kind}|{share}|{b}"]["cost"][rule])


def epa_own(b, share=REF):
    """The reverse of N14: our regression on the same months is the truth."""
    return L("N14")["own"][f"{share}|{b}"]


def epa_level(b, *keys):
    v = L("N14")["level"][b]
    for k in keys:
        v = v[k]
    return v


def epa_load(what, share, rules=None):
    """Largest value of `added` or `beyond` in N14, in percent."""
    return 100 * max(v for k in SMOOTHINGS for b in R for r, v in
                     L("N14")["table"][f"{k}|{share}|{b}"][what].items()
                     if rules is None or (r in rules and k == "cubic"))


def epa_everywhere(better, worse, shares, kinds=SMOOTHINGS):
    return all(epa_excess(better, b, s, k) < epa_excess(worse, b, s, k)
               for b in R for s in shares for k in kinds)


def day_excess(truth, b, rule="nash", share=REF):
    """Excess over single days when `truth` holds (N15)."""
    return exc(L("N15")["table"][f"{truth}|{share}|{b}"]["cost"][rule])


def day_closed(truth, b, rule, share=REF):
    return 100 * L("N15")["table"][f"{truth}|{share}|{b}"]["closed"][rule]


def day_range(truth, b):
    """How much the marginal factor varies within a day (g/kWh), mean over the days."""
    return L("N15")["table"][f"{truth}|{REF}|{b}"]["mean"]["span_mef"]


def day_interval(b, i, truth="ours 24"):
    return 100 * L("N15")["table"][f"{truth}|{REF}|{b}"]["interval"][i]


def rts_marginal():
    """True marginal factor of the first 100 MW on RTS-GMLC in kg/MWh, by day and hour."""
    E = ahead("E")
    return 10 * (E[:, :, list(ahead("grid")).index(100)] - E[:, :, 0])


def excess_interval(b, i, key="nash"):
    """95% interval of the excess when every resampled draw is taken as the truth (N2)."""
    return 100 * L("N2")["boot"][b][REF]["truth"][key][i]


@functools.lru_cache(maxsize=None)
def slope_noise(year="2023"):
    """Correlation of successive slopes between EPA's points, quadratic trend removed."""
    with open(os.path.join(DATA, "AvertCurves.json"), encoding="utf-8") as f:
        curves = json.load(f)
    out = []
    for b in R:
        for s in ("co2_summer", "co2_winter"):
            q = curves[b][year]
            d = np.diff(q[s]) / np.diff(q["load"])
            i = np.arange(d.size)
            d = d - np.polyval(np.polyfit(i, d, 2), i)
            out.append(np.corrcoef(d[:-1], d[1:])[0, 1])
    return out


def moving(share, mobile, rule="fixed"):
    """Share of the gap closed when load can also change the grid (N17), in percent."""
    return 100 * L("N17")["main"][f"{share}|{mobile}"]["closed"][rule]


def moving_specs(share=REF):
    """What the fixed factor closes under each of E9's specifications, in percent."""
    return [100 * v["closed"]["fixed"] for k, v in L("N17")["specs"].items()
            if k.endswith("|" + share)]


def old_bound_error():
    """Percent by which a lower bound of the old solver lies above the plan of SHADE."""
    d = np.load(os.path.join(HERE, "PlannerRegression.npz"))
    g = fast.Game(**{k: d[k] for k in ("a", "m", "b", "E", "U", "R", "pen")}, arrival=None)
    top = np.minimum(g.U.sum(0), g.E.sum())
    x = curves.shade(isotonic_curve(d["grid"], d["W"], top), g, tol=1e-5)[0]
    return 100 * (d["old"][1] * g.E.sum() / value(d["grid"], d["W"], x.sum(0)) - 1)


# --- the older experiments
def e3(rule, b=None):
    t = L("E3")["table"][rule]
    return t["mean"] if b is None else t["per"][R.index(b)]


def gap(rule):
    return lambda: 100 * L("E3")["table"][rule]["gap"]


FULL = ["production|netload|ols|full", "consumption_fixed|netload|ols|full",
        "consumption_gas|netload|ols|full", "consumption|demand|ols|full",
        "consumption|decomposed|ols|full", "consumption|netload_lag|ols|full",
        "consumption|netload_interchange|ols|full", "consumption|netload|ols_int|full",
        "consumption|netload|huber|full", "consumption|netload|theilsen|full",
        "consumption|netload|binlocal|full"]


def r3(b, key=f"{PREF}@{REF}"):
    return L(f"R3_table1_specs_{b}")["results"][key]["summary"]


def r3_ref(b):
    return {k: v["summary"] for k, v in L(f"R3_table1_specs_{b}")["results"].items()
            if k.endswith("@" + REF)}


def distinct(b):
    """Specifications that differ in the equilibrium's ratio (ERCOT has no imports)."""
    seen = {}
    for k, s in r3_ref(b).items():
        seen.setdefault(round(s["nash"]["mean"], 9), s)
    return list(seen.values())


def agnostic_wins(b):
    """Specifications in which running on arrival beats the equilibrium on every seed."""
    t = [s["tests"]["agnostic_minus_nash"] for s in distinct(b)]
    return sum(x["neg"] == x["n"] == 6 for x in t)


def saving(b, kind, share=REF):
    return r3(b, f"{PREF}@{share}")["naive_vs_agnostic_saving_t_per_day"][kind][0]


def r2(b, n, key):
    return L(f"R2_small_n_{b}")["results"][str(n)]["summary"][key][0]


def r6(b, share, key):
    return exc(L(f"R6_identity_attribution_{b}")["results"]["shares"][share]["summary"][key][0])


def r7(b, lam):
    return L(f"R7_deferral_penalty_{b}")["results"][lam]["summary"]


def r11(key):
    return L("R11_measured_cliff")["results"][key]


def cliff(key, rule):
    if rule == "oracle":
        return 100.0 * r11(key)["oracle_static"]["summary"]["closes"][0]
    return 100.0 * r11(key)["summary"]["closes"][rule][0]


def r14(key, rule):
    return 100.0 * L("R14_cliff_2025")["results"][key]["summary"]["closes"][rule][0]


def r12(b, *path):
    x = L("R12_spread_bound")["results"][b]
    for k in path:
        x = x[k]
    return x


def dense(b, kind="static05"):
    return L("E9")["dense"][b]["thresholds"][kind]


def cells(b, spec, kind):
    return [100 * v for v in L("E9")["propagation"][f"{b}|{spec}"]["thresholds_by_seed"][kind] if v]


def all_cells(kind):
    out = []
    for v in L("E9")["propagation"].values():
        out += [100 * x for x in v["thresholds_by_seed"][kind] if x]
    return out


def sens(label):
    return 100 * L("E9")["sensitivity"][label]["thresholds"]["static05"]["median"]


def trace(b):
    return L("E11")["D_threshold"][b]


def v17(b, q):
    return 100 * L("V17")["headline"][b][f"{q}_rel_range"]


def v18(b, q, y="y2025"):
    return L("V18")[y][b]["full"][q]


def v22(b):
    return L("V22")["regions"][b]


def v23():
    return L("V23")


def spec12(b, q):
    """Range of q over the twelve full-window specifications, relative to the median."""
    v = [L("E8")["cells"][f"{b}|{k}"][q] for k in [PREF] + FULL]
    return 100 * (max(v) - min(v)) / statistics.median(v)


def r13():
    rows = []
    for f in sorted(glob.glob(os.path.join(RES, "R13_parts", "*.json"))):
        with open(f, encoding="utf-8") as fh:
            for v in json.load(fh)["results"].values():
                rows.append(v["rows"])
    return rows


def r13b(key, i=None):
    s = L("R13b_exact_static")["shares"]
    return [x[key][0] if isinstance(x[key], list) else x[key] for x in s]


def cambium(b, sig, rule="static"):
    return 100 * L("R16_cambium")["regions"][b]["results"]["game"][sig][f"{rule}_closed"]["mean"]


def cambium_cmp(b, key):
    return L("R16_cambium")["regions"][b]["results"]["comparison"]["srmer_dst"][key]


def v15(rule, b=None):
    return (L("V15")["tests"] if b is None else L("V15")["by_region"][b])[rule]


def v5(n):
    r = next(r for r in L("V5")["rows"] if r.get("part") == "scaling_n" and r["n"] == n)
    return 100 * r["strategic"] / r["total"]


def kappa_synthetic(k0, T=24):
    """kappa as the paper defines it, for the generator's setting kappa0: the
    mean of beta_t ybar / (MEF_t - AEF_t) over the cleanest tenth of the slots,
    with all flexible energy in those slots."""
    inst = make_instance(n=4, T=T, seed=0, kappa=k0, lam=0.0)
    k = max(1, int(0.10 * T))
    t = np.argsort(inst.a)[:k]
    ybar = sum(X.E for X in inst.X) / k
    return float(np.mean(inst.b[t] * ybar / (inst.m[t] - inst.a[t])))


def curtailed(kind):
    c = L("R11_measured_cliff")["calibration"][f"share_hours_{kind}_curtailed"][8:16]
    return [100 * x for x in c]


AG, NV, NE, JI = ("Carbon-agnostic", "Naive forecast-taking", "Independent greedy",
                  "Randomized jitter")
SH = "SHADE (ours)"

CLAIMS = [
    # ================================================================ the paper
    # ---- abstract and introduction
    ("M", "[[0.38]] [[1.4]] [[7.0]]",
     [c(100 * float(REF)), lambda: min(n5("nash", b) for b in R),
      lambda: max(n5("nash", b) for b in R)]),
    ("M", "",
     [lambda: min(fixed_closes(b) for b in R) > 99]),
    ("M", "[[0.2]] [[1.4]]",
     [lambda f=f: f(epa_excess("nash", b, kind=k) for b in R for k in SMOOTHINGS)
      for f in (min, max)]),
    ("M", "",
     [lambda: all(epa_excess("nash", b) < exc(epa_own(b)["cost"]["nash"]) for b in R)]),
    ("M", "[[5]] [[25]] [[93]] [[57]]",
     [c(5), lambda: rts_excess("0.05", "real"), lambda: rts("shade", "0.05", "real"),
      lambda: rts_best("0.05", "real")]),
    ("M", "[[6]] [[25]]",
     [lambda f=f: f(rts_excess(s, "real") for s in RTS) for f in (min, max)]),
    ("M", "[[2.6]]",
     [lambda: v23()["regions"]["CISO"]["aef_spread"]]),
    ("M", "[[1.29]] [[11]] [[3.0]]",
     [lambda: v23()["regions"]["CISO"]["mef_spread"],
      lambda: max(range(24), key=lambda h: e1("CISO")["mef_h"][h] / e1("CISO")["aef_h"][h]),
      lambda: max(m / a for m, a in zip(e1("CISO")["mef_h"], e1("CISO")["aef_h"]))]),
    ("M", "[[1.7]] [[2.3]] [[4.3]] [[9.9]]",
     [lambda b=b, k=k, s=s: s * 100 * n11(b)["alone"][k] for b in ("CISO", "ERCO")
      for k, s in (("true_change", -1), ("book_change", 1))]),
    ("M", "[[3.0]] [[11]]",
     [lambda: max(m / a for m, a in zip(e1("CISO")["mef_h"], e1("CISO")["aef_h"])), c(11)]),
    # ---- the game and the bounds
    ("M", "[[0.41]]",
     [lambda: (max(abs(r6(b, s, "nash_identity") - r6(b, s, "nash_paper"))
                   for b in R for s in (REF, "0.0190")) + 0.005, 0.005)]),
    ("M", "[[3]]",
     [lambda: (max(100 * (accounting_bound(b) / max(m / a for m, a in zip(e1(b)["mef_h"], e1(b)["aef_h"])) - 1)
                   for b in R) + 0.5, 0.5)]),
    ("M", "[[two]] [[five]]",
     [lambda f=f: f(r12(b, "nash", "classical", "mean") / r12(b, "nash", "bound_exante", "mean")
                    for b in R) for f in (min, max)]),
    # ---- the mechanism
    ("M", "",
     [lambda: max(v["ms"]["max"] for v in L("N3")["scale"].values()) < 1.1]),
    ("M", "[[5]] [[12]] [[32]] [[26]] [[2,048]] [[145]]",
     [c(5), lambda: rounds("scale", 32, "median", 1), c(32),
      lambda: rounds("scale", 2048, "median", 1), c(SIZES[-1]),
      lambda: max(rounds("scale", n, "max", 1) for n in SIZES)]),
    # ---- learning
    ("M", "[[32]] [[20]]",
     [lambda: L("N10")["config"]["n"], lambda: L("N10")["config"]["seeds"]]),
    ("M", "", [lambda: L("N10")["config"]["days"] == 730]),
    ("M", "[[6]]",
     [lambda: (100 * max(learn(b, "average|gradient")["closed"][-1] for b in R), 0.7)]),
    ("M", "",
     [lambda: max(learn(b, "average|gradient")["closed"][-1] for b in R) <= 0.06
      and all(learn(b, "average|gradient")["excess"][-1] > game(b)["even"]["mean"]
              for b in ("ERCO", "PJM"))]),
    ("M", "[[14]] [[3]] [[3]] [[54]] [[7]] [[3]]",
     each(days90, ("shade|gradient", "shade|gradient|switch"), R)),
    ("M", "",
     [lambda: all(learn(b, f"average|{k}", s)["closed"][-1] < 0.15
                  and learn(b, f"shade|{k}", s)["closed"][-1] > 0.95
                  for b in R for s in (REF, "0.02", "0.05") for k in ("leader", "perturbed"))]),
    # ---- the case study: data
    ("M", "[[4,393]]", [lambda: min(e1(b)["n_hours"] for b in R)]),
    ("M", "[[3.04]] [[1.97]] [[1.75]]",
     [lambda b=b: max(m / a for m, a in zip(e1(b)["mef_h"], e1(b)["aef_h"])) for b in R]),
    ("M", "[[twelve]] [[13]] [[46]]",
     [lambda: len(L("V17")["by_region"]["CISO"]["spec"]["cells"]),
      lambda: min(v17(b, "eta") for b in R), lambda: max(v17(b, "eta") for b in R)]),
    ("M", "[[14]] [[three]]",
     [lambda: e1("CISO")["n_beta_negative"], lambda: e1("ERCO")["n_beta_negative"]]),
    ("M", "[[32]]", [lambda: L("E3")["n"]]),
    ("M", "[[0.38]] [[9]]",
     [lambda: 100 * L("E3")["flex_share"], lambda: 100 * 100 * L("E3")["flex_share"] / 4.4]),
    ("M", "[[20]] [[72]] [[eight]]",
     [lambda: L("N5")["config"]["seeds"], lambda: L("N5")["config"]["trace_games"],
      lambda: len(L("N5")["config"]["caps"])]),
    # ---- a better number is often enough
    ("M", "[[1.4]] [[4.2]] [[7.0]]",
     each(n5, ["nash"], R)),
    ("M", "",
     [lambda: sum(n5("nash", b) - n5("agnostic", b) for b in R) > 0]),
    ("M", "[[0.7]] [[3.4]] [[2.6]] [[6.2]] [[4.1]] [[10.3]]",
     each(excess_interval, R, (0, 2))),
    ("M", "",
     [lambda: all([n5("nash", b, kind=k) < n5("agnostic", b, kind=k) for b in R]
                  == [True, False, False] for k in ("generated", "trace"))]),
    ("M", "",
     [lambda: epa_everywhere("nash", "agnostic", [REF])
      and day_excess("ours 24", "PJM") < day_excess("ours 24", "PJM", "agnostic")]),
    ("M", "[[2.2]] [[4.4]] [[6.4]]",
     [lambda b=b: day_excess("ours 24", b) for b in R]),
    ("M", "[[52]] [[81]]",
     [lambda f=f: f(day_closed("ours 24", b, "fixed mean") for b in R) for f in (min, max)]),
    ("M", "[[0.01]]",
     [lambda: max(n5("static", b) for b in R)]),
    # ---- uncertain numbers
    ("M", "[[200]]", [lambda: L("N2")["config"]["draws"]]),
    ("M", "",
     [lambda: max(abs(boot("shade", REF, b) - boot("static", REF, b)) for b in R) < 3]),
    ("M", "[[19]] [[5]] [[85]] [[89]]",
     each(boot, ("static", "shade"), ["0.05"], ("CISO", "PJM"))),
    ("M", "[[64]] [[48]] [[47]] [[42]]",
     [lambda: hold("ERCO", REF, 0), lambda: hold("PJM", REF, 0), lambda: -hold("CISO", REF, 0),
      lambda: -hold("CISO", REF, 1)]),
    # ---- growing load
    ("M", "[[1.16]] [[1.87]] [[3.68]]",
     [lambda b=b: 100 * dense(b)["median"] for b in ("CISO", "PJM", "ERCO")]),
    ("M", "[[six]] [[0.33]] [[4.13]]",
     [lambda: sum(k.startswith("CISO") for k in L("E9")["propagation"]),
      lambda: min(all_cells("static05")), lambda: max(all_cells("static05"))]),
    ("M", "",
     [lambda: [n5("static", b, share="0.1") > n5("nash", b, share="0.1") for b in R]
      == [True, False, True]]),
    ("M", "[[83]]",
     [lambda: (100 * (1 - max(m["strategic_share"] for b in R
                              for m in L("E9")["dense"][b]["mean_curve"])) - 0.5, 0.5)]),
    ("M", "[[Eight]] [[0.21]]",
     [c(8), lambda: max(n5("groups 8", b, share="0.05") for b in R)]),
    # ---- curtailment
    ("M", "[[183]] [[1.4]] [[3.5]] [[99.3]] [[84.7]]",
     [lambda: L("R11_measured_cliff")["days"],
      lambda: exc(r11("system@0.0038")["summary"]["smooth_reference"]["nash"][0]),
      lambda: exc(r11("system@0.0038")["summary"]["nash"]["ratio"][0]),
      lambda: 100 * r11("system@0.0038")["summary"]["smooth_reference"]["static_E1_closes"][0],
      lambda: cliff("system@0.0038", "static_E1")]),
    ("M", "[[39.2]]",
     [lambda: cliff("system@0.0038", "static_cliff")]),
    ("M", "[[94.9]] [[96.2]]",
     [lambda: min(r13b("best_closes")), lambda: max(r13b("best_closes"))]),
    ("M", "[[92.1]] [[1.9]] [[80.7]] [[87.9]]",
     [lambda: cliff("system@0.0038", "smooth_planner"), c(1.9), lambda: cliff("system@0.0190", "smooth_planner"),
      lambda: cliff("system@0.0190", "static_E1")]),
    ("M", "[[183]] [[78]] [[80]] [[94]] [[97]] [[732]] [[98]] [[99]]",
     [c(183)] + [lambda k=k, f=f: f(real(f"{k}|exact|0.0", "183", s) for s in REAL)
                 for k in ("gradient", "leader") for f in (min, max)]
     + [c(732)] + [lambda k=k, f=f: f(real(f"{k}|exact|0.0", "732", s) for s in REAL)
                   for k in ("leader",) for f in (min, max)]),
    ("M", "",
     [lambda: all(real("leader|exact|0.0", "732", s) > reference("best_fixed", s) for s in REAL)]),
    ("M", "[[54]] [[30]]",
     [lambda: max(real(f"{k}|exact|0.0", "30", s) for s in REAL
                  for k in ("gradient", "leader", "perturbed")), c(30)]),
    ("M", "",
     [lambda: all(real("gradient|constant|0.2", "732", s) < 0 for s in REAL)]),
    # ---- the test system
    ("M", "[[63]] [[65]] [[6]] [[10]] [[16]] [[25]]",
     [lambda f=f: f(rts_excess(s, "ahead") for s in RTS) for f in (min, max)]
     + [lambda s=s: rts_excess(s, "real") for s in RTS]),
    ("M", "[[3.8]] [[3.9]]",
     [lambda h=h: season_excess(h) for h in HALVES]),
    ("M", "[[921]] [[58]] [[167]]",
     [lambda: np.ptp(rts_marginal(), 1).mean()]
     + [lambda f=f: f(day_range(k, b) for k in ("epa cubic", "ours 23", "ours 24") for b in R)
        for f in (min, max)]),
    ("M", "[[96]] [[92]] [[91]] [[90]] [[83]] [[70]] [[71]] [[53]]",
     each(rts, ["shade"], RTS) + each(rts_best, RTS)),
    ("M", "[[58]] [[77]] [[90]] [[93]] [[84]] [[57]]",
     each(rts, ["shade"], RTS, ["real"]) + each(rts_best, RTS[2:], ["real"])),
    ("M", "",
     [lambda: min(rts_best(s, "real") for s in RTS[:2]) > 100]),
    ("M", "[[35]] [[13]]",
     [lambda h=h: 100 * season(h, "rms_error") for h in HALVES]),
    ("M", "",
     [lambda: all(season_kg(h, REF, "static estimated") > season_kg(h, REF, "nash") for h in HALVES)]),
    # ---- partial adoption
    ("M", "",
     [lambda: max(abs(x) for b in R for x in lag(b, REF)) < 10]),
    ("M", "[[47]] [[58]]",
     [lambda f=f: 100 * f(half("closed", b) for b in R) for f in (min, max)]),
    ("M", "",
     [lambda: n11("PJM", "0.05")["mixes"]["random|0.125"]["closed"] < 0.05]),
    ("M", "",
     [lambda: all(half("book_in", b) > half("book_out", b) and half("true_in", b) < half("true_out", b)
                  for b in R)]),
    ("M", "[[1]] [[2]]",
     [lambda: (100 * max(q["sd"] for k in ("generated|0|" + REF, "delay|0.1|" + REF, "generated|0|0.05")
                         for b in R for q in L("N5")["table"][f"{k}|{b}"]["cost"].values()), 0.1),
      lambda: (100 * max(q["sd"] for b in R
                         for q in L("N5")["table"][f"trace|0|{REF}|{b}"]["cost"].values()), 0.2)]),
    # ---- false plans, mixes, tampering, slopes (N6, N12, N13, N4)
    ("M", "[[0.37]] [[0.38]]",
     [lambda: 100 * max(report(b, "lie_bound_max") for b in R), c(100 * float(REF))]),
    ("M", "",
     [lambda: min(kinds(b, REF, p) for b in R for p in PARTS) > 99
      and min(day_closed("ours 24", b, "fixed") for b in R) > 98.5]),
    # ---- EPA's plant records (N14)
    ("M", "[[0.25]] [[0.88]] [[0.34]] [[0.80]] [[4.10]] [[1.78]]",
     each(epa_excess, ["nash"], R) + [lambda b=b: exc(epa_own(b)["cost"]["nash"]) for b in R]),
    ("M", "[[1.4]] [[23]] [[28]]",
     [lambda: max(epa_excess("nash", b, kind="raw") for b in R)]
     + [lambda f=f: f(day_excess("epa raw", b) for b in R) for f in (min, max)]),
    ("M", "",
     [lambda: epa_everywhere("nash", "agnostic", [REF])]),
    ("M", "",
     [lambda: max(epa("fixed", b, "0.01") for b in R) < 95
      and min(dense(b)["median"] for b in R) > 0.01]),
    ("M", "[[1]] [[53]] [[61]] [[67]] [[99]]",
     [c(1), lambda: epa("fixed", "CISO", "0.01"), lambda: epa("fixed", "ERCO", "0.01")]
     + [lambda f=f: f(epa("shade 2022", b, "0.01") for b in R) for f in (min, max)]),
    ("M", "", [lambda: epa("fixed", "PJM", "0.01") < 0]),
    ("M", "",
     [lambda: max(epa_level(b, "corr", "ours") for b in R) < 0.7]),
    ("M", "",
     [lambda: epa_everywhere("nash", "fixed ours", RTS, ["cubic"])]),
    ("M", "",
     [lambda: max(epa_level(b, "corr", "ours") for b in R) < 0.7]),
    ("M", "[[26]] [[77]] [[94]] [[59]] [[81]] [[97]]",
     [functools.partial(tamper, b, "0.01", k) for k in ("fixed", "shade") for b in R]),
    ("M", "",
     [lambda: max(tamper("CISO", "0.02", k) for k in ("fixed", "shade")) < 0]),
    ("M", "[[0.30]]",
     [lambda: drop4("CISO")]),
    ("M", "[[86]] [[5]] [[28]] [[92]] [[five]] [[74]] [[84]] [[60]]",
     [lambda: min(slope4(b, "0.05", k) for b in R for k in ("0.5", "2.0")), c(5),
      lambda: min(slope4(b, "0.05", "fixed") for b in R),
      lambda: max(slope4(b, "0.05", "fixed") for b in R), c(len(ALTERNATIVES)),
      lambda: worst_other("CISO", "0.05"), lambda: worst_other("PJM", "0.05"),
      lambda: worst_other("ERCO", "0.05")]),
    ("M", "",
     [lambda: slope4("ERCO", "0.05", "fixed") > worst_other("ERCO", "0.05")
      and all(slope4(b, "0.05", "fixed") < worst_other(b, "0.05") for b in ("CISO", "PJM"))]),
    # ---- load that can also change the grid (N17)
    ("M", "[[92]] [[0.38]] [[64]] [[1]]",
     [lambda: moving(REF, 1.0), c(0.38), lambda: moving("0.01", 1.0), c(1)]),
    # ---- a curve from past curtailment (N7)
    ("M", "[[39]] [[28]] [[66]] [[54]] [[79]] [[53]] [[1.9]] [[44]] [[40]]",
     [lambda: len(L("N7")["config"]["weeks"]), lambda: L("N7")["config"]["past"][2],
      lambda: week("shade_past_28"), lambda: week("static"), lambda: week("shade_past_28", "0.019"),
      lambda: week("static", "0.019"), lambda: 100 * L("N7")["config"]["shares"][1],
      lambda: week("shade_past_28", REF, "2025"), lambda: week("shade_past_28", "0.019", "2025")]),
    ("M", "", [lambda: surplus("2025") > 10 * surplus("2024")]),
    ("M", "",
     [lambda: max(week("static_past", s, y) for s in SHARES7 for y in ("2024", "2025")) < 0]),
    # ---- the slope a half-year later
    ("M", "",
     [lambda: v18("CISO", "beta_target") > 2 * v18("CISO", "beta_target", "y2024")
      and 0.19 < v18("PJM", "beta_target") / v18("PJM", "beta_target", "y2024") < 0.22
      and v18("ERCO", "beta_target") < 0]),
    # ============================================================ the supplement
    # ---- S1 proofs and bounds
    ("S", "[[400]] [[360]] [[95]] [[99.99]]",
     [lambda: L("V20")["random"]["n"], lambda: L("V20")["adversarial"]["n"],
      lambda: 100 * L("V20")["random"]["frac_max"], lambda: 100 * L("V20")["adversarial"]["frac_max"]]),
    ("S", "",
     [lambda: L("V20")["random"]["violations"] == L("V20")["adversarial"]["violations"] == 0]),
    ("S", "[[1.014]] [[1.042]] [[1.070]] [[3.04]] [[1.97]] [[1.72]]",
     [functools.partial(v20, b, k) for k in ("poa", "bound") for b in R]),
    ("S", "[[204]]",
     [lambda: len(L("V13")["rows"]) + 150 if L("V13")["violations"] == 0 else -1]),
    ("S", "",
     [lambda: all(1.5 < r12(b, "nash", "classical", "mean")
                  / r12(b, "nash", "bound_exante", "mean") < 5.5 for b in R)]),
    ("S", "[[1.2]] [[2.4]]",
     [lambda f=f: f(r12(b, "nash", "lemma_rhs", "mean") / r12(b, "nash", "excess", "mean")
                    for b in R) for f in (min, max)]),
    ("S", "[[0.38]] [[20]] [[30]]",
     [lambda: 100 * L("R12_spread_bound")["share"], lambda: L("R12_spread_bound")["seeds_nash"],
      lambda: L("R12_spread_bound")["seeds_noise"] * L("R12_spread_bound")["noise_draws"]]),
    ("S", "[[1.40]] [[1.15]] [[4.32]] [[4.29]] [[6.96]] [[7.00]] [[1.55]] [[1.14]] [[4.26]] [[4.47]] [[4.86]] [[4.96]]",
     [lambda b=b, s=s, k=k: r6(b, s, k) for s in (REF, "0.0190") for b in R
      for k in ("nash_paper", "nash_identity")]),
    ("S", "[[3.12]] [[1.99]] [[1.79]] [[3.04]] [[1.97]] [[1.75]] [[4.32]] [[2.30]] [[2.36]]",
     [lambda b=b: accounting_bound(b) for b in R]
     + [lambda b=b: max(m / a for m, a in zip(e1(b)["mef_h"], e1(b)["aef_h"])) for b in R]
     + [lambda b=b: accounting_bound(b, 0.05) for b in R]),
    ("S", "[[5.6]] [[22.2]] [[35.4]]",
     [lambda b=b: r12(b, "nash", "gap_per_MWh", "mean") for b in R]),
    ("S", "[[0.56]] [[2.2]] [[3.5]]",
     [lambda b=b: 0.1 * r12(b, "nash", "gap_per_MWh", "mean") for b in R]),
    ("S", "[[48]] [[22]]",
     [lambda: 100 * r12("CISO", "static_noise", "0.02", "closed", "mean"),
      lambda: 100 * r12("CISO", "static_noise", "0.03", "closed", "mean")]),
    ("S", "",
     [lambda: all(r12(b, "static_noise", "0.01", "closed_lb_lemma", "mean") > 0 for b in R)
      and all(r12(b, "static_noise", s, "closed_lb_lemma", "mean") > 0
              for b in ("ERCO", "PJM") for s in ("0.02", "0.03"))
      and all(r12("CISO", "static_noise", s, "closed_lb_lemma", "mean") < 0 for s in ("0.02", "0.03"))]),
    ("S", "[[six]] [[five]]",
     [lambda: L("R12_spread_bound")["seeds_noise"], lambda: L("R12_spread_bound")["noise_draws"]]),
    # ---- S2 cost and robustness of a run
    ("S", "[[four]] [[twelve]] [[8]] [[2,048]]",
     [lambda: max(rounds("scale", n, "max", 1, REF) for n in SIZES),
      lambda: max(rounds("scale", n, "max", 2, REF) for n in SIZES), c(SIZES[0]), c(SIZES[-1])]),
    ("S", "[[145]] [[3]]",
     [lambda: max(rounds("scale", n, "max", 1) for n in SIZES),
      lambda: 100 * L("N3")["faults"]["0.05|(0, 0.0)"]["nash"]["median"]]),
    ("S", "[[25]] [[128]] [[26]] [[2,048]]",
     [lambda: rounds("scale", 128, "median", 1), c(128),
      lambda: rounds("scale", 2048, "median", 1), c(SIZES[-1])]),
    ("S", "",
     [lambda: min(allowed_rounds()) > 10 ** 4.5 and max(allowed_rounds()) < 10 ** 5.5
      and all(rounds("scale", a, "median", 2) < rounds("scale", b, "median", 2)
              for a, b in zip(SIZES, SIZES[1:]))]),
    ("S", "[[five]] [[three]]",
     [lambda n=n: rounds("gradient", n, "median", 2) / rounds("scale", n, "median", 2) for n in (8, 32)]),
    ("S", "",
     [lambda: rounds("gradient", 128, "median", 2) < rounds("scale", 128, "median", 2)
      and rounds("gradient", 128, "max", 2) > rounds("scale", 128, "max", 2)]),
    ("S", "[[16]] [[25]] [[46]] [[12]] [[32]] [[1,536]] [[150]]",
     [lambda p=p: rounds("dropout", f"('line', {p})", "median", 1) for p in (0.5, 0.2, 0.1, 1.0)]
     + [c(32)] + [lambda p=p: L("N3")["dropout"][f"0.05|('line', {p})"]["answers"]["median"][2]
                  for p in (1.0, 0.1)]),
    ("S", "[[186]] [[331]]",
     [lambda i=i: rounds("dropout", "('fixed', 1.0)", "median", i) for i in (1, 2)]),
    ("S", "",
     [lambda: all(abs(rounds("dropout", f"('fixed', {p})", "median", i) / v - 1) < 0.03
                  for p in (0.5, 0.2, 0.1) for i, v in ((1, 186), (2, 331)))]),
    ("S", "[[0.003]] [[0.07]] [[0.003]] [[0.03]] [[0.7]]",
     [lambda k=k: 100 * L("N3")["faults"][f"0.05|{k}"]["share_of_gap"]
      for k in ("(1, 0.0)", "(3, 0.0)", "(0, 0.01)", "(0, 0.05)", "(0, 0.2)")]),
    ("S", "",
     [lambda: all(v["ms"]["median"] < 1 for v in L("N3")["scale"].values())]),
    ("S", "[[three]] [[four]]",
     [c(len(R)), lambda: L("N3")["config"]["seeds"]]),
    # ---- S2 differential privacy
    ("S", "[[87]] [[44]]",
     [lambda: L("V7")["scalars"]["KAtN32"], lambda: L("V7")["scalars"]["KAtN32"] * 32 / (32 * 2)]),
    ("S", "[[7.4]] [[2.8]] [[4.6]]",
     [lambda n=n: v23()["privacy_nash_excess_pct"][n] for n in ("8", "16", "32")]),
    ("S", "",
     [lambda: max(exc(r["ratio"]) for r in L("V7")["rows"]
                  if r.get("part") == "sweep" and r["eps"] == "inf") < 0.003]),
    # ---- S3 learning
    ("S", "[[32]] [[20]]",
     [lambda: L("N10")["config"]["n"], lambda: L("N10")["config"]["seeds"]]),
    ("S", "[[730]]", [lambda: L("N10")["config"]["days"]]),
    ("S", "[[0]] [[11]]",
     [lambda f=f: 100 * f(v["runs"]["average|gradient"]["far"][-1]
                          for v in L("N10")["smooth"].values()) for f in (min, max)]),
    ("S", "[[24]]",
     [lambda: 100 * learn("CISO", "average|gradient")["closed"][1]]),
    ("S", "[[14]]",
     [lambda: max(v["runs"]["shade|gradient"]["days90"]["median"] for v in L("N10")["smooth"].values())]),
    ("S", "[[0.007]] [[0.025]] [[0.008]] [[0.028]] [[0.8]] [[1.9]]",
     [lambda k=k, f=f: f(gradient_end(k)) for k in ("left", "regret", "bound") for f in (min, max)]),
    ("S", "",
     [lambda: all(min(learn(b, "fixed|gradient", "0.05")["curve"][:15])
                  < 0.7 * learn(b, "fixed|gradient", "0.05")["curve"][-1] for b in R)]),
    ("S", "[[six]] [[30]]",
     [lambda: L("N10")["config"]["cliff_seeds"], c(30)]),
    ("S", "[[183]] [[four]]",
     [lambda: L("N10")["config"]["cliff_days"], lambda: L("N10")["config"]["cliff_marks"][-1] / 183]),
    ("S", "[[94]] [[97]]",
     each(real, ["leader|exact|0.0"], ["183"], (REF, "0.019"))),
    ("S", "",
     [lambda: all(abs(real("leader|exact|0.0", "183", s) - reference("best_fixed", s)) < 1.5
                  < 2 < real("leader|exact|0.0", "732", s) - reference("best_fixed", s) for s in REAL)]),
    ("S", "[[6]] [[10]]",
     [lambda f=f: f(real("gradient|exact|0.0", "732", s) - real("gradient|daily|0.2", "732", s)
                    for s in REAL) for f in (min, max)]),
    ("S", "",
     [lambda: all(0.2 < 1 - real("gradient|constant|0.05", "732", s)
                  / real("gradient|exact|0.0", "732", s) < 0.3
                  and real("gradient|constant|0.2", "732", s) < 0 for s in REAL)]),
    # ---- S3 partial adoption and other agents
    ("S", "[[ten]] [[five]]",
     [lambda: L("N11")["config"]["seeds"], lambda: L("N11")["config"]["orders"]]),
    ("S", "", [lambda: max(abs(x) for b in R for x in lag(b, REF)) < 10]),
    ("S", "[[14]] [[2]] [[five]]",
     [lambda: -min(lag("PJM", "0.05")),
      lambda: 100 * n11("PJM", "0.05")["mixes"]["random|0.125"]["closed"],
      lambda: n11("PJM", "0.05")["steps_that_raise_emissions"]]),
    ("S", "", [lambda: n11("PJM", "0.05")["mixes"]["random|0.125"]["worst"] < 0]),
    ("S", "[[561]] [[569]]",
     [lambda: n11("PJM", "0.05")["mixes"]["random|0.0"]["true_out"],
      lambda: half("true_out", "PJM", "0.05")]),
    ("S", "",
     [lambda: all(half("book_in", b, s) > half("book_out", b, s)
                  and half("true_in", b, s) < half("true_out", b, s) for b in R for s in (REF, "0.05"))]),
    ("S", "[[0.8]] [[9.9]]",
     [lambda f=f: 100 * f(n11(b)["alone"]["book_change"] for b in R) for f in (min, max)]),
    ("S", "[[ten]]", [lambda: L("N12")["config"]["seeds"]]),
    ("S", "",
     [lambda: min(v["shade_closed"] for v in L("N12")["results"].values()) > 0.9995]),
    ("S", "[[99.3]] [[86]] [[98]] [[95]] [[98]] [[100]] [[99]]",
     [lambda: min(kinds(b, REF, p) for b in R for p in ("1.0", "0.75", "0.5", "0.25", "0.0"))]
     + [functools.partial(kinds, b, "0.019", p) for p in ("1.0", "0.25") for b in R]),
    # ---- S4 noise
    ("S", "[[20,000]] [[0.0555]] [[0.0554]]",
     [lambda: L("V2")["config"]["draws"], lambda: L("V2")["scalars"]["InteriorC2"],
      lambda: L("V2")["scalars"]["InteriorC2Pred"]]),
    ("S", "[[0.0554]]", [c(16 / 17 ** 2 * (1 - 2 * 0.25) * 2)]),
    ("S", "",
     [lambda: n5("jitter", "CISO") > n5("nash", "CISO") and n5("jitter", "PJM") < n5("nash", "PJM")]),
    # ---- S5 calibration
    ("S", "[[0.71]] [[0.62]] [[0.44]] [[0.41]] [[0.49]]",
     [lambda b=b, k=k: L("E1")["eta_max_vs_gas_factor"][b][k] for b in ("CISO", "PJM") for k in (0, 3)]
     + [lambda: max(L("E1")["eta_max_vs_gas_factor"]["ERCO"])]),
    ("S", "[[370]] [[550]]",
     [c(370), c(550)]),
    ("S", "[[16]]",
     [lambda: 100 * v23()["caiso_net_import_share"]]),
    ("S", "",
     [lambda: min(v23()["regions"][b]["min_mef_lower_minus_aef"] for b in R) > 0]),
    ("S", "[[1.10]] [[1.29]]", [lambda: v23()["regions"]["PJM"]["aef_spread"],
                     lambda: v23()["regions"]["PJM"]["mef_spread"]]),
    ("S", "[[43]] [[13]]",
     [lambda: spec12("CISO", "mef_target"), lambda: spec12("CISO", "eta_max")]),
    ("S", "[[0.280]] [[8]] [[97]]",
     [lambda: L("E8")["cells"]["ERCO|consumption|demand|ols|full"]["eta_max"],
      lambda: 100 * L("E8")["cells"]["ERCO|consumption|demand|ols|full"]["r2_median"],
      lambda: 100 * L("E8")["cells"][f"ERCO|{PREF}"]["r2_median"]]),
    ("S", "[[326]] [[130]] [[0.234]]",
     [lambda: L("E8")["cells"]["CISO|consumption|netload|ols|lowvre"]["aef_target"],
      lambda: L("E8")["cells"][f"CISO|{PREF}"]["aef_target"],
      lambda: L("E8")["cells"]["CISO|consumption|netload|ols|lowvre"]["eta_max"]]),
    ("S", "[[3]] [[5]]",
     [lambda: 100 * min(L("E8")["placebo"][b]["permuted_ratio"] for b in R),
      lambda: 100 * max(L("E8")["placebo"][b]["permuted_ratio"] for b in R)]),
    ("S", "[[2.5]] [[9.9]] [[19.3]]",
     [lambda b=b: 100 * L("E8")["placebo"][b]["lead_ratio"] for b in ("CISO", "PJM", "ERCO")]),
    ("S", "[[17]] [[24]] [[5]] [[9]] [[15]] [[2]] [[12]] [[16]] [[27]] [[35]]",
     [lambda: L("E8")["restriction_test"]["CISO"]["n_rejected_at_5pct"], c(24),
      lambda: L("E8")["restriction_test"]["ERCO"]["n_rejected_at_5pct"],
      lambda: L("E8")["restriction_test"]["PJM"]["n_rejected_at_5pct"]]
     + [lambda b=b, q=q: 100 * L("E8")["restriction_test"][b][f"median_rel_gap_{q}"]
        for q in ("wind", "solar") for b in R]),
    ("S", "[[0.663]] [[0.505]] [[0.443]] [[0.671]] [[0.492]] [[0.429]]",
     [lambda b=b: L("E8")["cells"][f"{b}|consumption|decomposed|ols|full"]["eta_max"] for b in R]
     + [lambda b=b: e1(b)["eta_max"] for b in R]),
    ("S", "[[10]] [[17]] [[11]]",
     [lambda: 100 * (v18("CISO", "eta_max") / v18("CISO", "eta_max", "y2024") - 1),
      lambda: 100 * (v18("ERCO", "eta_max") / v18("ERCO", "eta_max", "y2024") - 1),
      lambda: 100 * (1 - v18("PJM", "eta_max") / v18("PJM", "eta_max", "y2024"))]),
    ("S", "",
     [lambda: v18("CISO", "beta_target") > 2 * v18("CISO", "beta_target", "y2024")
      and 0.19 < v18("PJM", "beta_target") / v18("PJM", "beta_target", "y2024") < 0.22
      and v18("ERCO", "beta_target") < 0]),
    ("S", "[[0.5]] [[540]] [[695]] [[538]] [[453]]",
     [lambda: v22("CISO")["first_stage_F_pooled"], lambda: v22("ERCO")["mef_ols"],
      lambda: v22("ERCO")["mef_iv"], lambda: v22("PJM")["mef_ols"], lambda: v22("PJM")["mef_iv"]]),
    ("S", "[[6.5]] [[2.5]] [[0.584]] [[0.532]] [[0.625]] [[0.264]] [[0.142]] [[0.356]]",
     [lambda: abs(v22("ERCO")["dwh_t"]), lambda: abs(v22("PJM")["dwh_t"]),
      lambda: v22("ERCO")["eta_iv"], lambda: v22("ERCO")["eta_iv_ci95"][0],
      lambda: v22("ERCO")["eta_iv_ci95"][1], lambda: v22("PJM")["eta_iv"],
      lambda: v22("PJM")["eta_iv_ci95"][0], lambda: v22("PJM")["eta_iv_ci95"][1]]),
    ("S", "[[0.26]] [[0.72]]",
     [lambda f=f: f([L("E8")["cells"][f"{b}|{k}"]["eta_max"] for b in R for k in FULL + [PREF]]
                    + [v22(b)["eta_iv"] for b in ("ERCO", "PJM")]) for f in (min, max)]),
    ("S", "",
     [lambda: v18("ERCO", "beta_target") < 0 < v18("ERCO", "beta_target", "y2024")
      and 4.5 < max(max(q, 1 / q) for q in (v18(b, "beta_target") / v18(b, "beta_target", "y2024")
                                            for b in ("CISO", "PJM"))) < 5]),
    ("S", "[[fourteen]] [[18]] [[8]] [[three]] [[18]] [[21]]",
     [lambda: e1("CISO")["n_beta_negative"],
      lambda: min(h for h in range(12, 24) if e1("CISO")["beta_h"][h] < 0),
      lambda: 1 + max(h for h in range(12) if e1("CISO")["beta_h"][h] < 0),
      lambda: e1("ERCO")["n_beta_negative"],
      lambda: min(h for h in range(24) if e1("ERCO")["beta_h"][h] < 0),
      lambda: 1 + max(h for h in range(24) if e1("ERCO")["beta_h"][h] < 0)]),
    ("S", "[[200]]",
     [lambda: L("N2")["config"]["draws"]]),
    ("S", "[[1.9]] [[1.3]] [[2.5]] [[60]] [[55]] [[42]] [[95]] [[78]] [[96]] [[100]] [[77]] [[100]]",
     [lambda b=b: 100 * L("N2")["boot"][b][REF]["hourly_error_spread"][1] for b in R]
     + each(shade_wins, (REF, "0.02", "0.05"), R)),
    ("S", "[[six]]",
     [lambda: L("N2")["config"]["seeds"]]),
    ("S", "",
     [lambda: all(60 < hold("ERCO", REF, i, k) < 75 for i in (0, 1)
                  for k in ("2024H2 -> 2025H1", "2025H1 -> 2024H2"))]),
    ("S", "[[80]] [[97]] [[56]] [[87]] [[0.02]] [[0.05]]",
     [lambda i=i, f=f: 100 * f(r[i] for r in all_r2()) for i in (1, 0) for f in (min, max)]
     + [lambda: -min(r[2] - r[1] for r in all_r2()), lambda: max(r[2] - r[1] for r in all_r2())]),
    ("S", "[[6]] [[7]] [[0.04]] [[93]] [[7]] [[36]]",
     [lambda: 100 * min(cambium_cmp(b, "demeaned_dev_rel") for b in R),
      lambda: 100 * max(cambium_cmp(b, "demeaned_dev_rel") for b in R),
      lambda: cambium_cmp("ERCO", "spearman"), lambda: -cambium("CISO", "srmer_dst"),
      lambda: cambium("ERCO", "srmer_dst"), lambda: cambium("PJM", "srmer_dst")]),
    ("S", "",
     [lambda: all(-0.5 < cambium(b, "srmer_dst", "shade") - cambium(b, "srmer_dst") < 3 for b in R)]),
    ("S", "[[81]]",
     [lambda: abs(cambium("CISO", "srmer_raw") - cambium("CISO", "srmer_dst"))]),
    # ---- S6 workloads, rules, solvers
    ("S", "[[56]]",
     [lambda: 100 * v23()["due_before_arrival"]["mean"]]),
    ("S", "[[5,248]] [[4.5]]",
     [lambda: L("E11")["trace"]["n_subscriptions_flexible"],
      lambda: 100 * L("E11")["trace"]["size_distribution"]["largest_share_of_flexible_core_hours"]]),
    ("S", "[[64.0]] [[63.6]]",
     [lambda: L("E11")["trace"]["parse_validation"]["our_frac_vms_le_1h_pct"],
      lambda: L("E11")["trace"]["parse_validation"]["published_frac_vms_le_1h_pct"]]),
    ("S", "[[72]]", [lambda: L("N5")["config"]["trace_games"]]),
    ("S", "[[75]]",
     [lambda: 100 * L("E11")["trace"]["censoring"]["frac_flexible_spanning_whole_window"]]),
    ("S", "",
     [lambda: abs(n5("naive", "CISO", kind="trace") - n5("nash", "CISO", kind="trace")) < 1e-6
      and abs(n5("naive", "ERCO", kind="trace") - n5("nash", "ERCO", kind="trace")) < 0.01]),
    ("S", "[[eight]] [[0.06]] [[0.30]]",
     [lambda: len(L("N5")["config"]["caps"]), lambda: min(L("N5")["config"]["caps"]),
      lambda: max(L("N5")["config"]["caps"])]),
    ("S", "[[63]]",
     [lambda: min(100 - fixed_closes(b, **q) for q in DELAYS if q["share"] != REF
                  for b in ("CISO", "PJM"))]),
    ("S", "",
     [lambda: min(fixed_closes(b, **q) for q in DELAYS if q["share"] == REF for b in R) > 98]),
    ("S", "[[0.1]] [[1.0]]",
     [lambda f=f: f(n5("nash", b, what="emissions", **q) - n5("nash", b, **q)
                    for q in DELAYS for b in R) for f in (min, max)]),
    ("S", "",
     [lambda: all(max(n5(r, b, what="emissions", **q) for r in MARGINAL)
                  < min(n5(r, b, what="emissions", **q) for r in AVERAGE) for q in DELAYS for b in R)]),
    ("S", "",
     [lambda: v23()["certificates"]["planner_gap_max"] < 1e-15
      and v23()["certificates"]["nash_gain_max"] < 2e-11]),
    ("S", "[[69]] [[1,462]] [[37]]",
     [lambda: sum(r["status"] == "CONVERGED" for r in L("E10")["C"]),
      lambda: max(r["rounds"] for r in L("E10")["C"]),
      lambda: max(r["line"]["rounds"] for r in L("R5_convergence_adversarial")["records"])]),
    # ---- S7 the test system
    ("S", "[[73]] [[three]] [[120]] [[73]] [[366]] [[4,042]] [[7,655]] [[31]] [[29]]",
     [lambda: len(rows("Buses.csv")), lambda: len({r["Area"] for r in rows("Buses.csv")}),
      lambda: len(rows("Branches.csv")), lambda: ahead("u").shape[1], lambda: ahead("demand").shape[0],
      lambda: ahead("demand").mean(), lambda: ahead("demand").max(),
      lambda: 100 * ahead("vre").sum() / ahead("demand").sum(),
      lambda: 100 * np.mean(ahead("curtailed")[:, :, 0] > 1e-3)]),
    ("S", "[[0.04]] [[0.2]] [[0.42]]",
     [lambda: 100 * np.median(ahead("gap")), lambda: 100 * np.sort(ahead("gap"))[-2],
      lambda: 100 * ahead("gap").max()]),
    ("S", "[[27]] [[1,700]]",
     [lambda: len(ahead("grid")), lambda: ahead("grid")[-1]]),
    ("S", "[[3.7]] [[482]]",
     [lambda: 100 * rms(ahead("demand") - realtime("demand")) / ahead("demand").mean(),
      lambda: rms(ahead("vre") - realtime("vre"))]),
    ("S", "[[600]] [[150]] [[0.3]] [[1.2]]",
     [lambda k=k: highest_level_without_shedding(plant(k))
      for k in ("N8DispatchTable", "N8DispatchRealtime")]
     + [lambda k=k: 100 * plant(k)["shed"][:, :, -1].mean() / plant(k)["grid"][-1]
        for k in ("N8DispatchTable", "N8DispatchRealtime")]),
    ("S", "[[15]]",
     [lambda: 100 * np.mean(ahead("E")[:, :, 1] - ahead("E")[:, :, 0] < 1e-6)]),
    ("S", "[[0.04]] [[0.13]]",
     [lambda s=s: 100 * (1 - L("N8")["day"][s]["bound"] / L("N8")["day"][s]["ahead"]["planner"])
      for s in (REF, "0.05")]),
    ("S", "[[69]] [[79]] [[91]] [[91]]", each(rts_wins, RTS, ["ahead"])),
    ("S", "[[100]] [[400]] [[42]] [[20]] [[26]]",
     [lambda: max(((rts(k, REF), int(k.split()[1])) for k in L("N8")["day"][REF]["ahead"]
                   if k.startswith("static")))[1],
      lambda: max(((rts(k, "0.02"), int(k.split()[1])) for k in L("N8")["day"]["0.02"]["ahead"]
                   if k.startswith("static")))[1],
      lambda: rts("static 5", REF), lambda: min(rts("static 5", s) for s in RTS[1:]),
      lambda: max(rts("static 5", s) for s in RTS[1:])]),
    ("S", "[[123]] [[104]] [[58]] [[24]] [[77]] [[77]]",
     each(rts, ["static 400"], RTS[:2], ["real"])
     + [lambda i=i: rts("shade", REF, "real", i) for i in (0, 1, 2)]
     + [lambda: rts("shade", "0.01", "real")]),
    ("S", "[[90]] [[93]] [[84]] [[57]]",
     each(rts, ["shade"], RTS[2:], ["real"]) + each(rts_best, RTS[2:], ["real"])),
    ("S", "[[35]] [[13]] [[0.04]] [[0.72]] [[0.61]] [[0.38]]",
     [lambda h=h: 100 * season(h, "rms_error") for h in HALVES]
     + [lambda: -season("Jan-Jun", "corr_estimated"), lambda: season("Jul-Dec", "corr_estimated")]
     + [lambda h=h: season(h, "corr_average") for h in HALVES]),
    ("S", "",
     [lambda: all(season_kg(h, REF, "static estimated") > season_kg(h, REF, "nash") for h in HALVES)]),
    ("S", "[[1.7]]",
     [lambda: max(exc(season_kg(h, s, "shade") / season_kg(h, s, "planner"))
                  for h in HALVES for s in RTS)]),
    ("S", "",
     [lambda: [season_kg(h, s, "shade other half") < season_kg(h, s, "nash") for h in HALVES
               for s in RTS] == [False, True, True, True] + [True] * 4]),
    ("S", "[[4]] [[28]] [[94]]",
     [lambda: ahead("demand").mean() / 1000]
     + [lambda f=f: f(e1(b)["load_GWh_d"] / 24 for b in R) for f in (min, max)]),
    # ---- S8 larger shares and thresholds
    ("S", "",
     [lambda: all(n5("static", b, share=s) > n5("nash", b, share=s)
                  for b in ("CISO", "PJM") for s in ("0.1", "0.2"))]),
    ("S", "[[47]] [[81]] [[0.43]]",
     [lambda f=f: f(100 * (1 - n5("groups 2", b, share=s) / n5("static", b, share=s))
                    for b in R for s in ("0.05", "0.1", "0.2")) for f in (min, max)]
     + [lambda: max(n5("groups 32", b, share=s) for b in R for s in ("0.02", "0.05", "0.1", "0.2"))]),
    ("S", "[[30]] [[8]] [[16]]",
     [lambda: min(cap(b, s) for b in R for s in (REF, "0.01")),
      lambda: min(cap(b, "0.2") for b in R), lambda: max(cap(b, "0.2") for b in R)]),
    ("S", "[[three]] [[11]] [[1.16]] [[3.68]] [[1.87]] [[six]] [[34]]",
     [lambda: len(L("E9")["propagation"][f"CISO|{PREF}"]["seeds"]),
      lambda: len(L("E9")["propagation"][f"CISO|{PREF}"]["shares"])]
     + [lambda b=b: 100 * L("E9")["dense"][b]["thresholds"]["static05"]["median"] for b in R]
     + [lambda: L("E9")["seeds"], lambda: len(L("E9")["shares"])]),
    ("S", "[[four]] [[0.70]] [[0.95]] [[4.36]] [[5.45]] [[2.49]] [[3.02]] [[11.0]] [[15.0]]",
     [lambda: sum(any(v["thresholds_by_seed"]["strat"]) for v in L("E9")["propagation"].values())]
     + [lambda b=b, k=k, f=f: f(cells(b, k, "strat"))
        for b, k in (("CISO", FULL[0]), ("PJM", FULL[0]), ("CISO", FULL[4]), ("PJM", FULL[10]))
        for f in (min, max)]),
    ("S", "",
     [lambda: all(all(v["thresholds_by_seed"]["static05"]) for v in L("E9")["propagation"].values())]),
    ("S", "[[17]] [[four]] [[two]] [[0.7]] [[3.0]]",
     [lambda: (100 * max(m["strategic_share"] for b in R
                         for m in L("E9")["dense"][b]["mean_curve"]) + 0.5, 0.5),
      lambda: sum(not any(v["thresholds_by_seed"]["strat"])
                  for k, v in L("E9")["propagation"].items() if k.startswith("CISO")),
      lambda: sum(any(v["thresholds_by_seed"]["strat"])
                  for k, v in L("E9")["propagation"].items() if k.startswith("CISO")),
      lambda: min(cells("CISO", FULL[0], "strat")), lambda: max(cells("CISO", FULL[4], "strat"))]),
    ("S", "",
     [lambda: max(m["strategic_share"] for m in L("E9")["dense"]["ERCO"]["mean_curve"]) < 0.012]),
    ("S", "[[3.4]] [[1.9]] [[two]] [[four]] [[5.2]] [[19.7]] [[three]] [[7]] [[12]]",
     [lambda: 100 * trace("CISO")["static_median"], lambda: 100 * trace("PJM")["static_median"],
      lambda: len(trace("ERCO")["static"]), lambda: max(len(trace(b)["static"]) for b in R),
      lambda: 100 * min(trace("ERCO")["static"]), lambda: 100 * max(trace("ERCO")["static"]),
      lambda: sum(len(trace(b)["strategic"]) for b in R),
      lambda: 100 * min(x for b in R for x in trace(b)["strategic"]),
      lambda: 100 * max(x for b in R for x in trace(b)["strategic"])]),
    ("S", "[[1.13]] [[2.22]] [[0.55]] [[0.22]]",
     [lambda: sens("baseline"), lambda: sens("beta halved"), lambda: sens("beta doubled"),
      lambda: sens("beta x5")]),
    ("S", "[[2.05]] [[1.52]] [[0.88]] [[1.22]]",
     [lambda: sens("envelope tight (cap 0.15)"), lambda: sens("deadlines tight (2-8 h)"),
      lambda: min(sens(f"n = {n}") for n in (4, 8, 16, 64)),
      lambda: max(sens(f"n = {n}") for n in (4, 8, 16, 64))]),
    ("S", "",
     [lambda: not any(x for v in L("E9")["sensitivity"].values()
                      for x in v["thresholds_by_seed"]["strat"])]),
    ("S", "[[0.8]] [[1.6]]",
     [lambda f=f: f(v23()["fit_range"][b]["equilibrium"] for b in R) for f in (min, max)]),
    ("S", "[[1]] [[1.9]]",
     [lambda: 2400 / e1("PJM")["load_GWh_d"], lambda: 100 * dense("PJM")["median"]]),
    # ---- S8 tonnes, equivalence, robustness
    ("S", "",
     [lambda: all(saving(b, "reported", s) > 0 > saving(b, "true", s)
                  for b in ("ERCO", "PJM") for s in (REF, "0.0076", "0.0190"))]),
    ("S", "[[2,200]]",
     [lambda: (-saving("PJM", "true", "0.0190"), 50)]),
    ("S", "[[0.0019]] [[0.0055]] [[0.0018]] [[60]] [[0.94]]",
     [lambda: -v15(AG)["mean_diff"], lambda: -v15(AG)["ci95"][0], lambda: v15(AG)["ci95"][1],
      lambda: v15(AG)["n_pairs"], lambda: v15(AG)["p_value"]]),
    ("S", "[[0.16]] [[0.0105]]",
     [lambda: L("V16")["pooled"][AG]["power_vs_observed"], lambda: L("V16")["margin"]]),
    ("S", "",
     [lambda: L("V16")["pooled"][AG]["tost"]["p_tost"] < 1e-5]),
    ("S", "[[0.026]] [[18.5]]",
     [lambda: L("V16")["pooled"][NV]["tost"]["p_tost"], lambda: -gap(NV)()]),
    ("S", "[[0.0175]] [[0.0094]] [[0.0136]] [[0.0017]] [[0.001]]",
     [lambda: v15(AG, "CISO")["mean_diff"], lambda: -v15(AG, "ERCO")["mean_diff"],
      lambda: -v15(AG, "PJM")["mean_diff"], lambda: -v15(JI)["mean_diff"],
      lambda: v15(JI)["p_value"]]),
    ("S", "[[0.5]] [[4.0]] [[3.1]] [[5.0]] [[4.1]] [[8.8]] [[94.9]]",
     [lambda b=b, f=f: exc(f(s["nash"]["mean"] for s in r3_ref(b).values()))
      for b in R for f in (min, max)]
     + [lambda: 100 * min(s["tests"]["static_gap_closed_mean"][0]
                          for b in R for s in r3_ref(b).values())]),
    ("S", "[[six]] [[two]] [[four]] [[four]] [[six]]",
     [lambda: len(distinct("CISO")), lambda: agnostic_wins("ERCO"), lambda: len(distinct("ERCO")),
      lambda: agnostic_wins("PJM"), lambda: len(distinct("PJM"))]),
    ("S", "", [lambda: agnostic_wins("CISO") == 0]),
    ("S", "[[1.4]] [[3.8]] [[4.5]] [[6.3]] [[7.3]] [[0.11]]",
     [lambda: exc(max(r2("CISO", n, "nash") for n in (2, 3, 4, 5, 8)))]
     + [lambda b=b, f=f: exc(f(r2(b, n, "nash") for n in (2, 3, 4, 5, 8)))
        for b in ("ERCO", "PJM") for f in (min, max)]
     + [lambda: 100 * max(r2(b, n, "strategic_share") for b in R for n in (2, 3, 4, 5, 8))]),
    ("S", "[[97]]",
     [lambda: 100 * min(v["summary"]["static_closes"][0] for b in R
                        for v in L(f"R7_deferral_penalty_{b}")["results"].values())]),
    ("S", "[[0.6]] [[3.6]] [[2.9]] [[4.2]]",
     [lambda b=b: exc(r7(b, "0.3")["nash"]["ratio"][0]) for b in R]
     + [lambda: exc(r7("PJM", "0.3")["agnostic"]["ratio"][0])]),
    ("S", "",
     [lambda: r7("PJM", "0")["agnostic"]["ratio"][0] < r7("PJM", "0")["nash"]["ratio"][0]]),
    ("S", "",
     [lambda: 0.45 < (L("E4_E7")["E7"]["Adder coarsened to 3\\,h"] - 1)
      / (L("E4_E7")["E7"]["No externality adder"] - 1) < 0.55]),
    ("S", "[[5.6]] [[5.2]]",
     [lambda: L("E4_E7")["E4"][SH]["p2m"], lambda: L("E4_E7")["E4"][NE]["p2m"]]),
    ("S", "[[0.14]] [[0.62]]",
     [lambda: float(np.min(eta_profile(24))), lambda: float(np.max(eta_profile(24)))]),
    ("S", "[[0.54]]", [lambda: kappa_synthetic(1.0)]),
    ("S", "[[95.2]] [[100]] [[28]]",
     [lambda: 100 * min(r["removed"] for r in L("V12")["rows"]),
      lambda: 100 * max(r["removed"] for r in L("V12")["rows"]), lambda: len(L("V12")["rows"])]),
    ("S", "[[2.9]] [[11.0]] [[14.0]]",
     [lambda: v5(2), lambda: v5(16), lambda: v5(128)]),
    ("S", "[[21]]",
     [lambda: kappa_synthetic(2.0) / max(e1(b)["kappa"] for b in R)]),
    ("S", "[[99.7]]",
     [lambda: next(100 * r["removed"] for r in L("V12")["rows"]
                   if r["axis"] == "operators n" and r["value"] == 32)]),
    ("S", "[[61]]",
     [lambda: 100 * max(r["share"] for r in L("V10")["rows"])]),
    ("S", "",
     [lambda: max(r["share"] for r in L("V10")["rows"] if r["jump"] is None) < 0.12]),
    ("S", "[[75]] [[95]] [[89]] [[99]]",
     [lambda k=k, f=f: 100 * f(r[k] for r in L("V11")["rows"])
      for k in ("removed_smooth", "removed_cliff") for f in (min, max)]),
    # ---- S9 curtailment
    ("S", "[[32]] [[50]]",
     [lambda: min(curtailed("system")), lambda: max(curtailed("system"))]),
    ("S", "[[89]] [[97]]",
     [lambda: min(curtailed("any")), lambda: max(curtailed("any"))]),
    ("S", "[[183]]",
     [lambda: L("R11_measured_cliff")["days"]]),
    ("S", "[[15.6]]",
     [lambda: exc(r11("system+local@0.0038")["summary"]["nash"]["ratio"][0])]),
    ("S", "",
     [lambda: all(cliff("system+local@0.0038", k) < cliff("system@0.0038", k)
                  for k in ("static_E1", "static_cliff", "oracle", "smooth_planner"))]),
    ("S", "",
     [lambda: all(100 < r["seconds"]["ranks"] + r["seconds"]["dp"] < 330
                  for s in L("R13b_exact_static")["shares"] for r in s["rows"])]),
    ("S", "[[18]] [[45]]",
     [lambda: sum(abs(r["best_closes"] - r["search_best_closes"]) < 1e-3
                  for s in L("R13b_exact_static")["shares"] for r in s["rows"]),
      lambda: min(sum(k.startswith("start_") and v["closes_climbed"] > r["best_static_closes"] - 1e-9
                      for k, v in r.items()) for rows in r13() for r in rows)]),
    ("S", "[[15]] [[18]] [[45.8]] [[49.0]] [[15]] [[87]] [[65]] [[88]]",
     [lambda: sum(abs(a["oracle_common"] - (r["nash_"] - r["orac_"]) / (r["nash_"] - 1)) < 5e-4
                  for rows, old in zip(r13(), oracle_old()) for a, r in zip(rows, old)),
      lambda: sum(len(rows) for rows in r13()), lambda: cliff("system@0.0038", "oracle"),
      lambda: 100 * statistics.mean(r["oracle_common"] for r in r13()[0]),
      lambda: 100 * min(r["oracle_common"] for rows in r13() for r in rows),
      lambda: 100 * max(r["oracle_common"] for rows in r13() for r in rows),
      lambda: 100 * min(ties_mean(rows) for rows in r13()),
      lambda: 100 * max(ties_mean(rows) for rows in r13())]),
    ("S", "[[0.55]] [[2.19]] [[0.27]] [[3.15]]",
     [lambda y=y, k=k: v23()[f"curtailment_TWh_{y}"][k]
      for y in ("2025_jan_may", "2024") for k in ("system", "local")]),
    ("S", "[[twelve]]",
     [lambda: sum(r14(k, "smooth_planner") < cliff(k.split("|")[1], "smooth_planner")
                  for k in L("R14_cliff_2025")["results"])]),
    ("S", "",
     [lambda: sum(r14(k, "static_E1") < cliff(k.split("|")[1], "static_E1")
                  for k in L("R14_cliff_2025")["results"]) == 11]),
    ("S", "[[51]] [[61]]",
     [lambda f=f: f(r14(k, "smooth_planner") for k in L("R14_cliff_2025")["results"]
                    if k.startswith("fixed")) for f in (min, max)]),
    ("S", "",
     [lambda: all(r14(k, "smooth_planner") > r14(k, q) for k in L("R14_cliff_2025")["results"]
                  if k.startswith("fixed") for q in ("static_E1", "static_cliff", "static_oracle"))]),
    ("S", "[[48]] [[41]]",
     [lambda: r14("refit|system@0.0038", "static_E1"),
      lambda: r14("refit|system@0.0038", "smooth_planner")]),
    ("S", "",
     [lambda: all(r14(f"refit|{v}@0.0190", q) < 0 for v in ("system", "system+local")
                  for q in ("static_E1", "static_cliff", "static_oracle"))]),
    ("S", "[[40]]", [lambda: L("R15_dayahead")["days_per_seed"]]),
    ("S", "",
     [lambda: max(v["cert_max"] for v in L("R15_dayahead")["results"].values()) < 2e-10]),
    ("S", "",
     [lambda: all(v["closes"]["dayahead_zero"][0] < 0 for v in L("R15_dayahead")["results"].values())]),
    # ---- the settlement and false plans (N6)
    ("S", "[[1.5]] [[2.0]]",
     [lambda f=f: f(report(b, "reported_over_average", s) for b in R for s in (REF, "0.05"))
      for f in (min, max)]),
    ("S", "[[0.05]] [[0.50]] [[0.4]] [[2.7]]",
     [lambda f=f, s=s: exc(f(report(b, "reported_over_caused", s) for b in R))
      for s in (REF, "0.05") for f in (min, max)]),
    ("S", "[[0.01]] [[0.31]]",
     [lambda s=s: 100 * max(report(b, "premium_max", s) for b in R) for s in (REF, "0.05")]),
    ("S", "[[0.37]] [[4.6]]",
     [lambda s=s: 100 * max(report(b, "lie_bound_max", s) for b in R) for s in (REF, "0.05")]),
    ("S", "[[0.6]] [[2.8]] [[4.5]] [[0.11]]",
     [lambda: min(lies("gain", "mean")), lambda: max(lies("gain", "mean")),
      lambda: max(lies("gain", "max")), lambda: max(lies("emissions", "max"))]),
    ("S", "",
     [lambda: max(lies("gain_pivotal", "max")) < 1e-6]),
    # ---- slopes (N4)
    ("S", "[[0.01]]",
     [lambda: (max(abs(floor4(b, f) - floor4(b, "0.001")) for b in R for f in ("0.0", "0.01", "0.1")), 0.01)]),
    ("S", "[[99.3]] [[97.1]] [[39]] [[-56]]",
     [lambda: floor4("CISO", "0.001"), lambda: floor4("CISO", "1.0"),
      lambda: floor4("CISO", "0.001", "0.05"), lambda: floor4("CISO", "1.0", "0.05")]),
    ("S", "[[Ten]]",
     [lambda: L("N4")["drop"]["CISO"]["hours"]]),
    ("S", "[[92.7]] [[1.16]] [[0.30]] [[99.98]] [[3.68]] [[2.78]]",
     [lambda: drop4("CISO", "static_closed"), lambda: 100 * dense("CISO")["median"],
      lambda: drop4("CISO"), lambda: drop4("ERCO", "static_closed"),
      lambda: 100 * dense("ERCO")["median"], lambda: drop4("ERCO")]),
    ("S", "[[99.8]] [[99.2]] [[99.99]] [[62]] [[100]] [[51]] [[98]] [[0.01]] [[0.03]]",
     [lambda: signed4("CISO", REF, "shade_closed"), lambda: signed4("CISO", REF, "static_closed"),
      lambda: signed4("ERCO", REF, "static_closed"), lambda: signed4("CISO", "0.02", "shade_closed"),
      lambda: signed4("ERCO", "0.02", "shade_closed"), lambda: signed4("CISO", "0.02", "static_closed"),
      lambda: signed4("ERCO", "0.02", "static_closed"),
      lambda: max(signed4(b, REF, "proven_gap") for b in ("CISO", "ERCO")),
      lambda: max(signed4(b, "0.02", "proven_gap") for b in ("CISO", "ERCO"))]),
    ("S", "", [lambda: signed4("ERCO", REF, "shade_closed") > 99.99]),
    ("S", "",
     [lambda: sum(L("N4")["wrong"]["ERCO|0.05"][k]["bound"] < 1e-6 for k in ALTERNATIVES) == 2]),
    ("S", "[[14]] [[18]]",
     [lambda s=s: 100 - min(slope4(b, s, k) for b in R for k in ("0.5", "2.0")) for s in ("0.05", "0.1")]),
    ("S", "",
     [lambda: all(slope4(b, s, k) > slope4(b, s, "fixed") for b in ("CISO", "PJM")
                  for s in ("0.02", "0.05", "0.1") for k in ALTERNATIVES)]),
    ("S", "[[60]] [[92]]",
     [lambda: slope4("ERCO", "0.05", "consumption|decomposed|ols|full"),
      lambda: slope4("ERCO", "0.05", "fixed")]),
    ("S", "",
     [lambda: min(R, key=lambda b: L("N4")["wrong"][f"{b}|0.05"]["0.0"]["bound"]) == "ERCO"]),
    # ---- a tampered signal (N13)
    ("S", "[[26]] [[77]] [[94]] [[59]] [[81]] [[97]]",
     [functools.partial(tamper, b, "0.01", k) for k in ("fixed", "shade") for b in R]),
    ("S", "",
     [lambda: max(tamper("CISO", "0.02", k) for k in ("fixed", "shade")) < 0]),
    ("S", "[[24]]",
     [lambda: sum(v["shade"] > v["fixed"] for v in L("N13")["results"].values())]),
    ("S", "",
     [lambda: all(tamper(b, e, "shade", "0.02") - tamper(b, e, "fixed", "0.02")
                  > tamper(b, e, "shade") - tamper(b, e, "fixed")
                  for b in R for e in ("0.01", "0.02", "0.03", "0.05"))]),
    ("S", "",
     [lambda: all(v[k + "_random"] > v[k] for v in L("N13")["results"].values()
                  for k in ("fixed", "shade"))]),
    ("S", "[[50]] [[67]]",
     [lambda: tamper("ERCO", "0.01", "shade_bound"), lambda: tamper("PJM", "0.01", "shade_bound")]),
    ("S", "", [lambda: tamper("CISO", "0.01", "shade_bound") < 0]),
    # ---- a curve from past curtailment (N7)
    ("S", "[[39]] [[7]] [[14]] [[28]]",
     [lambda: len(L("N7")["config"]["weeks"])] + [lambda i=i: L("N7")["config"]["past"][i] for i in (0, 1, 2)]),
    ("S", "",
     [lambda: [L("N7")["config"]["weeks"][i][1] for i in (0, 21, 22, 38)]
      == ["2024-07-29", "2024-12-23", "2025-01-29", "2025-05-21"]]),
    ("S", "[[0.05]]",
     [lambda: (100 * max(r["proven_gap"] for r in L("N7")["rows"]), 0.0075)]),
    ("S", "[[22]] [[17]] [[three]]",
     [lambda y=y: L("N7")["summary"][f"{REF}|{y}"]["weeks"] for y in ("2024", "2025")]
     + [lambda: L("N7")["config"]["seeds"]]),
    ("S", "[[66]] [[79]] [[89]] [[54]] [[53]] [[24]] [[31]] [[38]] [[39]]",
     [functools.partial(week, k, s) for k in ("shade_past_28", "static") for s in SHARES7]
     + [lambda s=s: L("N7")["summary"][f"{s}|all"]["weeks_shade_past_beats_static"] for s in SHARES7]),
    ("S", "",
     [lambda: all(week("shade_past_28", s) - week("shade_past_7", s) < 3 for s in SHARES7[1:])]),
    ("S", "[[40]] [[50]]",
     [lambda f=f: f(week("shade_past_28", s, "2025") for s in SHARES7) for f in (min, max)]),
    ("S", "",
     [lambda: all(week(k, s, "2025") < week(k, s, "2024") or week(k, s, "2024") < 0 for s in SHARES7
                  for k in ("static", "static_past", "shade_smooth", "shade_past_7", "shade_past_14",
                            "shade_past_28"))]),
    ("S", "",
     [lambda: max(week("static_past", s, y) for s in SHARES7 for y in ("2024", "2025")) < 0]),
    # ---- the size of the gap on the test system (N8, R11, R15)
    ("S", "[[92]] [[95]] [[51]] [[65]]",
     [lambda k=k, i=i: rts(k, "0.05", "real", i) for k in ("shade", "static 400") for i in (1, 2)]),
    ("S", "[[63]] [[65]] [[6]] [[25]] [[1.4]] [[7.0]] [[1.4]]",
     [lambda f=f, w=w: f(rts_excess(s, w) for s in RTS) for w in ("ahead", "real") for f in (min, max)]
     + [lambda f=f: f(n5("nash", b) for b in R) for f in (min, max)]
     + [lambda: max(epa_excess("nash", b, kind=k) for b in R for k in SMOOTHINGS)]),
    ("S", "[[3.8]] [[3.9]]", [lambda h=h: season_excess(h) for h in HALVES]),
    ("S", "[[12]] [[55]] [[921]] [[58]] [[167]]",
     [lambda: 100 * np.mean(rts_marginal() < 50), lambda: 100 * np.mean(rts_marginal() > 700),
      lambda: np.ptp(rts_marginal(), 1).mean()]
     + [lambda f=f: f(day_range(k, b) for k in ("epa cubic", "ours 23", "ours 24") for b in R) for f in (min, max)]),
    ("S", "[[7.0]] [[3.5]]",
     [lambda: exc(L("R15_dayahead")["results"]["system@0.0038"]["nash_ratio"][0]),
        lambda: exc(r11("system@0.0038")["summary"]["nash"]["ratio"][0])]),
    # ---- a game for every day (N15)
    ("S", "[[184]]",
     [lambda: max(v["days"] for v in L("N15")["table"].values())]),
    ("S", "[[2.2]] [[4.4]] [[6.4]] [[1.8]] [[2.8]] [[4.1]] [[4.6]] [[5.9]] [[6.9]] [[1.4]] [[4.2]] [[7.0]] [[0.34]] [[0.58]] [[0.64]] [[0.25]] [[0.88]] [[0.34]]",
     [lambda b=b: day_excess("ours 24", b) for b in R] + each(day_interval, R, (0, 1)) + each(n5, ["nash"], R)
     + [lambda b=b: day_excess("epa cubic", b) for b in R] + each(epa_excess, ["nash"], R)),
    ("S", "[[58]] [[86]] [[89]] [[167]] [[921]] [[288]] [[489]] [[24]] [[28]] [[23]]",
     [lambda f=f, k=k: f(day_range(k, b) for b in R) for k in ("epa cubic", "ours 24") for f in (min, max)]
     + [lambda: np.ptp(rts_marginal(), 1).mean()]
     + [lambda f=f: f(day_range("epa raw", b) for b in R) for f in (min, max)]
     + [lambda b=b: day_excess("epa raw", b) for b in R]),
    ("S", "[[0.35]] [[0.52]]",
     [lambda: -max(slope_noise()), lambda: -min(slope_noise())]),
    ("S", "[[98.9]] [[86]] [[94]]",
     [lambda: min(day_closed(k, b, "fixed") for k in ("ours 23", "ours 24") for b in R)]
     + [lambda f=f: f(day_closed("epa cubic", b, "fixed") for b in R) for f in (min, max)]),
    ("S", "[[52]] [[81]] [[74]] [[42]] [[69]] [[74]]",
     each(day_closed, ["ours 24"], R, ["fixed mean"]) + each(day_closed, ["ours 23"], R, ["fixed mean"])),
    ("S", "",
     [lambda: [day_closed("epa cubic", b, "fixed mean") < 0 for b in R] == [False, True, False]]),
    ("S", "",
     [lambda: max(abs(day_closed(k, b, "shade mean") - day_closed(k, b, "fixed mean"))
                  for k in ("ours 23", "ours 24") for b in R) < 1.5]),
    ("S", "[[67]] [[91]] [[76]] [[24]] [[85]] [[6]]",
     each(day_closed, ["ours 24"], R, ["shade mean"], ["0.05"]) + each(day_closed, ["ours 24"], R, ["fixed mean"], ["0.05"])),
    ("S", "[[6.4]] [[7.4]] [[4.4]] [[4.1]] [[4.5]] [[3.4]]",
     [lambda k=k, b=b, r=r: day_excess(k, b, r) for k, b in (("ours 24", "PJM"), ("ours 24", "ERCO"), ("ours 23", "ERCO"))
      for r in ("nash", "agnostic")]),
    ("S", "",
     [lambda: all(day_excess(f"epa {k}", b) < day_excess(f"epa {k}", b, "agnostic") for k in SMOOTHINGS[:3] for b in R)]),
    ("S", "",
     [lambda: [day_excess("ours 24", b) < day_excess("ours 24", b, "agnostic") for b in R] == [True, False, True]]),
    # ---- the second solver (N16)
    ("S", "[[0.2]]", [old_bound_error]),
    ("S", "[[40]]",
     [lambda: len(L("N16")["rows"])]),
    ("S", "", [lambda: L("N16")["cross"] < 1e-6]),
    ("S", "[[0.006]]", [lambda: 100 * L("N16")["distance"]]),
    # ---- load that can also change the grid (N17)
    ("S", "[[72]] [[96]]",
     [c(3 * 24), c(3 * 32)]),
    ("S", "",
     [lambda: min(e1("CISO")["mef_h"]) < min(min(e1(b)["mef_h"]) for b in R[1:])
      and all(v["load"]["planner"][0] > 2 * v["load"]["arrival"][0]
              for k, v in L("N17")["main"].items() if k.endswith("|1.0"))]),
    ("S", "[[8.4]] [[11.8]]",
     [lambda: 100 * L("N17")["main"][REF + "|1.0"]["peak"]["planner"],
      lambda: 100 * L("N17")["main"][REF + "|1.0"]["peak"]["fixed"]]),
    ("S", "[[99.7]] [[91.6]] [[63.7]] [[6]]",
     [lambda: moving(REF, 0.25), lambda: moving(REF, 1.0), lambda: moving("0.01", 1.0),
      lambda: 1 / L("N17")["main"]["0.01|0.0"]["load"]["arrival"][0]]),
    ("S", "",
     [lambda: all(v["load"]["planner"][0] > 0.995 for k, v in L("N17")["main"].items() if k.endswith("|1.0"))]),
    ("S", "",
     [lambda: all(moving(REF, q, "best cap") - moving(REF, q) < 2 for q in (0.0, 0.25, 0.5, 1.0))]),
    ("S", "[[122]]",
     [lambda: max(v["rounds"][1] for p in ("main", "specs") for v in L("N17")[p].values())]),
    ("S", "[[32]] [[94]]",
     [lambda: sorted(moving_specs())[1], lambda: max(moving_specs())]),
    ("S", "[[0.5]]",
     [lambda: 100 * (L("N17")["specs"]["production|netload|ols|full|" + REF]["cost"]["nash"] - 1)]),
    ("S", "",
     [lambda: 2.5 < 1 - min(moving_specs()) / 100 < 3.5]),
    # ---- the size of the loss (N2)
    ("S", "[[0.7]] [[3.4]] [[2.6]] [[6.2]] [[4.1]] [[10.3]] [[89]]",
     each(excess_interval, R, (0, 2)) + [lambda: min(excess_interval(b, 0, "fixed_closes") for b in R)]),
    ("S", "[[99]] [[88]] [[98]]",
     [lambda b=b: 100 * (L("N2")["boot"][b][REF]["truth"]["nash_beats_agnostic"] if n5("nash", b) < n5("agnostic", b)
                         else 1 - L("N2")["boot"][b][REF]["truth"]["nash_beats_agnostic"]) for b in R]),
    # ---- EPA's plant records (N14)
    ("S", "[[184]]",
     [lambda: len(json.load(open(os.path.join(DATA, "AvertCurves.json")))["CISO"]["2023"]["hourly"])]),
    ("S", "[[947]] [[1,235]] [[1,263]] [[946]] [[1,224]] [[1,238]] [[936]] [[1,238]] [[1,285]] [[949]] [[1,245]] [[1,295]]",
     each(lambda k, w, b: epa_level(b, w, k), ("wind", "solar"), ("rebuilt", "yearly"), R)),
    ("S", "[[438]] [[574]] [[590]] [[394]] [[541]] [[516]] [[10]] [[6]] [[12]]",
     each(lambda k, b: epa_level(b, "mean", k), ("epa", "ours"), R)
     + [lambda b=b: 100 * (1 - epa_level(b, "mean", "ours") / epa_level(b, "mean", "epa")) for b in R]),
    ("S", "[[55]] [[51]] [[81]] [[122]] [[74]] [[102]]",
     each(lambda k, b: epa_level(b, k), ("span", "span_ours"), R)),
    ("S", "[[0.19]] [[0.91]] [[0.67]] [[0.93]]",
     [lambda: epa_level("CISO", "corr", "ours"), lambda: -epa_level("ERCO", "corr", "ours"),
      lambda: epa_level("PJM", "corr", "ours"), lambda: min(epa_level(b, "corr", "last_year") for b in R)]),
    ("S", "[[0.95]]",
     [lambda: min(epa_level(b, "corr", "load") for b in R)]),
    ("S", "[[20]]", [lambda: L("N14")["config"]["seeds"]]),
    ("S", "[[eight]]",
     [lambda: sum(k.startswith("cap") for k in L("N14")["table"]["cubic|0.0038|PJM"]["cost"])]),
    ("S", "[[0.25]] [[0.88]] [[0.34]] [[0.80]] [[4.10]] [[1.78]]",
     each(epa_excess, ["nash"], R) + [lambda b=b: exc(epa_own(b)["cost"]["nash"]) for b in R]),
    ("S", "[[1.21]] [[2.12]] [[4.76]]",
     each(epa_excess, ["agnostic"], R)),
    ("S", "",
     [lambda: epa_everywhere("nash", "agnostic", [REF]) and epa_everywhere("naive", "agnostic", [REF])]),
    ("S", "",
     [lambda: [n5("nash", b) < n5("agnostic", b) for b in R] == [True, False, False]]),
    ("S", "[[88]] [[97]] [[80]] [[53]] [[61]]",
     each(epa, ["fixed"], R) + each(epa, ["fixed"], R[:2], ["0.01"])),
    ("S", "",
     [lambda: epa("fixed", "PJM", "0.01") < 0 and max(epa("fixed", b, s) for b in R for s in RTS[2:]) < 0]),
    ("S", "[[10]] [[93]] [[75]]", each(epa, ["best cap"], R, ["0.05"])),
    ("S", "[[85]] [[99.6]]",
     [lambda k=k: min(epa(k, b, s) for b in R for s in RTS) for k in ("groups", "shade")]),
    ("S", "[[99]] [[67]] [[84]] [[97]] [[89]] [[92]]",
     [functools.partial(epa, "shade 2022", b, s) for s in RTS[1:3] for b in R]),
    ("S", "",
     [lambda: epa_everywhere("shade 2022", "fixed", RTS[1:])]),
    ("S", "[[11]] [[10]]",
     [lambda: epa("shade 2022", "ERCO"), lambda: epa("shade 2022", "PJM", "0.05")]),
    ("S", "",
     [lambda: epa_everywhere("nash", "fixed ours", RTS, ["cubic"])
      and epa_everywhere("nash", "shade ours", RTS, ["cubic"])]),
    ("S", "[[232]] [[54]] [[60]]",
     [lambda b=b, s=s: s * 100 * epa_own(b)["closed"]["epa"] for b, s in zip(R, (-1, -1, 1))]),
    ("S", "[[10]] [[14]] [[17]] [[25]]",
     [lambda: epa_load("added", REF)]
     + [lambda k=k: epa_load("added", "0.01", [k]) for k in ("nash", "shade", "fixed")]),
    ("S", "[[8]]",
     [lambda: max(epa_load("beyond", s) for s in RTS)]),
    ("S", "[[0.25]] [[1.03]] [[0.94]] [[1.44]]",
     [lambda f=f, ks=ks: f(epa_excess("nash", b, kind=k) for b in R for k in ks)
      for ks in (("quadratic", "quartic"), ("raw",)) for f in (min, max)]),
    ("S", "",
     [lambda: epa_everywhere("nash", "agnostic", RTS[:3]) and epa_everywhere("shade 2022", "fixed", RTS[1:])]),
    ("S", "[[20]]", [lambda: epa("fixed ours", "PJM", kind="raw")]),
    ("S", "",
     [lambda: [(b, s, k) for b in R for s in RTS for k in SMOOTHINGS if epa("fixed ours", b, s, k) > 0]
      == [("PJM", REF, "raw")]]),
    ("S", "[[85]]",
     [lambda: (min(epa("shade", b, s, k) for b in R for s in RTS for k in SMOOTHINGS
                   if (b, s, k) != ("ERCO", "0.05", "quartic")) - 0.5, 0.5)]),
    ("S", "",
     [lambda: epa("shade", "ERCO", "0.05", "quartic") < 50
      and L("N14")["table"]["quartic|0.05|ERCO"]["fall"] > 20]),
    ("S", "",
     [lambda: epa_everywhere("nash", "agnostic", [REF])]),
    # ---- what adopters report
    ("S", "[[337]] [[306]] [[524]] [[546]]",
     [functools.partial(half, k, "ERCO") for k in ("book_in", "book_out", "true_in", "true_out")]),
]


def ties_mean(rows):
    """Mean closure when operators break ties independently."""
    return statistics.mean(r["oracle_random"] if isinstance(r["oracle_random"], float)
                           else r["oracle_random"]["mean"] for r in rows)


def oracle_old():
    """Oracle and Nash ratios of the first oracle run, seed by seed."""
    out = []
    for s in ("0.0038", "0.0076", "0.0190"):
        v = r11(f"system@{s}")
        nash = [r["nash"]["ratio"] for r in v["rows"]]
        orac = [r["ratio"] for r in v["oracle_static"]["rows"]]
        out.append([dict(nash_=a, orac_=b) for a, b in zip(nash, orac)])
    return out


# ------------------------------------------------------------------ the check
MARK = re.compile(r"\[\[([^\[\]]+)\]\]")


def number(s):
    s = s.strip()
    if s.lower() in WORDS:
        return float(WORDS[s.lower()]), 0.5
    s = s.replace(",", "").replace("$", "")
    digits = len(s.split(".")[1]) if "." in s else 0
    return float(s), 0.5 * 10.0 ** -digits


def check(claim):
    """List of problems of one claim (empty if it holds)."""
    _, printed, values = claim
    bad = []
    marks = MARK.findall(printed)
    if not marks:
        try:
            ok = values[0]()
        except Exception as e:                       # a missing file or key is a failure too
            ok, _ = False, bad.append(f"{type(e).__name__}: {e}")
        return bad if ok else bad + ["statement is false"]
    if len(marks) != len(values):
        return bad + [f"{len(marks)} numbers, {len(values)} functions"]
    for m, f in zip(marks, values):
        try:
            v = f()
        except Exception as e:
            bad.append(f"[{m}] {type(e).__name__}: {e}")
            continue
        x, tol = number(m)
        if isinstance(v, tuple):
            v, tol = v
        if abs(v - x) > tol * (1 + 1e-6) + 1e-12:
            bad.append(f"[{m}] recomputed {v:.6g}")
    return bad


def label(k):
    c = CLAIMS[k]
    return f"entry {k + 1} ({c[0]}, line {c[2][0].__code__.co_firstlineno if hasattr(c[2][0], '__code__') else '?'})"


def test_every_claim():
    bad = [f"{label(k)}: {p}" for k, c in enumerate(CLAIMS) for p in check(c)]
    assert not bad, "\n".join(bad)


if __name__ == "__main__":
    n = problems = 0
    for k, cl in enumerate(CLAIMS):
        n += max(1, len(MARK.findall(cl[1])))
        for p in check(cl):
            problems += 1
            print(f"{label(k)}: {p}")
    print(f"{len(CLAIMS)} entries, {n} numbers and statements, {problems} problems")
    raise SystemExit(1 if problems else 0)
