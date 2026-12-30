r"""Every number that the paper and its supplement state in running text, recomputed
from the stored results.

CLAIMS holds triples (document, passage, values).  In the passage every number
under test stands in [[...]].  `values` lists one function per number.  The number
printed must equal the recomputed one at the printed precision.  Where the text
rounds more coarsely than its digits show, the function returns (value, tolerance).
A passage without [[...]] is a statement in words, and its function must be true.

The tables are not listed here, because scripts/make_tables.py writes them from the
same files.  The one exception is Table 2 of the paper, which is typed by hand.

If the two .tex files are found (../paper, or a folder given in PAPER_DIR), the test
also checks that each passage still stands there word for word.

Run:  python tests/test_claims.py        prints one line per failed number
      python -m pytest tests/test_claims.py
"""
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
from gh.instances import eta_profile, make_instance            # noqa: E402

RES = os.path.join(HERE, "..", "results")
PAPER = os.environ.get("PAPER_DIR", os.path.join(HERE, "..", "..", "paper"))
TEX = {"M": "main_submission.tex", "S": "supplement_submission.tex"}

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


def e3(rule, b=None, sd=False):
    t = L("E3")["table"][rule]
    return t["mean"] if b is None else t["sd" if sd else "per"][R.index(b)]


def exc(ratio):
    return 100.0 * (ratio - 1.0)


def r1b(b, key, rule="static"):
    return 100.0 * L(f"R1b_signal_error_shade_{b}")["results"][key][f"{rule}_closed"]["mean"]


FULL = ["production|netload|ols|full", "consumption_fixed|netload|ols|full",
        "consumption_gas|netload|ols|full", "consumption|demand|ols|full",
        "consumption|decomposed|ols|full", "consumption|netload_lag|ols|full",
        "consumption|netload_interchange|ols|full", "consumption|netload|ols_int|full",
        "consumption|netload|huber|full", "consumption|netload|theilsen|full",
        "consumption|netload|binlocal|full"]


def worst_other(b):
    return min(r1b(b, "spec:" + k) for k in FULL)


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


def r10(b, rule):
    r = L(f"R10_learning_dynamics_{b}")["results"]
    return 100.0 * (r["rules"][rule]["tail_mean"] - r["nash_ratio"])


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


def runs_random():
    return L("E10")["A"] + L("E10")["B"]


def small_step(r):
    return r["gamma"] <= 2 / r["n"] + 1e-12


def adversarial():
    return L("E10")["C"]


def line_rounds():
    return [r["line"]["rounds"] for r in L("R5_convergence_adversarial")["records"]]


def r17(key):
    return [s[key] for s in L("R17_misreport")["summary"]]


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


def spread_ratio(b):
    return (e1(b)["bound_max"] - 1) / r12(b, "nash", "bound_exante", "mean")


def c(x):
    return lambda: x


AG, NV, NE, TH, JI = ("Carbon-agnostic", "Naive forecast-taking", "Independent greedy",
                      "Threshold deferral", "Randomized jitter")
ST, SH, RE = "Static MEF signalling", "SHADE (ours)", "Responsive MEF"


def table2(label, rule, tail, last):
    """One row of the hand-typed Table 2."""
    p = " & ".join([label] + [r"$[[%.4f]]\pm[[%.4f]]$"] * 3) + " & [[%.4f]] & " + tail
    vals = []
    for b in R:
        vals += [functools.partial(e3, rule, b), functools.partial(e3, rule, b, True)]
    vals.append(functools.partial(e3, rule))
    shown = []
    for f in vals:
        shown.append(f())
    return "M", p % tuple(shown), vals + last


def gap(rule):
    return lambda: 100 * L("E3")["table"][rule]["gap"]


def gap_ci(rule, i):
    return lambda: 100 * L("E3")["table"][rule]["gap_ci"][i]


CLAIMS = [
    # ================================================================ the paper
    # ---- abstract
    ("M", r"with simulated flexible load at [[0.38]]\% of demand, the wedge is nearly the whole"
          r" gap: an exact marginal factor closes [[99.3]]--[[100]]\% of it.",
     [lambda: 100 * L("E3")["flex_share"], lambda: min(r1b(b, "truth") for b in R),
      lambda: max(r1b(b, "truth") for b in R)]),
    ("M", r"A [[1]]\% hourly error lowers closure to [[80]]\% in California",
     [c(100 * 0.01), lambda: r1b("CISO", "noise:0.01")]),
    ("M", r"the best fixed signal leaves [[4]]--[[5]]\% open",
     [lambda: 100 - max(r13b("best_closes")), lambda: 100 - min(r13b("best_closes"))]),
    # ---- introduction
    ("M", r"the average factor falls by $[[2.6]]\times$",
     [lambda: v23()["regions"]["CISO"]["aef_spread"]]),
    ("M", r"moves by only $[[1.29]]\times$. At [[11]]:00 they differ by $[[3.0]]\times$.",
     [lambda: v23()["regions"]["CISO"]["mef_spread"],
      lambda: max(range(24), key=lambda h: e1("CISO")["mef_h"][h] / e1("CISO")["aef_h"][h]),
      lambda: max(m / a for m, a in zip(e1("CISO")["mef_h"], e1("CISO")["aef_h"]))]),
    ("M", r"peaks at [[0.43]]--[[0.67]] in the hours operators target and moves by"
          r" [[10]]--[[17]]\% out of sample.",
     [lambda: min(e1(b)["eta_max"] for b in R), lambda: max(e1(b)["eta_max"] for b in R),
      lambda: 100 * min(abs(v18(b, "eta_max") / v18(b, "eta_max", "y2024") - 1) for b in R),
      lambda: 100 * max(abs(v18(b, "eta_max") / v18(b, "eta_max", "y2024") - 1) for b in R)]),
    ("M", r"moves by a factor of [[two]] to [[five]] or flips its sign",
     [lambda: v18("CISO", "beta_target") / v18("CISO", "beta_target", "y2024"),
      lambda: v18("PJM", "beta_target", "y2024") / v18("PJM", "beta_target")]),
    ("M", r"or flips its sign", [lambda: v18("ERCO", "beta_target") < 0]),
    ("M", r"The bar marks the $[[3.0]]\times$ ratio at [[11]]:00.",
     [lambda: max(m / a for m, a in zip(e1("CISO")["mef_h"], e1("CISO")["aef_h"])), c(11)]),
    # ---- model
    ("M", r"shifts the equilibrium's excess emissions by at most [[0.4]] percentage points",
     [lambda: max(abs(r6(b, s, "nash_identity") - r6(b, s, "nash_paper"))
                  for b in R for s in (REF, "0.0190"))]),
    ("M", r"With a delay penalty, publishing the marginal factor still closes at least [[97]]\% of the"
          r" gap between equilibrium and planner (supplement).",
     [lambda: 100 * min(v["summary"]["static_closes"][0] for b in R
                        for v in L(f"R7_deferral_penalty_{b}")["results"].values())]),
    # ---- bounds
    ("M", r"it allows an excess of [[163]]--[[356]]\% where we measure [[1.4]]--[[7.0]]\%.",
     [lambda: exc(min(e1(b)["bound_max"] for b in R)), lambda: exc(max(e1(b)["bound_max"] for b in R)),
      lambda: exc(min(e3(NE, b) for b in R)), lambda: exc(max(e3(NE, b) for b in R))]),
    ("M", r"is [[four]] to [[nine]] times tighter than Theorem~\ref{thm:poa} on our grids",
     [lambda: min(spread_ratio(b) for b in R), lambda: max(spread_ratio(b) for b in R)]),
    ("M", r"itself comes within a factor of [[1.2]] to [[2.4]] of the realized gap.",
     [lambda: min(r12(b, "nash", "lemma_rhs", "mean") / r12(b, "nash", "excess", "mean") for b in R),
      lambda: max(r12(b, "nash", "lemma_rhs", "mean") / r12(b, "nash", "excess", "mean") for b in R)]),
    ("M", r"when flexible load is [[0.38]]\% of demand, our reference share (means over [[20]] seeds).",
     [lambda: 100 * L("R12_spread_bound")["share"], lambda: L("R12_spread_bound")["seeds_nash"]]),
    ("M", r"perturbs the published marginal factor by 1\% hourly noise"
          r" (Section~\ref{sec:accuracy}, [[30]] runs per region).",
     [lambda: L("R12_spread_bound")["seeds_noise"] * L("R12_spread_bound")["noise_draws"]]),
    # ---- mechanism
    ("M", r"but the iteration converged on all [[69]] adversarial instances we built, in about"
          r" $[[12]]n$ rounds at the median.",
     [lambda: sum(r["status"] == "CONVERGED" for r in adversarial()),
      lambda: statistics.median(r["rounds"] / r["n"] for r in adversarial())]),
    ("M", r"needed [[6]]--[[37]] rounds on the same instances.",
     [lambda: min(line_rounds()), lambda: max(line_rounds())]),
    ("M", r"In [[48]] synthetic runs with strong congestion, the attack we tried cut that cost by"
          r" [[0.5]]--[[2.7]]\% on average, depending on $n$, and by [[4.5]]\% at most. It raised"
          r" total emissions by up to [[0.2]]\%.",
     [lambda: len(L("R17_misreport")["rows"]), lambda: min(r17("gain_settled_pct")),
      lambda: max(r17("gain_settled_pct")), lambda: max(r17("max_gain_settled_pct")),
      lambda: max(r17("max_social_change_pct"))]),
    # ---- calibration
    ("M", r"with [[4,393]] to [[4,417]] usable hours per region.",
     [lambda: min(e1(b)["n_hours"] for b in R), lambda: max(e1(b)["n_hours"] for b in R)]),
    ("M", r"because net imports cover [[16]]\% of CAISO's demand.",
     [lambda: 100 * v23()["caiso_net_import_share"]]),
    ("M", r"The largest $\eta_t$ is [[0.671]] in CAISO, [[0.492]] in ERCOT and [[0.429]] in PJM, so"
          r" Theorem~\ref{thm:poa} bounds the ratio by [[4.56]], [[2.95]] and [[2.63]].",
     [lambda b=b: e1(b)["eta_max"] for b in R] + [lambda b=b: e1(b)["bound_max"] for b in R]),
    ("M", r"The marginal factor exceeds the average one in all 24 hours of all three regions, even"
          r" at the lower end of its 95\% interval.",
     [lambda: min(v23()["regions"][b]["min_mef_lower_minus_aef"] for b in R) > 0]),
    ("M", r"Its estimate is negative in [[fourteen]] CAISO hours and [[three]] ERCOT hours",
     [lambda: e1("CISO")["n_beta_negative"], lambda: e1("ERCO")["n_beta_negative"]]),
    ("M", r"In CAISO deadlines put [[42]]\% of the equilibrium load into these hours",
     [lambda: 100 * v23()["certificates"]["load_in_negative_slope_hours"]["CISO"]]),
    ("M", r"while in ERCOT only the planner uses them.",
     [lambda: v23()["certificates"]["load_in_negative_slope_hours"]["ERCO"] < 1e-9
      and v23()["certificates"]["planner_load_in_negative_slope_hours"]["ERCO"] > 0.1]),
    ("M", r"cuts the equilibrium's excess from [[1.38]] to [[0.63]]\% in CAISO and from [[4.23]] to"
          r" [[3.95]]\% in ERCOT.",
     [lambda b=b, k=k: exc(L("V14")["regions"][b][k]["nash_over_planner"])
      for b in ("CISO", "ERCO") for k in ("clip", "drop")]),
    ("M", r"which a 5\% test rejects in [[17]] of [[24]] CAISO hours.",
     [lambda: L("E8")["restriction_test"]["CISO"]["n_rejected_at_5pct"],
      lambda: L("E8")["restriction_test"]["CISO"]["n_hours"]]),
    ("M", r"it raises the marginal factor by [[29]]\% in ERCOT and lowers it by [[16]]\% in PJM",
     [lambda: 100 * v22("ERCO")["mef_rel_change"], lambda: -100 * v22("PJM")["mef_rel_change"]]),
    ("M", r"it is too weak to use in CAISO", [lambda: not v22("CISO")["instrument_usable"]]),
    ("M", r"under [[twelve]] full-window specifications and [[eight]] subsamples per region.",
     [lambda: len(L("V17")["by_region"]["CISO"]["spec"]["cells"]),
      lambda: len(L("V17")["by_region"]["CISO"]["window"]["cells"])]),
    ("M", r"$\eta$ varies by [[13]]\% of its median in CAISO, [[46]]\% in ERCOT and [[24]]\% in PJM."
          r" The strength of congestion relative to the wedge varies by [[138]]\%, [[968]]\% and"
          r" [[92]]\%.",
     [lambda b=b: v17(b, "eta") for b in R] + [lambda b=b: v17(b, "kappa") for b in R]),
    ("M", r"There $\eta$ moves by [[10]]--[[17]]\%, while $\beta$ changes by a factor of [[2.3]] in"
          r" CAISO and [[4.8]] in PJM and turns negative in ERCOT.",
     [lambda: 100 * min(abs(v18(b, "eta_max") / v18(b, "eta_max", "y2024") - 1) for b in R),
      lambda: 100 * max(abs(v18(b, "eta_max") / v18(b, "eta_max", "y2024") - 1) for b in R),
      lambda: v18("CISO", "beta_target") / v18("CISO", "beta_target", "y2024"),
      lambda: v18("PJM", "beta_target", "y2024") / v18("PJM", "beta_target")]),
    ("M", r"$n=[[32]]$ operators with log-normal energy", [lambda: L("E3")["n"]]),
    ("M", r"Its total, [[0.38]]\% of regional demand", [lambda: 100 * L("E3")["flex_share"]]),
    ("M", r"datacenters used 4.4\% of U.S.\ electricity in 2023 and are projected to use 6.7--12\% by"
          r" 2028~\cite{shehabi2024lbnl}, so the reference share corresponds to about [[9]]\% of"
          r" datacenter energy being movable.",
     [lambda: 100 * 100 * L("E3")["flex_share"] / 4.4]),
    ("M", r"averages [[twenty]] seeds per region. The other experiments use [[three]] to [[eight]]"
          r" unless stated otherwise.", [lambda: L("E3")["seeds"], c(3), c(8)]),
    table2("Carbon-agnostic", AG, r"$[[4.4]]$ & $[[[2.6]], [[6.1]]]$",
           [gap(AG), gap_ci(AG, 0), gap_ci(AG, 1)]),
    table2("Naive forecast-taking", NV, r"$-[[18.5]]$ & $[-[[18.9]],-[[18.0]]]$",
           [lambda: -gap(NV)(), lambda: -gap_ci(NV, 0)(), lambda: -gap_ci(NV, 1)()]),
    table2("Nash equilibrium", NE, r"$[[0.0]]$", [gap(NE)]),
    table2("Threshold deferral", TH, r"$-[[45.2]]$ & $[-[[45.9]],-[[44.6]]]$",
           [lambda: -gap(TH)(), lambda: -gap_ci(TH, 0)(), lambda: -gap_ci(TH, 1)()]),
    table2("Randomized jitter", JI, r"$[[4.2]]$ & $[[[2.1]], [[6.2]]]$",
           [gap(JI), gap_ci(JI, 0), gap_ci(JI, 1)]),
    table2("Static MEF", ST, r"$[[99.9]]$ & $[[[99.9]], [[99.9]]]$",
           [gap(ST), gap_ci(ST, 0), gap_ci(ST, 1)]),
    ("M", r"\textbf{\shade{} (ours)} & $\mathbf{[[1.0000]]\pm[[0.0000]]}$ &"
          r" $\mathbf{[[1.0000]]\pm[[0.0000]]}$ & $\mathbf{[[1.0000]]\pm[[0.0000]]}$ &"
          r" \textbf{[[1.0000]]} & $\mathbf{[[100.0]]}$",
     [lambda b=b, s=s: e3(SH, b, s) for b in R for s in (False, True)] + [lambda: e3(SH), gap(SH)]),
    table2("Responsive MEF (full disclosure)", RE, r"$[[100.0]]$", [gap(RE)]),
    # ---- results: what closes the gap
    ("M", r"emits [[4.2]]\% more than the planner on average, which is no better than ignoring"
          r" carbon altogether ([[1.0419]] against [[1.0401]], Table~\ref{tab:main}).",
     [lambda: exc(e3(NE)), lambda: e3(NE), lambda: e3(AG)]),
    ("M", r"Carbon awareness helps in CAISO and hurts in ERCOT and PJM.",
     [lambda: [e3(NE, b) < e3(AG, b) for b in R] == [True, False, False]]),
    ("M", r"does worse than the equilibrium on average ([[1.0496]]), and threshold deferral does worst"
          r" ([[1.0609]]).", [lambda: e3(NV), lambda: e3(TH)]),
    ("M", r"the naive rule reports savings of [[56]], [[90]] and [[42]] tonnes of CO$_2$ per day in"
          r" CAISO, ERCOT and PJM. Counted at the margin, it saves [[15]] tonnes in CAISO and adds"
          r" [[26]] and [[156]] in the others.",
     [lambda b=b: saving(b, "reported") for b in R]
     + [lambda: saving("CISO", "true"), lambda: -saving("ERCO", "true"),
        lambda: -saving("PJM", "true")]),
    ("M", r"Static MEF signaling closes [[99.9]]\% of the gap.", [gap(ST)]),
    ("M", r"with $\kappa$ between [[0.007]] and [[0.052]].",
     [lambda: min(e1(b)["kappa"] for b in R), lambda: max(e1(b)["kappa"] for b in R)]),
    ("M", r"Even with three operators instead of thirty-two, congestion is less than 0.1\% of"
          r" the gap.", [lambda: max(r2(b, 3, "strategic_share") for b in R) < 0.001]),
    ("M", r"the equilibrium's excess is [[0.5]]--[[4.0]]\% in CAISO, [[3.1]]--[[5.0]]\% in ERCOT and"
          r" [[4.1]]--[[8.8]]\% in PJM, and the exact static factor closes at least [[94.9]]\% of it.",
     [lambda b=b, f=f: exc(f(s["nash"]["mean"] for s in r3_ref(b).values()))
      for b in R for f in (min, max)]
     + [lambda: 100 * min(s["tests"]["static_gap_closed_mean"][0]
                          for b in R for s in r3_ref(b).values())]),
    ("M", r"It beats the equilibrium on all six seeds in none of [[six]] CAISO specifications, [[two]]"
          r" of [[four]] in ERCOT and [[four]] of [[six]] in PJM.",
     [lambda: len(distinct("CISO")), lambda: agnostic_wins("ERCO"), lambda: len(distinct("ERCO")),
      lambda: agnostic_wins("PJM"), lambda: len(distinct("PJM"))]),
    ("M", r"in none of six CAISO specifications", [lambda: agnostic_wins("CISO") == 0]),
    ("M", r"fictitious play settles on the equilibrium, although simultaneous best responses to"
          r" yesterday keep overshooting in CAISO and PJM.",
     [lambda: max(abs(r10(b, "fictitious")) for b in R) < 0.001
      and [r10(b, "simultaneous") > 0.1 for b in R] == [True, False, True]]),
    # ---- accuracy
    ("M", r"In CAISO an error of [[1]]\% lowers closure from [[99.3]]\% to [[80.0]]\%. At 3\% it is"
          r" down to [[21.9]]\%, and at 5\% the corrected signal does worse than the average factor it"
          r" replaced.",
     [c(1), lambda: r1b("CISO", "truth"), lambda: r1b("CISO", "noise:0.01"),
      lambda: r1b("CISO", "noise:0.03")]),
    ("M", r"at 5\% the corrected signal does worse than the average factor it replaced",
     [lambda: r1b("CISO", "noise:0.05") < 0]),
    ("M", r"yet they too lose [[31]]--[[39]]\% of the benefit at 5\%.",
     [lambda: 100 - r1b("PJM", "noise:0.05"), lambda: 100 - r1b("ERCO", "noise:0.05")]),
    ("M", r"the gap is [[5.6]], [[22.2]] and [[35.4]]~kg per flexible MWh in CAISO, ERCOT and PJM.",
     [lambda b=b: r12(b, "nash", "gap_per_MWh", "mean") for b in R]),
    ("M", r"a tenth of the gap, which is [[0.1]]--[[0.7]]\% of the mean marginal factor. Our own"
          r" hourly estimates have a standard error of [[1.5]]--[[2.4]]\% in the median hour",
     [lambda: 100 * min(0.1 * r12(b, "nash", "gap_per_MWh", "mean")
                        / v23()["regions"][b]["mef_mean"] for b in R),
      lambda: 100 * max(0.1 * r12(b, "nash", "gap_per_MWh", "mean")
                        / v23()["regions"][b]["mef_mean"] for b in R),
      lambda: 100 * min(v23()["regions"][b]["mef_rel_se_median"] for b in R),
      lambda: 100 * max(v23()["regions"][b]["mef_rel_se_median"] for b in R)]),
    ("M", r"The least favorable of our [[eleven]] other full-window estimates closes $-[[142]]\%$,"
          r" [[26]]\% and [[56]]\% of the gap.",
     [lambda: len(FULL), lambda: -worst_other("CISO"), lambda: worst_other("ERCO"),
      lambda: worst_other("PJM")]),
    ("M", r"differ from our hourly shape by [[5.7]]--[[6.8]]\%, closes $-[[93]]\%$, [[7]]\% and"
          r" [[36]]\% of the gap.",
     [lambda: 100 * min(cambium_cmp(b, "demeaned_dev_rel") for b in R),
      lambda: 100 * max(cambium_cmp(b, "demeaned_dev_rel") for b in R),
      lambda: -cambium("CISO", "srmer_dst"), lambda: cambium("ERCO", "srmer_dst"),
      lambda: cambium("PJM", "srmer_dst")]),
    # ---- thresholds
    ("M", r"the deployment threshold lies at [[1.16]]\% of demand in CAISO, [[1.87]]\% in PJM and"
          r" [[3.68]]\% in ERCOT, [[three]] to [[ten]] times the reference share",
     [lambda: 100 * dense("CISO")["median"], lambda: 100 * dense("PJM")["median"],
      lambda: 100 * dense("ERCO")["median"],
      lambda: dense("CISO")["median"] / float(REF), lambda: dense("ERCO")["median"] / float(REF)]),
    ("M", r"Averaged over seeds, the strategic share of the gap stays below 17\% up to a flexible"
          r" share of 20\%",
     [lambda: max(m["strategic_share"] for b in R for m in L("E9")["dense"][b]["mean_curve"]) < 0.17]),
    ("M", r"at shares between [[0.33]]\% and [[4.13]]\%",
     [lambda: min(all_cells("static05")), lambda: max(all_cells("static05"))]),
    ("M", r"The deployment threshold is crossed in every case",
     [lambda: all(all(v["thresholds_by_seed"]["static05"]) for v in L("E9")["propagation"].values())]),
    ("M", r"The strategic threshold is crossed in [[four]] cases: with own generation only in CAISO"
          r" ([[0.70]]--[[0.95]]\%) and PJM ([[4.36]]--[[5.45]]\%), with demand, wind and solar apart in"
          r" CAISO ([[2.49]]--[[3.02]]\%), and with one factor per tercile in PJM"
          r" ([[11.0]]--[[15.0]]\%).",
     [lambda: sum(any(v["thresholds_by_seed"]["strat"]) for v in L("E9")["propagation"].values())]
     + [lambda b=b, k=k, f=f: f(cells(b, k, "strat"))
        for b, k in (("CISO", FULL[0]), ("PJM", FULL[0]), ("CISO", FULL[4]), ("PJM", FULL[10]))
        for f in (min, max)]),
    ("M", r"For CAISO this means that [[four]] estimates put the strategic threshold beyond a flexible"
          r" share of 20\%, and [[two]] put it between [[0.7]]\% and [[3.0]]\%.",
     [lambda: sum(not any(v["thresholds_by_seed"]["strat"])
                  for k, v in L("E9")["propagation"].items() if k.startswith("CISO")),
      lambda: sum(any(v["thresholds_by_seed"]["strat"])
                  for k, v in L("E9")["propagation"].items() if k.startswith("CISO")),
      lambda: min(cells("CISO", FULL[0], "strat")), lambda: max(cells("CISO", FULL[4], "strat"))]),
    ("M", r"the median deployment threshold is [[3.4]]\% in CAISO and [[1.9]]\% in PJM, ERCOT crosses"
          r" in [[two]] of [[four]] clock alignments only ([[5.2]]\% and [[19.7]]\%), and [[three]] of the twelve cases"
          r" reach the strategic threshold, at [[7]]--[[12]]\%.",
     [lambda: 100 * trace("CISO")["static_median"], lambda: 100 * trace("PJM")["static_median"],
      lambda: len(trace("ERCO")["static"]), lambda: max(len(trace(b)["static"]) for b in R),
      lambda: 100 * min(trace("ERCO")["static"]),
      lambda: 100 * max(trace("ERCO")["static"]),
      lambda: sum(len(trace(b)["strategic"]) for b in R),
      lambda: 100 * min(x for b in R for x in trace(b)["strategic"]),
      lambda: 100 * max(x for b in R for x in trace(b)["strategic"])]),
    ("M", r"ERCOT stays below 1.2\%.",
     [lambda: max(m["strategic_share"] for m in L("E9")["dense"]["ERCO"]["mean_curve"]) < 0.012]),
    # ---- curtailment
    ("M", r"On each of [[183]] days", [lambda: L("R11_measured_cliff")["days"]]),
    ("M", r"CAISO calls this System curtailment. It occurs on [[32]]--[[50]]\% of days in the midday hours.",
     [lambda: min(curtailed("system")), lambda: max(curtailed("system"))]),
    ("M", r"the equilibrium's excess rises from [[1.4]]\% to [[3.5]]\%, and the marginal factor that"
          r" closed [[99.3]]\% of the gap now closes [[84.7]]\%",
     [lambda: exc(r11("system@0.0038")["summary"]["smooth_reference"]["nash"][0]),
      lambda: exc(r11("system@0.0038")["summary"]["nash"]["ratio"][0]),
      lambda: 100 * r11("system@0.0038")["summary"]["smooth_reference"]["static_E1_closes"][0],
      lambda: cliff("system@0.0038", "static_E1")]),
    ("M", r"The expected marginal factor at zero flexible load, $G(0)$, closes [[39.2]]\%",
     [lambda: cliff("system@0.0038", "static_cliff")]),
    ("M", r"$G(y^\star)$, closes only [[45.8]]\%.", [lambda: cliff("system@0.0038", "oracle")]),
    ("M", r"the best common signal closes [[94.9]]--[[96.2]]\% of the gap",
     [lambda: min(r13b("best_closes")), lambda: max(r13b("best_closes"))]),
    ("M", r"already reaches [[92.1]]\% at the reference share. It is only as good as the slope it is"
          r" given, though: at a share of 1.9\% it falls behind the marginal factor, with [[80.7]]\%"
          r" against [[87.9]]\%.",
     [lambda: cliff("system@0.0038", "smooth_planner"), lambda: cliff("system@0.0190", "smooth_planner"),
      lambda: cliff("system@0.0190", "static_E1")]),
    ("M", r"raises the excess to [[15.6]]\% and lowers every closure at the reference share.",
     [lambda: exc(r11("system+local@0.0038")["summary"]["nash"]["ratio"][0])]),
    ("M", r"lowers every closure at the reference share",
     [lambda: all(cliff("system+local@0.0038", k) < cliff("system@0.0038", k)
                  for k in ("static_E1", "static_cliff", "oracle", "smooth_planner"))]),
    ("M", r"January--May 2025 had twice the System curtailment of all 2024.",
     [lambda: 1.9 < v23()["curtailment_TWh_2025_jan_may"]["system"]
      / v23()["curtailment_TWh_2024"]["system"] < 2.1]),
    ("M", r"the marginal factor estimated in 2024 closes [[54.1]]\% and \shade{} [[60.8]]\%.",
     [lambda: r14("fixed|system@0.0038", "static_E1"),
      lambda: r14("fixed|system@0.0038", "smooth_planner")]),
    ("M", r"over [[40]] sampled days, the day-ahead $G(0)$ does worse than the equilibrium.",
     [lambda: L("R15_dayahead")["days_per_seed"]]),
    ("M", r"the day-ahead $G(0)$ does worse than the equilibrium.",
     [lambda: all(v["closes"]["dayahead_zero"][0] < 0 for v in L("R15_dayahead")["results"].values())]),
    # ---- conclusion
    ("M", r"one with a 1\% hourly error would remove [[80]]--[[99]]\% of it.",
     [lambda: min(r1b(b, "noise:0.01") for b in R), lambda: max(r1b(b, "noise:0.01") for b in R)]),

    # ============================================================ the supplement
    # ---- S1 proofs
    ("S", r"Among [[360]] two-slot instances built to be adversarial (synthetic), the worst ratio was"
          r" [[6.53]] where the theorem allows [[10]]. This is [[98]]\% of the accounting factor alone",
     [lambda: L("V20")["adversarial"]["n"], lambda: L("V20")["adversarial"]["best"]["poa"],
      lambda: L("V20")["adversarial"]["best"]["bound"],
      lambda: 100 * L("V20")["adversarial"]["best"]["poa"]
      * (1 - L("V20")["adversarial"]["best"]["eta_active"])]),
    # 54 instances in V13, and 150 more with a kink in tests/test_theorems.py (T4)
    ("S", r"The bound was never violated on [[204]] synthetic instances",
     [lambda: len(L("V13")["rows"]) + 150 if L("V13")["violations"] == 0 else -1]),
    ("S", r"[[20,000]] draws). (a)~Interior equilibrium: cost rises as \eqref{eq:noise} predicts"
          r" (fitted coefficient [[0.0555]], predicted [[0.0554]])",
     [lambda: L("V2")["config"]["draws"], lambda: L("V2")["scalars"]["InteriorC2"],
      lambda: L("V2")["scalars"]["InteriorC2Pred"]]),
    ("S", r"The bound held on all of them and on [[400]] random instances.",
     [lambda: L("V20")["random"]["n"]]),
    ("S", r"The bound held on all of them",
     [lambda: L("V20")["random"]["violations"] == 0 and L("V20")["adversarial"]["frac_max"] < 1]),
    ("S", r"goes from [[1.0138]] to [[1.0119]] in CAISO, from [[1.0423]] to [[1.0412]] in ERCOT, and"
          r" from [[1.0696]] to [[1.0795]] in PJM.",
     [lambda b=b, k=k: L("V20")["calibrated"][b][k] for b in R for k in ("poa", "poa_accounting_only")]),
    ("S", r"Without congestion the gap would thus be [[14]]\% smaller in CAISO and [[3]]\%"
          r" smaller in ERCOT. In PJM it would be [[14]]\% larger,",
     [lambda b=b, g=g: g * 100 * (exc(L("V20")["calibrated"][b]["poa_accounting_only"])
                                  / exc(L("V20")["calibrated"][b]["poa"]) - 1)
      for b, g in zip(R, (-1, -1, 1))]),
    ("S", r"One gigawatt is about [[1]]\% of PJM's mean load, and our deployment threshold there"
          r" is [[1.9]]\%.",
     [lambda: 2400 / e1("PJM")["load_GWh_d"], lambda: 100 * dense("PJM")["median"]]),
    ("S", r"Its excess moves from [[1.40]] to [[1.15]]\% in CAISO, from [[4.32]] to [[4.29]]\% in ERCOT"
          r" and from [[6.96]] to [[7.00]]\% in PJM (reference share, eight seeds). With 1.9\% of"
          r" demand flexible it moves from [[1.55]] to [[1.14]]\%, from [[4.26]] to [[4.47]]\% and from"
          r" [[4.86]] to [[4.96]]\%.",
     [lambda b=b, s=s, k=k: r6(b, s, k) for s in (REF, "0.0190") for b in R
      for k in ("nash_paper", "nash_identity")]),
    ("S", r"$\Gamma/E$ is [[5.6]], [[22.2]] and [[35.4]]~kg per flexible MWh in CAISO, ERCOT and PJM.",
     [lambda b=b: r12(b, "nash", "gap_per_MWh", "mean") for b in R]),
    ("S", r"within [[0.56]], [[2.2]] and [[3.5]]~g/kWh",
     [lambda b=b: 0.1 * r12(b, "nash", "gap_per_MWh", "mean") for b in R]),
    ("S", r"where the measured closure is [[48]] and [[22]]\%.",
     [lambda: 100 * r12("CISO", "static_noise", "0.02", "closed", "mean"),
      lambda: 100 * r12("CISO", "static_noise", "0.03", "closed", "mean")]),
    ("S", r"With errors of 1\% the guarantee says something in all three regions. At 2 and 3\% it is"
          r" still positive in ERCOT and PJM but empty in CAISO",
     [lambda: all(r12(b, "static_noise", "0.01", "closed_lb_lemma", "mean") > 0 for b in R)
      and all(r12(b, "static_noise", s, "closed_lb_lemma", "mean") > 0
              for b in ("ERCO", "PJM") for s in ("0.02", "0.03"))
      and all(r12("CISO", "static_noise", s, "closed_lb_lemma", "mean") < 0 for s in ("0.02", "0.03"))]),
    # ---- S2 mechanism
    ("S", r"for $T=24$ in double precision makes [[384]] bytes", [c(2 * 24 * 8)]),
    ("S", r"only [[10]]--[[16]]\% of all pairs $(i,t)$ are interior",
     [lambda: 100 * min(r["interior_fraction"] for r in runs_random()
                        if r.get("interior_fraction") and 4 <= r["n"] <= 32),
      lambda: 100 * max(r["interior_fraction"] for r in runs_random()
                        if r.get("interior_fraction") and 4 <= r["n"] <= 32)]),
    ("S", r"This is what [[79]] runs on random instances show", [lambda: len(runs_random())]),
    ("S", r"With $\gamma\le2/n$, [[21]] of [[22]] runs met the stopping rule, and the last one was at"
          r" the optimum when it reached the cap of [[4,000]] rounds.",
     [lambda: sum(small_step(r) and r["status"] == "CONVERGED" for r in runs_random()),
      lambda: sum(small_step(r) for r in runs_random()),
      lambda: next(r["rounds"] for r in runs_random()
                   if small_step(r) and r["status"] != "CONVERGED")]),
    ("S", r"With larger steps [[38]] of [[57]] did. In [[ten]] others, all with $\gamma>2$",
     [lambda: sum(not small_step(r) and r["status"] == "CONVERGED" for r in runs_random()),
      lambda: sum(not small_step(r) for r in runs_random()),
      lambda: sum(not small_step(r) and r["status"] == "CAP_NEAR_OPT" and r["gamma"] > 2
                  and abs(r["ratio"] - 1) < 1e-12 for r in runs_random())]),
    ("S", r"The remaining [[nine]] are the runs with [[64]] operators and $\gamma\ge4/(n+2)$.",
     [lambda: sum(r["status"] == "SLOW" for r in runs_random()),
      lambda: min(r["n"] for r in runs_random() if r["status"] == "SLOW")]),
    ("S", r"The remaining nine are the runs with 64 operators and $\gamma\ge4/(n+2)$. They cycle, at"
          r" costs between $10^{-5}$ and $4\times10^{-4}$ above the optimum in relative terms",
     [lambda: {(r["n"], r["gamma"]) for r in runs_random() if r["status"] == "SLOW"}
      == {(r["n"], r["gamma"]) for r in runs_random() if r["n"] == 64 and r["gamma"] >= 4 / 66 - 1e-9}
      and 0.9e-5 < min(r["ratio"] - 1 for r in runs_random() if r["status"] == "SLOW")
      and max(r["ratio"] - 1 for r in runs_random() if r["status"] == "SLOW") < 4.5e-4]),
    ("S", r"A second suite of [[69]] instances was built to break the method at that step.",
     [lambda: len(adversarial())]),
    ("S", r"All 69 converged, after $[[12]]n$ rounds at the median and after [[1,462]] at most.",
     [lambda: statistics.median(r["rounds"] / r["n"] for r in adversarial()),
      lambda: max(r["rounds"] for r in adversarial())]),
    ("S", r"[[Twelve]] random starting points on one further instance led to the same total load.",
     [lambda: L("E10")["C_init"]["n_starts"]]),
    ("S", r"random starting points on one further instance led to the same total load.",
     [lambda: L("E10")["C_init"]["aggregate_spread_rel"] < 1e-9]),
    ("S", r"On the [[69]] adversarial instances the line search needed [[6]] to [[37]] rounds.",
     [lambda: len(line_rounds()), lambda: min(line_rounds()), lambda: max(line_rounds())]),
    ("S", r"The lie pays in [[45]] of the [[48]] runs. Averaged over the instances of a market size"
          r" the gain is [[0.5]]--[[2.7]]\%",
     [lambda: sum(r["gain_settled_pct"] > 0 for r in L("R17_misreport")["rows"]),
      lambda: len(L("R17_misreport")["rows"]), lambda: min(r17("gain_settled_pct")),
      lambda: max(r17("gain_settled_pct"))]),
    ("S", r"It gains [[3.5]]--[[4.4]]\% at every market size",
     [lambda: min(r17("gain_adder_attack_unsettled_pct")),
      lambda: max(r17("gain_adder_attack_unsettled_pct"))]),
    ("S", r"$\epsilon_{\mathrm{dp}}=2$ and the [[87]] rounds needed there, that factor is~[[44]].",
     [lambda: L("V7")["scalars"]["KAtN32"], lambda: L("V7")["scalars"]["KAtN32"] * 32 / (32 * 2)]),
    # ---- S3 noise
    ("S", r"it closes [[4]]\% of the gap", [gap(JI)]),
    ("S", r"predicted [[0.0554]]", [c(16 / 17 ** 2 * (1 - 2 * 0.25) * 2)]),
    ("S", r"Jitter adds [[0.07]] points of excess in CAISO and removes [[0.3]] in ERCOT and PJM.",
     [lambda: 100 * (e3(JI, "CISO") - e3(NE, "CISO")), lambda: 100 * (e3(NE, "ERCO") - e3(JI, "ERCO"))]),
    ("S", r"removes [[0.3]] in ERCOT and PJM.", [lambda: 100 * (e3(NE, "PJM") - e3(JI, "PJM"))]),
    # ---- S4 calibration
    ("S", r"lowers $\eta$ from [[0.71]] to [[0.62]] in CAISO and from [[0.44]] to [[0.41]] in PJM,"
          r" and leaves it at [[0.49]] in ERCOT.",
     [lambda b=b, k=k: L("E1")["eta_max_vs_gas_factor"][b][k] for b in ("CISO", "PJM") for k in (0, 3)]
     + [lambda: max(L("E1")["eta_max_vs_gas_factor"]["ERCO"])]),
    ("S", r"Moving the gas factor from [[370]] to [[550]]~g/kWh",
     [c(370), c(550)]),
    ("S", r"$\eta$ lies between [[0.26]] and [[0.72]].",
     [lambda f=f: f([L("E8")["cells"][f"{b}|{k}"]["eta_max"] for b in R for k in FULL + [PREF]]
                    + [v22(b)["eta_iv"] for b in ("ERCO", "PJM")]) for f in (min, max)]),
    ("S", r"It changes by a factor of up to five from one year to the next, and in ERCOT it changes sign.",
     [lambda: v18("ERCO", "beta_target") < 0 < v18("ERCO", "beta_target", "y2024")
      and 4.5 < max(max(q, 1 / q) for q in (v18(b, "beta_target") / v18(b, "beta_target", "y2024")
                                            for b in ("CISO", "PJM"))) < 5]),
    ("S", r"On average [[56]]\% of an operator's energy is due before its own mean arrival hour.",
     [lambda: 100 * v23()["due_before_arrival"]["mean"]]),
    ("S", r"In the PJM equilibria the hour that attains [[0.429]] carries no load. The largest"
          r" $\eta_t$ over the hours in use is [[0.417]] there, which would tighten the bound from"
          r" [[2.63]] to [[2.57]].",
     [lambda: e1("PJM")["eta_max"], lambda: L("E3")["active_eta"]["PJM"],
      lambda: e1("PJM")["bound_max"], lambda: 1.5 / (1 - L("E3")["active_eta"]["PJM"])]),
    ("S", r"with a spread of $[[1.10]]\times$ over the day against $[[1.29]]\times$ for the marginal"
          r" one.", [lambda: v23()["regions"]["PJM"]["aef_spread"],
                     lambda: v23()["regions"]["PJM"]["mef_spread"]]),
    ("S", r"by [[43]]\% of its median in CAISO, but $\eta$ moves by [[13]]\% only",
     [lambda: spec12("CISO", "mef_target"), lambda: spec12("CISO", "eta_max")]),
    ("S", r"Regressing on demand alone lowers $\eta$ to [[0.280]] there, but that regression explains"
          r" [[8]]\% of the variation in emissions (median $R^2$), against [[97]]\% for net load.",
     [lambda: L("E8")["cells"]["ERCO|consumption|demand|ols|full"]["eta_max"],
      lambda: 100 * L("E8")["cells"]["ERCO|consumption|demand|ols|full"]["r2_median"],
      lambda: 100 * L("E8")["cells"][f"ERCO|{PREF}"]["r2_median"]]),
    ("S", r"the average factor of the target hours is [[326]]~g/kWh instead of [[130]], and $\eta$"
          r" falls to [[0.234]].",
     [lambda: L("E8")["cells"]["CISO|consumption|netload|ols|lowvre"]["aef_target"],
      lambda: L("E8")["cells"][f"CISO|{PREF}"]["aef_target"],
      lambda: L("E8")["cells"]["CISO|consumption|netload|ols|lowvre"]["eta_max"]]),
    ("S", r"leaves [[3]]--[[5]]\% of the estimated factor",
     [lambda: 100 * min(L("E8")["placebo"][b]["permuted_ratio"] for b in R),
      lambda: 100 * max(L("E8")["placebo"][b]["permuted_ratio"] for b in R)]),
    ("S", r"leaves, in absolute value, [[2.5]]\% in CAISO, [[9.9]]\% in PJM and [[19.3]]\% in ERCOT.",
     [lambda b=b: 100 * L("E8")["placebo"][b]["lead_ratio"] for b in ("CISO", "PJM", "ERCO")]),
    ("S", r"a 5\% test rejects this in [[17]] of [[24]] hours in CAISO, [[5]] in ERCOT and [[9]] in"
          r" PJM. Relative to the demand coefficient, the median gap to the wind coefficient is"
          r" [[15]]\%, [[2]]\% and [[12]]\%, and the gap to the solar coefficient [[16]]\%, [[27]]\%"
          r" and [[35]]\%.",
     [lambda: L("E8")["restriction_test"]["CISO"]["n_rejected_at_5pct"], c(24),
      lambda: L("E8")["restriction_test"]["ERCO"]["n_rejected_at_5pct"],
      lambda: L("E8")["restriction_test"]["PJM"]["n_rejected_at_5pct"]]
     + [lambda b=b, q=q: 100 * L("E8")["restriction_test"][b][f"median_rel_gap_{q}"]
        for q in ("wind", "solar") for b in R]),
    ("S", r"Without it $\eta$ is [[0.663]], [[0.505]] and [[0.443]],"
          r" with it [[0.671]], [[0.492]] and [[0.429]].",
     [lambda b=b: L("E8")["cells"][f"{b}|consumption|decomposed|ols|full"]["eta_max"] for b in R]
     + [lambda b=b: e1(b)["eta_max"] for b in R]),
    ("S", r"$\eta$ rises by [[10]]\% in CAISO and [[17]]\% in ERCOT and falls by [[11]]\% in PJM.",
     [lambda: 100 * (v18("CISO", "eta_max") / v18("CISO", "eta_max", "y2024") - 1),
      lambda: 100 * (v18("ERCO", "eta_max") / v18("ERCO", "eta_max", "y2024") - 1),
      lambda: 100 * (1 - v18("PJM", "eta_max") / v18("PJM", "eta_max", "y2024"))]),
    ("S", r"The slope more than doubles in CAISO, falls to a fifth in PJM, and turns negative in ERCOT.",
     [lambda: v18("CISO", "beta_target") > 2 * v18("CISO", "beta_target", "y2024")
      and 0.19 < v18("PJM", "beta_target") / v18("PJM", "beta_target", "y2024") < 0.22
      and v18("ERCO", "beta_target") < 0]),
    ("S", r"The instrument has no power in CAISO ($F=[[0.5]]$). In ERCOT it raises the marginal factor"
          r" from [[540]] to [[695]]~g/kWh and in PJM it lowers it from [[538]] to [[453]].",
     [lambda: v22("CISO")["first_stage_F_pooled"], lambda: v22("ERCO")["mef_ols"],
      lambda: v22("ERCO")["mef_iv"], lambda: v22("PJM")["mef_ols"], lambda: v22("PJM")["mef_iv"]]),
    ("S", r"rejects exogeneity in both ($t=-[[6.5]]$ and $[[2.5]]$). The implied $\eta$ is [[0.584]]"
          r" in ERCOT, with a 95\% interval of [[0.532]]--[[0.625]], and [[0.264]] in PJM, with"
          r" [[0.142]]--[[0.356]].",
     [lambda: abs(v22("ERCO")["dwh_t"]), lambda: abs(v22("PJM")["dwh_t"]),
      lambda: v22("ERCO")["eta_iv"], lambda: v22("ERCO")["eta_iv_ci95"][0],
      lambda: v22("ERCO")["eta_iv_ci95"][1], lambda: v22("PJM")["eta_iv"],
      lambda: v22("PJM")["eta_iv_ci95"][0], lambda: v22("PJM")["eta_iv_ci95"][1]]),
    ("S", r"The slope estimate is negative in [[fourteen]] CAISO hours, from [[18]]:00 to [[8]]:00, and"
          r" in [[three]] ERCOT hours, from [[18]]:00 to [[21]]:00.",
     [lambda: e1("CISO")["n_beta_negative"],
      lambda: min(h for h in range(12, 24) if e1("CISO")["beta_h"][h] < 0),
      lambda: 1 + max(h for h in range(12) if e1("CISO")["beta_h"][h] < 0),
      lambda: e1("ERCO")["n_beta_negative"],
      lambda: min(h for h in range(24) if e1("ERCO")["beta_h"][h] < 0),
      lambda: 1 + max(h for h in range(24) if e1("ERCO")["beta_h"][h] < 0)]),
    ("S", r"In CAISO, deadlines put [[42]]\% of the equilibrium's load into these hours",
     [lambda: 100 * v23()["certificates"]["load_in_negative_slope_hours"]["CISO"]]),
    ("S", r"about as much of the planner's. In ERCOT the equilibrium leaves them empty, and the planner"
          r" places a fifth of the load there.",
     [lambda: abs(v23()["certificates"]["planner_load_in_negative_slope_hours"]["CISO"]
                  - v23()["certificates"]["load_in_negative_slope_hours"]["CISO"]) < 0.02
      and v23()["certificates"]["load_in_negative_slope_hours"]["ERCO"] < 1e-9
      and 0.17 < v23()["certificates"]["planner_load_in_negative_slope_hours"]["ERCO"] < 0.24]),
    ("S", r"lowers the equilibrium's excess from [[1.38]] to [[0.63]]\% in CAISO and from [[4.23]] to"
          r" [[3.95]]\% in ERCOT",
     [lambda b=b, k=k: exc(L("V14")["regions"][b][k]["nash_over_planner"])
      for b in ("CISO", "ERCO") for k in ("clip", "drop")]),
    # ---- S5 workloads, rules, solvers
    ("S", r"contains [[5,248]] subscriptions with delay-insensitive virtual machines. The [[32]] largest"
          r" become our operators, and the largest of them holds [[4.5]]\% of the core-hours.",
     [lambda: L("E11")["trace"]["n_subscriptions_flexible"], lambda: L("E11")["n"],
      lambda: 100 * L("E11")["trace"]["size_distribution"]["largest_share_of_flexible_core_hours"]]),
    ("S", r"[[64.0]]\% of virtual machines run for an hour or less, against [[63.6]]\% in the published"
          r" statistics.",
     [lambda: L("E11")["trace"]["parse_validation"]["our_frac_vms_le_1h_pct"],
      lambda: L("E11")["trace"]["parse_validation"]["published_frac_vms_le_1h_pct"]]),
    ("S", r"[[75]]\% span the whole observation window.",
     [lambda: 100 * L("E11")["trace"]["censoring"]["frac_flexible_spanning_whole_window"]]),
    ("S", r"Carbon-aware equilibria lose [[1.2]]--[[6.1]]\%",
     [lambda: exc(min(L("E11")["A_main"][b]["mean"]["nash"] for b in R)),
      lambda: exc(max(L("E11")["A_main"][b]["mean"]["nash"] for b in R))]),
    ("S", r"running jobs on arrival beats the equilibrium in ERCOT and PJM but not in CAISO.",
     [lambda: [L("E11")["A_main"][b]["mean"]["agnostic"] < L("E11")["A_main"][b]["mean"]["nash"]
               for b in R] == [False, True, True]]),
    ("S", r"at the median after [[511]] rounds", [lambda: L("E3")["shade_rounds_median"]]),
    ("S", r"In all [[60]] runs this left some operator without a feasible plan",
     [lambda: L("E3")["table"]["Proportional cap"]["infeasible"]]),
    ("S", r"On the [[60]] instances of Table~\ref{M-tab:main} it is below $10^{-15}$ of the cost, and no"
          r" operator could gain more than $2\times10^{-11}$ of the cost",
     [lambda: v23()["certificates"]["n"]]),
    ("S", r"it is below $10^{-15}$ of the cost, and no operator could gain more than $2\times10^{-11}$",
     [lambda: v23()["certificates"]["planner_gap_max"] < 1e-15
      and v23()["certificates"]["nash_gain_max"] < 2e-11]),
    # ---- S6 further results
    ("S", r"at 1.9\% of demand the unnoticed increase in PJM reaches [[2,200]] tonnes per day.",
     [lambda: (-saving("PJM", "true", "0.0190"), 50)]),
    ("S", r"In ERCOT and PJM the naive rule shows its operators a saving at every share while it raises"
          r" emissions",
     [lambda: all(saving(b, "reported", s) > 0 > saving(b, "true", s)
                  for b in ("ERCO", "PJM") for s in (REF, "0.0076", "0.0190"))]),
    ("S", r"Their ratios differ by $-[[0.0019]]$, with a 95\% interval from $-[[0.0055]]$ to $[[0.0018]]$"
          r" over the [[60]] pairs of seed and region (Wilcoxon $p=[[0.94]]$).",
     [lambda: -v15(AG)["mean_diff"], lambda: -v15(AG)["ci95"][0], lambda: v15(AG)["ci95"][1],
      lambda: v15(AG)["n_pairs"], lambda: v15(AG)["p_value"]]),
    ("S", r"the test has a power of [[0.16]] at this effect. Two one-sided tests against a margin of a"
          r" quarter of the equilibrium gap, [[0.0105]], do establish equivalence ($p<10^{-5}$).",
     [lambda: L("V16")["pooled"][AG]["power_vs_observed"], lambda: L("V16")["margin"]]),
    ("S", r"do establish equivalence ($p<10^{-5}$)",
     [lambda: L("V16")["pooled"][AG]["tost"]["p_tost"] < 1e-5]),
    ("S", r"The naive rule passes as well ($p=[[0.026]]$), although its excess is [[18.5]]\% larger",
     [lambda: L("V16")["pooled"][NV]["tost"]["p_tost"], lambda: -gap(NV)()]),
    ("S", r"is worse by [[0.0175]] in CAISO and better by [[0.0094]] in ERCOT and [[0.0136]] in PJM."
          r" Jitter improves on the equilibrium by about the same amount as carbon-agnostic scheduling,"
          r" [[0.0017]], and is significant ($p=[[0.001]]$)",
     [lambda: v15(AG, "CISO")["mean_diff"], lambda: -v15(AG, "ERCO")["mean_diff"],
      lambda: -v15(AG, "PJM")["mean_diff"], lambda: -v15(JI)["mean_diff"],
      lambda: v15(JI)["p_value"]]),
    ("S", r"is [[1.4]]\% in CAISO, [[3.8]]--[[4.5]]\% in ERCOT and [[6.3]]--[[7.3]]\% in PJM."
          r" The strategic share never exceeds [[0.11]]\%.",
     [lambda: exc(max(r2("CISO", n, "nash") for n in (2, 3, 4, 5, 8)))]
     + [lambda b=b, f=f: exc(f(r2(b, n, "nash") for n in (2, 3, 4, 5, 8)))
        for b in ("ERCO", "PJM") for f in (min, max)]
     + [lambda: 100 * max(r2(b, n, "strategic_share") for b in R for n in (2, 3, 4, 5, 8))]),
    ("S", r"A fixed marginal factor closes at least [[97]]\% of the gap throughout.",
     [lambda: 100 * min(v["summary"]["static_closes"][0] for b in R
                        for v in L(f"R7_deferral_penalty_{b}")["results"].values())]),
    ("S", r"at the largest penalty the excess is [[0.6]]\% in CAISO, [[3.6]]\% in ERCOT and [[2.9]]\% in"
          r" PJM. In PJM the equilibrium then beats carbon-agnostic scheduling ([[4.2]]\%)",
     [lambda b=b: exc(r7(b, "0.3")["nash"]["ratio"][0]) for b in R]
     + [lambda: exc(r7("PJM", "0.3")["agnostic"]["ratio"][0])]),
    ("S", r"which reverses the order at $\lambda=0$.",
     [lambda: r7("PJM", "0")["agnostic"]["ratio"][0] < r7("PJM", "0")["nash"]["ratio"][0]]),
    ("S", r"keeps overshooting in the other two regions, at [[0.21]] and [[1.52]] points above the"
          r" equilibrium.",
     [lambda: r10("CISO", "simultaneous"), lambda: r10("PJM", "simultaneous")]),
    ("S", r"play reaches the equilibrium.",
     [lambda: max(abs(r10(b, k)) for b in R for k in ("inertia_1/n", "fictitious")) < 0.005]),
    ("S", r"Averaging the adder over three-hour blocks forfeits half of the benefit.",
     [lambda: 0.45 < (L("E4_E7")["E7"]["Adder coarsened to 3\\,h"] - 1)
      / (L("E4_E7")["E7"]["No externality adder"] - 1) < 0.55]),
    ("S", r"Its peak-to-mean ratio of [[5.6]] slightly exceeds the equilibrium's [[5.2]]",
     [lambda: L("E4_E7")["E4"][SH]["p2m"], lambda: L("E4_E7")["E4"][NE]["p2m"]]),
    ("S", r"from [[1.13]]\% of demand it goes to [[2.22]]\% at half the slope, [[0.55]]\% at twice and"
          r" [[0.22]]\% at five times the slope.",
     [lambda: sens("baseline"), lambda: sens("beta halved"), lambda: sens("beta doubled"),
      lambda: sens("beta x5")]),
    ("S", r"to [[2.05]]\% with an envelope of 15\% of daily energy and to [[1.52]]\% with slack of at"
          r" most eight hours. The number of operators matters less, with [[0.88]]--[[1.22]]\% between 4"
          r" and 64.",
     [lambda: sens("envelope tight (cap 0.15)"), lambda: sens("deadlines tight (2-8 h)"),
      lambda: min(sens(f"n = {n}") for n in (4, 8, 16, 64)),
      lambda: max(sens(f"n = {n}") for n in (4, 8, 16, 64))]),
    ("S", r"None of these variations reaches the strategic threshold.",
     [lambda: not any(x for v in L("E9")["sensitivity"].values()
                      for x in v["thresholds_by_seed"]["strat"])]),
    ("S", r"differs in shape from ours by [[6]]--[[7]]\% and ranks the hours differently, with a rank"
          r" correlation of [[0.04]] in ERCOT. It closes $-[[93]]$, [[7]] and [[36]]\% of the gap.",
     [lambda: 100 * min(cambium_cmp(b, "demeaned_dev_rel") for b in R),
      lambda: 100 * max(cambium_cmp(b, "demeaned_dev_rel") for b in R),
      lambda: cambium_cmp("ERCO", "spearman"), lambda: -cambium("CISO", "srmer_dst"),
      lambda: cambium("ERCO", "srmer_dst"), lambda: cambium("PJM", "srmer_dst")]),
    ("S", r"\shade{} does hardly better with the same input.",
     [lambda: all(-0.5 < cambium(b, "srmer_dst", "shade") - cambium(b, "srmer_dst") < 3 for b in R)]),
    ("S", r"moves the result by up to [[81]] points in CAISO",
     [lambda: abs(cambium("CISO", "srmer_raw") - cambium("CISO", "srmer_dst"))]),
    ("S", r"\shade{} closes [[95.2]]--[[100]]\% of the gap in all [[28]] configurations",
     [lambda: 100 * min(r["removed"] for r in L("V12")["rows"]),
      lambda: 100 * max(r["removed"] for r in L("V12")["rows"]), lambda: len(L("V12")["rows"])]),
    ("S", r"from [[2.9]]\% at $n=2$ to [[11.0]]\% at 16 and [[14.0]]\% at 128.",
     [lambda: v5(2), lambda: v5(16), lambda: v5(128)]),
    ("S", r"$\eta_t$ rises from [[0.14]] at night to [[0.62]] in the dip.",
     [lambda: float(np.min(eta_profile(24))), lambda: float(np.max(eta_profile(24)))]),
    ("S", r"this gives $\kappa\approx[[0.54]]\,\kappa_0$.", [lambda: kappa_synthetic(1.0)]),
    ("S", r"This is [[21]] times the largest measured $\kappa$",
     [lambda: kappa_synthetic(2.0) / max(e1(b)["kappa"] for b in R)]),
    ("S", r"It raises the strategic share of the gap from below 12\% to as much as [[61]]\%",
     [lambda: 100 * max(r["share"] for r in L("V10")["rows"])]),
    ("S", r"It raises the strategic share of the gap from below 12\%",
     [lambda: max(r["share"] for r in L("V10")["rows"] if r["jump"] is None) < 0.12]),
    ("S", r"with the smooth slope still closes [[75]]--[[95]]\% of the gap, and [[89]]--[[99]]\% with the"
          r" true one.",
     [lambda k=k, f=f: 100 * f(r[k] for r in L("V11")["rows"])
      for k in ("removed_smooth", "removed_cliff") for f in (min, max)]),
    # ---- S7 curtailment
    ("S", r"between 8:00 and 16:00 some pocket curtails on [[89]]--[[97]]\% of the days.",
     [lambda: min(curtailed("any")), lambda: max(curtailed("any"))]),
    ("S", r"Social cost is therefore the mean over [[183]] days",
     [lambda: L("R11_measured_cliff")["days"]]),
    ("S", r"which takes two to five minutes per instance.",
     [lambda: all(100 < r["seconds"]["ranks"] + r["seconds"]["dp"] < 330
                  for s in L("R13b_exact_static")["shares"] for r in s["rows"])]),
    ("S", r"In all [[18]] cases it confirms the order that local search finds from each of"
          r" [[45]] starts",
     [lambda: sum(abs(r["best_closes"] - r["search_best_closes"]) < 1e-3
                  for s in L("R13b_exact_static")["shares"] for r in s["rows"]),
      lambda: min(sum(k.startswith("start_") and v["closes_climbed"] > r["best_static_closes"] - 1e-9
                      for k, v in r.items()) for rows in r13() for r in rows)]),
    ("S", r"reproduces [[15]] of [[18]] seeds and changes the mean at the reference share from [[45.8]]"
          r" to [[49.0]]\%. Single seeds range from [[15]] to [[87]]\%. With independent ties the"
          r" oracle would close [[65]]--[[88]]\%.",
     [lambda: sum(abs(a["oracle_common"] - (r["nash_"] - r["orac_"]) / (r["nash_"] - 1)) < 5e-4
                  for rows, old in zip(r13(), oracle_old()) for a, r in zip(rows, old)),
      lambda: sum(len(rows) for rows in r13()), lambda: cliff("system@0.0038", "oracle"),
      lambda: 100 * statistics.mean(r["oracle_common"] for r in r13()[0]),
      lambda: 100 * min(r["oracle_common"] for rows in r13() for r in rows),
      lambda: 100 * max(r["oracle_common"] for rows in r13() for r in rows),
      lambda: 100 * min(ties_mean(rows) for rows in r13()),
      lambda: 100 * max(ties_mean(rows) for rows in r13())]),
    ("S", r"January to May 2025 brought [[0.55]]~TWh of System and [[2.19]]~TWh of Local curtailment,"
          r" against [[0.27]] and [[3.15]]~TWh in all of 2024.",
     [lambda y=y, k=k: v23()[f"curtailment_TWh_{y}"][k]
      for y in ("2025_jan_may", "2024") for k in ("system", "local")]),
    ("S", r"\shade{} closes less than it did in 2024 in all [[twelve]] cases, and the fixed marginal"
          r" factor in all but one.",
     [lambda: sum(r14(k, "smooth_planner") < cliff(k.split("|")[1], "smooth_planner")
                  for k in L("R14_cliff_2025")["results"])]),
    ("S", r"and the fixed marginal factor in all but one.",
     [lambda: sum(r14(k, "static_E1") < cliff(k.split("|")[1], "static_E1")
                  for k in L("R14_cliff_2025")["results"]) == 11]),
    ("S", r"With the old profile, \shade{} still leads the fixed factors and closes [[51]]--[[61]]\%.",
     [lambda f=f: f(r14(k, "smooth_planner") for k in L("R14_cliff_2025")["results"]
                    if k.startswith("fixed")) for f in (min, max)]),
    ("S", r"With the old profile, \shade{} still leads the fixed factors",
     [lambda: all(r14(k, "smooth_planner") > r14(k, q) for k in L("R14_cliff_2025")["results"]
                  if k.startswith("fixed") for q in ("static_E1", "static_cliff", "static_oracle"))]),
    ("S", r"beats \shade{} under System curtailment ([[48]] against [[41]]\%), and at a share of 1.9\%"
          r" every fixed factor does more harm than good.",
     [lambda: r14("refit|system@0.0038", "static_E1"),
      lambda: r14("refit|system@0.0038", "smooth_planner")]),
    ("S", r"at a share of 1.9\% every fixed factor does more harm than good.",
     [lambda: all(r14(f"refit|{v}@0.0190", q) < 0 for v in ("system", "system+local")
                  for q in ("static_E1", "static_cliff", "static_oracle"))]),
    ("S", r"a separate optimum for each of [[40]] days", [lambda: L("R15_dayahead")["days_per_seed"]]),
    ("S", r"Every daily optimum is certified to a relative $2\times10^{-10}$.",
     [lambda: max(v["cert_max"] for v in L("R15_dayahead")["results"].values()) < 2e-10]),
    ("S", r"A day-ahead signal $G_d(0)$ does worse than the equilibrium",
     [lambda: all(v["closes"]["dayahead_zero"][0] < 0 for v in L("R15_dayahead")["results"].values())]),
    ("S", r"needs a few milliseconds for the local problem on one CPU core.",
     [lambda: all(1 < v["median"] <= v["p99"] < 6 for v in v23()["local_problem_ms"].values())]),
    ("S", r"instances the uncorrected equilibrium has an excess of [[7.4]], [[2.8]] and [[4.6]]\% for",
     [lambda n=n: v23()["privacy_nash_excess_pct"][n] for n in ("8", "16", "32")]),
    ("S", r"Without noise the excess is below 0.003\%.",
     [lambda: max(exc(r["ratio"]) for r in L("V7")["rows"]
                  if r.get("part") == "sweep" and r["eps"] == "inf") < 0.003]),
    ("S", r"which explains the [[99.7]]\% at $n=32$",
     [lambda: next(100 * r["removed"] for r in L("V12")["rows"]
                   if r["axis"] == "operators n" and r["value"] == 32)]),
    ("S", r"([[three]] seeds, [[11]] shares). The paper's [[1.16]], [[3.68]] and [[1.87]]\% are medians over"
          r" [[six]] seeds and [[34]] shares",
     [lambda: len(L("E9")["propagation"][f"CISO|{PREF}"]["seeds"]),
      lambda: len(L("E9")["propagation"][f"CISO|{PREF}"]["shares"])]
     + [lambda b=b: 100 * L("E9")["dense"][b]["thresholds"]["static05"]["median"] for b in R]
     + [lambda: L("E9")["seeds"], lambda: len(L("E9")["shares"])]),
    ("S", r"load in the busiest hour of the equilibrium is [[0.8]]--[[1.6]] times the 95th percentile",
     [lambda f=f: f(v23()["fit_range"][b]["equilibrium"] for b in R) for f in (min, max)]),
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


def plain(passage):
    return " ".join(MARK.sub(r"\1", passage).split())


def sources():
    out = {}
    for k, fn in TEX.items():
        p = os.path.join(PAPER, fn)
        if os.path.exists(p):
            with open(p, encoding="utf-8") as f:
                t = re.sub(r"(?<!\\)%.*", "", f.read())
            out[k] = " ".join(t.split())
    return out


def check(claim, tex):
    """List of problems of one claim (empty if it holds)."""
    doc, passage, values = claim
    bad = []
    marks = MARK.findall(passage)
    if doc in tex and plain(passage) not in tex[doc]:
        bad.append("passage not found in " + TEX[doc])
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


def test_every_claim():
    tex = sources()
    bad = [f"{c[0]} {plain(c[1])[:70]}: {p}" for c in CLAIMS for p in check(c, tex)]
    assert not bad, "\n".join(bad)


if __name__ == "__main__":
    tex = sources()
    n = k = 0
    for cl in CLAIMS:
        probs = check(cl, tex)
        n += max(1, len(MARK.findall(cl[1])))
        for p in probs:
            k += 1
            print(f"{cl[0]}  {plain(cl[1])[:88]}\n     {p}")
    print(f"{len(CLAIMS)} passages, {n} numbers and statements, {k} problems"
          + ("" if tex else "  (no .tex files found, wording not checked)"))
    raise SystemExit(1 if k else 0)
