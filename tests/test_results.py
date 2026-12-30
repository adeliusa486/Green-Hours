"""Properties that the stored results must have.

test_claims.py compares numbers.  The checks here are about signs, orders and
certificates: the planner is certified, SHADE reaches it, the bounds hold, the best
static signal never does.  Each test reads result files only and takes no time.

Run:  python -m pytest tests/test_results.py -q
"""
import glob
import json
import os

import pytest

RES = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "results")
BAS = ("CISO", "ERCO", "PJM")
REFERENCE = "0.0038"
PREFERRED = "consumption|netload|ols|full"
each_region = pytest.mark.parametrize("ba", BAS)


def load(name):
    with open(os.path.join(RES, name), encoding="utf-8") as f:
        return json.load(f)


def e3_equilibrium():
    e3 = load("E3.json")
    return dict(zip(e3["regions"], e3["table"]["Independent greedy"]["per"]))


# ---------------------------------------------------------------- R1b, wrong signals
@each_region
def test_exact_signal_closes_the_gap(ba):
    d = load(f"R1b_signal_error_shade_{ba}.json")
    assert d["results"]["truth"]["static_closed"]["mean"] >= 0.99
    assert d["results"]["truth"]["shade_closed"]["mean"] >= 0.999
    assert d["planner_certificate_rel_max"] <= 1e-7


@each_region
def test_more_noise_closes_less(ba):
    r = load(f"R1b_signal_error_shade_{ba}.json")["results"]
    c = [r[f"noise:{s}"]["static_closed"]["mean"] for s in ("0.01", "0.1", "0.2")]
    assert c[0] > c[1] > c[2] and c[1] < 0.6


# ---------------------------------------------------------------- R2, few operators
@each_region
def test_few_operators(ba):
    """SHADE reaches the planner for every n, the equilibrium stays within 0.01 of
    the one with 32 operators, and running on arrival keeps its place."""
    res = load(f"R2_small_n_{ba}.json")["results"]
    ref = e3_equilibrium()[ba]
    for n, v in res.items():
        s = v["summary"]
        assert s["shade_seed0"] <= 1.0 + 1e-9, n
        assert abs(s["nash"][0] - ref) <= 0.01, n
        assert (s["agnostic"][0] < s["nash"][0]) == (ba != "CISO"), n


# ---------------------------------------------------------------- R3, specifications
@each_region
def test_shade_and_exact_static_signal_on_every_specification(ba):
    """SHADE reaches the planner everywhere.  The exact static signal closes at
    least 94% of the gap at the reference share, and at five times that share 86.8%
    in CAISO and more than 94% elsewhere."""
    res = load(f"R3_table1_specs_{ba}.json")["results"]
    for k, v in res.items():
        s = v["summary"]
        assert s["shade"]["mean"] <= 1.0 + 1e-9, k
        if k.endswith(f"@{REFERENCE}"):
            assert s["tests"]["static_gap_closed_mean"][0] >= 0.94, k
    large = res[f"{PREFERRED}@0.0190"]["summary"]["tests"]
    assert large["static_gap_closed_mean"][0] >= (0.85 if ba == "CISO" else 0.94)


@each_region
def test_running_on_arrival_against_the_equilibrium(ba):
    """Better on every seed in ERCOT and PJM, worse on every seed in CAISO."""
    t = load(f"R3_table1_specs_{ba}.json")["results"][
        f"{PREFERRED}@{REFERENCE}"]["summary"]["tests"]["agnostic_minus_nash"]
    assert t["neg"] == (0 if ba == "CISO" else t["n"])


@pytest.mark.parametrize("ba", ("ERCO", "PJM"))
def test_naive_accounting_reports_a_saving_while_emissions_rise(ba):
    s = load(f"R3_table1_specs_{ba}.json")["results"][
        f"{PREFERRED}@{REFERENCE}"]["summary"]["naive_vs_agnostic_saving_t_per_day"]
    assert s["reported"][0] > 0.0 > s["true"][0]


@pytest.mark.parametrize("ba", ("ERCO", "PJM"))
def test_summer_window_reverses_that_order(ba):
    t = load(f"R3_table1_specs_{ba}.json")["results"][
        f"consumption|netload|ols|summer@{REFERENCE}"]["summary"]["tests"][
        "agnostic_minus_nash"]
    assert t["neg"] == 0


# ---------------------------------------------------------------- R5, E10, convergence
@pytest.mark.parametrize("block", ("random", "calibrated"))
def test_damped_plans_always_reach_the_planner(block):
    for r in load(f"R5_convergence_{block}.json")["records"]:
        for key in ("jacobi_line", "jacobi_fixed_1/n"):
            v = r[key]
            assert v["rounds_to"]["1e-06"] is not None, (r["label"], key)
            assert v["fw_gap_rel"] <= 1e-8, (r["label"], key)
            assert v["worst_descent_violation"] <= 1e-10, (r["label"], key)


def test_damped_broadcast_converges_in_every_adversarial_run():
    runs = load("E10.json")["C"]
    assert len(runs) == 69
    for r in runs:
        assert r["status"] == "CONVERGED", (r["case"], r["seed"])


# ---------------------------------------------------------------- R7, delay penalty
@each_region
def test_exact_static_signal_with_a_delay_penalty(ba):
    for f, v in load(f"R7_deferral_penalty_{ba}.json")["results"].items():
        assert v["summary"]["static_closes"][0] >= 0.97, f
        assert v["summary"]["planner_certificate_rel_max"] <= 1e-7, f


# ---------------------------------------------------------------- R10, learning
@each_region
def test_damped_adaptation_settles_at_the_equilibrium(ba):
    r = load(f"R10_learning_dynamics_{ba}.json")["results"]
    for rule in ("inertia_1/n", "fictitious"):
        assert abs(r["rules"][rule]["final_ratio"] - r["nash_ratio"]) <= 1e-4, rule


# ---------------------------------------------------------------- R11, R14, curtailment
def test_measured_curtailment_raises_the_strategic_share():
    r = load("R11_measured_cliff.json")["results"]
    s = r[f"system@{REFERENCE}"]["summary"]
    assert s["nash"]["ratio"][0] > s["smooth_reference"]["nash"][0]
    assert s["strategic_share"][0] >= 0.25
    assert s["closes"]["static_E1"][0] < 0.95
    assert s["smooth_reference"]["static_E1_closes"][0] >= 0.97
    for key, v in r.items():
        assert v["summary"]["cliff_cert_max"] <= 1e-7, key


def test_curtailment_in_2025():
    """Every planner is certified, and the smooth model gives the ratios of R11."""
    for key, v in load("R14_cliff_2025.json")["results"].items():
        assert v["summary"]["cliff_cert_max"] <= 1e-7, key
        if v["game"] == "fixed":
            assert v["fixed_game_matches_R11"] <= 1e-9, key


# ---------------------------------------------------------------- R12, spread bound
@each_region
def test_spread_bound(ba):
    r = load("R12_spread_bound.json")["results"][ba]
    n = r["nash"]
    assert r["nash_lemma_holds"] and r["nash_instance_bound_holds"]
    assert r["static_lemma_holds"]
    assert n["excess"]["max"] <= n["bound_exante"]["min"]
    assert n["bound_exante"]["max"] < n["classical"]["min"]


def test_small_gaps_per_MWh_are_fragile():
    """Order of the regions by gap per MWh = order by the share that the static rule
    still closes under 1% noise."""
    r = load("R12_spread_bound.json")["results"]
    order = sorted(BAS, key=lambda b: r[b]["nash"]["gap_per_MWh"]["mean"])
    closed = [r[b]["static_noise"]["0.01"]["closed"]["mean"] for b in order]
    assert closed == sorted(closed)


# ---------------------------------------------------------------- R13, static signals
def test_static_signals_under_curtailment():
    """Greedy plans solve the linear program, the planner's plan is a best response
    to the signal G(y*), and no order found by the search reaches the planner."""
    files = glob.glob(os.path.join(RES, "R13_parts", "*.json"))
    assert files
    for f in files:
        with open(f, encoding="utf-8") as fh:
            results = json.load(fh)["results"]
        for key, v in results.items():
            for r in v["rows"]:
                assert r["greedy_vs_lp"] <= 1e-9, (key, r["seed"])
                assert abs(r["support_gap_rel"]) <= 1e-8, (key, r["seed"])
                assert r["oracle_common"] - 1e-12 <= r["best_static_closes"] < 1.0, \
                    (key, r["seed"])


def test_best_static_signal_leaves_part_of_the_gap():
    """The minimum over all 24! orders is the cost of a real plan, stays above the
    planner, and is never beaten by the search of R13."""
    for s in load("R13b_exact_static.json")["shares"]:
        for row in s["rows"]:
            where = (s["share"], row["seed"])
            assert row["rank_check"] <= 1e-9, where
            assert row["planner_cert"] <= 1e-7, where
            assert row["C_best_static"] > row["C_star"], where
            if row.get("search_best_closes") is not None:
                assert row["search_best_closes"] <= row["best_closes"] + 1e-6, where


# ---------------------------------------------------------------- R15, R16
def test_day_ahead_optima_are_certified():
    for k, v in load("R15_dayahead.json")["results"].items():
        assert v["uncertified"] == 0 and v["cert_max"] <= 1e-6, k


@each_region
def test_cambium_runs_use_the_instances_of_R1b(ba):
    d = load("R16_cambium.json")["regions"][ba]
    r = d["results"]["game"]
    ref = load(f"R1b_signal_error_shade_{ba}.json")["results"]["truth"]
    assert d["planner_certificate_rel_max"] <= 1e-6
    assert abs(r["truth"]["static_closed"]["mean"]
               - ref["static_closed"]["mean"]) <= 1e-6
    assert r["flat"]["static_closed"]["mean"] <= r["truth"]["static_closed"]["mean"]
