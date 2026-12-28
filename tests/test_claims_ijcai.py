"""Statements drawn from the robustness series (R0-R11), pinned to their JSON.

Provenance: written with AI assistance for the IJCAI-27 revision.

Each test reads result files from results/ and skips when a file has not been
produced yet, so the suite runs before, during and after the R-series.  The
assertions are qualitative on purpose (signs, orderings, "within 1e-9 of the
planner"): they are the statements the paper can make from these runs, and a
re-run with other seeds should not break them.  A failure means the statement
must change, not the threshold.

Run:  python -m pytest tests/test_claims_ijcai.py -q
"""
import json
import os

import pytest

RES = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "results")
BAS = ("CISO", "ERCO", "PJM")
TODAY = "0.0038"
PRIMARY = "consumption|netload|ols|full"


def _load(name):
    p = os.path.join(RES, name)
    if not os.path.exists(p):
        pytest.skip(f"{name} not produced yet")
    with open(p, encoding="utf-8") as f:
        return json.load(f)


def _e3_nash():
    e3 = _load("E3.json")
    per = e3["table"]["Independent greedy"]["per"]
    return dict(zip(e3["regions"], per))


# ---------------------------------------------------------------- R1b
@pytest.mark.parametrize("ba", BAS)
def test_exact_signal_closes_the_gap_for_both_rules(ba):
    r = _load(f"R1b_signal_error_shade_{ba}.json")["results"]["truth"]
    assert r["static_closed"]["mean"] >= 0.99
    assert r["shade_closed"]["mean"] >= 0.999


@pytest.mark.parametrize("ba", BAS)
def test_signal_error_runs_have_certified_planners(ba):
    d = _load(f"R1b_signal_error_shade_{ba}.json")
    assert d["planner_certificate_rel_max"] <= 1e-7


@pytest.mark.parametrize("ba", BAS)
def test_static_rule_loses_most_of_the_gap_at_ten_percent_noise(ba):
    r = _load(f"R1b_signal_error_shade_{ba}.json")["results"]
    assert r["noise:0.1"]["static_closed"]["mean"] < 0.6
    assert (r["noise:0.01"]["static_closed"]["mean"]
            > r["noise:0.1"]["static_closed"]["mean"]
            > r["noise:0.2"]["static_closed"]["mean"])


# ---------------------------------------------------------------- R2
@pytest.mark.parametrize("ba", BAS)
def test_shade_reaches_the_planner_at_every_small_n(ba):
    for n, v in _load(f"R2_small_n_{ba}.json")["results"].items():
        assert v["summary"]["shade_seed0"] <= 1.0 + 1e-9, n


@pytest.mark.parametrize("ba", BAS)
def test_equilibrium_gap_does_not_depend_on_n(ba):
    """n = 2..8 stays within 0.01 of the 32-operator main table."""
    ref = _e3_nash()[ba]
    for n, v in _load(f"R2_small_n_{ba}.json")["results"].items():
        assert abs(v["summary"]["nash"][0] - ref) <= 0.01, n


@pytest.mark.parametrize("ba", BAS)
def test_agnostic_versus_nash_sign_is_the_same_at_every_n(ba):
    signs = {n: v["summary"]["agnostic"][0] < v["summary"]["nash"][0]
             for n, v in _load(f"R2_small_n_{ba}.json")["results"].items()}
    assert len(set(signs.values())) == 1, signs
    assert signs[next(iter(signs))] == (ba != "CISO")


def test_two_operator_privacy_caveat_is_recorded():
    assert "n >= 3" in _load("R2_small_n_CISO.json")["note"]


# ---------------------------------------------------------------- R3
@pytest.mark.parametrize("ba", BAS)
def test_shade_and_exact_static_on_every_specification(ba):
    """Statement: SHADE reaches the planner on every specification and share.
    At today's share the exact static signal closes at least 94% of the gap on
    every specification (lowest: PJM summer, 94.9%).  At five times today's
    share (primary specification) it closes less in CAISO, 86.8%, against
    98.1% in ERCOT and 94.8% in PJM."""
    res = _load(f"R3_table1_specs_{ba}.json")["results"]
    for k, v in res.items():
        s = v["summary"]
        assert s["shade"]["mean"] <= 1.0 + 1e-9, k
        if k.endswith(f"@{TODAY}"):
            assert s["tests"]["static_gap_closed_mean"][0] >= 0.94, k
    big = res[f"{PRIMARY}@0.0190"]["summary"]["tests"]
    assert big["static_gap_closed_mean"][0] >= (0.85 if ba == "CISO"
                                                else 0.94)


@pytest.mark.parametrize("ba,agnostic_better", [("CISO", False),
                                                ("ERCO", True),
                                                ("PJM", True)])
def test_agnostic_versus_nash_primary_specification(ba, agnostic_better):
    t = _load(f"R3_table1_specs_{ba}.json")["results"][
        f"{PRIMARY}@{TODAY}"]["summary"]["tests"]["agnostic_minus_nash"]
    assert t["neg"] == (t["n"] if agnostic_better else 0)
    assert t["p"] < 0.05


@pytest.mark.parametrize("ba", ("ERCO", "PJM"))
def test_naive_reports_a_saving_while_true_emissions_rise(ba):
    nv = _load(f"R3_table1_specs_{ba}.json")["results"][
        f"{PRIMARY}@{TODAY}"]["summary"]["naive_vs_agnostic_saving_t_per_day"]
    assert nv["reported"][0] > 0.0 > nv["true"][0]


@pytest.mark.parametrize("ba", ("ERCO", "PJM"))
def test_agnostic_beats_nash_depends_on_the_specification(ba):
    """The summer-only window reverses the sign in both regions."""
    t = _load(f"R3_table1_specs_{ba}.json")["results"][
        f"consumption|netload|ols|summer@{TODAY}"]["summary"]["tests"][
        "agnostic_minus_nash"]
    assert t["neg"] == 0


# ---------------------------------------------------------------- R5
@pytest.mark.parametrize("block", ("random", "calibrated"))
def test_commitment_damped_shade_always_reaches_the_planner(block):
    for r in _load(f"R5_convergence_{block}.json")["records"]:
        for key in ("jacobi_line", "jacobi_fixed_1/n"):
            v = r[key]
            assert v["rounds_to"]["1e-06"] is not None, (r["label"], key)
            assert v["fw_gap_rel"] <= 1e-8, (r["label"], key)
            assert v["worst_descent_violation"] <= 1e-10, (r["label"], key)


# ---------------------------------------------------------------- R7
@pytest.mark.parametrize("ba", BAS)
def test_exact_static_signal_with_a_deferral_penalty(ba):
    """Statement: up to lambda = 0.3 x mean AEF the exact static signal still
    closes at least 97% of the gap (CAISO at 0.3 is the lowest, 97.2%)."""
    for f, v in _load(f"R7_deferral_penalty_{ba}.json")["results"].items():
        s = v["summary"]
        assert s["static_closes"][0] >= 0.97, f
        assert s["planner_certificate_rel_max"] <= 1e-7, f


# ---------------------------------------------------------------- R8
@pytest.mark.parametrize("ba", BAS)
def test_poa_bound_is_ex_ante_for_the_primary_specification(ba):
    r = _load("R8_exante_bound.json")["regions"][ba]
    p = r["specs"][PRIMARY]
    assert abs(p["bound_all"] - p["bound_target"]) <= 1e-9
    assert r["realised_nash_ratio"] < r["bound_all_min"]


# ---------------------------------------------------------------- R10
@pytest.mark.parametrize("ba", BAS)
def test_damped_adaptation_settles_at_the_equilibrium(ba):
    r = _load(f"R10_learning_dynamics_{ba}.json")["results"]
    for rule in ("inertia_1/n", "fictitious"):
        assert abs(r["rules"][rule]["final_ratio"] - r["nash_ratio"]) <= 1e-4, rule


# ---------------------------------------------------------------- E10 (fixed QP)
def test_lagged_shade_converges_in_every_adversarial_run():
    """Statement: with the fixed QP solver, lagged SHADE at gamma = 1.8/n
    converges in all 69 runs of E10 section C (no run reaches the cap), every
    run within 1e-6 of the planner and with no profitable deviation."""
    c = _load("E10_relabelled.json")["sections"]["C"]
    assert c["n"] == 69
    assert c["after"] == {"CONVERGED": 69}
    for r in c["records"]:
        assert r["ok"], (r["case"], r["seed"])


# ---------------------------------------------------------------- R11
def test_measured_curtailment_makes_coordination_bind_today():
    """Statement (CAISO, System curtailment only): at today's share a
    load-independent signal leaves more of the gap open than in the smooth
    model, the strategic share is far above the smooth model's (R2: at most
    0.11%), and the exact smooth-model MEF no longer closes 99%."""
    r = _load("R11_measured_cliff.json")["results"]
    s = r[f"system@{TODAY}"]["summary"]
    assert s["nash"]["ratio"][0] > s["smooth_reference"]["nash"][0]
    assert s["strategic_share"][0] >= 0.25
    assert s["closes"]["static_E1"][0] < 0.95
    assert s["smooth_reference"]["static_E1_closes"][0] >= 0.97


def test_measured_cliff_planner_is_certified():
    for key, v in _load("R11_measured_cliff.json")["results"].items():
        assert v["summary"]["cliff_cert_max"] <= 1e-7, key


# ---------------------------------------------------------------- R12
@pytest.mark.parametrize("ba", BAS)
def test_spread_bound_holds_and_beats_the_classical_bound(ba):
    """Statements (R12): the first-order inequality (L) holds on every Nash
    instance and every noisy static run; the ex-ante spread bound sits above
    the realised gap and below the classical 3/(2(1 - eta)) bound; (L) at the
    planner is within a factor of 3 of the realised gap."""
    r = _load("R12_spread_bound.json")["results"][ba]
    assert r["nash_lemma_holds"] and r["nash_instance_bound_holds"]
    assert r["static_lemma_holds"]
    n = r["nash"]
    assert n["excess"]["max"] <= n["bound_exante"]["min"]
    assert n["bound_exante"]["max"] < n["classical"]["min"]
    assert n["lemma_rhs"]["mean"] <= 3.0 * n["excess"]["mean"]


def test_fragility_follows_the_gap_per_MWh():
    """Statement (R12 b): the region with the smaller gap per MWh of flexible
    energy loses more of the gap under the same 1% hourly signal error."""
    r = _load("R12_spread_bound.json")["results"]
    order = sorted(BAS, key=lambda b: r[b]["nash"]["gap_per_MWh"]["mean"])
    closed = [r[b]["static_noise"]["0.01"]["closed"]["mean"] for b in order]
    assert closed == sorted(closed)


# ---------------------------------------------------------------- R13
def _r13_rows():
    import glob
    files = sorted(glob.glob(os.path.join(RES, "R13_parts", "*.json")))
    if not files:
        pytest.skip("R13_parts not produced yet")
    rows = {}
    for f in files:
        with open(f, encoding="utf-8") as fh:
            for k, v in json.load(fh)["results"].items():
                rows[k] = v["rows"]
    return rows


def test_static_outcomes_are_greedy_vertices():
    """Statement (R13, step 2): under a load-independent signal with a shared
    tie-break, every operator's LP solution is the greedy vertex for the
    signal's hour order (checked against the LP on 50 random orders per
    instance)."""
    for key, rows in _r13_rows().items():
        for r in rows:
            assert r["greedy_vs_lp"] <= 1e-9, (key, r["seed"])


def test_oracle_signal_supports_the_planner():
    """Statement (R13, proposition (i)): the planner's schedule is a best
    response to the oracle signal G(y*) for every operator, so the oracle
    signal does not fail for lack of information."""
    for key, rows in _r13_rows().items():
        for r in rows:
            assert abs(r["support_gap_rel"]) <= 1e-8, (key, r["seed"])


def test_no_hour_order_found_reaches_the_planner():
    """Statements (R13): the best hour order found closes less than the whole
    gap on every instance, and never less than the oracle signal with the
    shared tie-break (the search starts from that order)."""
    for key, rows in _r13_rows().items():
        for r in rows:
            assert r["best_static_closes"] < 1.0, (key, r["seed"])
            assert r["best_static_closes"] >= r["oracle_common"] - 1e-12


# ---------------------------------------------------------------- R14
def test_out_of_sample_cliff_is_certified_and_reuses_R11_schedules():
    """R14: every cliff planner is certified, and in the fixed game the
    smooth-model ratios equal R11's for the same share and seed."""
    r = _load("R14_cliff_2025.json")["results"]
    for key, v in r.items():
        assert v["summary"]["cliff_cert_max"] <= 1e-7, key
        if v["game"] == "fixed":
            assert v["fixed_game_matches_R11"] is not None, key
            assert v["fixed_game_matches_R11"] <= 1e-9, key


# ---------------------------------------------------------------- R13b
def test_exact_best_static_signal_leaves_part_of_the_gap():
    """Statements (R13b): the minimum over all 24! hour orders, computed by
    dynamic programming, is the cost of a real greedy vertex (rank table and
    recomputed cost checked inside the run), stays above the planner on every
    instance, and is never beaten by R13's search."""
    r = _load("R13b_exact_static.json")
    for s in r["shares"]:
        for row in s["rows"]:
            assert row["rank_check"] <= 1e-9, (s["share"], row["seed"])
            assert row["planner_cert"] <= 1e-7, (s["share"], row["seed"])
            assert row["best_closes"] < 100.0, (s["share"], row["seed"])
            assert row["C_best_static"] > row["C_star"], (s["share"], row["seed"])
            if row.get("search_best_closes") is not None:
                assert row["search_best_closes"] <= row["best_closes"] + 1e-6


# ---------------------------------------------------------------- R15
def test_dayahead_runs_are_certified():
    """Statement (R15): every per-day optimum used for the day-ahead check is
    certified, so the closures it reports compare like with like."""
    r = _load("R15_dayahead.json")
    for k, v in r["results"].items():
        assert v["uncertified"] == 0, k
        assert v["cert_max"] <= 1e-6, k
        assert len(v["seeds"]) >= 6, k


# ---------------------------------------------------------------- R16
def test_cambium_signal_runs_and_truth_matches_R1b():
    """Statements (R16): the truth row reproduces R1b's static closure for the
    exact factor (same instances, same rule), the flat signal closes no more
    than the truth, and every planner solve is certified."""
    r = _load("R16_cambium.json")
    for ba, d in r["regions"].items():
        assert d["planner_certificate_rel_max"] <= 1e-6, ba
        g = d["results"]["game"]
        r1b = _load(f"R1b_signal_error_shade_{ba}.json")["results"]["truth"]
        assert abs(g["truth"]["static_closed"]["mean"]
                   - r1b["static_closed"]["mean"]) <= 1e-6, ba
        assert g["flat"]["static_closed"]["mean"] <= \
            g["truth"]["static_closed"]["mean"] + 1e-9, ba
