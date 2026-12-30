"""LaTeX table bodies that only the supplement uses.

Called by make_tables.py, which passes itself in as `h` for its helpers
(load, write, minus, pct, num, excess, median, NUM).  Every cell is read from a
result file.  Captions are written in the supplement.
"""

BAS = ["CISO", "ERCO", "PJM"]
NICE = {"CISO": "CAISO", "ERCO": "ERCOT", "PJM": "PJM"}

SPECS = [
    ("consumption|netload|ols|full", "Preferred"),
    ("production|netload|ols|full", "Own generation only"),
    ("consumption_fixed|netload|ols|full", "Imports at period average"),
    ("consumption_gas|netload|ols|full", "Imports at gas factor"),
    ("consumption|demand|ols|full", "Demand instead of net load"),
    ("consumption|decomposed|ols|full", "Demand, wind, solar apart"),
    ("consumption|netload_lag|ols|full", "Net load and its lag"),
    ("consumption|netload_interchange|ols|full", "Net load and interchange"),
    ("consumption|netload|ols_int|full", "With an intercept"),
    ("consumption|netload|huber|full", "Huber"),
    ("consumption|netload|theilsen|full", "Theil--Sen"),
    ("consumption|netload|binlocal|full", "MEF per load tercile"),
]
WINDOWS = [
    ("consumption|netload|ols|summer", "July--September"),
    ("consumption|netload|ols|autumn", "October--December"),
    ("consumption|netload|ols|weekday", "Weekdays"),
    ("consumption|netload|ols|weekend", "Weekends"),
    ("consumption|netload|ols|highvre", "Most renewables"),
    ("consumption|netload|ols|lowvre", "Least renewables"),
    ("consumption|netload|ols|highload", "Highest load"),
    ("consumption|netload|ols|lowload", "Lowest load"),
]


def hour_ranges(hours_ending):
    """[10, 11, 12, 1, 2] (hour ending) -> '0--1, 9--11' (hour beginning)."""
    v = sorted(x - 1 for x in hours_ending)
    out, a = [], v[0]
    for x, nxt in zip(v, v[1:] + [None]):
        if nxt != x + 1:
            out.append(f"{a}--{x}" if x > a else f"{a}")
            a = nxt
    return ", ".join(out)


def span(lo, hi, d=1, scale=100.0):
    return f"{scale * lo:.{d}f}--{scale * hi:.{d}f}"


# ---------------------------------------------------------------------------
def regions(h):
    """Calibration per region (E1) and the inputs of the spread bound (R12)."""
    e1, r12 = h.load("E1.json"), h.load("R12_spread_bound.json")
    lines = ["\\begin{tabular}{@{}lrrcrrrrrrrcrr@{}}", "\\toprule",
             " & Usable & Load & Target & & & & & & Bound of "
             "& Slopes & & & \\\\",
             "Region & hours & (GWh/d) & hours & AEF & MEF & $\\beta$ & "
             "$\\eta$ & $\\kappa$ & Thm.~\\ref{M-thm:poa} & "
             "$<0$ & $R^2$ & $\\operatorname{osc}(w)$ & $\\min_t$ MEF \\\\",
             "\\midrule"]
    for ba in BAS:
        r = e1["regions"][ba]
        p = r12["results"][ba]["profile"]
        lines.append(
            f"{NICE[ba]} & {r['n_hours']:,} & {r['load_GWh_d']:,.0f} & "
            f"{hour_ranges(r['target_hours'])} & {r['aef_target']:.1f} & "
            f"{r['mef_target']:.1f} & {1000 * r['beta_target']:.2f} & "
            f"{r['eta_max']:.3f} & {r['kappa']:.3f} & {r['bound_max']:.2f} & "
            f"{r['n_beta_negative']} & {r['r2_min']:.2f}--{r['r2_max']:.2f} & "
            f"{p['osc_w_all_hours']:.1f} & {p['mef_min']:.1f} \\\\")
        h.NUM[f"regions|{ba}"] = dict(
            n_hours=r["n_hours"], load=r["load_GWh_d"], aef=r["aef_target"],
            mef=r["mef_target"], beta=r["beta_target"], eta=r["eta_max"],
            kappa=r["kappa"], bound=r["bound_max"],
            negative=r["n_beta_negative"], osc_w=p["osc_w_all_hours"],
            mef_min=p["mef_min"])
    lines += ["\\bottomrule", "\\end{tabular}"]
    h.write("regions.tex", lines, ["E1.json", "R12_spread_bound.json"],
            "\n% AEF, MEF, beta: weighted over the target hours; eta: their "
            "largest value.  Hours are hour beginning, local time.")


# ---------------------------------------------------------------------------
def specs(h):
    """MEF, eta, beta and kappa in twelve specifications, eight subsamples."""
    e8 = h.load("E8.json")["cells"]
    lines = ["\\begin{tabular}{@{}l" + "rrrr" * 3 + "@{}}", "\\toprule",
             " & " + " & ".join(f"\\multicolumn{{4}}{{c}}{{{NICE[b]}}}"
                                for b in BAS) + " \\\\",
             "\\cmidrule(lr){2-5}\\cmidrule(lr){6-9}\\cmidrule(l){10-13}",
             "Specification" + " & MEF & $\\eta$ & $\\beta$ & $\\kappa$" * 3
             + " \\\\", "\\midrule"]

    def block(title, rows):
        lines.append(f"\\multicolumn{{13}}{{@{{}}l}}{{\\emph{{{title}}}}} \\\\")
        for key, name in rows:
            cells = []
            for ba in BAS:
                c = e8[f"{ba}|{key}"]
                cells += [f"{c['mef_target']:.0f}", f"{c['eta_max']:.3f}",
                          h.minus(f"{1000 * c['beta_target']:.2f}"),
                          f"{c['kappa']:.3f}"]
                h.NUM[f"specs|{ba}|{key}"] = dict(
                    mef=c["mef_target"], eta=c["eta_max"],
                    beta=c["beta_target"], kappa=c["kappa"])
            lines.append(f"{name} & " + " & ".join(cells) + " \\\\")

    block("Full window, one choice changed at a time", SPECS)
    lines.append("\\addlinespace")
    block("Preferred specification on subsamples", WINDOWS)
    lines += ["\\bottomrule", "\\end{tabular}"]
    h.write("specs.tex", lines, ["E8.json"],
            "\n% MEF in g/kWh and beta in g/kWh per GWh over the target hours; "
            "eta: largest value there; kappa uses |beta|.")


# ---------------------------------------------------------------------------
def identification(h):
    """Spread over specifications, bootstrap, placebos, instrument."""
    e8, v17 = h.load("E8.json"), h.load("V17.json")
    v18, v22 = h.load("V18.json"), h.load("V22.json")
    ver, boot = e8["verdict"], e8["block_bootstrap"]
    plc, res = e8["placebo"], e8["restriction_test"]
    lines = ["\\begin{tabular}{@{}lrrr@{}}", "\\toprule",
             " & " + " & ".join(NICE[b] for b in BAS) + " \\\\", "\\midrule"]

    def head(t):
        lines.append(f"\\multicolumn{{4}}{{@{{}}l}}{{\\emph{{{t}}}}} \\\\")

    def row(name, f):
        lines.append(f"{name} & " + " & ".join(f(b) for b in BAS) + " \\\\")

    head("Range over twelve specifications, \\% of median")
    row("MEF", lambda b: f"{100 * ver[b]['mef_spec_spread_rel']:.0f}")
    hl = v17["headline"]
    row("$\\eta$", lambda b: f"{100 * hl[b]['eta_rel_range']:.0f}")
    row("$\\beta$", lambda b: f"{100 * hl[b]['beta_rel_range']:.0f}")
    row("$\\kappa$", lambda b: f"{100 * hl[b]['kappa_rel_range']:.0f}")
    lines.append("\\addlinespace")
    head("Sampling error and falsification")
    row("$\\eta$, 95\\% int.",
        lambda b: f"{boot[b]['eta_lo']:.3f}--{boot[b]['eta_hi']:.3f}")
    row("Shuffled placebo (\\%)",
        lambda b: f"{100 * plc[b]['permuted_ratio']:.1f}")
    row("Next-day placebo (\\%)",
        lambda b: f"{100 * plc[b]['lead_ratio']:.1f}")
    row("Net load rejected (h)",
        lambda b: f"{res[b]['n_rejected_at_5pct']}")
    lines.append("\\addlinespace")
    head("January--June 2025")

    def y25(b):
        return v18["y2025"][b]["full"], v18["y2024"][b]["full"]

    row("$\\eta$ (change, \\%)",
        lambda b: "%.3f (%s)" % (
            y25(b)[0]["eta_max"],
            h.minus("%+.0f" % (100 * (y25(b)[0]["eta_max"]
                                      / y25(b)[1]["eta_max"] - 1)))))
    row("$\\beta$, 2025/2024",
        lambda b: h.minus("%.2f" % (y25(b)[0]["beta_target"]
                                    / y25(b)[1]["beta_target"])))
    lines.append("\\addlinespace")
    head("Two-stage least squares")
    rg = v22["regions"]
    row("First-stage $F$",
        lambda b: f"{rg[b]['first_stage_F_pooled']:.1f}")
    row("MEF, OLS", lambda b: f"{rg[b]['mef_ols']:.0f}")
    row("MEF, IV (s.e.)",
        lambda b: (f"{rg[b]['mef_iv']:.0f} ({rg[b]['mef_se_iv']:.0f})"
                   if rg[b]["instrument_usable"] else "--"))
    row("$\\eta$, IV",
        lambda b: (f"{rg[b]['eta_iv']:.3f}"
                   if rg[b]["instrument_usable"] else "--"))
    lines += ["\\bottomrule", "\\end{tabular}"]
    for b in BAS:
        a, c = y25(b)
        h.NUM[f"identification|{b}"] = dict(
            mef_range=ver[b]["mef_spec_spread_rel"],
            eta_range=hl[b]["eta_rel_range"], beta_range=hl[b]["beta_rel_range"],
            kappa_range=hl[b]["kappa_rel_range"],
            eta_ci=[boot[b]["eta_lo"], boot[b]["eta_hi"]],
            permuted=plc[b]["permuted_ratio"], lead=plc[b]["lead_ratio"],
            rejected=res[b]["n_rejected_at_5pct"],
            gap_wind=res[b]["median_rel_gap_wind"],
            eta_2025=a["eta_max"], eta_change=a["eta_max"] / c["eta_max"] - 1,
            beta_ratio=a["beta_target"] / c["beta_target"],
            F=rg[b]["first_stage_F_pooled"], usable=rg[b]["instrument_usable"],
            mef_ols=rg[b]["mef_ols"], mef_iv=rg[b]["mef_iv"],
            mef_change=rg[b]["mef_rel_change"], eta_ols=rg[b]["eta_ols"],
            eta_iv=rg[b]["eta_iv"], eta_iv_ci=rg[b]["eta_iv_ci95"],
            dwh_t=rg[b]["dwh_t"])
    h.write("identification.tex", lines,
            ["E8.json", "V17.json", "V18.json", "V22.json"],
            "\n% 95% interval: seven-day moving-block bootstrap at the hour "
            "that attains eta.  Dashes: first stage too weak to use.")


# ---------------------------------------------------------------------------
def thresholds(h):
    """Both thresholds per specification (E9, three seeds) and on the trace
    (E11, four alignments)."""
    e9, e11 = h.load("E9.json"), h.load("E11.json")
    six = [("consumption|netload|ols|full", "Preferred"),
           ("production|netload|ols|full", "Own generation only"),
           ("consumption_gas|netload|ols|full", "Imports at gas factor"),
           ("consumption|decomposed|ols|full", "Demand, wind, solar apart"),
           ("consumption|netload|binlocal|full", "MEF per load tercile"),
           ("consumption|netload|ols|summer", "July--September")]
    lines = ["\\begin{tabular}{@{}lrrr@{}}", "\\toprule",
             " & " + " & ".join(NICE[b] for b in BAS) + " \\\\", "\\midrule"]

    def cell(v, d, total, tag):
        v = [x for x in v if x is not None]
        h.NUM[tag] = v
        if not v:
            return "--"
        s = span(min(v), max(v), d) if len(v) > 1 else f"{100 * v[0]:.{d}f}"
        return s if len(v) == total else f"{s} ({len(v)})"

    for what, key, title, tkey in (
            ("static05", "deployment", "Deployment threshold", "static"),
            ("strat", "strategic", "Strategic threshold", "strategic")):
        lines.append(f"\\multicolumn{{4}}{{@{{}}l}}{{\\emph{{{title} "
                     "(\\% of demand)}} \\\\")
        for spec, name in six:
            cells = []
            for ba in BAS:
                p = e9["propagation"][f"{ba}|{spec}"]["thresholds_by_seed"]
                cells.append(cell(p[what], 2, 3,
                                  f"thresholds|{key}|{ba}|{spec}"))
            lines.append(f"{name} & " + " & ".join(cells) + " \\\\")
        cells = [cell(e11["D_threshold"][ba][tkey], 1, 4,
                      f"thresholds|{key}|{ba}|trace") for ba in BAS]
        lines.append("Azure trace, preferred & " + " & ".join(cells) + " \\\\")
        if what == "static05":
            lines.append("\\addlinespace")
    lines += ["\\bottomrule", "\\end{tabular}"]
    h.write("thresholds.tex", lines, ["E9.json", "E11.json"],
            "\n% Range over three seeds (trace: four alignments of its clock). "
            "Dash: not reached up to a share of 20%.  Number in parentheses: "
            "how many of the runs reach it, where not all do.")


# ---------------------------------------------------------------------------
def trace(h):
    """The main comparison on the workload derived from the Azure trace."""
    a = h.load("E11.json")["A_main"]
    rules = [("agnostic", "Carbon-agnostic"), ("naive", "Naive forecast-taking"),
             ("nash", "Nash equilibrium"), ("threshold", "Threshold deferral"),
             ("jitter", "Randomized jitter"), ("mef_static", "Static MEF"),
             ("shade", "\\shade{}")]
    lines = ["\\begin{tabular}{@{}lrrr@{}}", "\\toprule",
             "Excess (\\%) & "
             + " & ".join(NICE[b] for b in BAS) + " \\\\", "\\midrule"]
    for k, name in rules:
        if k == "mef_static":
            lines.append("\\addlinespace")
        cells = []
        for ba in BAS:
            v = a[ba]["mean"][k]
            e = 100 * (v - 1)
            cells.append("0.00" if abs(e) < 5e-3 else h.minus(f"{e:.2f}"))
            h.NUM[f"trace|{ba}|{k}"] = v
        lines.append(f"{name} & " + " & ".join(cells) + " \\\\")
    lines.append("\\addlinespace")
    same, kap = [], []
    for ba in BAS:
        rows = a[ba]["rows"]
        same.append(sum(abs(r["nash"] - r["naive"]) < 1e-8 for r in rows))
        kap.append(max(r["kappa"] for r in rows))
        h.NUM[f"trace|{ba}|nash_equals_naive"] = [same[-1], len(rows)]
        h.NUM[f"trace|{ba}|kappa_max"] = kap[-1]
    lines.append("Runs with naive $=$ Nash & "
                 + " & ".join(str(s) for s in same) + " \\\\")
    lines.append("Largest $\\kappa$ & "
                 + " & ".join(f"{k:.4f}" for k in kap) + " \\\\")
    lines += ["\\bottomrule", "\\end{tabular}"]
    h.write("trace.tex", lines, ["E11.json"],
            "\n% Mean over 24 alignments of the trace's clock x 3 draws of the "
            "jitter noise; reference share, 12-hour deadline.")


# ---------------------------------------------------------------------------
def ablation(h):
    """SHADE with one part removed, and operational metrics (E4, E7)."""
    d = h.load("E4_E7.json")
    e7, e4 = d["E7"], d["E4"]
    rows = [("Full SHADE", "\\shade{}, complete"),
            ("No externality adder", "No adder"),
            ("No own-load subtraction", "Own load not subtracted"),
            ("No own-congestion term", "No own-congestion term"),
            ("No damping ($\\gamma=1$)", "No damping ($\\gamma=1$)"),
            ("Adder coarsened to 3\\,h", "Adder in 3-hour blocks")]
    ops = [("Carbon-agnostic", "Carbon-agnostic"),
           ("Independent greedy", "Nash equilibrium"),
           ("Threshold deferral", "Threshold deferral"),
           ("Randomized jitter", "Randomized jitter"),
           ("SHADE (ours)", "\\shade{}")]
    lines = ["\\begin{tabular}{@{}lrr@{}}", "\\toprule",
             "\\emph{One part removed} & & Excess (\\%) \\\\", "\\midrule"]
    for k, name in rows:
        e = 100 * (e7[k] - 1)
        lines.append(f"{name} & & {'0.00' if abs(e) < 5e-3 else f'{e:.2f}'} \\\\")
        h.NUM[f"ablation|{name}"] = e7[k]
    lines += ["\\midrule", "\\emph{Shape of the load} & Peak/mean & "
              "$\\sum\\beta y^2/\\sum y$ \\\\", "\\midrule"]
    for k, name in ops:
        o = e4[k]
        lines.append(f"{name} & {o['p2m']:.2f} & {o['uplift']:.2f} \\\\")
        h.NUM[f"operations|{name}"] = [o["p2m"], o["uplift"]]
    lines += ["\\bottomrule", "\\end{tabular}"]
    h.write("ablation.tex", lines, ["E4_E7.json"],
            "\n% Means over three regions and twenty seeds; the last column is "
            "in g/kWh.")


# ---------------------------------------------------------------------------
def sweep(h):
    """One axis at a time around a synthetic reference point (V12)."""
    rows = h.load("V12.json")["rows"]
    axes = [("operators n", "Operators $n$", lambda v: str(v)),
            ("flexible share x", "Energy, $\\times$", lambda v: f"{v:g}"),
            ("congestion kappa", "Congestion $\\kappa_0$", lambda v: f"{v:g}"),
            ("deadline slack (h)", "Slack (h)",
             lambda v: str(v).replace("-", "--")),
            ("envelope cap frac", "Envelope, $\\times E_i$", lambda v: f"{v:g}"),
            ("size distribution", "Sizes",
             lambda v: {"equal": "equal", "lognormal": "log-normal",
                        "heavytail": "Pareto"}[v]),
            ("signal noise sigma", "Signal noise", lambda v: f"{v:g}"),
            ("aggregation error", "Sum error", lambda v: f"{v:g}")]
    lines = ["\\begin{tabular}{@{}llrr@{}}", "\\toprule",
             " & & Nash & Closed \\\\",
             "Varied & Values & (\\%) & (\\%) \\\\", "\\midrule"]
    allr = []
    for key, name, f in axes:
        r = [x for x in rows if x["axis"] == key]
        ne = [100 * (x["nash"] - 1) for x in r]
        cl = [100 * x["removed"] for x in r]
        allr += cl

        def rg(v, d=1):
            a, b = f"{min(v):.{d}f}", f"{max(v):.{d}f}"
            b = "100" if b == "100.0" else b
            a = "100" if a == "100.0" else a
            return a if a == b else f"{a}--{b}"
        lines.append(f"{name} & {', '.join(f(x['value']) for x in r)} & "
                     f"{rg(ne)} & {rg(cl)} \\\\")
        h.NUM[f"sweep|{key}"] = dict(nash=[min(ne), max(ne)],
                                     closed=[min(cl), max(cl)], n=len(r))
    h.NUM["sweep|all"] = dict(n=len(allr), min=min(allr), max=max(allr))
    lines += ["\\bottomrule", "\\end{tabular}"]
    h.write("sweep.tex", lines, ["V12.json"],
            "\n% Synthetic instances around n = 16, T = 24, kappa = 1; three "
            "seeds each; at most 60 rounds of the damped-broadcast variant.")


# ---------------------------------------------------------------------------
def privacy(h):
    """Operator-level differential privacy at the round count n needs (V7)."""
    rows = [r for r in h.load("V7.json")["rows"] if r.get("part") == "sweep"]
    eps = [0.5, 1.0, 2.0, 4.0, 8.0]
    lines = ["\\begin{tabular}{@{}rrlrrrrr@{}}", "\\toprule",
             " & & & \\multicolumn{5}{c}{Excess (\\%) at budget "
             "$\\epsilon_{\\mathrm{dp}}$} \\\\", "\\cmidrule(l){4-8}",
             "$n$ & $K$ & Noise & " + " & ".join(f"{e:g}" for e in eps)
             + " \\\\", "\\midrule"]
    for n in (8, 16, 32):
        for dp, name in (("laplace", "Laplace"), ("gaussian", "Gaussian")):
            r = {x["eps"]: x for x in rows if x["n"] == n and x["dp"] == dp}
            K = r[0.5]["K"]
            cells = [f"{100 * (r[e]['ratio'] - 1):.1f}" for e in eps]
            for e in eps:
                h.NUM[f"privacy|{n}|{dp}|{e}"] = r[e]["ratio"]
            lines.append((f"{n} & {K}" if dp == "laplace" else " & ")
                         + f" & {name} & " + " & ".join(cells) + " \\\\")
    lines += ["\\bottomrule", "\\end{tabular}"]
    h.write("privacy.tex", lines, ["V7.json"],
            "\n% Synthetic, T = 32, ten seeds.  K: rounds committed in advance."
            "  Laplace: basic composition; Gaussian: zCDP.")


# ---------------------------------------------------------------------------
def piecewise(h):
    """Synthetic kinked response: strategic share (V10), SHADE (V11)."""
    v10, v11 = h.load("V10.json")["rows"], h.load("V11.json")["rows"]
    lines = ["\\begin{tabular}{@{}rlrrrr@{}}", "\\toprule",
             " & & Nash & Strategic & \\multicolumn{2}{c}{\\shade{} closes "
             "(\\%), slope} \\\\", "\\cmidrule(l){5-6}",
             "$\\kappa_0$ & Jump & excess (\\%) & share (\\%) & smooth & true "
             "\\\\", "\\midrule"]
    for kap in (0.5, 1.0, 2.0, 4.0):
        for jump in (None, 3.0, 6.0, 12.0):
            a = next(r for r in v10 if r["kappa"] == kap and r["jump"] == jump)
            b = next((r for r in v11
                      if r["kappa"] == kap and r["jump"] == jump), None)
            c = ([f"{100 * b['removed_smooth']:.1f}",
                  f"{100 * b['removed_cliff']:.1f}"] if b else ["", ""])
            first = f"{kap:g}" if jump is None else ""
            name = "none" if jump is None else f"${jump:g}\\times$"
            lines.append(f"{first} & {name} & {100 * a['total']:.1f} & "
                         f"{100 * a['share']:.1f} & {c[0]} & {c[1]} \\\\")
            h.NUM[f"piecewise|{kap}|{jump}"] = dict(
                total=a["total"], strategic=a["share"],
                smooth=b and b["removed_smooth"], true=b and b["removed_cliff"])
        if kap != 4.0:
            lines.append("\\addlinespace")
    lines += ["\\bottomrule", "\\end{tabular}"]
    h.write("piecewise.tex", lines, ["V10.json", "V11.json"],
            "\n% Synthetic, n = 16, T = 24, four seeds.  Jump: slope past the "
            "headroom over the slope before it.  SHADE was run at kappa = 1, 2.")


# ---------------------------------------------------------------------------
def signal_bound(h):
    """Closure of the static rule under noise against its guarantee (R12)."""
    r = h.load("R12_spread_bound.json")["results"]
    lines = ["\\begin{tabular}{@{}lrrrrrr@{}}", "\\toprule",
             "Hourly & " + " & ".join(
                 f"\\multicolumn{{2}}{{c}}{{{NICE[b]}}}" for b in BAS) + " \\\\",
             "\\cmidrule(lr){2-3}\\cmidrule(lr){4-5}\\cmidrule(l){6-7}",
             "error" + " & meas. & guar." * 3 + " \\\\", "\\midrule"]
    for s in ("0.01", "0.02", "0.03", "0.05"):
        cells = []
        for ba in BAS:
            c = r[ba]["static_noise"][s]
            cells += [h.pct_c(c["closed"]["mean"]),
                      h.pct_c(c["closed_lb_lemma"]["mean"])]
            h.NUM[f"signal_bound|{ba}|{s}"] = [c["closed"]["mean"],
                                               c["closed_lb_lemma"]["mean"]]
        lines.append(f"{100 * float(s):.0f}\\% & " + " & ".join(cells) + " \\\\")
    lines += ["\\bottomrule", "\\end{tabular}"]
    h.write("signal_bound.tex", lines, ["R12_spread_bound.json"],
            "\n% % of the Nash-to-planner gap closed by the static rule: "
            "measured mean and the mean of its lower bound; six seeds x five "
            "draws.")


def run(h):
    for f in (regions, specs, identification, thresholds, trace, ablation,
              sweep, privacy, piecewise, signal_bound):
        f(h)
