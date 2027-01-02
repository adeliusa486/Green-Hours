"""LaTeX table bodies from the experiments N2 to N17.

Called by make_tables.py, which passes itself in as `h` for its helpers (load, write,
minus, pct, num, excess, NUM).  Every cell is read from a result file.  Captions are in
the paper and the supplement.
"""

BAS = ["CISO", "ERCO", "PJM"]
NICE = {"CISO": "CAISO", "ERCO": "ERCOT", "PJM": "PJM"}
TODAY = 0.0038
GRIDS = " & ".join(NICE[b] for b in BAS)


def heads(groups, width=3, first=2):
    """Two header rows: group titles with rules below, ready for the column names."""
    cells, rules, c = [], [], first
    for name in groups:
        cells.append(f"\\multicolumn{{{width}}}{{c}}{{{name}}}")
        rules.append(f"\\cmidrule(lr){{{c}-{c + width - 1}}}")
        c += width
    return " & " + " & ".join(cells) + " \\\\", "".join(rules)


# ------------------------------------------------------------------- main text
def main_rules(h):
    """Table 1: excess of nine rules on four workloads and three grids (N5)."""
    d = h.load("N5.json")
    if d is None:
        return
    t = d["table"]
    cols = [("generated", 0, TODAY), ("trace", 0, TODAY), ("delay", 0.1, TODAY),
            ("generated", 0, 0.05)]
    rows = [("agnostic", "Carbon-agnostic"), ("naive", "Naive"),
            ("nash", "Nash equilibrium"), ("threshold", "Threshold"),
            ("jitter", "Jitter"), None, ("static", "Fixed MEF"),
            ("best cap", "Fixed MEF, best cap"),
            ("groups 8", "Eight groups in turn"), ("shade", "\\shade{}")]
    a, b = heads(["generated", "Azure trace", "delay costs", "generated"])
    lines = ["\\begin{tabular}{@{}l" + "rrr" * 4 + "@{}}", "\\toprule",
             " & \\multicolumn{9}{c}{Flexible load at 0.38\\% of demand}"
             " & \\multicolumn{3}{c}{5\\% of demand} \\\\",
             "\\cmidrule(lr){2-10}\\cmidrule(l){11-13}", a, b,
             "Rule & " + " & ".join([GRIDS] * 4) + " \\\\", "\\midrule"]
    for r in rows:
        if r is None:
            lines.append("\\midrule")
            continue
        cells = []
        for kind, par, s in cols:
            for ba in BAS:
                v = t[f"{kind}|{par}|{s}|{ba}"]["cost"][r[0]]
                cells.append(h.excess(v["mean"]))
                h.NUM[f"main|{kind}|{par}|{s}|{ba}|{r[0]}"] = v
        lines.append(f"{r[1]} & " + " & ".join(cells) + " \\\\")
    h.write("MainRules.tex", lines + ["\\bottomrule", "\\end{tabular}"], ["N5.json"])


def uncertainty(h):
    """Closure of the fixed factor and of SHADE when the factors are re-estimated on
    resampled weeks (N2)."""
    d = h.load("N2.json")
    if d is None:
        return
    shares = ["0.0038", "0.02", "0.05"]
    a, b = heads(["0.38\\%", "2\\%", "5\\%"], 2)
    lines = ["\\begin{tabular}{@{}l" + "cc" * 3 + "@{}}", "\\toprule", a, b,
             " & " + " & ".join(["Fixed & \\shade{}"] * 3) + " \\\\", "\\midrule"]
    p = lambda v: h.minus(f"{100 * v:.0f}")
    for ba in BAS:
        mid, band = [], []
        for s in shares:
            for k in ("static", "shade"):
                q = d["boot"][ba][s][k]["q"]
                mid.append(p(q[1]))
                band.append(f"[{p(q[0])}, {p(q[2])}]")
                h.NUM[f"uncertainty|{ba}|{s}|{k}"] = q
        lines += [f"{NICE[ba]} & " + " & ".join(mid) + " \\\\",
                  " & " + " & ".join(band) + " \\\\"]
    h.write("Uncertainty.tex", lines + ["\\bottomrule", "\\end{tabular}"], ["N2.json"])


def best_fixed(day, when="ahead"):
    """The fixed factor whose block size (MW) turned out best over the year."""
    return min((k for k in day[when] if k.startswith("static")),
               key=lambda k: day[when][k])


def dispatch(h):
    """Emissions per flexible MWh on RTS-GMLC, day ahead and in real time (N8)."""
    d = h.load("N8.json")
    if d is None:
        return
    shares = ["0.0038", "0.01", "0.02", "0.05"]
    names = ["0.38", "1", "2", "5"]
    a, b = heads(["Day ahead", "Real time"], 4)
    lines = ["\\begin{tabular}{@{}l" + "rrrr" * 2 + "@{}}", "\\toprule", a, b,
             "Flexible share (\\%) & " + " & ".join(names * 2) + " \\\\", "\\midrule"]
    rows = [("nash", "Nash equilibrium"), (None, "Fixed MEF, best"),
            ("groups 8", "Eight groups"), ("shade", "\\shade{}"),
            ("planner", "Optimum")]
    for key, name in rows:
        cells = []
        for when in ("ahead", "real"):
            for s in shares:
                day = d["day"][s]
                k = key or best_fixed(day, when)
                cells.append(f"{day[when][k]:.0f}")
                h.NUM[f"dispatch|{when}|{s}|{key or 'best fixed'}"] = dict(
                    value=day[when][k], rule=k)
        lines.append(f"{name} & " + " & ".join(cells) + " \\\\")
    h.write("Dispatch.tex", lines + ["\\bottomrule", "\\end{tabular}"], ["N8.json"])


SEASON = [("nash", "Nash equilibrium"), ("static estimated", "Fixed, estimated"),
          ("static 100", "Fixed, true, $q=100$"), ("static 400", "Fixed, true, $q=400$"),
          ("shade other half", "\\shade{}, other half"), ("shade", "\\shade{}, true curve"),
          ("planner", "Optimum")]
RULES = [("agnostic", "Carbon-agnostic"), ("naive", "Naive"),
         ("nash", "Nash equilibrium"), ("threshold", "Threshold"), ("jitter", "Jitter"),
         None, ("static", "Fixed MEF"), ("best cap", "Fixed MEF, best cap"),
         ("groups 2", "Two groups in turn"), ("groups 4", "Four groups"),
         ("groups 8", "Eight groups"), ("groups 32", "One agent per group"),
         ("shade", "\\shade{}")]


# ----------------------------------------------------------------- supplement
def rule_table(h, name, cols, titles):
    """Excess of all rules, one block of three grids per column of N5."""
    d = h.load("N5.json")
    if d is None:
        return
    a, b = heads(titles)
    lines = ["\\begin{tabular}{@{}l" + "rrr" * len(cols) + "@{}}", "\\toprule", a, b,
             "Rule & " + " & ".join([GRIDS] * len(cols)) + " \\\\", "\\midrule"]
    for r in RULES:
        if r is None:
            lines.append("\\midrule")
            continue
        cells = []
        for kind, par, s in cols:
            for ba in BAS:
                v = d["table"][f"{kind}|{par}|{s}|{ba}"]["cost"][r[0]]
                cells.append(h.excess(v["mean"]))
                h.NUM[f"rules|{kind}|{par}|{s}|{ba}|{r[0]}"] = v
        lines.append(f"{r[1]} & " + " & ".join(cells) + " \\\\")
    h.write(name, lines + ["\\bottomrule", "\\end{tabular}"], ["N5.json"])


def high(h):
    rule_table(h, "High.tex", [("generated", 0, s) for s in (0.02, 0.05, 0.1, 0.2)],
               ["2\\%", "5\\%", "10\\%", "20\\%"])


def delay(h):
    rule_table(h, "Delay.tex", [("delay", m, s) for s in (TODAY, 0.05) for m in (0.1, 0.3)],
               ["mean $\\lambda_i$ 10\\%, share 0.38\\%", "30\\%, 0.38\\%",
                "10\\%, 5\\%", "30\\%, 5\\%"])


def holdout(h):
    """Estimate in one period, score in another (N2): fixed factor / SHADE."""
    d = h.load("N2.json")
    if d is None:
        return
    p = lambda v: h.minus(f"{100 * v:.0f}")
    names = {"2024H2 -> 2025H1": "H2 $\\to$ H1", "2025H1 -> 2024H2": "H1 $\\to$ H2",
             "odd -> even weeks": "odd $\\to$ even", "even -> odd weeks": "even $\\to$ odd"}
    lines = ["\\begin{tabular}{@{}llccc@{}}", "\\toprule",
             " & Estimated $\\to$ scored & 0.38\\% & 2\\% & 5\\% \\\\", "\\midrule"]
    for k, ba in enumerate(BAS):
        if k:
            lines.append("\\addlinespace")
        for j, (key, name) in enumerate(names.items()):
            cells = []
            for s in ("0.0038", "0.02", "0.05"):
                q = d["holdout"][ba][key]["closure"][s]
                cells.append(f"{p(q[0])}\\,/\\,{p(q[1])}")
                h.NUM[f"holdout|{ba}|{key}|{s}"] = q
            lines.append(f"{NICE[ba] if j == 0 else ''} & {name} & " + " & ".join(cells)
                         + " \\\\")
    h.write("Holdout.tex", lines + ["\\bottomrule", "\\end{tabular}"], ["N2.json"])


def dispatch_full(h):
    d = h.load("N8.json")
    if d is None:
        return
    shares = ["0.0038", "0.01", "0.02", "0.05"]
    a, b = heads(["Day ahead, flexible share", "Real time, flexible share"], 4)
    lines = ["\\begin{tabular}{@{}l" + "rrrr" * 2 + "@{}}", "\\toprule", a, b,
             "Rule & " + " & ".join(["0.38\\%", "1\\%", "2\\%", "5\\%"] * 2) + " \\\\",
             "\\midrule"]
    blocks = [("static %d" % q, "Fixed, $q=%d$" % q) for q in (5, 50, 100, 200, 400)]
    rows = [("agnostic", "Carbon-agnostic"), ("naive", "Naive"),
            ("nash", "Nash equilibrium"), None, *blocks, ("groups 8", "Eight groups"),
            ("shade", "\\shade{}"), ("planner", "Optimum")]
    for r in rows:
        if r is None:
            lines.append("\\midrule")
            continue
        cells = []
        for when in ("ahead", "real"):
            for s in shares:
                day = d["day"][s]
                v, c = day[when][r[0]], day[when + "_closed"][r[0]]
                cells.append(f"{v:.0f} [{h.minus(f'{100 * c[0]:.0f}')}]")
                h.NUM[f"dispatchfull|{when}|{s}|{r[0]}"] = dict(value=v, closed=c)
        lines.append(f"{r[1]} & " + " & ".join(cells) + " \\\\")
    h.write("DispatchFull.tex", lines + ["\\bottomrule", "\\end{tabular}"], ["N8.json"])


def season(h):
    """One schedule per half-year on RTS-GMLC, scored on the mean true response."""
    d = h.load("N8Season.json")
    if d is None:
        return
    shares = ["0.0038", "0.01", "0.02", "0.05"]
    a, b = heads(["January--June", "July--December"], 4)
    lines = ["\\begin{tabular}{@{}l" + "rrrr" * 2 + "@{}}", "\\toprule", a, b,
             " & " + " & ".join(["0.38\\%", "1\\%", "2\\%", "5\\%"] * 2) + " \\\\",
             "\\midrule"]
    for key, name in SEASON:
        cells = []
        for half in ("Jan-Jun", "Jul-Dec"):
            for s in shares:
                v = d[half]["shares"][s][key]
                cells.append(f"{v:.0f}")
                h.NUM[f"season|{half}|{s}|{key}"] = v
        lines.append(f"{name} & " + " & ".join(cells) + " \\\\")
    h.write("Season.tex", lines + ["\\bottomrule", "\\end{tabular}"], ["N8Season.json"])


def protocol(h):
    """Rounds until the certificate of a run falls below three levels (N3)."""
    d = h.load("N3.json")
    if d is None:
        return
    lines = ["\\begin{tabular}{@{}lrrr@{}}", "\\toprule",
             "Proven gap below & $10^{-2}$ & $10^{-4}$ & $10^{-6}$ \\\\", "\\midrule"]

    def row(kind, key, name):
        q = d[kind][f"0.05|{key}"]["rounds"]
        h.NUM[f"protocol|{kind}|{key}"] = q
        lines.append(f"{name} & " + " & ".join(
            f"{int(a + 0.5):,} ({b:,.0f})" for a, b in zip(q["median"], q["max"]))
            + " \\\\")
    title = lambda t: lines.append("\\multicolumn{4}{@{}l}{\\emph{%s}} \\\\" % t)
    title("\\shade{}, all agents answer")
    for n in (8, 32, 128, 512, 2048):
        row("scale", n, f"\\quad {n:,} agents")
    title("Gradient steps on a broadcast price")
    for n in (8, 32, 128):
        row("gradient", n, f"\\quad {n} agents")
    title("\\shade{} with 32 agents, a random part answers")
    for p, t in ((0.5, "half"), (0.2, "a fifth"), (0.1, "a tenth")):
        row("dropout", f"('line', {p})", f"\\quad {t}")
    h.write("Protocol.tex", lines + ["\\bottomrule", "\\end{tabular}"], ["N3.json"])


def years(h):
    """Two years of learning on the calibrated games (N10)."""
    d = h.load("N10.json")
    if d is None:
        return
    d = d["smooth"]
    shares = ("0.0038", "0.05")
    a, b = heads(["Flexible share 0.38\\%", "Flexible share 5\\%"])
    lines = ["\\begin{tabular}{@{}l" + "rrr" * 2 + "@{}}", "\\toprule", a, b,
             " & " + " & ".join([GRIDS] * 2) + " \\\\", "\\midrule"]
    title = lambda t: lines.append("\\multicolumn{7}{@{}l}{\\emph{%s}} \\\\" % t)

    def row(name, run, f):
        cells = []
        for s in shares:
            for ba in BAS:
                q = d[f"{ba}|{s}"]["runs"][run]
                h.NUM[f"years|{ba}|{s}|{run}"] = dict(closed=q["closed"], days90=q["days90"])
                cells.append(f(q))
        lines.append(f"\\quad {name} & " + " & ".join(cells) + " \\\\")

    def last(q):
        v = round(100 * q["closed"][-1])
        return h.minus(f"{v + 0:.0f}")

    def days(q):
        t = q["days90"]
        if t["median"] is None:
            return f"-- ({t['never']})"
        return f"{int(t['median'] + 0.5)} ({t['max']})"
    title("Average factor: share of the gap closed after two years (\\%)")
    for name, k in (("gradient", "gradient"), ("leader", "leader"),
                    ("perturbed leader", "perturbed")):
        row(name, f"average|{k}", last)
    title("\\shade{}: days until 90\\% of the gap is closed for good")
    row("gradient", "shade|gradient", days)
    row("gradient, from the equilibrium", "shade|gradient|switch", days)
    row("leader", "shade|leader", days)
    row("perturbed leader", "shade|perturbed", days)
    title("Fixed marginal factor: share of the gap closed after two years (\\%)")
    row("gradient", "fixed|gradient", last)
    h.write("Years.tex", lines + ["\\bottomrule", "\\end{tabular}"], ["N10.json"])


def days(h):
    """Learning on real days with measured curtailment (N10)."""
    d = h.load("N10.json")
    if d is None:
        return
    d = d["days"]
    shares, marks = ("0.0038", "0.019"), ("30", "61", "91", "183", "366", "732")
    a, b = heads(["Flexible share 0.38\\%, round", "Flexible share 1.9\\%, round"], 6)
    lines = ["\\begin{tabular}{@{}l" + "rrrrrr" * 2 + "@{}}", "\\toprule", a, b,
             "Rule and charge & " + " & ".join(marks * 2) + " \\\\", "\\midrule"]
    rows = [("gradient|exact|0.0", "Gradient, factor of the day"),
            ("leader|exact|0.0", "Leader, factor of the day"),
            ("perturbed|exact|0.0", "Perturbed leader, factor of the day"), None,
            ("gradient|daily|0.05", "Gradient, new 5\\% error every day"),
            ("gradient|daily|0.2", "Gradient, new 20\\% error every day"),
            ("gradient|constant|0.05", "Gradient, constant 5\\% error"),
            ("gradient|constant|0.2", "Gradient, constant 20\\% error")]
    for r in rows:
        if r is None:
            lines.append("\\addlinespace")
            continue
        cells = []
        for s in shares:
            q = d[s]["runs"][r[0]]
            h.NUM[f"days|{s}|{r[0]}"] = q
            cells += [h.minus(f"{100 * q['closed'][m]['mean']:.0f}") for m in marks]
        lines.append(f"{r[1]} & " + " & ".join(cells) + " \\\\")
    lines.append("\\midrule")
    for k, name in (("static", "Fixed marginal factor of the smooth model"),
                    ("smooth", "\\shade{} on the smooth model"),
                    ("best_fixed", "Best ranking of the hours")):
        cells = [f"\\multicolumn{{6}}{{r}}{{{100 * d[s][k]['mean']:.0f}}}" for s in shares]
        for s in shares:
            h.NUM[f"days|{s}|{k}"] = d[s][k]
        lines.append(f"{name} & " + " & ".join(cells) + " \\\\")
    h.write("Days.tex", lines + ["\\bottomrule", "\\end{tabular}"], ["N10.json"])


def adoption(h):
    """Footprints of adopters and others when half of the agents adopt (N11)."""
    d = h.load("N11.json")
    if d is None:
        return
    d = d["results"]
    a, b = heads(["Flexible share 0.38\\%", "Flexible share 5\\%"])
    lines = ["\\begin{tabular}{@{}l" + "rrr" * 2 + "@{}}", "\\toprule", a, b,
             " & " + " & ".join([GRIDS] * 2) + " \\\\", "\\midrule"]
    title = lambda t: lines.append("\\multicolumn{7}{@{}l}{\\emph{%s}} \\\\" % t)

    def row(name, f, key):
        cells = []
        for s in ("0.0038", "0.05"):
            for ba in BAS:
                v = f(d[f"{ba}|{s}"])
                h.NUM[f"adoption|{ba}|{s}|{key}"] = v
                cells.append(h.minus(f"{v:.1f}" if key.startswith("alone") else f"{v:.0f}"))
        lines.append(f"\\quad {name} & " + " & ".join(cells) + " \\\\")
    title("Share of the gap closed (\\%), random order")
    for f, t in (("0.125", "an eighth of the agents"), ("0.25", "a quarter"),
                 ("0.5", "half"), ("0.75", "three quarters")):
        row(t, lambda q, f=f: 100 * q["mixes"][f"random|{f}"]["closed"], f"closed {f}")
    title("Half of the agents adopt: kg per MWh in today's reports")
    for k, t in (("book_in", "adopters"), ("book_out", "others")):
        row(t, lambda q, k=k: q["mixes"]["random|0.5"][k], k)
    title("Half of the agents adopt: kg per MWh caused")
    for k, t in (("true_in", "adopters"), ("true_out", "others")):
        row(t, lambda q, k=k: q["mixes"]["random|0.5"][k], k)
    title("One agent alone moves to its least harmful plan: change (\\%)")
    row("emissions in its report", lambda q: 100 * q["alone"]["book_change"], "alone book")
    row("emissions that it causes", lambda q: 100 * q["alone"]["true_change"], "alone true")
    h.write("Adoption.tex", lines + ["\\bottomrule", "\\end{tabular}"], ["N11.json"])


def mixed(h):
    """The game with other kinds of agents (N12)."""
    d = h.load("N12.json")
    if d is None:
        return
    d = d["results"]
    a, b = heads(["Excess of the equilibrium (\\%)", "Fixed factor closes (\\%)"])
    lines = ["\\begin{tabular}{@{}l" + "rrr" * 2 + "@{}}", "\\toprule", a, b,
             "Load held by datacenters & " + " & ".join([GRIDS] * 2) + " \\\\", "\\midrule"]
    for s, t in (("0.0038", "0.38"), ("0.019", "1.9")):
        lines.append("\\multicolumn{7}{@{}l}{\\emph{Flexible share %s\\%%}} \\\\" % t)
        for p in ("1.0", "0.75", "0.5", "0.25", "0.0"):
            q = [d[f"{ba}|{s}|{p}"] for ba in BAS]
            for ba, v in zip(BAS, q):
                h.NUM[f"mixed|{ba}|{s}|{p}"] = v
            lines.append(f"\\quad {100 * float(p):.0f}\\% & " + " & ".join(
                [f"{100 * v['nash']:.1f}" for v in q]
                + [f"{100 * v['static_closed']:.1f}" for v in q]) + " \\\\")
    h.write("Mixed.tex", lines + ["\\bottomrule", "\\end{tabular}"], ["N12.json"])


def settlement(h):
    """What agents report under SHADE, the pivotal surcharge and false plans (N6)."""
    d = h.load("N6.json")
    if d is None:
        return
    d, A = d["calibrated"], d["attack"]
    a, b = heads(["Share 0.38\\%", "Share 5\\%"])
    lines = ["\\begin{tabular}{@{}l" + "rrr" * 2 + "@{}}", "\\toprule", a, b,
             " & " + " & ".join([GRIDS] * 2) + " \\\\", "\\midrule"]
    for key, name, f in (
            ("reported_over_average", "Report\\,/\\,today's", 1),
            ("premium_mean", "Surcharge, all", 100),
            ("premium_max", "Surcharge, max", 100),
            ("lie_bound_max", "Bound, lie", 100)):
        cells = []
        for s in ("0.0038", "0.05"):
            for ba in BAS:
                v = d[f"{ba}|{s}"][key]
                h.NUM[f"settlement|{ba}|{s}|{key}"] = v
                cells.append(f"{f * v:.2f}")
        lines.append(f"{name} & " + " & ".join(cells) + " \\\\")
    lines += ["\\bottomrule", "\\end{tabular}"]
    h.write("Settlement.tex", lines, ["N6.json"])
    ns = list(A)
    lines = ["\\begin{tabular}{@{}l" + "r" * len(ns) + "@{}}", "\\toprule",
             "Number of agents & " + " & ".join(ns) + " \\\\", "\\midrule"]
    for key, stat, name in (("gain", "mean", "Saving, mean (\\%)"),
                            ("gain", "max", "Saving, largest (\\%)"),
                            ("gain_pivotal", "max", "Pivotal rule, largest (\\%)"),
                            ("emissions", "max", "Emissions, largest rise (\\%)")):
        cells = []
        for n in ns:
            v = A[n][key][stat]
            h.NUM[f"attack|{n}|{key}|{stat}"] = v
            cells.append(h.minus(f"{100 * v + 0.0:.2f}").replace("$-$0.00", "0.00"))
        lines.append(f"{name} & " + " & ".join(cells) + " \\\\")
    h.write("Attack.tex", lines + ["\\bottomrule", "\\end{tabular}"], ["N6.json"])


def slopes(h):
    """SHADE on slopes that are wrong by a factor or come from other estimates (N4)."""
    d = h.load("N4.json")
    if d is None:
        return
    d = d["wrong"]
    shares = ("0.0038", "0.02", "0.05", "0.1")
    a, b = heads(["Share 0.38\\%", "2\\%", "5\\%", "10\\%"])
    lines = ["\\begin{tabular}{@{}l" + "rrr" * 4 + "@{}}", "\\toprule", a, b,
             "Slopes published & " + " & ".join([GRIDS] * 4) + " \\\\", "\\midrule"]

    def row(name, f, key):
        cells = []
        for s in shares:
            for ba in BAS:
                v = 100 * f(d[f"{ba}|{s}"])
                h.NUM[f"slopes|{ba}|{s}|{key}"] = v
                cells.append(h.minus(f"{v:.0f}"))
        lines.append(f"{name} & " + " & ".join(cells) + " \\\\")
    for k, name in (("0.0", "zero (a fixed factor)"), ("0.25", "a quarter of the true ones"),
                    ("0.5", "half"), ("2.0", "twice"), ("4.0", "four times")):
        row(name, lambda q, k=k: q[k]["closed"], k)
    skip = {"static_closed", "0.0", "0.25", "0.5", "2.0", "4.0"}
    row("other estimates, worst", lambda q: min(v["closed"] for k, v in q.items()
                                                if k not in skip), "other worst")
    h.write("Slopes.tex", lines + ["\\bottomrule", "\\end{tabular}"], ["N4.json"])


def backtest(h):
    """Curve built from past curtailment, scored on the following week (N7)."""
    d = h.load("N7.json")
    if d is None:
        return
    d = d["summary"]
    a, b = heads(["0.38\\%", "1.9\\%", "5\\%"], 2)
    lines = ["\\begin{tabular}{@{}l" + "rr" * 3 + "@{}}", "\\toprule", a, b,
             " & " + " & ".join(["2024 & 2025"] * 3) + " \\\\", "\\midrule"]
    for k, name in (("static", "Fixed MEF, smooth"), ("static_past", "Fixed MEF, past curve"),
                    ("shade_smooth", "\\shade{}, smooth"),
                    ("shade_past_7", "\\shade{}, past 7 days"),
                    ("shade_past_14", "\\shade{}, past 14 days"),
                    ("shade_past_28", "\\shade{}, past 28 days")):
        cells = []
        for s in ("0.0038", "0.019", "0.05"):
            for y in ("2024", "2025"):
                v = d[f"{s}|{y}"][k]["closed"]
                h.NUM[f"backtest|{s}|{y}|{k}"] = d[f"{s}|{y}"][k]
                cells.append(h.minus(f"{100 * v:.0f}"))
        lines.append(f"{name} & " + " & ".join(cells) + " \\\\")
    h.write("Backtest.tex", lines + ["\\bottomrule", "\\end{tabular}"], ["N7.json"])


def tampered(h):
    """An adversary who moves the published factor by at most eps per hour (N13)."""
    d = h.load("N13.json")
    if d is None:
        return
    d = d["results"]
    eps = ("0.01", "0.02", "0.03", "0.05")
    a, b = heads(["Share 0.38\\%, tampering up to", "Share 2\\%, tampering up to"], 4, 3)
    lines = ["\\begin{tabular}{@{}ll" + "rrrr" * 2 + "@{}}", "\\toprule", " &" + a, b,
             " & & " + " & ".join(["1\\%", "2\\%", "3\\%", "5\\%"] * 2) + " \\\\", "\\midrule"]
    for j, ba in enumerate(BAS):
        if j:
            lines.append("\\addlinespace")
        for i, (k, name) in enumerate((("fixed", "fixed MEF, worst"), ("shade", "\\shade{}, worst"),
                                       ("fixed_random", "fixed MEF, random"),
                                       ("shade_random", "\\shade{}, random"))):
            cells = []
            for s in ("0.0038", "0.02"):
                for e in eps:
                    v = d[f"{ba}|{s}|{e}"][k]
                    h.NUM[f"tampered|{ba}|{s}|{e}|{k}"] = v
                    cells.append(h.minus(f"{100 * v:.0f}"))
            lines.append(f"{NICE[ba] if i == 0 else ''} & {name} & " + " & ".join(cells)
                         + " \\\\")
    h.write("Tampered.tex", lines + ["\\bottomrule", "\\end{tabular}"], ["N13.json"])


def epa(h):
    """The games of Table 1 with EPA's plant records as the truth (N14)."""
    d = h.load("N14.json")
    if d is None:
        return
    shares = (("0.0038", "0.38\\%"), ("0.01", "1\\%"), ("0.02", "2\\%"), ("0.05", "5\\%"))
    a, b = heads([f"Share {t}" for _, t in shares])
    lines = ["\\begin{tabular}{@{}l" + "rrr" * 4 + "@{}}", "\\toprule", a, b,
             "Rule & " + " & ".join([" & ".join(NICE[x] for x in BAS)] * 4) + " \\\\",
             "\\midrule"]
    rows = (("agnostic", "Carbon-agnostic"), ("naive", "Naive"), ("nash", "Nash equilibrium"),
            ("threshold", "Threshold"), ("jitter", "Jitter"), None,
            ("fixed", "Fixed MEF"), ("best cap", "Fixed MEF, best cap"),
            ("fixed 2022", "Fixed MEF of 2022"), ("fixed ours", "Fixed MEF, ours"), None,
            ("groups", "Eight groups in turn"), ("shade", "\\shade{}"),
            ("shade 2022", "\\shade{}, curves of 2022"),
            ("shade ours", "\\shade{}, ours"))
    for r in rows:
        if r is None:
            lines.append("\\midrule")
            continue
        cells = []
        for s, _ in shares:
            for x in BAS:
                v = 100 * (d["table"][f"cubic|{s}|{x}"]["cost"][r[0]] - 1)
                h.NUM[f"epa|{s}|{x}|{r[0]}"] = v
                cells.append(f"{max(v, 0):.2f}")
        lines.append(f"{r[1]} & " + " & ".join(cells) + " \\\\")
    h.write("EpaCurves.tex", lines + ["\\bottomrule", "\\end{tabular}"], ["N14.json"])


def daily(h):
    """The real grids with one game per day (N15) next to those of the average day."""
    d, avg, main = (h.load(f"{n}.json") for n in ("N15", "N14", "N5"))
    if d is None:
        return
    shares = (("0.0038", "0.38\\%"), ("0.05", "5\\%"))
    before = {"epa cubic": lambda s, x: avg["table"][f"cubic|{s}|{x}"]["cost"]["nash"],
              "ours 23": lambda s, x: avg["own"][f"{s}|{x}"]["cost"]["nash"],
              "ours 24": lambda s, x: main["table"][f"generated|0|{s}|{x}"]["cost"]["nash"]
              ["mean"]}
    a, b = heads([f"Share {t}" for _, t in shares], 7)
    lines = ["\\begin{tabular}{@{}l" + "rrrrrrr" * 2 + "@{}}", "\\toprule", a, b,
             " & " + " & ".join(["\\multicolumn{3}{c}{Excess (\\%)}"
                                 " & \\multicolumn{2}{c}{Factors of the day}"
                                 " & \\multicolumn{2}{c}{Mean factors}"] * 2) + " \\\\",
             "Truth and grid & " + " & ".join(
                 ["average & single & (arrival) & fixed & \\shade{} & fixed & \\shade{}"]
                 * 2) + " \\\\", "\\midrule"]
    for k, title in (("epa cubic", "EPA's plant records, 2023"),
                     ("ours 23", "Our regression, 2023"), ("ours 24", "Our regression, 2024")):
        lines.append("\\multicolumn{15}{@{}l}{\\emph{%s}} \\\\" % title)
        for x in BAS:
            cells = []
            for s, _ in shares:
                q = d["table"][f"{k}|{s}|{x}"]
                v = dict(avg=100 * (before[k](s, x) - 1),
                         nash=100 * (q["cost"]["nash"] - 1),
                         agnostic=100 * (q["cost"]["agnostic"] - 1))
                c = {r: 100 * q["closed"][r] for r in ("fixed", "shade", "fixed mean",
                                                       "shade mean")}
                h.NUM[f"daily|{k}|{s}|{x}"] = dict(v, **c)
                cells += [f"{v[r]:.2f}" for r in ("avg", "nash", "agnostic")]
                cells += [h.minus(f"{c[r]:.0f}") for r in c]
            lines.append(f"\\quad {NICE[x]} & " + " & ".join(cells) + " \\\\")
    h.write("Daily.tex", lines + ["\\bottomrule", "\\end{tabular}"],
            ["N15.json", "N14.json", "N5.json"])


def moving(h):
    """Agents that may also change the grid (N17)."""
    d = h.load("N17.json")
    if d is None:
        return
    shares = ((0.001, "0.1\\%"), (TODAY, "0.38\\%"), (0.01, "1\\%"))
    a, b = heads([f"Share {t}" for _, t in shares], 4)
    lines = ["\\begin{tabular}{@{}r" + "rrrr" * 3 + "@{}}", "\\toprule", a, b,
             "Mobile & " + " & ".join(["arrival & equil. & fixed & cap"] * 3) + " \\\\",
             "\\midrule"]
    for q in (0.0, 0.25, 0.5, 1.0):
        cells = []
        for s, _ in shares:
            e = d["main"][f"{s}|{q}"]
            cells += [f"{100 * (e['cost'][k] - 1):.1f}" for k in ("arrival", "nash")]
            cells += [f"{100 * e['closed'][k]:.1f}" for k in ("fixed", "best cap")]
            h.NUM[f"moving|{s}|{q}"] = dict(cost=e["cost"], closed=e["closed"])
        lines.append(f"{100 * q:.0f}\\% & " + " & ".join(cells) + " \\\\")
    h.write("Moving.tex", lines + ["\\bottomrule", "\\end{tabular}"], ["N17.json"])


def run(h):
    moving(h)
    daily(h)
    epa(h)
    settlement(h)
    slopes(h)
    backtest(h)
    tampered(h)
    protocol(h)
    years(h)
    days(h)
    adoption(h)
    mixed(h)
    main_rules(h)
    uncertainty(h)
    dispatch(h)
    high(h)
    delay(h)
    holdout(h)
    dispatch_full(h)
    season(h)
