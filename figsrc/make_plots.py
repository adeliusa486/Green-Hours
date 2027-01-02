"""Write the plotted figures of the paper and the supplement as pgfplots code.

Usage:  python make_plots.py      (then python build_figures.py)

Paper: FigFactors.tex, FigLearning.tex, FigThresholds.tex.  Supplement:
FigRegions.tex, FigStrategic.tex, FigNoise.tex, FigEpa.tex.  Every coordinate is read
from artifact/results: E1.json (hourly factors and slopes), N10.json (learning agents),
E9.json (threshold sweep), N11.json (partial adoption), R11_measured_cliff.json
(measured curtailment), V2.json (noise in the signal) and N14.json (factors from EPA's
plant records).  Color is the region, and the three hues pass the usual checks for color
vision, contrast and separation.  Dash patterns repeat the information for grayscale
print.
"""
import json
import os

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
RES = os.path.join(HERE, "..", "..", "artifact", "results")
if not os.path.isdir(RES):                       # figsrc/ next to results/
    RES = os.path.join(HERE, "..", "results")

COLOURS = r"""\definecolor{rCA}{HTML}{007E9B}
\definecolor{rER}{HTML}{D07A2A}
\definecolor{rPJ}{HTML}{8E2F4F}
"""
STYLE = r"""  scale only axis, clip=true,
  tick label style={font=\figfont, inner sep=1.5pt},
  /pgf/number format/assume math mode=true,
  label style={font=\figfont, inner sep=1pt},
  title style={font=\figfont, anchor=base west,
               at={(0,1)}, inner sep=0pt, yshift=-1.6pt},
  grid=major, grid style={gray!16, line width=0.5pt},
  axis line style={gray!55, line width=0.5pt}, tick style={draw=none},
  every axis plot/.append style={line width=0.95pt, line join=round},
"""


def coords(xs, ys, nd=1):
    return " ".join(f"({x:g},{y:.{nd}f})" for x, y in zip(xs, ys))


def fig_factors():
    e1 = json.load(open(os.path.join(RES, "E1.json"), encoding="utf-8"))
    p = e1["regions"]
    ca = p["CISO"]
    h = range(24)
    aef, mef = ca["aef_h"], ca["mef_h"]
    r = np.array(mef) / np.array(aef)
    k = int(np.argmax(r))
    print("CAISO: AEF max/min %.2f, MEF max/min %.2f, largest ratio %.2f at hour %d"
          % (max(aef) / min(aef), max(mef) / min(mef), r[k], k))
    out = [
        "% Figure 1, written by make_plots.py from E1.json: do not edit by hand.",
        COLOURS + r"\begin{tikzpicture}",
        r"\begin{axis}[name=a,", STYLE + r"""  width=3.62cm, height=2.12cm,
  xmin=-0.4, xmax=23.4, xtick={0,6,12,18}, xticklabels={0:00,6:00,12:00,18:00},
  ymin=0, ymax=560, ytick={200,400},
  title={(a) CAISO, g\,CO$_2$/kWh},
]""",
        r"\addplot[name path=hi, draw=none, forget plot] coordinates {%s};"
        % coords(h, ca["mef_hi_h"]),
        r"\addplot[name path=lo, draw=none, forget plot] coordinates {%s};"
        % coords(h, ca["mef_lo_h"]),
        r"\addplot[name path=ca, draw=none, forget plot] coordinates {%s};"
        % coords(h, aef),
        r"\addplot[name path=cm, draw=none, forget plot] coordinates {%s};"
        % coords(h, mef),
        r"\addplot[rCA!9, draw=none] fill between[of=cm and ca];",
        r"\addplot[rCA!32, draw=none] fill between[of=hi and lo];",
        r"\addplot[rCA, dash pattern=on 3pt off 1.4pt] coordinates {%s};" % coords(h, mef),
        r"\addplot[rCA] coordinates {%s};" % coords(h, aef),
        r"\draw[black!65, line width=0.5pt, {Bar[width=2.6pt]}-{Bar[width=2.6pt]}]"
        r" (axis cs:%d,%.1f) -- (axis cs:%d,%.1f);" % (k, aef[k], k, mef[k]),
        r"\node[font=\figfont, anchor=west, inner sep=1.5pt]"
        r" at (axis cs:%d,%.0f) {%.1f$\times$};" % (k, 0.5 * (aef[k] + mef[k]), r[k]),
        r"\node[font=\figfont, anchor=south, inner sep=1.5pt]"
        r" at (axis cs:12.4,452) {marginal};",
        r"\node[font=\figfont, anchor=north west, inner sep=1.5pt]"
        r" at (axis cs:14.6,128) {average};",
        r"\end{axis}",
        r"\begin{axis}[at={(a.south east)}, anchor=south west, xshift=0.62cm,",
        STYLE + r"""  width=3.62cm, height=2.12cm,
  xmin=-0.4, xmax=23.4, xtick={0,6,12,18}, xticklabels={0:00,6:00,12:00,18:00},
  ymin=0, ymax=0.76, ytick={0.2,0.4,0.6}, yticklabels={0.2,0.4,0.6},
  title={(b) unpriced share $\eta_t$},
]"""]
    style = {"CISO": "rCA", "ERCO": "rER, dash pattern=on 4pt off 1.3pt",
             "PJM": "rPJ, dash pattern=on 3pt off 1.2pt on 0.9pt off 1.2pt"}
    for ba in ("CISO", "ERCO", "PJM"):
        out.append(r"\addplot[%s] coordinates {%s};" % (style[ba], coords(h, p[ba]["eta_h"], 4)))
    lab = r"\node[font=\figfont, anchor=%s, inner sep=1.5pt] at (axis cs:%s) {%s};"
    out += [lab % ("west", "15.2,0.655", "CAISO"),
            lab % ("south", "12.6,0.492", "ERCOT"),
            lab % ("north", "13.4,0.335", "PJM"),
            r"\end{axis}",
            r"\path[use as bounding box] (current bounding box.south west)"
            r" rectangle (current bounding box.north east);",
            r"\end{tikzpicture}"]
    return "\n".join(out) + "\n"


REGIONS = (("CISO", "CAISO", "rCA"), ("ERCO", "ERCOT", "rER"), ("PJM", "PJM", "rPJ"))
DASH = {"CISO": "rCA", "ERCO": "rER, dash pattern=on 4pt off 1.3pt",
        "PJM": "rPJ, dash pattern=on 3pt off 1.2pt on 0.9pt off 1.2pt"}
LAB = r"\node[font=\figfont, anchor=%s, inner sep=1.5pt%s] at (axis cs:%s) {%s};"


SHARE_AXIS = (r"  xmode=log, xmin=0.093, xmax=23, xtick={0.1,0.38,1,5,20},"
              r" xticklabels={0.1,0.38,1,5,20}, minor tick num=0,")


def sweep(e9, ba, key):
    """Shares and seed means of the dense sweep in E9, both in percent."""
    d = e9["dense"][ba]
    return (100 * np.array(d["shares"]),
            100 * np.mean([[r[key] for r in s] for s in d["rows_by_seed"]], axis=0))


def fig_learning():
    """Learning agents: excess of the day's plans, by day, under three settlements."""
    d = json.load(open(os.path.join(RES, "N10.json"), encoding="utf-8"))
    days = d["config"]["plot"]
    lo, hi = 0.01, 21
    out = ["% Figure 3, written by make_plots.py from N10.json: do not edit by hand.",
           COLOURS + r"\begin{tikzpicture}"]
    line = lambda y: " ".join(f"({a:g},{max(100 * b, 1e-4):.4g})" for a, b in zip(days, y))
    for j, share in enumerate(("0.0038", "0.05")):
        at = "name=a," if j == 0 else ("at={(a.south east)}, anchor=south west,"
                                       " xshift=0.52cm,")
        out += [r"\begin{axis}[" + at, STYLE + r"""  width=3.6cm, height=2.75cm,
  xmode=log, xmin=1, xmax=730, xtick={1,10,100}, xticklabels={1,10,100}, minor tick num=0,
  xlabel={day}, ymode=log, ymin=%g, ymax=%g, ytick={0.01,0.1,1,10}, yticklabels={%s},
  title={(%s) %s\%% flexible load},
]""" % (lo, hi, "0.01,0.1,1,10" if j == 0 else "", "ab"[j],
        "0.38" if j == 0 else "5")]
        for ba, _, col in REGIONS:
            r = d["smooth"][f"{ba}|{share}"]
            nash, fixed = 100 * r["nash"]["mean"], 100 * r["fixed"]["mean"]
            out.append(r"\draw[%s, line width=0.6pt, dash pattern=on 3pt off 1.6pt]"
                       r" (axis cs:1,%.4g) -- (axis cs:730,%.4g);" % (col, nash, nash))
            if j == 1:
                out.append(r"\draw[%s, line width=0.9pt, dash pattern=on 0.9pt off 1.3pt]"
                           r" (axis cs:1,%.4g) -- (axis cs:730,%.4g);" % (col, fixed, fixed))
            out.append(r"\addplot[%s, line width=0.6pt] coordinates {%s};"
                       % (col, line(r["runs"]["average|gradient"]["curve"])))
            out.append(r"\addplot[%s, line width=1.5pt] coordinates {%s};"
                       % (col, line(r["runs"]["shade|gradient"]["curve"])))
        if j == 0:
            out += [LAB % ("south east", "", "700,7.2", "PJM"),
                    LAB % ("north east", "", "700,4.1", "ERCOT"),
                    LAB % ("north east", "", "700,1.12", "CAISO")]
        else:
            out += [LAB % ("south east", "", "700,4.3", "average factor"),
                    LAB % ("north east", "", "700,0.31", "fixed factor"),
                    LAB % ("south west", "", "17,0.048", "SHADE")]
        out.append(r"\end{axis}")
    out += [r"\path[use as bounding box] (current bounding box.south west)"
            r" rectangle (current bounding box.north east);",
            r"\end{tikzpicture}"]
    return "\n".join(out) + "\n"


def fig_thresholds():
    """Where an exact fixed factor stops being enough, and what partial adoption does."""
    e9 = json.load(open(os.path.join(RES, "E9.json"), encoding="utf-8"))
    r11 = json.load(open(os.path.join(RES, "R11_measured_cliff.json"), encoding="utf-8"))
    n11 = json.load(open(os.path.join(RES, "N11.json"), encoding="utf-8"))
    out = ["% Figure 4, written by make_plots.py from E9.json, R11_measured_cliff.json"
           " and N11.json: do not edit by hand.",
           COLOURS + r"\begin{tikzpicture}"]
    out += [r"\begin{axis}[name=a,", STYLE + SHARE_AXIS + r"""
  width=3.56cm, height=2.2cm, xlabel={flexible share of demand, \%},
  ymode=log, ymin=0.01, ymax=6000, ytick={0.1,1,10,100,1000},
  yticklabels={0.1,1,10,100,1000},
  title={(a) gap left open, \%},
]""",
            r"\fill[black!6] (axis cs:4,0.01) rectangle (axis cs:23,6000);",
            r"\draw[black!55, line width=0.7pt, dash pattern=on 3pt off 2pt]"
            r" (axis cs:0.093,5) -- (axis cs:23,5);",
            r"\draw[black!45, line width=0.5pt] (axis cs:0.38,0.01) -- (axis cs:0.38,6000);"]
    for ba, _, _ in REGIONS:
        x, y = sweep(e9, ba, "static_leaves")
        out.append(r"\addplot[%s] coordinates {%s};"
                   % (DASH[ba], " ".join(f"({a:.4g},{max(b, 1e-3):.4g})" for a, b in zip(x, y))))
    # crossings of the preferred specification (six seeds); the ranges over the
    # six specifications x three seeds are printed for the text
    for ba, _, col in REGIONS:
        al = []
        for key, v in e9["propagation"].items():
            if key.startswith(ba + "|"):
                al += [100 * t for t in v["thresholds_by_seed"]["static05"] if t is not None]
        dn = [100 * t for t in e9["dense"][ba]["thresholds_by_seed"]["static05"]]
        print(ba, "dot %.2f, bar %.2f-%.2f, median of propagated %.2f (%d)"
              % (np.median(dn), np.percentile(al, 10), np.percentile(al, 90),
                 np.median(al), len(al)))
        out.append(r"\addplot[only marks, mark=*, mark size=1.9pt, %s,"
                   r" mark options={fill=%s, draw=white, line width=0.5pt}]"
                   r" coordinates {(%.3f,5)};" % (col, col, np.median(dn)))
    # measured curtailment, CAISO, System reason: what the exact zero-load factor leaves
    left = [(100 * r11["results"][k]["share"],
             100 * r11["results"][k]["summary"]["strategic_share"][0])
            for k in ("system@0.0038", "system@0.0076", "system@0.0190")]
    print("measured curtailment:", left)
    out.append(r"\addplot[rCA, only marks, mark=square*, mark size=1.7pt,"
               r" mark options={fill=white, draw=rCA, line width=0.9pt}] coordinates {%s};"
               % " ".join("(%.2f,%.1f)" % t for t in left))
    out += [LAB % ("south west", ", align=left, fill=white, fill opacity=0.9, text opacity=1",
                   "0.105,115", r"CAISO, measured\\[-1pt]curtailment"),
            LAB % ("south west", ", text=black!70", "0.1,5.2", r"5\%"),
            LAB % ("south east", "", "11.5,420", "PJM"),
            LAB % ("south", "", "0.188,0.30", "CAISO"),
            LAB % ("north", "", "10.4,4.6", "ERCOT"),
            r"\end{axis}"]
    # (b) every mix of N11: load of the adopters against the share of the gap closed
    out += [r"\begin{axis}[at={(a.south east)}, anchor=south west, xshift=0.62cm,",
            STYLE + r"""  width=3.24cm, height=2.2cm, xlabel={load of the adopters, \%},
  xmin=0, xmax=100, xtick={0,25,50,75,100}, xticklabels={0,25,50,75,100},
  ymin=0, ymax=100, ytick={25,50,75,100}, yticklabels={25,50,75,100},
  title={(b) gap closed, \%},
]""",
            r"\draw[black!55, line width=0.7pt, dash pattern=on 3pt off 2pt]"
            r" (axis cs:0,0) -- (axis cs:100,100);"]
    mark = {"random": "*", "largest first": "triangle*", "smallest first": "square*"}

    def mixes(ba, share):
        for name, r in n11["results"][f"{ba}|{share}"]["mixes"].items():
            order, frac = name.split("|")
            if 0 < float(frac) < 1:
                yield order, 100 * r["energy"], 100 * r["closed"]
    for ba, _, col in REGIONS:
        for order, m in mark.items():
            pts = [(x, y) for o, x, y in mixes(ba, 0.0038) if o == order]
            out.append(r"\addplot[%s, only marks, mark=%s, mark size=%s,"
                       r" mark options={fill=%s, draw=white, line width=0.3pt}]"
                       r" coordinates {%s};"
                       % (col, m, "1.9pt" if m == "triangle*" else "1.5pt", col,
                          " ".join("(%.1f,%.1f)" % p for p in pts)))
    pts = sorted((x, y) for _, x, y in mixes("PJM", 0.05))
    out.append(r"\addplot[rPJ, line width=0.9pt] coordinates {(0,0) %s (100,100)};"
               % " ".join("(%.1f,%.1f)" % p for p in pts))
    out += [LAB % ("north west", "", "33,14", r"PJM at 5\%"),
            r"\end{axis}",
            r"\path[use as bounding box] (current bounding box.south west)"
            r" rectangle (current bounding box.north east);",
            r"\end{tikzpicture}"]
    return "\n".join(out) + "\n"


def fig_strategic():
    """Supplement: how much of the gap congestion makes up as flexible load grows."""
    e9 = json.load(open(os.path.join(RES, "E9.json"), encoding="utf-8"))
    out = ["% Supplement, written by make_plots.py from E9.json: do not edit by hand.",
           COLOURS + r"\begin{tikzpicture}",
           r"\begin{axis}[", STYLE + SHARE_AXIS + r"""
  width=7.0cm, height=2.6cm, xlabel={flexible share of demand, \%},
  ymin=0, ymax=33, ytick={10,20,30}, yticklabels={10,20,30},
  title={strategic share, \%},
]""",
           r"\fill[black!6] (axis cs:4,0) rectangle (axis cs:23,33);",
           r"\draw[black!55, line width=0.7pt, dash pattern=on 3pt off 2pt]"
           r" (axis cs:0.093,25) -- (axis cs:23,25);",
           r"\draw[black!45, line width=0.5pt] (axis cs:0.38,0) -- (axis cs:0.38,33);"]
    for ba, _, _ in REGIONS:
        out.append(r"\addplot[%s] coordinates {%s};"
                   % (DASH[ba], " ".join(f"({a:.4g},{b:.3f})" for a, b in
                                         zip(*sweep(e9, ba, "strategic_share")))))
    # the four specifications that reach a quarter, each the range of three seeds
    for key, col in (("CISO|production|netload|ols|full", "rCA"),
                     ("CISO|consumption|decomposed|ols|full", "rCA"),
                     ("PJM|production|netload|ols|full", "rPJ"),
                     ("PJM|consumption|netload|binlocal|full", "rPJ")):
        t = [100 * z for z in e9["propagation"][key]["thresholds_by_seed"]["strat"]]
        print(key, "strategic crossings %.2f-%.2f" % (min(t), max(t)))
        out.append(r"\draw[%s, line width=1.6pt] (axis cs:%.3f,25) -- (axis cs:%.3f,25);"
                   % (col, min(t), max(t)))
        for z in (min(t), max(t)):
            out.append(r"\draw[%s, line width=0.9pt] ([yshift=-2pt]axis cs:%.3f,25)"
                       r" -- ([yshift=2pt]axis cs:%.3f,25);" % (col, z, z))
    out += [LAB % ("south west", ", text=black!70", "0.1,25.2", r"25\%"),
            LAB % ("south", "", "7.6,16.6", "PJM"),
            LAB % ("south east", "", "2.0,4.4", "CAISO"),
            LAB % ("south east", "", "4.9,0.2", "ERCOT"),
            r"\end{axis}",
            r"\end{tikzpicture}"]
    return "\n".join(out) + "\n"


def fig_regions():
    """Supplement: both factors (top) and the slope (bottom) in each region."""
    p = json.load(open(os.path.join(RES, "E1.json"), encoding="utf-8"))["regions"]
    out = ["% Supplement, written by make_plots.py from E1.json: do not edit by hand.",
           COLOURS + r"\begin{tikzpicture}"]
    xax = (r"  xmin=-0.7, xmax=23.7, xtick={0,6,12,18},"
           r" xticklabels={0:00,6:00,12:00,18:00},")
    lab = (r"\node[font=\figfont, anchor=%s,"
           r" inner sep=1.5pt] at (axis cs:%s) {%s};")
    h = range(24)

    def bands(ba, lo, hi):
        v = sorted(x - 1 for x in p[ba]["target_hours"])
        res, a = [], v[0]
        for x, nxt in zip(v, v[1:] + [None]):
            if nxt != x + 1:
                res.append(r"\fill[black!6] (axis cs:%.1f,%g) rectangle (axis cs:%.1f,%g);"
                           % (max(a - 0.5, -0.7), lo, x + 0.5, hi))
                a = nxt
        return ([r"\begin{pgfonlayer}{axis background}"] + res
                + [r"\end{pgfonlayer}"])

    regs = (("CISO", "CAISO", "rCA"), ("ERCO", "ERCOT", "rER"), ("PJM", "PJM", "rPJ"))
    for j, (ba, name, col) in enumerate(regs):
        r = p[ba]
        # calc coordinates and not xshift: named anchors do not record a shift
        at = "" if j == 0 else (r"at={($(t%d.south east)+(0.8cm,0)$)},"
                                r" anchor=south west," % (j - 1))
        out += [r"\begin{axis}[name=t%d, %s" % (j, at),
                STYLE + xax + r"""
  set layers, width=4.9cm, height=2.35cm, ymin=0, ymax=660, ytick={200,400,600},
  title={(%s) %s, g\,CO$_2$/kWh},
]""" % ("abc"[j], name)]
        out += bands(ba, 0, 660)
        out += [r"\addplot[name path=hi, draw=none, forget plot] coordinates {%s};" % coords(h, r["mef_hi_h"]),
                r"\addplot[name path=lo, draw=none, forget plot] coordinates {%s};" % coords(h, r["mef_lo_h"]),
                r"\addplot[%s!32, draw=none] fill between[of=hi and lo];" % col,
                r"\addplot[%s, dash pattern=on 3pt off 1.4pt] coordinates {%s};" % (col, coords(h, r["mef_h"])),
                r"\addplot[%s] coordinates {%s};" % (col, coords(h, r["aef_h"]))]
        if j == 0:
            out += [lab % ("south", "3.2,500", "marginal"),
                    lab % ("north", "3.2,272", "average")]
        out.append(r"\end{axis}")
        b = [1000 * x for x in r["beta_h"]]
        lo, hi = {"CISO": (-11, 11), "ERCO": (-1.2, 2.8), "PJM": (-1.2, 4.8)}[ba]
        yt = {"CISO": "-8,-4,0,4,8", "ERCO": "-1,0,1,2", "PJM": "-1,0,1,2,3,4"}[ba]
        out += [r"\begin{axis}[at={($(t%d.south west)+(0,-0.82cm)$)}, anchor=north west," % j,
                STYLE + xax + r"""
  set layers, width=4.9cm, height=1.75cm, ymin=%g, ymax=%g, ytick={%s}, yticklabels={%s},
  title={(%s) %s, $\beta_t$, g/kWh per GWh},
]""" % (lo, hi, yt, yt.replace("-", "$-$"), "def"[j], name)]
        out += bands(ba, lo, hi)
        pos = [(x, y) for x, y in zip(h, b) if y >= 0]
        neg = [(x, y) for x, y in zip(h, b) if y < 0]
        out.append(r"\draw[black!55, line width=0.5pt] (axis cs:-0.7,0) -- (axis cs:23.7,0);")
        out.append(r"\addplot[ybar, bar width=3.6pt, bar shift=0pt, draw=none, fill=%s]"
                   r" coordinates {%s};" % (col, " ".join("(%d,%.3f)" % t for t in pos)))
        if neg:
            out.append(r"\addplot[ybar, bar width=3.3pt, bar shift=0pt, draw=%s, fill=white,"
                       r" line width=0.5pt] coordinates {%s};"
                       % (col, " ".join("(%d,%.3f)" % t for t in neg)))
        out.append(r"\end{axis}")
        print(ba, "negative slopes:", len(neg))
    out.append(r"\end{tikzpicture}")
    return "\n".join(out) + "\n"


def fig_epa():
    """Supplement: the marginal factor from EPA's plant records and from our regression."""
    d = json.load(open(os.path.join(RES, "N14.json"), encoding="utf-8"))["level"]
    out = ["% Supplement, written by make_plots.py from N14.json: do not edit by hand.",
           COLOURS + r"\begin{tikzpicture}"]
    lab = r"\node[font=\figfont, anchor=%s, inner sep=1.5pt] at (axis cs:%s) {%s};"
    h = range(24)
    for j, (ba, name, col) in enumerate(REGIONS):
        at = "" if j == 0 else (r"at={($(t%d.south east)+(0.8cm,0)$)},"
                                r" anchor=south west," % (j - 1))
        out += [r"\begin{axis}[name=t%d, %s" % (j, at), STYLE + r"""  xmin=-0.7, xmax=23.7, xtick={0,6,12,18}, xticklabels={0:00,6:00,12:00,18:00},
  width=4.9cm, height=2.6cm, ymin=100, ymax=690, ytick={200,400,600},
  title={(%s) %s, g\,CO$_2$/kWh},
]""" % ("abc"[j], name),
                r"\addplot[%s] coordinates {%s};" % (col, coords(h, d[ba]["aef"])),
                r"\addplot[%s, dash pattern=on 3pt off 1.4pt] coordinates {%s};"
                % (col, coords(h, d[ba]["ours"])),
                r"\addplot[black!80, line width=1.3pt] coordinates {%s};"
                % coords(h, d[ba]["epa"])]
        if j == 0:
            out += [lab % ("south", "19,484", "EPA"), lab % ("north", "12.6,328", "ours"),
                    lab % ("north", "3.2,296", "average")]
        out.append(r"\end{axis}")
    return "\n".join(out + [r"\end{tikzpicture}"]) + "\n"


def fig_noise():
    """Supplement: what independent noise in the signal does (V2)."""
    rows = json.load(open(os.path.join(RES, "V2.json"), encoding="utf-8"))["rows"]
    reg = {}
    for r in rows:
        reg.setdefault(r["regime"][0], []).append((r["sigma"], r["delta_cost"], r["delta"]))
    lab = (r"\node[font=\figfont, anchor=%s,"
           r" inner sep=1.5pt] at (axis cs:%s) {%s};")
    pt = lambda v: " ".join("(%g,%.4f)" % (a, b) for a, b, _ in v)
    out = ["% Supplement, written by make_plots.py from V2.json: do not edit by hand.",
           r"\definecolor{ink}{HTML}{33424F}", r"\begin{tikzpicture}",
           r"\begin{axis}[name=a,", STYLE + r"""  width=3.45cm, height=2.4cm,
  xmin=0, xmax=4, xtick={0,1,2,3,4}, ymin=0, ymax=0.95, ytick={0.2,0.4,0.6,0.8},
  yticklabels={0.2,0.4,0.6,0.8}, xlabel={noise $\sigma$, g/kWh},
  title={(a) interior, change in cost},
]""",
           r"\addplot[ink, mark=*, mark size=1.2pt] coordinates {%s};" % pt(reg["A"]),
           lab % ("east", "2.35,0.42", r"$\Delta=0$"),
           r"\end{axis}",
           r"\begin{axis}[at={(a.south east)}, anchor=south west, xshift=0.85cm,",
           STYLE + r"""  width=3.45cm, height=2.4cm,
  xmin=0, xmax=50, xtick={0,10,20,30,40}, ymin=-330, ymax=70,
  ytick={-300,-200,-100,0}, yticklabels={$-$300,$-$200,$-$100,0},
  xlabel={noise $\sigma$, g/kWh}, title={(b) all load in one slot},
]""",
           r"\draw[black!55, line width=0.5pt] (axis cs:0,0) -- (axis cs:50,0);",
           r"\addplot[ink, mark=*, mark size=1.2pt] coordinates {%s};" % pt(reg["B"]),
           r"\addplot[ink, dash pattern=on 4pt off 1.3pt, mark=*, mark size=1.2pt,"
           r" mark options={solid}] coordinates {%s};" % pt(reg["C"]),
           r"\addplot[ink, dash pattern=on 0.9pt off 1.2pt, mark=*, mark size=1.2pt,"
           r" mark options={solid}] coordinates {%s};" % pt(reg["D"]),
           lab % ("west", "4.6,-238", r"$\Delta=%.0f$" % reg["B"][0][2]),
           lab % ("west", "23.5,-140", r"$\Delta=%.0f$" % reg["C"][0][2]),
           lab % ("south", "22,8", r"$\Delta=%.0f$" % reg["D"][0][2]),
           r"\end{axis}", r"\end{tikzpicture}"]
    return "\n".join(out) + "\n"


if __name__ == "__main__":
    for name, make in (("FigFactors", fig_factors), ("FigLearning", fig_learning),
                       ("FigThresholds", fig_thresholds), ("FigRegions", fig_regions),
                       ("FigStrategic", fig_strategic), ("FigNoise", fig_noise),
                       ("FigEpa", fig_epa)):
        with open(os.path.join(HERE, name + ".tex"), "w", encoding="utf-8", newline="\n") as fh:
            fh.write(make())
