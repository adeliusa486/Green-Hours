"""Build the figures of the paper and the supplement as vector PDFs at print size.

Usage:  python build_figures.py [name ...]     (default: all)

Every figure is a TikZ or pgfplots picture in this folder.  It is compiled on
its own at the width it has on the page, so \\includegraphics never scales its
text.  All lettering is nine points (Helvetica
Narrow, math in Computer Modern) and no rule is thinner than half a point.
The PDFs go to ../figures/.  They carry no dates, file names or IDs.
"""
import os
import re
import shutil
import subprocess
import sys
import tempfile
from concurrent.futures import ThreadPoolExecutor

HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(HERE, "..", "figures")
FIGURES = {
    "FigFactors": "FigFactors.tex",
    "FigShade": "FigShade.tex",
    "FigLearning": "FigLearning.tex",
    "FigThresholds": "FigThresholds.tex",
    "FigRegions": "FigRegions.tex",       # supplement
    "FigStrategic": "FigStrategic.tex",   # supplement
    "FigNoise": "FigNoise.tex",           # supplement
    "FigEpa": "FigEpa.tex",               # supplement
}
PRE = r"""\documentclass[border=0pt]{standalone}
\pdfsuppressptexinfo=-1
\pdfinfoomitdate=1
\pdftrailerid{}
\usepackage[T1]{fontenc}
\usepackage{times}
\usepackage{amsmath,amssymb}
\usepackage{graphicx}
\usepackage{tikz}
\usepackage{pgfplots}
\usepgfplotslibrary{groupplots,fillbetween}
\usetikzlibrary{arrows.meta,positioning,calc,backgrounds}
\pgfplotsset{compat=1.18}
\newcommand{\X}{\mathcal{X}}
\newcommand{\figfont}{\fontfamily{phv}\fontseries{mc}\fontsize{9}{10}\selectfont}
\newcommand{\figbold}{\fontfamily{phv}\fontseries{bc}\fontsize{9}{10}\selectfont}
\begin{document}
"""


def build(name, src):
    tmp = tempfile.mkdtemp(prefix="fig_")
    try:
        body = open(os.path.join(HERE, src), encoding="utf-8").read()
        # definitions must stand before \begin{document}
        i = body.index("\\begin{tikzpicture}")
        head, pic = body[:i], body[i:]
        head = "\n".join(l for l in head.split("\n") if not l.startswith("%"))
        tex = PRE.replace("\\begin{document}\n", head + "\\begin{document}\n")
        tex += pic.rstrip() + "\n\\end{document}\n"
        with open(os.path.join(tmp, name + ".tex"), "w", encoding="utf-8") as fh:
            fh.write(tex)
        shutil.copytree(os.path.join(HERE, "icons"), os.path.join(tmp, "icons"))
        for _ in range(2):
            subprocess.run(["pdflatex", "-interaction=nonstopmode", name + ".tex"],
                           cwd=tmp, stdout=subprocess.PIPE,
                           stderr=subprocess.STDOUT)
        log = open(os.path.join(tmp, name + ".log"), encoding="latin-1").read()
        err = re.findall(r"(?m)^! .*", log)
        if err:
            return f"{name}: {err[:3]}"
        os.makedirs(OUT, exist_ok=True)
        shutil.copy(os.path.join(tmp, name + ".pdf"), os.path.join(OUT, name + ".pdf"))
        info = subprocess.run(["pdfinfo", os.path.join(OUT, name + ".pdf")],
                              stdout=subprocess.PIPE).stdout.decode("latin-1")
        size = re.search(r"Page size:\s*(.*)", info).group(1).strip()
        over = len(re.findall(r"Overfull", log))
        print(f"{name}: {size}, {over} overfull")
    finally:
        shutil.rmtree(tmp, ignore_errors=True)


if __name__ == "__main__":
    names = sys.argv[1:] or list(FIGURES)
    with ThreadPoolExecutor(max_workers=len(names)) as pool:
        for err in pool.map(lambda n: build(n, FIGURES[n]), names):
            if err:
                sys.exit(err)
