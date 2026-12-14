"""Run after code/experiments.py. Requires NumPy, SciPy and Tectonic on PATH."""
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent
FIGURES = {
    "01_relative_error": "figures/review_error_revised.tex",
    "02_learning": "figures/review_learning.tex",
    "03_mechanism_recovery": "figures/review_paired_components.tex",
    "04_average_risk": "figures/review_average.tex",
    "05_production_lines": "production_lines.tex",
}

TEMPLATE = r"""
\documentclass[10pt]{article}
\usepackage{amsmath,amssymb,booktabs,microtype,tikz,fontspec}
\definecolor{ink}{HTML}{132539}
\definecolor{slate}{HTML}{40576A}
\definecolor{grid}{HTML}{D9E2E6}
\definecolor{crude}{HTML}{3156B7}
\definecolor{fixed}{HTML}{BF481F}
\definecolor{learn}{HTML}{00786C}
\definecolor{mix}{HTML}{943C76}
\begin{document}
\pagestyle{empty}
\setbox0=\hbox{\input{SOURCE}}
\paperwidth=\dimexpr\wd0+8pt\relax
\paperheight=\dimexpr\ht0+\dp0+8pt\relax
\hoffset=-1in
\voffset=-1in
\shipout\vbox{\special{papersize=\the\paperwidth,\the\paperheight}\kern4pt\hbox{\kern4pt\box0}}
\end{document}
"""


if __name__ == "__main__":
    subprocess.run([sys.executable, "make_figures.py"], cwd=ROOT, check=True)
    for name, source in FIGURES.items():
        path = ROOT / (name + ".tex")
        path.write_text(TEMPLATE.replace("SOURCE", source))
        subprocess.run(["tectonic", "--outdir", "figures", str(path)], cwd=ROOT, check=True)
