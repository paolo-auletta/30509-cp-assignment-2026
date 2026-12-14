"""Rebuild the report's LaTeX tables and vector plots from the saved runs (NumPy, SciPy)."""
import csv
import math
import sys
from pathlib import Path

import numpy as np
from scipy.integrate import quad
from scipy.optimize import brentq
from scipy.stats import ncx2, norm

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT.parent / "code"))
import sampling

RESULTS = ROOT.parent / "code" / "results"
DEST = ROOT / "figures"
DEST.mkdir(exist_ok=True)
METHODS = {"crude": "crude", "fixed": "fixed", "adaptive_0": "learn", "adaptive_0.2": "mix"}
LABELS = ["Crude MC", "Fixed IS", r"IS, $\epsilon=0$", r"IS, $\epsilon=0.2$"]
DIMS = [10, 25, 50]


def load(name, task=1):
    with (RESULTS / (name + ".csv")).open() as f:
        return [r for r in csv.DictReader(f) if int(r["task"]) == task]


runs = load("runs")
history = load("pilot_history")
stats = {}
for d in DIMS:
    for method in METHODS:
        rows = [r for r in runs if int(r["dimension"]) == d and r["method"] == method]
        assert len(rows) == 10 and len({r["seed"] for r in rows}) == 10
        errors = [100 * float(r["relative_error"]) for r in rows]
        ess = [100 * float(r["ess_fraction"]) for r in rows]
        stats[d, method] = (np.median(errors), min(errors), max(errors), np.median(ess))


def trajectories(d, method, field):
    values = {(int(r["run"]), int(r["round"])): float(r[field]) for r in history
              if int(r["dimension"]) == d and r["method"] == method}
    return np.array([[values[i, t] for t in range(6)] for i in range(1, 11)])


def fmt(v, *, ess=False):
    """Show three significant figures, retaining two decimals for high ESS percentages."""
    if v == 0:
        return "0"
    digits = 2 if ess and 80 <= v <= 100 else max(0, 2 - math.floor(math.log10(v)))
    return f"{v:.{digits}f}"


def table():
    lines = [r"\begingroup\fontsize{9}{10.4}\selectfont\setlength{\tabcolsep}{0pt}",
             r"\renewcommand{\arraystretch}{1.17}",
             r"\begin{tabular*}{\linewidth}{@{\extracolsep{\fill}}clrrr@{}}\toprule",
             r"$d$ & Method & Median & Min--max & $\ESS/N$\\\midrule"]
    for d in DIMS:
        if d != DIMS[0]:
            lines.append(r"\midrule")
        for i, (method, color) in enumerate(METHODS.items()):
            mid, low, high, ess = stats[d, method]
            lines.append(rf"{d if i == 0 else ''} & \textcolor{{{color}}}{{{LABELS[i].replace('IS,', 'Adaptive,')}}}"
                         rf" & {fmt(mid)} & {fmt(low)}--{fmt(high)} & {fmt(ess, ess=True)}\\")
    lines += [r"\bottomrule\end{tabular*}\endgroup"]
    (DEST / "table_revised.tex").write_text("\n".join(lines) + "\n")


def pt(x, y):
    return f"({x:.3f},{y:.3f})"


class Plot:
    """TikZ coordinates are in millimetres. Text inherits the paper's fonts."""
    def __init__(self):
        self.lines = [r"\begin{tikzpicture}[x=1mm,y=1mm,every node/.style="
                      r"{inner sep=0pt,text=slate,font=\fontsize{9}{10}\selectfont}]"]

    def text(self, x, y, label, style=""):
        self.lines.append(rf"\node[{style}] at {pt(x,y)} {{{label}}};")

    def path(self, points, style, closed=False):
        coords = " -- ".join(pt(x, y) for x, y in points)
        self.lines.append(rf"\path[{style}] {coords}" + (" -- cycle" if closed else "") + ";")

    def line(self, x1, y1, x2, y2, style="grid,line width=.35pt"):
        self.path([(x1,y1),(x2,y2)], "draw=" + style)

    def marker(self, x, y, color):
        if color == "crude":
            self.lines.append(rf"\fill[{color}] {pt(x,y)} circle (.83mm);")
        elif color == "learn":
            self.path([(x-1.08,y),(x,y+1.08),(x+1.08,y),(x,y-1.08)], "fill=learn", True)
        elif color == "mix":
            self.path([(x-1,y-.76),(x,y+1.04),(x+1,y-.76)], "draw=mix,fill=white,line width=.7pt", True)
        else:
            self.lines.append(rf"\fill[{color}] {pt(x-.78,y-.78)} rectangle {pt(x+.78,y+.78)};")

    def save(self, name):
        self.lines.append(r"\end{tikzpicture}%")
        (DEST / (name + ".tex")).write_text("\n".join(self.lines) + "\n")


def errors():
    """Match the method order in Table 1, using horizontal min-to-max intervals."""
    a = Plot()
    x = lambda v: 10 + (math.log10(v)+4)*8.25
    a.path([(0,21.85),(69,21.85),(69,41.25),(0,41.25)],"fill=crude!5",True)
    a.lines.append(r"\path (0,66.6);")
    a.text(3,63.4,"$d$","text=ink")
    for e in range(-4,4):
        xx = x(10**e)
        a.line(xx,2.4,xx,60.1,"slate!70,densely dotted,line width=.7pt" if e==0 else "grid")
        if e in (-4,-2,0,2):
            a.text(xx,63.4,rf"$10^{{{e}}}$" if e else "$1$")
    for j,d in enumerate(DIMS):
        a.text(3,50.95-19.4*j,str(d),"text=ink,font=\\small\\bfseries")
        for i,(method,color) in enumerate(METHODS.items()):
            mid,lo,hi,_ = stats[d,method]
            y = 50.95-19.4*j+(1.5-i)*4.28
            a.line(x(lo),y,x(hi),y,color+"!75,line width=1.35pt,line cap=round")
            for end in (lo,hi):
                a.line(x(end),y-.7,x(end),y+.7,color+",line width=.6pt")
            a.marker(x(mid),y,color)
    a.save("review_error_revised")


def replay_costs():
    """Recover raw f(Y) before weighting, using the original RNG and fitted proposals."""
    samples = {}
    for method, eps in {"crude": 1., "fixed": 0., "adaptive_0": 0., "adaptive_0.2": .2}.items():
        by_round = {}
        for record in runs:
            if record["method"] != method or record["dimension"] != "50":
                continue
            np.random.seed(int(record["seed"]))
            stages = sorted((int(row["round"]), float(row["mean"]), float(row["tau"]))
                            for row in history if row["seed"] == record["seed"])
            if not stages:
                stages = [(0, 1. if method == "fixed" else 0., 1.)]
            for t, m, tau in stages:
                size = int(record["final_size"]) if t == stages[-1][0] else 4000
                x = sampling.draw_proposal(size, 50, m, tau, eps)
                by_round.setdefault(t, []).append(sampling.score_terms(x)[0])
            q = sampling.proposal_density(x, m, tau, eps)
            z = sampling.contributions(x, q, False, crude=method == "crude")[0]
            np.testing.assert_allclose(z.mean(), float(record["estimate"]), rtol=1e-10, atol=0)
        samples[method] = [np.stack(by_round[t]) for t in range(len(by_round))]
    return samples


def cost_shares():
    # For F=f(X), F>=c iff D<=-2 log(c). Compute the target independently
    # by integrating cost against population frequency, not from the learned fits.
    d = 50
    population = ncx2(d, d)
    exact = 2 ** (-d/2) * math.exp(-d/4)

    def loss_share(distance):
        return quad(lambda u: math.exp(-u/2) * population.pdf(u) / exact,
                    0, distance, epsabs=1e-11)[0]

    limit = brentq(lambda u: loss_share(u) - .5, 0, 2*d)
    cutoff = math.exp(-limit/2)
    raw = replay_costs()
    print("Cost threshold, portfolio share, chance of zero hits:",
          cutoff, population.cdf(limit), population.sf(limit)**40000)
    for method, costs in raw.items():
        print(method, "hits per final run:", (costs[-1] >= cutoff).sum(axis=1))


def learning():
    a = Plot()
    for k,(field,title,lo,hi,ref,ticks) in enumerate([
        ("mean",r"Coordinate mean $m_t$",-.025,.55,.5,np.arange(6)/10),
        ("tau",r"Standard deviation $\tau_t$",.682,1.015,2**-.5,[.70,.75,.80,.85,.90,.95,1.0])]):
        base = 89*k
        a.text(base,43,title,r"anchor=west,text=ink,font=\small\bfseries")
        x = lambda t: base + 10+13.6*t
        y = lambda v: 9+(v-lo)*29/(hi-lo)
        for v in ticks:
            a.line(x(0),y(v),x(5),y(v))
            a.text(x(0)-1.9,y(v),f"{v:.{k+1}f}","anchor=east")
        a.line(x(0),y(ref),x(5),y(ref),"ink,densely dotted,line width=.85pt")
        for t in range(6):
            a.text(x(t),5,str(t))
        a.text(x(2.5),.5,r"Updates completed")
        coords = lambda vs: [(x(t),y(v)) for t,v in enumerate(vs)]
        medians = {}
        for method in ["adaptive_0","adaptive_0.2"]:
            color = METHODS[method]
            values = trajectories(25,method,field)
            for run in values:
                a.path(coords(run),f"draw={color}!34,line width=.4pt")
            medians[color] = coords(np.median(values,axis=0))
        # Nested symbols keep both medians visible even at convergence.
        for i,(color,med) in enumerate(medians.items()):
            style = color+(",line width=.95pt,densely dashed" if i else ",line width=1.35pt")
            a.path(med,"draw="+style)
            xx = base+44+18*i
            a.line(xx,43,xx+5,43,style)
            a.text(xx+6.6,43,r"$\epsilon="+("0.2" if i else "0")+"$","anchor=west")
            for u,v in med+[(xx+2.5,43)]:
                if i:
                    a.lines.append(rf"\fill[mix] {pt(u,v)} circle (.63mm);")
                else:
                    a.path([(u-1.42,v),(u,v+1.42),(u+1.42,v),(u,v-1.42)],
                           "fill=white,draw=learn,line width=.8pt",True)
    a.save("review_learning")


def task2_comparison():
    """Compare the two tasks at d=25, using the same precision as Table 1."""
    rows = load("runs", task=2)
    table_rows = [
        r"\begingroup\small\renewcommand{\arraystretch}{1.1}\setlength{\tabcolsep}{0pt}",
        r"\begin{tabular*}{\linewidth}{@{\extracolsep{\fill}}lrrrrrr@{}}\toprule",
        r"&\multicolumn{2}{c}{Task 1}&\multicolumn{4}{c}{Task 2}\\",
        r"\cmidrule(lr){2-3}\cmidrule(l){4-7}",
        r"Method & Med. error & Med. $\ESS/N$ & Min. error & Med. error & Max. error & Med. $\ESS/N$\\\midrule",
    ]
    for method in ("crude", "adaptive_0", "adaptive_0.2"):
        group = sorted((r for r in rows if r["method"] == method), key=lambda r: int(r["run"]))
        assert [int(r["run"]) for r in group] == list(range(1, 11))
        assert all(r["dimension"] == "25" for r in group)
        err = 100 * np.array([float(r["relative_error"]) for r in group])
        ess = 100 * np.median([float(r["ess_fraction"]) for r in group])
        old_err, _, _, old_ess = stats[25, method]
        label = LABELS[list(METHODS).index(method)].replace("IS,", "Adaptive,")
        table_rows.append(
            rf"\textcolor{{{METHODS[method]}}}{{{label}}} & {fmt(old_err)} & {fmt(old_ess, ess=True)} & "
            rf"{fmt(err.min())} & {fmt(np.median(err))} & {fmt(err.max())} & "
            + fmt(ess, ess=True) + r"\\"
        )
    table_rows.append(r"\bottomrule\end{tabular*}\endgroup")
    (DEST / "comparison_revised.tex").write_text("\n".join(table_rows)+"\n")


def paired_components():
    """Show each mechanism by run number within its own exploration setting."""
    rows = load("runs", task=2)
    a = Plot()
    for base, method, title in [
        (0, "adaptive_0", r"Without exploration ($\epsilon=0$)"),
        (88, "adaptive_0.2", r"With exploration ($\epsilon=0.2$)"),
    ]:
        pairs = [(int(r["run"]), float(r["positive_ratio"]), float(r["negative_ratio"]))
                 for r in rows if r["method"] == method]
        pairs.sort(key=lambda row: row[0])
        assert [run for run, _, _ in pairs] == list(range(1, 11))
        x = lambda v: base+11+34*v
        a.text(base,51,title,r"anchor=west,text=ink,font=\small\bfseries")
        for i,(sign,color) in enumerate([("+","crude"),("-","fixed")]):
            u = base+58+13*i
            a.marker(u,51,color)
            a.text(u+2.2,51,rf"$R_{sign}$","anchor=west")
        a.text(base+3,45,"Run")
        for run,_,_ in pairs:
            v = 40-(run-1)*4.2
            focus = not base and run in (3,4)
            if focus:
                a.path([(base,v-2.1),(base+81,v-2.1),(base+81,v+2.1),(base,v+2.1)],
                       "fill=learn!9",True)
            a.text(base+3,v,str(run),r"text=learn,font=\small\bfseries" if focus else "")
            a.line(x(0),v,x(2),v,"grid!75,line width=.35pt")
        for val in (0,.5,1,1.5,2):
            a.line(x(val),.1,x(val),42.1,"ink,densely dashed,line width=.75pt" if val==1 else "grid")
            a.text(x(val),45,f"{val:g}",r"text=ink,font=\small\bfseries" if val==1 else "")
        for run,plus,minus in pairs:
            assert 0<min(plus,minus) and max(plus,minus)<2
            v = 40-(run-1)*4.2
            dy = .94 if abs(x(plus)-x(minus))<2.2 else 0
            a.line(x(plus),v+dy,x(minus),v-dy,"slate!65,line width=1.2pt")
            a.marker(x(plus),v+dy,"crude")
            a.marker(x(minus),v-dy,"fixed")
    a.save("review_paired_components")


def profile_average():
    """Exact densities of the 25-coordinate average, including the shared sign."""
    a = Plot()
    x = lambda u: 9 + (u+1)*36
    y = lambda density: 9 + 13*density
    a.path([(x(-.2),9),(x(.2),9),(x(.2),41),(x(-.2),41)], "fill=mix!10", True)
    for v in [0,1,2]:
        a.line(x(-1), y(v), x(1), y(v))
        a.text(7.5, y(v), str(v), "anchor=east")
    for u in [-1, -.5, -.2, .2, .5, 1]:
        a.text(x(u), 5, "$"+f"{u:g}"+"$")
    a.text(x(0),.2,r"Average risk factor $\bar Y$")
    a.text(0,46,"Density","anchor=west")
    values = np.linspace(-1,1,241)
    ideal = .5*(norm.pdf(values, .5, np.sqrt(.02))+norm.pdf(values,-.5,np.sqrt(.02)))
    single = norm.pdf(values,0,np.sqrt(.03))
    for heights, style, text, start in [
        (ideal, "learn,line width=1.2pt", "Ideal mixture", 17),
        (single, "mix,dashed,line width=1.2pt", "Single Gaussian", 50),
    ]:
        a.line(start,46,start+5,46,style)
        a.text(start+6.6,46,text,"anchor=west")
        points = list(zip(map(x,values),map(y,heights)))
        color = style.split(",")[0]
        a.path(points+[(x(1),9),(x(-1),9)],"fill="+color+",fill opacity=.15",True)
        a.path(points,"draw="+style)
    for u in [-.2,.2]:
        a.line(x(u),9,x(u),41,"mix!70,densely dotted,line width=.65pt")
    a.save("review_average")


if __name__ == "__main__":
    table()
    errors()
    cost_shares()
    learning()
    task2_comparison()
    paired_components()
    profile_average()
