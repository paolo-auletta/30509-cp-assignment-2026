# Estimating insurance losses in high dimensions

**Crude Monte Carlo, importance sampling and adaptive importance sampling for a rare-event integral in up to 50 dimensions.**

![Python](https://img.shields.io/badge/python-3.9%2B-3156B7)
![NumPy](https://img.shields.io/badge/numpy-%E2%9C%93-00786C)
![License: MIT](https://img.shields.io/badge/license-MIT-943C76)

This is my final project for **30509 Computer Programming** at Bocconi University (2026–27). The course gave the problem and the starter code. The implementation, experiments, analysis and the [5-page report](report/report.pdf) are mine.

<p align="center">
  <a href="report/report.pdf"><img src="docs/figures/report_page1.png" width="300" alt="First page of the report"></a>
</p>

---

## The problem

Each insured facility is described by $d$ standardised risk factors $X \sim \mathcal N(0, I_d)$. The expected claim cost of a profile peaks at a risky configuration $b = \mathbf 1_d$, and the insurer wants the average cost across the portfolio:

$$
f(x) = \exp\left(-\tfrac12 \lVert x - b \rVert^2\right), \qquad
J_d = \mathbb E_p[f(X)] = \int f(x)\,p(x)\,dx .
$$

The integral has a closed form, so every estimate can be scored exactly. It is still hard to estimate: at $d = 50$, **half of the expected loss comes from 1.4 facilities in a million**. A crude Monte Carlo sample of 40,000 profiles has a 94.7% chance of missing that group entirely.

The project compares four estimators with the same budget of 40,000 cost evaluations:

| Method | Sampling distribution |
|---|---|
| Crude Monte Carlo | $p = \mathcal N(0, I_d)$ |
| Fixed importance sampling | $q = \mathcal N(\mathbf 1_d, I_d)$ |
| Adaptive IS, $\epsilon = 0$ | learned $r_t = \mathcal N(m_t \mathbf 1_d, \tau_t^2 I_d)$ |
| Adaptive IS, $\epsilon = 0.2$ | defensive mixture $q_t = \epsilon\, p + (1-\epsilon)\, r_t$ |

The adaptive methods spend 5 × 4,000 draws learning $m_t$ and $\tau_t$ from self-normalised importance weights (step size $\eta = 0.7$, floor $\tau \ge 0.25$). They then estimate $J_d$ from 20,000 fresh draws.

## Key findings

### 1. Learning the proposal wins by four orders of magnitude

<p align="center"><img src="docs/figures/01_relative_error.png" width="420" alt="Relative error by dimension"></p>

Relative error $|\hat J - J_d|/J_d$ in percent: median (marker) and min–max over 10 runs, on a log scale. In each dimension the rows are, from top to bottom, ● crude MC, ■ fixed IS, ◆ adaptive $\epsilon=0$ and △ adaptive $\epsilon=0.2$.

| $d$ | Crude MC | Fixed IS | Adaptive, $\epsilon=0$ | Adaptive, $\epsilon=0.2$ |
|---:|---:|---:|---:|---:|
| 10 | 1.85% | 2.34% | **0.0091%** | 0.28% |
| 25 | 6.41% | 14.8% | **0.0060%** | 0.18% |
| 50 | 67.5% | 62.9% | **0.0138%** | 0.21% |

*Median relative error over 10 independent runs.*

- **Fixed IS is no better than crude MC, and that is exact rather than bad luck.** Because $q \propto f$, the cost cancels out of each corrected contribution. Mapping $Y = b - X$ turns every crude draw into a fixed-IS draw with the same contribution, so the two estimators have the same distribution.
- **The ideal proposal is a Gaussian.** Completing the square gives the zero-variance density $q^\star \propto f p = \mathcal N(b/2, I_d/2)$. It lies in the family $r_t$, so the learning loop can find it.
- **Every run found it.** After five updates at $d = 25$, all 20 runs had means in $[0.494, 0.501]$ and standard deviations in $[0.706, 0.709]$, against targets of $0.5$ and $1/\sqrt2$.

<p align="center"><img src="docs/figures/02_learning.png" width="820" alt="Learning trajectories of m_t and tau_t"></p>

### 2. With two claim mechanisms, a high ESS can hide a 50% error

Task 2 adds a second claim mechanism peaking at $-b$. The cost becomes $f_+(x) + f_-(x)$, where each term is half of the Task 1 cost centred at $+b$ or $-b$. A single Gaussian can no longer represent the ideal proposal.

| $d = 25$ | Median error | Max error | Median ESS / N |
|---|---:|---:|---:|
| Crude MC | **8.9%** | 28.3% | 0.16% |
| Adaptive, $\epsilon = 0$ | 48.8% | 49.9% | 15.7% |
| Adaptive, $\epsilon = 0.2$ | 14.6% | 43.9% | 0.31% |

<p align="center"><img src="docs/figures/03_mechanism_recovery.png" width="820" alt="Fraction of each mechanism recovered per run"></p>

Each row shows the share of each mechanism's loss that a run recovered. Without exploration, 6 of 10 runs locked onto one mechanism and missed the other almost completely. Run 4 recovered 100.1% of one side and 0.07% of the other. Its **effective sample size was 99.25% of the maximum** while the estimate was **49.9% too low**. ESS measures how evenly the sampled points contribute, so it cannot detect a region the sampler never visits. Keeping $\epsilon = 0.2$ let every run recover at least half of each mechanism, at the cost of heavy-tailed weights.

<p align="center"><img src="docs/figures/04_average_risk.png" width="440" alt="Density of the average risk factor under the ideal mixture and a single Gaussian"></p>

Even with the exact moments, a single Gaussian $\mathcal N(0, 0.75 I)$ puts 75% of its draws where only 1.7% of the loss occurs.

### 3. Beyond the assignment

- **Mixture importance sampling.** Learn one Gaussian from the $f_-$ cost and mirror it, since $p(x) = p(-x)$. Weighting by the equal mixture gives a median error of **0.0092%** with ESS / N = 99.95%.
- **When should exploration stop?** Over 100 paired trials, keeping $\epsilon = 0.2$ in the final sample mattered more than keeping it during learning. Unlike simulated annealing, the insurer needs the whole loss, not just one optimum.
- **A cost no isotropic proposal can learn.** If warning signs clustered on one production line cost more, the loss depends on how the 25 readings are arranged. A proposal of the form $\mathcal N(m\mathbf 1, \tau^2 I)$ is blind to arrangement, so the share of draws in the expensive group stays fixed at 0.6% whatever it learns. That group carries 43% of the loss.

<p align="center"><img src="docs/figures/05_production_lines.png" width="820" alt="Two facilities with the same readings arranged differently"></p>

The [report](report/report.pdf) has the derivations and the full discussion. [docs/walkthrough.md](docs/walkthrough.md) follows a single run through the code.

## Repository layout

```text
code/
  sampling.py            densities, costs, mixture sampling, ESS, parameter update
  experiments.py         Tasks 1–2: runs, summaries, CSV output
  plots.py               plotting helpers (provided with the assignment)
  task3_checks.py        Task 3.1 mixture IS and Task 3.3 modified cost
  exploration_timing.py  Task 3.2 exploration schedules
  results/               generated CSVs and default plots
tests/
  verify_tasks_1_2.py    unit and property checks (zero-variance proposal, paired estimators, …)
  verify_task3.py        checks for the closed-form shares in Section 3.3
report/
  report.pdf             the final report
  report.tex             LaTeX source (XeLaTeX / Tectonic)
  make_figures.py        builds the TikZ figures and tables from code/results
  render_figures.py      exports each figure as a standalone PDF
docs/
  walkthrough.md         one run, step by step
  figures/               images used in this README
```

## Reproducing the results

Requires Python 3.9+ with the packages in `requirements.txt`. Everything runs in a few seconds and all seeds are fixed.

```sh
pip install -r requirements.txt

python code/experiments.py          # Tasks 1–2 → code/results/*.csv
python code/task3_checks.py         # Task 3.1 and 3.3
python code/exploration_timing.py   # Task 3.2
python tests/verify_tasks_1_2.py
python tests/verify_task3.py
```

To rebuild the report you also need [Tectonic](https://tectonic-typesetting.github.io):

```sh
cd report
python make_figures.py
tectonic report.tex
```

## Implementation notes

- Fully vectorised NumPy with no Python loops over samples. Row norms use `einsum`, and the mixture sampler picks one component per row and broadcasts it across all $d$ coordinates.
- Gaussian densities are built from their log form rather than as a product of $d$ factors.
- Each run is seeded once from a `SeedSequence` derived from `(task, d, method, run)`. Tasks 3.1 and 3.3 reuse the Task 2 seeds, and Task 3.2 shares random inputs across schedules, so comparisons are paired draw by draw.
- The exact $J_d = 2^{-d/2} e^{-d/4}$ is used only to score finished estimates, never inside the learning loop.

## Acknowledgements and academic integrity

The problem statement, the function signatures and `plots.py` come from the course staff of 30509 Computer Programming at Bocconi University. The assignment PDF is not included here. This repository is shared as a portfolio piece **after submission**. If you are taking the course, please do your own work.

AI assistants helped with parts of the simulation and plotting code and with reviewing drafts of the report. The report describes how in more detail. All results were checked and reproduced by me.

## License

My code is released under the [MIT License](LICENSE). The course-provided starter material is not covered by this license.
