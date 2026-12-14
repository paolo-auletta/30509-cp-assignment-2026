# Reading the sampler through Task 2, run 4

In run 4, the effective sample size was **99.25% of its maximum**, yet the estimate was **49.90% too low**. To see how both can be true, follow the same 40,000 draws through [`run_once`](../code/experiments.py). The first half teach the sampler where to look. Only the second half enter the estimate.

### Replay the run

From the repository root, run this in Python. The seed comes from the row for Task 2, method `adaptive_0`, run 4 in [runs.csv](../code/results/runs.csv).

```python
import sys
sys.path.insert(0, "code")
from experiments import run_once, exact_integral

result, history = run_once(task=2, d=25, method="adaptive_0", seed=2870757533)
for step in history:
    print(step["round"], round(step["mean"], 3), round(step["tau"], 3))

target = exact_integral(25)
for side in ("positive", "negative"):
    recovered = result[side + "_estimate"] / (target / 2)
    print(side, f"{recovered:.3%}")
print("ESS fraction", f"{result['ess_fraction']:.2%}")
print("Relative error", f"{abs(result['estimate'] / target - 1):.2%}")
```

The exact answer first appears **after** the run. The algorithm has to learn from the facilities it sees.

### 1. What happens to one batch?

Open [sampling.py](../code/sampling.py) alongside the loop in `run_once`. The first call to `draw_proposal` returns a matrix of shape `(4000, 25)`. Each row is a facility. Initially every reading has mean zero and standard deviation one.

| Function | What it computes for each row |
|---|---|
| `score_terms` | Two costs, one for proximity to +1 in every coordinate and one for proximity to −1. Each carries half the original cost. |
| `proposal_density` | The density $q(x)$ of drawing that profile under the current sampling rule. |
| `contributions` | The corrected costs $Z_+=f_+(x)p(x)/q(x)$ and $Z_-=f_-(x)p(x)/q(x)$, and their sum $Z$. |
| `normalized_contributions` | The facility's share of the batch total, $\alpha_i=Z_i/\sum_j Z_j$. |

The order matters. Compute $q$ **before updating the parameters**, because it must describe the distribution that generated the batch.

With exploration, the sampler chooses one source for the entire facility. The `[:, None]` in `draw_proposal` applies that row's shift and scale to all 25 readings. Either source could have produced the profile, so the correction uses the full density $q=0.8r+0.2p$, where $r$ is the fitted Gaussian.

### 2. How does one batch change the next?

Suppose two facilities have readings `[1, 3]` and `[5, 7]`, with corrected contributions 1 and 3. Their shares are ¼ and ¾.

- **Center.** The row means are 2 and 6. Their weighted average is 5.
- **Variance.** Measure every reading from 5. The first row's mean squared deviation is 10, the second's is 2. Their weighted average is 4. Using only the row means would discard variation inside each facility.
- **Update.** Starting at mean 0 and variance 1, moving 70% toward those suggestions gives mean 3.5 and variance 3.1. The code enforces a minimum standard deviation of 0.25 and returns $\tau=\sqrt{3.1}$ here.

In the actual run, the first update moved the center only to −0.040. Negative profiles then became more common in the next batch. A rare positive profile could still carry a large correction, but fewer had the chance to do so. By the fifth update the center was −0.489, almost exactly where Task 1 predicts for the negative mechanism alone.

### 3. Why did ESS look so good?

With the fit frozen, `run_once` draws 20,000 fresh facilities and returns `z.mean()`. The learning shares would be useless here. They sum to one, so their average is always $1/N$.

Each mechanism accounts for half the true loss. The replay recovers **100.131%** of the negative half and **0.067%** of the positive half. Averaging those percentages gives 50.099% of the total.

Meanwhile, $\mathrm{ESS}=1/\sum_i \alpha_i^2$ measures how evenly the observed contributions are shared. If every draw contributed exactly half the right answer, each share would still be $1/N$ and ESS would be maximal. Run 4 came close to that case.

### 4. What changes in the other experiments?

- **Task 1.** Only the positive cost remains, at full strength. Crude MC draws all 40,000 profiles from $p$, so $Z=f$. Fixed IS moves the center to +1 and corrects by $p/q$. Pairing a crude draw $X$ with the fixed draw $1-X$ gives identical contributions. [The tests](../tests/verify_tasks_1_2.py) check this equality and the constant contribution under the ideal proposal.
- **Task 3.1.** [task3_checks.py](../code/task3_checks.py) learns from the negative cost alone. Symmetry supplies the opposite center. Each Gaussian supplies 10,000 fresh draws, and each draw is scored against both costs using the equal mixture density.
- **Task 3.2.** [exploration_timing.py](../code/exploration_timing.py) tests four schedules with shared random inputs. Compare learning only with both stages. The fit is identical within each pair, so the difference comes from exploration during final sampling.
- **Task 3.3.** `spreads` groups the 25 readings into five production lines. A common shift preserves differences and a common scale multiplies both within-line and between-line squared differences by the same factor. Their ratio cannot change. The script checks this draw by draw using the original seeds.

### Reproduce the report

Run from the repository root with NumPy, Matplotlib and SciPy installed. This regenerates the data and figure inputs, overwriting existing outputs.

```sh
python code/experiments.py
python tests/verify_tasks_1_2.py
python code/task3_checks.py
python code/exploration_timing.py
python report/make_figures.py
```

Start with `code/results/pilot_history.csv` for the five updates, `runs.csv` for individual estimates and `summary.csv` for comparisons across ten runs. [plots.py](../code/plots.py) produces the assignment plots. [make_figures.py](../report/make_figures.py) prepares the paper's tables and figures and replays the seeds to count visits to the facilities responsible for half the loss.
