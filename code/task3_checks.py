"""Run after experiments.py to reuse the Task 2 seeds for Sections 3.1 and 3.3."""
import csv

import numpy as np

import sampling as s
from experiments import BATCH_SIZE, FINAL_SIZE, OUTPUT, REPEATS, ROUNDS, exact_integral, save_csv

D = 25
J = exact_integral(D)
# Under the original loss-weighted mixture W has law chi-square(20)/2.
# Its average multiplier exp(-4W) is (1 + 4)^(-20/2).
J_NEW = J / 5**10


def spreads(x):
    """Split total squared spread into variation within and between lines."""
    # Axes are facility, production line, reading. Each line mean represents five readings.
    lines = x.reshape(-1, 5, 5)
    means = lines.mean(axis=2)
    within = ((lines - means[:, :, None])**2).sum(axis=(1, 2))
    between = 5 * ((means - means.mean(axis=1, keepdims=True))**2).sum(axis=1)
    return within, between


def experiment(row, variant):
    """Reuse the Task 2 seeds for paired comparisons, restarting every pilot."""
    np.random.seed(int(row["seed"]))
    eps = {"adaptive_0": 0.0, "adaptive_0.2": 0.2}[row["method"]]
    dual = variant == "two_gaussians"
    modified = variant == "line_cost"
    mean, tau = 0., 1.
    for _ in range(ROUNDS):
        x = s.draw_proposal(BATCH_SIZE, D, mean, tau, eps)
        q = s.proposal_density(x, mean, tau, eps)
        z, _, negative = s.contributions(x, q, True)
        if dual:
            # Learn one mechanism. Symmetry supplies the other center for free.
            z = negative
        if modified:
            z *= np.exp(-4 * spreads(x)[0])
        mean, tau = s.update_parameters(x, s.normalized_contributions(z), mean, tau)

    if dual:
        x = np.vstack([s.draw_proposal(FINAL_SIZE // 2, D, m, tau, 0.) for m in (mean, -mean)])
        # Equal allocation still requires the full mixture in the denominator.
        q = (s.normal_density(x, mean, tau) + s.normal_density(x, -mean, tau)) / 2
    else:
        x = s.draw_proposal(FINAL_SIZE, D, mean, tau, eps)
        q = s.proposal_density(x, mean, tau, eps)
    z, plus, minus = s.contributions(x, q, True)
    w, between = spreads(x)
    if modified:
        z *= np.exp(-4 * w)
    target = J_NEW if modified else J
    if variant == "original":
        np.testing.assert_allclose(z.mean(), float(row["estimate"]), rtol=1e-10, atol=0)
    # The original component targets do not apply after the line penalty.
    mask = between > w
    estimate = z.mean()
    record = dict(
        variant=variant, epsilon=eps, run=row["run"], seed=row["seed"],
        mean=mean, tau=tau, estimate=estimate, target=target,
        error=abs(estimate / target - 1), ess_fraction=s.effective_sample_size(z) / FINAL_SIZE,
        line_hits=int(mask.sum()),
        positive_ratio="" if modified else 2 * plus.mean() / J,
        negative_ratio="" if modified else 2 * minus.mean() / J,
    )
    return mask, record


def main():
    with (OUTPUT / "runs.csv").open() as f:
        rows = [r for r in csv.DictReader(f) if r["task"] == "2" and r["method"].startswith("adaptive_")]
    outputs = []
    original_masks = {}
    for variant in ["original", "two_gaussians", "line_cost"]:
        for method in ["adaptive_0", "adaptive_0.2"]:
            if variant == "two_gaussians" and method != "adaptive_0":
                continue
            group = []
            for row in rows:
                if row["method"] != method:
                    continue
                mask, record = experiment(row, variant)
                if variant == "original":
                    original_masks[row["seed"]] = mask
                elif variant == "line_cost":
                    # Identical seeds preserve the ratio of between-line to total spread.
                    np.testing.assert_array_equal(mask, original_masks[row["seed"]])
                group.append(record)
            assert len(group) == REPEATS
            outputs.extend(group)
            print(variant, method, "hits", sum(r["line_hits"] for r in group),
                  "error % (min, median, max)", np.percentile([100*r["error"] for r in group], [0,50,100]),
                  "median ESS %", np.median([100*r["ess_fraction"] for r in group]))
    save_csv(OUTPUT / "task3_checks.csv", outputs)


if __name__ == "__main__":
    main()
