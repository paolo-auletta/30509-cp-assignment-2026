"""Section 3.2. Cross pilot and final exploration rates using matched draws."""

import numpy as np

import sampling as s
from experiments import BATCH_SIZE, FINAL_SIZE, OUTPUT, ROUNDS, exact_integral, save_csv, seed_for_run

D = 25
TRIALS = 100
RATES = (0., .2)


def batch(noise, uniforms, mean, tau, epsilon):
    """Share the same normal draws and mixture choices across schedules."""
    x = mean + tau * noise
    explore = uniforms < epsilon
    x[explore] = noise[explore]
    q = s.proposal_density(x, mean, tau, epsilon)
    z, plus, minus = s.contributions(x, q, True)
    return x, z, plus, minus


def paired_run(run):
    """Fit once per pilot rate, then test both final rates on each frozen fit."""
    seed = seed_for_run(3, D, "adaptive_0", run)
    rng = np.random.default_rng(seed)
    fits = {rate: (0., 1.) for rate in RATES}
    for _ in range(ROUNDS):
        noise = rng.standard_normal((BATCH_SIZE, D))
        uniforms = rng.random(BATCH_SIZE)
        for rate, (mean, tau) in fits.items():
            x, z, _, _ = batch(noise, uniforms, mean, tau, rate)
            fits[rate] = s.update_parameters(x, s.normalized_contributions(z), mean, tau)

    # Fresh final noise is shared across schedules to isolate the effect of exploration.
    noise = rng.standard_normal((FINAL_SIZE, D))
    uniforms = rng.random(FINAL_SIZE)
    for pilot, (mean, tau) in fits.items():
        for final in RATES:
            _, z, plus, minus = batch(noise, uniforms, mean, tau, final)
            target = exact_integral(D)
            yield dict(run=run, seed=seed, pilot=pilot, final=final,
                       mean=mean, tau=tau, estimate=z.mean(),
                       error=abs(z.mean()/target - 1),
                       positive_ratio=2*plus.mean()/target,
                       negative_ratio=2*minus.mean()/target)


if __name__ == "__main__":
    rows = [r for i in range(1, TRIALS + 1) for r in paired_run(i)]
    OUTPUT.mkdir(exist_ok=True)
    save_csv(OUTPUT / "exploration_timing.csv", rows)
    for pilot in RATES:
        for final in RATES:
            group = [r for r in rows if (r["pilot"], r["final"]) == (pilot, final)]
            errors = np.array([r["error"] for r in group])
            print(pilot, final, "median and 90th percentile error (%)",
                  np.percentile(100*errors, [50, 90]), "below half of either target",
                  sum(min(r["positive_ratio"], r["negative_ratio"]) < .5 for r in group))
