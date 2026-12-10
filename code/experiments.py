"""
30509 — High-Dimensional Integration to Estimate Insurance Losses

Complete the functions that organize and run the experiments.
Use the numerical functions defined in sampling.py.

One adaptive run consists of:
- Five learning batches of 4,000 points each.
- One fresh final batch of 20,000 points.

Crude Monte Carlo and fixed importance sampling each use one
batch of 40,000 points, without a learning stage.

Run this file with:
    python experiments.py

If already provided, keep the function names, arguments, and return formats unchanged.
When you implement a function, remove the 'raise NotImplementedError' line and replace it with your code.
"""
import numpy as np
import numpy.random as rng
from pathlib import Path
import csv

from sampling import (
    normal_density,
    draw_proposal,
    proposal_density,
    contributions,
    normalized_contributions,
    effective_sample_size,
    update_parameters,
)

from plots import plot_errors, plot_learning, plot_components

# Assignment settings: do not change these for the reported experiments.
DIMENSIONS = (10, 25, 50)
REPEATS = 10
BATCH_SIZE = 4_000
ROUNDS = 5
FINAL_SIZE = 20_000
FIXED_SIZE = 40_000

METHODS = ("crude", "fixed", "adaptive_0", "adaptive_0.2")
MASTER_SEED = 20261014

OUTPUT = Path(__file__).resolve().parent / "results"


def seed_for_run(task, d, method, run):
    """
    Return a reproducible seed for one experimental run.

    Different task, dimension, method, and run identifiers produce
    separate seeds. Use this function rather than choosing new
    seeds after seeing the results.

    This function is provided: NO CHANGES ARE REQUIRED.
    """
    sequence = np.random.SeedSequence(
        [MASTER_SEED, task, d, METHODS.index(method), run]
    )
    return int(sequence.generate_state(1, dtype=np.uint32)[0])


def exact_integral(d):
    """
    Return the exact integral for the assignment's settings.

    The same value applies to both tasks. Use it only to evaluate
    completed estimates, never to guide sampling or parameter updates.

    This function is provided: NO CHANGES ARE REQUIRED.
    """
    return 2.0 ** (-d / 2) * np.exp(-d / 4)


def save_csv(path, rows):
    """
    Save a list of dictionaries as a CSV table.

    Each dictionary becomes one row; its keys identify the columns.
    An existing file at the same path is overwritten.

    This function is provided: NO CHANGES ARE REQUIRED.
    """
    if not rows:
        return

    fields = list(dict.fromkeys(key for row in rows for key in row))

    with path.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def run_once(task, d, method, seed):
    """
    Perform one complete run of the selected method.

    Parameters
    ----------
    - task : int, 1 for the single-mechanism loss function; 2 for the two-mechanism loss function.
    - d : int, Number of coordinates per point.
    - method : str, One of the names in METHODS.
    - seed : int, Seed used to initialize NumPy's random-number generator once
    at the beginning of this run. Do not reset it between batches.

    Returns
    -------
    - result : dictionary
        Store the following fields:

        "task"              : task number
        "dimension"         : d
        "method"            : method name
        "seed"              : seed used
        "estimate"          : final integral estimate
        "final_size"        : number of final points
        "ess_fraction"      : final ESS divided by final_size
        "final_mean"        : learned mean, or "" for fixed methods
        "final_tau"         : learned standard deviation, or ""
        "positive_estimate" : estimate for the mechanism at +1 for Task 2,
                              or "" for Task 1
        "negative_estimate" : estimate for the mechanism at -1 for Task 2,
                              or "" for Task 1

    - trajectory : list of dictionaries
        For adaptive methods, record initialization and all five
        updates. Each entry must contain:

        "round"     : number of updates completed, from 0 to 5
        "mean"      : shared mean at that stage
        "tau"       : shared standard deviation at that stage
        "pilot_ess" : ESS of the batch used for that update;
                      use "" for the initialization entry

        For crude MC and fixed importance sampling, return [].

    Important
    ---------
    Restart learning for every adaptive run. Calculate its final
    estimate using only the fresh final batch, with q_5 fixed.
    Do not use exact_integral anywhere inside this function.
    """
    if task not in (1, 2):
        raise ValueError(f"Unknown task: {task}")
    rng.seed(seed)
    two_regions = task == 2

    mean = 0.0
    tau = 1.0
    trajectory = []

    if method in ("adaptive_0", "adaptive_0.2"):
        epsilon = 0.0 if method == "adaptive_0" else 0.2
        trajectory.append({
            "round": 0,
            "mean": mean,
            "tau": tau,
            "pilot_ess": "",
        })

        for round_idx in range(1, ROUNDS + 1):
            x_pilot = draw_proposal(BATCH_SIZE, d, mean, tau, epsilon)
            q_pilot = proposal_density(x_pilot, mean, tau, epsilon)
            z_pilot, _, _ = contributions(x_pilot, q_pilot, two_regions, crude=False)
            alpha = normalized_contributions(z_pilot)
            # Eq. (9), reusing the already-normalized alpha.
            pilot_ess = float(1.0 / np.dot(alpha, alpha))
            mean, tau = update_parameters(x_pilot, alpha, mean, tau)
            trajectory.append({
                "round": round_idx,
                "mean": mean,
                "tau": tau,
                "pilot_ess": pilot_ess,
            })

        # Freeze q_5 and estimate J_d from a fresh final batch.
        final_size = FINAL_SIZE
        x_final = draw_proposal(final_size, d, mean, tau, epsilon)
        q_final = proposal_density(x_final, mean, tau, epsilon)
        z, z_plus, z_minus = contributions(x_final, q_final, two_regions, crude=False)
        final_mean = mean
        final_tau = tau

    elif method == "crude":
        final_size = FIXED_SIZE
        x_final = draw_proposal(final_size, d, 0.0, 1.0, 1.0)
        z, z_plus, z_minus = contributions(x_final, None, two_regions, crude=True)
        final_mean = ""
        final_tau = ""

    elif method == "fixed":
        final_size = FIXED_SIZE
        x_final = draw_proposal(final_size, d, 1.0, 1.0, 0.0)
        q_final = normal_density(x_final, mean=1.0, tau=1.0)
        z, z_plus, z_minus = contributions(x_final, q_final, two_regions, crude=False)
        final_mean = ""
        final_tau = ""

    else:
        raise ValueError(f"Unknown method: {method}")

    estimate = float(np.mean(z))
    ess_fraction = effective_sample_size(z) / final_size

    result = {
        "task": task,
        "dimension": d,
        "method": method,
        "seed": seed,
        "estimate": estimate,
        "final_size": final_size,
        "ess_fraction": ess_fraction,
        "final_mean": final_mean,
        "final_tau": final_tau,
        "positive_estimate": float(np.mean(z_plus)) if two_regions else "",
        "negative_estimate": float(np.mean(z_minus)) if two_regions else "",
    }
    return result, trajectory


def summarize(results):
    """
    Calculate the required summary statistics across independent runs.

    Parameters
    ----------
    - results : list of dictionaries, it stores completed run records, including the "relative_error" field
        added in main().

    Returns
    -------
    - summary : list of dictionaries, One row per task, dimension, and method, containing:

        "task"
        "dimension"
        "method"
        "runs"
        "median_relative_error"
        "minimum_relative_error"
        "maximum_relative_error"
        "median_ess_fraction"

    Calculate statistics separately for each setting. For example,
    do not combine results from different dimensions.

    For median_ess_fraction, take the median of the individual
    runs' final ESS fractions; do not pool their samples.
    """
    grouped = {}
    for row in results:
        key = (row["task"], row["dimension"], row["method"])
        grouped.setdefault(key, []).append(row)

    ordered_keys = sorted(
        grouped.keys(),
        key=lambda k: (k[0], k[1], METHODS.index(k[2])),
    )

    summary = []
    for task, d, method in ordered_keys:
        group = grouped[(task, d, method)]
        rel_errors = np.array(
            [row["relative_error"] for row in group], dtype=np.float64
        )
        ess_fractions = np.array(
            [row["ess_fraction"] for row in group], dtype=np.float64
        )
        summary.append({
            "task": task,
            "dimension": d,
            "method": method,
            "runs": len(group),
            "median_relative_error": float(np.median(rel_errors)),
            "minimum_relative_error": float(np.min(rel_errors)),
            "maximum_relative_error": float(np.max(rel_errors)),
            "median_ess_fraction": float(np.median(ess_fractions)),
        })

    return summary


def _run_setting(task, d, method, results, trajectories):
    """Run REPEATS independent seeds for one (task, d, method) setting."""
    benchmark = exact_integral(d)
    half_benchmark = benchmark / 2.0

    for run in range(1, REPEATS + 1):
        seed = seed_for_run(task, d, method, run)
        record, trajectory = run_once(task, d, method, seed)

        record["run"] = run
        record["exact_integral"] = benchmark
        record["relative_error"] = float(
            abs(record["estimate"] - benchmark) / benchmark
        )
        if task == 2:
            record["positive_ratio"] = float(
                record["positive_estimate"] / half_benchmark
            )
            record["negative_ratio"] = float(
                record["negative_estimate"] / half_benchmark
            )
        else:
            record["positive_ratio"] = ""
            record["negative_ratio"] = ""

        results.append(record)

        for entry in trajectory:
            trajectories.append({
                "task": task,
                "dimension": d,
                "method": method,
                "run": run,
                "seed": seed,
                **entry,
            })


def main():
    """
    Run both tasks, save the results, and generate the figures.

    Task 1
    ------
    Run every method in METHODS at each dimension in DIMENSIONS,
    with REPEATS independent runs per setting.

    Task 2
    ------
    Use only d=25. Run crude MC and both adaptive settings, with
    REPEATS independent runs per setting. Omit fixed importance
    sampling.

    For each run
    ------------
    Obtain its seed using seed_for_run(), then call run_once().
    After it finishes, use exact_integral() to add these fields
    to its result dictionary:

    "run"            : run index, from 1 to REPEATS
    "exact_integral" : benchmark value
    "relative_error": absolute error divided by the benchmark
    "positive_ratio": positive component estimate / (benchmark / 2),
                      or "" for Task 1
    "negative_ratio": negative component estimate / (benchmark / 2),
                      or "" for Task 1

    For every trajectory entry, also attach the identifying fields
    "task", "dimension", "method", "run", and "seed".

    Save the following files in OUTPUT using save_csv():
    ----
    runs.csv          : all individual run records
    pilot_history.csv : all adaptive trajectories
    summary.csv       : the output of summarize(results)

    Finally, call:
        plot_errors(summary, OUTPUT)
        plot_learning(trajectories, OUTPUT)
        plot_components(results, OUTPUT)

    Keep every run, including those with poor estimates.
    """
    OUTPUT.mkdir(exist_ok=True)

    results = []
    trajectories = []

    # Task 1: single high-loss region across d in {10, 25, 50}, all 4 methods.
    for d in DIMENSIONS:
        for method in METHODS:
            _run_setting(1, d, method, results, trajectories)

    # Task 2 will be enabled in the next phase after reviewing Task 1 results.

    summary = summarize(results)

    save_csv(OUTPUT / "runs.csv", results)
    save_csv(OUTPUT / "pilot_history.csv", trajectories)
    save_csv(OUTPUT / "summary.csv", summary)

    plot_errors(summary, OUTPUT)
    plot_learning(trajectories, OUTPUT)


if __name__ == "__main__":
    main()
