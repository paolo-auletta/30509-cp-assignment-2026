"""
30509 — High-Dimensional Integration to Estimate Insurance Losses

Plotting functions for the assignment.
This file is provided: NO CHANGES ARE REQUIRED.

experiments.py passes the results and output folder to these functions.
Run experiments.py to generate the figures.
"""

from pathlib import Path

import numpy as np
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt


METHODS = ("crude", "fixed", "adaptive_0", "adaptive_0.2")

LABELS = {
    "crude": "Crude MC",
    "fixed": "Fixed importance sampling",
    "adaptive_0": "Adaptive, epsilon = 0",
    "adaptive_0.2": "Adaptive, epsilon = 0.2",
}

COLORS = {
    "crude": "tab:blue",
    "fixed": "tab:orange",
    "adaptive_0": "tab:green",
    "adaptive_0.2": "tab:red",
}

plt.rcParams.update({
    "font.size": 10,
    "axes.spines.top": False,
    "axes.spines.right": False,
})


def plot_errors(summary, output):
    """
    Plot Task 1 relative errors against dimension.

    Parameters
    ----------
    - summary : list of dictionaries, Output of summarize() in experiments.py.
    - output : Path or str, Folder in which to save the figure.

    Each method is represented by its median relative error.
    Vertical bars show the minimum–maximum range across runs;
    they are not confidence intervals.

    Saves
    -----
    task1_errors.png
    """
    output = Path(output)
    output.mkdir(parents=True, exist_ok=True)

    fig, ax = plt.subplots(
        figsize=(8, 4.8),
        layout="constrained",
    )

    for method in METHODS:
        rows = [
            row for row in summary
            if row["task"] == 1 and row["method"] == method
        ]
        rows = sorted(rows, key=lambda row: row["dimension"])

        if not rows:
            continue

        dimensions = np.array([
            row["dimension"] for row in rows
        ])
        medians = np.array([
            row["median_relative_error"] for row in rows
        ])
        minimums = np.array([
            row["minimum_relative_error"] for row in rows
        ])
        maximums = np.array([
            row["maximum_relative_error"] for row in rows
        ])

        error_bars = np.array([
            medians - minimums,
            maximums - medians,
        ])

        ax.errorbar(
            dimensions,
            medians,
            yerr=error_bars,
            color=COLORS[method],
            label=LABELS[method],
            marker="o",
            capsize=4,
        )

    dimensions = sorted({
        row["dimension"]
        for row in summary
        if row["task"] == 1
    })

    ax.set_xlabel("Dimension")
    ax.set_ylabel("Relative error")
    ax.set_title("Task 1: median errors and minimum–maximum ranges")
    ax.set_xticks(dimensions)
    ax.set_yscale("symlog", linthresh=1e-6)

    ax.grid(alpha=0.2)
    ax.legend(fontsize=9)

    fig.savefig(output / "task1_errors.png", dpi=180)
    plt.close(fig)


def plot_learning(trajectories, output):
    """
    Plot Task 1 parameter histories at d=25 for both adaptive settings.

    Parameters
    ----------
    - trajectories : list of dictionaries, Combined histories assembled in experiments.py.
        Each entry includes task, dimension, method, run, round,
        mean, tau, and pilot_ess.
    - output : Path or str, Folder in which to save the figure.

    Show one line per independent run. The horizontal axis counts
    completed updates: 0 is initialization, followed by updates 1–5.
    The lower panels show standard deviations, not variances.

    Saves
    -----
    task1_learning.png
    """
    output = Path(output)
    output.mkdir(parents=True, exist_ok=True)

    adaptive_methods = ("adaptive_0", "adaptive_0.2")

    fig, axes = plt.subplots(
        2,
        2,
        figsize=(9, 5.5),
        sharex=True,
        sharey="row",
        layout="constrained",
    )

    for column, method in enumerate(adaptive_methods):
        selected = [
            row for row in trajectories
            if row["task"] == 1
            and row["dimension"] == 25
            and row["method"] == method
        ]

        run_numbers = sorted({
            row["run"] for row in selected
        })

        for run in run_numbers:
            history = [
                row for row in selected
                if row["run"] == run
            ]
            history = sorted(
                history,
                key=lambda row: row["round"],
            )

            rounds = [row["round"] for row in history]
            means = [row["mean"] for row in history]
            taus = [row["tau"] for row in history]

            line, = axes[0, column].plot(
                rounds,
                means,
                marker=".",
                linewidth=1,
                alpha=0.7,
            )
            axes[1, column].plot(
                rounds,
                taus,
                color=line.get_color(),
                marker=".",
                linewidth=1,
                alpha=0.7,
            )

        axes[0, column].set_title(LABELS[method])
        axes[1, column].set_xlabel("Updates completed")

        recorded_rounds = sorted({
            row["round"] for row in selected
        })
        axes[1, column].set_xticks(recorded_rounds)

    axes[0, 0].set_ylabel("Shared mean")
    axes[1, 0].set_ylabel("Standard deviation")

    for ax in axes.flat:
        ax.grid(alpha=0.2)

    fig.suptitle(
        "Task 1: learning at d = 25, one line per run"
    )

    fig.savefig(output / "task1_learning.png", dpi=180)
    plt.close(fig)


def plot_components(results, output):
    """
    Plot the two relative component estimates from Task 2.

    Parameters
    ----------
    - results : list of dictionaries, Individual run records assembled in experiments.py,
        including positive_ratio and negative_ratio.
    - output : Path or str, Folder in which to save the figure.

    Each adaptive setting has its own panel. The reference value
    is 1 because each component's exact integral is J_d/2.

    Saves
    -----
    task2_components.png
    """
    output = Path(output)
    output.mkdir(parents=True, exist_ok=True)

    adaptive_methods = ("adaptive_0", "adaptive_0.2")

    fig, axes = plt.subplots(
        1,
        2,
        figsize=(10, 4.5),
        sharey=True,
        layout="constrained",
    )

    for ax, method in zip(axes, adaptive_methods):
        rows = [
            row for row in results
            if row["task"] == 2
            and row["dimension"] == 25
            and row["method"] == method
        ]
        rows = sorted(rows, key=lambda row: row["run"])

        runs = np.array([
            row["run"] for row in rows
        ])
        positive_ratios = np.array([
            row["positive_ratio"] for row in rows
        ])
        negative_ratios = np.array([
            row["negative_ratio"] for row in rows
        ])

        ax.scatter(
            runs - 0.08,
            positive_ratios,
            color="tab:blue",
            marker="o",
            label="Mechanism at +1",
        )
        ax.scatter(
            runs + 0.08,
            negative_ratios,
            color="tab:orange",
            marker="x",
            label="Mechanism at -1",
        )

        ax.axhline(
            1.0,
            color="black",
            linestyle="--",
            linewidth=1,
            label="Correct value",
        )

        ax.set_title(LABELS[method])
        ax.set_xlabel("Independent run")
        ax.set_xticks(runs)
        ax.set_yscale("symlog", linthresh=1e-3)
        ax.grid(alpha=0.2)

    axes[0].set_ylabel("Component estimate / (J_d / 2)")
    axes[1].legend(fontsize=8)

    fig.suptitle(
        "Task 2: estimates of the two component integrals"
    )

    fig.savefig(output / "task2_components.png", dpi=180)
    plt.close(fig)