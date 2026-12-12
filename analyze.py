"""Summarize the logged trials and draw the two figures used in the report."""

import argparse
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.stats import pearsonr, spearmanr

from experiment import N, POOLS, ROOT, SCENARIOS, dataset


def summarize_budgets(data, target):
    spent = data["seed_evals"] + data["refine_evals"]
    assert (spent + data["unused"] == data["budget"]).all()
    assert (data["unused"] >= 0).all()

    # Check that extending a run's budget never worsens its best known score.
    matched = data.pivot(index=["scenario", "replicate", "pool"],
                         columns="passes", values="loss")
    assert (matched[48] <= matched[12] + 1e-10).all()

    groups = data.groupby(["scenario", "passes", "pool"], sort=False)
    measures = ["loss", "starts", "seed_evals", "refine_evals", "unused"]
    means = groups[measures].mean()
    means.to_csv(target / "means.csv")
    print(means["loss"].unstack().round(3))

    median_seconds = data.groupby(["passes", "pool"])["seconds"].median()
    (1000 * median_seconds).rename("median_ms").to_csv(target / "timings.csv")


def paired_intervals(data):
    """Compare each ++ method with uniform on exactly the same replicates."""
    rng = np.random.default_rng(5501)
    rows = []
    for (scenario, passes), trials in data.groupby(["scenario", "passes"]):
        scores = trials.pivot(index="replicate", columns="pool", values="loss")
        for pool in POOLS[1:]:
            differences = (scores[pool] - scores[0]).to_numpy()
            # Each bootstrap sample redraws 32 differences, with replacement.
            samples = rng.choice(differences, size=(10000, len(differences)), replace=True)
            low, high = np.quantile(samples.mean(axis=1), [0.025, 0.975])
            rows.append(dict(scenario=scenario, passes=passes, pool=pool,
                             delta_vs_uniform=differences.mean(), low=low, high=high))
    return pd.DataFrame(rows)


def plot_geometries(target):
    figure, axes = plt.subplots(1, 4, figsize=(10, 2.9), layout="constrained")
    for scenario, axis in zip(SCENARIOS, axes):
        points = dataset(scenario, 0)
        axis.scatter(points[:, 0], points[:, 1], color="#176278", s=5, alpha=0.64, linewidths=0)
        axis.set(xlim=(-25, 25), ylim=(-25, 25), aspect="equal", title=scenario,
                 xticks=[-20, 0, 20], yticks=[-20, 0, 20], xlabel="x₁")
    axes[0].set_ylabel("x₂")
    figure.savefig(target / "geometries.png", dpi=185)
    plt.close(figure)


def summarize_uci(target):
    figure, axes = plt.subplots(1, 2, figsize=(9.2, 2.85), layout="constrained")
    rows = []
    for name, axis in zip(("yeast", "spambase"), axes):
        trials = pd.read_csv(target / f"{name}.csv", float_precision="round_trip")
        initial = trials["initial_sse"]
        final = trials["final_sse"]
        rows.append(dict(dataset=name, repeats=len(trials), mean_final_sse=final.mean(),
                         pearson=pearsonr(initial, final).statistic,
                         spearman=spearmanr(initial, final).statistic,
                         median_ms=1000 * trials["seconds"].median()))

        axis.scatter(initial, final, s=15, color="#176278", alpha=0.64, edgecolors="none")
        axis.set(title=name.capitalize(), xlabel="Initial SSE", ylabel="Final SSE")
        axis.grid(axis="y", color="#dddddd", linewidth=0.6)
        axis.set_axisbelow(True)
    figure.savefig(target / "uci_correlations.png", dpi=185)
    plt.close(figure)
    pd.DataFrame(rows).to_csv(target / "uci_summary.csv", index=False)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=ROOT / "results")
    target = parser.parse_args().out
    data = pd.read_csv(target / "budgets.csv")
    data["loss"] = data["best_sse"] / N
    summarize_budgets(data, target)
    intervals = paired_intervals(data)
    intervals.to_csv(target / "paired_intervals.csv", index=False)
    print(intervals.query("passes == 12 and pool == 8").round(3))

    plt.rcParams.update({"font.size": 10, "axes.spines.top": False, "axes.spines.right": False})
    plot_geometries(target)
    summarize_uci(target)


if __name__ == "__main__":
    main()

