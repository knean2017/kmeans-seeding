"""Rebuild exhibits, summaries, and descriptive paired bootstrap intervals."""
from pathlib import Path
import argparse

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.stats import pearsonr, spearmanr

from experiment import ROOT, N, POOLS, SCENARIOS, dataset


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=ROOT / "results")
    target = parser.parse_args().out
    data = pd.read_csv(target / "budgets.csv")
    assert (data.seed_evals + data.refine_evals + data.unused == data.budget).all()
    assert (data.unused >= 0).all()
    data["loss"] = data.best_sse / N
    grouped = data.groupby(["scenario", "passes", "pool"], sort=False)
    summary = grouped[["loss", "starts", "seed_evals", "refine_evals", "unused"]].mean()
    summary.to_csv(target / "means.csv")
    wide = data.pivot(index=["scenario", "replicate", "pool"], columns="passes", values="loss")
    assert (wide[48] <= wide[12] + 1e-10).all()
    rng = np.random.default_rng(5501)
    records = []
    for (scenario, passes), group in data.groupby(["scenario", "passes"]):
        pivot = group.pivot(index="replicate", columns="pool", values="loss")
        for pool in POOLS[1:]:
            diffs = (pivot[pool] - pivot[0]).to_numpy()
            boot = rng.choice(diffs, size=(10000, len(diffs)), replace=True).mean(axis=1)
            low, high = np.quantile(boot, [.025, .975])
            records.append(dict(scenario=scenario, passes=passes, pool=pool,
                                delta_vs_uniform=diffs.mean(), low=low, high=high))
    pd.DataFrame(records).to_csv(target / "paired_intervals.csv", index=False)
    plt.rcParams.update({"font.size": 10, "axes.spines.top": False, "axes.spines.right": False})
    fig, axes = plt.subplots(1, 4, figsize=(10, 2.9), layout="constrained")
    for scenario, ax in zip(SCENARIOS, axes):
        x = dataset(scenario, 0)
        ax.scatter(*x.T, color="#176278", s=5, alpha=.64, linewidths=0)
        ax.set(xlim=(-25, 25), ylim=(-25, 25), aspect="equal", title=scenario,
               xticks=[-20, 0, 20], yticks=[-20, 0, 20], xlabel="x₁")
    axes[0].set_ylabel("x₂")
    fig.savefig(target / "geometries.png", dpi=185)
    plt.close(fig)
    fig, axes = plt.subplots(1, 2, figsize=(9.2, 2.85), layout="constrained")
    uci_summary = []
    for name, ax in zip(("yeast", "spambase"), axes):
        runs = pd.read_csv(target / f"{name}.csv", float_precision="round_trip")
        x, y = runs.initial_sse, runs.final_sse
        ax.scatter(x, y, s=15, color="#176278", alpha=.64, edgecolors="none")
        ax.set(title=name.capitalize(), xlabel="Initial SSE", ylabel="Final SSE")
        ax.grid(axis="y", color="#dddddd", linewidth=.6)
        ax.set_axisbelow(True)
        uci_summary.append(dict(dataset=name, repeats=len(runs), mean_final_sse=y.mean(),
                                pearson=pearsonr(x, y).statistic, spearman=spearmanr(x, y).statistic,
                                median_ms=1000 * runs.seconds.median()))
    fig.savefig(target / "uci_correlations.png", dpi=185)
    plt.close(fig)
    pd.DataFrame(uci_summary).to_csv(target / "uci_summary.csv", index=False)
    timings = 1000 * data.groupby(["passes","pool"]).seconds.median()
    timings.rename("median_ms").to_csv(target / "timings.csv")
    print(summary.loss.unstack().round(3))
    print(pd.DataFrame(records).query("passes == 12 and pool == 8").round(3))


if __name__ == "__main__":
    main()

