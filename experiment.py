"""Run the fixed-budget experiment and the Yeast and Spambase reproduction."""

import argparse
import csv
from pathlib import Path
from time import perf_counter

import numpy as np
from scipy.stats import pearsonr, spearmanr

from kmeans import budget_run, refine, seed

ROOT = Path(__file__).resolve().parent
SCENARIOS = ("Separated", "Overlap", "Imbalance", "Outliers")
POOLS = (0, 1, 2, 4, 8)  # Uniform, vanilla ++, then three greedy pool sizes.
BUDGETS = (12, 48)        # Multiples of one full assignment pass (N * K).
N = 480
K = 6


def dataset(scenario, replicate):
    """Generate one 2D mixture. Change one factor from the separated case."""
    rng = np.random.default_rng([4734, replicate])
    angles = np.arange(K) * (2 * np.pi / K)
    radius = 2.5 if scenario == "Overlap" else 7.0
    centers = radius * np.column_stack((np.cos(angles), np.sin(angles)))

    counts = [80] * K
    if scenario == "Imbalance":
        counts = [240, 112, 64, 32, 20, 12]
    points = np.repeat(centers, counts, axis=0) + rng.normal(size=(N, 2))
    if scenario == "Outliers":
        # Replace the first four rows of each 80-point group.
        for group in range(K):
            first = group * 80
            points[first:first + 4] = rng.uniform(-24, 24, size=(4, 2))
    return points


def synthetic_trials():
    """Run each method on the same points under each budget."""
    rows = []
    for scenario in SCENARIOS:
        for replicate in range(32):
            points = dataset(scenario, replicate)
            assert points.shape == (N, 2) and np.isfinite(points).all()
            for passes in BUDGETS:
                budget = passes * N * K
                for pool in POOLS:
                    # Use the same starting random stream for both budgets.
                    rng = np.random.default_rng([2026, replicate, pool])
                    start = perf_counter()
                    result = budget_run(points, K, pool, budget, rng)
                    result["seconds"] = perf_counter() - start
                    row = dict(scenario=scenario, replicate=replicate, pool=pool,
                               passes=passes, budget=budget)
                    row.update(result)
                    rows.append(row)
    return rows


def load_uci(name):
    """Return scaled features, the cluster count and the candidate pool size."""
    if name == "yeast":
        raw = np.loadtxt(ROOT / "data/yeast.data", usecols=range(1, 9))
        expected_shape, k, pool = (1484, 8), 10, 4
    elif name == "spambase":
        raw = np.loadtxt(ROOT / "data/spambase.data", delimiter=",", usecols=range(57))
        expected_shape, k, pool = (4601, 57), 2, 2
    else:
        raise ValueError(f"Unknown UCI dataset: {name}")

    assert raw.shape == expected_shape and np.isfinite(raw).all()
    feature_range = np.ptp(raw, axis=0)
    feature_range[feature_range == 0] = 1  # A constant feature scales to zero.
    scaled = (raw - raw.min(axis=0)) / feature_range
    return scaled, k, pool


def uci_trials(name):
    """Keep both the starting and converged SSE for 150 independent starts."""
    points, k, pool = load_uci(name)
    rows = []
    for replicate in range(150):
        start = perf_counter()
        rng = np.random.default_rng([1701, replicate])
        centers, labels, initial_sse, seed_evals = seed(points, k, pool, rng)
        refine_evals = 0
        for iteration in range(1, 1001):
            centers, labels, final_sse, converged, cost = refine(points, centers, labels)
            refine_evals += cost
            if converged:
                break
        if not converged:
            raise RuntimeError(f"{name} run did not converge")
        rows.append(dict(
            replicate=replicate, k=k, pool=pool, initial_sse=initial_sse,
            final_sse=final_sse, seed_evals=seed_evals, refine_evals=refine_evals,
            iterations=iteration, seconds=perf_counter() - start,
        ))
    return rows


def write_rows(path, rows):
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)


def demo():
    """Fit all five methods to one dataset and print where the budget went."""
    points = dataset("Outliers", 0)
    budget = 12 * N * K
    print(f"Outliers, replicate 0, cap = {budget:,} distances")
    print("Pool        Best SSE   Seeding    Lloyd   Unused  Starts")
    for pool in POOLS:
        rng = np.random.default_rng([2026, 0, pool])
        row = budget_run(points, K, pool, budget, rng)
        label = "Uniform" if pool == 0 else str(pool)
        print(f"{label:8} {row['best_sse']:11.2f} {row['seed_evals']:8d} "
              f"{row['refine_evals']:8d} {row['unused']:8d} {row['starts']:6d}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--demo", action="store_true", help="Compare methods on one dataset")
    parser.add_argument("--out", type=Path, default=ROOT / "results")
    args = parser.parse_args()
    if args.demo:
        demo()
        return

    args.out.mkdir(parents=True, exist_ok=True)
    write_rows(args.out / "budgets.csv", synthetic_trials())
    for name in ("yeast", "spambase"):
        rows = uci_trials(name)
        write_rows(args.out / f"{name}.csv", rows)
        initial = [row["initial_sse"] for row in rows]
        final = [row["final_sse"] for row in rows]
        print(f"{name}: Pearson r={pearsonr(initial, final).statistic:.4f}, "
              f"Spearman rho={spearmanr(initial, final).statistic:.4f}")

    from tracking import log_results
    log_results(args.out)


if __name__ == "__main__":
    main()

