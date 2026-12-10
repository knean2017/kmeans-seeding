"""Distance-budgeted Lloyd clustering and a restricted Yeast reproduction."""
import argparse
import csv
from pathlib import Path
from time import perf_counter

import numpy as np
from scipy.stats import pearsonr, spearmanr

ROOT = Path(__file__).resolve().parent
SCENARIOS = ("Separated", "Overlap", "Imbalance", "Outliers")
POOLS = (0, 1, 2, 4, 8)  # 0 = uniform sampling without replacement
BUDGETS = (12, 48)
N, K = 480, 6


def dataset(scenario, replicate):
    rng = np.random.default_rng([4734, replicate])
    angle = np.arange(K) * (2 * np.pi / K)
    radius = 2.5 if scenario == "Overlap" else 7.0
    centers = radius * np.column_stack((np.cos(angle), np.sin(angle)))
    counts = [80] * K if scenario != "Imbalance" else [240, 112, 64, 32, 20, 12]
    x = np.repeat(centers, counts, axis=0) + rng.normal(size=(N, 2))
    if scenario == "Outliers":
        # Replace four observations per group, preserving the total row count.
        idx = (np.arange(K)[:, None] * 80 + np.arange(4)).ravel()
        x[idx] = rng.uniform(-24, 24, size=(len(idx), 2))
    return x


class DistanceCounter:
    """Count actual entries produced by each vectorized distance kernel."""
    def __init__(self):
        self.count = 0

    def __call__(self, x, centers):
        delta = x[:, None, :] - centers[None, :, :]
        squared = np.einsum("nkd,nkd->nk", delta, delta)
        self.count += squared.size
        return squared


def seed(x, k, pool, rng):
    n = len(x)
    distances = DistanceCounter()
    if pool == 0:
        centers = x[rng.choice(n, k, replace=False)].copy()
        matrix = distances(x, centers)
        labels = matrix.argmin(axis=1)
        return centers, labels, matrix.min(axis=1).sum(), distances.count
    centers = [x[rng.integers(n)]]
    nearest = distances(x, np.array(centers))[:, 0]
    labels = np.zeros(n, dtype=int)
    for j in range(1, k):
        mass = nearest.sum()
        indices = rng.choice(n, size=pool, replace=True,
                             p=nearest / mass if mass > 0 else None)
        matrix = distances(x, x[indices])
        winner = np.minimum(nearest[:, None], matrix).sum(axis=0).argmin()
        improves = matrix[:, winner] < nearest
        labels[improves] = j
        nearest = np.minimum(nearest, matrix[:, winner])
        centers.append(x[indices[winner]])
    return np.array(centers), labels, nearest.sum(), distances.count


def refine(x, centers, labels):
    means = centers.copy()
    for j in range(len(centers)):
        members = x[labels == j]
        if len(members):
            means[j] = members.mean(axis=0)
    distances = DistanceCounter()
    matrix = distances(x, means)
    updated = matrix.argmin(axis=1)
    return means, updated, matrix.min(axis=1).sum(), np.array_equal(updated, labels), distances.count


def budget_run(x, k, pool, budget, rng):
    n = len(x)
    seed_cost = n * (k if pool == 0 else 1 + (k - 1) * pool)
    step = n * k
    spent_seed = spent_refine = starts = finished = 0
    best = np.inf
    while spent_seed + spent_refine + seed_cost <= budget:
        centers, labels, score, cost = seed(x, k, pool, rng)
        assert cost == seed_cost
        spent_seed += cost
        best = min(best, score)
        starts += 1
        while spent_seed + spent_refine + step <= budget:
            centers, labels, score, stable, actual = refine(x, centers, labels)
            assert actual == step
            spent_refine += actual
            best = min(best, score)
            if stable:
                finished += 1
                break
        else:
            break
    if starts == 0:
        raise ValueError("Budget cannot score the first seed set")
    return dict(best_sse=best, seed_evals=spent_seed, refine_evals=spent_refine,
                starts=starts, converged=finished, unused=budget-spent_seed-spent_refine)


def write_rows(path, rows):
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=rows[0])
        writer.writeheader()
        writer.writerows(rows)


def synthetic_trials():
    rows = []
    for scenario in SCENARIOS:
        for rep in range(32):
            x = dataset(scenario, rep)
            assert x.shape == (N, 2) and np.isfinite(x).all()
            for passes in BUDGETS:
                for pool in POOLS:
                    # Reinitialize the same stream at both caps to compare prefixes.
                    rng = np.random.default_rng([2026, rep, pool])
                    start = perf_counter()
                    row = budget_run(x, K, pool, passes*N*K, rng)
                    row["seconds"] = perf_counter() - start
                    rows.append(dict(scenario=scenario, replicate=rep, pool=pool,
                                     passes=passes, budget=passes*N*K, **row))
    return rows


def uci_trials(name):
    if name == "yeast":
        raw = np.loadtxt(ROOT / "data" / "yeast.data", usecols=range(1, 9))
        shape, k, pool = (1484, 8), 10, 4
    else:
        raw = np.loadtxt(ROOT / "data" / "spambase.data", delimiter=",", usecols=range(57))
        shape, k, pool = (4601, 57), 2, 2
    assert raw.shape == shape and np.isfinite(raw).all()
    span = np.ptp(raw, axis=0)
    x = (raw - raw.min(axis=0)) / np.where(span > 0, span, 1)
    rows = []
    for rep in range(150):
        start = perf_counter()
        centers, labels, initial, cost = seed(x, k, pool, np.random.default_rng([1701, rep]))
        refinement_cost = 0
        for iteration in range(1, 1001):
            centers, labels, final, stable, actual = refine(x, centers, labels)
            refinement_cost += actual
            if stable:
                break
        else:
            raise RuntimeError(f"{name} run did not converge")
        rows.append(dict(replicate=rep, k=k, pool=pool, initial_sse=initial, final_sse=final,
                         seed_evals=cost, refine_evals=refinement_cost, iterations=iteration,
                         seconds=perf_counter() - start))
    return rows


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--demo", action="store_true", help="Compare methods on one dataset")
    parser.add_argument("--out", type=Path, default=ROOT / "results")
    args = parser.parse_args()
    if args.demo:
        x = dataset("Outliers", 0)
        print(f"Outliers, replicate 0, cap = {12*N*K:,} distances")
        print("Pool        Best SSE   Seeding    Lloyd   Unused  Starts")
        for pool in POOLS:
            r = budget_run(x, K, pool, 12*N*K, np.random.default_rng([2026, 0, pool]))
            print(f"{str(pool or 'Uniform'):8} {r['best_sse']:11.2f} {r['seed_evals']:8d} "
                  f"{r['refine_evals']:8d} {r['unused']:8d} {r['starts']:6d}")
        return
    args.out.mkdir(parents=True, exist_ok=True)
    write_rows(args.out / "budgets.csv", synthetic_trials())
    for name in ("yeast", "spambase"):
        rows = uci_trials(name)
        write_rows(args.out / f"{name}.csv", rows)
        initial = [r["initial_sse"] for r in rows]
        final = [r["final_sse"] for r in rows]
        print(f"{name}: Pearson r={pearsonr(initial, final).statistic:.4f}, "
              f"Spearman rho={spearmanr(initial, final).statistic:.4f}")
    from tracking import log_results
    log_results(args.out)



if __name__ == "__main__":
    main()

