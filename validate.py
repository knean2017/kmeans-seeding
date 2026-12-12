"""Check seed assignments and distance counts, then compare Lloyd fits with scikit-learn."""

import argparse
from pathlib import Path

import numpy as np
from sklearn.cluster import KMeans
from threadpoolctl import threadpool_limits

from experiment import K, N, POOLS, ROOT, SCENARIOS, dataset, write_rows
from kmeans import refine, seed


def check_one_fit(points, scenario, pool):
    rng = np.random.default_rng(811)
    centers, labels, sse, cost = seed(points, K, pool, rng)
    initial_centers = centers.copy()

    # Calculate seed distances independently, one center at a time.
    direct = np.empty((N, K))
    for index, center in enumerate(centers):
        direct[:, index] = ((points - center) ** 2).sum(axis=1)
    assert np.array_equal(labels, direct.argmin(axis=1))
    assert np.isclose(sse, direct.min(axis=1).sum())
    expected_cost = N * K if pool == 0 else N + (K - 1) * pool * N
    assert cost == expected_cost

    for _ in range(1000):
        previous_sse = sse
        centers, labels, sse, converged, cost = refine(points, centers, labels)
        assert sse <= previous_sse + 1e-8
        assert cost == N * K
        if converged:
            break
    if not converged:
        raise RuntimeError("Reference test failed to converge")

    # Identical initial centers isolate the Lloyd updates from seeding randomness.
    reference = KMeans(n_clusters=K, init=initial_centers, n_init=1, tol=0,
                       max_iter=1000, algorithm="lloyd", random_state=811).fit(points)
    assert np.array_equal(labels, reference.labels_)
    assert np.allclose(centers, reference.cluster_centers_, atol=1e-10, rtol=0)
    assert np.isclose(sse, reference.inertia_, atol=1e-8, rtol=0)
    return dict(scenario=scenario, pool=pool, inertia=sse, sklearn_inertia=reference.inertia_,
                abs_error=abs(sse - reference.inertia_), same_labels=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=ROOT / "results")
    target = parser.parse_args().out
    target.mkdir(parents=True, exist_ok=True)

    checks = []
    with threadpool_limits(limits=1):
        for scenario in SCENARIOS:
            points = dataset(scenario, 0)
            for pool in POOLS:
                checks.append(check_one_fit(points, scenario, pool))
    write_rows(target / "sklearn_checks.csv", checks)
    max_error = max(row["abs_error"] for row in checks)
    print(f"{len(checks)} comparisons passed. Max absolute inertia error {max_error:.3g}")


if __name__ == "__main__":
    main()

