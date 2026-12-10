"""Validate Lloyd solutions and point-to-center distance accounting."""
from pathlib import Path
import argparse

import numpy as np
from sklearn.cluster import KMeans
from threadpoolctl import threadpool_limits

from experiment import ROOT, K, N, POOLS, SCENARIOS, dataset, seed, refine, write_rows


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=ROOT / "results")
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    checks = []
    with threadpool_limits(limits=1):
        for name in SCENARIOS:
            x = dataset(name, 0)
            for pool in POOLS:
                centers, labels, score, cost = seed(x, K, pool, np.random.default_rng(811))
                initial = centers.copy()
                direct = ((x[:, None] - centers[None, :]) ** 2).sum(axis=2)
                assert np.array_equal(labels, direct.argmin(axis=1))
                assert np.isclose(score, direct.min(axis=1).sum())
                assert cost == N * (K if pool == 0 else 1 + (K-1)*pool)
                for _ in range(1000):
                    previous = score
                    centers, labels, score, stable, actual = refine(x, centers, labels)
                    assert score <= previous + 1e-8 and actual == N*K
                    if stable:
                        break
                else:
                    raise RuntimeError("Reference test failed to converge")
                ref = KMeans(n_clusters=K, init=initial, n_init=1, tol=0,
                             max_iter=1000, algorithm="lloyd", random_state=811).fit(x)
                assert np.array_equal(labels, ref.labels_)
                assert np.allclose(centers, ref.cluster_centers_, atol=1e-10, rtol=0)
                assert np.isclose(score, ref.inertia_, atol=1e-8, rtol=0)
                checks.append(dict(scenario=name, pool=pool, inertia=score,
                                   sklearn_inertia=ref.inertia_, abs_error=abs(score-ref.inertia_),
                                   same_labels=True))
    write_rows(args.out / "sklearn_checks.csv", checks)
    print(f"{len(checks)} comparisons passed. Max absolute inertia error "
          f"{max(c['abs_error'] for c in checks):.3g}")


if __name__ == "__main__":
    main()

