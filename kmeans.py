"""The clustering algorithm. A unit of budget is one point-to-center distance."""

import numpy as np


def squared_distances(points, centers):
    """Row i, column j holds the squared distance from point i to center j."""
    offsets = points[:, None, :] - centers[None, :, :]
    # Dot each offset with itself: dx*dx + dy*dy in two dimensions.
    # The last index (d) runs over features. The output keeps points and centers.
    return np.einsum("nkd,nkd->nk", offsets, offsets)


def seed(x, k, pool, rng):
    """Choose k centers. Return centers, nearest-center labels, SSE and cost."""
    n = len(x)
    if pool == 0:  # Uniform baseline: draw all centers at once.
        centers = x[rng.choice(n, k, replace=False)].copy()
        distances = squared_distances(x, centers)
        labels = distances.argmin(axis=1)
        sse = distances.min(axis=1).sum()
        return centers, labels, sse, distances.size

    # Both k-means++ methods start with one uniformly chosen point.
    centers = [x[rng.integers(n)]]
    nearest = squared_distances(x, np.array(centers))[:, 0]
    labels = np.zeros(n, dtype=int)
    cost = nearest.size

    for center_index in range(1, k):
        # A point far from its closest center has a larger chance of selection.
        # If all distances are zero, NumPy's default is uniform sampling.
        total_sse = nearest.sum()
        probabilities = nearest / total_sse if total_sse > 0 else None
        candidates = rng.choice(n, size=pool, replace=True, p=probabilities)
        distances = squared_distances(x, x[candidates])
        cost += distances.size

        # Each column asks: what would every point's distance be if we added
        # this candidate? Sum down the column to get that candidate's SSE.
        possible_distances = np.minimum(nearest[:, None], distances)
        candidate_sse = possible_distances.sum(axis=0)
        winner = candidate_sse.argmin()  # Vanilla ++ has only one candidate.
        closer = distances[:, winner] < nearest
        labels[closer] = center_index
        nearest = possible_distances[:, winner].copy()
        centers.append(x[candidates[winner]])

    return np.array(centers), labels, nearest.sum(), cost


def refine(x, centers, labels):
    """Take one Lloyd step: move centers to the means, then reassign points."""
    new_centers = centers.copy()
    for cluster in range(len(centers)):
        members = x[labels == cluster]
        if len(members) > 0:  # An empty cluster keeps its previous center.
            new_centers[cluster] = members.mean(axis=0)

    distances = squared_distances(x, new_centers)
    new_labels = distances.argmin(axis=1)
    sse = distances.min(axis=1).sum()
    converged = np.array_equal(labels, new_labels)
    return new_centers, new_labels, sse, converged, distances.size


def seeding_cost(n, k, pool):
    """Predict the cost before starting. The run counts actual matrix entries."""
    if pool == 0:
        return n * k
    return n + (k - 1) * pool * n


def budget_run(x, k, pool, budget, rng):
    """Refine each start until convergence or the budget runs out."""
    start_cost = seeding_cost(len(x), k, pool)
    step_cost = len(x) * k
    if budget < start_cost:
        raise ValueError("Budget cannot score the first seed set")

    remaining = budget
    best_sse = np.inf
    starts = 0
    finished_starts = 0
    seeding_evals = 0
    lloyd_evals = 0

    while remaining >= start_cost:
        centers, labels, sse, cost = seed(x, k, pool, rng)
        assert cost == start_cost
        remaining -= cost
        seeding_evals += cost
        starts += 1
        best_sse = min(best_sse, sse)

        while remaining >= step_cost:
            centers, labels, sse, converged, cost = refine(x, centers, labels)
            assert cost == step_cost
            remaining -= cost
            lloyd_evals += cost
            best_sse = min(best_sse, sse)
            if converged:
                finished_starts += 1
                break  # The outer loop checks whether another start fits.

    return {
        "best_sse": best_sse,
        "seed_evals": seeding_evals,
        "refine_evals": lloyd_evals,
        "starts": starts,
        "converged": finished_starts,
        "unused": remaining,
    }
