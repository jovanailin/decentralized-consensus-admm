"""Splitting the training rows across the nodes.

Every function returns a list with one index array per node. The IID split is
the easy case. The others make the nodes heterogeneous in the ways real data
holders differ: in what they see (label or feature skew), in where they are
(geography) and in how much they have (quantity skew).
"""

from __future__ import annotations

import numpy as np


def iid(n: int, n_nodes: int, seed: int = 0) -> list[np.ndarray]:
    """Shuffle and cut into equal parts."""
    order = np.random.default_rng(seed).permutation(n)
    return [np.sort(p) for p in np.array_split(order, n_nodes)]


def sorted_blocks(values: np.ndarray, n_nodes: int) -> list[np.ndarray]:
    """Sort by ``values`` and cut into equal contiguous blocks.

    Node 0 gets the smallest values, the last node the largest: the most
    extreme feature or label skew with equal sizes.
    """
    order = np.argsort(values, kind="stable")
    return [np.sort(p) for p in np.array_split(order, n_nodes)]


def dirichlet_labels(y: np.ndarray, n_nodes: int, alpha: float = 0.5, seed: int = 0,
                     min_size: int = 5, max_tries: int = 1000) -> list[np.ndarray]:
    """Label skew: every class is shared out with proportions drawn from Dirichlet(alpha).

    Small alpha gives nodes dominated by one class, large alpha approaches the
    IID split. Redrawn until every node has at least ``min_size`` rows.
    """
    rng = np.random.default_rng(seed)
    for _ in range(max_tries):
        parts = [[] for _ in range(n_nodes)]
        for label in np.unique(y):
            idx = rng.permutation(np.nonzero(y == label)[0])
            cuts = (np.cumsum(rng.dirichlet(alpha * np.ones(n_nodes)))[:-1] * len(idx)).astype(int)
            for node, chunk in enumerate(np.split(idx, cuts)):
                parts[node].extend(chunk.tolist())
        if min(len(p) for p in parts) >= min_size:
            return [np.sort(np.array(p, dtype=int)) for p in parts]
    raise RuntimeError("could not give every node enough rows; raise alpha or lower min_size")


def quantity_skew(n: int, n_nodes: int, alpha: float = 0.5, seed: int = 0, min_size: int = 5) -> list[np.ndarray]:
    """IID content, sizes drawn from Dirichlet(alpha)."""
    rng = np.random.default_rng(seed)
    free = n - min_size * n_nodes
    if free < 0:
        raise ValueError("not enough rows")
    sizes = min_size + np.floor(rng.dirichlet(alpha * np.ones(n_nodes)) * free).astype(int)
    sizes[np.argmax(sizes)] += n - sizes.sum()
    order = rng.permutation(n)
    return [np.sort(p) for p in np.split(order, np.cumsum(sizes)[:-1])]


def kmeans(points: np.ndarray, k: int, seed: int = 0, n_iter: int = 100) -> np.ndarray:
    """Lloyd's algorithm with k-means++ seeding. Returns the cluster label of every point."""
    rng = np.random.default_rng(seed)
    centres = [points[rng.integers(len(points))]]
    for _ in range(k - 1):
        d2 = np.min([np.sum((points - c) ** 2, axis=1) for c in centres], axis=0)
        centres.append(points[rng.choice(len(points), p=d2 / d2.sum())])
    centres = np.array(centres)
    labels = np.zeros(len(points), dtype=int)
    for it in range(n_iter):
        dist = ((points[:, None, :] - centres[None, :, :]) ** 2).sum(axis=2)
        new = dist.argmin(axis=1)
        if it > 0 and np.array_equal(new, labels):
            break
        labels = new
        for c in range(k):
            if np.any(labels == c):
                centres[c] = points[labels == c].mean(axis=0)
    return labels


def geographic(coords: np.ndarray, n_nodes: int, seed: int = 0) -> list[np.ndarray]:
    """One node per region: k-means on the coordinates. Sizes and content both differ."""
    labels = kmeans(np.asarray(coords, dtype=float), n_nodes, seed)
    parts = [np.nonzero(labels == c)[0] for c in range(n_nodes)]
    if min(len(p) for p in parts) == 0:
        raise RuntimeError("k-means produced an empty region; change the seed")
    return parts


def is_partition(parts, n: int) -> bool:
    """Every row index 0..n-1 appears in exactly one part."""
    merged = np.concatenate(parts)
    return len(merged) == n and np.array_equal(np.sort(merged), np.arange(n))


def gradient_dissimilarity(problem) -> float:
    """How much the nodes disagree at the optimum:

        sqrt( mean_i || N grad f_i(w*) ||^2 ),

    the root mean square of the local gradients (rescaled to the size of the
    full gradient) at the point where their sum is zero. Zero when every node
    alone would also choose w*. Defined for smooth problems.
    """
    w = problem.solution()
    n = problem.n_nodes
    return float(np.sqrt(np.mean([np.sum((n * f.grad(w)) ** 2) for f in problem.locals])))
