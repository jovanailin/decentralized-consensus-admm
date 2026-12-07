"""Communication graphs.

A graph on n nodes is stored as a symmetric n x n adjacency matrix of 0s and 1s
with a zero diagonal. Node i can exchange messages with node j when
``adj[i, j] == 1``.
"""

from __future__ import annotations

from itertools import combinations

import numpy as np


# ----------------------------------------------------------------------
# Generators
# ----------------------------------------------------------------------
def from_edges(n: int, edges) -> np.ndarray:
    """Adjacency matrix of the undirected graph with the given edge list."""
    adj = np.zeros((n, n), dtype=int)
    for i, j in edges:
        if i == j:
            raise ValueError("self-loops are not allowed")
        if not (0 <= i < n and 0 <= j < n):
            raise ValueError(f"edge ({i}, {j}) is outside 0..{n - 1}")
        adj[i, j] = adj[j, i] = 1
    return adj


def path(n: int) -> np.ndarray:
    return from_edges(n, [(i, i + 1) for i in range(n - 1)])


def ring(n: int) -> np.ndarray:
    if n < 3:
        raise ValueError("a ring needs at least 3 nodes")
    return from_edges(n, [(i, (i + 1) % n) for i in range(n)])


def star(n: int) -> np.ndarray:
    """Node 0 is the centre, every other node is a leaf."""
    return from_edges(n, [(0, i) for i in range(1, n)])


def complete(n: int) -> np.ndarray:
    return from_edges(n, combinations(range(n), 2))


def grid(rows: int, cols: int) -> np.ndarray:
    """rows x cols lattice, node (r, c) has index r * cols + c."""
    edges = []
    for r in range(rows):
        for c in range(cols):
            i = r * cols + c
            if c + 1 < cols:
                edges.append((i, i + 1))
            if r + 1 < rows:
                edges.append((i, i + cols))
    return from_edges(rows * cols, edges)


def lollipop(clique: int, tail: int) -> np.ndarray:
    """A complete graph on ``clique`` nodes with a path of ``tail`` nodes attached."""
    edges = list(combinations(range(clique), 2))
    edges += [(clique - 1 + k, clique + k) for k in range(tail)]
    return from_edges(clique + tail, edges)


def two_clusters(clique: int, bridge: int) -> np.ndarray:
    """Two complete graphs of ``clique`` nodes joined by a path of ``bridge`` nodes."""
    n = 2 * clique + bridge
    edges = list(combinations(range(clique), 2))
    edges += [(clique - 1 + k, clique + k) for k in range(bridge + 1)]
    start = clique + bridge
    edges += [(start + a, start + b) for a, b in combinations(range(clique), 2)]
    return from_edges(n, edges)


def erdos_renyi(n: int, p: float, seed: int = 0, connected: bool = True, max_tries: int = 1000) -> np.ndarray:
    """G(n, p): every pair is an edge with probability p.

    With ``connected=True`` the graph is redrawn until it is connected.
    """
    rng = np.random.default_rng(seed)
    for _ in range(max_tries):
        upper = np.triu(rng.random((n, n)) < p, k=1)
        adj = (upper | upper.T).astype(int)
        if not connected or is_connected(adj):
            return adj
    raise RuntimeError(f"no connected G({n}, {p}) found in {max_tries} draws")


def random_geometric(n: int, radius: float, seed: int = 0, connected: bool = True,
                     max_tries: int = 1000, return_positions: bool = False):
    """n points uniform in the unit square, joined when closer than ``radius``.

    The usual model of a wireless sensor network.
    """
    rng = np.random.default_rng(seed)
    for _ in range(max_tries):
        pos = rng.random((n, 2))
        dist = np.linalg.norm(pos[:, None, :] - pos[None, :, :], axis=2)
        adj = ((dist < radius) & ~np.eye(n, dtype=bool)).astype(int)
        if not connected or is_connected(adj):
            return (adj, pos) if return_positions else adj
    raise RuntimeError(f"no connected geometric graph (n={n}, r={radius}) in {max_tries} draws")


def nearest_neighbours(points: np.ndarray, k: int = 2) -> np.ndarray:
    """Join every point to its k nearest points (in either direction).

    If the result is disconnected, the two closest points of different
    components are joined until it is connected. Used to link data holders
    that are geographically close.
    """
    points = np.asarray(points, dtype=float)
    n = len(points)
    dist = np.linalg.norm(points[:, None, :] - points[None, :, :], axis=2)
    np.fill_diagonal(dist, np.inf)
    adj = np.zeros((n, n), dtype=int)
    for i in range(n):
        for j in np.argsort(dist[i])[:k]:
            adj[i, j] = adj[j, i] = 1
    while not is_connected(adj):
        comp = components(adj)
        other = comp[:, None] != comp[None, :]
        i, j = np.unravel_index(np.argmin(np.where(other, dist, np.inf)), dist.shape)
        adj[i, j] = adj[j, i] = 1
    return adj


# ----------------------------------------------------------------------
# Basic properties
# ----------------------------------------------------------------------
def validate(adj: np.ndarray) -> np.ndarray:
    adj = np.asarray(adj)
    if adj.ndim != 2 or adj.shape[0] != adj.shape[1]:
        raise ValueError("adjacency matrix must be square")
    if not np.array_equal(adj, adj.T):
        raise ValueError("adjacency matrix must be symmetric")
    if np.any(np.diag(adj) != 0):
        raise ValueError("adjacency matrix must have a zero diagonal")
    return adj


def edge_list(adj: np.ndarray) -> list[tuple[int, int]]:
    """Edges as (i, j) with i < j, in lexicographic order."""
    i, j = np.nonzero(np.triu(adj, k=1))
    return list(zip(i.tolist(), j.tolist()))


def degrees(adj: np.ndarray) -> np.ndarray:
    return np.asarray(adj).sum(axis=1)


def neighbours(adj: np.ndarray, i: int) -> list[int]:
    return np.nonzero(adj[i])[0].tolist()


def is_connected(adj: np.ndarray) -> bool:
    """Breadth-first search from node 0."""
    n = len(adj)
    if n == 0:
        return False
    seen = np.zeros(n, dtype=bool)
    seen[0] = True
    frontier = [0]
    while frontier:
        nxt = []
        for i in frontier:
            for j in np.nonzero(adj[i])[0]:
                if not seen[j]:
                    seen[j] = True
                    nxt.append(int(j))
        frontier = nxt
    return bool(seen.all())


def components(adj: np.ndarray) -> np.ndarray:
    """Component label of every node (labels 0, 1, ... in order of the smallest member)."""
    n = len(adj)
    label = np.full(n, -1)
    current = 0
    for start in range(n):
        if label[start] >= 0:
            continue
        label[start] = current
        frontier = [start]
        while frontier:
            nxt = []
            for i in frontier:
                for j in np.nonzero(adj[i])[0]:
                    if label[j] < 0:
                        label[j] = current
                        nxt.append(int(j))
            frontier = nxt
        current += 1
    return label


def diameter(adj: np.ndarray) -> int:
    """Longest shortest path, in hops. Raises on a disconnected graph."""
    n = len(adj)
    longest = 0
    for s in range(n):
        dist = np.full(n, -1)
        dist[s] = 0
        frontier = [s]
        while frontier:
            nxt = []
            for i in frontier:
                for j in np.nonzero(adj[i])[0]:
                    if dist[j] < 0:
                        dist[j] = dist[i] + 1
                        nxt.append(int(j))
            frontier = nxt
        if np.any(dist < 0):
            raise ValueError("graph is not connected")
        longest = max(longest, int(dist.max()))
    return longest


def drop_edge(adj: np.ndarray, i: int, j: int) -> np.ndarray:
    """A copy of the graph without the edge {i, j}."""
    if adj[i, j] == 0:
        raise ValueError(f"({i}, {j}) is not an edge")
    out = adj.copy()
    out[i, j] = out[j, i] = 0
    return out


# ----------------------------------------------------------------------
# Spectral quantities and mixing matrices
# ----------------------------------------------------------------------
def laplacian(adj: np.ndarray) -> np.ndarray:
    """Graph Laplacian L = D - A."""
    return np.diag(degrees(adj)) - adj


def algebraic_connectivity(adj: np.ndarray) -> float:
    """Second smallest Laplacian eigenvalue. Positive iff the graph is connected."""
    return float(np.linalg.eigvalsh(laplacian(adj).astype(float))[1])


def metropolis_weights(adj: np.ndarray) -> np.ndarray:
    """Metropolis-Hastings mixing matrix.

    w_ij = 1 / (1 + max(d_i, d_j)) on edges, w_ii = 1 - sum_j w_ij.
    Symmetric and doubly stochastic, and every node can compute its row from
    its own degree and the degrees of its neighbours.
    """
    d = degrees(adj)
    n = len(adj)
    w = np.zeros((n, n))
    for i, j in edge_list(adj):
        w[i, j] = w[j, i] = 1.0 / (1.0 + max(d[i], d[j]))
    w[np.diag_indices(n)] = 1.0 - w.sum(axis=1)
    return w


def max_degree_weights(adj: np.ndarray) -> np.ndarray:
    """W = I - L / (d_max + 1)."""
    return np.eye(len(adj)) - laplacian(adj) / (degrees(adj).max() + 1.0)


def spectral_gap(mixing: np.ndarray) -> float:
    """1 - (second largest eigenvalue modulus) of a symmetric mixing matrix.

    Averaging with the matrix contracts disagreement by the factor 1 - gap per
    round, so a larger gap means faster information spreading.
    """
    vals = np.sort(np.abs(np.linalg.eigvalsh(mixing)))
    return float(1.0 - vals[-2])


def is_doubly_stochastic(mixing: np.ndarray, tol: float = 1e-10) -> bool:
    return bool(
        np.all(mixing >= -tol)
        and np.allclose(mixing.sum(axis=0), 1.0, atol=tol)
        and np.allclose(mixing.sum(axis=1), 1.0, atol=tol)
    )
