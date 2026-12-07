"""Hypergraph view of the consensus constraints.

Hybrid ADMM (Ma and Giannakis) writes consensus as ``x_i = z_t`` for every node
i in hyperedge E_t. The choice of hyperedges fixes the algorithm:

- one hyperedge with all nodes        -> centralized consensus ADMM (CADMM)
- one hyperedge per graph edge        -> decentralized ADMM (DADMM)
- one hyperedge per closed neighbourhood {i} + N_i -> hybrid ADMM (HADMM)

Everything the iteration needs is in the weighted incidence matrix ``W`` of
shape (n_nodes, n_hyperedges): ``W[i, t] = w_it > 0`` when node i belongs to
hyperedge t and 0 otherwise. Unit weights give the unweighted algorithms.
"""

from __future__ import annotations

import numpy as np

from . import graphs


# ----------------------------------------------------------------------
# Hyperedge families
# ----------------------------------------------------------------------
def global_hyperedge(n: int) -> list[tuple[int, ...]]:
    return [tuple(range(n))]


def pairwise_hyperedges(adj: np.ndarray) -> list[tuple[int, ...]]:
    return [tuple(e) for e in graphs.edge_list(adj)]


def closed_neighbourhood_hyperedges(adj: np.ndarray) -> list[tuple[int, ...]]:
    """Hyperedge t is node t together with its neighbours."""
    return [tuple(sorted([i] + graphs.neighbours(adj, i))) for i in range(len(adj))]


def incidence(hyperedges, n: int) -> np.ndarray:
    """Signless incidence matrix C: C[i, t] = 1 iff node i is in hyperedge t."""
    c = np.zeros((n, len(hyperedges)))
    for t, members in enumerate(hyperedges):
        c[list(members), t] = 1.0
    return c


def is_connected(hyperedges, n: int) -> bool:
    """Two nodes are linked when they share a hyperedge."""
    c = incidence(hyperedges, n)
    adj = ((c @ c.T) > 0).astype(int)
    np.fill_diagonal(adj, 0)
    return graphs.is_connected(adj)


# ----------------------------------------------------------------------
# Constraint matrices of  A x = B z
# ----------------------------------------------------------------------
def constraint_matrices(hyperedges, n: int):
    """One row per (hyperedge, member) pair.

    Returns ``A`` (T x n), ``B`` (T x M) and the node and hyperedge index of
    every row. They satisfy  A^T A = D,  B^T B = E,  A^T B = C.
    """
    node_idx, edge_idx = [], []
    for t, members in enumerate(hyperedges):
        for i in sorted(members):
            node_idx.append(i)
            edge_idx.append(t)
    node_idx, edge_idx = np.array(node_idx), np.array(edge_idx)
    rows = np.arange(len(node_idx))
    a = np.zeros((len(rows), n))
    b = np.zeros((len(rows), len(hyperedges)))
    a[rows, node_idx] = 1.0
    b[rows, edge_idx] = 1.0
    return a, b, node_idx, edge_idx


def weighted_incidence(weights, node_idx, edge_idx, n: int, m: int) -> np.ndarray:
    """Pack one weight per constraint row into the n x M matrix W."""
    weights = np.asarray(weights, dtype=float)
    if np.any(weights <= 0):
        raise ValueError("weights must be positive")
    w = np.zeros((n, m))
    w[node_idx, edge_idx] = weights
    return w


def node_degrees(w: np.ndarray) -> np.ndarray:
    """d_i: total weight of the hyperedges node i belongs to (diagonal of D-hat)."""
    return w.sum(axis=1)


def hyperedge_sizes(w: np.ndarray) -> np.ndarray:
    """e_t: total weight of the members of hyperedge t (diagonal of E-hat)."""
    return w.sum(axis=0)


def aggregate(w: np.ndarray, x: np.ndarray) -> np.ndarray:
    """v = C E^{-1} C^T x, the only place where nodes communicate.

    Every hyperedge averages its members, ``z_t = sum_i w_it x_i / e_t``, and
    every node adds up the averages of its hyperedges, ``v_i = sum_t w_it z_t``.
    Hyperedges that currently have no members are skipped.
    """
    e = hyperedge_sizes(w)
    alive = e > 0
    z = (w[:, alive].T @ x) / e[alive, None]
    return w[:, alive] @ z


def laplacian(w: np.ndarray) -> np.ndarray:
    """Hypergraph Laplacian  L = D - C E^{-1} C^T.

    Symmetric, positive semidefinite, and L 1 = 0. For pairwise hyperedges with
    unit weights it is half the graph Laplacian.
    """
    e = hyperedge_sizes(w)
    alive = e > 0
    wa = w[:, alive]
    return np.diag(node_degrees(w)) - (wa / e[alive]) @ wa.T


def rounds_per_iteration(kind: str) -> int:
    """Broadcast rounds one ADMM iteration costs.

    In one round every node sends one vector to its neighbours. With pairwise
    hyperedges a node only needs its neighbours' iterates (1 round). With
    closed neighbourhoods a node first collects its neighbours' iterates to
    form its own hyperedge average and then sends that average back (2 rounds).
    The global hyperedge is the same two steps through the fusion centre.
    """
    return {"pairwise": 1, "closed": 2, "global": 2}[kind]
