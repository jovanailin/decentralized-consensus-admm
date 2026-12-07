"""Choosing the weights of WHADMM: diagonal preconditioning of the consensus constraints.

The constraint ``A x = B z`` is replaced by ``S A x = S B z`` with a positive
diagonal S, ``S^2 = diag(w_1, ..., w_T)``. The solution set does not change,
the convergence rate does. Two objectives are implemented:

``"gram"``
    Minimise the condition number (over the nonzero eigenvalues) of
    ``S G S`` with ``G = A A^T + B B^T``. Its eigenvalues interlace those of
    the hypergraph Laplacian, so this bounds the Laplacian condition number
    from above (Ma and Giannakis, 2020, Approach II).

``"laplacian"``
    Minimise the condition number of the weighted hypergraph Laplacian
    ``L(w) = D - C E^{-1} C^T`` itself.

Both are minimised by subgradient descent on ``theta = log w``, which keeps
the weights positive. The best point seen is returned.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from . import hypergraph

_ZERO = 1e-9


def nonzero_eigenvalues(matrix: np.ndarray) -> np.ndarray:
    vals = np.linalg.eigvalsh(matrix)
    return vals[vals > _ZERO * vals[-1]]


def condition_number(matrix: np.ndarray) -> float:
    """lambda_max / lambda_min>0 of a symmetric positive semidefinite matrix."""
    vals = nonzero_eigenvalues(matrix)
    return float(vals[-1] / vals[0])


def gram_matrix(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """G = A A^T + B B^T. Entry (s, t) counts what constraints s and t share: node, hyperedge."""
    return a @ a.T + b @ b.T


def scaled(matrix: np.ndarray, weights: np.ndarray) -> np.ndarray:
    """S K S with S = diag(sqrt(weights))."""
    s = np.sqrt(weights)
    return (s[:, None] * matrix) * s[None, :]


@dataclass
class Preconditioner:
    weights: np.ndarray          # one per constraint row
    incidence: np.ndarray        # the n x M matrix W built from them
    condition_before: float      # objective at unit weights
    condition_after: float       # objective at the returned weights
    objective: str


def _extreme_pairs(matrix):
    vals, vecs = np.linalg.eigh(matrix)
    keep = vals > _ZERO * vals[-1]
    vals, vecs = vals[keep], vecs[:, keep]
    return vals[0], vecs[:, 0], vals[-1], vecs[:, -1]


def optimise_weights(hyperedges, n: int, objective: str = "gram", n_steps: int = 2000,
                     step: float = 0.5) -> Preconditioner:
    """Weights for the given hyperedges that minimise the chosen condition number.

    The weights are rescaled so that the mean node degree equals the one with
    unit weights. A common factor only rescales rho, so this keeps the penalty
    parameters of the weighted and the unweighted method comparable.
    """
    a, b, node_idx, edge_idx = hypergraph.constraint_matrices(hyperedges, n)
    m = len(hyperedges)
    n_rows = len(node_idx)

    def incidence_of(wts):
        return hypergraph.weighted_incidence(wts, node_idx, edge_idx, n, m)

    if objective == "gram":
        g = gram_matrix(a, b)

        def evaluate(wts):
            lo, u_lo, hi, u_hi = _extreme_pairs(scaled(g, wts))
            # d lambda / d theta_t = lambda * u_t^2 for the scaled matrix S G S
            return hi / lo, u_hi**2 - u_lo**2
    elif objective == "laplacian":

        def evaluate(wts):
            w = incidence_of(wts)
            lo, u_lo, hi, u_hi = _extreme_pairs(hypergraph.laplacian(w))
            e = hypergraph.hyperedge_sizes(w)
            # d lambda / d w_it = (u_i - z_t)^2 with z = E^{-1} C^T u the hyperedge averages of u
            z_lo, z_hi = (w.T @ u_lo) / e, (w.T @ u_hi) / e
            d_hi = (u_hi[node_idx] - z_hi[edge_idx]) ** 2
            d_lo = (u_lo[node_idx] - z_lo[edge_idx]) ** 2
            return hi / lo, wts * (d_hi / hi - d_lo / lo)
    else:
        raise ValueError(f"unknown objective {objective!r}")

    theta = np.zeros(n_rows)
    before, _ = evaluate(np.ones(n_rows))
    best, best_theta = before, theta.copy()
    for k in range(n_steps):
        value, grad = evaluate(np.exp(theta))
        if value < best:
            best, best_theta = value, theta.copy()
        norm = np.linalg.norm(grad)
        if norm < 1e-14:
            break
        theta = theta - step / np.sqrt(k + 1.0) * grad / norm
        theta -= theta.mean()
    value, _ = evaluate(np.exp(theta))
    if value < best:
        best, best_theta = value, theta.copy()

    weights = np.exp(best_theta)
    weights *= n_rows / weights.sum()
    return Preconditioner(weights, incidence_of(weights), float(before), float(best), objective)
