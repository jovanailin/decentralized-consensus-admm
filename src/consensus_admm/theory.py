"""Convergence rates: the bound of Ma, Li and Giannakis and the exact factor for quadratics."""

from __future__ import annotations

import numpy as np

from . import hypergraph
from .precondition import nonzero_eigenvalues
from .problems import ConsensusProblem, QuadraticLocal


def rate_from_kappa(kappa: float) -> float:
    """r(kappa) = sqrt(kappa) / (sqrt(kappa) + 1), increasing in kappa."""
    root = np.sqrt(kappa)
    return float(root / (root + 1.0))


def laplacian_extremes(w: np.ndarray):
    """(smallest nonzero, largest) eigenvalue of the hypergraph Laplacian."""
    vals = nonzero_eigenvalues(hypergraph.laplacian(w))
    return float(vals[0]), float(vals[-1])


def dual_curvature(alpha: float, beta: float, w: np.ndarray):
    """Strong convexity and smoothness (alpha-hat, beta-hat) of the dual function.

    Ma, Li and Giannakis (2019), Theorem 1: for alpha <= f'' <= beta and a
    connected hypergraph,

        beta-hat = ||A-hat||^2 / alpha,     alpha-hat = lambda_min>0(L)^2 / (beta * lambda_max(L)),

    where ||A-hat||^2 = max_i d_i and L is the weighted hypergraph Laplacian.
    """
    lo, hi = laplacian_extremes(w)
    return float(lo**2 / (beta * hi)), float(hypergraph.node_degrees(w).max() / alpha)


def kappa_d(alpha: float, beta: float, w: np.ndarray) -> float:
    """Condition number of the dual function,

        kappa_d = beta-hat / alpha-hat = (beta / alpha) * ||A-hat||^2 * lambda_max(L) / lambda_min>0(L)^2.
    """
    a_hat, b_hat = dual_curvature(alpha, beta, w)
    return b_hat / a_hat


def bound_factor(alpha: float, beta: float, w: np.ndarray, rho: float | None = None) -> float:
    """Guaranteed linear factor of ADMM with penalty ``rho`` (Theorem 2 with theta = 1/2):

        delta = (1 + c) / 2,   c = max( (rho b - 1) / (rho b + 1), (1 - rho a) / (1 + rho a) ),

    with (a, b) = (alpha-hat, beta-hat). ``rho=None`` uses the minimiser
    rho = 1 / sqrt(a b), where delta = sqrt(kappa_d) / (sqrt(kappa_d) + 1).
    """
    a_hat, b_hat = dual_curvature(alpha, beta, w)
    if rho is None:
        return rate_from_kappa(b_hat / a_hat)
    c = max((rho * b_hat - 1.0) / (rho * b_hat + 1.0), (1.0 - rho * a_hat) / (1.0 + rho * a_hat))
    return float(0.5 * (1.0 + c))


def prescribed_penalty(alpha: float, beta: float, w: np.ndarray) -> float:
    """The penalty that minimises the bound: 1 / sqrt(alpha-hat * beta-hat)."""
    a_hat, b_hat = dual_curvature(alpha, beta, w)
    return float(1.0 / np.sqrt(a_hat * b_hat))


def iteration_matrix(problem: ConsensusProblem, w: np.ndarray, rho: float) -> np.ndarray:
    """The matrix T with (x, y)^{k+1} = T (x, y)^k + const, for quadratic f_i without l1.

    For f_i(w) = 1/2 w^T P_i w - q_i^T w the iteration is linear:

        y+ = y + rho (L x)
        x+ = (P + rho D)^{-1} (q - y+ + rho (D - L) x)
    """
    if not all(isinstance(f, QuadraticLocal) and f.l1 == 0 for f in problem.locals):
        raise TypeError("the iteration is linear only for quadratic local objectives")
    n, p = problem.n_nodes, problem.dim
    eye = np.eye(p)
    lap = np.kron(hypergraph.laplacian(w), eye)
    deg = np.kron(np.diag(hypergraph.node_degrees(w)), eye)
    hess = np.zeros((n * p, n * p))
    for i, f in enumerate(problem.locals):
        hess[i * p:(i + 1) * p, i * p:(i + 1) * p] = f.P
    k = np.linalg.inv(hess + rho * deg)
    return np.block([[k @ (rho * (deg - 2 * lap)), -k], [rho * lap, np.eye(n * p)]])


def exact_factor(problem: ConsensusProblem, w: np.ndarray, rho: float) -> float:
    """Asymptotic linear factor of the iteration on a quadratic problem.

    T has the eigenvalue 1 with multiplicity ``dim``; those directions change
    the sum of the dual variables, which the iteration never does. The factor
    is the largest modulus among the remaining eigenvalues.
    """
    vals = np.linalg.eigvals(iteration_matrix(problem, w, rho))
    order = np.argsort(np.abs(vals - 1.0))
    return float(np.abs(vals[order[problem.dim:]]).max())


def best_penalty(problem: ConsensusProblem, w: np.ndarray, grid=None):
    """(rho, factor) minimising the exact factor over a logarithmic grid."""
    grid = np.logspace(-4, 2, 121) if grid is None else grid
    factors = [exact_factor(problem, w, r) for r in grid]
    best = int(np.argmin(factors))
    return float(grid[best]), float(factors[best])
