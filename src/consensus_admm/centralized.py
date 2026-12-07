"""Reference solvers that see all the data at once.

They give the target w* the distributed methods are measured against.
"""

from __future__ import annotations

import numpy as np

from .problems import ConsensusProblem, LogisticLocal, QuadraticLocal, soft_threshold


def _pooled_quadratic(problem: ConsensusProblem):
    P = sum(f.P for f in problem.locals)
    q = sum(f.q for f in problem.locals)
    return P, q


def solve_centralized(problem: ConsensusProblem, tol: float = 1e-13) -> np.ndarray:
    """Minimise F = sum_i f_i with the method that fits the problem.

    Quadratic: normal equations. Quadratic + l1: FISTA. Logistic: Newton.
    """
    if all(isinstance(f, QuadraticLocal) for f in problem.locals):
        P, q = _pooled_quadratic(problem)
        if problem.l1 == 0.0:
            return np.linalg.solve(P, q)
        return fista(P, q, problem.l1, tol=tol)
    if all(isinstance(f, LogisticLocal) for f in problem.locals):
        return newton(problem, tol=tol)
    raise TypeError("no centralized solver for this mix of local objectives")


def fista(P, q, l1: float, tol: float = 1e-13, max_iter: int = 200_000) -> np.ndarray:
    """Accelerated proximal gradient for  1/2 w^T P w - q^T w + l1 ||w||_1."""
    step = 1.0 / np.linalg.eigvalsh(P)[-1]
    w = np.zeros(len(q))
    u, t = w.copy(), 1.0
    for _ in range(max_iter):
        w_new = soft_threshold(u - step * (P @ u - q), step * l1)
        if (u - w_new) @ (w_new - w) > 0:  # restart the momentum when it points uphill
            t = 1.0
        t_new = 0.5 * (1.0 + np.sqrt(1.0 + 4.0 * t * t))
        u = w_new + (t - 1.0) / t_new * (w_new - w)
        done = np.linalg.norm(w_new - w) <= tol * max(1.0, np.linalg.norm(w_new))
        w, t = w_new, t_new
        if done:
            break
    return w


def newton(problem: ConsensusProblem, tol: float = 1e-13, max_iter: int = 100) -> np.ndarray:
    """Damped Newton on a smooth, strongly convex F."""
    w = np.zeros(problem.dim)
    for _ in range(max_iter):
        g = problem.grad(w)
        if np.linalg.norm(g) <= tol:
            break
        H = sum(f.hessian(w) for f in problem.locals)
        step = np.linalg.solve(H, g)
        decrease = g @ step
        f0 = problem.objective(w)
        if decrease <= 1e-15 * max(1.0, abs(f0)):
            w = w - step
            break
        t = 1.0
        while problem.objective(w - t * step) > f0 - 1e-4 * t * decrease and t > 1e-12:
            t *= 0.5
        w = w - t * step
    return w


def gradient_descent(problem: ConsensusProblem, n_iter: int = 1000, step: float | None = None,
                     w_star: np.ndarray | None = None):
    """Plain (proximal) gradient descent on the pooled objective.

    The default step is 1 / beta with beta the sum of the local smoothness
    constants. Returns the final point and, if ``w_star`` is given, the
    relative error after every iteration.
    """
    if step is None:
        step = 1.0 / sum(f.curvature()[1] for f in problem.locals)
    w = np.zeros(problem.dim)
    errors = []
    for _ in range(n_iter):
        w = soft_threshold(w - step * problem.grad(w), step * problem.l1)
        if w_star is not None:
            errors.append(np.linalg.norm(w - w_star) / np.linalg.norm(w_star))
    return w, np.array(errors)
