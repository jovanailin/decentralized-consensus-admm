"""Local objectives and the consensus problem built from them.

Node i holds a private function f_i and the network solves

    minimise  F(w) = sum_i f_i(w).

Every local objective is ``smooth part + l1 * ||w||_1`` and offers three things:

- ``value(w)`` and ``grad(w)`` (gradient of the smooth part),
- ``solve(c, b, warm)``: the ADMM primal step

      argmin_w  f_i(w) + (c / 2) ||w||^2 - b^T w ,

- ``curvature()``: bounds (alpha_i, beta_i) on the Hessian of the smooth part.

The losses are scaled by the total sample count n and the regulariser by the
number of nodes N, so that F is exactly the objective a single machine would
minimise on the pooled data, whatever the sizes of the local datasets.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np


def soft_threshold(v: np.ndarray, t: float) -> np.ndarray:
    """Proximal operator of t * ||.||_1: shrink every entry towards 0 by t."""
    return np.sign(v) * np.maximum(np.abs(v) - t, 0.0)


def sigmoid(t: np.ndarray) -> np.ndarray:
    out = np.empty_like(t, dtype=float)
    pos = t >= 0
    out[pos] = 1.0 / (1.0 + np.exp(-t[pos]))
    et = np.exp(t[~pos])
    out[~pos] = et / (1.0 + et)
    return out


# ----------------------------------------------------------------------
# Local objectives
# ----------------------------------------------------------------------
class QuadraticLocal:
    """f(w) = 1/2 w^T P w - q^T w + l1 ||w||_1 with P symmetric positive semidefinite.

    With l1 = 0 the primal step is a linear solve. With l1 > 0 it is a small
    lasso problem, solved by accelerated proximal gradient (FISTA) with
    soft-thresholding.
    """

    def __init__(self, P: np.ndarray, q: np.ndarray, l1: float = 0.0, const: float = 0.0):
        self.P = np.atleast_2d(np.asarray(P, dtype=float))
        self.q = np.asarray(q, dtype=float)
        self.l1 = float(l1)
        self.const = float(const)
        self.dim = len(self.q)
        self._eig = np.linalg.eigvalsh(self.P)
        self._inverse_cache: dict[float, np.ndarray] = {}

    def value(self, w):
        return 0.5 * w @ self.P @ w - self.q @ w + self.const + self.l1 * np.abs(w).sum()

    def grad(self, w):
        return self.P @ w - self.q

    def curvature(self):
        return max(float(self._eig[0]), 0.0), float(self._eig[-1])

    def solve(self, c: float, b: np.ndarray, warm: np.ndarray | None = None,
              tol: float = 1e-13, max_iter: int = 5000):
        if self.l1 == 0.0:
            key = round(float(c), 14)
            if key not in self._inverse_cache:
                if len(self._inverse_cache) > 64:
                    self._inverse_cache.clear()
                self._inverse_cache[key] = np.linalg.inv(self.P + c * np.eye(self.dim))
            return self._inverse_cache[key] @ (self.q + b)
        return self._solve_l1(c, b, warm, tol, max_iter)

    def _solve_l1(self, c, b, warm, tol, max_iter):
        # minimise 1/2 w^T (P + cI) w - (q + b)^T w + l1 ||w||_1
        rhs = self.q + b
        if warm is not None:
            exact = self._solve_on_support(c, rhs, np.sign(warm))
            if exact is not None:
                return exact
        lo, hi = self._eig[0] + c, self._eig[-1] + c
        step = 1.0 / hi
        momentum = (np.sqrt(hi) - np.sqrt(lo)) / (np.sqrt(hi) + np.sqrt(lo))
        w = np.zeros(self.dim) if warm is None else np.array(warm, dtype=float)
        u = w.copy()
        for k in range(max_iter):
            g = self.P @ u + c * u - rhs
            w_new = soft_threshold(u - step * g, step * self.l1)
            u = w_new + momentum * (w_new - w)
            done = np.linalg.norm(w_new - w) <= tol * max(1.0, np.linalg.norm(w_new))
            w = w_new
            if done:
                break
            if k % 25 == 24:  # once the signs are right, one linear solve finishes the job
                exact = self._solve_on_support(c, rhs, np.sign(w))
                if exact is not None:
                    return exact
        return w

    def _solve_on_support(self, c, rhs, signs):
        """The exact minimiser, if its sign pattern is ``signs``; otherwise None.

        With the signs fixed the problem is a linear system on the support.
        The candidate is accepted only if it satisfies the optimality
        conditions: the signs are confirmed and the gradient of the smooth
        part is at most l1 in absolute value off the support.
        """
        on = signs != 0
        w = np.zeros(self.dim)
        if on.any():
            sub = self.P[np.ix_(on, on)] + c * np.eye(int(on.sum()))
            w[on] = np.linalg.solve(sub, rhs[on] - self.l1 * signs[on])
            if np.any(np.sign(w[on]) != signs[on]):
                return None
        grad_off = (self.P @ w - rhs)[~on]
        if np.any(np.abs(grad_off) > self.l1 * (1 + 1e-12)):
            return None
        return w


class LeastSquaresLocal(QuadraticLocal):
    """f(w) = scale/2 ||X w - y||^2 + l2/2 ||w||^2 + l1 ||w||_1.

    ``scale = 1/n`` with n the total sample count gives the mean squared loss.
    l1 = 0 is ridge regression (least squares when l2 = 0 too), l1 > 0 the lasso
    or the elastic net.
    """

    def __init__(self, X, y, l2: float = 0.0, l1: float = 0.0, scale: float | None = None):
        X, y = np.asarray(X, dtype=float), np.asarray(y, dtype=float)
        scale = 1.0 / len(y) if scale is None else scale
        self.X, self.y, self.scale, self.l2 = X, y, scale, float(l2)
        super().__init__(
            P=scale * X.T @ X + l2 * np.eye(X.shape[1]),
            q=scale * X.T @ y,
            l1=l1,
            const=0.5 * scale * y @ y,
        )


class LogisticLocal:
    """f(w) = scale * sum_j log(1 + exp(-y_j x_j^T w)) + l2/2 ||w||^2, labels in {-1, +1}.

    The primal step has no closed form. It is solved by Newton's method with
    backtracking, warm-started at the previous iterate, which takes a few
    steps of a ``dim x dim`` linear solve.
    """

    l1 = 0.0

    def __init__(self, X, y, l2: float = 0.0, scale: float | None = None):
        X, y = np.asarray(X, dtype=float), np.asarray(y, dtype=float)
        if not set(np.unique(y)) <= {-1.0, 1.0}:
            raise ValueError("labels must be -1 or +1")
        self.X, self.y = X, y
        self.scale = 1.0 / len(y) if scale is None else scale
        self.l2 = float(l2)
        self.dim = X.shape[1]

    def value(self, w):
        margins = self.y * (self.X @ w)
        return self.scale * np.logaddexp(0.0, -margins).sum() + 0.5 * self.l2 * w @ w

    def grad(self, w):
        margins = self.y * (self.X @ w)
        return -self.scale * self.X.T @ (self.y * sigmoid(-margins)) + self.l2 * w

    def hessian(self, w):
        p = sigmoid(self.X @ w)
        return self.scale * (self.X * (p * (1 - p))[:, None]).T @ self.X + self.l2 * np.eye(self.dim)

    def curvature(self):
        # sigma'(t) <= 1/4, and the loss can be arbitrarily flat far from the origin
        top = np.linalg.eigvalsh(self.X.T @ self.X)[-1] if len(self.y) else 0.0
        return self.l2, 0.25 * self.scale * float(top) + self.l2

    def solve(self, c: float, b: np.ndarray, warm: np.ndarray | None = None,
              tol: float = 1e-11, max_iter: int = 50):
        w = np.zeros(self.dim) if warm is None else np.array(warm, dtype=float)

        def phi(u):
            return self.value(u) + 0.5 * c * u @ u - b @ u

        eye = np.eye(self.dim)
        for _ in range(max_iter):
            g = self.grad(w) + c * w - b
            if np.linalg.norm(g) <= tol:
                break
            step = np.linalg.solve(self.hessian(w) + c * eye, g)
            decrease = g @ step  # squared Newton decrement
            f0 = phi(w)
            if decrease <= 1e-15 * max(1.0, abs(f0)):
                w = w - step  # below the resolution of phi: take the full step and stop
                break
            t = 1.0
            while phi(w - t * step) > f0 - 1e-4 * t * decrease and t > 1e-8:
                t *= 0.5
            w = w - t * step
        return w


# ----------------------------------------------------------------------
# The consensus problem
# ----------------------------------------------------------------------
@dataclass
class ConsensusProblem:
    """A list of local objectives, one per node."""

    locals: list
    name: str = ""
    _solution: np.ndarray | None = field(default=None, repr=False)

    @property
    def n_nodes(self) -> int:
        return len(self.locals)

    @property
    def dim(self) -> int:
        return self.locals[0].dim

    @property
    def l1(self) -> float:
        return float(sum(f.l1 for f in self.locals))

    def objective(self, w) -> float:
        return float(sum(f.value(w) for f in self.locals))

    def grad(self, w) -> np.ndarray:
        """Gradient of the smooth part of F."""
        return sum(f.grad(w) for f in self.locals)

    def local_grads(self, x: np.ndarray) -> np.ndarray:
        """Row i is the gradient of f_i at row i of x."""
        return np.stack([f.grad(xi) for f, xi in zip(self.locals, x)])

    def curvature(self):
        """(alpha, beta): the smallest lower and the largest upper Hessian bound over the nodes."""
        bounds = [f.curvature() for f in self.locals]
        return min(b[0] for b in bounds), max(b[1] for b in bounds)

    def solution(self) -> np.ndarray:
        """The minimiser of F, computed once on the pooled problem and cached."""
        if self._solution is None:
            from .centralized import solve_centralized

            self._solution = solve_centralized(self)
        return self._solution


def _counts(parts):
    n = sum(len(p) for p in parts)
    if min(len(p) for p in parts) == 0:
        raise ValueError("every node needs at least one sample")
    return n, len(parts)


def ridge_problem(X, y, parts, l2: float = 1e-2) -> ConsensusProblem:
    """Distributed ridge:  F(w) = 1/(2n) ||X w - y||^2 + l2/2 ||w||^2."""
    n, n_nodes = _counts(parts)
    return ConsensusProblem(
        [LeastSquaresLocal(X[p], y[p], l2=l2 / n_nodes, scale=1.0 / n) for p in parts], name="ridge"
    )


def lasso_problem(X, y, parts, l1: float = 1e-2, l2: float = 0.0) -> ConsensusProblem:
    """Distributed lasso:  F(w) = 1/(2n) ||X w - y||^2 + l1 ||w||_1 (+ l2/2 ||w||^2)."""
    n, n_nodes = _counts(parts)
    return ConsensusProblem(
        [LeastSquaresLocal(X[p], y[p], l2=l2 / n_nodes, l1=l1 / n_nodes, scale=1.0 / n) for p in parts],
        name="lasso",
    )


def logistic_problem(X, y, parts, l2: float = 1e-2) -> ConsensusProblem:
    """Distributed logistic regression, labels in {-1, +1}:

    F(w) = 1/n sum_j log(1 + exp(-y_j x_j^T w)) + l2/2 ||w||^2.
    """
    n, n_nodes = _counts(parts)
    return ConsensusProblem(
        [LogisticLocal(X[p], y[p], l2=l2 / n_nodes, scale=1.0 / n) for p in parts], name="logistic"
    )


def averaging_problem(b: np.ndarray, q: np.ndarray) -> ConsensusProblem:
    """Weighted network averaging:  f_i(w) = q_i/2 ||w - b_i||^2.

    The minimiser is the weighted mean  sum_i q_i b_i / sum_i q_i.
    """
    b = np.atleast_2d(np.asarray(b, dtype=float))
    dim = b.shape[1]
    return ConsensusProblem(
        [QuadraticLocal(qi * np.eye(dim), qi * bi, const=0.5 * qi * bi @ bi) for qi, bi in zip(q, b)],
        name="averaging",
    )
