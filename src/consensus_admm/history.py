"""What a distributed run records, and how to read a rate off it."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np


@dataclass
class Run:
    """Result of a distributed solver.

    ``x`` holds the final local models, one row per node. The arrays have one
    entry per iteration (entry 0 is the starting point):

    - ``error``: sqrt(mean_i ||x_i - w*||^2) / ||w*||, distance of the local models to the optimum
    - ``consensus``: sqrt(mean_i ||x_i - x_bar||^2) / ||w*||, disagreement between the nodes
    - ``gap``: (F(x_bar) - F(w*)) / |F(w*)|, optimality gap of the network average
    """

    name: str
    x: np.ndarray
    error: np.ndarray
    consensus: np.ndarray
    gap: np.ndarray
    rounds_per_iteration: int = 1
    dual: np.ndarray | None = None

    @property
    def rounds(self) -> np.ndarray:
        """Communication rounds used up to each recorded iterate."""
        return np.arange(len(self.error)) * self.rounds_per_iteration

    @property
    def mean_model(self) -> np.ndarray:
        return self.x.mean(axis=0)

    def iterations_to(self, tol: float) -> int | None:
        """First iteration after which the error stays below ``tol``."""
        above = np.nonzero(~(self.error < tol))[0]
        first = 0 if len(above) == 0 else int(above[-1]) + 1
        return first if first < len(self.error) else None

    def rounds_to(self, tol: float) -> int | None:
        k = self.iterations_to(tol)
        return None if k is None else k * self.rounds_per_iteration


class Recorder:
    """Computes the three curves of a :class:`Run` while a solver iterates."""

    def __init__(self, problem, w_star: np.ndarray | None = None, with_gap: bool = True):
        self.problem = problem
        self.w_star = problem.solution() if w_star is None else w_star
        self.scale = max(np.linalg.norm(self.w_star), 1e-300)
        self.with_gap = with_gap
        self.f_star = problem.objective(self.w_star) if with_gap else np.nan
        self.error, self.consensus, self.gap = [], [], []

    def __call__(self, x: np.ndarray) -> None:
        mean = x.mean(axis=0)
        self.error.append(np.sqrt(np.mean(np.sum((x - self.w_star) ** 2, axis=1))) / self.scale)
        self.consensus.append(np.sqrt(np.mean(np.sum((x - mean) ** 2, axis=1))) / self.scale)
        if self.with_gap:
            self.gap.append((self.problem.objective(mean) - self.f_star) / max(abs(self.f_star), 1e-300))
        else:
            self.gap.append(np.nan)

    def finish(self, name: str, x: np.ndarray, rounds_per_iteration: int = 1, dual=None) -> Run:
        return Run(name, x.copy(), np.array(self.error), np.array(self.consensus), np.array(self.gap),
                   rounds_per_iteration, dual)


def empirical_rate(errors: np.ndarray, floor: float = 1e-11, ceiling: float = 1e-2) -> float:
    """Linear convergence factor fitted to the tail of an error curve.

    Fits a line to log(error) after the transient (error below ``ceiling``
    times the initial error) and before the round-off plateau (error within a
    factor 100 of its minimum, or below ``floor``), and returns exp(slope),
    the factor by which the error shrinks per iteration.
    """
    errors = np.asarray(errors, dtype=float)
    k = np.arange(len(errors))
    finite = np.isfinite(errors) & (errors > 0)
    if finite.sum() < 2:
        return float("nan")
    level = max(floor, 100.0 * errors[finite].min())
    plateau = np.nonzero(finite & (errors <= level))[0]
    stop = plateau[0] if len(plateau) else len(errors)
    keep = finite & (errors < ceiling * errors[0]) & (k < stop)
    if keep.sum() < 5:  # short or slow run: use its second half
        keep = finite & (k >= len(errors) // 2)
    if keep.sum() < 2:
        return float("nan")
    slope = np.polyfit(k[keep], np.log(errors[keep]), 1)[0]
    return float(np.exp(slope))
