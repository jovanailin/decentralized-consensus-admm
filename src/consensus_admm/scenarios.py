"""The three learning scenarios used in the experiments, and parameter tuning.

- ``housing``: ten regional agencies in California fit one ridge regression of
  house values. Each agency holds the block groups of its own region and talks
  to the three nearest agencies.
- ``hospitals``: eight hospitals in two groups of four, one link between the
  groups, fit one logistic regression for breast cancer diagnosis. The case
  mix differs from hospital to hospital (Dirichlet label skew).
- ``lasso``: the housing agencies again, with 44 quadratic features and an
  l1 penalty that selects among them.
"""

from __future__ import annotations

import warnings
from dataclasses import dataclass

import numpy as np

from . import admm, data, gradient, graphs, hypergraph, metrics, partition
from .history import Recorder, Run
from .problems import ConsensusProblem, lasso_problem, logistic_problem, ridge_problem


@dataclass
class Scenario:
    name: str
    dataset: data.Dataset
    parts: list
    adj: np.ndarray
    problem: ConsensusProblem
    positions: np.ndarray      # where to draw the nodes
    task: str                  # "regression" or "classification"
    tol: float = 1e-6          # error level used for "rounds to converge"

    @property
    def n_nodes(self) -> int:
        return len(self.parts)

    def score(self, w: np.ndarray) -> dict:
        """Test metrics of one model."""
        ds = self.dataset
        if self.task == "regression":
            return {"rmse": metrics.rmse(ds.X_test, ds.y_test, w, ds.y_offset),
                    "r2": metrics.r2(ds.X_test, ds.y_test, w, ds.y_offset)}
        return {"accuracy": metrics.accuracy(ds.X_test, ds.y_test, w),
                "auc": metrics.auc(ds.X_test, ds.y_test, w),
                "log_loss": metrics.log_loss(ds.X_test, ds.y_test, w)}

    @property
    def main_metric(self) -> str:
        return "rmse" if self.task == "regression" else "accuracy"

    def local_only_models(self) -> np.ndarray:
        """What every node would fit alone, on its own rows, with the same penalties."""
        ds = self.dataset
        kind = self.problem.name
        models = []
        for p in self.parts:
            alone = _single_node_problem(kind, ds.X_train[p], ds.y_train[p], self.problem)
            models.append(alone.solution())
        return np.array(models)


def _single_node_problem(kind, X, y, reference: ConsensusProblem) -> ConsensusProblem:
    whole = [np.arange(len(y))]
    n_nodes = reference.n_nodes
    l2 = reference.locals[0].l2 * n_nodes
    if kind == "ridge":
        return ridge_problem(X, y, whole, l2=l2)
    if kind == "lasso":
        return lasso_problem(X, y, whole, l1=reference.l1, l2=l2)
    if kind == "logistic":
        return logistic_problem(X, y, whole, l2=l2)
    raise ValueError(kind)


# ----------------------------------------------------------------------
# Scenario builders
# ----------------------------------------------------------------------
def _regions(ds: data.Dataset, n_nodes: int, seed: int):
    coords = ds.extra["coords"]
    parts = partition.geographic(coords, n_nodes, seed)
    centres = np.array([coords[p].mean(axis=0) for p in parts])
    return parts, centres


def housing(n_nodes: int = 10, split: str = "geographic", seed: int = 0, l2: float = 1e-2,
            neighbours: int = 3) -> Scenario:
    """Distributed ridge on California housing.

    The graph always links the ``neighbours`` nearest regional centres. ``split``
    decides who holds which rows: "geographic" (each agency its own region),
    "iid" (rows dealt at random) or "sorted" (rows sorted by house value and cut
    into blocks, the most extreme skew).
    """
    ds = data.load_california(seed)
    regions, centres = _regions(ds, n_nodes, seed)
    adj = graphs.nearest_neighbours(centres, neighbours)
    if split == "geographic":
        parts = regions
    elif split == "iid":
        parts = partition.iid(ds.n_train, n_nodes, seed)
    elif split == "sorted":
        parts = partition.sorted_blocks(ds.y_train, n_nodes)
    else:
        raise ValueError(f"unknown split {split!r}")
    problem = ridge_problem(ds.X_train, ds.y_train, parts, l2=l2)
    return Scenario(f"housing/{split}", ds, parts, adj, problem, centres[:, ::-1], "regression")


def hospitals(n_nodes: int = 8, alpha: float | None = 0.3, seed: int = 0, l2: float = 1e-2) -> Scenario:
    """Distributed logistic regression on the breast cancer data.

    ``alpha`` is the Dirichlet concentration of the label skew; ``None`` deals
    the rows at random (IID).
    """
    if n_nodes % 2:
        raise ValueError("the hospital network needs an even number of nodes")
    ds = data.load_breast_cancer(seed)
    if alpha is None:
        parts = partition.iid(ds.n_train, n_nodes, seed)
        label = "iid"
    else:
        parts = partition.dirichlet_labels(ds.y_train, n_nodes, alpha, seed)
        label = f"dirichlet({alpha})"
    half = n_nodes // 2
    adj = graphs.two_clusters(half, 0)
    # two circles; the bridge nodes (half - 1 and half) face each other
    turn = 2 * np.pi * np.arange(half) / half
    left = np.column_stack([np.cos(turn - turn[half - 1]), np.sin(turn - turn[half - 1])])
    right = np.column_stack([np.cos(turn + np.pi), np.sin(turn + np.pi)])
    positions = np.vstack([0.55 * left + [-1.0, 0.0], 0.55 * right + [1.0, 0.0]])
    problem = logistic_problem(ds.X_train, ds.y_train, parts, l2=l2)
    return Scenario(f"hospitals/{label}", ds, parts, adj, problem, positions, "classification")


def lasso(n_nodes: int = 10, seed: int = 0, l1: float = 1e-2, neighbours: int = 3) -> Scenario:
    """Distributed lasso on California housing with quadratic features (44 columns)."""
    ds = data.load_california(seed, quadratic=True)
    parts, centres = _regions(ds, n_nodes, seed)
    adj = graphs.nearest_neighbours(centres, neighbours)
    problem = lasso_problem(ds.X_train, ds.y_train, parts, l1=l1)
    return Scenario("lasso/geographic", ds, parts, adj, problem, centres[:, ::-1], "regression", tol=1e-4)


# ----------------------------------------------------------------------
# Tuning: every method gets its best parameter on a grid
# ----------------------------------------------------------------------
def _score(run: Run, tol: float):
    k = run.iterations_to(tol)
    last = run.error[-1]
    return (k if k is not None else np.inf, last if np.isfinite(last) else np.inf)


def tune_admm(variant: str, problem: ConsensusProblem, adj: np.ndarray, n_iter: int, tol: float = 1e-6,
              grid=None, refine: bool = True, weight_options: dict | None = None, w: np.ndarray | None = None,
              full_run: bool = True):
    """Best rho for a variant: fewest iterations to ``tol``, ties broken by the final error.

    The candidates stop as soon as they are well below ``tol``. With
    ``full_run`` the winner is run again for all ``n_iter`` iterations.
    Returns (rho, run, incidence matrix).
    """
    grid = np.logspace(-3, 1, 13) if grid is None else np.asarray(grid, dtype=float)
    if w is None:
        w = admm.incidence_for(variant, adj, **(weight_options or {}))
    rounds = hypergraph.rounds_per_iteration(admm.VARIANTS[variant][0])
    tried: dict[float, Run] = {}

    def attempt(rho, stop=tol / 10, with_gap=False):
        return admm.hypergraph_admm(problem, w, rho, n_iter, name=variant, rounds_per_iteration=rounds,
                                    recorder=Recorder(problem, with_gap=with_gap), stop_below=stop)

    for rho in grid:
        tried[float(rho)] = attempt(float(rho))
    if refine and len(grid) > 1:
        ratio = (grid[1] / grid[0]) ** (1 / 3)
        centre = min(tried, key=lambda r: _score(tried[r], tol))
        for rho in (centre / ratio**2, centre / ratio, centre * ratio, centre * ratio**2):
            tried[float(rho)] = attempt(float(rho))
    best = min(tried, key=lambda r: _score(tried[r], tol))
    run = attempt(best, stop=None, with_gap=True) if full_run else tried[best]
    return best, run, w


def tune_gradient(method: str, problem: ConsensusProblem, adj: np.ndarray, n_iter: int, tol: float = 1e-6,
                  multipliers=(0.125, 0.25, 0.5, 0.75, 1.0, 1.25, 1.5, 1.75)):
    """Best constant step for DGD or EXTRA, as a multiple of 1 / (largest local smoothness).

    EXTRA is scored like ADMM. DGD never reaches a small tolerance with a
    constant step, so it is scored by its error at the end of the horizon.
    """
    base = gradient.default_step(problem)
    tried = {}

    def attempt(step, with_gap=False, stop=None):
        rec = Recorder(problem, with_gap=with_gap)
        if method == "DGD":
            return gradient.dgd(problem, adj, n_iter, step=step, recorder=rec)
        return gradient.extra(problem, adj, n_iter, step=step, recorder=rec, stop_below=stop)

    with warnings.catch_warnings(), np.errstate(all="ignore"):
        warnings.simplefilter("ignore")
        for mult in multipliers:
            tried[mult * base] = attempt(mult * base, stop=tol / 10)
        if method == "DGD":
            best = min(tried, key=lambda s: _score(tried[s], 0.0)[1])
        else:
            best = min(tried, key=lambda s: _score(tried[s], tol))
        return best, attempt(best, with_gap=True)
