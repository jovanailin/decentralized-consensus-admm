"""Consensus ADMM over a hypergraph: CADMM, DADMM, HADMM and their weighted versions.

One function, :func:`hypergraph_admm`, runs the iteration for any weighted
incidence matrix W. With d_i the weighted degree of node i and

    v = C E^{-1} C^T x      (hyperedge averages, summed back at the nodes)

an iteration is

    y_i  <-  y_i + rho * (d_i x_i - v_i)                               (dual ascent)
    x_i  <-  argmin_w  f_i(w) + rho d_i / 2 ||w||^2 + w^T (y_i - rho v_i)   (local solve)

The hyperedge variables z are eliminated, so a node stores only its model x_i
and one dual vector y_i. The dual step is written first: both steps then use
the same aggregate v, so one iteration needs one exchange with the neighbours,
and the links are allowed to change from one iteration to the next.
"""

from __future__ import annotations

import numpy as np

from . import graphs, hypergraph
from .history import Recorder, Run
from .precondition import optimise_weights
from .problems import ConsensusProblem


def primal_step(problem: ConsensusProblem, x, y, v, d, rho: float) -> np.ndarray:
    """All local solves of one iteration. Returns the new x (one row per node).

    A node that is cut off from every hyperedge in this iteration (d_i = 0)
    keeps its model: without the penalty term its subproblem would send it to
    the minimiser of its own tilted loss, far from the others.
    """
    new = np.empty_like(x)
    for i, f in enumerate(problem.locals):
        new[i] = f.solve(c=rho * d[i], b=rho * v[i] - y[i], warm=x[i]) if d[i] > 0 else x[i]
    return new


def dual_step(x, y, v, d, rho: float) -> np.ndarray:
    """y + rho * L x, written with the aggregate v = (D - L) x."""
    return y + rho * (d[:, None] * x - v)


def noisy_aggregate(w: np.ndarray, x: np.ndarray, noise_std: float, rng) -> np.ndarray:
    """The aggregate when every node receives each hyperedge average with additive Gaussian noise."""
    e = hypergraph.hyperedge_sizes(w)
    alive = e > 0
    wa = w[:, alive]
    z = (wa.T @ x) / e[alive, None]
    noise = rng.normal(0.0, noise_std, size=(w.shape[0], wa.shape[1], x.shape[1]))
    return wa @ z + np.einsum("it,itl->il", wa, noise)


def hypergraph_admm(problem: ConsensusProblem, w: np.ndarray, rho: float, n_iter: int = 200, *,
                    name: str = "ADMM", rounds_per_iteration: int = 1, x0=None, y0=None,
                    noise_std: float = 0.0, incidence_at=None, seed: int = 0,
                    recorder: Recorder | None = None, stop_below: float | None = None) -> Run:
    """Run weighted hybrid ADMM with incidence matrix ``w`` and penalty ``rho``.

    Parameters
    ----------
    incidence_at : callable k -> W, optional
        Time-varying links: the incidence matrix used in iteration k.
    noise_std : float
        Standard deviation of the noise added to every received message.
    stop_below : float, optional
        Stop early once the error is below this value.
    x0, y0 : arrays, optional
        Starting point. y0 must have columns that sum to zero (the zero matrix
        does), otherwise the method converges to the wrong point.
    """
    n, dim = problem.n_nodes, problem.dim
    if w.shape[0] != n:
        raise ValueError("incidence matrix and problem disagree on the number of nodes")
    if rho <= 0:
        raise ValueError("rho must be positive")
    x = np.zeros((n, dim)) if x0 is None else np.array(x0, dtype=float)
    y = np.zeros((n, dim)) if y0 is None else np.array(y0, dtype=float)
    rng = np.random.default_rng(seed)
    rec = Recorder(problem) if recorder is None else recorder
    rec(x)
    for k in range(n_iter):
        wk = w if incidence_at is None else incidence_at(k)
        d = hypergraph.node_degrees(wk)
        v = noisy_aggregate(wk, x, noise_std, rng) if noise_std > 0 else hypergraph.aggregate(wk, x)
        y = dual_step(x, y, v, d, rho)
        x = primal_step(problem, x, y, v, d, rho)
        rec(x)
        if stop_below is not None and rec.error[-1] < stop_below:
            break
    return rec.finish(name, x, rounds_per_iteration, dual=y)


# ----------------------------------------------------------------------
# Named variants
# ----------------------------------------------------------------------
VARIANTS = {
    "CADMM": ("global", False),
    "DADMM": ("pairwise", False),
    "WDADMM": ("pairwise", True),
    "HADMM": ("closed", False),
    "WHADMM": ("closed", True),
}


def hyperedges_for(kind: str, adj: np.ndarray):
    if kind == "global":
        return hypergraph.global_hyperedge(len(adj))
    if kind == "pairwise":
        return hypergraph.pairwise_hyperedges(adj)
    if kind == "closed":
        return hypergraph.closed_neighbourhood_hyperedges(adj)
    raise ValueError(f"unknown hyperedge family {kind!r}")


def incidence_for(variant: str, adj: np.ndarray, **weight_options) -> np.ndarray:
    """Weighted incidence matrix of a named variant on the graph ``adj``."""
    kind, weighted = VARIANTS[variant]
    graphs.validate(adj)
    if kind != "global" and not graphs.is_connected(adj):
        raise ValueError("the communication graph must be connected")
    edges = hyperedges_for(kind, adj)
    n = len(adj)
    if not weighted:
        return hypergraph.incidence(edges, n)
    return optimise_weights(edges, n, **weight_options).incidence


def run_admm(variant: str, problem: ConsensusProblem, adj: np.ndarray, rho: float, n_iter: int = 200,
             weight_options: dict | None = None, **kwargs) -> Run:
    """Run CADMM, DADMM, WDADMM, HADMM or WHADMM on the graph ``adj``."""
    w = incidence_for(variant, adj, **(weight_options or {}))
    kind = VARIANTS[variant][0]
    return hypergraph_admm(problem, w, rho, n_iter, name=variant,
                           rounds_per_iteration=hypergraph.rounds_per_iteration(kind), **kwargs)


def failing_links(w: np.ndarray, adj: np.ndarray, kind: str, prob: float, seed: int = 0):
    """Incidence matrices under random link failures.

    Returns a function k -> W_k in which every edge of ``adj`` is down with
    probability ``prob``, independently in every iteration. A failed edge
    {i, j} removes i from the hyperedge of j and j from the hyperedge of i
    (closed neighbourhoods), or the hyperedge {i, j} itself (pairwise).
    """
    edges = graphs.edge_list(adj)
    rng = np.random.default_rng(seed)

    def at(k: int) -> np.ndarray:
        down = rng.random(len(edges)) < prob
        wk = w.copy()
        for t, (i, j) in enumerate(edges):
            if down[t]:
                if kind == "closed":
                    wk[i, j] = wk[j, i] = 0.0
                else:
                    wk[:, t] = 0.0
        return wk

    return at
