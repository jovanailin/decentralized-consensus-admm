"""First-order baselines: decentralized gradient descent (DGD) and EXTRA.

Both use a doubly stochastic mixing matrix M that respects the graph (the
Metropolis weights by default) and cost one communication round per iteration.
"""

from __future__ import annotations

import numpy as np

from . import graphs
from .history import Recorder, Run
from .problems import ConsensusProblem, soft_threshold


def _l1_per_node(problem):
    return np.array([f.l1 for f in problem.locals])[:, None]


def default_step(problem: ConsensusProblem, mixing: np.ndarray | None = None) -> float:
    """A step that is safe for both methods.

    Without a mixing matrix: 1 / L with L the largest local smoothness
    constant. With one: 0.9 (1 + lambda_min(M)) / L, inside the stability
    limit (1 + lambda_min(M)) / L of DGD and EXTRA.
    """
    base = 1.0 / max(f.curvature()[1] for f in problem.locals)
    if mixing is None:
        return base
    return 0.9 * (1.0 + float(np.linalg.eigvalsh(mixing)[0])) * base


def dgd(problem: ConsensusProblem, adj: np.ndarray, n_iter: int = 500, step: float | None = None, *,
        decay: float = 0.0, mixing: np.ndarray | None = None, noise_std: float = 0.0,
        mixing_at=None, seed: int = 0, recorder: Recorder | None = None) -> Run:
    """Decentralized (proximal) gradient descent.

        x_i  <-  prox( sum_j M_ij x_j - a_k * grad f_i(x_i) ),   a_k = step / (1 + decay * k)

    With a constant step the nodes converge fast but only to a neighbourhood of
    the optimum whose radius grows with the step and with the disagreement
    between the local gradients. A decaying step removes the bias and costs the
    linear rate.
    """
    m = graphs.metropolis_weights(adj) if mixing is None else mixing
    step = default_step(problem, m) if step is None else step
    l1 = _l1_per_node(problem)
    rng = np.random.default_rng(seed)
    x = np.zeros((problem.n_nodes, problem.dim))
    rec = Recorder(problem) if recorder is None else recorder
    rec(x)
    for k in range(n_iter):
        mk = m if mixing_at is None else mixing_at(k)
        a = step / (1.0 + decay * k)
        mixed = mk @ x
        if noise_std > 0:
            off = mk - np.diag(np.diag(mk))
            mixed = mixed + np.einsum("ij,ijl->il", off, rng.normal(0.0, noise_std, (len(mk), len(mk), x.shape[1])))
        x = soft_threshold(mixed - a * problem.local_grads(x), a * l1)
        rec(x)
    return rec.finish("DGD", x, 1)


def extra(problem: ConsensusProblem, adj: np.ndarray, n_iter: int = 500, step: float | None = None, *,
          mixing: np.ndarray | None = None, recorder: Recorder | None = None,
          stop_below: float | None = None) -> Run:
    """EXTRA (Shi, Ling, Wu and Yin, 2015): gradient tracking with an exact fixed point.

        x^1     = M x^0 - a grad(x^0)
        x^{k+2} = (I + M) x^{k+1} - (I + M)/2 x^k - a (grad(x^{k+1}) - grad(x^k))

    Converges linearly to the exact optimum with a constant step for smooth,
    strongly convex problems. Not defined here for l1-regularised problems.
    """
    if problem.l1 > 0:
        raise ValueError("EXTRA is implemented for smooth problems only")
    m = graphs.metropolis_weights(adj) if mixing is None else mixing
    step = default_step(problem, m) if step is None else step
    eye = np.eye(len(m))
    m_tilde = 0.5 * (eye + m)
    x_prev = np.zeros((problem.n_nodes, problem.dim))
    rec = Recorder(problem) if recorder is None else recorder
    rec(x_prev)
    g_prev = problem.local_grads(x_prev)
    x = m @ x_prev - step * g_prev
    rec(x)
    for _ in range(n_iter - 1):
        g = problem.local_grads(x)
        x, x_prev, g_prev = (eye + m) @ x - m_tilde @ x_prev - step * (g - g_prev), x, g
        rec(x)
        if stop_below is not None and not rec.error[-1] >= stop_below:
            break  # converged, or diverged to nan
    return rec.finish("EXTRA", x, 1)


def failing_mixing(adj: np.ndarray, prob: float, seed: int = 0):
    """k -> Metropolis matrix of the graph that survives when every edge fails with probability ``prob``."""
    edges = graphs.edge_list(adj)
    rng = np.random.default_rng(seed)

    def at(k: int) -> np.ndarray:
        down = rng.random(len(edges)) < prob
        return graphs.metropolis_weights(graphs.from_edges(len(adj), [e for e, d in zip(edges, down) if not d]))

    return at
