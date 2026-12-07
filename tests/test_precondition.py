import numpy as np
import pytest

from consensus_admm import graphs, hypergraph, precondition


def test_condition_number_ignores_zero_eigenvalues():
    assert precondition.condition_number(np.diag([0.0, 2.0, 8.0])) == pytest.approx(4.0)
    assert precondition.condition_number(np.eye(3)) == pytest.approx(1.0)


def test_gram_matrix_and_scaling():
    a, b, *_ = hypergraph.constraint_matrices([(0, 1), (1, 2)], 3)
    g = precondition.gram_matrix(a, b)
    assert np.array_equal(np.diag(g), [2, 2, 2, 2])
    assert g[1, 2] == 1  # rows 1 and 2 share node 1
    assert g[0, 1] == 1  # rows 0 and 1 share hyperedge 0
    assert g[0, 3] == 0
    weights = np.array([1.0, 4.0, 1.0, 9.0])
    s = np.diag(np.sqrt(weights))
    assert np.allclose(precondition.scaled(g, weights), s @ g @ s)


@pytest.mark.parametrize("adj", [graphs.lollipop(5, 3), graphs.two_clusters(4, 2), graphs.star(6)])
def test_gram_eigenvalues_interlace_the_laplacian(adj):
    """lambda_i(G) >= lambda_i(L) >= lambda_{i+M}(G), eigenvalues in decreasing order."""
    n = len(adj)
    edges = hypergraph.closed_neighbourhood_hyperedges(adj)
    a, b, *_ = hypergraph.constraint_matrices(edges, n)
    g = np.sort(np.linalg.eigvalsh(precondition.gram_matrix(a, b)))[::-1]
    lap = np.sort(np.linalg.eigvalsh(hypergraph.laplacian(hypergraph.incidence(edges, n))))[::-1]
    m = len(edges)
    for i in range(n - 1):
        assert g[i] >= lap[i] - 1e-10
        assert lap[i] >= g[i + m] - 1e-10
    rank = int(np.sum(g > 1e-9))
    assert rank == m + n - 1


@pytest.mark.parametrize("objective", ["gram", "laplacian"])
@pytest.mark.parametrize("adj", [graphs.lollipop(5, 3), graphs.two_clusters(4, 2)])
def test_optimised_weights_improve_the_objective(objective, adj):
    edges = hypergraph.closed_neighbourhood_hyperedges(adj)
    result = precondition.optimise_weights(edges, len(adj), objective=objective, n_steps=400)
    assert result.condition_after < 0.8 * result.condition_before
    assert np.all(result.weights > 0)
    assert result.weights.sum() == pytest.approx(len(result.weights))
    assert np.array_equal(result.incidence > 0, hypergraph.incidence(edges, len(adj)) > 0)


def test_optimised_weights_lower_the_laplacian_condition_number():
    adj = graphs.two_clusters(4, 4)
    edges = hypergraph.closed_neighbourhood_hyperedges(adj)
    unit = precondition.condition_number(hypergraph.laplacian(hypergraph.incidence(edges, len(adj))))
    for objective in ("gram", "laplacian"):
        w = precondition.optimise_weights(edges, len(adj), objective=objective, n_steps=600).incidence
        assert precondition.condition_number(hypergraph.laplacian(w)) < 0.7 * unit


def test_never_worse_than_unit_weights():
    edges = hypergraph.pairwise_hyperedges(graphs.ring(6))  # already optimal by symmetry
    result = precondition.optimise_weights(edges, 6, n_steps=50)
    assert result.condition_after <= result.condition_before + 1e-12


def test_laplacian_eigenvalue_derivative():
    """d lambda / d w_it = (u_i - z_t)^2, checked by finite differences on a simple eigenvalue."""
    adj = graphs.lollipop(4, 2)
    edges = hypergraph.closed_neighbourhood_hyperedges(adj)
    _, _, node_idx, edge_idx = hypergraph.constraint_matrices(edges, 6)
    rng = np.random.default_rng(0)
    weights = rng.uniform(0.5, 2.0, len(node_idx))

    def top(wts):
        w = hypergraph.weighted_incidence(wts, node_idx, edge_idx, 6, len(edges))
        vals, vecs = np.linalg.eigh(hypergraph.laplacian(w))
        return vals[-1], vecs[:, -1], w

    lam, u, w = top(weights)
    z = (w.T @ u) / hypergraph.hyperedge_sizes(w)
    analytic = (u[node_idx] - z[edge_idx]) ** 2
    eps = 1e-6
    for t in range(len(weights)):
        bumped = weights.copy()
        bumped[t] += eps
        assert (top(bumped)[0] - lam) / eps == pytest.approx(analytic[t], abs=1e-4)


def test_unknown_objective():
    with pytest.raises(ValueError):
        precondition.optimise_weights([(0, 1)], 2, objective="nope")
