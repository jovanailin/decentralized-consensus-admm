import numpy as np
import pytest

from consensus_admm import graphs, hypergraph


def test_example_with_five_nodes_and_two_hyperedges():
    # E_1 = {1, 2}, E_2 = {2, 3, 4, 5} (0-based below)
    edges = [(0, 1), (1, 2, 3, 4)]
    a, b, node_idx, edge_idx = hypergraph.constraint_matrices(edges, 5)
    assert a.shape == (6, 5) and b.shape == (6, 2)
    assert node_idx.tolist() == [0, 1, 1, 2, 3, 4]
    assert edge_idx.tolist() == [0, 0, 1, 1, 1, 1]
    c = hypergraph.incidence(edges, 5)
    assert c.tolist() == [[1, 0], [1, 1], [0, 1], [0, 1], [0, 1]]
    assert np.array_equal(a.T @ a, np.diag([1, 2, 1, 1, 1]))
    assert np.array_equal(b.T @ b, np.diag([2, 4]))
    assert np.array_equal(a.T @ b, c)


@pytest.mark.parametrize("family", [hypergraph.pairwise_hyperedges, hypergraph.closed_neighbourhood_hyperedges])
def test_weighted_relations(family):
    adj = graphs.lollipop(4, 2)
    edges = family(adj)
    a, b, node_idx, edge_idx = hypergraph.constraint_matrices(edges, 6)
    weights = np.random.default_rng(0).uniform(0.5, 2.0, len(node_idx))
    s2 = np.diag(weights)
    w = hypergraph.weighted_incidence(weights, node_idx, edge_idx, 6, len(edges))
    assert np.allclose(a.T @ s2 @ a, np.diag(hypergraph.node_degrees(w)))
    assert np.allclose(b.T @ s2 @ b, np.diag(hypergraph.hyperedge_sizes(w)))
    assert np.allclose(a.T @ s2 @ b, w)


def test_weights_must_be_positive():
    with pytest.raises(ValueError):
        hypergraph.weighted_incidence([1.0, 0.0], np.array([0, 1]), np.array([0, 0]), 2, 1)


def test_hyperedge_families():
    adj = graphs.star(4)
    assert hypergraph.pairwise_hyperedges(adj) == [(0, 1), (0, 2), (0, 3)]
    assert hypergraph.closed_neighbourhood_hyperedges(adj) == [(0, 1, 2, 3), (0, 1), (0, 2), (0, 3)]
    assert hypergraph.global_hyperedge(4) == [(0, 1, 2, 3)]


def test_hypergraph_connectivity():
    assert hypergraph.is_connected([(0, 1), (1, 2, 3)], 4)
    assert not hypergraph.is_connected([(0, 1), (2, 3)], 4)


@pytest.mark.parametrize("adj", [graphs.ring(6), graphs.lollipop(4, 3), graphs.grid(2, 3)])
def test_pairwise_laplacian_is_half_the_graph_laplacian(adj):
    w = hypergraph.incidence(hypergraph.pairwise_hyperedges(adj), len(adj))
    assert np.allclose(hypergraph.laplacian(w), 0.5 * graphs.laplacian(adj))


def test_global_hyperedge_laplacian_is_the_centring_matrix():
    n = 5
    w = hypergraph.incidence(hypergraph.global_hyperedge(n), n)
    assert np.allclose(hypergraph.laplacian(w), np.eye(n) - np.ones((n, n)) / n)


@pytest.mark.parametrize("seed", range(3))
def test_weighted_laplacian_is_psd_with_consensus_in_its_kernel(seed):
    adj = graphs.erdos_renyi(8, 0.4, seed=seed)
    w = hypergraph.incidence(hypergraph.closed_neighbourhood_hyperedges(adj), 8)
    w = w * np.random.default_rng(seed).uniform(0.2, 3.0, w.shape)
    lap = hypergraph.laplacian(w)
    vals = np.linalg.eigvalsh(lap)
    assert np.allclose(lap, lap.T)
    assert np.allclose(lap @ np.ones(8), 0)
    assert vals[0] > -1e-10
    assert vals[1] > 1e-8  # connected: exactly one zero eigenvalue


def test_aggregate_is_d_minus_laplacian():
    adj = graphs.lollipop(4, 2)
    w = hypergraph.incidence(hypergraph.closed_neighbourhood_hyperedges(adj), 6)
    w = w * np.random.default_rng(1).uniform(0.5, 2.0, w.shape)
    x = np.random.default_rng(2).normal(size=(6, 3))
    expected = (np.diag(hypergraph.node_degrees(w)) - hypergraph.laplacian(w)) @ x
    assert np.allclose(hypergraph.aggregate(w, x), expected)


def test_aggregate_of_a_consensus_point_is_degree_times_point():
    adj = graphs.grid(2, 3)
    w = hypergraph.incidence(hypergraph.closed_neighbourhood_hyperedges(adj), 6)
    x = np.tile([1.0, -2.0], (6, 1))
    assert np.allclose(hypergraph.aggregate(w, x), hypergraph.node_degrees(w)[:, None] * x)


def test_aggregate_skips_empty_hyperedges():
    adj = graphs.ring(4)
    w = hypergraph.incidence(hypergraph.pairwise_hyperedges(adj), 4)
    w[:, 0] = 0.0
    x = np.arange(8.0).reshape(4, 2)
    assert np.all(np.isfinite(hypergraph.aggregate(w, x)))
    assert np.allclose(hypergraph.laplacian(w) @ np.ones(4), 0)


def test_rounds_per_iteration():
    assert hypergraph.rounds_per_iteration("pairwise") == 1
    assert hypergraph.rounds_per_iteration("closed") == 2
    assert hypergraph.rounds_per_iteration("global") == 2
