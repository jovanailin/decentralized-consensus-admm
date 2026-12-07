import numpy as np
import pytest

from consensus_admm import graphs


@pytest.mark.parametrize("adj, n_edges", [
    (graphs.path(7), 6),
    (graphs.ring(7), 7),
    (graphs.star(7), 6),
    (graphs.complete(7), 21),
    (graphs.grid(3, 4), 17),
    (graphs.lollipop(5, 3), 13),
    (graphs.two_clusters(4, 2), 15),
    (graphs.two_clusters(4, 0), 13),
])
def test_generators_have_the_right_edges_and_are_valid(adj, n_edges):
    graphs.validate(adj)
    assert len(graphs.edge_list(adj)) == n_edges
    assert graphs.is_connected(adj)


def test_degrees():
    assert graphs.degrees(graphs.star(5)).tolist() == [4, 1, 1, 1, 1]
    assert graphs.degrees(graphs.ring(5)).tolist() == [2] * 5
    assert sorted(graphs.degrees(graphs.grid(3, 3)).tolist()) == [2, 2, 2, 2, 3, 3, 3, 3, 4]


def test_from_edges_rejects_bad_input():
    with pytest.raises(ValueError):
        graphs.from_edges(3, [(0, 0)])
    with pytest.raises(ValueError):
        graphs.from_edges(3, [(0, 3)])
    with pytest.raises(ValueError):
        graphs.ring(2)


def test_validate_rejects_asymmetric_and_loops():
    bad = graphs.ring(4)
    bad[0, 1] = 0
    with pytest.raises(ValueError):
        graphs.validate(bad)
    loop = graphs.ring(4)
    loop[0, 0] = 1
    with pytest.raises(ValueError):
        graphs.validate(loop)


def test_connectivity_check_and_components():
    two = graphs.from_edges(5, [(0, 1), (1, 2), (3, 4)])
    assert not graphs.is_connected(two)
    assert graphs.components(two).tolist() == [0, 0, 0, 1, 1]
    assert graphs.algebraic_connectivity(two) == pytest.approx(0.0, abs=1e-12)
    assert graphs.algebraic_connectivity(graphs.path(5)) > 0


def test_diameter():
    assert graphs.diameter(graphs.path(6)) == 5
    assert graphs.diameter(graphs.ring(6)) == 3
    assert graphs.diameter(graphs.star(6)) == 2
    assert graphs.diameter(graphs.complete(6)) == 1
    with pytest.raises(ValueError):
        graphs.diameter(graphs.from_edges(3, [(0, 1)]))


def test_laplacian_is_psd_with_zero_row_sums():
    lap = graphs.laplacian(graphs.grid(3, 3))
    assert np.allclose(lap.sum(axis=1), 0)
    assert np.linalg.eigvalsh(lap.astype(float))[0] > -1e-12


def test_algebraic_connectivity_known_values():
    n = 8
    assert graphs.algebraic_connectivity(graphs.complete(n)) == pytest.approx(n)
    assert graphs.algebraic_connectivity(graphs.star(n)) == pytest.approx(1.0)
    assert graphs.algebraic_connectivity(graphs.ring(n)) == pytest.approx(2 - 2 * np.cos(2 * np.pi / n))


@pytest.mark.parametrize("weights", [graphs.metropolis_weights, graphs.max_degree_weights])
@pytest.mark.parametrize("adj", [graphs.star(6), graphs.lollipop(4, 3), graphs.grid(2, 4)])
def test_mixing_matrices_are_symmetric_doubly_stochastic_and_sparse(weights, adj):
    w = weights(adj)
    assert np.allclose(w, w.T)
    assert graphs.is_doubly_stochastic(w)
    off = ~np.eye(len(adj), dtype=bool)
    assert np.all((w[off] > 0) == (adj[off] == 1))


def test_metropolis_entries():
    w = graphs.metropolis_weights(graphs.star(4))
    assert w[0, 1] == pytest.approx(0.25)
    assert w[1, 1] == pytest.approx(0.75)
    assert w[0, 0] == pytest.approx(0.25)


def test_spectral_gap_orders_topologies():
    n = 10
    gap = {name: graphs.spectral_gap(graphs.metropolis_weights(adj)) for name, adj in
           [("path", graphs.path(n)), ("ring", graphs.ring(n)), ("complete", graphs.complete(n))]}
    assert gap["path"] < gap["ring"] < gap["complete"]
    assert 0 < gap["path"] and gap["complete"] <= 1


def test_averaging_contracts_disagreement_by_one_minus_gap():
    w = graphs.metropolis_weights(graphs.ring(9))
    x = np.random.default_rng(0).normal(size=9)
    y = w @ x
    assert np.linalg.norm(y - y.mean()) <= (1 - graphs.spectral_gap(w)) * np.linalg.norm(x - x.mean()) + 1e-12
    assert y.mean() == pytest.approx(x.mean())


def test_random_graphs_are_reproducible_and_connected():
    a, b = graphs.erdos_renyi(12, 0.3, seed=5), graphs.erdos_renyi(12, 0.3, seed=5)
    assert np.array_equal(a, b)
    assert graphs.is_connected(a)
    geo, pos = graphs.random_geometric(15, 0.4, seed=2, return_positions=True)
    graphs.validate(geo)
    assert graphs.is_connected(geo) and pos.shape == (15, 2)
    i, j = graphs.edge_list(geo)[0]
    assert np.linalg.norm(pos[i] - pos[j]) < 0.4


def test_erdos_renyi_extremes():
    assert np.array_equal(graphs.erdos_renyi(6, 1.0), graphs.complete(6))
    with pytest.raises(RuntimeError):
        graphs.erdos_renyi(6, 0.0, max_tries=3)


def test_nearest_neighbours_joins_far_groups():
    points = np.array([[0, 0], [0, 1], [1, 0], [10, 10], [10, 11], [11, 10]], dtype=float)
    adj = graphs.nearest_neighbours(points, k=2)
    graphs.validate(adj)
    assert graphs.is_connected(adj)
    assert adj[:3, 3:].sum() == 1  # exactly one bridge was added


def test_drop_edge():
    adj = graphs.ring(5)
    cut = graphs.drop_edge(adj, 0, 1)
    assert cut[0, 1] == 0 and cut[1, 0] == 0 and adj[0, 1] == 1
    assert len(graphs.edge_list(cut)) == 4
    with pytest.raises(ValueError):
        graphs.drop_edge(adj, 0, 2)
