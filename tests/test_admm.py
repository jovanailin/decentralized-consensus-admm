import numpy as np
import pytest

from consensus_admm import admm, graphs, hypergraph
from consensus_admm.history import Recorder

VARIANTS = ["CADMM", "DADMM", "WDADMM", "HADMM", "WHADMM"]
PROBLEMS = {"ridge": 0.1, "logistic": 0.1, "lasso": 0.1, "averaging": 0.2}


def optimum(problem):
    """Fixed point: every node holds w*, and y_i = -grad f_i(w*) for smooth problems."""
    w = problem.solution()
    x = np.tile(w, (problem.n_nodes, 1))
    y = -problem.local_grads(x)
    return x, y


def test_primal_step_solves_every_local_problem(ridge, graph):
    w = admm.incidence_for("HADMM", graph)
    rng = np.random.default_rng(0)
    x, y = rng.normal(size=(6, 6)), rng.normal(size=(6, 6))
    d, v, rho = hypergraph.node_degrees(w), hypergraph.aggregate(w, x), 0.3
    new = admm.primal_step(ridge, x, y, v, d, rho)
    for i, f in enumerate(ridge.locals):
        assert np.allclose(f.grad(new[i]) + rho * d[i] * new[i] + y[i] - rho * v[i], 0, atol=1e-11)


def test_dual_step_is_ascent_along_the_laplacian(graph):
    w = admm.incidence_for("HADMM", graph)
    rng = np.random.default_rng(0)
    x, y = rng.normal(size=(6, 2)), rng.normal(size=(6, 2))
    new = admm.dual_step(x, y, hypergraph.aggregate(w, x), hypergraph.node_degrees(w), 0.7)
    assert np.allclose(new, y + 0.7 * hypergraph.laplacian(w) @ x)


def test_dual_step_does_nothing_at_consensus(graph):
    w = admm.incidence_for("DADMM", graph)
    x = np.tile([1.0, 2.0, 3.0], (6, 1))
    y = np.random.default_rng(0).normal(size=(6, 3))
    assert np.allclose(admm.dual_step(x, y, hypergraph.aggregate(w, x), hypergraph.node_degrees(w), 2.0), y)


@pytest.mark.parametrize("variant", VARIANTS)
@pytest.mark.parametrize("name", ["ridge", "logistic", "averaging"])
def test_the_optimum_is_a_fixed_point(variant, name, graph, request):
    problem = request.getfixturevalue(name)
    x_star, y_star = optimum(problem)
    assert np.allclose(y_star.sum(axis=0), 0, atol=1e-10)  # the dual variables sum to zero
    run = admm.run_admm(variant, problem, graph, rho=0.1, n_iter=3, x0=x_star, y0=y_star)
    assert np.allclose(run.x, x_star, atol=1e-9)
    assert np.allclose(run.dual, y_star, atol=1e-9)


@pytest.mark.parametrize("variant", VARIANTS)
@pytest.mark.parametrize("name", list(PROBLEMS))
def test_converges_to_the_centralized_solution(variant, name, graph, request):
    problem = request.getfixturevalue(name)
    run = admm.run_admm(variant, problem, graph, rho=PROBLEMS[name], n_iter=600)
    assert run.error[-1] < 1e-7
    assert run.consensus[-1] < 1e-7
    assert abs(run.gap[-1]) < 1e-9
    assert np.allclose(run.mean_model, problem.solution(), atol=1e-6)


@pytest.mark.parametrize("adj", [graphs.path(6), graphs.star(6), graphs.grid(2, 3), graphs.complete(6)])
def test_converges_on_other_topologies(adj, ridge):
    for variant in ("DADMM", "HADMM"):
        assert admm.run_admm(variant, ridge, adj, rho=0.2, n_iter=1500).error[-1] < 1e-7


def test_dual_variables_always_sum_to_zero(ridge, graph):
    w = admm.incidence_for("WHADMM", graph)
    for n_iter in (1, 5, 40):
        run = admm.hypergraph_admm(ridge, w, 0.05, n_iter)
        assert np.allclose(run.dual.sum(axis=0), 0, atol=1e-12)


def test_dual_limit_is_minus_the_local_gradients(ridge, graph):
    run = admm.run_admm("HADMM", ridge, graph, rho=0.1, n_iter=800)
    assert np.allclose(run.dual, optimum(ridge)[1], atol=1e-8)


def test_lasso_nodes_recover_the_support(lasso, graph):
    run = admm.run_admm("HADMM", lasso, graph, rho=0.1, n_iter=600)
    support = lasso.solution() != 0
    assert 0 < support.sum() < lasso.dim
    for x in run.x:
        assert np.array_equal(np.abs(x) > 1e-7, support)


def test_cadmm_is_global_consensus_admm(ridge, graph):
    """With one hyperedge the method is the textbook consensus ADMM with a central average:

        x_i <- argmin f_i(x) + u_i^T x + rho/2 ||x - z||^2,  z <- mean(x),  u_i <- u_i + rho (x_i - z)
    """
    rho, n_iter = 0.05, 25
    run = admm.run_admm("CADMM", ridge, graph, rho, n_iter)
    n, p = ridge.n_nodes, ridge.dim
    x, u, z = np.zeros((n, p)), np.zeros((n, p)), np.zeros(p)
    for _ in range(n_iter):
        x = np.stack([np.linalg.solve(f.P + rho * np.eye(p), f.q - u[i] + rho * z)
                      for i, f in enumerate(ridge.locals)])
        z = x.mean(axis=0)
        u = u + rho * (x - z)
    assert np.allclose(run.x, x, atol=1e-10)


def test_dadmm_is_the_edge_based_decentralized_admm(ridge, graph):
    """Pairwise hyperedges give the recursion of Shi et al. (2014) with c = rho / 2:

        grad f_i(x_i+) + a_i + 2c |N_i| x_i+ = c (|N_i| x_i + sum_j x_j),  a_i+ = a_i + c (|N_i| x_i+ - sum_j x_j+)
    """
    rho, n_iter = 0.05, 25
    c = rho / 2
    run = admm.run_admm("DADMM", ridge, graph, rho, n_iter)
    n, p = ridge.n_nodes, ridge.dim
    deg = graphs.degrees(graph)
    x, a = np.zeros((n, p)), np.zeros((n, p))
    for _ in range(n_iter):
        neigh = graph @ x
        x = np.stack([np.linalg.solve(f.P + 2 * c * deg[i] * np.eye(p), f.q - a[i] + c * (deg[i] * x[i] + neigh[i]))
                      for i, f in enumerate(ridge.locals)])
        a = a + c * (deg[:, None] * x - graph @ x)
    assert np.allclose(run.x, x, atol=1e-10)


def test_hadmm_on_a_complete_graph_equals_cadmm(ridge):
    """All closed neighbourhoods are the whole network: n copies of the global hyperedge."""
    adj = graphs.complete(6)
    hybrid = admm.run_admm("HADMM", ridge, adj, rho=0.05 / 6, n_iter=30)
    central = admm.run_admm("CADMM", ridge, adj, rho=0.05, n_iter=30)
    assert np.allclose(hybrid.x, central.x, atol=1e-10)


def test_scaling_all_weights_is_the_same_as_scaling_rho(ridge, graph):
    w = admm.incidence_for("HADMM", graph)
    a = admm.hypergraph_admm(ridge, 3.0 * w, 0.02, 20)
    b = admm.hypergraph_admm(ridge, w, 0.06, 20)
    assert np.allclose(a.x, b.x, atol=1e-12)


def test_weighted_variants_keep_the_sparsity_pattern(graph):
    for plain, weighted in (("DADMM", "WDADMM"), ("HADMM", "WHADMM")):
        a, b = admm.incidence_for(plain, graph), admm.incidence_for(weighted, graph)
        assert np.array_equal(a > 0, b > 0)


def test_a_dual_start_off_the_zero_sum_subspace_gives_the_wrong_answer(averaging, graph):
    y0 = np.ones((6, 3))
    run = admm.run_admm("DADMM", averaging, graph, rho=1.0, n_iter=300, y0=y0)
    assert run.consensus[-1] < 1e-8   # the nodes agree
    assert run.error[-1] > 1e-2       # on the wrong point


def test_survives_a_permanently_lost_link(ridge, graph):
    w = admm.incidence_for("HADMM", graph)
    cut = w.copy()
    cut[0, 3] = cut[3, 0] = 0.0  # the chord fails: 0 leaves the hyperedge of 3 and 3 that of 0
    run = admm.hypergraph_admm(ridge, w, 0.1, 800, incidence_at=lambda k: w if k < 20 else cut)
    assert run.error[-1] < 1e-7


@pytest.mark.parametrize("variant, kind", [("DADMM", "pairwise"), ("HADMM", "closed")])
def test_converges_under_random_link_failures(variant, kind, ridge, graph):
    w = admm.incidence_for(variant, graph)
    at = admm.failing_links(w, graph, kind, prob=0.3, seed=0)
    run = admm.hypergraph_admm(ridge, w, 0.1, 1500, incidence_at=at)
    assert run.error[-1] < 1e-6


def test_a_node_without_links_keeps_its_model(ridge, graph):
    w = admm.incidence_for("DADMM", graph)
    cut = w.copy()
    cut[:, cut[1] > 0] = 0.0  # every edge of node 1 is down
    assert hypergraph.node_degrees(cut)[1] == 0
    rng = np.random.default_rng(0)
    x, y = rng.normal(size=(6, 6)), rng.normal(size=(6, 6))
    d, v = hypergraph.node_degrees(cut), hypergraph.aggregate(cut, x)
    new_y = admm.dual_step(x, y, v, d, 0.1)
    new_x = admm.primal_step(ridge, x, new_y, v, d, 0.1)
    assert np.array_equal(new_x[1], x[1]) and np.allclose(new_y[1], y[1])
    assert not np.allclose(new_x[0], x[0])


def test_failing_links_only_remove_entries(graph):
    w = admm.incidence_for("HADMM", graph)
    at = admm.failing_links(w, graph, "closed", prob=0.5, seed=1)
    for k in range(5):
        wk = at(k)
        assert np.all((wk == w) | (wk == 0))
        assert np.all(np.diag(wk) == np.diag(w))  # a node never leaves its own hyperedge
        assert np.array_equal(wk > 0, (wk > 0).T)
    assert np.array_equal(admm.failing_links(w, graph, "closed", prob=0.0)(0), w)


def test_noise_free_run_ignores_the_seed_and_noise_changes_it(ridge, graph):
    a = admm.run_admm("DADMM", ridge, graph, 0.02, 30, seed=1)
    b = admm.run_admm("DADMM", ridge, graph, 0.02, 30, seed=2)
    noisy = admm.run_admm("DADMM", ridge, graph, 0.02, 30, noise_std=1e-3, seed=1)
    assert np.array_equal(a.x, b.x)
    assert not np.allclose(a.x, noisy.x)


def test_noise_breaks_the_zero_sum_of_the_duals(ridge, graph):
    run = admm.run_admm("DADMM", ridge, graph, 0.02, 200, noise_std=1e-2, seed=0)
    assert np.abs(run.dual.sum(axis=0)).max() > 1e-4


def test_rounds_accounting(ridge, graph):
    one = admm.run_admm("DADMM", ridge, graph, 0.02, 10)
    two = admm.run_admm("HADMM", ridge, graph, 0.02, 10)
    assert one.rounds[-1] == 10 and two.rounds[-1] == 20
    assert len(one.error) == 11


def test_bad_inputs(ridge, graph):
    with pytest.raises(ValueError):
        admm.run_admm("DADMM", ridge, graph, rho=0.0)
    with pytest.raises(ValueError):
        admm.run_admm("DADMM", ridge, graphs.from_edges(6, [(0, 1), (2, 3), (4, 5)]), rho=0.1)
    with pytest.raises(ValueError):
        admm.hypergraph_admm(ridge, np.ones((4, 1)), 0.1)
    with pytest.raises(KeyError):
        admm.run_admm("XADMM", ridge, graph, rho=0.1)


def test_custom_recorder_is_used(ridge, graph):
    rec = Recorder(ridge, with_gap=False)
    run = admm.run_admm("DADMM", ridge, graph, 0.02, 5, recorder=rec)
    assert len(rec.error) == 6 and np.all(np.isnan(run.gap))
