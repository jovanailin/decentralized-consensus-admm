import numpy as np
import pytest

from consensus_admm import admm, graphs, hypergraph, theory
from consensus_admm.history import empirical_rate


def test_rate_from_kappa():
    assert theory.rate_from_kappa(1.0) == pytest.approx(0.5)
    assert theory.rate_from_kappa(9.0) == pytest.approx(0.75)
    values = [theory.rate_from_kappa(k) for k in (1, 2, 10, 100, 1e4)]
    assert all(a < b for a, b in zip(values, values[1:])) and values[-1] < 1


def test_kappa_d_for_a_single_hyperedge():
    """One hyperedge with all nodes: L = I - 11^T/n has eigenvalues 0 and 1, max degree 1."""
    w = hypergraph.incidence(hypergraph.global_hyperedge(7), 7)
    assert theory.laplacian_extremes(w) == pytest.approx((1.0, 1.0))
    assert theory.kappa_d(2.0, 6.0, w) == pytest.approx(3.0)
    assert theory.prescribed_penalty(2.0, 6.0, w) == pytest.approx(np.sqrt(12.0))


def test_kappa_d_formula(graph):
    w = admm.incidence_for("HADMM", graph)
    vals = np.linalg.eigvalsh(hypergraph.laplacian(w))
    expected = 5.0 / 2.0 * hypergraph.node_degrees(w).max() * vals[-1] / vals[1] ** 2
    assert theory.kappa_d(2.0, 5.0, w) == pytest.approx(expected)


def test_prescribed_penalty_minimises_the_bound(graph):
    w = admm.incidence_for("DADMM", graph)
    best = theory.prescribed_penalty(1.0, 3.0, w)
    at_best = theory.bound_factor(1.0, 3.0, w, best)
    assert at_best == pytest.approx(theory.bound_factor(1.0, 3.0, w))
    for rho in best * np.array([0.25, 0.5, 0.9, 1.1, 2.0, 4.0]):
        assert theory.bound_factor(1.0, 3.0, w, rho) > at_best


def test_better_conditioned_laplacian_gives_a_smaller_bound():
    ring, full = graphs.ring(8), graphs.complete(8)
    slow = theory.bound_factor(1.0, 2.0, admm.incidence_for("DADMM", ring))
    fast = theory.bound_factor(1.0, 2.0, admm.incidence_for("DADMM", full))
    assert fast < slow < 1


def test_iteration_matrix_reproduces_the_algorithm(ridge, graph):
    w = admm.incidence_for("HADMM", graph)
    rho = 0.05
    t = theory.iteration_matrix(ridge, w, rho)
    a = admm.hypergraph_admm(ridge, w, rho, 4)
    b = admm.hypergraph_admm(ridge, w, rho, 5)
    c = admm.hypergraph_admm(ridge, w, rho, 6)
    state = lambda run: np.concatenate([run.x.ravel(), run.dual.ravel()])  # noqa: E731
    # the constant term cancels in differences of consecutive states
    assert np.allclose(state(c) - state(b), t @ (state(b) - state(a)), atol=1e-10)


def test_iteration_matrix_needs_smooth_quadratics(lasso, logistic, graph):
    w = admm.incidence_for("DADMM", graph)
    for problem in (lasso, logistic):
        with pytest.raises(TypeError):
            theory.iteration_matrix(problem, w, 0.1)


@pytest.mark.parametrize("variant", ["CADMM", "DADMM", "HADMM", "WHADMM"])
def test_measured_rate_equals_the_spectral_radius(variant, averaging, graph):
    w = admm.incidence_for(variant, graph)
    rho = 0.3
    run = admm.hypergraph_admm(averaging, w, rho, 2500)
    assert empirical_rate(run.error) == pytest.approx(theory.exact_factor(averaging, w, rho), abs=5e-3)


@pytest.mark.parametrize("variant", ["CADMM", "DADMM", "HADMM", "WHADMM"])
@pytest.mark.parametrize("name", ["averaging", "ridge"])
def test_the_bound_is_never_violated(variant, name, graph, request):
    problem = request.getfixturevalue(name)
    alpha, beta = problem.curvature()
    w = admm.incidence_for(variant, graph)
    for rho in np.logspace(-3, 2, 16):
        assert theory.exact_factor(problem, w, rho) <= theory.bound_factor(alpha, beta, w, rho) + 1e-9


def test_the_bound_is_nearly_tight_for_a_single_hyperedge(averaging, graph):
    alpha, beta = averaging.curvature()
    w = admm.incidence_for("CADMM", graph)
    rho = theory.prescribed_penalty(alpha, beta, w)
    bound = theory.bound_factor(alpha, beta, w)
    exact = theory.exact_factor(averaging, w, rho)
    assert bound - 0.05 < exact <= bound + 1e-9


def test_best_penalty_beats_its_neighbours(averaging, graph):
    w = admm.incidence_for("HADMM", graph)
    rho, factor = theory.best_penalty(averaging, w)
    assert factor < 1
    assert factor <= theory.exact_factor(averaging, w, 2 * rho)
    assert factor <= theory.exact_factor(averaging, w, rho / 2)
