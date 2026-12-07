import numpy as np
import pytest

from consensus_admm import gradient, graphs, partition
from consensus_admm.problems import ridge_problem


def test_dgd_with_a_constant_step_stalls_near_the_optimum(ridge, graph):
    run = gradient.dgd(ridge, graph, n_iter=3000)
    assert 1e-6 < run.error[-1] < 0.5
    assert run.error[-1] == pytest.approx(run.error[-500], rel=1e-6)  # it has stopped moving


def test_dgd_bias_shrinks_with_the_step(ridge, graph):
    base = gradient.default_step(ridge, graphs.metropolis_weights(graph))
    big = gradient.dgd(ridge, graph, n_iter=6000, step=base).error[-1]
    small = gradient.dgd(ridge, graph, n_iter=6000, step=base / 8).error[-1]
    assert small < big / 4


def test_dgd_is_exact_when_all_nodes_hold_the_same_data(regression_data, graph):
    X, y = regression_data
    same = [np.arange(40) for _ in range(6)]
    problem = ridge_problem(X[:40], y[:40], same, l2=0.1)
    assert partition.gradient_dissimilarity(problem) < 1e-12
    assert gradient.dgd(problem, graph, n_iter=3000).error[-1] < 1e-9


def test_dgd_with_a_decaying_step_keeps_improving(ridge, graph):
    constant = gradient.dgd(ridge, graph, n_iter=20000)
    decaying = gradient.dgd(ridge, graph, n_iter=20000, decay=0.01)
    assert decaying.error[-1] < constant.error[-1] / 2
    assert decaying.error[-1] < decaying.error[-5000]  # still improving, the constant step is not


def test_dgd_keeps_the_average_on_the_gradient_path(ridge, graph):
    """The mixing matrix is doubly stochastic, so the mean moves only by the mean gradient."""
    step = gradient.default_step(ridge)
    one = gradient.dgd(ridge, graph, n_iter=1, step=step)
    expected = -step * ridge.local_grads(np.zeros((6, 6))).mean(axis=0)
    assert np.allclose(one.x.mean(axis=0), expected)


def test_proximal_dgd_handles_the_lasso(lasso, graph):
    run = gradient.dgd(lasso, graph, n_iter=3000)
    assert run.error[-1] < 0.3
    assert run.error[-1] < run.error[0]


def test_extra_converges_to_the_exact_solution(ridge, logistic, graph):
    for problem in (ridge, logistic):
        run = gradient.extra(problem, graph, n_iter=6000)
        assert run.error[-1] < 1e-8
        assert run.consensus[-1] < 1e-8


def test_extra_first_step_is_a_dgd_step(ridge, graph):
    a = gradient.extra(ridge, graph, n_iter=1)
    b = gradient.dgd(ridge, graph, n_iter=1)
    assert np.allclose(a.x, b.x)


def test_extra_rejects_l1(lasso, graph):
    with pytest.raises(ValueError):
        gradient.extra(lasso, graph)


def test_one_round_per_iteration(ridge, graph):
    assert gradient.dgd(ridge, graph, n_iter=7).rounds[-1] == 7
    assert gradient.extra(ridge, graph, n_iter=7).rounds[-1] == 7


def test_failing_mixing_stays_doubly_stochastic(graph):
    at = gradient.failing_mixing(graph, prob=0.5, seed=0)
    for k in range(5):
        assert graphs.is_doubly_stochastic(at(k))


def test_dgd_noise_is_reproducible(ridge, graph):
    a = gradient.dgd(ridge, graph, n_iter=20, noise_std=1e-2, seed=4)
    b = gradient.dgd(ridge, graph, n_iter=20, noise_std=1e-2, seed=4)
    c = gradient.dgd(ridge, graph, n_iter=20, noise_std=1e-2, seed=5)
    assert np.array_equal(a.x, b.x) and not np.allclose(a.x, c.x)
