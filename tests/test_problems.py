import numpy as np
import pytest
from sklearn.linear_model import Lasso, LogisticRegression, Ridge

from consensus_admm import centralized
from consensus_admm.problems import (LeastSquaresLocal, LogisticLocal, QuadraticLocal, averaging_problem,
                                     lasso_problem, logistic_problem, ridge_problem, sigmoid, soft_threshold)


def numerical_grad(f, w, eps=1e-6):
    g = np.zeros_like(w)
    for j in range(len(w)):
        e = np.zeros_like(w)
        e[j] = eps
        g[j] = (f(w + e) - f(w - e)) / (2 * eps)
    return g


def test_soft_threshold():
    v = np.array([-3.0, -0.5, 0.0, 0.2, 2.0])
    assert np.allclose(soft_threshold(v, 1.0), [-2.0, 0.0, 0.0, 0.0, 1.0])
    assert np.array_equal(soft_threshold(v, 0.0), v)


def test_soft_threshold_is_the_prox_of_the_l1_norm():
    rng = np.random.default_rng(0)
    v, t = rng.normal(size=4), 0.3
    best = soft_threshold(v, t)

    def objective(u):
        return 0.5 * np.sum((u - v) ** 2) + t * np.abs(u).sum()

    for _ in range(200):
        assert objective(best) <= objective(best + 0.1 * rng.normal(size=4)) + 1e-12


def test_sigmoid_is_stable():
    out = sigmoid(np.array([-1000.0, 0.0, 1000.0]))
    assert np.allclose(out, [0.0, 0.5, 1.0])
    assert np.all(np.isfinite(out))


def test_least_squares_gradient_and_value(regression_data):
    X, y = regression_data
    f = LeastSquaresLocal(X[:40], y[:40], l2=0.3, scale=1 / 240)
    w = np.random.default_rng(0).normal(size=6)
    assert f.value(w) == pytest.approx(0.5 / 240 * np.sum((X[:40] @ w - y[:40]) ** 2) + 0.15 * w @ w)
    assert np.allclose(f.grad(w), numerical_grad(f.value, w), atol=1e-6)


def test_logistic_gradient_and_hessian(classification_data):
    X, y = classification_data
    f = LogisticLocal(X[:50], y[:50], l2=0.1, scale=1 / 200)
    w = np.random.default_rng(0).normal(size=5)
    assert np.allclose(f.grad(w), numerical_grad(f.value, w), atol=1e-7)
    hess = np.array([numerical_grad(lambda u, j=j: f.grad(u)[j], w) for j in range(5)])
    assert np.allclose(f.hessian(w), hess, atol=1e-6)


def test_logistic_rejects_01_labels():
    with pytest.raises(ValueError):
        LogisticLocal(np.eye(2), np.array([0.0, 1.0]))


def test_ridge_primal_step_solves_its_optimality_condition(ridge):
    f = ridge.locals[0]
    rng = np.random.default_rng(0)
    c, b = 0.7, rng.normal(size=f.dim)
    w = f.solve(c, b)
    assert np.allclose(f.grad(w) + c * w - b, 0, atol=1e-12)


def test_logistic_primal_step_solves_its_optimality_condition(logistic):
    f = logistic.locals[2]
    rng = np.random.default_rng(0)
    for c in (1e-3, 0.1, 5.0):
        b = rng.normal(size=f.dim)
        w = f.solve(c, b, warm=rng.normal(size=f.dim))
        assert np.linalg.norm(f.grad(w) + c * w - b) < 1e-9


def test_lasso_primal_step_satisfies_the_subgradient_condition(lasso):
    f = lasso.locals[1]
    rng = np.random.default_rng(0)
    c, b = 0.2, 0.2 * rng.normal(size=f.dim)
    w = f.solve(c, b)
    r = f.grad(w) + c * w - b  # must equal -l1 * sign(w) on the support and lie in [-l1, l1] off it
    on = w != 0
    assert np.allclose(r[on], -f.l1 * np.sign(w[on]), atol=1e-9)
    assert np.all(np.abs(r[~on]) <= f.l1 + 1e-9)


def test_lasso_primal_step_with_large_penalty_is_zero(regression_data):
    X, y = regression_data
    f = LeastSquaresLocal(X[:30], y[:30], l1=1e3)
    assert np.array_equal(f.solve(1.0, np.zeros(6)), np.zeros(6))


def test_local_objectives_add_up_to_the_pooled_objective(regression_data, uneven_parts):
    X, y = regression_data
    w = np.random.default_rng(0).normal(size=6)
    n = len(y)
    ridge = ridge_problem(X, y, uneven_parts, l2=0.1)
    assert ridge.objective(w) == pytest.approx(0.5 / n * np.sum((X @ w - y) ** 2) + 0.05 * w @ w)
    lasso = lasso_problem(X, y, uneven_parts, l1=0.2)
    assert lasso.objective(w) == pytest.approx(0.5 / n * np.sum((X @ w - y) ** 2) + 0.2 * np.abs(w).sum())
    assert lasso.l1 == pytest.approx(0.2)


def test_logistic_objective_is_the_pooled_one(classification_data):
    X, y = classification_data
    parts = [np.arange(0, 30), np.arange(30, 200)]
    problem = logistic_problem(X, y, parts, l2=0.1)
    w = np.random.default_rng(0).normal(size=5)
    pooled = np.mean(np.log1p(np.exp(-y * (X @ w)))) + 0.05 * w @ w
    assert problem.objective(w) == pytest.approx(pooled)


def test_empty_node_is_rejected(regression_data):
    X, y = regression_data
    with pytest.raises(ValueError):
        ridge_problem(X, y, [np.arange(240), np.array([], dtype=int)])


def test_centralized_ridge_matches_scikit_learn(regression_data, ridge):
    X, y = regression_data
    ref = Ridge(alpha=0.1 * len(y), fit_intercept=False).fit(X, y)
    assert np.allclose(ridge.solution(), ref.coef_, atol=1e-10)


def test_centralized_lasso_matches_scikit_learn(regression_data, lasso):
    X, y = regression_data
    ref = Lasso(alpha=0.15, fit_intercept=False, tol=1e-14, max_iter=100_000).fit(X, y)
    assert np.allclose(lasso.solution(), ref.coef_, atol=1e-7)
    assert np.array_equal(lasso.solution() == 0, ref.coef_ == 0)
    assert np.sum(lasso.solution() == 0) >= 2  # the penalty removes features


def test_centralized_logistic_matches_scikit_learn(classification_data, logistic):
    X, y = classification_data
    ref = LogisticRegression(C=1 / (0.05 * len(y)), fit_intercept=False, tol=1e-12, max_iter=10_000).fit(X, y)
    assert np.allclose(logistic.solution(), ref.coef_.ravel(), atol=1e-6)
    assert np.linalg.norm(logistic.grad(logistic.solution())) < 1e-12


def test_averaging_solution_is_the_weighted_mean():
    rng = np.random.default_rng(0)
    b, q = rng.normal(size=(5, 3)), rng.uniform(1, 3, 5)
    problem = averaging_problem(b, q)
    assert np.allclose(problem.solution(), (q[:, None] * b).sum(axis=0) / q.sum())
    assert problem.curvature() == pytest.approx((q.min(), q.max()))


def test_curvature_bounds_hold(logistic, ridge):
    rng = np.random.default_rng(0)
    for problem in (logistic, ridge):
        f = problem.locals[0]
        alpha, beta = f.curvature()
        hess = f.hessian(rng.normal(size=f.dim)) if hasattr(f, "hessian") else f.P
        vals = np.linalg.eigvalsh(hess)
        assert alpha <= vals[0] + 1e-12 and vals[-1] <= beta + 1e-12


def test_gradient_descent_reaches_the_centralized_solution(ridge, lasso):
    for problem in (ridge, lasso):
        w, errors = centralized.gradient_descent(problem, n_iter=3000, w_star=problem.solution())
        assert errors[-1] < 1e-8
        assert np.all(np.diff(errors) <= 1e-12)


def test_fista_agrees_with_the_normal_equations_without_l1(ridge):
    P = sum(f.P for f in ridge.locals)
    q = sum(f.q for f in ridge.locals)
    assert np.allclose(centralized.fista(P, q, 0.0), np.linalg.solve(P, q), atol=1e-9)


def test_quadratic_local_caches_its_factorisation():
    f = QuadraticLocal(np.diag([1.0, 2.0]), np.array([1.0, 1.0]))
    a = f.solve(0.5, np.zeros(2))
    assert np.allclose(a, [1 / 1.5, 1 / 2.5])
    assert len(f._inverse_cache) == 1
    f.solve(0.5, np.ones(2))
    assert len(f._inverse_cache) == 1
