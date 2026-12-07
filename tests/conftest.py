import numpy as np
import pytest

from consensus_admm import graphs, partition
from consensus_admm.problems import averaging_problem, lasso_problem, logistic_problem, ridge_problem


@pytest.fixture(scope="session")
def regression_data():
    rng = np.random.default_rng(0)
    X = rng.normal(size=(240, 6)) * np.array([1.0, 2.0, 0.5, 1.0, 3.0, 1.0])
    w_true = np.array([1.5, 0.0, -2.0, 0.0, 0.7, 0.0])
    y = X @ w_true + 0.3 * rng.normal(size=240)
    return X, y


@pytest.fixture(scope="session")
def classification_data():
    rng = np.random.default_rng(1)
    X = rng.normal(size=(200, 5))
    w_true = np.array([2.0, -1.0, 0.5, 0.0, 1.0])
    y = np.where(X @ w_true + 0.5 * rng.normal(size=200) > 0, 1.0, -1.0)
    return X, y


@pytest.fixture(scope="session")
def uneven_parts():
    """Six nodes with very different sample counts."""
    return partition.quantity_skew(240, 6, alpha=0.5, seed=3, min_size=8)


@pytest.fixture(scope="session")
def graph():
    """Six nodes: a ring with one chord, so the degrees are not all equal."""
    adj = graphs.ring(6)
    adj[0, 3] = adj[3, 0] = 1
    return adj


@pytest.fixture(scope="session")
def ridge(regression_data, uneven_parts):
    X, y = regression_data
    return ridge_problem(X, y, uneven_parts, l2=0.1)


@pytest.fixture(scope="session")
def lasso(regression_data, uneven_parts):
    X, y = regression_data
    return lasso_problem(X, y, uneven_parts, l1=0.15)


@pytest.fixture(scope="session")
def logistic(classification_data):
    X, y = classification_data
    return logistic_problem(X, y, partition.sorted_blocks(X[:, 0], 6), l2=0.05)


@pytest.fixture(scope="session")
def averaging():
    rng = np.random.default_rng(2)
    return averaging_problem(rng.normal(size=(6, 3)), rng.uniform(1.0, 3.0, 6))
