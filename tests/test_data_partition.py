import numpy as np
import pytest
from sklearn.metrics import roc_auc_score

from consensus_admm import data, metrics, partition


def test_iid_split_is_a_balanced_partition():
    parts = partition.iid(103, 7, seed=1)
    assert partition.is_partition(parts, 103)
    sizes = [len(p) for p in parts]
    assert max(sizes) - min(sizes) <= 1
    assert not partition.is_partition(parts[:-1], 103)


def test_sorted_blocks_are_ordered():
    values = np.random.default_rng(0).normal(size=60)
    parts = partition.sorted_blocks(values, 4)
    assert partition.is_partition(parts, 60)
    for a, b in zip(parts, parts[1:]):
        assert values[a].max() <= values[b].min()


@pytest.mark.parametrize("alpha", [0.1, 1.0, 100.0])
def test_dirichlet_split_is_a_partition(alpha):
    y = np.repeat([-1.0, 1.0], [150, 90])
    parts = partition.dirichlet_labels(y, 6, alpha=alpha, seed=0)
    assert partition.is_partition(parts, 240)
    assert min(len(p) for p in parts) >= 5


def test_small_alpha_means_more_label_skew():
    y = np.repeat([-1.0, 1.0], [300, 300])

    def skew(alpha):
        spreads = []
        for seed in range(10):
            parts = partition.dirichlet_labels(y, 6, alpha=alpha, seed=seed)
            spreads.append(np.std([np.mean(y[p] > 0) for p in parts]))
        return np.mean(spreads)

    assert skew(0.1) > skew(1.0) > skew(100.0)
    assert skew(100.0) < 0.1


def test_quantity_skew():
    parts = partition.quantity_skew(500, 8, alpha=0.3, seed=0, min_size=10)
    sizes = [len(p) for p in parts]
    assert partition.is_partition(parts, 500)
    assert min(sizes) >= 10 and max(sizes) > 3 * min(sizes)
    with pytest.raises(ValueError):
        partition.quantity_skew(10, 8, min_size=5)


def test_kmeans_separates_obvious_clusters():
    rng = np.random.default_rng(0)
    points = np.vstack([rng.normal(c, 0.1, size=(30, 2)) for c in ([0, 0], [5, 5], [0, 5])])
    labels = partition.kmeans(points, 3, seed=0)
    for block in (labels[:30], labels[30:60], labels[60:]):
        assert len(set(block.tolist())) == 1
    assert len(set(labels.tolist())) == 3


def test_geographic_split_groups_nearby_points():
    rng = np.random.default_rng(1)
    coords = np.vstack([rng.normal(c, 0.2, size=(40, 2)) for c in ([0, 0], [4, 0], [0, 4], [4, 4])])
    parts = partition.geographic(coords, 4, seed=0)
    assert partition.is_partition(parts, 160)
    assert sorted(len(p) for p in parts) == [40, 40, 40, 40]


def test_gradient_dissimilarity_grows_with_skew(regression_data):
    from consensus_admm.problems import ridge_problem

    X, y = regression_data
    mixed = ridge_problem(X, y, partition.iid(240, 6, seed=0), l2=0.1)
    skewed = ridge_problem(X, y, partition.sorted_blocks(y, 6), l2=0.1)
    assert partition.gradient_dissimilarity(skewed) > 1.5 * partition.gradient_dissimilarity(mixed)


def test_train_test_indices():
    train, test = data.train_test_indices(100, 0.2, seed=0)
    assert len(train) == 80 and len(test) == 20
    assert set(train) | set(test) == set(range(100)) and not set(train) & set(test)
    again = data.train_test_indices(100, 0.2, seed=0)
    assert np.array_equal(train, again[0])


def test_stratified_split_keeps_class_shares():
    y = np.repeat([-1.0, 1.0], [70, 30])
    train, test = data.train_test_indices(100, 0.3, seed=0, stratify=y)
    assert (y[test] > 0).sum() == 9 and (y[test] < 0).sum() == 21
    assert len(train) == 70


def test_standardise_uses_training_statistics_only():
    rng = np.random.default_rng(0)
    a, b = rng.normal(3, 2, size=(50, 3)), rng.normal(0, 1, size=(20, 3))
    a[:, 2] = 7.0  # a constant column must not divide by zero
    sa, sb = data.standardise(a, b)
    assert np.allclose(sa[:, :2].mean(axis=0), 0) and np.allclose(sa[:, :2].std(axis=0), 1)
    assert np.allclose(sb[:, :2], (b[:, :2] - a[:, :2].mean(axis=0)) / a[:, :2].std(axis=0))
    assert np.all(np.isfinite(sa)) and np.all(np.isfinite(sb))


def test_quadratic_features():
    X = np.array([[1.0, 2.0, 3.0]])
    out, names = data.quadratic_features(X, ["a", "b", "c"])
    assert out.shape == (1, 9) and len(names) == 9
    assert out[0].tolist() == [1, 2, 3, 1, 2, 3, 4, 6, 9]
    assert names[3:] == ["a^2", "a*b", "a*c", "b^2", "b*c", "c^2"]


def test_breast_cancer_dataset():
    ds = data.load_breast_cancer()
    assert ds.X_train.shape == (398, 31) and ds.X_test.shape == (171, 31)
    assert set(np.unique(ds.y_train)) == {-1.0, 1.0}
    assert np.all(ds.X_train[:, -1] == 1.0) and ds.feature_names[-1] == "intercept"
    assert np.mean(ds.y_train > 0) == pytest.approx(212 / 569, abs=0.01)  # malignant is the positive class
    assert np.allclose(ds.X_train[:, :-1].mean(axis=0), 0, atol=1e-10)


def test_california_dataset():
    try:
        ds = data.load_california()
    except Exception as err:  # no network and no cached copy
        pytest.skip(f"California housing is not available: {err}")
    assert ds.X_train.shape == (16512, 8) and ds.X_test.shape == (4128, 8)
    assert abs(ds.y_train.mean()) < 1e-10 and 1.5 < ds.y_offset < 2.5
    assert ds.extra["coords"].shape == (16512, 2)
    assert 32 < ds.extra["coords"][:, 0].min() and ds.extra["coords"][:, 1].max() < -114
    quad = data.load_california(quadratic=True)
    assert quad.dim == 44 and np.allclose(quad.X_train.std(axis=0), 1)


def test_regression_metrics():
    X = np.eye(3)
    y = np.array([1.0, 2.0, 4.0])
    assert metrics.rmse(X, y, y) == 0 and metrics.r2(X, y, y) == 1
    assert metrics.rmse(X, y, np.zeros(3), offset=1.0) == pytest.approx(np.sqrt((0 + 1 + 9) / 3))
    assert metrics.r2(X, y, np.zeros(3), offset=y.mean()) == pytest.approx(0.0)


def test_classification_metrics(classification_data):
    X, y = classification_data
    w = np.array([2.0, -1.0, 0.5, 0.0, 1.0])
    assert metrics.accuracy(X, y, w) == pytest.approx(np.mean(np.sign(X @ w) == y))
    assert metrics.auc(X, y, w) == pytest.approx(roc_auc_score(y, X @ w))
    assert metrics.auc(X, y, -w) == pytest.approx(1 - metrics.auc(X, y, w))
    assert metrics.log_loss(X, y, np.zeros(5)) == pytest.approx(np.log(2))
    assert np.all((metrics.predict_proba(X, w) > 0.5) == (X @ w > 0))


def test_auc_with_ties():
    X = np.array([[0.0], [0.0], [1.0], [1.0]])
    y = np.array([-1.0, 1.0, -1.0, 1.0])
    assert metrics.auc(X, y, np.array([1.0])) == pytest.approx(roc_auc_score(y, X.ravel()))
