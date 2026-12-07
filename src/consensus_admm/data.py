"""The two public datasets, prepared for linear models.

- California housing (20,640 census block groups, 8 features, target: median
  house value in units of $100,000). Downloaded by scikit-learn on first use.
- Breast cancer Wisconsin (diagnostic): 569 tumours, 30 features, malignant or
  benign. Ships with scikit-learn.

Features are standardised with the training mean and standard deviation.
"""

from __future__ import annotations

import os
from dataclasses import dataclass, field

import numpy as np


@dataclass
class Dataset:
    name: str
    X_train: np.ndarray
    y_train: np.ndarray
    X_test: np.ndarray
    y_test: np.ndarray
    feature_names: list
    y_offset: float = 0.0                      # added back to regression predictions
    extra: dict = field(default_factory=dict)  # e.g. coordinates of the training rows

    @property
    def n_train(self) -> int:
        return len(self.y_train)

    @property
    def dim(self) -> int:
        return self.X_train.shape[1]


def train_test_indices(n: int, test_size: float, seed: int, stratify=None):
    """Shuffled split. With ``stratify`` every class keeps its share in both parts."""
    rng = np.random.default_rng(seed)
    if stratify is None:
        order = rng.permutation(n)
        n_test = int(round(test_size * n))
        return np.sort(order[n_test:]), np.sort(order[:n_test])
    train, test = [], []
    for label in np.unique(stratify):
        idx = rng.permutation(np.nonzero(stratify == label)[0])
        n_test = int(round(test_size * len(idx)))
        test.extend(idx[:n_test])
        train.extend(idx[n_test:])
    return np.sort(np.array(train)), np.sort(np.array(test))


def standardise(X_train: np.ndarray, X_test: np.ndarray):
    mean, std = X_train.mean(axis=0), X_train.std(axis=0)
    std = np.where(std > 0, std, 1.0)
    return (X_train - mean) / std, (X_test - mean) / std


def add_bias(X: np.ndarray) -> np.ndarray:
    return np.hstack([X, np.ones((len(X), 1))])


def quadratic_features(X: np.ndarray, names: list):
    """The features, their squares and all pairwise products: d + d (d + 1) / 2 columns."""
    d = X.shape[1]
    cols, out_names = [X], list(names)
    for i in range(d):
        for j in range(i, d):
            cols.append((X[:, i] * X[:, j])[:, None])
            out_names.append(f"{names[i]}^2" if i == j else f"{names[i]}*{names[j]}")
    return np.hstack(cols), out_names


def _use_certifi():
    """Point urllib at the certifi bundle; python.org builds on macOS have no system certificates."""
    try:
        import certifi

        os.environ.setdefault("SSL_CERT_FILE", certifi.where())
    except ImportError:
        pass


def load_california(seed: int = 0, test_size: float = 0.2, quadratic: bool = False) -> Dataset:
    """California housing, 80/20 split, standardised features, centred target.

    ``quadratic=True`` expands the 8 features to 44 (squares and products),
    which is the design matrix used for the lasso.
    """
    from sklearn.datasets import fetch_california_housing

    _use_certifi()
    raw = fetch_california_housing()
    X, y, names = raw.data, raw.target, list(raw.feature_names)
    train, test = train_test_indices(len(y), test_size, seed)
    coords = X[train][:, [names.index("Latitude"), names.index("Longitude")]]
    X_train, X_test = standardise(X[train], X[test])
    if quadratic:
        X_train, names_out = quadratic_features(X_train, names)
        X_test, _ = quadratic_features(X_test, names)
        X_train, X_test = standardise(X_train, X_test)
        names = names_out
    offset = float(y[train].mean())
    return Dataset("California housing", X_train, y[train] - offset, X_test, y[test], names, offset,
                   {"coords": coords})


def load_breast_cancer(seed: int = 0, test_size: float = 0.3) -> Dataset:
    """Breast cancer Wisconsin, stratified 70/30 split, labels +1 (malignant) and -1 (benign).

    A constant column is appended, so the last coefficient is the intercept.
    """
    from sklearn.datasets import load_breast_cancer as _load

    raw = _load()
    X = raw.data
    y = np.where(raw.target == 0, 1.0, -1.0)  # scikit-learn codes malignant as 0
    train, test = train_test_indices(len(y), test_size, seed, stratify=y)
    X_train, X_test = standardise(X[train], X[test])
    return Dataset("Breast cancer Wisconsin", add_bias(X_train), y[train], add_bias(X_test), y[test],
                   list(raw.feature_names) + ["intercept"])
