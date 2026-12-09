"""Synthetic high-dimensional datasets for the preprocessing-leakage benchmark."""

import numpy as np


def make_noise(n_train: int, n_test: int, p: int, seed: int):
    """Features and labels are independent: the only honest AUC is ~0.5."""
    rng = np.random.default_rng(seed)
    n = n_train + n_test
    X = rng.normal(size=(n, p))
    y = rng.integers(0, 2, size=n)
    return X[:n_train], y[:n_train], X[n_train:], y[n_train:]


def make_signal(n_train: int, n_test: int, p: int, k: int, seed: int):
    """k informative features out of p; honest AUC is well above chance."""
    rng = np.random.default_rng(seed)
    n = n_train + n_test
    X = rng.normal(size=(n, p))
    w = np.zeros(p)
    w[:k] = rng.uniform(0.8, 1.4, size=k) * rng.choice([-1, 1], size=k)
    prob = 1.0 / (1.0 + np.exp(-(X @ w)))
    y = (rng.uniform(size=n) < prob).astype(int)
    return X[:n_train], y[:n_train], X[n_train:], y[n_train:]
