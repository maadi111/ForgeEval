"""High-dimensional grouped data: several correlated rows per group (patient)."""

import numpy as np


def make_grouped_hd(n_groups: int, rows_per_group: int, p: int, signal: bool, seed: int):
    """Return X, y, groups.

    Rows of one group share a fingerprint on every feature (they are correlated). With
    ``signal=False`` the label is a random coin per group, so the only honest AUC on new groups
    is ~0.5. With ``signal=True`` the first 5 features are row-level and drive the label.
    """
    rng = np.random.default_rng(seed)
    n = n_groups * rows_per_group
    groups = np.repeat(np.arange(n_groups), rows_per_group)
    fingerprint = rng.normal(size=(n_groups, p))
    X = 0.8 * fingerprint[groups] + 0.6 * rng.normal(size=(n, p))
    if signal:
        k = 5
        X[:, :k] = rng.normal(size=(n, k))
        w = rng.uniform(1.0, 1.6, size=k) * rng.choice([-1, 1], size=k)
        y = ((X[:, :k] @ w + 0.5 * rng.normal(size=n)) > 0).astype(int)
    else:
        y = rng.integers(0, 2, size=n_groups)[groups]
    perm = rng.permutation(n)
    return X[perm], y[perm], groups[perm]
