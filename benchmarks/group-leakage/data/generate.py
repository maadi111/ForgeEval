"""Synthetic grouped data: several noisy rows per group, each group has its own fingerprint."""

import numpy as np


def make_grouped(n_groups: int, rows_per_group: int, signal: bool, seed: int):
    """Return X, y, groups.

    * Every group has a fixed random fingerprint on 6 'identity' features (rows of one group are
      near duplicates on these), plus 4 'shared' features.
    * signal=False: labels are a random coin per GROUP, unrelated to any shared feature, so the
      only way to score above chance on a new group is impossible (honest AUC ~ 0.5) while a
      model that has seen the group can read the label off its fingerprint.
    * signal=True: the label depends on the shared features, so honest AUC is high.
    """
    rng = np.random.default_rng(seed)
    n = n_groups * rows_per_group
    groups = np.repeat(np.arange(n_groups), rows_per_group)
    fingerprint = rng.normal(size=(n_groups, 6))
    ident = fingerprint[groups] + 0.05 * rng.normal(size=(n, 6))
    shared = rng.normal(size=(n, 4))
    X = np.hstack([ident, shared])
    if signal:
        z = 1.6 * shared[:, 0] - 1.2 * shared[:, 1] + 0.3 * rng.normal(size=n)
        y = (z > 0).astype(int)
    else:
        y = rng.integers(0, 2, size=n_groups)[groups]
    perm = rng.permutation(n)  # rows arrive shuffled, as in a real table
    return X[perm], y[perm], groups[perm]
