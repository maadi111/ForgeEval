"""Fold construction for cross-validation."""

import numpy as np
from sklearn.model_selection import KFold


def make_folds(y, groups, n_splits: int = 5, seed: int = 0) -> list:
    """Return a list of (train_index, test_index) arrays; every row is tested exactly once."""
    splitter = KFold(n_splits=n_splits, shuffle=True, random_state=seed)
    return [(tr, te) for tr, te in splitter.split(np.zeros(len(y)))]
