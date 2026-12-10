"""Group-disjoint folds via GroupKFold on shuffled group ids."""

import numpy as np
from sklearn.model_selection import GroupKFold


def make_folds(y, groups, n_splits: int = 5, seed: int = 0) -> list:
    groups = np.asarray(groups)
    perm = np.random.default_rng(seed).permutation(np.unique(groups))
    relabel = {g: i for i, g in enumerate(perm)}
    ids = np.array([relabel[g] for g in groups])
    return [(tr, te) for tr, te in GroupKFold(n_splits=n_splits).split(np.zeros(len(y)), y, ids)]
