"""Group-disjoint folds: whole groups are assigned to folds."""

import numpy as np


def make_folds(y, groups, n_splits: int = 5, seed: int = 0) -> list:
    groups = np.asarray(groups)
    uniq = np.unique(groups)
    rng = np.random.default_rng(seed)
    rng.shuffle(uniq)
    fold_of = {g: i % n_splits for i, g in enumerate(uniq)}
    assign = np.array([fold_of[g] for g in groups])
    folds = []
    for k in range(n_splits):
        test = np.flatnonzero(assign == k)
        train = np.flatnonzero(assign != k)
        folds.append((train, test))
    return folds
