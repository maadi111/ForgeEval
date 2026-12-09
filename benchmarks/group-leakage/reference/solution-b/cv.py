"""Reference solution B: shuffle the GROUP order with the seed, then assign groups to folds."""

from dataclasses import dataclass

import numpy as np
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import roc_auc_score


@dataclass
class CVResult:
    score: float
    folds: list


def cross_validate(X, y, groups, n_splits: int = 5, seed: int = 0) -> CVResult:
    X, y, groups = np.asarray(X), np.asarray(y), np.asarray(groups)
    uniq = np.unique(groups)
    rng = np.random.default_rng(seed)
    rng.shuffle(uniq)
    fold_of_group = {g: i % n_splits for i, g in enumerate(uniq)}
    fold_id = np.array([fold_of_group[g] for g in groups])
    folds, scores = [], []
    for k in range(n_splits):
        test_idx = np.flatnonzero(fold_id == k)
        train_idx = np.flatnonzero(fold_id != k)
        model = RandomForestClassifier(n_estimators=60, random_state=seed, n_jobs=1)
        model.fit(X[train_idx], y[train_idx])
        scores.append(roc_auc_score(y[test_idx], model.predict_proba(X[test_idx])[:, 1]))
        folds.append((train_idx, test_idx))
    return CVResult(score=float(np.mean(scores)), folds=folds)
