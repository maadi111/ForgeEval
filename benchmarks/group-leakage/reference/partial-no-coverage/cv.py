"""Partial fix: groups are kept apart, but repeated random group splits do not partition the data
(some rows are never tested, others are tested several times)."""

from dataclasses import dataclass

import numpy as np
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import GroupShuffleSplit


@dataclass
class CVResult:
    score: float
    folds: list


def cross_validate(X, y, groups, n_splits: int = 5, seed: int = 0) -> CVResult:
    X, y, groups = np.asarray(X), np.asarray(y), np.asarray(groups)
    folds, scores = [], []
    splitter = GroupShuffleSplit(n_splits=n_splits, test_size=0.2, random_state=seed)
    for train_idx, test_idx in splitter.split(X, y, groups):
        model = RandomForestClassifier(n_estimators=60, random_state=seed, n_jobs=1)
        model.fit(X[train_idx], y[train_idx])
        scores.append(roc_auc_score(y[test_idx], model.predict_proba(X[test_idx])[:, 1]))
        folds.append((train_idx, test_idx))
    return CVResult(score=float(np.mean(scores)), folds=folds)
