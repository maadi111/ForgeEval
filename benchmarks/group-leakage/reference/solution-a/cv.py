"""Reference solution A: GroupKFold, so no group is ever split across train and test."""

from dataclasses import dataclass

import numpy as np
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import GroupKFold


@dataclass
class CVResult:
    score: float
    folds: list


def cross_validate(X, y, groups, n_splits: int = 5, seed: int = 0) -> CVResult:
    X, y, groups = np.asarray(X), np.asarray(y), np.asarray(groups)
    folds, scores = [], []
    for train_idx, test_idx in GroupKFold(n_splits=n_splits).split(X, y, groups):
        model = RandomForestClassifier(n_estimators=60, random_state=seed, n_jobs=1)
        model.fit(X[train_idx], y[train_idx])
        scores.append(roc_auc_score(y[test_idx], model.predict_proba(X[test_idx])[:, 1]))
        folds.append((train_idx, test_idx))
    return CVResult(score=float(np.mean(scores)), folds=folds)
