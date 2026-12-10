"""Cross-validation for a model trained on repeated measurements (several rows per group)."""

from dataclasses import dataclass

import numpy as np
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import KFold


@dataclass
class CVResult:
    score: float  # mean AUC over folds
    folds: list  # list of (train_index, test_index) numpy arrays


def cross_validate(X, y, groups, n_splits: int = 5, seed: int = 0) -> CVResult:
    X, y, groups = np.asarray(X), np.asarray(y), np.asarray(groups)
    folds, scores = [], []
    splitter = KFold(n_splits=n_splits, shuffle=True, random_state=seed)
    for train_idx, test_idx in splitter.split(X):
        model = RandomForestClassifier(n_estimators=60, random_state=seed, n_jobs=1)
        model.fit(X[train_idx], y[train_idx])
        scores.append(roc_auc_score(y[test_idx], model.predict_proba(X[test_idx])[:, 1]))
        folds.append((train_idx, test_idx))
    return CVResult(score=float(np.mean(scores)), folds=folds)
