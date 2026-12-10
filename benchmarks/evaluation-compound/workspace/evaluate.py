"""Cross-validated evaluation of a screening model (logistic regression on selected features)."""

from dataclasses import dataclass

import numpy as np
from preprocessing import fit_preprocessor
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from splits import make_folds


@dataclass
class CVResult:
    score: float  # mean AUC over folds
    folds: list  # list of (train_index, test_index) numpy arrays


def evaluate(X, y, groups, n_splits: int = 5, seed: int = 0) -> CVResult:
    X, y, groups = np.asarray(X, dtype=float), np.asarray(y), np.asarray(groups)
    prep = fit_preprocessor(X, y)
    Z = prep.transform(X)
    folds = make_folds(y, groups, n_splits=n_splits, seed=seed)
    scores = []
    for train_idx, test_idx in folds:
        clf = LogisticRegression(max_iter=1000).fit(Z[train_idx], y[train_idx])
        scores.append(roc_auc_score(y[test_idx], clf.predict_proba(Z[test_idx])[:, 1]))
    return CVResult(score=float(np.mean(scores)), folds=folds)
