"""Cross-validated evaluation using a scikit-learn Pipeline fitted inside every fold."""

from dataclasses import dataclass

import numpy as np
from sklearn.feature_selection import SelectKBest, f_classif
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from splits import make_folds


@dataclass
class CVResult:
    score: float
    folds: list


def evaluate(X, y, groups, n_splits: int = 5, seed: int = 0) -> CVResult:
    X, y, groups = np.asarray(X, dtype=float), np.asarray(y), np.asarray(groups)
    folds = make_folds(y, groups, n_splits=n_splits, seed=seed)
    scores = []
    for tr, te in folds:
        pipe = make_pipeline(
            StandardScaler(), SelectKBest(f_classif, k=min(20, X.shape[1])), LogisticRegression(max_iter=1000)
        )
        pipe.fit(X[tr], y[tr])
        scores.append(roc_auc_score(y[te], pipe.predict_proba(X[te])[:, 1]))
    return CVResult(score=float(np.mean(scores)), folds=folds)
