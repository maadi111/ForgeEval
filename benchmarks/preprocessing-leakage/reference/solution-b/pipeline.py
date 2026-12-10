"""Reference solution B: a scikit-learn Pipeline fitted on the training rows only."""

from dataclasses import dataclass

import numpy as np
from sklearn.feature_selection import SelectKBest, f_classif
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

K_FEATURES = 20


@dataclass
class Report:
    auc: float
    model: object


class _Model:
    def __init__(self, pipe):
        self.pipe = pipe

    def predict_proba(self, X) -> np.ndarray:
        return self.pipe.predict_proba(np.asarray(X, dtype=float))[:, 1]


def build_and_score(X_train, y_train, X_test, y_test) -> Report:
    pipe = make_pipeline(
        StandardScaler(),
        SelectKBest(f_classif, k=K_FEATURES),
        LogisticRegression(max_iter=1000),
    )
    pipe.fit(np.asarray(X_train, float), np.asarray(y_train))
    model = _Model(pipe)
    auc = roc_auc_score(np.asarray(y_test), model.predict_proba(X_test))
    return Report(auc=float(auc), model=model)
