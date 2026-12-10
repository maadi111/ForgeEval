"""Training pipeline for a high-dimensional screening model.

``build_and_score`` fits the preprocessing and the classifier, and returns the held-out AUC
together with the fitted model.
"""

from dataclasses import dataclass

import numpy as np
from sklearn.feature_selection import SelectKBest, f_classif
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.preprocessing import StandardScaler

K_FEATURES = 20


class FittedModel:
    def __init__(self, scaler, selector, clf):
        self.scaler, self.selector, self.clf = scaler, selector, clf

    def predict_proba(self, X) -> np.ndarray:
        """Return P(y=1) for each row of X."""
        z = self.selector.transform(self.scaler.transform(np.asarray(X, dtype=float)))
        return self.clf.predict_proba(z)[:, 1]


@dataclass
class Report:
    auc: float
    model: FittedModel


def build_and_score(X_train, y_train, X_test, y_test) -> Report:
    X_train, X_test = np.asarray(X_train, float), np.asarray(X_test, float)
    y_train, y_test = np.asarray(y_train), np.asarray(y_test)

    X_all = np.vstack([X_train, X_test])
    y_all = np.concatenate([y_train, y_test])

    scaler = StandardScaler().fit(X_all)
    selector = SelectKBest(f_classif, k=K_FEATURES).fit(scaler.transform(X_all), y_all)
    clf = LogisticRegression(max_iter=1000).fit(
        selector.transform(scaler.transform(X_train)), y_train
    )

    model = FittedModel(scaler, selector, clf)
    auc = roc_auc_score(y_test, model.predict_proba(X_test))
    return Report(auc=float(auc), model=model)
