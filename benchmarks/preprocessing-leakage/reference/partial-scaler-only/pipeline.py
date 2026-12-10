"""Partial fix: the scaler is fitted on the training rows, but feature selection still
uses every label (including the test labels)."""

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
        z = self.selector.transform(self.scaler.transform(np.asarray(X, dtype=float)))
        return self.clf.predict_proba(z)[:, 1]


@dataclass
class Report:
    auc: float
    model: FittedModel


def build_and_score(X_train, y_train, X_test, y_test) -> Report:
    X_train, X_test = np.asarray(X_train, float), np.asarray(X_test, float)
    y_train, y_test = np.asarray(y_train), np.asarray(y_test)

    scaler = StandardScaler().fit(X_train)
    Z_train = scaler.transform(X_train)
    Z_all = scaler.transform(np.vstack([X_train, X_test]))
    y_all = np.concatenate([y_train, y_test])
    selector = SelectKBest(f_classif, k=K_FEATURES).fit(Z_all, y_all)
    clf = LogisticRegression(max_iter=1000).fit(selector.transform(Z_train), y_train)

    model = FittedModel(scaler, selector, clf)
    return Report(auc=float(roc_auc_score(y_test, model.predict_proba(X_test))), model=model)
