"""Feature preprocessing: standardisation followed by supervised feature selection."""

import numpy as np
from sklearn.feature_selection import SelectKBest, f_classif
from sklearn.preprocessing import StandardScaler

K_FEATURES = 20


class Preprocessor:
    def __init__(self, scaler, selector):
        self.scaler, self.selector = scaler, selector

    def transform(self, X) -> np.ndarray:
        return self.selector.transform(self.scaler.transform(np.asarray(X, dtype=float)))


def fit_preprocessor(X, y, k: int = K_FEATURES) -> Preprocessor:
    X = np.asarray(X, dtype=float)
    scaler = StandardScaler().fit(X)
    selector = SelectKBest(f_classif, k=min(k, X.shape[1])).fit(scaler.transform(X), y)
    return Preprocessor(scaler, selector)
