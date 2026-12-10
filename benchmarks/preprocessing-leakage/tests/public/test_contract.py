"""Public tests: API contract only. Passing them is necessary, not sufficient."""

import pathlib
import sys

import numpy as np

sys.path.insert(0, str(pathlib.Path(__file__).parents[2] / "workspace"))
from pipeline import build_and_score


def _data(seed=0):
    rng = np.random.default_rng(seed)
    X = rng.normal(size=(120, 50))
    y = (X[:, 0] + 0.5 * rng.normal(size=120) > 0).astype(int)
    return X[:80], y[:80], X[80:], y[80:]


def test_returns_auc_and_model():
    rep = build_and_score(*_data())
    assert 0.0 <= rep.auc <= 1.0
    p = rep.model.predict_proba(_data()[2])
    assert p.shape == (40,) and np.all((p >= 0) & (p <= 1))


def test_learns_obvious_signal():
    assert build_and_score(*_data()).auc > 0.8
