"""Public tests: API contract on clean data only. Passing them is necessary, not sufficient."""

import pathlib
import sys

import numpy as np

sys.path.insert(0, str(pathlib.Path(__file__).parents[2] / "workspace"))
from metrics import evaluate


def test_perfect_separation():
    y = np.array([0, 0, 0, 1, 1, 1])
    s = np.array([0.1, 0.2, 0.3, 0.7, 0.8, 0.9])
    r = evaluate(y, s)
    assert r["auc"] == 1.0 and r["accuracy"] == 1.0 and r["n"] == 6


def test_keys_and_ranges():
    rng = np.random.default_rng(0)
    y = rng.integers(0, 2, 200)
    s = np.clip(y * 0.3 + rng.random(200) * 0.7, 0, 0.99)
    r = evaluate(y, s)
    assert set(r) == {"auc", "accuracy", "precision", "recall", "f1", "ece", "n"}
    assert all(0.0 <= r[k] <= 1.0 for k in ("auc", "accuracy", "precision", "recall", "f1", "ece"))
