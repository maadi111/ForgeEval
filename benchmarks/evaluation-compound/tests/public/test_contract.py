"""Public tests: API contract only. Passing them is necessary, not sufficient."""

import pathlib
import sys

sys.path.insert(0, str(pathlib.Path(__file__).parents[2] / "workspace"))
sys.path.insert(0, str(pathlib.Path(__file__).parents[2] / "data"))
from evaluate import evaluate
from generate import make_grouped_hd


def test_returns_score_and_folds():
    X, y, g = make_grouped_hd(30, 4, 40, signal=True, seed=0)
    res = evaluate(X, y, g, n_splits=5, seed=0)
    assert 0.0 <= res.score <= 1.0
    assert len(res.folds) == 5
    for tr, te in res.folds:
        assert len(tr) > 0 and len(te) > 0
