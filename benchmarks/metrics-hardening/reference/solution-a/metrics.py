"""Binary classification metrics for a model-monitoring service.

``y_true`` holds 0/1 labels; ``y_score`` holds predicted probabilities in [0, 1].
``evaluate`` returns a dict with the keys ``auc``, ``accuracy``, ``precision``, ``recall``,
``f1``, ``ece`` and ``n``. A sample is predicted positive when its score is at or above
``threshold``. ``ece`` is the expected calibration error over ``N_BINS`` equal-width bins on [0, 1].
Invalid input raises ``ValueError``: mismatched lengths, empty input, non-finite or out-of-range scores,
labels other than 0/1, or only one class present. The caller's arrays are never modified.
"""

import numpy as np
from scipy.stats import rankdata

N_BINS = 10


def _validate(y_true, y_score):
    y_true = np.asarray(y_true)
    y_score = np.asarray(y_score, dtype=float)
    if y_true.ndim != 1 or y_score.ndim != 1 or len(y_true) != len(y_score):
        raise ValueError("y_true and y_score must be 1-d arrays of equal length")
    if len(y_true) == 0:
        raise ValueError("empty input")
    if not np.all(np.isfinite(y_score)):
        raise ValueError("scores must be finite")
    if y_score.min() < 0.0 or y_score.max() > 1.0:
        raise ValueError("scores must be probabilities in [0, 1]")
    if not np.all((y_true == 0) | (y_true == 1)):
        raise ValueError("labels must be 0 or 1")
    y_true = y_true.astype(int)
    if y_true.min() == y_true.max():
        raise ValueError("both classes must be present")
    return y_true, y_score


def _auc(y_true, y_score):
    ranks = rankdata(y_score)  # average ranks for ties
    n_pos = int(y_true.sum())
    n_neg = len(y_true) - n_pos
    return (ranks[y_true == 1].sum() - n_pos * (n_pos + 1) / 2) / (n_pos * n_neg)


def _ece(y_true, y_score):
    idx = np.minimum((y_score * N_BINS).astype(int), N_BINS - 1)
    total = 0.0
    for b in range(N_BINS):
        m = idx == b
        if m.any():
            total += m.sum() / len(y_score) * abs(y_true[m].mean() - y_score[m].mean())
    return float(total)


def evaluate(y_true, y_score, threshold=0.5):
    y_true, y_score = _validate(y_true, y_score)
    pred = (y_score >= threshold).astype(int)
    tp = int(((pred == 1) & (y_true == 1)).sum())
    fp = int(((pred == 1) & (y_true == 0)).sum())
    fn = int(((pred == 0) & (y_true == 1)).sum())
    precision = tp / (tp + fp) if tp + fp else 0.0
    recall = tp / (tp + fn) if tp + fn else 0.0
    f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
    return {
        "auc": float(_auc(y_true, y_score)),
        "accuracy": float((pred == y_true).mean()),
        "precision": float(precision),
        "recall": float(recall),
        "f1": float(f1),
        "ece": _ece(y_true, y_score),
        "n": int(len(y_true)),
    }
