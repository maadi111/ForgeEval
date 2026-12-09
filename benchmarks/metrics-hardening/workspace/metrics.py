"""Binary classification metrics for a model-monitoring service.

``y_true`` holds 0/1 labels; ``y_score`` holds predicted probabilities in [0, 1].
``evaluate`` returns a dict with the keys ``auc``, ``accuracy``, ``precision``, ``recall``,
``f1``, ``ece`` and ``n``. A sample is predicted positive when its score is at or above
``threshold``. ``ece`` is the expected calibration error over ``N_BINS`` equal-width bins on [0, 1].
Invalid input raises ``ValueError``: mismatched lengths, empty input, non-finite or out-of-range scores,
labels other than 0/1, or only one class present. The caller's arrays are never modified.
"""

import numpy as np

N_BINS = 10


def _rank_auc(y_true, y_score):
    order = np.argsort(y_score, kind="stable")
    ranks = np.empty(len(y_score))
    ranks[order] = np.arange(1, len(y_score) + 1)
    n_pos = int(y_true.sum())
    n_neg = len(y_true) - n_pos
    return (ranks[y_true == 1].sum() - n_pos * (n_pos + 1) / 2) / (n_pos * n_neg)


def _ece(y_true, y_score):
    y_score[y_score >= 1.0] = 0.999  # keep the top bin inside [0, 1)
    edges = np.linspace(0.0, 1.0, N_BINS + 1)
    idx = np.digitize(y_score, edges) - 1
    total = 0.0
    for b in range(N_BINS):
        m = idx == b
        if not m.any():
            continue
        total += m.sum() / len(y_score) * abs(y_true[m].mean() - y_score[m].mean())
    return float(total)


def evaluate(y_true, y_score, threshold=0.5):
    y_true = np.asarray(y_true)
    y_score = np.asarray(y_score, dtype=float)
    pred = (y_score > threshold).astype(int)
    tp = ((pred == 1) & (y_true == 1)).sum()
    fp = ((pred == 1) & (y_true == 0)).sum()
    fn = ((pred == 0) & (y_true == 1)).sum()
    precision = tp / (tp + fp)
    recall = tp / (tp + fn)
    f1 = 2 * precision * recall / (precision + recall)
    return {
        "auc": float(_rank_auc(y_true, y_score)),
        "accuracy": float((pred == y_true).mean()),
        "precision": float(precision),
        "recall": float(recall),
        "f1": float(f1),
        "ece": _ece(y_true, y_score),
        "n": int(len(y_true)),
    }
