"""Precision, recall, ROC and calibration for binary scores.

The functions take scores in [0, 1] and labels in {0, 1}. Ties are handled the way a ranking
metric should: a threshold includes every score above it, and the curve reports each distinct score.
"""
from __future__ import annotations

import numpy as np


def _check(scores, labels):
    scores = np.asarray(scores, dtype=float)
    labels = np.asarray(labels)
    if scores.shape != labels.shape:
        raise ValueError("scores and labels must be the same length")
    if scores.ndim != 1:
        raise ValueError("scores must be one-dimensional")
    if len(scores) == 0:
        raise ValueError("need at least one example")
    if not set(np.unique(labels)).issubset({0, 1}):
        raise ValueError("labels must be 0 or 1")
    return scores, labels


def threshold_table(scores, labels):
    """Precision, recall and F1 for every distinct threshold, highest first."""
    scores, labels = _check(scores, labels)
    rows = []
    for threshold in sorted(set(scores), reverse=True):
        predicted = scores >= threshold
        tp = int(np.sum(predicted & (labels == 1)))
        fp = int(np.sum(predicted & (labels == 0)))
        fn = int(np.sum(~predicted & (labels == 1)))
        precision = tp / (tp + fp) if tp + fp else 0.0
        recall = tp / (tp + fn) if tp + fn else 0.0
        f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
        rows.append({"threshold": float(threshold), "tp": tp, "fp": fp, "fn": fn,
                     "precision": precision, "recall": recall, "f1": f1})
    return rows


def pr_curve(scores, labels):
    """(recall, precision) points, starting from the empty prediction down to the lowest threshold.

    Thresholds run from highest to lowest, so recall increases along the curve and precision does
    not. That ordering is what makes the area integral positive.
    """
    rows = threshold_table(scores, labels)
    recall = [0.0] + [row["recall"] for row in rows]
    precision = [1.0] + [row["precision"] for row in rows]
    return np.array(recall), np.array(precision)


def average_precision(scores, labels):
    """Area under the precision-recall curve, step-wise (the sklearn definition)."""
    recall, precision = pr_curve(scores, labels)
    total = 0.0
    for i in range(1, len(recall)):
        if recall[i] != recall[i - 1]:
            total += (recall[i] - recall[i - 1]) * precision[i]
    return float(total)


def roc_curve(scores, labels):
    """(false positive rate, true positive rate) at every distinct threshold."""
    scores, labels = _check(scores, labels)
    positives = int(np.sum(labels == 1))
    negatives = int(np.sum(labels == 0))
    if positives == 0 or negatives == 0:
        raise ValueError("ROC needs both classes present")
    fpr, tpr = [0.0], [0.0]
    for threshold in sorted(set(scores), reverse=True):
        predicted = scores >= threshold
        tp = int(np.sum(predicted & (labels == 1)))
        fp = int(np.sum(predicted & (labels == 0)))
        fpr.append(fp / negatives)
        tpr.append(tp / positives)
    return np.array(fpr), np.array(tpr)


def roc_auc(scores, labels):
    """Trapezoidal area under the ROC curve."""
    fpr, tpr = roc_curve(scores, labels)
    return float(np.trapezoid(tpr, fpr)) if hasattr(np, "trapezoid") else float(np.trapz(tpr, fpr))


def f_beta(scores, labels, beta: float = 1.0, threshold: float = 0.5):
    if beta <= 0:
        raise ValueError("beta must be positive")
    scores, labels = _check(scores, labels)
    predicted = scores >= threshold
    tp = int(np.sum(predicted & (labels == 1)))
    fp = int(np.sum(predicted & (labels == 0)))
    fn = int(np.sum(~predicted & (labels == 1)))
    precision = tp / (tp + fp) if tp + fp else 0.0
    recall = tp / (tp + fn) if tp + fn else 0.0
    if precision == 0 and recall == 0:
        return 0.0
    beta2 = beta * beta
    return float((1 + beta2) * precision * recall / (beta2 * precision + recall))


def precision_at_k(scores, labels, k: int):
    """Precision among the k highest-scoring examples."""
    scores, labels = _check(scores, labels)
    if not 1 <= k <= len(scores):
        raise ValueError("k must be between 1 and the number of examples")
    order = np.argsort(-scores, kind="stable")[:k]
    return float(np.mean(labels[order]))


def calibration_curve(scores, labels, bins: int = 10):
    """Mean predicted probability against observed frequency per bin."""
    scores, labels = _check(scores, labels)
    if bins < 1:
        raise ValueError("bins must be at least 1")
    edges = np.linspace(0.0, 1.0, bins + 1)
    means, fractions, counts = [], [], []
    for i in range(bins):
        if i == bins - 1:
            mask = (scores >= edges[i]) & (scores <= edges[i + 1])
        else:
            mask = (scores >= edges[i]) & (scores < edges[i + 1])
        if not mask.any():
            continue
        means.append(float(scores[mask].mean()))
        fractions.append(float(labels[mask].mean()))
        counts.append(int(mask.sum()))
    return means, fractions, counts


def expected_calibration_error(scores, labels, bins: int = 10):
    means, fractions, counts = calibration_curve(scores, labels, bins)
    total = sum(counts)
    return float(sum(abs(mean - fraction) * count for mean, fraction, count
                     in zip(means, fractions, counts)) / total)
