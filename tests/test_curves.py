import numpy as np
import pytest
from sklearn.metrics import average_precision_score, roc_auc_score

from prmetrics import (average_precision, calibration_curve, expected_calibration_error, f_beta,
                       precision_at_k, pr_curve, roc_auc, roc_curve, threshold_table)


def data(seed=0, n=500):
    rng = np.random.default_rng(seed)
    labels = rng.integers(0, 2, size=n)
    scores = np.clip(0.5 * labels + rng.normal(0.25, 0.2, size=n), 0.0, 1.0)
    return scores, labels


def test_perfect_separation():
    scores = np.array([0.9, 0.8, 0.2, 0.1])
    labels = np.array([1, 1, 0, 0])
    assert average_precision(scores, labels) == pytest.approx(1.0)
    assert roc_auc(scores, labels) == pytest.approx(1.0)
    assert f_beta(scores, labels, threshold=0.5) == pytest.approx(1.0)


def test_inverted_scores_give_the_worst_auc():
    scores = np.array([0.1, 0.2, 0.8, 0.9])
    labels = np.array([1, 1, 0, 0])
    assert roc_auc(scores, labels) == pytest.approx(0.0)
    assert average_precision(scores, labels) < 0.6


def test_threshold_table_is_monotone_in_recall():
    scores, labels = data()
    rows = threshold_table(scores, labels)
    recalls = [row["recall"] for row in rows]
    precisions = [row["precision"] for row in rows]
    assert recalls == sorted(recalls)          # lower threshold, more recall
    # precision is not monotone in general: a batch of tied scores can raise it again
    assert max(precisions) <= 1.0 and min(precisions) >= 0.0


def test_agreement_with_sklearn():
    scores, labels = data(seed=1)
    assert average_precision(scores, labels) == pytest.approx(
        average_precision_score(labels, scores), abs=1e-9)
    assert roc_auc(scores, labels) == pytest.approx(roc_auc_score(labels, scores), abs=1e-9)
    # sklearn orders its curve differently, so the integrals are what we compare
    recall, precision = pr_curve(scores, labels)
    assert np.all(np.diff(recall) >= 0)
    assert recall[0] == 0.0 and recall[-1] == 1.0
    assert np.all((precision >= 0.0) & (precision <= 1.0))
    assert len(recall) == len(set(scores)) + 1


def test_precision_at_k():
    scores = np.array([0.9, 0.8, 0.7, 0.1])
    labels = np.array([1, 0, 1, 1])
    assert precision_at_k(scores, labels, 1) == pytest.approx(1.0)
    assert precision_at_k(scores, labels, 2) == pytest.approx(0.5)
    assert precision_at_k(scores, labels, 4) == pytest.approx(0.75)


def test_f_beta_weights_recall_above_precision():
    scores = np.array([0.9, 0.8, 0.7, 0.6, 0.1])
    labels = np.array([1, 0, 0, 0, 1])
    f1 = f_beta(scores, labels, beta=1.0, threshold=0.55)
    f2 = f_beta(scores, labels, beta=2.0, threshold=0.55)
    assert f2 > f1                    # recall 0.5, precision 0.25: beta=2 favours recall


def test_calibration_of_a_perfectly_calibrated_forecast_is_small():
    rng = np.random.default_rng(2)
    scores = rng.random(20000)
    labels = (rng.random(20000) < scores).astype(int)
    assert expected_calibration_error(scores, labels, bins=10) < 0.02


def test_calibration_detects_overconfidence():
    scores = np.full(1000, 0.9)
    labels = np.zeros(1000, dtype=int)
    labels[:500] = 1
    assert expected_calibration_error(scores, labels, bins=10) == pytest.approx(0.4, abs=1e-9)
    means, fractions, counts = calibration_curve(scores, labels, bins=10)
    assert means == [pytest.approx(0.9)] and fractions == [pytest.approx(0.5)]
    assert counts == [1000]


def test_validation():
    with pytest.raises(ValueError):
        average_precision([], [])
    with pytest.raises(ValueError):
        average_precision([0.5], [2])
    with pytest.raises(ValueError):
        roc_curve([0.5, 0.6], [1, 1])
    with pytest.raises(ValueError):
        f_beta([0.5], [1], beta=0)
    with pytest.raises(ValueError):
        precision_at_k([0.5, 0.6], [1, 0], 5)
    with pytest.raises(ValueError):
        calibration_curve([0.5], [1], bins=0)
