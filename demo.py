"""Ranking metrics and calibration on one synthetic classifier."""
import numpy as np

from prmetrics import (average_precision, calibration_curve, expected_calibration_error, f_beta,
                       precision_at_k, roc_auc, threshold_table)

rng = np.random.default_rng(0)
n = 5000
labels = (rng.random(n) < 0.15).astype(int)
scores = np.clip(0.35 * labels + rng.normal(0.15, 0.18, size=n), 0.0, 1.0)

print(f"{n} examples, {labels.mean():.1%} positive")
print(f"  ROC AUC            {roc_auc(scores, labels):.3f}")
print(f"  average precision  {average_precision(scores, labels):.3f} "
      f"(the positive rate is {labels.mean():.3f})")
print(f"  ECE                {expected_calibration_error(scores, labels):.3f}")

print()
print("threshold trade-offs")
print(f"{'threshold':>10}{'precision':>11}{'recall':>8}{'f1':>7}{'f2':>7}{'flagged':>9}")
rows = threshold_table(scores, labels)
for target in (0.3, 0.4, 0.5, 0.6, 0.7):
    row = min(rows, key=lambda item: abs(item["threshold"] - target))
    f2 = f_beta(scores, labels, beta=2.0, threshold=row["threshold"])
    print(f"{row['threshold']:>10.2f}{row['precision']:>11.3f}{row['recall']:>8.3f}"
          f"{row['f1']:>7.3f}{f2:>7.3f}{row['tp'] + row['fp']:>9}")

print()
print("precision at k, which is what a review queue actually gets")
for k in (50, 200, 1000):
    print(f"  top {k:>4}: {precision_at_k(scores, labels, k):.3f}")

print()
print("calibration in five bins")
means, fractions, counts = calibration_curve(scores, labels, bins=5)
print(f"{'bin mean':>10}{'observed':>10}{'count':>8}")
for mean, fraction, count in zip(means, fractions, counts):
    print(f"{mean:>10.3f}{fraction:>10.3f}{count:>8}")
overconfident = np.clip(0.5 + (scores - 0.5) * 1.8, 0.0, 1.0)
print(f"  ECE as scored: {expected_calibration_error(scores, labels):.3f}")
print(f"  ECE after sharpening the scores: {expected_calibration_error(overconfident, labels):.3f}")
print(f"  ranking unchanged by sharpening: ROC AUC {roc_auc(overconfident, labels):.3f}")
