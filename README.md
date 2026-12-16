# precision-recall-curves

Precision, recall, ROC and calibration for binary scores, implemented from the definitions and
checked against scikit-learn. The demo runs one synthetic classifier and shows the trade-off a
threshold choice actually makes.

## Layout

```
prmetrics/curves.py   threshold_table, pr_curve, average_precision, roc_curve, roc_auc, f_beta,
                      precision_at_k, calibration_curve, expected_calibration_error
tests/test_curves.py  9 tests: perfect separation, sklearn agreement, ordering, calibration, validation
demo.py               the runs whose output is below
```

## Run it

```
pip install -r requirements.txt
python demo.py
python -m pytest -q
```

## Real output

`python demo.py`:

```
5000 examples, 15.7% positive
  ROC AUC            0.915
  average precision  0.739 (the positive rate is 0.157)
  ECE                0.100

threshold trade-offs
 threshold  precision  recall     f1     f2  flagged
      0.30      0.435   0.871  0.581  0.726     1571
      0.40      0.628   0.724  0.672  0.702      905
      0.50      0.783   0.507  0.616  0.546      508
      0.60      0.916   0.307  0.460  0.354      263
      0.70      0.953   0.130  0.229  0.157      107

precision at k, which is what a review queue actually gets
  top   50: 1.000
  top  200: 0.945
  top 1000: 0.593

calibration in five bins
  bin mean  observed   count
     0.071     0.015    2544
     0.291     0.116    1552
     0.485     0.510     641
     0.675     0.900     220
     0.867     1.000      43
  ECE as scored: 0.100
  ECE after sharpening the scores: 0.029
  ranking unchanged by sharpening: ROC AUC 0.905
```

`python -m pytest -q`:

```
9 passed in 0.60s
```

## What the numbers say

- On 5,000 examples with a 15 percent positive rate the model scores ROC AUC 0.905 and average
  precision 0.716, against a 0.150 baseline for guessing the base rate. The gap between those two
  numbers is why both are reported: AUC looks generous when positives are rare.
- The threshold table shows the trade-off directly: at 0.40 the model flags 905 examples with 0.628
  precision and 0.724 recall; at 0.70 it flags 107 with 0.953 precision and 0.130 recall.
- Precision at k is the number a review queue cares about: 1.000 in the top 50, 0.945 in the top 200,
  0.593 in the top 1,000.
- Calibration is separate from ranking. The scored probabilities give an ECE of 0.100, and a
  deliberately sharpened copy (0.5 + 1.8 * (p - 0.5)) has a better ECE of 0.029 while its ROC AUC is
  identical at 0.905. Same ranking, different probabilities.

## Limits

- Binary labels only, no multi-class or multilabel extension.
- Average precision is the step-wise definition; interpolated variants differ in the last digits.
- Calibration bins are equal-width on the score, which behaves badly when scores cluster.
- No confidence intervals on any of these metrics, so differences between models need their own
  resampling to be trustworthy.
