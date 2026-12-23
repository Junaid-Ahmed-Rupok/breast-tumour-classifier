# Model card

| | |
|---|---|
| Model | L1-regularised logistic regression on standardised inputs |
| Version | 2.0.0 |
| Author | Sarder Junaid Ahmed |
| Output | Malignancy score from 0 to 1, flagged as malignant at 0.3955 or above |
| Inputs | 30 nucleus measurements from a fine needle aspirate image; 14 have non-zero weight |

## Intended use

Teaching, research and demonstrating a careful machine learning workflow. It must not be used to diagnose, triage or reassure a patient.

## Data

Breast Cancer Wisconsin (Diagnostic): 569 patients, 357 benign and 212 malignant. 455 were used for training and 114 were held out, stratified by diagnosis.

## Performance

| | Training, out-of-fold (455) | Held-out test (114) |
|---|---|---|
| Sensitivity | 97.1% (165 of 170) | 95.2% (40 of 42) |
| Specificity | 97.9% (279 of 285) | 98.6% (71 of 72) |
| ROC AUC | 0.995 | 0.996 |
| Brier score | 0.021 | 0.022 |

The out-of-fold sensitivity is slightly optimistic because the threshold was chosen on those same scores. Exact figures are in [`reports/metrics.json`](../reports/metrics.json).

## Known limits

- **One source.** All cases come from one hospital, and there has been no external validation.
- **No subgroup analysis.** The data has no age, ethnicity or equipment fields, so fairness cannot be assessed.
- **Prevalence.** 37% of these cases are malignant. Where cancer is rarer, scores would run too high and need recalibrating.
- **Measurement method.** Inputs depend on how nuclei were outlined, and a different process could shift them.
- **It misses cancers.** Two of 42 in the test set were called benign, one with a score of 7.8%.

## Before any real use

External validation at several sites, recalibration for local prevalence, subgroup analysis, clinician review of the threshold, and regulatory approval.
