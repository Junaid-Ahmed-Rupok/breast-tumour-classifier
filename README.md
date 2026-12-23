# Breast tumour classifier

[![CI](https://github.com/Junaid-Ahmed-Rupok/breast-tumour-classifier/actions/workflows/ci.yml/badge.svg)](https://github.com/Junaid-Ahmed-Rupok/breast-tumour-classifier/actions/workflows/ci.yml)
![Python 3.12+](https://img.shields.io/badge/python-3.12%2B-257de0)
![License: MIT](https://img.shields.io/badge/license-MIT-257de0)

Classifies breast tumours as benign or malignant from cell-nucleus measurements, chooses its decision threshold to limit missed cancers, and shows exactly why each tumour got its score.

![569 nucleus shapes sorted by model score, with benign tumours on the left and malignant tumours on the right](docs/images/nuclei.png)

*An illustration built from real numbers: size and dents come from each patient's measurements, and the outline itself is schematic. The orange shapes among the blue are the cancers that are hard to catch.*

## Results

Measured on 114 held-out patients who played no part in any modelling choice:

| Metric | Result | 95% interval |
|---|---|---|
| Cancers caught (sensitivity) | **40 of 42** (95.2%) | 84.2% to 98.7% |
| Benign cleared (specificity) | **71 of 72** (98.6%) | 92.5% to 99.8% |
| ROC AUC | **0.996** | 0.988 to 1.000 |

The intervals are wide because 42 cancers is a small sample. The target was 97% sensitivity; the test result is below it, though the interval includes it.

![Every held-out patient plotted by score, with the three errors circled](docs/images/test_set.png)

## Choosing the threshold

A missed cancer costs far more than a false alarm, so 0.5 is not automatically the right cut-off. The threshold is the highest one that still catches 97% of cancers in out-of-fold training predictions.

![Animation of the threshold moving, with counts of missed cancers and false alarms](docs/images/threshold.gif)

## Choosing the model

Seven model families were compared with nested cross-validation. The rule was fixed in advance: among models within one standard error of the best, take the one that is easiest to explain. L1 logistic regression won.

![Log loss of seven models with standard errors](docs/images/model_comparison.png)

It also turned out to need fewer than half of the measurements:

![Coefficients of the 14 measurements the model uses](docs/images/coefficients.png)

Radius, area and concavity are strongly correlated, so read these weights as how this model scores a tumour, not as biological effects.

## The app

Start from a real held-out patient, change any measurement and watch the score respond. One of the examples is a cancer the model misses, because its failures matter as much as its successes.

![The Streamlit app showing a close call and the measurements behind its score](docs/images/app.png)

```bash
git clone https://github.com/Junaid-Ahmed-Rupok/breast-tumour-classifier.git
cd breast-tumour-classifier
pip install -r requirements.txt
streamlit run app.py
```

Or with Docker: `docker build -t bcdx . && docker run -p 8501:8501 bcdx`

## How it works

```mermaid
flowchart TB
    A[(wdbc.csv<br/>569 patients)] --> B{Schema checks}
    B --> C[Stratified split]
    C -->|455 train| D[Nested CV<br/>7 model families]
    D --> E[One-standard-error<br/>selection rule]
    E --> F[Threshold from<br/>out-of-fold scores]
    F --> G[Final model]
    C -->|114 test| H[Final evaluation]
    G --> H
    G --> I[model.joblib<br/>+ hash, version, ranges]
    I --> J[Verified loader]
    J --> K[Streamlit app]
    J --> L[Command line]
```

| Decision | Reason |
|---|---|
| Scaling and feature selection live inside the model pipeline | They are refitted in every fold, so no information leaks, and serving always applies the same steps as training |
| Log loss picks the model, not accuracy | The app shows a score, so confident mistakes should be penalised |
| The loader checks the file hash and scikit-learn version | A corrupted or incompatible model stops with a clear message |
| Inputs are validated, and values outside the training range are reported | An empty form is an error, not a benign result |
| Explanations are exact | The model is linear, so contributions add up to the score, and a test proves it |

## What changed from version 1

Version 1 used AdaBoost on ten features. Both setups below were scored on the same 15 cross-validation folds, at a 0.5 threshold:

| | Version 1 setup | Version 2 |
|---|---|---|
| Sensitivity | 92.4% | **94.9%** |
| ROC AUC | 0.989 | **0.995** |
| Log loss (lower is better) | 0.357 | **0.081** |
| Fresh install | Crashed: saved model incompatible with current scikit-learn | Pinned, checked and tested |
| Form left at zero | "Benign" | Rejected with an explanation |

## Development

```bash
pip install -e ".[train,app,dev]"
make check      # lint, types and tests
make train      # retrain from the CSV, about a minute
make figures    # redraw the charts above
bcdx predict data/wdbc.csv -o scores.csv
```

```text
app.py                    Streamlit app
src/breast_cancer_dx/     data, models, evaluation, training, predictor, plots, cli
tests/                    unit, end-to-end and app tests
models/                   saved model and its metadata
reports/                  metrics, per-fold scores and every prediction
docs/MODEL_CARD.md        intended use, limits and risks
```

## Limits

This is a research and education project, not a medical device. The data comes from one hospital and has no information on age, ethnicity or imaging equipment. It has not been validated on patients from anywhere else. See the [model card](docs/MODEL_CARD.md).

## Data

[Breast Cancer Wisconsin (Diagnostic)](https://archive.ics.uci.edu/dataset/17/breast+cancer+wisconsin+diagnostic), UCI Machine Learning Repository, by W. Wolberg, O. Mangasarian, N. Street and W. Street, [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). Column names were changed to snake case.

## Author

**Sarder Junaid Ahmed** · [GitHub](https://github.com/Junaid-Ahmed-Rupok) · [LinkedIn](https://www.linkedin.com/in/sarder-junaid-ahmed-059b68240/) · [Portfolio](https://junaid-ahmed-rupok.github.io/My-World/)
