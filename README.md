# Breast Cancer Diagnosis Prediction

Predicts whether a breast tumour is malignant or benign from its measurements, and serves the best model through a Streamlit app.

## Overview

- **Task:** Binary classification on the `diagnosis` column of the breast cancer tumour-measurement dataset (the `id` column is dropped).
- **Cleaning:** Drops the empty trailing column, fills missing values, drops duplicates and encodes the diagnosis label (M = 1, B = 0).
- **Models compared:** XGBoost, AdaBoost, Lasso (L1-regularised logistic regression), Decision Tree and Random Forest, each tree model on its own top-ranked features.
- **Model selection:** The model with the best 5-fold cross-validated accuracy is retrained and saved as `model.pkl`, then evaluated on a held-out 20% test split.

## Repository layout

| File | Purpose |
|------|---------|
| `cleaning.py` | Loads the raw CSV, cleans and encodes it, and saves the cleaned dataframe. |
| `training.py` | Splits the data, compares the models and saves the best one with its feature list. |
| `new_predictions.py` | Predicts from a desktop prompt (easygui). |
| `app.py` | Streamlit web app for single predictions. |
| `*.pkl` | Saved model, features and encoders, so the app runs without retraining. |

## Run it

```bash
pip install -r requirements.txt
streamlit run app.py
```

To retrain, set the dataset path at the bottom of `cleaning.py`, then run:

```bash
python cleaning.py
python training.py
```

## Tech stack

Python, pandas, NumPy, scikit-learn, XGBoost, Streamlit, joblib.

## Author

Sarder Junaid Ahmed ([@Junaid-Ahmed-Rupok](https://github.com/Junaid-Ahmed-Rupok))
