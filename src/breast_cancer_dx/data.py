"""Loading, validating and splitting the Wisconsin Diagnostic Breast Cancer dataset."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split

from .config import BENIGN, FEATURES, ID_COLUMN, MALIGNANT, TARGET


class DataValidationError(ValueError):
    """The input does not satisfy the dataset contract."""


def normalise_columns(df: pd.DataFrame) -> pd.DataFrame:
    """Snake-case the headers and drop the empty ``Unnamed: 32`` column of the Kaggle CSV."""
    df = df.loc[:, ~df.columns.str.startswith("Unnamed")]
    return df.rename(columns=lambda c: c.strip().replace(" ", "_"))


def validate_features(df: pd.DataFrame) -> pd.DataFrame:
    """Return the model features in canonical order, or raise with the exact problem."""
    missing = [c for c in FEATURES if c not in df.columns]
    if missing:
        raise DataValidationError(f"Missing columns: {', '.join(missing)}")
    try:
        X = df.loc[:, list(FEATURES)].astype(float)
    except (TypeError, ValueError) as exc:
        raise DataValidationError(f"Non-numeric measurement: {exc}") from exc

    bad = X.columns[~np.isfinite(X.to_numpy()).all(axis=0)]
    if len(bad):
        raise DataValidationError(f"Missing or infinite values in: {', '.join(bad)}")
    negative = X.columns[(X < 0).any()]
    if len(negative):
        raise DataValidationError(f"Negative measurements in: {', '.join(negative)}")
    # A nucleus with no size is an unfilled form, not a tumour.
    if (X[["radius_mean", "area_mean", "perimeter_mean"]] == 0).any(axis=None):
        raise DataValidationError("radius, area and perimeter must be greater than zero")
    return X


def load_dataset(path: Path) -> tuple[pd.DataFrame, pd.Series]:
    """Load the CSV and return features and target, where 1 means malignant."""
    if not path.exists():
        raise FileNotFoundError(f"Dataset not found: {path}")
    df = normalise_columns(pd.read_csv(path))
    for column in (ID_COLUMN, TARGET):
        if column not in df.columns:
            raise DataValidationError(f"Missing columns: {column}")

    unknown = set(df[TARGET].dropna().unique()) - {MALIGNANT, BENIGN}
    if unknown or df[TARGET].isna().any():
        raise DataValidationError(f"Unexpected diagnosis labels: {sorted(unknown) or 'missing'}")
    # The same patient on both sides of the split would leak the answer.
    if df[ID_COLUMN].duplicated().any():
        raise DataValidationError("Duplicate patient ids")

    y = (df[TARGET] == MALIGNANT).astype(int).rename("malignant")
    return validate_features(df), y


def split(
    X: pd.DataFrame, y: pd.Series, *, test_size: float, seed: int
) -> tuple[pd.DataFrame, pd.DataFrame, pd.Series, pd.Series]:
    """Stratified hold-out split."""
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=test_size, stratify=y, random_state=seed
    )
    return X_train, X_test, y_train, y_test
