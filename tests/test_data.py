from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from breast_cancer_dx.config import FEATURES
from breast_cancer_dx.data import (
    DataValidationError,
    load_dataset,
    normalise_columns,
    split,
    validate_features,
)


def test_dataset_shape_and_balance(dataset):
    X, y = dataset
    assert X.shape == (569, 30)
    assert y.value_counts().to_dict() == {0: 357, 1: 212}


def test_split_is_stratified_and_disjoint(dataset):
    X_train, X_test, y_train, y_test = split(*dataset, test_size=0.2, seed=42)
    assert not set(X_train.index) & set(X_test.index)
    assert y_train.mean() == pytest.approx(y_test.mean(), abs=0.01)


def test_raw_kaggle_headers_are_accepted(dataset):
    X, _ = dataset
    raw = X.rename(columns=lambda c: c.replace("concave_points", "concave points"))
    raw["Unnamed: 32"] = np.nan
    pd.testing.assert_frame_equal(validate_features(normalise_columns(raw)), X)


@pytest.mark.parametrize(
    ("column", "value", "message"),
    [
        ("texture_mean", np.nan, "Missing or infinite"),
        ("texture_mean", np.inf, "Missing or infinite"),
        ("area_worst", -1.0, "Negative"),
        ("radius_mean", 0.0, "greater than zero"),
        ("radius_mean", "big", "Non-numeric"),
    ],
)
def test_bad_values_are_rejected(dataset, column, value, message):
    row = dataset[0].head(1).astype(object)
    row[column] = value
    with pytest.raises(DataValidationError, match=message):
        validate_features(row)


def test_missing_column_is_named(dataset):
    with pytest.raises(DataValidationError, match="area_mean"):
        validate_features(dataset[0].drop(columns="area_mean"))


@pytest.mark.parametrize(
    ("ids", "labels", "message"),
    [([1, 1], ["M", "B"], "Duplicate"), ([1, 2], ["M", "X"], "Unexpected")],
)
def test_bad_files_are_rejected(tmp_path, ids, labels, message):
    df = pd.DataFrame(1.0, index=range(2), columns=list(FEATURES))
    path = tmp_path / "bad.csv"
    df.assign(id=ids, diagnosis=labels).to_csv(path, index=False)
    with pytest.raises(DataValidationError, match=message):
        load_dataset(path)
