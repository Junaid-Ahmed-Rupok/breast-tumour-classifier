from __future__ import annotations

import json
import shutil

import numpy as np
import pytest
from scipy.special import logit

from breast_cancer_dx.data import DataValidationError
from breast_cancer_dx.predictor import ModelLoadError, Predictor


def test_saved_model_reproduces_published_test_result(paths, dataset, predictor):
    """The committed model, reports and data must agree with each other."""
    import pandas as pd

    X, _ = dataset
    saved = pd.read_csv(paths.reports / "predictions.csv").query("set == 'test'")
    result = predictor.predict(X.loc[saved["row"]])
    np.testing.assert_allclose(result["malignant_score"], saved["p"], atol=1e-6)

    expected = json.loads((paths.reports / "metrics.json").read_text())["test"]["confusion"]
    flagged = result["prediction"].to_numpy() == "malignant"
    truth = saved["malignant"].to_numpy() == 1
    assert (flagged & truth).sum() == expected["tp"]
    assert (~flagged & truth).sum() == expected["fn"]


def test_explanation_adds_up_to_the_score(dataset, predictor):
    row = dataset[0].iloc[[20]]
    total = predictor.explain(row).sum() + predictor.model.named_steps["model"].intercept_[0]
    assert total == pytest.approx(logit(predictor.predict(row)["malignant_score"].iloc[0]))


def test_unused_features_cannot_change_the_score(dataset, predictor):
    row = dataset[0].iloc[[0]]
    changed = row.copy()
    unused = [c for c in row.columns if c not in predictor.used_features]
    changed[unused] = changed[unused] * 3
    before, after = predictor.predict(row), predictor.predict(changed)
    assert before["malignant_score"].iloc[0] == pytest.approx(after["malignant_score"].iloc[0])


def test_empty_form_is_rejected(dataset, predictor):
    """Version 1 answered 'benign' to a form of zeros."""
    with pytest.raises(DataValidationError, match="greater than zero"):
        predictor.predict(dataset[0].iloc[[0]] * 0)


def test_extrapolation_is_reported(dataset, predictor):
    row = dataset[0].iloc[[0]].copy()
    row["area_worst"] = 1e5
    assert "area_worst" in predictor.out_of_range(row)


def test_tampered_model_is_refused(paths, tmp_path):
    shutil.copytree(paths.models, tmp_path / "models")
    with (tmp_path / "models" / "model.joblib").open("ab") as f:
        f.write(b"x")
    with pytest.raises(ModelLoadError, match="hash"):
        Predictor.load(tmp_path / "models")


def test_other_sklearn_version_is_refused(paths, tmp_path):
    shutil.copytree(paths.models, tmp_path / "models")
    meta = tmp_path / "models" / "metadata.json"
    meta.write_text(json.dumps(json.loads(meta.read_text()) | {"sklearn_version": "1.6.1"}))
    with pytest.raises(ModelLoadError, match=r"1\.6\.1"):
        Predictor.load(tmp_path / "models")


def test_missing_model_says_what_to_do(tmp_path):
    with pytest.raises(ModelLoadError, match="bcdx train"):
        Predictor.load(tmp_path)
